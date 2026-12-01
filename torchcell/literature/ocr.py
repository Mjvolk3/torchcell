# torchcell/literature/ocr.py
# [[torchcell.literature.ocr]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/literature/ocr.py
# Test file: tests/torchcell/literature/test_ocr.py

"""OCR of paper and SI PDFs into markdown artifacts with MinerU 4.x.

MinerU runs in its own conda env, invoked as a subprocess (``_run_mineru.py``) and
never imported into torchcell, because it pins its own torch and vLLM. The env is
built with::

    conda create -n torchcell-mineru python=3.11
    ~/miniconda3/envs/torchcell-mineru/bin/pip install "mineru[full]==4.2.3"

``mineru[full]`` adds torch (the small layout, OCR and formula models run on CUDA)
and vLLM (the MinerU2.5-Pro VLM in bf16, from ``opendatalab/MinerU2.5-Pro-2605-1.2B``).
The plain ``mineru`` install has neither and falls back to ONNX on CPU/Vulkan plus a
Q8-quantized GGUF of the VLM, so the runner pins the torch backend and the vLLM
engine explicitly. ``$TORCHCELL_MINERU_PYTHON`` overrides the interpreter.

Model weights are fetched once, explicitly, with ``scripts/lit_ocr_batch.py
--fetch-models`` (or ``fetch_models()``) into ``$DATA_ROOT/models/mineru/v4``; every
OCR run afterwards is offline. ``MINERU_HOME`` is ``$DATA_ROOT/torchcell-library/
_mineru_home``; the in-process parser writes nothing there (no config, no doclib
document library), and it is set so MinerU never reads or writes ``~/.mineru``.

A batch (:func:`ocr_pdfs`) parses every PDF in ONE runner process, so the models load
once; :func:`ocr_pdf` is a batch of one.
"""

import logging
import os
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from torchcell.literature.manifest import (
    OCR_PROVENANCE_SUFFIX,
    ProcessingRecord,
    sha256_file,
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

DEFAULT_MINERU_PYTHON = os.path.expanduser(
    "~/miniconda3/envs/torchcell-mineru/bin/python"
)
_RUNNER = Path(__file__).resolve().parent / "_run_mineru.py"

Tier = Literal["flash", "basic", "standard", "advanced"]
Method = Literal["auto", "txt", "ocr"]

#: The parse tier when none is given: the local layout model, the PDF's own text layer
#: for born-digital text, and MinerU2.5-Pro for tables, formulas and scanned pages.
#: Measured against ``advanced`` (VLM reads every block) by
#: ``experiments/database/scripts/mineru4_vs_276_comparison.py``: the same table
#: numbers kept, and the source's characters kept (``advanced`` rewrites the micro
#: sign U+00B5 as Greek mu U+03BC).
DEFAULT_TIER: Tier = "standard"

#: Line prefix of the per-PDF report ``_run_mineru.py`` prints.
JOB_PREFIX = "TORCHCELL_OCR_JOB="


class PdfNotFoundError(FileNotFoundError):
    """The PDF handed to :func:`ocr_pdf` is not a file."""


class MissingPaperPdfError(FileNotFoundError):
    """An artifact directory handed to :func:`ocr_artifact` has no ``paper.pdf``."""


class RunnerReportError(RuntimeError):
    """The runner did not report exactly one result for every PDF it was given."""


class MissingDataRootError(RuntimeError):
    """``DATA_ROOT`` is unset, so MinerU's home and model directory are unknown."""


class OcrFailedError(RuntimeError):
    """At least one PDF of a batch failed; the others were OCR'd and recorded."""


class ModelRecord(BaseModel):
    """One MinerU model repository and the commits its local files came from."""

    model_config = ConfigDict(extra="forbid")

    name: str
    repo: str
    revisions: list[str]


class RunnerJob(BaseModel):
    """What ``_run_mineru.py`` reports for one PDF (one ``TORCHCELL_OCR_JOB`` line)."""

    model_config = ConfigDict(extra="forbid")

    pdf: str
    images_dir: str
    status: Literal["ok", "failed"]
    error: str | None = None
    parse_mode: str | None
    seconds: float
    models: list[ModelRecord]
    versions: dict[str, str]
    tier: str
    effort: str
    method: str
    image_analysis: bool
    small_backend: str
    vlm_engine: str | None
    table_device: str
    dpi_default: int
    dpi: int
    max_render_edge_px: int


class OcrFailure(BaseModel):
    """One PDF a batch could not OCR, with the runner's error."""

    pdf: Path
    error: str


class OcrBatchResult(BaseModel):
    """Outcome of :func:`ocr_pdfs`: the markdown written and the PDFs that failed.

    ``reports`` holds the runner's report for every PDF, in batch order (per-PDF
    seconds; the first PDF's include loading the models).
    """

    markdown: list[Path]
    failed: list[OcrFailure]
    reports: list[RunnerJob] = []


def _mineru_python() -> str:
    return os.environ.get("TORCHCELL_MINERU_PYTHON", DEFAULT_MINERU_PYTHON)


def mineru_dirs() -> dict[str, str]:
    """MinerU's directories, all derived from ``$DATA_ROOT``.

    ``MINERU_HOME`` (config, logs, doclib) under the mirror's service directory
    ``_mineru_home``; model weights, the HuggingFace cache and vLLM/Triton compile
    caches under ``$DATA_ROOT/models/mineru``, outside the mirror so the weekly
    mirror backup does not copy gigabytes of re-downloadable weights. An explicit
    ``$HF_HOME`` is kept.
    """
    data_root = os.environ.get("DATA_ROOT")
    if not data_root:
        raise MissingDataRootError("set DATA_ROOT: MinerU's directories derive from it")
    root = Path(data_root)
    models = root / "models" / "mineru"
    return {
        "MINERU_HOME": str(root / "torchcell-library" / "_mineru_home"),
        "MINERU_MODEL_BASE_DIR": str(models / "v4"),
        "HF_HOME": os.environ.get("HF_HOME") or str(models / "hf_cache"),
        "VLLM_CACHE_ROOT": str(models / "cache" / "vllm"),
        "TRITON_CACHE_DIR": str(models / "cache" / "triton"),
    }


def _resolve_dpi(dpi: int | None) -> int:
    """DPI to rasterize at: explicit arg, else $TORCHCELL_MINERU_DPI, else 0.

    0 means "leave MinerU's default" (docvortex's 200). Page images are also capped
    at a 3500 px long edge, which bounds the effective DPI of a large page.
    """
    if dpi is not None:
        return dpi
    return int(os.environ.get("TORCHCELL_MINERU_DPI", "0"))


def images_dir_for(pdf_path: Path) -> str:
    """Figures directory for one PDF, relative to the PDF's directory.

    ``paper.pdf`` keeps the flat ``images/`` every mirrored key already has. Any other
    PDF gets ``images/<stem>/``: all of a key's ``si/si*.pdf`` write into ``si/``, and a
    key root can hold other PDFs beside ``paper.pdf`` (Costanzo 2016's ``SOM.pdf``,
    Lopez's ``thesis.pdf``), so a shared directory would hold only the last PDF's
    figures (issue #579). The runner replaces only the files directly in a PDF's own
    directory, so the paper's re-run never touches ``images/<stem>/``.
    """
    return "images" if pdf_path.name == "paper.pdf" else f"images/{pdf_path.stem}"


def natural_key(path: Path) -> list[int | str]:
    """Sort key that orders digit runs numerically: ``si2`` before ``si10``."""
    return [
        int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.name)
    ]


def ocr_provenance_path(md_path: Path) -> Path:
    """Where :func:`ocr_pdf` writes the processing record of ``<stem>.md``."""
    return md_path.with_name(f"{md_path.stem}{OCR_PROVENANCE_SUFFIX}")


def _runner_jobs(stdout: str) -> list[RunnerJob]:
    return [
        RunnerJob.model_validate_json(line[len(JOB_PREFIX) :])
        for line in stdout.splitlines()
        if line.startswith(JOB_PREFIX)
    ]


def _runner_env(device_mode: str | None) -> dict[str, str]:
    env = os.environ.copy()
    env.update(mineru_dirs())
    env["MINERU_DEVICE_MODE"] = device_mode or os.environ.get(
        "MINERU_DEVICE_MODE", "cuda"
    )
    return env


def _record(
    job: RunnerJob, pdf: Path, cmd: list[str], device_mode: str, processor: str
) -> ProcessingRecord:
    """The ProcessingRecord of one OCR'd PDF, from what the runner reported."""
    return ProcessingRecord(
        processor=processor,
        tool="mineru",
        version=job.versions["mineru"],
        params={
            "tier": job.tier,
            "effort": job.effort,
            "method": job.method,
            "parse_mode": job.parse_mode,
            "image_analysis": job.image_analysis,
            "small_backend": job.small_backend,
            "vlm_engine": job.vlm_engine,
            "table_device": job.table_device,
            "device_mode": device_mode,
            "models": [m.model_dump() for m in job.models],
            "package_versions": job.versions,
            "dpi_requested": int(cmd[cmd.index("--dpi") + 1]),
            "dpi_default": job.dpi_default,
            "dpi": job.dpi,
            "max_render_edge_px": job.max_render_edge_px,
            "images_dir": job.images_dir,
            "command": cmd,
        },
        input_sha256=[sha256_file(pdf)],
    )


def _command(
    jobs: Sequence[tuple[Path, Path | None]], tier: Tier, method: Method, dpi: int
) -> list[str]:
    """The runner command: ``--pdf`` writes beside the PDF, ``--pdf-out`` into a dir."""
    cmd = [_mineru_python(), str(_RUNNER)]
    for pdf, out_dir in jobs:
        if out_dir is None:
            cmd += ["--pdf", str(pdf), images_dir_for(pdf)]
        else:
            cmd += ["--pdf-out", str(pdf), str(out_dir), images_dir_for(pdf)]
    cmd += ["--tier", tier, "--method", method, "--dpi", str(dpi)]
    cmd += ["--small-backend", "torch", "--vlm-engine", "vllm"]
    return cmd


def _ocr_jobs(
    jobs: Sequence[tuple[Path, Path | None]],
    *,
    tier: Tier,
    method: Method,
    device_mode: str | None,
    dpi: int | None,
    timeout_per_pdf: int,
    processor: str,
) -> OcrBatchResult:
    """Run one MinerU process over ``(pdf, out_dir)`` jobs and record every ok PDF.

    ``out_dir`` None writes beside the PDF; otherwise ``<out_dir>/<stem>.md``, its
    figures under ``<out_dir>/<images_dir_for(pdf)>`` and its processing record.
    """
    for pdf, _ in jobs:
        if not pdf.is_file():
            raise PdfNotFoundError(f"PDF not found: {pdf}")
    dpi_requested = _resolve_dpi(dpi)
    env = _runner_env(device_mode)
    cmd = _command(jobs, tier, method, dpi_requested)
    log.info(
        "MinerU: OCR %d PDF(s), tier %s (device=%s)",
        len(jobs),
        tier,
        env["MINERU_DEVICE_MODE"],
    )
    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_per_pdf * len(jobs),
    )
    reported_jobs = _runner_jobs(proc.stdout)
    by_pdf = {Path(job.pdf): job for job in reported_jobs}
    markdown: list[Path] = []
    failed: list[OcrFailure] = []
    for pdf, out_dir in jobs:
        job = by_pdf.get(pdf.resolve())
        if job is None:
            continue
        if job.status == "failed":
            failed.append(OcrFailure(pdf=pdf, error=str(job.error)))
            continue
        md_path = (pdf.parent if out_dir is None else out_dir) / f"{pdf.stem}.md"
        record = _record(job, pdf, cmd, env["MINERU_DEVICE_MODE"], processor)
        ocr_provenance_path(md_path).write_text(record.model_dump_json(indent=2))
        log.info("MinerU: wrote %s (%d bytes)", md_path, md_path.stat().st_size)
        markdown.append(md_path)
    reported = [Path(job.pdf) for job in reported_jobs]
    expected = [pdf.resolve() for pdf, _ in jobs]
    if sorted(reported) != sorted(expected):
        raise RunnerReportError(
            f"MinerU runner (exit {proc.returncode}) reported {len(reported_jobs)} "
            f"result(s) for {len(jobs)} PDF(s):\n{proc.stderr[-2000:]}"
        )
    return OcrBatchResult(
        markdown=markdown,
        failed=failed,
        reports=[by_pdf[pdf.resolve()] for pdf, _ in jobs],
    )


def ocr_pdfs(
    pdf_paths: Sequence[str | Path],
    *,
    tier: Tier = DEFAULT_TIER,
    method: Method = "auto",
    device_mode: str | None = None,
    dpi: int | None = None,
    timeout_per_pdf: int = 3600,
) -> OcrBatchResult:
    """OCR many PDFs against ONE MinerU process (one model load), each to its markdown.

    Every PDF gets ``<stem>.md`` beside it, its figures in :func:`images_dir_for`, the
    content list and middle JSON, and ``<stem>_ocr_provenance.json``
    (:class:`~torchcell.literature.manifest.ProcessingRecord`: MinerU and engine
    versions, tier, resolved parse mode, model repos and their commits, DPI, the
    exact command and the PDF's sha256). A PDF that fails is listed in
    ``failed`` with the runner's error and the batch continues. All PDFs are checked
    to be files before MinerU starts (:class:`PdfNotFoundError`). A runner that
    crashes, or reports a PDF other than once, raises :class:`RunnerReportError`
    after the records of every PDF it did report are written.

    Args:
        pdf_paths: PDFs to OCR, in order.
        tier: MinerU parse tier (flash | basic | standard | advanced).
        method: MinerU parse mode (auto | txt | ocr); auto picks per document.
        device_mode: cuda | cpu; defaults to $MINERU_DEVICE_MODE or "cuda". The GPU
            is the first CUDA device visible to the child: set CUDA_VISIBLE_DEVICES.
        dpi: Page rasterization DPI; defaults to $TORCHCELL_MINERU_DPI or MinerU's
            200 (capped at a 3500 px long edge).
        timeout_per_pdf: Seconds per PDF; the subprocess timeout is this times the
            number of PDFs.
    """
    return _ocr_jobs(
        [(Path(p), None) for p in pdf_paths],
        tier=tier,
        method=method,
        device_mode=device_mode,
        dpi=dpi,
        timeout_per_pdf=timeout_per_pdf,
        processor="torchcell.literature.ocr.ocr_pdf",
    )


def ocr_pdfs_into(
    jobs: Sequence[tuple[Path, Path]],
    *,
    tier: Tier = DEFAULT_TIER,
    method: Method = "auto",
    device_mode: str | None = None,
    dpi: int | None = None,
    timeout_per_pdf: int = 3600,
) -> OcrBatchResult:
    """:func:`ocr_pdfs`, but each PDF's outputs go into its own directory.

    ``jobs`` pairs each PDF with the directory that receives ``<stem>.md``, the
    content list and middle JSON, ``<stem>_ocr_provenance.json`` (processor
    ``torchcell.literature.ocr.ocr_pdfs_into``) and the figures under
    ``<out_dir>/<images_dir_for(pdf)>``. Nothing is written beside the PDF, so a
    re-OCR at another MinerU version leaves the existing markdown's bytes alone
    (``ocr_backfill``).
    """
    return _ocr_jobs(
        jobs,
        tier=tier,
        method=method,
        device_mode=device_mode,
        dpi=dpi,
        timeout_per_pdf=timeout_per_pdf,
        processor="torchcell.literature.ocr.ocr_pdfs_into",
    )


def installed_mineru_version(timeout: int = 120) -> str:
    """The ``mineru`` version installed in the MinerU env (package metadata only).

    Reads ``importlib.metadata`` in the env's interpreter; MinerU itself is not
    imported, so no model, GPU or network is touched. A failing interpreter raises
    ``subprocess.CalledProcessError``.
    """
    cmd = [
        _mineru_python(),
        "-c",
        "from importlib.metadata import version; print(version('mineru'))",
    ]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout, check=True
    )
    return proc.stdout.strip()


def ocr_pdf(
    pdf_path: str | Path,
    *,
    tier: Tier = DEFAULT_TIER,
    method: Method = "auto",
    device_mode: str | None = None,
    dpi: int | None = None,
    timeout: int = 3600,
) -> Path:
    """OCR one PDF to markdown next to it (``<stem>.pdf`` -> ``<stem>.md``).

    A batch of one (:func:`ocr_pdfs`); raises :class:`OcrFailedError` with the
    runner's error when the PDF fails. Returns the markdown path.
    """
    result = ocr_pdfs(
        [pdf_path],
        tier=tier,
        method=method,
        device_mode=device_mode,
        dpi=dpi,
        timeout_per_pdf=timeout,
    )
    if result.failed:
        (failure,) = result.failed
        raise OcrFailedError(
            f"MinerU failed on {failure.pdf.name}:\n{failure.error[-2000:]}"
        )
    (md_path,) = result.markdown
    return md_path


def fetch_models(tier: Tier = DEFAULT_TIER, *, timeout: int = 7200) -> None:
    """Download the model weights ``tier`` needs into ``$DATA_ROOT/models/mineru/v4``.

    The one step that reaches the network (HuggingFace only): the runner is started
    with ``--fetch-models`` and no PDF. OCR runs are offline and fail on a model that
    is not on disk.
    """
    cmd = [_mineru_python(), str(_RUNNER), "--tier", tier, "--fetch-models"]
    proc = subprocess.run(
        cmd, env=_runner_env(None), capture_output=True, text=True, timeout=timeout
    )
    if proc.returncode != 0:
        raise RuntimeError(f"MinerU model fetch failed:\n{proc.stderr[-2000:]}")
    log.info("MinerU: models for tier %s ready", tier)


def ocr_artifact(artifact_dir: str | Path, **kwargs: Any) -> list[Path]:
    """OCR every PDF in an artifact directory: ``paper.pdf`` and each ``si/si*.pdf``.

    All of them run in one MinerU process (:func:`ocr_pdfs`), the SI PDFs in natural
    order (``si2`` before ``si10``). A directory with no ``paper.pdf`` raises
    :class:`MissingPaperPdfError` before any OCR: every artifact is captured with its
    article as ``paper.pdf`` (``ZoteroLibrary.download_artifact``), so its absence
    means a broken capture, not an SI-only paper. When any PDF fails, the others are
    still OCR'd and recorded and :class:`OcrFailedError` names every failure.

    Returns the list of markdown paths produced (``paper.md``, ``si/si1.md``,
    ``si/si2.md``...).
    """
    artifact_dir = Path(artifact_dir)
    paper = artifact_dir / "paper.pdf"
    if not paper.is_file():
        raise MissingPaperPdfError(f"no paper.pdf in artifact directory {artifact_dir}")
    pdfs = [paper]
    si_dir = artifact_dir / "si"
    if si_dir.is_dir():
        pdfs += sorted(si_dir.glob("si*.pdf"), key=natural_key)
    result = ocr_pdfs(pdfs, **kwargs)
    if result.failed:
        raise OcrFailedError(
            "MinerU failed on "
            + ", ".join(f.pdf.name for f in result.failed)
            + ":\n"
            + "\n".join(f.error[-2000:] for f in result.failed)
        )
    return result.markdown
