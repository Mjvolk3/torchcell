# tests/torchcell/literature/test_ocr.py
# [[tests.torchcell.literature.test_ocr]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/literature/test_ocr.py
"""The MinerU 4.x OCR driver with the subprocess faked: exact command lines and refusals.

Fixture: ``ocr.subprocess`` is replaced by a namespace whose ``run`` records every call
(the command list and its keyword arguments, including a snapshot of the ``env`` it was
handed) and returns a real ``subprocess.CompletedProcess``. For each ``--pdf PATH
IMAGES_DIR`` pair the fake writes ``<stem>.md`` next to the PDF (unless the PDF is
scripted to fail) and prints one ``TORCHCELL_OCR_JOB=<json>`` line, as the standalone
runner ``_run_mineru.py`` does. MinerU, its conda env, HuggingFace and the GPU are
never touched; the PDFs are small files in ``tmp_path``. Every MinerU and HF variable
is cleared first so the developer's shell cannot leak in, and ``DATA_ROOT`` points into
``tmp_path``.

Expected command, for ``<dir>/paper.pdf``::

    [<mineru python>, <ocr.py dir>/_run_mineru.py,
     --pdf <dir>/paper.pdf images,
     --tier standard, --method auto, --dpi 0,
     --small-backend torch, --vlm-engine vllm]

with one ``--pdf`` pair per PDF of a batch (``si/si1.pdf`` -> ``images/si1``, issue
#579), and ``env`` = the parent environment plus ``MINERU_HOME``
(``$DATA_ROOT/torchcell-library/_mineru_home``), ``MINERU_MODEL_BASE_DIR``
(``$DATA_ROOT/models/mineru/v4``), ``HF_HOME`` (``$HF_HOME``, else
``$DATA_ROOT/models/mineru/hf_cache``), ``VLLM_CACHE_ROOT`` and ``TRITON_CACHE_DIR``
(under ``$DATA_ROOT/models/mineru/cache``) and ``MINERU_DEVICE_MODE`` (argument, else
``$MINERU_DEVICE_MODE``, else ``cuda``); ``capture_output=True, text=True`` and a
timeout of 3600 s per PDF.

2026.11.30 (MinerU 4.2.3 port): the 2.7.6 ``backend``/``lang`` arguments are gone
(4.x has tiers and no language hint); a batch runs in one subprocess, a failed PDF is
reported and the rest are recorded; the record carries the tier, the resolved parse
mode, the model repos with their commits and the package versions the runner reported.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import torchcell.literature.ocr as ocr

RUNNER = str(Path(ocr.__file__).resolve().parent / "_run_mineru.py")
_MINERU_VARS = (
    "HF_HOME",
    "MINERU_DEVICE_MODE",
    "MINERU_HOME",
    "MINERU_MODEL_BASE_DIR",
    "TORCHCELL_MINERU_DPI",
    "TORCHCELL_MINERU_PYTHON",
    "VLLM_CACHE_ROOT",
    "TRITON_CACHE_DIR",
)
MODELS = [
    {
        "name": "MinerU-4_models_torch",
        "repo": "opendatalab/MinerU-4_models_torch",
        "revisions": ["5b0dc6a7012ecc77ab8db30fe9b899d61fbdc86e"],
    },
    {
        "name": "MinerU2.5-Pro-2605-1.2B",
        "repo": "opendatalab/MinerU2.5-Pro-2605-1.2B",
        "revisions": ["08aaea840498d49ce16247b6263196cf02814885"],
    },
]
VERSIONS = {
    "mineru": "4.2.3",
    "docvortex": "0.6.26",
    "mineru_vl_utils": "2.0.9",
    "vllm": "0.30.0",
    "torch": "2.13.0",
    "transformers": "5.24.1",
}


def _job(
    pdf: str, images_dir: str, cmd: list[str], error: str | None
) -> dict[str, Any]:
    """The JSON line the runner prints for one PDF of ``cmd``."""
    tier = cmd[cmd.index("--tier") + 1]
    dpi = int(cmd[cmd.index("--dpi") + 1])
    return {
        "pdf": str(Path(pdf).resolve()),
        "images_dir": images_dir,
        "status": "failed" if error else "ok",
        "error": error,
        "parse_mode": None if error else "txt",
        "seconds": 1.5,
        "models": MODELS,
        "versions": VERSIONS,
        "tier": tier,
        "effort": {"standard": "high", "advanced": "xhigh"}.get(tier, "medium"),
        "method": cmd[cmd.index("--method") + 1],
        "image_analysis": False,
        "small_backend": "torch",
        "vlm_engine": "vllm",
        "table_device": "cpu",
        "dpi_default": 200,
        "dpi": dpi or 200,
        "max_render_edge_px": 3500,
    }


def _pairs(cmd: list[str]) -> list[tuple[str, str]]:
    return [(cmd[i + 1], cmd[i + 2]) for i, arg in enumerate(cmd) if arg == "--pdf"]


def _outs(cmd: list[str]) -> list[tuple[str, str, str]]:
    """The ``--pdf-out PDF OUT_DIR IMAGES_DIR`` triples of ``cmd``."""
    return [
        (cmd[i + 1], cmd[i + 2], cmd[i + 3])
        for i, arg in enumerate(cmd)
        if arg == "--pdf-out"
    ]


class _FakeRun:
    """Records each ``subprocess.run`` call and plays back the runner's report.

    ``errors`` maps a PDF name to the error the runner reports for it (no markdown is
    written); every other PDF succeeds and gets ``<stem>.md`` with ``markdown``.
    ``drop`` names PDFs the runner never reports (a crash), and ``returncode`` and
    ``stderr`` are what the process exits with.
    """

    def __init__(
        self,
        errors: dict[str, str] | None = None,
        markdown: str = "# Title\nabc",
        drop: tuple[str, ...] = (),
        returncode: int | None = None,
        stderr: str = "",
    ) -> None:
        self.errors = errors or {}
        self.markdown = markdown
        self.drop = drop
        self.returncode = returncode
        self.stderr = stderr
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(
        self, cmd: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        kwargs = {**kwargs, "env": dict(kwargs["env"])}
        self.calls.append((list(cmd), kwargs))
        lines = ["[mineru] noise on stdout"]
        jobs = [(pdf, str(Path(pdf).parent), images) for pdf, images in _pairs(cmd)]
        for pdf, out_dir, images_dir in jobs + _outs(cmd):
            name = Path(pdf).name
            if name in self.drop:
                continue
            error = self.errors.get(name)
            if error is None:
                Path(out_dir).mkdir(parents=True, exist_ok=True)
                (Path(out_dir) / f"{Path(pdf).stem}.md").write_text(self.markdown)
            lines.append(ocr.JOB_PREFIX + json.dumps(_job(pdf, images_dir, cmd, error)))
        code = (
            self.returncode if self.returncode is not None else int(bool(self.errors))
        )
        return subprocess.CompletedProcess(
            cmd, code, stdout="\n".join(lines) + "\n", stderr=self.stderr
        )


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in _MINERU_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data-root"))


def _install(monkeypatch: pytest.MonkeyPatch, fake: Any) -> Any:
    monkeypatch.setattr(ocr, "subprocess", SimpleNamespace(run=fake))
    return fake


def _pdf(directory: Path, name: str = "paper.pdf") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(b"%PDF-1.4\n" + name.encode())
    return path


def _tail(
    *pairs: tuple[Path, str],
    tier: str = "standard",
    method: str = "auto",
    dpi: str = "0",
) -> list[str]:
    cmd = [RUNNER]
    for pdf, images in pairs:
        cmd += ["--pdf", str(pdf), images]
    return cmd + [
        "--tier",
        tier,
        "--method",
        method,
        "--dpi",
        dpi,
        "--small-backend",
        "torch",
        "--vlm-engine",
        "vllm",
    ]


# ------------------------------------------------------------------ ocr_pdf


def test_default_call_is_the_exact_command_env_and_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No arguments and no MinerU variables: the default interpreter, tier standard,
    method auto, DPI "0", device cuda, every MinerU directory derived from DATA_ROOT,
    one hour timeout. The parent environment is copied, not mutated: a marker variable
    reaches the child and ``MINERU_HOME`` never appears in ``os.environ``.
    """
    fake = _install(monkeypatch, _FakeRun())
    monkeypatch.setenv("TC_OCR_MARKER", "kept")
    pdf = _pdf(tmp_path / "ck")

    md = ocr.ocr_pdf(pdf)

    assert md == tmp_path / "ck" / "paper.md"
    ((cmd, kwargs),) = fake.calls
    assert cmd == [ocr.DEFAULT_MINERU_PYTHON, *_tail((pdf, "images"))]
    assert ocr.DEFAULT_MINERU_PYTHON == os.path.expanduser(
        "~/miniconda3/envs/torchcell-mineru/bin/python"
    )
    env = kwargs.pop("env")
    assert kwargs == {"capture_output": True, "text": True, "timeout": 3600}
    root = f"{tmp_path}/data-root"
    assert {k: env[k] for k in _MINERU_VARS if k in env} == {
        "HF_HOME": f"{root}/models/mineru/hf_cache",
        "MINERU_DEVICE_MODE": "cuda",
        "MINERU_HOME": f"{root}/torchcell-library/_mineru_home",
        "MINERU_MODEL_BASE_DIR": f"{root}/models/mineru/v4",
        "VLLM_CACHE_ROOT": f"{root}/models/mineru/cache/vllm",
        "TRITON_CACHE_DIR": f"{root}/models/mineru/cache/triton",
    }
    assert env["TC_OCR_MARKER"] == "kept"
    assert "MINERU_HOME" not in os.environ
    assert "HF_HOME" not in os.environ


def test_arguments_reach_the_command_line_and_beat_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Every keyword lands in its flag. An explicit ``dpi=0`` beats
    ``$TORCHCELL_MINERU_DPI=275`` (``is not None``, not truthiness), and
    ``device_mode="cpu"`` beats ``$MINERU_DEVICE_MODE=cuda:1``.
    """
    fake = _install(monkeypatch, _FakeRun())
    monkeypatch.setenv("TORCHCELL_MINERU_PYTHON", "/opt/mineru/bin/python")
    monkeypatch.setenv("TORCHCELL_MINERU_DPI", "275")
    monkeypatch.setenv("MINERU_DEVICE_MODE", "cuda:1")
    pdf = _pdf(tmp_path / "ck", "si1.pdf")

    ocr.ocr_pdf(
        str(pdf), tier="advanced", method="ocr", device_mode="cpu", dpi=0, timeout=60
    )

    ((cmd, kwargs),) = fake.calls
    assert cmd == [
        "/opt/mineru/bin/python",
        *_tail((pdf, "images/si1"), tier="advanced", method="ocr"),
    ]
    assert kwargs["timeout"] == 60
    assert kwargs["env"]["MINERU_DEVICE_MODE"] == "cpu"


def test_environment_defaults_apply_when_arguments_are_omitted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``$TORCHCELL_MINERU_DPI=350`` gives ``--dpi 350``; ``$MINERU_DEVICE_MODE=cpu``
    gives device cpu; an explicit ``$HF_HOME`` wins over the DATA_ROOT derivation.
    """
    fake = _install(monkeypatch, _FakeRun())
    monkeypatch.setenv("TORCHCELL_MINERU_DPI", "350")
    monkeypatch.setenv("MINERU_DEVICE_MODE", "cpu")
    monkeypatch.setenv("HF_HOME", "/models/hf")
    pdf = _pdf(tmp_path / "ck")

    assert ocr.ocr_pdf(pdf) == tmp_path / "ck" / "paper.md"

    ((cmd, kwargs),) = fake.calls
    assert cmd[cmd.index("--dpi") + 1] == "350"
    assert kwargs["env"]["MINERU_DEVICE_MODE"] == "cpu"
    assert kwargs["env"]["HF_HOME"] == "/models/hf"


@pytest.mark.parametrize(
    ("hf_home", "expected"),
    [("/models/hf", "/models/hf"), ("", "/d/models/mineru/hf_cache")],
)
def test_mineru_dirs_keep_an_explicit_hf_home(
    monkeypatch: pytest.MonkeyPatch, hf_home: str, expected: str
) -> None:
    """An empty ``$HF_HOME`` counts as unset; ``/d/`` loses its trailing slash."""
    monkeypatch.setenv("HF_HOME", hf_home)
    monkeypatch.setenv("DATA_ROOT", "/d/")
    assert ocr.mineru_dirs() == {
        "MINERU_HOME": "/d/torchcell-library/_mineru_home",
        "MINERU_MODEL_BASE_DIR": "/d/models/mineru/v4",
        "HF_HOME": expected,
        "VLLM_CACHE_ROOT": "/d/models/mineru/cache/vllm",
        "TRITON_CACHE_DIR": "/d/models/mineru/cache/triton",
    }


def test_without_data_root_nothing_starts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _install(monkeypatch, _FakeRun())
    monkeypatch.delenv("DATA_ROOT")
    with pytest.raises(ocr.MissingDataRootError) as refused:
        ocr.ocr_pdf(_pdf(tmp_path / "ck"))
    assert str(refused.value) == "set DATA_ROOT: MinerU's directories derive from it"
    assert fake.calls == []


def test_a_failed_pdf_raises_with_the_last_2000_characters_of_its_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The runner reports 1000 "A" then 2000 "B": the message keeps only the B tail,
    and no processing record is written.
    """
    _install(monkeypatch, _FakeRun(errors={"paper.pdf": "A" * 1000 + "B" * 2000}))
    pdf = _pdf(tmp_path / "ck")
    with pytest.raises(ocr.OcrFailedError) as refused:
        ocr.ocr_pdf(pdf)
    assert str(refused.value) == "MinerU failed on paper.pdf:\n" + "B" * 2000
    assert sorted(p.name for p in pdf.parent.iterdir()) == ["paper.pdf"]


def test_a_missing_pdf_is_refused_before_the_subprocess(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A path that is not a file (absent, or a directory) raises ``PdfNotFoundError``
    naming it, and MinerU's interpreter is never started, even when it is the second
    PDF of a batch.
    """
    fake = _install(monkeypatch, _FakeRun())
    absent = tmp_path / "ck" / "absent.pdf"
    with pytest.raises(ocr.PdfNotFoundError) as refused:
        ocr.ocr_pdf(absent)
    assert str(refused.value) == f"PDF not found: {absent}"
    directory = tmp_path / "ck" / "dir.pdf"
    directory.mkdir(parents=True)
    with pytest.raises(ocr.PdfNotFoundError) as refused:
        ocr.ocr_pdfs([_pdf(tmp_path / "ck"), directory])
    assert str(refused.value) == f"PDF not found: {directory}"
    assert fake.calls == []


def test_a_runner_that_reports_nothing_is_refused_with_its_stderr(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The runner exits 4 before parsing (no job line): a ``RunnerReportError`` with
    the exit code, the counts and the stderr tail; no record is written.
    """
    _install(
        monkeypatch,
        _FakeRun(drop=("paper.pdf",), returncode=4, stderr="ERROR: set MINERU_HOME\n"),
    )
    pdf = _pdf(tmp_path / "ck")
    with pytest.raises(ocr.RunnerReportError) as refused:
        ocr.ocr_pdf(pdf)
    assert str(refused.value) == (
        "MinerU runner (exit 4) reported 0 result(s) for 1 PDF(s):\n"
        "ERROR: set MINERU_HOME\n"
    )
    assert not (pdf.parent / "paper_ocr_provenance.json").exists()


def test_a_non_integer_dpi_variable_refuses_before_the_subprocess(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _install(monkeypatch, _FakeRun())
    monkeypatch.setenv("TORCHCELL_MINERU_DPI", "350dpi")
    with pytest.raises(ValueError) as refused:
        ocr.ocr_pdf(_pdf(tmp_path / "ck"))
    assert str(refused.value) == "invalid literal for int() with base 10: '350dpi'"
    assert fake.calls == []


def test_a_timeout_propagates_unwrapped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A hung MinerU is not turned into a skip or a RuntimeError: the
    ``TimeoutExpired`` from ``subprocess.run`` reaches the caller with its timeout.
    """

    def hang(cmd: list[str], **kwargs: Any) -> None:
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(ocr, "subprocess", SimpleNamespace(run=hang))
    with pytest.raises(subprocess.TimeoutExpired) as expired:
        ocr.ocr_pdf(_pdf(tmp_path / "ck"), timeout=5)
    assert expired.value.timeout == 5


def test_log_lines_name_the_batch_and_the_markdown_size(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The markdown is "# Title", a newline, "abc": 7 + 1 + 3 = 11 bytes."""
    _install(monkeypatch, _FakeRun(markdown="# Title\nabc"))
    pdf = _pdf(tmp_path / "ck")
    with caplog.at_level(logging.INFO, logger=ocr.log.name):
        ocr.ocr_pdf(pdf, device_mode="cpu")
    assert [r.getMessage() for r in caplog.records if r.name == ocr.log.name] == [
        "MinerU: OCR 1 PDF(s), tier standard (device=cpu)",
        f"MinerU: wrote {tmp_path}/ck/paper.md (11 bytes)",
    ]


def test_each_ocr_writes_its_processing_record_beside_the_markdown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """CLAUDE.md's provenance rule: every OCR artifact records the MinerU version, the
    arguments and the resolution. ``si/si2.pdf`` at ``dpi=350`` writes
    ``si/si2_ocr_provenance.json``, the whole ``ProcessingRecord`` asserted: version
    4.2.3, tier, effort, the parse mode the runner resolved, the model repos and their
    commits, the package versions, the requested and effective DPI with the default
    and the edge cap, the figures directory ``images/si2``, the exact command list and
    the sha256 of the fixture PDF bytes. With ``dpi`` omitted the requested DPI is 0
    and the recorded effective DPI is the runner's 200.
    """
    fake = _install(monkeypatch, _FakeRun())
    pdf = _pdf(tmp_path / "ck" / "si", "si2.pdf")

    assert ocr.ocr_pdf(pdf, dpi=350, device_mode="cpu") == pdf.with_suffix(".md")

    assert sorted(p.name for p in pdf.parent.iterdir()) == [
        "si2.md",
        "si2.pdf",
        "si2_ocr_provenance.json",
    ]
    ((cmd, _),) = fake.calls
    record = json.loads((pdf.parent / "si2_ocr_provenance.json").read_text())
    assert record == {
        "processor": "torchcell.literature.ocr.ocr_pdf",
        "tool": "mineru",
        "version": "4.2.3",
        "params": {
            "tier": "standard",
            "effort": "high",
            "method": "auto",
            "parse_mode": "txt",
            "image_analysis": False,
            "small_backend": "torch",
            "vlm_engine": "vllm",
            "table_device": "cpu",
            "device_mode": "cpu",
            "models": MODELS,
            "package_versions": VERSIONS,
            "dpi_requested": 350,
            "dpi_default": 200,
            "dpi": 350,
            "max_render_edge_px": 3500,
            "images_dir": "images/si2",
            "command": [
                ocr.DEFAULT_MINERU_PYTHON,
                *_tail((pdf, "images/si2"), dpi="350"),
            ],
        },
        "input_sha256": [hashlib.sha256(b"%PDF-1.4\nsi2.pdf").hexdigest()],
    }
    assert cmd == record["params"]["command"]

    ocr.ocr_pdf(_pdf(tmp_path / "ck"))
    paper_record = json.loads(
        (tmp_path / "ck" / "paper_ocr_provenance.json").read_text()
    )
    assert (paper_record["params"]["dpi_requested"], paper_record["params"]["dpi"]) == (
        0,
        200,
    )
    assert paper_record["params"]["images_dir"] == "images"


def test_the_processor_named_by_mormino_2022_resolves_to_ocr_pdf() -> None:
    """Mormino 2022's OCR ``ProcessingRecord`` names the function that OCRs one PDF,
    ``torchcell.literature.ocr.ocr_pdf``, and that dotted path resolves to it.
    """
    import torchcell.datasets.scerevisiae.mormino2022 as mormino

    source = Path(mormino.__file__).read_text()
    (processor,) = re.findall(
        r'processor="(torchcell\.literature\.ocr\.[^"]+)"', source
    )
    assert processor == "torchcell.literature.ocr.ocr_pdf"
    module_name, _, attribute = processor.rpartition(".")
    assert getattr(importlib.import_module(module_name), attribute) is ocr.ocr_pdf


# ----------------------------------------------------------------- ocr_pdfs


def test_a_batch_is_one_subprocess_and_a_failure_does_not_stop_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Three PDFs, the middle one fails: one subprocess with three ``--pdf`` pairs and
    a timeout of three hours; the first and last get their markdown and record, the
    middle is listed in ``failed`` with its error and gets neither; ``reports`` holds
    the runner's three reports in batch order.
    """
    fake = _install(monkeypatch, _FakeRun(errors={"b.pdf": "CUDA error"}))
    a, b, c = (_pdf(tmp_path / "ck", n) for n in ("a.pdf", "b.pdf", "c.pdf"))

    result = ocr.ocr_pdfs([a, b, c])

    ((cmd, kwargs),) = fake.calls
    assert cmd == [
        ocr.DEFAULT_MINERU_PYTHON,
        *_tail((a, "images/a"), (b, "images/b"), (c, "images/c")),
    ]
    assert kwargs["timeout"] == 3 * 3600
    assert result == ocr.OcrBatchResult(
        markdown=[a.with_suffix(".md"), c.with_suffix(".md")],
        failed=[ocr.OcrFailure(pdf=b, error="CUDA error")],
        reports=[
            ocr.RunnerJob.model_validate(_job(str(p), f"images/{p.stem}", cmd, e))
            for p, e in ((a, None), (b, "CUDA error"), (c, None))
        ],
    )
    assert sorted(p.name for p in (tmp_path / "ck").iterdir()) == [
        "a.md",
        "a.pdf",
        "a_ocr_provenance.json",
        "b.pdf",
        "c.md",
        "c.pdf",
        "c_ocr_provenance.json",
    ]


def test_a_runner_crash_mid_batch_keeps_the_records_it_reported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The runner reports ``a`` then dies (exit -6) before ``b``: ``a``'s record is
    written, then ``RunnerReportError`` names the counts and the stderr tail.
    """
    _install(
        monkeypatch, _FakeRun(drop=("b.pdf",), returncode=-6, stderr="core dumped\n")
    )
    a, b = _pdf(tmp_path / "ck", "a.pdf"), _pdf(tmp_path / "ck", "b.pdf")
    with pytest.raises(ocr.RunnerReportError) as refused:
        ocr.ocr_pdfs([a, b])
    assert str(refused.value) == (
        "MinerU runner (exit -6) reported 1 result(s) for 2 PDF(s):\ncore dumped\n"
    )
    assert (tmp_path / "ck" / "a_ocr_provenance.json").is_file()
    assert not (tmp_path / "ck" / "b_ocr_provenance.json").exists()


# ------------------------------------------------------------ ocr_pdfs_into


def test_ocr_pdfs_into_writes_only_into_the_given_directories(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``paper.pdf`` and ``si/si1.pdf`` into ``ocr/v/`` and ``ocr/v/si/``: one
    subprocess with two ``--pdf-out PDF OUT_DIR IMAGES_DIR`` triples (the figures
    directory still chosen by ``images_dir_for``), each markdown and its processing
    record (processor ``ocr_pdfs_into``, the PDF's sha256) in its own directory, and
    the files beside the PDFs untouched: the old ``paper.md`` keeps its bytes.
    """
    fake = _install(monkeypatch, _FakeRun(markdown="# new"))
    key = tmp_path / "ck"
    paper, si1 = _pdf(key), _pdf(key / "si", "si1.pdf")
    (key / "paper.md").write_text("# old")
    out, si_out = key / "ocr" / "v", key / "ocr" / "v" / "si"

    result = ocr.ocr_pdfs_into([(paper, out), (si1, si_out)])

    ((cmd, kwargs),) = fake.calls
    assert cmd[:10] == [
        ocr.DEFAULT_MINERU_PYTHON,
        RUNNER,
        "--pdf-out",
        str(paper),
        str(out),
        "images",
        "--pdf-out",
        str(si1),
        str(si_out),
        "images/si1",
    ]
    assert cmd[10:] == _tail()[1:]
    assert kwargs["timeout"] == 2 * 3600
    assert result.markdown == [out / "paper.md", si_out / "si1.md"]
    assert result.failed == []
    assert (key / "paper.md").read_text() == "# old"
    assert sorted(p.name for p in key.iterdir()) == [
        "ocr",
        "paper.md",
        "paper.pdf",
        "si",
    ]
    assert sorted(p.name for p in (key / "si").iterdir()) == ["si1.pdf"]
    record = json.loads((si_out / "si1_ocr_provenance.json").read_text())
    assert record["processor"] == "torchcell.literature.ocr.ocr_pdfs_into"
    assert record["version"] == "4.2.3"
    assert record["params"]["images_dir"] == "images/si1"
    assert record["params"]["command"] == cmd
    assert record["input_sha256"] == [hashlib.sha256(b"%PDF-1.4\nsi1.pdf").hexdigest()]
    assert json.loads((out / "paper_ocr_provenance.json").read_text())["processor"] == (
        "torchcell.literature.ocr.ocr_pdfs_into"
    )


def test_the_processor_named_by_ocr_pdfs_into_resolves() -> None:
    """The processor string the versioned records carry names a real function."""
    module_name, _, attribute = "torchcell.literature.ocr.ocr_pdfs_into".rpartition(".")
    assert getattr(importlib.import_module(module_name), attribute) is ocr.ocr_pdfs_into


def test_installed_mineru_version_reads_package_metadata_in_the_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One subprocess on the MinerU interpreter reading ``importlib.metadata`` (MinerU
    is never imported), checked, and its stdout stripped.
    """
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0, stdout="4.2.3\n", stderr="")

    monkeypatch.setattr(ocr, "subprocess", SimpleNamespace(run=run))
    monkeypatch.setenv("TORCHCELL_MINERU_PYTHON", "/opt/mineru/bin/python")

    assert ocr.installed_mineru_version() == "4.2.3"
    assert calls == [
        (
            [
                "/opt/mineru/bin/python",
                "-c",
                "from importlib.metadata import version; print(version('mineru'))",
            ],
            {"capture_output": True, "text": True, "timeout": 120, "check": True},
        )
    ]


# ------------------------------------------------------------- fetch_models


def test_fetch_models_runs_the_runner_with_no_pdf(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``--tier advanced --fetch-models`` and nothing else, under the same MinerU
    directories; a non-zero exit raises with the stderr tail.
    """
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(
            cmd, len(calls) - 1, stdout="", stderr="no net"
        )

    _install(monkeypatch, run)
    ocr.fetch_models("advanced")
    ((cmd, kwargs),) = calls
    assert cmd == [
        ocr.DEFAULT_MINERU_PYTHON,
        RUNNER,
        "--tier",
        "advanced",
        "--fetch-models",
    ]
    assert kwargs["timeout"] == 7200
    assert (
        kwargs["env"]["MINERU_MODEL_BASE_DIR"]
        == f"{tmp_path}/data-root/models/mineru/v4"
    )
    with pytest.raises(RuntimeError) as refused:
        ocr.fetch_models()
    assert str(refused.value) == "MinerU model fetch failed:\nno net"
    assert calls[1][0][-2:] == ["standard", "--fetch-models"]


# ------------------------------------------------------------- ocr_artifact


def _artifact(root: Path) -> Path:
    """paper.pdf, five SI-shaped files and three decoys."""
    _pdf(root, "paper.pdf")
    for name in ("si1.pdf", "si2.pdf", "si10.pdf", "table.pdf", "SI3.pdf"):
        _pdf(root / "si", name)
    _pdf(root / "si" / "nested", "si4.pdf")
    _pdf(root, "si5.pdf")  # top-level si file: not under si/
    (root / "si" / "si6.md").write_text("not a pdf")
    return root


def test_ocr_artifact_runs_paper_then_si_pdfs_in_one_batch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One subprocess: the paper, then the SI files in natural order, ``si1``,
    ``si2``, ``si10``, each with its own figures directory. The glob is
    case-sensitive and not recursive (``SI3.pdf``, ``nested/si4.pdf``, ``table.pdf``
    and the top-level ``si5.pdf`` are skipped), and the keywords reach the call.
    """
    fake = _install(monkeypatch, _FakeRun())
    root = _artifact(tmp_path / "ck")
    si = root / "si"

    produced = ocr.ocr_artifact(root, dpi=350, tier="advanced")

    assert produced == [root / "paper.md", si / "si1.md", si / "si2.md", si / "si10.md"]
    ((cmd, _),) = fake.calls
    assert cmd == [
        ocr.DEFAULT_MINERU_PYTHON,
        *_tail(
            (root / "paper.pdf", "images"),
            (si / "si1.pdf", "images/si1"),
            (si / "si2.pdf", "images/si2"),
            (si / "si10.pdf", "images/si10"),
            tier="advanced",
            dpi="350",
        ),
    ]


def test_ocr_artifact_without_a_paper_refuses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A directory with no ``paper.pdf`` raises ``MissingPaperPdfError`` naming it,
    before any OCR: an SI-only artifact does not OCR its SI, and an empty directory (or
    one whose ``si`` is a file) does not return ``[]``. The only caller,
    ``capture.capture_by_doi``, downloads the article as ``paper.pdf`` first, so a
    missing one is a broken capture.
    """
    fake = _install(monkeypatch, _FakeRun())
    si_only = tmp_path / "si-only"
    _pdf(si_only / "si", "si1.pdf")
    with pytest.raises(ocr.MissingPaperPdfError) as refused:
        ocr.ocr_artifact(si_only)
    assert str(refused.value) == f"no paper.pdf in artifact directory {si_only}"

    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "si").write_text("a file, not a directory")
    with pytest.raises(ocr.MissingPaperPdfError) as refused:
        ocr.ocr_artifact(empty)
    assert str(refused.value) == f"no paper.pdf in artifact directory {empty}"
    assert fake.calls == []
    assert not (si_only / "si" / "si1.md").exists()


def test_ocr_artifact_records_the_rest_and_raises_on_a_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """si1 fails: the paper, si2 and si10 are OCR'd and recorded, then
    ``OcrFailedError`` names si1 and its error.
    """
    _install(monkeypatch, _FakeRun(errors={"si1.pdf": "boom"}))
    root = _artifact(tmp_path / "ck")
    with pytest.raises(ocr.OcrFailedError) as refused:
        ocr.ocr_artifact(root)
    assert str(refused.value) == "MinerU failed on si1.pdf:\nboom"
    assert (root / "paper.md").read_text() == "# Title\nabc"
    for stem in ("paper", "si/si2", "si/si10"):
        assert (root / f"{stem}_ocr_provenance.json").is_file()
    assert not (root / "si" / "si1_ocr_provenance.json").exists()
