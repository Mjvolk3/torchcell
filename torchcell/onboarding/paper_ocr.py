# torchcell/onboarding/paper_ocr.py
# [[torchcell.onboarding.paper_ocr]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/onboarding/paper_ocr.py
# Test file: tests/torchcell/onboarding/test_paper_ocr.py
"""Get a candidate's paper into the mirror with OCR text, when a GPU is free.

The mirror stage calls :func:`ensure_mirrored` before its check: a paper already
captured is left alone; otherwise the first GPU whose memory is nearly unused
runs the capture and MinerU OCR, one paper at a time across every pipeline
process (a file lock), and a candidate with no free GPU simply waits for the
next cycle. :func:`ocr_pdfs` runs MinerU over any list of PDFs the same way.

Every OCR run writes ``<stem>_ocr_provenance.json`` beside its markdown with the
MinerU version, DPI, arguments and the PDF's sha256
(:func:`torchcell.literature.ocr.ocr_pdf`); :func:`mineru_version` reports the
version of the environment a run would use.
"""

import fcntl
import os
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from torchcell.literature.capture import capture_by_doi
from torchcell.literature.ocr import _mineru_python, ocr_pdf
from torchcell.literature.zotero import ZoteroLibrary
from torchcell.onboarding.config import OcrConfig
from torchcell.onboarding.state import Candidate, state_root

LOCK_FILENAME = "ocr.lock"
GPU_QUERY = [
    "nvidia-smi",
    "--query-gpu=index,memory.used",
    "--format=csv,noheader,nounits",
]


def free_gpus(table: str, max_used_mib: int) -> list[int]:
    """GPU indices whose used memory is at most ``max_used_mib``.

    ``table`` is ``nvidia-smi --query-gpu=index,memory.used`` output in
    ``csv,noheader,nounits`` form, one ``index, mib`` line per card.
    """
    free = []
    for line in table.strip().splitlines():
        index, used = (int(x) for x in line.split(","))
        if used <= max_used_mib:
            free.append(index)
    return free


def query_gpus() -> str:
    """The current ``index, memory.used`` table from ``nvidia-smi``."""
    return subprocess.run(GPU_QUERY, capture_output=True, text=True, check=True).stdout


def pick_gpu(config: OcrConfig, query: Callable[[], str] = query_gpus) -> int | None:
    """The first free GPU among the allowed ones, or None."""
    free = free_gpus(query(), config.gpu_max_used_mib)
    allowed = [g for g in free if config.gpus is None or g in config.gpus]
    return allowed[0] if allowed else None


@contextmanager
def ocr_lock() -> Iterator[None]:
    """Hold the one OCR slot shared by every pipeline process on this machine."""
    path = state_root() / LOCK_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


@contextmanager
def on_gpu(gpu: int, config: OcrConfig) -> Iterator[None]:
    """Point MinerU subprocesses at one GPU and at the configured environment."""
    saved = {
        k: os.environ.get(k)
        for k in ("CUDA_VISIBLE_DEVICES", "TORCHCELL_MINERU_PYTHON")
    }
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    if config.mineru_python:
        os.environ["TORCHCELL_MINERU_PYTHON"] = config.mineru_python
    yield
    for key, value in saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def mineru_version(config: OcrConfig) -> str:
    """The MinerU version of the environment an OCR run would use."""
    python = config.mineru_python or _mineru_python()
    return subprocess.run(
        [python, "-c", "from mineru.version import __version__ as v; print(v)"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def ensure_mirrored(
    candidate: Candidate,
    config: OcrConfig,
    *,
    mirrored: Callable[[], set[str]],
    library: Callable[[], ZoteroLibrary] = ZoteroLibrary.from_env,
    capture: Callable[..., Path] = capture_by_doi,
    query: Callable[[], str] = query_gpus,
) -> str:
    """Capture and OCR the candidate's paper unless it is already mirrored.

    Returns what happened, for the stage record. A capture error is returned as
    text, not raised: one unreadable PDF must not stop the other candidates, and
    the mirror check that follows reports the candidate as still unmirrored.
    """
    doi = candidate.doi.lower()
    if doi in mirrored():
        return "already mirrored"
    if not config.enabled:
        return "not mirrored; OCR is disabled in the config"
    with ocr_lock():
        if doi in mirrored():
            return "mirrored by another process"
        gpu = pick_gpu(config, query)
        if gpu is None:
            return f"not mirrored; no GPU under {config.gpu_max_used_mib} MiB used"
        with on_gpu(gpu, config):
            try:
                path = capture(library(), candidate.doi, do_ocr=True)
            except Exception as error:  # noqa: BLE001
                return f"capture failed on GPU {gpu}: {type(error).__name__}: {error}"[
                    :600
                ]
    return f"captured {path.name} on GPU {gpu}"


def ocr_pdfs(
    pdfs: list[Path],
    config: OcrConfig,
    *,
    force: bool = False,
    run: Callable[..., Path] = ocr_pdf,
    query: Callable[[], str] = query_gpus,
) -> list[tuple[Path, str]]:
    """OCR each PDF to markdown beside it, one at a time on a free GPU.

    A PDF whose ``<stem>.md`` exists is skipped unless ``force``. Each PDF is its
    own MinerU process, so a failure is reported for that PDF and the rest go on.
    """
    outcomes: list[tuple[Path, str]] = []
    for pdf in pdfs:
        if pdf.with_suffix(".md").exists() and not force:
            outcomes.append((pdf, "skipped: markdown exists"))
            continue
        with ocr_lock():
            gpu = pick_gpu(config, query)
            if gpu is None:
                outcomes.append((pdf, "skipped: no free GPU"))
                continue
            with on_gpu(gpu, config):
                try:
                    outcomes.append((pdf, f"ok on GPU {gpu}: {run(pdf).name}"))
                except Exception as error:  # noqa: BLE001
                    outcomes.append(
                        (pdf, f"failed: {type(error).__name__}: {error}"[:400])
                    )
        print(f"{pdf}: {outcomes[-1][1]}", flush=True)
    return outcomes
