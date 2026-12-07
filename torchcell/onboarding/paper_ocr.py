# torchcell/onboarding/paper_ocr.py
# [[torchcell.onboarding.paper_ocr]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/onboarding/paper_ocr.py
# Test file: tests/torchcell/onboarding/test_paper_ocr.py
"""Get a candidate's paper into the mirror with OCR text, on a slurm GPU.

The mirror stage calls :func:`ensure_mirrored` before its check: a paper already
captured is left alone; otherwise the capture and its MinerU OCR run as one
``srun --gres=gpu:1`` step, one paper at a time across every pipeline process (a
file lock). Slurm chooses the card, because the free card changes whenever a
training job hands over; when no card is granted within :data:`IMMEDIATE_S`
seconds the candidate waits for the next cycle. :func:`ocr_pdfs` runs MinerU over
any list of PDFs and refuses to start outside a slurm allocation.

Every OCR run writes ``<stem>_ocr_provenance.json`` beside its markdown with the
MinerU version, DPI, arguments and the PDF's sha256
(:func:`torchcell.literature.ocr.ocr_pdf`); :func:`mineru_version` reports the
version of the environment a run would use.
"""

import fcntl
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from torchcell.literature.capture import capture_by_doi
from torchcell.literature.ocr import _mineru_python, ocr_pdf
from torchcell.literature.zotero import ZoteroLibrary
from torchcell.onboarding.config import OcrConfig
from torchcell.onboarding.state import Candidate, state_root

REPO = Path(__file__).parents[2]
LOCK_FILENAME = "ocr.lock"
#: Seconds ``srun`` may wait for a GPU before the candidate is left for next cycle.
IMMEDIATE_S = 120
#: One GPU and the CPU, memory and time the capture jobs ran with (jobs 8375, 8377).
SRUN_RESOURCES = ("--gres=gpu:1", "--cpus-per-task=8", "--mem=48G", "--time=02:00:00")

SlurmCapture = Callable[[str, OcrConfig], "subprocess.CompletedProcess[str]"]


@contextmanager
def ocr_lock() -> Iterator[None]:
    """Hold the one OCR slot shared by every pipeline process on this machine."""
    path = state_root() / LOCK_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def mineru_env(config: OcrConfig) -> dict[str, str]:
    """The environment of an OCR step: slurm's GPU, the configured MinerU."""
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    env["PYTHONPATH"] = str(REPO)
    if config.mineru_python:
        env["TORCHCELL_MINERU_PYTHON"] = config.mineru_python
    return env


def slurm_capture(doi: str, config: OcrConfig) -> "subprocess.CompletedProcess[str]":
    """Capture and OCR one paper as a slurm step holding one GPU.

    ``srun --immediate`` exits non-zero when no GPU is granted in time, so a busy
    machine leaves the paper unmirrored and never queues behind a training job.
    """
    return subprocess.run(
        [
            "srun", f"--immediate={IMMEDIATE_S}", "--job-name=paper-ocr",
            *SRUN_RESOURCES, f"--chdir={REPO}",
            sys.executable, "-m", "torchcell.onboarding.paper_ocr", doi,
        ],
        env=mineru_env(config),
        capture_output=True,
        text=True,
    )  # fmt: skip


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
    capture: SlurmCapture = slurm_capture,
) -> str:
    """Capture and OCR the candidate's paper unless it is already mirrored.

    Returns what happened, for the stage record. A failed step is returned as
    text, not raised: one unreadable PDF or a busy machine must not stop the other
    candidates, and the mirror check that follows reports the candidate as still
    unmirrored.
    """
    doi = candidate.doi.lower()
    if doi in mirrored():
        return "already mirrored"
    if not config.enabled:
        return "not mirrored; OCR is disabled in the config"
    with ocr_lock():
        if doi in mirrored():
            return "mirrored by another process"
        proc = capture(candidate.doi, config)
    if proc.returncode != 0:
        tail = proc.stderr.strip()[-500:]
        return f"not mirrored; slurm capture exited {proc.returncode}: {tail}"
    return f"captured under slurm: {proc.stdout.strip().splitlines()[-1]}"


def ocr_pdfs(
    pdfs: list[Path], config: OcrConfig, *, run: Callable[..., Path] = ocr_pdf
) -> list[tuple[Path, str]]:
    """OCR each PDF without markdown to markdown beside it, on the slurm-given GPU.

    A PDF whose ``<stem>.md`` exists is always skipped: loaders pin quotes by that
    file's sha256, so it is never rewritten. A second OCR of such a PDF goes into a
    versioned directory instead (``python -m torchcell.onboarding reocr``,
    :mod:`torchcell.onboarding.reocr`). Each PDF is its own MinerU process, so a
    failure is reported for that PDF and the rest go on. Outside a slurm allocation
    nothing runs: the caller is told to use ``srun --gres=gpu:1``.
    """
    if "SLURM_JOB_ID" not in os.environ:
        raise SystemExit(
            "OCR runs only inside a slurm allocation: "
            "srun --gres=gpu:1 python -m torchcell.onboarding ocr ..."
        )
    if config.mineru_python:
        os.environ["TORCHCELL_MINERU_PYTHON"] = config.mineru_python
    outcomes: list[tuple[Path, str]] = []
    for pdf in pdfs:
        if pdf.with_suffix(".md").exists():
            outcomes.append((pdf, "skipped: markdown exists; re-OCR with `reocr`"))
            continue
        with ocr_lock():
            try:
                outcomes.append((pdf, f"ok: {run(pdf).name}"))
            except Exception as error:  # noqa: BLE001
                outcomes.append((pdf, f"failed: {type(error).__name__}: {error}"[:400]))
        print(f"{pdf}: {outcomes[-1][1]}", flush=True)
    return outcomes


def main(argv: list[str]) -> None:
    """Capture and OCR the paper with DOI ``argv[0]``; print its mirror folder."""
    (doi,) = argv
    print(capture_by_doi(ZoteroLibrary.from_env(), doi, do_ocr=True))


if __name__ == "__main__":
    main(sys.argv[1:])
