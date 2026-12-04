# torchcell/onboarding/supplements.py
# [[torchcell.onboarding.supplements]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/onboarding/supplements.py
# Test file: tests/torchcell/onboarding/test_supplements.py
"""The paper's supplementary files, captured and OCR'd in the mirror stage.

Once the paper is in the mirror with its OCR text, :func:`ensure_supplements`
fetches the publisher's supplementary files into the key with
:func:`torchcell.literature.capture_si.capture_key` and records the outcome on the
run (:class:`~torchcell.onboarding.state.SupplementRecord`). The capture is network
only; a recorded ``si/si<N>.pdf`` without its ``si/si<N>.md`` is OCR'd by a slurm
job with one GPU running ``scripts/lit_capture_si.py <key> --ocr-recorded``, which
OCRs exactly those PDFs and records the outputs.

The stage does not wait on the job in-process: :func:`check_supplements` reports it
as waiting, the stage ends ``pending``, and the batch rechecks the candidate on its
next cycle, as it does for a paper not yet mirrored. A supplement only a browser can
fetch (``manual``, ``partial``) does not stop the stage: the gate reads the paper,
which often suffices to inventory the release, and the record puts the URL and the
mirror folder in every stage prompt and the ``needs-manual-download`` tag on the
tracking issue. A capture that ``failed`` stops the stage and is retried next cycle.

OCR never overwrites text: when a pending PDF already has a markdown file on disk
that the manifest does not record, no job is submitted and the check names the file
for a person to resolve.
"""

import json
import os
import shlex
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import httpx
from pydantic import BaseModel

from torchcell.literature.capture_si import (
    KeyRequest,
    KeySiResult,
    SiOutcome,
    capture_key,
    make_client,
    recorded_si_pdfs,
)
from torchcell.literature.manifest import MANIFEST_FILENAME, Manifest
from torchcell.onboarding.config import OcrConfig
from torchcell.onboarding.state import CandidateRun, SupplementRecord, now, run_dir

REPO = Path(__file__).parents[2]
CAPTURE_SCRIPT = REPO / "scripts" / "lit_capture_si.py"
#: Outcomes after which the next cycle captures again; every other one is final.
RETRY_OUTCOMES = frozenset({SiOutcome.FAILED, SiOutcome.NO_MIRROR_DIR})
#: Slurm OCR jobs per candidate before a PDF still without text stops the stage.
MAX_OCR_JOBS = 2
#: One GPU, and the CPU and memory the SI capture jobs ran with (jobs 8375, 8377).
OCR_RESOURCES = ("--gres=gpu:1", "--cpus-per-task=8", "--mem=48G")
JOB_PREFIX = "si-ocr-"

Capture = Callable[..., KeySiResult]


class SupplementCheck(BaseModel):
    """Where the supplements stand: passed, waiting on OCR, or stopped, and why."""

    ok: bool
    waiting: bool = False
    message: str


def run_command(
    cmd: list[str], env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    """Run a slurm command and return its result; the caller reads the exit code.

    Every ``sbatch`` and ``squeue`` call of this module goes through here, so a
    test replaces this one name to keep slurm out of reach.
    """
    return subprocess.run(cmd, env=env, capture_output=True, text=True)


def key_dir_for_doi(root: Path, doi: str) -> Path | None:
    """The mirror key whose manifest records this DOI (case-insensitive)."""
    wanted = doi.lower()
    for manifest in sorted(root.glob(f"*/{MANIFEST_FILENAME}")):
        if str(json.loads(manifest.read_text()).get("doi") or "").lower() == wanted:
            return manifest.parent
    return None


def record_of(result: KeySiResult, key_dir: Path) -> SupplementRecord:
    """The run's record of one capture pass."""
    return SupplementRecord(
        outcome=result.outcome,
        mirror_dir=str(key_dir),
        captured_at=now(),
        route=result.route,
        files=[f.path for f in result.files],
        unretrieved=result.unretrieved,
        manual_url=result.manual_url,
        detail=result.detail,
        error=result.error,
    )


def unocred_pdfs(key_dir: Path) -> tuple[list[str], list[str]]:
    """Recorded SI PDFs without recorded OCR text, split by what OCR would do.

    Returns ``(to_ocr, conflicts)``: ``to_ocr`` have no markdown on disk;
    ``conflicts`` have a markdown file the manifest does not record, which an OCR
    run would overwrite.
    """
    manifest = Manifest.model_validate_json((key_dir / MANIFEST_FILENAME).read_text())
    pending, _ = recorded_si_pdfs(manifest)
    conflicts = [rel for rel in pending if (key_dir / rel).with_suffix(".md").exists()]
    return [rel for rel in pending if rel not in conflicts], conflicts


def job_active(job: int) -> bool:
    """Whether a slurm job is still pending or running.

    ``squeue`` answers "Invalid job id" for a job slurm has already purged; any
    other error raises, since a guess either way would resubmit or wait forever.
    """
    proc = run_command(
        ["squeue", "--noheader", "--format=%i", f"--jobs={job}"], dict(os.environ)
    )
    if proc.returncode != 0:
        if "Invalid job id" in proc.stderr:
            return False
        raise RuntimeError(f"squeue failed for job {job}: {proc.stderr.strip()}")
    return bool(proc.stdout.strip())


def submit_ocr(
    run: CandidateRun, key: str, config: OcrConfig
) -> tuple[int | None, str]:
    """Submit the slurm job that OCRs the key's recorded SI PDFs.

    Returns ``(job id, log path)``, or ``(None, error)`` when ``sbatch`` refuses.
    The job runs the pipeline checkout's code with this interpreter; slurm sets the
    GPU it is given, so no ``CUDA_VISIBLE_DEVICES`` is passed down.
    """
    log_dir = run_dir(run.candidate.slug)
    log_dir.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    env["PYTHONPATH"] = str(REPO)
    if config.mineru_python:
        env["TORCHCELL_MINERU_PYTHON"] = config.mineru_python
    wrap = shlex.join([sys.executable, str(CAPTURE_SCRIPT), key, "--ocr-recorded"])
    proc = run_command(
        [
            "sbatch", "--parsable", f"--job-name={JOB_PREFIX}{run.candidate.slug}",
            *OCR_RESOURCES, f"--chdir={REPO}",
            f"--output={log_dir / 'si_ocr_%j.log'}", f"--wrap={wrap}",
        ],
        env,
    )  # fmt: skip
    if proc.returncode != 0:
        return None, f"sbatch failed: {proc.stderr.strip()[:400]}"
    job = int(proc.stdout.strip().split(";")[0])
    return job, str(log_dir / f"si_ocr_{job}.log")


def ensure_supplements(
    run: CandidateRun,
    config: OcrConfig,
    *,
    root: Path,
    force: bool = False,
    capture: Capture = capture_key,
    client: Callable[[], httpx.Client] = make_client,
) -> str:
    """Capture the supplements once, then keep a slurm OCR job on any PDF without text.

    Does nothing until the paper is mirrored with its OCR text. Captures when the
    run has no record, the last capture ``failed``, or ``force`` (a person
    deposited a file by hand). Submits an OCR job when a recorded SI PDF lacks text,
    none of the run's jobs is still queued, no markdown would be overwritten, and
    fewer than :data:`MAX_OCR_JOBS` were submitted. Returns what it did.
    """
    key_dir = key_dir_for_doi(root, run.candidate.doi)
    if key_dir is None or not (key_dir / "paper.md").exists():
        return ""
    said = []
    if force or run.supplements is None or run.supplements.outcome in RETRY_OUTCOMES:
        request = KeyRequest(citation_key=key_dir.name, doi=run.candidate.doi)
        with client() as http:
            result = capture(http, root, request, do_ocr=False)
        jobs = run.supplements.ocr_jobs if run.supplements else []
        logs = run.supplements.ocr_logs if run.supplements else []
        run.supplements = record_of(result, key_dir).model_copy(
            update={"ocr_jobs": jobs, "ocr_logs": logs}
        )
        said.append(f"supplements {result.outcome}")
    record = run.supplements
    to_ocr, conflicts = unocred_pdfs(key_dir)
    if (
        to_ocr
        and not conflicts
        and len(record.ocr_jobs) < MAX_OCR_JOBS
        and not any(job_active(job) for job in record.ocr_jobs)
    ):
        job, detail = submit_ocr(run, key_dir.name, config)
        if job is None:
            record.ocr_error = detail
            said.append(detail)
        else:
            record.ocr_jobs.append(job)
            record.ocr_logs.append(detail)
            record.ocr_error = None
            said.append(f"OCR of {', '.join(to_ocr)} submitted as slurm job {job}")
    return "; ".join(said)


def check_supplements(run: CandidateRun, key_dir: Path) -> SupplementCheck:
    """Whether the supplements let the gate start.

    Passes when the capture ended (captured, present, none listed, or left for a
    person) and every recorded SI PDF has OCR text. Waits while an OCR job is
    queued or about to be submitted. Stops on a failed capture, on markdown an OCR
    would overwrite, and when the jobs ran out with a PDF still without text.
    """
    record = run.supplements
    if record is None:
        return SupplementCheck(
            ok=False, waiting=True, message="supplements not captured yet"
        )
    if record.outcome in RETRY_OUTCOMES:
        return SupplementCheck(
            ok=False,
            message=f"supplement capture {record.outcome}: "
            f"{record.error or record.detail}; captured again next cycle",
        )
    to_ocr, conflicts = unocred_pdfs(key_dir)
    if conflicts:
        return SupplementCheck(
            ok=False,
            message=f"{', '.join(c.removesuffix('.pdf') + '.md' for c in conflicts)} "
            f"exist in {key_dir} but the manifest does not record them; OCR would "
            "overwrite them, so a person records or moves them first",
        )
    if to_ocr:
        active = [job for job in record.ocr_jobs if job_active(job)]
        if active:
            return SupplementCheck(
                ok=False,
                waiting=True,
                message=f"OCR of {', '.join(to_ocr)} running in slurm job {active[0]} "
                f"({record.ocr_logs[record.ocr_jobs.index(active[0])]})",
            )
        if len(record.ocr_jobs) >= MAX_OCR_JOBS:
            return SupplementCheck(
                ok=False,
                message=f"slurm OCR jobs {record.ocr_jobs} ended and "
                f"{', '.join(to_ocr)} still has no text; logs: "
                + ", ".join(record.ocr_logs),
            )
        if record.ocr_error:
            return SupplementCheck(ok=False, message=record.ocr_error)
        return SupplementCheck(
            ok=False,
            waiting=True,
            message=f"OCR of {', '.join(to_ocr)} is submitted next cycle",
        )
    return SupplementCheck(ok=True, message=f"supplements: {record.note()}")
