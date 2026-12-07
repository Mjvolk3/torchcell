# tests/torchcell/literature/test_ocr_backfill.py
# [[tests.torchcell.literature.test_ocr_backfill]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/literature/test_ocr_backfill.py
"""The versioned MinerU backfill with the MinerU process faked: nothing old changes.

Fixture: a mirror in ``tmp_path`` with three keys and a service directory.

- ``aaKey2020``: ``paper.pdf`` + ``paper.md`` + a 2.7.6 ``paper_ocr_provenance.json``,
  ``si/si1.pdf`` + ``si/si1.md`` + a ``si/si1_middle.json`` stamped 2.7.6 / pipeline,
  and a ``manifest.json`` written by ``build_manifest`` (round-trips byte for byte).
- ``bbKey2021``: ``paper.pdf`` only, no OCR and no manifest.
- ``ccKey2022``: ``paper.pdf`` + ``paper.md`` with no record of any kind, and a
  manifest missing ``provenance_complete`` (valid, but rewriting it would add that
  line, so it does not round-trip).
- ``_bib``: a service directory, never a key.

``ocr.subprocess`` is replaced by a fake runner that, for each ``--pdf-out PDF OUT
IMAGES`` triple, writes ``<OUT>/<stem>.md`` (``# <stem> new``), its content list and
middle JSON, one figure ``<OUT>/<IMAGES>/f.jpg``, and prints the runner's job line
(MinerU 4.2.3 unless told otherwise). The installed-version query and ``pdfinfo`` are
faked too. No MinerU, GPU or network is touched.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import torchcell.literature.ocr as ocr
import torchcell.literature.ocr_backfill as bf
from torchcell.literature.manifest import (
    Manifest,
    ProcessingRecord,
    build_manifest,
    write_manifest,
)

VARIANT = "mineru-4.2.3-standard"
OLD_RECORD = ProcessingRecord(
    processor="torchcell.literature.ocr.ocr_pdf",
    tool="mineru",
    version="2.7.6",
    params={"backend": "pipeline", "lang": "en", "method": "auto"},
    input_sha256=[hashlib.sha256(b"%PDF aaKey2020/paper.pdf").hexdigest()],
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _job(
    pdf: str, images: str, cmd: list[str], error: str | None, version: str
) -> dict[str, Any]:
    """The job line the runner prints for one PDF."""
    return {
        "pdf": str(Path(pdf).resolve()),
        "images_dir": images,
        "status": "failed" if error else "ok",
        "error": error,
        "parse_mode": None if error else "txt",
        "seconds": 2.0,
        "models": [{"name": "m", "repo": "opendatalab/m", "revisions": ["c0ffee"]}],
        "versions": {"mineru": version, "vllm": "0.30.0"},
        "tier": cmd[cmd.index("--tier") + 1],
        "effort": "high",
        "method": cmd[cmd.index("--method") + 1],
        "image_analysis": False,
        "small_backend": "torch",
        "vlm_engine": "vllm",
        "table_device": "cpu",
        "dpi_default": 200,
        "dpi": int(cmd[cmd.index("--dpi") + 1]) or 200,
        "max_render_edge_px": 3500,
    }


class _FakeRunner:
    """Plays the MinerU runner for ``--pdf-out`` triples; records every call."""

    def __init__(
        self, errors: dict[str, str] | None = None, version: str = "4.2.3"
    ) -> None:
        self.errors = errors or {}
        self.version = version
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(
        self, cmd: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append((list(cmd), {**kwargs, "env": dict(kwargs["env"])}))
        lines = []
        triples = [
            (cmd[i + 1], cmd[i + 2], cmd[i + 3])
            for i, arg in enumerate(cmd)
            if arg == "--pdf-out"
        ]
        for pdf, out, images in triples:
            stem = Path(pdf).stem
            error = self.errors.get(Path(pdf).name)
            if error is None:
                out_dir = Path(out)
                (out_dir / images).mkdir(parents=True, exist_ok=True)
                (out_dir / images / "f.jpg").write_bytes(b"jpg")
                (out_dir / f"{stem}.md").write_text(f"# {stem} new\n")
                (out_dir / f"{stem}_content_list.json").write_text("[]")
                (out_dir / f"{stem}_middle.json").write_text("{}")
            job = _job(pdf, images, cmd, error, self.version)
            lines.append(ocr.JOB_PREFIX + json.dumps(job))
        return subprocess.CompletedProcess(
            cmd, int(bool(self.errors)), stdout="\n".join(lines) + "\n", stderr=""
        )


def _pdf(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    key = path.parents[1].name if path.parent.name == "si" else path.parent.name
    path.write_bytes(f"%PDF {key}/{path.name}".encode())
    return path


@pytest.fixture
def mirror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "torchcell-library"
    aa = root / "aaKey2020"
    _pdf(aa / "paper.pdf")
    (aa / "paper.md").write_text("# aa old\nalpha beta gamma\n")
    (aa / "paper_ocr_provenance.json").write_text(OLD_RECORD.model_dump_json(indent=2))
    _pdf(aa / "si" / "si1.pdf")
    (aa / "si" / "si1.md").write_text("# si1 old\n")
    (aa / "si" / "si1_middle.json").write_text(
        json.dumps({"pdf_info": [], "_backend": "pipeline", "_version_name": "2.7.6"})
    )
    write_manifest(aa, build_manifest(aa, citation_key="aaKey2020", created_at="t"))
    _pdf(root / "bbKey2021" / "paper.pdf")
    cc = root / "ccKey2022"
    _pdf(cc / "paper.pdf")
    (cc / "paper.md").write_text("# cc old\n")
    text = build_manifest(cc, citation_key="ccKey2022", created_at="t").model_dump_json(
        indent=2
    )
    (cc / "manifest.json").write_text(
        text.replace('  "provenance_complete": true,\n', "")
    )
    (root / "_bib").mkdir()
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("TORCHCELL_MINERU_PYTHON", raising=False)
    monkeypatch.delenv("TORCHCELL_MINERU_DPI", raising=False)
    monkeypatch.setattr(bf, "installed_mineru_version", lambda: "4.2.3")
    monkeypatch.setattr(bf, "pdf_page_count", lambda path: 7)
    return root


def _runner(monkeypatch: pytest.MonkeyPatch, fake: _FakeRunner) -> _FakeRunner:
    monkeypatch.setattr(ocr, "subprocess", SimpleNamespace(run=fake))
    return fake


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()
    }


# ------------------------------------------------------------------ plan


def test_plan_lists_every_pdf_and_why_each_manifest_can_or_cannot_register(
    mirror: Path,
) -> None:
    """Four PDFs in three keys (the service directory skipped), none done; one
    manifest registrable, one missing, one that does not round-trip.
    """
    plan = bf.plan_backfill(mirror, VARIANT)

    assert plan.n_keys == 3
    assert [(p.citation_key, p.pdf, p.done) for p in plan.pdfs] == [
        ("aaKey2020", "paper.pdf", False),
        ("aaKey2020", "si/si1.pdf", False),
        ("bbKey2021", "paper.pdf", False),
        ("ccKey2022", "paper.pdf", False),
    ]
    assert plan.manifests == {
        "manifest_not_round_trip": 1,
        "no_manifest": 1,
        "registrable": 1,
    }
    assert len(plan.todo()) == 4


def test_dry_run_prints_counts_pages_and_the_estimate_and_runs_nothing(
    mirror: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--dry-run`` reads only: no subprocess, no file written; 4 PDFs x 7 pages."""
    fake = _runner(monkeypatch, _FakeRunner())
    before = _snapshot(mirror)

    assert bf.main(["--dry-run", "--root", str(mirror)]) == 0

    hours = 28 * bf.MEASURED_SECONDS_PER_PAGE / 3600
    assert capsys.readouterr().out.splitlines() == [
        f"variant: {VARIANT}",
        "keys: 3",
        "PDFs: 4 (3 paper.pdf, 1 si/si*.pdf)",
        f"already have a {VARIANT} artifact: 0",
        "to OCR: 4 PDFs, 28 pages, in 3 keys",
        "manifests of keys to OCR: {'manifest_not_round_trip': 1, "
        "'no_manifest': 1, 'registrable': 1}",
        f"GPU time estimate: {hours:.1f} h at 1.07 s/page (standard tier, measured "
        "on 4 papers; an estimate, not a measurement)",
    ]
    assert fake.calls == []
    assert _snapshot(mirror) == before


def test_named_keys_limit_the_plan_and_an_unknown_key_is_refused(mirror: Path) -> None:
    plan = bf.plan_backfill(mirror, VARIANT, ["ccKey2022"])
    assert [(p.citation_key, p.pdf) for p in plan.pdfs] == [("ccKey2022", "paper.pdf")]
    with pytest.raises(FileNotFoundError) as refused:
        bf.plan_backfill(mirror, VARIANT, ["zzMissing1999"])
    assert str(refused.value) == f"no key directory under {mirror}: ['zzMissing1999']"


# ------------------------------------------------------------------ run


def test_a_run_writes_side_by_side_and_changes_no_existing_byte(
    mirror: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One runner process for all four PDFs, on cuda, each into
    ``ocr/mineru-4.2.3-standard/`` (``si/`` for the SI). Every file that existed
    keeps its bytes except ``aaKey2020/manifest.json``, whose old entries serialize
    exactly as before with the variant's eleven files appended under ``ocr_`` roles.
    The other two manifests are untouched and reported.
    """
    fake = _runner(monkeypatch, _FakeRunner())
    before = _snapshot(mirror)
    aa = mirror / "aaKey2020"
    old_manifest = Manifest.model_validate_json((aa / "manifest.json").read_text())

    run = bf.run_backfill(mirror, now=lambda: "2026-11-30T00:00:00+00:00")

    ((cmd, kwargs),) = fake.calls
    out = aa / "ocr" / VARIANT
    assert cmd[2:14] == [
        "--pdf-out",
        str(aa / "paper.pdf"),
        str(out),
        "images",
        "--pdf-out",
        str(aa / "si" / "si1.pdf"),
        str(out / "si"),
        "images/si1",
        "--pdf-out",
        str(mirror / "bbKey2021" / "paper.pdf"),
        str(mirror / "bbKey2021" / "ocr" / VARIANT),
        "images",
    ]
    assert kwargs["env"]["MINERU_DEVICE_MODE"] == "cuda"
    assert run.variant == VARIANT
    assert run.failed == []
    assert run.ocrd == [
        str(out / "paper.md"),
        str(out / "si" / "si1.md"),
        str(mirror / "bbKey2021" / "ocr" / VARIANT / "paper.md"),
        str(mirror / "ccKey2022" / "ocr" / VARIANT / "paper.md"),
    ]
    assert run.registration == {
        "aaKey2020": bf.Registration.registered,
        "bbKey2021": bf.Registration.no_manifest,
        "ccKey2022": bf.Registration.manifest_not_round_trip,
    }
    after = _snapshot(mirror)
    changed = sorted(k for k in before if after[k] != before[k])
    assert changed == ["aaKey2020/manifest.json"]
    new_manifest = Manifest.model_validate_json((aa / "manifest.json").read_text())
    n_old = len(old_manifest.files)
    assert new_manifest.files[:n_old] == old_manifest.files
    assert (
        new_manifest.model_copy(
            update={"files": new_manifest.files[:n_old]}
        ).model_dump_json(indent=2)
        == before["aaKey2020/manifest.json"].decode()
    )
    assert [(r.path, r.role) for r in new_manifest.files[n_old:]] == [
        (f"ocr/{VARIANT}/images/f.jpg", "ocr_image"),
        (f"ocr/{VARIANT}/paper.md", "ocr_versioned"),
        (f"ocr/{VARIANT}/paper_content_list.json", "ocr_layout"),
        (f"ocr/{VARIANT}/paper_middle.json", "ocr_layout"),
        (f"ocr/{VARIANT}/paper_ocr_provenance.json", "ocr_provenance"),
        (f"ocr/{VARIANT}/si/images/si1/f.jpg", "ocr_image"),
        (f"ocr/{VARIANT}/si/si1.md", "ocr_versioned"),
        (f"ocr/{VARIANT}/si/si1_content_list.json", "ocr_layout"),
        (f"ocr/{VARIANT}/si/si1_middle.json", "ocr_layout"),
        (f"ocr/{VARIANT}/si/si1_ocr_provenance.json", "ocr_provenance"),
        (f"ocr/{VARIANT}/versioned_ocr.json", "ocr_provenance"),
    ]
    paper_record = new_manifest.files[n_old + 1]
    assert paper_record.sha256 == _sha(b"# paper new\n")
    assert paper_record.processing is not None
    assert paper_record.processing.processor == "torchcell.literature.ocr.ocr_pdfs_into"


def test_the_ledger_records_version_tier_args_and_both_sha256(
    mirror: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``versioned_ocr.json`` of ``aaKey2020``: one entry per PDF in natural order,
    with the PDF's and the markdown's sha256, MinerU 4.2.3, tier standard, and the
    processing record the OCR wrote beside the markdown (the exact runner command).
    """
    fake = _runner(monkeypatch, _FakeRunner())
    bf.run_backfill(mirror, keys=["aaKey2020"], now=lambda: "T")

    aa = mirror / "aaKey2020"
    ledger = bf.read_ledger(aa, VARIANT)
    ((cmd, _),) = fake.calls
    assert ledger.citation_key == "aaKey2020"
    assert ledger.variant == VARIANT
    assert [
        (e.pdf, e.pdf_sha256, e.markdown, e.markdown_sha256, e.mineru_version, e.tier)
        for e in ledger.entries
    ] == [
        (
            "paper.pdf",
            _sha(b"%PDF aaKey2020/paper.pdf"),
            f"ocr/{VARIANT}/paper.md",
            _sha(b"# paper new\n"),
            "4.2.3",
            "standard",
        ),
        (
            "si/si1.pdf",
            _sha(b"%PDF aaKey2020/si1.pdf"),
            f"ocr/{VARIANT}/si/si1.md",
            _sha(b"# si1 new\n"),
            "4.2.3",
            "standard",
        ),
    ]
    entry = ledger.entries[1]
    assert entry.ocr_at == "T"
    assert entry.processing == ProcessingRecord.model_validate_json(
        (aa / "ocr" / VARIANT / "si" / "si1_ocr_provenance.json").read_text()
    )
    assert entry.processing.params["command"] == cmd
    assert entry.processing.params["tier"] == "standard"
    assert entry.processing.version == "4.2.3"


def test_a_rerun_skips_what_is_done_and_redoes_a_changed_pdf_or_markdown(
    mirror: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a full run the plan is all done and a rerun starts no runner. Editing
    ``bbKey2021``'s versioned markdown and replacing ``ccKey2022``'s PDF makes exactly
    those two PDFs due again, in one runner process.
    """
    fake = _runner(monkeypatch, _FakeRunner())
    bf.run_backfill(mirror, now=lambda: "T")
    assert [p.done for p in bf.plan_backfill(mirror, VARIANT).pdfs] == [True] * 4

    rerun = bf.run_backfill(mirror, now=lambda: "T")
    assert len(fake.calls) == 1
    assert rerun.ocrd == []

    (mirror / "bbKey2021" / "ocr" / VARIANT / "paper.md").write_text("edited")
    (mirror / "ccKey2022" / "paper.pdf").write_bytes(b"%PDF replaced")
    assert [p.pdf for p in bf.plan_backfill(mirror, VARIANT).todo()] == [
        "paper.pdf",
        "paper.pdf",
    ]
    third = bf.run_backfill(mirror, now=lambda: "T")
    assert len(fake.calls) == 2
    assert third.ocrd == [
        str(mirror / "bbKey2021" / "ocr" / VARIANT / "paper.md"),
        str(mirror / "ccKey2022" / "ocr" / VARIANT / "paper.md"),
    ]
    (entry,) = bf.read_ledger(mirror / "ccKey2022", VARIANT).entries
    assert entry.pdf_sha256 == _sha(b"%PDF replaced")


def test_keys_per_batch_starts_one_runner_per_batch(
    mirror: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two keys per batch: aa + bb (three PDFs) in one runner, cc in a second."""
    fake = _runner(monkeypatch, _FakeRunner())
    run = bf.run_backfill(mirror, keys_per_batch=2, now=lambda: "T")
    assert [cmd.count("--pdf-out") for cmd, _ in fake.calls] == [3, 1]
    assert len(run.ocrd) == 4


def test_a_failed_pdf_is_reported_and_left_due(
    mirror: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """si1 fails: the run lists it with the runner's error, the ledger holds only the
    paper, and the next plan has si1 due.
    """
    _runner(monkeypatch, _FakeRunner(errors={"si1.pdf": "CUDA error"}))
    run = bf.run_backfill(mirror, keys=["aaKey2020"], now=lambda: "T")

    si1 = mirror / "aaKey2020" / "si" / "si1.pdf"
    assert run.failed == [bf.BackfillFailure(pdf=str(si1), error="CUDA error")]
    ledger = bf.read_ledger(mirror / "aaKey2020", VARIANT)
    assert [e.pdf for e in ledger.entries] == ["paper.pdf"]
    assert [p.pdf for p in bf.plan_backfill(mirror, VARIANT, ["aaKey2020"]).todo()] == [
        "si/si1.pdf"
    ]


def test_a_runner_reporting_another_mineru_version_is_refused(
    mirror: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _runner(monkeypatch, _FakeRunner(version="4.2.4"))
    with pytest.raises(bf.MineruVersionMismatchError) as refused:
        bf.run_backfill(mirror, keys=["bbKey2021"], now=lambda: "T")
    pdf = mirror / "bbKey2021" / "paper.pdf"
    assert str(refused.value) == (
        f"{pdf}: runner reported mineru 4.2.4, variant {VARIANT} expects 4.2.3"
    )
    assert not bf.ledger_path(mirror / "bbKey2021", VARIANT).exists()


def test_gpu_command_pins_the_card_and_exits_1_on_a_failure(
    mirror: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--gpu 3`` hands the runner ``CUDA_VISIBLE_DEVICES=3`` and prints the failure
    and a one-line summary naming the manifests it did not rewrite.
    """
    fake = _runner(monkeypatch, _FakeRunner(errors={"si1.pdf": "boom"}))

    assert bf.main(["--gpu", "3", "--root", str(mirror)]) == 1

    ((_, kwargs),) = fake.calls
    assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "3"
    si1 = mirror / "aaKey2020" / "si" / "si1.pdf"
    assert capsys.readouterr().out.splitlines() == [
        f"FAILED {si1}",
        "boom",
        f"{VARIANT}: 3 OCR'd, 1 failed; manifests not rewritten: "
        "{'no_manifest': 1, 'manifest_not_round_trip': 1}",
    ]


def test_gpu_command_exits_0_when_every_pdf_succeeds(
    mirror: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _runner(monkeypatch, _FakeRunner())
    assert bf.main(["--gpu", "0", "--root", str(mirror), "aaKey2020"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"{VARIANT}: 2 OCR'd, 0 failed; manifests not rewritten: {{}}"
    ]


def test_registration_skips_runner_scratch_and_replaces_its_own_records(
    mirror: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scratch directory a killed run left is never registered, and registering
    again after the variant changed replaces the variant's records, not appends.
    """
    _runner(monkeypatch, _FakeRunner())
    aa = mirror / "aaKey2020"
    bf.run_backfill(mirror, keys=["aaKey2020"], now=lambda: "T")
    scratch = aa / "ocr" / VARIANT / ".mineru_scratch_paper"
    scratch.mkdir()
    (scratch / "partial.md").write_text("x")
    (aa / "ocr" / VARIANT / "paper.md").write_text("changed")

    assert bf.register_variant(aa, VARIANT) is bf.Registration.registered

    manifest = Manifest.model_validate_json((aa / "manifest.json").read_text())
    variant_paths = [r for r in manifest.files if r.path.startswith("ocr/")]
    assert len(variant_paths) == 11
    (paper,) = [r for r in variant_paths if r.path == f"ocr/{VARIANT}/paper.md"]
    assert paper.sha256 == _sha(b"changed")


# ------------------------------------------------------------------ census


def test_census_attributes_every_artifact_and_never_invents_a_version(
    mirror: Path,
) -> None:
    """Before any backfill: aa's paper by its provenance record (args recorded, input
    matches the PDF), aa's si1 by MinerU's own middle-JSON stamp (no args), bb with no
    OCR, cc's markdown with nothing recorded: version unknown.
    """
    rows = bf.census(mirror)

    assert [
        (
            r.citation_key,
            r.pdf,
            r.location,
            r.markdown,
            r.attribution.value,
            r.mineru_version,
            r.mode,
            r.args_recorded,
            r.input_matches_pdf,
        )
        for r in rows
    ] == [
        (
            "aaKey2020",
            "paper.pdf",
            "primary",
            "paper.md",
            "provenance_record",
            "2.7.6",
            "pipeline",
            True,
            True,
        ),
        (
            "aaKey2020",
            "si/si1.pdf",
            "primary",
            "si/si1.md",
            "mineru_middle_json",
            "2.7.6",
            "pipeline",
            False,
            None,
        ),
        ("bbKey2021", "paper.pdf", "primary", None, "no_ocr", None, None, False, None),
        (
            "ccKey2022",
            "paper.pdf",
            "primary",
            "paper.md",
            "unrecorded",
            None,
            None,
            False,
            None,
        ),
    ]


def test_census_adds_the_versioned_artifacts_and_flags_a_changed_pdf(
    mirror: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After the backfill every PDF has a ``mineru-4.2.3-standard`` row from the
    ledger; replacing aa's PDF afterwards flags both of its records as not matching.
    A middle JSON with no ``_version_name`` is ``unrecorded``.
    """
    _runner(monkeypatch, _FakeRunner())
    bf.run_backfill(mirror, now=lambda: "T")
    (mirror / "aaKey2020" / "paper.pdf").write_bytes(b"%PDF new bytes")
    (mirror / "ccKey2022" / "paper_middle.json").write_text('{"pdf_info": []}')

    rows = bf.census(mirror)

    assert [
        (r.citation_key, r.pdf, r.location, r.attribution.value, r.input_matches_pdf)
        for r in rows
    ] == [
        ("aaKey2020", "paper.pdf", "primary", "provenance_record", False),
        ("aaKey2020", "paper.pdf", VARIANT, "backfill_ledger", False),
        ("aaKey2020", "si/si1.pdf", "primary", "mineru_middle_json", None),
        ("aaKey2020", "si/si1.pdf", VARIANT, "backfill_ledger", True),
        ("bbKey2021", "paper.pdf", "primary", "no_ocr", None),
        ("bbKey2021", "paper.pdf", VARIANT, "backfill_ledger", True),
        ("ccKey2022", "paper.pdf", "primary", "unrecorded", None),
        ("ccKey2022", "paper.pdf", VARIANT, "backfill_ledger", True),
    ]
    assert {(r.mineru_version, r.mode) for r in rows if r.location == VARIANT} == {
        ("4.2.3", "standard")
    }
    assert bf.census_summary(rows) == [
        ("paper mineru-4.2.3-standard backfill_ledger 4.2.3 standard", 3),
        ("paper primary no_ocr - -", 1),
        ("paper primary provenance_record 2.7.6 pipeline", 1),
        ("paper primary unrecorded - -", 1),
        ("si mineru-4.2.3-standard backfill_ledger 4.2.3 standard", 1),
        ("si primary mineru_middle_json 2.7.6 pipeline", 1),
    ]


def test_census_reads_a_4x_record_by_its_tier(mirror: Path) -> None:
    """A 4.x provenance record names a tier, not a backend; the mode is the tier."""
    bb = mirror / "bbKey2021"
    (bb / "paper.md").write_text("# bb")
    record = ProcessingRecord(
        processor="torchcell.literature.ocr.ocr_pdf",
        tool="mineru",
        version="4.2.3",
        params={"tier": "advanced"},
        input_sha256=[_sha(b"%PDF bbKey2021/paper.pdf")],
    )
    (bb / "paper_ocr_provenance.json").write_text(record.model_dump_json())
    (row,) = bf.census(mirror, ["bbKey2021"])
    assert (row.mineru_version, row.mode, row.input_matches_pdf) == (
        "4.2.3",
        "advanced",
        True,
    )


def test_versions_command_prints_one_line_per_artifact_and_the_summary(
    mirror: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert bf.main(["--versions", "--root", str(mirror), "aaKey2020"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "aaKey2020\tpaper.pdf\tprimary\t2.7.6\tpipeline\tprovenance_record\targs"
        "\tpdf-match",
        "aaKey2020\tsi/si1.pdf\tprimary\t2.7.6\tpipeline\tmineru_middle_json"
        "\tno-args\t-",
        "",
        "summary (kind location attribution version mode: count)",
        "  paper primary provenance_record 2.7.6 pipeline: 1",
        "  si primary mineru_middle_json 2.7.6 pipeline: 1",
    ]


def test_versions_command_flags_a_record_whose_pdf_changed(
    mirror: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (mirror / "aaKey2020" / "paper.pdf").write_bytes(b"%PDF other")
    bf.main(["--versions", "--root", str(mirror), "aaKey2020"])
    assert capsys.readouterr().out.splitlines()[0].endswith("\targs\tPDF-CHANGED")


# ------------------------------------------------------------------ comparison


def test_matched_characters_counts_the_old_tokens_found_in_order() -> None:
    """``alpha beta gamma`` against ``alpha beta delta``: ``alpha`` and ``beta``
    match (9 characters of 14 on each side), so the similarity is 18 / 28.
    """
    old, new = bf.tokens("alpha beta\ngamma"), bf.tokens("alpha  beta delta")
    assert old == ["alpha", "beta", "gamma"]
    assert bf.matched_characters(old, new) == 9
    assert bf.tokens("x<sup>1</sup>, 0.5") == [
        "x",
        "<",
        "sup",
        ">",
        "1",
        "<",
        "/",
        "sup",
        ">",
        ",",
        "0",
        ".",
        "5",
    ]


def test_compare_markdown_reports_similarity_and_lines_kept(tmp_path: Path) -> None:
    old = tmp_path / "old.md"
    new = tmp_path / "new.md"
    old.write_text("# Title\n\nalpha beta gamma\nkept line\n")
    new.write_text("# Title\nalpha beta delta\nkept line\n")

    c = bf.compare_markdown("ck", VARIANT, "paper.pdf", old, new)

    # tokens: #, Title, alpha, beta, gamma, kept, line = 1+5+5+4+5+4+4 = 28 per side;
    # all but gamma/delta (5) match.
    assert (c.old_chars, c.new_chars, c.matched_chars) == (28, 28, 23)
    assert c.similarity == pytest.approx(46 / 56)
    assert (c.old_lines, c.old_lines_kept) == (3, 2)
    assert (c.old_sha256, c.new_sha256) == (
        _sha(old.read_bytes()),
        _sha(new.read_bytes()),
    )


def test_compare_markdown_of_two_empty_files_is_identical(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("")
    (tmp_path / "b.md").write_text("\n")
    c = bf.compare_markdown(
        "ck", VARIANT, "paper.pdf", tmp_path / "a.md", tmp_path / "b.md"
    )
    assert (c.similarity, c.matched_chars, c.old_lines) == (1.0, 0, 0)


def test_compare_command_lists_each_pdf_with_both_versions(
    mirror: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The paper of aa (old ``# aa old / alpha beta gamma`` vs new ``# paper new``) and si1
    (``# si1 old`` vs ``# si1 new``); bb has no old markdown, so nothing to compare.
    """
    _runner(monkeypatch, _FakeRunner())
    bf.run_backfill(mirror, now=lambda: "T")

    assert bf.main(["--compare", "aaKey2020", "--root", str(mirror)]) == 0
    assert bf.main(["--compare", "bbKey2021", "--root", str(mirror)]) == 0

    # paper: old tokens #,aa,old,alpha,beta,gamma (1+2+3+5+4+5=20), new #,paper,new
    # (1+5+3=9), matched '#' = 1; si1: #,si1,old (7) vs #,si1,new (7), matched 4.
    assert capsys.readouterr().out.splitlines() == [
        f"aaKey2020\tpaper.pdf\t{VARIANT}\tsimilarity {2 / 29:.4f}\tchars 20 -> 9"
        "\tlines kept 0/2",
        f"aaKey2020\tsi/si1.pdf\t{VARIANT}\tsimilarity {8 / 14:.4f}\tchars 7 -> 7"
        "\tlines kept 0/1",
    ]


def test_layout_helpers_name_the_variant_tree(tmp_path: Path) -> None:
    key = tmp_path / "ck"
    assert bf.variant_name("4.2.3", "standard") == VARIANT
    assert bf.variant_out_dir(key, VARIANT, key / "paper.pdf") == key / "ocr" / VARIANT
    assert (
        bf.variant_out_dir(key, VARIANT, key / "si" / "si2.pdf")
        == key / "ocr" / VARIANT / "si"
    )
    assert bf.ledger_path(key, VARIANT) == key / "ocr" / VARIANT / "versioned_ocr.json"


# ------------------------------------------------------------------ one-PDF re-OCR

REOCR_VARIANT = "mineru-4.2.3-standard-ocr-dpi300"


def test_reocr_variant_names_version_tier_mode_and_dpi() -> None:
    assert bf.reocr_variant_name("4.2.3", "standard", "ocr", 300) == REOCR_VARIANT
    assert (
        bf.reocr_variant_name("4.2.3", "advanced", "auto", 200)
        == "mineru-4.2.3-advanced-auto-dpi200"
    )


def test_reocr_writes_one_pdf_into_its_variant_and_changes_no_existing_byte(
    mirror: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``si/si1.pdf`` of ``aaKey2020`` in ``ocr`` mode at DPI 300: one runner call
    carrying both, the text in ``ocr/<variant>/si/``, a ledger entry whose record
    states the mode and DPI, and the variant's files appended to the manifest.
    ``si/si1.md``, ``paper.md`` and every other file keep their bytes.
    """
    fake = _runner(monkeypatch, _FakeRunner())
    before = _snapshot(mirror)
    aa = mirror / "aaKey2020"
    n_old = len(Manifest.model_validate_json((aa / "manifest.json").read_text()).files)

    entry = bf.reocr_pdf(
        mirror, "aaKey2020", "si/si1.pdf", method="ocr", dpi=300, now=lambda: "T"
    )

    ((cmd, kwargs),) = fake.calls
    out = aa / "ocr" / REOCR_VARIANT / "si"
    assert cmd[2:] == [
        "--pdf-out",
        str(aa / "si" / "si1.pdf"),
        str(out),
        "images/si1",
        "--tier",
        "standard",
        "--method",
        "ocr",
        "--dpi",
        "300",
        "--small-backend",
        "torch",
        "--vlm-engine",
        "vllm",
    ]
    assert kwargs["env"]["MINERU_DEVICE_MODE"] == "cuda"
    assert (
        entry.pdf,
        entry.markdown,
        entry.mineru_version,
        entry.tier,
        entry.ocr_at,
    ) == ("si/si1.pdf", f"ocr/{REOCR_VARIANT}/si/si1.md", "4.2.3", "standard", "T")
    assert entry.pdf_sha256 == _sha(b"%PDF aaKey2020/si1.pdf")
    assert entry.markdown_sha256 == _sha(b"# si1 new\n")
    assert entry.processing.params["method"] == "ocr"
    assert entry.processing.params["dpi"] == 300
    assert entry.processing.params["dpi_requested"] == 300
    ledger = bf.read_ledger(aa, REOCR_VARIANT)
    assert ledger.entries == [entry]
    after = _snapshot(mirror)
    assert sorted(k for k in before if after[k] != before[k]) == [
        "aaKey2020/manifest.json"
    ]
    manifest = Manifest.model_validate_json((aa / "manifest.json").read_text())
    assert [(r.path, r.role) for r in manifest.files[n_old:]] == [
        (f"ocr/{REOCR_VARIANT}/si/images/si1/f.jpg", "ocr_image"),
        (f"ocr/{REOCR_VARIANT}/si/si1.md", "ocr_versioned"),
        (f"ocr/{REOCR_VARIANT}/si/si1_content_list.json", "ocr_layout"),
        (f"ocr/{REOCR_VARIANT}/si/si1_middle.json", "ocr_layout"),
        (f"ocr/{REOCR_VARIANT}/si/si1_ocr_provenance.json", "ocr_provenance"),
        (f"ocr/{REOCR_VARIANT}/versioned_ocr.json", "ocr_provenance"),
    ]


def test_reocr_never_writes_a_variant_text_twice(
    mirror: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _runner(monkeypatch, _FakeRunner())
    bf.reocr_pdf(mirror, "aaKey2020", "paper.pdf", method="ocr", dpi=300)
    text = mirror / "aaKey2020" / "ocr" / REOCR_VARIANT / "paper.md"
    text.write_text("# pinned by a loader\n")
    with pytest.raises(bf.VariantExistsError, match="a variant is written once"):
        bf.reocr_pdf(mirror, "aaKey2020", "paper.pdf", method="ocr", dpi=300)
    assert len(fake.calls) == 1
    assert text.read_text() == "# pinned by a loader\n"


def test_reocr_refuses_bad_arguments_before_mineru_starts(
    mirror: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _runner(monkeypatch, _FakeRunner())
    with pytest.raises(ValueError, match="dpi must be positive"):
        bf.reocr_pdf(mirror, "aaKey2020", "paper.pdf", method="ocr", dpi=0)
    with pytest.raises(ValueError, match="is not a path inside"):
        bf.reocr_pdf(
            mirror, "aaKey2020", "../bbKey2021/paper.pdf", method="ocr", dpi=300
        )
    with pytest.raises(ocr.PdfNotFoundError):
        bf.reocr_pdf(mirror, "aaKey2020", "si/si9.pdf", method="ocr", dpi=300)
    assert fake.calls == []


def test_reocr_raises_the_runner_error_and_records_nothing(
    mirror: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _runner(monkeypatch, _FakeRunner(errors={"paper.pdf": "CUDA out of memory"}))
    with pytest.raises(ocr.OcrFailedError, match="CUDA out of memory"):
        bf.reocr_pdf(mirror, "aaKey2020", "paper.pdf", method="ocr", dpi=300)
    assert bf.read_ledger(mirror / "aaKey2020", REOCR_VARIANT).entries == []
