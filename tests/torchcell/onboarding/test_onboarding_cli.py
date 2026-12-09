# tests/torchcell/onboarding/test_onboarding_cli.py
# [[tests.torchcell.onboarding.test_onboarding_cli]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/onboarding/test_onboarding_cli.py
"""The command line's own helpers: batch files, status lines, reopening a stage."""

import fcntl
import gzip
import json
from pathlib import Path

import pytest

from torchcell.onboarding import __main__ as cli
from torchcell.onboarding import reocr
from torchcell.onboarding.__main__ import (
    instruction_command,
    read_batch,
    reocr_command,
    reopen,
    status_line,
)
from torchcell.onboarding.config import OcrConfig, PipelineConfig
from torchcell.onboarding.run_ledger import read_events
from torchcell.onboarding.state import (
    Candidate,
    CandidateRun,
    ReocrRecord,
    ReocrRequest,
    StageName,
    StageStatus,
    load_run,
    now,
    run_dir,
    save_run,
)


@pytest.fixture(autouse=True)
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))


def blocked_run() -> CandidateRun:
    run = CandidateRun(
        candidate=Candidate(slug="boer2010", row_name="Boer 2010", doi="10.1/x"),
        worktree="/wt",
    )
    run.stages[StageName.mirror].status = StageStatus.passed
    loader = run.stages[StageName.loader]
    loader.status = StageStatus.blocked
    loader.attempts = 2
    loader.session_id = "abc"
    loader.transcripts = ["loader_1.jsonl", "loader_2.jsonl"]
    loader.cost_usd = 3.5
    return run


def test_read_batch_derives_a_slug_only_when_the_row_gives_none(tmp_path: Path) -> None:
    path = tmp_path / "batch.json"
    path.write_text(
        json.dumps(
            [
                {"row_name": "Albert 2018 (eQTL in 1,012 segregants)", "doi": "10.1/a"},
                {"row_name": "de Boer 2020 (GPRA)", "doi": "10.1/b", "slug": "deboer"},
            ]
        )
    )
    assert [(c.slug, c.doi) for c in read_batch(path)] == [
        ("albert2018", "10.1/a"),
        ("deboer", "10.1/b"),
    ]


def test_status_line_gives_slug_cost_and_every_stage_in_order() -> None:
    line = status_line(blocked_run())
    assert line.startswith(
        "boer2010               $   3.50  mirror=passed gate=pending"
    )
    assert "loader=blocked" in line
    assert line.split()[3:] == [
        f"{n}={blocked_run().stages[n].status}" for n in StageName
    ]


def test_reopen_resets_the_session_and_keeps_the_earlier_transcripts() -> None:
    run = blocked_run()
    reopen(run, StageName.loader)
    saved = load_run("boer2010").stages[StageName.loader]
    assert (saved.status, saved.attempts, saved.session_id) == (
        StageStatus.pending,
        0,
        None,
    )
    assert saved.transcripts == ["loader_1.jsonl", "loader_2.jsonl"]
    assert saved.cost_usd == 3.5
    assert load_run("boer2010").stages[StageName.mirror].status is StageStatus.passed


def test_reopen_records_when_so_the_gate_check_can_ask_for_a_new_verdict() -> None:
    run = blocked_run()
    assert run.stages[StageName.loader].reopened_at is None
    before = now()
    reopen(run, StageName.loader)
    stamp = load_run("boer2010").stages[StageName.loader].reopened_at
    assert stamp is not None and before <= stamp <= now()


def test_reocr_command_submits_records_and_reopens_the_next_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = blocked_run()
    run.citation_key = "boerKey2010"
    for name in (StageName.gate, StageName.host, StageName.raw):
        run.stages[name].status = StageStatus.passed
    save_run(run)
    submitted: list[tuple[ReocrRequest, StageName, str, int]] = []

    def fake_submit(
        run: CandidateRun,
        request: ReocrRequest,
        stage: StageName,
        config: OcrConfig,
        *,
        method: str,
        dpi: int,
    ) -> ReocrRecord:
        submitted.append((request, stage, method, dpi))
        return ReocrRecord(
            request=request,
            stage=stage,
            method=method,
            dpi=dpi,
            tier="standard",
            variant=f"mineru-4.2.3-standard-{method}-dpi{dpi}",
            job=8700,
            log="/log/reocr_8700.log",
            submitted_at="t",
        )

    monkeypatch.setattr(reocr, "submit_reocr", fake_submit)
    request = ReocrRequest(file="paper.pdf", page=2, lost_value="leu2 delta 1")
    said = reocr_command("boer2010", request, PipelineConfig(), None, "ocr", 400)
    assert said == (
        "re-OCR of paper.pdf into ocr/mineru-4.2.3-standard-ocr-dpi400 submitted as "
        "slurm job 8700 (/log/reocr_8700.log); loader pending until it ends"
    )
    assert submitted == [(request, StageName.loader, "ocr", 400)]
    saved = load_run("boer2010")
    assert [r.job for r in saved.reocr] == [8700]
    loader = saved.stages[StageName.loader]
    assert (loader.status, loader.session_id, loader.attempts) == (
        StageStatus.pending,
        None,
        0,
    )


def test_reocr_command_leaves_the_stage_blocked_when_sbatch_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save_run(blocked_run())

    def refused(
        run: CandidateRun,
        request: ReocrRequest,
        stage: StageName,
        *a: object,
        **k: object,
    ) -> ReocrRecord:
        return ReocrRecord(
            request=request,
            stage=stage,
            method="ocr",
            dpi=300,
            tier="standard",
            variant="v",
            submitted_at="t",
            error="sbatch failed: invalid gres",
            surfaced=True,
        )

    monkeypatch.setattr(reocr, "submit_reocr", refused)
    request = ReocrRequest(file="paper.pdf", page=2, lost_value="x")
    said = reocr_command(
        "boer2010", request, PipelineConfig(), StageName.loader, "ocr", 300
    )
    assert said == "not submitted: sbatch failed: invalid gres"
    saved = load_run("boer2010")
    assert saved.stages[StageName.loader].status is StageStatus.blocked
    assert saved.reocr[0].error == "sbatch failed: invalid gres"


def test_read_batch_carries_a_bacterial_organism_to_the_branch(tmp_path: Path) -> None:
    path = tmp_path / "batch.json"
    path.write_text(
        json.dumps(
            [
                {
                    "row_name": "Goodall 2018 (TraDIS essentiality)",
                    "doi": "10.1128/mBio.02096-17",
                    "slug": "goodall2018",
                    "organism": "ecoli",
                },
                {"row_name": "Lim 2025 (TALE)", "doi": "10.1/p", "organism": "pputida"},
            ]
        )
    )
    batch = read_batch(path)
    assert [(c.organism, c.branch) for c in batch] == [
        ("ecoli", "feat/ecoli-goodall2018"),
        ("pputida", "feat/pputida-lim2025"),
    ]


def passed_run(worktree: Path) -> CandidateRun:
    run = CandidateRun(
        candidate=Candidate(
            slug="lee2014", row_name="Lee 2014", doi="10.1/l", organism="ecoli"
        ),
        worktree=str(worktree),
        issue=1400,
    )
    for name in StageName:
        run.stages[name].status = StageStatus.passed
        run.stages[name].session_id = f"old-{name}"
    save_run(run)
    return run


class FakeGh:
    """Records ``gh`` calls; ``issue list`` answers with the given issues."""

    def __init__(self, issues: list[dict[str, object]] | None = None) -> None:
        """Hold the issues ``issue list`` returns."""
        self.calls: list[list[str]] = []
        self.issues = issues or []

    def __call__(self, args: list[str]) -> str:
        """Record the call and answer it."""
        self.calls.append(args)
        return json.dumps(self.issues) if args[:2] == ["issue", "list"] else ""


def test_a_ruling_reopens_the_named_stage_logs_it_and_comments_on_the_issue(
    tmp_path: Path,
) -> None:
    passed_run(tmp_path)
    gh = FakeGh()
    ruling = "Use the existing FitnessExperiment.\n\nDrop the new leaf."
    said = instruction_command(
        "lee2014",
        StageName.loader,
        ruling,
        "owner",
        run_gh=gh,
        pipeline=("abc123def", False),
    )
    assert said == (
        "loader reopened with an owner ruling; reset 6 later stage(s): schema, "
        "register, build, review, pr, ci; ledger event written; issue: commented on "
        "#1400"
    )
    run = load_run("lee2014")
    assert run.next_stage() is StageName.loader
    assert run.stages[StageName.loader].instruction.endswith(ruling)
    assert run.stages[StageName.gate].status is StageStatus.passed
    assert all(
        run.stages[n].status is StageStatus.pending
        for n in list(StageName)[list(StageName).index(StageName.loader) :]
    )
    events = [e for e in read_events() if e.kind == "instruction"]
    assert len(events) == 1
    assert (
        events[0].slug,
        events[0].stage,
        events[0].message,
        events[0].instruction_source,
    ) == ("lee2014", "loader", ruling, "owner")
    assert events[0].pipeline_commit == "abc123def"
    assert gh.calls == [
        [
            "issue",
            "comment",
            "1400",
            "--body",
            "**Owner ruling** for stage `loader`:\n\n"
            "> Use the existing FitnessExperiment.\n>\n> Drop the new leaf.\n\n"
            "The `loader` stage is reopened with this ruling as its instruction; "
            "`schema`, `register`, `build`, `review`, `pr`, `ci` are reset to "
            "pending, so the branch is reworked and its pull request updated.",
        ]
    ]


def test_an_operator_instruction_is_labeled_as_one_everywhere(tmp_path: Path) -> None:
    """The issue, the ledger, the log line and the session see an operator, not the
    owner.
    """
    passed_run(tmp_path)
    gh = FakeGh()
    text = "Re-read Table S2 and store the 12 control wells."
    said = instruction_command(
        "lee2014", StageName.loader, text, "operator", run_gh=gh, pipeline=("a", False)
    )
    assert said is not None and said.startswith(
        "loader reopened with an operator instruction (not an owner ruling); reset 6 "
    )
    assert "owner ruling;" not in said
    (event,) = [e for e in read_events() if e.kind == "instruction"]
    assert (event.instruction_source, event.message) == ("operator", text)
    assert gh.calls[0][-1] == (
        "**Operator instruction (not an owner ruling)** for stage `loader`:\n\n"
        "> Re-read Table S2 and store the 12 control wells.\n\n"
        "The `loader` stage is reopened with this instruction as its instruction; "
        "`schema`, `register`, `build`, `review`, `pr`, `ci` are reset to "
        "pending, so the branch is reworked and its pull request updated."
    )
    loader = load_run("lee2014").stages[StageName.loader]
    assert loader.instruction.startswith("OPERATOR INSTRUCTION (not an owner ruling).")
    assert "OWNER RULING" not in loader.instruction


def test_a_ruling_without_an_issue_finds_it_or_says_none_exists(tmp_path: Path) -> None:
    run = passed_run(tmp_path)
    run.issue = None
    save_run(run)
    gh = FakeGh([{"number": 77, "title": "Onboarding: Lee 2014"}])
    said = instruction_command(
        "lee2014", StageName.ci, "x", "owner", run_gh=gh, pipeline=("abc", False)
    )
    assert said is not None and said.endswith("issue: commented on #77")
    assert load_run("lee2014").issue == 77
    run = load_run("lee2014")
    run.issue = None
    save_run(run)
    said = instruction_command(
        "lee2014", StageName.ci, "x", "owner", run_gh=FakeGh(), pipeline=("abc", False)
    )
    assert said is not None and said.endswith("issue: no tracking issue yet")


def test_a_ruling_waits_on_an_earlier_stage_that_has_not_passed(tmp_path: Path) -> None:
    run = passed_run(tmp_path)
    run.stages[StageName.gate].status = StageStatus.blocked
    save_run(run)
    said = instruction_command(
        "lee2014",
        StageName.review,
        "x",
        "operator",
        run_gh=FakeGh(),
        pipeline=("abc", False),
    )
    assert said is not None and said.endswith("; runs after gate, which has not passed")


def test_a_ruling_on_a_held_candidate_changes_nothing(tmp_path: Path) -> None:
    passed_run(tmp_path)
    with (run_dir("lee2014") / "run.lock").open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert (
            instruction_command(
                "lee2014",
                StageName.loader,
                "x",
                "owner",
                run_gh=FakeGh(),
                pipeline=("a", False),
            )
            is None
        )
    assert load_run("lee2014").next_stage() is None


def test_retry_reads_the_ruling_file_and_refuses_an_incomplete_ruling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[tuple[str, StageName, str, str]] = []

    def fake(slug: str, stage: StageName, text: str, source: str) -> str:
        seen.append((slug, stage, text, source))
        return "ok"

    monkeypatch.setattr(cli, "instruction_command", fake)
    ruling = tmp_path / "ruling.md"
    ruling.write_text("Rework the loader.\n")
    argv = ["x", "retry", "--slug", "lee2014", "--stage", "loader"]
    monkeypatch.setattr(
        "sys.argv", [*argv, "--source", "owner", "--instruction-file", str(ruling)]
    )
    cli.main()
    monkeypatch.setattr(
        "sys.argv", [*argv, "--source", "operator", "--instruction", "Re-read S2"]
    )
    cli.main()
    assert seen == [
        ("lee2014", StageName.loader, "Rework the loader.\n", "owner"),
        ("lee2014", StageName.loader, "Re-read S2", "operator"),
    ]
    assert capsys.readouterr().out == "lee2014: ok\nlee2014: ok\n"
    for bad in (
        argv,
        [*argv, "--instruction", "y"],
        [*argv, "--source", "owner"],
        ["x", "retry", "--slug", "lee2014", "--source", "owner", "--instruction", "y"],
        [*argv, "--slug", "other", "--source", "owner", "--instruction", "y"],
        [*argv, "--tag", "needs-genome", "--source", "owner", "--instruction", "y"],
    ):
        monkeypatch.setattr("sys.argv", bad)
        with pytest.raises(
            SystemExit,
            match="an instruction needs exactly one --slug, --stage, --source",
        ):
            cli.main()
    monkeypatch.setattr("sys.argv", [*argv, "--source", "agent", "--instruction", "y"])
    with pytest.raises(SystemExit):
        cli.main()
    assert len(seen) == 2


def test_genome_command_prints_the_lookup_and_fetches_no_sequence(
    tmp_path: Path,
) -> None:
    """Y55's shape on 2026-12-08: one assembly with a GFF beside one without."""
    listing = "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/{}/md5checksums.txt"
    annotated = "GCA_903819135.2_Y55_Assembly_v2"
    bare = "GCA_025434875.2_ASM2543487v2"
    pages = {
        "https://api.ncbi.nlm.nih.gov/datasets/v2/genome/taxon/4932/dataset_report"
        "?filters.search_text=Y55&page_size=200": json.dumps(
            {
                "reports": [
                    {
                        "accession": stem.split("_")[0] + "_" + stem.split("_")[1],
                        "organism": {"infraspecific_names": {"strain": strain}},
                        "assembly_info": {
                            "assembly_name": name,
                            "assembly_level": "Chromosome",
                            "submitter": "A University",
                        },
                    }
                    for stem, name, strain in (
                        (annotated, "Y55 Assembly v2", "Y55"),
                        (bare, "ASM2543487v2", "Y55"),
                        ("GCA_000000009.1_X", "X", "Y55-derived"),
                    )
                ]
            }
        ).encode(),
        listing.format(f"903/819/135/{annotated}"): (
            f"a  ./{annotated}_genomic.fna.gz\nb  ./{annotated}_genomic.gff.gz\n"
        ).encode(),
        listing.format(f"903/819/135/{annotated}").replace(
            "md5checksums.txt", f"{annotated}_genomic.gff.gz"
        ): gzip.compress(b"chrI\tx\tgene\t1\t4\t.\t+\t.\tID=g1\n"),
        listing.format(f"025/434/875/{bare}"): (
            f"a  ./{bare}_genomic.fna.gz\n"
        ).encode(),
    }
    read: list[str] = []

    def get(url: str) -> bytes:
        read.append(url)
        return pages[url]

    text = cli.genome_command("scerevisiae", "Y55", get=get, today="2026-12-08")
    directory = "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA"
    assert text.splitlines() == [
        "Y55: annotated (GCA_903819135.2 Y55 Assembly v2 (Chromosome, A University); "
        "GCA_025434875.2 ASM2543487v2 (Chromosome, A University))",
        "  GCA_903819135.2 Y55 Assembly v2 (Chromosome, A University): fasta=True "
        f"gff=True {directory}/903/819/135/{annotated}",
        "  GCA_025434875.2 ASM2543487v2 (Chromosome, A University): fasta=True "
        f"gff=False {directory}/025/434/875/{bare}",
        "  not this strain: Y55-derived",
        "  in the tier: no",
    ]
    assert len(read) == 4 and all("genomic.fna" not in url for url in read)
