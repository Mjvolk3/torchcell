# tests/torchcell/candidates/test_cli.py
# [[tests.torchcell.candidates.test_cli]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/candidates/test_cli.py
"""``candidate-gate`` end to end on a fixture table, tier, mirror, store and verdict dir.

The table script, the module index, the commit and the date are swapped for fixtures; the
D2Cell row runs against its real settled-row finding.
"""

import json
import runpy
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from tests.torchcell.candidates._builders import (
    COMMIT,
    admissible_verdict,
    aggregation,
    compendium_paper,
    evidence,
    fitness_record,
    sha,
    source,
    verdict,
    write_assembly_set,
    write_mirror,
    write_store,
)
from torchcell.candidates import cli, findings, gates, store
from torchcell.candidates.verdict import GateResult
from torchcell.datasets.ecoli import li2024
from torchcell.sequence.genome.registry import ECOLI_K12_MG1655

ROW: dict[str, Any] = {
    "name": "Fixture 2020",
    "organism": "E. coli",
    "citation": "Fixture A. A screen. J 2020",
    "url": "https://doi.org/10.1000/fixture",
    "klass": "Transposon fitness",
    "genotypes": "MG1655 mutants",
    "env": "1 condition",
    "phenotype": "fitness",
    "seq_basis": "K-12+transposon",
    "modality": "transposon insertion",
    "why": "a screen",
    "accession": "none",
    "accession_confirmed": True,
    "status": "candidate",
    "schema_need": "",
}
ROWS = [
    ROW,
    {
        **ROW,
        "name": "D2Cell 2026",
        "url": f"https://doi.org/{li2024.PAPER_DOI}",
        "status": "aggregation",
    },
    {**ROW, "name": "No DOI 2021", "url": "https://zenodo.org/records/1"},
    {**ROW, "name": "Orphan 2022", "url": "https://doi.org/10.1000/orphan"},
    {
        **ROW,
        "name": "Hostless 2023",
        "url": "https://doi.org/10.1000/hostless",
        "genotypes": "wild type",
        "seq_basis": "none",
    },
]


class FixedDate(date):
    """date.today() pinned to the plan's date."""

    @classmethod
    def today(cls) -> "FixedDate":
        """2026-10-10."""
        return cls(2026, 10, 10)


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Fixture table script, module index, tier, raw mirror, store dir; pinned commit/date."""
    script = tmp_path / "table.py"
    script.write_text(
        "from pydantic import BaseModel, ConfigDict\n\n\n"
        "class Candidate(BaseModel):\n"
        "    model_config = ConfigDict(extra='allow')\n\n\n"
        f"CANDIDATES = [Candidate(**row) for row in {ROWS!r}]\n"
    )
    monkeypatch.setitem(cli.TABLE_SCRIPTS, "bacteria", script)
    datasets = tmp_path / "repo" / "torchcell" / "datasets"
    datasets.mkdir(parents=True)
    (datasets / "fixture.py").write_text(
        'CITATION_KEY = "fixtureKey2020"\nDOI = "10.1000/fixture"\n'
    )
    (datasets / "hostless.py").write_text(
        'CITATION_KEY = "hostlessKey2023"\nDOI = "10.1000/hostless"\n'
    )
    index = gates.module_index(datasets)
    monkeypatch.setattr(gates, "module_index", lambda: index)
    monkeypatch.setattr(cli, "git_commit", lambda: COMMIT)
    monkeypatch.setattr(cli, "date", FixedDate)
    monkeypatch.setattr(cli, "DOI_TO_PMID_CACHE", tmp_path / "no-cache.json")
    root = tmp_path / "data"
    write_assembly_set(root, ECOLI_K12_MG1655)
    write_mirror(root, "torchcell-raw", "fixtureKey2020", {"data/t.csv": b"a,b\n1,2\n"})
    write_mirror(root, "torchcell-raw", "hostlessKey2023", {"data/h.csv": b"a\n1\n"})
    return {"root": root, "store": tmp_path / "verdicts", "tmp": tmp_path}


def run(env: dict[str, Path], *argv: str) -> int:
    """main() with the fixture store dir."""
    return cli.main(["--store-dir", str(env["store"]), *argv])


def test_schema(capsys: pytest.CaptureFixture[str]) -> None:
    """The schema subcommand prints the verdict's JSON schema."""
    assert cli.main(["schema"]) == 0
    assert json.loads(capsys.readouterr().out)["title"] == "CandidateVerdict"


def test_validate_refuses_with_the_field_and_stores_a_good_one(
    env: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """A gap without an issue names gates.4; a valid file is written with --write."""
    good = admissible_verdict(gap_issue=854)
    broken = json.loads(good.model_dump_json())
    broken["gates"][4]["issue"] = None
    bad_path = env["tmp"] / "bad.json"
    bad_path.write_text(json.dumps(broken))
    assert run(env, "validate", str(bad_path)) == 1
    assert capsys.readouterr().out == (
        "refused: gates.4: Value error, G5: a 'gap' must name its issue\n"
    )
    good_path = env["tmp"] / "good.json"
    good_path.write_text(good.model_dump_json())
    assert run(env, "validate", str(good_path), "--write") == 0
    out = capsys.readouterr().out
    assert (
        "  G5 gap (#854): G5 gap\n  zotero item: present\n  outcome: admissible_with_gaps\n"
        in out
    )
    assert store.read_verdict("keyPaper2020", env["store"]) == good


def test_gate_a_primary_row_end_to_end(
    env: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """G1..G5 pass on the fixture row; --write stores the verdict."""
    code = run(
        env,
        "gate",
        "--row",
        "Fixture 2020",
        "--data-root",
        str(env["root"]),
        "--phenotype-class",
        "FitnessPhenotype",
        "--compound",
        "glucose",
        "--write",
    )
    assert code == 0
    assert capsys.readouterr().out == (
        "Fixture 2020  [bacteria]  fixtureKey2020\n"
        "  G1 pass: primary: status='candidate', klass='Transposon fitness', no "
        "aggregation marker\n"
        "  G2 pass: assembly_set: MG1655 -> ecoli_K12_MG1655_ASM584v2 resolves and reads\n"
        "  G3 pass: 1 file(s) in raw, 0 worksheet row(s) counted; all intact\n"
        "  G4 pass: no key held by another module (0 mention(s)); no PMID check; values "
        "not compared (no dev store named)\n"
        "  G5 pass: FitnessPhenotype exists; compounds resolve\n"
        "  zotero item: absent\n"
        "  outcome: admissible\n"
        f"wrote {env['store'] / 'fixtureKey2020.json'}\n"
    )
    stored = store.read_verdict("fixtureKey2020", env["store"])
    assert (stored.decided_at, stored.torchcell_commit, stored.passing) == (
        "2026-10-10",
        COMMIT,
        True,
    )


def test_gate_by_citation_key_and_json(
    env: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """--citation-key alone finds the row by its DOI; --json prints the verdict."""
    assert (
        run(
            env,
            "gate",
            "--citation-key",
            "fixtureKey2020",
            "--data-root",
            str(env["root"]),
            "--json",
        )
        == 0
    )
    printed = json.loads(capsys.readouterr().out)
    assert (printed["row_name"], printed["gates"][4]["outcome"]) == (
        "Fixture 2020",
        "unmeasured",
    )


def test_gate_d2cell_is_refused_at_g1(
    env: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """The real D2Cell finding fails G1 as a transcription; exit 1, every gate still runs."""
    code = run(
        env,
        "gate",
        "--row",
        "D2Cell 2026",
        "--citation-key",
        li2024.CITATION_KEY,
        "--data-root",
        str(env["root"]),
    )
    assert code == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].startswith(
        "  G1 fail: transcription: every database value is the output"
    )
    assert lines[2:] == [
        "  G2 pass: assembly_set: MG1655 -> ecoli_K12_MG1655_ASM584v2 resolves and reads",
        "  G3 unmeasured: no manifest in the literature or the raw mirror",
        "  G4 pass: no key held by another module (0 mention(s)); no PMID check; "
        "values not compared (no dev store named)",
        "  G5 unmeasured: not evaluated: no --phenotype-class",
        "  zotero item: absent",
        "  outcome: refused",
    ]


def test_gate_inventories_the_deposit_after_the_host_check_refuses(
    env: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """A row naming no host fails G2 and is refused; G3, G4 and G5 still report."""
    code = run(
        env,
        "gate",
        "--row",
        "Hostless 2023",
        "--data-root",
        str(env["root"]),
        "--phenotype-class",
        "FitnessPhenotype",
        "--write",
    )
    assert code == 1
    written = store.read_verdict("hostlessKey2023", env["store"])
    assert [(g.gate, g.outcome) for g in written.gates] == [
        ("G1", "pass"),
        ("G2", "fail"),
        ("G3", "pass"),
        ("G4", "pass"),
        ("G5", "pass"),
    ]
    assert written.outcome == "refused"
    assert written.g3 is not None and [f.path for f in written.g3.files] == [
        "data/h.csv"
    ]
    assert [g.gate for g in written.outstanding] == ["G2"]


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        ((), "gate needs --row or --citation-key"),
        (
            ("--row", "No DOI 2021"),
            "No DOI 2021: no DOI in its url; pass --citation-key",
        ),
        (
            ("--row", "Orphan 2022"),
            "Orphan 2022: no module or mirror files 10.1000/orphan",
        ),
        (("--row", "Nothing"), "row 'Nothing': 0 prefix matches (none)"),
        (
            ("--row", "D2Cell 2026", "--citation-key", "wrongKey"),
            "finding is filed under",
        ),
        (("--citation-key", "unknownKey"), "unknownKey: 0 rows carry its DOI(s) []"),
    ],
)
def test_gate_usage_errors(
    env: dict[str, Path],
    capsys: pytest.CaptureFixture[str],
    argv: tuple[str, ...],
    message: str,
) -> None:
    """Every refusal to act exits 2 with the reason on stderr."""
    assert run(env, "gate", "--data-root", str(env["root"]), *argv) == 2
    assert message in capsys.readouterr().err


def test_inventory(env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    """A deposit prints its record; a key with none exits 1."""
    assert (
        run(
            env,
            "inventory",
            "--citation-key",
            "fixtureKey2020",
            "--data-root",
            str(env["root"]),
        )
        == 0
    )
    captured = capsys.readouterr()
    assert json.loads(captured.out)["files"][0]["sha256_disk"] == sha(b"a,b\n1,2\n")
    assert captured.err == "1 file(s) in raw, 0 worksheet row(s) counted; all intact\n"
    assert (
        run(env, "inventory", "--citation-key", "none", "--data-root", str(env["root"]))
        == 1
    )
    assert (
        capsys.readouterr().out
        == "none: no manifest in the literature or the raw mirror\n"
    )


def _released(env: dict[str, Path], text: str, name: str = "released.csv") -> Path:
    path = env["tmp"] / name
    path.write_text(text)
    return path


def _overlap_args(env: dict[str, Path], store_dir: Path, released: Path) -> list[str]:
    return [
        "overlap",
        "--citation-key",
        "fixtureKey2020",
        "--released",
        str(released),
        "--store",
        str(store_dir),
        "--sample-path",
        "experiment.phenotype.screen_id",
        "--key-path",
        "experiment.genotype.perturbations.0.systematic_gene_name",
        "--value-path",
        "experiment.phenotype.environment_response",
        "--tolerance",
        "0.05",
    ]


def test_overlap_folds_a_subsumption_into_the_verdict(
    env: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """A released column inside a served sample fails G4; G5 keeps its result."""
    assert (
        run(
            env,
            "gate",
            "--row",
            "Fixture 2020",
            "--data-root",
            str(env["root"]),
            "--phenotype-class",
            "FitnessPhenotype",
            "--write",
        )
        == 0
    )
    dev = env["tmp"] / "dev"
    write_store(
        dev,
        [
            fitness_record("s1", "b0001", 0.11),
            fitness_record("s1", "b0002", -1.0),
            fitness_record("s2", "b0001", 0.9),
            fitness_record("s2", "b0002", 0.2),
        ],
    )
    released = _released(env, "column,key,value\nlysine,b0001,0.1\nlysine,b0002,-1.0\n")
    capsys.readouterr()
    assert run(env, *_overlap_args(env, dev, released), "--write") == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0] == (
        "lysine: best s1 max|d| 0.01 over 2 keys; runner-up s2 margin 1.19"
    )
    updated = store.read_verdict("fixtureKey2020", env["store"])
    assert [g.outcome for g in updated.gates] == [
        "pass",
        "pass",
        "pass",
        "fail",
        "pass",
    ]
    assert updated.g5 is not None and updated.outcome == "refused"
    assert updated.g4_value is not None and updated.g4_value.records_read == 4


def test_overlap_refusals(
    env: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """A dirty store exits 1; a bad header or a verdict without G4-key exits 2."""
    store.write_verdict(admissible_verdict(citation_key="fixtureKey2020"), env["store"])
    dirty = env["tmp"] / "dirty"
    write_store(dirty, [], dirty=True)
    good = _released(env, "column,key,value\nc,k,1\n")
    assert run(env, *_overlap_args(env, dirty, good)) == 1
    assert capsys.readouterr().out.startswith("refused: ")
    bad = _released(env, "col,key,value\nc,k,1\n", "bad.csv")
    assert run(env, *_overlap_args(env, dirty, bad)) == 2
    assert "header must be column,key,value" in capsys.readouterr().err
    store.write_verdict(verdict(citation_key="fixtureKey2020"), env["store"])
    clean = env["tmp"] / "clean"
    write_store(clean, [fitness_record("s", "k", 1.0)])
    assert run(env, *_overlap_args(env, clean, good)) == 2
    assert "G4-key was not run" in capsys.readouterr().err


def test_ledger_print_and_append(
    env: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """--print renders; otherwise the section is appended to the note."""
    store.write_verdict(verdict(), env["store"])
    assert run(env, "ledger", "--date", "2026-10-10", "--print") == 0
    assert capsys.readouterr().out.startswith("## 2026.10.10 - Candidate gate ledger\n")
    note = env["tmp"] / "ledger.md"
    note.write_text("intro\n")
    assert run(env, "ledger", "--date", "2026-10-10", "--note", str(note)) == 0
    assert note.read_text().count("| keyPaper2020 | bacteria | Key 2020 |") == 1


def test_audit_states(env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    """ok, drift, quote-missing, binary and absent, read against the mirrors."""
    library = env["root"] / "torchcell-library" / "keyPaper2020"
    library.mkdir(parents=True)
    text = "The study measured\nfifty strains in tri­plicate.".encode()
    (library / "paper.md").write_bytes(text)
    (library / "si.bin").write_bytes(b"\xff\xfe\x00")
    items = (
        evidence("fifty strains in triplicate.", digest=sha(text)),
        evidence("not in the text", digest=sha(text)),
        evidence("x", digest="0" * 64),
        evidence("x", uri="si.bin", digest=sha(b"\xff\xfe\x00")),
        evidence("x", uri="missing.md"),
    )
    gates_ = list(verdict().gates)
    gates_[0] = GateResult(gate="G1", outcome="fail", reason="r", evidence=items)
    store.write_verdict(verdict(gates=tuple(gates_)), env["store"])
    assert run(env, "audit", "--data-root", str(env["root"])) == 1
    assert capsys.readouterr().out == (
        f"keyPaper2020: quote-missing: {library / 'paper.md'}\n"
        f"keyPaper2020: drift: {library / 'paper.md'}\n"
        "keyPaper2020: absent: keyPaper2020/missing.md\n"
        "absent 1, binary 1, drift 1, ok 1, quote-missing 1\n"
    )


def test_audit_clean_and_status(
    env: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """No evidence audits clean; status counts outcomes."""
    store.write_verdict(admissible_verdict(), env["store"])
    store.write_verdict(verdict(citation_key="other"), env["store"])
    assert run(env, "audit", "--data-root", str(env["root"])) == 0
    assert capsys.readouterr().out == "no evidence\n"
    assert run(env, "status") == 0
    assert capsys.readouterr().out == (
        f"2 verdict(s) in {env['store']}\n  admissible: 1\n  refused: 1\n"
    )


def test_data_root_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """DATA_ROOT from the environment; unset (and no .env) is a usage error."""
    monkeypatch.setattr(cli, "load_dotenv", lambda path: False)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    assert cli.data_root(None) == str(tmp_path)
    assert cli.data_root("/given") == "/given"
    monkeypatch.delenv("DATA_ROOT")
    assert cli.main(["inventory", "--citation-key", "k"]) == 2
    assert (
        capsys.readouterr().err
        == "candidate-gate: DATA_ROOT is not set; pass --data-root\n"
    )


def test_load_doi_to_pmid(tmp_path: Path) -> None:
    """The cache is lowercased by DOI; an absent cache is None."""
    path = tmp_path / "doi2pmid.json"
    assert cli.load_doi_to_pmid(path) is None
    path.write_text(json.dumps({"10.1000/ABC": 123}))
    assert cli.load_doi_to_pmid(path) == {"10.1000/abc": "123"}


def test_real_table_scripts_load() -> None:
    """Both committed table scripts import and project onto CandidateRow."""
    bacteria = cli.table_rows("bacteria", cli.load_table_module("bacteria"))
    yeast = cli.table_rows("yeast", cli.load_table_module("yeast"))
    assert gates.find_row(bacteria, "CeCaFDB").name == "CeCaFDB flux compendium"
    assert {r.table for r in bacteria} == {"bacteria"}
    assert {r.organism for r in yeast} == {"S. cerevisiae"}


def test_module_entry_point_exits_with_mains_code(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``python -m torchcell.candidates`` runs main and exits with its code."""
    monkeypatch.setattr(sys, "argv", ["candidate-gate", "schema"])
    with pytest.raises(SystemExit) as exited:
        runpy.run_module("torchcell.candidates.__main__", run_name="__main__")
    assert exited.value.code == 0
    assert json.loads(capsys.readouterr().out)["title"] == "CandidateVerdict"


# --------------------------------------------------------------------------- #
# --decomposition (plan decision 16)
# --------------------------------------------------------------------------- #
@pytest.fixture
def aggregation_finding(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fixture row read as an aggregation of four studies."""
    finding = gates.SourceKindFinding(
        row_name="Fixture 2020",
        citation_key="fixtureKey2020",
        source_kind="aggregation",
        reason="a compendium",
        evidence=(evidence(),),
        aggregation=aggregation(4),
    )
    monkeypatch.setattr(
        findings, "finding_for", lambda row: finding if row == "Fixture 2020" else None
    )


def write_decomposition(env: dict[str, Path], key: str = "fixtureKey2020") -> Path:
    """An audit results file decomposing ``key`` into one loadable study and itself."""
    record = gates.DecompositionRecord(
        citation_key=key,
        sources=(
            source(),
            compendium_paper("doi:10.1000/fixture", doi="10.1000/fixture"),
        ),
    )
    path = env["tmp"] / "audit.json"
    path.write_text(json.dumps({"decompositions": [record.model_dump(mode="json")]}))
    return path


def test_gate_folds_the_decomposition_into_the_verdict(
    env: dict[str, Path], capsys: pytest.CaptureFixture[str], aggregation_finding: None
) -> None:
    """Counts come from the sources; the summary line and the stored record show them."""
    path = write_decomposition(env)
    code = run(
        env,
        "gate",
        "--row",
        "Fixture 2020",
        "--data-root",
        str(env["root"]),
        "--decomposition",
        str(path),
        "--write",
    )
    assert code == 0
    out = capsys.readouterr().out
    assert (
        "  aggregation: 2 source studies named by 'Publication'; values re_measured; "
        "mirrored 2; net-new vs served 1\n"
        "  decomposition: 2 studies; loadable from own release 1 (1 scriptable, 0 "
        "walled); compendium-only 1; loaded as own dataset 0\n"
    ) in out
    stored = store.read_verdict("fixtureKey2020", env["store"])
    assert stored.aggregation is not None
    assert stored.aggregation.sources is not None
    assert [s.source_label for s in stored.aggregation.sources] == [
        "doi:10.1/a",
        "doi:10.1000/fixture",
    ]


@pytest.mark.parametrize(
    ("key", "row", "message"),
    [
        ("otherKey", "Fixture 2020", "holds no decomposition for fixtureKey2020"),
        ("fixtureKey2020", "Fixture 2020", "G1 settled on 'primary'"),
    ],
)
def test_gate_decomposition_refusals(
    env: dict[str, Path],
    capsys: pytest.CaptureFixture[str],
    key: str,
    row: str,
    message: str,
) -> None:
    """A file without the key, or a primary row, exits 2 with the reason."""
    path = write_decomposition(env, key)
    code = run(
        env,
        "gate",
        "--row",
        row,
        "--data-root",
        str(env["root"]),
        "--decomposition",
        str(path),
    )
    assert code == 2
    assert message in capsys.readouterr().err


def test_gate_flags_a_compendium_derived_copy(
    env: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """--derived-from-compendium with its note is stored, printed, and decides no gate."""
    code = run(
        env,
        "gate",
        "--row",
        "Fixture 2020",
        "--data-root",
        str(env["root"]),
        "--phenotype-class",
        "FitnessPhenotype",
        "--derived-from-compendium",
        "compendiumKey2021",
        "--compendium-note",
        "re-normalized across studies",
        "--write",
    )
    assert code == 0
    out = capsys.readouterr().out
    assert (
        "  derived from compendium: compendiumKey2021: re-normalized across studies\n"
        "  zotero item: absent\n"
        "  outcome: admissible\n"
    ) in out
    stored = store.read_verdict("fixtureKey2020", env["store"])
    assert stored.derived_from_compendium is not None
    assert stored.derived_from_compendium.model_dump() == {
        "citation_key": "compendiumKey2021",
        "note": "re-normalized across studies",
    }
    assert stored.passing


@pytest.mark.parametrize(
    "half",
    [
        ("--derived-from-compendium", "compendiumKey2021"),
        ("--compendium-note", "re-normalized across studies"),
    ],
)
def test_gate_compendium_flags_go_together(
    env: dict[str, Path], capsys: pytest.CaptureFixture[str], half: tuple[str, str]
) -> None:
    """One of the two compendium flags alone exits 2 before any gate runs."""
    code = run(
        env, "gate", "--row", "Fixture 2020", "--data-root", str(env["root"]), *half
    )
    assert code == 2
    assert "go together" in capsys.readouterr().err


def _gate_with_host(env: dict[str, Path], host: str) -> None:
    run(
        env,
        "gate",
        "--row",
        "Fixture 2020",
        "--data-root",
        str(env["root"]),
        "--phenotype-class",
        "FitnessPhenotype",
        "--host",
        host,
        "--write",
    )


def test_rehost_re_evaluates_g2_alone_against_the_current_host_table(
    env: dict[str, Path],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stated strain the table could not place is resolved by a row added later."""
    _gate_with_host(env, "XYZ1")
    before = store.read_verdict("fixtureKey2020", env["store"])
    assert before.outcome == "blocked:provision"
    resolved = gates.HostToken(
        name="XYZ1",
        organism="E. coli",
        pattern=r"(?<!\w)XYZ1(?!\w)",
        assembly_set=ECOLI_K12_MG1655,
        reference_spellings=gates.NO_REFERENCE_SPELLING,
        reference="MG1655",
    )
    monkeypatch.setattr(gates, "HOSTS", (*gates.HOSTS, resolved))
    monkeypatch.setattr(cli, "git_commit", lambda: "f" * 40)
    capsys.readouterr()
    code = run(
        env,
        "rehost",
        "--citation-key",
        "fixtureKey2020",
        "--data-root",
        str(env["root"]),
        "--write",
    )
    assert code == 0
    assert capsys.readouterr().out == (
        "G2 before: blocked: assembly_set: MG1655 -> ecoli_K12_MG1655_ASM584v2 "
        "resolves and reads; XYZ1 has no assembly set (genomes-tier deposit PR "
        "first)\n"
        "G2 after:  pass: assembly_set: MG1655 -> ecoli_K12_MG1655_ASM584v2 resolves "
        "and reads; XYZ1 -> ecoli_K12_MG1655_ASM584v2 resolves and reads; the source "
        "writes 'XYZ1', which is that reference plus the edits the loader states\n"
        "verdict:   blocked:provision -> admissible\n"
        f"wrote {env['store'] / 'fixtureKey2020.json'}\n"
    )
    after = store.read_verdict("fixtureKey2020", env["store"])
    assert after.torchcell_commit == "f" * 40
    assert after.g2 is not None
    assert [(h.name, h.written_as, h.edits_on_reference) for h in after.g2.hosts] == [
        ("MG1655", "MG1655", False),
        ("XYZ1", "XYZ1", True),
    ]
    assert [g for g in after.gates if g.gate != "G2"] == [
        g for g in before.gates if g.gate != "G2"
    ]
    assert (after.g3, after.g4_key, after.g5) == (before.g3, before.g4_key, before.g5)


def test_rehost_adds_a_stated_host_and_writes_nothing_without_the_flag(
    env: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    _gate_with_host(env, "MG1655")
    stored = (env["store"] / "fixtureKey2020.json").read_text()
    capsys.readouterr()
    code = run(
        env,
        "rehost",
        "--citation-key",
        "fixtureKey2020",
        "--data-root",
        str(env["root"]),
        "--host",
        "QQ9",
    )
    assert code == 0
    out = capsys.readouterr().out
    assert out.splitlines()[2] == "verdict:   admissible -> blocked:provision"
    assert "QQ9 has no assembly set" in out.splitlines()[1]
    assert (env["store"] / "fixtureKey2020.json").read_text() == stored


def test_rehost_refuses_a_verdict_whose_g2_was_never_evaluated(
    env: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    store.write_verdict(verdict(citation_key="fixtureKey2020"), env["store"])
    code = run(env, "rehost", "--citation-key", "fixtureKey2020")
    assert code == 2
    assert capsys.readouterr().err == (
        "candidate-gate: fixtureKey2020: G2 was not evaluated (G2 unmeasured)\n"
    )
