# tests/torchcell/onboarding/test_evidence.py
# [[tests.torchcell.onboarding.test_evidence]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/onboarding/test_evidence.py
"""The evidence sweep, on a mirror built in ``tmp_path`` and a mocked network."""

import gzip
import json
import os
import zipfile
from collections.abc import Callable
from pathlib import Path

import httpx
import pandas as pd
import pytest

from torchcell.literature.manifest import ArtifactRecord, Manifest, write_manifest
from torchcell.onboarding import evidence
from torchcell.onboarding.evidence import (
    Accession,
    AggregatorCheck,
    EvidenceSweep,
    Fetcher,
    FileCensus,
    Lead,
    SheetCensus,
    UrlCheck,
    UrlFinding,
)
from torchcell.onboarding.state import Candidate, CandidateRun, StageOutcome, StatusTag

KEY = "siAutomatedMultiplexGenomescale2017"
DOI = "10.1038/ncomms15187"
PIN, SCREENS = evidence.yeastphenome_pin()

Handler = Callable[[httpx.Request], httpx.Response]


class Clock:
    """A clock that advances only when the code sleeps or a test moves it."""

    def __init__(self) -> None:
        """Start at zero with no sleeps."""
        self.t = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        """The current time."""
        return self.t

    def sleep(self, s: float) -> None:
        """Advance by ``s`` and record it."""
        self.sleeps.append(s)
        self.t += s


def fetcher(handler: Handler, *, budget_s: float = 100.0) -> tuple[Fetcher, Clock]:
    """A Fetcher over a mock transport and a fake clock."""
    clock = Clock()
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return Fetcher(client, budget_s=budget_s, clock=clock, sleep=clock.sleep), clock


def record(path: str, role: str, root: Path) -> ArtifactRecord:
    """A manifest record for a file already written under ``root``."""
    return ArtifactRecord(
        path=path, role=role, bytes=(root / path).stat().st_size, sha256="0" * 64
    )


PAPER = """# Automated multiplex genome-scale engineering in yeast

## Results

The genome was downloaded from https://www.yeastgenome.org/ for annotation.

## Data availability

Reads are deposited under SRP072720 and GSE175794. Tables are browsable at
http://www.moseslab.csb.utoronto.ca/louis-f/unsupervised/ and code is at
[https://github.com/mgalardini/2018koyeast](https://github.com/mgalardini/2018koyeast).
Archived copy: https://doi.org/10.5281/zenodo.1313201. Proteomics PXD012345.

## References

1. A. Author. http://example.org/cited/paper.pdf
"""


def build_mirror(tmp_path: Path) -> tuple[Path, Path]:
    """A library key with a paper, an SI markdown, two tables and an archive."""
    key_dir = tmp_path / "torchcell-library" / KEY
    (key_dir / "si").mkdir(parents=True)
    (key_dir / "paper.md").write_text(PAPER)
    (key_dir / "si" / "si1.md").write_text("Supplementary Note\n\nSee E-MTAB-1234.\n")
    frame = pd.DataFrame(
        [["Frequency of all parts", "", ""], ["gene", "before", "after"]]
        + [[f"Y{i:04d}", str(i), str(i * 2)] for i in range(150)]
    )
    frame.to_excel(key_dir / "si" / "si3.xlsx", header=False, index=False)
    (key_dir / "si" / "si4.csv").write_text("a,b\nx,1\n")
    with zipfile.ZipFile(key_dir / "si" / "si5.zip", "w") as archive:
        archive.writestr("tables/scores.tsv", "gene\tscore\n")
        archive.writestr("readme.pdf", b"%PDF")
    (key_dir / "si" / "si6.xlsx").write_bytes(b"not a workbook")
    (key_dir / "images").mkdir()
    (key_dir / "images" / "p1.jpg").write_bytes(b"jpg")
    files = [
        record("paper.md", "paper_ocr", key_dir),
        record("si/si1.md", "si_ocr", key_dir),
        record("si/si3.xlsx", "si_data", key_dir),
        record("si/si4.csv", "si_data", key_dir),
        record("si/si5.zip", "si_data", key_dir),
        record("si/si6.xlsx", "si_data", key_dir),
        record("images/p1.jpg", "ocr_image", key_dir),
    ]
    write_manifest(key_dir, Manifest(citation_key=KEY, doi=DOI, title="T", files=files))
    raw_dir = tmp_path / "torchcell-raw" / KEY
    (raw_dir / "data").mkdir(parents=True)
    with gzip.open(raw_dir / "data" / "ko.tsv.gz", "wt") as handle:
        handle.write("gene\tscore\n" + "".join(f"G{i}\t{i}.5\n" for i in range(300)))
    (raw_dir / "manifest.json").write_text(
        json.dumps({"files": [{"path": "data/ko.tsv.gz", "bytes": 1}]})
    )
    return key_dir, raw_dir


def network(log: list[str]) -> Handler:
    """Every endpoint the sweep calls, answering as the real services did."""

    def handle(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        log.append(f"{request.method} {url}")
        if url.startswith(evidence.ESEARCH):
            return httpx.Response(200, json={"esearchresult": {"idlist": ["34645498"]}})
        if url.startswith(evidence.YP_CONTENTS):
            return httpx.Response(
                200,
                json=[
                    {"name": "raw_data", "type": "dir", "size": 0},
                    {"name": "liu_li_2021_valuez.txt", "type": "file", "size": 99},
                ],
            )
        if url.startswith(evidence.ENA_FILEREPORT):
            return httpx.Response(
                200,
                text="run_accession\tfastq_bytes\tlibrary_strategy\n"
                "SRR1\t100;200\tWGS\nSRR2\t50\tAMPLICON\n",
            )
        if url == f"{evidence.GEO_FTP}/GSE175nnn/GSE175794/":
            return httpx.Response(200, text='<a href="suppl/">suppl/</a>')
        if url == f"{evidence.GEO_FTP}/GSE175nnn/GSE175794/suppl/":
            return httpx.Response(
                200,
                text='<a href="/geo/series/">Parent Directory</a>   -\n'
                '<a href="GSE175794_FPKM.xlsx">GSE175794_FPKM.xlsx</a>'
                "   2021-05-29 14:11  9.6M  \n",
            )
        if url.startswith(evidence.WAYBACK):
            return httpx.Response(
                200,
                json={
                    "archived_snapshots": {
                        "closest": {
                            "available": True,
                            "url": "http://web.archive.org/web/2025/x",
                            "timestamp": "20250812223953",
                        }
                    }
                },
            )
        if "moseslab" in url:
            return httpx.Response(404)
        return httpx.Response(200)

    return handle


@pytest.fixture(autouse=True)
def offline_pmid_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No DOI cache, so the PMID always comes from the mocked esearch."""
    monkeypatch.setattr(evidence, "load_doi_to_pmid", lambda: None)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))


# -- Census --------------------------------------------------------------------


def test_census_reads_every_listed_table_and_lists_archives(tmp_path: Path) -> None:
    key_dir, raw_dir = build_mirror(tmp_path)
    files = {(f.mirror, f.path): f for f in evidence.census(key_dir, raw_dir)}
    assert sorted(files) == [
        ("library", "si/si1.md"),
        ("library", "si/si3.xlsx"),
        ("library", "si/si4.csv"),
        ("library", "si/si5.zip"),
        ("library", "si/si6.xlsx"),
        ("raw", "data/ko.tsv.gz"),
    ]
    sheet = files["library", "si/si3.xlsx"].sheets[0]
    # the title row is passed over for the column names
    assert (sheet.rows, sheet.columns, sheet.numeric_columns) == (152, 3, 2)
    assert sheet.header == ["gene", "before", "after"]
    assert files["library", "si/si4.csv"].sheets[0].rows == 2
    assert [m.name for m in files["library", "si/si5.zip"].members] == [
        "tables/scores.tsv",
        "readme.pdf",
    ]
    raw = files["raw", "data/ko.tsv.gz"].sheets[0]
    assert (raw.rows, raw.columns, raw.numeric_columns) == (301, 2, 1)


def test_an_unreadable_file_is_recorded_and_does_not_hide_the_others(
    tmp_path: Path,
) -> None:
    key_dir, raw_dir = build_mirror(tmp_path)
    files = {f.path: f for f in evidence.census(key_dir, raw_dir)}
    broken = files["si/si6.xlsx"]
    assert broken.sheets == [] and broken.error is not None
    assert broken.error.split(":")[0] in ("BadZipFile", "ValueError")
    assert files["si/si3.xlsx"].sheets[0].rows == 152


def test_a_table_over_the_size_cap_is_skipped_and_said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_dir, raw_dir = build_mirror(tmp_path)
    monkeypatch.setattr(evidence, "MAX_PARSE_BYTES", 10)
    files = {f.path: f for f in evidence.census(key_dir, raw_dir)}
    assert files["si/si3.xlsx"].skipped is not None
    assert files["si/si3.xlsx"].skipped.endswith("over the 10 cap")
    assert files["si/si5.zip"].members  # a zip's directory is read whatever its size


def test_a_text_without_delimiters_is_one_column(tmp_path: Path) -> None:
    path = tmp_path / "hits.txt"
    path.write_text("YAL001C\nYAL002W\n\nYAL003W\n")
    sheet = evidence.text_sheet(path)
    assert (sheet.rows, sheet.columns, sheet.numeric_columns) == (3, 1, 0)


# -- Text scan -----------------------------------------------------------------


def test_scan_finds_accessions_and_urls_with_file_line_and_context(
    tmp_path: Path,
) -> None:
    key_dir, _ = build_mirror(tmp_path)
    accessions, urls = evidence.scan(key_dir)
    assert {k: [(m.file, m.line) for m in v] for k, v in accessions.items()} == {
        ("ENA/SRA", "SRP072720"): [("paper.md", 9)],
        ("GEO", "GSE175794"): [("paper.md", 9)],
        ("GitHub", "github.com/mgalardini/2018koyeast"): [("paper.md", 11)],
        ("Zenodo", "10.5281/zenodo.1313201"): [("paper.md", 12)],
        ("PRIDE", "PXD012345"): [("paper.md", 12)],
        ("ArrayExpress", "E-MTAB-1234"): [("si/si1.md", 3)],
    }
    # a URL holding an accession belongs to the accession, not to the URL list
    assert {u: c for u, (_, c) in urls.items()} == {
        "https://www.yeastgenome.org/": "data",
        "http://www.moseslab.csb.utoronto.ca/louis-f/unsupervised/": "data",
        "http://example.org/cited/paper.pdf": "reference",
    }


def test_clean_url_drops_markdown_escapes_and_trailing_markup() -> None:
    assert evidence.clean_url("http://a.org/S288C\\_ref</u") == "http://a.org/S288C_ref"
    assert evidence.clean_url("http://a.org/x).") == "http://a.org/x)"


# -- Network -------------------------------------------------------------------


def test_the_fetcher_spaces_requests_and_stops_at_the_budget() -> None:
    log: list[str] = []
    f, clock = fetcher(network(log), budget_s=3.0)
    assert f.fetch("https://a.org/").status == 200
    assert f.fetch("https://a.org/").status == 200
    assert clock.sleeps == [0.5]
    clock.t = 2.5
    assert f.fetch("https://a.org/").unchecked is True
    assert len(log) == 2


def test_a_dead_url_is_looked_up_in_the_archive() -> None:
    log: list[str] = []
    f, _ = fetcher(network(log))
    check = evidence.check_url("http://www.moseslab.csb.utoronto.ca/x/", f)
    assert (check.outcome, check.status) == ("dead", 404)
    assert check.archived_at == "20250812223953" and check.reachable
    assert [line.split()[0] for line in log] == ["HEAD", "GET", "GET"]


def test_head_refused_then_get_live_and_a_transport_failure_is_not_retried() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        if "down" in request.url.host:
            raise httpx.ConnectError("refused", request=request)
        if request.url.host == "archive.org":
            return httpx.Response(200, json={"archived_snapshots": {}})
        return httpx.Response(405 if request.method == "HEAD" else 206)

    f, _ = fetcher(handle)
    assert evidence.check_url("https://lab.org/", f).outcome == "live"
    down = evidence.check_url("https://down.org/", f)
    assert (down.outcome, down.archived_url) == ("dead", None)
    assert down.error is not None and down.error.startswith("ConnectError")


def test_the_archive_lookup_retries_only_on_503_and_504() -> None:
    answers = iter([503, 504, 200])
    seen: list[int] = []

    def handle(request: httpx.Request) -> httpx.Response:
        status = next(answers)
        seen.append(status)
        body = {
            "archived_snapshots": {
                "closest": {"available": True, "url": "u", "timestamp": "t"}
            }
        }
        return httpx.Response(status, json=body)

    f, clock = fetcher(handle)
    found = evidence.archived(UrlCheck(url="http://x.org/", outcome="dead"), f)
    assert seen == [503, 504, 200] and found.archived_url == "u"
    assert [s for s in clock.sleeps if s >= 2.0] == [2.0, 4.0]


def test_a_url_past_the_budget_is_unchecked_not_dead() -> None:
    f, clock = fetcher(network([]), budget_s=1.0)
    assert evidence.check_url("http://www.moseslab.csb.utoronto.ca/", f).outcome == (
        "unchecked"
    )


def test_deposit_sizing_reads_the_geo_listing_and_the_ena_filereport() -> None:
    f, _ = fetcher(network([]))
    geo = evidence.geo_sizing("GSE175794", f)
    assert geo.found and [(x.name, x.size) for x in geo.files] == [
        ("GSE175794_FPKM.xlsx", "9.6M")
    ]
    ena = evidence.ena_sizing("SRP072720", f)
    assert (ena.runs, ena.total_bytes, ena.strategies) == (
        2,
        350,
        {"WGS": 1, "AMPLICON": 1},
    )


# -- Aggregators and row check -------------------------------------------------


def test_yeastphenome_pin_is_read_from_the_loader_source() -> None:
    assert len(PIN) == 40 and "12543677" in SCREENS and "34645498" not in SCREENS


def test_the_aggregator_lookup_reports_a_yeastphenome_directory_not_served() -> None:
    log: list[str] = []
    f, _ = fetcher(network(log))
    found = evidence.aggregator_check("10.1186/s13068-021-02048-z", f)
    assert (found.pmid, found.pmid_source, found.yp_dir) == (
        "34645498",
        "ncbi esearch",
        True,
    )
    assert found.yp_entries == ["raw_data/", "liu_li_2021_valuez.txt (99 B)"]
    assert found.in_loader_screens is False
    assert log[1].endswith(f"/Datasets/34645498?ref={PIN}")


@pytest.mark.parametrize("organism", ["ecoli", "pputida"])
def test_a_bacterial_candidate_skips_the_yeast_aggregators_and_says_so(
    organism: str,
) -> None:
    log: list[str] = []
    f, _ = fetcher(network(log))
    found = evidence.aggregator_check("10.1186/s13068-021-02048-z", f, organism)
    assert (found.pmid, found.yp_dir, found.yp_entries) == ("34645498", None, [])
    assert found.skipped == (
        "YeastPhenome and SPELL hold S. cerevisiae screens only; not looked up for "
        f"{organism}"
    )
    assert not any(evidence.YP_CONTENTS in line for line in log)


def test_a_bacterial_sweep_has_no_aggregator_lead_and_renders_the_skip(
    tmp_path: Path,
) -> None:
    key_dir, raw_dir = build_mirror(tmp_path)
    candidate = Candidate(
        slug="si2017", row_name="Si 2017 (RAGE)", doi=DOI, organism="ecoli"
    )
    f, _ = fetcher(network([]))
    found = evidence.sweep(candidate, key_dir, raw_dir, f)
    assert [x.kind for x in found.leads].count("aggregator") == 0
    assert len(found.leads) == 11
    text = evidence.render(found)
    assert (
        "aggregators: YeastPhenome and SPELL hold S. cerevisiae screens only; not "
        "looked up for ecoli." in text
    )
    assert "Datasets/<pmid>" not in text


def test_the_row_check_flags_a_row_citing_other_authors() -> None:
    row = Candidate(slug="ambroset2014", row_name="Ambroset 2014 (mQTL)", doi="d")
    wrong = evidence.row_check(row, "breunigGeneticBasisMetabolome2014", "T")
    assert (wrong.row_author, wrong.key_author, wrong.matches) == (
        "ambroset",
        "breunig",
        False,
    )
    right = Candidate(slug="si2017", row_name="Si 2017 (RAGE)", doi="d")
    assert evidence.row_check(right, KEY, "T").matches is True
    later = Candidate(slug="si2018", row_name="Si 2018 (RAGE)", doi="d")
    assert evidence.row_check(later, KEY, "T").matches is False


# -- Leads ---------------------------------------------------------------------


def sheet(data_rows: int, numeric: int) -> FileCensus:
    """A one-sheet table with the given data rows and numeric columns."""
    census = SheetCensus(
        name="s", rows=data_rows + 1, columns=3, numeric_columns=numeric, header=["g"]
    )
    return FileCensus(
        mirror="library", path="si/t.xlsx", kind="table", bytes=1, sheets=[census]
    )


def test_a_column_of_calls_counts_as_a_flag_column() -> None:
    rows = [["Gene ID", "R1", "R2"]] + [[f"Y{i}", "True", "False"] for i in range(5)]
    census = evidence.sheet_census("s", rows, 6)
    assert (census.numeric_columns, census.flag_columns) == (0, 2)


def test_a_table_is_a_lead_from_the_row_threshold_with_a_numeric_column() -> None:
    no_agg = AggregatorCheck(pmid=None, pmid_source="x", yp_pin=PIN)
    lead = evidence.LEAD_MIN_ROWS
    assert evidence.derive_leads([sheet(lead - 1, 2)], [], [], no_agg) == []
    assert evidence.derive_leads([sheet(lead, 0)], [], [], no_agg) == []
    [found] = evidence.derive_leads([sheet(lead, 1)], [], [], no_agg)
    assert (found.id, found.kind, found.name) == ("EV1", "table", "si/t.xlsx")


def test_a_url_lead_names_something_below_its_host() -> None:
    assert evidence.points_below_host("http://lab.ca/louis-f/unsupervised/")
    assert evidence.points_below_host("http://lab.ca/?page=data")
    assert not evidence.points_below_host("https://benchling.com")
    assert not evidence.points_below_host("https://github.com/local-minimum/")
    assert evidence.points_below_host("https://github.com/local-minimum/scanomatic")
    assert evidence.reference_host("https://www.geneontology.org/x")
    assert not evidence.reference_host("http://www.yeastgenome.org/biocyc")


def test_the_header_skips_a_title_row_and_number_rows() -> None:
    rows = [["Plasmid library coverage", "", ""], ["YAL001C", "1", "0"]]
    rows += [["ORF", "before", "after"], ["YAL002W", "2", "5"]]
    assert evidence.sheet_census("s", rows, 4).header == ["ORF", "before", "after"]


def test_only_reachable_deposits_and_data_urls_are_leads() -> None:
    no_agg = AggregatorCheck(pmid=None, pmid_source="x", yp_pin=PIN)
    dead = UrlCheck(url="u", outcome="dead")
    live = UrlCheck(url="u", outcome="live", status=200)
    accessions = [
        Accession(kind="GitHub", id="github.com/a/b", mentions=[], check=dead),
        Accession(kind="GitHub", id="github.com/a/c", mentions=[], check=live),
        Accession(kind="GEO", id="GSM1", mentions=[]),
        Accession(kind="PRIDE", id="PXD000001", mentions=[]),
    ]
    urls = [
        UrlFinding(url="http://a.org/d", mentions=[], context="data", check=live),
        UrlFinding(url="http://b.org/d", mentions=[], context="other", check=live),
    ]
    leads = evidence.derive_leads([], accessions, urls, no_agg)
    assert [(x.kind, x.name) for x in leads] == [
        ("deposit", "github.com/a/c"),
        ("deposit", "PXD000001"),
        ("url", "http://a.org/d"),
    ]


# -- Sweep, saving, prompt and audit -------------------------------------------


def sweep_of(tmp_path: Path, log: list[str]) -> EvidenceSweep:
    """The full sweep of the test mirror."""
    key_dir, raw_dir = build_mirror(tmp_path)
    candidate = Candidate(slug="si2017", row_name="Si 2017 (RAGE)", doi=DOI)
    f, _ = fetcher(network(log))
    return evidence.sweep(candidate, key_dir, raw_dir, f)


def test_the_sweep_lists_each_kind_of_lead(tmp_path: Path) -> None:
    found = sweep_of(tmp_path, [])
    assert [(x.id, x.kind, x.name) for x in found.leads] == [
        ("EV1", "table", "si/si3.xlsx"),
        ("EV2", "archive", "si/si5.zip"),
        ("EV3", "table", "si/si6.xlsx"),
        ("EV4", "table", "raw:data/ko.tsv.gz"),
        ("EV5", "deposit", "E-MTAB-1234"),
        ("EV6", "deposit", "SRP072720"),
        ("EV7", "deposit", "GSE175794"),
        ("EV8", "deposit", "github.com/mgalardini/2018koyeast"),
        ("EV9", "deposit", "PXD012345"),
        ("EV10", "deposit", "10.5281/zenodo.1313201"),
        ("EV11", "url", "http://www.moseslab.csb.utoronto.ca/louis-f/unsupervised/"),
        ("EV12", "aggregator", "yp-data Datasets/34645498"),
    ]
    # a live homepage in a data sentence is checked but is not a lead
    home = next(u for u in found.urls if u.url == "https://www.yeastgenome.org/")
    assert (home.context, home.check.outcome) == ("data", "live")
    assert found.row_check.matches
    reference = next(u for u in found.urls if u.context == "reference")
    assert reference.check.outcome == "skipped"


def test_ensure_evidence_saves_once_and_sweeps_again_when_the_mirror_changes(
    tmp_path: Path,
) -> None:
    key_dir, _ = build_mirror(tmp_path)
    log: list[str] = []
    run = CandidateRun(
        candidate=Candidate(slug="si2017", row_name="Si 2017 (RAGE)", doi=DOI),
        worktree=str(tmp_path),
    )

    def ensure() -> str:
        return evidence.ensure_evidence(
            run,
            library_root=tmp_path / "torchcell-library",
            raw_root=tmp_path / "torchcell-raw",
            client=lambda: httpx.Client(transport=httpx.MockTransport(network(log))),
        )

    assert ensure().startswith("evidence sweep: 12 leads")
    saved = Path(os.environ["DATA_ROOT"]) / "torchcell-onboarding/si2017/evidence.json"
    assert saved.exists()
    calls = len(log)
    assert ensure() == "evidence sweep current (12 leads)" and len(log) == calls
    manifest = Manifest.model_validate_json((key_dir / "manifest.json").read_text())
    manifest.title = "deposited by hand"
    write_manifest(key_dir, manifest)
    assert ensure().startswith("evidence sweep: 12 leads") and len(log) > calls


def test_ensure_evidence_waits_for_the_paper(tmp_path: Path) -> None:
    run = CandidateRun(
        candidate=Candidate(slug="si2017", row_name="Si 2017", doi=DOI),
        worktree=str(tmp_path),
    )
    said = evidence.ensure_evidence(
        run, library_root=tmp_path, raw_root=tmp_path, client=httpx.Client
    )
    assert said == ""


def test_render_puts_counts_first_then_every_lead(tmp_path: Path) -> None:
    text = evidence.render(sweep_of(tmp_path, []))
    lines = text.splitlines()
    assert lines[1].startswith("## Evidence sweep (code, ")
    assert lines[3] == "- Files: 6 listed, 4 tables, 1 not readable by code."
    assert "- Row check: matches." in lines
    assert '- EV1 [table] `si/si3.xlsx`: sheet "Sheet1" 151 data rows' in text
    assert evidence.render(None).strip().endswith("is recorded for this candidate.")


def blocked(blockers: list[str], tags: list[StatusTag]) -> StageOutcome:
    """A gate outcome returned as blocked."""
    return StageOutcome(
        status="blocked", summary="s", blockers=blockers, blocker_tags=tags
    )


def test_a_no_data_block_must_name_every_lead_by_id_or_name() -> None:
    found = EvidenceSweep.model_construct(
        leads=[
            Lead(id="EV1", kind="table", name="si/si3.xlsx", detail="d"),
            Lead(id="EV2", kind="url", name="http://a.org/", detail="d"),
            Lead(id="EV12", kind="deposit", name="GSE1", detail="d"),
        ]
    )
    nodata = [StatusTag.no_per_record_data]
    outcome = blocked(["EV1 is a design table", "EV12: raw reads"], nodata)
    assert [x.id for x in evidence.unanswered_leads(found, outcome)] == ["EV2"]
    named = blocked(
        ["EV1 design", "http://a.org/ is a lab homepage", "GSE1 reads"], nodata
    )
    assert evidence.unanswered_leads(found, named) == []
    other_tag = blocked([], [StatusTag.needs_genome])
    assert evidence.unanswered_leads(found, other_tag) == []
    done = StageOutcome(status="done", summary="s")
    assert evidence.unanswered_leads(found, done) == []
    # EV1 is not named by EV12's id
    assert Lead(id="EV1", kind="url", name="x", detail="d").named_in("EV12") is False
