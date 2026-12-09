# tests/torchcell/onboarding/test_host.py
# [[tests.torchcell.onboarding.test_host]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/onboarding/test_host.py
"""Host resolution: a claim held to the mirror, a genome found by name, rows written.

Hermetic: the mirror, the tier and the worktree are ``tmp_path``; NCBI is a dict of URL
to bytes; the worktree's gate (``rehost``) is replaced where a test is not about it.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from tests.torchcell.candidates._builders import admissible_verdict, evidence, gate
from torchcell.candidates import gates
from torchcell.candidates.host_table import HostRow, StrainAlias, load_rows
from torchcell.candidates.verdict import CandidateVerdict, G2Host, G2Record, GateResult
from torchcell.onboarding import host
from torchcell.onboarding.state import (
    Candidate,
    CandidateRun,
    HostQuote,
    StatusTag,
    StrainResolution,
)
from torchcell.sequence.genome import lookup as lk
from torchcell.sequence.genome.provision import (
    MD5_LISTING,
    load_source_rows,
    ncbi_directory_url,
    ncbi_stem,
)
from torchcell.sequence.genome.registry import load_genome_manifest

YEAST = lk.ORGANISMS["scerevisiae"]
KEY = "schulteKey2023"
PAPER = (
    "## Methods\n\nYeast strains. The yeast strains used in this study are derived "
    "from S. cerevisiae\nBY4741 and YPH499 (Sikorski and Hieter, 1989).\n\n"
    "YPH499 (MATa ura3-52 lys2-801 ade2-101) is congenic with S288C.\n\n"
    "Strain YPS606 was isolated from oak exudate.\n\n"
    "Strain SK1 was used for sporulation, and DBY7286 for the heat shock series.\n"
)
TOKENS = (
    gates.HostToken(
        name="S288C",
        organism="S. cerevisiae",
        pattern=r"\bS288C\b|\bBY47\d\d\b",
        assembly_set="sgd_set",
    ),
    gates.HostToken(
        name="W303", organism="S. cerevisiae", pattern=r"\bW303\b", assembly_set=None
    ),
    gates.HostToken(
        name="SK1", organism="S. cerevisiae", pattern=r"\bSK1\b", assembly_set=None
    ),
)


@pytest.fixture
def library(tmp_path: Path) -> Path:
    root = tmp_path / "torchcell-library"
    (root / KEY).mkdir(parents=True)
    (root / KEY / "paper.md").write_text(PAPER)
    (root / "otherKey1989").mkdir()
    (root / "otherKey1989" / "paper.md").write_text("YPH499 was derived from YNN216.")
    return root


def quote(text: str, **fields: Any) -> HostQuote:
    return HostQuote(
        **{"citation_key": KEY, "file": "paper.md", "quote": text, **fields}
    )


CONGENIC = "YPH499 (MATa ura3-52 lys2-801 ade2-101) is congenic with S288C."


def claim(**overrides: Any) -> StrainResolution:
    fields: dict[str, Any] = {
        "written_name": "YPH499",
        "outcome": "resolved_to_existing_set",
        "reference": "S288C",
        "edits": ["ura3-52", "lys2-801"],
        "quotes": [quote(CONGENIC, location="Methods, Yeast strains")],
    }
    fields.update(overrides)
    return StrainResolution(**fields)


def decide(resolution: StrainResolution, library: Path) -> host.HostResolution:
    return host.decide(
        resolution,
        citation_key=KEY,
        organism="S. cerevisiae",
        tokens=TOKENS,
        library_root=library,
    )


def test_a_quoted_claim_on_a_listed_reference_resolves_to_its_set(
    library: Path,
) -> None:
    found = decide(claim(), library)
    assert (found.outcome, found.reference, found.assembly_set) == (
        "resolved_to_existing_set",
        "S288C",
        "sgd_set",
    )
    assert (found.same_strain, found.edits, found.problems) == (
        False,
        ("ura3-52", "lys2-801"),
        (),
    )
    value = found.evidence[0]
    assert value.quote == CONGENIC and value.value == "S288C"
    assert value.provenance.model_dump(exclude_none=True) == {
        "source_uri": "paper.md",
        "citation_key": KEY,
        "sha256": hashlib.sha256(PAPER.encode()).hexdigest(),
        "page": "Methods, Yeast strains",
    }
    assert found.alias() == StrainAlias(
        name="YPH499",
        citation_key=KEY,
        reference="S288C",
        edits=("ura3-52", "lys2-801"),
    )


def test_a_reflowed_quote_is_stored_as_the_files_own_passage(library: Path) -> None:
    reflowed = (
        "The yeast strains used in this study are derived from S. cerevisiae "
        "BY4741 and YPH499"
    )
    found = decide(claim(edits=[], quotes=[quote(reflowed)]), library)
    assert found.outcome == "resolved_to_existing_set"
    assert found.evidence[0].quote == (
        "The yeast strains used in this study are derived from S. cerevisiae\n"
        "BY4741 and YPH499"
    )
    assert found.evidence[0].quote in PAPER


def test_a_reference_named_through_its_tokens_other_spelling_counts(
    library: Path,
) -> None:
    """The quote says BY4741; the reference is the S288C token, whose pattern it is."""
    sentence = "from S. cerevisiae\nBY4741 and YPH499 (Sikorski and Hieter, 1989)."
    found = decide(claim(edits=[], quotes=[quote(sentence)]), library)
    assert (found.outcome, found.reference) == ("resolved_to_existing_set", "S288C")


def test_a_quote_that_is_not_in_its_file_makes_the_claim_undetermined(
    library: Path,
) -> None:
    found = decide(
        claim(quotes=[quote("YPH499 is isogenic to S288C by construction.")]), library
    )
    assert (found.outcome, found.reference, found.evidence) == (
        "undetermined",
        None,
        (),
    )
    assert found.problems == (
        f"a quote is not in {KEY}/paper.md: "
        "'YPH499 is isogenic to S288C by construction.'",
        "no quote of the resolution is in the mirror",
    )
    assert found.alias() is None


def test_a_reference_no_quote_names_was_reached_by_elimination(library: Path) -> None:
    only_name = "YPH499 (Sikorski and Hieter, 1989)."
    found = decide(
        claim(reference="W303", edits=[], quotes=[quote(only_name)]), library
    )
    assert found.outcome == "undetermined"
    assert found.problems == (
        "no verified quote names the reference 'W303': a background reached by "
        "elimination is undetermined",
    )
    assert [e.quote for e in found.evidence] == [only_name]


def test_a_longer_name_in_a_quote_does_not_name_the_strain(library: Path) -> None:
    """``YPH4990`` is not ``YPH499``, and ``S288Cx`` does not state the reference."""
    paper = library / KEY / "paper.md"
    paper.write_text(PAPER + "\nStrain YPH4990 was built in the S288Cx background.\n")
    found = decide(
        claim(
            edits=[],
            quotes=[quote("Strain YPH4990 was built in the S288Cx background.")],
        ),
        library,
    )
    assert found.outcome == "undetermined"
    assert found.problems == (
        "no verified quote contains the written name 'YPH499'",
        "no verified quote names the reference 'S288C': a background reached by "
        "elimination is undetermined",
    )


def test_the_written_name_and_every_edit_must_sit_in_a_quote(library: Path) -> None:
    found = decide(
        claim(
            written_name="YPH500",
            edits=["ura3-52", "trp1-63"],
            quotes=[quote(CONGENIC)],
        ),
        library,
    )
    assert found.outcome == "undetermined"
    assert found.problems == (
        "no verified quote contains the written name 'YPH500'",
        "the edit 'trp1-63' is in no verified quote",
    )


def test_a_file_outside_the_mirror_key_and_a_short_quote_are_refused(
    library: Path,
) -> None:
    found = decide(
        claim(
            quotes=[
                quote(CONGENIC, file="../otherKey1989/paper.md"),
                quote(CONGENIC, file="si/absent.md"),
                quote("YPH499 and S288C"),
            ]
        ),
        library,
    )
    assert found.problems[:3] == (
        f"{KEY}/../otherKey1989/paper.md is not a file of the mirror",
        f"{KEY}/si/absent.md is not a file of the mirror",
        f"a quote of {KEY}/paper.md is under 20 characters",
    )


def test_a_cited_paper_in_the_mirror_may_carry_the_quote(library: Path) -> None:
    found = decide(
        claim(
            reference="YNN216",
            outcome="resolved_needs_genome",
            edits=[],
            quotes=[
                quote("YPH499 was derived from YNN216.", citation_key="otherKey1989")
            ],
        ),
        library,
    )
    assert (found.outcome, found.reference, found.assembly_set) == (
        "resolved_needs_genome",
        "YNN216",
        None,
    )
    assert found.evidence[0].provenance.citation_key == "otherKey1989"


def test_an_isolate_named_by_its_own_name_is_its_own_reference(library: Path) -> None:
    found = decide(
        claim(
            written_name="YPS606",
            reference="YPS606",
            outcome="resolved_needs_genome",
            edits=[],
            quotes=[quote("Strain YPS606 was isolated from oak exudate.")],
        ),
        library,
    )
    assert (found.outcome, found.reference, found.same_strain, found.edits) == (
        "resolved_needs_genome",
        "YPS606",
        True,
        (),
    )


def test_what_the_session_calls_undetermined_stays_so_with_its_settling_source(
    library: Path,
) -> None:
    found = decide(
        StrainResolution(
            written_name="DBY7286",
            outcome="undetermined",
            quotes=[quote("DBY7286 for the heat shock series.")],
            settling_source="Botstein lab strain list; Spellman 1998 Table 2",
        ),
        library,
    )
    assert (found.outcome, found.reference, found.problems) == (
        "undetermined",
        None,
        (),
    )
    assert found.settling_source == "Botstein lab strain list; Spellman 1998 Table 2"
    assert len(found.evidence) == 1


def test_a_name_the_owner_holds_is_not_resolved(library: Path) -> None:
    found = decide(
        claim(
            written_name="SK1",
            reference="SK1",
            outcome="resolved_needs_genome",
            edits=[],
            quotes=[quote("Strain SK1 was used for sporulation")],
        ),
        library,
    )
    assert found.outcome == "undetermined"
    assert found.problems[0].startswith("SK1 is held for the owner: SK1 names both")


def test_a_name_the_table_already_places_elsewhere_is_not_placed_again(
    library: Path,
) -> None:
    sentence = "from S. cerevisiae\nBY4741 and YPH499 (Sikorski and Hieter, 1989)."
    found = decide(
        claim(
            written_name="BY4741",
            reference="YPH499",
            edits=[],
            quotes=[quote(sentence)],
        ),
        library,
    )
    assert found.outcome == "undetermined"
    assert found.problems == (
        "'BY4741' already maps to 'S288C' (torchcell/candidates/gates.py); one name "
        "never maps to two references",
    )


# --------------------------------------------------------------------------- #
# The genome sub-step
# --------------------------------------------------------------------------- #
FASTA = gzip.compress(b">chrI\nACGTACGT\n")
GFF = gzip.compress(b"chrI\tx\tgene\t1\t4\t.\t+\t.\tID=g1\n")


class Web:
    """URL to bytes for one NCBI assembly of one strain; records what was read."""

    def __init__(self, strain: str, accession: str, name: str, *, gff: bool) -> None:
        """Serve the search page, the md5 listing and the five members."""
        stem = ncbi_stem(accession, name)
        directory = ncbi_directory_url(accession, name)
        members = {
            f"{stem}_genomic.gbff.gz": b"flat",
            f"{stem}_genomic.fna.gz": FASTA,
            f"{stem}_protein.faa.gz": b"faa",
            f"{stem}_assembly_report.txt": b"report",
        }
        if gff:
            members[f"{stem}_genomic.gff.gz"] = GFF
        listing = "".join(
            f"{hashlib.md5(v, usedforsecurity=False).hexdigest()}  ./{k}\n"
            for k, v in members.items()
        )
        self.pages = {f"{directory}/{k}": v for k, v in members.items()}
        self.pages[f"{directory}/{MD5_LISTING}"] = listing.encode()
        self.pages[lk.search_url(4932, strain)] = json.dumps(
            {
                "reports": [
                    {
                        "accession": accession,
                        "organism": {"infraspecific_names": {"strain": strain}},
                        "assembly_info": {
                            "assembly_name": name,
                            "assembly_level": "Chromosome",
                            "release_date": "2022-03-24",
                            "submitter": "A University",
                        },
                    }
                ]
            }
        ).encode()
        self.read: list[str] = []

    def __call__(self, url: str) -> bytes:
        """Serve a page; an unknown URL is a test failure."""
        self.read.append(url)
        if url not in self.pages:
            raise AssertionError(f"unexpected fetch: {url}")
        return self.pages[url]


def genome(
    web: Web, tmp_path: Path, reference: str = "YPS606"
) -> host.GenomeResolution:
    return host.genome_step(
        reference,
        YEAST,
        citation_key=KEY,
        staging_root=tmp_path / "staging",
        data_root=str(tmp_path / "data"),
        sources_dir=tmp_path / "wt" / "database" / "genome_sources",
        today="2026-12-08",
        get=web,
        sites=(),
    )


def test_one_annotated_assembly_is_deposited_and_its_source_row_written(
    tmp_path: Path,
) -> None:
    web = Web("YPS606", "GCA_022695695.1", "ASM2269569v1", gff=True)
    found = genome(web, tmp_path)
    assert (found.outcome, found.assembly_set) == (
        "deposited",
        "scerevisiae_YPS606_ASM2269569v1",
    )
    assert found.readback is not None and found.readback.annotated is True
    assert found.blocker is None
    manifest = load_genome_manifest(
        "scerevisiae_YPS606_ASM2269569v1", str(tmp_path / "data")
    )
    assert len(manifest.files) == 5
    rows = load_source_rows(tmp_path / "wt" / "database" / "genome_sources")
    assert [(r.source.strain, r.annotated, r.citation_key) for r in rows] == [
        ("YPS606", True, KEY)
    ]
    assert rows[0].found_by.startswith(
        "Found by name ('YPS606', Saccharomyces cerevisiae) on 2026-12-08: 3 queries"
    )
    assert found.source_row == str(
        tmp_path / "wt/database/genome_sources/scerevisiae_YPS606_ASM2269569v1.json"
    )


def test_a_set_the_tier_already_holds_is_verified_and_adopted_not_fetched(
    tmp_path: Path,
) -> None:
    web = Web("YPS606", "GCA_022695695.1", "ASM2269569v1", gff=True)
    genome(web, tmp_path)
    again = Web("YPS606", "GCA_022695695.1", "ASM2269569v1", gff=True)
    found = host.genome_step(
        "YPS606",
        YEAST,
        citation_key="anotherKey2024",
        staging_root=tmp_path / "staging2",
        data_root=str(tmp_path / "data"),
        sources_dir=tmp_path / "wt2" / "database" / "genome_sources",
        today="2026-12-09",
        get=again,
        sites=(),
    )
    assert (found.outcome, found.assembly_set) == (
        "in_tier",
        "scerevisiae_YPS606_ASM2269569v1",
    )
    assert len(again.read) == 3 and not (tmp_path / "staging2").exists()
    row = load_source_rows(tmp_path / "wt2" / "database" / "genome_sources")[0]
    assert row.found_by.endswith(
        "the tier already held the set and every member matched its sha256"
    )
    assert row.source.assembly_set == "scerevisiae_YPS606_ASM2269569v1"


def test_a_fasta_only_strain_stops_and_is_named_for_the_annotation_backlog(
    tmp_path: Path,
) -> None:
    web = Web("W303", "GCA_000292815.1", "ASM29281v1", gff=False)
    found = genome(web, tmp_path, "W303")
    assert (found.outcome, found.assembly_set, found.source_row) == (
        "fasta_only",
        None,
        None,
    )
    assert found.blocker == (
        "host W303: FASTA only, no public gene annotation (W303: fasta_only "
        "(GCA_000292815.1 ASM29281v1 (Chromosome, A University))); the annotation "
        "has to be developed before a loader",
        StatusTag.needs_annotation,
    )
    assert found.sequence_sets == ()
    assert not (tmp_path / "data").exists() and not (tmp_path / "wt").exists()


def test_a_fasta_only_strain_names_the_sequence_set_the_tier_already_holds(
    tmp_path: Path,
) -> None:
    """Where the derived-annotation deposits plug in: the stage names the set."""
    held = tmp_path / "data" / "torchcell-genomes" / "scerevisiae_W303_ASM29281v1"
    held.mkdir(parents=True)
    directory = ncbi_directory_url("GCA_000292815.1", "ASM29281v1")
    (held / "manifest.json").write_text(
        json.dumps(
            {
                "assembly_set": "scerevisiae_W303_ASM29281v1",
                "strain_or_population": "W303",
                "source_url": directory,
                "derived_annotations": [{"kind": "derived_annotation"}],
            }
        )
    )
    web = Web("W303", "GCA_000292815.1", "ASM29281v1", gff=False)
    found = genome(web, tmp_path, "W303")
    assert (found.outcome, found.assembly_set) == ("fasta_only", None)
    assert [c.url for c in found.lookup.candidates] == [directory]
    assert found.sequence_sets == ("scerevisiae_W303_ASM29281v1",)
    assert found.blocker is not None and found.blocker[0].endswith(
        "the annotation has to be developed before a loader; the tier holds the "
        "sequence as scerevisiae_W303_ASM29281v1, where any annotation is derived "
        "and not the source's"
    )
    assert found.blocker[1] is StatusTag.needs_annotation


def test_a_strain_with_no_assembly_stops_and_is_named_as_needing_a_genome(
    tmp_path: Path,
) -> None:
    web = Web("W303", "GCA_000292815.1", "ASM29281v1", gff=False)
    search = lk.search_url(4932, "DBY7286")
    web.pages[search] = json.dumps({"reports": []}).encode()
    found = genome(web, tmp_path, "DBY7286")
    assert found.outcome == "none" and found.lookup.queries == (search,)
    assert found.blocker == (
        "host DBY7286: no public assembly carries this strain name (1 queries; "
        "other strains returned: none)",
        StatusTag.needs_genome,
    )


# --------------------------------------------------------------------------- #
# The whole step for one candidate
# --------------------------------------------------------------------------- #
def blocked_verdict(*names: str, key: str = KEY) -> CandidateVerdict:
    return admissible_verdict(
        citation_key=key,
        gates=(
            gate("G1"),
            GateResult(
                gate="G2",
                outcome="blocked",
                reason="; ".join(f"{n} has no assembly set" for n in names),
                blocked_kind="provision",
            ),
            gate("G3"),
            gate("G4"),
            gate("G5"),
        ),
        g2=G2Record(
            branch="assembly_set",
            outcome="absent_provisionable",
            hosts=tuple(
                G2Host(name=n, assembly_set=None, resolvable=False, readable=False)
                for n in names
            ),
        ),
    )


def write_verdict(worktree: Path, verdict: CandidateVerdict) -> None:
    path = host.verdict_file(worktree, verdict.citation_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(verdict.model_dump_json(indent=2) + "\n")


def candidate_run(worktree: Path) -> CandidateRun:
    return CandidateRun(
        candidate=Candidate(slug="schulte2023", row_name="Schulte 2023", doi="d"),
        worktree=str(worktree),
        citation_key=KEY,
    )


class Recorder:
    """Stands in for ``rehost`` and ``commit``: records the calls, passes G2."""

    def __init__(self, after: CandidateVerdict) -> None:
        """Hold the verdict a re-evaluation returns."""
        self.after = after
        self.hosts: list[tuple[str, ...]] = []
        self.commits: list[tuple[list[str], str]] = []

    def rehost(
        self, worktree: Path, citation_key: str, hosts: tuple[str, ...] = ()
    ) -> CandidateVerdict:
        """Record the hosts asked about and write the verdict held."""
        self.hosts.append(hosts)
        write_verdict(worktree, self.after)
        return self.after

    def commit(self, worktree: Path, paths: list[str], subject: str) -> None:
        """Record the paths and the subject."""
        self.commits.append((paths, subject))


def resolve(
    worktree: Path,
    library: Path,
    resolutions: list[StrainResolution],
    web: Web | None = None,
) -> host.HostStageRecord:
    return host.resolve(
        candidate_run(worktree),
        resolutions,
        organism=YEAST,
        library_root=library,
        data_root=str(worktree.parent / "data"),
        staging_root=worktree.parent / "staging",
        today="2026-12-08",
        session_id="s1",
        model="claude-sonnet-5-5",
        get=web or Web("W303", "GCA_000292815.1", "ASM29281v1", gff=False),
        sites=(),
    )


def test_resolve_writes_the_row_re_evaluates_g2_and_commits_once(
    tmp_path: Path, library: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worktree = tmp_path / "wt"
    write_verdict(worktree, blocked_verdict("YPH499"))
    recorder = Recorder(admissible_verdict(citation_key=KEY))
    monkeypatch.setattr(host, "rehost", recorder.rehost)
    monkeypatch.setattr(host, "commit", recorder.commit)
    record = resolve(worktree, library, [claim()])
    rows = load_rows(worktree / "database" / "host_tokens")
    assert [(r.name, r.reference, r.edits, r.citation_key) for r in rows] == [
        ("YPH499", "S288C", ("ura3-52", "lys2-801"), KEY)
    ]
    assert (
        rows[0].resolved_by == "onboarding host stage, session s1 (claude-sonnet-5-5)"
    )
    assert rows[0].evidence[0].quote == CONGENIC
    assert recorder.hosts == [("YPH499",)]
    assert recorder.commits == [
        (
            [
                "database/host_tokens/scerevisiae/YPH499.json",
                f"database/host_resolutions/{KEY}.json",
                f"database/candidates/{KEY}.json",
            ],
            "feat(hosts): host resolution for Schulte 2023",
        )
    ]
    assert record.g2_before == "G2 blocked:provision: YPH499 has no assembly set"
    assert record.g2_after == "G2 pass: G2 pass"
    assert record.hosts[0].token_row == "database/host_tokens/scerevisiae/YPH499.json"
    saved = host.HostStageRecord.model_validate_json(
        (worktree / host.record_relpath(KEY)).read_text()
    )
    assert saved == record
    assert saved.aliases() == (
        StrainAlias(
            name="YPH499",
            citation_key=KEY,
            reference="S288C",
            edits=("ura3-52", "lys2-801"),
        ),
    )
    assert host.blockers(record, recorder.after) == []


def test_resolve_twice_keeps_the_row_it_wrote(
    tmp_path: Path, library: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worktree = tmp_path / "wt"
    write_verdict(worktree, blocked_verdict("YPH499"))
    recorder = Recorder(admissible_verdict(citation_key=KEY))
    monkeypatch.setattr(host, "rehost", recorder.rehost)
    monkeypatch.setattr(host, "commit", recorder.commit)
    resolve(worktree, library, [claim()])
    row_file = worktree / "database/host_tokens/scerevisiae/YPH499.json"
    first = row_file.read_text()
    write_verdict(worktree, blocked_verdict("YPH499"))
    again = resolve(worktree, library, [claim()])
    assert row_file.read_text() == first
    assert again.hosts[0].outcome == "resolved_to_existing_set"


def test_a_second_resolution_that_disagrees_with_the_committed_row_is_refused(
    tmp_path: Path,
) -> None:
    first = HostRow(
        name="YPH499",
        organism="S. cerevisiae",
        reference="S288C",
        same_strain=False,
        edits=("ura3-52",),
        evidence=(evidence(CONGENIC),),
        citation_key=KEY,
        resolved_on="2026-12-08",
        resolved_by="x",
    )
    host.ensure_row(first, tmp_path)
    with pytest.raises(gates.HostCollision, match="this resolution says 'W303'"):
        host.ensure_row(first.model_copy(update={"reference": "W303"}), tmp_path)


def test_resolve_leaves_an_undetermined_name_and_a_fasta_only_genome_as_blockers(
    tmp_path: Path, library: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worktree = tmp_path / "wt"
    write_verdict(worktree, blocked_verdict("DBY7286", "W303"))
    still = blocked_verdict("DBY7286", "W303")
    recorder = Recorder(still)
    monkeypatch.setattr(host, "rehost", recorder.rehost)
    monkeypatch.setattr(host, "commit", recorder.commit)
    monkeypatch.setattr(gates, "HAND_HOSTS", TOKENS)
    paper = library / KEY / "paper.md"
    paper.write_text(PAPER + "\nW303 cells were grown in YPD at 30 C.\n")
    record = resolve(
        worktree,
        library,
        [
            StrainResolution(
                written_name="DBY7286",
                outcome="undetermined",
                settling_source="Spellman 1998, Table 2",
            ),
            StrainResolution(
                written_name="W303",
                outcome="resolved_needs_genome",
                reference="W303",
                quotes=[quote("W303 cells were grown in YPD at 30 C.")],
            ),
        ],
    )
    assert [(h.written_name, h.outcome) for h in record.hosts] == [
        ("DBY7286", "undetermined"),
        ("W303", "resolved_needs_genome"),
    ]
    assert record.hosts[1].genome is not None
    assert record.hosts[1].genome.outcome == "fasta_only"
    assert load_rows(worktree / "database" / "host_tokens") == ()
    assert recorder.hosts == [("DBY7286", "W303")]
    assert host.blockers(record, still) == [
        (
            "host DBY7286: undetermined (no source read states its background); "
            "what would settle it: Spellman 1998, Table 2",
            StatusTag.needs_owner_decision,
        ),
        (
            "host W303: FASTA only, no public gene annotation (W303: fasta_only "
            "(GCA_000292815.1 ASM29281v1 (Chromosome, A University))); the "
            "annotation has to be developed before a loader",
            StatusTag.needs_annotation,
        ),
        (
            "G2 blocked:provision: DBY7286 has no assembly set; W303 has no "
            "assembly set",
            StatusTag.needs_genome,
        ),
    ]


def test_resolve_deposits_a_genome_and_points_the_strain_at_it(
    tmp_path: Path, library: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worktree = tmp_path / "wt"
    write_verdict(worktree, blocked_verdict("YPS606"))
    recorder = Recorder(admissible_verdict(citation_key=KEY))
    monkeypatch.setattr(host, "rehost", recorder.rehost)
    monkeypatch.setattr(host, "commit", recorder.commit)
    record = resolve(
        worktree,
        library,
        [
            StrainResolution(
                written_name="YPS606",
                outcome="resolved_needs_genome",
                reference="YPS606",
                quotes=[quote("Strain YPS606 was isolated from oak exudate.")],
            )
        ],
        Web("YPS606", "GCA_022695695.1", "ASM2269569v1", gff=True),
    )
    resolved = record.hosts[0]
    assert (resolved.assembly_set, resolved.token_row) == (
        "scerevisiae_YPS606_ASM2269569v1",
        None,
    )
    assert resolved.genome is not None and resolved.genome.source_row == (
        "database/genome_sources/scerevisiae_YPS606_ASM2269569v1.json"
    )
    assert recorder.commits[0][0][0] == (
        "database/genome_sources/scerevisiae_YPS606_ASM2269569v1.json"
    )
    token = host.worktree_tokens(worktree)[-1]
    assert (token.name, token.assembly_set) == (
        "YPS606",
        "scerevisiae_YPS606_ASM2269569v1",
    )


def test_what_the_stage_can_act_on_and_what_a_gate_may_leave_to_it() -> None:
    provision = blocked_verdict("YPH499")
    unnamed = admissible_verdict(
        citation_key=KEY,
        gates=(gate("G1"), gate("G2", "fail"), gate("G3"), gate("G4"), gate("G5")),
        g2=G2Record(branch="assembly_set", outcome="absent_unnamed", hosts=()),
    )
    passing = admissible_verdict(citation_key=KEY)
    assert [host.actionable(v) for v in (provision, unnamed, passing)] == [
        True,
        True,
        False,
    ]
    assert [host.deferrable(v) for v in (provision, unnamed, passing)] == [
        True,
        False,
        False,
    ]
    assert [h.name for h in host.unresolved_hosts(provision)] == ["YPH499"]
    assert host.unresolved_hosts(passing) == ()
    assert host.g2_line(unnamed) == "G2 fail: G2 fail"


# --------------------------------------------------------------------------- #
# The worktree's own gate and its commit
# --------------------------------------------------------------------------- #
def completed(code: int, stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=[], returncode=code, stdout="", stderr=stderr
    )


def test_rehost_runs_the_worktrees_gate_and_keeps_an_unchanged_verdict_byte_for_byte(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = blocked_verdict("YPH499")
    write_verdict(tmp_path, before)
    stored = host.verdict_file(tmp_path, KEY).read_text()
    calls: list[list[str]] = []

    def same_g2(worktree: Path, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        redated = before.model_copy(update={"decided_at": "2027-01-01"})
        host.verdict_file(worktree, KEY).write_text(redated.model_dump_json())
        return completed(0)

    monkeypatch.setattr(host, "in_worktree", same_g2)
    assert host.rehost(tmp_path, KEY, ("YPH499", "FY4")) == before
    assert host.verdict_file(tmp_path, KEY).read_text() == stored
    assert calls[0][1:] == [
        "-m", "torchcell.candidates", "rehost", "--citation-key", KEY, "--write",
        "--host", "YPH499", "--host", "FY4",
    ]  # fmt: skip


def test_rehost_returns_the_new_verdict_when_g2_changed_and_raises_when_it_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_verdict(tmp_path, blocked_verdict("YPH499"))
    passing = admissible_verdict(citation_key=KEY)

    def now_passes(worktree: Path, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        host.verdict_file(worktree, KEY).write_text(passing.model_dump_json())
        return completed(0)

    monkeypatch.setattr(host, "in_worktree", now_passes)
    assert host.rehost(tmp_path, KEY) == passing
    monkeypatch.setattr(
        host,
        "in_worktree",
        lambda worktree, cmd: completed(2, "invalid choice: rehost"),
    )
    with pytest.raises(RuntimeError, match="invalid choice: rehost"):
        host.rehost(tmp_path, KEY)


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def test_commit_commits_only_the_named_paths_and_nothing_when_nothing_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_AUTHOR_NAME", "t")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "t@example.org")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "t")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "t@example.org")
    git(tmp_path, "init", "-q")
    (tmp_path / "a.json").write_text("{}")
    (tmp_path / "other.txt").write_text("untouched")
    host.commit(tmp_path, ["a.json"], "feat(hosts): one")
    assert git(tmp_path, "log", "--format=%s").split("\n")[0] == "feat(hosts): one"
    assert git(tmp_path, "show", "--name-only", "--format=").split() == ["a.json"]
    host.commit(tmp_path, ["a.json"], "feat(hosts): two")
    assert git(tmp_path, "rev-list", "--count", "HEAD").strip() == "1"
    assert "other.txt" in git(tmp_path, "status", "--short")
