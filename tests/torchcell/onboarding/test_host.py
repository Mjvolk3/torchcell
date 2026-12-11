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
from torchcell.literature.manifest import ArtifactRecord, sha256_file
from torchcell.onboarding import host
from torchcell.onboarding.state import (
    Candidate,
    CandidateRun,
    HostQuote,
    StatusTag,
    StrainResolution,
)
from torchcell.sequence.genome import lookup as lk
from torchcell.sequence.genome.derived_annotation import (
    DerivedAnnotationRecord,
    LiftoverStats,
    OrfStats,
)
from torchcell.sequence.genome.provision import (
    MD5_LISTING,
    load_source_rows,
    ncbi_directory_url,
    ncbi_stem,
)
from torchcell.sequence.genome.registry import (
    ROLE_DERIVED_ANNOTATION,
    ROLE_DERIVED_ANNOTATION_REPORT,
    ROLE_SEQUENCE,
    GenomeManifest,
    assembly_set_dir,
    deposit_assembly_set,
    load_genome_manifest,
)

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


def test_a_name_the_owner_holds_is_not_resolved(
    library: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No name is held today (SK1 was); the rule is kept for the next one."""
    monkeypatch.setattr(
        gates,
        "OWNER_HELD_HOSTS",
        {("S. cerevisiae", "SK1"): "SK1 names both an isolate and an assembly"},
    )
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


def test_a_name_the_table_already_places_is_resolved_by_the_table(
    library: Path,
) -> None:
    """The session claims another reference; the table's placement is the gate's."""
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
    assert (found.outcome, found.reference, found.assembly_set, found.problems) == (
        "resolved_to_existing_set",
        "S288C",
        "sgd_set",
        (),
    )
    assert found.placed_by == "torchcell/candidates/gates.py"


def test_a_name_a_token_matches_in_part_is_not_placed_elsewhere(library: Path) -> None:
    """The token matched ``BY4741``, not the whole name, which maps to no second one."""
    paper = library / KEY / "paper.md"
    paper.write_text(PAPER + "\nStrain BY4741 trp1 was derived from YPH499 here.\n")
    found = decide(
        claim(
            written_name="BY4741 trp1",
            reference="YPH499",
            edits=[],
            quotes=[quote("Strain BY4741 trp1 was derived from YPH499 here.")],
        ),
        library,
    )
    assert found.outcome == "undetermined"
    assert found.problems == (
        "'BY4741 trp1' already maps to 'S288C' (torchcell/candidates/gates.py); one "
        "name never maps to two references",
    )


# --------------------------------------------------------------------------- #
# The genome sub-step
# --------------------------------------------------------------------------- #
FASTA = gzip.compress(b">chrI\nACGTACGT\n")
GFF = gzip.compress(b"chrI\tx\tgene\t1\t4\t.\t+\t.\tID=g1\n")


class Web:
    """URL to bytes for one NCBI assembly of one strain; records what was read."""

    def __init__(
        self,
        strain: str,
        accession: str,
        name: str,
        *,
        gff: bool,
        taxon: int | str = 4932,
    ) -> None:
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
        self.pages[lk.search_url(taxon, strain)] = json.dumps(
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


def test_a_fasta_only_strain_names_a_held_set_not_declared_derived(
    tmp_path: Path,
) -> None:
    """A held sequence set the gates do not declare derived is named, not adopted."""
    held = tmp_path / "data" / "torchcell-genomes" / "scerevisiae_W303_undeclared"
    held.mkdir(parents=True)
    directory = ncbi_directory_url("GCA_000292815.1", "ASM29281v1")
    (held / "manifest.json").write_text(
        json.dumps(
            {
                "assembly_set": "scerevisiae_W303_undeclared",
                "strain_or_population": "W303",
                "source_url": directory,
            }
        )
    )
    web = Web("W303", "GCA_000292815.1", "ASM29281v1", gff=False)
    found = genome(web, tmp_path, "W303")
    assert (found.outcome, found.assembly_set) == ("fasta_only", None)
    assert [c.url for c in found.lookup.candidates] == [directory]
    assert found.sequence_sets == ("scerevisiae_W303_undeclared",)
    assert found.blocker is not None and found.blocker[0].endswith(
        "the annotation has to be developed before a loader; the tier holds the "
        "sequence as scerevisiae_W303_undeclared, where any annotation is derived "
        "and not the source's"
    )
    assert found.blocker[1] is StatusTag.needs_annotation


def orf_stats(reference: int, lifted: int, intact: int) -> OrfStats:
    """One stratum of liftover statistics; the failure and identity counts are zero."""
    return OrfStats(
        reference_orfs=reference,
        reference_intact=reference,
        lifted=lifted,
        unplaced=reference - lifted,
        intact=intact,
        not_multiple_of_3=0,
        bad_start=0,
        bad_stop=0,
        internal_stop=0,
        protein_identical=intact,
        protein_identity_ge_99=intact,
        protein_identity_ge_95=intact,
        protein_identity_median=None,
        protein_identity_mean=None,
        protein_identity_min=None,
    )


def deposit_derived(
    data_root: Path, assembly_set: str, accession: str, name: str, strain: str = "W303"
) -> None:
    """A FASTA-only set (W303 unless named) with a DERIVED annotation, laid out as the
    provisioning script deposits one: the sequence, the labeled GFF, the unplaced
    list, the record.
    """
    directory = Path(assembly_set_dir(assembly_set, str(data_root)))
    directory.mkdir(parents=True)
    stem = ncbi_stem(accession, name)
    members = {
        f"{stem}_genomic.fna.gz": (ROLE_SEQUENCE, FASTA),
        f"{stem}_genomic.DERIVED_liftoff.gff3.gz": (
            ROLE_DERIVED_ANNOTATION,
            gzip.compress(b"##gff-version 3\n#!derived-annotation true\n"),
        ),
        f"{stem}_genomic.DERIVED_unplaced.txt": (
            ROLE_DERIVED_ANNOTATION_REPORT,
            b"g2\n",
        ),
    }
    files = []
    for member, (role, data) in members.items():
        (directory / member).write_bytes(data)
        files.append(
            ArtifactRecord(
                path=member,
                role=role,
                bytes=len(data),
                sha256=sha256_file(directory / member),
            )
        )
    sha = {record.path: record.sha256 for record in files}
    gff, unplaced = list(members)[1:]
    record = DerivedAnnotationRecord(
        tool="Liftoff",
        tool_version="v1.6.3",
        aligner="minimap2",
        aligner_version="2.31-r1302",
        arguments=["-g", "reference.gff"],
        environment={"PYTHONHASHSEED": "0"},
        feature_types=["gene"],
        source_assembly_set="sgd_S288C_R64-4-1_20230830",
        source_annotation="saccharomyces_cerevisiae_R64-4-1_20230830.gff",
        source_annotation_sha256="a" * 64,
        source_sequence="the ##FASTA section",
        target_sequence=f"{stem}_genomic.fna.gz",
        target_sequence_sha256=sha[f"{stem}_genomic.fna.gz"],
        output=gff,
        output_sha256=sha[gff],
        unplaced_output=unplaced,
        unplaced_output_sha256=sha[unplaced],
        slurm_job_id="8928",
        created_at="2026-12-09",
        stats=LiftoverStats(
            target_sequences=1,
            target_base_pairs=8,
            reference_features={"gene": 2},
            lifted_features={"gene": 1},
            unplaced_features={"gene": 1},
            partial_mapping=0,
            low_identity=0,
            orfs={
                "nuclear_verified": orf_stats(2, 1, 1),
                "mitochondrial": orf_stats(28, 28, 27),
            },
        ),
        validation="experiments/database/results/derived_annotation_validation.json",
    )
    deposit_assembly_set(
        GenomeManifest(
            assembly_set=assembly_set,
            organism="Saccharomyces cerevisiae",
            strain_or_population=strain,
            source="NCBI GenBank",
            release=f"{accession} {name}",
            source_url=ncbi_directory_url(accession, name),
            files=files,
            provenance_complete=True,
            created_at="2026-12-09",
            derived_annotations=[record],
        ),
        str(data_root),
    )


def test_a_fasta_only_strain_adopts_the_one_held_set_with_a_derived_annotation(
    tmp_path: Path,
) -> None:
    """Decided 2026-12-10: the derived set is the strain's genome, adopted as held."""
    deposit_derived(
        tmp_path / "data",
        "scerevisiae_W303_ASM29281v1",
        "GCA_000292815.1",
        "ASM29281v1",
    )
    web = Web("W303", "GCA_000292815.1", "ASM29281v1", gff=False)
    found = genome(web, tmp_path, "W303")
    assert (found.outcome, found.assembly_set, found.blocker) == (
        "in_tier_derived",
        "scerevisiae_W303_ASM29281v1",
        None,
    )
    assert found.sequence_sets == ("scerevisiae_W303_ASM29281v1",)
    # The read-back counts the RELEASED annotation only: the set has none.
    assert found.readback is not None
    assert (found.readback.sequences, found.readback.gff_genes) == (1, 0)
    rows = load_source_rows(tmp_path / "wt" / "database" / "genome_sources")
    assert [(r.source.assembly_set, r.annotated, r.citation_key) for r in rows] == [
        ("scerevisiae_W303_ASM29281v1", False, KEY)
    ]
    assert rows[0].found_by.endswith(
        "FASTA only, and the tier already held the set with a DERIVED annotation "
        "(S288C models lifted by Liftoff), every member matching its sha256"
    )
    assert not (tmp_path / "staging").exists()


def test_a_strain_spelled_without_ncbis_separator_finds_its_held_derived_set(
    tmp_path: Path,
) -> None:
    """Sardi 2018 writes ``L1374``; NCBI labels the assembly ``L_1374`` and a search
    for ``L1374`` returns nothing. The tier's set (deposited as ``L1374``, its report
    stating ``strain=L_1374``) gives the spelling NCBI is also searched under, and the
    held set is adopted as derived.
    """
    data_root = tmp_path / "data"
    assembly_set = "scerevisiae_L1374_ASM2572718v1"
    deposit_derived(data_root, assembly_set, "GCA_025727185.1", "ASM2572718v1", "L1374")
    (
        Path(assembly_set_dir(assembly_set, str(data_root)))
        / "GCA_025727185.1_ASM2572718v1_assembly_report.txt"
    ).write_text("# Infraspecific name:  strain=L_1374\n")
    web = Web("L_1374", "GCA_025727185.1", "ASM2572718v1", gff=False)
    web.pages[lk.search_url(4932, "L1374")] = json.dumps({"reports": []}).encode()
    found = genome(web, tmp_path, "L1374")
    assert web.read[:2] == [lk.search_url(4932, "L1374"), lk.search_url(4932, "L_1374")]
    assert (found.outcome, found.assembly_set) == ("in_tier_derived", assembly_set)
    assert [c.strain for c in found.lookup.candidates] == ["L_1374"]


def test_a_fasta_only_strain_with_two_held_derived_sets_goes_to_the_owner(
    tmp_path: Path,
) -> None:
    """Two derived sets for one strain: which is its reference is not picked here."""
    deposit_derived(
        tmp_path / "data",
        "scerevisiae_W303_ASM29281v1",
        "GCA_000292815.1",
        "ASM29281v1",
    )
    deposit_derived(
        tmp_path / "data",
        "scerevisiae_W303_ASM216351v1",
        "GCA_002163515.1",
        "ASM216351v1",
    )
    web = Web("W303", "GCA_000292815.1", "ASM29281v1", gff=False)
    second = Web("W303", "GCA_002163515.1", "ASM216351v1", gff=False)
    search = lk.search_url(4932, "W303")
    reports = json.loads(web.pages[search])["reports"]
    reports += json.loads(second.pages[search])["reports"]
    web.pages.update({k: v for k, v in second.pages.items() if k != search})
    web.pages[search] = json.dumps({"reports": reports}).encode()
    found = genome(web, tmp_path, "W303")
    assert (found.outcome, found.assembly_set) == ("several_derived", None)
    assert found.sequence_sets == (
        "scerevisiae_W303_ASM29281v1",
        "scerevisiae_W303_ASM216351v1",
    )
    assert found.blocker is not None
    assert found.blocker[1] is StatusTag.needs_owner_decision
    assert found.blocker[0].endswith(
        "the tier holds a derived annotation on 2 of these assemblies "
        "(scerevisiae_W303_ASM29281v1, scerevisiae_W303_ASM216351v1), and which one "
        "is the strain's reference is the owner's decision"
    )
    assert not (tmp_path / "wt").exists()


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
    # The stage against the fixed TOKENS table: the live one places YPH499 on its
    # own assembly (2026-12-10), so a claim of S288C would be the table's, not this.
    monkeypatch.setattr(gates, "HAND_HOSTS", TOKENS)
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
    # The stage against the fixed TOKENS table: the live one places YPH499 on its
    # own assembly (2026-12-10), so a claim of S288C would be the table's, not this.
    monkeypatch.setattr(gates, "HAND_HOSTS", TOKENS)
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
    # DBY7286 is the verdict's own name, which the re-evaluation restates itself;
    # the session quoted nothing that writes it, so the stage does not hand it on.
    assert recorder.hosts == [("W303",)]
    assert [h.name_verified for h in record.hosts] == [False, True]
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


# --------------------------------------------------------------------------- #
# Defects observed in the host sweep of 2026-12-09, each with the row's own strings
# --------------------------------------------------------------------------- #
JACKSON_KEY = "jacksonSimultaneousEstimationGene2023"
JACKSON = (
    "All yeast strains used in this work are derived from the prototrophic FY4 "
    "(MATa) and FY5 (MAT\u03b1) parental strains (47)."
)
HO_KEY = "hoUnificationProteinAbundance2018"
HACKETT_KEY = "hackettSystemslevelAnalysisMechanisms2016"
BOER_KEY = "boerGrowthlimitingIntracellularMetabolites2010"
HACKETT = (
    "FY derivative strains of Saccharomyces cerevisiae were grown at 25 distinct "
    "steady states in chemostats"
)
BOER = "Three isogenic FY derivative strains (Winston et al., 1995) were used"
WINSTON_TITLE = (
    "Construction of a set of convenient Saccharomyces cerevisiae strains that are "
    "isogenic to S288C."
)
YUE_KEY = "yueContrastingEvolutionaryGenome2017"
YUE = (
    "The reference strains for S. cerevisiae (S288C) and S. paradoxus (CBS432) were "
    "included for quality control"
)
EDER_KEY = "ederQTLMappingModelled2020"


def sweep_library(tmp_path: Path) -> Path:
    """A mirror holding the sentences the sweep's sessions quoted, file by file."""
    root = tmp_path / "torchcell-library"
    pages = {
        JACKSON_KEY: f"## 4.1 Strains\n\n{JACKSON}\n",
        HO_KEY: "We unified 21 protein abundance datasets into molecules per cell.\n",
        HACKETT_KEY: f"## Strains and culture conditions\n\n{HACKETT}.\n",
        BOER_KEY: f"{BOER}.\n\n## References\n\nWinston F. {WINSTON_TITLE}\n",
        YUE_KEY: f"## Strain sampling\n\n{YUE}.\n",
    }
    for key, text in pages.items():
        (root / key).mkdir(parents=True)
        (root / key / "paper.md").write_text(text)
    return root


def sweep_quote(key: str, text: str) -> HostQuote:
    return HostQuote(citation_key=key, file="paper.md", quote=text)


def sweep_decide(
    resolution: StrainResolution, key: str, root: Path, **more: Any
) -> host.HostResolution:
    """``decide`` against the hand-written host table, as the stage runs it."""
    return host.decide(
        resolution,
        citation_key=key,
        organism="S. cerevisiae",
        tokens=gates.HAND_HOSTS,
        library_root=root,
        **more,
    )


def unnamed_verdict(key: str) -> CandidateVerdict:
    """G2 as the sweep found it for Jackson 2023, Ho 2018 and Hackett 2016."""
    reason = (
        "assembly_set: the row names 0 host(s) (none); refused like "
        "Excluded.rule='no-sequence'"
    )
    return admissible_verdict(
        citation_key=key,
        gates=(
            gate("G1"),
            GateResult(gate="G2", outcome="fail", reason=reason),
            gate("G3"),
            gate("G4"),
            gate("G5"),
        ),
        g2=G2Record(branch="assembly_set", outcome="absent_unnamed", hosts=()),
    )


def sweep_resolve(
    tmp_path: Path,
    key: str,
    resolutions: list[StrainResolution],
    after: CandidateVerdict,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[host.HostStageRecord, Recorder, Path]:
    worktree = tmp_path / "wt"
    write_verdict(worktree, unnamed_verdict(key))
    recorder = Recorder(after)
    monkeypatch.setattr(host, "rehost", recorder.rehost)
    monkeypatch.setattr(host, "commit", recorder.commit)
    run = CandidateRun(
        candidate=Candidate(slug="sweep", row_name="Sweep row", doi="d"),
        worktree=str(worktree),
        citation_key=key,
    )
    record = host.resolve(
        run,
        resolutions,
        organism=YEAST,
        library_root=sweep_library(tmp_path),
        data_root=str(tmp_path / "data"),
        staging_root=tmp_path / "staging",
        today="2026-12-09",
        session_id="s1",
        model="m",
        get=Web("unused", "GCA_000000001.1", "A1", gff=False),
        sites=(),
    )
    return record, recorder, worktree


def jackson_resolutions() -> list[StrainResolution]:
    settle = "Winston 1995, Yeast 11:53-55, DOI 10.1002/yea.320110107"
    return [
        StrainResolution(
            written_name=name,
            outcome="undetermined",
            quotes=[sweep_quote(JACKSON_KEY, JACKSON)],
            settling_source=settle,
        )
        for name in ("FY4", "FY5")
    ]


def test_jackson2023_names_the_table_places_end_resolved_as_g2_reads_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Defect 2: G2 read pass on FY4 while the stage ended blocked on FY4 and FY5.

    The session called both undetermined (it could not read Winston 1995). The host
    table places both on S288C, which is how the gate reads them, so the stage's
    record says the same and leaves no blocker.
    """
    passing = admissible_verdict(citation_key=JACKSON_KEY)
    record, recorder, worktree = sweep_resolve(
        tmp_path, JACKSON_KEY, jackson_resolutions(), passing, monkeypatch
    )
    assert [
        (h.written_name, h.outcome, h.reference, h.same_strain, h.placed_by)
        for h in record.hosts
    ] == [
        ("FY4", "resolved_to_existing_set", "S288C", False, gates.HAND_ORIGIN),
        ("FY5", "resolved_to_existing_set", "S288C", False, gates.HAND_ORIGIN),
    ]
    assert recorder.hosts == [("FY4", "FY5")]
    # The table already holds the names: no row is written for them.
    assert load_rows(worktree / "database" / "host_tokens") == ()
    assert host.blockers(record, passing) == []


def test_a_passing_g2_leaves_the_stage_no_blocker_whatever_a_host_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Defect 2, the rule itself: the stage ends where the gate does."""
    passing = admissible_verdict(citation_key=JACKSON_KEY)
    stray = StrainResolution(
        written_name="YPH499", outcome="undetermined", settling_source="nobody"
    )
    record, _, _ = sweep_resolve(tmp_path, JACKSON_KEY, [stray], passing, monkeypatch)
    assert record.hosts[0].outcome == "undetermined"
    assert host.blockers(record, passing) == []
    open_g2 = unnamed_verdict(JACKSON_KEY)
    assert [line for line, _ in host.blockers(record, open_g2)] == [
        "host YPH499: undetermined (no verified quote contains the written name "
        "'YPH499'); what would settle it: nobody",
        "G2 fail: assembly_set: the row names 0 host(s) (none); refused like "
        "Excluded.rule='no-sequence'",
    ]


def test_ho2018_a_placeholder_is_not_a_host_and_never_reaches_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Defect 3: '(no strain named in Ho 2018)' became G2's host."""
    placeholder = StrainResolution(
        written_name="(no strain named in Ho 2018)",
        outcome="undetermined",
        settling_source="Huh 2003 doi 10.1038/nature02026",
    )
    still = unnamed_verdict(HO_KEY)
    record, recorder, worktree = sweep_resolve(
        tmp_path, HO_KEY, [placeholder], still, monkeypatch
    )
    found = record.hosts[0]
    assert (found.outcome, found.name_verified) == ("undetermined", False)
    assert found.problems == (
        "'(no strain named in Ho 2018)' is a phrase, not a strain name (it holds "
        "the plain words no, strain, named, in): a host is the name itself, as the "
        "source writes it",
    )
    assert recorder.hosts == [()]
    assert load_rows(worktree / "database" / "host_tokens") == ()


@pytest.mark.parametrize(
    ("name", "quotes", "problems"),
    [
        (
            "BY4741",
            [sweep_quote(HO_KEY, "We unified 21 protein abundance datasets")],
            ("no verified quote contains the written name 'BY4741'",),
        ),
        (
            "BY4741",
            [sweep_quote(HO_KEY, "All strains were BY4741 derivatives, as shown.")],
            (
                f"a quote is not in {HO_KEY}/paper.md: 'All strains were BY4741 "
                "derivatives, as shown.'",
                "no verified quote contains the written name 'BY4741'",
            ),
        ),
        ("BY4741", [], ("no verified quote contains the written name 'BY4741'",)),
    ],
)
def test_a_name_no_mirror_quote_writes_is_not_given_to_the_gate(
    tmp_path: Path, name: str, quotes: list[HostQuote], problems: tuple[str, ...]
) -> None:
    """Defect 3, the rule: the name verbatim in a quote, the quote in the mirror.

    BY4741 is a name the table places, and the gate would pass on it; a session
    that returns it for a paper that never writes it has stated nothing.
    """
    found = sweep_decide(
        StrainResolution(
            written_name=name,
            outcome="resolved_to_existing_set",
            reference="S288C",
            quotes=quotes,
        ),
        HO_KEY,
        sweep_library(tmp_path),
    )
    assert (found.outcome, found.name_verified) == ("undetermined", False)
    assert found.problems == problems


def test_hackett2016_a_phrase_about_strains_is_not_written_as_a_host_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Defect 4: 'FY derivative strains' was placed on S288C and committed as a row."""
    phrase = StrainResolution(
        written_name="FY derivative strains",
        outcome="resolved_to_existing_set",
        reference="S288C",
        quotes=[
            sweep_quote(HACKETT_KEY, HACKETT),
            sweep_quote(BOER_KEY, BOER),
            sweep_quote(BOER_KEY, WINSTON_TITLE),
        ],
    )
    still = unnamed_verdict(HACKETT_KEY)
    record, recorder, worktree = sweep_resolve(
        tmp_path, HACKETT_KEY, [phrase], still, monkeypatch
    )
    found = record.hosts[0]
    assert (found.outcome, found.reference, found.token_row) == (
        "undetermined",
        None,
        None,
    )
    assert found.problems == (
        "'FY derivative strains' is a phrase, not a strain name (it holds the plain "
        "words derivative, strains): a host is the name itself, as the source "
        "writes it",
    )
    assert len(found.evidence) == 3
    assert recorder.hosts == [()]
    assert not (worktree / "database" / "host_tokens").exists()


def test_hackett2016_the_name_itself_is_placed_by_the_table(tmp_path: Path) -> None:
    """What a session sent back returns: ``FY``, which the table places on S288C."""
    found = sweep_decide(
        StrainResolution(
            written_name="FY",
            outcome="undetermined",
            quotes=[sweep_quote(BOER_KEY, BOER)],
        ),
        HACKETT_KEY,
        sweep_library(tmp_path),
    )
    assert (found.outcome, found.reference, found.name_verified) == (
        "resolved_to_existing_set",
        "S288C",
        True,
    )


def test_no_row_committed_in_this_checkout_is_a_phrase() -> None:
    """Every committed row loads, and loading refuses a name that is not one."""
    for row in load_rows():
        assert row.name.strip() == row.name


def cbs432(**overrides: Any) -> StrainResolution:
    fields: dict[str, Any] = {
        "written_name": "CBS432",
        "outcome": "resolved_needs_genome",
        "reference": "CBS432",
        "species": "Saccharomyces paradoxus",
        "quotes": [sweep_quote(YUE_KEY, YUE)],
    }
    fields.update(overrides)
    return StrainResolution(**fields)


def test_yue2017_a_strain_of_another_species_carries_the_species_a_quote_states(
    tmp_path: Path,
) -> None:
    """Defect 6: CBS432 is S. paradoxus, and the quote that names it says so."""
    root = sweep_library(tmp_path)
    found = sweep_decide(cbs432(), YUE_KEY, root)
    assert (found.outcome, found.reference, found.species, found.problems) == (
        "resolved_needs_genome",
        "CBS432",
        "Saccharomyces paradoxus",
        (),
    )
    own = sweep_decide(cbs432(species="Saccharomyces cerevisiae"), YUE_KEY, root)
    assert (own.outcome, own.species) == ("resolved_needs_genome", None)
    unstated = sweep_decide(cbs432(species="Saccharomyces uvarum"), YUE_KEY, root)
    assert unstated.problems == (
        "no verified quote that names 'CBS432' states the species 'Saccharomyces "
        "uvarum'",
    )
    short = sweep_decide(cbs432(species="S. paradoxus"), YUE_KEY, root)
    assert short.problems == ("the species 'S. paradoxus' is not a full binomial",)


def test_yue2017_the_genome_is_looked_up_under_the_species_the_source_states(
    tmp_path: Path,
) -> None:
    """Defect 6: the sweep asked taxon 4932 and reported "no public assembly".

    The fake serves CBS432 only under Saccharomyces paradoxus, as NCBI does
    (GCA_002079055.1, ASM207905v1); a query under 4932 is an unexpected fetch.
    """
    web = Web(
        "CBS432",
        "GCA_002079055.1",
        "ASM207905v1",
        gff=True,
        taxon="Saccharomyces paradoxus",
    )
    found = host.genome_step(
        "CBS432",
        YEAST,
        citation_key=YUE_KEY,
        staging_root=tmp_path / "staging",
        data_root=str(tmp_path / "data"),
        sources_dir=tmp_path / "wt" / "database" / "genome_sources",
        today="2026-12-09",
        get=web,
        sites=(),
        species="Saccharomyces paradoxus",
    )
    assert web.read[0] == (
        "https://api.ncbi.nlm.nih.gov/datasets/v2/genome/taxon/"
        "Saccharomyces%20paradoxus/dataset_report"
        "?filters.search_text=CBS432&page_size=200"
    )
    assert (found.outcome, found.assembly_set, found.lookup.outcome) == (
        "other_species",
        None,
        "annotated",
    )
    assert found.lookup.organism == "Saccharomyces paradoxus"
    # Nothing is deposited for a species the host table has no place for.
    assert not (tmp_path / "data").exists()
    assert not (tmp_path / "wt").exists()
    assert found.blocker == (
        "host CBS432: the source states Saccharomyces paradoxus, which is not the "
        "candidate's organism; looked up under that species (CBS432: annotated "
        "(GCA_002079055.1 ASM207905v1 (Chromosome, A University))); nothing was "
        "deposited, because the host table places a strain of another species "
        "nowhere (the owner's decision)",
        StatusTag.needs_owner_decision,
    )


def liti_verdict(*unplaced: str) -> CandidateVerdict:
    """Liti 2009's G2 in small: S288C reads, YS2 has no public genome, others no set."""
    hosts = (
        G2Host(
            name="S288C",
            assembly_set="sgd_S288C_R64-4-1_20230830",
            resolvable=True,
            readable=True,
            annotated=True,
        ),
        G2Host(
            name="YS2",
            assembly_set=None,
            resolvable=False,
            readable=False,
            public=False,
        ),
        *(
            G2Host(name=n, assembly_set=None, resolvable=False, readable=False)
            for n in unplaced
        ),
    )
    reason = "assembly_set: " + "; ".join(
        [
            "S288C -> sgd_S288C_R64-4-1_20230830 resolves and reads",
            "YS2 has no public genome (refused: FASTA and GFF required)",
            *(
                f"{n} has no assembly set (genomes-tier deposit PR first)"
                for n in unplaced
            ),
        ]
    )
    return admissible_verdict(
        citation_key="litiPopulationGenomicsDomestic2009",
        gates=(
            gate("G1"),
            GateResult(gate="G2", outcome="fail", reason=reason),
            gate("G3"),
            gate("G4"),
            gate("G5"),
        ),
        g2=G2Record(
            branch="assembly_set", outcome="absent_no_public_genome", hosts=hosts
        ),
    )


def test_liti2009_one_host_with_no_public_genome_does_not_stop_the_other_isolates() -> (
    None
):
    """Defect 7: YS2 made G2 a refusal, and the stage skipped YS4, YS9 and BC187."""
    verdict = liti_verdict("YS4", "YS9", "BC187")
    assert verdict.gate("G2").outcome == "fail"
    assert [h.name for h in host.unresolved_hosts(verdict)] == ["YS4", "YS9", "BC187"]
    assert (host.actionable(verdict), host.needs_session(verdict)) == (True, True)
    # A refusal is still not a G2 a gate stage may pass on.
    assert host.deferrable(verdict) is False
    only_ys2 = liti_verdict()
    assert (host.actionable(only_ys2), host.needs_session(only_ys2)) == (False, False)


def test_strope2015_a_worktree_with_no_verdict_says_so_and_names_the_command(
    tmp_path: Path,
) -> None:
    """Defect 8: the branch holds no committed verdict."""
    key = "strope100genomesStrainsCerevisiae2015"
    with pytest.raises(host.NoVerdict) as raised:
        host.read_verdict(tmp_path, key)
    assert str(raised.value) == (
        f"no committed verdict at database/candidates/{key}.json in {tmp_path}: the "
        "host stage reads G2 from it and has no other input. `python -m "
        'torchcell.candidates gate --table <yeast|bacteria> --row "<row name>" '
        f"--citation-key {key} --write` writes it"
    )
    assert host.gate_command(
        "yeast", "Strope 2015 (100 clinical and natural genomes)", key
    ) == (
        "python -m torchcell.candidates gate --table yeast --row "
        f'"Strope 2015 (100 clinical and natural genomes)" --citation-key {key} '
        "--write"
    )
