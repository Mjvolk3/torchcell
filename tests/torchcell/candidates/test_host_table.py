# tests/torchcell/candidates/test_host_table.py
# [[tests.torchcell.candidates.test_host_table]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/candidates/test_host_table.py
"""Resolved strain names as data rows, and how they join the hand-written host table."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from tests.torchcell.candidates._builders import evidence
from torchcell.candidates import gates
from torchcell.candidates.host_table import (
    HostRow,
    StrainAlias,
    load_rows,
    name_pattern,
    row_filename,
    row_path,
    strain_name_problem,
    write_row,
)
from torchcell.sequence.genome.provision import (
    GenomeSourceRow,
    NcbiAssemblySource,
    Readback,
    source_row_path,
)


def row(name: str = "YPH499", reference: str = "S288C", **overrides: Any) -> HostRow:
    fields: dict[str, Any] = {
        "name": name,
        "organism": "S. cerevisiae",
        "reference": reference,
        "same_strain": False,
        "edits": ("ura3-52", "lys2-801"),
        "evidence": (evidence(f"{name} is congenic with {reference}"),),
        "citation_key": "schulteKey2023",
        "resolved_on": "2026-12-08",
        "resolved_by": "onboarding host stage, session s1 (m)",
    }
    fields.update(overrides)
    return HostRow(**fields)


def source_row(strain: str, assembly_set: str, *, genes: int = 5000) -> GenomeSourceRow:
    return GenomeSourceRow(
        source=NcbiAssemblySource(
            assembly_set=assembly_set,
            organism="Saccharomyces cerevisiae",
            strain=strain,
            source="NCBI GenBank",
            release="2020",
            accession="GCA_000000001.1",
            assembly_name="A1",
            notes="fixture",
        ),
        readback=Readback(
            assembly_set=assembly_set,
            sequences=16,
            base_pairs=12_000_000,
            gff_genes=genes,
            gff_pseudogenes=0,
            gff_cds=genes,
        ),
        found_by="by name",
        deposited_on="2026-12-08",
    )


HAND = (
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
        name="4CAR1",
        organism="S. cerevisiae",
        pattern=r"\b4CAR1\b",
        assembly_set=None,
        public_assembly=False,
    ),
    gates.HostToken(
        name="MG1655", organism="E. coli", pattern=r"\bMG1655\b", assembly_set="k12"
    ),
)


def merged(
    rows: tuple[HostRow, ...] = (), sources: tuple[GenomeSourceRow, ...] = ()
) -> tuple[gates.HostToken, ...]:
    return gates.merge_host_rows(
        HAND, rows, sources, rows_dir=Path("/rows"), sources_dir=Path("/sources")
    )


def test_a_row_is_its_alias_name_citation_key_reference_and_edits() -> None:
    assert row().alias() == StrainAlias(
        name="YPH499",
        citation_key="schulteKey2023",
        reference="S288C",
        edits=("ura3-52", "lys2-801"),
    )


def test_a_row_that_is_its_own_reference_or_the_reference_with_edits_is_refused() -> (
    None
):
    with pytest.raises(ValueError, match="is its own reference"):
        row(name="s288c", edits=())
    with pytest.raises(
        ValueError, match="the reference strain itself carries no edits"
    ):
        row(same_strain=True)
    with pytest.raises(ValueError, match="evidence"):
        row(evidence=())


@pytest.mark.parametrize(
    ("text", "matches"),
    [
        ("the FY4 parent", True),
        ("FY4", True),
        ("(FY4)", True),
        ("FY4-derived", True),
        ("FY46", False),
        ("xFY4", False),
    ],
)
def test_name_pattern_matches_the_whole_name_only(text: str, matches: bool) -> None:
    assert (re.search(name_pattern("FY4"), text) is not None) is matches


def test_name_pattern_escapes_a_name_with_regex_characters() -> None:
    assert re.search(name_pattern("C41(DE3)"), "in C41(DE3) cells") is not None
    assert re.search(name_pattern("C41(DE3)"), "in C41DE3 cells") is None


def test_rows_are_filed_by_organism_and_name_and_never_rewritten(
    tmp_path: Path,
) -> None:
    first = row()
    path = write_row(first, tmp_path)
    assert path == tmp_path / "scerevisiae" / "YPH499.json"
    assert row_filename("ATCC 201388") == "ATCC-201388.json"
    assert row_path(row(name="PJ69-4alpha"), tmp_path).name == "PJ69-4alpha.json"
    assert load_rows(tmp_path) == (first,)
    with pytest.raises(FileExistsError, match="is never rewritten"):
        write_row(first, tmp_path)


def test_a_row_filed_under_another_name_is_refused(tmp_path: Path) -> None:
    target = tmp_path / "ecoli" / "YPH499.json"
    target.parent.mkdir()
    target.write_text(row().model_dump_json())
    with pytest.raises(ValueError, match="which is filed as"):
        load_rows(tmp_path)


def test_no_rows_directory_means_no_rows(tmp_path: Path) -> None:
    assert load_rows(tmp_path / "absent") == ()


def test_a_resolved_name_becomes_a_token_carrying_its_references_set() -> None:
    tokens = merged((row(),))
    assert tokens[: len(HAND)] == HAND
    token = tokens[-1]
    assert (token.name, token.assembly_set, token.reference) == (
        "YPH499",
        "sgd_set",
        "S288C",
    )
    assert token.origin == "/rows/scerevisiae/YPH499.json"
    assert gates.reference_of(token) == "S288C"
    assert gates.is_reference_name(token, "YPH499") is False


def test_a_name_that_is_the_reference_itself_is_not_reported_as_edits() -> None:
    same = row(name="ATCC 201388", same_strain=True, edits=())
    token = merged((same,))[-1]
    assert token.reference_spellings is None
    assert gates.is_reference_name(token, "ATCC 201388") is True


def test_a_name_on_a_reference_with_no_token_resolves_to_no_set() -> None:
    token = merged((row(name="SR8", reference="D452-2"),))[-1]
    assert (token.assembly_set, token.public_assembly, token.reference) == (
        None,
        True,
        "D452-2",
    )


def test_a_name_on_a_reference_with_no_public_genome_inherits_the_refusal() -> None:
    token = merged((row(name="MTF2621", reference="4CAR1"),))[-1]
    assert (token.assembly_set, token.public_assembly) == (None, False)


def test_a_deposited_set_fills_the_hand_token_that_had_none() -> None:
    tokens = merged(
        (row(name="W303-1A", reference="W303"),),
        (source_row("W303", "scerevisiae_W303_A1"),),
    )
    by_name = {t.name: t for t in tokens}
    assert by_name["W303"].assembly_set == "scerevisiae_W303_A1"
    assert by_name["W303-1A"].assembly_set == "scerevisiae_W303_A1"
    assert len(tokens) == len(HAND) + 1


def test_a_deposited_set_flips_a_token_that_said_no_public_genome() -> None:
    token = {
        t.name: t for t in merged((), (source_row("4CAR1", "scerevisiae_4CAR1"),))
    }["4CAR1"]
    assert (token.assembly_set, token.public_assembly) == ("scerevisiae_4CAR1", True)


def test_a_deposited_set_of_an_unlisted_strain_is_a_new_reference_token() -> None:
    token = merged((), (source_row("YPS606", "scerevisiae_YPS606_A1"),))[-1]
    assert (token.name, token.assembly_set, token.reference) == (
        "YPS606",
        "scerevisiae_YPS606_A1",
        None,
    )
    assert token.origin == "/sources/scerevisiae_YPS606_A1.json"
    assert re.search(token.pattern, "strain YPS606 was") is not None


def test_one_name_on_two_references_is_refused_naming_both_rows() -> None:
    with pytest.raises(gates.HostCollision) as error:
        merged((row(name="BY4741", reference="W303"),))
    assert str(error.value) == (
        "'BY4741' maps to two references: /rows/scerevisiae/BY4741.json says "
        "'W303', 'S288C' in torchcell/candidates/gates.py says 'S288C'"
    )


def test_two_rows_for_one_name_are_refused_naming_both_files() -> None:
    with pytest.raises(gates.HostCollision) as error:
        merged((row(name="YPH499"), row(name="yph-499")))
    assert str(error.value) == (
        "'yph-499' has two rows: /rows/scerevisiae/yph-499.json and "
        "/rows/scerevisiae/YPH499.json"
    )


def test_a_row_that_repeats_what_a_hand_token_says_is_allowed() -> None:
    token = merged((row(name="BY4741", same_strain=True, edits=()),))[-1]
    assert (token.name, token.reference, token.assembly_set) == (
        "BY4741",
        "S288C",
        "sgd_set",
    )


def test_a_deposit_for_a_strain_another_set_already_holds_is_refused() -> None:
    with pytest.raises(gates.HostCollision) as error:
        merged((), (source_row("S288C", "another_set"),))
    assert str(error.value) == (
        "'S288C' maps to two assembly sets: /sources/another_set.json deposits "
        "another_set, 'S288C' in torchcell/candidates/gates.py says sgd_set"
    )


def test_a_deposit_for_a_name_a_token_places_elsewhere_is_refused() -> None:
    with pytest.raises(gates.HostCollision) as error:
        merged((), (source_row("BY4741", "scerevisiae_BY4741_A1"),))
    assert str(error.value) == (
        "'BY4741' maps to two references: /sources/scerevisiae_BY4741_A1.json "
        "deposits it as its own reference, 'S288C' in torchcell/candidates/gates.py "
        "places it on 'S288C'"
    )


def test_the_served_table_is_the_hand_tokens_plus_the_committed_rows() -> None:
    names = [t.name for t in gates.HOSTS]
    assert names[: len(gates.HAND_HOSTS)] == [t.name for t in gates.HAND_HOSTS]
    assert len(names) == len(set(names))
    assert all(t.origin is None for t in gates.HAND_HOSTS)
    assert {(t.name, t.origin) for t in gates.HOSTS[len(gates.HAND_HOSTS) :]} == {
        (r.name, str(row_path(r))) for r in load_rows()
    } | {
        (s.source.strain, str(source_row_path(s.source.assembly_set)))
        for s in gates.SOURCE_ROWS
        if s.source.strain not in {t.name for t in gates.HAND_HOSTS}
    }


@pytest.mark.parametrize(
    ("name", "words"),
    [
        ("FY derivative strains", "words derivative, strains"),
        ("(no strain named in Ho 2018)", "words no, strain, named, in"),
        ("BY4741 wild-type", "word wild-type"),
        ("the parental strain", "words the, parental, strain"),
    ],
)
def test_a_phrase_or_a_placeholder_is_not_a_strain_name(name: str, words: str) -> None:
    """Hackett 2016 and Ho 2018: what a session returned in place of a name."""
    problem = strain_name_problem(name)
    assert problem == (
        f"{name!r} is a phrase, not a strain name (it holds the plain {words}): a "
        "host is the name itself, as the source writes it"
    )
    with pytest.raises(ValueError, match="is a phrase, not a strain name"):
        row(name)


def test_strain_names_the_sweep_met_have_a_names_shape() -> None:
    names = [
        "FY4", "FY", "S288C", "BY4741", "ATCC 201388", "GSY 6704", "RM11-1a",
        "CEN.PK113-7D", "EthanolRed", "UWOPS83-787.3", "YIIc17_E5", "4CAR1", "T73",
        "MTF2621", "Sigma1278b", "BL21star(DE3)", "DOT-T1E", "L-1374", "W303-1a",
        "yph-499",
    ]  # fmt: skip
    assert {n: strain_name_problem(n) for n in names} == dict.fromkeys(names)


def test_a_row_whose_evidence_never_writes_its_name_is_refused() -> None:
    """A row is about the name its quotes hold; ``FY46`` does not write ``FY4``."""
    with pytest.raises(ValueError, match="no quote of the row's evidence contains"):
        row("FY4", evidence=(evidence("Strain FY46 is isogenic to S288C"),))
    assert strain_name_problem("  ") == "the name is empty"
