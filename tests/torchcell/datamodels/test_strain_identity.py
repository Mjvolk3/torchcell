# tests/torchcell/datamodels/test_strain_identity.py
# [[tests.torchcell.datamodels.test_strain_identity]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datamodels/test_strain_identity.py
"""Name-free strain identity: what the hash reads, and what it must not confuse."""

from __future__ import annotations

import hashlib
import json

import pytest

from torchcell.datamodels import schema as s
from torchcell.datamodels.strain_background import (
    BRACHMANN_1998,
    baid_background,
    pending_source_review,
    standard_allele,
    standard_background,
)
from torchcell.datamodels.strain_identity import (
    GAP_KEY,
    STRAIN_IDENTITY_VERSION,
    reference_identity,
    strain_identity,
)
from torchcell.verification.sourced import ProvenanceGap, ProvenanceGapReason

BW25113_SET: s.AssemblySet = "ecoli_K12_BW25113_ASM75055v1"
BW25113_STATEMENT = "rrnB3 lacZ4787 hsdR514 (araBAD)567 (rhaBAD)568 rph-1"


def _by4741(name: str = "BY4741") -> s.EukaryoticStrainBackground:
    background = standard_background("BY4741", resolve_with=BRACHMANN_1998)
    return background.model_copy(update={"name": name})


def _gap(field: str) -> ProvenanceGap:
    return ProvenanceGap(
        field=field, reason=ProvenanceGapReason.not_reported_by_primary
    )


def _bacterial(**update: object) -> s.StrainBackground:
    fields: dict[str, object] = {
        "name": "BW25113",
        "reference_strain": "BW25113",
        "assembly_set": BW25113_SET,
        "provenance_gaps": [_gap("provenance")],
    }
    fields.update(update)
    return s.StrainBackground.model_validate(fields)


def test_same_strain_under_two_names_is_one_identity() -> None:
    """The name, the parents and the construction sentence never reach the hash."""
    one = _by4741()
    other = one.model_copy(
        update={
            "name": "Y7092-parent",
            "parents": ["somebody's stock"],
            "construction": "received from another lab",
        }
    )
    assert one.name != other.name
    assert strain_identity(one) == strain_identity(other)
    assert "BY4741" not in strain_identity(one).canonical
    assert "Y7092-parent" not in strain_identity(other).canonical


def test_allele_order_does_not_change_the_identity() -> None:
    """Edits are sorted by their own canonical form, not by loader order."""
    forward = _by4741()
    backward = forward.model_copy(update={"alleles": forward.alleles[::-1]})
    assert forward.alleles != backward.alleles
    assert strain_identity(forward).sha256 == strain_identity(backward).sha256
    assert strain_identity(forward).canonical == strain_identity(backward).canonical


def test_integration_order_does_not_change_the_identity() -> None:
    """Two cassettes listed in either order are one strain."""
    base = baid_background()
    second = base.integrations[0].model_copy(update={"locus": "X4", "name": "X4::g"})
    forward = base.model_copy(update={"integrations": [base.integrations[0], second]})
    backward = base.model_copy(update={"integrations": [second, base.integrations[0]]})
    assert strain_identity(forward).sha256 == strain_identity(backward).sha256
    assert strain_identity(forward).n_edits == len(base.alleles) + 2


def test_distinct_edits_are_distinct_identities() -> None:
    """One more allele, one fewer allele, or another edit kind is another strain."""
    by4741 = _by4741()
    extra = standard_allele("lys2Δ0", s.Zygosity.haploid, resolve_with=BRACHMANN_1998)
    more = by4741.model_copy(update={"alleles": [*by4741.alleles, extra]})
    fewer = by4741.model_copy(update={"alleles": by4741.alleles[1:]})
    first = by4741.alleles[0]
    assert first.edit is s.AlleleEdit.partial_deletion
    retyped = by4741.model_copy(
        update={
            "alleles": [
                first.model_copy(update={"edit": s.AlleleEdit.full_deletion}),
                *by4741.alleles[1:],
            ]
        }
    )
    hashes = {strain_identity(b).sha256 for b in (by4741, more, fewer, retyped)}
    assert len(hashes) == 4
    assert strain_identity(more).n_edits == strain_identity(by4741).n_edits + 1


def test_mating_type_ploidy_and_assembly_set_are_identity() -> None:
    """BY4741 and BY4742 differ, and neither is the bare S288C reference."""
    by4741 = standard_background("BY4741", resolve_with=BRACHMANN_1998)
    by4742 = standard_background("BY4742", resolve_with=BRACHMANN_1998)
    by4743 = standard_background("BY4743", resolve_with=BRACHMANN_1998)
    bare = reference_identity(s.SGD_S288C_ASSEMBLY_SET)
    hashes = {
        strain_identity(by4741).sha256,
        strain_identity(by4742).sha256,
        strain_identity(by4743).sha256,
        bare.sha256,
        reference_identity(BW25113_SET).sha256,
    }
    assert len(hashes) == 5
    flipped = by4741.model_copy(update={"mating_type": s.MatingType.alpha})
    assert strain_identity(flipped).sha256 != strain_identity(by4741).sha256
    # same loci, same edit kinds: the coarse key cannot tell a mating type apart
    assert strain_identity(flipped).site_sha256 == strain_identity(by4741).site_sha256


def test_a_gapped_mating_type_is_not_a_stated_one() -> None:
    """An unknown mating type differs from MATa and from MATalpha, and is listed."""
    by4741 = _by4741()
    unknown = by4741.model_copy(
        update={
            "mating_type": None,
            "provenance_gaps": [*by4741.provenance_gaps, _gap("mating_type")],
        }
    )
    known = strain_identity(by4741)
    gapped = strain_identity(unknown)
    alpha = strain_identity(
        by4741.model_copy(update={"mating_type": s.MatingType.alpha})
    )
    assert len({known.sha256, gapped.sha256, alpha.sha256}) == 3
    assert gapped.unknowns == ["mating_type"]
    assert not gapped.is_fully_described
    assert known.unknowns == []
    assert known.is_fully_described
    assert json.loads(gapped.canonical)["mating_type"] == {GAP_KEY: "mating_type"}


def test_a_gapped_zygosity_is_not_a_stated_one() -> None:
    """An allele whose copy count is a typed gap is not the same allele with a count."""
    by4741 = _by4741()
    first = by4741.alleles[0]
    gapped_allele = first.model_copy(
        update={
            "zygosity": None,
            "provenance_gaps": [*first.provenance_gaps, _gap("zygosity")],
        }
    )
    unknown = by4741.model_copy(
        update={"alleles": [gapped_allele, *by4741.alleles[1:]]}
    )
    s.EukaryoticStrainBackground.model_validate(unknown.model_dump())
    assert strain_identity(unknown).sha256 != strain_identity(by4741).sha256
    assert strain_identity(unknown).unknowns == [
        f"alleles[{first.systematic_gene_name}].zygosity"
    ]


def test_known_absence_differs_from_unknown_edits() -> None:
    """No edit, edits known only as a string, and unknown edits are three strains."""
    no_edit = _bacterial()
    statement_only = _bacterial(genotype_statement=BW25113_STATEMENT)
    unknown = _bacterial(
        provenance_gaps=[_gap("provenance"), _gap("genotype_statement")]
    )
    ids = [strain_identity(b) for b in (no_edit, statement_only, unknown)]
    assert len({i.sha256 for i in ids}) == 3
    assert ids[0].unknowns == []
    assert ids[1].unknowns == ["genotype_statement"]
    assert ids[2].unknowns == ["genotype_statement"]
    assert all(i.n_edits == 0 for i in ids)
    # a background that states no edit is the bare reference, name aside
    assert ids[0].canonical == reference_identity(BW25113_SET).canonical
    assert ids[0].sha256 == reference_identity(BW25113_SET).sha256
    respaced = _bacterial(
        name="BW25113 (Keio parent)",
        genotype_statement="  rrnB3  lacZ4787 hsdR514\n(araBAD)567 (rhaBAD)568 rph-1 ",
    )
    assert strain_identity(respaced).sha256 == ids[1].sha256


def test_a_sourcing_gap_does_not_change_the_identity() -> None:
    """A quoted allele and an asserted one are the same allele; the count records it."""
    asserted = standard_background("BY4741", resolve_with=BRACHMANN_1998)
    one_allele = asserted.alleles[0]
    stripped = asserted.model_copy(
        update={
            "alleles": [
                a.model_copy(
                    update={
                        "provenance_gaps": [
                            pending_source_review("provenance", BRACHMANN_1998, "other")
                        ]
                    }
                )
                for a in asserted.alleles
            ]
        }
    )
    assert stripped.alleles[0].provenance_gaps != one_allele.provenance_gaps
    assert strain_identity(stripped).sha256 == strain_identity(asserted).sha256
    assert strain_identity(asserted).n_unsourced == len(asserted.alleles) + 1


def test_the_hash_is_the_sha256_of_the_canonical_string() -> None:
    """The audit string is exactly what was hashed, and it states its version."""
    identity = strain_identity(_by4741())
    assert (
        hashlib.sha256(identity.canonical.encode("utf-8")).hexdigest()
        == identity.sha256
    )
    body = json.loads(identity.canonical)
    assert body["version"] == STRAIN_IDENTITY_VERSION == identity.version
    assert sorted(body) == ["assembly_set", "edits", "mating_type", "ploidy", "version"]
    assert {e["kind"] for e in body["edits"]} == {"allele"}
    assert identity.assembly_set == s.SGD_S288C_ASSEMBLY_SET


def test_baid_cassettes_are_edits_and_a_placement_gap_is_outside() -> None:
    """The bAID host is BY4742 plus its integrations, and its placement gap is not an unknown."""
    baid = baid_background()
    identity = strain_identity(baid)
    assert identity.n_edits == len(baid.alleles) + len(baid.integrations)
    assert len(baid.integrations) >= 1
    assert "placement" in baid.integrations[0].gapped_fields()
    assert identity.unknowns == []
    bare = baid.model_copy(update={"integrations": []})
    assert strain_identity(bare).sha256 != identity.sha256
    assert strain_identity(bare).site_sha256 != identity.site_sha256


def test_an_unknown_background_class_is_refused() -> None:
    """A subclass may add genome content, so it is never hashed as its base."""

    class _Third(s.StrainBackground):
        pass

    third = _Third.model_validate(_bacterial().model_dump())
    with pytest.raises(TypeError, match="_Third"):
        strain_identity(third)


def test_a_gap_on_an_optional_span_does_not_split_an_allele() -> None:
    """A missing deleted span is "not given" with or without a declared gap."""
    by4741 = _by4741()
    declared = by4741.model_copy(
        update={
            "alleles": [
                a.model_copy(
                    update={
                        "provenance_gaps": [*a.provenance_gaps, _gap("deleted_span")]
                    }
                )
                for a in by4741.alleles
            ]
        }
    )
    s.EukaryoticStrainBackground.model_validate(declared.model_dump())
    assert strain_identity(declared).sha256 == strain_identity(by4741).sha256
    assert strain_identity(declared).unknowns == []
    span = s.GenomicSpan(
        chromosome="XV", start=721946, end=722608, assembly=s.SGD_S288C_ASSEMBLY_SET
    )
    stated = by4741.model_copy(
        update={
            "alleles": [
                by4741.alleles[0].model_copy(update={"deleted_span": span}),
                *by4741.alleles[1:],
            ]
        }
    )
    assert strain_identity(stated).sha256 != strain_identity(by4741).sha256


def test_a_gap_on_an_unplaced_field_is_refused() -> None:
    """A gap this module has not classified raises instead of being dropped."""
    gapped = _bacterial(provenance_gaps=[_gap("provenance"), _gap("parents")])
    assert strain_identity(gapped).sha256 == strain_identity(_bacterial()).sha256
    allele = _by4741().alleles[0]
    odd = allele.model_copy(
        update={"provenance_gaps": [*allele.provenance_gaps, _gap("gene_name")]}
    )
    by4741 = _by4741()
    with pytest.raises(ValueError, match="gene_name"):
        strain_identity(by4741.model_copy(update={"alleles": [odd]}))


def test_two_unknown_genotypes_share_a_hash_and_are_not_an_equivalence() -> None:
    """Equal hashes guarantee nothing once an unknown entered them; the flag says so."""
    one = _bacterial(
        name="NCM3722", provenance_gaps=[_gap("provenance"), _gap("genotype_statement")]
    )
    other = _bacterial(
        name="an eSGA conjugant",
        provenance_gaps=[_gap("provenance"), _gap("genotype_statement")],
    )
    assert strain_identity(one).sha256 == strain_identity(other).sha256
    assert not strain_identity(one).is_fully_described
    assert not strain_identity(other).is_fully_described
    assert reference_identity(BW25113_SET).is_fully_described
