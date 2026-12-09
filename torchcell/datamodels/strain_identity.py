# torchcell/datamodels/strain_identity.py
# [[torchcell.datamodels.strain_identity]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datamodels/strain_identity
# Test file: tests/torchcell/datamodels/test_strain_identity.py
"""Name-free identity of a strain: its assembly set plus its sorted canonical edits.

A strain name is a label a paper chose, and two papers choose differently for one
constructed strain (Lian 2019 writes ``bAID``, the in-house Bioscreen dataset writes
``BY4742-iAID6``) or the same for two (a ``BY4741`` with and without an extra marker).
The identity here never reads the name. It reads the construction: the deposited
assembly set the edits are written against, and the edits. Two backgrounds with equal
``StrainIdentity.sha256`` and no unknown are the same strain AS DESCRIBED, whatever
they are called; an alias table is then a map from one hash to the names that carry it.

Canonical form (``STRAIN_IDENTITY_VERSION`` 1)
---------------------------------------------

The hashed object is the JSON ``{"version", "assembly_set", "ploidy", "mating_type",
"edits"}`` under sorted keys and compact separators, UTF-8 encoded, no string
normalization (an allele designation is hashed exactly as the loader stored it).

- ``assembly_set`` is the deposited set id. ``reference_strain`` is not hashed because
  the schema pins it to the set one to one (``REFERENCE_STRAIN_ASSEMBLY_SETS``).
- ``ploidy`` and ``mating_type`` are the two whole-genome facts a
  ``EukaryoticStrainBackground`` states; both are ``None`` for a base
  ``StrainBackground`` and for a bare reference, which state neither.
- ``edits`` is the list of every allele and every integrated cassette, each a dict
  tagged ``kind`` (``allele``, ``integration``, or the two unknown-edit tokens below),
  sorted by its own canonical JSON so input order never reaches the hash.

What counts as an edit is decided in ONE place, the field tuples of the served
projection ``torchcell.datamodels.identity.strain_background_identity``: an allele is its
``BACKGROUND_ALLELE_IDENTITY_FIELDS`` (locus, namespace, designation, edit kind,
function, zygosity, cassette, deleted span) and a cassette is its
``INTEGRATED_CASSETTE_IDENTITY_FIELDS`` (designation, site, ordered elements, marker,
zygosity). This module adds three things to that projection and removes one:

1. **The name is removed.** ``name``, and with it ``parents``, ``construction`` and the
   quotes, never reach the hash.
2. **A typed gap is not a known absence.** A field that is ``None`` under a
   ``ProvenanceGap`` is hashed as ``{"$gap": <field>}``; a field that is ``None``
   with no gap (a zygosity on a single-copy background, which has nothing to state)
   is hashed as ``null``. One field is exempt: ``deleted_span`` is optional, so its
   ``None`` means "coordinates not given" whether or not a loader also declared a gap,
   and it is hashed as ``null`` either way. The gap's ``reason`` is not hashed: it says why the value
   is missing from our records, which changes when a source is mirrored and the
   strain does not.
3. **Edits known only as a string are unknown edits.** ``alleles`` is empty "when the
   source states only a genotype string". Such a background is NOT the bare reference:
   its edit list is one ``untyped_genotype_statement`` token carrying the statement
   with whitespace collapsed. Two loaders that quote the same string agree; a loader
   that typed the alleles does not agree with one that kept the string, which is a
   false non-equivalence and never a false equivalence. When typed alleles are present
   the statement is their verbatim rendering and is dropped, as the served projection
   drops it. A ``genotype_statement`` that is itself gapped, on a background with no
   typed alleles, is an ``unknown_genotype`` token.
4. **Sourcing gaps are not material.** A gap on ``provenance`` says the allele is
   asserted without a mirrored quote. The allele is still stated, so the gap does not
   change the hash; ``n_unsourced`` counts such elements. A gap on a cassette's
   ``placement`` is likewise outside the hash, because the placement is.

What equality guarantees, and what it does not
----------------------------------------------

Equal hashes mean equal AS DESCRIBED: the same assembly set, the same typed edits, and
unknowns in the same places. An edit neither source wrote down is invisible, so two
strains that differ only by an unreported mutation hash equal, and a loader that
states no edit for a derivative strain hashes it as its bare reference.

Equality is an EQUIVALENCE only between fully described identities
(``is_fully_described``: no gap and no untyped statement entered the hash). An unknown
is not equal to another unknown: two backgrounds whose whole genotype is a typed gap
on one assembly set produce one hash and are two different strains (measured on the
loaders, 2026-12-08: NCM3722 and the Hfr Cavalli x Keio conjugant). With ``unknowns``
non-empty, equal hashes mean only "not distinguishable from what was written", so an
alias table admits a hash as an alias group only when it is fully described and lists
the rest as indistinguishable. ``unknowns`` names every gap and untyped statement that
entered the hash. The placement of an integrated cassette (the sha256-pinned construct)
is outside the identity by the served projection's own decision
(``INTEGRATED_CASSETTE_NON_IDENTITY_FIELDS``).

``site_sha256`` is a coarser, diagnostic key: the assembly set plus the sorted
``(namespace, locus, edit kind)`` of each allele and the site of each cassette, with
designations, zygosity, ploidy and mating type left out. Equal ``sha256`` implies equal
``site_sha256``. Two backgrounds with one ``site_sha256`` and two ``sha256`` values
edit the same loci in the same way and differ in a designation, a copy count or a
mating type: candidates for review, never aliases.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import Field

from torchcell.datamodels.identity import (
    BACKGROUND_ALLELE_IDENTITY_FIELDS,
    INTEGRATED_CASSETTE_IDENTITY_FIELDS,
    PROJECTED_BACKGROUND_CLASSES,
)
from torchcell.datamodels.pydant import ModelStrict
from torchcell.datamodels.schema import (
    AssemblySet,
    BackgroundAllele,
    EukaryoticStrainBackground,
    IntegratedCassette,
    StrainBackground,
)

__all__ = [
    "GAP_KEY",
    "MATERIAL_BACKGROUND_GAP_FIELDS",
    "NON_MATERIAL_BACKGROUND_GAP_FIELDS",
    "STRAIN_IDENTITY_VERSION",
    "StrainIdentity",
    "reference_identity",
    "strain_identity",
]

STRAIN_IDENTITY_VERSION = 1
"""Version of the canonical form. Any change to what is hashed increments it, so a
hash is never compared across two definitions."""

GAP_KEY = "$gap"
"""Key of the token that stands for a typed ``ProvenanceGap`` inside the canonical form."""

MATERIAL_BACKGROUND_GAP_FIELDS: frozenset[str] = frozenset(
    {"mating_type", "genotype_statement"}
)
"""Background fields whose gap is an unknown about the genome and enters the hash."""

NON_MATERIAL_BACKGROUND_GAP_FIELDS: frozenset[str] = frozenset(
    {"provenance", "parents", "construction"}
)
"""Background fields whose gap is about sourcing or lineage wording, not the genome."""

_ELEMENT_NON_MATERIAL_GAP_FIELDS: frozenset[str] = frozenset(
    {"provenance", "placement", "deleted_span"}
)
"""Allele and cassette fields whose gap leaves the hash unchanged. ``provenance`` and
``placement`` are sourcing and the construct pointer. ``deleted_span`` is optional in
the schema, so ``None`` means "coordinates not given" with or without a gap beside it,
and the two must not split one allele. A gap on any other identity field of the element
is material and enters the hash."""


class StrainIdentity(ModelStrict):
    """The name-free identity of one strain as described, with its audit trail."""

    sha256: str = Field(
        description="sha256 of 'canonical'; equal means the same strain as described "
        "when 'unknowns' is empty, and only indistinguishable as written otherwise"
    )
    site_sha256: str = Field(
        description="coarser diagnostic key over the edited sites and edit kinds only; "
        "one site hash with several sha256 values is a review candidate, not an alias"
    )
    version: int = Field(description="STRAIN_IDENTITY_VERSION the hash was made under")
    assembly_set: AssemblySet = Field(
        description="the deposited set every edit is written against"
    )
    n_edits: int = Field(description="typed alleles plus integrated cassettes")
    n_unsourced: int = Field(
        description="background, alleles and cassettes asserted under a gap on "
        "'provenance'; does not enter the hash"
    )
    unknowns: list[str] = Field(
        description="every typed gap or untyped statement that entered the hash, as a "
        "path (e.g. 'mating_type', 'alleles[YOR202W].zygosity', 'genotype_statement')"
    )
    canonical: str = Field(description="the exact JSON string that was hashed")

    @property
    def is_fully_described(self) -> bool:
        """True when no gap and no untyped statement entered the hash.

        The condition under which an equal ``sha256`` is an equivalence.
        """
        return not self.unknowns


def _canonical(obj: Any) -> str:
    """Canonical JSON: sorted keys, compact separators, non-ASCII kept as written."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(obj: Any) -> str:
    return hashlib.sha256(_canonical(obj).encode("utf-8")).hexdigest()


def _edit(
    kind: str, element: BackgroundAllele | IntegratedCassette, fields: tuple[str, ...]
) -> tuple[dict[str, Any], list[str]]:
    """One canonical edit and the identity fields of it that are typed gaps.

    The edit is the served identity fields of the element, a gapped one as a gap
    token. A gap on a field that is neither an identity field nor a known
    non-material one raises, so a new gap-able field cannot be dropped in silence.
    """
    gapped = element.gapped_fields()
    unplaced = gapped - set(fields) - _ELEMENT_NON_MATERIAL_GAP_FIELDS
    if unplaced:
        raise ValueError(
            f"{type(element).__name__} carries a gap on {sorted(unplaced)}, which "
            "strain_identity has not placed as material or non-material"
        )
    material = (gapped & set(fields)) - _ELEMENT_NON_MATERIAL_GAP_FIELDS
    dumped = element.model_dump(mode="json", include=set(fields))
    edit = {
        "kind": kind,
        **{
            name: {GAP_KEY: name} if name in material else dumped[name]
            for name in fields
        },
    }
    return edit, sorted(material)


def _site(edit: dict[str, Any]) -> dict[str, Any]:
    """The site-and-kind reading of one canonical edit, for ``site_sha256``."""
    kind = edit["kind"]
    if kind == "allele":
        return {
            "kind": kind,
            "gene_namespace": edit["gene_namespace"],
            "systematic_gene_name": edit["systematic_gene_name"],
            "edit": edit["edit"],
        }
    if kind == "integration":
        return {
            "kind": kind,
            "locus": edit["locus"],
            "locus_systematic_gene_name": edit["locus_systematic_gene_name"],
        }
    return edit


def _identity(
    assembly_set: AssemblySet,
    ploidy: str | None,
    mating_type: Any,
    edits: list[dict[str, Any]],
    unknowns: list[str],
    n_unsourced: int,
) -> StrainIdentity:
    ordered = sorted(edits, key=_canonical)
    body = {
        "version": STRAIN_IDENTITY_VERSION,
        "assembly_set": assembly_set,
        "ploidy": ploidy,
        "mating_type": mating_type,
        "edits": ordered,
    }
    site_body = {
        "version": STRAIN_IDENTITY_VERSION,
        "assembly_set": assembly_set,
        "sites": sorted((_site(e) for e in ordered), key=_canonical),
    }
    return StrainIdentity(
        sha256=_sha256(body),
        site_sha256=_sha256(site_body),
        version=STRAIN_IDENTITY_VERSION,
        assembly_set=assembly_set,
        n_edits=sum(e["kind"] in ("allele", "integration") for e in ordered),
        n_unsourced=n_unsourced,
        unknowns=sorted(unknowns),
        canonical=_canonical(body),
    )


def reference_identity(assembly_set: AssemblySet) -> StrainIdentity:
    """Identity of the bare deposited reference: the assembly set and no edit.

    Equal to the identity of a base ``StrainBackground`` on that set with no allele and
    no genotype statement, which states exactly this. A record whose
    ``ReferenceGenome`` carries no background describes its strain as this.
    """
    return _identity(assembly_set, None, None, [], [], 0)


def strain_identity(background: StrainBackground) -> StrainIdentity:
    """The name-free identity of a strain background. Pure; reads no file.

    Raises ``TypeError`` for a background class the served projection does not know
    (a new subclass may add genome content this form would drop) and ``ValueError`` for
    a gap on a field this module has not placed as material or non-material.
    """
    if type(background) not in PROJECTED_BACKGROUND_CLASSES:
        raise TypeError(
            f"no strain identity for {type(background).__name__}; a strain background "
            "is one of "
            + ", ".join(cls.__name__ for cls in PROJECTED_BACKGROUND_CLASSES)
        )
    gapped = background.gapped_fields()
    unplaced = (
        gapped - MATERIAL_BACKGROUND_GAP_FIELDS - NON_MATERIAL_BACKGROUND_GAP_FIELDS
    )
    if unplaced:
        raise ValueError(
            f"{type(background).__name__} carries a gap on {sorted(unplaced)}, which "
            "strain_identity has not placed as material or non-material"
        )
    unknowns: list[str] = []
    edits: list[dict[str, Any]] = []
    elements: list[BackgroundAllele | IntegratedCassette] = [*background.alleles]

    for allele in background.alleles:
        edit, unknown = _edit("allele", allele, BACKGROUND_ALLELE_IDENTITY_FIELDS)
        edits.append(edit)
        unknowns.extend(
            f"alleles[{allele.systematic_gene_name}].{name}" for name in unknown
        )

    ploidy: str | None = None
    mating_type: Any = None
    if isinstance(background, EukaryoticStrainBackground):
        ploidy = background.ploidy
        if background.mating_type is not None:
            mating_type = background.mating_type.value
        if "mating_type" in gapped:
            mating_type = {GAP_KEY: "mating_type"}
            unknowns.append("mating_type")
        elements.extend(background.integrations)
        for cassette in background.integrations:
            edit, unknown = _edit(
                "integration", cassette, INTEGRATED_CASSETTE_IDENTITY_FIELDS
            )
            edits.append(edit)
            unknowns.extend(
                f"integrations[{cassette.locus}].{name}" for name in unknown
            )

    if not background.alleles:
        if background.genotype_statement is not None:
            statement = " ".join(background.genotype_statement.split())
            edits.append({"kind": "untyped_genotype_statement", "statement": statement})
            unknowns.append("genotype_statement")
        elif "genotype_statement" in gapped:
            edits.append({"kind": "unknown_genotype", GAP_KEY: "genotype_statement"})
            unknowns.append("genotype_statement")

    n_unsourced = sum("provenance" in e.gapped_fields() for e in elements) + (
        "provenance" in gapped
    )
    return _identity(
        background.assembly_set, ploidy, mating_type, edits, unknowns, n_unsourced
    )
