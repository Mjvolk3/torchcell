# torchcell/datamodels/schema
# [[torchcell.datamodels.schema]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datamodels/schema
# Test file: tests/torchcell/datamodels/test_schema.py

"""Pydantic data models for torchcell genotypes, environments, and phenotypes."""

import math
import posixpath
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any, Final, Literal, Self, get_args

from pydantic import BaseModel, Field, field_validator, model_validator
from sortedcontainers import SortedDict

from torchcell.datamodels.calmorph_labels import CALMORPH_LABELS, CALMORPH_STATISTICS

# --- begin ADDITIVE (Puddu 2019 genome architecture): the WGS architecture family ---
from torchcell.datamodels.genome_architecture_features import (
    ArchitectureAssay,
    ArchitectureBasis,
    architecture_assay,
)

# --- end ADDITIVE (Puddu 2019 genome architecture) ---
from torchcell.datamodels.morphology_features import MorphologyAssay, morphology_assay
from torchcell.datamodels.pydant import ModelStrict
from torchcell.verification.sourced import ProvenanceGap, SourcedValue

# causes circular import
# from torchcell.datasets.dataset_registry import dataset_registry


# The artifact tiers an ``ArtifactRef`` can point into (see ``torchcell.artifacts``).
ArtifactTier = Literal["raw", "genomes", "library", "objects"]
ARTIFACT_TIERS: tuple[str, ...] = get_args(ArtifactTier)
ARTIFACT_URI_SCHEME = "tc://"
ARTIFACT_MEMBER_SEPARATOR = "#"
_ARTIFACT_SHA256 = re.compile(r"[0-9a-f]{64}")


class ArtifactRef(ModelStrict):
    """A sha256-pinned pointer to one file (and optionally a member) in an artifact tier.

    The one pointer type from a graph record to bytes kept off the graph. A ref names a
    file in one of the four artifact tiers (``raw``, ``genomes``, ``library``,
    ``objects``) by its key directory and relative path, pins the file's bytes by sha256,
    and optionally names a member inside the file (a tar member, a FASTA record token, an
    h5ad obs name). The member never changes which bytes are pinned: ``sha256`` is always
    the sha256 of the FILE at ``path``.

    String form: ``tc://<tier>/<key>/<path>[#<member>]``. The string carries the location
    only; the sha256 travels beside it (``ArtifactRef.parse(text, sha256=...)``), because a
    location without a hash is not a ref. The member is everything after the FIRST ``#``,
    so a member may itself contain ``#`` (Caudal's ``<gene>.fasta#<token>``) while a path
    may not.

    Defined here, on the schema surface, so its contract is fingerprinted with the record
    classes that carry it; ``torchcell.artifacts.ref`` re-exports it with the resolver.
    """

    tier: ArtifactTier
    key: str
    path: str
    member: str | None = None
    sha256: str
    bytes: int | None = None
    media_type: str | None = None

    @field_validator("sha256")
    @classmethod
    def _sha256_is_lowercase_hex(cls, value: str) -> str:
        if not _ARTIFACT_SHA256.fullmatch(value):
            raise ValueError(
                f"sha256 must be 64 lowercase hex characters, got {value!r}"
            )
        return value

    @field_validator("key")
    @classmethod
    def _key_is_one_directory_name(cls, value: str) -> str:
        if not value or "/" in value or value in (".", ".."):
            raise ValueError(f"key must be one directory name, got {value!r}")
        if value.startswith("_"):
            raise ValueError(
                f"key {value!r} starts with '_', which names a service directory"
            )
        if ARTIFACT_MEMBER_SEPARATOR in value:
            raise ValueError(f"key must not contain '#', got {value!r}")
        return value

    @field_validator("path")
    @classmethod
    def _path_is_normalized_and_relative(cls, value: str) -> str:
        if value in ("", "."):
            raise ValueError(f"path must name a file, got {value!r}")
        if value.startswith("/"):
            raise ValueError(f"path must be relative (no leading slash), got {value!r}")
        if ".." in value.split("/"):
            raise ValueError(f"path must not contain '..', got {value!r}")
        if ARTIFACT_MEMBER_SEPARATOR in value:
            raise ValueError(f"path must not contain '#', got {value!r}")
        if posixpath.normpath(value) != value:
            raise ValueError(
                f"path must be normalized, got {value!r} "
                f"(normalized: {posixpath.normpath(value)!r})"
            )
        return value

    @field_validator("bytes")
    @classmethod
    def _bytes_is_non_negative(cls, value: int | None) -> int | None:
        if value is not None and value < 0:
            raise ValueError(f"bytes must be non-negative, got {value}")
        return value

    @model_validator(mode="after")
    def _member_requires_a_path(self) -> Self:
        if self.member is not None and (not self.member or not self.path):
            raise ValueError("member must be a non-empty name inside the file at path")
        return self

    def __str__(self) -> str:
        """``tc://<tier>/<key>/<path>[#<member>]``."""
        base = f"{ARTIFACT_URI_SCHEME}{self.tier}/{self.key}/{self.path}"
        if self.member is None:
            return base
        return f"{base}{ARTIFACT_MEMBER_SEPARATOR}{self.member}"

    @classmethod
    def parse(
        cls,
        text: str,
        *,
        sha256: str,
        bytes: int | None = None,
        media_type: str | None = None,
    ) -> Self:
        """Build a ref from its string form plus the sha256 the string does not carry.

        Raises ``ValueError`` when ``text`` is not ``tc://<tier>/<key>/<path>[#<member>]``
        with a known tier; the field validators then apply as on direct construction.
        """
        if not text.startswith(ARTIFACT_URI_SCHEME):
            raise ValueError(f"{text!r} does not start with {ARTIFACT_URI_SCHEME!r}")
        location, sep, member = text[len(ARTIFACT_URI_SCHEME) :].partition(
            ARTIFACT_MEMBER_SEPARATOR
        )
        parts = location.split("/", 2)
        if len(parts) != 3:
            raise ValueError(f"{text!r} is not tc://<tier>/<key>/<path>[#<member>]")
        tier, key, path = parts
        if tier not in ARTIFACT_TIERS:
            raise ValueError(
                f"{text!r}: unknown tier {tier!r}; tiers are {ARTIFACT_TIERS}"
            )
        return cls.model_validate(
            {
                "tier": tier,
                "key": key,
                "path": path,
                "member": member if sep else None,
                "sha256": sha256,
                "bytes": bytes,
                "media_type": media_type,
            }
        )


class ProvenanceGapMixin(ModelStrict):
    """Mixin giving a model a ``provenance_gaps`` list of typed field-absences.

    Shared by ``Phenotype``, ``Environment``, and ``Compound`` so a field the source does
    not carry -- a phenotype ``n_samples`` a secondary curation layer dropped, an
    environment ``temperature`` YeastPhenome never recorded, a compound ``inchikey`` no
    resolver could map -- is a documented, typed ABSENCE (with a reason + ``looked_in``)
    rather than a guess or a silent None. Two invariants keep it honest and
    machine-checkable: (1) each ``gap.field`` names a real field on the concrete model
    (checked against ``model_fields``, so inherited fields resolve too); (2) a gapped
    field must be ``None`` -- you cannot both store a value and declare it missing.
    ``provenance_gaps`` itself cannot be gapped.

    #753 adds the PER-KEY form of invariant (2). A dict-valued field that is sourced
    for some keys and unsourced for others (Rapp 2026's ``target_metabolite_ids``:
    1,077 features with a sourced identity, 244 merged isobaric features with 2 to 11
    candidates each and no sourced pick) cannot be ``None``, so the whole-field rule
    refused the gap and the 244 keys had to live outside the record. A gap that names
    ``keys`` is admitted beside a populated mapping, on the strictly stronger
    condition that the mapping does NOT carry any of those keys: storing a value and
    declaring it missing is still refused, now key by key.
    """

    provenance_gaps: list[ProvenanceGap] = Field(
        default_factory=list,
        description="documented, typed ABSENCES of a sourced value for a field on this "
        "model (e.g. a phenotype n_samples, or an environment temperature the curation "
        "layer did not carry). An honest typed gap -- never a guess. The gapped field "
        "must be None (enforced below).",
    )

    @model_validator(mode="after")
    def validate_provenance_gaps(self) -> "ProvenanceGapMixin":
        """Each ProvenanceGap must name a real field on this model, and that field must
        be None (you cannot both store a value and declare it missing).
        """
        model_fields = type(self).model_fields
        for gap in self.provenance_gaps:
            if gap.field not in model_fields:
                raise ValueError(
                    f"provenance_gap field '{gap.field}' is not a field of "
                    f"{type(self).__name__}"
                )
            if gap.field == "provenance_gaps":
                raise ValueError("provenance_gaps cannot itself be gapped")
            value = getattr(self, gap.field)
            # --- begin #753: per-key gaps beside a partially populated map ------- #
            if gap.keys:
                if not isinstance(value, Mapping):
                    raise ValueError(
                        f"field '{gap.field}' has a per-key ProvenanceGap but is "
                        f"{type(value).__name__}, not a mapping (a per-key gap names "
                        "keys of a dict-valued field)"
                    )
                present = sorted(key for key in gap.keys if key in value)
                if present:
                    raise ValueError(
                        f"field '{gap.field}' declares keys {present} missing but "
                        "carries them (cannot both store a value and declare it "
                        "missing)"
                    )
                continue
            # --- end #753 -------------------------------------------------------- #
            if value is not None:
                raise ValueError(
                    f"field '{gap.field}' has a ProvenanceGap but is not None "
                    "(cannot both store a value and declare it missing)"
                )
        return self

    def gapped_fields(self) -> set[str]:
        """Names of the fields this record declares as typed absences."""
        return {gap.field for gap in self.provenance_gaps}


class HashableProvenanceGapMixin(ProvenanceGapMixin):
    """``ProvenanceGapMixin`` for a model that must stay hashable.

    A frozen pydantic model hashes the tuple of its field values, so a ``list`` field
    (``provenance_gaps``) makes it unhashable. ``Genotype.__eq__`` compares
    perturbations as a ``set``, so a gene-perturbation leaf that carries typed gaps
    must hash; it hashes its canonical JSON instead, which agrees with pydantic's
    field-wise ``__eq__`` (equal models dump to equal JSON). List this mixin FIRST in
    a leaf's bases: pydantic keeps the first ``__hash__`` it finds in the bases, and
    a frozen parent leaf carries a generated one.
    """

    def __hash__(self) -> int:
        """Hash the canonical JSON dump (the list fields are not hashable)."""
        return hash(self.model_dump_json())


def _require_value_or_gap(model: ProvenanceGapMixin, fields: tuple[str, ...]) -> None:
    """Raise unless every named field is set or carries a typed ``ProvenanceGap``.

    The strain-background contract (#500, #507): every element is either sourced or
    a declared absence, never a silent ``None``. An empty list counts as unset.
    """
    gapped = model.gapped_fields()
    for name in fields:
        value = getattr(model, name)
        if (value is None or value == []) and name not in gapped:
            raise ValueError(
                f"{type(model).__name__}.{name} is unset and carries no ProvenanceGap "
                "(an unsourced element must be a typed gap, never a silent None)"
            )
        if value == []:
            raise ValueError(
                f"{type(model).__name__}.{name} is an empty list; use None with a "
                "ProvenanceGap for an absent source"
            )


# Genotype
# --------------------------------------------------------------------------- #
# Strain background (issue #507, decided once for #500 #504 #505 #506).
#
# Every allele here is an edit against the S288C R64 reference assembly: the
# sequence torchcell's genome reads is S288C, so a BY4741 record differs from it at
# MAT (R64 is MATalpha), at four auxotrophic loci, and at the screened locus. The
# background is everything the strain carries that is CONSTANT across the
# collection and shared with the record's reference strain; the experiment's
# ``Genotype`` keeps only what the screen varies. It hangs off the reference genome
# (``StrainReferenceGenome``, not ``Genotype``) so pooled one-perturbation semantics,
# perturbation counts and every gene-keyed consumer are untouched, and so it is
# stored once per reference (the LMDB interns the whole reference; the graph writes
# it on the ``genome`` and ``experiment reference`` nodes), never once per record.
# Only the new classes below carry it, so no served dataset's closure moves until
# its loader opts in (``StrainEnvironmentResponseExperiment``).
# Design + worked examples: ``[[torchcell.datamodels.strain-background]]``.
# --------------------------------------------------------------------------- #
SGD_SYSTEMATIC_GENE_PATTERN = (
    r"^(Y[A-P][LR]\d{3}[WC](-[A-Z])?|Q\d{4}|YNC[A-Q]\d{4}[WC])$"
)
"""An SGD (S. cerevisiae) nuclear ORF / ncRNA / mitochondrial systematic name (the
``GenePerturbation`` pattern, restated so the background classes do not reach into that
validator)."""


# --------------------------------------------------------------------------- #
# Bacterial gene identity (plan D1, [[plan.bacteria-ontology-genome]]).
#
# A bacterial gene is identified by its GenBank locus tag, and the NAMESPACE that
# tag belongs to is carried in its own field. ``Genotype`` derives its content
# identity from the sorted systematic names of its perturbations, so without the
# namespace a b-number and a ``PP_`` tag would be two anonymous strings in one id
# space; with it, a future host whose tags DO collide with an existing one stays
# distinguishable and no rename is needed.
#
# The tag forms below were MEASURED from the deposited GenBank flat file of each
# assembly set (``torchcell.sequence.genome.registry``), not recalled: every one of
# MG1655's 4,651, BW25113's 4,490 and KT2440's 5,786 gene features matches its
# host's pattern, the three patterns are pairwise disjoint, and none of them matches
# a yeast systematic name. ``tests/torchcell/datamodels/test_schema.py`` re-pins
# those counts and the disjointness.
# --------------------------------------------------------------------------- #
BacterialGeneNamespace = Literal[
    "ecoli_k12_mg1655_bnumber",
    "ecoli_k12_bw25113_locus_tag",
    "pputida_kt2440_locus_tag",
    "ecoli_b_rel606_locus_tag",
    # --- begin #910: E. coli K-12 W3110, read RefSeq-primary --------------------- #
    "ecoli_k12_w3110_refseq_locus_tag",
    # --- end #910 ---------------------------------------------------------------- #
    # --- begin #1621: E. coli K-12 DH10B, the Jervis 2019 host ------------------- #
    "ecoli_k12_dh10b_locus_tag",
    # --- end #1621 --------------------------------------------------------------- #
]
"""The bacterial members of :data:`GeneIdNamespace`: the locus-tag space of one
deposited bacterial assembly set.

One member per deposited strain assembly set, because a ``BW25113_`` number is NOT an
MG1655 b-number (measured: joining the two by gene name leaves 45 disagreements and 230
BW25113 genes absent from MG1655, so no string surgery relates them). Since the P1
unification (ontology-unify, 2026-10-15) every gene perturbation carries
``gene_namespace: GeneIdNamespace``, and since the P5 unification so does every
``BackgroundAllele``; this sub-vocabulary remains as the bacterial rows of that
vocabulary and as the type of the loaders' strain-to-namespace tables
(``torchcell.datasets.bacteria_common.STRAIN_GENE_NAMESPACES``).
"""

GeneIdNamespace = Literal[
    "scerevisiae_s288c_sgd_systematic",
    "scerevisiae_cenpk113_7d_locus_tag",
    "scerevisiae_peter2018_pangenome_orf",
    "ecoli_k12_mg1655_bnumber",
    "ecoli_k12_bw25113_locus_tag",
    "pputida_kt2440_locus_tag",
    "ecoli_b_rel606_locus_tag",
    "ecoli_k12_w3110_refseq_locus_tag",
    "ecoli_k12_dh10b_locus_tag",
]
"""The HOST genome a gene perturbation's identifiers are written against (P1).

One member per identifier space a served record carries or the genomes tier deposits,
measured rather than assumed (``experiments/database/scripts/measure_gene_id_namespaces.py``
over the 51 served stores of release ``2026.10.06-4b293d34`` and the deposited yeast
sets): the five bacterial locus-tag spaces above, the SGD S288C R64 systematic names every
yeast leaf stores (``YAL001C``, ``Q0010``, ``YNCA0001W``), the ``SCEN_`` locus tags of
the deposited CEN.PK113-7D assembly (``scerevisiae_CENPK113-7D_ASM257140v2``, #990), and
the Peter 2018 pangenome ORF ids Caudal 2024 stores on its accessory-presence leaf
(``13-EC1118_1N26_0012g``, 79,016 identifiers of the served store).

The field means the host, never "which pattern the string matches": a heterologous gene
symbol on an addition leaf, a released ECK accession, a CURIE and a variant site id match
no member's pattern, and the namespace still names the host the construct was built in
or the study wrote its strains against. There is deliberately no ``released``, ``other``
or ``mixed`` member: "resolved or released" is a property of the identifier and is
stated by the leaf class, and a member that skipped the pattern check would erase the
host in the same value (constitution, principle 5).
"""

GENE_ID_NAMESPACE_PATTERNS: dict[str, str] = {
    "ecoli_k12_mg1655_bnumber": r"^b\d{4}$",
    "ecoli_k12_bw25113_locus_tag": r"^BW25113_\d{4}$",
    "pputida_kt2440_locus_tag": (
        r"^PP_(?:\d{4}|(?:5|16|23)S[A-G]|t\d{2}|tm\d{2}|mr\d{2}|r\d{2})$"
    ),
    "ecoli_b_rel606_locus_tag": r"^ECB_[rt]?\d{5}$",
    "ecoli_k12_w3110_refseq_locus_tag": r"^Y75_RS\d{5}$",
    "ecoli_k12_dh10b_locus_tag": r"^ECDH10B_\d{4}$",
    "scerevisiae_s288c_sgd_systematic": (
        r"^(Y[A-P][LR]\d{3}[WC](-[A-Z])?|Q\d{4}|YNC[A-Q]\d{4}[WC])$"
    ),
    "scerevisiae_cenpk113_7d_locus_tag": (
        r"^SCEN_(?:[A-P]\d{5}|[QR]\d+|[A-R]trna\d{1,2}[A-Z]?)$"
    ),
    "scerevisiae_peter2018_pangenome_orf": r"^\d+-\S+$",
}
"""Identifier pattern of each :data:`GeneIdNamespace` member, measured from the
deposited files of each assembly set, pairwise disjoint (pinned by
``tests/torchcell/datamodels/test_schema.py``).

MG1655 and BW25113 are uniform four-digit tags. KT2440 is four-digit for its 5,621
protein-coding genes plus the named structural-RNA tags its annotation uses: the
rRNA operons (``PP_16SA``-``PP_16SG``, ``PP_23SA``-``PP_23SG``, ``PP_5SA``-``PP_5SG``),
75 tRNA tags (``PP_t01``-``PP_t75``), 67 ``PP_mr`` tags, ``PP_tm01`` and ``PP_r01``.
Admitting only four-digit tags would silently reject 165 real KT2440 genes. E. coli B
REL606 (GCA_000017985.1) is five-digit: 4,276 ``ECB_NNNNN``, 85 tRNA ``ECB_tNNNNN`` and
22 rRNA ``ECB_rNNNNN`` of its 4,383 gene features. E. coli K-12 W3110 (GCF_000010245.2) is
the one namespace read off a RefSeq file, because its GenBank annotation
(GCA_000010245.1, the 2006 DDBJ/NIG submission) carries 4,444 gene features and not one
``locus_tag``: all 4,531 gene and pseudogene features of the RefSeq flat file are
``Y75_RSNNNNN`` (owner route #910, 2026-10-12; measured in ``teteneva2024``).

S288C is the SGD systematic feature name: protein-coding genes, pseudogenes and
transposable-element genes (``YAL001C``, ``YAL001C-A``), mitochondrial genes
(``Q0010``) and the non-coding ``YNC`` names; 7,147 of the 7,148 gene-class features of
the R64-4-1 GFF match it (the one exception, ``YNCI0012``, carries no strand letter and
was never stored). CEN.PK113-7D (GCA_002571405.2): 5,865 ``SCEN_<chromosome><5
digits>`` tags, 21 mitochondrial ``SCEN_Q``/``SCEN_R`` tags and 285 tRNA tags of the form
``SCEN_<chromosome>trna<n><amino acid>``; all 6,171 locus tags of the deposited GenBank
match. The Peter 2018 pangenome id is ``<column number>-<ORF name>`` as the presence
matrix heads its columns, the leading ``X`` stripped by ``torchcell.sequence.natural_isolate``.
"""

BACTERIAL_LOCUS_TAG_PATTERNS: dict[str, str] = {
    namespace: GENE_ID_NAMESPACE_PATTERNS[namespace]
    for namespace in get_args(BacterialGeneNamespace)
}
"""The bacterial rows of :data:`GENE_ID_NAMESPACE_PATTERNS`, keyed as
:data:`BacterialGeneNamespace` lists them; what ``BACTERIAL_LOCUS_TAG_PATTERN`` and the
loaders' ``LOCUS_TAG_PATTERNS`` read."""

BACTERIAL_LOCUS_TAG_PATTERN = (
    "^(?:"
    + "|".join(pattern[1:-1] for pattern in BACTERIAL_LOCUS_TAG_PATTERNS.values())
    + ")$"
)
"""Any bacterial namespace's tag, as one pattern.

Before P1 every bacterial perturbation leaf overrode the name validator with this
union; the leaves now share ``GenePerturbation``'s validator over every
:data:`GeneIdNamespace` member, and since P5 so does ``BackgroundAllele``. What reads it
is the loaders' own tag check (``torchcell.datasets.bacteria_common``), where a release's
identifiers are tested against the bacterial spaces alone.
"""


def _namespace_of_locus_tag(value: str) -> str | None:
    """The BACTERIAL namespace whose pattern ``value`` matches, or ``None``.

    What ``DerivedIdentifierMapping`` reads; ``None`` is not a failure. The released leaf no longer refuses a locus tag (P3: a released
    record's name is whatever the source wrote, and the base namespace check keeps a
    host-form identifier on the declared host).
    """
    for namespace, pattern in BACTERIAL_LOCUS_TAG_PATTERNS.items():
        if re.match(pattern, value):
            return namespace
    return None


def _namespace_of_identifier(value: str) -> str | None:
    """The :data:`GeneIdNamespace` member whose pattern ``value`` matches, or ``None``.

    ``None`` is not a failure: a heterologous gene symbol on an addition leaf, a released
    ECK accession, a CURIE and a variant site id match no host's pattern, and the leaf
    class decides whether such an identifier is admissible.
    """
    for namespace, pattern in GENE_ID_NAMESPACE_PATTERNS.items():
        if re.match(pattern, value):
            return namespace
    return None


def _validate_host_identifier(value: str) -> str:
    """Return ``value`` if it has the form of some :data:`GeneIdNamespace` member.

    ``GenePerturbation.validate_sys_gene_name``: the identifier of a placed leaf is a
    host identifier of SOME deposited namespace; ``_check_gene_namespace`` then requires
    it to be the declared host's. A leaf whose identifiers are legitimately not host
    identifiers (an addition, a natural pangenome ORF, a released name, a variant site)
    overrides this with its own rule.
    """
    if _namespace_of_identifier(value) is None:
        raise ValueError(
            f"Invalid systematic gene name format: {value!r} matches no gene identifier "
            "namespace pattern (expected one of "
            + ", ".join(
                f"{namespace} ({pattern})"
                for namespace, pattern in GENE_ID_NAMESPACE_PATTERNS.items()
            )
            + ")"
        )
    return value


def _check_gene_namespace(model: "GenePerturbation") -> None:
    """Raise when a record's identifier belongs to a namespace other than its own.

    ``gene_namespace`` names the HOST genome the record is written against. When the
    identifier IS a host identifier (a locus tag, an SGD systematic name, a pangenome
    ORF id) the two must agree, so a KT2440 tag cannot be filed under the MG1655
    namespace and a b-number cannot be filed under S288C. When the identifier is foreign
    to every namespace (a heterologous gene symbol on an addition leaf, a released ECK
    accession) the namespace still names the host the construct was built in, and there
    is nothing to cross-check. The ``identifier_mapping`` routes are checked against the
    same namespaces.
    """
    namespace = model.gene_namespace
    tag_namespace = _namespace_of_identifier(model.systematic_gene_name)
    if tag_namespace is not None and tag_namespace != namespace:
        raise ValueError(
            f"{model.systematic_gene_name!r} is a {tag_namespace} tag but "
            f"gene_namespace is {namespace!r}"
        )
    mapping = model.identifier_mapping
    if mapping is None:
        return
    if mapping.source_identifier == model.systematic_gene_name:
        raise ValueError(
            f"identifier_mapping says {model.systematic_gene_name!r} was derived from "
            "itself; a tag the source released verbatim carries no mapping"
        )
    if mapping.route == "eck_crosswalk":
        source_namespace = _namespace_of_identifier(mapping.source_identifier)
        if source_namespace == namespace:
            raise ValueError(
                f"an eck_crosswalk crosses namespaces, but {mapping.source_identifier!r} "
                f"is already a {namespace} tag"
            )
    # --- begin #753: two routes two landed loaders could not name --------------- #
    if mapping.route == "locus_tag_synonym":
        source_namespace = _namespace_of_identifier(mapping.source_identifier)
        if source_namespace != namespace:
            raise ValueError(
                f"a locus_tag_synonym stays inside one namespace, but "
                f"{mapping.source_identifier!r} is a {source_namespace} tag while "
                f"gene_namespace is {namespace!r} (a tag of another strain is an "
                "eck_crosswalk)"
            )
    # --- end #753 ---------------------------------------------------------------- #


UNIPROT_ACCESSION_PATTERN = (
    r"^[OPQ][0-9][A-Z0-9]{3}[0-9](-\d+)?$|^[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2}"
    r"(-\d+)?$"
)
"""A UniProtKB accession as the knowledgebase writes one, with an optional isoform
suffix. UniProt's own published regular expression, which is what the pinned GenBank
assemblies' ``/db_xref="UniProtKB/Swiss-Prot:<acc>"`` values are drawn from (Gupta 2024
reads 4,275 of them off ``ecoli_K12_MG1655_ASM584v2``)."""

# --- begin #753: two routes two landed loaders could not name ------------------- #
DerivedIdentifierRoute = Literal[
    "eck_crosswalk", "jw_synonym", "gene_symbol", "uniprot_db_xref", "locus_tag_synonym"
]
# --- end #753 ------------------------------------------------------------------- #
"""How a bacterial record's stored locus tag was reached from the identifier its source
released, when the two differ.

- ``eck_crosswalk``: the source released a locus tag of ANOTHER strain's namespace (an
  MG1655 b-number labeling a BW25113 strain), and the stored tag is the one locus of the
  pinned strain carrying the same ``ECK`` accession as a ``/gene_synonym``
  (``bacteria_common.eck_crosswalk``, the one-to-one ECK join; 4,423 pairs on the
  deposited sets, 11 of them with disagreeing numbers, which is why no string surgery
  relates the namespaces).
- ``jw_synonym``: the source released a Keio ``JW`` id, which the pinned BW25113
  annotation carries as a ``/gene_synonym`` of exactly one locus.
- ``gene_symbol``: the source released a gene name (a current symbol or a symbol the
  annotation lists as a synonym), resolved to exactly one locus by the genome's name
  layers.
- ``uniprot_db_xref``: the source keyed on a UniProtKB accession (a proteomics release
  does this as a matter of course: ``sp|A5A614|YCIZ_ECOLI``), and the stored tag is the
  one locus whose CDS feature carries that accession as a
  ``/db_xref="UniProtKB/Swiss-Prot:<acc>"``. This is the PRIMARY route for a proteomics
  dataset and it outranks the symbol layer, which Gupta 2024 measured: 3,225 of 3,262
  accessions resolve through the cross-reference, and the one row where the two layers
  disagree shows the symbol column is the imprecise one
  (``sp|P0A6E9|BIOD2_ECOLI`` carries gene name ``bioD``, whose symbol resolves to
  ``b0778`` (bioD1) while its accession resolves to ``b1593`` (bioD2)).
- ``locus_tag_synonym``: the source released a RETIRED locus tag of the pinned strain's
  OWN namespace, which the annotation carries as a ``/gene_synonym`` of exactly one
  current locus. Not an ``eck_crosswalk`` (nothing crosses strains), not a
  ``jw_synonym`` (no ``JW`` id) and not a ``gene_symbol`` (it is a tag). Rapp 2026's
  ``phnE`` is released as ``b4104``, a ``/gene_synonym`` of the pseudogene ``b4583``
  (``phnE1``) on the pinned MG1655 annotation; with no member to name that route the
  loader dropped the record, which is the one record this member recovers. Four more
  landed loaders (``babu2014``, ``butland2008``, ``girgis2009``,
  ``rapp2026_platforms``) record the same unnameable route in their drop ledgers.
"""

JW_IDENTIFIER_PATTERN = r"^JW[RS]?\d{4}$"
"""A Keio ``JW`` id as BW25113's GenBank annotation writes it, measured on
``GCA_000750555.1_ASM75055v1_genomic.gbff.gz``: 4,181 ``JW`` plus four digits, 153
``JWR`` (RNA genes) and one ``JWS``; nothing else."""


class DerivedIdentifierMapping(ModelStrict):
    """A record's locus tag was DERIVED from the identifier its source released.

    Plan section 4 ([[plan.bacteria-ontology-genome]]): a use of a crosswalk is "recorded
    on the record as a derived mapping, never silently". ``source_identifier`` is what
    the source released, verbatim; ``route`` names how the stored ``systematic_gene_name``
    was reached from it. A record whose tag the source released as stored carries no
    mapping (``None`` on the leaf), so every record built before this field existed
    reads exactly as before.
    """

    source_identifier: str = Field(
        description="the identifier the source released, verbatim (e.g. the MG1655 "
        "b-number behind a BW25113 tag, a Keio JW id, a gene symbol)"
    )
    route: DerivedIdentifierRoute = Field(
        description="how systematic_gene_name was reached from source_identifier"
    )

    @model_validator(mode="after")
    def _check_route(self) -> "DerivedIdentifierMapping":
        """The released identifier has the form its route reads."""
        identifier = self.source_identifier
        if not identifier or identifier != identifier.strip():
            raise ValueError(
                f"source_identifier must be a non-empty verbatim id, got {identifier!r}"
            )
        if self.route == "jw_synonym" and not re.match(
            JW_IDENTIFIER_PATTERN, identifier
        ):
            raise ValueError(
                f"a jw_synonym route starts from a Keio JW id ({JW_IDENTIFIER_PATTERN}), "
                f"got {identifier!r}"
            )
        is_tag = _namespace_of_locus_tag(identifier) is not None
        if self.route == "eck_crosswalk" and not is_tag:
            raise ValueError(
                "an eck_crosswalk route starts from another strain's locus tag, got "
                f"{identifier!r}"
            )
        if self.route == "gene_symbol" and is_tag:
            raise ValueError(
                f"{identifier!r} is a locus tag, not a gene symbol; a tag of another "
                "strain is an eck_crosswalk"
            )
        # --- begin #753: two routes two landed loaders could not name ----------- #
        if self.route == "uniprot_db_xref" and not re.match(
            UNIPROT_ACCESSION_PATTERN, self.uniprot_accession()
        ):
            raise ValueError(
                "a uniprot_db_xref route starts from a UniProtKB accession, bare or "
                f"in a db|ACC|ENTRY header, got {identifier!r}"
            )
        if self.route == "locus_tag_synonym" and not is_tag:
            raise ValueError(
                "a locus_tag_synonym route starts from a retired locus tag of the "
                f"pinned strain's own namespace, got {identifier!r}"
            )
        # --- end #753 ------------------------------------------------------------ #
        return self

    # --- begin #753: two routes two landed loaders could not name --------------- #
    def uniprot_accession(self) -> str:
        """The accession inside ``source_identifier``, for a ``uniprot_db_xref`` route.

        A proteomics release keys either on the bare accession (``A5A614``) or on the
        FASTA header UniProt itself writes (``sp|A5A614|YCIZ_ECOLI``). Both are stored
        verbatim, and this is the one place that reads the accession out of either, so
        a consumer joining on the annotation's ``/db_xref`` never parses the string
        itself.
        """
        parts = self.source_identifier.split("|")
        return parts[1] if len(parts) == 3 else self.source_identifier

    # --- end #753 ---------------------------------------------------------------- #


class MatingType(StrEnum):
    """Mating-type locus state. The R64 reference (S288C) is MATalpha, so a MATa
    strain differs from the reference IN SEQUENCE at MAT (chrIII), not only in label.
    """

    a = "a"
    alpha = "alpha"
    a_alpha = "a/alpha"


REFERENCE_MATING_TYPE: MatingType = MatingType.alpha
"""S288C R64 carries MATALPHA1 (YCR040W) and MATALPHA2 (YCR039C) at MAT."""


class Zygosity(StrEnum):
    """How many of a background's chromosome copies carry an allele.

    - ``haploid``: the only copy of a haploid genome.
    - ``homozygous``: both copies of a diploid.
    - ``heterozygous``: one copy of a diploid; the other copy is the R64 allele.
    """

    haploid = "haploid"
    homozygous = "homozygous"
    heterozygous = "heterozygous"


class AlleleEdit(StrEnum):
    """How a background allele's sequence differs from the R64 locus.

    - ``full_deletion``: the ORF removed with no marker left (the BY ``delta0``
      designer deletions: leu2-delta0, ura3-delta0, met15-delta0, lys2-delta0).
    - ``partial_deletion``: an internal deletion that leaves ORF flanks
      (his3-delta1).
    - ``cassette_replacement``: the ORF replaced by a cassette named in ``cassette``
      (can1-delta::STE2pr-Sp_his5, pdr1-delta::natMX).
    - ``sequence_variant``: an in-place change (a point or nonsense mutation).
    """

    full_deletion = "full_deletion"
    partial_deletion = "partial_deletion"
    cassette_replacement = "cassette_replacement"
    sequence_variant = "sequence_variant"


ALLELE_EDIT_SO: dict[AlleleEdit, tuple[str, str]] = {
    AlleleEdit.full_deletion: ("SO:0000159", "deletion"),
    AlleleEdit.partial_deletion: ("SO:0000159", "deletion"),
    AlleleEdit.cassette_replacement: ("SO:0000159", "deletion"),
    AlleleEdit.sequence_variant: ("SO:0001060", "sequence_variant"),
}
"""Sequence Ontology mechanism of each edit kind (the same pinned pairs the
gene-perturbation leaves use)."""


# --------------------------------------------------------------------------- #
# The assembly vocabulary: the deposited sets a record can pin (ontology-unify, P2).
#
# ``AssemblySet`` is the closed vocabulary of the genomes tier's deposited ASSEMBLY sets,
# restated here rather than imported from ``torchcell.sequence.genome.registry`` because
# ``schema.py`` sits UNDER the sequence package in the import graph
# (``torchcell.sequence`` imports ``torchcell.datamodels``), so importing the registry
# here is a cycle. Equality with the registry's own constants is pinned by
# ``test_schema.py``, which is what keeps the two from drifting. It sits above
# ``GenomicSpan`` and ``ReferenceGenome`` because both are typed by it.
# --------------------------------------------------------------------------- #
BacterialReferenceStrain = Literal[
    "MG1655",
    "BW25113",
    "KT2440",
    "REL606",
    # --- begin #910: E. coli K-12 W3110, read RefSeq-primary --------------------- #
    "W3110",
    # --- end #910 ---------------------------------------------------------------- #
    # --- begin #1621: E. coli K-12 DH10B, the Jervis 2019 host ------------------- #
    "DH10B",
    # --- end #1621 --------------------------------------------------------------- #
]
"""The sequenced strain a bacterial background's alleles are edits against.

One member per deposited assembly set, for the same reason ``BacterialGeneNamespace``
has one: the two *E. coli* K-12 strains are not interchangeable, and a record that said
only "K-12" would not say which genome its genotype is written against.
"""

#: Assembly-set id of each bacterial reference strain. Stated here rather than imported
#: from ``torchcell.sequence.genome.registry`` because ``schema.py`` sits UNDER the
#: sequence package in the import graph (``torchcell.sequence`` imports
#: ``torchcell.datamodels``), so importing the registry here is a cycle. Equality with
#: the registry's own constants is pinned by ``test_schema.py`` instead, which is what
#: keeps the two from drifting.
BACTERIAL_ASSEMBLY_SETS: dict[str, str] = {
    "MG1655": "ecoli_K12_MG1655_ASM584v2",
    "BW25113": "ecoli_K12_BW25113_ASM75055v1",
    "KT2440": "pputida_KT2440_ASM756v2",
    "REL606": "ecoli_B_REL606_ASM1798v1",
    # --- begin #910: E. coli K-12 W3110, read RefSeq-primary --------------------- #
    "W3110": "ecoli_K12_W3110_ASM1024v1",
    # --- end #910 ---------------------------------------------------------------- #
    # --- begin #1621: E. coli K-12 DH10B, the Jervis 2019 host ------------------- #
    "DH10B": "ecoli_K12_DH10B_ASM1942v1",
    # --- end #1621 --------------------------------------------------------------- #
}

BacterialAssemblySet = Literal[
    "ecoli_K12_MG1655_ASM584v2",
    "ecoli_K12_BW25113_ASM75055v1",
    "pputida_KT2440_ASM756v2",
    "ecoli_B_REL606_ASM1798v1",
    # --- begin #910: E. coli K-12 W3110, read RefSeq-primary --------------------- #
    "ecoli_K12_W3110_ASM1024v1",
    # --- end #910 ---------------------------------------------------------------- #
    # --- begin #1621: E. coli K-12 DH10B, the Jervis 2019 host ------------------- #
    "ecoli_K12_DH10B_ASM1942v1",
    # --- end #1621 --------------------------------------------------------------- #
]
"""A deposited bacterial assembly set id: the bacterial rows of :data:`AssemblySet`, one
per ``BacterialReferenceStrain`` (``BACTERIAL_ASSEMBLY_SETS``), which the loaders'
assembly helpers are typed by.
"""

YeastAssemblySet = Literal[
    "sgd_S288C_R64-4-1_20230830", "scerevisiae_CENPK113-7D_ASM257140v2"
]
"""A deposited S. cerevisiae assembly set id: the SGD S288C R64-4-1 release and the
CEN.PK113-7D GenBank assembly (ASM257140v2), each a FASTA plus GFF set in the tier."""

AssemblySet = Literal[
    "ecoli_K12_MG1655_ASM584v2",
    "ecoli_K12_BW25113_ASM75055v1",
    "pputida_KT2440_ASM756v2",
    "ecoli_B_REL606_ASM1798v1",
    "ecoli_K12_W3110_ASM1024v1",
    "ecoli_K12_DH10B_ASM1942v1",
    "sgd_S288C_R64-4-1_20230830",
    "scerevisiae_CENPK113-7D_ASM257140v2",
]
"""A deposited assembly set id, as a closed vocabulary: the union of ``BacterialAssemblySet``
and ``YeastAssemblySet``, which ``test_schema.py`` pins.

An id outside this set is rejected at construction, which is the "validated against the
registry's known ids" requirement in declarative form: a loader cannot invent a set id,
and ``resolve(assembly_set, member)`` is then guaranteed to name a set the tier knows.
The vocabulary names ASSEMBLIES only; the registry's other sets are excluded by name in
``NON_ASSEMBLY_REGISTRY_SETS``, with the reason each is not a reference a record can
be written against.
"""

#: The S288C set id, typed as the vocabulary member it is so a loader that pins it
#: type-checks against the closed set; loaders import the registry's own
#: ``SGD_S288C_R64`` constant, which ``test_schema.py`` pins equal to this.
SGD_S288C_ASSEMBLY_SET: Final[AssemblySet] = "sgd_S288C_R64-4-1_20230830"

#: Registry sets that are NOT an assembly a record pins, each with its reason. The
#: vocabulary test proves ``AssemblySet`` plus these keys is exactly the registry's ids,
#: so a newly deposited set must be placed on one side or the other, in writing.
NON_ASSEMBLY_REGISTRY_SETS: dict[str, str] = {
    "peter2018_1011_assemblies": "a panel of 1,011 isolate assemblies and the pangenome "
    "matrices, not one reference a record's identifiers are written against; a Peter "
    "2018 record pins the S288C release its systematic names and loss-of-function "
    "coordinates are read on",
    "hale2024_322134S_variants": "a variant table of the 3S parent against S288C, not an "
    "assembly; a Hale 2024 record pins the S288C release the variants are called on",
    "go_release_2026-08-05": "an ontology release, not a genome",
    "go_release_2024-01-17": "an ontology release, not a genome; the go.obo the S288C "
    "genome class reads",
}

#: The NCBI accessions of each assembly set: the GenBank / RefSeq pair read from the
#: ``_assembly_report.txt`` member deposited in that set ("# GenBank assembly accession"
#: and "# RefSeq assembly accession"), or the one accession a set has. A record names
#: one of its own set's accessions, so a (set, accession) pair cannot disagree.
ASSEMBLY_SET_ACCESSIONS: dict[str, tuple[str, ...]] = {
    "ecoli_K12_MG1655_ASM584v2": ("GCA_000005845.2", "GCF_000005845.2"),
    "ecoli_K12_BW25113_ASM75055v1": ("GCA_000750555.1", "GCF_000750555.1"),
    "pputida_KT2440_ASM756v2": ("GCA_000007565.2", "GCF_000007565.2"),
    "ecoli_B_REL606_ASM1798v1": ("GCA_000017985.1", "GCF_000017985.1"),
    # --- begin #910: E. coli K-12 W3110, read RefSeq-primary --------------------- #
    # Read off the GCF report: the GCA report of this set still names the 2006 RefSeq
    # release GCF_000010245.1 (AC_000091.1), whose files are not in the set.
    "ecoli_K12_W3110_ASM1024v1": ("GCA_000010245.1", "GCF_000010245.2"),
    # --- end #910 ---------------------------------------------------------------- #
    # --- begin #1621: E. coli K-12 DH10B, the Jervis 2019 host ------------------- #
    # Read off the deposited GenBank report (GCA_000019425.1_ASM1942v1_assembly_report
    # .txt): GenBank-primary, so the ``ECDH10B_`` locus tags and the accession pair the
    # loaders pin are the GCA annotation's.
    "ecoli_K12_DH10B_ASM1942v1": ("GCA_000019425.1", "GCF_000019425.1"),
    # --- end #1621 --------------------------------------------------------------- #
    # The SGD release ships no assembly report. Its sequence is NCBI assembly "R64",
    # GCA_000146045.2 (SGD, 2011-04-18; RefSeq pair GCF_000146045.2), MEASURED on
    # 2026-10-15: all 16 nuclear chromosomes of the deposited
    # S288C_reference_sequence_R64-4-1_20230830.fsa are byte-identical to the 16
    # sequences of GCA_000146045.2_R64_genomic.fna.gz; R64-2-1 through R64-4-1 revised
    # the annotation, not the sequence (registry.SGD_S288C_R64_GENBANK_ACCESSION).
    "sgd_S288C_R64-4-1_20230830": ("GCA_000146045.2", "GCF_000146045.2"),
    # Read off the deposited GCA report, which names no RefSeq accession; NCBI lists no
    # paired RefSeq assembly for it (dataset report, 2026-10-15).
    "scerevisiae_CENPK113-7D_ASM257140v2": ("GCA_002571405.2",),
}

ASSEMBLY_ACCESSION_PATTERN = r"^GC[AF]_\d{9}\.\d+$"

ReferenceStrain = Literal[
    "S288C", "CENPK113-7D", "MG1655", "BW25113", "KT2440", "REL606", "W3110", "DH10B"
]
"""The sequenced strain a ``StrainBackground``'s alleles are edits against (P5).

One member per deposited assembly set, which is what makes the vocabulary closed and
total: ``REFERENCE_STRAIN_ASSEMBLY_SETS`` maps every member to its set, so a background
that can name its reference strain can always name the bytes that strain means. The
five bacterial members are :data:`BacterialReferenceStrain`; the two yeast members are
the SGD S288C R64 release and the deposited CEN.PK113-7D assembly. There is no member
for a strain whose reference is not deposited: an edit list of such a background against
a reference it is not written for would be thousands of variants, which this object is
not for.
"""

#: Assembly set of each :data:`ReferenceStrain`, the bacterial half being
#: :data:`BACTERIAL_ASSEMBLY_SETS`. Total over the vocabulary by construction, which is
#: why ``StrainBackground.assembly_set`` is required outright rather than value-or-gap:
#: ``ReferenceGenome.strain`` is a free string and may name a strain the tier has not
#: deposited, so that field needs a typed gap, while a background that states its
#: reference strain has already stated a deposited set. Every value is an
#: :data:`AssemblySet` member; the converse does not hold, because a deposited set need
#: not be some strain's own reference (the Peter 2018 panel is not one at all). Pinned
#: by ``test_strain_background.py``.
REFERENCE_STRAIN_ASSEMBLY_SETS: dict[str, str] = {
    "S288C": "sgd_S288C_R64-4-1_20230830",
    "CENPK113-7D": "scerevisiae_CENPK113-7D_ASM257140v2",
    **BACTERIAL_ASSEMBLY_SETS,
}


class GenomicSpan(ModelStrict):
    """A 1-based, end-inclusive interval on one replicon of a deposited assembly set.

    ``assembly`` is the deposited set the coordinates are on (an ``AssemblySet`` id,
    never a release name): coordinates shift between assemblies, and the set is what
    ``torchcell.sequence.genome.registry.resolve`` dereferences. A span a release read
    on SGD R64-1-1 is on ``sgd_S288C_R64-4-1_20230830``, whose 16 nuclear chromosomes
    are measured sequence-identical to GCA_000146045.2.
    """

    chromosome: str
    start: int
    end: int
    assembly: AssemblySet

    @model_validator(mode="after")
    def _check_span(self) -> "GenomicSpan":
        """Positions are 1-based and ordered; the chromosome is named."""
        if self.start < 1 or self.end < self.start:
            raise ValueError(
                f"GenomicSpan needs 1 <= start <= end, got {self.start}..{self.end}"
            )
        if not self.chromosome.strip():
            raise ValueError("GenomicSpan needs a chromosome name")
        return self


class BackgroundAllele(ProvenanceGapMixin):
    """One allele a strain background carries, as an edit against its reference genome.

    ONE class for every host (P5, ontology-unify 2026-10-15). ``gene_namespace`` names
    the identifier space ``systematic_gene_name`` is written in, exactly as it does on
    every ``GenePerturbation`` since P1: before this field a background allele could
    name a gene and not say which space the name was in, while the perturbation beside
    it could, and the only way to state a bacterial locus tag was to choose the
    retired ``BacterialBackgroundAllele`` class. It is REQUIRED with no default, since
    class accepts the identifier of any deposited namespace and so the stored name's
    form is not by itself the loader's statement of the host; the two must agree
    (``_namespace_of_identifier``), so a KT2440 tag cannot be filed under the MG1655
    namespace and a b-number cannot be filed under S288C.

    ``allele_name`` is the designation verbatim as the source writes it
    (``his3Δ1``, ``can1Δ::STE2pr-Sp_his5``, ``lacZ4787``); ``gene_name`` is the
    CURRENT standard name the reference's annotation carries (``MET17`` for the
    ``met15Δ0`` allele, ``lacZ`` for ``lacZ4787``); ``systematic_gene_name`` is the
    feature the edit sits in (an R64 ORF name, a locus tag). ``functional`` says
    whether the allele keeps the gene's function (False for every BY marker allele),
    which is what per-locus dosage reads. ``cassette`` is required for a
    ``cassette_replacement`` and forbidden otherwise.

    ``zygosity`` is optional HERE and constrained by the background that carries it: a
    single-copy genome has one possible copy count and so nothing to state, which
    ``StrainBackground`` enforces as ``None``, while ``EukaryoticStrainBackground``
    requires every allele's zygosity to be stated or typed-gapped and to fit the ploidy.
    The guarantee the yeast records had is therefore unchanged; what moved is where it
    is asserted, which is the only place that can judge it.

    Sourcing contract: ``provenance`` (quote + sha256) or a typed ``ProvenanceGap`` on
    ``provenance``, never neither. A literature-standard allele whose source is not
    mirrored (the BY alleles before Brachmann 1998 is mirrored) is ASSERTED with a
    ``deferred_pending_source_review`` gap naming the paper that would close it, so the
    record carries the allele and says plainly that it is unverified. ``deleted_span``
    is optional (coordinates are rarely published).
    """

    systematic_gene_name: str
    gene_namespace: GeneIdNamespace = Field(
        description="the identifier space 'systematic_gene_name' is written in; it must "
        "be the space the name's own form belongs to"
    )
    gene_name: str
    allele_name: str
    edit: AlleleEdit
    functional: bool = Field(
        description="True if the allele keeps the gene's function; False for a null"
    )
    zygosity: Zygosity | None = Field(
        default=None,
        description="copies of the background carrying it; None on a background that "
        "states no ploidy, and on a eukaryotic one only with a gap on 'zygosity'",
    )
    cassette: str | None = Field(
        default=None,
        description="cassette that replaced the ORF, verbatim (e.g. 'STE2pr-Sp_his5', "
        "'natMX', 'KlURA3'); set iff edit == cassette_replacement",
    )
    deleted_span: GenomicSpan | None = Field(
        default=None, description="removed R64 interval, when the source gives it"
    )
    provenance: list[SourcedValue] | None = Field(
        default=None,
        description="quotes that state this allele; None only with a gap on "
        "'provenance' (an asserted-but-unsourced allele)",
    )

    @field_validator("systematic_gene_name", mode="after")
    @classmethod
    def _validate_systematic(cls, v: str) -> str:
        """The allele sits in a real feature of some deposited namespace."""
        return _validate_host_identifier(v)

    @model_validator(mode="after")
    def _check_allele(self) -> "BackgroundAllele":
        """Name agrees with namespace; cassette iff cassette_replacement; sourced."""
        name_namespace = _namespace_of_identifier(self.systematic_gene_name)
        if name_namespace != self.gene_namespace:
            raise ValueError(
                f"{self.systematic_gene_name!r} is a {name_namespace} name but "
                f"gene_namespace is {self.gene_namespace!r}"
            )
        if (self.edit is AlleleEdit.cassette_replacement) != (
            self.cassette is not None
        ):
            raise ValueError(
                "cassette is required for a cassette_replacement and forbidden for "
                f"edit={self.edit.value}"
            )
        _require_value_or_gap(self, ("provenance",))
        return self

    @property
    def mechanism_so(self) -> tuple[str, str]:
        """(SO id, SO name) of this allele's edit."""
        return ALLELE_EDIT_SO[self.edit]

    @property
    def is_sourced(self) -> bool:
        """True when the allele declares no gap (on its quotes or its zygosity)."""
        return not self.provenance_gaps


class StrainBackground(ProvenanceGapMixin):
    """The genome content a strain carries beyond its reference genome.

    ONE class for every host (P5, ontology-unify 2026-10-15), holding what both
    families state: the strain label, the sequenced strain the alleles are edits
    against, the deposited bytes that strain means, the parents, the construction, the
    source's verbatim genotype string and the typed alleles. The retired
    ``BacterialStrainBackground`` differed from this by exactly the three eukaryote
    facts, which ``EukaryoticStrainBackground`` carries, and the schema.py comment that
    chose the duplication chose it on cost.

    ``name`` is the strain or lineage label the records join on (``BY4741``,
    ``BW25113``, or a descriptive name for an SGA progeny pool); it must equal
    ``StrainReferenceGenome.strain``. ``parents`` are the strains it was made from,
    verbatim (``["BY4741", "BY4742"]`` for BY4743; the SGA query and array for a
    progeny pool). ``construction`` is a one-line method statement (how the background
    was made, e.g. an SGA cross and its selections). ``genotype_statement`` is the
    genotype exactly as the source writes it, kept beside the typed alleles so nothing
    the source said is lost: BW25113's lesions come from its own deposited GenBank
    ``source`` feature rather than from a paper, and a yeast strain table states the
    same kind of string.

    ``reference_strain`` is the sequenced strain every allele is an edit against and
    ``assembly_set`` is the deposited set that strain means; the two must agree
    (``REFERENCE_STRAIN_ASSEMBLY_SETS``). The pin is REQUIRED with no default and no
    typed gap, which is the one place this field's contract differs from
    ``ReferenceGenome.assembly_set``: that carrier's companion field is the free string
    ``strain`` and may name a strain the tier has not deposited, so it needs the gap,
    while ``reference_strain`` here is a closed vocabulary with one member per deposited
    set, so a background that can name its reference has already named a deposited set
    and a gap branch would be unreachable. A background whose reference is not deposited
    is not representable, deliberately: its edit list against another reference would be
    thousands of variants.

    ``provenance`` is set or gapped (a typed absence, never a silent None). A single-copy
    genome carries one allele entry per locus and states no copy count, so every
    allele's ``zygosity`` is ``None`` here; ``EukaryoticStrainBackground`` is where a
    copy count is a fact and is required.
    """

    name: str
    reference_strain: ReferenceStrain = Field(
        description="the sequenced strain every allele is an edit against"
    )
    assembly_set: AssemblySet = Field(
        description="the deposited set 'reference_strain' means (FASTA plus GFF in the "
        "genomes tier); required with no default, since the reference-strain vocabulary "
        "has one member per deposited set"
    )
    parents: list[str] | None = Field(
        default=None, description="strains this background was made from, verbatim"
    )
    construction: str | None = Field(
        default=None, description="how the background was made, one line"
    )
    genotype_statement: str | None = Field(
        default=None,
        description="the background genotype exactly as the source writes it (e.g. "
        "BW25113's 'rrnB3 lacZ4787 hsdR514 (araBAD)567 (rhaBAD)568 rph-1'), kept "
        "verbatim beside the typed alleles so nothing the source said is lost",
    )
    alleles: list[BackgroundAllele] = Field(
        default_factory=list,
        description="every allele of the background beyond the reference assembly, each "
        "sourced or gapped; empty when the source states only a genotype string",
    )
    provenance: list[SourcedValue] | None = Field(
        default=None,
        description="quotes stating the strain name and genotype; None only with a gap "
        "on 'provenance'",
    )

    @model_validator(mode="after")
    def _check_background(self) -> "StrainBackground":
        """Named, sourced-or-gapped, consistent strain and assembly, legal alleles."""
        if not self.name.strip():
            raise ValueError(f"{type(self).__name__}.name cannot be empty")
        _require_value_or_gap(self, ("provenance",))
        expected = REFERENCE_STRAIN_ASSEMBLY_SETS[self.reference_strain]
        if self.assembly_set != expected:
            raise ValueError(
                f"reference strain {self.reference_strain!r} is assembly set "
                f"{expected!r}, not {self.assembly_set!r}"
            )
        self._check_alleles()
        return self

    def _check_alleles(self) -> None:
        """One entry per locus, and no copy count: this background states no ploidy.

        A plain method rather than a validator so the eukaryotic subclass can state the
        ploidy-dependent rules in its place and the base's other checks still run.
        """
        seen: set[str] = set()
        for allele in self.alleles:
            if allele.zygosity is not None:
                raise ValueError(
                    f"{allele.allele_name}: zygosity {allele.zygosity.value} is stated "
                    f"but a {type(self).__name__} states no ploidy, so a copy count "
                    "carries no information"
                )
            if allele.systematic_gene_name in seen:
                raise ValueError(
                    f"{allele.systematic_gene_name}: a single-copy background carries "
                    "one allele entry per locus"
                )
            seen.add(allele.systematic_gene_name)

    def alleles_at(self, systematic_gene_name: str) -> list[BackgroundAllele]:
        """The background's allele entries at one locus (empty = the reference allele)."""
        return [
            a for a in self.alleles if a.systematic_gene_name == systematic_gene_name
        ]

    def functional_copies(self, systematic_gene_name: str) -> int:
        """Functional copies of a gene in the UNPERTURBED background: 1 or 0.

        One copy, so the answer is 1 unless the background carries a non-functional
        allele at the locus. ``EukaryoticStrainBackground`` overrides this with the
        ploidy-aware count.
        """
        return (
            0
            if any(not a.functional for a in self.alleles_at(systematic_gene_name))
            else 1
        )

    @property
    def is_fully_sourced(self) -> bool:
        """True when the background and every allele carry no declared gap."""
        return not self.provenance_gaps and all(a.is_sourced for a in self.alleles)


class ReferenceGenome(HashableProvenanceGapMixin):
    """The deposited reference a record's identifiers and background edits are written
    against.

    ``species`` and ``strain`` name the host as the source writes it. ``ploidy`` is the
    genome-wide baseline copy number of the unperturbed strain (``"haploid"`` = 1
    autosomal copy, ``"diploid"`` = 2). It lives here, not on a perturbation, because it
    applies to the WHOLE genome (WT and every unperturbed gene alike); a per-locus
    ``EngineeredCopyNumberPerturbation.copy_number`` records the deviation from this
    baseline. Defaults to ``"haploid"``.

    ``assembly_set`` is the deposited set in the genomes tier (sha256-pinned FASTA plus
    GFF) that the record's gene identifiers and coordinates, and the background's
    edits, are written against. It has ONE meaning, and that meaning is NOT "this
    strain's own assembly": a BY4741 or FY4 record pins ``sgd_S288C_R64-4-1_20230830``
    because its systematic names and its background alleles are edits against the S288C
    release, exactly as a BW25113 record pins the BW25113 set because its locus tags
    are that assembly's. Since P5 that is literally one rule: a ``StrainBackground``
    pins the set of its own ``reference_strain``, and ``StrainReferenceGenome`` requires
    the reference and the background to pin the same one.

    The pin is REQUIRED: a value, or a typed ``ProvenanceGap`` on ``assembly_set`` for
    a record whose reference is not deposited in the tier (an isolate's own
    annotation, a BL21 ``ECBD_`` tag space). Depositing the set is what closes such a
    gap, so its reason is ``deferred_pending_source_review`` with ``note`` naming the
    reference to deposit. A silent default to S288C would be a fallback; the field has
    no default, so every loader states its reference. ``assembly_accession`` is the NCBI
    accession of the pinned set (GenBank ``GCA_`` or RefSeq ``GCF_``, one of that set's
    own in ``ASSEMBLY_SET_ACCESSIONS``): required whenever a set is pinned and ``None``
    exactly when the set is gapped.

    This is the reference of a record whose strain IS the deposited reference. A typed
    strain background is carried by ``StrainReferenceGenome`` (#507), whose
    ``background`` is required. Hashable through the mixin (the canonical JSON), as it
    was before it carried a gap list.
    """

    species: str
    strain: str
    ploidy: Literal["haploid", "diploid"] = "haploid"
    assembly_set: AssemblySet | None = Field(
        description="the deposited assembly set the record's identifiers and background "
        "edits are written against (never 'this strain's own assembly'); None only "
        "with a ProvenanceGap on 'assembly_set'"
    )
    assembly_accession: str | None = Field(
        description="NCBI accession of the pinned set, GenBank 'GCA_...' or RefSeq "
        "'GCF_...', one of that set's own; None exactly when assembly_set is gapped"
    )

    @field_validator("assembly_accession", mode="after")
    @classmethod
    def _validate_accession(cls, v: str | None) -> str | None:
        """A stated accession has the NCBI assembly-accession shape."""
        if v is not None and not re.match(ASSEMBLY_ACCESSION_PATTERN, v):
            raise ValueError(
                f"invalid assembly accession {v!r}; expected 'GCA_NNNNNNNNN.N' or "
                "'GCF_NNNNNNNNN.N'"
            )
        return v

    @model_validator(mode="after")
    def _check_assembly_pin(self) -> "ReferenceGenome":
        """The set is pinned or typed-gapped; the accession is the pinned set's own."""
        _require_value_or_gap(self, ("assembly_set",))
        if self.assembly_set is None:
            if self.assembly_accession is not None:
                raise ValueError(
                    f"assembly_accession {self.assembly_accession!r} is stated but "
                    "assembly_set is gapped (an accession names a pinned set)"
                )
            return self
        if self.assembly_accession is None:
            raise ValueError(
                f"assembly set {self.assembly_set!r} is pinned but assembly_accession "
                "is None (the accession is required whenever a set is pinned)"
            )
        allowed = ASSEMBLY_SET_ACCESSIONS[self.assembly_set]
        if self.assembly_accession not in allowed:
            raise ValueError(
                f"{self.assembly_accession!r} is not an accession of "
                f"{self.assembly_set!r} (expected one of {allowed})"
            )
        return self


# --------------------------------------------------------------------------- #
# Sequence Ontology (SO) mechanism annotation.
#
# Every perturbation names the SO term for the MECHANISM by which the strain's
# genome differs from the S288C reference (deletion, insertion, SNV, ...). The id
# is a plain ``SO:NNNNNNN`` string; ``SOTerm`` is the reusable id+name record.
# We define a minimal ``SOTerm`` locally rather than import the richer one from
# ``torchcell.sequence.plasmid`` so this schema stays free of the biopython dep.
# --------------------------------------------------------------------------- #
SO_ID_PATTERN = r"^SO:\d{7}$"


def _validate_so_id(value: str) -> str:
    """Return ``value`` if it is a well-formed SO id (``SO:NNNNNNN``), else raise."""
    if not re.match(SO_ID_PATTERN, value):
        raise ValueError(f"Invalid SO id {value!r}; expected 'SO:NNNNNNN'")
    return value


class SOTerm(ModelStrict):
    """A Sequence Ontology term: a ``SO:NNNNNNN`` id paired with its name."""

    so_id: str
    name: str

    @field_validator("so_id", mode="after")
    @classmethod
    def validate_so_id(cls, v: str) -> str:
        """Enforce the ``SO:NNNNNNN`` id shape."""
        return _validate_so_id(v)


#: An S288C systematic feature name: protein-coding genes, pseudogenes and
#: transposable-element genes (``YAL001C``, ``YAL001C-A``), mitochondrial genes
#: (``Q0010``) and the non-coding ``YNC`` names. The S288C row of
#: :data:`GENE_ID_NAMESPACE_PATTERNS`, compiled; the identity form of every yeast leaf
#: whose ``gene_namespace`` defaults to S288C.
_SYSTEMATIC_GENE_NAME_RE = re.compile(
    GENE_ID_NAMESPACE_PATTERNS["scerevisiae_s288c_sgd_systematic"]
)

#: The S288C member of :data:`GeneIdNamespace`, the class default of every leaf whose
#: name validator pins the S288C systematic form (the stored name's form proves the
#: namespace, so the default asserts nothing the record does not already say).
SGD_S288C_NAMESPACE: Final = "scerevisiae_s288c_sgd_systematic"


class GenePerturbation(ModelStrict):
    """Base perturbation of a single gene by systematic and common name.

    ``gene_namespace`` names the HOST genome the record's identifiers are written
    against (P1, ontology-unify 2026-10-15): the host is a fact of every record, and
    before this field it was expressible only by choosing a bacterial leaf class. It is
    REQUIRED on the base. A leaf whose name validator pins the S288C systematic form
    defaults it to :data:`SGD_S288C_NAMESPACE`, because the stored name's form already
    proves the namespace; a leaf whose validator is relaxed (an addition, a natural
    pangenome ORF, a released name, a variant site) carries no default, so the loader
    states the host. When the identifier has the form of some namespace it must be the
    declared one (``_check_gene_namespace``); when it has none, the leaf decides what is
    admissible.

    ``identifier_mapping`` records how a stored identifier was DERIVED from the one the
    source released, when the two differ; ``None`` when the source released it as stored.

    ``provenance`` records whether the difference from the reference was ENGINEERED in
    the lab or arose NATURALLY in an isolate. It defaults to ``"engineered"`` so the many
    engineered perturbation types need not repeat it; natural types set
    ``provenance="natural"`` as a class default.
    """

    systematic_gene_name: str
    perturbed_gene_name: str
    gene_namespace: GeneIdNamespace = Field(
        description="the HOST genome this record's identifiers are written against; "
        "when systematic_gene_name has the form of a namespace it must be this one"
    )
    identifier_mapping: DerivedIdentifierMapping | None = Field(
        default=None,
        description="how systematic_gene_name was derived from the identifier the "
        "source released; None when the source released it as stored",
    )
    provenance: str = "engineered"

    @field_validator("systematic_gene_name", mode="after")
    @classmethod
    def validate_sys_gene_name(cls, v: str) -> str:
        """The identifier has the form of some host namespace (see the class doc)."""
        return _validate_host_identifier(v)

    @model_validator(mode="after")
    def _identifier_agrees_with_namespace(self) -> Self:
        """A host-form identifier belongs to the declared host; mappings stay in it."""
        _check_gene_namespace(self)
        return self

    @field_validator("perturbed_gene_name", mode="after")
    @classmethod
    def validate_pert_gene_name(cls, v: str) -> str:
        """Normalize a trailing prime in the perturbed gene name to ``_prime``."""
        if v.endswith("'"):
            v = v[:-1] + "_prime"
        return v

    @field_validator("provenance", mode="after")
    @classmethod
    def validate_provenance(cls, v: str) -> str:
        """Provenance is one of the two allowed origins."""
        if v not in {"engineered", "natural"}:
            raise ValueError(f"provenance must be 'engineered' or 'natural', got {v!r}")
        return v


# --------------------------------------------------------------------------- #
# The three orthogonal AXES of a genotype difference from S288C. Each is an
# abstract base (never instantiated directly); concrete leaves below set the
# class-default ``state`` / ``mechanism_*`` / ``provenance`` for their kind.
# --------------------------------------------------------------------------- #
class PresenceAbsencePerturbation(GenePerturbation, ModelStrict):
    """AXIS 1 -- a gene is PRESENT or ABSENT relative to the reference.

    ``state`` is the neutral biological fact ("absent" spans an engineered KO and a
    natural core-loss alike); ``mechanism_so_id``/``mechanism_so_name`` name the SO
    mechanism. This ABC sets NO default for either -- every concrete child declares
    its own (deletion=absent/SO:0000159, insertion=present/SO:0000667).
    """

    state: str
    mechanism_so_id: str
    mechanism_so_name: str

    @field_validator("state", mode="after")
    @classmethod
    def validate_state(cls, v: str) -> str:
        """State is either present or absent."""
        if v not in {"present", "absent"}:
            raise ValueError(f"state must be 'present' or 'absent', got {v!r}")
        return v

    @field_validator("mechanism_so_id", mode="after")
    @classmethod
    def validate_mechanism_so_id(cls, v: str) -> str:
        """Mechanism SO id is well-formed."""
        return _validate_so_id(v)


class SequencePerturbation(GenePerturbation, ModelStrict):
    """AXIS 3 -- a sequence-level allelic change (SNP/indel/substitution allele).

    Defaults to the generic ``sequence_variant`` (SO:0001060); concrete children may
    override to a more specific term (e.g. SNV SO:0001483).
    """

    mechanism_so_id: str = "SO:0001060"
    mechanism_so_name: str = "sequence_variant"

    @field_validator("mechanism_so_id", mode="after")
    @classmethod
    def validate_mechanism_so_id(cls, v: str) -> str:
        """Mechanism SO id is well-formed."""
        return _validate_so_id(v)


class ExpressionRangeMultiplier(ModelStrict):
    """Min/max multiplier bounds on a gene's expression level."""

    min: float = Field(
        ..., description="Minimum range multiplier of gene expression levels"
    )
    max: float = Field(
        ..., description="Maximum range multiplier of gene expression levels"
    )


class CrisprConstruct(ModelStrict):
    """The engineered CRISPR machinery introduced to perturb a gene -- a first-class
    MATERIAL ENTITY (the guide RNA + Cas effector we actually put in the cell).

    Composed (field ``crispr``) onto every CRISPR perturbation leaf so the guide payload is
    defined ONCE and shared across two axes: an ACTIVE-Cas cut that deletes a gene
    (``CrisprDeletionPerturbation`` on the presence/absence axis) and a DEAD-Cas
    guide-directed effector that modulates expression (``CrisprActivationPerturbation`` /
    ``CrisprInterferencePerturbation`` on the expression axis). The CRISPR *tool* is thus
    orthogonal to the *outcome axis* -- same guide-directed machinery, different consequence
    set by the effector.

    ``effector`` is the Cas fusion (sourced, never guessed; e.g. ``SaCas9``,
    ``dSpCas9-RD1152``, ``dLbCas12a-VP``, ``dCas9-Mxi1``). ``guide_sequence`` is the short
    spacer INLINED as the perturbation identity; it is nullable so a screen that identifies
    only target genes (Mormino: spacers live upstream in the source library) can
    scaffold-and-defer. ``effector_plasmid_ref`` is an off-graph ``ArtifactRef`` left
    ``None`` today ("field now, plasmid later") so upgrading to full-plasmid / SBOL capture
    is a NON-breaking extension -- the record shape does not change when fidelity is upgraded.
    Design: ``[[plan.torchcell-crispr-expression-perturbation.2026.07.12]]``.
    """

    effector: str = Field(
        description="Cas effector fusion, e.g. 'SaCas9' | 'dSpCas9-RD1152' | 'dLbCas12a-VP' "
        "| 'dCas9-Mxi1' (sourced from the paper, never guessed)"
    )
    guide_sequence: str | None = Field(
        default=None,
        description="guide RNA spacer (~20 nt), inlined as identity; None if the screen "
        "released only target genes (defer to the upstream library)",
    )
    n_guides: int | None = Field(
        default=None,
        description="number of guides targeting this gene (e.g. Mormino '1-16 gRNAs/gene')",
    )
    library_pool: str | None = Field(
        default=None,
        description="the guide library sub-pool this construct was screened in, when a "
        "study runs several pools (e.g. Smith 2016 'gene_tiling_20bp' vs 'broad_tiling'). "
        "Guide-library provenance AND a strain discriminator: an identical spacer screened "
        "in two pools is two independent pooled measurements (pool-relative median-centred "
        "fitness), not one, so the pool joins the strain identity. None when a study has a "
        "single library (Lian, Mormino) -- a NON-breaking default.",
    )
    effector_plasmid_ref: ArtifactRef | None = Field(
        default=None,
        description="sha256-pinned ArtifactRef to the full effector+guide cassette in a "
        "plasmid/SBOL store (future full-plasmid capture; None today). The ref carries "
        "the file's sha256 itself.",
    )


class StrainConstruction(ModelStrict):
    """Where one physical deletion strain came from in its collection.

    Two strains that delete the same ORF can differ in background mutations, tags and
    behavior (Hillenmeyer: "some gene deletions were constructed more than once, in
    different batches"; Hoepfner Table S5 traces secondary mutations by construction
    Lab and Batch), so the construction record is a strain discriminator: two records
    of one ORF whose construction differs are two strains, not two replicates. All
    fields are verbatim source tokens; ``None`` = the source does not give it.
    """

    strain_accession: str | None = Field(
        default=None,
        description="collection accession of the strain (e.g. a Euroscarf 'Y0xxxx' id)",
    )
    lab: str | None = Field(
        default=None, description="constructing lab, verbatim (Hoepfner Table S5 'Lab')"
    )
    batch: str | None = Field(
        default=None,
        description="construction batch, verbatim (Hillenmeyer 'chr4_3', Table S5 'Batch')",
    )
    plate: str | None = Field(default=None, description="collection plate, verbatim")
    well: str | None = Field(
        default=None, description="collection well / row_column, verbatim"
    )

    @model_validator(mode="after")
    def _check_any(self) -> "StrainConstruction":
        """An empty construction record says nothing; leave the field None instead."""
        if all(
            v is None
            for v in (
                self.strain_accession,
                self.lab,
                self.batch,
                self.plate,
                self.well,
            )
        ):
            raise ValueError("StrainConstruction needs at least one field")
        return self


class OrfHistoryRelation(StrEnum):
    """How the ORF a strain was built against relates to the current R64 gene.

    - ``merged``: the source ORF was merged into the current gene (the strain deleted
      only the old ORF's interval, part of the current gene).
    - ``reannotated``: the same locus with shifted boundaries.
    - ``alias``: a pure renaming, same interval.
    """

    merged = "merged"
    reannotated = "reannotated"
    alias = "alias"


class ConstructedOrf(HashableProvenanceGapMixin):
    """The ORF annotation a deletion strain was BUILT against, when not the current gene.

    The YKO strains deleted ORFs as annotated around 2000. When that ORF has since
    been merged or reannotated, the perturbation's ``systematic_gene_name`` stays the
    CURRENT gene (so gene-keyed joins work) and this record states what was physically
    deleted: the source ORF name verbatim, its relation to the current gene, and the
    deleted interval. Two strains whose ``constructed_orf`` differ are different
    perturbations and must never be averaged into one record (#505 G3, #506 finding
    4). ``relation`` and ``deleted_span`` are set or gapped.
    """

    source_systematic_name: str = Field(
        description="ORF name the strain was built against, verbatim (e.g. 'YAR044W')"
    )
    relation: OrfHistoryRelation | None = Field(
        description="relation to the current gene; None only with a gap"
    )
    deleted_span: GenomicSpan | None = Field(
        description="R64 interval the cassette replaced; None only with a gap"
    )

    @model_validator(mode="after")
    def _check_constructed(self) -> "ConstructedOrf":
        """Relation and deleted span are set or carry a typed gap."""
        _require_value_or_gap(self, ("relation", "deleted_span"))
        return self


# --------------------------------------------------------------------------- #
# AXIS 1 -- presence/absence leaves.
# --------------------------------------------------------------------------- #
class DeletionPerturbation(PresenceAbsencePerturbation, ModelStrict):
    """Gene deletion via KanMX or NatMX gene replacement (engineered absence).

    The parent of every marker-specific deletion leaf. It is stored ITSELF (a
    ``GenePerturbationType`` member since #988) only where a source states an engineered
    deletion and not the cassette that made it: each child asserts a marker, so it is the
    one deletion class that claims nothing the source does not say. Such a record sets
    ``description`` to say what the source states, since the class default names KanMX
    and NatMX. First case: the HO deletion Peter 2018 Supplementary Table 1 marks on 124
    natural isolates without naming the marker.
    """

    description: str = "Deletion via KanMX or NatMX gene replacement"
    perturbation_type: Literal["deletion"] = "deletion"
    gene_namespace: GeneIdNamespace = Field(
        default=SGD_S288C_NAMESPACE,
        description="the host genome; S288C by default because this leaf's name validator pins the S288C systematic form",
    )
    state: str = "absent"
    mechanism_so_id: str = "SO:0000159"
    mechanism_so_name: str = "deletion"
    provenance: str = "engineered"


class KanMxDeletionPerturbation(DeletionPerturbation, ModelStrict):
    """Gene deletion via KanMX gene replacement.

    ``construction`` is where the physical deletion strain came from in its collection
    (accession, lab, batch, plate, well), verbatim from the source, and it is a strain
    discriminator on every leaf below this one: the yeast deletion collection holds more
    than one strain of some ORFs, built in different batches and arrayed at different
    positions, and a screen that scores each of them releases two measurements of two
    strains. Ozaydin 2013 released 31 pairs of rows that differ only in ``record no.``,
    ``Batch``, ``Plate``, ``Row`` and ``Col``; without this field the two records were
    byte-identical and the graph kept one (lane Q, 2026-10-15). It sits on this class
    and not only on the barcoded leaf because the collection position is a fact of the
    strain whether or not a barcode was read; ``None`` where a source releases none.
    """

    perturbation_type: Literal["kanmx_deletion"] = "kanmx_deletion"  # type: ignore[assignment]
    deletion_description: str = "Deletion via KanMX gene replacement."
    deletion_type: str = "KanMX"
    construction: StrainConstruction | None = Field(
        default=None,
        description="accession / lab / batch / plate / well of this strain in its "
        "collection, verbatim; None when the source releases none",
    )


class BarcodedKanMxDeletionPerturbation(
    HashableProvenanceGapMixin, KanMxDeletionPerturbation, ModelStrict
):
    """A KanMX deletion strain that carries the molecular barcode it was screened by.

    A pooled competitive-growth screen (Bar-seq, HIP/HOP) does not read colonies, it reads
    the 20-mer UPTAG/DNTAG the deletion cassette carries, so the barcode IS the strain's
    read-out identity in that assay and belongs on the perturbation rather than in a note.
    ``collection`` records WHICH physical deletion set the strain came from (Euroscarf MATa,
    the Yeast Knockout Collection HOM/HET pool, ...), because two collections can hold the
    same ORF deletion with different background mutations and different barcodes.

    This is the leaf for every whole-locus kanMX deletion a chemogenomic loader serves:
    a haploid deletion in a haploid background (Wildenhain, Vanacloig) and a homozygous
    deletion in a diploid background (HOP: Hillenmeyer hom, Hoepfner HOP); zygosity is
    read from the reference's ploidy. ``cassette`` names the exact cassette
    (``kanMX4`` for the YKO, sourced to Giaever 2014); ``barcode`` is the UPTAG (or the
    only tag a source names) and ``downtag_barcode`` the DNTAG; ``construction`` records
    the strain's accession / lab / batch / plate; ``constructed_orf`` states the
    physically deleted ORF when it is not the current gene.

    Every new field is nullable and gappable: ``None`` with a ``ProvenanceGap`` (e.g. a
    barcode table not yet mirrored) is a typed absence rather than a guess. The leaf
    exists for the barcode read-out identity of a pooled assay; ``construction`` is
    also declared on ``KanMxDeletionPerturbation`` since 2026-10-15, because the
    position of a strain in its collection is a fact of every collection strain,
    barcoded or scored by eye (constitution, principle 8: the former argument that a
    field on the parent would move 33 served closures was a cost argument, and cost
    never decides).
    """

    perturbation_type: Literal["barcoded_kanmx_deletion"] = "barcoded_kanmx_deletion"  # type: ignore[assignment]
    barcode: str | None = Field(
        default=None,
        description="the molecular barcode (UPTAG, or the only tag the source names) the "
        "strain is counted by in a pooled assay; None when the source released no barcode",
    )
    downtag_barcode: str | None = Field(
        default=None,
        description="the DNTAG 20-mer when the source releases both tags; None otherwise",
    )
    collection: str | None = Field(
        default=None,
        description="the physical deletion collection the strain came from, verbatim from "
        "the source (e.g. 'Euroscarf MATa deletion set'); None when unsourced",
    )
    cassette: str | None = Field(
        default=None,
        description="the exact replacement cassette, e.g. 'kanMX4' (pFA6-kanMX4, Giaever "
        "2014); None when unsourced",
    )
    # The parent's field, redeclared: ``KanMxDeletionPerturbation`` declares
    # ``construction`` since 2026-10-15 (lane Q); this leaf keeps its own declaration so
    # its field order, and so the dump of every record it serves, is unchanged.
    construction: StrainConstruction | None = Field(
        default=None, description="accession / lab / batch / plate of this strain"
    )
    constructed_orf: ConstructedOrf | None = Field(
        default=None,
        description="the ORF the strain was built against when it is not the current "
        "gene (merged / reannotated); None when they coincide",
    )


class HeterozygousDeletionPerturbation(
    HashableProvenanceGapMixin, PresenceAbsencePerturbation, ModelStrict
):
    """One allele of a diploid replaced by a deletion cassette (HIP / het collection).

    Replaces the ``EngineeredCopyNumberPerturbation(copy_number=1,
    reference_copy_number=2)`` encoding for HIP-style data (#506 point 3). A
    heterozygous deletion is an ALLELE edit, not a dosage statement: the copy-number
    form asserted "1 of 2 working copies" even at loci where the background was
    already null (BY4743 ``his3Δ1/his3Δ1``: 0 working copies before and after). The
    functional dose is now DERIVED from this leaf plus the reference's
    ``StrainBackground`` (``heterozygous_deletion_functional_copies``).

    The gene stays PRESENT on the other allele, so ``state="present"``; the SO mechanism
    is the ``deletion`` of one allele. It is deliberately NOT a ``DeletionPerturbation``
    subclass, so an "every knockout" filter (``issubclass(_, DeletionPerturbation)``)
    does not count a heterozygote as an absent gene. ``replaced_allele`` names which
    allele the cassette replaced when the background is itself heterozygous at the
    locus (BY4743 ``LYS2/lys2Δ0``, ``MET15/met15Δ0``); set or gap it there.
    """

    description: str = (
        "Heterozygous deletion: one allele of a diploid replaced by a cassette"
    )
    perturbation_type: Literal["heterozygous_deletion"] = "heterozygous_deletion"
    gene_namespace: GeneIdNamespace = Field(
        default=SGD_S288C_NAMESPACE,
        description="the host genome; S288C by default because this leaf's name validator pins the S288C systematic form",
    )
    state: str = "present"
    mechanism_so_id: str = "SO:0000159"
    mechanism_so_name: str = "deletion"
    provenance: str = "engineered"
    cassette: str | None = Field(
        default=None,
        description="the replacement cassette, e.g. 'kanMX4'; None only when unsourced",
    )
    barcode: str | None = Field(
        default=None, description="UPTAG (or the only tag named); None if unreleased"
    )
    downtag_barcode: str | None = Field(
        default=None, description="DNTAG 20-mer; None if unreleased"
    )
    collection: str | None = Field(
        default=None,
        description="the collection, verbatim (e.g. 'YSC1055 OpenBiosystems')",
    )
    construction: StrainConstruction | None = Field(
        default=None, description="accession / lab / batch / plate of this strain"
    )
    constructed_orf: ConstructedOrf | None = Field(
        default=None,
        description="the ORF the strain was built against when it is not the current gene",
    )
    replaced_allele: str | None = Field(
        default=None,
        description="allele the cassette replaced, verbatim (e.g. 'LYS2' or 'lys2Δ0'), "
        "when the background is heterozygous at this locus; None otherwise",
    )


class NatMxDeletionPerturbation(DeletionPerturbation, ModelStrict):
    """Gene deletion via NatMX gene replacement."""

    perturbation_type: Literal["natmx_deletion"] = "natmx_deletion"  # type: ignore[assignment]
    deletion_description: str = "Deletion via NatMX gene replacement."
    deletion_type: str = "NatMX"


class SgaKanMxDeletionPerturbation(KanMxDeletionPerturbation, ModelStrict):
    """KanMX deletion perturbation specific to SGA experiments."""

    perturbation_type: Literal["sga_kanmx_deletion"] = "sga_kanmx_deletion"  # type: ignore[assignment]
    kan_mx_description: str = (
        "KanMX Deletion Perturbation information specific to SGA experiments."
    )
    strain_id: str = Field(description="'Strain ID' in raw data.")
    kanmx_deletion_type: str = "SGA"


class SgaNatMxDeletionPerturbation(NatMxDeletionPerturbation, ModelStrict):
    """NatMX deletion perturbation specific to SGA experiments."""

    perturbation_type: Literal["sga_natmx_deletion"] = "sga_natmx_deletion"  # type: ignore[assignment]
    nat_mx_description: str = (
        "NatMX Deletion Perturbation information specific to SGA experiments."
    )
    strain_id: str = Field(description="'Strain ID' in raw data.")
    natmx_deletion_type: str = "SGA"

    # @classmethod
    # def _process_perturbation_data(cls, perturbation_data):
    #     if isinstance(perturbation_data, list):
    #         return [cls._create_perturbation_from_dict(p) for p in perturbation_data]
    #     elif isinstance(perturbation_data, dict):
    #         return cls._create_perturbation_from_dict(perturbation_data)
    #     return perturbation_data


class DampPerturbation(SequencePerturbation, ModelStrict):
    """Decreased-abundance-by-mRNA-perturbation (DAmP) allele perturbation."""

    description: str = "4-10 decreased expression via KANmx insertion at the "
    "the 3' UTR of the target gene."
    expression_range: ExpressionRangeMultiplier = Field(
        default=ExpressionRangeMultiplier(min=1 / 10.0, max=1 / 4.0),
        description="Gene expression is decreased by 4-10 fold",
    )
    perturbation_type: Literal["damp"] = "damp"
    gene_namespace: GeneIdNamespace = Field(
        default=SGD_S288C_NAMESPACE,
        description="the host genome; S288C by default because this leaf's name validator pins the S288C systematic form",
    )


class SgaDampPerturbation(DampPerturbation, ModelStrict):
    """DAmP perturbation specific to SGA experiments."""

    damp_description: str = "Damp Perturbation information specific to SGA experiments."
    strain_id: str = Field(description="'Strain ID' in raw data.")
    damp_perturbation_type: str = "SGA"


class TsAllelePerturbation(SequencePerturbation, ModelStrict):
    """Temperature-sensitive allele perturbation via amino acid substitution."""

    description: str = (
        "Temperature sensitive allele compromised by amino acid substitution."
    )
    # seq: str = "NOT IMPLEMENTED"
    perturbation_type: Literal["temperature_sensitive_allele"] = (
        "temperature_sensitive_allele"
    )
    gene_namespace: GeneIdNamespace = Field(
        default=SGD_S288C_NAMESPACE,
        description="the host genome; S288C by default because this leaf's name validator pins the S288C systematic form",
    )


class AllelePerturbation(SequencePerturbation, ModelStrict):
    """Generic allele perturbation via amino acid substitution."""

    description: str = (
        "Allele compromised by amino acid substitution without more generic "
        "phenotypic information specified."
    )
    # seq: str = "NOT IMPLEMENTED"
    perturbation_type: Literal["allele"] = "allele"
    gene_namespace: GeneIdNamespace = Field(
        default=SGD_S288C_NAMESPACE,
        description="the host genome; S288C by default because this leaf's name validator pins the S288C systematic form",
    )


class SuppressorAllelePerturbation(SequencePerturbation, ModelStrict):
    """Suppressor allele that raises fitness in the presence of a perturbation."""

    description: str = (
        "suppressor allele that results in higher fitness in the presence"
        "of a perturbation, compared to the fitness of the perturbation alone."
    )
    perturbation_type: Literal["suppressor_allele"] = "suppressor_allele"
    gene_namespace: GeneIdNamespace = Field(
        default=SGD_S288C_NAMESPACE,
        description="the host genome; S288C by default because this leaf's name validator pins the S288C systematic form",
    )


class SgaSuppressorAllelePerturbation(SuppressorAllelePerturbation, ModelStrict):
    """Suppressor allele perturbation specific to SGA experiments."""

    suppressor_description: str = (
        "Suppressor Allele Perturbation information specific to SGA experiments."
    )
    strain_id: str = Field(description="'Strain ID' in raw data.")
    suppressor_allele_perturbation_type: str = "SGA"


class SgaTsAllelePerturbation(TsAllelePerturbation, ModelStrict):
    """Temperature-sensitive allele perturbation specific to SGA experiments."""

    ts_allele_description: str = (
        "Ts Allele Perturbation information specific to SGA experiments."
    )
    strain_id: str = Field(description="'Strain ID' in raw data.")
    temperature_sensitive_allele_perturbation_type: str = "SGA"


class SgaAllelePerturbation(AllelePerturbation, ModelStrict):
    """Generic allele perturbation specific to SGA experiments."""

    allele_description: str = (
        "Ts Allele Perturbation information specific to SGA experiments."
    )
    strain_id: str = Field(description="'Strain ID' in raw data.")
    allele_perturbation_type: str = "SGA"


class ConditionalAlleleClass(StrEnum):
    """How a conditional allele of an essential gene reduces its function.

    - ``temperature_sensitive``: an amino-acid-substitution allele, null at the
      restrictive temperature (``cdc28-4``).
    - ``damp``: Decreased Abundance by mRNA Perturbation, a marker inserted in the 3'
      UTR.
    - ``promoter_replacement``: the native promoter replaced by a regulatable one
      (e.g. a tetO promoter shut off by doxycycline).

    An allele of UNKNOWN class is not a member: it is ``allele_class=None`` with a
    ``ProvenanceGap`` (one encoding of "unknown", never a fourth enum value).
    """

    temperature_sensitive = "temperature_sensitive"
    damp = "damp"
    promoter_replacement = "promoter_replacement"


class ConditionalAllelePerturbation(
    HashableProvenanceGapMixin, SequencePerturbation, ModelStrict
):
    """A conditional (hypomorphic) allele of an essential gene, class possibly unknown.

    A haploid null of an essential gene is not viable, so a screen that reports an
    essential gene as a "deletion strain" (Wildenhain: 33 such strains, #504) screened
    a conditional allele whose identity the release does not carry. This leaf records
    the gene with a typed allele class, the allele designation, the marker and the
    collection, each set or gapped: until the strain table is mirrored,
    ``allele_class=None`` with a ``deferred_pending_source_review`` gap naming the table
    that resolves it. ``allele_class`` is REQUIRED to be set or gapped. The SO mechanism
    is the generic ``sequence_variant`` (the specific edit is not yet known).
    """

    description: str = (
        "Conditional allele of an essential gene (ts, DAmP, promoter replacement)"
    )
    perturbation_type: Literal["conditional_allele"] = "conditional_allele"
    gene_namespace: GeneIdNamespace = Field(
        default=SGD_S288C_NAMESPACE,
        description="the host genome; S288C by default because this leaf's name validator pins the S288C systematic form",
    )
    provenance: str = "engineered"
    allele_class: ConditionalAlleleClass | None = Field(
        description="how the allele reduces function; None only with a gap"
    )
    allele_name: str | None = Field(
        default=None, description="allele designation verbatim, e.g. 'cdc28-4'"
    )
    marker: str | None = Field(
        default=None, description="selection marker carried with the allele, verbatim"
    )
    collection: str | None = Field(
        default=None, description="the collection the strain came from, verbatim"
    )
    construction: StrainConstruction | None = Field(
        default=None, description="accession / lab / batch / plate of this strain"
    )

    @model_validator(mode="after")
    def _check_allele_class(self) -> "ConditionalAllelePerturbation":
        """An unknown allele class is a typed gap, never a silent None."""
        _require_value_or_gap(self, ("allele_class",))
        return self


# Change to AggregateDeletionPerturbation, or AggDeletionPerturbation
class MeanDeletionPerturbation(DeletionPerturbation, ModelStrict):
    """Deletion perturbation aggregating duplicate experiments by their mean."""

    description: str = "Mean deletion perturbation representing duplicate experiments"
    perturbation_type: Literal["mean_deletion"] = "mean_deletion"  # type: ignore[assignment]
    deletion_type: str = "mean"
    num_duplicates: int = Field(
        description="Number of duplicate experiments used to compute the mean and std."
    )


class MarkerDeletionPerturbation(DeletionPerturbation, ModelStrict):
    """Gene deletion via a selectable/auxotrophic marker other than KanMX or NatMX.

    Some drug-sensitized backgrounds delete a gene with a heterologous auxotrophic
    cassette -- e.g. the Vanacloig 3DeltaAlpha background carries ``pdr3::KlURA3`` and
    ``snq2::KlLEU2`` (Kluyveromyces lactis URA3 / LEU2 markers). Same AXIS-1
    ``state="absent"`` and SO ``deletion`` mechanism as the marker-specific leaves;
    ``marker`` names the exact cassette so the deletion is not mislabelled KanMX/NatMX.
    """

    perturbation_type: Literal["marker_deletion"] = "marker_deletion"  # type: ignore[assignment]
    marker: str = Field(
        description="selectable marker, e.g. 'KlURA3' | 'KlLEU2' | 'HIS3'"
    )
    deletion_type: str = "marker"
    strain_id: str | None = Field(
        default=None,
        description="source strain label of an RNA-barcoded / per-strain-tracked deletion, "
        "when the study tracks individual strains (e.g. Nadal-Ribelles 2025 genotype "
        "barcode 'bc_YAL012W'; replacement strains 'bc_YBR020W-1'/'-2' share a deleted ORF "
        "but are distinct strains). A strain discriminator: two records that delete the same "
        "ORF in the same environment are distinct measurements when their strain_id differs. "
        "None for backgrounds with a single strain per deletion (Vanacloig, Ohnuki) -- a "
        "NON-breaking default.",
    )


class CrisprDeletionPerturbation(DeletionPerturbation, ModelStrict):
    """Gene deletion via an ACTIVE Cas nuclease cut repaired from a homology donor.

    Model-by-state: the OUTCOME is an absent gene, so this is a THIRD deletion MECHANISM
    beside ``KanMxDeletion``/``NatMxDeletion`` (which differ from each other on exactly this
    mechanism axis), NOT a new kind of perturbation. It inherits the AXIS-1 ``state="absent"``
    and SO ``deletion`` mechanism, so ``issubclass(_, DeletionPerturbation)`` still catches
    every knockout; it additionally CARRIES the guide (the known material we introduced) via
    the shared ``crispr`` construct -- unlike a plain deletion, which would discard it.

    Motivating case -- Lian 2019 MAGIC CRISPRd (``SaCas9``): the released ``Sequence`` column
    is the guide spacer + HR donor concatenated; a loader splits it into ``crispr.guide_sequence``
    and ``donor_sequence``. NOTE on epistemics: a pooled-library screen DESIGNS the deletion
    but does not per-strain verify it -- that designed<->realized uncertainty is orthogonal to
    this leaf and handled downstream (conversion / a future certainty axis), not asserted here.
    """

    description: str = (
        "Gene deletion via an active Cas nuclease cut + homology-donor repair"
    )
    perturbation_type: Literal["crispr_deletion"] = "crispr_deletion"  # type: ignore[assignment]
    deletion_type: str = "crispr"
    crispr: CrisprConstruct = Field(
        description="the guide + active-Cas effector introduced to cut the gene"
    )
    donor_sequence: str | None = Field(
        default=None,
        description="homology-donor sequence used for scarless repair (None if not released)",
    )


# --------------------------------------------------------------------------- #
# The MATERIAL of an added gene (P4 of the ontology unification, 2026-10-15).
#
# A gain-of-function perturbation is an edit to the total genomic content of the cell,
# so its record has to say WHICH DNA was added, WHERE in the host it went, and WHAT in
# it differs from the part it was built from. Before P4 the leaf said that in two free
# strings, ``plasmid_contig_id`` and ``locus_tag``: they pointed into a store that did
# not exist, neither carried a hash, and both were ``None`` in 26 of 26 served
# gene-addition stores, so a hand-typed parts list was indistinguishable from a
# sequence-backed record.
#
# The classes below are composed onto ``GeneAdditionPerturbation.placement``, which is
# required with no default and gap-able, the shape ``Media.name`` and
# ``HeterologousPathwayPerturbation.source_organism`` already use. They are DEFINED
# here, on the fingerprinted surface, for the reason ``ArtifactRef`` is
# (``torchcell/artifacts/ref.py``): a record class carries them, so their contract
# belongs to the schema, and the modules that own the construct store reach the
# resolver, which imports the dataset loaders, which import this module.
# ``torchcell.datamodels.construct`` and ``torchcell.sequence.construct.registry``
# re-export them under the names their own readers use.
#
# Every identity rule here was measured on the 17 Cachera 2023 maps rather than chosen
# (a contig's identity is its file's sha256, because ``pBTX002.gb`` carries ``LOCUS
# pBTX001``; a feature's key is label plus SO id plus span, because 0 of 570 features
# carry a ``/locus_tag`` and one map carries a gene and a CDS both labelled
# ``Ampicillin`` at one span). The measurements are in
# [[torchcell.sequence.construct.registry]].
#
# The three called-variant vocabularies are defined here rather than beside the
# called-variant leaves below, because a designed allele on a construct and a called
# variant in a clone are the same physical statement and share one vocabulary
# (principle 5), and this is the first class in file order that needs them.
# --------------------------------------------------------------------------- #


class VariantType(StrEnum):
    """The kind of sequence change a called variant is.

    Host-neutral, and measurably so: this vocabulary is composed onto
    ``ConstructVariantCall`` as well as onto ``GenomeVariantCall``, so 15 loader closures
    hold it and 3 of them are yeast stores that call variants on a construct contig
    (Cachera 2023, Ozaydin 2013, Vaishnav 2022). It carried a ``Bacterial`` prefix until
    the ontology unification of 2026-10-15 because the first release that needed it was
    bacterial; an SNV is an SNV in any genome.

    The four shapes the two releases carry, read from their own type columns rather
    than chosen: Lim's ``Mutation Type`` is ``SNP`` / ``DEL`` / ``INS`` / ``SUB``
    (measured: 100 / 47 / 11 / 1 of its 159 rows) and de Siqueira's ``Polymorphism
    Type`` is ``SNP (transition)`` 68, ``SNP (transversion)`` 47, ``Insertion`` 23,
    ``Substitution`` 21, ``Insertion (tandem repeat)`` 5, ``Deletion`` 5, ``Deletion
    (tandem repeat)`` 4. Both vocabularies collapse onto these four, and the released
    string is kept verbatim beside the enum in ``type_statement`` so the transition /
    transversion / tandem-repeat distinction is not lost.

    - ``snv``: one base replaced by one base.
    - ``insertion``: bases gained.
    - ``deletion``: bases lost (an IN-GENE deletion; a deletion that removes whole
      loci is ``SpanDeletionCallPerturbation``, on the presence/absence axis).
    - ``substitution``: a multi-base replacement (Lim's ``2 bp->CG``).
    """

    snv = "snv"
    insertion = "insertion"
    deletion = "deletion"
    substitution = "substitution"


VARIANT_TYPE_SO: dict[VariantType, tuple[str, str]] = {
    VariantType.snv: ("SO:0001483", "SNV"),
    VariantType.insertion: ("SO:0000667", "insertion"),
    VariantType.deletion: ("SO:0000159", "deletion"),
    VariantType.substitution: ("SO:1000032", "delins"),
}
"""Sequence Ontology mechanism of each variant kind.

Every pair is one the schema ALREADY pins (``SO_ALLOWED`` in
``test_ontology_all_trees.py``), so these leaves introduce no new SO term: a
multi-base replacement is the same ``delins`` a promoter replacement is, and the other
three are the deletion / insertion / SNV terms the yeast leaves use. The leaves keep
the generic ``SO:0001060 sequence_variant`` as their class-default ``mechanism_so_id``
-- true of every call whatever its kind -- and expose the specific pair as a property,
so the mechanism field cannot desync from ``variant_type``.
"""


class VariantCallMode(StrEnum):
    """Whether a frequency is a clone's within-isolate fraction or a population's.

    The distinction is load-bearing and the releases differ on it. de Siqueira and Lim
    sequenced ISOLATED clones, so a frequency below 1 means that clone is not pure at
    that site (Lim: 431 calls at 1 and 12 at 0.9; de Siqueira: 0.96, 1, ...). Choe 2019
    released POPULATION allele frequencies per timepoint, where a frequency is the
    share of the evolving population carrying the allele and no clone genotype follows
    from it without a threshold the authors never set. A consumer that cannot tell the
    two apart would read a 0.5 as half a genome in one case and half a population in
    the other.
    """

    clone = "clone"
    population = "population"


class VariantFrequencyBasis(StrEnum):
    """The scale a released variant frequency is written on, never assumed.

    Lim's matrix is a FRACTION (``1``, ``0.9``) and de Siqueira's Geneious ``Variant
    Frequency`` column is also a fraction (``0.96``, ``1``), while other releases write
    percents. The scale is a property of the release, so it is stated rather than
    inferred from whether a value exceeds 1.
    """

    fraction = "fraction"
    percent = "percent"


#: Feature roles a placement may NOT point at, each with the reason. A primer binding
#: site (``SO:0005850``) is an oligo's footprint on the map rather than a part of the
#: construct, and 297 of the 570 features in the Cachera set are primers, so without
#: the refusal the modal feature of the store would be a legal target for an integrated
#: gene. Such a feature stays INDEXED (it is real annotation of the canonical bytes, and
#: the data is the data) and is refused as a POINTER TARGET, which is a property of the
#: pointer and not of the feature.
PLACEMENT_TARGET_REFUSED_SO: dict[str, str] = {
    "SO:0005850": "a primer binding site is an oligo footprint, not a part"
}


class SpanComposition(StrEnum):
    r"""How the parts of one feature's location compose into one biological claim.

    The vocabulary is the INSDC feature-table location grammar's, not an invented one.
    INSDC defines ``join``: "The indicated elements should be joined (placed end-to-end)
    to form one contiguous sequence", and ``order``, whose elements "can be found in the
    specified order (5' to 3' direction)" while "nothing is implied about the
    reasonableness about joining them" (https://www.insdc.org/submitting-standards/
    feature-table/). Those are two different claims, so only the first is representable
    here and ``order`` is refused at the parser.

    ``origin_spanning`` and ``joined`` are deliberately NOT one member, because they are
    different claims about the same number of parts. A feature that crosses the origin
    of a CIRCULAR replicon is ONE interval whose coordinates wrapped, and its parts are
    adjacent in the molecule; a two-part join is two intervals with sequence between
    them that the feature does not cover. Collapsing them would make a 666 bp ``pUC``
    origin and a spliced two-exon gene the same shape. The distinction needs the
    replicon's topology and length, which the contig carries
    (``ConstructContig.topology``, grounded in the Sequence Ontology's
    ``topology_attribute`` SO:0000986 through ``SO:0000987 linear`` /
    ``SO:0000988 circular``), so ``ConstructContig`` is where the claim is checked
    against the bytes.

    Measured on the 17 mirrored Cachera maps: 11 carry exactly one ``origin_spanning``
    feature each, written in the compact ``11559..128`` form Biopython rewrites; 0 carry
    a ``join``, an ``order``, a fuzzy position or a mixed-strand location.
    """

    #: One interval. ``2684..3796``, ``complement(4388..5887)``.
    simple = "simple"
    #: ONE interval across the origin of a circular replicon, held as the two parts it
    #: wrapped into: ``[first_start, replicon_length]`` then ``[1, last_end]``.
    origin_spanning = "origin_spanning"
    #: An INSDC ``join``: ordered, non-overlapping, ascending parts that form one
    #: contiguous feature sequence with sequence between them the feature omits.
    joined = "joined"


class SpanPart(ModelStrict):
    """One 1-based, end-inclusive interval of a span, on the forward strand.

    Forward-strand, always: the orientation is a property of the whole feature and lives
    on the span, so a part is a pair of coordinates and nothing else. Parts are stored
    in the order the source's location string writes them, which for a reverse-strand
    feature is the order INSIDE the ``complement(...)`` wrapper rather than the 5'->3'
    order Biopython hands back.
    """

    start: int
    end: int

    @model_validator(mode="after")
    def _check_part(self) -> "SpanPart":
        """Positions are 1-based and ordered."""
        if self.start < 1 or self.end < self.start:
            raise ValueError(
                f"SpanPart needs 1 <= start <= end, got {self.start}..{self.end}"
            )
        return self

    @property
    def length(self) -> int:
        """Bases the part covers (end-inclusive)."""
        return self.end - self.start + 1


class ConstructSpan(ModelStrict):
    r"""Where one feature sits on one construct contig: its ordered parts and strand.

    1-based and end-inclusive, the same convention as ``GenomicSpan``, deliberately: one
    store serves native and construct genes, so it cannot carry two coordinate
    conventions. The conversion from the parser's 0-based half-open ``Location`` happens
    once, at the registry boundary.

    A span holds PARTS, never an envelope. Until 2026-10-15 it was a single
    ``start``/``end`` pair and the parser refused what it could not hold, which blocked
    11 of the 17 mirrored Cachera maps; before that hardening the envelope was stored,
    and ``pBTX002.gb``'s 666 bp ``pUC\ori`` at ``11559..128`` was recorded as the whole
    12,096 bp plasmid. ``composition`` says which of the three INSDC-grounded claims the
    parts make (:class:`SpanComposition`), so an origin-spanning feature and a two-part
    join are never the same shape.

    ``start`` and ``end`` are properties that exist only for a ``simple`` span and RAISE
    for a compound one, by the same discipline that made the parser refuse: a consumer
    written for one interval must fail loudly rather than silently receive an envelope.
    """

    parts: list[SpanPart]
    composition: SpanComposition
    orientation: Literal["inline", "reverse_complement"]

    @model_validator(mode="after")
    def _check_span(self) -> "ConstructSpan":
        """The parts make exactly the claim ``composition`` names."""
        if not self.parts:
            raise ValueError("ConstructSpan needs at least one part")
        if self.composition is SpanComposition.simple:
            if len(self.parts) != 1:
                raise ValueError(
                    f"a simple ConstructSpan is one interval, got {len(self.parts)} "
                    "parts; a multi-part location is joined or origin_spanning"
                )
            return self
        if len(self.parts) < 2:
            raise ValueError(
                f"a {self.composition} ConstructSpan needs at least 2 parts, got "
                f"{len(self.parts)}"
            )
        if self.composition is SpanComposition.origin_spanning:
            if len(self.parts) != 2:
                raise ValueError(
                    "an origin_spanning ConstructSpan is one interval that wrapped, so "
                    f"it has exactly 2 parts, got {len(self.parts)}"
                )
            if self.parts[1].start != 1:
                raise ValueError(
                    "an origin_spanning span's second part begins at the origin "
                    f"(position 1), got {self.parts[1].start}; its first part must end "
                    "at the replicon's last base, which ConstructContig checks against "
                    "the bytes"
                )
            if self.parts[0].start <= self.parts[1].end:
                raise ValueError(
                    f"an origin_spanning span's parts overlap "
                    f"({self.parts[0].start}..{self.parts[0].end} and "
                    f"{self.parts[1].start}..{self.parts[1].end}); a feature covering "
                    "the whole replicon is not a wrap"
                )
            return self
        for earlier, later in zip(self.parts, self.parts[1:], strict=False):
            if later.start <= earlier.end:
                raise ValueError(
                    f"a joined span's parts are ascending and non-overlapping, got "
                    f"{earlier.start}..{earlier.end} then {later.start}..{later.end}; "
                    "a join whose parts run backwards is refused rather than reordered"
                )
        return self

    @classmethod
    def one(
        cls, start: int, end: int, orientation: Literal["inline", "reverse_complement"]
    ) -> "ConstructSpan":
        """The ``simple`` span ``start..end``: the one-interval case, named."""
        return cls(
            parts=[SpanPart(start=start, end=end)],
            composition=SpanComposition.simple,
            orientation=orientation,
        )

    @classmethod
    def across_origin(
        cls,
        first_start: int,
        replicon_length: int,
        last_end: int,
        orientation: Literal["inline", "reverse_complement"],
    ) -> "ConstructSpan":
        """The one interval ``first_start..last_end`` across a circular replicon's origin."""
        return cls(
            parts=[
                SpanPart(start=first_start, end=replicon_length),
                SpanPart(start=1, end=last_end),
            ],
            composition=SpanComposition.origin_spanning,
            orientation=orientation,
        )

    @property
    def length(self) -> int:
        """Bases the feature covers: the sum of its parts, never the envelope."""
        return sum(part.length for part in self.parts)

    @property
    def start(self) -> int:
        """1-based start of a ``simple`` span; raises for a compound one."""
        return self._single().start

    @property
    def end(self) -> int:
        """1-based, end-inclusive end of a ``simple`` span; raises for a compound one."""
        return self._single().end

    def _single(self) -> SpanPart:
        """The one part of a ``simple`` span, or a refusal naming ``parts``."""
        if self.composition is not SpanComposition.simple:
            raise ValueError(
                f"a {self.composition} span has {len(self.parts)} parts and no single "
                "start..end; read `parts` (the envelope is what this model exists to "
                f"refuse to store): {self.part_token}"
            )
        return self.parts[0]

    @property
    def part_token(self) -> str:
        """The parts as one readable string, with the composition's own sigil.

        ``2684-3796`` for a simple span, ``wrap:11559-12096,1-128`` for an
        origin-spanning one, ``join:18-20,30-40`` for a join. The sigil is what keeps a
        wrap and a join with the same parts from colliding in a ``FeatureKey``, and a
        simple span's token is unchanged from before parts existed, so every key already
        recorded for a single-interval feature still reads the same.
        """
        intervals = ",".join(f"{part.start}-{part.end}" for part in self.parts)
        if self.composition is SpanComposition.simple:
            return intervals
        sigil = (
            "wrap" if self.composition is SpanComposition.origin_spanning else "join"
        )
        return f"{sigil}:{intervals}"

    def insdc_location(self, *, compact_wrap: bool = False) -> str:
        r"""The INSDC feature-table location string these parts and this strand mean.

        The round trip the store is checked by: the parts regenerate the location the
        source wrote, so a stored coordinate can be proved against the bytes without
        re-deriving it. Two writers, because an origin-spanning feature has two written
        forms and the claim is one: ``compact_wrap=False`` emits the canonical INSDC
        ``join(11559..12096,1..128)``, and ``compact_wrap=True`` emits the
        ``11559..128`` form the mirrored maps carry, which Biopython rewrites with
        ``Attempting to fix invalid location ... incorrect origin wrapping``. No stored
        field says which form the source used, because both are generated from the same
        parts and the syntax is not a fact about the molecule.

        Two spellings INSDC allows are not regenerated, because nothing in the 17
        mirrored maps uses them and a span cannot tell them from the form it does write:
        a single base is written ``7..7`` rather than ``7``, and a reverse-strand join
        is written ``complement(join(a..b,c..d))`` rather than the equivalent
        ``join(complement(c..d),complement(a..b))`` (Biopython parses the two to the
        same parts). A set whose files use either form would fail its round-trip check,
        which is the point of running that check per set rather than assuming it.
        """
        if self.composition is SpanComposition.origin_spanning and compact_wrap:
            inner = f"{self.parts[0].start}..{self.parts[-1].end}"
        elif self.composition is SpanComposition.simple:
            inner = f"{self.parts[0].start}..{self.parts[0].end}"
        else:
            inner = "join({})".format(
                ",".join(f"{part.start}..{part.end}" for part in self.parts)
            )
        return (
            f"complement({inner})"
            if self.orientation == "reverse_complement"
            else inner
        )


class FeatureKey(ModelStrict):
    """The stable handle of one feature within one contig: label, SO id, span.

    Measured, not chosen: no map in the Cachera set carries a ``/locus_tag``, label
    alone collides in 4 of 17 maps, label plus span still collides in 1 of 17 (a
    gene/CDS pair at one span), and the triple is unique in all 17. ``label`` is the
    ``/label`` or ``/gene`` qualifier verbatim and may be empty (12 of 570 features
    carry neither), which the span and the SO id then disambiguate.

    The span is the feature's PARTS, so a feature that crosses the origin and a join
    over the same two intervals get different keys (``ConstructSpan.part_token`` carries
    the composition's sigil) while a single-interval feature's token is unchanged.
    """

    label: str
    so_id: str
    span: ConstructSpan

    @field_validator("so_id", mode="after")
    @classmethod
    def _check_so_id(cls, value: str) -> str:
        """The id must be a well-formed SO id (``SOTerm`` owns the pattern)."""
        return SOTerm(so_id=value, name="checked").so_id

    @property
    def token(self) -> str:
        """``<label>@<so_id>:<parts><strand>``, the key as one readable string."""
        strand = "+" if self.span.orientation == "inline" else "-"
        return f"{self.label}@{self.so_id}:{self.span.part_token}{strand}"

    @property
    def is_placement_target(self) -> bool:
        """Whether a placement may point at this feature (``PLACEMENT_TARGET_REFUSED_SO``)."""
        return self.so_id not in PLACEMENT_TARGET_REFUSED_SO


class Localization(StrEnum):
    """Where added DNA resides in the cell: in a chromosome, or on its own replicon.

    Two members, because there are two physical situations and the replicon's identity
    (2 micron, CEN/ARS, a bacterial broad-host-range origin) is a property of the
    CONTIG, read from its origin-of-replication feature, not of the gene that rides on
    it. Folding the former ``episomal_2micron`` and ``episomal_plasmid`` strings into
    ``episomal_replicon`` is lossless exactly when a contig exists to carry the
    distinction, so ``GeneAdditionPerturbation.replicon_statement`` keeps the source's
    own words verbatim for the records that have no deposited construct.
    """

    chromosomal_integration = "chromosomal_integration"
    episomal_replicon = "episomal_replicon"


class ConstructVariantCall(HashableProvenanceGapMixin):
    """One variant on a construct contig, as a coordinate rather than a name.

    The field shape is ``GenomeVariantCall``'s, deliberately: the same physical
    statement (this base at this position became that base) gets the same fields and
    the same closed vocabularies, which is why ``VariantType``,
    ``VariantCallMode`` and ``VariantFrequencyBasis`` are reused here rather than
    copied. One difference, and it is the point of the class:
    ``reference_contig_sha256`` is a sha256, not a free replicon string, because a
    construct's identity IS its hash and the coordinate is meaningless against
    anything else. ``variant_statement`` keeps what the source wrote (``K229L``,
    ``Y20F``, ``a single A inserted at -10``), so the verbatim claim survives beside
    the typed coordinate and a disagreement between them stays visible.

    ``position_start`` / ``position_end`` are 1-based end-inclusive on the contig, as
    ``ConstructSpan`` is; for an insertion ``position_end`` may be
    ``position_start - 1``, the zero-length reference interval an insertion sits in.
    """

    variant_type: VariantType
    variant_statement: str = Field(
        description="the source's own statement of the variant, verbatim (e.g. 'K229L')"
    )
    reference_contig_sha256: str = Field(
        description="sha256 of the construct contig the coordinates are on"
    )
    position_start: int = Field(description="1-based start of the change on the contig")
    position_end: int = Field(
        description="1-based, end-INCLUSIVE end; equals position_start for a point "
        "change and may be position_start - 1 for an insertion"
    )
    sequence_change: str | None = Field(
        default=None, description="the change as the source writes it (e.g. 'G->A')"
    )
    reference_allele: str | None = Field(
        default=None, description="the reference base(s), when stated separately"
    )
    alternate_allele: str | None = Field(
        default=None, description="the alternate base(s), on the same condition"
    )
    amino_acid_change: str | None = Field(
        default=None,
        description="the protein-level change, verbatim, when the source states it",
    )
    codon_number: int | None = Field(
        default=None, description="the 1-based codon of the CDS the change sits in"
    )
    call_mode: VariantCallMode | None = Field(
        default=None,
        description="set only for a CALLED variant (a resequenced construct); None for "
        "a DESIGNED allele, which has no frequency to be a fraction of",
    )
    frequency: float | None = Field(
        default=None, description="the frequency, when the source gives one value"
    )
    frequency_basis: VariantFrequencyBasis | None = Field(
        default=None,
        description="the scale `frequency` is on; required whenever frequency is set",
    )

    @model_validator(mode="after")
    def _check_call(self) -> "ConstructVariantCall":
        """A hex contig identity, ordered 1-based coordinates, a stated frequency scale."""
        if not _ARTIFACT_SHA256.fullmatch(self.reference_contig_sha256):
            raise ValueError(
                "reference_contig_sha256 must be 64 lowercase hex, got "
                f"{self.reference_contig_sha256!r}"
            )
        if not self.variant_statement.strip():
            raise ValueError("ConstructVariantCall needs a variant_statement")
        if self.position_start < 1:
            raise ValueError(f"position_start is 1-based, got {self.position_start}")
        floor = (
            self.position_start - 1
            if self.variant_type is VariantType.insertion
            else self.position_start
        )
        if self.position_end < floor:
            raise ValueError(
                f"a call needs position_start <= position_end, got "
                f"{self.position_start}..{self.position_end}"
            )
        if self.frequency is None and self.frequency_basis is not None:
            raise ValueError(
                "frequency_basis names the scale of a frequency, but frequency is None"
            )
        if self.frequency is not None and self.frequency_basis is None:
            raise ValueError(
                "frequency is set with no frequency_basis; a fraction is never read as "
                "a percent"
            )
        if self.frequency is not None and self.call_mode is None:
            raise ValueError(
                "a frequency without a call_mode cannot be read: a clone's within-"
                "isolate fraction and a population allele frequency are different facts"
            )
        return self


class HostPlacement(HashableProvenanceGapMixin):
    r"""Where an integrated construct landed in the host, as sequence rather than a label.

    ``assembly_set`` is a set id the genomes registry knows, so the coordinates are
    written against deposited bytes rather than a release name. ``site_label`` is the
    source's own name for the landing pad, verbatim (``"XII-5"``, ``"Delta"``,
    ``"PP_5322intergenic"``, ``"EasyClone XII-5"``), and it is required: a named pad is
    what the source actually states, and it is a different fact from a coordinate.

    ``span`` is the host interval the insert landed in and is set OR carries a typed
    ``ProvenanceGap``, never a silent ``None``. The gap is the common case and is
    honest: Cachera's ``XII-5`` and Lian's ``X3`` are named pads with no published
    coordinate, and the genome never gates a record. ``replaced_span`` is the interval
    the insert REPLACED, for a delins integration, and is optional because a clean
    insertion replaces nothing, which is a real ``None`` rather than an absent value.
    ``insert_span`` is the interval OF THE CONTIG that was transferred and is likewise
    set or gapped, because the arms are not always annotated and a source that states
    only an approximate cassette size has not stated an interval.
    """

    assembly_set: str = Field(
        description="an assembly-set id the genomes registry holds, e.g. "
        "'sgd_S288C_R64-4-1_20230830'"
    )
    site_label: str = Field(
        description="the source's own name for the landing site, verbatim"
    )
    span: GenomicSpan | None = Field(
        default=None, description="the host interval the insert landed in, or gapped"
    )
    insert_span: ConstructSpan | None = Field(
        default=None,
        description="the interval OF THE CONTIG that was transferred, or gapped",
    )
    replaced_span: GenomicSpan | None = Field(
        default=None,
        description="the host interval the insert replaced; None for a clean insertion",
    )

    @model_validator(mode="after")
    def _check_placement(self) -> "HostPlacement":
        """A named site and an assembly set; the two gap-able spans set or typed absent."""
        if not self.assembly_set.strip():
            raise ValueError("HostPlacement needs an assembly_set")
        if not self.site_label.strip():
            raise ValueError(
                "HostPlacement needs the source's own site_label; a coordinate does "
                "not replace what the source called the site"
            )
        _require_value_or_gap(self, ("span", "insert_span"))
        if self.span is not None and self.span.assembly != self.assembly_set:
            raise ValueError(
                f"span is on assembly {self.span.assembly!r} but the placement pins "
                f"{self.assembly_set!r}"
            )
        if self.replaced_span is not None and (
            self.replaced_span.assembly != self.assembly_set
        ):
            raise ValueError(
                f"replaced_span is on assembly {self.replaced_span.assembly!r} but the "
                f"placement pins {self.assembly_set!r}"
            )
        return self


class ConstructPlacement(HashableProvenanceGapMixin):
    """The composed pointer from an added gene to the construct sequence it came from.

    ``contig_sha256`` is the construct's identity and ``contig_ref`` pins the same
    bytes, so the two must agree and a stored record verifies itself without the
    construct index being present; ``feature_key`` names the feature within that contig
    by label, SO id and 1-based span, which is the only key the released maps support.
    A primer binding site is refused as a target (``PLACEMENT_TARGET_REFUSED_SO``).

    ``host_placement`` is set for a chromosomal integration and ``None`` for an
    episomal construct, which is a replicon of its own and sits at no host site.
    ``variants`` are contig-relative calls and must every one name THIS contig: a
    coordinate against another sequence is not a variant of this construct.
    """

    contig_sha256: str = Field(description="sha256 of the construct contig")
    contig_ref: ArtifactRef = Field(
        description="the sha256-pinned bytes, so a stored record verifies itself"
    )
    feature_key: FeatureKey = Field(
        description="the feature within the contig: label, SO id, 1-based span"
    )
    host_placement: HostPlacement | None = Field(
        default=None,
        description="set for a chromosomal integration, None for an episomal replicon",
    )
    variants: list[ConstructVariantCall] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_placement(self) -> "ConstructPlacement":
        """One contig identity throughout, and a feature a pointer may point at."""
        if not _ARTIFACT_SHA256.fullmatch(self.contig_sha256):
            raise ValueError(
                f"contig_sha256 must be 64 lowercase hex, got {self.contig_sha256!r}"
            )
        if self.contig_ref.sha256 != self.contig_sha256:
            raise ValueError(
                f"contig_ref pins {self.contig_ref.sha256} but the placement names "
                f"contig {self.contig_sha256}"
            )
        if self.feature_key.so_id in PLACEMENT_TARGET_REFUSED_SO:
            raise ValueError(
                f"feature {self.feature_key.token!r} may not be a placement target: "
                f"{PLACEMENT_TARGET_REFUSED_SO[self.feature_key.so_id]}"
            )
        wrong = sorted(
            {
                call.reference_contig_sha256
                for call in self.variants
                if call.reference_contig_sha256 != self.contig_sha256
            }
        )
        if wrong:
            raise ValueError(
                f"variants name contigs {wrong}, not this placement's "
                f"{self.contig_sha256}; a call is relative to the contig it is on"
            )
        return self

    @property
    def insert_span(self) -> ConstructSpan | None:
        """The interval of the contig that was transferred into the host, if integrated.

        A property, not a field: the fact is one fact, it belongs with the integration,
        and an episomal construct has none because the whole replicon is present.
        """
        return None if self.host_placement is None else self.host_placement.insert_span

    @property
    def localization(self) -> Localization:
        """Which of the two physical situations this placement describes."""
        return (
            Localization.episomal_replicon
            if self.host_placement is None
            else Localization.chromosomal_integration
        )


# --------------------------------------------------------------------------- #
# The eukaryotic strain background and the reference that carries it (P5).
#
# These three sit here rather than beside ``StrainBackground`` because
# ``IntegratedCassette`` points at a ``ConstructPlacement``: an integrated cassette and
# a chromosomally integrated ``GeneAdditionPerturbation`` are the same physical object,
# so they share one placement type rather than one of them keeping a bare site label.
# --------------------------------------------------------------------------- #
#: Sequence Ontology mechanism of a cassette INTEGRATION. The pair is the one the
#: gene-addition leaves already pin (``GeneAdditionPerturbation``,
#: ``NaturalGenePresencePerturbation``), reused here rather than restated: an integrated
#: cassette is an insertion of sequence absent from R64. ``ALLELE_EDIT_SO`` has no
#: insertion member, because every ``AlleleEdit`` is a deletion or an in-place variant.
CASSETTE_INTEGRATION_SO: tuple[str, str] = ("SO:0000667", "insertion")


class IntegratedCassette(ProvenanceGapMixin):
    """One cassette a strain background carries INTEGRATED at a named genomic site.

    The counterpart of ``BackgroundAllele`` on the insertion axis: an allele is an edit
    AT an R64 locus, a cassette is sequence absent from R64 placed INTO one. The
    CRISPR-AID host bAID carries
    ``Delta::KanMX-[dLbCpf1-VP]-[Csy4]-[dSpCas9-RD1152]-[SaCas9]``, which no
    ``AlleleEdit`` describes: nothing at the Ty1 delta site is deleted, four effector
    cassettes and a marker are added.

    ``name`` is the designation verbatim as the source writes it; ``locus`` is the named
    integration site verbatim (``"Delta"`` for a Ty1 delta site, ``"X3"`` / ``"X4"`` /
    ``"XI1"`` for a pre-selected intergenic landing pad), which is what the source states
    and is frequently NOT an ORF. ``locus_systematic_gene_name`` is set only when the site
    IS an R64 ORF, and is then regex-validated like every other systematic name, so a
    landing-pad label never masquerades as a gene.

    ``placement`` is the MATERIAL of the integration and the same type a chromosomally
    integrated ``GeneAdditionPerturbation`` carries (P5, 2026-10-15): which contig the
    DNA came from, by sha256 and an ``ArtifactRef`` pinning the same bytes, which
    feature of that contig it is, where in the host it landed and which
    contig-relative variants it carries. The two objects are physically the same thing,
    so they take one pointer type; before this field bAID's effectors at the Delta site
    were a bare label while the Btx cassette at XII-5 had a real pointer. It is
    REQUIRED with no default and gap-able, the shape ``GeneAdditionPerturbation.placement``
    uses, so a loader states the pointer or a typed ``ProvenanceGap`` naming why no
    construct sequence is available and where it looked. ``locus`` stays the source's
    own site label either way, because a coordinate does not replace what the source
    called the site.

    ``elements`` are the cassette's parts verbatim and IN ORDER, so the composition is
    queryable without parsing ``name``. ``marker`` is the selection marker when the
    integration carries one (``KanMX``), ``None`` for a marker-less integration, which
    the MAGIC gRNA cassettes are.

    Sourcing contract: ``provenance`` (quote + sha256), ``zygosity`` and ``placement``
    are each set or carry a typed ``ProvenanceGap``, never a silent ``None``.
    """

    name: str = Field(
        description="cassette designation verbatim, as the source writes it"
    )
    locus: str = Field(
        description="the named integration site verbatim (e.g. 'Delta', 'X4'); a landing "
        "pad label, not necessarily a gene"
    )
    locus_systematic_gene_name: str | None = Field(
        default=None,
        description="the R64 ORF the cassette sits in, when the site IS an ORF; None for "
        "an intergenic landing pad or a repeat family",
    )
    elements: list[str] = Field(
        description="the cassette's elements verbatim, in the order the source writes them"
    )
    marker: str | None = Field(
        default=None,
        description="selection marker the integration carries, verbatim (e.g. 'KanMX'); "
        "None for a marker-less integration",
    )
    zygosity: Zygosity | None = Field(
        description="copies of the background carrying it; None only with a gap"
    )
    placement: ConstructPlacement | None = Field(
        description="the construct contig, the feature on it, the host site and the "
        "contig-relative variants; None ONLY with a ProvenanceGap(field='placement') "
        "naming why no construct sequence is available and where the loader looked"
    )
    provenance: list[SourcedValue] | None = Field(
        default=None,
        description="quotes that state this cassette; None only with a gap on "
        "'provenance'",
    )

    @field_validator("locus_systematic_gene_name", mode="after")
    @classmethod
    def _validate_locus_systematic(cls, v: str | None) -> str | None:
        """When the integration site is given as an ORF, it is a real R64 feature."""
        if v is not None and not re.match(SGD_SYSTEMATIC_GENE_PATTERN, v):
            raise ValueError(f"Invalid systematic gene name {v!r}")
        return v

    @model_validator(mode="after")
    def _check_cassette(self) -> "IntegratedCassette":
        """Name, locus and elements stated; provenance, zygosity, placement set or gapped."""
        if not self.name.strip():
            raise ValueError("IntegratedCassette.name cannot be empty")
        if not self.locus.strip():
            raise ValueError("IntegratedCassette.locus cannot be empty")
        if not self.elements or any(not e.strip() for e in self.elements):
            raise ValueError(
                "IntegratedCassette.elements must name at least one non-empty element"
            )
        _require_value_or_gap(self, ("provenance", "zygosity", "placement"))
        if (
            self.placement is not None
            and self.placement.localization is not Localization.chromosomal_integration
        ):
            raise ValueError(
                "an integrated cassette's placement names a host site; "
                f"{self.name!r} points at a placement with no host_placement, which is "
                "an episomal replicon and not an integration"
            )
        return self

    @property
    def mechanism_so(self) -> tuple[str, str]:
        """(SO id, SO name) of a cassette integration: ``SO:0000667``, insertion."""
        return CASSETTE_INTEGRATION_SO

    @property
    def is_sourced(self) -> bool:
        """True when the cassette declares no gap (quotes, zygosity or placement)."""
        return not self.provenance_gaps


class EukaryoticStrainBackground(StrainBackground):
    """A ``StrainBackground`` of a host with a ploidy and a mating type (P5).

    The three fields here are GENUINE material differences, not a host tag: a diploid
    has two copies of every autosome, so an allele's copy count is a fact and a
    per-locus dosage read needs it; the MAT locus is a sequence difference from the R64
    reference, which is MATalpha; and a cassette integrated at a landing pad is carried
    on some number of those copies. A single-replicon haploid genome has nothing to
    state for any of the three, which is why they stay on this subclass instead of being
    weakened onto the base so a thinner host could load (policy Rule 5).

    ``mating_type`` and ``ploidy`` are the strain's own; a haploid background is MATa or
    MATalpha, never MATa/MATalpha. Every allele's and every integration's ``zygosity``
    is stated or typed-gapped (Hoepfner's whi2 nonsense allele has no stated zygosity)
    and must fit the ploidy: ``haploid`` in a haploid, ``homozygous`` or
    ``heterozygous`` in a diploid. A gene carries one allele entry, or two heterozygous
    entries for a compound heterozygote.

    ``integrations`` carries the cassettes the strain has INTEGRATED (an engineered host
    such as bAID, whose Cas effectors sit at a Ty1 delta site). It is separate from
    ``alleles`` because an insertion at a landing pad is not an edit to a reference ORF
    and has no ``AlleleEdit``; it defaults to empty, so a background that carries none
    reads exactly as a bare one.
    """

    mating_type: MatingType | None = Field(
        description="MAT locus state; None only with a gap on 'mating_type'"
    )
    ploidy: Literal["haploid", "diploid"]
    integrations: list[IntegratedCassette] = Field(
        default_factory=list,
        description="every cassette the background carries integrated at a named site, "
        "each sourced or gapped; empty for a strain that carries none",
    )

    @model_validator(mode="after")
    def _check_eukaryotic_background(self) -> "EukaryoticStrainBackground":
        """Mating type sourced-or-gapped and consistent with ploidy; integrations fit."""
        _require_value_or_gap(self, ("mating_type",))
        if self.ploidy == "haploid" and self.mating_type is MatingType.a_alpha:
            raise ValueError("a haploid background cannot be MATa/MATalpha")
        for cassette in self.integrations:
            if (
                cassette.zygosity is not None
                and cassette.zygosity not in self._allowed_zygosities
            ):
                raise ValueError(
                    f"{cassette.name}: zygosity {cassette.zygosity.value} does not fit "
                    f"a {self.ploidy} background"
                )
        return self

    @property
    def _allowed_zygosities(self) -> set[Zygosity]:
        """The copy counts this background's ploidy admits."""
        return (
            {Zygosity.haploid}
            if self.ploidy == "haploid"
            else {Zygosity.homozygous, Zygosity.heterozygous}
        )

    def _check_alleles(self) -> None:
        """Zygosity stated or gapped and fitting the ploidy; one entry per locus.

        Replaces the base's rule, which forbids a copy count because a background with
        no ploidy cannot judge one. A diploid may carry two entries at one locus, as the
        two halves of a compound heterozygote.
        """
        allowed = self._allowed_zygosities
        by_gene: dict[str, list[BackgroundAllele]] = {}
        for allele in self.alleles:
            _require_value_or_gap(allele, ("zygosity",))
            if allele.zygosity is not None and allele.zygosity not in allowed:
                raise ValueError(
                    f"{allele.allele_name}: zygosity {allele.zygosity.value} does not "
                    f"fit a {self.ploidy} background"
                )
            by_gene.setdefault(allele.systematic_gene_name, []).append(allele)
        for gene, entries in by_gene.items():
            if len(entries) == 1:
                continue
            if len(entries) > 2 or any(
                e.zygosity is not Zygosity.heterozygous for e in entries
            ):
                raise ValueError(
                    f"{gene}: more than one allele entry is allowed only as two "
                    "heterozygous alleles of a diploid (a compound heterozygote)"
                )

    def functional_copies(self, systematic_gene_name: str) -> int:
        """Functional copies of a gene in the UNPERTURBED background.

        Ploidy copies minus the copies carrying a non-functional background allele:
        BY4743 ``his3Δ1/his3Δ1`` -> 0, ``LYS2/lys2Δ0`` -> 1, an untouched gene -> 2.
        Raises when an allele at the locus has a gapped zygosity, since the count is
        then not determined by the record.
        """
        copies = 1 if self.ploidy == "haploid" else 2
        for allele in self.alleles_at(systematic_gene_name):
            if allele.functional:
                continue
            if allele.zygosity is None:
                raise ValueError(
                    f"{allele.allele_name}: zygosity is a ProvenanceGap, so the "
                    "functional copy number at this locus is undetermined"
                )
            copies -= 2 if allele.zygosity is Zygosity.homozygous else 1
        return copies

    @property
    def is_fully_sourced(self) -> bool:
        """True when the background, every allele and every integration carry no gap."""
        return super().is_fully_sourced and all(c.is_sourced for c in self.integrations)

    def integrations_at(self, locus: str) -> list[IntegratedCassette]:
        """The cassettes integrated at one named site (empty = nothing integrated)."""
        return [c for c in self.integrations if c.locus == locus]


class StrainReferenceGenome(ReferenceGenome):
    """A ``ReferenceGenome`` that states its typed strain background (#507).

    ``background`` is REQUIRED and holds the content the strain carries beyond the
    pinned assembly: a ``StrainBackground`` (reference strain, assembly set, genotype
    statement, alleles) or its ``EukaryoticStrainBackground`` subclass, which adds the
    mating type, the ploidy and the integrated cassettes. Its ``name`` equals ``strain``
    so the free string and the typed object cannot disagree, and it pins the SAME
    ``assembly_set`` as this reference: since P5 that is one rule read on every family
    rather than a yeast branch pinning S288C by name and a bacterial branch comparing the
    two fields. A ``EukaryoticStrainBackground`` also agrees on ``ploidy``, the one fact
    this class and the background both carry. The union is the typed home the retired
    ``AssemblyReferenceGenome``'s optional ``background`` had, with the requiredness this
    class has always had.

    An ``ExperimentReference`` holds its reference as ``ReferenceGenome |
    StrainReferenceGenome``, so the background survives serialization in every
    experiment family without a narrowed clone of the pair: measured on pydantic
    2.12.3, a subclass in a base-or-subclass union dumps its own fields and revalidates
    to the subclass, because the base forbids extras. The record stores it once per
    reference (the LMDB interns the whole reference; the graph writes it on the
    ``genome`` and ``experiment reference`` nodes).
    """

    background: StrainBackground | EukaryoticStrainBackground

    @model_validator(mode="after")
    def _check_background_agrees(self) -> "StrainReferenceGenome":
        """The background names the same strain, assembly and ploidy as the reference."""
        if self.background.name != self.strain:
            raise ValueError(
                f"background name {self.background.name!r} != strain {self.strain!r}"
            )
        if self.background.assembly_set != self.assembly_set:
            raise ValueError(
                f"background pins assembly set {self.background.assembly_set!r} != "
                f"{self.assembly_set!r}"
            )
        if (
            isinstance(self.background, EukaryoticStrainBackground)
            and self.background.ploidy != self.ploidy
        ):
            raise ValueError(
                f"background ploidy {self.background.ploidy!r} != ploidy "
                f"{self.ploidy!r}"
            )
        return self


class GeneAdditionPerturbation(
    HashableProvenanceGapMixin, PresenceAbsencePerturbation, ModelStrict
):
    """Gain-of-function: a gene ADDED to the strain (heterologous expression or an
    extra native copy), carried on a plasmid or integrated at a chromosomal locus.

    Unlike the loss-of-function perturbations, an added gene may be HETEROLOGOUS
    (crtYB/crtI from *Xanthophyllomyces dendrorhous*; CYP76AD1/DOD from plants) and so
    has NO S. cerevisiae systematic name -- ``systematic_gene_name`` then carries the
    heterologous gene symbol and the native-name validator is relaxed for this class.
    For an extra NATIVE copy (Ozaydin BTS1) ``systematic_gene_name`` is the real
    systematic name and ``is_heterologous`` is False.

    ``placement`` is the material of the addition: which contig the DNA came from, by
    its sha256 and an ``ArtifactRef`` that pins the same bytes, which feature of that
    contig the added gene is, where in the host it landed, and which contig-relative
    variants it carries. It is REQUIRED with no default and gap-able (the shape
    ``Media.name`` and ``HeterologousPathwayPerturbation.source_organism`` use), so a
    loader states the pointer or a typed ``ProvenanceGap`` naming its reason and where
    it looked. It replaces the former ``plasmid_contig_id`` and ``locus_tag``, two free
    strings into a store that did not exist which were ``None`` in 26 of 26 served
    stores: a typed absence is countable
    (``torchcell.verification.construct_placement``) and a silent one is not.

    ``localization`` is the two-member ``Localization`` vocabulary, since the replicon's
    identity is a property of the CONTIG rather than of the gene riding on it, and
    ``replicon_statement`` keeps the source's own words (``"episomal 2 micron"``, ``"low
    copy CEN plasmid"``) verbatim for the records that have no deposited construct.
    ``variant`` stays the source's verbatim statement; the same allele as a coordinate
    is a ``ConstructVariantCall`` on the placement, and the two are kept side by side so
    a disagreement between them stays visible.

    Embeddings are constructed downstream from the referenced sequence, never baked
    here. Design: ``[[torchcell.datamodels.gene-addition-perturbation-design]]``.
    """

    description: str = "Gene addition (heterologous expression or extra native copy)"
    perturbation_type: Literal["gene_addition"] = "gene_addition"
    state: str = "present"
    mechanism_so_id: str = "SO:0000667"
    mechanism_so_name: str = "insertion"
    provenance: str = "engineered"
    source_organism: str = Field(
        description="organism the added gene is from, e.g. 'Xanthophyllomyces dendrorhous'"
    )
    is_heterologous: bool = Field(
        description="True if the gene is non-native to S. cerevisiae"
    )
    localization: Localization = Field(
        description="whether the added DNA sits in a chromosome or on its own replicon"
    )
    replicon_statement: str | None = Field(
        default=None,
        description="the source's own words for the replicon, verbatim (e.g. 'episomal "
        "2 micron plasmid', 'low-copy-number plasmid'), kept for the records with no "
        "deposited construct, where the contig cannot carry the replicon's identity",
    )
    construct_name: str | None = Field(
        default=None,
        description="plasmid/cassette name, e.g. 'YB/I/BTS1', 'Btx-cassette'",
    )
    integration_locus: str | None = Field(
        default=None,
        description="chromosomal integration site (integration only), e.g. 'XII-5'",
    )
    placement: ConstructPlacement | None = Field(
        description="the construct contig, the feature on it, the host site and the "
        "contig-relative variants; None ONLY with a ProvenanceGap(field='placement') "
        "naming why no construct sequence is available and where the loader looked"
    )
    variant: str | None = Field(
        default=None,
        description="expressed variant, e.g. 'K229L' for a feedback-resistant allele, "
        "verbatim as the source writes it; the same allele as a contig coordinate is a "
        "ConstructVariantCall on `placement`",
    )

    @field_validator("systematic_gene_name", mode="after")
    @classmethod
    def validate_sys_gene_name(cls, v: str) -> str:
        """Relax the native-name validator: an added gene may be heterologous (no yeast
        systematic name), so accept any non-empty identifier.
        """
        if not v:
            raise ValueError("systematic_gene_name must be non-empty")
        return v

    @model_validator(mode="after")
    def _placement_stated_or_gapped(self) -> "GeneAdditionPerturbation":
        """``placement`` is stated or a typed gap; never a silent ``None``.

        The mixin enforces the converse (a gapped field must be ``None``), so the two
        together are what make "no construct sequence" a counted statement rather than
        an absence indistinguishable from a sequence-backed record.
        """
        _require_value_or_gap(self, ("placement",))
        return self


class NaturalGeneAbsencePerturbation(PresenceAbsencePerturbation, ModelStrict):
    """A reference (core) gene ABSENT in a natural isolate (Caudal core-loss).

    The NATURAL counterpart of an engineered deletion: same AXIS-1 ``state="absent"``
    and SO ``deletion`` mechanism, but ``provenance="natural"``. Replaces the former
    mis-use of ``CopyNumberVariantPerturbation`` (copy_number 0) for absence -- CNV is
    now reserved for dosage of a PRESENT gene. The gene id may be a pangenome/accessory
    id, so the native-name validator is relaxed (as for ``GeneAddition``). Sequence, when
    known, is an off-graph ``ArtifactRef`` (``sequence_ref``), never inlined.
    """

    description: str = "Natural absence of a reference gene in an isolate vs S288C"
    perturbation_type: Literal["natural_gene_absence"] = "natural_gene_absence"
    state: str = "absent"
    mechanism_so_id: str = "SO:0000159"
    mechanism_so_name: str = "deletion"
    provenance: str = "natural"
    strain_id: str = Field(description="isolate id whose genome lacks this gene")
    pangenome_orf_id: str | None = Field(
        default=None, description="pangenome ORF id, when the absence is tracked there"
    )
    sequence_source: str | None = Field(
        default=None,
        description="off-graph store key / citation for the reference gene",
    )
    sequence_ref: ArtifactRef | None = Field(
        default=None,
        description="sha256-pinned ArtifactRef to the reference gene sequence in an "
        "artifact tier (file + member); None when no store holds it",
    )

    @field_validator("systematic_gene_name", mode="after")
    @classmethod
    def validate_sys_gene_name(cls, v: str) -> str:
        """Relax: an accessory/pangenome ORF has no yeast systematic name."""
        if not v:
            raise ValueError("systematic_gene_name must be non-empty")
        return v


class NaturalGenePresencePerturbation(PresenceAbsencePerturbation, ModelStrict):
    """A non-reference (accessory) gene PRESENT in a natural isolate (Caudal accessory).

    The NATURAL counterpart of an engineered gene addition: AXIS-1 ``state="present"``
    with SO ``insertion`` mechanism and ``provenance="natural"``. Replaces the former
    mis-use of ``CopyNumberVariantPerturbation`` for accessory-presence -- CNV is now
    reserved for dosage of a PRESENT gene. ``copy_number`` records how many copies are
    present (default 1.0); ``origin`` annotates the accessory ORF's provenance with the
    field's vocabulary (``ancestral | introgression | hgt``). The native-name validator
    is relaxed; sequence is an off-graph pointer, never inlined.
    """

    description: str = "Natural presence of an accessory gene in an isolate vs S288C"
    perturbation_type: Literal["natural_gene_presence"] = "natural_gene_presence"
    state: str = "present"
    mechanism_so_id: str = "SO:0000667"
    mechanism_so_name: str = "insertion"
    provenance: str = "natural"
    strain_id: str = Field(description="isolate id whose genome carries this gene")
    copy_number: float = Field(
        default=1.0,
        description="copies of the accessory gene present (haploid basis; > 0)",
    )
    pangenome_orf_id: str | None = Field(
        default=None,
        description="pangenome ORF id for the accessory ORF, e.g. 'EC1118_1F14_0012g'",
    )

    @field_validator("copy_number", mode="after")
    @classmethod
    def validate_copy_number_positive(cls, v: float) -> float:
        """M2: this leaf means the gene IS present, so ``copy_number > 0`` (absence is
        ``NaturalGeneAbsencePerturbation``, never copy_number=0).
        """
        if v <= 0:
            raise ValueError(
                "copy_number must be > 0 for a PRESENT accessory gene "
                "(absence is NaturalGeneAbsencePerturbation)"
            )
        return v

    origin: str | None = Field(
        default=None,
        description="accessory-ORF provenance: 'ancestral' | 'introgression' | 'hgt'",
    )
    sequence_source: str | None = Field(
        default=None, description="off-graph store key / citation for the ORF sequence"
    )
    sequence_ref: ArtifactRef | None = Field(
        default=None,
        description="sha256-pinned ArtifactRef to the ORF sequence in an artifact tier "
        "(file + member); None when no store holds it",
    )

    @field_validator("systematic_gene_name", mode="after")
    @classmethod
    def validate_sys_gene_name(cls, v: str) -> str:
        """Relax: an accessory/pangenome ORF has no yeast systematic name."""
        if not v:
            raise ValueError("systematic_gene_name must be non-empty")
        return v


class SequenceVariantPerturbation(SequencePerturbation, ModelStrict):
    """SNP/indel-level allelic variation: a native gene whose sequence in this strain
    differs from the S288C reference, captured via an off-graph pointer.

    NATURAL-variation type (contrast the ENGINEERED perturbations, which carry a marker /
    construct / donor organism). Distinct from ``AllelePerturbation`` (a prose amino-acid-
    substitution description): this points at the strain's ACTUAL variant allele. The base
    systematic-name validator applies -- these are real S. cerevisiae reference genes
    (``YAL001C`` ...). The sequence is NEVER inlined: ``sequence_source`` + ``strain_id`` +
    ``sequence_ref`` identify the record in the off-graph gene-keyed store (an
    ``ArtifactRef``, dereferenced at load and verified by its sha256), mirroring the ``GeneAddition`` pointer pattern.

    Naming follows population-genomics usage (sequence variant = SNP + indel), NOT the
    phylogenetic "gene gain/loss" vocabulary (which asserts a lineage polarity a pairwise
    reference comparison cannot). Together with ``CopyNumberVariantPerturbation`` this lets
    a NATURAL ISOLATE be modeled as a perturbation set off S288C (~4,500 sequence variants
    per isolate). Design: ``[[torchcell.datasets.scerevisiae.caudal2024]]``.
    """

    description: str = (
        "Sequence variant (SNP/indel) of a native gene vs the S288C reference; "
        "sequence by off-graph pointer"
    )
    perturbation_type: Literal["sequence_variant"] = "sequence_variant"
    gene_namespace: GeneIdNamespace = Field(
        default=SGD_S288C_NAMESPACE,
        description="the host genome; S288C by default because this leaf's name validator pins the S288C systematic form",
    )
    provenance: str = "natural"
    mechanism_so_id: str = "SO:0001483"
    mechanism_so_name: str = "SNV"
    strain_id: str = Field(
        description="isolate id whose allele this is, e.g. 'AAB' | 'SACE_YAU'"
    )
    sequence_source: str | None = Field(
        default=None,
        description=(
            "off-graph gene-keyed store key / citation, e.g. "
            "'peterGenomeEvolution10112018'; None until the store lands"
        ),
    )
    sequence_ref: ArtifactRef | None = Field(
        default=None,
        description=(
            "sha256-pinned ArtifactRef to the variant allele in an artifact tier, e.g. "
            "tc://genomes/peter2018_1011_assemblies/<tarball>#<gene>.fasta#<token>; "
            "None until a store holds it"
        ),
    )


# --------------------------------------------------------------------------- #
# begin #987 / #988: the natural-isolate genotype of the Peter 2018 panel.
# A natural loss-of-function call (a sibling of SequenceVariantPerturbation
# under SequencePerturbation) and the isolate descriptor ``Genotype`` carries
# beside its perturbations (ploidy, genome zygosity, aneuploidy, manipulation).
# Built for every natural-isolate loader by
# ``torchcell.datasets.scerevisiae.peter2018_genotype``.
# --------------------------------------------------------------------------- #
class NaturalLossOfFunctionCause(StrEnum):
    """Which Peter 2018 release matrix called an isolate's allele a loss of function.

    Each member names one matrix as the release describes it (the host's
    ``README.txt``, sha256 ``f48e32771b44d38e88b9c8833f6f47e1a30eb6634ffccf55be42b117dd24f025``):

    - ``nonsense_or_sift``: a 1 in ``1011LossOfFunction.xls.gz``, "loss of function
      predicted for all genes in the 1011 dataset (nonsense mutation + SIFT
      predictions)". The release folds the two predictions into one bit and does not
      say which applied, so it is one member.
    - ``homozygous_frameshift``: a 1 in ``genesMatrix_Frameshift.tab.gz``, "for each
      isolate, the presence or absence (indicated by 1 or 0, respectively) of
      homozygous frameshift is reported in each gene, based on the number of bases
      affected by indels."

    A gene called by both matrices carries two perturbations, one per call.
    """

    nonsense_or_sift = "nonsense_or_sift"
    homozygous_frameshift = "homozygous_frameshift"


class NaturalLossOfFunctionPerturbation(SequencePerturbation, ModelStrict):
    """One released loss-of-function call on a natural isolate's gene, as released.

    NATURAL-variation leaf, a SIBLING of ``SequenceVariantPerturbation`` under
    ``SequencePerturbation`` (AXIS 3, the allelic axis), not a child of it: a call is a
    statement a release matrix makes about the isolate's gene, not an allele, so it is
    never counted as a variant. It is stored whatever any other file says about the same
    gene; nothing is looked up to admit, drop or annotate it.

    One perturbation per released call: ``cause`` names the matrix and ``call_ref`` pins
    its bytes, and the row is keyed as that matrix keys it. ``release_code`` is the
    row's pangenome ORF number (``CODE``), ``release_name`` the loss-of-function
    matrix's ``NAME`` (the frameshift matrix has no such column), ``release_gene_name``
    the row's ``Gene`` and ``release_span`` its ``CH``/``START``/``STOP`` on the
    reference the release was called against. ``systematic_gene_name`` is the gene key
    the release gives the row: ``NAME`` for a loss-of-function row, the pangenome ORF
    name the release gives the code for a coded frameshift row, and ``Gene`` verbatim
    for a frameshift row released without a code (a standard name on some rows, so the
    yeast systematic-name pattern is not enforced here). ``perturbed_gene_name`` is the
    same key.

    The SO mechanism is ``loss_of_function_variant`` (SO:0002054, "A sequence variant
    whereby the gene product has diminished or abolished function.").
    """

    description: str = (
        "Natural predicted loss of function of a gene in an isolate, as one released "
        "matrix calls it"
    )
    perturbation_type: Literal["natural_loss_of_function"] = "natural_loss_of_function"
    provenance: str = "natural"
    mechanism_so_id: str = "SO:0002054"
    mechanism_so_name: str = "loss_of_function_variant"
    strain_id: str = Field(description="isolate id whose gene is called, e.g. 'AAB'")
    cause: NaturalLossOfFunctionCause = Field(
        description="the release matrix that made the call"
    )
    call_ref: ArtifactRef = Field(
        description="the sha256-pinned release matrix the call is read from"
    )
    release_code: int | None = Field(
        description="the row's pangenome ORF number (CODE); None for a frameshift row "
        "the release gives no code"
    )
    release_name: str | None = Field(
        description="the loss-of-function matrix's NAME, verbatim; None for a "
        "frameshift row (that matrix has no NAME column)"
    )
    release_gene_name: str = Field(description="the row's Gene, verbatim")
    release_span: GenomicSpan = Field(
        description="the row's coordinates (CH, START, STOP) on the reference the "
        "release was called against"
    )

    @field_validator("systematic_gene_name", mode="after")
    @classmethod
    def validate_sys_gene_name(cls, v: str) -> str:
        """Relax: the release's key, which is a standard name on some frameshift rows."""
        if not v:
            raise ValueError("systematic_gene_name must be non-empty")
        return v

    @model_validator(mode="after")
    def _check_call(self) -> "NaturalLossOfFunctionPerturbation":
        """A natural call, keyed the way its matrix keys its rows."""
        if self.provenance != "natural":
            raise ValueError("a natural loss-of-function call has provenance 'natural'")
        if self.perturbed_gene_name != self.systematic_gene_name:
            raise ValueError("perturbed_gene_name is the release's gene key")
        if self.cause is NaturalLossOfFunctionCause.nonsense_or_sift:
            if self.release_code is None or self.release_name is None:
                raise ValueError(
                    "a loss-of-function matrix row carries its CODE and NAME"
                )
            if self.systematic_gene_name != self.release_name:
                raise ValueError("a loss-of-function call is keyed by the row's NAME")
            return self
        if self.release_name is not None:
            raise ValueError("the frameshift matrix has no NAME column")
        if self.release_code is None and (
            self.systematic_gene_name != self.release_gene_name
        ):
            raise ValueError(
                "a frameshift row without a code is keyed by its Gene, verbatim"
            )
        return self


class GenomeZygosity(StrEnum):
    """A natural isolate's genome-wide zygosity, as Peter 2018 Table S1 classes it.

    Distinct from ``Zygosity`` (how many chromosome copies of a BACKGROUND carry one
    allele): this is a property of the whole genome, whether it carries heterozygous
    sites, written in Table S1's own two words.
    """

    homozygous = "homozygous"
    heterozygous = "heterozygous"


class IsolateManipulation(StrEnum):
    """A genetic manipulation a natural isolate's own annotation marks.

    - ``ho_deletion``: Peter 2018 Table S1 reads 'yes' in 'HO deletion' ("124 were
      non-natural haploid with the HO gene deleted"). The deletion itself is a
      ``DeletionPerturbation`` of HO (YDL227C) on the genotype.
    """

    ho_deletion = "ho_deletion"


class ChromosomeCopyChange(ModelStrict):
    """One aberrant chromosome of a whole-chromosome aneuploidy annotation.

    Peter 2018 Table S1 writes aneuploidy as "aneu;+/-X*Y" "with +/- the gain or loss
    of chromosome, X the number of supernumerary copies and Y the concerned
    chromosome"; ``aneu;+1*9;`` is one extra copy of chromosome IX over the isolate's
    basal ploidy.
    """

    chromosome: int = Field(ge=1, le=16, description="chromosome number, 1 to 16")
    change: int = Field(
        description="signed copies gained (+) or lost (-) relative to the basal ploidy"
    )

    @field_validator("change", mode="after")
    @classmethod
    def _nonzero(cls, v: int) -> int:
        """A copy change of zero is not an aneuploidy."""
        if v == 0:
            raise ValueError("a chromosome copy change cannot be 0")
        return v


class NaturalIsolateDescriptor(HashableProvenanceGapMixin):
    """What a natural isolate's own annotation says about its whole genome.

    Carried on ``Genotype.natural_isolate`` beside the gene-keyed perturbations, because
    none of it is gene-keyed: the basal ploidy (1n to 5n), the genome-wide zygosity,
    the whole-chromosome copy changes, and whether the isolate was genetically
    manipulated before sequencing. Read from one row of Peter 2018 Supplementary Table 1
    (``annotation_ref``), so every loader on the 1,011-genome panel describes an isolate
    identically.

    Every element is the table's value or a typed gap, never a guess:

    - ``ploidy`` is ``None`` only with a gap (the one isolate Table S1 writes ``Xn``).
    - ``chromosome_copy_changes`` is ``[]`` for a euploid isolate and ``None`` only with
      a gap (an empty 'Aneuploidies' cell).
    - ``genetic_manipulation`` is ``ho_deletion`` where Table S1 marks one; otherwise it
      is ``None`` with a gap, because the paper also says "the 93 external isolates were
      genetically manipulated and made homozygous before sequencing" and Table S1 does
      not mark which isolates those are.

    These are the isolate's genome as SEQUENCED. For a manipulated isolate the paper
    says the ploidy is not the natural one ("217 strains were genetically manipulated
    and no longer in their natural ploidy states").
    """

    isolate: str = Field(description="the isolate's standardized name, e.g. 'AAB'")
    annotation_ref: ArtifactRef = Field(
        description="the sha256-pinned workbook holding the isolate's annotation row "
        "(member: the sheet)"
    )
    genetic_manipulation: IsolateManipulation | None = Field(
        description="a manipulation the annotation marks; None only with a gap"
    )
    ploidy: int | None = Field(
        ge=1, description="basal ploidy as annotated; None only with a gap"
    )
    zygosity: GenomeZygosity = Field(description="genome-wide zygosity as annotated")
    chromosome_copy_changes: list[ChromosomeCopyChange] | None = Field(
        description="whole-chromosome gains and losses, [] for a euploid isolate; None "
        "only with a gap"
    )

    @model_validator(mode="after")
    def _sourced_or_gapped(self) -> "NaturalIsolateDescriptor":
        """Each optional element is set or gapped, and the copy changes are canonical."""
        gapped = self.gapped_fields()
        for name in ("genetic_manipulation", "ploidy", "chromosome_copy_changes"):
            if getattr(self, name) is None and name not in gapped:
                raise ValueError(
                    f"NaturalIsolateDescriptor.{name} is None and carries no "
                    "ProvenanceGap"
                )
        changes = self.chromosome_copy_changes or []
        chromosomes = [c.chromosome for c in changes]
        if len(set(chromosomes)) != len(chromosomes):
            raise ValueError("a chromosome appears twice in chromosome_copy_changes")
        return self


# --------------------------------------------------------------------------- #
# end #987 / #988
# --------------------------------------------------------------------------- #


class CopyNumberVariantPerturbation(GenePerturbation, ModelStrict):
    """Copy-number variation (CNV) of a PRESENT pangenome ORF relative to S288C.

    NATURAL-variation, DOSAGE axis: records the copy number of a gene that IS present
    (amplification / reduction), NOT its absence. ``copy_number`` is strictly ``> 0``
    (M2 canonical form -- absence has exactly ONE encoding, the presence/absence
    ``NaturalGeneAbsencePerturbation`` leaf; "you don't copy from zero"). Presence of an
    accessory ORF is likewise the presence/absence ``NaturalGenePresencePerturbation``
    leaf, not a CNV. This leaf is for a genuine dosage difference:

      - AMPLIFICATION -> ``copy_number`` > ``reference_copy_number``;
      - REDUCTION (still present) -> ``reference_copy_number`` > ``copy_number`` > 0.

    Contrast the ENGINEERED ``EngineeredCopyNumberPerturbation`` (same dosage axis, lab
    origin). ``origin`` annotates an accessory ORF's provenance with the field's
    mechanism vocabulary (``ancestral | introgression | hgt``). For a non-reference ORF
    the sequence is an off-graph pointer, never inlined.

    ``systematic_gene_name`` carries the S288C systematic name for a reference ORF, else the
    pangenome ORF id -- so the native-name validator is relaxed (like ``GeneAddition``).
    Design: ``[[torchcell.datasets.scerevisiae.caudal2024]]``.
    """

    description: str = (
        "Copy-number variation (incl. presence/absence) of a pangenome ORF vs S288C"
    )
    perturbation_type: Literal["copy_number_variant"] = "copy_number_variant"
    provenance: str = "natural"
    mechanism_so_id: str = "SO:0001019"
    mechanism_so_name: str = "copy_number_variation"
    copy_number: float = Field(
        description="ORF copy number in this isolate (haploid basis; non-integer allowed; strictly > 0)"
    )
    reference_copy_number: float = Field(
        default=1.0,
        description="copy number in S288C R64 (1 for a core ORF; 0 for a non-reference/accessory ORF)",
    )

    @field_validator("copy_number", mode="after")
    @classmethod
    def validate_copy_number_positive(cls, v: float) -> float:
        """M2: CNV encodes DOSAGE of a present gene, never absence -- ``copy_number > 0``.

        Absence has one canonical encoding (``NaturalGeneAbsencePerturbation``); a CNV at
        0 copies would be a second, forbidden encoding of the same state.
        """
        if v <= 0:
            raise ValueError(
                "copy_number must be > 0 (CNV is dosage of a PRESENT gene; absence is "
                "NaturalGeneAbsencePerturbation, not copy_number=0)"
            )
        return v

    strain_id: str = Field(description="isolate id, e.g. 'AAB'")
    pangenome_orf_id: str | None = Field(
        default=None,
        description="pangenome ORF id for a non-reference ORF, e.g. 'EC1118_1F14_0012g'",
    )
    origin: str | None = Field(
        default=None,
        description="accessory-ORF provenance: 'ancestral' | 'introgression' | 'hgt' (None if core/unknown)",
    )
    sequence_source: str | None = Field(
        default=None, description="off-graph store key / citation for the ORF sequence"
    )
    sequence_ref: ArtifactRef | None = Field(
        default=None,
        description="sha256-pinned ArtifactRef to the ORF sequence in an artifact tier "
        "(file + member); None when no store holds it",
    )

    @field_validator("systematic_gene_name", mode="after")
    @classmethod
    def validate_sys_gene_name(cls, v: str) -> str:
        """Relax: a non-reference accessory ORF has a pangenome id, not a yeast
        systematic name, so accept any non-empty identifier.
        """
        if not v:
            raise ValueError("systematic_gene_name must be non-empty")
        return v

    @field_validator("mechanism_so_id", mode="after")
    @classmethod
    def validate_mechanism_so_id(cls, v: str) -> str:
        """Mechanism SO id is well-formed."""
        return _validate_so_id(v)


class EngineeredCopyNumberPerturbation(GenePerturbation, ModelStrict):
    """An ENGINEERED copy-number/dosage change of a PRESENT native gene.

    The engineered counterpart of the natural ``CopyNumberVariantPerturbation``: same
    dosage axis and SO ``copy_number_variation`` mechanism, but ``provenance="engineered"``
    and referring to a REAL S288C reference gene (the base systematic-name validator
    applies -- NOT relaxed, these are not pangenome ORFs). It hangs directly off
    ``GenePerturbation`` in parallel with the natural CNV leaf (the dosage axis has no
    intermediate ABC; mirroring the existing pattern keeps the hierarchy symmetric and
    reparents nothing).

    Motivating case -- HIP/HOP chemogenomics (Hoepfner/FitDb/Lee) in a DIPLOID: a HIP
    HETEROZYGOUS deletion drops one autosomal gene from 2 -> 1 copies, i.e.
    ``EngineeredCopyNumberPerturbation(copy_number=1, reference_copy_number=2, marker="KanMX")``.
    (A HOP HOMOZYGOUS deletion is total absence and stays a ``DeletionPerturbation``.)
    ``reference_copy_number`` is the copies in the reference (= ``ReferenceGenome.ploidy``
    for an autosomal gene); ``marker`` is the optional selection cassette on the affected
    allele. The gene remains PRESENT, so ``state="present"``.
    """

    description: str = "Engineered copy-number/dosage change of a present native gene"
    perturbation_type: Literal["engineered_copy_number"] = "engineered_copy_number"
    gene_namespace: GeneIdNamespace = Field(
        default=SGD_S288C_NAMESPACE,
        description="the host genome; S288C by default because this leaf's name validator pins the S288C systematic form",
    )
    provenance: str = "engineered"
    state: str = "present"
    mechanism_so_id: str = "SO:0001019"
    mechanism_so_name: str = "copy_number_variation"
    copy_number: float = Field(
        description="engineered target copies of the gene, e.g. 1 for a heterozygous deletion"
    )
    reference_copy_number: float = Field(
        description="copies in the reference (= ploidy for an autosomal gene, e.g. 2 in a diploid)"
    )
    marker: str | None = Field(
        default=None,
        description="selection marker on the affected allele, e.g. 'KanMX' (None if unmarked)",
    )

    @field_validator("mechanism_so_id", mode="after")
    @classmethod
    def validate_mechanism_so_id(cls, v: str) -> str:
        """Mechanism SO id is well-formed."""
        return _validate_so_id(v)

    @field_validator("copy_number", mode="after")
    @classmethod
    def validate_copy_number_positive(cls, v: float) -> float:
        """M2: dosage of a PRESENT gene -- ``copy_number > 0`` (0 copies is a total
        knockout, i.e. a ``DeletionPerturbation`` absence, not a CNV).
        """
        if v <= 0:
            raise ValueError(
                "copy_number must be > 0 (0 copies is total absence = "
                "DeletionPerturbation, not an engineered CNV)"
            )
        return v


class ChromosomeCopyChangeCallPerturbation(GenePerturbation, ModelStrict):
    """A whole-chromosome gain or loss CALLED on one strain's genome (dosage axis).

    The dosage axis held only gene-keyed leaves: ``CopyNumberVariantPerturbation`` and
    ``EngineeredCopyNumberPerturbation`` each change the copies of ONE named gene. A
    release can instead call a whole chromosome gained or lost in a lab strain, with no
    gene list: Duveau 2021 Supplementary File 2 lists three ``ANEUPLOIDY`` rows
    (``TYPE`` ``DUPLICATION``) among its EMS mutants' mutations, and the paper says
    "two were found to have an extra copy of chromosome I and one was found to have an
    extra copy of chromosome V". Writing one gene-keyed leaf per gene of the chromosome
    would need the annotation to decide what the record holds, which a loader never
    consults, so the event is ONE perturbation keyed on the chromosome.

    ``NaturalIsolateDescriptor.chromosome_copy_changes`` states the same fact for a
    natural isolate's whole-genome annotation, beside a basal ploidy, a zygosity and an
    annotation row that a lab strain's mutation list does not carry; the copy change
    itself is that block's ``ChromosomeCopyChange``, composed here unchanged, so the two
    cannot disagree on what a gain is.

    ``systematic_gene_name`` is the derived event id
    ``<reference_sequence>:gain_<n>`` or ``<reference_sequence>:loss_<n>`` (e.g.
    ``chr01:gain_1``), checked here against the leaf's own chromosome and copy change so
    it cannot drift from them, and checked to be no host gene identifier: the event is
    in no single gene. The direction and size are in the id because a genotype's content
    identity is its sorted identifiers, and a gain and a loss of one chromosome are
    different genotypes. ``perturbed_gene_name`` and ``released_designation`` keep
    the release's own identifier cell verbatim (``chr01_1_230218``), and
    ``type_statement`` its class and type cells. The mechanism is SO:0000550
    ``aneuploid_chromosome``, "A chromosome structural variation whereby either a
    chromosome exists in addition to the normal chromosome complement or is lacking."
    """

    description: str = "Called whole-chromosome copy change (aneuploidy) of a strain"
    perturbation_type: Literal["chromosome_copy_change_call"] = (
        "chromosome_copy_change_call"
    )
    provenance: str = "natural"
    mechanism_so_id: str = "SO:0000550"
    mechanism_so_name: str = "aneuploid_chromosome"
    reference_sequence: str = Field(
        description="the chromosome as the release names it, verbatim (e.g. 'chr01')"
    )
    copy_change: ChromosomeCopyChange = Field(
        description="the chromosome number and the signed copies gained or lost"
    )
    type_statement: str = Field(
        description="the release's own class / type cells, verbatim (e.g. "
        "'ANEUPLOIDY; DUPLICATION')"
    )
    released_designation: str = Field(
        description="the release's identifier cell for the event, verbatim (e.g. "
        "'chr01_1_230218')"
    )

    @field_validator("systematic_gene_name", mode="after")
    @classmethod
    def validate_sys_gene_name(cls, v: str) -> str:
        """An event id, never a host gene identifier (the event is in no gene)."""
        if _namespace_of_identifier(v) is not None:
            raise ValueError(
                f"{v!r} is a gene identifier of a host namespace; a chromosome copy "
                "change is keyed on its chromosome"
            )
        return v

    @field_validator("mechanism_so_id", mode="after")
    @classmethod
    def validate_mechanism_so_id(cls, v: str) -> str:
        """Mechanism SO id is well-formed."""
        return _validate_so_id(v)

    @model_validator(mode="after")
    def _keyed_on_its_event(self) -> "ChromosomeCopyChangeCallPerturbation":
        """The key is the event's own id; the statements are not blank."""
        expected = self.event_id(self.reference_sequence, self.copy_change)
        if self.systematic_gene_name != expected:
            raise ValueError(
                f"systematic_gene_name {self.systematic_gene_name!r} does not name "
                f"this event ({expected!r})"
            )
        if not self.type_statement.strip():
            raise ValueError(
                "ChromosomeCopyChangeCallPerturbation needs a type_statement"
            )
        if not self.released_designation.strip():
            raise ValueError(
                "ChromosomeCopyChangeCallPerturbation needs a released_designation"
            )
        return self

    @classmethod
    def event_id(cls, reference_sequence: str, change: ChromosomeCopyChange) -> str:
        """The id an event determines, so a loader never spells one by hand."""
        if not reference_sequence.strip():
            raise ValueError("a chromosome copy change needs its reference_sequence")
        direction = "gain" if change.change > 0 else "loss"
        return f"{reference_sequence}:{direction}_{abs(change.change)}"


# --------------------------------------------------------------------------- #
# AXIS 4 -- expression modulation. Engineered modulation of a gene's EXPRESSION
# level while it stays PRESENT, sequence-unedited, and copy-number-unchanged --
# effected in TRANS by a dead-Cas guide-directed effector (CRISPRi/CRISPRa). It
# fits none of axes 1-3 (not presence/absence, not DNA dosage, not a sequence
# allele), so it is its own axis. The leaf is indexed by the TARGET gene; the
# guide + effector material lives in the shared ``crispr`` construct.
# --------------------------------------------------------------------------- #
class ExpressionModulationPerturbation(GenePerturbation, ModelStrict):
    """AXIS 4 (ABC) -- engineered expression modulation of a present gene.

    The gene remains PRESENT (``state="present"``), its DNA copy number is unchanged, and its
    sequence is unedited; only expression OUTPUT changes, driven in trans by an inserted
    dead-Cas guide-directed effector. Mechanism is the guide itself (SO:0001998 ``sgRNA``).
    Concrete children set ``expression_direction`` (increased=activation, decreased=
    interference). This ABC is never instantiated directly. Design:
    ``[[plan.torchcell-crispr-expression-perturbation.2026.07.12]]``.
    """

    state: str = "present"
    provenance: str = "engineered"
    mechanism_so_id: str = "SO:0001998"
    mechanism_so_name: str = "sgRNA"
    expression_direction: str
    crispr: CrisprConstruct = Field(
        description="the guide + dead-Cas effector introduced to modulate expression"
    )

    @field_validator("mechanism_so_id", mode="after")
    @classmethod
    def validate_mechanism_so_id(cls, v: str) -> str:
        """Mechanism SO id is well-formed."""
        return _validate_so_id(v)

    @field_validator("expression_direction", mode="after")
    @classmethod
    def validate_expression_direction(cls, v: str) -> str:
        """Direction is increased (activation) or decreased (interference)."""
        if v not in {"increased", "decreased"}:
            raise ValueError(
                f"expression_direction must be 'increased' or 'decreased', got {v!r}"
            )
        return v


class CrisprActivationPerturbation(ExpressionModulationPerturbation, ModelStrict):
    """CRISPRa -- guide-directed dead-Cas activator INCREASES a present gene's expression.

    Lian 2019 MAGIC uses ``dLbCas12a-VP`` (dead Cas12a fused to an activation domain).
    """

    description: str = "CRISPR activation (increased expression of a present gene)"
    perturbation_type: Literal["crispr_activation"] = "crispr_activation"
    gene_namespace: GeneIdNamespace = Field(
        default=SGD_S288C_NAMESPACE,
        description="the host genome; S288C by default because this leaf's name validator pins the S288C systematic form",
    )
    expression_direction: str = "increased"


class CrisprInterferencePerturbation(ExpressionModulationPerturbation, ModelStrict):
    """CRISPRi -- guide-directed dead-Cas repressor DECREASES a present gene's expression.

    Lian 2019 MAGIC uses ``dSpCas9-RD1152``; Mormino 2022 uses ``dCas9-Mxi1``.
    """

    description: str = "CRISPR interference (decreased expression of a present gene)"
    perturbation_type: Literal["crispr_interference"] = "crispr_interference"
    gene_namespace: GeneIdNamespace = Field(
        default=SGD_S288C_NAMESPACE,
        description="the host genome; S288C by default because this leaf's name validator pins the S288C systematic form",
    )
    expression_direction: str = "decreased"


# --------------------------------------------------------------------------- #
# begin ADDITIVE (Hackett 2020): an inducible synthetic promoter inserted upstream of a
# present yeast gene. The expression axis without CRISPR: the gene stays PRESENT, its
# coding sequence and copy number are unchanged, and a synthetic promoter (with its
# selection marker) is INSERTED between the native promoter and the start codon, so the
# native DNA is displaced rather than removed. The mechanism is therefore SO:0000667
# ``insertion``, not the ``delins`` of ``PromoterReplacementPerturbation``, which
# removes the native promoter. A new leaf and a new member of ``GenePerturbationType``.
# --------------------------------------------------------------------------- #
class InduciblePromoterInsertionPerturbation(
    ExpressionModulationPerturbation, ModelStrict
):
    """A synthetic inducible promoter inserted in front of a present gene's ORF.

    Hackett 2020 (IDEA) places each induced regulator under a beta-estradiol-responsive
    synthetic promoter: a cassette of selection marker plus promoter (``KanMX-Z3EVpr``,
    ``KanMX-Pgal1``, ``URA3::Z3EVpr``) inserted "directly between a target gene's first
    methionine residue and its native promoter to prevent the removal of any genomic
    DNA". The promoter answers a synthetic transcription factor the strain BACKGROUND
    carries (``GEV``, ``ZEV``, ``4ZEV``, ``Z3EV``); that activator is an integrated
    cassette of the ``StrainBackground``, named here in ``responsive_to`` so the edit
    says which activator drives it. The INDUCER and its dose are not here: they are a
    ``SmallMoleculePerturbation`` on the environment (one canonical encoding, as the
    bacterial ``PromoterReplacementPerturbation.is_inducible`` docstring sets out).

    ``expression_direction`` is ``"increased"``: the designed edit is induced
    overexpression, which is the direction under the inducer. The uninduced level can
    sit below the native one (Hackett: "86% of synthetic promoter-driven TF alleles have
    lower expression than native promoter-driven TF alleles"); that is a property of
    the record's environment (no inducer), not of the edit. ``crispr`` is re-declared
    optional and stays ``None``: no guide or Cas effector is involved.
    """

    description: str = (
        "Inducible synthetic promoter inserted upstream of a present gene's start codon"
    )
    perturbation_type: Literal["inducible_promoter_insertion"] = (
        "inducible_promoter_insertion"
    )
    gene_namespace: GeneIdNamespace = Field(
        default=SGD_S288C_NAMESPACE,
        description="the host genome; S288C by default because this leaf's name validator pins the S288C systematic form",
    )
    mechanism_so_id: str = "SO:0000667"
    mechanism_so_name: str = "insertion"
    expression_direction: str = "increased"
    promoter_name: str = Field(
        description="the inserted promoter part, verbatim (e.g. 'Z3EVpr', 'Pgal1', "
        "'4ZEVpr')"
    )
    cassette: str = Field(
        description="the inserted cassette as the source writes it, gene included "
        "(e.g. 'KanMX-Z3EVpr-OPI1', 'URA3::Z3EVpr-HMX1')"
    )
    marker: str = Field(
        description="selection marker the cassette carries, verbatim (e.g. 'KanMX', "
        "'URA3')"
    )
    responsive_to: str = Field(
        description="the synthetic transcription factor of the background that "
        "activates the promoter under the inducer, verbatim (e.g. 'ZEV', 'GEV')"
    )
    native_promoter_retained: bool = Field(
        description="True when the cassette was inserted between the native promoter "
        "and the start codon without removing native DNA (the native promoter is "
        "displaced upstream, not deleted)"
    )
    strain_id: str = Field(
        description="the strain carrying the edit, as the source's strain table names it"
    )
    crispr: CrisprConstruct | None = Field(  # type: ignore[assignment]
        default=None,
        description="no guide-directed machinery is involved in a promoter insertion; "
        "the field is inherited from the expression axis and stays None",
    )

    @model_validator(mode="after")
    def _check_insertion(self) -> "InduciblePromoterInsertionPerturbation":
        """The promoter, cassette, marker and activator are named; no CRISPR payload."""
        for name in (
            "promoter_name",
            "cassette",
            "marker",
            "responsive_to",
            "strain_id",
        ):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} cannot be empty")
        if self.crispr is not None:
            raise ValueError("a promoter insertion carries no CRISPR construct")
        if self.expression_direction != "increased":
            raise ValueError(
                "an inducible promoter insertion is designed for induced "
                "overexpression; expression_direction must be 'increased'"
            )
        return self


# --------------------------------------------------------------------------- #
# end ADDITIVE (Hackett 2020)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Host-neutral perturbation leaves that were written for the bacterial hosts first
# (plan 3a, #731, #749, #792, #799) and took general names in P1 (ontology-unify,
# 2026-10-15). Each is a subclass of the axis leaf its OUTCOME belongs to, so every
# existing filter keeps working: ``issubclass(_, DeletionPerturbation)`` still catches
# a knockout, and the expression axis still holds every modulation. The host is the
# base class's ``gene_namespace``, stated by the loader; none of these leaves defaults
# it, because none of them pins one host's identifier form.
# --------------------------------------------------------------------------- #
class DeletionStrainPerturbation(DeletionPerturbation, ModelStrict):
    """A gene deletion STRAIN: the deletion plus the strain-level facts the source states.

    Serves the catalogued single-deletion rows (the Keio collection and the
    chemical-genomics screens built on it), the Keio-derived deletion pairs and the
    designed deletion strains of the engineered-chassis releases. Same AXIS-1
    ``state="absent"`` and SO ``deletion`` mechanism as the marker-specific yeast
    deletion leaves. ``collection``, ``cassette`` and ``construction`` are each stated
    verbatim when the source states them and are strain discriminators in the same sense
    they are on ``BarcodedKanMxDeletionPerturbation``: two records that delete the same
    gene from different collections are two strains, not two replicates. Unlike that
    leaf it asserts no marker (a Keio strain carries ``FRT-kan-FRT``, a scarless
    deletion none), and unlike ``DeletionPerturbation`` it can state one. Before P1 this
    was ``BacterialDeletionPerturbation``; the host is now ``gene_namespace``.
    """

    description: str = (
        "Gene deletion strain, with its collection, cassette and construction as stated"
    )
    perturbation_type: Literal["deletion_strain"] = "deletion_strain"  # type: ignore[assignment]
    deletion_type: str = "strain"
    gene_namespace: GeneIdNamespace = Field(
        description="the host genome the deletion is written against; required, no "
        "default, because this leaf pins no one host's identifier form"
    )
    collection: str | None = Field(
        default=None,
        description="the physical deletion collection the strain came from, verbatim "
        "(e.g. 'Keio collection'); None when unsourced",
    )
    cassette: str | None = Field(
        default=None,
        description="the exact replacement cassette, verbatim (e.g. 'FRT-kan-FRT'); "
        "None when unsourced",
    )
    construction: StrainConstruction | None = Field(
        default=None, description="accession / lab / batch / plate of this strain"
    )


class TransposonInsertionPerturbation(PresenceAbsencePerturbation, ModelStrict):
    """A transposon insertion that disrupts a gene, as a REALIZED genotype.

    The readout leaf of the transposon / RB-TnSeq rows. It is an AXIS-1 absence --
    the gene's function is gone -- by the mechanism of a ``transgenic_insertion``
    (SO:0001218), which is the honest pairing: the state is what happened to the gene,
    the SO term is what was done to the DNA.

    What makes it realized rather than designed is that the insertion was MAPPED: a
    pooled library is built by random insertion and then sequenced, so each strain's
    barcode and the position its insertion was mapped to are measurements, not a
    design. ``insertion_position`` is 1-based on the replicon of the pinned assembly
    and ``insertion_strand`` the orientation the mapping reported; both are ``None``
    when a study releases only gene-level calls. ``barcode`` is the random tag a
    Bar-seq / RB-TnSeq strain is counted by, which IS its read-out identity in a
    pooled assay.
    """

    description: str = (
        "Transposon insertion disrupting a gene, with its mapped insertion site"
    )
    perturbation_type: Literal["transposon_insertion"] = "transposon_insertion"
    state: str = "absent"
    mechanism_so_id: str = "SO:0001218"
    mechanism_so_name: str = "transgenic_insertion"
    provenance: str = "engineered"
    barcode: str | None = Field(
        default=None,
        description="the random barcode the strain is counted by in a pooled assay; "
        "None when the source released no per-strain tag",
    )
    insertion_position: int | None = Field(
        default=None,
        description="1-based position the insertion was mapped to on the replicon of "
        "the pinned assembly; None when only gene-level calls were released",
    )
    insertion_strand: Literal["+", "-"] | None = Field(
        default=None,
        description="orientation of the inserted element as mapped; None when unreleased",
    )
    transposon: str | None = Field(
        default=None,
        description="the transposon / delivery vector, verbatim (e.g. 'mariner Himar1', "
        "'Tn5'); None when unsourced",
    )
    library_pool: str | None = Field(
        default=None,
        description="the mutant library sub-pool this strain was screened in, when a "
        "study runs several; a pooled measurement is pool-relative, so the pool joins "
        "the strain identity",
    )

    @field_validator("mechanism_so_id", mode="after")
    @classmethod
    def validate_mechanism_so_id(cls, v: str) -> str:
        """Mechanism SO id is well-formed."""
        return _validate_so_id(v)

    @field_validator("insertion_position", mode="after")
    @classmethod
    def _validate_position(cls, v: int | None) -> int | None:
        """A mapped position is 1-based, so it is at least 1."""
        if v is not None and v < 1:
            raise ValueError(f"insertion_position is 1-based, got {v}")
        return v


class PromoterReplacementPerturbation(ExpressionModulationPerturbation, ModelStrict):
    """A gene's native promoter replaced by a characterized promoter part.

    The expression axis without CRISPR: the gene stays PRESENT, its coding sequence is
    unedited and its copy number unchanged, and what changed is the regulatory part
    driving it. The mechanism is therefore neither a plain insertion nor a plain
    deletion but SO:1000032 ``delins`` -- the native promoter removed and the new part
    put in its place -- rather than the ``sgRNA`` term the CRISPR leaves inherit.

    ``expression_direction`` is REQUIRED with no default, because a promoter swap can
    raise or lower expression depending on the part, and defaulting it would assert a
    direction the record did not state. ``crispr`` is re-declared as optional here (the
    axis base requires it for the guide-directed leaves); a promoter replacement
    introduces no guide and no Cas effector, so it is ``None``. The base class is left
    untouched, since widening ITS field would move every served CRISPR loader's closure.
    """

    description: str = "Native promoter replaced by a characterized promoter part"
    perturbation_type: Literal["promoter_replacement"] = "promoter_replacement"
    mechanism_so_id: str = "SO:1000032"
    mechanism_so_name: str = "delins"
    promoter_name: str = Field(
        description="identity of the promoter part installed, verbatim (e.g. 'Ptac', "
        "'P14g', 'ParaBAD')"
    )
    native_promoter: str | None = Field(
        default=None,
        description="the promoter it replaced, verbatim, when the source names it",
    )
    promoter_sequence: str | None = Field(
        default=None,
        description="sequence of the installed part, when released; None otherwise",
    )
    is_inducible: bool = Field(
        default=False,
        description="True when the installed part is inducible rather than "
        "constitutive. The INDUCER and its dose are deliberately not here: they are a "
        "``SmallMoleculePerturbation`` on the environment, carrying the typed "
        "``Compound``, so the molecule joins the shared compound layer and the genome "
        "edit does not restate it (one canonical encoding).",
    )
    crispr: CrisprConstruct | None = Field(  # type: ignore[assignment]
        default=None,
        description="no guide-directed machinery is involved in a promoter swap; the "
        "field is inherited from the expression axis and stays None",
    )


class HeterologousPathwayPerturbation(GeneAdditionPerturbation, ModelStrict):
    """One heterologous gene of an expressed pathway, with its cassette and copy context.

    The engineered-chassis production rows. It inherits the gene-addition axis whole
    (``state="present"``, SO ``insertion``, the relaxed name validator a heterologous
    gene needs since it has no host locus tag) and adds the two things a production
    record cannot be read without: WHICH pathway the gene belongs to, so the genes of
    one pathway are recoverable as a set rather than as unrelated additions, and the
    copy context of the cassette carrying it.

    ``gene_namespace`` names the HOST genome the construct was built in, not the
    namespace of ``systematic_gene_name`` (which is typically a heterologous gene
    symbol), as it does on every leaf since P1; it is cross-checked only when the
    identifier IS a host identifier, which it legitimately is for an extra copy of a
    NATIVE gene in the same pathway. No default: the loader states the host.

    ``source_organism`` is stated or a typed ``ProvenanceGap`` (#915). A production
    paper can name a pathway part by its token alone (Menasalvas 2025's pIY670 writes
    ``mvaS``, ``mvaE``, ``MKmm``, ``PMDHKQ`` and ``aphA`` and never says which organism
    each came from), and the leaf previously forced a sentinel string such as
    ``"unreported"`` into the field, which reads as an organism name. The field stays
    required with no default, as ``Media.name`` does: ``None`` only beside a gap naming
    ``source_organism``, its reason and where the source was searched. The widening is
    on this leaf alone, as ``PromoterReplacementPerturbation`` re-declares ``crispr``:
    the yeast ``GeneAdditionPerturbation`` loaders state every organism, and their
    closures do not move.

    ``HashableProvenanceGapMixin`` is no longer listed in the bases and is INHERITED
    from the parent leaf, which took it in P4 for its own ``placement`` gap. Listing it
    here as well is not a style choice but an error: a base that is also a base of
    ``GeneAdditionPerturbation`` has to follow it in the MRO, and naming it first makes
    the linearization inconsistent. The hash and the gap list are unchanged.
    """

    description: str = (
        "Heterologous pathway gene added on a cassette, with its copy context"
    )
    perturbation_type: Literal["heterologous_pathway"] = "heterologous_pathway"  # type: ignore[assignment]
    # --- begin #915: a typed gap on the source organism ------------------------- #
    # The organism the added gene is from, as the source states it; None ONLY with a
    # ProvenanceGap(field='source_organism') when the source names none. Required, no
    # default.
    source_organism: str | None = Field(  # type: ignore[assignment]
        description="organism the added gene is from, e.g. 'Staphylococcus aureus'; "
        "None ONLY with a ProvenanceGap(field='source_organism') when the source "
        "names no organism for this part"
    )
    # --- end #915 ---------------------------------------------------------------- #
    pathway_name: str = Field(
        description="the pathway this gene is part of, verbatim (e.g. 'isoprenol via "
        "mevalonate'), so one pathway's genes form a recoverable set"
    )
    copy_number: float = Field(
        default=1.0,
        description="copies of the cassette carrying this gene (strictly > 0; absence "
        "is not a copy count)",
    )
    promoter_name: str | None = Field(
        default=None,
        description="the promoter driving this gene on the cassette, verbatim",
    )

    @field_validator("copy_number", mode="after")
    @classmethod
    def validate_copy_number_positive(cls, v: float) -> float:
        """M2: this leaf means the gene IS present, so ``copy_number > 0``."""
        if v <= 0:
            raise ValueError(
                "copy_number must be > 0 for an ADDED gene (absence is a deletion "
                "leaf, never copy_number=0)"
            )
        return v

    # --- begin #915: a typed gap on the source organism ------------------------- #
    @model_validator(mode="after")
    def _source_organism_stated_or_gapped(self) -> "HeterologousPathwayPerturbation":
        """``source_organism`` is stated or a typed gap; never a silent ``None``.

        The mixin enforces the converse (a gapped field must be ``None``).
        """
        _require_value_or_gap(self, ("source_organism",))
        return self

    # --- end #915 ---------------------------------------------------------------- #


class RbsVariantPathwayPerturbation(HeterologousPathwayPerturbation, ModelStrict):
    """A heterologous pathway gene whose synthetic RBS sets a predicted translation rate.

    The RBS-library rows of a sequence-expression-activity map (Farasat 2014's
    neurosporene map). What distinguishes one pathway variant from another is the
    synthetic ribosome binding site controlling each heterologous enzyme, and the
    per-variant value the source releases for it is the predicted translation initiation
    rate (TIR) from the RBS Calculator, in that predictor's arbitrary units (au). The
    leaf inherits the whole heterologous-pathway axis unchanged -- ``pathway_name`` keeps
    crtE, crtB and crtI a recoverable set, ``source_organism`` and ``placement`` keep
    their stated-or-gapped contracts -- and adds only the released TIR and the predictor
    that produced it, so N distinct RBS designs stay N genotypes rather than collapsing
    onto the genes they share. This is the ``PromoterDrivenGeneIntegrationPerturbation``
    concern on the translation axis, and the translational sibling of
    ``VariablePromoterReporterPerturbation`` (a variable regulatory part as the
    independent variable), but on pathway enzymes rather than a reporter and keyed on a
    released predicted rate because the realized per-variant RBS SEQUENCE is not released
    per record (the SI deposits the degenerate library template, not each clone's
    bases) -- that sequence-level axis is a typed ``placement`` gap and the released TIR
    is what the record carries.
    """

    description: str = (
        "Heterologous pathway gene with a synthetic RBS set to a predicted translation "
        "rate"
    )
    perturbation_type: Literal["rbs_variant_pathway"] = "rbs_variant_pathway"  # type: ignore[assignment]
    predicted_translation_initiation_rate_au: float = Field(
        description="the per-variant predicted translation initiation rate of this "
        "gene's synthetic RBS, in the predictor's arbitrary units (au); the released "
        "value that distinguishes one RBS-library variant from another"
    )
    translation_rate_prediction_method: str = Field(
        description="the predictor and version the au value is from, verbatim "
        "(e.g. 'RBS Calculator v1.1')"
    )
    # --- begin #1621: the realized per-variant RBS sequence, when the source sequenced
    # each clone (Jervis 2019) rather than depositing only the degenerate library
    # template (Farasat 2014). Optional and defaulting to None, so Farasat's records and
    # any future TIR-only release stay a typed ``placement`` gap, unchanged. ---------- #
    rbs_sequence: str | None = Field(
        default=None,
        description="the realized ribosome binding site sequence of this gene's "
        "designed 5' UTR as the source SEQUENCED it per clone, verbatim and uppercase "
        "(e.g. Jervis 2019 Table S2's 'ACGATCTTAAGTAAACGCGGAAAATAATG'); None when the "
        "release deposits only the degenerate library template and a predicted TIR, "
        "where the per-variant sequence is a typed placement gap (Farasat 2014)",
    )
    # --- end #1621 --------------------------------------------------------------- #

    @field_validator("predicted_translation_initiation_rate_au", mode="after")
    @classmethod
    def _tir_positive(cls, v: float) -> float:
        """A predicted translation rate is a positive finite number of arbitrary units."""
        if not math.isfinite(v) or v <= 0:
            raise ValueError(
                "predicted_translation_initiation_rate_au must be a positive finite "
                f"number, got {v}"
            )
        return v

    @field_validator("translation_rate_prediction_method", mode="after")
    @classmethod
    def _method_nonempty(cls, v: str) -> str:
        """The predictor is named, so the au value is interpretable."""
        if not v.strip():
            raise ValueError("translation_rate_prediction_method cannot be empty")
        return v

    # --- begin #1621: the realized RBS sequence, when set, is uppercase DNA ------ #
    @field_validator("rbs_sequence", mode="after")
    @classmethod
    def _rbs_sequence_dna(cls, v: str | None) -> str | None:
        """A stated RBS sequence is a non-empty run of uppercase A/C/G/T/N bases."""
        if v is None:
            return v
        if not v or any(base not in "ACGTN" for base in v):
            raise ValueError(
                "rbs_sequence must be a non-empty uppercase A/C/G/T/N string, "
                f"got {v!r}"
            )
        return v

    # --- end #1621 --------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Bacterial CALLED-VARIANT leaves (issue #731).
#
# An evolved clone's genotype is its parent's genomic content plus the variants a
# caller found in its resequencing, and before these classes no leaf could hold one
# of those calls. Measured on the two P. putida evolved-WGS releases rather than
# designed from the model: de Siqueira 2025 Data Set S2 releases 173 Geneious calls
# over 5 sequenced clones (58 in a GenBank locus, 10 with a RefSeq tag only, 105 with
# no locus at all) and Lim 2025's ``Fig 2B_Mutation List`` releases 159 breseq rows
# over 49 clone columns (123 single-locus, 17 intergenic, 19 spanning runs of up to 53
# loci). Four blockages those loaders counted, and what closes each:
#
#   1. ``SequenceVariantPerturbation`` admits only S288C ORF names and promises a
#      dereferenceable allele sequence these papers never deposited -> a bacterial
#      leaf with the locus-tag validator and the call itself on the record.
#   2. ``BackgroundAllele.functional`` is a required bool no release states
#      for a called variant -> no ``functional`` field here at all (the perturbation
#      axis has none, by design: the edit is not its consequence).
#   3. ``StrainBackground`` permits one allele entry per locus, which refuses
#      a clone carrying two calls in one gene (Lim's ``PP_3415`` P293S + V46I in
#      A12_F53_I1) -> ``Genotype.perturbations`` has no such rule, so two calls in one
#      locus are two perturbations.
#   4. A call with no locus tag of the pinned assembly to key to -> its own leaf,
#      keyed on the SITE. Two measured reasons, typed apart by ``VariantSiteKind``:
#      the call is intergenic, or the release named a locus in an identifier space the
#      assembly does not carry (de Siqueira's 10 RefSeq-only calls name ``PP_RS21780``
#      and ``PP_RS19075``, and ``resolve_gene_name`` on the pinned GenBank assembly
#      returns ``retired``, "not found", for both).
#
# The call itself is COMPOSED (``GenomeVariantCall``) rather than repeated on each
# leaf, so what a call is is defined once and the three leaves differ only in WHERE
# the call sits: in a locus, between two loci, or spanning a run of them.
# --------------------------------------------------------------------------- #
class VariantSiteKind(StrEnum):
    """Why a called variant is keyed on its genomic SITE rather than on a locus tag.

    Two measured cases, and the distinction matters because only one of them is a
    statement about the genome's annotation.

    - ``intergenic``: the caller placed the variant between loci and the release says
      so (105 of de Siqueira 2025's 173 calls carry no locus, and 17 of Lim 2025's 159
      read ``intergenic`` with the two flanking loci named).
    - ``locus_not_in_assembly``: the release DID name a locus, but in an identifier
      space the pinned assembly does not carry, so no locus tag of it holds the call.
      Measured: de Siqueira's 10 RefSeq-only calls name ``PP_RS21780`` (9) and
      ``PP_RS19075`` (1), and ``resolve_gene_name`` on the pinned KT2440 GenBank
      assembly (GCA_000007565.2, ASM756v2) returns ``retired``, "not found in
      GCA_000007565.2_ASM756v2; retained as given", for both. Keying such a call to a
      neighboring locus would invent a mapping our own bytes refuse.
    - ``multigenic``: the release classes the site ``MULTIGENIC`` and names no locus
      and no flanking locus for it. Measured: 1 of Duveau 2021 Supplementary File 2's
      1,844 rows (``YPW2100``, ``chr03_213674``, ``G`` -> ``A``), whose ``CLASS`` reads
      ``MULTIGENIC`` and whose ``GENE.FOCAL``, ``GENE.UPSTREAM`` and
      ``GENE.DOWNSTREAM`` all read ``NA``. The call is neither placed between loci nor
      named in another identifier space, so neither member above states it, and keying
      it to any gene would be our inference, not the release's.
    """

    intergenic = "intergenic"
    locus_not_in_assembly = "locus_not_in_assembly"
    multigenic = "multigenic"


class GenomeVariantCall(ProvenanceGapMixin):
    """One called variant on a GENOME replicon, exactly as a resequencing release states it.

    Composed onto the three variant leaves below, so the call is defined once. Every
    field is either the released cell verbatim or a typed reading of it; nothing here
    is inferred.

    The name states the coordinate space, which is the only thing that distinguishes this
    class from ``ConstructVariantCall``: the coordinates here are on a replicon of a
    deposited genome, named verbatim in ``reference_sequence``, and there they are on a
    construct contig identified by its sha256. Nothing in either is host specific (a
    yeast isolate resequencing releases this same shape), so the ``Bacterial`` prefix
    this class carried until the ontology unification of 2026-10-15 named the first
    release that needed it rather than the material.

    ``reference_sequence`` is the replicon the coordinates are on, verbatim as the
    release writes it (Lim's ``AE015451``, de Siqueira's ``NC_002947 (2)``). It is
    required because a position is meaningless without it, and because it is what
    exposes a call made against a genome that is NOT the record's own host: Niu 2019
    aligned a BW25113 derivative to MG1655, so its calls mix evolution-acquired
    mutations with strain-background differences, and the only way a consumer can see
    that is the replicon named here disagreeing with the record's
    ``ReferenceGenome.assembly_set``.

    ``position_start`` / ``position_end`` are 1-based and end-inclusive; they are equal
    for a point change and differ for a multi-base one (measured: 53 of de Siqueira's
    173 calls have ``Maximum > Minimum``).

    ``frequency_statement`` is the released cell verbatim and is set or carries a typed
    ``ProvenanceGap`` -- never a silent ``None``. It is kept beside the numeric
    ``frequency`` because a release can write a RANGE there (de Siqueira's multi-base
    calls write ``61 -> 63``) which no float holds; the numeric field is then ``None``
    while the statement keeps what the source said. ``frequency_basis`` is required
    whenever ``frequency`` is set, so a fraction is never read as a percent.

    The frequency being part of the call, and the call part of the perturbation, means
    the same genomic change called at two frequencies in two clones is two perturbation
    identities. That is deliberate: an isolate that is 90% mutant at a site is not
    genotypically the same as one that is 100% mutant. A convergence query joins on
    ``systematic_gene_name`` and ``position_start``, not on the node id.
    """

    variant_type: VariantType
    type_statement: str = Field(
        description="the release's own type cell, verbatim (e.g. 'SNP (transition)', "
        "'DEL'), kept beside the enum so the finer distinction is not lost"
    )
    reference_sequence: str = Field(
        description="the replicon the coordinates are on, verbatim as released "
        "(e.g. 'AE015451', 'NC_002947 (2)')"
    )
    position_start: int = Field(description="1-based start of the change")
    position_end: int = Field(
        description="1-based, end-INCLUSIVE end of the change; equals position_start "
        "for a point change, and for an INSERTION may be position_start - 1, which is "
        "how a caller writes the zero-length reference interval an insertion sits in"
    )
    sequence_change: str | None = Field(
        default=None,
        description="the released change cell, verbatim (e.g. 'G->A', 'A -> G', '+C', "
        "'2 bp->CG', the delta-bp form of a deletion); None when the release gives the "
        "two alleles in their own columns instead and no fused cell",
    )
    reference_allele: str | None = Field(
        default=None,
        description="the reference base(s), verbatim, when the release gives them in "
        "their own column (de Siqueira writes '--' for an insertion site)",
    )
    alternate_allele: str | None = Field(
        default=None, description="the alternate base(s), on the same condition"
    )
    annotation: str | None = Field(
        default=None,
        description="the release's effect / detail cell, verbatim (e.g. "
        "'L784Q (CTG->CAG)', 'coding (539/1299 nt)', 'intergenic (+140/-75)')",
    )
    amino_acid_change: str | None = Field(
        default=None,
        description="the protein-level change, verbatim, when released in its own "
        "column (e.g. 'Y -> H')",
    )
    codon_change: str | None = Field(
        default=None, description="the codon-level change, verbatim (e.g. 'GGT -> GGC')"
    )
    codon_number: int | None = Field(
        default=None, description="the 1-based codon of the CDS the change sits in"
    )
    call_mode: VariantCallMode = Field(
        description="whether the frequency is a clone's within-isolate fraction or a "
        "population allele frequency"
    )
    frequency_statement: str | None = Field(
        default=None,
        description="the released frequency cell, verbatim; None only with a typed gap "
        "(Niu 2019 leaves one of its 374 rows blank)",
    )
    frequency: float | None = Field(
        default=None,
        description="the frequency as a number, when the release gives ONE value; None "
        "when it gives a range or nothing",
    )
    frequency_basis: VariantFrequencyBasis | None = Field(
        default=None,
        description="the scale `frequency` is on; required whenever frequency is set",
    )
    caller: str | None = Field(
        default=None,
        description="the variant caller and version, verbatim (e.g. 'breseq 0.33.1', "
        "'Geneious Prime'), when the release names it",
    )

    @model_validator(mode="after")
    def _check_call(self) -> "GenomeVariantCall":
        """Ordered 1-based coordinates, a sourced-or-gapped frequency, a stated basis."""
        if self.position_start < 1:
            raise ValueError(f"position_start is 1-based, got {self.position_start}")
        floor = (
            self.position_start - 1
            if self.variant_type is VariantType.insertion
            else self.position_start
        )
        if self.position_end < floor:
            raise ValueError(
                f"a call needs position_start <= position_end, got "
                f"{self.position_start}..{self.position_end}"
            )
        if not self.reference_sequence.strip():
            raise ValueError("GenomeVariantCall needs a reference_sequence")
        if not self.type_statement.strip():
            raise ValueError("GenomeVariantCall needs a type_statement")
        if self.sequence_change is not None and not self.sequence_change.strip():
            raise ValueError("sequence_change is the released cell or None, not blank")
        if (
            self.sequence_change is None
            and self.reference_allele is None
            and self.alternate_allele is None
        ):
            raise ValueError(
                "a call states WHAT changed: the release's fused change cell "
                "(sequence_change), or an allele column. One SIDE may legitimately be "
                "absent -- an insertion replaces no reference bases, and de Siqueira "
                "2025 writes '--' or an empty cell there -- but all three cannot be"
            )
        _require_value_or_gap(self, ("frequency_statement",))
        if self.frequency is None:
            if self.frequency_basis is not None:
                raise ValueError(
                    "frequency_basis names the scale of a frequency, but frequency is "
                    "None (a range or an absent cell has no scale to state)"
                )
            return self
        if self.frequency_basis is None:
            raise ValueError(
                f"frequency {self.frequency} needs a frequency_basis; a bare number "
                "cannot be read as a fraction or a percent"
            )
        ceiling = (
            1.0 if self.frequency_basis is VariantFrequencyBasis.fraction else 100.0
        )
        if not 0.0 < self.frequency <= ceiling:
            raise ValueError(
                f"frequency {self.frequency} is outside (0, {ceiling}] for basis "
                f"{self.frequency_basis.value}"
            )
        return self

    @property
    def mechanism_so(self) -> tuple[str, str]:
        """(SO id, SO name) of this call's variant kind."""
        return VARIANT_TYPE_SO[self.variant_type]

    @property
    def span_length(self) -> int:
        """Reference bases the call covers (1 for a point change, 0 for an insertion).

        Measured: 21 of de Siqueira 2025's 173 calls are insertions released with
        ``Maximum == Minimum - 1`` and ``Length`` 0, which is the zero-length interval
        between two reference bases, so the coordinates are stored as released rather
        than normalized to a one-base span the source never wrote.
        """
        return self.position_end - self.position_start + 1


def _variant_site_id(reference_sequence: str, position_start: int) -> str:
    """The identifier of a genomic SITE that is not a gene: ``<replicon>:<position>``.

    An intergenic call names no locus, so its gene-keyed identity cannot be a locus
    tag, and keying it to a flanking gene would assert the variant is IN that gene --
    exactly the inference the two loaders refused to make. The site id is DERIVED from
    the call (the replicon the release names plus the 1-based position), so it is
    stable, unique per site, and cannot be mistaken for one of the three namespaces'
    locus tags. ``GeneAdditionPerturbation`` already establishes the shape: a
    perturbation whose identifier is legitimately not a host locus tag.
    """
    return f"{reference_sequence}:{position_start}"


VARIANT_SITE_ID_PATTERN = r"^[^\s].*:\d+$"
"""The shape of a site id, so a locus tag can never be stored in one's place."""


class VariantCallPerturbation(SequencePerturbation, ModelStrict):
    """AXIS-3 base of the called-variant leaves: a sequence change the caller FOUND.

    Abstract. ``provenance`` defaults to ``"natural"`` because the motivating case is a
    variant that arose in an evolution experiment; a DESIGNED allele that the leaf also
    serves (Choe 2019 built ``MS56 cspC::cspC(G37A)``) sets ``provenance="engineered"``
    per record, which is what making provenance a free field on the root is for.

    ``mechanism_so_id`` stays the generic ``SO:0001060 sequence_variant``: it is true of
    every call whatever its kind, and the kind-specific pair is read off
    ``call.mechanism_so``, so the two cannot disagree. The host the call is written
    against is the base class's ``gene_namespace`` (no default: a call is a statement
    about one deposited assembly, named by the loader). Before P1 this family carried a
    ``Bacterial`` prefix; a caller's released call is host-neutral.
    """

    call: GenomeVariantCall = Field(
        description="the called variant, exactly as the release states it"
    )
    provenance: str = "natural"

    @property
    def mechanism_so(self) -> tuple[str, str]:
        """(SO id, SO name) of this perturbation's call."""
        return self.call.mechanism_so


class LocusVariantCallPerturbation(
    HashableProvenanceGapMixin, VariantCallPerturbation, ModelStrict
):
    """A called variant that sits INSIDE a named locus of the pinned assembly.

    The 58 de Siqueira calls carrying a GenBank locus tag, the 123 single-locus Lim
    rows, and every designed single-allele strain of the same shape. A partial deletion
    of a locus is one of these with ``call.variant_type == deletion`` and the released
    coding range in ``call.annotation`` (Lim's ``PP_2675`` reads ``coding
    (4-459/462 nt)``), NOT a presence/absence absence: a truncation leaves the locus in
    place, and asserting it is absent would state a consequence the release did not.
    """

    description: str = (
        "Called sequence variant inside a locus, with its replicon, position, change "
        "and call frequency"
    )
    perturbation_type: Literal["locus_variant_call"] = "locus_variant_call"


class SiteVariantCallPerturbation(
    HashableProvenanceGapMixin, VariantCallPerturbation, ModelStrict
):
    """A called variant keyed on its genomic SITE, because no locus tag holds it.

    ``site_kind`` says why, and the reasons are different claims (see
    ``VariantSiteKind``): the caller placed the variant BETWEEN loci, the release
    named a locus in an identifier space the pinned assembly does not carry, or the
    release classed the site ``MULTIGENIC`` and named no locus. The first two together
    they are 122 of de Siqueira 2025's 173 calls and 17 of Lim 2025's 159, so the
    carrier is not an edge case.

    ``systematic_gene_name`` is the derived site id ``<replicon>:<position_start>``
    (checked here against the call's own replicon and position, so it cannot drift from
    the call it names), and ``perturbed_gene_name`` is the release's own label for the
    place: Lim writes the two flanking loci ``PP_4061, PP_4063``, de Siqueira writes
    nothing for an intergenic call and ``PP_RS21780`` for a RefSeq-only one.

    ``flanking_systematic_gene_names`` carries the flanking loci as resolved tags WHEN
    the release names them, in released left-to-right order, so "which gene is this
    variant upstream of" stays answerable without claiming the variant is in either.
    ``released_locus_statement`` carries the unmappable identifier verbatim, and is
    required for ``locus_not_in_assembly`` and forbidden for the other kinds -- an
    intergenic or multigenic call names no locus to record.
    """

    description: str = (
        "Called sequence variant keyed on its genomic site, because no locus tag of the "
        "pinned assembly holds it"
    )
    perturbation_type: Literal["site_variant_call"] = "site_variant_call"
    site_kind: VariantSiteKind = Field(
        description="why the call is keyed on its site rather than on a locus tag"
    )
    flanking_systematic_gene_names: tuple[str, ...] = Field(
        default=(),
        description="the flanking loci as resolved tags, in released order; empty when "
        "the release names no neighbor",
    )
    flanking_gene_statement: str | None = Field(
        default=None,
        description="the release's flanking-gene cell, verbatim, when it has one",
    )
    released_locus_statement: str | None = Field(
        default=None,
        description="the locus identifier the release named, verbatim, when the pinned "
        "assembly carries no tag for it (e.g. the RefSeq 'PP_RS21780'); set iff "
        "site_kind is locus_not_in_assembly",
    )

    @field_validator("systematic_gene_name", mode="after")
    @classmethod
    def validate_sys_gene_name(cls, v: str) -> str:
        """A site id, never a host identifier (one would claim the variant is in a gene)."""
        if _namespace_of_identifier(v) is not None:
            raise ValueError(
                f"{v!r} is a gene identifier of a host namespace; a site-keyed call is "
                "keyed on its site, and a call inside a locus of the pinned assembly "
                "is a LocusVariantCallPerturbation"
            )
        if not re.match(VARIANT_SITE_ID_PATTERN, v):
            raise ValueError(
                f"invalid variant site id {v!r}; expected '<replicon>:<position>'"
            )
        return v

    @model_validator(mode="after")
    def _check_site(self) -> "SiteVariantCallPerturbation":
        """The site id matches its own call; flanks are tags; the locus rule holds."""
        expected = _variant_site_id(
            self.call.reference_sequence, self.call.position_start
        )
        if self.systematic_gene_name != expected:
            raise ValueError(
                f"site id {self.systematic_gene_name!r} does not name this call's site "
                f"({expected!r})"
            )
        for tag in self.flanking_systematic_gene_names:
            if _namespace_of_identifier(tag) != self.gene_namespace:
                raise ValueError(
                    f"flanking locus {tag!r} is not a {self.gene_namespace} tag"
                )
        unmapped = self.site_kind is VariantSiteKind.locus_not_in_assembly
        if unmapped != (self.released_locus_statement is not None):
            raise ValueError(
                "released_locus_statement is required for site_kind="
                "locus_not_in_assembly and forbidden for every other site_kind, got "
                f"site_kind={self.site_kind.value} with "
                f"released_locus_statement={self.released_locus_statement!r}"
            )
        if unmapped and self.flanking_systematic_gene_names:
            raise ValueError(
                "a call inside a locus the assembly does not carry has no flanking "
                "loci; those belong to an intergenic call"
            )
        return self

    @classmethod
    def site_id(cls, call: GenomeVariantCall) -> str:
        """The site id a call determines, so a loader never spells one by hand."""
        return _variant_site_id(call.reference_sequence, call.position_start)


class SpanDeletionCallPerturbation(
    HashableProvenanceGapMixin, DeletionStrainPerturbation, ModelStrict
):
    """One locus removed ENTIRELY by a called deletion that spans a run of loci.

    The 19 Lim rows whose deletion covers whole loci, up to 53 of them
    (``PP_3024``-``PP_5558``, 40,784 bp), and the single-locus rows of the same shape
    (a deletion the caller reports with no coding offset, which is how breseq says the
    locus lies wholly inside the deleted interval). It stays on the presence/absence
    axis -- these loci ARE absent -- so ``issubclass(_, DeletionPerturbation)`` still
    catches it, and it is ONE perturbation PER COVERED LOCUS rather than one per event:
    a gene-keyed consumer must see all 53 genes as absent, not only an endpoint.

    The event is recoverable as a set from ``span_designation``, which every locus of
    one deletion carries identically (the grouping ``pathway_name`` does for a
    pathway's genes), and ``span_systematic_gene_names`` lists the loci it covers in
    released order.
    """

    description: str = (
        "Locus removed entirely by a called deletion spanning a run of loci"
    )
    perturbation_type: Literal["span_deletion_call"] = "span_deletion_call"  # type: ignore[assignment]
    deletion_type: str = "called_span"
    call: GenomeVariantCall = Field(
        description="the called deletion, exactly as the release states it"
    )
    provenance: str = "natural"
    span_designation: str = Field(
        description="the designation of the deletion EVENT, identical on every locus it "
        "covers (e.g. 'AE015451:4588139 delta5,553 bp'), so the event is one query"
    )
    span_systematic_gene_names: tuple[str, ...] = Field(
        description="every locus the event removes, in released order; this record's "
        "own systematic_gene_name is one of them"
    )
    deleted_span: GenomicSpan | None = Field(
        default=None,
        description="the removed interval on the pinned assembly, when the release "
        "gives both endpoints; None when it gives only a start and a length",
    )

    @model_validator(mode="after")
    def _check_span(self) -> "SpanDeletionCallPerturbation":
        """The event names at least this locus, and the call is a deletion."""
        if self.call.variant_type is not VariantType.deletion:
            raise ValueError(
                f"a span deletion's call is a deletion, not "
                f"{self.call.variant_type.value}"
            )
        if not self.span_designation.strip():
            raise ValueError("SpanDeletionCallPerturbation needs a span_designation")
        if self.systematic_gene_name not in self.span_systematic_gene_names:
            raise ValueError(
                f"{self.systematic_gene_name} is not among the loci its own event "
                f"removes ({self.span_systematic_gene_names})"
            )
        return self

    @classmethod
    def designation(cls, call: GenomeVariantCall) -> str:
        """The event designation a call determines, so a loader never spells one."""
        return f"{call.reference_sequence}:{call.position_start} {call.sequence_change}"


# --------------------------------------------------------------------------- #
# Round-2 leaves (issues #749, #792, #799), general names since P1.
#
# Two leaves on the same contract as those above: each subclasses the axis leaf its
# OUTCOME already belongs to; the host is the base class's ``gene_namespace``. The
# third leaf of the round, ``BacterialCrisprActivationPerturbation``, differed from
# ``CrisprActivationPerturbation`` by the namespace alone and folded into it in P1.
#
# Each leaf exists because a landed loader MEASURED released rows it could not
# type, and the counts are in the PR body and the dataset notes:
#
# - ``MarkedAllelePerturbation``: Shiver 2016 drops 134 Nichols 2011
#   columns whose strains are tags and marked insertions rather than deletions
#   (#749), and Babu 2014 drops 3,420 of 42,705 released interaction pairs whose
#   donor or recipient is one of Butland 2008's 149 kan-marked, SPA-tagged
#   essential-gene strains (#792). ONE leaf serves both, because the two issues
#   describe the same construct: a selectable cassette integrated at a gene's
#   terminus with the open reading frame intact, with or without an in-frame tag.
#   Splitting them would file one physical collection under two labels.
# - ``DegronPerturbation``: the Nichols ``-DAS`` columns, whose construct
#   asserts regulated PROTEOLYSIS of the product conditional on an adaptor, which a
#   marked allele does not assert (#749).
# - ``CrisprActivationPerturbation`` (folded): Niu 2019's 57-target activation arm,
#   four fifths of that release's numeric cells (#799).
#
# Point mutants and codon substitutions are deliberately NOT here: a called or
# designed single-base allele is issue #731's leaf, and inventing a second one
# would put one kind of record in two classes.
# --------------------------------------------------------------------------- #
class MarkedAllelePerturbation(SequencePerturbation, ModelStrict):
    """A gene carrying a selectable cassette at a terminus, ORF intact.

    The leaf #749 asks for as a tagged-allele leaf and #792 as a hypomorph leaf. It is
    one class because the two releases describe one construct: a selectable marker
    integrated at the gene's own locus, optionally fusing an in-frame peptide tag, with
    the coding sequence otherwise intact. Butland 2008's 149 essential-gene strains are
    simultaneously "kan-marked", "tagged with ... a C-terminal sequential peptide
    affinity tag (SPA)" and "potentially hypomorphic", so a tagged leaf and a hypomorph
    leaf would both claim the same strain set.

    It sits on AXIS 3 (a sequence-level allelic change at the locus) for the same reason
    the yeast ``DampPerturbation`` does: a cassette in the 3' UTR is an edit to the
    gene's own sequence, not a trans-acting effector, and the gene is neither absent nor
    copy-number-changed. The mechanism is SO:0001218 ``transgenic_insertion`` -- what was
    done to the DNA is the insertion of recombinant bases -- which is the same honest
    state/mechanism pairing ``TransposonInsertionPerturbation`` carries, minus its
    ``state="absent"``: here the gene still makes a product.

    ``allele_effect`` is REQUIRED with no default, because it is a claim about the
    strain that only the source can make: a C-terminal tag on a non-essential gene may
    be a purification handle with no growth consequence, while the same cassette on an
    essential gene is how an essential gene is interrogated at all. It is three-valued
    rather than a bool so a silent release is written as ``not_stated`` instead of being
    asserted not to be hypomorphic. There is deliberately NO fold-change or
    ``expression_range`` field: Butland 2008 states the magnitude is unknown ("in the
    majority of cases the nature of the observed hypomorphic defect is unknown"), and
    the yeast DAmP leaf's 4-to-10-fold default would assert a number no bacterial source
    releases. ``tag``, ``terminus``, ``cassette`` and ``insertion_site`` are each
    optional and each stated only when a mirrored source states it, so an untagged
    marked allele and a SPA-tagged one are the same class with the fusion present or
    absent.
    """

    description: str = (
        "Gene with a selectable cassette integrated at a terminus, optionally fusing "
        "an in-frame tag; the open reading frame is intact"
    )
    perturbation_type: Literal["marked_allele"] = "marked_allele"
    mechanism_so_id: str = "SO:0001218"
    mechanism_so_name: str = "transgenic_insertion"
    cassette: str | None = Field(
        default=None,
        description="the selectable cassette integrated at the locus, verbatim (e.g. "
        "'kan'); None when the source does not name it. Optional for the same reason "
        "``DeletionStrainPerturbation.cassette`` is: a gene-perturbation leaf is not "
        "a ``ProvenanceGapMixin`` carrier, and an array whose strain construction lives "
        "in an unmirrored method paper names no marker",
    )
    insertion_site: str | None = Field(
        default=None,
        description='where in the locus the cassette went, verbatim (e.g. "3\'-UTR"); '
        "None when the source states only that the strain is marked",
    )
    tag: str | None = Field(
        default=None,
        description="the in-frame peptide tag fused to the product, verbatim "
        "(e.g. 'SPA'); None when the cassette carries no fusion",
    )
    terminus: Literal["N", "C"] | None = Field(
        default=None,
        description="which end of the product the tag is fused to, when the SOURCE "
        "states it; None when there is no fusion, and None when a release names the tag "
        "but not its end (Shiver's '-SPA' columns, whose strain construction is in an "
        "unmirrored method paper)",
    )
    allele_effect: Literal["hypomorphic", "unaffected", "not_stated"] = Field(
        description="what the SOURCE says the cassette does to the gene's function: "
        "``hypomorphic`` (reduced function or reduced transcript), ``unaffected`` (the "
        "source states the tagged allele behaves as wild type), or ``not_stated``. "
        "Required with no default, and three-valued rather than a bool, because a "
        "gene-perturbation leaf cannot carry a ``ProvenanceGap``: without an explicit "
        "``not_stated`` member, a release that is silent would have to be written as "
        "False, which asserts the allele is NOT hypomorphic"
    )
    collection: str | None = Field(
        default=None,
        description="the physical strain set this allele came from, verbatim (e.g. "
        "'SPA-tagged essential-gene collection'); None when unsourced",
    )
    construction: StrainConstruction | None = Field(
        default=None, description="accession / lab / batch / plate of this strain"
    )

    @field_validator("mechanism_so_id", mode="after")
    @classmethod
    def validate_mechanism_so_id(cls, v: str) -> str:
        """Mechanism SO id is well-formed."""
        return _validate_so_id(v)

    @model_validator(mode="after")
    def _check_fusion(self) -> "MarkedAllelePerturbation":
        """A terminus names a tag."""
        if self.tag is None and self.terminus is not None:
            raise ValueError(
                f"terminus {self.terminus!r} is stated with no tag; a terminus without "
                "a fusion names nothing"
            )
        return self


class DegronPerturbation(SequencePerturbation, ModelStrict):
    """A gene fused to a degron that directs its product to a protease.

    The Nichols 2011 ``-DAS`` columns (#749). It is a SEPARATE leaf from
    ``MarkedAllelePerturbation`` although the DNA edit is the same kind of
    in-frame cassette, because the construct asserts something the marked allele does
    not: the product is targeted for REGULATED PROTEOLYSIS, and in the ssrA/DAS system
    that degradation happens only when the adaptor is present. The adaptor's inducing
    condition is therefore part of what the strain is, and a leaf without a slot for it
    would make an induced depletion indistinguishable from an uninduced control.

    AXIS 3 and SO:0001218 ``transgenic_insertion`` for the same reason the marked-allele
    leaf carries them: the gene is present and its own sequence is what changed. The
    CONSEQUENCE (how much product is left) is a phenotype, never a field here (M1).

    ``degron`` is the one required field, because it is the one thing a release that
    states a degron at all always states. Everything else is stated when the source
    states it: two columns of one locus differing only in their degron ('imp-DAS' and
    'imp-DAS+4') are two strains on the strength of that field alone.
    """

    description: str = "Gene fused to a degron directing its product to a protease"
    perturbation_type: Literal["degron"] = "degron"
    mechanism_so_id: str = "SO:0001218"
    mechanism_so_name: str = "transgenic_insertion"
    degron: str = Field(
        description="the degron fused to the product, verbatim (e.g. 'DAS+4', "
        "'ssrA-DAS')"
    )
    terminus: Literal["N", "C"] | None = Field(
        default=None,
        description="which end of the product the degron is fused to, when the SOURCE "
        "states it. Optional for the same reason the marked-allele leaf's is: Shiver "
        "2016 releases its degron columns as a label suffix ('-DAS', '-DAS+4') and "
        "describes none of those strains' construction, and its deferral target is not "
        "in the literature mirror. A required field with no source would have to be "
        "filled with a guess, which is the exact failure "
        "``BackgroundAllele.functional`` was measured to have",
    )
    protease: str | None = Field(
        default=None,
        description="the protease the degron directs the product to, verbatim (e.g. "
        "'ClpXP'); None when the source does not name it",
    )
    adaptor: str | None = Field(
        default=None,
        description="the adaptor the degron needs to be recognized, verbatim (e.g. "
        "'SspB'); None when the source does not name it",
    )
    inducing_condition: str | None = Field(
        default=None,
        description="what must be present for the degradation to happen, verbatim "
        "(e.g. 'sspB expressed from an arabinose-inducible promoter'); None when the "
        "construct is constitutive or the source does not state it. The INDUCER "
        "molecule and its dose stay a ``SmallMoleculePerturbation`` on the "
        "environment, as on ``PromoterReplacementPerturbation``, so the compound layer "
        "is not restated here",
    )
    cassette: str | None = Field(
        default=None,
        description="the selectable cassette carrying the degron, verbatim (e.g. "
        "'kan'); None when unsourced",
    )
    collection: str | None = Field(
        default=None,
        description="the physical strain set this allele came from, verbatim; None "
        "when unsourced",
    )
    construction: StrainConstruction | None = Field(
        default=None, description="accession / lab / batch / plate of this strain"
    )

    @field_validator("mechanism_so_id", mode="after")
    @classmethod
    def validate_mechanism_so_id(cls, v: str) -> str:
        """Mechanism SO id is well-formed."""
        return _validate_so_id(v)


# --------------------------------------------------------------------------- #
# End of the round-2 leaves.
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# begin ADDITIVE (#991 Vaishnav 2022, #990 Zhang 2020): the promoter as part of the
# genome's content.
#
# A promoter is an edit to the total genomic content of the cell, so it belongs on the
# genotype, not on the phenotype that reads it. Two releases blocked on that and no
# existing leaf holds either:
#
#   - Zhang 2020 re-integrates five genes as one cluster at EasyClone XII-5, each gene
#     driven by one of six promoters (30 promoters, 6^5 designs). The measured variable
#     IS which promoter drives which gene.
#   - Vaishnav 2022 measures an 80 bp variable insert in the promoter of a YFP reporter
#     on a CEN plasmid. The measured variable IS the promoter's sequence.
#
# ``PromoterReplacementPerturbation`` is the bacterial sibling: it asserts that a host
# gene's NATIVE promoter was removed and a characterized part put in its place
# (SO:1000032 ``delins``), and its required ``gene_namespace`` plus locus-tag validator
# refuse ``YKR097W``. Neither release replaces a native promoter: both ADD a gene that
# arrives with its own promoter, so both leaves sit on the gene-addition axis
# (``state="present"``, SO:0000667 ``insertion``) and inherit its relaxed name validator,
# which a heterologous reporter needs.
#
# They are two leaves rather than one because the promoter means a different thing in
# each: a named, characterized part whose sequence the release need not deposit, versus a
# sequence that is itself the measured quantity and is required. A promoter field added to
# ``GeneAdditionPerturbation`` instead would change the meaning of a SERVED class (it is in
# the closure of the metabolite, morphology and product-titer loaders), which the schema
# rules reserve for a written correctness argument; a new leaf moves no served class.
# --------------------------------------------------------------------------- #
def _validate_dna_sequence(value: str, field: str) -> str:
    """A released DNA sequence: non-empty, unambiguous, upper-case ACGT.

    Rejecting a lower-case or IUPAC-ambiguous string is deliberate: a promoter sequence
    is an identity key here (two records differing by one base are two genotypes), so a
    case-folded or degenerate spelling would silently split or merge identities. A
    release that carries ambiguity codes needs its own typed decision, not a cast.
    """
    if not value:
        raise ValueError(f"{field} cannot be empty")
    if set(value) - set("ACGT"):
        raise ValueError(
            f"{field} must be upper-case unambiguous DNA (ACGT), got {value[:32]!r}"
        )
    return value


class PromoterDrivenGeneIntegrationPerturbation(GeneAdditionPerturbation, ModelStrict):
    """A gene integrated at a named locus, driven by the promoter part named here.

    The combinatorial-promoter rows: a gene is re-integrated into the genome (an extra
    copy of a native gene, or a heterologous gene) and the cassette carrying it supplies
    the promoter, so the strain's expression of that gene is set by WHICH promoter was
    chosen. Zhang 2020 varies exactly that, five genes at a time, and the choice is the
    experiment's independent variable; without this leaf the record could say the gene
    was added but not what drives it, and 275 distinct designs would collapse onto one
    genotype.

    ``integration_locus`` is REQUIRED here (the parent leaves it optional, because a
    plasmid-borne addition has none): an integrated promoter-gene pair that does not say
    where it landed cannot be told from a second copy elsewhere, and the landing site is
    part of what sets expression. ``promoter_sequence`` is the part's sequence when the
    release deposits it and ``None`` when it names the part only -- a named part with no
    deposited sequence is the common case, and inventing one from a strain database would
    not be the release's own value.

    The INDUCER of an inducible part is not here: it is a ``SmallMoleculePerturbation``
    on the environment, the one canonical encoding the bacterial
    ``PromoterReplacementPerturbation.is_inducible`` docstring sets out.
    """

    description: str = (
        "Gene integrated at a named locus, driven by the named promoter part"
    )
    perturbation_type: Literal["promoter_driven_gene_integration"] = (
        "promoter_driven_gene_integration"  # type: ignore[assignment]
    )
    promoter_name: str = Field(
        description="the promoter part driving this gene, verbatim (e.g. 'pTEF1')"
    )
    promoter_sequence: str | None = Field(
        default=None,
        description="sequence of the promoter part, when the release deposits it; None "
        "when the release names the part without its sequence",
    )
    integration_locus: str = Field(
        description="the integration site the cassette landed at, verbatim (e.g. "
        "'EasyClone XII-5'); required on this leaf, unlike the parent"
    )
    is_inducible: bool = Field(
        default=False,
        description="True when the part is inducible rather than constitutive. The "
        "INDUCER and its dose are a SmallMoleculePerturbation on the environment, never "
        "restated here.",
    )

    @model_validator(mode="after")
    def _check_promoter(self) -> "PromoterDrivenGeneIntegrationPerturbation":
        """The promoter and the locus are named; a deposited sequence is real DNA."""
        for name in ("promoter_name", "integration_locus"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} cannot be empty")
        if self.promoter_sequence is not None:
            _validate_dna_sequence(self.promoter_sequence, "promoter_sequence")
        return self


class VariablePromoterReporterPerturbation(GeneAdditionPerturbation, ModelStrict):
    """A reporter gene whose promoter carries a variable sequence, stored verbatim.

    The massively-parallel-reporter rows: one library member is a reporter construct
    (Vaishnav 2022: YFP plus a constitutive RFP and a URA3 marker on a low-copy CEN
    plasmid) whose promoter holds a variable insert, and that insert's SEQUENCE is the
    independent variable of the experiment. The sequence-level genotype axis is the whole
    point of the leaf, so ``promoter_sequence`` is REQUIRED and carries the released
    bases verbatim; ``variable_region_start`` / ``variable_region_end`` are the 1-based
    inclusive span of the variable part inside it, so the constant scaffold is not
    duplicated per record and the insert stays recoverable.

    ``promoter_variant_id`` is the source's own identifier of the variant (Vaishnav's
    ``origID``, e.g. ``HQ_28``). It is the label a release's design tables join on, and
    two variants with the same sequence under different design labels are distinguishable
    by it. ``scaffold_name`` is the source's name for the constant promoter context the
    insert sits in (``pTpA``), which is part of what the measured level is relative to:
    the same 80-mer in another scaffold is another construct.

    Distinct from ``PromoterDrivenGeneIntegrationPerturbation`` on the two axes that
    matter: there the promoter is a named characterized part whose sequence is optional
    and the gene is integrated at a required locus; here the promoter is a sequence that
    must be present and the construct is normally episomal, so the parent's
    ``localization`` carries the plasmid context and ``integration_locus`` stays None.
    """

    description: str = (
        "Reporter gene driven by a promoter carrying a variable released sequence"
    )
    perturbation_type: Literal["variable_promoter_reporter"] = (
        "variable_promoter_reporter"  # type: ignore[assignment]
    )
    promoter_variant_id: str = Field(
        description="the source's own identifier of this promoter variant, verbatim "
        "(e.g. Vaishnav 2022 origID 'HQ_28')"
    )
    promoter_sequence: str = Field(
        description="the released promoter sequence of this construct, verbatim "
        "(scaffold plus variable insert, as the release writes it)"
    )
    scaffold_name: str = Field(
        description="the source's name for the constant promoter scaffold the variable "
        "region sits in (e.g. 'pTpA')"
    )
    variable_region_start: int | None = Field(
        default=None,
        description="1-based inclusive start of the variable region within "
        "promoter_sequence; None when the release does not define the span",
    )
    variable_region_end: int | None = Field(
        default=None,
        description="1-based inclusive end of the variable region within "
        "promoter_sequence; None when the release does not define the span",
    )

    @model_validator(mode="after")
    def _check_variant(self) -> "VariablePromoterReporterPerturbation":
        """The variant is identified, its sequence is real DNA, and the span fits it."""
        for name in ("promoter_variant_id", "scaffold_name"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} cannot be empty")
        _validate_dna_sequence(self.promoter_sequence, "promoter_sequence")
        start, end = self.variable_region_start, self.variable_region_end
        if (start is None) != (end is None):
            raise ValueError(
                "variable_region_start and variable_region_end must both be set or "
                "both be None (half a span does not locate the insert)"
            )
        if start is not None and end is not None:
            if start < 1:
                raise ValueError(f"variable_region_start is 1-based, got {start}")
            if end < start:
                raise ValueError(
                    f"variable_region_end {end} is before variable_region_start {start}"
                )
            if end > len(self.promoter_sequence):
                raise ValueError(
                    f"variable_region_end {end} is past the end of promoter_sequence "
                    f"({len(self.promoter_sequence)} bases)"
                )
        return self


# --------------------------------------------------------------------------- #
# end ADDITIVE (#991, #990)
# --------------------------------------------------------------------------- #


SgaPerturbationType = (
    SgaKanMxDeletionPerturbation
    | SgaNatMxDeletionPerturbation
    | SgaDampPerturbation
    | SgaTsAllelePerturbation
    | SgaSuppressorAllelePerturbation
    | SgaAllelePerturbation
)


# --------------------------------------------------------------------------- #
# P3 (ontology-unify, 2026-10-15): ONE leaf for a gene stored under the identifier its
# source released, with no lookup against any assembly or annotation.
#
# Four leaves asserted this one fact before P3: ``BacterialReleasedStrainPerturbation``
# (#691, Nichols 2011), ``BacterialReleasedCrisprPerturbation`` and
# ``BacterialReleasedTransposonPerturbation`` (#691 round 2) for the bacterial hosts,
# and ``ReleasedGeneNamePerturbation`` (#1045) for yeast. They were held apart by the
# host the loader was written for, the distinction the constitution's first principle
# refuses (owner, 2026-10-15: "like why a bacterial experiment! it seems this is
# unnecessary distinction"), and their field names drifted (``identifier_kind`` and
# ``released_kind`` against ``released_gene_name``; ``cassette`` against ``marker``; a
# required ``expression_direction`` against a ``crispr_interference`` kind member), so a
# consumer asking what the source said it did to a gene had to know which family wrote
# the row. The owner rule of 2026-10-12 is that the data is the data: the loader stores
# what the source released and the genome joins at modeling time. One leaf states that
# once, and nothing above it changes.
# --------------------------------------------------------------------------- #
class ReleasedGeneIdNamespace(StrEnum):
    """The identifier space a source's released gene id is written in."""

    ncbi_entrez_gene = "ncbi_entrez_gene"


class ReleasedKind(StrEnum):
    """What a source says it did to a gene it names only as released.

    The members are the classes a source's own label or Methods state, never a reading
    of the strain's sequence. Nichols 2011 marks its rows with a suffix (none, ``- SPA``,
    ``- DAS``, ``- Linked``, ``- Allele``, ``- Truncation``) and the paper says what each
    set of strains is; a deletion-collection symbol (Cachera 2023), a heterozygous
    column (YeastPhenome), a pooled Tn library's gene-level call (Teteneva 2024) or a
    guide table (Mormino 2022, Niu 2019) states its kind in the Methods.

    - ``deletion``: the gene (or, for a multi-gene label, each listed gene) is deleted.
    - ``heterozygous_deletion``: one allele of a diploid is deleted.
    - ``affinity_tag``: an in-frame affinity tag fused to the product (``- SPA``).
    - ``degron``: a degron fused to the product (``- DAS``).
    - ``linked_marker``: a selectable cassette linked to the wild-type allele, the
      control of an allele series (``- Linked``).
    - ``sequence_allele``: a designed allele the label states as a change (a point
      substitution, an in-frame deletion or a duplication; ``- Allele``).
    - ``truncation``: a truncated gene (``- Truncation``).
    - ``transposon_insertion``: a transposon inserted in the gene's coding region, one
      gene-level call over a pooled library's insertion mutants (Teteneva 2024: "only
      insertions in the coding gene regions, which were assumed to inactivate the
      respective gene function, were considered"; #910), or a mapped insertion whose
      site the release carries (Goodall 2018). The paper's Methods state the class,
      since a pooled release labels each row by its gene alone.
    - ``fluorescent_protein_tag``: a fluorescent protein fused in frame to the product
      at the gene's own locus, a reporter of the product's abundance or location rather
      than a purification handle (Kofoed 2015: "LSM1-GFP::HIS3MX from the yeast GFP
      collection", the marker of P-bodies the screen scores). Distinct from
      ``affinity_tag``, whose fused peptide is an affinity handle.
    - ``crispr_interference``: a dead-Cas repressor is guided to the gene; the record
      carries its construct in ``crispr``.
    - ``crispr_activation``: a dead-Cas activator is guided to the gene; the record
      carries its construct in ``crispr``. The direction of a released guide is its
      kind, as it is the class on the placed CRISPR leaves, so there is no second
      field for it.
    - ``rnai_knockdown``: a double-stranded-RNA expression cassette knocks the gene
      down in trans through the RNAi pathway. The source states the class and states
      which genes the cassette's released insert maps to (Crook 2016 Tables 1-3 list
      every BLAST hit of each cDNA-derived cassette, so one cassette names from one to
      ten knocked-down targets, and a target is routinely a chromosome coordinate range
      rather than a gene symbol). The effector is the cassette, not a guide, so no
      ``crispr`` is set; the cassette itself is the added DNA a
      ``GeneAdditionPerturbation`` on the same genotype carries.
    """

    deletion = "deletion"
    heterozygous_deletion = "heterozygous_deletion"
    affinity_tag = "affinity_tag"
    degron = "degron"
    linked_marker = "linked_marker"
    sequence_allele = "sequence_allele"
    truncation = "truncation"
    transposon_insertion = "transposon_insertion"
    crispr_interference = "crispr_interference"
    crispr_activation = "crispr_activation"
    fluorescent_protein_tag = "fluorescent_protein_tag"  # Kofoed 2015 (additive)
    rnai_knockdown = "rnai_knockdown"


RELEASED_KIND_SO: dict[ReleasedKind, tuple[str, str]] = {
    ReleasedKind.deletion: ("SO:0000159", "deletion"),
    ReleasedKind.heterozygous_deletion: ("SO:0000159", "deletion"),
    ReleasedKind.affinity_tag: ("SO:0001218", "transgenic_insertion"),
    ReleasedKind.degron: ("SO:0001218", "transgenic_insertion"),
    ReleasedKind.linked_marker: ("SO:0001218", "transgenic_insertion"),
    ReleasedKind.sequence_allele: ("SO:0001060", "sequence_variant"),
    ReleasedKind.truncation: ("SO:0000159", "deletion"),
    ReleasedKind.transposon_insertion: ("SO:0001218", "transgenic_insertion"),
    ReleasedKind.crispr_interference: ("SO:0001998", "sgRNA"),
    ReleasedKind.crispr_activation: ("SO:0001998", "sgRNA"),
    ReleasedKind.fluorescent_protein_tag: ("SO:0001218", "transgenic_insertion"),
    ReleasedKind.rnai_knockdown: ("SO:0000337", "RNAi_reagent"),
}
"""Sequence Ontology mechanism of each released kind, every pair one the schema
already pins: the deletion leaves' ``deletion``, the marked-allele, degron and
transposon leaves' ``transgenic_insertion``, the generic ``sequence_variant`` of the
AXIS-3 root and the expression-modulation leaves' ``sgRNA``. A truncation removes part
of the gene, which is a deletion. An RNAi knockdown's mechanism is the double-stranded
RNA reagent itself (SO:0000337 ``RNAi_reagent``: "A double stranded RNA duplex, at least
20bp long, used experimentally to inhibit gene function by RNA interference"), the
dsRNA counterpart of the guide the CRISPR kinds pin."""

RELEASED_CRISPR_KINDS: frozenset[ReleasedKind] = frozenset(
    {ReleasedKind.crispr_interference, ReleasedKind.crispr_activation}
)
"""The kinds whose record carries a ``CrisprConstruct``."""

RELEASED_TRANSPOSON_FIELDS: tuple[str, ...] = (
    "barcode",
    "insertion_position",
    "insertion_strand",
    "transposon",
    "library_pool",
)
"""The mapped-insertion fields of :class:`TransposonInsertionPerturbation`, which only a
``transposon_insertion`` record may set."""


class ReleasedIdentifierPerturbation(
    HashableProvenanceGapMixin, GenePerturbation, ModelStrict
):
    """One gene identified only by the identifier its source released.

    ``systematic_gene_name`` is the source's own gene identifier, verbatim (Nichols
    2011: the ECK accession of the row label, ``ECK1963``; Cachera 2023: the ``gene``
    column, ``ADE2``; Goodall 2018: the ``Gene`` symbol, including the nine multi-copy
    insertion-sequence symbols no single BW25113 locus carries), and
    ``perturbed_gene_name`` the source's gene name, verbatim, through the base
    normalization. Nothing is looked up: no assembly or annotation decides whether the
    record exists and no derived identifier is stored, so the record says exactly what
    the release says and the join to a genome is a separate, later act.

    The CLASS is what states that the identifier is unresolved. ``gene_namespace``
    keeps the meaning it has on every gene perturbation, the HOST the study writes its
    strains against (Nichols 2011: "During the entire study, BW25113 is referred to as
    wild-type"; a symbol-named KanMX deletion: the S288C-derived background), and the
    loader states it, since a released identifier proves no namespace. There is
    deliberately no ``released`` member of :class:`GeneIdNamespace`: one value that
    carried both the host and "unresolved" would erase the host.

    ``identifier_kind`` is what the identifier is, as the source writes it (``'ECK
    accession'``, ``'gene symbol'``, ``'JW id'``, ``'gene column entry'``).
    ``strain_label`` is the release's whole strain, row or guide identifier when it
    releases one beyond the gene identifier (``ECK1205/1207/1209-RDLABC``, shared by
    every gene of a multi-gene strain, is what keeps two strains of one gene apart;
    a guide id keeps two guides against one target apart when the spacer alone does
    not), and ``None`` when the gene identifier is the row's whole label.
    ``released_kind`` is what the source says it did to the gene, a value or a typed gap
    (SynLethDB names the gene pair and not the perturbation that made it). A source
    that also releases a gene id stores it verbatim in ``released_gene_id`` with its
    namespace (SynLethDB: the NCBI Entrez id).

    A construct, when the kind has one, is stored as the placed leaf of its technology
    stores it. A ``crispr_interference`` or ``crispr_activation`` record carries its
    ``CrisprConstruct`` in ``crispr``, set exactly for those kinds. A
    ``transposon_insertion`` record may carry the mapped-insertion fields of
    :class:`TransposonInsertionPerturbation` (``barcode``, ``insertion_position``,
    ``insertion_strand``, ``transposon``, ``library_pool``), each verbatim from the
    release and ``None`` when the source releases only gene-level calls; here
    ``insertion_position`` is the coordinate AS RELEASED, on whatever reference the
    source mapped against, since no assembly is consulted. ``cassette`` is the
    selectable marker the source names for the strain (``'kanamycin'``, ``'KanMX'``),
    ``collection`` the strain set it names, ``strain_id`` the background strain it
    names (``'BY4741'``), each verbatim and ``None`` when unstated.

    It is NOT placed under the presence/absence, sequence or expression axis classes,
    because the axis is a property of the kind (a deletion, an affinity tag and a guide
    are all stored here); ``mechanism_so`` gives the Sequence Ontology pair of the kind,
    from :data:`RELEASED_KIND_SO`. One rule governs the name: it is whatever the source
    wrote, non-empty and verbatim. A loader places a record by its form and by what the
    source states: a host identifier whose kind the source states goes on the placed
    leaf of that kind, and every other identifier (a symbol, an accession, a label, or
    a host-form name whose kind is a gap, as SynLethDB's are) comes here. A released
    identifier that does have the form of a host namespace must be the declared host's
    (the base check), so a tag of another strain is never filed under this host.
    """

    description: str = (
        "Gene perturbation identified by the identifier its source released, not "
        "resolved against any assembly or annotation"
    )
    perturbation_type: Literal["released_identifier"] = "released_identifier"
    identifier_kind: str = Field(
        description="what systematic_gene_name is, as the source writes it (e.g. 'ECK "
        "accession', 'gene symbol', 'JW id')"
    )
    strain_label: str | None = Field(
        default=None,
        description="the source's whole strain, row or guide identifier, verbatim, when "
        "it releases one beyond the gene identifier (shared by every gene of a "
        "multi-gene strain); None when the gene identifier is the row's whole label",
    )
    released_kind: ReleasedKind | None = Field(
        description="what the source says it did to the gene; None only with a gap"
    )
    released_gene_id: str | None = Field(
        default=None,
        description="the source's gene identifier, verbatim (SynLethDB: '856882'); "
        "None when the source releases only a name",
    )
    released_gene_id_namespace: ReleasedGeneIdNamespace | None = Field(
        default=None,
        description="the identifier space of released_gene_id; set exactly when it is",
    )
    crispr: CrisprConstruct | None = Field(
        default=None,
        description="the guide + dead-Cas effector of a crispr_interference or "
        "crispr_activation record; None for every other kind",
    )
    barcode: str | None = Field(
        default=None,
        description="the random barcode a transposon_insertion strain is counted by "
        "in a pooled assay; None when the source released no per-strain tag",
    )
    insertion_position: int | None = Field(
        default=None,
        description="1-based position of a transposon insertion as released, on the "
        "reference the source mapped against; None when only gene-level calls were "
        "released",
    )
    insertion_strand: Literal["+", "-"] | None = Field(
        default=None,
        description="orientation of the inserted element as released; None when "
        "unreleased",
    )
    transposon: str | None = Field(
        default=None,
        description="the transposon / delivery vector, verbatim (e.g. 'mariner Himar1', "
        "'Tn5'); None when unsourced",
    )
    library_pool: str | None = Field(
        default=None,
        description="the mutant library sub-pool this strain was screened in, when a "
        "study runs several; a pooled measurement is pool-relative, so the pool joins "
        "the strain identity",
    )
    cassette: str | None = Field(
        default=None,
        description="the selectable marker the source names for the strain, verbatim "
        "(e.g. 'kanamycin', 'KanMX'); None when unstated",
    )
    collection: str | None = Field(
        default=None,
        description="the strain set the source names for this strain, verbatim; None "
        "when the source does not say which of its sets a strain belongs to",
    )
    strain_id: str | None = Field(
        default=None,
        description="the background strain the source names, verbatim (e.g. 'BY4741'); "
        "None when unstated",
    )
    construction: StrainConstruction | None = Field(
        default=None,
        description="accession / lab / batch / plate / well of this strain in its "
        "collection, verbatim, the same strain discriminator the placed deletion leaves "
        "carry; None when the source releases none",
    )

    @field_validator("systematic_gene_name", mode="after")
    @classmethod
    def validate_sys_gene_name(cls, v: str) -> str:
        """The released identifier verbatim: whatever the source wrote, non-empty."""
        if not v or v != v.strip():
            raise ValueError(
                f"systematic_gene_name must be the released identifier verbatim, got "
                f"{v!r}"
            )
        return v

    @field_validator("insertion_position", mode="after")
    @classmethod
    def _validate_position(cls, v: int | None) -> int | None:
        """A released position is 1-based, so it is at least 1."""
        if v is not None and v < 1:
            raise ValueError(f"insertion_position is 1-based, got {v}")
        return v

    @model_validator(mode="after")
    def _check_released(self) -> "ReleasedIdentifierPerturbation":
        """The labels are verbatim; an id travels with its namespace; the kind is set or
        gapped; a construct is set exactly for the kinds that have one.
        """
        _require_value_or_gap(self, ("released_kind",))
        for field in ("identifier_kind", "strain_label", "released_gene_id"):
            value = getattr(self, field)
            if value is None and field != "identifier_kind":
                continue
            if not value or value != value.strip():
                raise ValueError(f"{field} must be a non-empty verbatim string")
        if (self.released_gene_id is None) != (self.released_gene_id_namespace is None):
            raise ValueError(
                "released_gene_id and released_gene_id_namespace are set together"
            )
        if (self.released_kind in RELEASED_CRISPR_KINDS) != (self.crispr is not None):
            raise ValueError(
                "crispr is set exactly when released_kind is crispr_interference or "
                "crispr_activation"
            )
        mapped = [
            name
            for name in RELEASED_TRANSPOSON_FIELDS
            if getattr(self, name) is not None
        ]
        if mapped and self.released_kind is not ReleasedKind.transposon_insertion:
            raise ValueError(
                f"{mapped} are set but released_kind is {self.released_kind!r}; the "
                "mapped-insertion fields belong to a transposon_insertion record"
            )
        return self

    @property
    def mechanism_so(self) -> tuple[str, str] | None:
        """(SO id, SO name) of this perturbation's released kind; None when gapped."""
        if self.released_kind is None:
            return None
        return RELEASED_KIND_SO[self.released_kind]


class NamedAllelePerturbation(SequencePerturbation, ModelStrict):
    """An allele of a yeast gene that its source names and does not otherwise describe.

    SGD annotates an inviable null phenotype on an allele it names (``cdc42-111``,
    ``sac1Δ114-503``, ``hht2-L61P``) and the pinned dump carries no sequence change for
    it, so the record stores the allele name verbatim in ``allele_name`` on the gene's
    systematic name. The SO mechanism is the generic ``sequence_variant`` of the axis
    root: the specific edit is not stated. Two alleles of one gene are two
    perturbations, kept apart by the name. Unlike :class:`ConditionalAllelePerturbation`
    this leaf asserts nothing about how the allele acts.
    """

    description: str = "An allele the source names, with no sequence change stated"
    perturbation_type: Literal["named_allele"] = "named_allele"
    gene_namespace: GeneIdNamespace = Field(
        default=SGD_S288C_NAMESPACE,
        description="the host genome; S288C by default because this leaf's name validator pins the S288C systematic form",
    )
    provenance: str = "engineered"
    allele_name: str = Field(
        description="the allele's name, verbatim, e.g. 'cdc42-111'"
    )
    strain_id: str | None = Field(
        default=None,
        description="the background strain the source names, verbatim; None when "
        "unstated",
    )

    @field_validator("allele_name", mode="after")
    @classmethod
    def validate_allele_name(cls, v: str) -> str:
        """The allele name is a non-empty verbatim string."""
        if not v or v != v.strip():
            raise ValueError(
                f"allele_name must be a non-empty verbatim string, got {v!r}"
            )
        return v


# --------------------------------------------------------------------------- #
# End ADDITIVE (#1045).
# --------------------------------------------------------------------------- #


GenePerturbationType = (
    SgaPerturbationType
    | MeanDeletionPerturbation
    | MarkerDeletionPerturbation
    | DeletionPerturbation  # #988: a deletion whose marker the source does not state
    | KanMxDeletionPerturbation
    | BarcodedKanMxDeletionPerturbation
    | HeterozygousDeletionPerturbation
    | ConditionalAllelePerturbation
    | NatMxDeletionPerturbation
    | CrisprDeletionPerturbation
    | GeneAdditionPerturbation
    | NaturalGeneAbsencePerturbation
    | NaturalGenePresencePerturbation
    | SequenceVariantPerturbation
    | NaturalLossOfFunctionPerturbation  # #987
    | CopyNumberVariantPerturbation
    | EngineeredCopyNumberPerturbation
    | ChromosomeCopyChangeCallPerturbation  # Duveau 2021 aneuploidies (additive)
    | CrisprActivationPerturbation
    | CrisprInterferencePerturbation
    | InduciblePromoterInsertionPerturbation  # Hackett 2020 (additive)
    | PromoterDrivenGeneIntegrationPerturbation  # Zhang 2020 (#990, additive)
    | VariablePromoterReporterPerturbation  # Vaishnav 2022 (#991, additive)
    | RbsVariantPathwayPerturbation  # Farasat 2014 (additive)
    # leaves written for the bacterial hosts first, general since P1 (ontology-unify)
    | DeletionStrainPerturbation
    | TransposonInsertionPerturbation
    | PromoterReplacementPerturbation
    | HeterologousPathwayPerturbation
    | LocusVariantCallPerturbation
    | SiteVariantCallPerturbation
    | SpanDeletionCallPerturbation
    # round-2 leaves (#749, #792); the CRISPRa leaf of #799 folded into the general one
    | MarkedAllelePerturbation
    | DegronPerturbation
    # a gene under the identifier its source released (P3, ontology-unify: the one leaf
    # that replaced the three bacterial released leaves of #691 and the yeast one of
    # #1045), and an allele under the name its source released (#1045)
    | ReleasedIdentifierPerturbation
    | NamedAllelePerturbation
)


class Genotype(ModelStrict):
    """Collection of gene perturbations defining a strain's genotype.

    ``natural_isolate`` (#988) describes a natural isolate's whole genome where the
    perturbations cannot: its ploidy, zygosity, aneuploidy and manipulation. It is
    ``None`` for every other genotype and is then left out of the dump, so a genotype
    without it serializes exactly as it did before the field existed.
    """

    perturbations: list[GenePerturbationType] = Field(description="Gene perturbation")
    natural_isolate: NaturalIsolateDescriptor | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="the natural isolate's genome-wide annotation (ploidy, zygosity, "
        "aneuploidy, manipulation); None for a genotype that is not a natural isolate",
    )

    @model_validator(mode="after")
    def _one_isolate(self) -> "Genotype":
        """A natural isolate's perturbations that name a strain all name that isolate."""
        if self.natural_isolate is None:
            return self
        isolate = self.natural_isolate.isolate
        others = sorted(
            {
                str(strain)
                for p in self.perturbations
                if (strain := getattr(p, "strain_id", None)) is not None
                and strain != isolate
            }
        )
        if others:
            raise ValueError(
                f"natural isolate {isolate!r} carries perturbations of {others}"
            )
        return self

    @field_validator("perturbations", mode="after")
    @classmethod
    def sort_perturbations(
        cls, perturbations: list[GenePerturbationType]
    ) -> list[GenePerturbationType]:
        """Sort perturbations by gene name, type, and perturbed name for stable order."""
        return sorted(
            perturbations,
            key=lambda p: (
                p.systematic_gene_name,
                p.perturbation_type,
                p.perturbed_gene_name,
            ),
        )

    @property
    def systematic_gene_names(self) -> list[str]:
        """Return systematic gene names ordered by systematic gene name."""
        sorted_perturbations = sorted(
            self.perturbations, key=lambda p: p.systematic_gene_name
        )
        return [p.systematic_gene_name for p in sorted_perturbations]

    @property
    def perturbed_gene_names(self) -> list[str]:
        """Return perturbed gene names ordered by systematic gene name."""
        sorted_perturbations = sorted(
            self.perturbations, key=lambda p: p.systematic_gene_name
        )
        return [p.perturbed_gene_name for p in sorted_perturbations]

    @property
    def perturbation_types(self) -> list[str]:
        """Return perturbation types ordered by systematic gene name."""
        sorted_perturbations = sorted(
            self.perturbations, key=lambda p: p.systematic_gene_name
        )
        return [p.perturbation_type for p in sorted_perturbations]

    def __len__(self) -> int:
        """Return the number of perturbations."""
        return len(self.perturbations)

    # we would use set, but need serialization to be a list
    def __eq__(self, other: object) -> bool:
        """Return True if both genotypes contain the same set of perturbations."""
        if not isinstance(other, Genotype):
            return NotImplemented

        return (
            set(self.perturbations) == set(other.perturbations)
            and self.natural_isolate == other.natural_isolate
        )


def heterozygous_deletion_functional_copies(
    background: EukaryoticStrainBackground,
    perturbation: HeterozygousDeletionPerturbation,
) -> int | None:
    """Functional copies left at the deleted locus, respecting the background.

    In a diploid background with no allele at the locus the answer is 1 (the usual
    HIP haploinsufficiency case). Where the background is already null on both copies
    (BY4743 ``his3Δ1/his3Δ1``) it is 0, before and after. Where the background is
    heterozygous (``LYS2/lys2Δ0``) it depends on which allele the cassette replaced:
    1 if ``replaced_allele`` names the null background allele, 0 if it names anything
    else (the functional copy). ``None`` means the record does not determine it: the
    background is heterozygous at the locus and ``replaced_allele`` is unset.
    """
    if background.ploidy != "diploid":
        raise ValueError("a heterozygous deletion needs a diploid background")
    gene = perturbation.systematic_gene_name
    before = background.functional_copies(gene)
    null_het = [
        a
        for a in background.alleles_at(gene)
        if not a.functional and a.zygosity is Zygosity.heterozygous
    ]
    if before == 0:
        return 0
    if not null_het:
        return before - 1
    if perturbation.replaced_allele is None:
        return None
    if perturbation.replaced_allele in {a.allele_name for a in null_het}:
        return before
    return before - 1


# Environment
# ``Media`` is defined below (after ``Compound`` / ``Concentration``, which its
# component-based form depends on) and before ``Environment`` (its only consumer).
# See the "Media as COMPONENTS" block.


class TemperatureUnit(StrEnum):
    """UO-aligned temperature units (typed, not a free string) -- G2 unit typing."""

    celsius = "Celsius"
    kelvin = "Kelvin"
    fahrenheit = "Fahrenheit"


class Temperature(BaseModel):
    """Temperature value with a typed unit (defaults to Celsius)."""

    value: float  # Renamed from scalar to value
    unit: TemperatureUnit = TemperatureUnit.celsius

    @model_validator(mode="after")
    def check_temperature(self) -> "Temperature":
        """Validate that a Celsius temperature is not below absolute zero."""
        if self.unit is TemperatureUnit.celsius and self.value < -273:
            raise ValueError("Temperature cannot be below -273 degrees Celsius")
        return self


# --------------------------------------------------------------------------- #
# Environmental-perturbation ontology (parallel to the gene-perturbation
# ontology). A GenePerturbation is an edit to the genome vs S288C; an
# EnvironmentPerturbation is an edit to the growth environment vs the base
# medium along TWO axes:
#   - SmallMoleculePerturbation -- an added chemical SPECIES (drug / acid /
#     alcohol / salt / oxidant), identified by a typed ``Compound`` and dosed at a
#     ``Concentration``.
#   - EnvironmentPhysicalPerturbation -- a neutral, scalar physical FACTOR (pH /
#     osmolarity / carbon source), NOT a compound and NOT a consequence.
# Temperature is NOT a perturbation leaf: it is carried on
# ``Environment.temperature`` (one canonical encoding, M2). A perturbation names
# the EDIT, never its phenotypic consequence (M1); "is it stress?" /
# sensitive-vs-tolerant is an ``EnvironmentResponsePhenotype`` property, and a
# compound's mode of action is a ChEBI ROLE on its ``Compound``.
# ``perturbation_type`` is the discriminator; concrete leaves set it.
# Design: ``[[torchcell.datamodels.environment-perturbation]]``.
# --------------------------------------------------------------------------- #
INCHIKEY_PATTERN = r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$"
CHEBI_ID_PATTERN = r"^CHEBI:\d+$"


class ConcentrationUnit(StrEnum):
    """UO-aligned units for a dose / physical-factor magnitude (G2 unit typing).

    A typed enum (never a free string) so 'uM' / 'µM' / 'micromolar' can never
    silently coexist across datasets. Temperature units live on ``TemperatureUnit``.

    ``percent`` is a percent the source reports WITHOUT stating v/v or w/v; never a
    substitute for ``percent_v_v`` / ``percent_w_v`` when the source states the basis.
    """

    molar = "M"
    millimolar = "mM"
    micromolar = "uM"
    nanomolar = "nM"
    percent_v_v = "percent_v/v"
    percent_w_v = "percent_w/v"
    # no molar conversion exists for a basis-free percent (the basis and a density are
    # not reported), so a consumer computing a log10 molar leaves it None
    percent = "percent"
    ug_per_ml = "ug/mL"
    # --- begin Czajka 2022: a microgram-per-litre dose, stored on its released basis -- #
    # Czajka 2022 releases the PSP selection antibiotic as "kanamycin (50 ug/L)".
    # ug/L is a legitimate released basis; converting it to ug/mL would restate the
    # number, so, as with mg_N/L (De Chiara 2022) and fold_change (Niu 2019), the
    # released basis gets its own member rather than being converted or dropped.
    ug_per_l = "ug/L"
    # --- end Czajka 2022 ---------------------------------------------------------- #
    g_per_l = "g/L"
    ph = "pH"  # dimensionless -log10[H+]; magnitude unit for a PhysicalFactor.ph edit
    # --- begin De Chiara 2022: a nitrogen-equivalent dose ------------------------- #
    # Milligrams of NITROGEN per litre, not of the compound: an alternative nitrogen
    # source dosed so every source supplies the same nitrogen (De Chiara 2022: "the
    # alternative nitrogen source at growth yield limiting concentrations (30 mg N
    # l-1)"). Converting it to a compound mass needs the compound's nitrogen content,
    # which the source does not do, so the dose is stored on the basis it was set on.
    mg_nitrogen_per_l = "mg_N/L"
    # --- end De Chiara 2022 ------------------------------------------------------- #
    # --- begin Niu 2019: a dimensionless ratio to a reference ---------------------- #
    # A product quantity released only as a FOLD CHANGE over the source's own reference
    # (Niu 2019: 40 pinene cells, "the ratio of pinene titer with CRISPRa and without",
    # no absolute titer anywhere in that arm). The number is dimensionless, so no
    # concentration unit is true of it and a molar conversion does not exist; it is
    # stored on the scale the source set it on, with the reference at 1.0.
    fold_change = "fold_change"
    # --- end Niu 2019 ------------------------------------------------------------- #


class DoseBasis(StrEnum):
    """How a dose was SET when the molar value is not released (dose PROVENANCE, not a
    phenotypic consequence): a target-inhibition endpoint or an explicit fixed dose.
    """

    IC30 = "IC30"
    IC50 = "IC50"
    MIC = "MIC"
    fixed = "fixed"
    reduced_from_standard = "reduced_from_standard"  # a partial drop-out: the recipe level lowered by an amount the source does not state


class PhysicalFactor(StrEnum):
    """A neutral, scalar physical/physiological environment variable.

    NOT a compound, NOT a consequence word. Temperature is deliberately ABSENT --
    it is carried on ``Environment.temperature`` (single canonical encoding, M2),
    never duplicated as a perturbation.

    - ``nutrient_dropout``: a normally-present medium nutrient is REMOVED (amino-acid or
      vitamin drop-out). The removed nutrient is named on the perturbation's ``agent``
      ``Compound`` (e.g. L-lysine), so a dropout joins on the SAME compound entity a
      dataset that ADDS that nutrient would use.
    - ``radiation``: ionizing/UV irradiation dose (``magnitude`` in the dose unit when
      released; qualitative when only 'irradiated' is reported).
    - ``dissolved_oxygen``: a dissolved-oxygen setpoint the culture is held at
      (``magnitude`` the released value in its released unit, e.g. Public K-12's
      ``aerobic(30% DO)`` as 30 ``percent``), beside ``Environment.aerobicity``, which
      states the regime the setpoint holds (#1045).
    """

    ph = "pH"
    osmolarity = "osmolarity"
    carbon_source = "carbon_source"
    nitrogen_source = "nitrogen_source"
    ionic_strength = "ionic_strength"
    nutrient_dropout = "nutrient_dropout"
    radiation = "radiation"
    # --- begin #1045 part 3 ------------------------------------------------------ #
    dissolved_oxygen = "dissolved_oxygen"
    # --- end #1045 part 3 -------------------------------------------------------- #


class Compound(ProvenanceGapMixin):
    """Chemical identity of a small molecule, keyed by a canonical InChIKey.

    Identity is carried by stable, resolvable identifiers -- not the human name alone.
    ``inchikey`` (the canonical hash of the standard InChI) is the primary key;
    ``pubchem_cid`` / ``chebi_id`` are redundant cross-references; ``smiles`` / ``inchi``
    are auxiliary structure strings. ``roles`` holds ChEBI ROLE terms (the compound's
    mode of action / chemical role, e.g. 'oxidising agent') -- the ontology home for a
    compound's biological role, REPLACING the deleted ``stress_category`` consequence
    field (M1). Only ``name`` is required; identifiers are filled as SOURCED, never
    guessed (provenance discipline).
    """

    name: str = Field(description="human-readable compound name, e.g. 'isobutanol'")
    inchikey: str | None = Field(
        default=None,
        description="canonical InChIKey (14-10-1 blocks), the primary identity key",
    )
    inchi: str | None = Field(
        default=None, description="standard InChI string; None if unknown"
    )
    smiles: str | None = Field(
        default=None,
        description="canonical SMILES (auxiliary structure); None if unknown",
    )
    pubchem_cid: int | None = Field(
        default=None,
        description="PubChem CID as an integer, e.g. 6560; None if unmapped",
    )
    chebi_id: str | None = Field(
        default=None, description="ChEBI CURIE, e.g. 'CHEBI:16236'; None if unmapped"
    )
    roles: list[str] = Field(
        default_factory=list,
        description="ChEBI role terms (mode of action / chemical role); empty if unknown",
    )

    @field_validator("inchikey", mode="after")
    @classmethod
    def _validate_inchikey(cls, v: str | None) -> str | None:
        """InChIKey, when present, has the canonical 14-10-1 block form."""
        if v is not None and not re.match(INCHIKEY_PATTERN, v):
            raise ValueError(
                f"invalid InChIKey {v!r}; expected 'XXXXXXXXXXXXXX-XXXXXXXXXX-X'"
            )
        return v

    @field_validator("chebi_id", mode="after")
    @classmethod
    def _validate_chebi_id(cls, v: str | None) -> str | None:
        """ChEBI id, when present, is a well-formed ``CHEBI:NNNN`` CURIE."""
        if v is not None and not re.match(CHEBI_ID_PATTERN, v):
            raise ValueError(f"invalid ChEBI id {v!r}; expected 'CHEBI:NNNN'")
        return v

    @field_validator("pubchem_cid", mode="after")
    @classmethod
    def _validate_pubchem_cid(cls, v: int | None) -> int | None:
        """PubChem CID, when present, is a positive integer."""
        if v is not None and v < 1:
            raise ValueError(f"pubchem_cid must be a positive integer, got {v}")
        return v


class Concentration(ModelStrict):
    """A dose of an environmental agent: a numeric value+unit and/or a target-basis.

    Used for both a small-molecule ``concentration`` and a physical-factor
    ``magnitude`` (a generic value+unit record). Either a numeric ``value`` (with a
    typed ``unit``) or a ``basis`` (how the dose was set, e.g. an ``IC30`` target) must
    be present -- screens routinely fix a compound at its IC30 without releasing the
    per-compound molar value, so ``value`` may be ``None`` while ``basis=IC30``.
    """

    value: float | None = Field(
        default=None,
        description="numeric dose; None when only a target-inhibition basis is known",
    )
    unit: ConcentrationUnit | None = Field(
        default=None, description="typed UO-aligned unit; required when value is set"
    )
    basis: DoseBasis | None = Field(
        default=None,
        description="how the dose was set (dose provenance), e.g. IC30 | IC50 | fixed",
    )

    @model_validator(mode="after")
    def _check(self) -> "Concentration":
        """Require a numeric value+unit or a basis; value must be non-negative."""
        if self.value is None and self.basis is None:
            raise ValueError("Concentration needs at least a numeric value or a basis")
        if self.value is not None:
            if self.unit is None:
                raise ValueError("a numeric concentration value requires a unit")
            if self.value < 0:
                raise ValueError("concentration value must be non-negative")
        return self


class Solvent(ModelStrict):
    """The vehicle a compound was dissolved in and its final fraction in the medium.

    ``compound`` optionally carries the vehicle's typed chemical identity (a reused
    ``Compound``); ``name`` remains the plain label for the common case. A vehicle the
    source does not state (Hoepfner's concentrated stocks above the 200 uM solubility
    ceiling of its 2% DMSO normalization) is ``SmallMoleculePerturbation.solvent=None``
    with a ``ProvenanceGap`` on ``solvent``; this class is not itself a gap carrier
    because it sits in the schema closure of every small-molecule dataset (#507).
    """

    name: str = Field(description="solvent name, e.g. 'DMSO' | 'water' | 'ethanol'")
    percent: float | None = Field(
        default=None,
        description="final solvent fraction in the medium, percent v/v (e.g. 1.0 = 1%)",
    )
    compound: Compound | None = Field(
        default=None,
        description="typed chemical identity of the vehicle; None if plain",
    )


# --------------------------------------------------------------------------- #
# Media as COMPONENTS (provenance-first). A base medium resolves to a list of
# typed ``MediaComponent`` ingredients -- each a reused ``Compound`` (ChEBI /
# InChIKey / SMILES when sourced) at a ``Concentration`` -- plus deliberately
# omitted ``dropouts``. ``ComponentDefinition`` marks each ingredient's identity
# completeness so an under-characterized medium stays queryable (``open_gaps``)
# and fillable later; the amount axis is orthogonal (``concentration=None`` ==
# amount not yet sourced). ``is_synthetic`` records defined-by-construction
# (SD/SC/YNB) vs natural/complex (YPD, corn steep liquor) -- orthogonal to how
# well the composition is known (a natural medium mass-spec'd into ``defined``
# components is still ``is_synthetic=False``). Selection agents (canavanine /
# G418 / clonNAT) are COMPONENTS, not ``EnvironmentPerturbation``s: they are
# constant to the medium, not the studied edit -- a documented stopgap for the
# absent genotype x medium mechanistic layer (see the media dendron note). A
# future cobra/AMICI adapter maps components -> exchange bounds / species; those
# model conventions do NOT live here.
# Design: ``[[torchcell.datamodels.media-components]]``.
# --------------------------------------------------------------------------- #


class MediaComponentRole(StrEnum):
    """Functional role of a medium component (never a phenotypic consequence)."""

    carbon_source = "carbon_source"
    nitrogen_source = "nitrogen_source"
    amino_acid = "amino_acid"
    nucleobase = "nucleobase"
    vitamin = "vitamin"
    trace_element = "trace_element"
    bulk_salt = "bulk_salt"
    buffer = "buffer"
    selection_agent = "selection_agent"
    gelling_agent = "gelling_agent"
    complex_ingredient = "complex_ingredient"
    other = "other"


class ComponentDefinition(StrEnum):
    """Identity/composition completeness of a component (the 'what is it' axis).

    Orthogonal to the amount axis (``MediaComponent.concentration is None`` means
    the amount is not yet sourced). ``composition_deferred`` is a DEFINED sub-mix
    we have not expanded (commercial YNB, the SC 'amino-acid supplement'),
    resolvable from a cited protocol -> follow ``defers_to``.
    ``intrinsically_undefined`` is a batch-variable biological digest (peptone,
    yeast extract, corn steep liquor) that no recipe fully pins; if later
    mass-spec'd, its measured constituents become their own ``defined`` components.
    """

    defined = "defined"
    composition_deferred = "composition_deferred"
    intrinsically_undefined = "intrinsically_undefined"


class MediaComponent(ModelStrict):
    """One ingredient of a medium: a (possibly undefined) compound at a dose.

    Reuses the typed ``Compound`` (name-only when undefined; InChIKey / ChEBI /
    SMILES filled as SOURCED) and ``Concentration``. ``provenance`` is a LIST of
    ``SourcedValue`` (quote + sha256): a component's value can be corroborated by
    several papers, and the paper we READ may differ from the one that ORIGINATES
    the recipe. ``defers_to`` names cited papers holding a fuller/original
    definition not yet mirrored+quoted; following one promotes it into
    ``provenance`` and can flip ``definition`` to ``defined``.
    """

    compound: Compound
    role: MediaComponentRole
    concentration: Concentration | None = Field(
        default=None, description="amount in the final medium; None if not yet sourced"
    )
    definition: ComponentDefinition = Field(
        default=ComponentDefinition.defined,
        description="identity completeness; drives open_gaps + is_fully_characterized",
    )
    provenance: list[SourcedValue] = Field(
        default_factory=list,
        description="sourced (quote+sha256) justifications; a LIST for corroboration "
        "+ deferral-chain traceability",
    )
    defers_to: list[str] = Field(
        default_factory=list,
        description="citation_keys of papers holding a fuller/original definition not "
        "yet mirrored+quoted; follow to fill a composition_deferred gap",
    )
    note: str | None = Field(
        default=None, description="gap detail / mechanism / role rationale"
    )


class Media(ProvenanceGapMixin):
    """Growth medium resolved to typed COMPONENTS (provenance-first).

    ``name`` + ``state`` remain the human label; ``is_synthetic`` (REQUIRED)
    records defined-by-construction vs natural/complex; ``components`` is the
    compositional breakdown; ``dropouts`` are auxotrophic components deliberately
    OMITTED (recorded so 'omitted' is distinguishable from 'not yet listed').
    ``is_fully_characterized`` / ``open_gaps`` make under-definition queryable.

    A medium the source never states is still a ``Media`` (#901, #902, #903):
    ``Environment.media`` stays required, and each of ``name``, ``state`` and
    ``is_synthetic`` is stated or ``None`` beside a ``ProvenanceGap`` naming that
    field, its reason and where we looked (``_stated_or_gapped``). So SynLethDB's
    aggregated pairs, whose release carries no condition field, and an SGD phenotype
    annotation with no condition property store a medium whose gaps say exactly that,
    never a guessed YPD and never a free-text stand-in. A partly stated medium gaps
    only what is missing: SGD's "YPD with 2% glucose" states a name, not a physical
    state. ``media_identity`` keys a gapped medium by its gaps, so an absence never
    merges with a stated medium or with another source's absence.

    ``dropout_roles`` (lane X, 2026-10-15) is the ROLE-level counterpart of ``dropouts``: a release
    that states a nutrient CLASS is absent without naming the compound removed
    (YeastPhenome's ``SC (-C)``, ``SD + His + Leu + Lys + Ura, -N``). A fully listed
    composition states such an absence by having no component in that role
    (``M9_NOCARBON_WETMORE2015``), but an unlisted one cannot: ``components=[]`` already
    means "composition not yet entered", so a carbon-free medium and a medium whose
    recipe was never entered are the same bytes without this field. It is the same
    "omitted is distinguishable from not yet listed" rule one level up.
    """

    # --- begin #901/#902/#903: a typed gap on the medium ------------------------ #
    # The medium's label as the source states it; None ONLY with a
    # ProvenanceGap(field='name') when the source names no medium. Required, no default.
    name: str | None
    # solid, liquid or gas; None ONLY with a ProvenanceGap(field='state') when the
    # source states no physical state. Required, no default.
    state: str | None
    is_synthetic: bool | None = Field(
        description="True = chemically defined by construction (SD/SC/YNB/SGA); "
        "False = natural/complex (YPD, corn steep liquor). Orthogonal to how well "
        "the composition is characterized. None ONLY with a ProvenanceGap"
        "(field='is_synthetic') when the source states no medium to classify."
    )
    # --- end #901/#902/#903 ------------------------------------------------------ #
    base_medium: str | None = Field(
        default=None,
        description="canonical base label for grouping, e.g. 'SD_MSG' | 'YNB' | 'SC' | 'YPD'",
    )
    components: list[MediaComponent] = Field(
        default_factory=list,
        description="compositional breakdown; empty = composition not yet entered",
    )
    dropouts: list[Compound] = Field(
        default_factory=list,
        description="auxotrophic components deliberately OMITTED (e.g. -His/-Arg/-Lys/-Ura)",
    )
    # --- begin lane X: a role-level omission the release states without a compound --- #
    dropout_roles: list[MediaComponentRole] = Field(
        default_factory=list,
        exclude_if=lambda v: not v,
        description="functional ROLES the source states are omitted without naming the "
        "compound removed (YeastPhenome's 'SC (-C)' carbon-free SC, 'SD ..., -N'). "
        "``dropouts`` holds a named compound; this holds the closed-vocabulary role when "
        "the release names only the class. Empty = the source states no role-level "
        "omission, which is every medium that predates the field, and then left out of "
        "the dump, so such a medium serializes to exactly the bytes it did before the "
        "field existed and every content-addressed id over it is unchanged (the "
        "Environment.growth_phase precedent). Part of media identity when non-empty, so "
        "a carbon-free medium is not the node its complete base is.",
    )
    # --- end lane X ----------------------------------------------------------------- #
    provenance: list[SourcedValue] = Field(
        default_factory=list,
        description="recipe-level sourced justifications for the medium as a whole",
    )

    @field_validator("state", mode="after")
    @classmethod
    def validate_state(cls, v: str | None) -> str | None:
        """Validate that a stated state is one of solid, liquid, or gas."""
        if v is not None and v not in ["solid", "liquid", "gas"]:
            raise ValueError('state must be one of "solid", "liquid", or "gas"')
        return v

    # --- begin lane X: a role-level omission the release states without a compound --- #
    @field_validator("dropout_roles", mode="after")
    @classmethod
    def validate_dropout_roles_unique(
        cls, v: list[MediaComponentRole]
    ) -> list[MediaComponentRole]:
        """A role is omitted once; a repeat is a parse bug, not a stronger statement."""
        if len(set(v)) != len(v):
            raise ValueError(f"dropout_roles repeats a role: {[r.value for r in v]}")
        return v

    @model_validator(mode="after")
    def _a_dropped_role_is_not_also_filled(self) -> "Media":
        """A role cannot be both filled by a component and declared omitted.

        The ``ProvenanceGapMixin`` invariant one level up: you cannot store a value and
        declare it missing. A medium that swapped one carbon source for another states
        that as ``dropouts`` (the named compound removed) plus the new ``components``
        line, never as a role this medium still fills.
        """
        filled = {component.role for component in self.components}
        contradicted = sorted(
            role.value for role in self.dropout_roles if role in filled
        )
        if contradicted:
            raise ValueError(
                f"dropout_roles declares {contradicted} omitted but components fill "
                "the same role(s) (cannot both state a component and declare its role "
                "absent)"
            )
        return self

    # --- end lane X ----------------------------------------------------------------- #

    # --- begin #901/#902/#903: a typed gap on the medium ------------------------ #
    @model_validator(mode="after")
    def _stated_or_gapped(self) -> "Media":
        """Each label field is stated or carries a typed gap; never a silent ``None``.

        The mixin enforces the converse (a gapped field must be ``None``).
        """
        _require_value_or_gap(self, ("name", "state", "is_synthetic"))
        return self

    @property
    def stated_name(self) -> str:
        """The name the source states; raises for a medium whose name is a typed gap.

        For code that builds or reads a medium it knows to be named (a loader's own
        library medium, an FBA expansion of one): a gapped medium has no label to
        stand in, so it is refused by name rather than spelled ``"None"``.
        """
        if self.name is None:
            raise ValueError(
                "this medium's name is a typed ProvenanceGap; it has no stated name"
            )
        return self.name

    # --- end #901/#902/#903 ------------------------------------------------------ #

    @property
    def is_fully_characterized(self) -> bool:
        """True iff every listed component has a defined identity AND a concentration."""
        return bool(self.components) and all(
            c.definition is ComponentDefinition.defined and c.concentration is not None
            for c in self.components
        )

    @property
    def open_gaps(self) -> list[str]:
        """Component names still needing a fuller definition or a concentration."""
        return [
            c.compound.name
            for c in self.components
            if c.definition is not ComponentDefinition.defined
            or c.concentration is None
        ]


class EnvironmentPerturbation(ProvenanceGapMixin):
    """Base: a defined change to the growth environment vs the base medium.

    A gap carrier: a dose whose molar value the primary never states, or a solvent
    it never names, is declared as a typed ``ProvenanceGap`` on that field rather
    than left as a silent ``None``.
    """

    perturbation_type: str
    description: str


class SmallMoleculePerturbation(EnvironmentPerturbation, ModelStrict):
    """An added chemical SPECIES (drug, acid, alcohol, salt, oxidant, ...).

    Covers any medium-borne small molecule dosed at a ``Concentration`` or a target
    basis (e.g. IC30). Chemical identity is a typed ``Compound`` (keyed by InChIKey);
    the compound's mode of action / physiological role is a ChEBI ROLE on
    ``compound.roles`` -- there is deliberately NO consequence field (the former
    ``stress_category`` was a category error, M1). Whether the strain is sensitive or
    tolerant is an ``EnvironmentResponsePhenotype`` property, not part of the edit.
    """

    perturbation_type: Literal["small_molecule"] = "small_molecule"
    description: str = "Small-molecule compound added to the base medium"
    compound: Compound = Field(
        description="typed chemical identity of the added species"
    )
    concentration: Concentration = Field(
        description="dose (numeric value+unit and/or basis such as IC30)"
    )
    solvent: Solvent | None = Field(
        default=None,
        description="vehicle the compound was delivered in; None if dissolved directly",
    )


class EnvironmentPhysicalPerturbation(EnvironmentPerturbation, ModelStrict):
    """A neutral, scalar physical/physiological environment FACTOR (pH, osmolarity, ...).

    Use when the edit is a physical variable rather than a specific added compound --
    e.g. a shift in medium pH or osmolarity, or a change of carbon source. ``factor``
    names the neutral variable (never a consequence word); ``magnitude`` gives its
    typed value+unit when quantitative; ``agent`` optionally names the chemical species
    that realizes the factor (e.g. the salt used to set osmolarity) as a reused
    ``Compound``. Temperature is NOT here -- it lives on ``Environment.temperature``.
    When a single named compound IS the edit (NaCl, H2O2, ethanol), prefer
    ``SmallMoleculePerturbation``.
    """

    perturbation_type: Literal["environment_physical"] = "environment_physical"
    description: str = "Scalar physical/physiological environment factor"
    factor: PhysicalFactor = Field(description="the neutral physical variable changed")
    magnitude: Concentration | None = Field(
        default=None,
        description="typed value+unit of the factor; None for a purely qualitative change",
    )
    agent: Compound | None = Field(
        default=None,
        description="chemical species realizing the factor (e.g. the salt for osmolarity)",
    )


class BiologicAgentClass(StrEnum):
    """Material class of a proteinaceous / biologic agent added to the medium.

    Identity of a biologic is carried by sequence / UniProt, NOT an InChIKey -- which is
    exactly why it cannot be a ``SmallMoleculePerturbation``.

    - ``peptide``: a short (ribosomal or synthetic) peptide, e.g. an antimicrobial plant
      defensin.
    - ``protein``: a full-length protein / enzyme.
    - ``antibody``: an immunoglobulin or antibody fragment.
    - ``toxin``: a proteinaceous toxin as an ADDED agent (never a phenotypic consequence).
    """

    peptide = "peptide"
    protein = "protein"
    antibody = "antibody"
    toxin = "toxin"


class BiologicPerturbation(EnvironmentPerturbation, ModelStrict):
    """An added BIOLOGIC agent (peptide / protein / antibody / toxin).

    Use when the medium-borne agent is proteinaceous rather than a small molecule: its
    identity is a sequence / UniProt accession, not an InChIKey, so a ``Compound`` (keyed
    by InChIKey) cannot represent it. Names the EDIT (the agent ADDED); whether the strain
    is sensitive or tolerant is an ``EnvironmentResponsePhenotype`` property, never part of
    the edit (M1). Mirrors ``SmallMoleculePerturbation`` on the biologic axis.
    """

    perturbation_type: Literal["biologic"] = "biologic"
    description: str = (
        "Biologic (peptide/protein/antibody/toxin) agent added to the medium"
    )
    agent_class: BiologicAgentClass = Field(
        description="material class of the biologic agent added"
    )
    name: str = Field(description="agent name, e.g. 'plant defensin DmAMP1'")
    uniprot_id: str | None = Field(
        default=None, description="UniProt accession of the agent; None if unmapped"
    )
    sequence: str | None = Field(
        default=None, description="amino-acid sequence of the agent; None if unknown"
    )
    concentration: Concentration = Field(
        description="dose (numeric value+unit and/or basis)"
    )


class PhagePerturbation(EnvironmentPerturbation, ModelStrict):
    """A bacteriophage added to the culture, dosed as a multiplicity of infection.

    A virion is none of the other three environment leaves: it has no InChIKey (so not a
    ``SmallMoleculePerturbation``), it is not a scalar physical factor, and it is a
    replicating nucleoprotein particle rather than a peptide, protein, antibody or toxin
    (so not a ``BiologicPerturbation``, whose ``BiologicAgentClass`` would misstate it).
    Its identity is the phage itself: ``name`` as the source writes it, plus the NCBI
    taxon and the genome accession when the source states them.

    The dose is NOT a ``Concentration``. A multiplicity of infection is a dimensionless
    ratio of two counts (plaque-forming units per cell at the start of the assay), and a
    ``ConcentrationUnit`` member for it would make a particle-to-cell ratio look like a
    dose unit. ``multiplicity_of_infection`` carries that ratio in its own field and
    ``titer_pfu_per_ml`` the phage concentration in the culture, each in the unit its
    name states. A phage challenge always has a dose, so an unstated MOI is a typed
    ``ProvenanceGap``, never a silent ``None``. Whether the strain resisted is an
    ``EnvironmentResponsePhenotype`` property, never part of the edit (M1).
    """

    perturbation_type: Literal["phage"] = "phage"
    description: str = "Bacteriophage added to the culture"
    name: str = Field(
        description="phage name as the source gives it, verbatim (e.g. 'T4', "
        "'lambda cI857')"
    )
    family: str | None = Field(
        default=None,
        description="viral family as the source states it, verbatim (e.g. "
        "'Myoviridae'); None when unstated",
    )
    genome_type: str | None = Field(
        default=None,
        description="nucleic-acid type of the phage genome as stated (e.g. 'dsDNA')",
    )
    ncbi_taxid: int | None = Field(
        default=None,
        description="NCBI Taxonomy id of the phage, when the source names it",
    )
    genome_accession: str | None = Field(
        default=None,
        description="nucleotide accession of the phage genome, when the source names it",
    )
    multiplicity_of_infection: float | None = Field(
        default=None,
        description="the dose, unit MOI: plaque-forming units per cell at the start of "
        "the assay (dimensionless). None only with a ProvenanceGap",
    )
    titer_pfu_per_ml: float | None = Field(
        default=None,
        description="phage in the culture at the start of the assay, unit pfu/mL; None "
        "when unstated",
    )
    host_of_propagation: str | None = Field(
        default=None,
        description="the strain the phage stock was propagated on, verbatim, when stated",
    )

    @field_validator("name", mode="after")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        """A phage name is a non-empty verbatim string."""
        if not v or v != v.strip():
            raise ValueError(f"phage name must be non-empty and verbatim, got {v!r}")
        return v

    @model_validator(mode="after")
    def _check_dose(self) -> "PhagePerturbation":
        """The dose is stated or gapped; every stated count is positive and finite."""
        _require_value_or_gap(self, ("multiplicity_of_infection",))
        for field in ("multiplicity_of_infection", "titer_pfu_per_ml"):
            value = getattr(self, field)
            if value is not None and not (math.isfinite(value) and value > 0):
                raise ValueError(f"PhagePerturbation.{field} must be > 0, got {value}")
        if self.ncbi_taxid is not None and self.ncbi_taxid < 1:
            raise ValueError(f"ncbi_taxid must be positive, got {self.ncbi_taxid}")
        return self


# --------------------------------------------------------------------------- #
# A physical exposure whose DOSE is not a concentration (issue #749 item 3).
#
# Follows ``PhagePerturbation``'s precedent exactly: a dose that is not a
# concentration gets its own named field rather than a new ``ConcentrationUnit``
# member that would make a time look like a dose unit. Additive, a sibling of the
# other environment leaves, and nothing above it is edited.
# --------------------------------------------------------------------------- #
class PhysicalExposurePerturbation(EnvironmentPerturbation, ModelStrict):
    """A timed physical exposure (irradiation, heat shock, ...) dosed by time or fluence.

    ``EnvironmentPhysicalPerturbation`` carries a scalar factor whose magnitude is a
    ``Concentration``, which works for pH and osmolarity and fails for an exposure: a
    UV dose is an irradiance times a time, and when a release states only the time there
    is no concentration to write. Shiver 2016 releases its UV conditions as
    ``UV [12 sec] {4}`` with no irradiance anywhere in the paper or its SI, measured over
    every text-searchable mirrored file, so no fluence exists to compute.

    The fix is the one ``PhagePerturbation`` already made for the multiplicity of
    infection: the dose takes its own field in the unit its name states, instead of a
    ``ConcentrationUnit`` member (``sec``, ``J/m2``) that would make an exposure time
    look like a concentration. ``factor`` reuses the ``PhysicalFactor`` vocabulary so a
    radiation exposure and a qualitative ``EnvironmentPhysicalPerturbation(factor=
    radiation)`` name the same variable.

    An exposure always HAS a dose, so one of the three dose fields is stated or the
    absent one is a typed ``ProvenanceGap``, never a silent ``None``. The three are not
    redundant: a release may state the time alone (Shiver), the fluence alone, or the
    irradiance and the time from which a fluence follows. No cross-field arithmetic is
    asserted, because an irradiance a source reports may be nominal or time-averaged and
    multiplying it would manufacture a fluence the source never released.
    """

    perturbation_type: Literal["physical_exposure"] = "physical_exposure"
    description: str = (
        "Timed physical exposure dosed by duration, irradiance or fluence"
    )
    factor: PhysicalFactor = Field(
        description="the neutral physical variable the culture was exposed to, from the "
        "same vocabulary the scalar physical leaf uses (e.g. ``radiation``)"
    )
    exposure_duration_seconds: float | None = Field(
        default=None,
        description="how long the exposure lasted, unit seconds; None only with a "
        "ProvenanceGap",
    )
    irradiance_w_per_m2: float | None = Field(
        default=None,
        description="the delivered power per area, unit W/m^2, when the source states "
        "it; None only with a ProvenanceGap",
    )
    fluence_j_per_m2: float | None = Field(
        default=None,
        description="the delivered energy per area, unit J/m^2, when the source "
        "releases it; None only with a ProvenanceGap. NOT back-computed from the two "
        "fields above",
    )
    source_description: str | None = Field(
        default=None,
        description="the exposure apparatus and its spectrum as the source states them, "
        "verbatim (e.g. 'germicidal lamp, 254 nm'); None when unstated",
    )

    @model_validator(mode="after")
    def _check_dose(self) -> "PhysicalExposurePerturbation":
        """At least one dose field is stated or gapped, and every stated one is > 0."""
        dose_fields = (
            "exposure_duration_seconds",
            "irradiance_w_per_m2",
            "fluence_j_per_m2",
        )
        gapped = self.gapped_fields()
        if not any(
            getattr(self, field) is not None or field in gapped for field in dose_fields
        ):
            raise ValueError(
                "PhysicalExposurePerturbation states no dose and declares no "
                f"ProvenanceGap on any of {dose_fields}; an exposure always has a dose, "
                "so an unreleased one is a typed gap, never a silent None"
            )
        for field in dose_fields:
            value = getattr(self, field)
            if value is not None and not (math.isfinite(value) and value > 0):
                raise ValueError(
                    f"PhysicalExposurePerturbation.{field} must be > 0, got {value}"
                )
        return self


EnvironmentPerturbationType = (
    SmallMoleculePerturbation
    | EnvironmentPhysicalPerturbation
    | BiologicPerturbation
    | PhagePerturbation
    # a dose that is not a concentration (#749 item 3)
    | PhysicalExposurePerturbation
)


class EndpointRule(StrEnum):
    """When a culture was read out (the endpoint is part of what was measured).

    - ``fixed_duration``: after a stated time (``Environment.duration_hours``).
    - ``fixed_generations``: after a stated number of doublings
      (``Environment.duration_generations``), e.g. serial pooled passages.
    - ``until_control_saturation``: when the vehicle-only control saturated, a
      variable time (Wildenhain: "approximately 18 h or until solvent-treated control
      cultures were saturated").
    """

    fixed_duration = "fixed_duration"
    fixed_generations = "fixed_generations"
    until_control_saturation = "until_control_saturation"


class CultureFormat(ProvenanceGapMixin):
    """The physical culture a measurement was grown in.

    Vessel, working volume, agitation, inoculum and endpoint rule are part of the
    environment: a static 100 uL microwell culture and a shaken 1.6 mL deep-well
    culture differ in aeration and in how many generations fit before saturation.
    Every field is optional; a field the source does not state can be a typed gap.
    ``vessel`` is verbatim (``"96-well plate"``, ``"24-well plate (Greiner 662102)"``).
    ``shaking_rpm`` 0.0 means static. ``inoculum_cells`` counts cells per culture;
    ``inoculum_cells_per_strain`` is the pooled-screen form (cells of each strain).
    """

    vessel: str | None = None
    working_volume_ul: float | None = None
    shaking_rpm: float | None = None
    inoculum_cells: float | None = None
    inoculum_cells_per_strain: float | None = None
    inoculum_od600: float | None = None
    endpoint: EndpointRule | None = None
    provenance: list[SourcedValue] = Field(
        default_factory=list,
        description="sourced (quote + sha256) justifications for the stated fields",
    )

    @model_validator(mode="after")
    def _check_culture(self) -> "CultureFormat":
        """Volumes, agitation and inocula are non-negative."""
        for name in (
            "working_volume_ul",
            "shaking_rpm",
            "inoculum_cells",
            "inoculum_cells_per_strain",
            "inoculum_od600",
        ):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"CultureFormat.{name} must be non-negative")
        return self


class PreCultureSource(StrEnum):
    """What the screened culture was inoculated FROM.

    - ``frozen_stock``: straight from a frozen pool, no pre-culture (Hillenmeyer's
      negative generation counts: "taken directly from the freezer").
    - ``overnight_culture``: an overnight culture of unstated phase.
    - ``log_phase_culture``: grown to log phase before treatment (Hillenmeyer's
      positive counts: "grown overnight until log phase (OD600= 2.0)").
    - ``thaw_recovery``: thawed and recovered briefly in medium (Hoepfner HOP:
      "thawed and recovered for 3 h in YPD").
    - ``timed_culture``: grown for a stated time (``PreCulture.duration_hours``) whose
      growth phase the source does not state (De Chiara 2022: a 24 h YPD culture before
      transfer into PBS, a 48 h presporulation culture before sporulation medium).
      Distinct from ``overnight_culture`` because the duration is stated and is not
      overnight.
    """

    frozen_stock = "frozen_stock"
    overnight_culture = "overnight_culture"
    log_phase_culture = "log_phase_culture"
    thaw_recovery = "thaw_recovery"
    timed_culture = "timed_culture"  # De Chiara 2022 (additive)


class PreCulture(ProvenanceGapMixin):
    """The culture step BEFORE treatment, which sets the cells' state at time zero.

    A signed generation count in a source (Hillenmeyer ``-5gen`` vs ``5gen``) encodes
    two facts: the magnitude is the treatment exposure
    (``Environment.duration_generations``), and the SIGN says whether a pre-culture
    happened (negative = ``frozen_stock``; positive = a YPD log-phase pre-culture of
    about 10 generations). ``source_label`` keeps the source token verbatim so the
    split is auditable. ``medium`` is ``None`` for a ``frozen_stock`` start.
    """

    source: PreCultureSource
    medium: Media | None = None
    generations: float | None = None
    duration_hours: float | None = None
    od600_at_transfer: float | None = None
    source_label: str | None = Field(
        default=None,
        description="the source's own token for this step, verbatim (e.g. '-5gen')",
    )
    provenance: list[SourcedValue] = Field(
        default_factory=list,
        description="sourced (quote + sha256) justifications for the stated fields",
    )
    # --- begin ADDITIVE (Gibney 2013): the temperature of the pre-culture step ---- #
    temperature: Temperature | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="the temperature the pre-culture step was held at, when it is part "
        "of the experimental design and differs from ``Environment.temperature``, which "
        "states the treatment's own. Gibney 2013 heat-shocks the same pooled culture at "
        "50 C after steady-state growth at 30 C (Dataset S1) or after a further 1 h at "
        "37 C (Dataset S2, acquired thermotolerance): the two experiments share medium, "
        "treatment temperature and duration and differ ONLY in this value, so without "
        "it they are one environment. None when the source states none, and then left "
        "out of the dump, so a pre-culture without it serializes exactly as it did "
        "before the field existed (the Environment.growth_phase precedent).",
    )
    # --- end ADDITIVE (Gibney 2013) --------------------------------------------- #

    @model_validator(mode="after")
    def _check_preculture(self) -> "PreCulture":
        """A frozen-stock start has no pre-culture medium; quantities are non-negative."""
        if self.source is PreCultureSource.frozen_stock and self.medium is not None:
            raise ValueError("a frozen_stock start has no pre-culture medium")
        for name in ("generations", "duration_hours", "od600_at_transfer"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"PreCulture.{name} must be non-negative")
        return self


# --- begin #1045 part 3: the growth phase an environment holds a culture in ---- #
class CultureGrowthPhase(StrEnum):
    """The growth phase a batch culture was harvested in, as the source names it.

    Part of the SAMPLE, not of the environment: the medium, temperature and aeration of
    an exponential and a stationary harvest of one culture are the same, and what
    differs is when the cells were taken, which is the ``harvest_optical_density``
    precedent of ``MicroarrayExpressionScorePhenotype``. ``exponential`` is the source's
    "mid-log phase".

    ``Environment.growth_phase`` (#1045) uses the same vocabulary for the other case: a
    culture HELD in a phase as the condition itself, which Schmidt 2016's starved arms
    are ("Starved cells were continuously shaken after reaching stationary phase for
    either 1 or 3 d"). There the phase is the treatment, not the harvest moment.
    """

    exponential = "exponential"
    stationary = "stationary"


# --- end #1045 part 3 --------------------------------------------------------- #


class Environment(ProvenanceGapMixin):
    """Experimental environment: base medium + temperature + optional perturbations.

    ``perturbations`` mirror ``Genotype.perturbations`` on the environment axis: the
    added compounds / physical stresses applied on top of the base ``media``. It
    defaults to an empty list, so an unperturbed environment (every dataset predating
    the environment-perturbation ontology) is unchanged. ``aerobicity`` records the
    oxygen regime (anaerobic fermentation is standard for biofuel screens);
    ``duration_hours`` is the optional treatment time. ``temperature`` is optional: a
    secondary curation layer (YeastPhenome) may not carry it, in which case it is a
    ``ProvenanceGap`` (``field='temperature'``), NOT a guessed value. ``aerobicity`` is
    a value or a typed ``ProvenanceGap`` (#1045): ``None`` only beside a gap naming it,
    when the source states no oxygen regime (Lamoureux 2023's blank ``Electron
    Acceptor`` and ``aerobicity`` cells), never a guessed ``aerobic``; ``transition`` is
    a regime that changes during the culture (Public K-12's anaerobic-aerobic
    transition series), which no single regime states. A dissolved-oxygen setpoint is
    an ``EnvironmentPhysicalPerturbation`` of ``PhysicalFactor.dissolved_oxygen``
    carrying the released value and unit, beside the regime it sets. ``growth_phase``
    is the phase a culture is held in as the condition (Schmidt 2016's stationary
    arms), ``None`` when the source states none.

    The culture protocol (#507) lives on the subclass ``CultureEnvironment``, not
    here: this class is in the schema closure of every served dataset.
    """

    media: Media
    temperature: Temperature | None = None
    perturbations: list[EnvironmentPerturbationType] = Field(
        default_factory=list,
        description="environmental perturbations (added compounds / physical stresses) "
        "on top of the base medium; empty for an unperturbed base environment",
    )
    # --- begin #1045 part 3: aerobicity is a value or a typed gap ---------------- #
    aerobicity: str | None = Field(
        default="aerobic",
        description="'aerobic' | 'anaerobic' | 'microaerobic' | 'transition'; None only "
        "with a ProvenanceGap(field='aerobicity') when the source states no oxygen "
        "regime",
    )
    # --- end #1045 part 3 -------------------------------------------------------- #
    duration_hours: float | None = Field(
        default=None, description="treatment/growth duration in hours; None if unstated"
    )
    duration_generations: float | None = Field(
        default=None,
        description="treatment/exposure duration in GENERATIONS of growth (competitive-"
        "growth screens dose exposure in doublings, not hours, e.g. Hillenmeyer 5/15/20 "
        "generations); None if not applicable. Distinct exposure durations are distinct "
        "environments, so this is part of the environment identity.",
    )
    # --- begin #753: the chemostat dilution rate --------------------------------- #
    dilution_rate_per_hour: float | None = Field(
        default=None,
        description="the dilution rate of a CONTINUOUS (chemostat) culture, in h^-1; "
        "None for a batch culture. In a chemostat the dilution rate IS the controlled "
        "variable: at steady state it equals the specific growth rate and it sets the "
        "residual concentration of the growth-limiting substrate, so two cultures that "
        "differ only in dilution rate are two different environments and this is part "
        "of the environment identity, as duration_generations is. It is a typed field "
        "rather than free text on a phenotype's measurement_type (Gupta 2024) so it is "
        "queryable, and naming it is what lets a dilution-rate series be loaded at all "
        "(Ishii 2007 drops its wild-type series under culture_not_batch because its "
        "cultures differ from one another ONLY here).",
    )
    # --- end #753 ---------------------------------------------------------------- #
    # --- begin #1045 part 3: the growth phase a culture is held in -------------- #
    growth_phase: CultureGrowthPhase | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="the growth phase the culture is held in as the condition (a "
        "stationary-phase starvation arm); None when the source states none, and "
        "then left out of the dump, so an environment without it serializes exactly "
        "as it did before the field existed (the Genotype.natural_isolate precedent)",
    )
    # --- end #1045 part 3 -------------------------------------------------------- #

    @field_validator("aerobicity", mode="after")
    @classmethod
    def validate_aerobicity(cls, v: str | None) -> str | None:
        """Aerobicity is one of the four oxygen regimes, or ``None`` beside a gap."""
        if v is None:
            return v
        if v not in {"aerobic", "anaerobic", "microaerobic", "transition"}:
            raise ValueError(
                "aerobicity must be aerobic/anaerobic/microaerobic/transition, got "
                f"{v!r}"
            )
        return v

    # --- begin #1045 part 3: aerobicity is a value or a typed gap ---------------- #
    @model_validator(mode="after")
    def _aerobicity_stated_or_gapped(self) -> "Environment":
        """An unstated oxygen regime is a typed gap, never a silent ``None``."""
        _require_value_or_gap(self, ("aerobicity",))
        return self

    # --- end #1045 part 3 -------------------------------------------------------- #

    # --- begin #753: the chemostat dilution rate --------------------------------- #
    @field_validator("dilution_rate_per_hour", mode="after")
    @classmethod
    def validate_dilution_rate(cls, v: float | None) -> float | None:
        """A dilution rate is finite and strictly positive, or absent."""
        if v is None:
            return v
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(
                f"dilution_rate_per_hour must be finite and positive, got {v}"
            )
        return v

    # --- end #753 ---------------------------------------------------------------- #


class CultureEnvironment(Environment):
    """An ``Environment`` that also states its culture protocol (#507 point 8).

    Same medium, temperature, perturbations, oxygen regime and duration as the base
    class (so the medium-level cross-dataset aggregate is unchanged: ``media`` is the
    same field holding the same ``Media``), plus three optional, gappable slots:

    - ``culture_format``: vessel, working volume, shaking, inoculum, endpoint rule.
    - ``pre_culture``: the step before treatment, including what a SIGNED generation
      count means (Hillenmeyer ``-5gen``: from the freezer; ``5gen``: after a YPD
      log-phase pre-culture). ``duration_generations`` always holds the magnitude.
    - ``auxotroph_supplements``: nutrients added to the base medium to complement the
      strain background's auxotrophies (His/Leu/Ura/Met for a BY strain on a minimal
      medium). They sit beside ``media`` rather than inside it, so the base medium
      stays the shared, joinable entity and the strain-specific addition is explicit.

    ``None`` means not stated; a ``ProvenanceGap`` on the field says why. A separate
    class (not fields on ``Environment``) because ``Environment`` is in the schema
    closure of every served dataset and a new field there would mark every built store
    stale; the chemogenomic experiment classes declare this type explicitly, so
    pydantic serializes these fields.
    """

    culture_format: CultureFormat | None = Field(
        default=None,
        description="vessel / volume / shaking / inoculum / endpoint; None if unstated",
    )
    pre_culture: PreCulture | None = Field(
        default=None, description="the culture step before treatment; None if unstated"
    )
    auxotroph_supplements: list[MediaComponent] | None = Field(
        default=None,
        description="nutrients added to complement the background's auxotrophies; None "
        "if unstated (a typed gap when the source implies but does not name them)",
    )


# Phenotype
class Phenotype(ProvenanceGapMixin):
    """Base phenotype describing an observed label and its graph level.

    Inherits ``provenance_gaps`` (+ its two honesty validators) from
    ``ProvenanceGapMixin`` -- a phenotype field the source does not carry (n_samples,
    an uncertainty) is a typed absence, shared with ``Environment``.
    """

    graph_level: str = Field(
        description="most natural level of graph at which phenotype is observed"
    )
    label_name: str = Field(description="name of label")
    label_statistic_name: str | None = Field(
        default=None,
        description="name of error or confidence statistic related to label",
    )

    @model_validator(mode="after")
    def validate_fields(self) -> "Phenotype":
        """Validate that graph_level is one of the supported graph levels."""
        valid_graph_levels = {
            "edge",
            "node",
            "hyperedge",
            "subgraph",
            "global",
            "metabolism",
            "gene ontology",
        }
        if self.graph_level not in valid_graph_levels:
            raise ValueError(
                f"graph_level must be one of: {', '.join(valid_graph_levels)}"
            )
        return self

    @model_validator(mode="after")
    def validate_label_fields(self) -> "Phenotype":
        """label_name / label_statistic_name must name fields on the concrete class.

        Inherited by every Phenotype subclass (replaces the formerly identical
        per-subclass copies). ``type(self).__annotations__`` is the concrete
        subclass's own field set, so each subclass is checked against its own
        declared fields.
        """
        own_fields = type(self).__annotations__
        if self.label_name not in own_fields:
            raise ValueError(
                f"label_name '{self.label_name}' must be a class attribute"
            )
        if (
            self.label_statistic_name is not None
            and self.label_statistic_name not in own_fields
        ):
            raise ValueError(
                f"label_statistic_name '{self.label_statistic_name}' "
                "must be a class attribute"
            )
        return self

    def __getitem__(self, key: str) -> Any:  # heterogeneous phenotype field values
        """Return the attribute value for the given field name."""
        return getattr(self, key)


class UncertaintyType(StrEnum):
    """What a reported uncertainty number IS, so it converts to an SE correctly.

    Rigor comes from naming the statistic: a bootstrap SD of an estimator is
    already an SE (never divide it by sqrt(n) again), whereas a sample SD of
    observations must be divided. There is deliberately NO ``unknown`` -- strict
    labelling: if the kind is unknown we do not ingest the value.
    """

    sample_sd = "sample_sd"  # SD of observations -> SE = sd / sqrt(n)
    standard_error = "standard_error"  # already SE of the mean -> use as-is
    bootstrap_se = "bootstrap_se"  # bootstrap SD of the estimator ~ SE -> as-is
    variance = "variance"  # sample variance -> SE = sqrt(var / n)
    ci95 = "ci95"  # 95% CI half-width -> SE = hw / 1.96


class SampleUnit(StrEnum):
    """What one sample in ``n_samples`` physically is. Add values as datasets need
    them (do not pre-populate). ``screen`` vs ``colony`` matters: Costanzo colonies
    are pseudoreplicates; the independent unit is the screen.
    """

    colony = "colony"
    screen = "screen"
    biological_replicate = "biological_replicate"
    technical_replicate = "technical_replicate"
    pooled = "pooled"
    # One segmented cell of a microscopy screen. The sample unit of a per-strain
    # morphology profile is the cell, not the well: Campos 2018 computes each mean and
    # each CV over the strain's retained segmented cells (291 +/- 116 of them) from a
    # single well, so `biological_replicate` would report 1 for a mean over hundreds of
    # measurements.
    cell = "cell"


_Z95 = 1.959963984540054  # standard-normal two-sided 95% quantile


def derive_se(
    uncertainty: float | None,
    uncertainty_type: UncertaintyType | None,
    n_samples: int | None,
) -> float | None:
    """Derive the standard error of the mean from a reported uncertainty + its kind.

    ``standard_error``/``bootstrap_se`` -> as-is (already an SE); ``sample_sd`` ->
    sd/sqrt(n); ``variance`` -> sqrt(var/n); ``ci95`` -> half-width/1.96. n_samples
    is required for the kinds that divide. Returns None when nothing is reported.
    """
    if uncertainty is None or uncertainty_type is None:
        return None
    if uncertainty_type in (
        UncertaintyType.standard_error,
        UncertaintyType.bootstrap_se,
    ):
        return uncertainty
    if uncertainty_type is UncertaintyType.ci95:
        return uncertainty / _Z95
    if n_samples is None or n_samples < 1:
        raise ValueError(
            f"n_samples (>=1) required to derive SE from {uncertainty_type}"
        )
    if uncertainty_type is UncertaintyType.sample_sd:
        return uncertainty / math.sqrt(n_samples)
    if uncertainty_type is UncertaintyType.variance:
        return math.sqrt(uncertainty / n_samples)
    raise ValueError(f"unhandled uncertainty_type: {uncertainty_type}")


class FitnessPhenotype(Phenotype, ModelStrict):
    """Fitness phenotype with fitness value and uncertainty statistics.

    Uncertainty ontology: the source-reported number lives in ``fitness_uncertainty``
    with its ``fitness_uncertainty_type``; ``n_samples`` + ``sample_unit`` give the
    replicate design; ``fitness_se`` is the DERIVED, ML-facing standard error
    (auto-computed via ``derive_se`` when not supplied). ``fitness_std`` is
    DEPRECATED (superseded by uncertainty/type; retained until loaders migrate).
    """

    graph_level: str = "global"
    label_name: str = "fitness"
    label_statistic_name: str = "fitness_se"
    fitness: float = Field(description="ko_growth_rate/wt_growth_rate")
    fitness_se: float | None = Field(
        default=None,
        description="fitness standard error (primary uncertainty statistic)",
    )
    fitness_std: float | None = Field(
        default=None,
        description="fitness standard deviation (raw data from publication)",
    )
    n_samples: int | None = Field(
        default=None,
        description="""Number of replicate measurements of the fitness ratio.
        For experiment: n independent measurements of strain_of_interest/wt.
        For reference: n independent measurements of wt control.
        Note: numerator and denominator may have different sample sizes;
        this tracks the complete ratio measurement.""",
    )
    fitness_uncertainty: float | None = Field(
        default=None,
        description="Source-reported uncertainty number, verbatim (its meaning is "
        "given by fitness_uncertainty_type).",
    )
    fitness_uncertainty_type: UncertaintyType | None = Field(
        default=None, description="What fitness_uncertainty IS (sample_sd, ...)."
    )
    sample_unit: SampleUnit | None = Field(
        default=None,
        description="What one sample in n_samples is (colony, screen, ...).",
    )
    screen_id: str | None = Field(
        default=None,
        description="the SCREEN this measurement came from, when one publication "
        "releases the same (genotype, environment) from more than one screen with "
        "different values (Kuzmin 2020: the main diagnostic-array screen of Table S1 "
        "and the pilot genome-wide-array screens of Table S3 share 24,193 digenic "
        "crosses). Same meaning as EnvironmentResponsePhenotype.screen_id: it keeps "
        "two measurements of one strain from different screens distinguishable "
        "instead of storing two values nothing tells apart. None when the source "
        "releases one screen per measurement.",
    )
    replicate_id: str | None = Field(
        default=None,
        description="which ONE replicate measurement this record is, when the release is "
        "per replicate and the record stores that replicate's own value rather than an "
        "aggregate: the source's own replicate label where it prints one, otherwise "
        "the replicate's position in the release. It joins the L1 uniqueness key and the phenotype node id, "
        "so replicates of one (strain, condition) stay distinct records even when two "
        "of them carry the same value. None on a record that states an aggregate over "
        "replicates, which is what ``phenotype_reference`` summaries and aggregate-only "
        "releases carry.",
    )

    @field_validator("fitness")
    def validate_fitness(cls, v: float) -> float:
        """Reject NaN fitness and clamp non-positive values to zero."""
        if math.isnan(v):
            raise ValueError("Fitness cannot be NaN")
        if v <= 0:
            return 0.0
        return v

    @field_validator("n_samples")
    def validate_n_samples(cls, v: int | None) -> int | None:
        """Validate that n_samples is a positive integer or None."""
        if v is not None and (not isinstance(v, int) or v < 1):
            raise ValueError(f"n_samples must be a positive integer or None, got: {v}")
        return v

    @model_validator(mode="before")
    @classmethod
    def _fill_fitness_se(cls, data: Any) -> Any:
        """Derive the ML-facing fitness_se from the reported uncertainty.

        ModelStrict is frozen, so we fill fitness_se BEFORE construction rather than
        assign after. Skips when not safely derivable (e.g. sample_sd without n);
        ``_check_uncertainty`` then raises the precise error.
        """
        if not isinstance(data, dict):
            return data
        unc = data.get("fitness_uncertainty")
        typ = data.get("fitness_uncertainty_type")
        if unc is None or typ is None or data.get("fitness_se") is not None:
            return data
        typ = UncertaintyType(typ)
        n = data.get("n_samples")
        if typ in (UncertaintyType.sample_sd, UncertaintyType.variance) and n is None:
            return data
        data["fitness_se"] = derive_se(unc, typ, n)
        return data

    @model_validator(mode="after")
    def _check_uncertainty(self) -> "FitnessPhenotype":
        """Strict invariant: no unlabelled uncertainty (reported<->type both-or-
        neither); n_samples + sample_unit required for kinds that divide.
        """
        unc, typ = self.fitness_uncertainty, self.fitness_uncertainty_type
        if (unc is None) != (typ is None):
            raise ValueError(
                "fitness_uncertainty and fitness_uncertainty_type must both be set "
                "or both be None (no unlabelled uncertainty)"
            )
        if typ in (UncertaintyType.sample_sd, UncertaintyType.variance) and (
            self.n_samples is None or self.sample_unit is None
        ):
            raise ValueError(f"n_samples and sample_unit are required for {typ}")
        return self


# --- begin #924: the typed evidence behind a gene-essentiality call ------------ #
class EssentialityEvidenceClass(StrEnum):
    """The PHYSICAL observation a gene-essentiality call rests on (#924).

    The parent level of :class:`EssentialityEvidenceType`: two calls of one class
    observed the same kind of thing, and differ only in how it was read out or scored.
    Calls of different classes are different measurements, and Baba 2006 states the
    difference that matters for a consumer pooling them: a population method can call a
    slow grower essential, a recovery method cannot.

    - ``mutant_recovery``: a defined mutant of each gene is built one gene at a time and
      recovered as a clone, or not (Baba 2006, the Keio construction).
    - ``insertion_depletion``: a pooled random-insertion library is grown and the
      insertions that survive are mapped; a gene without enough of them is called
      essential (Gerdes 2003, Goodall 2018, Price 2018).
    - ``curated_annotation``: a database curator's record of a primary paper's
      observation (SGD's inviable null phenotypes).
    """

    mutant_recovery = "mutant_recovery"
    insertion_depletion = "insertion_depletion"
    curated_annotation = "curated_annotation"


class EssentialityEvidenceType(StrEnum):
    """The readout and rule that turn the observation into the call (#924).

    The leaf level; each member has exactly one parent in
    :data:`ESSENTIALITY_EVIDENCE_CLASS`.

    - ``construction_outcome`` (``mutant_recovery``): targeted replacement, KmR
      colonies checked by PCR; a gene is a candidate essential gene when too few
      colonies have the expected structure (Baba 2006).
    - ``genetic_footprinting`` (``insertion_depletion``): insertions mapped by nested
      PCR after outgrowth in a fermentor; essential when no disruptive insertion is
      recovered (Gerdes 2003).
    - ``tradis_insertion_index`` (``insertion_depletion``): transposon junctions
      sequenced (TraDIS); the insertion index per gene is called by a two-mode
      likelihood ratio (Goodall 2018).
    - ``rb_tnseq_coverage_and_fitness`` (``insertion_depletion``): TnSeq of an RB-TnSeq
      library; essential or important for growth when the gene got no fitness value and
      both normalized densities are under a threshold (Price 2018).
    - ``curated_null_phenotype`` (``curated_annotation``): an SGD phenotype annotation of
      a null allele as inviable.
    - ``tnseq_hmm_state`` (``insertion_depletion``): insertion junctions sequenced
      (Tn-seq); TRANSIT's hidden Markov model labels every TA site and classifies the
      gene into one of four states (Royet 2025 Table S4, #909). A graded call, so it is
      stored on ``GradedGeneEssentialityPhenotype``, never on the boolean leaf.

    A graded call (Royet 2025's HMM states, #909) is a different released quantity, so
    it is a sibling of ``GeneEssentialityPhenotype`` under ``Phenotype`` carrying the
    same descriptor, with its rule added here as a new ``insertion_depletion`` leaf.
    """

    construction_outcome = "construction_outcome"
    genetic_footprinting = "genetic_footprinting"
    tradis_insertion_index = "tradis_insertion_index"
    rb_tnseq_coverage_and_fitness = "rb_tnseq_coverage_and_fitness"
    curated_null_phenotype = "curated_null_phenotype"
    tnseq_hmm_state = "tnseq_hmm_state"  # #909: Royet 2025's TRANSIT HMM states


#: The parent of each evidence type: the DAG of the two enums, checked on every record.
ESSENTIALITY_EVIDENCE_CLASS: dict[
    EssentialityEvidenceType, EssentialityEvidenceClass
] = {
    EssentialityEvidenceType.construction_outcome: (
        EssentialityEvidenceClass.mutant_recovery
    ),
    EssentialityEvidenceType.genetic_footprinting: (
        EssentialityEvidenceClass.insertion_depletion
    ),
    EssentialityEvidenceType.tradis_insertion_index: (
        EssentialityEvidenceClass.insertion_depletion
    ),
    EssentialityEvidenceType.rb_tnseq_coverage_and_fitness: (
        EssentialityEvidenceClass.insertion_depletion
    ),
    EssentialityEvidenceType.curated_null_phenotype: (
        EssentialityEvidenceClass.curated_annotation
    ),
    EssentialityEvidenceType.tnseq_hmm_state: (
        EssentialityEvidenceClass.insertion_depletion
    ),
}


class FootprintingCall(StrEnum):
    """A genetic-footprinting call as Gerdes 2003 Table S1 writes it.

    ``N*`` is an N call whose asterisk the release does not define (accD's call is
    ``N*`` and the page says accD "is called nonessential"). ``X`` ("the gene was not
    covered") and ``?`` ("ambiguous") have no boolean, so ``GeneEssentialityPhenotype``
    refuses them; they are stored on ``GradedGeneEssentialityPhenotype`` (#909).
    """

    essential = "E"
    non_essential = "N"
    non_essential_flagged = "N*"
    not_covered = "X"
    ambiguous = "?"


class TradisCall(StrEnum):
    """A TraDIS call as Goodall 2018 Tables S1 and S4 release it (one-hot columns).

    ``unclear`` (log likelihood ratio within the threshold) has no boolean, so
    ``GeneEssentialityPhenotype`` refuses it, as it refuses the footprinting X and ?;
    ``GradedGeneEssentialityPhenotype`` stores it (#909).
    """

    essential = "essential"
    non_essential = "non_essential"
    unclear = "unclear"


# --- begin #909: the graded essentiality sibling ------------------------------ #
class HmmEssentialityState(StrEnum):
    """A TRANSIT hidden-Markov-model gene state as Royet 2025 Table S4 releases it.

    Table 1 footnote c of the publisher PDF defines the four: "State of each gene in LB
    defined by the TRANSIT software using a Hidden Markov Model: E, essential; GA,
    growth-Advantage; GD, growth-defect; NE, non-essential." Table S4 writes the
    essential state ``ES``, and ``N/A`` for the 13 genes with no TA site (no insertion
    site, so no state; measured on both sheets). Graded, so no member is a boolean:
    these calls are stored on ``GradedGeneEssentialityPhenotype``.
    """

    essential = "ES"
    growth_defect = "GD"
    non_essential = "NE"
    growth_advantage = "GA"
    not_applicable = "N/A"


# --- end #909 ---------------------------------------------------------------- #


#: The boolean each released footprinting call is; None where the call has none.
FOOTPRINTING_CALL_IS_ESSENTIAL: dict[FootprintingCall, bool | None] = {
    FootprintingCall.essential: True,
    FootprintingCall.non_essential: False,
    FootprintingCall.non_essential_flagged: False,
    FootprintingCall.not_covered: None,
    FootprintingCall.ambiguous: None,
}
#: The boolean each released TraDIS call is; None where the call has none.
TRADIS_CALL_IS_ESSENTIAL: dict[TradisCall, bool | None] = {
    TradisCall.essential: True,
    TradisCall.non_essential: False,
    TradisCall.unclear: None,
}

#: The per-record statistics each evidence type may carry. A statistic belongs to the
#: one evidence type whose release defines it, so it is optional by construction and
#: refused on any other type.
ESSENTIALITY_EVIDENCE_FIELDS: dict[EssentialityEvidenceType, tuple[str, ...]] = {
    EssentialityEvidenceType.construction_outcome: (
        "colonies_verified",
        "colonies_tested",
        "percent_verified",
    ),
    EssentialityEvidenceType.genetic_footprinting: (
        "footprinting_call",
        "footprint_insertions_aa",
        "assertion_error",
        "assertion_error_is_upper_bound",
    ),
    EssentialityEvidenceType.tradis_insertion_index: (
        "tradis_call",
        "insertion_index",
        "log_likelihood_ratio",
    ),
    EssentialityEvidenceType.rb_tnseq_coverage_and_fitness: (
        "tnseq_reads",
        "normalized_read_density",
        "central_insertion_positions",
        "normalized_insertion_density",
        "gene_gc_fraction",
        "false_discovery_rate_lower",
        "false_discovery_rate_upper",
    ),
    EssentialityEvidenceType.curated_null_phenotype: (
        "curated_experiment_type",
        "curated_reference_pubmed_id",
    ),
    EssentialityEvidenceType.tnseq_hmm_state: (
        "hmm_state",
        "ta_sites",
        "hmm_sites_essential",
        "hmm_sites_growth_defect",
        "hmm_sites_non_essential",
        "hmm_sites_growth_advantage",
        "mean_insertion_rate",
        "mean_read_count",
    ),
}


class EssentialityStatementRole(StrEnum):
    """The role a sourced statement plays in a gene-essentiality call's evidence.

    - ``scoring_rule``: the rule that turns the observation into the call; its
      ``value`` is the threshold or criterion.
    - ``call_definition``: the source's own words for what its call means; on the
      boolean leaf, what ``is_essential=True`` means (Baba's "candidates for essential
      genes", Price's "essential or important for growth (nearly essential)").
    - ``caveat``: a caveat the source states about its own calls (Baba 2006 on
      population methods, Price 2018's false-discovery rate).
    - ``statistic_definition``: the source's definition of a per-record statistic the
      evidence carries (the colony counts, the assertion error, the insertion index,
      the TnSeq coverage columns).
    """

    scoring_rule = "scoring_rule"
    call_definition = "call_definition"
    caveat = "caveat"
    statistic_definition = "statistic_definition"


class EssentialityStatement(ModelStrict):
    """One verbatim statement of the source about its essentiality call, and its role.

    The quote is ``provenance``, the one name every ``SourcedValue`` field carries, so
    a generic auditor finds it without a per-class table.
    """

    role: EssentialityStatementRole
    provenance: SourcedValue = Field(
        description="the statement, verbatim with its source's sha256"
    )


class GeneEssentialityEvidence(ProvenanceGapMixin):
    """What a gene-essentiality call IS: its evidence type, rule and statistics (#924).

    ``GeneEssentialityPhenotype.is_essential`` means a different thing in every store
    that writes it: a failed construction (Baba 2006), no disruptive insertion after 23
    doublings of a pool (Gerdes 2003), the low mode of a TraDIS insertion index
    (Goodall 2018), no fitness value and low TnSeq coverage (Price 2018), or a curated
    inviable null phenotype (SGD). This descriptor states which, on every record.

    Every record carries the two-level type (:class:`EssentialityEvidenceClass` and its
    :class:`EssentialityEvidenceType` leaf, checked against
    :data:`ESSENTIALITY_EVIDENCE_CLASS`) and the source's own statements about the call,
    each verbatim with sha256 and typed by its :class:`EssentialityStatementRole`:
    exactly one ``scoring_rule`` (the rule that made the call), exactly one
    ``call_definition`` (what a True call means), any ``caveat`` the source states about
    its own calls, and the ``statistic_definition`` of each statistic the record
    carries. Only what the source states about its own method goes here.

    A curated call is the one family whose evidence names its own report. A curation
    database makes no measurement of its own, so what a ``curated_null_phenotype``
    record rests on is one annotation of one reference, and
    ``curated_reference_pubmed_id`` says which. That is not the record's
    ``Publication``, the citation of the stored record; it is a constituent of the call,
    and it is what tells two annotations of one gene apart (lane V, 2026-10-15).

    The per-record statistics are OPTIONAL BY CONSTRUCTION, because each belongs to one
    evidence type (:data:`ESSENTIALITY_EVIDENCE_FIELDS`) and is refused on any other:
    ``None`` means "this evidence type does not release it". A reference phenotype
    (the unperturbed parent) carries the type, rule and definition of its dataset and
    no statistics, since no call was made on it. Within its type a statistic is
    value-or-gap where the source defines it for the record (a footprinting E call's
    ``assertion_error``), and the loaders' L2 checks require the rest.

    The descriptor reads no boolean, so it is not tied to ``GeneEssentialityPhenotype``:
    that leaf maps a released call to ``is_essential`` in its own validator and refuses
    a call with no boolean. The graded sibling under the same parent, ``Phenotype``,
    is ``GradedGeneEssentialityPhenotype`` (#909): it carries this same descriptor and
    stores a categorical call as released (Royet 2025's HMM states, type
    ``tnseq_hmm_state``; Goodall's "unclear"; Gerdes's X and ?).
    """

    evidence_class: EssentialityEvidenceClass = Field(
        description="the physical observation the call rests on (the parent level)"
    )
    evidence_type: EssentialityEvidenceType = Field(
        description="the readout and rule that made the call (the leaf level)"
    )
    statements: list[EssentialityStatement] = Field(
        description="the source's own statements about the call, each verbatim with "
        "sha256 and typed by its role: exactly one scoring_rule, exactly one "
        "call_definition, the source's caveats on its own calls, and the definitions "
        "of the per-record statistics"
    )
    # construction_outcome (Baba 2006 Supplementary Table 3)
    colonies_verified: int | None = Field(
        default=None,
        description="construction_outcome: KmR colonies shown by PCR to have the "
        "expected structure",
    )
    colonies_tested: int | None = Field(
        default=None, description="construction_outcome: KmR colonies checked by PCR"
    )
    percent_verified: float | None = Field(
        default=None,
        description="construction_outcome: the released percent of the tested colonies "
        "verified (100 x verified / tested)",
    )
    # genetic_footprinting (Gerdes 2003 Table S1)
    footprinting_call: FootprintingCall | None = Field(
        default=None,
        description="genetic_footprinting: the released call letter (E, N or N* on a "
        "boolean record)",
    )
    footprint_insertions_aa: list[int] | None = Field(
        default=None,
        description="genetic_footprinting: the insertions recovered in the gene after "
        "outgrowth, in amino-acid coordinates from the translational start; empty when "
        "none was recovered",
    )
    assertion_error: float | None = Field(
        default=None,
        description="genetic_footprinting: the probability of missing the ORF by chance "
        "if insertions were random, p_o(L) = exp(-rL); value or typed gap on an E call",
    )
    assertion_error_is_upper_bound: bool | None = Field(
        default=None,
        description="genetic_footprinting: True when the release states the assertion "
        "error as a bound ('< 0.05'), False when it states the value",
    )
    # tradis_insertion_index (Goodall 2018 Tables S1 and S4)
    tradis_call: TradisCall | None = Field(
        default=None,
        description="tradis_insertion_index: the released call (essential or "
        "non_essential on a boolean record)",
    )
    insertion_index: float | None = Field(
        default=None,
        description="tradis_insertion_index: unique insertion sites in the CDS divided "
        "by the CDS length in bases",
    )
    log_likelihood_ratio: float | None = Field(
        default=None,
        description="tradis_insertion_index: log2 likelihood ratio between the two "
        "modes (negative = the essential mode)",
    )
    # rb_tnseq_coverage_and_fitness (Price 2018 Supplementary Table 1)
    tnseq_reads: int | None = Field(
        default=None,
        description="rb_tnseq_coverage_and_fitness: TnSeq reads within the gene (nReads)",
    )
    normalized_read_density: float | None = Field(
        default=None,
        description="rb_tnseq_coverage_and_fitness: reads normalized to a median of 1 "
        "across genes and for GC content (normreads)",
    )
    central_insertion_positions: int | None = Field(
        default=None,
        description="rb_tnseq_coverage_and_fitness: locations in the central 10-90% of "
        "the gene supported by at least 2 TnSeq reads (nPosCentral)",
    )
    normalized_insertion_density: float | None = Field(
        default=None,
        description="rb_tnseq_coverage_and_fitness: density of central insertions "
        "normalized to a median of 1 across genes (dens)",
    )
    gene_gc_fraction: float | None = Field(
        default=None,
        description="rb_tnseq_coverage_and_fitness: the gene's G or C fraction (GC), "
        "the input of the read normalization",
    )
    false_discovery_rate_lower: float | None = Field(
        default=None,
        description="rb_tnseq_coverage_and_fitness: the low end of the source's stated "
        "false-discovery rate of its essential list (a fraction)",
    )
    false_discovery_rate_upper: float | None = Field(
        default=None,
        description="rb_tnseq_coverage_and_fitness: the high end of that rate",
    )
    # curated_null_phenotype (SGD)
    curated_experiment_type: str | None = Field(
        default=None,
        description="curated_null_phenotype: the annotation's SGD experiment type, "
        "verbatim ('classical genetics', 'systematic mutation set')",
    )
    curated_reference_pubmed_id: str | None = Field(
        default=None,
        description="curated_null_phenotype: the PubMed id of the reference the "
        "annotation was curated from, verbatim. A curated call rests on one report, so "
        "which report it is IS part of the evidence, and it is what makes two "
        "annotations of one gene two measurements: SGD curates 17 (gene, allele, "
        "condition) groups of the pinned dump from 2 or 3 different papers each (MRS6 "
        "from PubMed 7750142, 8132658 and 7882424), and without this field those 35 "
        "annotations dumped to 17 experiments and the graph held one Experiment node "
        "per group with 2 or 3 Publication nodes pointing at it (lane V, 2026-10-15). "
        "None on a reference phenotype, where no call was curated",
    )
    # tnseq_hmm_state (Royet 2025 Table S4, #909)
    hmm_state: HmmEssentialityState | None = Field(
        default=None,
        description="tnseq_hmm_state: the released state classification of the gene",
    )
    ta_sites: int | None = Field(
        default=None,
        description="tnseq_hmm_state: TA sites in the gene (Number of TA sites)",
    )
    hmm_sites_essential: int | None = Field(
        default=None, description="tnseq_hmm_state: TA sites the HMM labeled ES"
    )
    hmm_sites_growth_defect: int | None = Field(
        default=None, description="tnseq_hmm_state: TA sites the HMM labeled GD"
    )
    hmm_sites_non_essential: int | None = Field(
        default=None, description="tnseq_hmm_state: TA sites the HMM labeled NE"
    )
    hmm_sites_growth_advantage: int | None = Field(
        default=None, description="tnseq_hmm_state: TA sites the HMM labeled GA"
    )
    mean_insertion_rate: float | None = Field(
        default=None,
        description="tnseq_hmm_state: mean insertion rate within the gene (a fraction "
        "of its TA sites)",
    )
    mean_read_count: float | None = Field(
        default=None, description="tnseq_hmm_state: mean read count within the gene"
    )

    @model_validator(mode="after")
    def _check_evidence(self) -> "GeneEssentialityEvidence":
        """The class is the type's parent; statistics belong to their own type and are
        internally consistent; a footprinting E call's assertion error is value or gap.
        """
        roles = Counter(statement.role for statement in self.statements)
        for role in (
            EssentialityStatementRole.scoring_rule,
            EssentialityStatementRole.call_definition,
        ):
            if roles[role] != 1:
                raise ValueError(
                    f"the evidence states {roles[role]} {role.value} statements, not 1"
                )
        parent = ESSENTIALITY_EVIDENCE_CLASS[self.evidence_type]
        if self.evidence_class != parent:
            raise ValueError(
                f"evidence_type {self.evidence_type.value} is a "
                f"{parent.value} type, not {self.evidence_class.value}"
            )
        own = set(ESSENTIALITY_EVIDENCE_FIELDS[self.evidence_type])
        gapped = self.gapped_fields()
        for type_, names in ESSENTIALITY_EVIDENCE_FIELDS.items():
            for name in names:
                if name in own:
                    continue
                if getattr(self, name) is not None or name in gapped:
                    raise ValueError(
                        f"{name} belongs to {type_.value} evidence, not "
                        f"{self.evidence_type.value}"
                    )
        colonies = (self.colonies_verified, self.colonies_tested, self.percent_verified)
        if any(v is not None for v in colonies):
            verified, tested, percent = colonies
            if verified is None or tested is None or percent is None:
                raise ValueError(
                    "colonies_verified, colonies_tested and percent_verified are set "
                    "together"
                )
            if tested <= 0 or not 0 <= verified <= tested:
                raise ValueError(f"{verified} of {tested} colonies verified")
            if abs(percent - 100.0 * verified / tested) > 1e-9:
                raise ValueError(
                    f"percent_verified {percent} is not 100 x {verified} / {tested}"
                )
        if (self.assertion_error is None) != (
            self.assertion_error_is_upper_bound is None
        ):
            raise ValueError(
                "assertion_error and assertion_error_is_upper_bound are set together"
            )
        if self.assertion_error is not None and not 0 <= self.assertion_error <= 1:
            raise ValueError(
                f"assertion_error {self.assertion_error} is no probability"
            )
        if (
            self.footprinting_call == FootprintingCall.essential
            and self.assertion_error is None
            and "assertion_error" not in gapped
        ):
            raise ValueError(
                "an E call carries its assertion error or a typed ProvenanceGap"
            )
        if self.footprint_insertions_aa is not None and any(
            p < 0 for p in self.footprint_insertions_aa
        ):
            raise ValueError("footprint_insertions_aa holds a negative position")
        if self.insertion_index is not None and self.insertion_index < 0:
            raise ValueError(f"insertion_index {self.insertion_index} < 0")
        for name in (
            "tnseq_reads",
            "normalized_read_density",
            "central_insertion_positions",
            "normalized_insertion_density",
        ):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"{name} {value} < 0")
        # --- begin #909: the HMM site counts are the gene's TA sites, labeled ---- #
        labeled = (
            self.hmm_sites_essential,
            self.hmm_sites_growth_defect,
            self.hmm_sites_non_essential,
            self.hmm_sites_growth_advantage,
        )
        if any(v is not None for v in labeled):
            if any(v is None for v in labeled) or self.ta_sites is None:
                raise ValueError(
                    "ta_sites and the four hmm_sites_* counts are set together"
                )
            counts = [v for v in labeled if v is not None]
            if min(counts) < 0 or sum(counts) != self.ta_sites:
                raise ValueError(
                    f"HMM site labels {counts} are not the gene's {self.ta_sites} "
                    "TA sites"
                )
        if self.hmm_state is not None and self.ta_sites is not None:
            if (self.hmm_state == HmmEssentialityState.not_applicable) != (
                self.ta_sites == 0
            ):
                raise ValueError(
                    f"HMM state {self.hmm_state.value} with {self.ta_sites} TA sites: "
                    "N/A is exactly the gene with no TA site"
                )
        if self.mean_insertion_rate is not None and not (
            0 <= self.mean_insertion_rate <= 1
        ):
            raise ValueError(
                f"mean_insertion_rate {self.mean_insertion_rate} is not a fraction"
            )
        if self.mean_read_count is not None and self.mean_read_count < 0:
            raise ValueError(f"mean_read_count {self.mean_read_count} < 0")
        # --- end #909 ----------------------------------------------------------- #
        if self.gene_gc_fraction is not None and not 0 <= self.gene_gc_fraction <= 1:
            raise ValueError(f"gene_gc_fraction {self.gene_gc_fraction} is no fraction")
        fdr = (self.false_discovery_rate_lower, self.false_discovery_rate_upper)
        if (fdr[0] is None) != (fdr[1] is None):
            raise ValueError(
                "false_discovery_rate_lower and false_discovery_rate_upper are set "
                "together"
            )
        if fdr[0] is not None and fdr[1] is not None and not 0 <= fdr[0] <= fdr[1] <= 1:
            raise ValueError(
                f"false-discovery range {fdr} is not 0 <= low <= high <= 1"
            )
        return self

    def statements_of(self, role: EssentialityStatementRole) -> list[SourcedValue]:
        """The quotes of one role, in the order the evidence lists them."""
        return [s.provenance for s in self.statements if s.role == role]

    @property
    def scoring_rule(self) -> SourcedValue:
        """The one rule that made the call."""
        (rule,) = self.statements_of(EssentialityStatementRole.scoring_rule)
        return rule

    @property
    def call_definition(self) -> SourcedValue:
        """The source's one statement of what a True call means."""
        (definition,) = self.statements_of(EssentialityStatementRole.call_definition)
        return definition


# --- end #924 ---------------------------------------------------------------- #


class GeneEssentialityPhenotype(Phenotype, ModelStrict):
    """Phenotype indicating whether a gene knockout is lethal.

    ``is_essential`` is the release's own call. What that call IS differs by store, so
    every record also carries its ``evidence`` (#924): the evidence class and type, the
    scoring rule and the source's definition of the call, quoted with sha256, and the
    per-record statistics of its type. A released call with no boolean (a footprinting
    X or ?, a TraDIS "unclear") is refused here; it is a graded call, not a boolean.
    """

    graph_level: str = "node"
    label_name: str = "is_essential"
    is_essential: bool = Field(
        default=True, description="gene knockout leading cell death."
    )
    # --- begin #924: the typed evidence behind a gene-essentiality call -------- #
    evidence: GeneEssentialityEvidence = Field(
        description="the evidence class and type, rule, definition, caveats and "
        "per-record statistics of this call (GeneEssentialityEvidence)"
    )

    @model_validator(mode="after")
    def _released_call_is_the_boolean(self) -> "GeneEssentialityPhenotype":
        """A released call letter must be the stored boolean, and must have one."""
        # --- begin #909: a graded evidence type has no boolean ------------------ #
        if self.evidence.evidence_type == EssentialityEvidenceType.tnseq_hmm_state:
            raise ValueError(
                "tnseq_hmm_state evidence calls a graded state, not a boolean; it is "
                "stored on GradedGeneEssentialityPhenotype"
            )
        # --- end #909 ----------------------------------------------------------- #
        released: list[tuple[str, bool | None]] = []
        if self.evidence.footprinting_call is not None:
            call = self.evidence.footprinting_call
            released.append(
                (
                    f"footprinting call {call.value}",
                    FOOTPRINTING_CALL_IS_ESSENTIAL[call],
                )
            )
        if self.evidence.tradis_call is not None:
            call_ = self.evidence.tradis_call
            released.append(
                (f"TraDIS call {call_.value}", TRADIS_CALL_IS_ESSENTIAL[call_])
            )
        for label, boolean in released:
            if boolean is None:
                raise ValueError(
                    f"the {label} has no boolean; a graded call is not an "
                    "is_essential record"
                )
            if boolean != self.is_essential:
                raise ValueError(f"the {label} is not is_essential={self.is_essential}")
        return self

    # --- end #924 -------------------------------------------------------------- #


# --- begin #909: the graded essentiality sibling ------------------------------ #
#: The categorical calls each evidence type releases, as the release spells them, and
#: the descriptor field that carries the typed call. A type with no categorical call
#: (a construction outcome, a coverage rule, a curated annotation) has no graded record.
GRADED_ESSENTIALITY_CALLS: dict[
    EssentialityEvidenceType, tuple[str, frozenset[str]]
] = {
    EssentialityEvidenceType.genetic_footprinting: (
        "footprinting_call",
        frozenset(call.value for call in FootprintingCall),
    ),
    EssentialityEvidenceType.tradis_insertion_index: (
        "tradis_call",
        frozenset(call.value for call in TradisCall),
    ),
    EssentialityEvidenceType.tnseq_hmm_state: (
        "hmm_state",
        frozenset(state.value for state in HmmEssentialityState),
    ),
}


class GradedGeneEssentialityPhenotype(Phenotype, ModelStrict):
    """A categorical essentiality call stored as released (#909).

    The sibling of ``GeneEssentialityPhenotype`` under ``Phenotype``: the same
    evidence (``GeneEssentialityEvidence``, unchanged), and a label that is the
    release's own category rather than a boolean. Royet 2025 Table S4 grades every
    KT2440 gene ES, GD, NE or GA (or N/A without a TA site); Goodall 2018 calls a gene
    "unclear" when its likelihood ratio sits between the two modes; Gerdes 2003 calls
    a gene X (not covered) or ? (ambiguous). None of those is a boolean, and a boolean
    store would either drop them or collapse a grade into essential / not, so they are
    stored here, verbatim.

    ``essentiality_call`` is one of the calls its evidence type releases
    (:data:`GRADED_ESSENTIALITY_CALLS`), and equals the evidence's typed call when the
    record carries one; a reference (the unperturbed parent) states the type's
    non-essential call and carries no statistics.
    """

    graph_level: str = "node"
    label_name: str = "essentiality_call"
    essentiality_call: str = Field(
        description="the release's categorical call, as the release spells it (ES, "
        "GD, NE, GA, N/A; essential, non_essential, unclear; E, N, N*, X, ?)"
    )
    evidence: GeneEssentialityEvidence = Field(
        description="the evidence class and type, the source's statements and the "
        "per-record statistics of this call (GeneEssentialityEvidence)"
    )

    @model_validator(mode="after")
    def _call_is_the_types_category(self) -> "GradedGeneEssentialityPhenotype":
        """The call is one its evidence type releases and agrees with the typed call."""
        type_ = self.evidence.evidence_type
        if type_ not in GRADED_ESSENTIALITY_CALLS:
            raise ValueError(
                f"{type_.value} evidence releases no categorical call; a graded record "
                "needs genetic_footprinting, tradis_insertion_index or tnseq_hmm_state"
            )
        field, calls = GRADED_ESSENTIALITY_CALLS[type_]
        if self.essentiality_call not in calls:
            raise ValueError(
                f"{self.essentiality_call!r} is not a {type_.value} call {sorted(calls)}"
            )
        typed = getattr(self.evidence, field)
        if typed is not None and typed.value != self.essentiality_call:
            raise ValueError(
                f"essentiality_call {self.essentiality_call!r} is not the evidence's "
                f"{field} {typed.value!r}"
            )
        return self


# --- end #909 ---------------------------------------------------------------- #


class SyntheticLethalityPhenotype(Phenotype, ModelStrict):
    """Phenotype indicating synthetic lethality between perturbed genes."""

    graph_level: str = "edge"
    label_name: str = "is_synthetic_lethal"
    label_statistic_name: str = "synthetic_lethality_statistic_score"
    is_synthetic_lethal: bool = Field(
        default=True,
        description="synthetic lethality occurs when the combination of mutations in"
        "two or more genes leads to cell death, whereas a mutation in only one of these"
        "genes does not affect the viability of the cell.",
    )
    synthetic_lethality_statistic_score: float | None = Field(
        default=None,
        description="statistical score computed in [SynLethDB](https://synlethdb.sist.shanghaitech.edu.cn/#/",
    )


class SyntheticRescuePhenotype(Phenotype, ModelStrict):
    """Phenotype indicating one perturbation rescues another's deleterious effect."""

    graph_level: str = "edge"
    label_name: str = "is_synthetic_rescue"
    label_statistic_name: str = "synthetic_rescue_statistic_score"
    is_synthetic_rescue: bool = Field(
        default=True,
        description="synthetic rescue occurs when a mutation in one gene compensates"
        "for the deleterious effects of a mutation in another gene, thereby restoring"
        "normal function or viability to the cell",
    )
    synthetic_rescue_statistic_score: float | None = Field(
        default=None,
        description="statistical score computed in [SynLethDB](https://synlethdb.sist.shanghaitech.edu.cn/#/",
    )


class GeneInteractionPhenotype(Phenotype, ModelStrict):
    """Phenotype holding a gene interaction score, its p-value and its replicate design.

    ``gene_interaction_p_value`` is a TEST of the score (the only p-value field in the
    schema); ``n_samples`` + ``sample_unit`` + ``gene_interaction_uncertainty`` + its
    type are the replicate/dispersion quartet the other quantitative phenotypes carry
    (#793), so a sourced replicate design (Babu 2014's eight colonies per pair) is on
    the record rather than beside the build. The two absences read differently and are
    meant to: a gapped p-value is "the source tested the SET, not the pair", a gapped
    ``n_samples`` is "the source states no replicate design".
    """

    graph_level: str = "hyperedge"
    label_name: str = "gene_interaction"
    label_statistic_name: str = "gene_interaction_p_value"
    gene_interaction: float = Field(
        description="""epsilon, tau, or analogous gene interaction value.
        Computed from composite fitness phenotypes."""
    )
    gene_interaction_p_value: float | None = Field(
        default=None, description="p-value of gene interaction"
    )
    screen_id: str | None = Field(
        default=None,
        description="the SCREEN this interaction score came from, when one "
        "publication releases the same (genotype, environment) from more than one "
        "screen with different scores (Kuzmin 2020 Tables S1 and S3). Same meaning as "
        "FitnessPhenotype.screen_id; None when the source releases one screen per "
        "measurement.",
    )

    # ----------------------------------------------------------------------- #
    # ADDITIVE (#793): the replicate-design quartet every other quantitative
    # phenotype carries (FitnessPhenotype, EnvironmentResponsePhenotype,
    # MetabolitePhenotype, ProteinAbundancePhenotype). Nothing above changes.
    # No derived SE field is added: `label_statistic_name` stays
    # `gene_interaction_p_value`, because an interaction score's released
    # statistic is a test of the score, not a dispersion of it.
    # ----------------------------------------------------------------------- #
    n_samples: int | None = Field(
        default=None,
        description="number of independent replicate measurements averaged into this "
        "interaction score (Babu 2014: eight colonies per gene pair, exactly, from two "
        "replicate screens x four biological replicate recipient colonies; Butland 2008: "
        "counted off its own raw colony sheet per record, 4 to 182). None when the "
        "source does not state a replicate design, which is then a typed ProvenanceGap.",
    )
    sample_unit: SampleUnit | None = Field(
        default=None,
        description="what one sample in n_samples is (`colony` for a pinned colony "
        "array, `screen` when the independent unit is the screen rather than the "
        "colony). Required alongside n_samples for a dispersion that divides by n.",
    )
    gene_interaction_uncertainty: float | None = Field(
        default=None,
        description="source-reported uncertainty of the interaction score, verbatim; "
        "its meaning is given by gene_interaction_uncertainty_type.",
    )
    gene_interaction_uncertainty_type: UncertaintyType | None = Field(
        default=None,
        description="what gene_interaction_uncertainty IS (sample_sd, standard_error, "
        "bootstrap_se, variance, ci95), so it converts to an SE correctly. Both or "
        "neither: an unlabelled dispersion is not ingested.",
    )
    # ----------------------------------------------------------------------- #
    # end ADDITIVE (#793)
    # ----------------------------------------------------------------------- #
    replicate_id: str | None = Field(
        default=None,
        description="which ONE replicate measurement this record is, when the release is "
        "per replicate and the record stores that replicate's own value rather than an "
        "aggregate: the source's own replicate label where it prints one, otherwise "
        "the replicate's position in the release. It joins the L1 uniqueness key and the phenotype node id, "
        "so replicates of one (strain, condition) stay distinct records even when two "
        "of them carry the same value. None on a record that states an aggregate over "
        "replicates, which is what ``phenotype_reference`` summaries and aggregate-only "
        "releases carry.",
    )

    @field_validator("gene_interaction")
    def validate_fitness(cls, v: float) -> float:
        """Reject NaN gene interaction values."""
        if math.isnan(v):
            raise ValueError("Gene interaction cannot be NaN")
        return v

    # ----------------------------------------------------------------------- #
    # ADDITIVE (#793): the same two invariants the other phenotypes enforce.
    # ----------------------------------------------------------------------- #
    @field_validator("n_samples")
    def validate_n_samples(cls, v: int | None) -> int | None:
        """n_samples is a positive integer or None."""
        if v is not None and (not isinstance(v, int) or v < 1):
            raise ValueError(f"n_samples must be a positive integer or None, got: {v}")
        return v

    @model_validator(mode="after")
    def _check_uncertainty(self) -> "GeneInteractionPhenotype":
        """A reported dispersion is labelled, and one that divides by n states its n."""
        unc, typ = (
            self.gene_interaction_uncertainty,
            self.gene_interaction_uncertainty_type,
        )
        if (unc is None) != (typ is None):
            raise ValueError(
                "gene_interaction_uncertainty and its type must both be set or both be "
                "None (no unlabelled uncertainty)"
            )
        if typ in (UncertaintyType.sample_sd, UncertaintyType.variance) and (
            self.n_samples is None or self.sample_unit is None
        ):
            raise ValueError(f"n_samples and sample_unit are required for {typ}")
        return self

    # ----------------------------------------------------------------------- #
    # end ADDITIVE (#793)
    # ----------------------------------------------------------------------- #


class CalMorphPhenotype(Phenotype, ModelStrict):
    """Phenotype holding CalMorph morphological measurements and CV statistics.

    The host- and program-specific morphology phenotype, and the name says which
    program: CalMorph is a *S. cerevisiae* image-analysis program whose output is a
    fixed 501-parameter set (281 base measurements plus 220 coefficients of variation),
    hard-coded here as ``CALMORPH_LABELS`` and ``CALMORPH_STATISTICS``. A screen that
    is not CalMorph is stored on ``MorphologyPhenotype``, which reads its keys from the
    assay it names. The program name is the whole statement of what this class is
    specific to, so it keeps it; what was renamed in the ontology unification of
    2026-10-15 is the general class, which carried a ``Bacterial`` prefix.
    """

    graph_level: str = "global"
    label_name: str = "calmorph"
    label_statistic_name: str = "calmorph_coefficient_of_variation"
    calmorph: dict[str, float] = Field(
        description="Dictionary of CalMorph base morphological measurements (281 parameters)"
    )
    calmorph_coefficient_of_variation: dict[str, float] | None = Field(
        default=None,
        description="Dictionary of coefficient of variation values for CalMorph parameters (220 parameters)",
    )
    replicate_id: str | None = Field(
        default=None,
        description="which ONE replicate measurement this record is, when the release is "
        "per replicate and the record stores that replicate's own value rather than an "
        "aggregate: the source's own replicate label where it prints one, otherwise "
        "the replicate's position in the release. It joins the phenotype node id, "
        "so replicates of one (strain, condition) stay distinct records even when two "
        "of them carry the same value. None on a record that states an aggregate over "
        "replicates, which is what ``phenotype_reference`` summaries and aggregate-only "
        "releases carry.",
    )

    # CALMORPH_PARAMETERS: All 501 parameters from Ohya et al. 2005
    # CALMORPH_LABELS: 281 base morphological measurements
    # CALMORPH_STATISTICS: 220 coefficient of variation parameters

    @field_validator("calmorph")
    def validate_calmorph(cls, v: dict[str, float]) -> dict[str, float]:
        """Validate CalMorph base parameters against CALMORPH_LABELS and reject NaN."""
        if not v:
            raise ValueError("calmorph measurements cannot be empty")
        for key, value in v.items():
            if key not in CALMORPH_LABELS:
                raise ValueError(
                    f"Invalid CalMorph base parameter: {key}. "
                    f"Must be one of the 281 base parameters in CALMORPH_LABELS."
                )
            if math.isnan(value):
                raise ValueError(f"calmorph measurement {key} cannot be NaN")
        return v

    @field_validator("calmorph_coefficient_of_variation")
    def validate_cv(cls, v: dict[str, float] | None) -> dict[str, float] | None:
        """Validate CV parameters against CALMORPH_STATISTICS and reject NaN."""
        if v is None:
            return v
        for key, value in v.items():
            if key not in CALMORPH_STATISTICS:
                raise ValueError(
                    f"Invalid CalMorph CV parameter: {key}. "
                    f"Must be one of the 220 CV parameters in CALMORPH_STATISTICS."
                )
            if math.isnan(value):
                raise ValueError(f"CV measurement {key} cannot be NaN")
        return v


class SourceType(StrEnum):
    """What KIND of document a record's source is.

    A DOI plus a URL is the right identity for a journal article and the wrong one for
    every other kind of source torchcell ingests: a dissertation, a preliminary-exam
    report and an in-house measurement have no DOI and no citable URL, so demanding one
    would either block the record or invite a fabricated identifier. Each non-journal
    source is identified instead by its TITLE plus the deposited document's
    mirror-relative path and sha256, which is the identity the provenance principle
    already treats as canonical.

    - ``journal_article``: a peer-reviewed article identified by DOI and/or PubMed ID.
    - ``dissertation``: a thesis deposited in an institutional repository or in-house.
    - ``preliminary_report``: a preliminary-exam / qualifier report, not published.
    - ``in_house``: a measurement recorded in-house with no document beyond the
      deposited data record itself.
    """

    journal_article = "journal_article"
    dissertation = "dissertation"
    preliminary_report = "preliminary_report"
    in_house = "in_house"


class Publication(ModelStrict):
    """The source document a record's values come from.

    ``source_type`` says what kind of document it is, and the identity rule follows
    from it:

    - ``journal_article`` (the default, so every record written before this field
      existed reads exactly as before) keeps the original rule: a DOI and/or a PubMed
      ID, plus at least one URL.
    - every other ``source_type`` requires ``title`` and ``identifier``, and makes
      doi/pubmed optional, because a dissertation or an in-house report has neither.
      ``identifier`` is the DEPOSITED document: its mirror-relative path plus
      ``sha256:<hex>``, e.g.
      ``"si/prelim-report.pdf sha256:<64 hex>"``. That pair is what the provenance
      principle calls canonical, and it is resolvable from our own mirror without a
      live URL. ``identifier_url`` is optional retrieval metadata, never the identity.
    """

    pubmed_id: str | None = None
    pubmed_url: str | None = None
    doi: str | None = None
    doi_url: str | None = None
    source_type: SourceType = Field(
        default=SourceType.journal_article,
        description="what kind of document the source is; the identity rule follows it",
    )
    title: str | None = Field(
        default=None,
        description="the document's title verbatim; required for a non-journal source, "
        "which has no DOI to name it by",
    )
    identifier: str | None = Field(
        default=None,
        description="for a non-journal source, the deposited document's mirror-relative "
        "path plus 'sha256:<hex>'; the canonical identity when there is no DOI",
    )
    identifier_url: str | None = Field(
        default=None,
        description="optional retrieval metadata for the deposited document; never the "
        "identity (the stored artifact plus its sha256 is)",
    )

    @model_validator(mode="after")
    def check_pub_info(self) -> "Publication":
        """A journal article needs a DOI/PMID and a URL; any other source a title + id."""
        if self.source_type is SourceType.journal_article:
            if self.pubmed_id is None and self.doi is None:
                raise ValueError("At least one of PubMed ID or DOI must be provided")
            if self.pubmed_url is None and self.doi_url is None:
                raise ValueError(
                    "At least one of PubMed URL or DOI URL must be provided"
                )
            return self
        if self.title is None or not self.title.strip():
            raise ValueError(
                f"a {self.source_type.value} source requires a title (it has no DOI to "
                "name it by)"
            )
        if self.identifier is None or not self.identifier.strip():
            raise ValueError(
                f"a {self.source_type.value} source requires an identifier: the "
                "deposited document's mirror-relative path plus 'sha256:<hex>'"
            )
        return self


class ExperimentReference(ModelStrict):
    """Reference (wildtype/control) context for an experiment."""

    experiment_reference_type: str = "base"
    dataset_name: str
    # ``ReferenceGenome | StrainReferenceGenome``, not the base alone: pydantic serializes
    # by the DECLARED type, so a ``StrainReferenceGenome`` in a ``ReferenceGenome`` slot
    # dumped without its background. The union keeps the subclass's fields on the way
    # out and revalidates to the subclass on the way in (the base forbids extras), so no
    # experiment family needs a narrowed clone of its pair to carry a background or the
    # assembly pin. Families that REQUIRE a background still narrow the slot.
    genome_reference: ReferenceGenome | StrainReferenceGenome
    environment_reference: Environment
    phenotype_reference: Phenotype


class Experiment(ModelStrict):
    """Base experiment pairing a genotype and environment with a phenotype."""

    experiment_type: str = "base"
    dataset_name: str
    genotype: Genotype
    environment: Environment
    phenotype: Phenotype


class FitnessExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for a fitness experiment."""

    experiment_reference_type: str = "fitness"
    phenotype_reference: FitnessPhenotype


class FitnessExperiment(Experiment, ModelStrict):
    """Experiment measuring a fitness phenotype."""

    experiment_type: str = "fitness"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: FitnessPhenotype


class GeneInteractionExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for a gene interaction experiment."""

    experiment_reference_type: str = "gene interaction"
    phenotype_reference: GeneInteractionPhenotype


class GeneInteractionExperiment(Experiment, ModelStrict):
    """Experiment measuring a gene interaction phenotype."""

    experiment_type: str = "gene interaction"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: GeneInteractionPhenotype


class GeneEssentialityExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for a gene essentiality experiment."""

    experiment_reference_type: str = "gene essentiality"
    phenotype_reference: GeneEssentialityPhenotype


# shouldn't it jut be one gene for genotype?
class GeneEssentialityExperiment(Experiment, ModelStrict):
    """Experiment measuring a gene essentiality phenotype."""

    experiment_type: str = "gene essentiality"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: GeneEssentialityPhenotype


class SyntheticLethalityExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for a synthetic lethality experiment."""

    experiment_reference_type: str = "synthetic lethality"
    phenotype_reference: SyntheticLethalityPhenotype


class SyntheticLethalityExperiment(Experiment, ModelStrict):
    """Experiment measuring a synthetic lethality phenotype."""

    experiment_type: str = "synthetic lethality"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: SyntheticLethalityPhenotype


class SyntheticRescueExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for a synthetic rescue experiment."""

    experiment_reference_type: str = "synthetic rescue"
    phenotype_reference: SyntheticRescuePhenotype


class SyntheticRescueExperiment(Experiment, ModelStrict):
    """Experiment measuring a synthetic rescue phenotype."""

    experiment_type: str = "synthetic rescue"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: SyntheticRescuePhenotype


class CalMorphExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for a CalMorph experiment."""

    experiment_reference_type: str = "calmorph"
    phenotype_reference: CalMorphPhenotype


class CalMorphExperiment(Experiment, ModelStrict):
    """Experiment measuring a CalMorph phenotype."""

    experiment_type: str = "calmorph"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: CalMorphPhenotype


# --------------------------------------------------------------------------- #
# begin #1022 #989: the two-channel microarray parent
# One physical measurement, released four ways. A two-channel array co-hybridizes a
# sample and a reference, each labeled with its own dye, to the same spots, and every
# value a release carries is derived from that per-spot pair. What the releases CARRY
# differs, so the leaves differ (schema-change rule 5: the same technology at one level,
# diverging in the specifics, shares the parent and diverges in the leaf):
#
# - MicroarrayExpressionPhenotype (served: Kemmeren 2014, both Sameith 2015 sets): log2
#   ratio, its SE, the linear signal and a per-gene replicate count.
# - MicroarrayExpressionScorePhenotype (Hu 2007, GEO GSE4654): an error-model score of
#   the ratio and its p-value, no ratio and no signal.
# - MicroarrayExpressionRatioPhenotype (Gasch 2000): the log2 ratio alone, against a
#   reference the record names.
# - InductionTimecourseExpressionPhenotype (Hackett 2020): every processing layer of a
#   time course, both channels included.
#
# The parent carries NO field: the leaves share no released quantity (even the replicate
# count differs in kind), so any field here would add a required field to the served
# leaf. Placing the served class under it changes only that class's MRO.
# --------------------------------------------------------------------------- #
class TwoChannelMicroarrayExpressionPhenotype(Phenotype, ModelStrict):
    """Abstract parent of every two-channel microarray expression release.

    The physical measurement is one array on which a sample and a reference, labeled
    with two dyes, hybridize to the same spots: each value a release carries (a log
    ratio, its error-model score, a channel intensity) is computed from that per-spot
    pair, so it is relative to the reference the release names. Kemmeren 2014 states
    "a common reference design with wildtype (WT) reference RNA applied in dye-swap to
    each microarray", Sameith 2015 "Dual-channel 70-mer oligonucleotide arrays were
    employed with WT RNA as common reference", Hu 2007 "we used a common reference RNA
    design for all microarray hybridizations", Gasch 2000 "each Cy5-labeled sample was
    compared with a Cy3- labeled reference pool" (the paper's own text, for its heat
    shock series) and Hackett 2020 "RNA from references and samples was labeled with
    Cy3-CTP and Cy5-CTP, respectively".

    Never instantiated: a record is always one of the leaves, because what was released
    decides which fields exist. The parent declares no field of its own, so
    ``Phenotype.validate_label_fields`` (which reads the concrete class's
    ``__annotations__``) refuses any ``label_name`` it is given. The empty
    ``__annotations__`` below is what keeps that true: once any code has read
    ``ABCMeta.__annotations__``, a class with no annotations of its own resolves the
    attribute through its MRO to ``Phenotype``'s, and the parent would then accept
    ``label_name="graph_level"`` (the CPython quirk ``test_ontology_coherence.py``
    records for #640; measured here in CI's full run). Declaring the empty dict in
    the class's own namespace pins the lookup to it.

    The leaves keep their own ``label_name``, because no leaf's quantity converts into
    another's without something its release does not carry: a score back to a ratio
    needs each spot's error, a ratio up to the served leaf needs the channel signal
    and the replicate counts. The one conversion that exists is inside a leaf: a score
    leaf's p-value is a function of its score,
    ``MicroarrayExpressionScorePhenotype.p_value_of_score``.
    """

    __annotations__ = {}  # its OWN (empty) annotations; see the class docstring


# --------------------------------------------------------------------------- #
# end #1022 #989: the two-channel microarray parent
# --------------------------------------------------------------------------- #


class MicroarrayExpressionPhenotype(
    TwoChannelMicroarrayExpressionPhenotype, ModelStrict
):
    """Microarray expression phenotype with canonical log2 ratio convention.

    CONVENTION: All expression_log2_ratio values follow the torchcell standard:
        expression_log2_ratio = log2(sample_of_interest / reference)

    Where:
        - sample_of_interest = mutant/deletion strain being studied
        - reference = wildtype or common reference pool

    This means:
        - Positive values: gene is MORE expressed in sample vs reference (upregulated)
        - Negative values: gene is LESS expressed in sample vs reference (downregulated)

    NOTE: Source data (GEO) may use different conventions (e.g., log2(reference/sample)).
    Dataset loaders MUST transform to this canonical representation for consistency.

    PRIMARY FIELDS (for BioCypher/ML):
        - expression_log2_ratio: log2 fold change relative to reference
        - expression_log2_ratio_se: Standard error of log2 ratios

    SECONDARY FIELDS (for QC/reproducibility):
        - expression: Absolute expression measurements on linear scale (reference only)
        - expression_log2_ratio_variance: Variance of log2 ratios
        - n_replicates: Number of independent biological/technical replicates
    """

    graph_level: str = "node"
    label_name: str = "expression_log2_ratio"
    label_statistic_name: str = "expression_log2_ratio_se"

    # PRIMARY FIELDS - for BioCypher/Neo4j and ML training
    expression_log2_ratio: dict[str, float] = Field(
        description=(
            "SortedDict of log2 fold change ratios relative to wildtype reference. "
            "CONVENTION: log2(sample/reference) where positive = upregulated, "
            "negative = downregulated. All datasets transformed to this standard."
        ),
        repr=False,  # Hide in repr to avoid clutter
    )
    expression_log2_ratio_se: dict[str, float] | None = Field(
        default=None,
        description=(
            "SortedDict of standard errors (SE) for log2 ratios. "
            "SE = SD / sqrt(n_replicates). "
            "None when unavailable; NaN when n_replicates = 1 (SE undefined)."
        ),
        repr=False,  # Hide in repr to avoid clutter
    )

    # SECONDARY FIELDS - for QC and reproducibility
    expression: dict[str, float] = Field(
        description=(
            "SortedDict of per-gene expression measurements on linear scale. "
            "May be raw probe intensities, background-subtracted, or normalized "
            "(e.g., quantile normalization, housekeeping gene normalization). "
            "NOT the ratio to reference - this is the sample's absolute expression."
        ),
        repr=False,  # Hide in repr to avoid clutter
    )
    expression_log2_ratio_variance: dict[str, float] | None = Field(
        default=None,
        description=(
            "SortedDict of variance for log2 ratios. Variance = SE^2 * n_replicates."
        ),
        repr=False,  # Hide in repr to avoid clutter
    )
    n_replicates: dict[str, int] = Field(
        description="SortedDict of number of independent biological/technical replicates per gene",
        repr=False,  # Hide in repr to avoid clutter
    )
    replicate_id: str | None = Field(
        default=None,
        description="which ONE replicate measurement this record is, when the release is "
        "per replicate and the record stores that replicate's own value rather than an "
        "aggregate: the source's own replicate label where it prints one, otherwise "
        "the replicate's position in the release. It joins the phenotype node id, "
        "so replicates of one (strain, condition) stay distinct records even when two "
        "of them carry the same value. None on a record that states an aggregate over "
        "replicates, which is what ``phenotype_reference`` summaries and aggregate-only "
        "releases carry.",
    )

    def __repr__(self) -> str:
        """Custom repr that shows summary statistics instead of full data."""
        expr_count = len(self.expression) if self.expression else 0
        log2_count = (
            len(self.expression_log2_ratio) if self.expression_log2_ratio else 0
        )
        se_count = (
            len(self.expression_log2_ratio_se) if self.expression_log2_ratio_se else 0
        )
        n_replicates_count = len(self.n_replicates) if self.n_replicates else 0

        return (
            f"MicroarrayExpressionPhenotype("
            f"expression_genes={expr_count}, "
            f"log2_ratio_genes={log2_count}, "
            f"log2_se_genes={se_count}, "
            f"n_replicates_genes={n_replicates_count})"
        )

    @field_validator("expression", mode="before")
    def convert_and_validate_expression(cls, v: Any) -> Any:  # raw pre-validation input
        """Coerce expression to a SortedDict and reject empty or infinite values."""
        if v is None:
            raise ValueError("expression measurements cannot be None")
        # Convert to SortedDict for consistent ordering
        if isinstance(v, dict) and not isinstance(v, SortedDict):
            v = SortedDict(v)
        if not v:
            raise ValueError("expression measurements cannot be empty")
        for key, value in v.items():
            # Accept any gene name, not just systematic patterns
            if math.isinf(value):
                raise ValueError(f"Invalid expression value for gene {key}: {value}")
        return v

    @field_validator("expression_log2_ratio", mode="before")
    def convert_and_validate_log2_ratio(cls, v: Any) -> Any:  # raw pre-validation input
        """Coerce log2 ratios to a SortedDict and reject empty input."""
        if v is None:
            raise ValueError("expression_log2_ratio cannot be None")
        # Convert to SortedDict for consistent ordering
        if isinstance(v, dict) and not isinstance(v, SortedDict):
            v = SortedDict(v)
        if not v:
            raise ValueError("expression_log2_ratio cannot be empty")
        # Accept any gene name keys, no validation needed
        return v

    @field_validator("expression_log2_ratio_se", mode="before")
    def convert_and_validate_log2_se(cls, v: Any) -> Any:  # raw pre-validation input
        """Coerce log2 ratio SE to a SortedDict and reject negative finite values."""
        if v is None:
            return v
        # Convert to SortedDict for consistent ordering
        if isinstance(v, dict) and not isinstance(v, SortedDict):
            v = SortedDict(v)
        # SE can be NaN or Inf when n=1
        for key, value in v.items():
            if not (math.isnan(value) or math.isinf(value)) and value < 0:
                raise ValueError(f"SE for {key} cannot be negative: {value}")
        return v

    @field_validator("expression_log2_ratio_variance", mode="before")
    def convert_and_validate_variance(cls, v: Any) -> Any:  # raw pre-validation input
        """Coerce variance to a SortedDict and reject negative non-NaN values."""
        if v is None:
            return v
        # Convert to SortedDict for consistent ordering
        if isinstance(v, dict) and not isinstance(v, SortedDict):
            v = SortedDict(v)
        # Variance must be non-negative
        for key, value in v.items():
            if not math.isnan(value) and value < 0:
                raise ValueError(f"Variance for {key} cannot be negative: {value}")
        return v

    @field_validator("n_replicates", mode="before")
    def convert_and_validate_n_replicates(
        cls, v: Any
    ) -> Any:  # raw pre-validation input
        """Coerce n_replicates to a SortedDict and require positive-integer counts."""
        if v is None:
            raise ValueError(
                "n_replicates cannot be None - it is required for SE interpretation"
            )
        # Must be a per-gene mapping. Raise a clean ValueError (not crash on .items())
        # so union resolution can skip this member when a scalar-n_replicates phenotype
        # (e.g. VisualScorePhenotype) is the real match.
        if not isinstance(v, dict):
            raise ValueError(
                f"n_replicates must be a per-gene dict for this phenotype, got {type(v).__name__}"
            )
        # Convert to SortedDict for consistent ordering
        if not isinstance(v, SortedDict):
            v = SortedDict(v)
        if not v:
            raise ValueError("n_replicates cannot be empty")
        # Validate that all n_replicates are positive integers
        for key, value in v.items():
            if not isinstance(value, int) or value < 1:
                raise ValueError(
                    f"n_replicates for {key} must be a positive integer, got: {value}"
                )
        return v

    @model_validator(mode="after")
    def validate_matching_keys(self) -> "MicroarrayExpressionPhenotype":
        """Ensure all secondary fields have same keys as expression."""
        # n_replicates must match expression keys
        if set(self.n_replicates.keys()) != set(self.expression.keys()):
            raise ValueError("n_replicates must have the same keys as expression")

        # Optional fields should match if present
        if self.expression_log2_ratio_se is not None:
            if set(self.expression_log2_ratio_se.keys()) != set(
                self.expression_log2_ratio.keys()
            ):
                raise ValueError(
                    "expression_log2_ratio_se must have the same keys as expression_log2_ratio"
                )

        if self.expression_log2_ratio_variance is not None:
            if set(self.expression_log2_ratio_variance.keys()) != set(
                self.expression_log2_ratio.keys()
            ):
                raise ValueError(
                    "expression_log2_ratio_variance must have the same keys as expression_log2_ratio"
                )

        return self


class MicroarrayExpressionExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for a microarray expression experiment."""

    experiment_reference_type: str = "microarray_expression"
    phenotype_reference: MicroarrayExpressionPhenotype


class MicroarrayExpressionExperiment(Experiment, ModelStrict):
    """Experiment measuring a microarray expression phenotype."""

    experiment_type: str = "microarray_expression"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: MicroarrayExpressionPhenotype


# --------------------------------------------------------------------------- #
# MICROARRAY EXPRESSION SCORE BLOCK START (issue #1022)
# A two-color microarray release that carries a per-gene error-model SCORE (and its
# p-value) in place of a log ratio: a leaf of TwoChannelMicroarrayExpressionPhenotype,
# the sibling of MicroarrayExpressionPhenotype.
# --------------------------------------------------------------------------- #
class MicroarrayExpressionScorePhenotype(
    TwoChannelMicroarrayExpressionPhenotype, ModelStrict
):
    """Per-gene error-model expression SCORE of a strain against a reference, with its
    p-value: what a two-color microarray release carries when it releases no ratio.

    Hu, Killion and Iyer 2007 (Nat Genet 39:683; GEO GSE4654) release every TF-deletion
    transcriptome as the error model's ``X`` score, "a normalized, confidence-weighted
    measure of each ratio", beside a p-value, and nothing else: no log ratio, no
    channel intensity. ``X`` is SIGNED like the ratio it weighs (positive = higher in
    the sample than in the reference) but it is a significance statistic, not a ratio:
    on GSE4654 ``p == 2 * (1 - Phi(|X|))`` to within the release's rounding.

    Why a sibling of ``MicroarrayExpressionPhenotype`` (both are leaves of
    ``TwoChannelMicroarrayExpressionPhenotype``) and not a relaxation of it: that
    class's label ``expression_log2_ratio`` is documented as ``log2(sample/reference)``
    and its linear ``expression`` field is required, so storing a score there would
    assert a log ratio and a signal the release does not carry, and relaxing either
    field would change a served class's meaning for one release. This class holds
    exactly what was released.

    CONVERSION (score to p-value, ``p_value_of_score``): the error model's ``X`` is a
    standard-normal deviate under the null, so its p-value is the two-sided tail,
    ``p == 2 * (1 - Phi(|X|))``. Measured on the GSE4654 bytes for #1022: the identity
    holds on all 1,707,575 released (X, p) pairs to within 5e-7, the rounding of the
    release's six-decimal p column. No conversion runs the other way to a log ratio:
    that needs each spot's error, which the release does not carry.

    Key semantics follow the other dict-valued families: a gene whose spot the release
    left null for this sample is not a key, never a 0. ``expression_score_p_value``
    carries the released p-value key for key, or is None on a reference, whose score is
    the neutral 0 by definition (a reference is not tested against itself).

    ``measurement_type`` names the statistic and its pipeline; ``reference_basis``
    names the denominator in the source's own terms; ``array_platform`` names the
    array (a GEO GPL accession and its title), because a score is only comparable
    within one platform's error model. ``n_replicates`` is the number of independent
    cultures behind the strain's profile (one count per strain: the release does not
    say how many arrays entered each gene's score). ``harvest_optical_density`` is the
    culture density at harvest when the source releases it per strain.
    """

    graph_level: str = "node"
    label_name: str = "expression_score"
    label_statistic_name: str | None = "expression_score_p_value"

    expression_score: dict[str, float] = Field(
        description=(
            "SortedDict of the per-gene error-model score of the sample against the "
            "reference, as released (signed: positive = higher in the sample); a gene "
            "the release left null is not a key"
        ),
        repr=False,
    )
    expression_score_p_value: dict[str, float] | None = Field(
        default=None,
        description=(
            "SortedDict of the released per-gene p-value of the score, a probability "
            "in [0, 1], keyed exactly like expression_score; None on a reference"
        ),
        repr=False,
    )
    measurement_type: str = Field(
        description="what the score is and how it was computed, e.g. "
        "'error_model_x_score_weighted_replicate_average'"
    )
    reference_basis: str = Field(
        description="what the reference channel is, in the source's own terms"
    )
    array_platform: str = Field(
        description="the array the score was measured on, e.g. 'GEO GPL3588: UT Austin "
        "Iyer yeast 6.4k ORF-only cDNA platform'"
    )
    n_replicates: int = Field(
        description="independent cultures profiled for this strain (a strain-level "
        "count; the release does not resolve it per gene)"
    )
    harvest_optical_density: float | None = Field(
        default=None,
        description="culture optical density at harvest as released (averaged over "
        "the replicate cultures when the source says so); None when not released",
    )

    def __repr__(self) -> str:
        """Summary repr instead of dumping the per-gene dicts."""
        n_p = (
            len(self.expression_score_p_value)
            if self.expression_score_p_value is not None
            else 0
        )
        return (
            f"MicroarrayExpressionScorePhenotype(genes={len(self.expression_score)}, "
            f"p_value_genes={n_p}, n_replicates={self.n_replicates})"
        )

    @field_validator("expression_score", mode="before")
    @classmethod
    def convert_and_validate_score(cls, v: Any) -> Any:  # raw pre-validation input
        """Coerce to a SortedDict; refuse an empty map or a non-finite score."""
        if not isinstance(v, dict):
            raise ValueError(
                f"expression_score must be a per-gene dict, got {type(v).__name__}"
            )
        if not v:
            raise ValueError("expression_score cannot be empty")
        if not isinstance(v, SortedDict):
            v = SortedDict(v)
        for key, value in v.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"expression_score for {key} is not a number")
            if not math.isfinite(value):
                raise ValueError(f"expression_score for {key} is not finite: {value}")
        return v

    @field_validator("expression_score_p_value", mode="before")
    @classmethod
    def convert_and_validate_p_value(cls, v: Any) -> Any:  # raw pre-validation input
        """Coerce to a SortedDict; every p-value is a probability in [0, 1]."""
        if v is None:
            return v
        if not isinstance(v, dict):
            raise ValueError(
                "expression_score_p_value must be a per-gene dict, got "
                f"{type(v).__name__}"
            )
        if not isinstance(v, SortedDict):
            v = SortedDict(v)
        for key, value in v.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"expression_score_p_value for {key} is not a number")
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"expression_score_p_value for {key} is {value}, not a "
                    "probability in [0, 1]"
                )
        return v

    @field_validator("measurement_type", "reference_basis", "array_platform")
    @classmethod
    def validate_named(cls, v: str) -> str:
        """The statistic, the denominator and the array are named, never blank."""
        if not v.strip():
            raise ValueError(
                "measurement_type, reference_basis and array_platform cannot be blank"
            )
        return v

    @field_validator("n_replicates", mode="after")
    @classmethod
    def validate_n_replicates(cls, v: int) -> int:
        """At least one culture stands behind every profile."""
        if v < 1:
            raise ValueError(f"n_replicates must be a positive integer, got {v}")
        return v

    @field_validator("harvest_optical_density", mode="after")
    @classmethod
    def validate_harvest_optical_density(cls, v: float | None) -> float | None:
        """A released density is finite and positive, or absent."""
        if v is not None and (not math.isfinite(v) or v <= 0.0):
            raise ValueError(
                f"harvest_optical_density must be finite and positive, got {v}"
            )
        return v

    @staticmethod
    def p_value_of_score(score: float) -> float:
        """The two-sided standard-normal p-value of an error-model score.

        ``2 * (1 - Phi(|score|))``, written as ``erfc(|score| / sqrt(2))`` so the tail
        keeps its precision where ``1 - Phi`` would round to 0. This is the conversion
        the released p-values obey (class docstring); a release whose p-values do not
        is not an error-model score of this kind.
        """
        if isinstance(score, bool) or not math.isfinite(score):
            raise ValueError(f"score must be a finite number, got {score!r}")
        return math.erfc(abs(score) / math.sqrt(2.0))

    @model_validator(mode="after")
    def validate_p_value_keys(self) -> "MicroarrayExpressionScorePhenotype":
        """A stored p-value map tests exactly the genes the score map carries."""
        p_values = self.expression_score_p_value
        if p_values is not None and set(p_values) != set(self.expression_score):
            raise ValueError(
                "expression_score_p_value must have the same keys as expression_score"
            )
        return self


class MicroarrayExpressionScoreExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for a microarray expression-score experiment."""

    experiment_reference_type: str = "microarray_expression_score"
    phenotype_reference: MicroarrayExpressionScorePhenotype


class MicroarrayExpressionScoreExperiment(Experiment, ModelStrict):
    """Experiment measuring a microarray expression-score phenotype."""

    experiment_type: str = "microarray_expression_score"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: MicroarrayExpressionScorePhenotype


# --------------------------------------------------------------------------- #
# MICROARRAY EXPRESSION SCORE BLOCK END (issue #1022)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# begin #989: the ratio-only microarray leaf
# A two-channel release that carries the per-gene log2 ratio against a named reference
# and nothing else: no channel signal, no SE, no error-model score. The third leaf of
# TwoChannelMicroarrayExpressionPhenotype (Gasch 2000 releases 173 such arrays).
# --------------------------------------------------------------------------- #
class MicroarrayExpressionRatioPhenotype(
    TwoChannelMicroarrayExpressionPhenotype, ModelStrict
):
    """Per-gene log2 ratio of a sample against a named reference, as a two-channel
    array release carries it when it carries nothing else.

    Gasch et al. 2000 (Mol Biol Cell 11:4241) release every array as the ScanAlyze
    log2 ratio of the sample (Cy5) to the reference (Cy3): "The normalized, relative
    transcript levels (R/G ratios) are represented in log2 space (RAT2N)" (the authors'
    data page). No channel intensity, standard error or replicate count is released
    beside it, so ``MicroarrayExpressionPhenotype`` cannot hold the release: its linear
    ``expression`` and per-gene ``n_replicates`` are required, and making them optional
    would change a served class's contract for one source.

    ``expression_log2_ratio`` is ``log2(sample/reference)`` in the same orientation as
    the served leaf (positive = higher in the sample); a loader whose source uses the
    other orientation negates it. A gene whose spot the release left null is not a key,
    never a 0. A reference's own record is the neutral 0 for every key it carries.

    ``reference_basis`` names the denominator in the source's own terms, because a
    ratio means nothing without it and a release mixes kinds (the same culture before a
    shift, a culture grown at another temperature, a strain carrying the empty vector).
    ``measurement_type`` names the statistic and its pipeline; ``array_platform`` names
    the array. ``n_replicates`` is the per-gene count of measurements behind each ratio,
    or None with a typed gap when the release does not state it (Gasch: one column per
    array, and no statement of how many spots per gene each column averages).
    """

    graph_level: str = "node"
    label_name: str = "expression_log2_ratio"
    label_statistic_name: str | None = None

    expression_log2_ratio: dict[str, float] = Field(
        description=(
            "SortedDict of the per-gene log2(sample/reference) as released; a gene the "
            "release left null is not a key"
        ),
        repr=False,
    )
    measurement_type: str = Field(
        description="what the ratio is and how it was computed, e.g. "
        "'scanalyze_rat2n_normalized_log2_ratio'"
    )
    reference_basis: str = Field(
        description="what the reference channel is, in the source's own terms"
    )
    array_platform: str = Field(
        description="the array the ratio was measured on, as the source names it"
    )
    n_replicates: dict[str, int] | None = Field(
        default=None,
        description="SortedDict of the measurements behind each gene's ratio, keyed "
        "exactly like expression_log2_ratio; None only with a typed gap",
        repr=False,
    )

    def __repr__(self) -> str:
        """Summary repr instead of dumping the per-gene dicts."""
        n_rep = len(self.n_replicates) if self.n_replicates is not None else 0
        return (
            f"MicroarrayExpressionRatioPhenotype(genes={len(self.expression_log2_ratio)}"
            f", n_replicates_genes={n_rep})"
        )

    @field_validator("expression_log2_ratio", mode="before")
    @classmethod
    def convert_and_validate_ratio(cls, v: Any) -> Any:  # raw pre-validation input
        """Coerce to a SortedDict; refuse an empty map or a non-finite ratio."""
        if not isinstance(v, dict):
            raise ValueError(
                f"expression_log2_ratio must be a per-gene dict, got {type(v).__name__}"
            )
        if not v:
            raise ValueError("expression_log2_ratio cannot be empty")
        if not isinstance(v, SortedDict):
            v = SortedDict(v)
        for key, value in v.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"expression_log2_ratio for {key} is not a number")
            if not math.isfinite(value):
                raise ValueError(
                    f"expression_log2_ratio for {key} is not finite: {value}"
                )
        return v

    @field_validator("n_replicates", mode="before")
    @classmethod
    def convert_and_validate_n_replicates(
        cls, v: Any
    ) -> Any:  # raw pre-validation input
        """Coerce to a SortedDict of positive integer counts, or keep None."""
        if v is None:
            return v
        if not isinstance(v, dict):
            raise ValueError(
                f"n_replicates must be a per-gene dict, got {type(v).__name__}"
            )
        if not v:
            raise ValueError("n_replicates cannot be empty; use None with a gap")
        if not isinstance(v, SortedDict):
            v = SortedDict(v)
        for key, value in v.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(
                    f"n_replicates for {key} must be a positive integer, got {value!r}"
                )
        return v

    @field_validator("measurement_type", "reference_basis", "array_platform")
    @classmethod
    def validate_named(cls, v: str) -> str:
        """The statistic, the denominator and the array are named, never blank."""
        if not v.strip():
            raise ValueError(
                "measurement_type, reference_basis and array_platform cannot be blank"
            )
        return v

    @model_validator(mode="after")
    def validate_counts(self) -> "MicroarrayExpressionRatioPhenotype":
        """Counts are sourced or gapped, and keyed exactly like the ratios."""
        _require_value_or_gap(self, ("n_replicates",))
        counts = self.n_replicates
        if counts is not None and set(counts) != set(self.expression_log2_ratio):
            raise ValueError(
                "n_replicates must have the same keys as expression_log2_ratio"
            )
        return self


class MicroarrayExpressionRatioExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for a ratio-only microarray experiment."""

    experiment_reference_type: str = "microarray_expression_ratio"
    phenotype_reference: MicroarrayExpressionRatioPhenotype


class MicroarrayExpressionRatioExperiment(Experiment, ModelStrict):
    """Experiment measuring a ratio-only microarray phenotype."""

    experiment_type: str = "microarray_expression_ratio"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: MicroarrayExpressionRatioPhenotype


# --------------------------------------------------------------------------- #
# end #989: the ratio-only microarray leaf
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# begin #1608: the single-channel (one-sample-per-array) microarray leaf
#
# An oligonucleotide array hybridized with ONE labeled sample (Affymetrix GeneChip):
# the value is an absolute per-gene signal on that array, not a ratio to a reference
# co-hybridized on the same spots. A different physical measurement from the
# two-channel family above, so its own leaf and NOT a leaf of
# ``TwoChannelMicroarrayExpressionPhenotype``; no served closure holds it.
# --------------------------------------------------------------------------- #
class MicroarrayDetectionCall(StrEnum):
    """The per-gene detection call an array's software makes for one hybridization.

    Affymetrix GeneChip software scores each probe set of an array as detected or not
    from its perfect-match / mismatch probe pairs, and a release prints the call beside
    the signal (Causton 2001: ``Call:1=P, 0=A``; "scored as 'present' (P) according to
    the GeneChip software"). The call is the release's own statement of whether a
    signal is distinguishable from background on that array, so it is stored beside
    the value and never used to drop it.

    The vocabulary is the calls stored releases print. GeneChip software also has a
    marginal call; no stored release prints one, and a release that does adds the
    member then.
    """

    present = "present"
    absent = "absent"


class SingleChannelMicroarrayExpressionPhenotype(Phenotype, ModelStrict):
    """Per-gene absolute signal of one single-sample oligonucleotide array.

    The physical measurement is ONE labeled sample hybridized to an array of
    oligonucleotide probe sets and scanned in one channel (Causton 2001:
    "biotin-labeled cRNA generation", "Affymetrix (Santa Clara, CA) YE6100 gene chips
    were used", stained with streptavidin-phycoerythrin). Each value is that array's
    own signal for a gene, in the scanner's arbitrary fluorescence units after
    whatever scaling the release states, so a comparison between two samples is a
    ratio of two records and never a value one record carries. That is what separates
    it from every leaf of ``TwoChannelMicroarrayExpressionPhenotype``, whose values
    are computed from a sample and a reference on the same spots:
    ``MicroarrayExpressionRatioPhenotype.expression_log2_ratio`` needs a reference
    channel this measurement does not have, and
    ``MicroarrayExpressionPhenotype.expression`` exists only beside a required log2
    ratio. The conversion a consumer makes is explicit and is theirs:
    ``log2(expression_intensity[g] of a sample / expression_intensity[g] of its
    reference record)``, over arrays of one ``array_platform`` and one scaling.

    ``expression_intensity`` is keyed by the gene name the release prints; a gene with
    no value on an array (a probe set a platform does not carry) is not a key.
    ``detection_call`` is the software's per-gene call, keyed exactly like the
    signal, or ``None`` beside a typed gap on a profile that has none (an aggregate
    over arrays). ``intensity_floor`` is the value a release clips its signals up to
    (Causton 2001: "The normalized data were floored at 20"): a stored value equal to
    the floor is a signal at or below it, not a measurement of that number, and
    ``None`` says the release states no floor. ``measurement_type`` names the signal
    and its scaling, ``array_platform`` the array as the source names it.
    """

    graph_level: str = "node"
    label_name: str = "expression_intensity"
    label_statistic_name: str | None = None

    expression_intensity: dict[str, float] = Field(
        description="SortedDict of gene name as released -> the array's signal for "
        "that gene on a linear scale, in the release's own arbitrary fluorescence "
        "units; a gene the array has no value for is not a key",
        repr=False,
    )
    detection_call: dict[str, MicroarrayDetectionCall] | None = Field(
        description="SortedDict of the array software's per-gene detection call, "
        "keyed exactly like expression_intensity; None only with a typed gap",
        repr=False,
    )
    measurement_type: str = Field(
        description="what the signal is and how it was scaled, e.g. "
        "'affymetrix_genechip_signal_control_scaled_floored'"
    )
    array_platform: str = Field(
        description="the array the signal was measured on, as the source names it"
    )
    intensity_floor: float | None = Field(
        default=None,
        description="the value the release clips its signals up to, in the units of "
        "expression_intensity; a stored value equal to it is a signal at or below "
        "the floor. None when the release states no floor",
    )
    replicate_id: str | None = Field(
        default=None,
        description="which ONE array this record is: the source's own label of the "
        "array (the release's column label) where it prints one, so two arrays of "
        "one condition stay distinct records. None on an aggregate over arrays",
    )

    def __repr__(self) -> str:
        """Summary repr instead of dumping the per-gene dicts."""
        n_call = len(self.detection_call) if self.detection_call is not None else 0
        return (
            "SingleChannelMicroarrayExpressionPhenotype("
            f"genes={len(self.expression_intensity)}, calls={n_call})"
        )

    @field_validator("expression_intensity", mode="before")
    @classmethod
    def convert_and_validate_intensity(cls, v: Any) -> Any:  # raw pre-validation input
        """Coerce to a SortedDict; refuse an empty map or a non-finite signal."""
        if not isinstance(v, dict):
            raise ValueError(
                f"expression_intensity must be a per-gene dict, got {type(v).__name__}"
            )
        if not v:
            raise ValueError("expression_intensity cannot be empty")
        if not isinstance(v, SortedDict):
            v = SortedDict(v)
        for key, value in v.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"expression_intensity for {key} is not a number")
            if not math.isfinite(value):
                raise ValueError(
                    f"expression_intensity for {key} is not finite: {value}"
                )
        return v

    @field_validator("detection_call", mode="before")
    @classmethod
    def convert_detection_call(cls, v: Any) -> Any:  # raw pre-validation input
        """Coerce to a SortedDict, or keep None; refuse an empty map."""
        if v is None:
            return v
        if not isinstance(v, dict):
            raise ValueError(
                f"detection_call must be a per-gene dict, got {type(v).__name__}"
            )
        if not v:
            raise ValueError("detection_call cannot be empty; use None with a gap")
        if not isinstance(v, SortedDict):
            v = SortedDict(v)
        return v

    @field_validator("measurement_type", "array_platform")
    @classmethod
    def validate_named(cls, v: str) -> str:
        """The signal and the array are named, never blank."""
        if not v.strip():
            raise ValueError("measurement_type and array_platform cannot be blank")
        return v

    @model_validator(mode="after")
    def validate_calls_and_floor(self) -> "SingleChannelMicroarrayExpressionPhenotype":
        """Calls are stated or gapped and keyed like the signal; no value is below the floor."""
        _require_value_or_gap(self, ("detection_call",))
        calls = self.detection_call
        if calls is not None and set(calls) != set(self.expression_intensity):
            raise ValueError(
                "detection_call must have the same keys as expression_intensity"
            )
        floor = self.intensity_floor
        if floor is not None:
            if not math.isfinite(floor):
                raise ValueError(f"intensity_floor is not finite: {floor}")
            below = [g for g, x in self.expression_intensity.items() if x < floor]
            if below:
                raise ValueError(
                    f"{len(below)} expression_intensity value(s) lie below "
                    f"intensity_floor {floor} (first: {below[0]})"
                )
        return self


class SingleChannelMicroarrayExpressionExperimentReference(
    ExperimentReference, ModelStrict
):
    """Reference context for a single-channel microarray expression experiment."""

    experiment_reference_type: str = "single_channel_microarray_expression"
    phenotype_reference: SingleChannelMicroarrayExpressionPhenotype


class SingleChannelMicroarrayExpressionExperiment(Experiment, ModelStrict):
    """Experiment measuring per-gene signal on one single-sample array."""

    experiment_type: str = "single_channel_microarray_expression"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: SingleChannelMicroarrayExpressionPhenotype


# --------------------------------------------------------------------------- #
# end #1608: the single-channel microarray leaf
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# begin ADDITIVE (Gasch 2001): the genomic-DNA comparison on a two-channel array.
# The same spotted array and the same per-spot red/green ratio as the ratio-only
# expression leaf, with a different ANALYTE: genomic DNA of two strains, labeled and
# co-hybridized, so the ratio reads the relative DNA copy number of each arrayed
# element and not an mRNA level. A different physical measurement is its own leaf
# (schema-change rule 5), so it is NOT a leaf of
# TwoChannelMicroarrayExpressionPhenotype and it does not reuse
# ``expression_log2_ratio``, whose meaning is an expression ratio.
# --------------------------------------------------------------------------- #
class MicroarrayGenomicDnaRatioPhenotype(Phenotype, ModelStrict):
    """Per-element log2 ratio of two strains' GENOMIC DNA on a two-channel array.

    Array comparative genomic hybridization as a release carries it: Gasch et al. 2001
    (Mol Biol Cell 12:2987) "DNA from the wild-type cells was labeled with Cy3-dUTP,
    and DNA from the mec1 and dun1 mutants was labeled with Cy5-dUTP", hybridized to
    the ORF arrays of the expression series, and read out a duplicated chromosome IV
    in the mec1 strain. The value is ``log2(sample DNA / reference DNA)`` per arrayed
    element, positive when the sample carries more copies; a deleted ORF reads
    strongly negative.

    ``dna_log2_ratio`` is keyed by the released element identifier verbatim; an
    element the release left null is not a key, never a 0. A reference's own record is
    the neutral 0 for every key it carries. ``reference_basis`` names the denominator
    DNA in the source's own terms, ``measurement_type`` the statistic and its pipeline,
    ``array_platform`` the array. ``n_replicates`` is the per-element count of
    measurements behind each ratio, or None with a typed gap when the release does
    not state it.
    """

    graph_level: str = "node"
    label_name: str = "dna_log2_ratio"
    label_statistic_name: str | None = None

    dna_log2_ratio: dict[str, float] = Field(
        description=(
            "SortedDict of the per-element log2(sample DNA/reference DNA) as released; "
            "an element the release left null is not a key"
        ),
        repr=False,
    )
    measurement_type: str = Field(
        description="what the ratio is and how it was computed"
    )
    reference_basis: str = Field(
        description="what the reference-channel DNA is, in the source's own terms"
    )
    array_platform: str = Field(
        description="the array the ratio was measured on, as the source names it"
    )
    n_replicates: dict[str, int] | None = Field(
        default=None,
        description="SortedDict of the measurements behind each element's ratio, keyed "
        "exactly like dna_log2_ratio; None only with a typed gap",
        repr=False,
    )

    def __repr__(self) -> str:
        """Summary repr instead of dumping the per-element dict."""
        return (
            f"MicroarrayGenomicDnaRatioPhenotype(elements={len(self.dna_log2_ratio)})"
        )

    @field_validator("dna_log2_ratio", mode="before")
    @classmethod
    def convert_and_validate_ratio(cls, v: Any) -> Any:  # raw pre-validation input
        """Coerce to a SortedDict; refuse an empty map or a non-finite ratio."""
        if not isinstance(v, dict) or not v:
            raise ValueError("dna_log2_ratio must be a non-empty per-element dict")
        if not isinstance(v, SortedDict):
            v = SortedDict(v)
        for key, value in v.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"dna_log2_ratio for {key} is not a finite number")
        return v

    @field_validator("n_replicates", mode="before")
    @classmethod
    def convert_and_validate_n_replicates(
        cls, v: Any
    ) -> Any:  # raw pre-validation input
        """Coerce to a SortedDict of positive integer counts, or keep None."""
        if v is None:
            return v
        if not isinstance(v, dict) or not v:
            raise ValueError(
                "n_replicates must be a non-empty dict, or None with a gap"
            )
        if not isinstance(v, SortedDict):
            v = SortedDict(v)
        for key, value in v.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(
                    f"n_replicates for {key} must be a positive integer, got {value!r}"
                )
        return v

    @field_validator("measurement_type", "reference_basis", "array_platform")
    @classmethod
    def validate_named(cls, v: str) -> str:
        """The statistic, the denominator and the array are named, never blank."""
        if not v.strip():
            raise ValueError(
                "measurement_type, reference_basis and array_platform cannot be blank"
            )
        return v

    @model_validator(mode="after")
    def validate_counts(self) -> "MicroarrayGenomicDnaRatioPhenotype":
        """Counts are sourced or gapped, and keyed exactly like the ratios."""
        _require_value_or_gap(self, ("n_replicates",))
        counts = self.n_replicates
        if counts is not None and set(counts) != set(self.dna_log2_ratio):
            raise ValueError("n_replicates must have the same keys as dna_log2_ratio")
        return self


class MicroarrayGenomicDnaRatioExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for a genomic-DNA comparison on a two-channel array."""

    experiment_reference_type: str = "microarray_genomic_dna_ratio"
    phenotype_reference: MicroarrayGenomicDnaRatioPhenotype


class MicroarrayGenomicDnaRatioExperiment(Experiment, ModelStrict):
    """One genomic-DNA comparison of a strain against a reference strain on one array."""

    experiment_type: str = "microarray_genomic_dna_ratio"
    phenotype: MicroarrayGenomicDnaRatioPhenotype


# --------------------------------------------------------------------------- #
# end ADDITIVE (Gasch 2001): the genomic-DNA comparison on a two-channel array.
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# begin ADDITIVE (Hackett 2020): one array of an induction time course.
#
# A two-colour microarray time course after a transcription factor is induced in a
# chemostat. Three NEW classes, siblings of the microarray family rather than
# subclasses of it: the phenotype carries layers ``MicroarrayExpressionPhenotype``
# has no field for, and a subclass would make the served ``microarray expression
# phenotype`` node class ambiguous (its discriminating properties would also be fields
# of the subclass, ``ontology_checks.phenotype_label_map``). The phenotype therefore
# names its primary layer ``log2_cleaned`` and has its own graph class, ``induction
# timecourse expression phenotype``. No served dataset's schema closure moves
# through these classes; the new ``GenePerturbationType`` member is the only change a
# served closure sees. Since #1022 #989 the phenotype is a leaf of
# ``TwoChannelMicroarrayExpressionPhenotype``, beside the served microarray leaf rather
# than under it (the same two-channel measurement, a different release).
#
# - The reference narrows ``genome_reference`` to ``StrainReferenceGenome`` (the typed
#   background, which carries the synthetic activator cassette) and
#   ``environment_reference`` to ``CultureEnvironment`` (the chemostat), as
#   ``StrainEnvironmentResponseExperimentReference`` does for #507: pydantic v2
#   serializes a field by its DECLARED type, so a subclass in a base slot loses fields.
# - The sampling time after induction is ``Environment.duration_hours``, the field the
#   served Brunk 2016 time course already uses for "hours post-induction"; no time
#   field is added.
# --------------------------------------------------------------------------- #
class InductionTimecourseExpressionPhenotype(
    TwoChannelMicroarrayExpressionPhenotype, ModelStrict
):
    """One array of an induction time course, with every released processing layer.

    PRIMARY LAYER (``label_name``): ``log2_cleaned``, the cleaned log2 ratio relative
    to the same culture at t = 0 (0 at t = 0 by construction), with the induction
    system's common response and the prominent outliers removed by the authors. Its
    statistic (``label_statistic_name``) is ``log2_noise_sd``, the authors' noise-model
    standard deviation of each cleaned observation; one array per culture and time
    point, so it is the standard error of the single observation. ``None`` with a typed
    gap when the release carries no noise model for the array.

    FURTHER LAYERS (all keyed by the same genes as ``log2_cleaned``):

    - ``sample_channel_intensity`` / ``reference_channel_intensity``: the median
      fluorescence of the sample and of the common reference RNA hybridized against it
      on the same array (linear scale).
    - ``log2_ratio_unprocessed``: log2(sample / reference channel) minus the same
      gene's value at t = 0, before cleaning.
    - ``log2_thresholded``, ``log2_selected``, ``log2_shrunken``: the hard-thresholded,
      timecourse-selected and observation-level-shrunken layers. A timecourse the
      authors' noise model does not keep is exactly 0 in them: an analysis decision,
      not a measured zero. ``None`` with a typed gap when not released.

    IDENTITY: ``timecourse_id`` is the release's key of the time course (strain, date,
    limitation, induction system), ``strain_label`` the release's strain token,
    ``experiment_date`` the release's date token and ``release_table`` the released
    table the values were read from, all verbatim. Repeated time courses of one strain
    stay distinct records through them.
    """

    graph_level: str = "node"
    label_name: str = "log2_cleaned"
    label_statistic_name: str | None = "log2_noise_sd"

    log2_cleaned: dict[str, float] = Field(
        description="cleaned log2 ratio per gene, relative to the same culture at t = 0",
        repr=False,
    )
    log2_noise_sd: dict[str, float] | None = Field(
        description="authors' noise-model standard deviation of each cleaned value; "
        "None only with a typed gap",
        repr=False,
    )
    sample_channel_intensity: dict[str, float] = Field(
        description="sample-channel median fluorescence per gene (linear scale)",
        repr=False,
    )
    reference_channel_intensity: dict[str, float] = Field(
        description="reference-channel median fluorescence per gene (linear scale)",
        repr=False,
    )
    log2_ratio_unprocessed: dict[str, float] = Field(
        description="log2(sample / reference channel) minus the gene's t = 0 value, "
        "before cleaning",
        repr=False,
    )
    log2_thresholded: dict[str, float] | None = Field(
        description="cleaned values hard-thresholded by the noise model; None only "
        "with a typed gap",
        repr=False,
    )
    log2_selected: dict[str, float] | None = Field(
        description="thresholded values kept only in timecourses passing the "
        "biological-feasibility selection; None only with a typed gap",
        repr=False,
    )
    log2_shrunken: dict[str, float] | None = Field(
        description="selected values with observation-level shrinkage toward 0; None "
        "only with a typed gap",
        repr=False,
    )
    timecourse_id: str = Field(
        description="the release's key of the time course this array belongs to, "
        "verbatim"
    )
    strain_label: str = Field(
        description="the strain token as the release writes it (e.g. 'SMY2266a')"
    )
    experiment_date: str | None = Field(
        description="the release's date token for the time course, verbatim; None "
        "only with a typed gap"
    )
    release_table: str = Field(
        description="the released table the values were read from, verbatim file name"
    )

    def __repr__(self) -> str:
        """Summarize instead of printing ~50,000 numbers."""
        return (
            f"InductionTimecourseExpressionPhenotype(timecourse_id="
            f"{self.timecourse_id!r}, genes={len(self.log2_cleaned)})"
        )

    @field_validator(
        "log2_cleaned",
        "log2_noise_sd",
        "sample_channel_intensity",
        "reference_channel_intensity",
        "log2_ratio_unprocessed",
        "log2_thresholded",
        "log2_selected",
        "log2_shrunken",
        mode="before",
    )
    @classmethod
    def _sorted_finite_layer(cls, v: Any) -> Any:  # raw pre-validation input
        """Coerce a layer to a SortedDict and refuse an empty or non-finite one."""
        if v is None:
            return v
        if isinstance(v, dict) and not isinstance(v, SortedDict):
            v = SortedDict(v)
        if not v:
            raise ValueError("an expression layer cannot be empty")
        for key, value in v.items():
            if not math.isfinite(value):
                raise ValueError(f"non-finite value for gene {key}: {value}")
        return v

    @model_validator(mode="after")
    def _check_layers(self) -> "InductionTimecourseExpressionPhenotype":
        """One gene set across layers; intensities and noise non-negative; set or gapped."""
        keys = set(self.log2_cleaned)
        layers = {
            "log2_noise_sd": self.log2_noise_sd,
            "sample_channel_intensity": self.sample_channel_intensity,
            "reference_channel_intensity": self.reference_channel_intensity,
            "log2_ratio_unprocessed": self.log2_ratio_unprocessed,
            "log2_thresholded": self.log2_thresholded,
            "log2_selected": self.log2_selected,
            "log2_shrunken": self.log2_shrunken,
        }
        for name, layer in layers.items():
            if layer is not None and set(layer) != keys:
                raise ValueError(f"{name} must have the genes of log2_cleaned")
        for name in (
            "log2_noise_sd",
            "sample_channel_intensity",
            "reference_channel_intensity",
        ):
            layer = layers[name]
            negative = [] if layer is None else [g for g, v in layer.items() if v < 0]
            if negative:
                raise ValueError(f"{name} cannot be negative, got it at {negative[:5]}")
        _require_value_or_gap(
            self,
            (
                "experiment_date",
                "log2_noise_sd",
                "log2_thresholded",
                "log2_selected",
                "log2_shrunken",
            ),
        )
        for name in ("timecourse_id", "strain_label", "release_table"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} cannot be empty")
        return self


class InductionTimecourseExpressionExperimentReference(
    ExperimentReference, ModelStrict
):
    """The same culture at t = 0, on its typed strain background, in its chemostat."""

    experiment_reference_type: str = "induction_timecourse_expression"
    genome_reference: StrainReferenceGenome
    environment_reference: CultureEnvironment
    phenotype_reference: InductionTimecourseExpressionPhenotype


class InductionTimecourseExpressionExperiment(Experiment, ModelStrict):
    """One array of an induction time course (genotype, chemostat at a time, layers)."""

    experiment_type: str = "induction_timecourse_expression"
    environment: CultureEnvironment
    # Declared here: torchcell.data reads ``__annotations__["phenotype"]``, which holds
    # only a class's OWN annotations.
    phenotype: InductionTimecourseExpressionPhenotype


# --------------------------------------------------------------------------- #
# end ADDITIVE (Hackett 2020)
# --------------------------------------------------------------------------- #


class RNASeqExpressionPhenotype(Phenotype, ModelStrict):
    """NGS (RNA-seq) expression phenotype: ABSOLUTE per-gene expression, not a ratio.

    Distinct from ``MicroarrayExpressionPhenotype``. That family is a
    perturbation-vs-reference screen and stores ``log2(sample/reference)``. This family is a
    population/whole-transcriptome survey (Caudal 2024 pan-transcriptome of natural isolates)
    where each isolate's transcriptome is measured on its OWN genome -- there is no common
    reference to ratio against, so the stored value is the isolate's ABSOLUTE expression:
    ``expression_tpm`` (transcripts per million) with the raw ``expression_count``.
    Downstream abundance/dispersion metrics (e.g. mean log2 TPM) are DERIVED, never stored.

    Core/accessory handling: a gene ABSENT from an isolate's genome is encoded by KEY
    ABSENCE (it is simply not a key), NEVER a 0 TPM -- honest to the source, which excludes
    isolates that do not carry a given accessory gene from that gene's statistics.

    Provenance: Caudal et al. 2024, Nat. Genet. 56:1278; normalization "mean log2 of the
    normalized read counts (transcripts per million (TPM))". See
    ``[[torchcell.datasets.scerevisiae.caudal2024]]``.
    """

    graph_level: str = "node"
    label_name: str = "expression_tpm"
    label_statistic_name: str | None = None

    expression_tpm: dict[str, float] = Field(
        description=(
            "SortedDict of per-gene absolute expression in transcripts per million (TPM). "
            "Non-negative. A gene absent from the isolate's genome is omitted (no key), "
            "never stored as 0."
        ),
        repr=False,
    )
    # ADDITIVE (#964, Guzman 2018): value-or-gap. A release that publishes TPM and no
    # read counts (GEO GSE117303's ``deseq2-tpm.csv``) stores its TPM with
    # ``expression_count`` None beside a ProvenanceGap on it; every other record keeps
    # its counts, so no stored record changes meaning.
    expression_count: dict[str, int] | None = Field(
        description=(
            "SortedDict of per-gene raw mapped-read counts; same keys as expression_tpm. "
            "None ONLY with a ProvenanceGap on 'expression_count' (a release with no "
            "counts)"
        ),
        repr=False,
    )
    measurement_type: str = Field(
        default="rnaseq_tpm",
        description="assay/normalization tag, e.g. 'rnaseq_tpm' (batch-normalized TPM)",
    )
    n_mapped_reads: int | None = Field(
        default=None,
        description=(
            "Total clean mapped reads for the isolate (per-sample QC; Caudal kept isolates "
            "with >= 1e6 mapped reads). Per-isolate scalar, not per-gene."
        ),
    )
    replicate_id: str | None = Field(
        default=None,
        description="which ONE replicate measurement this record is, when the release is "
        "per replicate and the record stores that replicate's own value rather than an "
        "aggregate: the source's own replicate label where it prints one, otherwise "
        "the replicate's position in the release. It joins the L1 uniqueness key and the phenotype node id, "
        "so replicates of one (strain, condition) stay distinct records even when two "
        "of them carry the same value. None on a record that states an aggregate over "
        "replicates, which is what ``phenotype_reference`` summaries and aggregate-only "
        "releases carry.",
    )

    def __repr__(self) -> str:
        """Summary repr instead of dumping the per-gene dicts."""
        return (
            f"RNASeqExpressionPhenotype("
            f"tpm_genes={len(self.expression_tpm) if self.expression_tpm else 0}, "
            f"count_genes={len(self.expression_count) if self.expression_count else 0})"
        )

    @field_validator("expression_tpm", mode="before")
    def convert_and_validate_tpm(cls, v: Any) -> Any:  # raw pre-validation input
        """Coerce TPM to a SortedDict; reject empty, infinite, or negative values."""
        if v is None:
            raise ValueError("expression_tpm cannot be None")
        if isinstance(v, dict) and not isinstance(v, SortedDict):
            v = SortedDict(v)
        if not v:
            raise ValueError("expression_tpm cannot be empty")
        for key, value in v.items():
            if math.isinf(value) or math.isnan(value) or value < 0:
                raise ValueError(f"Invalid TPM for gene {key}: {value}")
        return v

    @field_validator("expression_count", mode="before")
    def convert_and_validate_count(cls, v: Any) -> Any:  # raw pre-validation input
        """Coerce counts to a SortedDict; require non-negative integers."""
        if v is None:
            # #964: a typed gap; validate_matching_keys requires the gap.
            return v
        if not isinstance(v, dict):
            raise ValueError(
                f"expression_count must be a per-gene dict, got {type(v).__name__}"
            )
        if not isinstance(v, SortedDict):
            v = SortedDict(v)
        if not v:
            raise ValueError("expression_count cannot be empty")
        for key, value in v.items():
            if not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"expression_count for {key} must be a non-negative integer, got: {value}"
                )
        return v

    @model_validator(mode="after")
    def validate_matching_keys(self) -> "RNASeqExpressionPhenotype":
        """expression_count must cover exactly the same genes as expression_tpm."""
        if self.expression_count is None:
            if "expression_count" not in self.gapped_fields():
                raise ValueError(
                    "expression_count is None without a ProvenanceGap on it (a release "
                    "with no counts is a typed gap, never a silent None)"
                )
            return self
        if set(self.expression_count.keys()) != set(self.expression_tpm.keys()):
            raise ValueError(
                "expression_count must have the same keys as expression_tpm"
            )
        return self


class RNASeqExpressionExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for an RNA-seq expression experiment."""

    experiment_reference_type: str = "rnaseq_expression"
    phenotype_reference: RNASeqExpressionPhenotype


class RNASeqExpressionExperiment(Experiment, ModelStrict):
    """Experiment measuring an RNA-seq (absolute TPM) expression phenotype."""

    experiment_type: str = "rnaseq_expression"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: RNASeqExpressionPhenotype


class PseudobulkExpressionPhenotype(Phenotype, ModelStrict):
    """Pseudobulk single-cell RNA-seq expression: per-gene log2 fold-change vs WT, plus
    the per-genotype single-cell summary scalars that a bulk assay cannot provide.

    Distinct from both other expression families. ``RNASeqExpressionPhenotype`` is ABSOLUTE
    TPM on an isolate's own genome (a survey, no reference to ratio against);
    ``MicroarrayExpressionPhenotype`` is a microarray log2 ratio with a per-gene
    ``expression`` linear channel + per-gene ``n_replicates``. This family is a genome-scale
    single-cell Perturb-seq collapsed to PSEUDOBULK per genotype: each non-essential-gene
    deletion's transcriptome is compared to the WILD TYPE profiled in the SAME condition,
    yielding a per-gene log2 fold-change (Nadal-Ribelles 2025; scanpy ``logfoldchanges``,
    Wilcoxon rank-sum DE on SCTransform log-normalized counts). The WT reference is log2
    fold-change 0 for every gene (``reference_centered = True``).

    The single-cell origin is preserved by two per-genotype scalars -- the WHOLE POINT of a
    pseudobulk+dispersion (rather than per-cell) representation:

      - ``dispersion``: the genotype's transcriptional HETEROGENEITY, the standard deviation
        of the scaled SVD leverage score across the genotype's cells
        (``sd_lvscore_scaledFU2``; the leverage score is z-scored against WT cells, so WT
        dispersion ~= 1). Higher = more deviated/heterogeneous expression vs WT.
      - ``n_cells``: the number of assigned single cells the pseudobulk logFC was estimated
        from (``cell_number``); a per-genotype confidence weight.

    Ragged gene sets: each mutant-vs-WT comparison first drops genes with 0 counts, so the
    tested gene set differs per genotype. A gene not tested for a genotype is KEY-ABSENT
    (no key), NEVER stored as 0 -- honest to the source, exactly as the RNA-seq family
    handles genes absent from an isolate's genome.

    Provenance: Nadal-Ribelles et al. 2025, Nat. Commun. See
    ``[[torchcell.datasets.scerevisiae.nadal_ribelles2025]]``.
    """

    graph_level: str = "node"
    label_name: str = "expression_log2_ratio"
    label_statistic_name: str | None = "dispersion"

    expression_log2_ratio: dict[str, float] = Field(
        description=(
            "SortedDict of per-gene pseudobulk log2 fold-change vs the WT profiled in the "
            "SAME condition (log2(genotype/WT); positive = up-, negative = down-regulated). "
            "Finite. A gene not tested for this genotype (0 counts, dropped pre-DE) is "
            "omitted (no key), never stored as 0."
        ),
        repr=False,
    )
    dispersion: float | None = Field(
        default=None,
        description=(
            "per-genotype transcriptional heterogeneity: the standard deviation of the "
            "scaled (WT-z-scored) SVD leverage score across the genotype's cells "
            "(source column ``sd_lvscore_scaledFU2``; WT ~= 1). None if unavailable."
        ),
    )
    n_cells: int | None = Field(
        default=None,
        description=(
            "number of assigned single cells the pseudobulk logFC was estimated from "
            "(source column ``cell_number``); a per-genotype confidence weight. None if "
            "unavailable."
        ),
    )
    measurement_type: str = Field(
        default="pseudobulk_scrnaseq_log2fc",
        description=(
            "assay/normalization tag: single-cell RNA-seq collapsed to pseudobulk, log2 "
            "fold-change vs same-condition WT (Wilcoxon DE on SCTransform log-normalized "
            "counts)."
        ),
    )

    def __repr__(self) -> str:
        """Summary repr instead of dumping the per-gene dict."""
        return (
            f"PseudobulkExpressionPhenotype(log2_ratio_genes="
            f"{len(self.expression_log2_ratio) if self.expression_log2_ratio else 0}, "
            f"dispersion={self.dispersion}, n_cells={self.n_cells})"
        )

    @field_validator("expression_log2_ratio", mode="before")
    def convert_and_validate_log2_ratio(cls, v: Any) -> Any:  # raw pre-validation input
        """Coerce log2 ratios to a SortedDict; reject empty, infinite, or NaN values."""
        if v is None:
            raise ValueError("expression_log2_ratio cannot be None")
        if isinstance(v, dict) and not isinstance(v, SortedDict):
            v = SortedDict(v)
        if not v:
            raise ValueError("expression_log2_ratio cannot be empty")
        for key, value in v.items():
            if math.isinf(value) or math.isnan(value):
                raise ValueError(f"Invalid log2 ratio for gene {key}: {value}")
        return v

    @field_validator("dispersion", mode="after")
    def validate_dispersion(cls, v: float | None) -> float | None:
        """Dispersion, when present, is a non-negative finite float."""
        if v is not None and (math.isinf(v) or math.isnan(v) or v < 0):
            raise ValueError(f"dispersion must be a non-negative finite float, got {v}")
        return v

    @field_validator("n_cells", mode="after")
    def validate_n_cells(cls, v: int | None) -> int | None:
        """n_cells, when present, is a positive integer."""
        if v is not None and v < 1:
            raise ValueError(f"n_cells must be a positive integer, got {v}")
        return v


class PseudobulkExpressionExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for a pseudobulk single-cell expression experiment."""

    experiment_reference_type: str = "pseudobulk_expression"
    phenotype_reference: PseudobulkExpressionPhenotype


class PseudobulkExpressionExperiment(Experiment, ModelStrict):
    """Experiment measuring a pseudobulk single-cell (Perturb-seq) expression phenotype."""

    experiment_type: str = "pseudobulk_expression"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: PseudobulkExpressionPhenotype


class VisualScorePhenotype(Phenotype, ModelStrict):
    """Ordinal visual-inspection score as a proxy for a metabolite/product level.

    For screens where a metabolite is read out by a qualitative visual signal rather
    than a quantitative assay. Ozaydin 2005/2013: colony COLOR on a -5..+5 scale is a
    visual proxy for carotenoid (beta-carotene) accumulation -- more orange/red colony
    = more product. The score is a SUBJECTIVE ORDINAL, not a quantitative abundance;
    downstream models must treat it ordinally.

    Metabolite linkage (Yeast9): ``target_product`` names the metabolite the score is a
    proxy for (e.g. "beta-carotene"). Heterologous products (carotenoids, betalains)
    are NOT native to Yeast9, so ``target_metabolite_id`` -- an optional Yeast9
    ``s_NNNN`` metabolite id for constraint-based-model linkage -- is left ``None``
    until the metabolic-model mapping is decided; the fields here capture the data a
    CBM would need, without committing to that mapping.
    """

    graph_level: str = "global"
    label_name: str = "visual_score"
    label_statistic_name: str | None = None

    visual_score: float = Field(
        description="aggregated ordinal visual score (e.g. colony color intensity)"
    )
    visual_score_min: float | None = Field(
        default=None,
        description="min score across replicates (reproducibility; None if 1 replicate)",
    )
    n_replicates: int = Field(
        description="number of independent visually-scored replicates for this strain"
    )
    score_scale_min: int = Field(description="lower bound of the ordinal scale")
    score_scale_max: int = Field(description="upper bound of the ordinal scale")
    score_semantics: str = Field(
        description=(
            "what higher vs lower means, e.g. "
            "'higher = more orange colony = more carotenoid/beta-carotene'"
        )
    )
    target_product: str = Field(
        description="metabolite/product the score is a visual proxy for, e.g. 'beta-carotene'"
    )
    target_metabolite_id: str | None = Field(
        default=None,
        description="optional Yeast9 s_NNNN metabolite id for CBM linkage; None until modeling decided",
    )
    score_text: str | None = Field(
        default=None,
        description="non-numeric score annotations from the source (e.g. 'pet', 'tiny')",
    )
    comment_annotations: dict[str, bool] | None = Field(
        default=None,
        description=(
            "boolean annotations parsed from the source Comment column; a MIX, NOT all "
            "QC -- true QC (flag_qc_failure, flag_het_diploid), secondary growth/"
            "physiology phenotypes (flag_petite, flag_tiny, flag_slow_growth), and "
            "interpretation caveats (flag_sterile, flag_unusual_color). Do not filter "
            "records on these as if they were all quality failures."
        ),
    )
    replicate_id: str | None = Field(
        default=None,
        description="which ONE replicate measurement this record is, when the release is "
        "per replicate and the record stores that replicate's own value rather than an "
        "aggregate: the source's own replicate label where it prints one, otherwise "
        "the replicate's position in the release. It joins the L1 uniqueness key and the phenotype node id, "
        "so replicates of one (strain, condition) stay distinct records even when two "
        "of them carry the same value. None on a record that states an aggregate over "
        "replicates, which is what ``phenotype_reference`` summaries and aggregate-only "
        "releases carry.",
    )

    @model_validator(mode="after")
    def validate_visual_score(self) -> "VisualScorePhenotype":
        """Enforce a coherent ordinal scale and score/replicate bounds."""
        if self.score_scale_min >= self.score_scale_max:
            raise ValueError("score_scale_min must be < score_scale_max")
        if not (self.score_scale_min <= self.visual_score <= self.score_scale_max):
            raise ValueError(
                f"visual_score {self.visual_score} outside scale "
                f"[{self.score_scale_min}, {self.score_scale_max}]"
            )
        if self.visual_score_min is not None and not (
            self.score_scale_min <= self.visual_score_min <= self.score_scale_max
        ):
            raise ValueError("visual_score_min outside the declared scale")
        if self.n_replicates < 1:
            raise ValueError("n_replicates must be >= 1")
        return self


class VisualScoreExperimentReference(ExperimentReference, ModelStrict):
    """Reference (control colony) context for a visual-score experiment."""

    experiment_reference_type: str = "visual_score"
    phenotype_reference: VisualScorePhenotype


class VisualScoreExperiment(Experiment, ModelStrict):
    """Experiment measuring a visual-score phenotype."""

    experiment_type: str = "visual_score"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: VisualScorePhenotype


class MetabolitePhenotype(Phenotype, ModelStrict):
    """Quantitative metabolite/product level(s), keyed by metabolite id.

    For assays that QUANTIFY one or more metabolite levels per strain -- e.g. Cachera
    2023 CRI-SPA (corrected colony HSV yellowness score as a proxy for the metabolite
    betaxanthin), or (later) mass-spec metabolite abundances (Zelezniak). Levels are
    keyed by metabolite id: a Yeast9 ``s_NNNN`` id where the metabolite is native, or a
    plain product name for heterologous products (carotenoids, betalains) not in Yeast9.

    ``measurement_type`` records WHAT the number is (e.g. a normalized colony-color
    score, which can be negative, vs an absolute abundance), so heterogeneous assays
    stay interpretable and are never silently compared. ``target_metabolite_ids`` maps
    the keys to Yeast9 ``s_NNNN`` ids for constraint-based-model linkage where known
    (``None`` until the mapping is decided -- capture the data, defer the modeling).
    """

    graph_level: str = "metabolism"
    label_name: str = "metabolite_level"
    label_statistic_name: str | None = "metabolite_level_se"

    metabolite_level: dict[str, float] = Field(
        description="metabolite_id -> measured level (Yeast9 s_NNNN id, or product name)"
    )
    metabolite_level_se: dict[str, float] | None = Field(
        default=None, description="metabolite_id -> standard error of the level"
    )
    n_replicates: dict[str, int] = Field(
        description="metabolite_id -> number of independent replicates"
    )
    measurement_type: str = Field(
        description=(
            "what the level number is, e.g. "
            "'cri_spa_corrected_hsv_yellowness_24h' or 'ms_abundance'"
        )
    )
    target_metabolite_ids: dict[str, str] | None = Field(
        default=None,
        description="metabolite key -> Yeast9 s_NNNN id for CBM linkage; None until decided",
    )
    replicate_id: str | None = Field(
        default=None,
        description="which ONE replicate culture or sample this record is, when the release is "
        "per replicate and the record stores that replicate's own value rather than an "
        "aggregate: the source's own replicate label where it prints one, otherwise "
        "the replicate's position in the release (Xue 2025's titer sheet has three unlabelled replicate columns per fatty acid). It joins the L1 "
        "uniqueness key and the phenotype node id, so replicates of one (strain, "
        "condition) stay distinct records even when two of them carry the same value. "
        "None on a record that states an aggregate over replicates, which is what "
        "``phenotype_reference`` summaries and aggregate-only releases carry.",
    )

    @model_validator(mode="after")
    def validate_metabolite_level(self) -> "MetabolitePhenotype":
        """Require non-empty levels and consistent per-metabolite replicate keys."""
        if not self.metabolite_level:
            raise ValueError("metabolite_level cannot be empty")
        if set(self.n_replicates) != set(self.metabolite_level):
            raise ValueError("n_replicates keys must match metabolite_level keys")
        for key, n in self.n_replicates.items():
            if n < 1:
                raise ValueError(f"n_replicates for {key} must be >= 1")
        if self.metabolite_level_se is not None:
            for key, se in self.metabolite_level_se.items():
                if key not in self.metabolite_level:
                    raise ValueError(f"SE key {key} not in metabolite_level")
                if not math.isnan(se) and se < 0:
                    raise ValueError(f"SE for {key} must be non-negative")
        return self


class MetaboliteExperimentReference(ExperimentReference, ModelStrict):
    """Reference (control) context for a metabolite experiment."""

    experiment_reference_type: str = "metabolite"
    phenotype_reference: MetabolitePhenotype


class MetaboliteExperiment(Experiment, ModelStrict):
    """Experiment measuring a metabolite phenotype."""

    experiment_type: str = "metabolite"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: MetabolitePhenotype


class ProteinAbundancePhenotype(Phenotype, ModelStrict):
    """Quantitative protein-abundance profile keyed by protein (systematic ORF).

    For bottom-up proteomics that quantify per-protein abundance per strain -- e.g.
    Zelezniak 2018 SWATH-MS of kinase-knockout strains (batch-corrected, SVA-adjusted
    label-free signal). ``protein_abundance`` maps each measured protein's systematic
    ORF id to its abundance (absolute per-strain quantity on a log signal scale, NOT a
    ratio -- the WT/parent strain supplies the reference). ``measurement_type`` records
    WHAT the number is so heterogeneous proteomics assays are never silently mixed.
    """

    graph_level: str = "node"
    label_name: str = "protein_abundance"
    label_statistic_name: str | None = "protein_abundance_se"

    protein_abundance: dict[str, float] = Field(
        description="protein systematic ORF -> abundance (batch-corrected label-free signal)"
    )
    protein_abundance_se: dict[str, float] | None = Field(
        default=None, description="protein ORF -> standard error across replicates"
    )
    n_replicates: dict[str, int] = Field(
        description="protein ORF -> number of independent samples/replicates"
    )
    measurement_type: str = Field(
        description="what the level is, e.g. 'swath_ms_label_free_log_signal_sva'"
    )
    replicate_id: str | None = Field(
        default=None,
        description="which ONE replicate sample this record is, when the release is "
        "per replicate and the record stores that replicate's own value rather than an "
        "aggregate: the source's own replicate label where it prints one, otherwise "
        "the replicate's position in the release (Carruthers 2025's ``R1``..``R6`` suffix of a line name). It joins the L1 "
        "uniqueness key and the phenotype node id, so replicates of one (strain, "
        "condition) stay distinct records even when two of them carry the same value. "
        "None on a record that states an aggregate over replicates, which is what "
        "``phenotype_reference`` summaries and aggregate-only releases carry.",
    )

    @model_validator(mode="after")
    def validate_protein_abundance(self) -> "ProteinAbundancePhenotype":
        """Require non-empty abundances and consistent per-protein replicate keys."""
        if not self.protein_abundance:
            raise ValueError("protein_abundance cannot be empty")
        if set(self.n_replicates) != set(self.protein_abundance):
            raise ValueError("n_replicates keys must match protein_abundance keys")
        for key, n in self.n_replicates.items():
            if n < 1:
                raise ValueError(f"n_replicates for {key} must be >= 1")
        if self.protein_abundance_se is not None:
            for key, se in self.protein_abundance_se.items():
                if key not in self.protein_abundance:
                    raise ValueError(f"SE key {key} not in protein_abundance")
                if not math.isnan(se) and se < 0:
                    raise ValueError(f"SE for {key} must be non-negative")
        return self


class ProteinAbundanceExperimentReference(ExperimentReference, ModelStrict):
    """Reference (control) context for a protein-abundance experiment."""

    experiment_reference_type: str = "protein_abundance"
    phenotype_reference: ProteinAbundancePhenotype


class ProteinAbundanceExperiment(Experiment, ModelStrict):
    """Experiment measuring a protein-abundance phenotype."""

    experiment_type: str = "protein_abundance"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: ProteinAbundancePhenotype


# --- begin #1459: the subcellular-localization leaf ---------------------------- #
class SubcellularLocalizationPhenotype(Phenotype, ModelStrict):
    """Where one tagged protein is in the cell, as a score per localization class.

    For imaging screens of fluorescent-protein fusion collections (Chong 2015's
    CYCLoPs: the yeast ORF-GFP array imaged by confocal microscopy, every segmented
    cell assigned to localization classes by an ensemble of classifiers). The strain
    carries ONE tagged protein, named by ``protein`` under the identifier the release
    gives, and ``localization_score`` maps each localization class, spelled as the
    release spells it, to that protein's score for the class. ``score_type`` states
    WHAT the number is (Chong 2015: the proportion of the strain's cells assigned to
    the class), so a fraction of cells, a probability and a z-score are never mixed.

    This is its own leaf rather than a use of ``ProteinAbundancePhenotype`` because the
    physical measurement differs: abundance reads how much signal a cell carries,
    localization reads where in the cell the signal is, and the two are released as
    separate tables from the same images. The scores of one record need not sum to 1:
    Chong 2015 scores each class with its own classifiers and releases rows summing
    from 0.03 to 2.2.

    ``n_cells`` is the number of cells the scores were computed over. It is a value or
    a typed ``ProvenanceGap``, never a silent ``None``: the standard error of a
    proportion depends on it, and a release that prints scores without their
    denominator has to say so. ``replicate_id`` tells apart repeated screens of one
    (strain, condition), exactly as on ``ProteinAbundancePhenotype``.
    """

    graph_level: str = "node"
    label_name: str = "localization_score"
    label_statistic_name: str | None = None

    protein: str = Field(
        description="the tagged protein whose localization this is, under the "
        "identifier the release gives (Chong 2015: the systematic ORF)"
    )
    localization_score: dict[str, float] = Field(
        description="localization class, verbatim from the release -> score of that "
        "class for ``protein``; a class the release scores 0 is stored as 0"
    )
    score_type: str = Field(
        description="what the score is, e.g. 'fraction_of_cells_assigned_to_class'"
    )
    n_cells: int | None = Field(
        default=None,
        description="number of cells the scores were computed over; None only beside "
        "a ProvenanceGap, when the release prints scores without their denominator",
    )
    replicate_id: str | None = Field(
        default=None,
        description="which ONE screen or replicate this record is, as the source "
        "labels it (Chong 2015: 'WT1', 'WT2', 'rpd3D_3'). It joins the uniqueness key "
        "so repeated screens of one (strain, condition) stay distinct records. None "
        "on a record that states an aggregate over replicates.",
    )

    @model_validator(mode="after")
    def _check_localization(self) -> "SubcellularLocalizationPhenotype":
        """Named protein, non-empty finite scores, a stated or gapped cell count."""
        for name in ("protein", "score_type"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} cannot be empty")
        if not self.localization_score:
            raise ValueError("localization_score cannot be empty")
        for key, score in self.localization_score.items():
            if not key.strip():
                raise ValueError("a localization class name cannot be empty")
            if not math.isfinite(score):
                raise ValueError(f"localization_score for {key} must be finite")
        _require_value_or_gap(self, ("n_cells",))
        if self.n_cells is not None and self.n_cells < 1:
            raise ValueError("n_cells must be >= 1")
        return self


class SubcellularLocalizationExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for a subcellular-localization experiment."""

    experiment_reference_type: str = "subcellular_localization"
    phenotype_reference: SubcellularLocalizationPhenotype


class SubcellularLocalizationExperiment(Experiment, ModelStrict):
    """Experiment scoring where one tagged protein localizes."""

    experiment_type: str = "subcellular_localization"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: SubcellularLocalizationPhenotype


# --- end #1459 ----------------------------------------------------------------- #


# --- begin #770: the protein fold-change family -------------------------------- #
class FoldChangeScale(StrEnum):
    """The scale a relative measurement is RELEASED on, which fixes its neutral value.

    A fold change is dimensionless, so the number alone does not say whether ``0.5``
    means halved (linear) or a four-fold increase (log2). The scale is therefore a
    required, typed part of the measurement rather than a word in a free-text field:
    without it, a linear ratio and a log2 ratio of the same contrast average together
    into nothing. ``neutral_value`` is the value of no change on each scale, which is
    also the value a reference phenotype carries by definition.
    """

    linear = "linear"
    log2 = "log2"
    log10 = "log10"

    @property
    def neutral_value(self) -> float:
        """The value of "no change" on this scale: 1.0 linear, 0.0 on a log scale."""
        return 1.0 if self is FoldChangeScale.linear else 0.0


class ProteinFoldChangePhenotype(Phenotype, ModelStrict):
    """Per-protein RELATIVE abundance: the ratio of a strain's proteome to a reference.

    The sibling of ``ProteinAbundancePhenotype`` on the relative axis, and not a mode of
    it: that class's docstring is explicit that its number is an "absolute per-strain
    quantity on a log signal scale, NOT a ratio", because an absolute level and a ratio
    answer different questions and must never pool. A differential-proteomics release
    ships a fold change with a test result beside it, which this class carries and the
    absolute class has no field for (``gene_interaction_p_value`` was the only p-value
    anywhere in the schema).

    ``fold_change_scale`` fixes what the number means and what "no change" is, so the
    reference phenotype is the neutral value by definition rather than a measurement.
    ``reference_basis`` names the DENOMINATOR, which one paper can vary within itself
    (Carruthers 2025's Source Data carries ``POI:Control`` beside ``dCas9:Control`` on
    one strain), so the pair (scale, basis) is what makes two columns comparable.
    ``protein_fold_change_p_value`` and its BH-adjusted companion are per protein, with
    ``p_value_adjustment_method`` naming the correction, because an unadjusted and an
    adjusted p-value of one contrast are different numbers.

    Keyed by the protein's systematic identifier in the record's namespace, with the
    same ragged-key honesty as the other dict-valued families: a protein the contrast
    did not test is simply not a key, never a 1.0 and never a 0. On the LINEAR scale a
    stored ``0.0`` is therefore a measurement and not a placeholder: the numerator fell
    below detection while the denominator did not, which is a complete loss of signal
    rather than an absent value. Yunus 2026 releases the verbatim cell ``0`` for 37 of
    its 102 single-target rows and counts them inside its own "51 of which were
    downregulated by more than 95 %" census, so refusing zero would refuse a third of
    that paper. A log scale cannot express it (``log2 0`` is not finite), which is one
    more reason the scale is a required field.
    """

    graph_level: str = "node"
    label_name: str = "protein_fold_change"
    label_statistic_name: str | None = "protein_fold_change_se"

    protein_fold_change: dict[str, float] = Field(
        description="protein systematic id -> fold change on fold_change_scale "
        "(SIGNED on a log scale; strictly positive on the linear scale)"
    )
    fold_change_scale: FoldChangeScale = Field(
        description="the scale the released number is on, which fixes its neutral value"
    )
    reference_basis: str = Field(
        description="what the denominator is, in the source's own terms, e.g. "
        "'control strain carrying a non-targeting sgRNA' or 'protein of interest over "
        "the same protein in the no-guide control'"
    )
    protein_fold_change_se: dict[str, float] | None = Field(
        default=None,
        description="protein systematic id -> standard error of the fold change on "
        "fold_change_scale",
    )
    protein_fold_change_p_value: dict[str, float] | None = Field(
        default=None,
        description="protein systematic id -> the UNADJUSTED p-value of the contrast's "
        "test for that protein, as a probability in [0, 1]. A release that publishes "
        "-log10(p) is converted by exact arithmetic (p = 10**-x), which is reversible; "
        "the test itself is named by measurement_type",
    )
    protein_fold_change_p_value_adjusted: dict[str, float] | None = Field(
        default=None,
        description="protein systematic id -> the multiple-testing-adjusted p-value, as "
        "a probability in [0, 1]; p_value_adjustment_method names the correction",
    )
    p_value_adjustment_method: str | None = Field(
        default=None,
        description="the multiple-testing correction behind "
        "protein_fold_change_p_value_adjusted, e.g. 'benjamini_hochberg'. Required "
        "whenever adjusted p-values are stored and forbidden otherwise",
    )
    n_replicates: dict[str, int] = Field(
        description="protein systematic id -> number of independent samples/replicates "
        "behind that protein's fold change"
    )
    measurement_type: str = Field(
        description="what the number is and how it was tested, e.g. "
        "'dia_top3_ratio_to_control' or "
        "'dia_log2_fold_change_paired_two_tailed_t_test'"
    )
    replicate_id: str | None = Field(
        default=None,
        description="which ONE replicate measurement this record is, when the release is "
        "per replicate and the record stores that replicate's own value rather than an "
        "aggregate: the source's own replicate label where it prints one, otherwise "
        "the replicate's position in the release. It joins the L1 uniqueness key and the phenotype node id, "
        "so replicates of one (strain, condition) stay distinct records even when two "
        "of them carry the same value. None on a record that states an aggregate over "
        "replicates, which is what ``phenotype_reference`` summaries and aggregate-only "
        "releases carry.",
    )

    @model_validator(mode="after")
    def validate_protein_fold_change(self) -> "ProteinFoldChangePhenotype":
        """Non-empty, scale-consistent values, matching replicate keys, valid p-values."""
        if not self.protein_fold_change:
            raise ValueError("protein_fold_change cannot be empty")
        if set(self.n_replicates) != set(self.protein_fold_change):
            raise ValueError("n_replicates keys must match protein_fold_change keys")
        for key, n in self.n_replicates.items():
            if n < 1:
                raise ValueError(f"n_replicates for {key} must be >= 1")
        linear = self.fold_change_scale is FoldChangeScale.linear
        for key, value in self.protein_fold_change.items():
            if math.isnan(value) or math.isinf(value):
                raise ValueError(f"protein_fold_change for {key} must be finite")
            if linear and value < 0.0:
                raise ValueError(
                    f"protein_fold_change for {key} is {value}, which is not a ratio; "
                    "a linear fold change is non-negative (a log scale is signed). "
                    "Zero is a measured numerator below detection, not a missing key"
                )
        if self.protein_fold_change_se is not None:
            for key, se in self.protein_fold_change_se.items():
                if key not in self.protein_fold_change:
                    raise ValueError(f"SE key {key} not in protein_fold_change")
                if not math.isnan(se) and se < 0:
                    raise ValueError(f"SE for {key} must be non-negative")
        for name in (
            "protein_fold_change_p_value",
            "protein_fold_change_p_value_adjusted",
        ):
            mapping = getattr(self, name)
            if mapping is None:
                continue
            for key, p in mapping.items():
                if key not in self.protein_fold_change:
                    raise ValueError(f"{name} key {key} not in protein_fold_change")
                if math.isnan(p):
                    continue
                if math.isinf(p) or not 0.0 <= p <= 1.0:
                    raise ValueError(
                        f"{name} for {key} is {p}, not a probability in [0, 1]"
                    )
        adjusted = self.protein_fold_change_p_value_adjusted is not None
        if adjusted and self.p_value_adjustment_method is None:
            raise ValueError(
                "adjusted p-values name their correction: set p_value_adjustment_method"
            )
        if not adjusted and self.p_value_adjustment_method is not None:
            raise ValueError(
                "p_value_adjustment_method describes stored adjusted p-values; set "
                "protein_fold_change_p_value_adjusted or leave the method None"
            )
        return self

    def neutral_reference(self) -> dict[str, float]:
        """The denominator's own value on this record's scale, for every stored key.

        Not a measurement: a fold change's reference is its neutral value by
        definition (1.0 linear, 0.0 on a log scale), so experiment over reference
        reproduces the released number exactly and nothing is imputed.
        """
        neutral = self.fold_change_scale.neutral_value
        return dict.fromkeys(sorted(self.protein_fold_change), neutral)


class ProteinFoldChangeExperimentReference(ExperimentReference, ModelStrict):
    """Reference (control) context for a protein fold-change experiment."""

    experiment_reference_type: str = "protein_fold_change"
    phenotype_reference: ProteinFoldChangePhenotype


class ProteinFoldChangeExperiment(Experiment, ModelStrict):
    """Experiment measuring a per-protein fold change against a reference strain."""

    experiment_type: str = "protein_fold_change"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: ProteinFoldChangePhenotype


# --- end #770 ------------------------------------------------------------------- #


# --- begin #921: the phosphosite intensity family ------------------------------ #
# A mass-spectrometry proteome measurement AT A RESIDUE: the precursor signal of the
# phosphopeptides that carry one modified site, per sample. A SIBLING of
# ``ProteinAbundancePhenotype`` under ``Phenotype`` (the schema has no proteome parent
# class; inserting one would change the bases of the served protein-abundance leaf),
# not a mode of it: a site intensity moves with the site's occupancy AND with its
# protein's abundance, so keying it on a protein in the abundance leaf would put two
# quantities under one label (#921). Potel 2018 (E. coli, PXD008369) is the first
# consumer; Leutert 2023 (yeast) releases the same per-sample shape beside a
# differential one, which would be a further sibling (a ratio is a meaning change).
class PhosphoResidue(StrEnum):
    """The phosphorylated amino acid of a site, by its one-letter code.

    S, T and Y carry an O-phosphate. H carries an N-phosphate, the residue Potel 2018
    exists to measure: its first author's dissertation, Chapter V (the reprint of the
    paper), "high ΔG of hydrolysis of the phosphoramidate bond makes the
    phosphohistidine relatively" unstable, which is why acidic enrichment had missed it
    (``torchcell-raw/potelWidespreadBacterialProtein2018/paper/thesis/
    Potel.pdftotext.txt``, sha256 ``05a50657...``). The member value is the letter the
    release writes in its ``Amino acid`` column.
    """

    serine = "S"
    threonine = "T"
    tyrosine = "Y"
    histidine = "H"

    @property
    def is_phosphohistidine(self) -> bool:
        """True for the N-phosphorylated histidine, False for the three O-phosphates."""
        return self is PhosphoResidue.histidine


class ProteinIdNamespace(StrEnum):
    """The identifier space a phosphosite's protein ids are written in.

    One member today, the UniProtKB accession a proteomics search database keys on
    (Potel 2018 searched the "reviewed E. coli K12 database (Uniprot, March 2016)").
    A release keyed on another namespace (a yeast systematic ORF) is a new member with
    its own pattern, so the ids of two namespaces never compare as one.
    """

    uniprotkb_accession = "uniprotkb_accession"


PROTEIN_ID_PATTERNS: dict[ProteinIdNamespace, str] = {
    ProteinIdNamespace.uniprotkb_accession: UNIPROT_ACCESSION_PATTERN
}
"""The pattern every protein id of each namespace must match."""


class PhosphositeQuantification(StrEnum):
    """Whether a released site carries a precursor intensity in one sample.

    ``not_quantified`` is the released ``0`` of a MaxQuant intensity column: the site
    was identified in the experiment but no precursor signal was assigned to it in this
    sample. It is a status and never a value, because a zero intensity is not a
    measurement of zero phosphorylation, and never a dropped key, because the site's
    identification belongs to the record whether or not this sample quantified it.
    """

    quantified = "quantified"
    not_quantified = "not_quantified"


# ``CultureGrowthPhase`` is defined above ``Environment``, which carries it (#1045).


PHOSPHOSITE_KEY_SEPARATOR = "|"
"""Separates the three parts of a phosphosite key: proteins, residue, positions."""
PHOSPHOSITE_LIST_SEPARATOR = ";"
"""Joins the members of a multi-protein site, the release's own ``;``."""


class Phosphosite(ModelStrict):
    """One phosphosite as its release identifies it, with the evidence for the call.

    A site the search could not assign to one protein is NOT split: Potel 2018 lists 42
    of its 2,129 sites on more than one gene (``pflB;tdcE;grcA`` at ``734;738;101``;
    ``tufA;tufB`` at ``313;313`` under the one accession ``P0CE47``), and the record
    keeps the released lists in the released order. ``positions`` pairs one 1-based
    position with each gene name (the Table 2 legend: "Gene names, the gene name of
    proteins" and "Positions, the position of identified phosphosite within the protein
    associated with"), while ``protein_ids`` may be shorter, since one accession can
    stand for identical proteins of two genes.

    The identification fields are the release's per-site evidence, constant across its
    samples: the localization probability, and the posterior error probability, search
    score and delta score of the best phosphopeptide carrying the site, with whether a
    diagnostic immonium ion was seen. ``sequence_windows`` are the residues around the
    site (``_`` pads a protein terminus), one per distinct protein sequence, and each
    must center on ``residue``.
    """

    protein_ids: list[str] = Field(
        description="the protein ids the release assigns the site to, in its order"
    )
    protein_id_namespace: ProteinIdNamespace = Field(
        description="the identifier space of protein_ids"
    )
    gene_names: list[str] = Field(
        description="the gene names the release lists for the site, in its order"
    )
    positions: list[int] = Field(
        description="1-based residue position of the site in each gene's protein, "
        "paired with gene_names"
    )
    residue: PhosphoResidue = Field(description="the phosphorylated amino acid")
    sequence_windows: list[str] = Field(
        description="the released sequence window(s) centered on the site, one per "
        "distinct protein sequence; '_' pads a terminus"
    )
    localization_probability: float = Field(
        description="probability the phosphate sits on this residue, in [0, 1]"
    )
    posterior_error_probability: float = Field(
        description="posterior error probability of the best phosphopeptide carrying "
        "the site, in [0, 1]"
    )
    identification_score: float = Field(
        description="search-engine score of that best phosphopeptide (Andromeda for a "
        "MaxQuant release)"
    )
    delta_score: float = Field(
        description="score difference to the second-best peptide with a different "
        "sequence"
    )
    diagnostic_peak: bool = Field(
        description="whether a diagnostic immonium ion was observed in the spectra "
        "identifying the site"
    )

    @model_validator(mode="after")
    def _check_site(self) -> "Phosphosite":
        """Ids in their namespace, paired positions, centered windows, probabilities."""
        if not self.protein_ids:
            raise ValueError("a phosphosite names at least one protein id")
        pattern = PROTEIN_ID_PATTERNS[self.protein_id_namespace]
        for protein_id in self.protein_ids:
            if not re.match(pattern, protein_id):
                raise ValueError(
                    f"{protein_id!r} is not a {self.protein_id_namespace} id"
                )
        if not self.gene_names or any(not name for name in self.gene_names):
            raise ValueError("a phosphosite names at least one non-empty gene name")
        if len(self.positions) != len(self.gene_names):
            raise ValueError(
                f"{len(self.positions)} positions for {len(self.gene_names)} gene "
                "names; the release pairs one position with each gene"
            )
        if any(position < 1 for position in self.positions):
            raise ValueError(f"positions are 1-based, got {self.positions}")
        if not self.sequence_windows:
            raise ValueError("a phosphosite carries at least one sequence window")
        for window in self.sequence_windows:
            if len(window) % 2 == 0:
                raise ValueError(f"window {window!r} has no center residue")
            if window[len(window) // 2] != self.residue.value:
                raise ValueError(
                    f"window {window!r} does not center on {self.residue.value}"
                )
        for name in ("localization_probability", "posterior_error_probability"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} is {value}, not a probability in [0, 1]")
        for name in ("identification_score", "delta_score"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        return self

    def key(self) -> str:
        """The site's record key: released proteins, residue and positions, verbatim.

        ``P00350|S|86`` for a one-protein site and ``P09373;P42632;P68066|S|734;738;101``
        for a site the release lists on three, so a multi-protein site is one key and
        never three guessed ones.
        """
        return PHOSPHOSITE_KEY_SEPARATOR.join(
            (
                PHOSPHOSITE_LIST_SEPARATOR.join(self.protein_ids),
                self.residue.value,
                PHOSPHOSITE_LIST_SEPARATOR.join(str(p) for p in self.positions),
            )
        )


class PhosphositeIntensityPhenotype(Phenotype, ModelStrict):
    """Per-site phosphopeptide precursor intensity in ONE sample, as released.

    One record is one sample (one enrichment and injection). ``sites`` holds every site
    the release identifies, keyed by :meth:`Phosphosite.key`; ``quantification`` says
    for each of them whether this sample assigned it an intensity; and
    ``phosphosite_intensity`` holds the released number for exactly the quantified
    ones. A released ``0`` is therefore ``not_quantified`` and absent from the intensity
    map, never a stored zero and never a dropped site. The number is the instrument's
    summed precursor signal on its own arbitrary scale (``measurement_type`` names the
    acquisition and the software), so two samples compare only within one release.

    The sample is described where it is measured: ``sample_label`` is the release's own
    name for the column, ``replicate`` its replicate number, ``replicate_unit`` whether
    that replicate is a biological or a technical one, and ``harvest_growth_phase`` /
    ``harvest_optical_density`` when the culture was taken. Each of the last three is a
    value or a typed ``ProvenanceGap``: Potel 2018 calls its twelve samples "n=12
    biological replicates" in two SI legends while its reporting summary and the
    dissertation reprint call each condition's three "technical triplicates", so the
    unit is a gap until the published Online Methods are read (#922), not a pick.
    """

    graph_level: str = "node"
    label_name: str = "phosphosite_intensity"
    label_statistic_name: str | None = None

    phosphosite_intensity: dict[str, float] = Field(
        description="site key -> the released precursor intensity, for the sites this "
        "sample quantified; strictly positive"
    )
    quantification: dict[str, PhosphositeQuantification] = Field(
        description="site key -> whether this sample quantified the site, for every "
        "site the release identifies"
    )
    sites: dict[str, Phosphosite] = Field(
        description="site key -> the site's proteins, residue, positions and "
        "identification evidence"
    )
    measurement_type: str = Field(
        description="the acquisition and quantification, e.g. "
        "'fe3_imac_lc_msms_maxquant_summed_xic'"
    )
    sample_label: str = Field(
        description="the release's own name for this sample's column, verbatim"
    )
    replicate: int = Field(description="the release's replicate number, 1-based")
    replicate_unit: SampleUnit | None = Field(
        default=None,
        description="what one replicate is (biological or technical); None only with "
        "a ProvenanceGap",
    )
    harvest_growth_phase: CultureGrowthPhase | None = Field(
        default=None,
        description="the growth phase the culture was harvested in; None only with a "
        "ProvenanceGap",
    )
    harvest_optical_density: float | None = Field(
        default=None,
        description="OD600 of the culture at harvest, as the source states it; None "
        "only with a ProvenanceGap",
    )

    @model_validator(mode="after")
    def validate_phosphosite_intensity(self) -> "PhosphositeIntensityPhenotype":
        """Keys agree across the three maps; intensities positive; sample fields set."""
        if not self.sites:
            raise ValueError("sites cannot be empty")
        for key, site in self.sites.items():
            if site.key() != key:
                raise ValueError(
                    f"site key {key!r} is not its site's key {site.key()!r}"
                )
        if set(self.quantification) != set(self.sites):
            raise ValueError("quantification keys must match sites keys")
        quantified = {
            key
            for key, status in self.quantification.items()
            if status is PhosphositeQuantification.quantified
        }
        if set(self.phosphosite_intensity) != quantified:
            raise ValueError(
                "phosphosite_intensity keys must be exactly the quantified sites"
            )
        for key, value in self.phosphosite_intensity.items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"phosphosite_intensity for {key} is {value}; an unquantified "
                    "site is a not_quantified status, never a stored zero"
                )
        if not self.sample_label or not self.measurement_type:
            raise ValueError("sample_label and measurement_type are non-empty")
        if self.replicate < 1:
            raise ValueError(f"replicate is 1-based, got {self.replicate}")
        od = self.harvest_optical_density
        if od is not None and (not math.isfinite(od) or od <= 0.0):
            raise ValueError(f"harvest_optical_density must be positive, got {od}")
        _require_value_or_gap(
            self, ("replicate_unit", "harvest_growth_phase", "harvest_optical_density")
        )
        return self


# --- end #921 ------------------------------------------------------------------- #


class AssayType(StrEnum):
    """HOW an environment-response readout was physically measured (experimental design).

    Orthogonal to ``MeasurementType`` (WHAT the number is): a pooled Bar-seq assay can
    yield a ``log2_ratio`` OR a ``z_score``, so the two axes cross. The free-text
    ``units`` string is NOT a substitute for this typed method axis.

    - ``pooled_competitive_growth_barcode``: pooled competitive growth read out by
      molecular barcodes (HIP/HOP, Bar-seq).
    - ``colony_size_array``: pinned colony-size array (SGA / condition-SGA).
    - ``spot_dilution``: serial-dilution spot growth on plates.
    - ``halo_zone``: halo / zone-of-inhibition (disk-diffusion) assay.
    - ``liquid_od_growth``: liquid-culture optical-density growth curve / MIC.
    - ``biosensor_readout``: a biosensor / reporter signal (e.g. fluorescence).
    - ``other``: a measured assay not covered above (record detail in ``units``).
    - ``pooled_survival_barcode``: a pooled library exposed to a LETHAL treatment for a
      stated time, the survivors recovered as colonies on a permissive plate, and each
      strain's share of the survivors read out by its molecular barcode (Gibney 2013:
      1-mL aliquots of the pooled prototrophic deletion collection held at 50 C for 0 to
      15 min, plated on YPD, "at least 1 million separate colonies from each time
      point", barcodes sequenced). Distinct from
      ``pooled_competitive_growth_barcode``: there the strains differ in how fast they
      GROW in the treated culture over generations; here nothing grows during the
      treatment and the strains differ in how fast they DIE, so the number is a
      survival, not a growth, difference.
    """

    pooled_competitive_growth_barcode = "pooled_competitive_growth_barcode"
    colony_size_array = "colony_size_array"
    spot_dilution = "spot_dilution"
    halo_zone = "halo_zone"
    liquid_od_growth = "liquid_od_growth"
    biosensor_readout = "biosensor_readout"
    other = "other"
    pooled_survival_barcode = "pooled_survival_barcode"  # Gibney 2013 (additive)


class MeasurementType(StrEnum):
    """What an environment-response readout number IS, so heterogeneous chemogenomic
    scores are never silently compared.

    - ``log2_ratio``: log2(treatment/control) barcode abundance / fitness ratio
      (Vanacloig).
    - ``z_score``: standardized fitness/growth deviation (Wildenhain; Hoepfner z-score
      columns). It ALSO covers the variance-normalized colony-size score the
      *E. coli* chemical-genomics arrays release as a "fitness-score" (Shiver 2016,
      Nichols 2011 and the Collins 2006 pipeline they are computed with), and there is
      deliberately NO ``s_score`` member for that family. The reason is the sourcing
      rather than the statistics: no mirrored text calls the released number an S-score.
      Shiver 2016 says only that "These fitness-scores represent the statistical
      significance of a change in colony size for a particular condition, with negative
      and positive fitness-scores representing sensitivity and resistance,
      respectively", and that its pipeline "built upon previous analyses [8,18]" --
      Nichols 2011 and Collins 2006, NEITHER of which is in the literature mirror
      (#691). Its own Methods name the standardizing step, "variance normalization of
      the data (to improve reproducibility of measurements between plates)", which is
      what this member's "standardized" means. A member named after a statistic whose
      definition we cannot read would be a label with no provenance behind it, so the
      S-score identification stays an explicitly labeled inference in the loader and in
      ``[[torchcell.datasets.ecoli.shiver2016]]`` (issue #749).
    - ``sensitivity_score``: HIP/HOP sensitivity / fitness-defect score (Hoepfner MADL,
      Hillenmeyer, Lee).
    - ``categorical``: NOMINAL qualitative call with no order among its terms
      (Auesukaree sensitive/tolerant; Mormino enhanced-signal/no-effect).
    - ``ordinal``: a RANKED grade on a source-defined scale, where the ranks are ordered
      but the spacing between them carries no meaning (Smith 2006 scores the clear zone
      4/3/2/1 = larger than wild type / wild type / less than wild type / small or not
      detectable, and growth on acetate 3/2.5/2/1). Distinct from ``categorical`` because
      the order is real (a 2 lies between a 1 and a 3) and distinct from every numeric
      member because the number is a rank, not a measured quantity: averaging it or
      comparing it to a z-score is meaningless. Like ``categorical``, it requires
      ``category``; unlike it, ``environment_response`` may carry the rank itself.
    - ``growth_rate``: absolute or normalized growth rate / doubling time.
    - ``relative_growth_rate``: the RUN's wild-type generation time divided by the well's
      generation time, so 1.0 = grows like the wild type, below 1.0 = slower, above 1.0 =
      faster. Distinct from ``growth_rate``, which is an absolute rate in the assay's own
      units: this number is a dimensionless ratio against a wild-type control measured in
      the SAME run, so it is comparable across runs where a raw rate is not. Its
      denominator is the well, which is why a slower strain scores below 1.0.
    - ``differential_fitness``: SIGNED difference of normalized colony-size fitness in a
      test condition minus the matched reference condition (Costanzo 2021 condition-SGA:
      "the difference in colony size measured in a particular test condition versus the
      matched reference condition for each mutant"); negative = condition-hypersensitive,
      0 = fitness unchanged vs reference. Distinct from ``growth_rate`` (a rate, which is
      non-negative) -- a differential is routinely negative.
    - ``control_regression_residual``: SIGNED residual of a strain's colony size in a test
      condition regressed on the SAME strain's colony size on a matched control plate
      (Bloom 2019 segregant panels: ``residuals(lm(s.radius.mean ~ ctrl.s.radius.mean))``
      against the same-cross, same-batch YPD or YNB plate); 0 = grew exactly as predicted
      from control growth. Distinct from ``differential_fitness`` (a plain subtraction of
      two normalized fitnesses): a regression residual removes the control-plate slope, so
      the two are not comparable numbers.
    - ``colony_size``: ABSOLUTE end-point colony size (mean radius in image pixels for the
      Bloom 2019 control plates); non-negative, unnormalized, scale is the assay's own.
    - ``condition_growth_ratio``: a strain's end-point growth on the TEST plate divided by
      the SAME strain's growth on the control plate of the same screen (Peter 2018: the
      "growth ratio between stress media and standard YPD medium at 30 C" of each of 971
      natural isolates); 1.0 = grows as on the control, non-negative, 0 = no colony.
      Distinct from ``relative_growth_rate`` (the denominator there is the run's WILD
      TYPE in the same condition, and the numbers are generation times), from
      ``differential_fitness`` (a signed difference, 0 at the control) and from
      ``control_regression_residual`` (a residual with the control slope removed).
    - ``cell_yield``: ABSOLUTE number of cells a colony population yields over its
      growth curve, from calibrated colony images (De Chiara 2022's Scan-o-matic
      "total cell yields (y)", released in cells). Distinct from ``colony_size``,
      which is an end-point size on an image scale (pixels): this is a cell count, and
      the source does not say whether it is the final population or the gain over the
      inoculum, so it is named for what the source calls it.
    - ``relative_fitness``: SIGNED fitness of one barcode lineage relative to the mean
      fitness of the pooled population it competed in, as a lineage-tracking estimator
      reports it from read-count trajectories (Hale 2024: PyFitSeq Malthusian fitness on
      a time axis in generations, then shifted per assay to a stated reference); 0 =
      grows like the reference. Distinct from ``log2_ratio`` (an end-point abundance
      ratio, not a fitted growth rate) and from ``relative_growth_rate`` (a ratio against
      a wild-type well, not a difference against a pooled population).
    - ``optical_density``: ABSOLUTE absorbance of a liquid culture read at a stated
      wavelength after a stated incubation (Baba 2006 Supplementary Table 3: each Keio
      mutant's OD600 after 22 h in LB and 24 h and 48 h in glucose MOPS), on the plate
      reader's own scale and unnormalized. Distinct from ``growth_rate`` (a rate fitted
      over a curve; this is one end-point reading), from ``cell_yield`` (a cell count,
      not an absorbance) and from ``colony_size`` (a solid-plate image measure).
    - ``barcode_intensity``: ABSOLUTE normalized hybridization signal of ONE molecular
      barcode (an uptag or a downtag) of one strain on a barcode microarray, read from
      the genomic DNA of a pooled sample and released on the array's own intensity
      scale, before any ratio is taken (Kofoed 2015 Table S4: each ts allele's uptag
      and downtag "normalized signal intensity" in the array scrapate and after 20
      generations of pooled growth, beside the same tag's control intensity). Distinct
      from ``log2_ratio`` (the treatment-over-control ratio a consumer may compute from
      two such intensities; the release states the two numbers, not their ratio), from
      ``optical_density`` (an absorbance of a culture, not a per-strain signal) and
      from ``relative_fitness`` (a fitted growth rate). The number confounds the
      strain's abundance in the pool with whether its barcode is intact, which is why
      it is never read as a fitness without its control.
    - ``lag_time``: ABSOLUTE duration of the lag before a liquid culture resumes
      growth, as a growth-curve extractor reports it from the culture's optical-density
      curve (Mukherjee 2021 Data5 "Absolute Lag": the "growth lag" PRECOG estimates
      from each Bioscreen culture's calibrated OD600 curve). A time, on the source's
      own time axis. Distinct from ``growth_rate`` (the rate or doubling time of the
      growth phase that follows; the two are separate parameters of one curve, and
      Mukherjee 2021 reports them uncorrelated) and from ``optical_density`` (an
      absorbance, not a time).
    - ``optical_density_yield``: ABSOLUTE growth yield of a liquid culture on the
      optical-density scale, as a growth-curve extractor reports it over the culture's
      curve (Mukherjee 2021 Data5 "Absolute Yield": the "growth yield" PRECOG estimates
      from each Bioscreen culture's calibrated OD600 curve). Distinct from
      ``cell_yield`` (a calibrated CELL COUNT of a colony population; this is a
      culture density in OD units), from ``optical_density`` (ONE end-point reading
      after a stated incubation; this is a parameter extracted over the whole curve)
      and from ``growth_rate`` (a rate). The source does not print whether it is the
      final density or the gain over the inoculum, so it is named for what the source
      calls it, as ``cell_yield`` is.
    """

    log2_ratio = "log2_ratio"
    z_score = "z_score"
    sensitivity_score = "sensitivity_score"
    categorical = "categorical"
    ordinal = "ordinal"
    growth_rate = "growth_rate"
    relative_growth_rate = "relative_growth_rate"
    differential_fitness = "differential_fitness"
    control_regression_residual = "control_regression_residual"
    colony_size = "colony_size"
    # ADDITIVE (Peter 2018 phenome): a same-strain test-over-control growth ratio.
    condition_growth_ratio = "condition_growth_ratio"
    cell_yield = "cell_yield"  # De Chiara 2022 (additive)
    relative_fitness = "relative_fitness"  # Hale 2024
    optical_density = "optical_density"  # Baba 2006 Table 3 (additive, #927)
    barcode_intensity = "barcode_intensity"  # Kofoed 2015 Table S4 (additive)
    # ADDITIVE (Mukherjee 2021 Data5): the lag and the growth yield a growth-curve
    # extractor reports beside the generation time of one liquid culture.
    lag_time = "lag_time"
    optical_density_yield = "optical_density_yield"


class ResponseCategory(StrEnum):
    """The controlled vocabulary a qualitative environment-response call resolves to.

    Every categorical screen invents its own words for the same small set of outcomes
    ("sensitive", "tolerant", "++", "wild type", "defective"), so a free-text category
    joins nothing: two screens reporting the same biology land in different buckets and a
    single screen's vocabulary is unknowable without reading its loader. This enum is the
    shared axis; the source's own word is kept verbatim in
    ``EnvironmentResponsePhenotype.category_label``, so nothing is lost by mapping.

    The axis is the strain's growth/readout RELATIVE TO the record's declared reference,
    in the perturbed environment. Five members form an ORDER (``enhanced`` >
    ``no_change`` > ``mildly_reduced`` > ``reduced`` > ``severely_reduced``); the
    remaining three are deliberately unordered, because a source that reports only a
    binary hit call has not measured a severity and a mapping must not invent one.

    - ``enhanced``: measurably better than the reference (Smith 2006 clear-zone 4,
      "larger than wild type"; a biosensor signal above control).
    - ``no_change``: indistinguishable from the reference (Smith 2006 score 3 "wild
      type"; Mota 2024's unlisted strains, "no detectable susceptibility").
    - ``mildly_reduced``: a slight deficit short of a clear one (Smith 2006 growth 2.5,
      the released table's undocumented intermediate grade).
    - ``reduced``: a clear but partial deficit (Smith 2006 score 2, "less than wild type"
      / "moderate"; Mota 2024 ``+``, minor-to-moderate growth inhibition).
    - ``severely_reduced``: growth or signal essentially abolished (Smith 2006 score 1,
      "small or not detectable" / "little/no growth"; Mota 2024 ``++``, total growth
      inhibition).
    - ``sensitive``: an UNGRADED hit call under stress, where the source reports only
      that the strain is affected (Auesukaree 2009's listed stress-sensitive mutants).
      Not a synonym for ``reduced``: mapping it there would assert a severity the source
      never scored.
    - ``resistant``: the ungraded opposite, a strain called tolerant of a stress that
      affects the reference.
    - ``not_determined``: the strain was screened but no call could be made (a failed or
      excluded well), which is distinct both from ``no_change`` and from absence.
    """

    enhanced = "enhanced"
    no_change = "no_change"
    mildly_reduced = "mildly_reduced"
    reduced = "reduced"
    severely_reduced = "severely_reduced"
    sensitive = "sensitive"
    resistant = "resistant"
    not_determined = "not_determined"


#: Measurement types whose readout is a CALL rather than a quantity, so a ``category`` is
#: required and a numeric ``environment_response`` is optional.
CATEGORICAL_MEASUREMENT_TYPES: frozenset[MeasurementType] = frozenset(
    {MeasurementType.categorical, MeasurementType.ordinal}
)

# --------------------------------------------------------------------------- #
# ABSOLUTE environment-response readouts (#776). ADDITIVE: a name for the
# measurement types that are a quantity on the assay's own scale rather than a
# response relative to a control, so the verifier's reference rule can be relaxed
# for exactly those and refuse to be relaxed for anything else.
# --------------------------------------------------------------------------- #
#: Measurement types whose number is an ABSOLUTE quantity in the assay's own units, so
#: the record's reference states the reference condition's own measured value and NOT a
#: centered 0. A relative readout (``log2_ratio``, ``z_score``, ``sensitivity_score``,
#: ``differential_fitness``, ``control_regression_residual``, ``relative_growth_rate``)
#: is 0 at the control by construction and is deliberately absent: the
#: ``reference_centered=False`` branch of the environment-response verifier requires
#: every record's type to be a member here, which is what keeps the relief from being a
#: blanket relaxation. ``colony_size`` is here because Bloom 2019's two control-plate
#: conditions release the raw colony radius; ``growth_rate`` because Caglar 2017 Table S5
#: releases a doubling time in minutes; ``cell_yield`` because De Chiara 2022 releases
#: each colony population's cell yield in cells; ``lag_time`` and
#: ``optical_density_yield`` because Mukherjee 2021 Data5 releases each Bioscreen
#: culture's PRECOG lag and growth yield on their own scales.
ABSOLUTE_MEASUREMENT_TYPES: frozenset[MeasurementType] = frozenset(
    {
        MeasurementType.growth_rate,
        MeasurementType.colony_size,
        MeasurementType.cell_yield,  # De Chiara 2022: cells per colony population
        MeasurementType.optical_density,  # Baba 2006 Table 3: end-point OD600 (#927)
        # Kofoed 2015 Table S4: a barcode's array intensity; the reference states
        # the same barcode's control intensity, not a centered 0.
        MeasurementType.barcode_intensity,
        MeasurementType.lag_time,  # Mukherjee 2021 Data5: PRECOG growth lag
        MeasurementType.optical_density_yield,  # Mukherjee 2021 Data5: PRECOG yield
    }
)
# --------------------------------------------------------------------------- #
# end ABSOLUTE environment-response readouts (#776)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# RATIO environment-response readouts. ADDITIVE, and the same shape as the
# ABSOLUTE set above: a name for the measurement types whose control is 1.0
# rather than 0, so the verifier's reference rule can be relaxed for exactly
# those and refuse to be relaxed for anything else.
# --------------------------------------------------------------------------- #
#: Measurement types whose number is a RATIO against a control measured in the same run,
#: so an unaffected strain scores 1.0 and the record's reference states 1.0 rather than a
#: centered 0. ``relative_growth_rate`` (the run's wild type as the denominator) and
#: ``condition_growth_ratio`` (the same strain on the control plate as the denominator)
#: qualify: a difference-scaled relative readout (``log2_ratio``, ``z_score``,
#: ``differential_fitness``, ``control_regression_residual``) is 0 at its control, and an
#: absolute quantity has no control in its units at all (``ABSOLUTE_MEASUREMENT_TYPES``).
#: The verifier's ``reference_unit_scaled=True`` branch requires every record's type to be
#: a member here, which is what keeps the relief from being a blanket relaxation. Hawkins
#: 2020's mismatch-CRISPRi relative fitness (strain doublings / wild-type doublings), the
#: Bioscreen panels' wild-type-relative growth rate and Peter 2018's growth ratios over
#: the YPD 30 C plate are the readouts that need it.
RATIO_MEASUREMENT_TYPES: frozenset[MeasurementType] = frozenset(
    {MeasurementType.relative_growth_rate, MeasurementType.condition_growth_ratio}
)
#: What a ratio readout's control is by construction.
RATIO_REFERENCE_VALUE: float = 1.0
# --------------------------------------------------------------------------- #
# end RATIO environment-response readouts
# --------------------------------------------------------------------------- #


class EnvironmentResponsePhenotype(Phenotype, ModelStrict):
    """A strain's fitness/growth RESPONSE to an environmental perturbation.

    For chemical-genomic / stress screens where a (usually deletion) strain's fitness
    in a perturbed environment is scored relative to a control. Distinct from
    ``FitnessPhenotype`` -- a strictly positive ko/wt growth-rate RATIO that clamps
    non-positive values to 0 -- because this readout is a SIGNED score (log2 ratio,
    z-score, sensitivity score) that is routinely NEGATIVE, or a qualitative
    ``category``. ``measurement_type`` records WHAT the number is, ``assay_type`` records
    HOW it was measured (the experimental design), and ``units`` gives its human-readable
    definition -- ``units`` is NOT a substitute for the typed ``assay_type`` axis. The
    uncertainty ontology mirrors ``FitnessPhenotype``:
    ``environment_response_se`` is the DERIVED, ML-facing SE (auto-filled from the
    source-reported uncertainty + its type via ``derive_se``).

    A qualitative call is TYPED: ``category`` is a ``ResponseCategory`` on the shared
    cross-screen axis and ``category_label`` holds the source's own word for it, so a
    screen's private vocabulary stays readable without becoming the join key.
    ``screen_id`` names the screening run a measurement came from, which is what keeps
    two independent screens of the same compound at the same dose from collapsing into
    one record.
    """

    graph_level: str = "global"
    label_name: str = "environment_response"
    label_statistic_name: str | None = "environment_response_se"

    measurement_type: MeasurementType = Field(
        description="what the response number is (log2_ratio, z_score, ...)"
    )
    assay_type: AssayType | None = Field(
        default=None,
        description="HOW the response was measured (experimental design); orthogonal to "
        "measurement_type (WHAT the number is). Free-text units is NOT a substitute for "
        "this typed method axis. None until sourced; a genuine absence is a ProvenanceGap "
        "on 'assay_type'.",
    )
    environment_response: float | None = Field(
        default=None,
        description="signed numeric score (log2 ratio, z-score, sensitivity score, "
        "growth rate); None only for a purely categorical readout",
    )
    category: ResponseCategory | None = Field(
        default=None,
        description="the qualitative call on the shared ResponseCategory axis; None for "
        "purely numeric readouts",
    )
    category_label: str | None = Field(
        default=None,
        description="the source's own word or symbol for that call, verbatim (e.g. "
        "'++', 'tolerant', 'wild type', the ordinal '4'), so the mapping onto "
        "ResponseCategory is auditable and nothing the source said is lost. Requires "
        "`category`: a label with no typed call is the free-text state this axis "
        "replaces.",
    )
    environment_response_se: float | None = Field(
        default=None,
        description="standard error of the response (primary uncertainty statistic)",
    )
    environment_response_uncertainty: float | None = Field(
        default=None,
        description="source-reported uncertainty number, verbatim (meaning given by "
        "environment_response_uncertainty_type)",
    )
    environment_response_uncertainty_type: UncertaintyType | None = Field(
        default=None,
        description="what environment_response_uncertainty IS (sample_sd, ...)",
    )
    n_samples: int | None = Field(
        default=None,
        description="number of independent replicate measurements of the response",
    )
    sample_unit: SampleUnit | None = Field(
        default=None,
        description="what one sample in n_samples is (biological_replicate, ...)",
    )
    units: str | None = Field(
        default=None,
        description="human-readable definition/units of the score, e.g. "
        "'log2(inhibitor/control)'",
    )
    screen_id: str | None = Field(
        default=None,
        description="the source's own identifier for the SCREEN this measurement came "
        "from (Hoepfner 2014's internal study number, a plate/round id). A compound at "
        "one dose can be screened more than once, and once the compound name is cleaned "
        "those runs become indistinguishable: Hoepfner has 45 columns that collide on "
        "(compound, dose) alone, so the screen id is what keeps one strain x one "
        "condition L1-unique instead of silently merging independent measurements.",
    )
    # ----------------------------------------------------------------------- #
    # ADDITIVE (#776): a two-sided confidence-interval carrier, and the
    # per-replicate identifier a source that releases one row per replicate
    # curve needs. Nothing above this block changes.
    # ----------------------------------------------------------------------- #
    environment_response_lower: float | None = Field(
        default=None,
        description="the SOURCE's lower confidence limit of the response, verbatim, at "
        "`confidence_level`. The counterpart of FluxPhenotype.net_flux_lower: a "
        "two-sided bound is not a single number, so naming one side as THE statistic "
        "(feeding a half-width to UncertaintyType.ci95) would misreport it. Caglar 2017 "
        "Table S5's interval is asymmetric in 55 of 55 rows (upper-to-lower half-width "
        "ratio median 1.3187), which is what makes a half-width field unusable for it.",
    )
    environment_response_upper: float | None = Field(
        default=None,
        description="the SOURCE's upper confidence limit of the response, verbatim, at "
        "`confidence_level`. Deliberately NOT validated to lie above "
        "`environment_response`: a limit carried through a nonlinear transform can come "
        "out below the value or negative (Caglar 2017 Table S5 Glycerol replicate 1 "
        "releases 95p = -1027.769034, the image under DT = log_e 2 / slope of a slope "
        "interval that straddles zero), and repairing or dropping it would substitute "
        "our arithmetic for the released bytes. The environment-response verifier's L2 "
        "`interval_orientation` rule counts such rows against a DECLARED oracle, so the "
        "count is measured and a regression in it fails the gate.",
    )
    confidence_level: float | None = Field(
        default=None,
        description="the level the two limits are stated at, as a fraction (0.95 for a "
        "95% interval). Required whenever either limit is set -- an unlabeled interval "
        "is the state the typed uncertainty axis exists to prevent.",
    )
    replicate_id: str | None = Field(
        default=None,
        description="the source's own identifier for ONE replicate measurement of a "
        "(strain, condition), when the release is per replicate rather than an "
        "aggregate (Caglar 2017 Table S5's `replicate` column: one row per biological "
        "replicate growth curve, each with its own interval and r^2). It joins the L1 "
        "uniqueness key, so independently released replicate curves stay distinct "
        "records instead of colliding as duplicates and nothing has to be aggregated "
        "into a mean the source never released. None when the source releases one "
        "aggregated measurement per (strain, condition), which is every other dataset.",
    )
    # ----------------------------------------------------------------------- #
    # end ADDITIVE (#776)
    # ----------------------------------------------------------------------- #
    # ----------------------------------------------------------------------- #
    # ADDITIVE (#863): a per-record test of the response, the shape of the
    # protein-fold-change family's p-value pair but scalar (one response per
    # record). A p-value is a TEST of the number, not a dispersion of it, so it
    # never feeds environment_response_uncertainty or the derived SE. Nothing
    # above this block changes.
    # ----------------------------------------------------------------------- #
    environment_response_p_value: float | None = Field(
        default=None,
        description="the UNADJUSTED p-value the source released for this response's "
        "test, as a probability in [0, 1], verbatim (a released 0 is stored as 0; it "
        "is the source's rounding of a small value, not a placeholder). The test "
        "itself is named in `units` or the dataset's provenance (Wang 2024: TRANSIT "
        "resampling, a permutation test of the log2FC). None when the source releases "
        "no test.",
    )
    environment_response_p_value_adjusted: float | None = Field(
        default=None,
        description="the multiple-testing-adjusted p-value the source released for the "
        "same test, as a probability in [0, 1], verbatim; p_value_adjustment_method "
        "names the correction",
    )
    p_value_adjustment_method: str | None = Field(
        default=None,
        description="the multiple-testing correction behind "
        "environment_response_p_value_adjusted, e.g. 'benjamini_hochberg' (the same "
        "vocabulary as ProteinFoldChangePhenotype.p_value_adjustment_method). Required "
        "whenever an adjusted p-value is stored and forbidden otherwise",
    )
    # ----------------------------------------------------------------------- #
    # end ADDITIVE (#863)
    # ----------------------------------------------------------------------- #
    # ----------------------------------------------------------------------- #
    # ADDITIVE (Wetmore 2015 own release): the released test statistic of the
    # response. A test statistic is a TEST of the number, like the p-value above,
    # so it never feeds environment_response_uncertainty or the derived SE.
    # Nothing above this block changes.
    # ----------------------------------------------------------------------- #
    environment_response_t_statistic: float | None = Field(
        default=None,
        description="the test statistic the source released for this response, "
        "verbatim. For RB-TnSeq it is the moderated t of Wetmore 2015 (Methods (iv)): "
        "t = f / sqrt(sigma^2 + max(V_e, V_n)) with sigma = 0.1, so it is a function "
        "of the response and its standard error and is stored because the release "
        "states it, not recomputed. The statistic is named in `units` or the "
        "dataset's provenance. None when the source releases no statistic.",
    )
    # ----------------------------------------------------------------------- #
    # end ADDITIVE (Wetmore 2015 own release)
    # ----------------------------------------------------------------------- #
    # ----------------------------------------------------------------------- #
    # ADDITIVE (#879): the released Z score of the response. Like the t
    # statistic above it is stored because the release states it, and it never
    # feeds environment_response_uncertainty or the derived SE. Nothing above
    # this block changes.
    # ----------------------------------------------------------------------- #
    environment_response_z_score: float | None = Field(
        default=None,
        description="the Z score the source released for this response, verbatim. "
        "Its definition is the source's, named in `units` or the dataset's "
        "provenance; for Wang 2018 it is equation (4), the response divided by the "
        "standard deviation of a normal fitted to the non-targeting guides' fitness, "
        "one constant per screen, so it is a released rescaling of the response and "
        "not a dispersion of it. None when the source releases no Z score.",
    )
    # ----------------------------------------------------------------------- #
    # end ADDITIVE (#879)
    # ----------------------------------------------------------------------- #

    @field_validator("environment_response")
    def validate_response(cls, v: float | None) -> float | None:
        """Reject NaN numeric responses (None is allowed for categorical readouts)."""
        if v is not None and math.isnan(v):
            raise ValueError("environment_response cannot be NaN")
        return v

    @field_validator("n_samples")
    def validate_n_samples(cls, v: int | None) -> int | None:
        """n_samples is a positive integer or None."""
        if v is not None and (not isinstance(v, int) or v < 1):
            raise ValueError(f"n_samples must be a positive integer or None, got: {v}")
        return v

    @model_validator(mode="before")
    @classmethod
    def _fill_response_se(cls, data: Any) -> Any:
        """Derive the ML-facing SE from the reported uncertainty (frozen -> fill first)."""
        if not isinstance(data, dict):
            return data
        unc = data.get("environment_response_uncertainty")
        typ = data.get("environment_response_uncertainty_type")
        if (
            unc is None
            or typ is None
            or data.get("environment_response_se") is not None
        ):
            return data
        typ = UncertaintyType(typ)
        n = data.get("n_samples")
        if typ in (UncertaintyType.sample_sd, UncertaintyType.variance) and n is None:
            return data
        data["environment_response_se"] = derive_se(unc, typ, n)
        return data

    @model_validator(mode="after")
    def _check(self) -> "EnvironmentResponsePhenotype":
        """Enforce numeric-vs-categorical coherence + the uncertainty invariant."""
        if self.measurement_type in CATEGORICAL_MEASUREMENT_TYPES:
            if self.category is None:
                raise ValueError(
                    f"{self.measurement_type} measurement_type requires `category`"
                )
        elif (
            self.environment_response is None
            # ADDITIVE (#927): a numeric readout's value may be a typed
            # ProvenanceGap, which is how a reference states that the source
            # releases no reading for it (Baba 2006 Table 3 has no wild-type row).
            and "environment_response" not in self.gapped_fields()
        ):
            raise ValueError(
                f"{self.measurement_type} requires a numeric environment_response "
                "(or a ProvenanceGap on 'environment_response')"
            )
        if self.category_label is not None and self.category is None:
            raise ValueError(
                "category_label requires `category` (a verbatim source label with no "
                "typed call is the free-text state ResponseCategory replaces)"
            )
        unc, typ = (
            self.environment_response_uncertainty,
            self.environment_response_uncertainty_type,
        )
        if (unc is None) != (typ is None):
            raise ValueError(
                "environment_response_uncertainty and its type must both be set or "
                "both be None (no unlabelled uncertainty)"
            )
        if typ in (UncertaintyType.sample_sd, UncertaintyType.variance) and (
            self.n_samples is None or self.sample_unit is None
        ):
            raise ValueError(f"n_samples and sample_unit are required for {typ}")
        # ------------------------------------------------------------------- #
        # ADDITIVE (#776): the interval invariant. Finite limits, and a level
        # whenever either limit is set. The limits are NOT required to bracket
        # the value -- see environment_response_upper's description.
        # ------------------------------------------------------------------- #
        for name in ("environment_response_lower", "environment_response_upper"):
            limit = getattr(self, name)
            if limit is not None and not math.isfinite(limit):
                raise ValueError(f"{name} must be finite, got {limit}")
        has_limit = (
            self.environment_response_lower is not None
            or self.environment_response_upper is not None
        )
        if has_limit and self.confidence_level is None:
            raise ValueError(
                "confidence_level is required when a confidence limit is stored "
                "(an interval with no stated level is unlabelled)"
            )
        if self.confidence_level is not None and not 0.0 < self.confidence_level < 1.0:
            raise ValueError(
                f"confidence_level is a fraction in (0, 1), got {self.confidence_level}"
            )
        # ------------------------------------------------------------------- #
        # end ADDITIVE (#776)
        # ------------------------------------------------------------------- #
        # ------------------------------------------------------------------- #
        # ADDITIVE (#863): p-values are finite probabilities, and an adjusted
        # p-value names its correction (the protein-fold-change invariant).
        # ------------------------------------------------------------------- #
        for name in (
            "environment_response_p_value",
            "environment_response_p_value_adjusted",
        ):
            p_value = getattr(self, name)
            if p_value is not None and (
                not math.isfinite(p_value) or not 0.0 <= p_value <= 1.0
            ):
                raise ValueError(f"{name} is {p_value}, not a probability in [0, 1]")
        adjusted = self.environment_response_p_value_adjusted is not None
        if adjusted and self.p_value_adjustment_method is None:
            raise ValueError(
                "an adjusted p-value names its correction: set "
                "p_value_adjustment_method"
            )
        if not adjusted and self.p_value_adjustment_method is not None:
            raise ValueError(
                "p_value_adjustment_method describes a stored adjusted p-value; set "
                "environment_response_p_value_adjusted or leave the method None"
            )
        # ------------------------------------------------------------------- #
        # end ADDITIVE (#863)
        # ------------------------------------------------------------------- #
        # ------------------------------------------------------------------- #
        # ADDITIVE (Wetmore 2015 own release): a released test statistic is a
        # finite number; a statistic needs the response it tests.
        # ------------------------------------------------------------------- #
        t_statistic = self.environment_response_t_statistic
        if t_statistic is not None:
            if not math.isfinite(t_statistic):
                raise ValueError(
                    f"environment_response_t_statistic must be finite, got {t_statistic}"
                )
            if self.environment_response is None:
                raise ValueError(
                    "environment_response_t_statistic tests a numeric response; set "
                    "environment_response"
                )
        # ------------------------------------------------------------------- #
        # end ADDITIVE (Wetmore 2015 own release)
        # ------------------------------------------------------------------- #
        # ------------------------------------------------------------------- #
        # ADDITIVE (#879): a released Z score is a finite number and scores a
        # numeric response.
        # ------------------------------------------------------------------- #
        z_score = self.environment_response_z_score
        if z_score is not None:
            if not math.isfinite(z_score):
                raise ValueError(
                    f"environment_response_z_score must be finite, got {z_score}"
                )
            if self.environment_response is None:
                raise ValueError(
                    "environment_response_z_score scores a numeric response; set "
                    "environment_response"
                )
        # ------------------------------------------------------------------- #
        # end ADDITIVE (#879)
        # ------------------------------------------------------------------- #
        return self


class EnvironmentResponseExperimentReference(ExperimentReference, ModelStrict):
    """Reference (control) context for an environment-response experiment."""

    experiment_reference_type: str = "environment_response"
    phenotype_reference: EnvironmentResponsePhenotype


class EnvironmentResponseExperiment(Experiment, ModelStrict):
    """Experiment measuring a strain's response to an environmental perturbation."""

    experiment_type: str = "environment_response"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: EnvironmentResponsePhenotype


# --------------------------------------------------------------------------- #
# Strain-resolved environment response (#507): the chemogenomic family whose
# reference states a typed StrainBackground and whose environment states its
# culture protocol. Its own experiment_type, so the reconstruction maps resolve it
# to the classes that declare StrainReferenceGenome / CultureEnvironment
# explicitly (pydantic v2 serializes a field by its DECLARED type, so a subclass
# instance in a base-typed slot would lose its fields). The base family and every
# class it is built from are untouched, so no other served dataset's schema
# closure moves. The phenotype is the same EnvironmentResponsePhenotype.
# --------------------------------------------------------------------------- #
class StrainEnvironmentResponseExperimentReference(
    EnvironmentResponseExperimentReference, ModelStrict
):
    """Reference for a strain-resolved environment response (typed background).

    ``genome_reference`` is a ``StrainReferenceGenome`` (mating type + every background
    allele, sourced or gapped); ``environment_reference`` is a ``CultureEnvironment``.
    """

    experiment_reference_type: str = "strain_environment_response"
    # Narrowed to subclasses: this family states its background and culture protocol.
    genome_reference: StrainReferenceGenome
    environment_reference: CultureEnvironment
    phenotype_reference: EnvironmentResponsePhenotype


class StrainEnvironmentResponseExperiment(EnvironmentResponseExperiment, ModelStrict):
    """A strain's response to an environmental perturbation, with a typed background.

    The chemogenomic loaders (Vanacloig, Wildenhain, Hillenmeyer, Hoepfner) emit this
    family: the screened edit stays in ``genotype`` (a typed deletion leaf, so pooled
    one-perturbation semantics hold), the strain background rides on the reference's
    ``StrainReferenceGenome``, and the culture protocol on a ``CultureEnvironment``.
    """

    experiment_type: str = "strain_environment_response"
    environment: CultureEnvironment  # narrowed: this family states its culture protocol
    # Redeclared (same type): torchcell.data reads ``__annotations__["phenotype"]``,
    # which holds only a class's OWN annotations.
    phenotype: EnvironmentResponsePhenotype


# --------------------------------------------------------------------------- #
# Segregant (meiotic recombinant) genotypes -- a haplotype MOSAIC, not a gene edit.
#
# A segregant of a biparental cross carries no engineered perturbation and is not
# individually sequenced to a verified sequence, so neither ``Genotype`` (a list of
# gene-keyed ``GenePerturbation``s, regex-validated on ``systematic_gene_name``) nor
# ``SequenceVariantPerturbation`` (which promises a dereferenceable sequence) can
# hold it. The honest record is the strain-level mosaic settled in
# ``[[torchcell.datamodels.eqtl-data-model]]``: ``{(chr, start, end, parent, p)}``
# against two sha256-pinned parent assemblies. ``SegregantGenotype`` is therefore a
# SIBLING of ``Genotype`` (never a subclass): a ``Genotype`` subclass with an empty
# ``perturbations`` list would read as wild-type S288C to every gene-keyed consumer,
# encoding an inference as an observation. The sibling makes gene-keyed consumers
# fail loudly instead. ``Genotype`` itself is untouched, and the new names appear
# only in their own bodies and the module-level union assignments below, so no
# served dataset's schema contract moves (``torchcell/provenance/schema_deps.py``).
# --------------------------------------------------------------------------- #
class HaplotypeBlock(ModelStrict):
    """One run of consecutive markers called to the same parent on one chromosome.

    ``start``/``end`` are the reference-coordinate positions of the FIRST and LAST
    marker of the run (as the marker names carry them); the crossover lies somewhere
    in the unassigned gap between two adjacent blocks and is deliberately not
    resolved. ``posterior`` is the assignment probability in [0, 1] (1.0 for a
    released hard call); ``n_markers`` is the number of markers the run spans.
    """

    chromosome: str
    start: int
    end: int
    parent: Literal[1, 2]
    posterior: float = 1.0
    n_markers: int

    @model_validator(mode="after")
    def _check(self) -> "HaplotypeBlock":
        """Positions are ordered, the posterior is a probability, the run is non-empty."""
        if self.start < 1 or self.end < self.start:
            raise ValueError(
                f"HaplotypeBlock needs 1 <= start <= end, got {self.start}..{self.end}"
            )
        if not 0.0 <= self.posterior <= 1.0:
            raise ValueError(f"posterior must be in [0, 1], got {self.posterior}")
        if self.n_markers < 1:
            raise ValueError(f"n_markers must be >= 1, got {self.n_markers}")
        return self


class SegregantParent(ModelStrict):
    """One parent of a biparental cross, pinned to a sha256-anchored assembly.

    ``name`` is the source's label verbatim (e.g. ``BYa``, ``RMx``); ``peter_strain_id``
    is the 1011-collection (Peter 2018) strain id when the parent is one of those
    isolates (None for the S288C-derived BY); ``assembly_ref`` is the sha256-pinned
    ``ArtifactRef`` to the parent's assembly (the 1011 assemblies tarball in the genomes
    tier with the isolate's member path, or the S288C reference sequence file of the SGD
    assembly set for BY); ``engineered_background`` is the parent's marker/deletion
    genotype as the source states it, verbatim.
    """

    name: str
    peter_strain_id: str | None = None
    assembly_ref: ArtifactRef
    engineered_background: str


class SegregantGenotype(ModelStrict):
    """Strain-level haplotype mosaic of one haploid segregant from a two-parent cross.

    ``blocks`` partition the called markers of every chromosome into runs of one
    parent and one posterior (see ``HaplotypeBlock``); the per-marker call matrix is a
    derived view (re-expand each block at the cross's marker positions). A hard-call
    release (posterior 1.0 everywhere) gives one block per parent run; a released
    posterior that changes along a run of one parent splits that run at each change. ``call_method`` records
    how the released calls were produced (quoted from the source's code), and
    ``marker_matrix_sha256`` pins the released matrix the blocks were encoded from.
    """

    cross: str
    segregant_id: str
    parent_1: SegregantParent
    parent_2: SegregantParent
    blocks: list[HaplotypeBlock]
    call_method: str
    marker_matrix_sha256: str
    site_conflict_blocks: list[HaplotypeBlock] = Field(
        default_factory=list,
        description="One-marker blocks for the markers of a coordinate at which the "
        "release lists two or more markers and calls them to DIFFERENT parents in "
        "this strain (a multi-allelic site released as several variant rows; "
        "Jakobson 2025 lists 113 coordinates twice). A coordinate has one position on "
        "the mosaic, so such markers cannot lie in ``blocks`` (two runs would share a "
        "position); they are stated here, each released call kept, in release order, "
        "and are excluded from ``blocks`` and its ``n_markers``. Empty when no "
        "coordinate carries conflicting calls, which is every release whose marker "
        "coordinates are unique.",
    )

    @field_validator("site_conflict_blocks", mode="after")
    @classmethod
    def _check_site_conflicts(
        cls, blocks: list[HaplotypeBlock]
    ) -> list[HaplotypeBlock]:
        """Each is one marker at one position; each coordinate names both parents."""
        parents: dict[tuple[str, int], set[int]] = {}
        for block in blocks:
            if block.n_markers != 1 or block.start != block.end:
                raise ValueError(
                    f"site conflict block {block.chromosome}:{block.start}..{block.end} "
                    "is not one marker at one position"
                )
            parents.setdefault((block.chromosome, block.start), set()).add(block.parent)
        for (chrom, position), seen in parents.items():
            if len(seen) < 2:
                raise ValueError(
                    f"{chrom}:{position}: site conflict blocks name one parent; a "
                    "concordant marker belongs in blocks"
                )
        return blocks

    @field_validator("blocks", mode="after")
    @classmethod
    def _check_blocks(cls, blocks: list[HaplotypeBlock]) -> list[HaplotypeBlock]:
        """Per chromosome: blocks are in ascending order, non-overlapping, and no two
        adjacent blocks share both parent and posterior (they would be one run).
        """
        if not blocks:
            raise ValueError("SegregantGenotype needs at least one HaplotypeBlock")
        by_chrom: dict[str, list[HaplotypeBlock]] = {}
        for block in blocks:
            by_chrom.setdefault(block.chromosome, []).append(block)
        for chrom, runs in by_chrom.items():
            for prev, cur in zip(runs, runs[1:]):
                if cur.start <= prev.end:
                    raise ValueError(
                        f"{chrom}: blocks overlap or are unordered at {prev.end} -> {cur.start}"
                    )
                if cur.parent == prev.parent and cur.posterior == prev.posterior:
                    raise ValueError(
                        f"{chrom}: adjacent blocks share parent {cur.parent} and "
                        f"posterior {cur.posterior}; merge them"
                    )
        return blocks

    @property
    def n_blocks(self) -> int:
        """Number of haplotype blocks across all chromosomes."""
        return len(self.blocks)


class SegregantGrowthExperimentReference(ExperimentReference, ModelStrict):
    """Reference (control) context for a segregant growth experiment."""

    experiment_reference_type: str = "segregant_growth"
    phenotype_reference: EnvironmentResponsePhenotype


class SegregantGrowthExperiment(Experiment, ModelStrict):
    """Growth of a haploid segregant (haplotype-mosaic genotype) in one environment."""

    experiment_type: str = "segregant_growth"
    genotype: SegregantGenotype  # type: ignore[assignment]  # sibling of Genotype, deliberately narrowed
    phenotype: EnvironmentResponsePhenotype


# --------------------------------------------------------------------------- #
# --- begin sadhu2016: diploid mosaic genotypes (loss-of-heterozygosity lines) ---
#
# Sadhu 2016 (Science, doi 10.1126/science.aaf5124) maps traits in DIPLOID lines of a
# BY/RM hybrid in which a Cas9 cut made one chromosome arm homozygous from the cut to
# the telomere. The release calls every marker of every line to one of THREE states
# ("0 = BY/BY 1 = BY/RM 2 = RM/RM"). ``HaplotypeBlock.parent`` is ``Literal[1, 2]``,
# the one parent a HAPLOID segregant carries at a run, so ``SegregantGenotype`` cannot
# state a heterozygous run, and widening that literal would change what a served field
# means. The classes below are the diploid siblings: a block carries the number of
# parent-2 copies, and the experiment pair narrows ``genotype`` to the diploid mosaic
# exactly as ``SegregantGrowthExperiment`` narrows it to the haploid one. The parents
# (``SegregantParent``) and the phenotype (``EnvironmentResponsePhenotype``) are
# reused unchanged.
# --------------------------------------------------------------------------- #
class DiploidMosaicBlock(ModelStrict):
    """One run of consecutive markers of a diploid line called to the same state.

    The diploid counterpart of ``HaplotypeBlock``: ``start``/``end`` are the
    reference-coordinate positions of the FIRST and LAST marker of the run, the
    transition lies in the unassigned gap between two adjacent blocks, ``posterior`` is
    the assignment probability (1.0 for a released hard call) and ``n_markers`` the
    number of markers the run spans. ``parent_2_copies`` is the diploid state: 0 =
    homozygous parent 1, 1 = heterozygous (one copy of each parent), 2 = homozygous
    parent 2. Which homolog carries which parent in a heterozygous run is not stated.
    """

    chromosome: str
    start: int
    end: int
    parent_2_copies: Literal[0, 1, 2]
    posterior: float = 1.0
    n_markers: int

    @model_validator(mode="after")
    def _check(self) -> "DiploidMosaicBlock":
        """Positions are ordered, the posterior is a probability, the run is non-empty."""
        if self.start < 1 or self.end < self.start:
            raise ValueError(
                f"DiploidMosaicBlock needs 1 <= start <= end, got "
                f"{self.start}..{self.end}"
            )
        if not 0.0 <= self.posterior <= 1.0:
            raise ValueError(f"posterior must be in [0, 1], got {self.posterior}")
        if self.n_markers < 1:
            raise ValueError(f"n_markers must be >= 1, got {self.n_markers}")
        return self


class DirectedBreak(ModelStrict):
    """The designed double-strand break a diploid mosaic line was derived with.

    The DESIGN, not the realized genotype (that is the mosaic's ``blocks``):
    ``chromosome`` and ``position`` locate the targeted site in the release's
    coordinates as the source writes them, and ``cut_parent`` is the parent whose
    allele the nuclease cuts (1 or 2); the other homolog is the repair template.
    """

    chromosome: str
    position: int
    cut_parent: Literal[1, 2]

    @field_validator("position", mode="after")
    @classmethod
    def _positive(cls, position: int) -> int:
        """A reference coordinate is 1-based."""
        if position < 1:
            raise ValueError(f"position must be >= 1, got {position}")
        return position


class DiploidMosaicGenotype(ModelStrict):
    """Strain-level mosaic of one DIPLOID line derived from a two-parent hybrid.

    ``blocks`` partition the called markers of every chromosome into runs of one
    diploid state (see ``DiploidMosaicBlock``); the per-marker call matrix is a derived
    view. ``parent_1`` and ``parent_2`` are the hybrid's two haploid parents, each
    pinned to its assembly; ``hybrid_background`` is the engineered genotype of the
    hybrid the line was derived from, as the source states it, verbatim.
    ``call_method`` records how the released calls were produced and
    ``marker_matrix_sha256`` pins the released matrix the blocks were encoded from.
    ``directed_break`` is the designed cut the line was derived with; ``None`` for a
    line derived with no cut (an unrecombined control) and for a release that does not
    state the cut site of its lines.
    """

    cross: str
    line_id: str
    parent_1: SegregantParent
    parent_2: SegregantParent
    hybrid_background: str
    blocks: list[DiploidMosaicBlock]
    call_method: str
    marker_matrix_sha256: str
    directed_break: DirectedBreak | None = None

    @field_validator("blocks", mode="after")
    @classmethod
    def _check_blocks(
        cls, blocks: list[DiploidMosaicBlock]
    ) -> list[DiploidMosaicBlock]:
        """Per chromosome: blocks are in ascending order, non-overlapping, and no two
        adjacent blocks share both state and posterior (they would be one run).
        """
        if not blocks:
            raise ValueError("DiploidMosaicGenotype needs at least one block")
        by_chrom: dict[str, list[DiploidMosaicBlock]] = {}
        for block in blocks:
            by_chrom.setdefault(block.chromosome, []).append(block)
        for chrom, runs in by_chrom.items():
            for prev, cur in zip(runs, runs[1:]):
                if cur.start <= prev.end:
                    raise ValueError(
                        f"{chrom}: blocks overlap or are unordered at "
                        f"{prev.end} -> {cur.start}"
                    )
                if (
                    cur.parent_2_copies == prev.parent_2_copies
                    and cur.posterior == prev.posterior
                ):
                    raise ValueError(
                        f"{chrom}: adjacent blocks share state "
                        f"{cur.parent_2_copies} and posterior {cur.posterior}; "
                        "merge them"
                    )
        return blocks

    @property
    def n_blocks(self) -> int:
        """Number of blocks across all chromosomes."""
        return len(self.blocks)


class DiploidMosaicGrowthExperimentReference(ExperimentReference, ModelStrict):
    """Reference (control) context for a diploid mosaic growth experiment."""

    experiment_reference_type: str = "diploid_mosaic_growth"
    phenotype_reference: EnvironmentResponsePhenotype


class DiploidMosaicGrowthExperiment(Experiment, ModelStrict):
    """Growth of a diploid mosaic line (three-state genotype) in one environment."""

    experiment_type: str = "diploid_mosaic_growth"
    genotype: DiploidMosaicGenotype  # type: ignore[assignment]  # sibling of Genotype, deliberately narrowed
    phenotype: EnvironmentResponsePhenotype


# --------------------------------------------------------------------------- #
# --- end sadhu2016 ---
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# --- begin boocock2025: single-cell expression of haplotype-mosaic segregants ---
#
# Boocock 2025 (eLife, doi 10.7554/eLife.95566) measures one-pot single-cell RNA-seq of
# meiotic segregants: each cell is genotyped from its own transcribed SNPs and its
# transcriptome is a vector of UMI counts. No existing expression leaf holds that.
# ``PseudobulkExpressionPhenotype`` is a log2 fold change against a same-condition wild
# type, and a segregant panel has no wild type; ``RNASeqExpressionPhenotype`` requires
# TPM, which a 3' UMI assay does not produce. The leaf below stores what the release
# holds, absolute UMI counts, and the pair below is the expression sibling of
# ``SegregantGrowthExperiment``. Since #1016 the leaf is also Jackson 2020's and N'Guessan
# 2025's: one class for single-cell UMI counts, its source-specific parts (cell-cycle
# stages, cassette markers) required as a value or a typed gap.
# --------------------------------------------------------------------------- #
class SingleCellExpressionPhenotype(Phenotype, ModelStrict):
    """Single-cell RNA-seq UMI counts per gene, summed over the cells of one genotype.

    One leaf for every source that releases 10x UMI counts per cell (#1016): Boocock
    2025 (segregant cells, alone or pooled per segregant), Jackson 2020 (barcoded
    deletion strains pooled per strain and condition) and N'Guessan 2025 (segregant
    strains). ``n_cells`` is how many cells the counts are summed over: 1 for a single
    cell, more for a genotype observed in several cells (pseudobulk).

    ``umi_count`` holds every gene feature with a NONZERO count. The quantified feature
    universe is pinned by ``n_features`` and ``feature_universe_sha256`` (sha256 of the
    sorted feature ids joined by newlines), so a feature of that universe that is not a
    key had zero UMIs in these cells; a gene outside the universe is not stored (not
    quantified, or outside the source's analysis set). Storing only the nonzero counts
    keeps a single cell to its ~10^3 detected genes, and the pin keeps a zero
    distinguishable from "not measured".

    ``marker_umi_count`` holds the drug-resistance cassette transcripts a release counts
    beside the genes (Jackson 2020: ``KANMX`` and ``NATMX``), every marker keyed, zeros
    included; they are not R64 features, so they never enter ``umi_count``. A release
    that counts no cassette feature apart from the genes stores ``None`` with a
    ``ProvenanceGap``.

    ``total_umis`` is the UMI total over EVERY feature the source counted in these cells:
    genes inside and outside the stored universe and cassette markers alike. It is the
    size factor the source normalizes by, never smaller than the stored counts, and
    equal to them exactly when the release's every feature is stored (Jackson 2020).
    ``cell_barcodes``, ``cell_libraries`` and ``cell_total_umis`` say which cells were
    summed: each cell's droplet barcode as released, the sequencing library (the
    source's batch) it was captured in, and its own UMI total, aligned and in release
    row order. A barcode is unique only within its library, so the (library, barcode)
    pair identifies a cell; the per-cell totals sum to ``total_umis``.

    ``cell_cycle_stage_counts`` and ``library_cell_counts`` partition the ``n_cells``
    cells by the source's cell-cycle stage label and by library, verbatim labels; the
    library partition is the count of ``cell_libraries``. A source that assigns no stage
    (Jackson 2020, N'Guessan 2025) stores ``cell_cycle_stage_counts=None`` with a
    ``ProvenanceGap``; a missing partition without the gap is refused, so a None is
    never a silent absence.

    ``measurement_type`` is the leaf's one assay tag, ``scrnaseq_umi_count``, and no
    other value validates. The leaf is the physical measurement, 10x Chromium 3' UMI
    counts, and every release it holds stores the same tag whatever its design: summing
    a strain's cells (Jackson 2020) is analysis that ``n_cells`` already records, and the
    designs diverge in the experiment classes above the leaf (``SegregantExpression*``,
    ``PseudobulkUmiCount*``), not in the tag. A single-cell UMI platform other than 10x
    Chromium 3' gets a sibling leaf under the same parent (``Phenotype``), with its own
    tag, never a second tag on this leaf.

    Provenance: Boocock et al. 2025, eLife; Jackson et al. 2020, eLife. See
    ``[[torchcell.datasets.scerevisiae.boocock2025]]`` and
    ``[[torchcell.datasets.scerevisiae.jackson2020]]``.
    """

    graph_level: str = "node"
    label_name: str = "umi_count"
    label_statistic_name: str | None = None

    umi_count: dict[str, int] = Field(
        description=(
            "SortedDict of per-gene UMI counts summed over the n_cells cells; only "
            "nonzero counts are keys, a pinned-universe feature that is not a key had 0"
        ),
        repr=False,
    )
    marker_umi_count: dict[str, int] | None = Field(
        description=(
            "SortedDict of summed UMI counts of the cassette marker transcripts the "
            "release counts beside the genes (e.g. KANMX, NATMX); every marker keyed, "
            "zeros included. None only with a ProvenanceGap"
        ),
        repr=False,
    )
    total_umis: int = Field(
        description=(
            "UMI total over every feature the source counted in the cells (genes "
            "inside and outside the stored universe, and markers); the size factor, "
            "never smaller than umi_count plus marker_umi_count"
        )
    )
    n_features: int = Field(
        description="size of the quantified feature universe the counts are taken over"
    )
    feature_universe_sha256: str = Field(
        description="sha256 of the sorted feature ids of that universe, newline-joined"
    )
    n_cells: int = Field(description="number of cells the counts are summed over")
    cell_cycle_stage_counts: dict[str, int] | None = Field(
        description="cells per source cell-cycle stage label; sums to n_cells. None "
        "only with a ProvenanceGap, for a source that labels no stage (required, so a "
        "loader states the partition or its absence, never inherits a default)"
    )
    library_cell_counts: dict[str, int] = Field(
        description="cells per sequencing library (the source's batch); sums to "
        "n_cells and equals the count of cell_libraries"
    )
    cell_barcodes: list[str] = Field(
        description="the summed cells' droplet barcodes as released, in release row "
        "order; unique within a library",
        repr=False,
    )
    cell_libraries: list[str] = Field(
        description="each summed cell's sequencing library, aligned with "
        "cell_barcodes; the (library, barcode) pair identifies the cell",
        repr=False,
    )
    cell_total_umis: list[int] = Field(
        description="per-cell UMI totals over every feature the source counted, "
        "aligned with cell_barcodes; sums to total_umis",
        repr=False,
    )
    measurement_type: Literal["scrnaseq_umi_count"] = Field(
        default="scrnaseq_umi_count",
        description="the leaf's one assay tag: 10x Chromium 3' single-cell RNA-seq UMI "
        "counts per feature; a non-10x platform is a sibling leaf, not another tag",
    )

    def __repr__(self) -> str:
        """Summary repr instead of dumping the per-gene dict."""
        return (
            f"SingleCellExpressionPhenotype(genes={len(self.umi_count)}, "
            f"total_umis={self.total_umis}, n_cells={self.n_cells})"
        )

    @field_validator("umi_count", mode="before")
    @classmethod
    def convert_and_validate_umi_count(cls, v: Any) -> Any:  # raw pre-validation input
        """Coerce to a SortedDict; refuse empty input and any count that is not >= 1."""
        if not isinstance(v, dict):
            raise ValueError(
                f"umi_count must be a per-gene dict, got {type(v).__name__}"
            )
        if not v:
            raise ValueError("umi_count cannot be empty")
        if not isinstance(v, SortedDict):
            v = SortedDict(v)
        for key, value in v.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(
                    f"umi_count for {key} must be a positive integer (zeros are "
                    f"omitted, not stored), got {value!r}"
                )
        return v

    @field_validator("marker_umi_count", mode="before")
    @classmethod
    def convert_marker_count(cls, v: Any) -> Any:  # raw pre-validation input
        """Coerce to a SortedDict of non-negative integer counts; None passes through."""
        if v is None:
            return v
        if not isinstance(v, dict):
            raise ValueError(
                f"marker_umi_count must be a per-marker dict, got {type(v).__name__}"
            )
        if not isinstance(v, SortedDict):
            v = SortedDict(v)
        for key, value in v.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"marker_umi_count for {key} must be a non-negative integer, "
                    f"got {value!r}"
                )
        return v

    @model_validator(mode="after")
    def _check_totals(self) -> "SingleCellExpressionPhenotype":
        """Totals, partitions, per-cell lists and the universe pin agree."""
        if self.n_cells < 1:
            raise ValueError(f"n_cells must be a positive integer, got {self.n_cells}")
        _require_value_or_gap(self, ("cell_cycle_stage_counts", "marker_umi_count"))
        markers = self.marker_umi_count or {}
        if set(self.umi_count) & set(markers):
            raise ValueError("a feature is keyed as both a gene and a marker")
        stored = sum(self.umi_count.values()) + sum(markers.values())
        if self.total_umis < stored:
            raise ValueError(
                f"total_umis {self.total_umis} is smaller than the stored counts "
                f"{stored} (umi_count plus marker_umi_count)"
            )
        if self.n_features < len(self.umi_count):
            raise ValueError(
                f"n_features {self.n_features} is smaller than the {len(self.umi_count)} "
                "keyed features"
            )
        if not re.fullmatch(r"[0-9a-f]{64}", self.feature_universe_sha256):
            raise ValueError("feature_universe_sha256 must be 64 lowercase hex digits")
        for field_name in ("cell_cycle_stage_counts", "library_cell_counts"):
            counts: dict[str, int] | None = getattr(self, field_name)
            if counts is None:
                continue
            if any(n < 1 for n in counts.values()):
                raise ValueError(f"{field_name} holds a non-positive count")
            if sum(counts.values()) != self.n_cells:
                raise ValueError(
                    f"{field_name} sums to {sum(counts.values())}, not n_cells "
                    f"{self.n_cells}"
                )
        for list_name in ("cell_barcodes", "cell_libraries", "cell_total_umis"):
            n_listed = len(getattr(self, list_name))
            if n_listed != self.n_cells:
                raise ValueError(
                    f"{list_name} lists {n_listed} cells for n_cells {self.n_cells}"
                )
        cells = set(zip(self.cell_libraries, self.cell_barcodes, strict=True))
        if len(cells) != self.n_cells:
            raise ValueError("a (library, barcode) cell repeats")
        if dict(Counter(self.cell_libraries)) != dict(self.library_cell_counts):
            raise ValueError("library_cell_counts is not the count of cell_libraries")
        if any(isinstance(n, bool) or n < 0 for n in self.cell_total_umis):
            raise ValueError("cell_total_umis holds a negative or boolean count")
        if sum(self.cell_total_umis) != self.total_umis:
            raise ValueError(
                f"cell_total_umis sums to {sum(self.cell_total_umis)}, not total_umis "
                f"{self.total_umis}"
            )
        return self


class SegregantExpressionExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for a segregant single-cell expression experiment."""

    experiment_reference_type: str = "segregant_expression"
    phenotype_reference: SingleCellExpressionPhenotype


class SegregantExpressionExperiment(Experiment, ModelStrict):
    """Single-cell expression of a haploid segregant (haplotype-mosaic genotype)."""

    experiment_type: str = "segregant_expression"
    genotype: SegregantGenotype  # type: ignore[assignment]  # sibling of Genotype, deliberately narrowed
    phenotype: SingleCellExpressionPhenotype


# --- end boocock2025 ---


# --------------------------------------------------------------------------- #
# --- begin albert2018: bulk RNA-seq expression of haplotype-mosaic segregants ---
#
# Albert 2018 (eLife 7:e35471, doi 10.7554/eLife.35471) measures one bulk RNA-seq
# transcriptome per haploid BYxRM segregant and releases it in TPM (as log2(TPM + 0.5)).
# The measurement is the one ``RNASeqExpressionPhenotype`` already holds, so the leaf is
# shared; what differs is the genotype, a ``SegregantGenotype`` (a haplotype mosaic),
# which ``RNASeqExpressionExperiment`` (a gene-keyed ``Genotype``) cannot carry and
# ``SegregantExpressionExperiment`` (single-cell UMI counts) pairs with another
# technology's leaf. Same technology, same leaf, divergence in the experiment class
# above it: the pair below is the bulk sibling of ``SegregantExpressionExperiment``.
class SegregantRNASeqExpressionExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for a segregant bulk RNA-seq expression experiment."""

    experiment_reference_type: str = "segregant_rnaseq_expression"
    phenotype_reference: RNASeqExpressionPhenotype


class SegregantRNASeqExpressionExperiment(Experiment, ModelStrict):
    """Bulk RNA-seq (absolute TPM) expression of a haploid segregant (haplotype mosaic)."""

    experiment_type: str = "segregant_rnaseq_expression"
    genotype: SegregantGenotype  # type: ignore[assignment]  # sibling of Genotype, deliberately narrowed
    phenotype: RNASeqExpressionPhenotype


# --- end albert2018 ---


# --------------------------------------------------------------------------- #
# --- begin jackson2020: pseudobulk UMI counts of barcoded deletion strains ---
#
# Jackson 2020 (eLife 9:e51254) releases a raw single-cell UMI count matrix of 72
# transcriptionally barcoded diploid deletion strains pooled in 11 growth conditions
# (Source code 2: "gene expression values are unmodified transcript counts after
# deartifacting using UMIs"), and its own pseudobulk sums those raw counts per strain and
# condition. The phenotype is ``SingleCellExpressionPhenotype``, the one single-cell
# UMI-count leaf (#1016): Jackson's own leaf (``PseudobulkUmiCountPhenotype``) was merged
# into it after every stored value of both dev stores was measured to round-trip, with
# the cassette markers, the per-cell barcodes and totals kept. The experiment pair below
# is Jackson's own because its genotype is gene-keyed: it states the strain background on
# a ``StrainReferenceGenome`` and the culture protocol on a ``CultureEnvironment``.
# --------------------------------------------------------------------------- #
class PseudobulkUmiCountExperimentReference(ExperimentReference, ModelStrict):
    """Reference for a pseudobulk UMI-count experiment (typed strain background).

    ``genome_reference`` is a ``StrainReferenceGenome`` (the background the deletion
    strains were built in, mating type and alleles sourced or gapped);
    ``environment_reference`` is a ``CultureEnvironment``.
    """

    experiment_reference_type: str = "pseudobulk_umi_count"
    # Narrowed to subclasses: this family states its background and culture protocol.
    genome_reference: StrainReferenceGenome
    environment_reference: CultureEnvironment
    phenotype_reference: SingleCellExpressionPhenotype


class PseudobulkUmiCountExperiment(Experiment, ModelStrict):
    """Pseudobulk single-cell UMI counts of one deletion strain in one culture."""

    experiment_type: str = "pseudobulk_umi_count"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    environment: CultureEnvironment  # narrowed: this family states its culture protocol
    phenotype: SingleCellExpressionPhenotype


# --- end jackson2020 ---


# --------------------------------------------------------------------------- #
# --- begin gasch2017 (#1294): full-length single-cell RNA-seq read counts ---
#
# Gasch 2017 (PLoS Biol 15:e2004050) profiles single BY4741 cells on the Fluidigm C1:
# full-length cDNA per captured cell (Clontech reagents for the C1), a Nextera XT
# library per cell, paired-end reads, identical fragments collapsed with Picard,
# reads counted per gene with featureCounts, and the counts normalized across cells
# with SCnorm. No served leaf holds that. ``SingleCellExpressionPhenotype`` is the 10x
# Chromium 3' UMI leaf: its values are integer molecule counts and its docstring
# sends every other platform to a sibling. A C1 library has no UMI, so its
# de-duplicated fragment count is a different physical quantity from a UMI count
# (coverage runs along the whole transcript and scales with its length). A single
# cell is also a different measurement from a bulk library, so it never sits in
# ``RNASeqExpressionPhenotype``.
#
# Owner ruling of 2026-12-07 (schema audit P4, P5, P9): full-length, plate-based
# single-cell RNA-seq has ONE leaf, the one below. It holds the raw integer read
# counts and the release's normalized values BOTH as a value or a typed gap (at least
# one is a value), states the normalization with ONE enum, and names its cells ONE
# way. Gasch 2017 (Fluidigm C1, normalized values only) is its first release; the
# Smart-seq2 release of Wang 2022 (#1344), Su 2023 (#1343) and Nadal-Ribelles 2019
# (#1293) build on it. The experiment pair above it states the strain background and
# the culture protocol as Jackson 2020's does.
# --------------------------------------------------------------------------- #
class ReadCountNormalization(StrEnum):
    """How a release normalized its single-cell read counts across cells.

    The one normalization vocabulary of the single-cell expression leaves. It states
    the scale of ``normalized_read_count``, so a consumer never reads it off a field
    name; a member is added with the first release that uses it.

    - ``none``: the release carries raw integer counts and no normalized value
      (``normalized_read_count`` is then a typed gap).
    - ``scnorm``: the SCnorm R package, linear scale (Gasch 2017: "Data were
      normalized by SCNorm").
    - ``deseq2_median_ratio_size_factor``: the count divided by the cell's DESeq2
      median-ratio size factor, linear scale (Nadal-Ribelles 2019).
    - ``deseq2_median_ratio_size_factor_log2p1``: log2 of that size-factor
      normalized count plus one (Wang 2022).
    """

    none = "none"
    scnorm = "scnorm"
    deseq2_median_ratio_size_factor = "deseq2_median_ratio_size_factor"
    deseq2_median_ratio_size_factor_log2p1 = "deseq2_median_ratio_size_factor_log2p1"


class FullLengthSingleCellExpressionPhenotype(Phenotype, ModelStrict):
    """Read counts per gene from full-length, plate-based single-cell RNA-seq.

    The one leaf for a single-cell platform that sequences the full-length cDNA of
    one isolated cell with no droplet barcode (the Fluidigm C1 in Gasch 2017,
    Smart-seq2 in Wang 2022). ``n_cells`` is how many cells the values are taken
    over: 1 for a single cell, more for a pool of cells (the reference of a culture
    is the sum over its cells).

    The leaf holds the two numbers such a release can carry, each a value or a typed
    ``ProvenanceGap``, and at least one of them is a value:

    - ``read_count``: the raw integer reads assigned to each feature, zeros included.
    - ``normalized_read_count``: the release's own normalized value of those counts,
      on the scale ``normalization`` names. ``normalization`` is ``none`` exactly
      when this field is a gap.

    Each dict keys EVERY feature the release quantifies in that file, zeros included,
    under the released feature id. A zero is a released value, and a source may
    treat a zero differently in different analyses (missing in one, a zero in
    another), so the record keeps it as released and leaves that choice to the model.
    ``label_name`` names which of the two is the record's label, and that one is a
    value.

    ``spike_in_normalized_read_count`` holds the synthetic spike-in features a
    release carries beside the genes (the ERCC controls) on the normalized scale,
    every one keyed, zeros included; they are not features of the organism, so they
    never enter the gene dicts. ``total_reads``, ``spike_in_reads`` and
    ``n_genes_detected`` are the source's own per-cell statistics (mapped reads over
    every feature it counted, reads on the spike-in features, genes it calls
    detected), stored as released and never recomputed from the dicts. These four
    are optional: ``None`` where the release carries none.

    ``cell_ids`` are the cells' names exactly as the release labels them, in release
    order, unique. The served 10x leaf names a cell by a (library, droplet barcode)
    pair; a plate platform has no droplet barcode and makes one library per cell, and
    its releases print one label per cell (Gasch 2017's column names, whose inner
    tokens neither the paper nor the GEO file defines), so the pair cannot be stated
    and the released label is the cell's identity.

    ``measurement_type`` is the leaf's one assay tag,
    ``full_length_scrnaseq_read_count``. A droplet UMI platform is
    ``SingleCellExpressionPhenotype``; converting between the two needs transcript
    lengths and a capture model, and is done at modeling time, never in a loader.

    Provenance: Gasch et al. 2017, PLoS Biol. See
    ``[[torchcell.datasets.scerevisiae.gasch2017]]``.
    """

    graph_level: str = "node"
    label_name: str = "normalized_read_count"
    label_statistic_name: str | None = None

    read_count: dict[str, int] | None = Field(
        description=(
            "SortedDict of per-feature raw read counts summed over the n_cells "
            "cells; every feature of the released count matrix is a key, zeros "
            "included. None only with a ProvenanceGap"
        ),
        repr=False,
    )
    normalized_read_count: dict[str, float] | None = Field(
        description=(
            "SortedDict of the release's normalized value per feature, on the scale "
            "`normalization` names; every feature of the released file is a key, "
            "zeros included. None only with a ProvenanceGap"
        ),
        repr=False,
    )
    normalization: ReadCountNormalization = Field(
        description="the normalization (and scale) normalized_read_count carries; "
        "`none` exactly when normalized_read_count is a gap"
    )
    spike_in_normalized_read_count: dict[str, float] | None = Field(
        default=None,
        description=(
            "SortedDict of the normalized values of the synthetic spike-in features "
            "the release carries beside the genes (e.g. ERCC-00002), over the "
            "n_cells cells; every spike-in keyed, zeros included. None where the "
            "release has no spike-in rows"
        ),
        repr=False,
    )
    n_cells: int = Field(description="number of cells the values are taken over")
    cell_ids: list[str] = Field(
        description="the cells' names as the release labels them, in release order; "
        "unique",
        repr=False,
    )
    total_reads: int | None = Field(
        default=None,
        description="the source's total of mapped reads over every feature it "
        "counted in the cells, spike-ins included; None where not released",
    )
    spike_in_reads: int | None = Field(
        default=None,
        description="the source's total of reads mapped to the spike-in features in "
        "the cells; None where not released",
    )
    n_genes_detected: int | None = Field(
        default=None,
        description="the source's own count of genes detected in the cells; None "
        "where not released",
    )
    measurement_type: Literal["full_length_scrnaseq_read_count"] = Field(
        default="full_length_scrnaseq_read_count",
        description="the leaf's one assay tag: read counts per feature (raw, "
        "normalized or both) from full-length, plate-based single-cell RNA-seq; a "
        "droplet UMI platform is SingleCellExpressionPhenotype, not another tag",
    )

    def __repr__(self) -> str:
        """Summary repr instead of dumping the per-gene dicts."""
        features = self.normalized_read_count or self.read_count or {}
        return (
            "FullLengthSingleCellExpressionPhenotype("
            f"genes={len(features)}, n_cells={self.n_cells}, "
            f"normalization={self.normalization.value})"
        )

    @field_validator("read_count", mode="before")
    @classmethod
    def convert_and_validate_read_count(cls, v: Any) -> Any:  # raw pre-validation input
        """Coerce to a SortedDict of non-negative integers; None passes through."""
        if v is None:
            return v
        if not isinstance(v, dict):
            raise ValueError(
                f"read_count must be a per-feature dict, got {type(v).__name__}"
            )
        if not isinstance(v, SortedDict):
            v = SortedDict(v)
        for key, value in v.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"read_count for {key} must be a non-negative integer, got "
                    f"{value!r}"
                )
        return v

    @field_validator(
        "normalized_read_count", "spike_in_normalized_read_count", mode="before"
    )
    @classmethod
    def convert_and_validate_counts(cls, v: Any) -> Any:  # raw pre-validation input
        """Coerce to a SortedDict of finite, non-negative numbers; None passes through."""
        if v is None:
            return v
        if not isinstance(v, dict):
            raise ValueError(
                f"normalized read counts must be a per-feature dict, got "
                f"{type(v).__name__}"
            )
        if not isinstance(v, SortedDict):
            v = SortedDict(v)
        for key, value in v.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    f"normalized read count for {key} must be a finite non-negative "
                    f"number, got {value!r}"
                )
        return v

    @model_validator(mode="after")
    def _check_cells(self) -> "FullLengthSingleCellExpressionPhenotype":
        """One value at least, the label is a value, the cells are listed once each."""
        _require_value_or_gap(self, ("read_count", "normalized_read_count"))
        if self.read_count is None and self.normalized_read_count is None:
            raise ValueError(
                "read_count and normalized_read_count are both gaps; a record "
                "stores at least one of them"
            )
        for name in ("read_count", "normalized_read_count"):
            if getattr(self, name) == {}:
                raise ValueError(f"{name} cannot be empty")
        unnormalized = self.normalization is ReadCountNormalization.none
        if unnormalized != (self.normalized_read_count is None):
            raise ValueError(
                f"normalization is {self.normalization.value!r} but "
                "normalized_read_count is "
                f"{'absent' if self.normalized_read_count is None else 'stored'}; "
                "`none` goes with a gapped normalized_read_count and only with it"
            )
        if self.label_name not in ("read_count", "normalized_read_count"):
            raise ValueError(
                f"label_name {self.label_name!r} is neither read_count nor "
                "normalized_read_count"
            )
        if getattr(self, self.label_name) is None:
            raise ValueError(f"label_name names {self.label_name}, which is a gap")
        if self.n_cells < 1:
            raise ValueError(f"n_cells must be a positive integer, got {self.n_cells}")
        spike_ins = self.spike_in_normalized_read_count or {}
        for name in ("read_count", "normalized_read_count"):
            if set(getattr(self, name) or {}) & set(spike_ins):
                raise ValueError("a feature is keyed as both a gene and a spike-in")
        for name in ("total_reads", "spike_in_reads", "n_genes_detected"):
            statistic: int | None = getattr(self, name)
            if statistic is not None and statistic < 0:
                raise ValueError(f"{name} must be non-negative, got {statistic}")
        if len(self.cell_ids) != self.n_cells:
            raise ValueError(
                f"cell_ids lists {len(self.cell_ids)} cells for n_cells {self.n_cells}"
            )
        if len(set(self.cell_ids)) != self.n_cells:
            raise ValueError("a cell id repeats")
        if any(not cell.strip() for cell in self.cell_ids):
            raise ValueError("a cell id is empty")
        return self


class FullLengthSingleCellExpressionExperimentReference(
    ExperimentReference, ModelStrict
):
    """Reference for a full-length single-cell expression experiment.

    ``genome_reference`` is a ``StrainReferenceGenome`` (the strain the cells are,
    mating type and alleles sourced or gapped); ``environment_reference`` is a
    ``CultureEnvironment``.
    """

    experiment_reference_type: str = "full_length_single_cell_expression"
    # Narrowed to subclasses: this family states its background and culture protocol.
    genome_reference: StrainReferenceGenome
    environment_reference: CultureEnvironment
    phenotype_reference: FullLengthSingleCellExpressionPhenotype


class FullLengthSingleCellExpressionExperiment(Experiment, ModelStrict):
    """Full-length single-cell RNA-seq read counts of one cell in one culture."""

    experiment_type: str = "full_length_single_cell_expression"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    environment: CultureEnvironment  # narrowed: this family states its culture protocol
    phenotype: FullLengthSingleCellExpressionPhenotype


# --- end gasch2017 ---


# --------------------------------------------------------------------------- #
# --- begin urbonaite2021: Drop-seq single-cell UMI counts ---
#
# Urbonaite 2021 (Commun Biol 4:822, doi 10.1038/s42003-021-02320-w) profiles BY4741
# cells grown with DMSO, mycophenolic acid, guanine, or both, by yeastDrop-Seq: "a
# yeast-optimized table-top scRNA-seq technology based on the original Drop-Seq
# platform". ``SingleCellExpressionPhenotype`` is the 10x Chromium 3' leaf and holds one
# tag; its docstring and the schema-change policy (Rule 6, case 2) place a non-10x
# single-cell UMI platform in a sibling leaf under the same parent. The leaf below is
# that sibling: UMI counts per feature against a pinned feature universe, the cells'
# bead barcodes, libraries and totals. Its label field is ``dropseq_umi_count``, its own
# name, so the graph node class maps to this leaf alone (the phenotype <-> node class
# bijection is read off the property names) and a label vocabulary never mixes the two
# platforms' counts; the other fields keep the 10x leaf's names. It does not carry the
# 10x leaf's two
# source-specific value-or-gap fields (``marker_umi_count``,
# ``cell_cycle_stage_counts``): no Drop-seq release held here counts a cassette
# transcript or labels a stage, and a field that could only ever be a gap states
# nothing. The experiment pair is the wild-type-under-treatment design: a gene-keyed
# ``Genotype`` (empty for the unperturbed background), the background on a
# ``StrainReferenceGenome`` and the culture on a ``CultureEnvironment``.
# --------------------------------------------------------------------------- #
class DropSeqExpressionPhenotype(Phenotype, ModelStrict):
    """Drop-seq single-cell RNA-seq UMI counts per feature, over one or more cells.

    The sibling of ``SingleCellExpressionPhenotype`` for the Drop-seq platform (Macosko
    2015: a cell and a barcoded bead co-encapsulated in a nanoliter droplet, the bead's
    primers carrying a cell barcode and a UMI). ``n_cells`` is how many cells the counts
    are summed over: 1 for a single cell, more for a pooled reference.

    ``dropseq_umi_count`` holds every feature with a NONZERO count, keyed by the feature name
    the release gives. The quantified feature universe is pinned by ``n_features`` and
    ``feature_universe_sha256`` (sha256 of the sorted feature names joined by
    newlines), so a feature of that universe that is not a key had zero UMIs in these
    cells.

    ``total_umis`` is the UMI total over every feature of the release's count matrix
    in these cells, never smaller than the stored counts and equal to them when the
    universe is the release's every feature. ``cell_barcodes``, ``cell_libraries`` and
    ``cell_total_umis`` say which cells were summed: each cell's bead barcode as
    released, the library (the source's sample) it was captured in, and its own UMI
    total, aligned and in release order. The (library, barcode) pair identifies a
    cell; the per-cell totals sum to ``total_umis``. ``library_cell_counts`` is the
    count of ``cell_libraries``.

    ``measurement_type`` is the leaf's one assay tag, ``dropseq_umi_count``, the same
    word as the label field. A comparison with the 10x leaf's ``umi_count`` is an
    explicit conversion between two platforms, never a second tag on either leaf.

    Provenance: Urbonaite et al. 2021, Commun Biol. See
    ``[[torchcell.datasets.scerevisiae.urbonaite2021]]``.
    """

    graph_level: str = "node"
    label_name: str = "dropseq_umi_count"
    label_statistic_name: str | None = None

    dropseq_umi_count: dict[str, int] = Field(
        description=(
            "SortedDict of per-feature UMI counts summed over the n_cells cells; only "
            "nonzero counts are keys, a pinned-universe feature that is not a key had 0"
        ),
        repr=False,
    )
    total_umis: int = Field(
        description=(
            "UMI total over every feature of the release's count matrix in the "
            "cells; never smaller than the stored dropseq_umi_count"
        )
    )
    n_features: int = Field(
        description="size of the quantified feature universe the counts are taken over"
    )
    feature_universe_sha256: str = Field(
        description="sha256 of the sorted feature names of that universe, newline-joined"
    )
    n_cells: int = Field(description="number of cells the counts are summed over")
    library_cell_counts: dict[str, int] = Field(
        description="cells per library (the source's sample); sums to n_cells and "
        "equals the count of cell_libraries"
    )
    cell_barcodes: list[str] = Field(
        description="the summed cells' bead barcodes as released, in release order; "
        "unique within a library",
        repr=False,
    )
    cell_libraries: list[str] = Field(
        description="each summed cell's library, aligned with cell_barcodes; the "
        "(library, barcode) pair identifies the cell",
        repr=False,
    )
    cell_total_umis: list[int] = Field(
        description="per-cell UMI totals over every feature of the release's count "
        "matrix, aligned with cell_barcodes; sums to total_umis",
        repr=False,
    )
    measurement_type: Literal["dropseq_umi_count"] = Field(
        default="dropseq_umi_count",
        description="the leaf's one assay tag: Drop-seq single-cell RNA-seq UMI counts "
        "per feature",
    )

    def __repr__(self) -> str:
        """Summary repr instead of dumping the per-feature dict."""
        return (
            f"DropSeqExpressionPhenotype(features={len(self.dropseq_umi_count)}, "
            f"total_umis={self.total_umis}, n_cells={self.n_cells})"
        )

    @field_validator("dropseq_umi_count", mode="before")
    @classmethod
    def convert_and_validate_umi_count(cls, v: Any) -> Any:  # raw pre-validation input
        """Coerce to a SortedDict; refuse empty input and any count that is not >= 1."""
        if not isinstance(v, dict):
            raise ValueError(
                f"dropseq_umi_count must be a per-feature dict, got {type(v).__name__}"
            )
        if not v:
            raise ValueError("dropseq_umi_count cannot be empty")
        if not isinstance(v, SortedDict):
            v = SortedDict(v)
        for key, value in v.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(
                    f"dropseq_umi_count for {key} must be a positive integer (zeros are "
                    f"omitted, not stored), got {value!r}"
                )
        return v

    @model_validator(mode="after")
    def _check_totals(self) -> "DropSeqExpressionPhenotype":
        """Totals, the library partition, per-cell lists and the universe pin agree."""
        if self.n_cells < 1:
            raise ValueError(f"n_cells must be a positive integer, got {self.n_cells}")
        stored = sum(self.dropseq_umi_count.values())
        if self.total_umis < stored:
            raise ValueError(
                f"total_umis {self.total_umis} is smaller than the stored counts "
                f"{stored}"
            )
        if self.n_features < len(self.dropseq_umi_count):
            raise ValueError(
                f"n_features {self.n_features} is smaller than the {len(self.dropseq_umi_count)} "
                "keyed features"
            )
        if not re.fullmatch(r"[0-9a-f]{64}", self.feature_universe_sha256):
            raise ValueError("feature_universe_sha256 must be 64 lowercase hex digits")
        if any(n < 1 for n in self.library_cell_counts.values()):
            raise ValueError("library_cell_counts holds a non-positive count")
        for list_name in ("cell_barcodes", "cell_libraries", "cell_total_umis"):
            n_listed = len(getattr(self, list_name))
            if n_listed != self.n_cells:
                raise ValueError(
                    f"{list_name} lists {n_listed} cells for n_cells {self.n_cells}"
                )
        cells = set(zip(self.cell_libraries, self.cell_barcodes, strict=True))
        if len(cells) != self.n_cells:
            raise ValueError("a (library, barcode) cell repeats")
        if dict(Counter(self.cell_libraries)) != dict(self.library_cell_counts):
            raise ValueError("library_cell_counts is not the count of cell_libraries")
        if any(isinstance(n, bool) or n < 0 for n in self.cell_total_umis):
            raise ValueError("cell_total_umis holds a negative or boolean count")
        if sum(self.cell_total_umis) != self.total_umis:
            raise ValueError(
                f"cell_total_umis sums to {sum(self.cell_total_umis)}, not total_umis "
                f"{self.total_umis}"
            )
        return self


class DropSeqExpressionExperimentReference(ExperimentReference, ModelStrict):
    """Reference for a Drop-seq expression experiment (typed strain background).

    ``genome_reference`` is a ``StrainReferenceGenome`` (the background the cells
    carry); ``environment_reference`` is the control culture as a
    ``CultureEnvironment``; ``phenotype_reference`` is the control sample's cells.
    """

    experiment_reference_type: str = "dropseq_expression"
    # Narrowed to subclasses: this family states its background and culture protocol.
    genome_reference: StrainReferenceGenome
    environment_reference: CultureEnvironment
    phenotype_reference: DropSeqExpressionPhenotype


class DropSeqExpressionExperiment(Experiment, ModelStrict):
    """Drop-seq UMI counts of one cell (or pooled cells) of one genotype in one culture."""

    experiment_type: str = "dropseq_expression"
    environment: CultureEnvironment  # narrowed: this family states its culture protocol
    phenotype: DropSeqExpressionPhenotype


# --- end urbonaite2021 ---


# --------------------------------------------------------------------------- #
# --- begin brettner2024 (#1339): SPLiT-seq combinatorial-barcode UMI counts ---
#
# Brettner 2024 (Yeast 41:242, doi 10.1002/yea.3927) profiles yeast by SPLiT-seq: fixed,
# permeabilized cells are reverse transcribed in situ with well-specific barcoded
# primers, then pooled and split through two ligation plates, so a transcript's cell is
# read off a combination of three well barcodes and no cell is ever isolated. The
# release (GEO GSE251966) is the unfiltered STARsolo matrix of every barcode
# combination, counted with multi-mapping UMIs spread uniformly over their genes, so a
# count is a fraction. Neither single-cell UMI leaf holds that:
# ``SingleCellExpressionPhenotype`` (10x Chromium 3') and ``DropSeqExpressionPhenotype``
# (Drop-seq) are droplet platforms with one tag each, their counts are whole molecules
# (``dict[str, int]``, a non-integer is refused) and their unit is a called cell with
# one barcode. A SPLiT-seq barcode combination is not a called cell: the release is
# unfiltered, and a cell carries two round-1 barcodes (its dT and its random-hexamer
# primer). The leaf below is the sibling for the platform, keyed by barcode
# combination, with the round-1 well and primer of each. The experiment pair is the
# wild-type-in-a-culture design of the Drop-seq pair.
# --------------------------------------------------------------------------- #
#: Absolute slack on a float UMI total compared with the sum of its parts: STARsolo
#: prints six significant digits, so a sum of printed fractions drifts in the last ones.
SPLITSEQ_TOTAL_TOLERANCE = 1e-6
#: The six aligned lists that name a SPLiT-seq phenotype's barcode combinations.
SPLITSEQ_PER_BARCODE_FIELDS: tuple[str, ...] = (
    "barcodes",
    "barcode_libraries",
    "barcode_total_umis",
    "round1_primer_wells",
    "round1_primer_types",
    "rt_wells",
)


class SplitSeqExpressionPhenotype(Phenotype, ModelStrict):
    """SPLiT-seq UMI counts per feature, over one or more barcode combinations.

    The physical measurement is split-pool combinatorial barcoding (Rosenberg 2018):
    cDNA is made inside fixed cells with a well-specific round-1 primer and two more
    well barcodes are ligated on after pooling and splitting, so the three barcodes
    name the path a cell took through the plates. It is the sibling of
    ``SingleCellExpressionPhenotype`` and ``DropSeqExpressionPhenotype`` under
    ``Phenotype``; a comparison with either is an explicit conversion.

    ``splitseq_umi_count`` holds every feature with a NONZERO count, keyed by the
    feature name the release gives. A count is a float: the aligner assigns a UMI that
    maps to several genes to each of them in equal parts (STARsolo
    ``--soloMultiMappers Uniform``), so 0.25 is a quarter of one molecule. The
    quantified feature universe is pinned by ``n_features`` and
    ``feature_universe_sha256`` (sha256 of the sorted feature names joined by newlines),
    so a feature of that universe that is not a key had no UMI under these barcodes.

    ``n_barcodes`` is how many barcode combinations the counts are summed over: 1 for a
    record, more for a pooled reference. A barcode combination is NOT a called cell.
    The release is unfiltered, so most combinations carry ambient RNA; and the
    round-1 well holds two barcoded primers, so one cell appears under two
    combinations that share the round-2 and round-3 barcodes. ``barcodes``,
    ``barcode_libraries`` and ``barcode_total_umis`` name the combinations as released,
    the sublibrary each was sequenced in and its total over every feature, aligned;
    the (library, barcode) pair identifies a combination.
    ``library_barcode_counts`` partitions ``n_barcodes`` by sublibrary and, when the
    combinations are listed, is the count of ``barcode_libraries``.

    The six per-combination lists (those three and the three round-1 lists below) are
    given together or not at all. A single combination always lists itself. A pool may
    leave all six ``None``: a split-pool run yields 10^5 combinations per sample, each
    of them a record of its own in the same store, so a pooled reference states how
    many it summed per sublibrary and does not repeat them. That ``None`` is the
    leaf's stated rule for a pool, not a value the source lacks, so it carries no
    ``ProvenanceGap``.

    ``round1_primer_wells``, ``round1_primer_types`` and ``rt_wells`` are the round-1
    barcode read out, aligned with ``barcodes``: the plate position of the primer
    that carries it, the primer's kind as the source's oligonucleotide table words it
    (an oligo-dT or a random-hexamer primer capture different RNA), and the
    reverse-transcription well the primer was dispensed into, which is the well a
    sample was loaded into. The two primer kinds of one ``rt_wells`` value are the two
    views of the same cells.

    ``measurement_type`` is the leaf's one assay tag, ``splitseq_umi_count``, the same
    word as the label field.

    Provenance: Brettner et al. 2024, Yeast. See
    ``[[torchcell.datasets.scerevisiae.brettner2024]]``.
    """

    graph_level: str = "node"
    label_name: str = "splitseq_umi_count"
    label_statistic_name: str | None = None

    splitseq_umi_count: dict[str, float] = Field(
        description=(
            "SortedDict of per-feature UMI counts summed over the n_barcodes barcode "
            "combinations, fractional where a UMI maps to several genes; only nonzero "
            "counts are keys, a pinned-universe feature that is not a key had 0"
        ),
        repr=False,
    )
    total_umis: float = Field(
        description=(
            "UMI total over every feature of the release's count matrix under the "
            "barcode combinations; never smaller than the stored splitseq_umi_count"
        )
    )
    n_features: int = Field(
        description="size of the quantified feature universe the counts are taken over"
    )
    feature_universe_sha256: str = Field(
        description="sha256 of the sorted feature names of that universe, newline-joined"
    )
    n_barcodes: int = Field(
        description="number of barcode combinations the counts are summed over; a "
        "combination is not a called cell"
    )
    library_barcode_counts: dict[str, int] = Field(
        description="barcode combinations per sublibrary; sums to n_barcodes and, "
        "when the combinations are listed, equals the count of barcode_libraries"
    )
    barcodes: list[str] | None = Field(
        description="the summed barcode combinations as released, in release order; "
        "unique within a sublibrary. None only for a pool that does not list its "
        "members, and then all six per-combination lists are None",
        repr=False,
    )
    barcode_libraries: list[str] | None = Field(
        description="each combination's sublibrary, aligned with barcodes; the "
        "(library, barcode) pair identifies the combination",
        repr=False,
    )
    barcode_total_umis: list[float] | None = Field(
        description="per-combination UMI totals over every feature of the release's "
        "count matrix, aligned with barcodes; sums to total_umis",
        repr=False,
    )
    round1_primer_wells: list[str] | None = Field(
        description="plate position of the round-1 primer carrying each combination's "
        "round-1 barcode, as the source's oligonucleotide table gives it; aligned "
        "with barcodes",
        repr=False,
    )
    round1_primer_types: list[str] | None = Field(
        description="kind of that round-1 primer, verbatim from the source's "
        "oligonucleotide table (an oligo-dT or a random-hexamer primer); aligned "
        "with barcodes",
        repr=False,
    )
    rt_wells: list[str] | None = Field(
        description="the reverse-transcription well each combination's round-1 primer "
        "was dispensed into, the well a sample was loaded into; aligned with barcodes",
        repr=False,
    )
    measurement_type: Literal["splitseq_umi_count"] = Field(
        default="splitseq_umi_count",
        description="the leaf's one assay tag: SPLiT-seq combinatorial-barcode UMI "
        "counts per feature, multi-mapping UMIs spread uniformly",
    )

    def __repr__(self) -> str:
        """Summary repr instead of dumping the per-feature dict."""
        return (
            f"SplitSeqExpressionPhenotype(features={len(self.splitseq_umi_count)}, "
            f"total_umis={self.total_umis}, n_barcodes={self.n_barcodes})"
        )

    @field_validator("splitseq_umi_count", mode="before")
    @classmethod
    def convert_and_validate_umi_count(cls, v: Any) -> Any:  # raw pre-validation input
        """Coerce to a SortedDict; refuse empty input and any count that is not > 0."""
        if not isinstance(v, dict):
            raise ValueError(
                f"splitseq_umi_count must be a per-feature dict, got {type(v).__name__}"
            )
        if not v:
            raise ValueError("splitseq_umi_count cannot be empty")
        if not isinstance(v, SortedDict):
            v = SortedDict(v)
        for key, value in v.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(
                    f"splitseq_umi_count for {key} must be a positive finite number "
                    f"(zeros are omitted, not stored), got {value!r}"
                )
        return v

    @model_validator(mode="after")
    def _check_totals(self) -> "SplitSeqExpressionPhenotype":
        """Totals, the library partition, per-barcode lists and the universe pin agree."""
        if self.n_barcodes < 1:
            raise ValueError(
                f"n_barcodes must be a positive integer, got {self.n_barcodes}"
            )
        slack = SPLITSEQ_TOTAL_TOLERANCE * max(1.0, abs(self.total_umis))
        stored = math.fsum(self.splitseq_umi_count.values())
        if self.total_umis < stored - slack:
            raise ValueError(
                f"total_umis {self.total_umis} is smaller than the stored counts "
                f"{stored}"
            )
        if self.n_features < len(self.splitseq_umi_count):
            raise ValueError(
                f"n_features {self.n_features} is smaller than the "
                f"{len(self.splitseq_umi_count)} keyed features"
            )
        if not re.fullmatch(r"[0-9a-f]{64}", self.feature_universe_sha256):
            raise ValueError("feature_universe_sha256 must be 64 lowercase hex digits")
        if any(n < 1 for n in self.library_barcode_counts.values()):
            raise ValueError("library_barcode_counts holds a non-positive count")
        if sum(self.library_barcode_counts.values()) != self.n_barcodes:
            raise ValueError(
                f"library_barcode_counts sums to "
                f"{sum(self.library_barcode_counts.values())}, not n_barcodes "
                f"{self.n_barcodes}"
            )
        lists: dict[str, list[Any] | None] = {
            name: getattr(self, name) for name in SPLITSEQ_PER_BARCODE_FIELDS
        }
        absent = [name for name, listed in lists.items() if listed is None]
        if absent and len(absent) != len(lists):
            raise ValueError(
                f"the per-combination lists are given together or not at all; only "
                f"{absent} are None"
            )
        if absent and self.n_barcodes == 1:
            raise ValueError("a single barcode combination lists itself")
        if absent:
            return self
        for list_name, listed in lists.items():
            if listed is not None and len(listed) != self.n_barcodes:
                raise ValueError(
                    f"{list_name} lists {len(listed)} barcode combinations for "
                    f"n_barcodes {self.n_barcodes}"
                )
        libraries: list[str] = lists["barcode_libraries"] or []
        totals: list[float] = lists["barcode_total_umis"] or []
        combinations = set(zip(libraries, lists["barcodes"] or [], strict=True))
        if len(combinations) != self.n_barcodes:
            raise ValueError("a (library, barcode) combination repeats")
        if dict(Counter(libraries)) != dict(self.library_barcode_counts):
            raise ValueError(
                "library_barcode_counts is not the count of barcode_libraries"
            )
        if any(not math.isfinite(n) or n < 0 for n in totals):
            raise ValueError("barcode_total_umis holds a negative or non-finite total")
        if abs(math.fsum(totals) - self.total_umis) > slack:
            raise ValueError(
                f"barcode_total_umis sums to {math.fsum(totals)}, not total_umis "
                f"{self.total_umis}"
            )
        return self


class SplitSeqExpressionExperimentReference(ExperimentReference, ModelStrict):
    """Reference for a SPLiT-seq expression experiment (typed strain background).

    ``genome_reference`` is a ``StrainReferenceGenome`` (the strain loaded into the
    reverse-transcription wells); ``environment_reference`` is the reference culture
    as a ``CultureEnvironment``; ``phenotype_reference`` is that culture's barcode
    combinations pooled (unlisted: each is a record of the store).
    """

    experiment_reference_type: str = "splitseq_expression"
    # Narrowed to subclasses: this family states its background and culture protocol.
    genome_reference: StrainReferenceGenome
    environment_reference: CultureEnvironment
    phenotype_reference: SplitSeqExpressionPhenotype


class SplitSeqExpressionExperiment(Experiment, ModelStrict):
    """SPLiT-seq UMI counts under one barcode combination of one strain in one culture."""

    experiment_type: str = "splitseq_expression"
    environment: CultureEnvironment  # narrowed: this family states its culture protocol
    phenotype: SplitSeqExpressionPhenotype


# --- end brettner2024 ---


# --------------------------------------------------------------------------- #
# begin ADDITIVE (Hale 2024): an ENGINEERED perturbation on a SEGREGANT background.
#
# Hale 2024 integrates a CRISPRi guide into each of 169 barcoded segregants of a
# BY4716 x 322134S cross (and into the BY parent). The strain's genome is therefore
# two different kinds of thing at once: an INFERRED haplotype mosaic (the segregant,
# a ``SegregantGenotype`` with no perturbation list) and a DESIGNED gene-keyed edit
# (the guide, a ``CrisprInterferencePerturbation``). Neither ``Genotype`` (gene-keyed
# edits on the S288C reference) nor ``SegregantGenotype`` (a mosaic with nothing
# engineered) can hold both, and folding the guide into either would lose one half:
# a ``Genotype`` would read the strain as S288C plus a knockdown, a mosaic would drop
# the knockdown. ``PerturbedSegregantGenotype`` composes the two, keeping each in the
# class that already states it honestly: the background stays a mosaic with its call
# method and matrix pin, the perturbations stay typed gene-keyed leaves.
#
# Another sibling of ``Genotype`` (never a subclass), for the reason
# ``SegregantGenotype`` is one: gene-keyed consumers must not mistake the strain for
# an S288C derivative. The new names appear only in their own bodies and the
# module-level union and map assignments, so no served class body changes.
# --------------------------------------------------------------------------- #
class PerturbedSegregantGenotype(ModelStrict):
    """Gene-keyed engineered perturbations carried on a segregant-cross background.

    ``background`` is the strain's haplotype mosaic as the source released it.
    ``background_role`` says which member of the cross the background is: a meiotic
    ``segregant``, or one of the cross's parents (``parent_1`` / ``parent_2``) when the
    panel includes a parental control transformed with the same perturbation library.
    A parent's background is the degenerate mosaic of that parent at every called
    marker; the validator enforces it, so a parent role can never mask a recombinant.
    ``perturbations`` are the designed edits (Hale 2024: one CRISPRi guide each), sorted
    exactly as ``Genotype`` sorts them so equal genotypes serialize equally.
    """

    background: SegregantGenotype = Field(
        description="the haplotype mosaic of the strain the perturbation was put into"
    )
    background_role: Literal["segregant", "parent_1", "parent_2"] = Field(
        description="whether the background is a meiotic segregant or one of the "
        "cross's two parents carried as a control"
    )
    perturbations: list[GenePerturbationType] = Field(
        description="the designed gene-keyed perturbations on that background"
    )

    @field_validator("perturbations", mode="after")
    @classmethod
    def _sort_perturbations(
        cls, perturbations: list[GenePerturbationType]
    ) -> list[GenePerturbationType]:
        """At least one perturbation (no edit is a plain ``SegregantGenotype``), sorted."""
        if not perturbations:
            raise ValueError(
                "PerturbedSegregantGenotype needs at least one perturbation; an "
                "unperturbed segregant is a SegregantGenotype"
            )
        return sorted(
            perturbations,
            key=lambda p: (
                p.systematic_gene_name,
                p.perturbation_type,
                p.perturbed_gene_name,
            ),
        )

    @model_validator(mode="after")
    def _parent_role_is_one_parent(self) -> "PerturbedSegregantGenotype":
        """A parent role's background carries that parent at every block."""
        if self.background_role == "segregant":
            return self
        parent = 1 if self.background_role == "parent_1" else 2
        mixed = [b for b in self.background.blocks if b.parent != parent]
        if mixed:
            raise ValueError(
                f"background_role {self.background_role!r} but {len(mixed)} block(s) "
                f"carry the other parent (first: {mixed[0]})"
            )
        return self

    @property
    def systematic_gene_names(self) -> list[str]:
        """Systematic names of the perturbed genes, ordered by systematic name."""
        return [p.systematic_gene_name for p in self.perturbations]

    @property
    def perturbed_gene_names(self) -> list[str]:
        """Perturbed gene names, ordered by systematic name."""
        return [p.perturbed_gene_name for p in self.perturbations]

    @property
    def perturbation_types(self) -> list[str]:
        """Perturbation types, ordered by systematic name."""
        return [p.perturbation_type for p in self.perturbations]

    def __len__(self) -> int:
        """Return the number of perturbations."""
        return len(self.perturbations)


class SegregantPerturbationExperimentReference(ExperimentReference, ModelStrict):
    """Reference (control) context for a perturbation-on-segregant experiment."""

    experiment_reference_type: str = "segregant_perturbation"
    phenotype_reference: EnvironmentResponsePhenotype


class SegregantPerturbationExperiment(Experiment, ModelStrict):
    """A perturbation on a segregant background, measured in one environment."""

    experiment_type: str = "segregant_perturbation"
    genotype: PerturbedSegregantGenotype  # type: ignore[assignment]  # sibling of Genotype, deliberately narrowed
    phenotype: EnvironmentResponsePhenotype


# --------------------------------------------------------------------------- #
# end ADDITIVE (Hale 2024)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# --- begin segregant protein abundance (Grossbach 2022 #1303, Jakobson 2025) ---
#
# Bottom-up proteomics of haplotype-mosaic segregant cultures. The phenotype is the
# existing ``ProteinAbundancePhenotype`` (same released quantity, per-protein
# abundance); only the genotype differs from ``ProteinAbundanceExperiment``, so the
# pair narrows ``genotype`` to ``SegregantGenotype`` exactly as the growth and
# expression segregant pairs do. The pair is the one pull request #1303 adds, with
# the same names, type keys and bodies.
# --------------------------------------------------------------------------- #
class SegregantProteinAbundanceExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for a segregant's protein abundance."""

    experiment_reference_type: str = "segregant_protein_abundance"
    phenotype_reference: ProteinAbundancePhenotype


class SegregantProteinAbundanceExperiment(Experiment, ModelStrict):
    """Protein abundance of a haplotype-mosaic segregant culture."""

    experiment_type: str = "segregant_protein_abundance"
    genotype: SegregantGenotype  # type: ignore[assignment]  # sibling of Genotype, deliberately narrowed
    phenotype: ProteinAbundancePhenotype


# --- end segregant protein abundance ---


# --------------------------------------------------------------------------- #
# Bacterial phenotypes (plan 3c). Three record types the fifty bacterial rows need
# and that no existing class can hold; the other eight families they need are
# REUSED unchanged, and get bacterial experiment pairs further below purely so
# their reference can pin an assembly.
#
# A new phenotype class moves 0 of 36 served dataset closures, and the unions and
# maps it is appended to are module-level assignments outside the fingerprinted
# surface.
# --------------------------------------------------------------------------- #
class ProductYieldUnit(StrEnum):
    """How a production yield was expressed. Add values as datasets need them.

    A yield is a RATIO, so it carries no concentration unit and cannot reuse
    ``ConcentrationUnit``; these three are the forms a fermentation paper reports.
    """

    g_per_g_substrate = "g/g_substrate"
    mol_per_mol_substrate = "mol/mol_substrate"
    percent_of_theoretical = "percent_of_theoretical"


class ProductivityUnit(StrEnum):
    """How a volumetric productivity was expressed. Add values as datasets need them."""

    g_per_l_per_h = "g/L/h"
    mg_per_l_per_h = "mg/L/h"


# --- begin #753: per-key censoring on a turnover measurement ------------------- #
class Censoring(StrEnum):
    """Whether a per-key measurement is an ESTIMATE or a BOUND, and on which side.

    A pulse-labeling turnover assay cannot resolve a protein that barely turns over
    within the labeling window, so the fit is capped and the released number is the cap:
    a right-censored value, not an estimate. Gupta 2024 releases 2,082 such cells over
    its 13 conditions, each marked ``*`` with the gloss "Protein total half-life was set
    to ceiling for this dilution rate". Averaging a censored value with uncensored ones
    biases the mean toward the cap, so a consumer must be able to tell them apart.

    ``uncensored`` is a member rather than being spelled by absence: a source whose
    censoring oracle is complete (Gupta's is, 0 disagreements in 61,811 cells) can state
    it for every key, and a key MISSING from the map then means the source does not say
    for that key. The two are different facts and the schema keeps them different.

    THE SIDE IS STATED ON THE QUANTITY THE SOURCE CENSORED, which is not always the
    record's primary label. Gupta 2024 caps the released total HALF-LIFE, so the true
    half-life lies above the stored one and the cell is ``right`` censored; because
    ``degradation_rate = ln 2 / half_life`` is DECREASING, that same cell bounds the
    RATE from above. A consumer reading ``right`` beside a rate alone would read it
    backwards, so a loader that stores censoring names the censored quantity in its
    ``measurement_type`` and in its note.
    """

    uncensored = "uncensored"
    right = "right"
    left = "left"


# --- end #753 ------------------------------------------------------------------- #


class ProductTiterPhenotype(Phenotype, ModelStrict):
    """How much of a named product a strain made: titer, with yield and productivity.

    The phenotype side of inverse strain design, and the one genuinely new record type
    the engineering half of the bacterial list needs. The product is a typed
    ``Compound``, NOT a free-text product name, so a titer joins the same compound
    entity a chemogenomic dataset dosing that molecule already uses and "every record
    about isoprenol" is one query rather than a string match.

    The value is a plain float with a typed ``titer_unit``, so the ML-facing label stays
    scalar, and the uncertainty ontology is ``FitnessPhenotype``'s: the source-reported
    number in ``titer_uncertainty`` with its ``titer_uncertainty_type``, the replicate
    design in ``n_samples`` + ``sample_unit``, and the DERIVED standard error in
    ``titer_se`` (auto-filled through ``derive_se``). ``product_yield`` and
    ``productivity`` are optional because most rows release only a titer, and each is
    paired with its own unit enum since neither is a concentration.

    What is deliberately NOT here: the fermentation context. The medium, the carbon
    source, the oxygen regime, the vessel and the duration are all ``Environment``
    (and ``CultureEnvironment``) slots already, and putting them on the phenotype would
    make "what was measured" carry part of "what it was grown in".

    A titer the source never RELEASED is a typed gap, not a substitute (#788). Banerjee
    2024's M9-minimal family states its denominator only as a ratio ("over 4-fold higher
    than WT (IY1245)") and never prints the parent's titer, so the reference carries
    ``titer=None`` with a ``ProvenanceGap`` naming 'titer'. Putting a family member's own
    value there instead would state a parental measurement nobody made, and
    reconstructing one from the ratio would invent a number; the three released child
    titers stay records either way. ``titer`` therefore ADMITS ``None`` without becoming
    optional: it keeps no default, so every record states it explicitly, and
    ``_check_titer`` refuses a ``None`` that no gap declares.
    This is distinct from the censoring case below, which is a value the assay bounded.

    A titer the assay could not detect is a BOUND, not a zero (#867): Thompson 2019
    states the wild type's 48 h valerolactam as "no valerolactam could be detected",
    which is a value below the assay's floor. ``titer_censoring`` carries it on the
    ``ProteinTurnoverPhenotype`` precedent (#753): ``left`` means the true titer lies
    BELOW the stored ``titer``, which then holds the floor in the culture, and such a
    titer carries no uncertainty and no standard error because a bound has neither.
    """

    graph_level: str = "global"
    label_name: str = "titer"
    label_statistic_name: str = "titer_se"

    product: Compound = Field(
        description="typed chemical identity of the product measured (InChIKey / ChEBI "
        "when sourced), the join key onto the shared compound layer"
    )
    titer: float | None = Field(
        description="measured product titer in ``titer_unit``. REQUIRED to be stated: "
        "there is no default, so every record passes it explicitly. ``None`` is "
        "admitted ONLY with a ``ProvenanceGap`` naming 'titer' -- a reference whose "
        "parental titer the source never released (see the class docstring)"
    )
    titer_unit: ConcentrationUnit = Field(
        description="typed UO-aligned unit of the titer, e.g. 'g/L' | 'mM'"
    )
    titer_se: float | None = Field(
        default=None, description="DERIVED standard error of the titer"
    )
    titer_uncertainty: float | None = Field(
        default=None,
        description="source-reported uncertainty number, verbatim (its meaning is given "
        "by titer_uncertainty_type)",
    )
    titer_uncertainty_type: UncertaintyType | None = Field(
        default=None, description="what titer_uncertainty IS (sample_sd, ...)"
    )
    n_samples: int | None = Field(
        default=None,
        description="number of independent replicate cultures the titer is over",
    )
    sample_unit: SampleUnit | None = Field(
        default=None,
        description="what one sample in n_samples is (biological_replicate, ...)",
    )
    replicate_id: str | None = Field(
        default=None,
        description="which ONE replicate culture this record is, when the release is "
        "per replicate and the record stores that replicate's own value rather than an "
        "aggregate: the source's own replicate label where it prints one, otherwise "
        "the replicate's position in the release (Carruthers 2025's ``R1``..``R6`` suffix of a line name). It joins the L1 "
        "uniqueness key and the phenotype node id, so replicates of one (strain, "
        "condition) stay distinct records even when two of them carry the same value. "
        "None on a record that states an aggregate over replicates, which is what "
        "``phenotype_reference`` summaries and aggregate-only releases carry.",
    )
    product_yield: float | None = Field(
        default=None,
        description="product per substrate consumed; None when not released",
    )
    product_yield_unit: ProductYieldUnit | None = Field(
        default=None, description="typed unit of product_yield; required when it is set"
    )
    productivity: float | None = Field(
        default=None, description="volumetric productivity; None when not released"
    )
    productivity_unit: ProductivityUnit | None = Field(
        default=None, description="typed unit of productivity; required when it is set"
    )
    quantification_method: str | None = Field(
        default=None,
        description="how the product was quantified, verbatim (e.g. 'GC-MS', "
        "'HPLC-RID'); None when the source does not state it",
    )
    # --- begin #867: a below-detection titer is a bound, not a zero ------------- #
    titer_censoring: Censoring | None = Field(
        default=None,
        description="whether the stored titer is an ESTIMATE or a BOUND, and on which "
        "side. 'left' means the true titer lies below the stored value, which is the "
        "assay's floor expressed in the culture (a 'not detected' cell); 'right' means "
        "it lies above (a saturated assay's ceiling); 'uncensored' means the source "
        "states a quantified value. None means the source says nothing about censoring "
        "for this titer.",
    )
    # --- end #867 ---------------------------------------------------------------- #

    @field_validator("titer", mode="after")
    @classmethod
    def validate_titer(cls, v: float | None) -> float | None:
        """A titer is a measured amount: finite and non-negative, or a typed absence."""
        if v is None:
            return v
        if math.isnan(v) or math.isinf(v):
            raise ValueError("titer must be a finite number")
        if v < 0:
            raise ValueError(f"titer must be non-negative, got {v}")
        return v

    @field_validator("n_samples", mode="after")
    @classmethod
    def validate_n_samples(cls, v: int | None) -> int | None:
        """n_samples is a positive integer or None."""
        if v is not None and v < 1:
            raise ValueError(f"n_samples must be a positive integer or None, got: {v}")
        return v

    @model_validator(mode="before")
    @classmethod
    def _fill_titer_se(cls, data: Any) -> Any:
        """Derive the ML-facing titer_se from the reported uncertainty (frozen -> fill first)."""
        if not isinstance(data, dict):
            return data
        unc = data.get("titer_uncertainty")
        typ = data.get("titer_uncertainty_type")
        if unc is None or typ is None or data.get("titer_se") is not None:
            return data
        typ = UncertaintyType(typ)
        n = data.get("n_samples")
        if typ in (UncertaintyType.sample_sd, UncertaintyType.variance) and n is None:
            return data
        data["titer_se"] = derive_se(unc, typ, n)
        return data

    @model_validator(mode="after")
    def _check_titer(self) -> "ProductTiterPhenotype":
        """No unlabelled uncertainty, no unitless yield or productivity.

        An absent titer must be a DECLARED absence (#788): ``ProvenanceGapMixin``
        already refuses a gap beside a stored value, and this is the other half --
        a ``None`` titer with no gap naming it would be a silent hole rather than a
        typed one. An absent titer also carries no uncertainty and no censoring,
        because there is no value for either to be about.
        """
        if self.titer is None:
            if "titer" not in {gap.field for gap in self.provenance_gaps}:
                raise ValueError(
                    "titer is None without a ProvenanceGap naming 'titer': an absent "
                    "titer is a declared absence, never a silent one"
                )
            if self.titer_uncertainty is not None or self.titer_se is not None:
                raise ValueError(
                    "an absent titer carries no titer_uncertainty and no titer_se"
                )
            if self.titer_censoring is not None:
                raise ValueError(
                    "an absent titer carries no titer_censoring: a bound is a statement "
                    "about a value, and no value was released"
                )
        unc, typ = self.titer_uncertainty, self.titer_uncertainty_type
        if (unc is None) != (typ is None):
            raise ValueError(
                "titer_uncertainty and titer_uncertainty_type must both be set or both "
                "be None (no unlabelled uncertainty)"
            )
        if typ in (UncertaintyType.sample_sd, UncertaintyType.variance) and (
            self.n_samples is None or self.sample_unit is None
        ):
            raise ValueError(f"n_samples and sample_unit are required for {typ}")
        for value_name, unit_name in (
            ("product_yield", "product_yield_unit"),
            ("productivity", "productivity_unit"),
        ):
            value = getattr(self, value_name)
            unit = getattr(self, unit_name)
            if (value is None) != (unit is None):
                raise ValueError(
                    f"{value_name} and {unit_name} must both be set or both be None "
                    "(a bare number with no unit is not a measurement)"
                )
            if value is not None and value < 0:
                raise ValueError(f"{value_name} must be non-negative, got {value}")
        # --- begin #867: a below-detection titer is a bound, not a zero --------- #
        if self.titer_censoring in (Censoring.left, Censoring.right):
            if self.titer_uncertainty is not None or self.titer_se is not None:
                raise ValueError(
                    f"a {self.titer_censoring.value}-censored titer is a bound, so it "
                    "carries no titer_uncertainty and no titer_se"
                )
        if self.titer_censoring == Censoring.left and self.titer == 0.0:
            raise ValueError(
                "a left-censored titer stores the detection floor it lies below; a "
                "floor of 0.0 states an exact zero, which is a measurement, not a bound"
            )
        # --- end #867 ------------------------------------------------------------ #
        return self


class ProteinTurnoverPhenotype(Phenotype, ModelStrict):
    """Per-protein turnover: how fast each protein is degraded and replaced.

    Distinct from ``ProteinAbundancePhenotype``, which is a STANDING amount: a turnover
    measurement is a RATE, obtained by following a label into or out of the proteome, and
    two strains can hold the same abundance through entirely different synthesis and
    degradation rates. Keyed by the protein's locus tag in the record's namespace, with
    the same ragged-key honesty as the other dict-valued families: a protein the assay
    did not quantify is simply not a key, never a zero.

    ``degradation_rate`` is the primary label; ``half_life`` and ``synthesis_rate`` are
    optional companions a study may release instead of or beside it.
    ``measurement_type`` records WHAT the numbers are, including their time unit, so two
    assays are never silently compared.

    Two further axes (#753) carry what a turnover release routinely publishes and this
    class could not hold. ``degradation_rate_lower`` / ``degradation_rate_upper`` with
    ``confidence_level`` and ``interval_method`` store a published INTERVAL as an
    interval, reusing ``FluxPhenotype``'s lossless triple rather than inverting it into
    a standard deviation the source does not give; ``label_statistic_name`` stays
    ``degradation_rate_se`` because a replicate SE and a fitted interval are different
    statistics and a release may carry either. ``censoring`` says per key whether the
    stored number is an estimate or a BOUND: a pulse-labeling assay caps a protein that
    barely turns over, and a capped half-life averaged in with estimates biases the mean
    toward the cap.
    """

    graph_level: str = "node"
    label_name: str = "degradation_rate"
    label_statistic_name: str | None = "degradation_rate_se"

    degradation_rate: dict[str, float] = Field(
        description="protein locus tag -> degradation rate in measurement_type's unit"
    )
    degradation_rate_se: dict[str, float] | None = Field(
        default=None, description="protein locus tag -> standard error of the rate"
    )
    half_life: dict[str, float] | None = Field(
        default=None,
        description="protein locus tag -> half-life, when the source reports one",
    )
    synthesis_rate: dict[str, float] | None = Field(
        default=None,
        description="protein locus tag -> synthesis rate, when the source reports one",
    )
    n_replicates: dict[str, int] = Field(
        description="protein locus tag -> number of independent samples/replicates"
    )
    measurement_type: str = Field(
        description="what the numbers are, including the time unit, e.g. "
        "'pulse_silac_degradation_rate_per_hour'"
    )
    # --- begin #753: the published interval and the censoring flag -------------- #
    degradation_rate_lower: dict[str, float] | None = Field(
        default=None,
        description="protein locus tag -> lower bound of the published interval on the "
        "RATE scale (the scale label_name is on). Ragged by design: a key the source "
        "publishes no interval for is simply not a key here.",
    )
    degradation_rate_upper: dict[str, float] | None = Field(
        default=None,
        description="protein locus tag -> upper bound of the published interval on the "
        "RATE scale",
    )
    confidence_level: float | None = Field(
        default=None,
        description="the level the bounds are stated at, as a fraction (e.g. 0.95); "
        "None when no interval is stored, or a typed gap when bounds are stored and "
        "the source does not say what level they are",
    )
    interval_method: str | None = Field(
        default=None,
        description="HOW the interval was produced, so two studies' bounds are never "
        "silently compared, e.g. 'curve_fit_parameter_variance_t_quantile' or "
        "'bootstrap_percentile'. None when no interval is stored",
    )
    censoring: dict[str, Censoring] | None = Field(
        default=None,
        description="protein locus tag -> whether the stored value is an estimate or a "
        "BOUND, and on which side. A right-censored half-life capped at the labeling "
        "window's ceiling is a bound, and averaging it with estimates biases the mean, "
        "so it must travel with the record. None means the source reports no censoring "
        "at all; a key absent from a present map means the source does not say for "
        "that key.",
    )
    replicate_id: str | None = Field(
        default=None,
        description="which ONE replicate measurement this record is, when the release is "
        "per replicate and the record stores that replicate's own value rather than an "
        "aggregate: the source's own replicate label where it prints one, otherwise "
        "the replicate's position in the release. It joins the phenotype node id, "
        "so replicates of one (strain, condition) stay distinct records even when two "
        "of them carry the same value. None on a record that states an aggregate over "
        "replicates, which is what ``phenotype_reference`` summaries and aggregate-only "
        "releases carry.",
    )
    # --- end #753 ---------------------------------------------------------------- #

    @model_validator(mode="after")
    def validate_turnover(self) -> "ProteinTurnoverPhenotype":
        """Non-empty rates, matching replicate keys, non-negative rates and errors."""
        if not self.degradation_rate:
            raise ValueError("degradation_rate cannot be empty")
        if set(self.n_replicates) != set(self.degradation_rate):
            raise ValueError("n_replicates keys must match degradation_rate keys")
        for key, n in self.n_replicates.items():
            if n < 1:
                raise ValueError(f"n_replicates for {key} must be >= 1")
        for key, rate in self.degradation_rate.items():
            if math.isnan(rate) or math.isinf(rate) or rate < 0:
                raise ValueError(
                    f"degradation_rate for {key} must be finite and non-negative"
                )
        for name in ("degradation_rate_se", "half_life", "synthesis_rate"):
            mapping = getattr(self, name)
            if mapping is None:
                continue
            for key, value in mapping.items():
                if key not in self.degradation_rate:
                    raise ValueError(f"{name} key {key} not in degradation_rate")
                if not math.isnan(value) and value < 0:
                    raise ValueError(f"{name} for {key} must be non-negative")
        # --- begin #753: the published interval and the censoring flag ---------- #
        for name in ("degradation_rate_lower", "degradation_rate_upper"):
            mapping = getattr(self, name)
            if mapping is None:
                continue
            for key, value in mapping.items():
                if key not in self.degradation_rate:
                    raise ValueError(f"{name} key {key} not in degradation_rate")
                if math.isnan(value) or math.isinf(value) or value < 0:
                    raise ValueError(
                        f"{name} for {key} must be finite and non-negative"
                    )
        for key, lower in (self.degradation_rate_lower or {}).items():
            if lower > self.degradation_rate[key]:
                raise ValueError(
                    f"degradation_rate_lower for {key} exceeds the stored rate "
                    f"({lower} > {self.degradation_rate[key]})"
                )
        for key, upper in (self.degradation_rate_upper or {}).items():
            if upper < self.degradation_rate[key]:
                raise ValueError(
                    f"degradation_rate_upper for {key} is below the stored rate "
                    f"({upper} < {self.degradation_rate[key]})"
                )
        has_bounds = (
            self.degradation_rate_lower is not None
            or self.degradation_rate_upper is not None
        )
        gapped = self.gapped_fields()
        if (
            has_bounds
            and self.confidence_level is None
            and ("confidence_level" not in gapped)
        ):
            raise ValueError(
                "an interval states the level it covers: set confidence_level or "
                "carry a ProvenanceGap on it"
            )
        if (
            has_bounds
            and self.interval_method is None
            and ("interval_method" not in gapped)
        ):
            raise ValueError(
                "an interval states how it was produced: set interval_method or "
                "carry a ProvenanceGap on it"
            )
        if not has_bounds and (
            self.confidence_level is not None or self.interval_method is not None
        ):
            raise ValueError(
                "confidence_level and interval_method describe stored bounds; set "
                "degradation_rate_lower/upper or leave both None"
            )
        if self.confidence_level is not None and not 0.0 < self.confidence_level < 1.0:
            raise ValueError(
                f"confidence_level is a fraction in (0, 1), got {self.confidence_level}"
            )
        for key in self.censoring or {}:
            if key not in self.degradation_rate:
                raise ValueError(f"censoring key {key} not in degradation_rate")
        # --- end #753 ------------------------------------------------------------ #
        return self


# --- begin #857: the protein synthesis-rate family ---------------------------- #
class SynthesisRateUnit(StrEnum):
    """The unit a per-protein synthesis rate is released in, amount over time basis.

    The time basis is part of the unit and is typed rather than spelled into a string,
    because the two bases do not compare without a growth rate: a rate per GENERATION
    (Li 2014's ribosome-profiling release, "where ki has the unit of molecules per
    generation") becomes a rate per hour only through the doubling time of the culture
    it was measured in, which is why ``molecules_per_generation`` requires
    ``ProteinSynthesisRatePhenotype.generation_time_minutes``.
    """

    molecules_per_generation = "molecules_per_generation"
    molecules_per_hour = "molecules_per_hour"


class ProteinSynthesisRatePhenotype(Phenotype, ModelStrict):
    """Per-protein synthesis rate: how many molecules of each protein a cell makes.

    A sibling of ``ProteinTurnoverPhenotype``, not a relaxation of it. A turnover
    record's primary label is the DEGRADATION rate and its ``synthesis_rate`` is a
    companion admitted only on keys that carry a degradation rate; a ribosome-profiling
    release (Li 2014) measures synthesis alone and states no degradation, half-life or
    turnover for any protein. Making ``degradation_rate`` optional would let one class
    carry two different primary labels and switch ``label_name`` per record, so a
    consumer reading the turnover lane could no longer trust what the label is.

    Not a ``ProteinAbundancePhenotype`` either: a synthesis rate equals a standing copy
    number only for a stable protein in steady state, which is an assumption about the
    protein, not a measurement of it.

    Keyed by the protein's locus tag in the record's namespace, ragged like every
    dict-valued family: a protein the assay did not quantify (or quantified below its
    own read-count gate) is not a key, never a zero. ``rate_unit`` types the amount and
    the time basis; ``measurement_type`` names the assay. ``censoring`` follows
    ``ProteinTurnoverPhenotype``: None when the source states no censoring at all.
    """

    graph_level: str = "node"
    label_name: str = "synthesis_rate"
    label_statistic_name: str | None = "synthesis_rate_se"

    synthesis_rate: dict[str, float] = Field(
        description="protein locus tag -> synthesis rate in rate_unit"
    )
    synthesis_rate_se: dict[str, float] | None = Field(
        default=None,
        description="protein locus tag -> standard error of the rate; None when the "
        "source releases no per-protein uncertainty",
    )
    n_replicates: dict[str, int] | None = Field(
        default=None,
        description="protein locus tag -> number of independent samples behind the "
        "rate; None when the source releases no per-protein replicate count",
    )
    rate_unit: SynthesisRateUnit = Field(
        description="amount and time basis of every value in synthesis_rate"
    )
    generation_time_minutes: float | None = Field(
        default=None,
        description="the culture's doubling time in minutes, as the source states it; "
        "required when rate_unit is per generation, since it is the time basis",
    )
    measurement_type: str = Field(
        description="the assay that produced the numbers, e.g. "
        "'ribosome_profiling_footprint_density'"
    )
    censoring: dict[str, Censoring] | None = Field(
        default=None,
        description="protein locus tag -> whether the stored value is an estimate or a "
        "bound; None means the source reports no censoring",
    )

    @model_validator(mode="after")
    def validate_synthesis_rate(self) -> "ProteinSynthesisRatePhenotype":
        """Non-empty finite non-negative rates; companions keyed on stored proteins."""
        if not self.synthesis_rate:
            raise ValueError("synthesis_rate cannot be empty")
        for key, rate in self.synthesis_rate.items():
            if math.isnan(rate) or math.isinf(rate) or rate < 0:
                raise ValueError(
                    f"synthesis_rate for {key} must be finite and non-negative"
                )
        for key, se in (self.synthesis_rate_se or {}).items():
            if key not in self.synthesis_rate:
                raise ValueError(f"synthesis_rate_se key {key} not in synthesis_rate")
            if not math.isnan(se) and se < 0:
                raise ValueError(f"synthesis_rate_se for {key} must be non-negative")
        if self.n_replicates is not None:
            if set(self.n_replicates) != set(self.synthesis_rate):
                raise ValueError("n_replicates keys must match synthesis_rate keys")
            for key, n in self.n_replicates.items():
                if n < 1:
                    raise ValueError(f"n_replicates for {key} must be >= 1")
        for key in self.censoring or {}:
            if key not in self.synthesis_rate:
                raise ValueError(f"censoring key {key} not in synthesis_rate")
        minutes = self.generation_time_minutes
        if minutes is not None and (
            math.isnan(minutes) or math.isinf(minutes) or minutes <= 0
        ):
            raise ValueError(
                f"generation_time_minutes must be finite and positive, got {minutes}"
            )
        if (
            self.rate_unit is SynthesisRateUnit.molecules_per_generation
            and minutes is None
        ):
            raise ValueError(
                "a rate per generation states its generation time: set "
                "generation_time_minutes"
            )
        return self


# --- end #857 ------------------------------------------------------------------- #


# --- begin #1323: the mRNA turnover family ------------------------------------- #
class MRNAContrastCall(StrEnum):
    """The per-gene call a release attaches to a sample-versus-reference contrast.

    The members are the three tokens Sun 2013 prints in its ``significance
    (normalized)`` columns, verbatim. A gene the release gives no call (``NA``) is not
    a key of the map that holds these.
    """

    not_significant = "not"
    induced = "induced"
    repressed = "repressed"


class MRNAContrastStatistics(ModelStrict):
    """The released per-gene statistics of ONE quantity, sample against reference.

    A turnover study that contrasts a strain with its wild type usually releases the
    contrast as well as the two levels: a fold change, a moderated test and a call.
    One of these is one field of ``MRNATurnoverContrastPhenotype``, never of the
    per-culture ``MRNATurnoverPhenotype``. They are stored as released, one ragged map per released column, because a column
    can be empty for a gene whose neighbor is not (a fold that needs both sides is
    absent where the test statistic of the fit is present). Nothing here is recomputed
    from the stored levels.
    """

    fold_change: dict[str, float] = Field(
        description="gene -> sample/reference fold on the released absolute scale "
        "(Sun 2013 'fold (real)')"
    )
    fold_change_normalized: dict[str, float] = Field(
        description="gene -> the fold after the source's between-sample "
        "normalization (Sun 2013 'fold (normalized)')"
    )
    log_fold_change: dict[str, float] = Field(
        description="gene -> the log fold change the test was run on (Sun 2013 "
        "'logFC'); the base is the source's and is stated on the record's "
        "measurement_type or carried as a gap there"
    )
    t_statistic: dict[str, float] = Field(
        description="gene -> the test statistic of the contrast (Sun 2013 't')"
    )
    p_value: dict[str, float] = Field(
        description="gene -> the unadjusted p-value, a probability in [0, 1]"
    )
    p_value_adjusted: dict[str, float] = Field(
        description="gene -> the multiple-testing-adjusted p-value, as a probability "
        "in [0, 1] (Sun 2013 'adj.P.Val'); the leaf's p_value_adjustment_method names "
        "the correction"
    )
    log_odds: dict[str, float] = Field(
        description="gene -> the log-odds of differential signal (Sun 2013 'B')"
    )
    call: dict[str, MRNAContrastCall] = Field(
        description="gene -> the released call (not / induced / repressed)"
    )

    @model_validator(mode="after")
    def validate_contrast(self) -> "MRNAContrastStatistics":
        """Finite values everywhere; the two p-value maps hold probabilities."""
        for name in (
            "fold_change",
            "fold_change_normalized",
            "log_fold_change",
            "t_statistic",
            "p_value",
            "p_value_adjusted",
            "log_odds",
        ):
            for key, value in getattr(self, name).items():
                if math.isnan(value) or math.isinf(value):
                    raise ValueError(f"{name} for {key} must be finite")
        for name in ("p_value", "p_value_adjusted"):
            for key, value in getattr(self, name).items():
                if not 0.0 <= value <= 1.0:
                    raise ValueError(f"{name} for {key} must lie in [0, 1]")
        return self


class MRNAGlobalFoldSummary(ModelStrict):
    """One row of a per-condition summary of global folds against the reference.

    Sun 2013 Table S2 gives, for each strain or treatment, the fold of the total
    level, the labeled level, their ratio, the degradation rate, the half-life and the
    synthesis rate against the reference, each with a standard deviation. These are
    properties of the whole contrast, not of a gene, and the per-gene tables do not
    carry the synthesis-rate or half-life fold at all, so the row is stored on the
    contrast record it summarizes (``MRNATurnoverContrastPhenotype``). ``condition`` and ``reference`` are the release's own labels.
    """

    condition: str = Field(description="the release's label of the sample, verbatim")
    reference: str = Field(description="the release's label of the reference, verbatim")
    theoretical_total_level_fold: float = Field(
        description="total-level fold computed from the measured synthesis and "
        "degradation rates (Sun 2013 'theoretical.TE.folds')"
    )
    total_level_fold: float = Field(description="measured total-level fold")
    total_level_fold_sd: float = Field(description="its standard deviation")
    labeled_level_fold: float = Field(description="measured labeled-level fold")
    labeled_level_fold_sd: float = Field(description="its standard deviation")
    labeled_to_total_ratio_fold: float = Field(
        description="fold of the labeled/total ratio"
    )
    labeled_to_total_ratio_fold_sd: float = Field(description="its standard deviation")
    degradation_rate_fold: float = Field(description="degradation-rate fold")
    degradation_rate_fold_sd: float = Field(description="its standard deviation")
    half_life_fold: float = Field(description="half-life fold")
    half_life_fold_sd: float = Field(description="its standard deviation")
    synthesis_rate_fold: float = Field(description="synthesis-rate fold")
    synthesis_rate_fold_sd: float = Field(description="its standard deviation")


class MRNATurnoverPhenotype(Phenotype, ModelStrict):
    """Per-mRNA turnover from metabolic RNA labeling: a degradation RATE per gene.

    The mRNA counterpart of ``ProteinTurnoverPhenotype`` and distinct from every
    expression leaf, which hold a STANDING level: a pulse of a nucleoside analog (4sU)
    marks the RNA made during the pulse, the labeled fraction is purified, and total
    and labeled RNA are each quantified, so one culture yields three per-gene vectors:
    the total level, the labeled (newly made) level, and the degradation rate
    estimated from the two. Two strains can hold the same total level through
    different synthesis and degradation, which is what the assay exists to resolve.
    The three are stored on one record because they are one measurement of one
    culture; ``mrna_degradation_rate`` is the primary label and ``total_level`` /
    ``labeled_level`` are its companions, the shape ``ProteinTurnoverPhenotype`` set.
    The label says mRNA because ``degradation_rate`` is the served protein leaf's
    label, and one label name must not mean two molecules.

    Keys are the gene identifiers the release prints, with the ragged-key honesty of
    the other dict-valued families: a gene the release gives no rate (``NA`` / ``NaN``)
    is not a key of ``mrna_degradation_rate`` while it stays a key of the levels.

    A published interval is stored as an interval (``*_lower`` / ``*_upper`` with
    ``confidence_level`` and ``interval_method``, the lossless triple of
    ``FluxPhenotype``), never inverted into a standard deviation. The stored center is
    NOT required to lie inside its interval: Sun 2013 prints a median beside an
    interval and 19,527 of its 1,361,045 intervals exclude their own median, which is
    stored as released.

    This leaf holds what was measured on ONE culture arm. A released
    sample-versus-reference statistic (a fold, a test, a call, a global fold summary)
    tests a difference between two arms and is filed on the sibling contrast leaf,
    ``MRNATurnoverContrastPhenotype``, as ``FitnessContrastPhenotype`` does for
    fitness.
    """

    graph_level: str = "node"
    label_name: str = "mrna_degradation_rate"
    label_statistic_name: str | None = None

    mrna_degradation_rate: dict[str, float] = Field(
        description="gene -> mRNA degradation rate, in rate_time_unit"
    )
    mrna_degradation_rate_lower: dict[str, float] | None = Field(
        default=None, description="gene -> lower bound of the published interval"
    )
    mrna_degradation_rate_upper: dict[str, float] | None = Field(
        default=None, description="gene -> upper bound of the published interval"
    )
    total_level: dict[str, float] | None = Field(
        default=None,
        description="gene -> total mRNA level on the release's absolute scale",
    )
    total_level_lower: dict[str, float] | None = Field(
        default=None, description="gene -> lower bound of the published interval"
    )
    total_level_upper: dict[str, float] | None = Field(
        default=None, description="gene -> upper bound of the published interval"
    )
    labeled_level: dict[str, float] | None = Field(
        default=None,
        description="gene -> level of the mRNA labeled during the pulse (newly made "
        "RNA), on the same scale as total_level",
    )
    labeled_level_lower: dict[str, float] | None = Field(
        default=None, description="gene -> lower bound of the published interval"
    )
    labeled_level_upper: dict[str, float] | None = Field(
        default=None, description="gene -> upper bound of the published interval"
    )
    confidence_level: float | None = Field(
        default=None,
        description="the level the bounds are stated at, as a fraction; None when no "
        "interval is stored, or a typed gap when the source does not say",
    )
    interval_method: str | None = Field(
        default=None,
        description="how the interval was produced; None when no interval is stored, "
        "or a typed gap when the source does not say",
    )
    measurement_type: str = Field(
        description="what the numbers are and how they were obtained, e.g. "
        "'cdta_4su_labeling_microarray_median_over_replicates'"
    )
    rate_time_unit: str | None = Field(
        default=None,
        description="the time unit of mrna_degradation_rate, e.g. 'per_minute'; None only "
        "with a typed gap when the source does not state it",
    )
    labeling_time_minutes: float | None = Field(
        default=None,
        description="length of the labeling pulse in minutes; None only with a typed "
        "gap",
    )
    n_replicates: int = Field(
        description="independent cultures behind this record's values (a record-level "
        "count; the release does not resolve it per gene)"
    )
    replicate_id: str | None = Field(
        default=None,
        description="which ONE replicate measurement this record is, when the release "
        "is per replicate; None on a record that states an aggregate over replicates",
    )

    @model_validator(mode="after")
    def validate_mrna_turnover(self) -> "MRNATurnoverPhenotype":
        """Non-empty finite rates, ordered bounds, and gaps where a value is absent."""
        if not self.mrna_degradation_rate:
            raise ValueError("mrna_degradation_rate cannot be empty")
        if self.n_replicates < 1:
            raise ValueError("n_replicates must be >= 1")
        has_bounds = False
        for name in ("mrna_degradation_rate", "total_level", "labeled_level"):
            center = getattr(self, name)
            lower = getattr(self, f"{name}_lower")
            upper = getattr(self, f"{name}_upper")
            if center is None:
                if lower is not None or upper is not None:
                    raise ValueError(f"{name} bounds are stored without {name}")
                continue
            for key, value in center.items():
                if math.isnan(value) or math.isinf(value) or value < 0:
                    raise ValueError(
                        f"{name} for {key} must be finite and non-negative"
                    )
            if (lower is None) != (upper is None):
                raise ValueError(f"{name} needs both bounds or neither")
            if lower is None or upper is None:
                continue
            has_bounds = True
            if set(lower) != set(upper):
                raise ValueError(f"{name}_lower and {name}_upper keys differ")
            for key, low in lower.items():
                high = upper[key]
                if math.isnan(low) or math.isnan(high) or low > high:
                    raise ValueError(f"{name} bounds for {key} are not ordered")
        gapped = self.gapped_fields()
        for name in ("confidence_level", "interval_method"):
            value = getattr(self, name)
            if has_bounds and value is None and name not in gapped:
                raise ValueError(
                    f"an interval states its {name}: set it or carry a ProvenanceGap"
                )
            if not has_bounds and value is not None:
                raise ValueError(f"{name} describes stored bounds; none are stored")
        if self.confidence_level is not None and not 0.0 < self.confidence_level < 1.0:
            raise ValueError(
                f"confidence_level is a fraction in (0, 1), got {self.confidence_level}"
            )
        for name in ("rate_time_unit", "labeling_time_minutes"):
            if getattr(self, name) is None and name not in gapped:
                raise ValueError(f"{name} is set or carries a ProvenanceGap")
        if self.labeling_time_minutes is not None and self.labeling_time_minutes <= 0:
            raise ValueError("labeling_time_minutes must be positive")
        return self


class MRNATurnoverContrastPhenotype(Phenotype, ModelStrict):
    """The released statistics of an mRNA-turnover contrast between two culture arms.

    Sun 2013 releases, for every comparison of a sample with its reference and for
    each of three per-gene quantities (total level, labeled level, degradation rate),
    a fold, a normalized fold, a log fold change, a test statistic, its p-value, the
    adjusted p-value, a log-odds and a call, plus one row of global folds per
    comparison. Each of these states a DIFFERENCE between two arms, so none is a
    property of either arm's culture; filing them on ``MRNATurnoverPhenotype`` would
    misfile a statistic on one of its two arms, the rule ``FitnessContrastPhenotype``
    set for fitness. The per-arm levels and rates stay on ``MRNATurnoverPhenotype``;
    this leaf holds only what the release states about the contrast.

    A separate leaf from ``FitnessContrastPhenotype`` because the measurement and the
    shape differ: that leaf is one scalar test of one gene's fitness per record with a
    required q-value, while this is three per-gene maps of a transcriptome-wide
    contrast of one strain or treatment, with a fold, a log-odds and a call that leaf
    has no field for, and no q-value.

    The record's ``environment`` and ``genotype`` are the sample arm and its
    reference's ``environment_reference`` the reference arm. ``contrast_label`` is the
    source's own name for the comparison, verbatim. Each ``*_contrast`` block is
    value-or-gap: the reference of a contrast tests nothing, so its blocks are typed
    gaps, never invented null-test values. ``test_name`` and
    ``p_value_adjustment_method`` (the name the served leaves use,
    ``ProteinFoldChangePhenotype`` and ``EnvironmentResponsePhenotype``) are stated or
    carried as typed gaps whenever a block is stored.
    """

    graph_level: str = "node"
    label_name: str = "mrna_degradation_rate_contrast"
    label_statistic_name: str | None = None

    measurement_type: str = Field(
        description="what was compared and how, e.g. "
        "'cdta_4su_labeling_microarray_sample_vs_reference_contrast'"
    )
    contrast_label: str = Field(
        description="the source's own label for the comparison, verbatim"
    )
    test_name: str | None = Field(
        default=None,
        description="the test the source names, verbatim; None only with a typed gap "
        "when a contrast block is stored and the source does not name its test",
    )
    mrna_degradation_rate_contrast: MRNAContrastStatistics | None = Field(
        description="released contrast statistics of the mRNA degradation rate. None "
        "ONLY with a ProvenanceGap"
    )
    total_level_contrast: MRNAContrastStatistics | None = Field(
        description="released contrast statistics of the total mRNA level. None ONLY "
        "with a ProvenanceGap"
    )
    labeled_level_contrast: MRNAContrastStatistics | None = Field(
        description="released contrast statistics of the labeled (newly made) mRNA "
        "level. None ONLY with a ProvenanceGap"
    )
    p_value_adjustment_method: str | None = Field(
        default=None,
        description="the multiple-testing correction behind every block's "
        "p_value_adjusted, e.g. 'benjamini_hochberg' (the same vocabulary as "
        "ProteinFoldChangePhenotype.p_value_adjustment_method). Set or carried as a "
        "typed gap whenever a block is stored, and forbidden otherwise",
    )
    global_fold_summary: MRNAGlobalFoldSummary | None = Field(
        default=None,
        description="the release's per-condition summary of global folds for this "
        "contrast; None when it publishes none or on a reference phenotype",
    )
    n_replicates_condition: int | None = Field(
        default=None,
        description="independent cultures of the sample arm the contrast is over",
    )
    n_replicates_reference: int | None = Field(
        default=None,
        description="independent cultures of the reference arm the contrast is over",
    )

    @model_validator(mode="after")
    def validate_mrna_turnover_contrast(self) -> "MRNATurnoverContrastPhenotype":
        """Value-or-gap blocks, a named or gapped test and correction, real counts."""
        blocks = (
            "mrna_degradation_rate_contrast",
            "total_level_contrast",
            "labeled_level_contrast",
        )
        _require_value_or_gap(self, blocks)
        stored = any(getattr(self, name) is not None for name in blocks)
        gapped = self.gapped_fields()
        for name in ("test_name", "p_value_adjustment_method"):
            value = getattr(self, name)
            if stored and value is None and name not in gapped:
                raise ValueError(
                    f"a stored contrast states its {name}: set it or carry a "
                    "ProvenanceGap"
                )
            if not stored and value is not None:
                raise ValueError(f"{name} describes stored contrast blocks; none are")
        if not stored and self.global_fold_summary is not None:
            raise ValueError("global_fold_summary summarizes a stored contrast")
        for name in ("n_replicates_condition", "n_replicates_reference"):
            count = getattr(self, name)
            if count is not None and count < 1:
                raise ValueError(f"{name} must be a positive integer, got {count}")
        for name in ("measurement_type", "contrast_label"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} cannot be blank")
        return self


# --- end #1323 ------------------------------------------------------------------ #


# --- begin #1519: per-gene read density in RPKM, one leaf per library ----------- #
def _check_rpkm(field: str, values: dict[str, float]) -> None:
    """A released RPKM vector is non-empty, finite and non-negative."""
    if not values:
        raise ValueError(f"{field} cannot be empty")
    for key, value in values.items():
        if math.isnan(value) or math.isinf(value) or value < 0:
            raise ValueError(f"{field} for {key} must be finite and non-negative")


class RibosomeProfilingPhenotype(Phenotype, ModelStrict):
    """Abstract parent of every ribosome-profiling footprint release.

    The physical measurement is the sequencing of mRNA fragments that a translating
    ribosome shielded from nuclease digestion (ribosome-protected fragments, RPFs),
    so each value a release carries counts ribosomes on a gene's mRNAs. The leaves
    are siblings by RELEASED QUANTITY, the arrangement of
    ``TwoChannelMicroarrayExpressionPhenotype`` (owner ruling, 2026-12-07):

    - ``RibosomeFootprintPhenotype``: the footprint density a release prints as RPKM
      (Weinberg 2016);
    - a footprint COUNT leaf for a release that prints integer reads per gene belongs
      here as a sibling (McManus 2014, pull request #1389), not as a field on the
      RPKM leaf: a count becomes an RPKM only with the ORF length and the library's
      mapped-read total, which a count table does not carry.

    The matched mRNA library of a ribosome-profiling experiment is NOT a leaf of this
    parent: it sequences the transcript pool, not ribosome-bound fragments, so it is
    an RNA-seq leaf (``RNASeqRPKMExpressionPhenotype`` for an RPKM release).

    Never instantiated: a record is always one of the leaves, because what was
    released decides which fields exist. The parent declares no field of its own, so
    ``Phenotype.validate_label_fields`` refuses any ``label_name`` it is given; the
    empty ``__annotations__`` below pins that lookup to this class (the reason is in
    ``TwoChannelMicroarrayExpressionPhenotype``'s docstring).
    """

    __annotations__ = {}  # its OWN (empty) annotations; see the class docstring


class RibosomeFootprintPhenotype(RibosomeProfilingPhenotype, ModelStrict):
    """Per-gene ribosome-protected-fragment (RPF) density, released as RPKM.

    The RPKM leaf of ``RibosomeProfilingPhenotype``: the value counts ribosomes on a
    gene's mRNAs, normalized by ORF length and library depth as the release prints
    it. It is its own leaf rather than a field on a neighbor:

    - not a ``ProteinSynthesisRatePhenotype``: a synthesis rate (Li 2014, molecules per
      generation) is the footprint density AFTER the authors scaled it by a total
      protein mass and a doubling time; a release that stops at the density states no
      rate, and that conversion needs numbers the density does not carry;
    - not an RNA-seq expression leaf: the library is ribosome-bound fragments, not the
      transcript pool, and the ratio of the two (translation efficiency) is the
      quantity a consumer derives, so the two must stay separate labels.

    ``footprint_rpkm`` is the released value, reads per kilobase of ORF per million
    mapped reads, keyed by the gene name the release prints and ragged like every
    dict-valued family: a gene the release does not list is not a key, and a gene the
    release lists at 0 is stored as 0. Translation efficiency and initiation
    efficiency are DERIVED from this leaf and an mRNA abundance and are never stored.
    """

    graph_level: str = "node"
    label_name: str = "footprint_rpkm"
    label_statistic_name: str | None = None

    footprint_rpkm: dict[str, float] = Field(
        description="gene name as released -> ribosome-protected-fragment density in "
        "reads per kilobase per million mapped reads (RPKM); non-negative",
        repr=False,
    )
    measurement_type: str = Field(
        default="ribosome_profiling_rpf_rpkm",
        description="assay and normalization tag, e.g. 'ribosome_profiling_rpf_rpkm'",
    )
    replicate_id: str | None = Field(
        default=None,
        description="which ONE replicate library this record is, when the release is "
        "per replicate: the source's own label where it prints one, otherwise the "
        "replicate's position in the release. None on a record that states an "
        "aggregate or the only library of its condition.",
    )

    @model_validator(mode="after")
    def validate_footprint_rpkm(self) -> "RibosomeFootprintPhenotype":
        """Non-empty, finite, non-negative densities and a stated assay tag."""
        _check_rpkm("footprint_rpkm", self.footprint_rpkm)
        if not self.measurement_type.strip():
            raise ValueError("measurement_type cannot be empty")
        return self


class RNASeqRPKMExpressionPhenotype(Phenotype, ModelStrict):
    """RNA-seq per-gene mRNA abundance released as RPKM, with no TPM and no counts.

    The same technology as ``RNASeqExpressionPhenotype`` and a sibling of it, diverging
    in the released unit: a release with no TPM is stored in the unit it releases and
    converted at model time (owner ruling, 2026-12-07). RNA-seq is to become a parent
    with one leaf per released unit, as ``TwoChannelMicroarrayExpressionPhenotype`` is
    for arrays; the served TPM leaf is not re-parented by the change that adds this
    class. This leaf declares every field it has and inherits none from a sibling, so
    placing it under that parent later changes its base class and nothing a stored
    record serializes. That leaf's required label is ``expression_tpm``; a release
    that prints RPKM only (Weinberg 2016, GEO GSE75897) cannot fill it without a
    conversion the authors did not make, and storing RPKM under a field named TPM
    would misstate the unit. RPKM and TPM differ per sample by one scale factor over
    the genes quantified, so the conversion is explicit and belongs to the consumer:
    ``tpm[g] = 1e6 * rpkm[g] / sum(rpkm.values())`` over the released gene set.

    ``rna_selection`` states how mRNA was enriched before the library was made (total
    RNA, poly(A) selection, an rRNA-depletion kit), because the paper that motivates
    this leaf shows the choice biases the abundance, so two libraries of one culture
    that differ only in it are different measurements. Keyed by the gene name the
    release prints; a gene the release does not list is not a key, and a released 0 is
    stored as 0.
    """

    graph_level: str = "node"
    label_name: str = "expression_rpkm"
    label_statistic_name: str | None = None

    expression_rpkm: dict[str, float] = Field(
        description="gene name as released -> mRNA abundance in reads per kilobase "
        "per million mapped reads (RPKM); non-negative",
        repr=False,
    )
    rna_selection: str = Field(
        description="how mRNA was enriched before library preparation, as the source "
        "names it, e.g. 'total_rna_unselected', 'poly_a_selected', 'rrna_depleted'"
    )
    measurement_type: str = Field(
        default="rnaseq_rpkm",
        description="assay and normalization tag, e.g. 'rnaseq_rpkm'",
    )
    replicate_id: str | None = Field(
        default=None,
        description="which ONE replicate library this record is, when the release is "
        "per replicate: the source's own label where it prints one, otherwise the "
        "replicate's position in the release. None on a record that states an "
        "aggregate or the only library of its condition.",
    )

    @model_validator(mode="after")
    def validate_expression_rpkm(self) -> "RNASeqRPKMExpressionPhenotype":
        """Non-empty, finite, non-negative abundances and stated selection and assay."""
        _check_rpkm("expression_rpkm", self.expression_rpkm)
        if not self.rna_selection.strip():
            raise ValueError("rna_selection cannot be empty")
        if not self.measurement_type.strip():
            raise ValueError("measurement_type cannot be empty")
        return self


# --- end #1519 ------------------------------------------------------------------ #


class FluxPhenotype(Phenotype, ModelStrict):
    """Per-reaction net metabolic flux, with the confidence interval of the fit.

    A flux map is not a measurement of one reaction at a time: it is a FIT of a whole
    reaction network to labeling data, so the interval is a property of that fit and is
    stored as an interval rather than as a scalar statistic. ``label_statistic_name`` is
    therefore ``None`` -- a two-sided confidence bound is not a single number, and naming
    one of the two bounds as "the" statistic would misreport it.

    ``net_flux`` is SIGNED: a net flux through a reversible reaction can run either way,
    and the sign is the direction, so nothing here is clamped. Keys are the source's own
    reaction identifiers; ``target_reaction_ids`` maps them to a constraint-based model's
    reaction ids where that mapping is settled, and is ``None`` until it is -- the data is
    captured, the modeling choice deferred.
    """

    graph_level: str = "metabolism"
    label_name: str = "net_flux"
    label_statistic_name: str | None = None

    # ----------------------------------------------------------------------- #
    # ADDITIVE (#800, Li 2021): ``net_flux`` admits a typed ProvenanceGap, so a
    # reference whose flux map the release does not carry (Li 2021 names its
    # control strain's map in the text and figure but releases none) is a typed
    # absence rather than a reason to refuse the three released maps. The field
    # stays required on every record that has a map: None ONLY with the gap.
    # ----------------------------------------------------------------------- #
    net_flux: dict[str, float] | None = Field(
        description="reaction id -> signed net flux in measurement_type's unit. None "
        "ONLY with a ProvenanceGap on 'net_flux' (a map the source names but does not "
        "release, e.g. a control strain's)"
    )
    net_flux_lower: dict[str, float] | None = Field(
        default=None,
        description="reaction id -> lower confidence bound of the fitted flux",
    )
    net_flux_upper: dict[str, float] | None = Field(
        default=None,
        description="reaction id -> upper confidence bound of the fitted flux",
    )
    # ----------------------------------------------------------------------- #
    # ADDITIVE (Czajka 2022): the per-reaction STANDARD ERROR a 13C-MFA fit
    # releases BESIDE its confidence interval. INCA (and 13CFLUX-family tools)
    # report, per reaction, a linearized standard error alongside the chi-square
    # scan bounds; the two are different quantities (the SE is unbounded where a
    # flux is unidentifiable, e.g. Czajka's CO2_unlabeled SE of 220190 against a
    # [-168, -124] interval), so neither is derivable from the other. Stored
    # verbatim on the release's own scale, keyed on the stored net_flux ids, and
    # NOT validated to agree with the bounds, so no released row is refused. None
    # when the release carries no SE column (Li 2021, Ishii 2007) and on a gapped
    # map.
    # ----------------------------------------------------------------------- #
    net_flux_se: dict[str, float] | None = Field(
        default=None,
        description="reaction id -> released standard error of the fitted flux, "
        "verbatim on the source's scale; None when the release carries no SE column",
    )
    confidence_level: float | None = Field(
        default=None,
        description="the level the bounds are stated at, as a fraction (e.g. 0.95); "
        "None when the source does not say, which is then a typed gap",
    )
    measurement_type: str = Field(
        description="what the numbers are, including the unit, e.g. "
        "'c13_mfa_net_flux_mmol_per_gdcw_per_h'"
    )
    n_samples: int | None = Field(
        default=None,
        description="independent labeling experiments the fit is over (one fit, so this "
        "is a scalar, not a per-reaction count)",
    )
    sample_unit: SampleUnit | None = Field(
        default=None, description="what one sample in n_samples is"
    )
    target_reaction_ids: dict[str, str] | None = Field(
        default=None,
        description="reaction key -> constraint-based-model reaction id for CBM linkage; "
        "None until that mapping is decided",
    )
    # ----------------------------------------------------------------------- #
    # ADDITIVE (#800, Li 2021): the EXCHANGE fluxes a 13C-MFA fit releases beside
    # its net fluxes. A reversible reaction has a net flux (forward minus
    # backward, above) and an exchange flux (how much it runs both ways), and a
    # labeling fit identifies both; 13CFLUX-family tools release the exchange on
    # their own compactified scale. Stored verbatim keyed by the release's own
    # exchange ids (Li 2021: ``vAco.x``), never converted, and NOT validated to
    # lie between their bounds, so no released row is refused.
    # ----------------------------------------------------------------------- #
    exchange_flux: dict[str, float] | None = Field(
        default=None,
        description="exchange id -> the fitted exchange flux of a reversible reaction, "
        "verbatim on the scale the source releases it; None when the source releases "
        "none",
    )
    exchange_flux_lower: dict[str, float] | None = Field(
        default=None,
        description="exchange id -> lower confidence bound of the exchange flux, at "
        "confidence_level, verbatim",
    )
    exchange_flux_upper: dict[str, float] | None = Field(
        default=None,
        description="exchange id -> upper confidence bound of the exchange flux, at "
        "confidence_level, verbatim",
    )
    replicate_id: str | None = Field(
        default=None,
        description="which ONE replicate measurement this record is, when the release is "
        "per replicate and the record stores that replicate's own value rather than an "
        "aggregate: the source's own replicate label where it prints one, otherwise "
        "the replicate's position in the release. It joins the phenotype node id, "
        "so replicates of one (strain, condition) stay distinct records even when two "
        "of them carry the same value. None on a record that states an aggregate over "
        "replicates, which is what ``phenotype_reference`` summaries and aggregate-only "
        "releases carry.",
    )

    @model_validator(mode="after")
    def validate_flux(self) -> "FluxPhenotype":
        """Non-empty fluxes, finite values, bounds that key on and bracket the flux."""
        # --- begin #800: a gapped map carries no values and no bounds ----------- #
        if self.net_flux is None:
            if "net_flux" not in self.gapped_fields():
                raise ValueError(
                    "net_flux is None without a ProvenanceGap on 'net_flux' (an "
                    "absent map is a typed gap, never a silent None)"
                )
            for name in (
                "net_flux_lower",
                "net_flux_upper",
                "net_flux_se",
                "exchange_flux",
                "exchange_flux_lower",
                "exchange_flux_upper",
            ):
                if getattr(self, name) is not None:
                    raise ValueError(f"{name} is set on a gapped net_flux map")
            return self
        self._validate_exchange()
        # --- end #800 ------------------------------------------------------------ #
        if not self.net_flux:
            raise ValueError("net_flux cannot be empty")
        for key, value in self.net_flux.items():
            if math.isnan(value) or math.isinf(value):
                raise ValueError(f"net_flux for {key} must be finite")
        for name in ("net_flux_lower", "net_flux_upper", "net_flux_se"):
            mapping = getattr(self, name)
            if mapping is None:
                continue
            for key, value in mapping.items():
                if key not in self.net_flux:
                    raise ValueError(f"{name} key {key} not in net_flux")
                if math.isnan(value) or math.isinf(value):
                    raise ValueError(f"{name} for {key} must be finite")
        if self.net_flux_lower is not None and self.net_flux_upper is not None:
            for key in set(self.net_flux_lower) & set(self.net_flux_upper):
                if self.net_flux_lower[key] > self.net_flux_upper[key]:
                    raise ValueError(
                        f"net_flux bounds for {key} are inverted: "
                        f"{self.net_flux_lower[key]} > {self.net_flux_upper[key]}"
                    )
        for key, lower in (self.net_flux_lower or {}).items():
            if lower > self.net_flux[key]:
                raise ValueError(
                    f"net_flux_lower for {key} exceeds the fitted flux "
                    f"({lower} > {self.net_flux[key]})"
                )
        for key, upper in (self.net_flux_upper or {}).items():
            if upper < self.net_flux[key]:
                raise ValueError(
                    f"net_flux_upper for {key} is below the fitted flux "
                    f"({upper} < {self.net_flux[key]})"
                )
        if self.confidence_level is not None and not 0.0 < self.confidence_level < 1.0:
            raise ValueError(
                f"confidence_level is a fraction in (0, 1), got {self.confidence_level}"
            )
        if self.n_samples is not None and self.n_samples < 1:
            raise ValueError(
                f"n_samples must be a positive integer, got {self.n_samples}"
            )
        return self

    # --- begin #800 ------------------------------------------------------------- #
    def _validate_exchange(self) -> None:
        """Finite exchange values; bounds key on stored exchange ids (no bracketing)."""
        exchange = self.exchange_flux
        for name in ("exchange_flux", "exchange_flux_lower", "exchange_flux_upper"):
            mapping = getattr(self, name)
            if mapping is None:
                continue
            if name != "exchange_flux" and exchange is None:
                raise ValueError(f"{name} is set without exchange_flux")
            for key, value in mapping.items():
                if not math.isfinite(value):
                    raise ValueError(f"{name} for {key} must be finite")
                if exchange is not None and key not in exchange:
                    raise ValueError(f"{name} key {key} not in exchange_flux")

    # --- end #800 --------------------------------------------------------------- #


class ReporterReadout(StrEnum):
    """HOW a transcriptional reporter's output was physically read.

    The counterpart of ``AssayType`` for a reporter-fusion readout: the number is a
    signal from a reporter gene, and what instrument produced it decides what the
    number can be compared with. A plate-reader intensity is a well average over a
    whole population; a flow-cytometry intensity is a per-cell distribution the source
    summarized; an enzymatic activity is a rate, not an intensity. Mixing them silently
    would compare a population average with a single-cell summary.

    - ``plate_reader_fluorescence``: well fluorescence read by a microplate reader.
    - ``flow_cytometry_fluorescence``: per-cell fluorescence summarized by the source.
    - ``microscopy_fluorescence``: fluorescence quantified from images.
    - ``luminescence``: a luciferase or other light-emitting reporter.
    - ``enzymatic_activity``: a reporter enzyme's activity (e.g. Miller units).
    - ``sort_seq_fluorescence``: fluorescence read by sorting a POOLED library into
      expression bins and sequencing each bin, so a sequence's level is estimated from
      its read distribution over the bins rather than read off one well or one cell
      (a sort-seq / massively parallel reporter assay; Vaishnav 2022, de Boer 2020).
      Added for #991: the four instrument members above all return a reading per well
      or per cell, which a pooled assay never produces, so a sort-seq estimate stored
      under one of them would claim a sample unit it does not have.
    """

    plate_reader_fluorescence = "plate_reader_fluorescence"
    flow_cytometry_fluorescence = "flow_cytometry_fluorescence"
    microscopy_fluorescence = "microscopy_fluorescence"
    luminescence = "luminescence"
    enzymatic_activity = "enzymatic_activity"
    sort_seq_fluorescence = "sort_seq_fluorescence"  # ADDITIVE (#991)


class PromoterActivityPhenotype(Phenotype, ModelStrict):
    """Transcription from ONE promoter, read as the signal of a reporter fused to it.

    For transcriptional-reporter libraries (Zaslaver-style promoter-GFP collections,
    luciferase or lacZ fusion panels): the strain carries a reporter whose expression is
    driven by one promoter, and the measured number is that reporter's signal. The
    measured entity is the PROMOTER, not the reporter gene and not the strain's fitness,
    which is why this is its own family:

    - ``FitnessPhenotype`` and ``EnvironmentResponsePhenotype`` are growth readouts.
      ``EnvironmentResponsePhenotype`` additionally requires an environmental edit on
      every record (its verifier's ``environment_perturbed`` rule), so it cannot carry
      the untreated arm of a reporter time course, which is half of what such a screen
      releases.
    - the three expression families (``MicroarrayExpressionPhenotype``,
      ``RNASeqExpressionPhenotype``, ``PseudobulkExpressionPhenotype``) are genome-wide
      dicts of one strain's transcriptome. A reporter library inverts that: one promoter
      per strain, measured in many strains, and the reporter is a proxy for the
      promoter's transcription rather than a count of the native transcript.

    ``promoter_activity`` is the signal AS RELEASED, in ``activity_units``: an absolute
    intensity when the source released one, a normalized or background-subtracted value
    when the source released that, and nothing is converted here. A ratio against a
    control arm is NOT stored, because it is a function of two stored records (the
    treated and the control reading of the same promoter at the same time) and storing it
    beside them would store one measurement twice.

    ``promoter_name`` is the source's own label for the promoter, verbatim.
    ``promoter_gene`` is the gene identifier that label resolves to in the record's
    pinned assembly, which is what joins the record to a gene node; it is ``None`` when
    the label names no single gene, never a guess. ``well_id`` carries the source's own
    plate/well (or tube) identifier: a library routinely holds one promoter in several
    wells, and without it two independent readings of one promoter under one condition
    would collide into a single L1 identity instead of standing as two measurements.

    The uncertainty ontology mirrors ``FitnessPhenotype``: ``promoter_activity_se`` is
    the DERIVED, ML-facing SE, auto-filled from the source-reported uncertainty and its
    type via ``derive_se``.
    """

    graph_level: str = "node"
    label_name: str = "promoter_activity"
    label_statistic_name: str | None = "promoter_activity_se"

    promoter_activity: float = Field(
        description="the reporter signal as released, in activity_units"
    )
    promoter_activity_se: float | None = Field(
        default=None,
        description="standard error of the signal (primary uncertainty statistic)",
    )
    promoter_activity_uncertainty: float | None = Field(
        default=None,
        description="source-reported uncertainty number, verbatim (meaning given by "
        "promoter_activity_uncertainty_type)",
    )
    promoter_activity_uncertainty_type: UncertaintyType | None = Field(
        default=None,
        description="what promoter_activity_uncertainty IS (sample_sd, ...)",
    )
    n_samples: int | None = Field(
        default=None,
        description="number of independent replicate measurements of the signal",
    )
    sample_unit: SampleUnit | None = Field(
        default=None,
        description="what one sample in n_samples is (biological_replicate, ...)",
    )
    promoter_name: str = Field(
        description="the source's own label for the measured promoter, verbatim"
    )
    promoter_gene: str | None = Field(
        default=None,
        description="the gene identifier the promoter label resolves to in the pinned "
        "assembly (the join key to a gene node); None when the label names no single "
        "gene, never a guess",
    )
    readout: ReporterReadout = Field(
        description="HOW the reporter signal was read (plate reader, cytometer, ...)"
    )
    reporter_gene: str = Field(
        description="the reporter the promoter drives, verbatim (e.g. 'gfpmut2')"
    )
    activity_units: str = Field(
        description="human-readable definition and units of the signal, including "
        "whether it is background-subtracted or normalized"
    )
    well_id: str = Field(
        description="the source's own plate/well (or tube) identifier of this reading, "
        "which is what keeps two wells of one promoter label L1-distinct"
    )

    @field_validator("promoter_activity")
    def validate_activity(cls, v: float) -> float:
        """Reject a non-finite signal (NaN or infinity is not a measurement)."""
        if not math.isfinite(v):
            raise ValueError(f"promoter_activity must be finite, got {v}")
        return v

    @field_validator("n_samples")
    def validate_n_samples(cls, v: int | None) -> int | None:
        """n_samples is a positive integer or None."""
        if v is not None and (not isinstance(v, int) or v < 1):
            raise ValueError(f"n_samples must be a positive integer or None, got: {v}")
        return v

    @model_validator(mode="before")
    @classmethod
    def _fill_activity_se(cls, data: Any) -> Any:
        """Derive the ML-facing SE from the reported uncertainty (frozen -> fill first)."""
        if not isinstance(data, dict):
            return data
        unc = data.get("promoter_activity_uncertainty")
        typ = data.get("promoter_activity_uncertainty_type")
        if unc is None or typ is None or data.get("promoter_activity_se") is not None:
            return data
        typ = UncertaintyType(typ)
        n = data.get("n_samples")
        if typ in (UncertaintyType.sample_sd, UncertaintyType.variance) and n is None:
            return data
        data["promoter_activity_se"] = derive_se(unc, typ, n)
        return data

    @model_validator(mode="after")
    def _check(self) -> "PromoterActivityPhenotype":
        """Enforce the uncertainty invariant and non-empty identifiers."""
        if not self.promoter_name.strip():
            raise ValueError("promoter_name cannot be empty")
        if not self.well_id.strip():
            raise ValueError("well_id cannot be empty")
        if not self.reporter_gene.strip():
            raise ValueError("reporter_gene cannot be empty")
        if not self.activity_units.strip():
            raise ValueError("activity_units cannot be empty")
        unc, typ = (
            self.promoter_activity_uncertainty,
            self.promoter_activity_uncertainty_type,
        )
        if (unc is None) != (typ is None):
            raise ValueError(
                "promoter_activity_uncertainty and its type must both be set or both "
                "be None (no unlabelled uncertainty)"
            )
        if typ in (UncertaintyType.sample_sd, UncertaintyType.variance) and (
            self.n_samples is None or self.sample_unit is None
        ):
            raise ValueError(f"n_samples and sample_unit are required for {typ}")
        return self


# --------------------------------------------------------------------------- #
# Experiment families first landed for bacteria (plan 3b, 3c), host-neutral since the
# ontology unification (P2).
#
# Until P2 every reference below narrowed ``genome_reference`` to an
# ``AssemblyReferenceGenome`` subclass, because pydantic v2 serializes a field by its
# DECLARED type and the assembly pin lived on that subclass; the same defect forced a
# cloned ``Bacterial*`` pair beside every general family whose phenotype bacteria
# reused. The pin now lives on ``ReferenceGenome`` itself and the base slot is
# ``ReferenceGenome | StrainReferenceGenome``, so a family is one pair for every host,
# and a fitness measurement on BW25113 is a ``FitnessExperiment`` like one on BY4741.
#
# ``environment`` stays the shared ``Environment`` everywhere except the product-titer
# pair, so the cross-dataset medium-level aggregate still forms across hosts. The
# product-titer pair declares
# ``CultureEnvironment`` (the same narrowing the chemogenomic family makes) because a
# titer cannot be read without its vessel: the fermentation format is part of what was
# measured, and a ``CultureEnvironment`` in an ``Environment``-typed slot dumps without
# ``culture_format``. ``media`` is the same field holding the same ``Media``, and a
# culture environment that states no protocol has the plain environment's identity, so
# the aggregate is unchanged.
# --------------------------------------------------------------------------- #
class ProductTiterExperimentReference(ExperimentReference, ModelStrict):
    """Reference (parent-strain) context for a product-titer experiment."""

    experiment_reference_type: str = "product_titer"
    # Narrowed: the control culture states its vessel, as the experiment does.
    environment_reference: CultureEnvironment
    phenotype_reference: ProductTiterPhenotype


class ProductTiterExperiment(Experiment, ModelStrict):
    """Experiment measuring how much product a strain made."""

    experiment_type: str = "product_titer"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    environment: CultureEnvironment  # narrowed: a titer is read with its vessel
    phenotype: ProductTiterPhenotype


class SpecificProductivityUnit(StrEnum):
    """How a biomass-specific product formation rate was expressed.

    Distinct from ``ProductivityUnit``, which is VOLUMETRIC (product per culture volume
    per time). A specific productivity normalizes by biomass (dry cell weight), so it
    carries a per-gDCW unit and cannot reuse the volumetric enum. Add values as datasets
    need them.
    """

    ug_per_gdcw_per_h = "ug/gDCW/h"
    # MOLAR biomass-specific rate (Fong 2005 lactate secretion rate): the same physical
    # quantity ``ug_per_gdcw_per_h`` holds (product formed per dry cell weight per hour),
    # expressed on a molar rather than a mass basis. A source that reports mmol of
    # product (Fong 2005 reports mmol/g-DW.h) cannot be stored under the mass unit
    # without a molar-mass conversion, which would alter a released value, so the unit is
    # added rather than the number converted.
    mmol_per_gdcw_per_h = "mmol/gDCW/h"


class SpecificProductivityPhenotype(Phenotype, ModelStrict):
    """Biomass-specific product formation rate: product mass per dry cell weight per time.

    The phenotype of a sequence-expression-activity map for a heterologous biosynthesis
    pathway (Farasat 2014's neurosporene map). The measured quantity is a SPECIFIC
    productivity -- product mass normalized by dry cell weight and divided by the
    induction time -- a different physical quantity from a titer (a concentration,
    ``ProductTiterPhenotype``) and from a volumetric productivity (product per culture
    volume per time, ``ProductTiterPhenotype.productivity``). It is placed by the
    physical measurement rather than by reusing the volumetric field, whose unit enum
    and docstring are volumetric. The product is a typed ``Compound``, NOT a free-text
    name, so a specific productivity joins the same compound entity every other record
    about that molecule uses.

    The uncertainty ontology is ``FitnessPhenotype``'s and ``ProductTiterPhenotype``'s:
    the source-reported number in ``specific_productivity_uncertainty`` with its
    ``specific_productivity_uncertainty_type``, the replicate design in ``n_samples`` +
    ``sample_unit``, and the DERIVED standard error in ``specific_productivity_se``
    (auto-filled through ``derive_se``). ``specific_productivity`` ADMITS ``None``
    without being optional (the ``ProductTiterPhenotype.titer`` contract): a reference
    whose baseline rate the source never released carries ``None`` beside a
    ``ProvenanceGap`` naming it, and ``_check`` refuses a ``None`` that no gap declares.
    """

    graph_level: str = "global"
    label_name: str = "specific_productivity"
    label_statistic_name: str = "specific_productivity_se"

    product: Compound = Field(
        description="typed chemical identity of the product measured (InChIKey / ChEBI "
        "when sourced), the join key onto the shared compound layer"
    )
    specific_productivity: float | None = Field(
        description="measured biomass-specific productivity in "
        "``specific_productivity_unit``. REQUIRED to be stated: there is no default, so "
        "every record passes it explicitly. ``None`` is admitted ONLY with a "
        "``ProvenanceGap`` naming 'specific_productivity' -- a reference whose baseline "
        "rate the source never released"
    )
    specific_productivity_unit: SpecificProductivityUnit = Field(
        description="typed unit of the specific productivity, e.g. 'ug/gDCW/h'"
    )
    specific_productivity_se: float | None = Field(
        default=None, description="DERIVED standard error of the specific productivity"
    )
    specific_productivity_uncertainty: float | None = Field(
        default=None,
        description="source-reported uncertainty number, verbatim (its meaning is given "
        "by specific_productivity_uncertainty_type)",
    )
    specific_productivity_uncertainty_type: UncertaintyType | None = Field(
        default=None,
        description="what specific_productivity_uncertainty IS (sample_sd, ...)",
    )
    n_samples: int | None = Field(
        default=None,
        description="number of independent replicate cultures the rate is over",
    )
    sample_unit: SampleUnit | None = Field(
        default=None,
        description="what one sample in n_samples is (biological_replicate, ...)",
    )
    replicate_id: str | None = Field(
        default=None,
        description="which ONE replicate culture this record is, when the release is "
        "per replicate; None on a record that states an aggregate over replicates, "
        "which is what ``phenotype_reference`` summaries and aggregate-only releases "
        "carry",
    )
    quantification_method: str | None = Field(
        default=None,
        description="how the product was quantified, verbatim (e.g. 'hot acetone "
        "extraction and spectrophotometry'); None when the source does not state it",
    )

    @field_validator("specific_productivity", mode="after")
    @classmethod
    def validate_specific_productivity(cls, v: float | None) -> float | None:
        """A rate is a measured amount: finite and non-negative, or a typed absence."""
        if v is None:
            return v
        if math.isnan(v) or math.isinf(v):
            raise ValueError("specific_productivity must be a finite number")
        if v < 0:
            raise ValueError(f"specific_productivity must be non-negative, got {v}")
        return v

    @field_validator("n_samples", mode="after")
    @classmethod
    def validate_n_samples(cls, v: int | None) -> int | None:
        """n_samples is a positive integer or None."""
        if v is not None and v < 1:
            raise ValueError(f"n_samples must be a positive integer or None, got: {v}")
        return v

    @model_validator(mode="before")
    @classmethod
    def _fill_specific_productivity_se(cls, data: Any) -> Any:
        """Derive the ML-facing SE from the reported uncertainty (frozen -> fill first)."""
        if not isinstance(data, dict):
            return data
        unc = data.get("specific_productivity_uncertainty")
        typ = data.get("specific_productivity_uncertainty_type")
        if (
            unc is None
            or typ is None
            or data.get("specific_productivity_se") is not None
        ):
            return data
        typ = UncertaintyType(typ)
        n = data.get("n_samples")
        if typ in (UncertaintyType.sample_sd, UncertaintyType.variance) and n is None:
            return data
        data["specific_productivity_se"] = derive_se(unc, typ, n)
        return data

    @model_validator(mode="after")
    def _check(self) -> "SpecificProductivityPhenotype":
        """No undeclared absence and no unlabelled uncertainty."""
        if self.specific_productivity is None:
            if "specific_productivity" not in {
                gap.field for gap in self.provenance_gaps
            }:
                raise ValueError(
                    "specific_productivity is None without a ProvenanceGap naming "
                    "'specific_productivity': an absent rate is a declared absence, "
                    "never a silent one"
                )
            if (
                self.specific_productivity_uncertainty is not None
                or self.specific_productivity_se is not None
            ):
                raise ValueError(
                    "an absent specific_productivity carries no uncertainty and no se"
                )
        unc = self.specific_productivity_uncertainty
        typ = self.specific_productivity_uncertainty_type
        if (unc is None) != (typ is None):
            raise ValueError(
                "specific_productivity_uncertainty and its type must both be set or "
                "both be None (no unlabelled uncertainty)"
            )
        if typ in (UncertaintyType.sample_sd, UncertaintyType.variance) and (
            self.n_samples is None or self.sample_unit is None
        ):
            raise ValueError(f"n_samples and sample_unit are required for {typ}")
        return self


class SpecificProductivityExperimentReference(ExperimentReference, ModelStrict):
    """Reference (baseline) context for a specific-productivity experiment."""

    experiment_reference_type: str = "specific_productivity"
    # Narrowed: the baseline culture states its vessel, as the experiment does.
    environment_reference: CultureEnvironment
    phenotype_reference: SpecificProductivityPhenotype


class SpecificProductivityExperiment(Experiment, ModelStrict):
    """Experiment measuring a strain's biomass-specific product formation rate."""

    experiment_type: str = "specific_productivity"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    environment: CultureEnvironment  # narrowed: a rate is read with its vessel
    phenotype: SpecificProductivityPhenotype


class ProteinTurnoverExperimentReference(ExperimentReference, ModelStrict):
    """Reference (control) context for a protein-turnover experiment."""

    experiment_reference_type: str = "protein_turnover"
    phenotype_reference: ProteinTurnoverPhenotype


class ProteinTurnoverExperiment(Experiment, ModelStrict):
    """Experiment measuring per-protein turnover rates."""

    experiment_type: str = "protein_turnover"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: ProteinTurnoverPhenotype


# --- begin #857: the protein synthesis-rate family ---------------------------- #
class ProteinSynthesisRateExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for a protein synthesis-rate experiment."""

    experiment_reference_type: str = "protein_synthesis_rate"
    phenotype_reference: ProteinSynthesisRatePhenotype


class ProteinSynthesisRateExperiment(Experiment, ModelStrict):
    """Experiment measuring per-protein synthesis rates."""

    experiment_type: str = "protein_synthesis_rate"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: ProteinSynthesisRatePhenotype


# --- end #857 ------------------------------------------------------------------- #


# --- begin #1519: the ribosome-footprint and RNA-seq RPKM families -------------- #
class RibosomeFootprintExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for a ribosome-footprint density experiment."""

    experiment_reference_type: str = "ribosome_footprint"
    phenotype_reference: RibosomeFootprintPhenotype


class RibosomeFootprintExperiment(Experiment, ModelStrict):
    """Experiment measuring per-gene ribosome-protected-fragment density."""

    experiment_type: str = "ribosome_footprint"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: RibosomeFootprintPhenotype


class RNASeqRPKMExpressionExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for an RNA-seq expression experiment released as RPKM."""

    experiment_reference_type: str = "rnaseq_rpkm_expression"
    phenotype_reference: RNASeqRPKMExpressionPhenotype


class RNASeqRPKMExpressionExperiment(Experiment, ModelStrict):
    """Experiment measuring per-gene mRNA abundance by RNA-seq, released as RPKM."""

    experiment_type: str = "rnaseq_rpkm_expression"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: RNASeqRPKMExpressionPhenotype


# --- end #1519 ------------------------------------------------------------------ #


# --- begin #1323: the mRNA turnover family ------------------------------------- #
class MRNATurnoverExperimentReference(ExperimentReference, ModelStrict):
    """Reference (control) context for an mRNA-turnover experiment."""

    experiment_reference_type: str = "mrna_turnover"
    phenotype_reference: MRNATurnoverPhenotype


class MRNATurnoverExperiment(Experiment, ModelStrict):
    """Experiment measuring per-mRNA degradation rates by metabolic RNA labeling."""

    experiment_type: str = "mrna_turnover"
    phenotype: MRNATurnoverPhenotype


class MRNATurnoverContrastExperimentReference(ExperimentReference, ModelStrict):
    """The reference arm of an mRNA-turnover contrast."""

    experiment_reference_type: str = "mrna_turnover_contrast"
    phenotype_reference: MRNATurnoverContrastPhenotype


class MRNATurnoverContrastExperiment(Experiment, ModelStrict):
    """One sample arm's mRNA turnover contrasted with its reference arm."""

    experiment_type: str = "mrna_turnover_contrast"
    phenotype: MRNATurnoverContrastPhenotype


# --- end #1323 ------------------------------------------------------------------ #


class FluxExperimentReference(ExperimentReference, ModelStrict):
    """Reference (parent-strain) context for a flux experiment."""

    experiment_reference_type: str = "flux"
    phenotype_reference: FluxPhenotype


class FluxExperiment(Experiment, ModelStrict):
    """Experiment measuring a fitted net-flux distribution."""

    experiment_type: str = "flux"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: FluxPhenotype


class PromoterActivityExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for a promoter-activity experiment.

    The reference of a reporter reading is the SAME reporter strain in the control arm
    of the same screen -- the untreated culture, read at the same time -- so the
    reference is a real measurement, not a derived baseline.
    """

    experiment_reference_type: str = "promoter_activity"
    phenotype_reference: PromoterActivityPhenotype


class PromoterActivityExperiment(Experiment, ModelStrict):
    """Experiment measuring transcription from one promoter through a reporter fusion."""

    experiment_type: str = "promoter_activity"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: PromoterActivityPhenotype


# --------------------------------------------------------------------------- #
# begin ADDITIVE (#991 Vaishnav 2022): a POOLED sequence-to-expression readout.
#
# A sort-seq / massively parallel reporter assay measures a whole library at once: the
# pooled culture is sorted into expression bins, every bin is sequenced, and each
# sequence's expression level is estimated from its own read distribution over the bins.
# ``PromoterActivityPhenotype`` (served: Mohiuddin 2022) cannot hold that, and the honest
# reason is its ``well_id``, which is REQUIRED there for a measured reason: an arrayed
# reporter library holds one promoter in several wells, so without the well two readings
# of one promoter under one condition would collide into a single L1 identity. A pooled
# library has no well at all. Making ``well_id`` optional would make the served class's
# identity rule conditional for every record that already carries one, so this is a
# SIBLING leaf under ``Phenotype`` whose identity key is the sequence the release names.
#
# The two leaves are the same technology at one level (a fluorescent reporter's signal
# stands for transcription from the promoter driving it) and genuinely different at the
# level that decides what the number can be compared with: a plate reader or cytometer
# returns one reading per well, while a sort-seq estimate is a read-weighted average of
# bin indices for one sequence out of millions. ``ReporterReadout`` gains
# ``sort_seq_fluorescence`` to name that instrument.
# --------------------------------------------------------------------------- #
class PooledSortSeqExpressionPhenotype(Phenotype, ModelStrict):
    """Expression of ONE library sequence, estimated from its reads across sort bins.

    For a sort-seq massively parallel reporter assay (Vaishnav 2022 / de Boer 2020 GPRA):
    the strain carries a reporter whose promoter holds the library sequence, the pooled
    culture is sorted into expression bins by the reporter's signal, every bin is
    sequenced, and the sequence's expression level is the average of the bins it was
    observed in, weighted by how often it was observed in each. The measured entity is
    the SEQUENCE, which is why this is its own family:

    - ``PromoterActivityPhenotype`` is an arrayed reporter library: one reading per well,
      and its required ``well_id`` is what keeps two wells of one promoter L1-distinct. A
      pooled library has no well, and the key that keeps two readings distinct is the
      source's own sequence identifier.
    - the expression families (``MicroarrayExpressionPhenotype``,
      ``RNASeqExpressionPhenotype``, ``PseudobulkExpressionPhenotype``) are genome-wide
      dicts of one strain's transcriptome. Here one construct is measured in a pool of
      millions, and the number is a reporter proxy for transcription from the sequence,
      not a count of a native transcript.

    ``expression_level`` is the estimate AS RELEASED, in ``expression_units``: nothing is
    rescaled here, because the bin scale is set by the sorter's configuration on the day
    (de Boer 2020 Methods: "The FACS configuration varied between experiments (for
    example, different laser intensities), resulting in different baseline expression
    values"), so a value is comparable within its library and not across sorts.

    ``sequence_id`` is the source's own identifier of the measured sequence, verbatim;
    the sequence itself lives on the genotype
    (``VariablePromoterReporterPerturbation.promoter_sequence``), so it is stored once.
    ``library_id`` is the source's own label for the library or sort the reading came
    from, ``None`` when the release carries none; ``read_count`` is the number of
    observations the estimate averaged, which is the release's own measure of how well
    determined it is (de Boer 2020 restricts its high-quality analysis to sequences with
    at least 100 reads).

    A release ROW whose estimate cell is empty or ``NA`` is still a record: the
    sequence was designed, cloned and listed, and what the release says about it is
    that it has no estimate. ``expression_level`` is then ``None`` beside a
    ``ProvenanceGap`` on that field quoting the cell, never a refused row and never a
    filled value. A sequence the release lists no row for is not a record at all.

    The uncertainty ontology mirrors the sibling: ``expression_level_se`` is the DERIVED,
    ML-facing SE, auto-filled from a source-reported uncertainty and its type via
    ``derive_se``. A source that releases a dispersion of unstated kind leaves both None
    with a ``ProvenanceGap``, never a typed guess.
    """

    graph_level: str = "node"
    label_name: str = "expression_level"
    label_statistic_name: str | None = "expression_level_se"

    expression_level: float | None = Field(
        description="the expression estimate as released, in expression_units; None "
        "only beside a ProvenanceGap, for a release row whose estimate cell is empty "
        "or 'NA'"
    )
    expression_level_se: float | None = Field(
        default=None,
        description="standard error of the estimate (primary uncertainty statistic)",
    )
    expression_level_uncertainty: float | None = Field(
        default=None,
        description="source-reported uncertainty number, verbatim (meaning given by "
        "expression_level_uncertainty_type)",
    )
    expression_level_uncertainty_type: UncertaintyType | None = Field(
        default=None,
        description="what expression_level_uncertainty IS (sample_sd, ...)",
    )
    n_samples: int | None = Field(
        default=None,
        description="number of independent replicate measurements of the estimate; a "
        "read is NOT a replicate (see read_count)",
    )
    sample_unit: SampleUnit | None = Field(
        default=None,
        description="what one sample in n_samples is (biological_replicate, ...)",
    )
    sequence_id: str = Field(
        description="the source's own identifier of the measured sequence, verbatim; "
        "the identity key a pooled library has in place of a well"
    )
    library_id: str | None = Field(
        default=None,
        description="the source's own label for the library or sort this reading came "
        "from (e.g. Vaishnav 2022 expt 'NBT_S288CdU_SCUra'); None when unreleased",
    )
    read_count: int | None = Field(
        default=None,
        description="observations (reads) the estimate averaged over, as released; None "
        "when the release carries no per-sequence count",
    )
    readout: ReporterReadout = Field(
        description="HOW the reporter signal was read (sort_seq_fluorescence, ...)"
    )
    reporter_gene: str = Field(
        description="the reporter the library sequence drives, verbatim (e.g. 'YFP')"
    )
    expression_units: str = Field(
        description="human-readable definition and units of the estimate, including the "
        "bin scale and what it is normalized against"
    )

    @field_validator("expression_level")
    def validate_expression_level(cls, v: float | None) -> float | None:
        """Reject a non-finite estimate (NaN or infinity is not a measurement)."""
        if v is not None and not math.isfinite(v):
            raise ValueError(f"expression_level must be finite, got {v}")
        return v

    @field_validator("n_samples")
    def validate_n_samples(cls, v: int | None) -> int | None:
        """n_samples is a positive integer or None."""
        if v is not None and (not isinstance(v, int) or v < 1):
            raise ValueError(f"n_samples must be a positive integer or None, got: {v}")
        return v

    @field_validator("read_count")
    def validate_read_count(cls, v: int | None) -> int | None:
        """A released read count is a positive integer (an estimate needs one read)."""
        if v is not None and (not isinstance(v, int) or v < 1):
            raise ValueError(f"read_count must be a positive integer or None, got: {v}")
        return v

    @model_validator(mode="before")
    @classmethod
    def _fill_expression_se(cls, data: Any) -> Any:
        """Derive the ML-facing SE from the reported uncertainty (frozen -> fill first)."""
        if not isinstance(data, dict):
            return data
        unc = data.get("expression_level_uncertainty")
        typ = data.get("expression_level_uncertainty_type")
        if unc is None or typ is None or data.get("expression_level_se") is not None:
            return data
        typ = UncertaintyType(typ)
        n = data.get("n_samples")
        if typ in (UncertaintyType.sample_sd, UncertaintyType.variance) and n is None:
            return data
        data["expression_level_se"] = derive_se(unc, typ, n)
        return data

    @model_validator(mode="after")
    def _check(self) -> "PooledSortSeqExpressionPhenotype":
        """Enforce the uncertainty invariant, non-empty identifiers, value-or-gap."""
        _require_value_or_gap(self, ("expression_level",))
        if not self.sequence_id.strip():
            raise ValueError("sequence_id cannot be empty")
        if self.library_id is not None and not self.library_id.strip():
            raise ValueError("library_id is a released label or None, never blank")
        if not self.reporter_gene.strip():
            raise ValueError("reporter_gene cannot be empty")
        if not self.expression_units.strip():
            raise ValueError("expression_units cannot be empty")
        unc, typ = (
            self.expression_level_uncertainty,
            self.expression_level_uncertainty_type,
        )
        if (unc is None) != (typ is None):
            raise ValueError(
                "expression_level_uncertainty and its type must both be set or both be "
                "None (no unlabelled uncertainty)"
            )
        if typ in (UncertaintyType.sample_sd, UncertaintyType.variance) and (
            self.n_samples is None or self.sample_unit is None
        ):
            raise ValueError(f"n_samples and sample_unit are required for {typ}")
        return self


class PooledSortSeqExpressionExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for a pooled sort-seq expression experiment."""

    experiment_reference_type: str = "pooled_sort_seq_expression"
    phenotype_reference: PooledSortSeqExpressionPhenotype


class PooledSortSeqExpressionExperiment(Experiment, ModelStrict):
    """Experiment measuring one library sequence's expression in a pooled sort-seq."""

    experiment_type: str = "pooled_sort_seq_expression"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: PooledSortSeqExpressionPhenotype


# --------------------------------------------------------------------------- #
# end ADDITIVE (#991)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# begin ADDITIVE (#1427 Renganaath 2020): a POOLED barcode-count reporter readout.
#
# A barcode-count massively parallel reporter assay reads a whole promoter library at
# once without sorting anything: every construct carries random barcodes transcribed in
# the reporter's 3' end, the pooled culture's reporter mRNA and its plasmid DNA are each
# amplified and sequenced, and what the release carries per library sequence and sample
# is two integers, the barcode reads counted in RNA and in DNA. Neither served reporter
# leaf holds that:
#
#   - ``PromoterActivityPhenotype`` is an arrayed library whose required ``well_id`` is
#     its L1 identity; a pooled library has no well.
#   - ``PooledSortSeqExpressionPhenotype`` is the pooled sibling by FLUORESCENCE: one
#     float, the read-weighted mean of sort-bin indices, on a scale the sorter sets. A
#     barcode count is another physical measurement (sequenced reporter transcripts and
#     plasmid molecules, no fluorescence, no bins), and the released quantity is a pair
#     of counts, so storing it in ``expression_level`` would need a ratio the release
#     does not carry and would change what that field means.
#
# So this is a third sibling under ``Phenotype``. The counts are stored as released; the
# expression metric a model wants (a log RNA/DNA ratio, with its library-size
# normalization) is computed from them downstream, never at load time.
# --------------------------------------------------------------------------- #
class PooledBarcodeMpraPhenotype(Phenotype, ModelStrict):
    """Barcode reads of ONE library sequence in the RNA and the DNA of ONE sample.

    For a barcode-count massively parallel reporter assay (Renganaath 2020): the strain
    carries a reporter whose promoter holds the library sequence and whose transcript
    carries a random barcode; reporter cDNA and plasmid DNA of one pooled culture are
    amplified over the barcode and sequenced; and the counts of all barcodes assigned to
    one library sequence are summed. ``rna_count`` is that sum in the RNA library and
    ``dna_count`` the sum in the DNA library of the same sample, both as released.

    The measured entity is the SEQUENCE, as in the sort-seq sibling: ``sequence_id`` is
    the source's own identifier of it, verbatim, and the bases live on the genotype
    (``VariablePromoterReporterPerturbation.promoter_sequence``). ``library_id`` is the
    source's label for the library the sequence was cloned and assayed in.
    ``replicate_id`` is the source's label of the sample (one culture's RNA and DNA
    libraries, or one technical replicate of them), so one record is one sequence in one
    released sample and replicates are never collapsed.

    A count of zero is a measurement and is stored as 0. A cell the release leaves EMPTY
    is not zero: the sample's library was not sequenced (Renganaath 2020: "For two out
    of twelve TSS samples and two out of six Upstream samples, DNA counts were
    unavailable"), so the count is ``None`` beside a ``ProvenanceGap`` on that field,
    never a refused record and never a count borrowed from another sample.

    There is no ``label_statistic_name``: a count of one sample has no dispersion of
    its own, and the replicate structure is the set of records sharing a
    ``sequence_id``.
    """

    graph_level: str = "node"
    label_name: str = "rna_count"
    label_statistic_name: str | None = None

    rna_count: int | None = Field(
        description="barcode reads of this sequence in the sample's RNA (reporter cDNA) "
        "library, summed over the sequence's barcodes, as released; None only beside a "
        "ProvenanceGap, for a release cell that is empty"
    )
    dna_count: int | None = Field(
        description="barcode reads of this sequence in the sample's plasmid DNA "
        "library, summed over the sequence's barcodes, as released; None only beside a "
        "ProvenanceGap, for a release cell that is empty"
    )
    sequence_id: str = Field(
        description="the source's own identifier of the measured sequence, verbatim; "
        "the identity key a pooled library has in place of a well"
    )
    library_id: str | None = Field(
        default=None,
        description="the source's own label for the library this sequence was cloned "
        "and assayed in (e.g. Renganaath 2020 sheet 'TSS'); None when unreleased",
    )
    replicate_id: str | None = Field(
        default=None,
        description="which ONE released sample this record's counts come from: the "
        "source's own sample label (e.g. Renganaath 2020 'TSS_2016_1'). It joins the L1 "
        "uniqueness key, so the samples of one sequence stay distinct records. None on "
        "a record that states an aggregate over samples.",
    )
    reporter_gene: str = Field(
        description="the reporter the library sequence drives, verbatim (e.g. 'yEGFP')"
    )
    count_units: str = Field(
        description="human-readable definition of what one count is: which reads were "
        "counted, how barcodes were assigned and how they were aggregated"
    )

    @field_validator("rna_count", "dna_count")
    def validate_count(cls, v: int | None) -> int | None:
        """A released count is a non-negative integer (zero reads is a measurement)."""
        if v is not None and v < 0:
            raise ValueError(f"a barcode count is a non-negative integer, got: {v}")
        return v

    @model_validator(mode="after")
    def _check(self) -> "PooledBarcodeMpraPhenotype":
        """Value-or-gap on both counts, and non-empty identifiers."""
        _require_value_or_gap(self, ("rna_count", "dna_count"))
        if not self.sequence_id.strip():
            raise ValueError("sequence_id cannot be empty")
        if self.library_id is not None and not self.library_id.strip():
            raise ValueError("library_id is a released label or None, never blank")
        if self.replicate_id is not None and not self.replicate_id.strip():
            raise ValueError("replicate_id is a released label or None, never blank")
        if not self.reporter_gene.strip():
            raise ValueError("reporter_gene cannot be empty")
        if not self.count_units.strip():
            raise ValueError("count_units cannot be empty")
        return self


class PooledBarcodeMpraExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for a pooled barcode-count reporter experiment."""

    experiment_reference_type: str = "pooled_barcode_mpra"
    phenotype_reference: PooledBarcodeMpraPhenotype


class PooledBarcodeMpraExperiment(Experiment, ModelStrict):
    """Experiment counting one library sequence's barcodes in one pooled sample."""

    experiment_type: str = "pooled_barcode_mpra"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: PooledBarcodeMpraPhenotype


# --------------------------------------------------------------------------- #
# end ADDITIVE (#1427)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# begin ADDITIVE (#990 Zhang 2020): a BIOSENSOR fluorescence readout.
#
# Zhang 2020's reporter is a trpR-based biosensor: its GFP reports the strain's
# INTRACELLULAR TRYPTOPHAN, not transcription from any of the five varied promoters. Two
# existing homes would both misname it:
#
#   - ``PromoterActivityPhenotype`` (and the pooled sibling above) say the measured
#     entity is the promoter driving the reporter. Here the promoters are the genotype's
#     independent variable and the reporter answers a metabolite, so attributing the
#     signal to the promoter would assert a measurement nobody made.
#   - ``MeasurementType.biosensor_readout`` exists, but it lives on
#     ``EnvironmentResponsePhenotype``, whose verifier requires an environmental edit on
#     every record; a biosensor strain grown in one medium has none.
#
# ``MetabolitePhenotype`` is the nearest neighbour and stays what it is: a metabolite
# QUANTITY (titer, pool size) in its own units. A biosensor signal is a proxy whose
# calibration to concentration the release may never state, so storing it as a metabolite
# quantity would silently promote a fluorescence rate to a concentration. This leaf keeps
# the signal in its own units and NAMES the sensed metabolite as a typed ``Compound``, so
# the record joins the shared compound layer without claiming to be a titer. The
# conversion between the two, where a release publishes a calibration, is a conversion
# entry, not a reinterpretation of the stored number.
# --------------------------------------------------------------------------- #
class BiosensorFluorescencePhenotype(Phenotype, ModelStrict):
    """A biosensor reporter's signal, standing for the metabolite it senses.

    The strain carries a sensor (a transcription factor plus its operator, an RNA
    aptamer, an enzyme-coupled device) fused to a fluorescent reporter, and the released
    number is that reporter's signal, which responds to the intracellular level of
    ``sensed_metabolite``. ``biosensor_signal`` is the value AS RELEASED, in
    ``signal_units`` (Zhang 2020: a specific GFP synthesis rate in MFI per hour), and
    nothing is converted to a concentration here: a signal becomes a concentration only
    through a calibration the release has to publish.

    ``sensor_name`` is the device as the source names it, so two releases using different
    sensors for one metabolite stay distinguishable (their dynamic ranges differ);
    ``reporter_gene`` is the fluorophore; ``readout`` names the instrument, which decides
    what the number can be compared with (a plate-reader population average is not a
    cytometer's per-cell summary).
    """

    graph_level: str = "node"
    label_name: str = "biosensor_signal"
    label_statistic_name: str | None = "biosensor_signal_se"

    biosensor_signal: float = Field(
        description="the biosensor reporter's signal as released, in signal_units"
    )
    biosensor_signal_se: float | None = Field(
        default=None,
        description="standard error of the signal (primary uncertainty statistic)",
    )
    biosensor_signal_uncertainty: float | None = Field(
        default=None,
        description="source-reported uncertainty number, verbatim (meaning given by "
        "biosensor_signal_uncertainty_type)",
    )
    biosensor_signal_uncertainty_type: UncertaintyType | None = Field(
        default=None,
        description="what biosensor_signal_uncertainty IS (sample_sd, ...)",
    )
    n_samples: int | None = Field(
        default=None,
        description="number of independent replicate measurements of the signal",
    )
    sample_unit: SampleUnit | None = Field(
        default=None,
        description="what one sample in n_samples is (biological_replicate, ...)",
    )
    sensed_metabolite: Compound = Field(
        description="the metabolite the sensor reports, as a typed Compound (the join "
        "key into the shared compound layer); NOT a claim that a concentration was read"
    )
    sensor_name: str = Field(
        description="the biosensor device as the source names it, verbatim (e.g. "
        "'trpR-based tryptophan biosensor')"
    )
    reporter_gene: str = Field(
        description="the reporter the sensor drives, verbatim (e.g. 'GFP')"
    )
    readout: ReporterReadout = Field(
        description="HOW the reporter signal was read (plate reader, cytometer, ...)"
    )
    signal_units: str = Field(
        description="human-readable definition and units of the signal, including "
        "whether it is a rate, normalized, or background-subtracted"
    )

    @field_validator("biosensor_signal")
    def validate_signal(cls, v: float) -> float:
        """Reject a non-finite signal (NaN or infinity is not a measurement)."""
        if not math.isfinite(v):
            raise ValueError(f"biosensor_signal must be finite, got {v}")
        return v

    @field_validator("n_samples")
    def validate_n_samples(cls, v: int | None) -> int | None:
        """n_samples is a positive integer or None."""
        if v is not None and (not isinstance(v, int) or v < 1):
            raise ValueError(f"n_samples must be a positive integer or None, got: {v}")
        return v

    @model_validator(mode="before")
    @classmethod
    def _fill_signal_se(cls, data: Any) -> Any:
        """Derive the ML-facing SE from the reported uncertainty (frozen -> fill first)."""
        if not isinstance(data, dict):
            return data
        unc = data.get("biosensor_signal_uncertainty")
        typ = data.get("biosensor_signal_uncertainty_type")
        if unc is None or typ is None or data.get("biosensor_signal_se") is not None:
            return data
        typ = UncertaintyType(typ)
        n = data.get("n_samples")
        if typ in (UncertaintyType.sample_sd, UncertaintyType.variance) and n is None:
            return data
        data["biosensor_signal_se"] = derive_se(unc, typ, n)
        return data

    @model_validator(mode="after")
    def _check(self) -> "BiosensorFluorescencePhenotype":
        """Enforce the uncertainty invariant and non-empty identifiers."""
        for name in ("sensor_name", "reporter_gene", "signal_units"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} cannot be empty")
        if not self.sensed_metabolite.name.strip():
            raise ValueError("sensed_metabolite must name a compound")
        unc, typ = (
            self.biosensor_signal_uncertainty,
            self.biosensor_signal_uncertainty_type,
        )
        if (unc is None) != (typ is None):
            raise ValueError(
                "biosensor_signal_uncertainty and its type must both be set or both be "
                "None (no unlabelled uncertainty)"
            )
        if typ in (UncertaintyType.sample_sd, UncertaintyType.variance) and (
            self.n_samples is None or self.sample_unit is None
        ):
            raise ValueError(f"n_samples and sample_unit are required for {typ}")
        return self


class BiosensorFluorescenceExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for a biosensor fluorescence experiment.

    The reference is the platform strain of the same screen read with the same sensor,
    which is a real measurement rather than a derived baseline. A yeast pair, so
    ``genome_reference`` is the plain ``ReferenceGenome``.
    """

    experiment_reference_type: str = "biosensor_fluorescence"
    phenotype_reference: BiosensorFluorescencePhenotype


class BiosensorFluorescenceExperiment(Experiment, ModelStrict):
    """Experiment reading a metabolite through a biosensor's fluorescent reporter."""

    experiment_type: str = "biosensor_fluorescence"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: BiosensorFluorescencePhenotype


# --------------------------------------------------------------------------- #
# end ADDITIVE (#990)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# begin ADDITIVE (#1516 Valenti 2025): a tagged PROTEIN's own fluorescence.
#
# Valenti 2025 fuses every ORF to AID*-eGFP and releases, per strain and per imaging
# session, the summary of the single-cell GFP signal: a center, a spread over cells and
# the number of cells. The fluorophore is part of the protein being read, so the number
# is neither of the two reporter leaves above (a promoter's output, a sensor's response
# to a metabolite) and it is not ``ProteinAbundancePhenotype`` either: that leaf holds a
# proteomics quantity per protein with a standard error over replicate samples, while
# this is an arbitrary-unit image intensity with a per-cell spread, and no calibration
# to molecules per cell is released. A different technology is its own leaf.
# --------------------------------------------------------------------------- #
class ProteinFluorescenceQuantity(StrEnum):
    """WHICH per-cell number a protein-fluorescence summary is taken over.

    Image analysis reports two different per-cell intensities for one segmented cell,
    and they do not convert into each other without the cell's area:

    - ``mean_intensity_per_cell``: the mean pixel intensity inside the cell mask
      (Valenti 2025: "Geometric mean of mean GFP intensity per cell").
    - ``total_intensity_per_cell``: the pixel intensities summed over the cell mask
      (Valenti 2025: "Geometric mean of total GFP intensity per cell").
    """

    mean_intensity_per_cell = "mean_intensity_per_cell"
    total_intensity_per_cell = "total_intensity_per_cell"


class ProteinFluorescencePhenotype(Phenotype, ModelStrict):
    """The fluorescence of one protein fused to a fluorescent protein, per strain.

    The ONE leaf for the fluorescence of a fluorescent-protein fusion (owner ruling
    2026-12-07): every dataset that reads a tagged protein's own fluorescence uses
    it, whatever the fluorophore, the instrument or the library (Valenti 2025's
    AID*-eGFP degron library first; the GFP collection screens build on it). It is
    never written into ``ProteinAbundancePhenotype``, which is a mass-spectrometry
    proteome.

    The strain expresses ``tagged_protein`` as a fusion to ``reporter_gene``, and the
    released number summarizes that fusion's signal over the strain's imaged cells.
    ``protein_fluorescence`` is the value AS RELEASED, in ``signal_units`` (arbitrary
    units of one instrument at one exposure), with no background subtracted unless the
    source subtracted it: the reference record carries the non-fluorescent control read
    in the same session, so a consumer can correct for autofluorescence and the stored
    number stays the released one. Nothing is converted to an abundance here.

    ``quantity`` says which per-cell intensity was summarized and ``readout`` names the
    instrument. ``tagged_protein`` is the released identifier of the protein
    carrying the fusion, verbatim, which is the node this ``graph_level = "node"``
    label sits on; it is None only on a record that reads a strain with no fusion
    (Valenti 2025's reference record: the non-fluorescent control strain YMS3553,
    whose signal in the GFP channel is the session's autofluorescence floor).

    The uncertainty follows the shared ontology: the source's own number in
    ``protein_fluorescence_uncertainty`` with its type, ``n_samples`` with
    ``sample_unit`` for the cells it is over, and ``protein_fluorescence_se`` derived.
    The released spread of a single-cell readout is the standard deviation ACROSS
    CELLS, and a release can print that spread without the number of cells behind it,
    so ``sample_sd`` requires ``sample_unit`` but not ``n_samples``: with no
    ``n_samples`` the derived ``protein_fluorescence_se`` stays None and the loader
    states the absence as a typed gap.

    ``replicate_id`` names which one replicate measurement a record is, under the
    source's own label, when a release carries replicates individually. ``fold_change``
    holds a ratio the source releases beside the signal (a stress-over-reference ratio
    of the same strain), stored verbatim with its scale and its denominator; the three
    fields are set together or not at all. It is not recomputed from stored signals: a
    release rounds it, and can print a ratio whose denominator signal it withholds.
    """

    graph_level: str = "node"
    label_name: str = "protein_fluorescence"
    label_statistic_name: str | None = "protein_fluorescence_se"

    protein_fluorescence: float = Field(
        description="the fusion's fluorescence summary as released, in signal_units"
    )
    protein_fluorescence_se: float | None = Field(
        default=None,
        description="standard error of the summary (primary uncertainty statistic), "
        "derived from the reported uncertainty when its type and n allow",
    )
    protein_fluorescence_uncertainty: float | None = Field(
        default=None,
        description="source-reported uncertainty number, verbatim (meaning given by "
        "protein_fluorescence_uncertainty_type)",
    )
    protein_fluorescence_uncertainty_type: UncertaintyType | None = Field(
        default=None,
        description="what protein_fluorescence_uncertainty IS (sample_sd, ...)",
    )
    n_samples: int | None = Field(
        default=None,
        description="number of samples the summary is over (segmented cells when "
        "sample_unit is cell)",
    )
    sample_unit: SampleUnit | None = Field(
        default=None, description="what one sample in n_samples is (cell, ...)"
    )
    quantity: ProteinFluorescenceQuantity = Field(
        description="which per-cell intensity the summary is taken over"
    )
    tagged_protein: str | None = Field(
        description="released identifier of the protein carrying the fluorescent "
        "fusion, verbatim (e.g. the systematic ORF 'YMR116C'). None ONLY on a record "
        "that reads a strain carrying no fusion: the non-fluorescent control whose "
        "signal in the reporter's channel is the autofluorescence floor of the "
        "session (Valenti 2025's reference record, strain YMS3553)"
    )
    reporter_gene: str = Field(
        description="the fluorescent protein fused to the product, verbatim (e.g. "
        "'eGFP')"
    )
    readout: ReporterReadout = Field(
        description="HOW the signal was read (microscopy, cytometer, ...)"
    )
    signal_units: str = Field(
        description="human-readable definition and units of the signal: the summary "
        "statistic, the outlier rule and whether a background was subtracted"
    )
    replicate_id: str | None = Field(
        default=None,
        description="which ONE replicate measurement this record is, under the "
        "source's own label (e.g. 'Repeat 1'); None on a record that states a value "
        "combined over replicates or measured once",
    )
    fold_change: float | None = Field(
        default=None,
        description="the source's released ratio of this record's signal to the same "
        "strain's signal in the condition named by fold_change_reference_basis, "
        "verbatim (as rounded in the release); None when the source releases no "
        "ratio for the record",
    )
    fold_change_scale: FoldChangeScale | None = Field(
        default=None,
        description="the scale fold_change is released on (linear, log2, ...); set "
        "exactly when fold_change is",
    )
    fold_change_reference_basis: str | None = Field(
        default=None,
        description="the denominator of fold_change in the source's own terms (e.g. "
        "a named control column group); set exactly when fold_change is",
    )

    @field_validator("protein_fluorescence")
    def validate_protein_fluorescence(cls, v: float) -> float:
        """Reject a non-finite signal (NaN or infinity is not a measurement)."""
        if not math.isfinite(v):
            raise ValueError(f"protein_fluorescence must be finite, got {v}")
        return v

    @field_validator("n_samples")
    def validate_n_samples(cls, v: int | None) -> int | None:
        """n_samples is a positive integer or None."""
        if v is not None and (not isinstance(v, int) or v < 1):
            raise ValueError(f"n_samples must be a positive integer or None, got: {v}")
        return v

    @model_validator(mode="before")
    @classmethod
    def _fill_fluorescence_se(cls, data: Any) -> Any:
        """Derive the ML-facing SE from the reported uncertainty (frozen -> fill first)."""
        if not isinstance(data, dict):
            return data
        unc = data.get("protein_fluorescence_uncertainty")
        typ = data.get("protein_fluorescence_uncertainty_type")
        if (
            unc is None
            or typ is None
            or data.get("protein_fluorescence_se") is not None
        ):
            return data
        typ = UncertaintyType(typ)
        n = data.get("n_samples")
        if typ in (UncertaintyType.sample_sd, UncertaintyType.variance) and n is None:
            return data
        data["protein_fluorescence_se"] = derive_se(unc, typ, n)
        return data

    @model_validator(mode="after")
    def _check(self) -> "ProteinFluorescencePhenotype":
        """Enforce the uncertainty invariant and non-empty identifiers."""
        for name in ("reporter_gene", "signal_units"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} cannot be empty")
        if self.tagged_protein is not None and not self.tagged_protein.strip():
            raise ValueError("tagged_protein cannot be empty; None names the control")
        if self.replicate_id is not None and not self.replicate_id.strip():
            raise ValueError("replicate_id cannot be empty; None means no replicate")
        unc, typ = (
            self.protein_fluorescence_uncertainty,
            self.protein_fluorescence_uncertainty_type,
        )
        if (unc is None) != (typ is None):
            raise ValueError(
                "protein_fluorescence_uncertainty and its type must both be set or "
                "both be None (no unlabelled uncertainty)"
            )
        if unc is not None and (not math.isfinite(unc) or unc < 0):
            raise ValueError(
                f"protein_fluorescence_uncertainty must be finite and >= 0, got {unc}"
            )
        if (
            typ in (UncertaintyType.sample_sd, UncertaintyType.variance)
            and self.sample_unit is None
        ):
            raise ValueError(f"sample_unit is required for {typ}")
        if self.n_samples is not None and self.sample_unit is None:
            raise ValueError("sample_unit is required when n_samples is set")
        fold = (
            self.fold_change,
            self.fold_change_scale,
            self.fold_change_reference_basis,
        )
        if any(v is None for v in fold) and any(v is not None for v in fold):
            raise ValueError(
                "fold_change, fold_change_scale and fold_change_reference_basis are "
                "set together or not at all"
            )
        if self.fold_change is not None and not math.isfinite(self.fold_change):
            raise ValueError(f"fold_change must be finite, got {self.fold_change}")
        if (
            self.fold_change_reference_basis is not None
            and not self.fold_change_reference_basis.strip()
        ):
            raise ValueError("fold_change_reference_basis cannot be empty")
        return self


class ProteinFluorescenceExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for a protein-fluorescence experiment.

    The reference is the non-fluorescent control strain read in the same imaging
    session, which is the autofluorescence floor of that session and a real
    measurement rather than a derived baseline.
    """

    experiment_reference_type: str = "protein_fluorescence"
    phenotype_reference: ProteinFluorescencePhenotype


class ProteinFluorescenceExperiment(Experiment, ModelStrict):
    """Experiment reading a fluorescent-protein fusion's signal in one strain."""

    experiment_type: str = "protein_fluorescence"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: ProteinFluorescencePhenotype


# --------------------------------------------------------------------------- #
# end ADDITIVE (#1516)
# --------------------------------------------------------------------------- #


# --- begin #909: the graded essentiality sibling ------------------------------ #
class GradedGeneEssentialityExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for a graded gene-essentiality experiment."""

    experiment_reference_type: str = "graded_gene_essentiality"
    phenotype_reference: GradedGeneEssentialityPhenotype


class GradedGeneEssentialityExperiment(Experiment, ModelStrict):
    """Categorical essentiality calls (an HMM state, an unclear TraDIS call); first
    landed for bacteria (Goodall 2018, Royet 2025), host-neutral by construction.
    """

    experiment_type: str = "graded_gene_essentiality"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: GradedGeneEssentialityPhenotype


# --- end #909 ---------------------------------------------------------------- #


# --- begin #770: the protein fold-change family -------------------------------- #
# --- end #770 ------------------------------------------------------------------- #


# --- begin #921: the phosphosite intensity family ------------------------------ #
class PhosphositeIntensityExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for a phosphosite-intensity experiment."""

    experiment_reference_type: str = "phosphosite_intensity"
    phenotype_reference: PhosphositeIntensityPhenotype


class PhosphositeIntensityExperiment(Experiment, ModelStrict):
    """Phosphoproteome experiment: per-site intensities in one sample (Potel 2018 first;
    Leutert 2023 on yeast releases the same per-sample shape).
    """

    experiment_type: str = "phosphosite_intensity"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: PhosphositeIntensityPhenotype


# --- end #921 ------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# BACTERIAL MORPHOLOGY BLOCK START (issue #774)
# A multi-feature bacterial cell-morphology profile: the CalMorph shape with the
# vocabulary lifted out of the yeast imaging program and into the assay.
# --------------------------------------------------------------------------- #
class MorphologyPhenotype(Phenotype, ModelStrict):
    """A strain's cell-morphology profile from one microscopy assay, read through that
    assay's own feature vocabulary.

    The GENERAL morphology phenotype, named for what it is: nothing in it is host
    specific, because the vocabulary is a property of the ASSAY and not of the class.
    It was written for a bacterial screen (#774) and carried a ``Bacterial`` prefix
    until the ontology unification of 2026-10-15 renamed it; ``CalMorphPhenotype``
    (whose 281 base and 220 CV parameter names are hard-coded) is the host- and
    program-specific one, and the prefix was on the wrong class of the two.

    ``CalMorphPhenotype`` models exactly this: a dict of named per-strain values plus a
    dict of named coefficients of variation. Its vocabulary is not transferable, and not
    by oversight: ``CALMORPH_LABELS`` and ``CALMORPH_STATISTICS`` are the 281 base and
    220 CV parameters of CalMorph, a *S. cerevisiae* image-analysis program, and that set
    was measured to be disjoint from every symbol a bacterial screen releases. Storing
    ``<L>`` under a CalMorph key would assert a measurement nobody made.

    So the shape is kept and the vocabulary becomes a property of the ASSAY.
    ``assay`` names a :class:`~torchcell.datamodels.morphology_features.MorphologyAssay`
    in ``MORPHOLOGY_ASSAYS``, that assay's features are the only permitted keys, and each
    feature declares WHAT STATISTIC its number is. The split between the two dicts is
    that declaration and not a naming convention: a key whose statistic is
    ``coefficient_of_variation`` belongs in ``morphology_coefficient_of_variation`` and
    every other key belongs in ``morphology``, so a CV cannot be filed as a mean. A later
    bacterial imaging screen registers its own assay and widens nobody else's label set.

    ``morphology`` therefore holds several statistics side by side (a mean over the
    strain's cells, a Pearson correlation across them, a fitted intercept, a population
    fraction, an inferred relative timing), which is what the source releases in one row.
    The assay says which is which, and a consumer that pools them across keys is pooling
    quantities the source never claimed were comparable.

    A record carries the features the source DETERMINED for that strain, not necessarily
    the whole vocabulary: Campos 2018's release states that "NaN (Not a Number) values
    are attributed to non-determined fields", and 278 of its 4,227 strains have no
    nucleoid channel, so their 7 nucleoid-derived features do not exist. Demanding full
    coverage would drop 21 real features to save 7 absent ones.

    ``n_samples`` with ``sample_unit`` is the replicate design of the per-cell features:
    the number of segmented cells the means and CVs are computed over. Some features are
    computed over a stated SUBSET of those cells (Campos's ``CV_DR`` and ``rho_CD`` over
    constricted cells only, its nucleoid features over DAPI-scored cells), and the
    subset sizes are not released per strain; each such feature says so in its own
    ``note`` rather than this field pretending to cover them.

    An assay released per segmented OBJECT rather than per strain (Handfield 2013: one
    row per identified object of a GFP-collection well) is the same shape one level
    down: each record is one object, ``replicate_id`` is the source's own object label,
    ``n_samples`` is 1 with ``sample_unit`` ``cell``, every feature's statistic is
    ``per_object_value``, and ``object_class`` carries the class the source's image
    analysis gave the object, from the closed set the assay declares.

    A profile the source never MEASURED is a typed gap, not a substitute: ``morphology``
    is ``None`` beside a ``ProvenanceGap`` naming it. That is the reference of a
    reporter collection, where every imaged strain carries the fusion and no untagged
    strain was imaged, so no measurement exists to compare a tagged object with.
    """

    graph_level: str = "global"
    label_name: str = "morphology"
    label_statistic_name: str = "morphology_coefficient_of_variation"
    assay: str = Field(
        description="the registered morphology assay whose vocabulary names the keys "
        "(a key of torchcell.datamodels.morphology_features.MORPHOLOGY_ASSAYS)"
    )
    morphology: dict[str, float] | None = Field(
        description="per-strain feature values keyed by the assay's own symbol, for "
        "every feature of the assay whose statistic is not a coefficient of variation. "
        "REQUIRED to be stated: there is no default. ``None`` is admitted ONLY with a "
        "``ProvenanceGap`` naming 'morphology', for a reference the source never "
        "measured (Handfield 2013 images only GFP-fusion strains, so no untagged "
        "object exists to stand as the reference of a tagged one)"
    )
    morphology_coefficient_of_variation: dict[str, float] | None = Field(
        default=None,
        description="per-strain coefficients of variation keyed by the assay's own "
        "symbol, for the features whose declared statistic is a coefficient of variation",
    )
    n_samples: int | None = Field(
        default=None,
        description="number of samples the per-cell features are computed over",
    )
    sample_unit: SampleUnit | None = Field(
        default=None, description="what one sample in n_samples physically is"
    )
    replicate_id: str | None = Field(
        default=None,
        description="which ONE replicate measurement this record is, when the release is "
        "per replicate and the record stores that replicate's own value rather than an "
        "aggregate: the source's own replicate label where it prints one, otherwise "
        "the replicate's position in the release. It joins the L1 uniqueness key and the phenotype node id, "
        "so replicates of one (strain, condition) stay distinct records even when two "
        "of them carry the same value. None on a record that states an aggregate over "
        "replicates, which is what ``phenotype_reference`` summaries and aggregate-only "
        "releases carry.",
    )

    object_class: str | None = Field(
        default=None,
        description="for a record that measures ONE segmented object of an assay "
        "released per object: the class the source's image analysis assigned to that "
        "object, as the release's own symbol (a key of the assay's ``object_classes``; "
        "Handfield 2013: 'm' mother, 'b' bud, 'd' daughter, 'l' lone, 'a' artifact). "
        "None on a per-strain profile, whose assay declares no object classes.",
    )

    @property
    def assay_vocabulary(self) -> MorphologyAssay:
        """The assay this record names, which is the authority on its keys."""
        return morphology_assay(self.assay)

    @model_validator(mode="after")
    def validate_against_the_assay(self) -> "MorphologyPhenotype":
        """Every key is a feature of the named assay, filed under its own statistic.

        The assay lookup raises on an unregistered name, so a record can never be
        written against a vocabulary this version of the schema does not hold.
        """
        assay = morphology_assay(self.assay)
        if self.morphology is None:
            if "morphology" not in self.gapped_fields():
                raise ValueError(
                    f"morphology is None and carries no ProvenanceGap (assay "
                    f"{self.assay!r}); an unmeasured profile is a typed gap, never a "
                    "silent None"
                )
            if (
                self.morphology_coefficient_of_variation is not None
                or self.object_class is not None
            ):
                raise ValueError(
                    "a morphology profile declared unmeasured states no coefficient "
                    "of variation and no object class"
                )
            return self
        if not self.morphology:
            raise ValueError(
                f"morphology measurements cannot be empty (assay {self.assay!r})"
            )
        self._check_dict("morphology", self.morphology, assay.value_symbols, assay)
        self._check_dict(
            "morphology_coefficient_of_variation",
            self.morphology_coefficient_of_variation or {},
            assay.coefficient_of_variation_symbols,
            assay,
        )
        if assay.object_classes:
            if self.object_class not in assay.object_classes:
                raise ValueError(
                    f"assay {assay.name} is released per object, so a record states "
                    f"one of its object classes {sorted(assay.object_classes)}; got "
                    f"{self.object_class!r}"
                )
        elif self.object_class is not None:
            raise ValueError(
                f"assay {assay.name} declares no object classes, so object_class "
                f"{self.object_class!r} names nothing"
            )
        return self

    @staticmethod
    def _check_dict(
        field: str,
        values: dict[str, float],
        permitted: frozenset[str],
        assay: MorphologyAssay,
    ) -> None:
        """Reject a key outside ``permitted``, a key of the wrong statistic, and NaN."""
        for key, value in values.items():
            if key not in permitted:
                feature = assay.by_symbol.get(key)
                if feature is None:
                    raise ValueError(
                        f"Invalid {assay.name} morphology feature: {key}. Must be one "
                        f"of the {len(assay.features)} symbols the assay declares."
                    )
                raise ValueError(
                    f"{key} is a {feature.statistic.value} of assay {assay.name}, so it "
                    f"does not belong in {field}"
                )
            if math.isnan(value):
                raise ValueError(f"{field} measurement {key} cannot be NaN")


class MorphologyExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for a cell-morphology experiment read through an assay
    vocabulary (``MorphologyPhenotype``).
    """

    experiment_reference_type: str = "morphology"
    phenotype_reference: MorphologyPhenotype


class MorphologyExperiment(Experiment, ModelStrict):
    """A strain's cell-morphology profile from one microscopy screen."""

    experiment_type: str = "morphology"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: MorphologyPhenotype


# --------------------------------------------------------------------------- #
# BACTERIAL MORPHOLOGY BLOCK END (issue #774)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# MRNA NUMBER FRACTION BLOCK START (issue #854)
# A count-less transcriptome: each gene's share of the cell's mRNA molecules, released
# as a fraction with no read counts behind it.
# --------------------------------------------------------------------------- #
#: How far above 1 a record's fractions may sum. A released column sums to 1 over every
#: row of the release; a record keeps a subset of those rows, so its sum is at most 1,
#: and the tolerance is the release's own rounding (Balakrishnan 2022 columns sum to 1
#: within 2.3e-8, measured on the pinned workbook).
MRNA_NUMBER_FRACTION_SUM_ATOL = 1e-6


class MrnaNumberFractionPhenotype(Phenotype, ModelStrict):
    """Per-gene mRNA NUMBER FRACTION: one gene's mRNA molecules over all mRNA molecules.

    The quantity is ``psi_m,i = [mR_i] / [mR]`` with ``[mR] = sum_i [mR_i]``, as
    Balakrishnan et al. 2022 (Science 378, eabk2066) define it, estimated from RNA-seq and
    released WITHOUT the read counts it was estimated from. It is dimensionless, lies in
    [0, 1], and a released column sums to 1 over the whole transcriptome.

    Why a sibling of ``RNASeqExpressionPhenotype`` and not a relaxation of it: that class
    requires ``expression_count`` with the same keys as ``expression_tpm``, and every
    served record of it (Caudal 2024, Caglar 2017, Lamoureux 2023, Lim 2022) carries
    counts. Making the counts optional would move the schema closure of all four
    served transcriptomes for one release that has none, and storing ``psi x 1e6`` in a
    field named ``expression_tpm`` would assert a TPM pipeline (length normalization of
    read counts) that the release does not document. This class holds exactly what was
    released and implies no counts, so it is additive: no served record changes.

    Key semantics:

    - A gene that is a KEY carries the released fraction verbatim. ``0.0`` is a released
      value (no reads assigned to that gene in that library), not a missing one: the
      column sums to 1 over its zero rows too.
    - A gene that is NOT a key was not released under an identifier that names a locus
      of the pinned assembly. Because a record holds a subset of the released rows, its
      fractions sum to at most 1 (``MRNA_NUMBER_FRACTION_SUM_ATOL`` above it is refused).

    ``n_libraries`` is how many sequenced libraries the stored value is taken over: 1 for
    a released sample column, more for a reference that averages biological replicates.
    """

    graph_level: str = "node"
    label_name: str = "mrna_number_fraction"
    label_statistic_name: str | None = None

    mrna_number_fraction: dict[str, float] = Field(
        description=(
            "SortedDict of per-gene mRNA number fraction (dimensionless, in [0, 1]); a "
            "gene the release does not identify on the pinned assembly is not a key"
        ),
        repr=False,
    )
    n_libraries: int = Field(
        description="number of sequenced libraries the stored fractions are taken over"
    )
    measurement_type: str = Field(
        description="what the number is and the pipeline that produced it, e.g. "
        "'rnaseq_mrna_number_fraction'"
    )

    def __repr__(self) -> str:
        """Summary repr instead of dumping the per-gene dict."""
        return (
            f"MrnaNumberFractionPhenotype(genes={len(self.mrna_number_fraction)}, "
            f"n_libraries={self.n_libraries})"
        )

    @field_validator("mrna_number_fraction", mode="before")
    @classmethod
    def convert_and_validate_fraction(cls, v: Any) -> Any:  # raw pre-validation input
        """Coerce to a SortedDict; refuse empty, non-finite, or out-of-[0, 1] values."""
        if not isinstance(v, dict):
            raise ValueError(
                f"mrna_number_fraction must be a per-gene dict, got {type(v).__name__}"
            )
        if not v:
            raise ValueError("mrna_number_fraction cannot be empty")
        if not isinstance(v, SortedDict):
            v = SortedDict(v)
        total = 0.0
        for key, value in v.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"mrna_number_fraction for {key} is not a number")
            if not math.isfinite(value) or value < 0.0 or value > 1.0:
                raise ValueError(
                    f"mrna_number_fraction for {key} must be a finite value in [0, 1], "
                    f"got {value}"
                )
            total += float(value)
        if total > 1.0 + MRNA_NUMBER_FRACTION_SUM_ATOL:
            raise ValueError(
                f"mrna_number_fraction sums to {total}, above 1: a subset of one "
                "transcriptome's number fractions cannot exceed the whole"
            )
        return v

    @field_validator("n_libraries", mode="after")
    @classmethod
    def validate_n_libraries(cls, v: int) -> int:
        """At least one library stands behind every stored value."""
        if v < 1:
            raise ValueError(f"n_libraries must be a positive integer, got {v}")
        return v

    @field_validator("measurement_type", mode="after")
    @classmethod
    def validate_measurement_type(cls, v: str) -> str:
        """The quantity is named, never blank."""
        if not v.strip():
            raise ValueError("measurement_type cannot be blank")
        return v


class MrnaNumberFractionExperimentReference(ExperimentReference, ModelStrict):
    """Assembly-pinned reference for an mRNA number-fraction experiment."""

    experiment_reference_type: str = "mrna_number_fraction"
    phenotype_reference: MrnaNumberFractionPhenotype


class MrnaNumberFractionExperiment(Experiment, ModelStrict):
    """A transcriptome released as per-gene mRNA number fractions, without counts."""

    experiment_type: str = "mrna_number_fraction"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: MrnaNumberFractionPhenotype


# --------------------------------------------------------------------------- #
# MRNA NUMBER FRACTION BLOCK END (issue #854)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# FITNESS CONTRAST BLOCK (issue #913). ADDITIVE: a new leaf under ``Phenotype``,
# the sibling of ``EnvironmentResponsePhenotype``, with its own experiment pair.
# Nothing above this block changes.
# --------------------------------------------------------------------------- #
class FitnessContrastPhenotype(Phenotype, ModelStrict):
    """A released significance test of one gene's fitness between two culture arms.

    Borchert 2023 releases, for every (gene, comparison sheet), a two-sample t test of
    the gene's RB-TnSeq fitness in a condition arm against a reference arm: the
    t-statistic, its p-value, the pFDR q-value and the monotonicity-adjusted q-value.
    That quadruple tests a DIFFERENCE between two arms, so it is not a property of
    either arm's per-culture fitness (``EnvironmentResponsePhenotype``), whose t and p
    fields test one culture's response; filing it there would misfile the statistic on
    one of its two arms. The released per-replicate fitness of each arm stays on the
    sibling leaf; this leaf holds only what the release states about the contrast.

    The record's ``environment`` is the condition arm and its reference's
    ``environment_reference`` the reference arm. ``contrast_label`` is the source's own
    name for the comparison (the sheet name), verbatim. Every statistic is stored as
    released (a pFDR q-value can exceed 1 before the monotonicity adjustment, and 582
    of Borchert's do), and each is value-or-gap: the reference of a contrast tests
    nothing, so its fields are typed gaps rather than invented null-test values.
    """

    graph_level: str = "global"
    label_name: str = "t_statistic"
    label_statistic_name: str | None = None

    measurement_type: str = Field(
        description="what was compared and how, e.g. 'rbtnseq_gene_fitness_two_sample_t_test'"
    )
    test_name: str = Field(
        description="the test the source names, verbatim (e.g. 'two-sample t test')"
    )
    contrast_label: str = Field(
        description="the source's own label for the comparison, verbatim (a sheet name)"
    )
    t_statistic: float | None = Field(
        description="the released test statistic, verbatim, signed as released. None "
        "ONLY with a ProvenanceGap"
    )
    p_value: float | None = Field(
        description="the released unadjusted p-value, a probability in [0, 1]. None "
        "ONLY with a ProvenanceGap"
    )
    q_value: float | None = Field(
        description="the released multiple-testing q-value, verbatim and not bounded "
        "above (a pFDR q-value can exceed 1 before a monotonicity adjustment). None "
        "ONLY with a ProvenanceGap"
    )
    q_value_method: str | None = Field(
        default=None,
        description="the correction behind q_value, e.g. 'positive_false_discovery_rate'; "
        "required whenever q_value is stored",
    )
    q_value_adjusted: float | None = Field(
        default=None,
        description="a second, adjusted q-value the source also releases, verbatim; None "
        "when the source releases no second q-value",
    )
    q_value_adjustment_method: str | None = Field(
        default=None,
        description="the adjustment behind q_value_adjusted, e.g. 'monotonicity'; "
        "required whenever q_value_adjusted is stored and forbidden otherwise",
    )
    n_replicates_condition: int | None = Field(
        default=None,
        description="biological replicates of the condition arm the test is over",
    )
    n_replicates_reference: int | None = Field(
        default=None,
        description="biological replicates of the reference arm the test is over",
    )

    @model_validator(mode="after")
    def _check_contrast(self) -> "FitnessContrastPhenotype":
        """Value-or-gap statistics, finite values, a probability p, named corrections."""
        _require_value_or_gap(self, ("t_statistic", "p_value", "q_value"))
        for name in ("t_statistic", "p_value", "q_value", "q_value_adjusted"):
            value = getattr(self, name)
            if value is not None and not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value}")
        if self.p_value is not None and not 0.0 <= self.p_value <= 1.0:
            raise ValueError(f"p_value is {self.p_value}, not a probability in [0, 1]")
        for name in ("q_value", "q_value_adjusted"):
            value = getattr(self, name)
            if value is not None and value < 0.0:
                raise ValueError(f"{name} must be non-negative, got {value}")
        if (self.q_value is not None) != (self.q_value_method is not None):
            raise ValueError(
                "q_value and q_value_method are set together or not at all"
            )
        if (self.q_value_adjusted is not None) != (
            self.q_value_adjustment_method is not None
        ):
            raise ValueError(
                "q_value_adjusted and q_value_adjustment_method are set together or not "
                "at all"
            )
        for name in ("n_replicates_condition", "n_replicates_reference"):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value}")
        for name in ("measurement_type", "test_name", "contrast_label"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} cannot be blank")
        return self


class FitnessContrastExperimentReference(ExperimentReference, ModelStrict):
    """The reference arm of a fitness contrast."""

    experiment_reference_type: str = "fitness_contrast"
    phenotype_reference: FitnessContrastPhenotype


class FitnessContrastExperiment(Experiment, ModelStrict):
    """One gene's fitness tested between a condition arm and a reference arm."""

    experiment_type: str = "fitness_contrast"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: FitnessContrastPhenotype


# --------------------------------------------------------------------------- #
# FITNESS CONTRAST BLOCK END (issue #913)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# LIFE CYCLE BLOCK START (De Chiara 2022)
# Progression through the sexual cycle and survival in stationary phase, read as the
# percentage of a culture's cells in a state at a time after the culture was induced
# or entered stationary phase. A time course of one culture is one record.
# --------------------------------------------------------------------------- #
class LifeCycleMeasurementType(StrEnum):
    """What one life-cycle number counts, as a percentage.

    - ``sporulation_efficiency``: asci over all cells counted. De Chiara 2022:
      "Sporulation efficiency was estimated as the number of asci divided by the total
      cell count." A part over its whole, so it lies in [0, 100].
    - ``dyad_fraction``: two-spore asci (dyads) over asci, so a percentage of the
      SPORULATED cells, not of the culture. Undefined when a culture formed no ascus,
      which is why a record carries no dyad key at a time point with no asci.
    - ``stationary_phase_viability``: viable cells over cells at a time after the
      culture entered stationary phase (chronological life span). A percentage
      normalized to controls on the same plate can exceed 100 (De Chiara 2022: "data
      were normalized to four internal controls distributed in each plate"; 37 of its
      released values lie above 100), so it is bounded below only.
    """

    sporulation_efficiency = "sporulation_efficiency"
    dyad_fraction = "dyad_fraction"
    stationary_phase_viability = "stationary_phase_viability"


#: Measurement types that are a part over its whole, so a value above 100 is refused.
LIFE_CYCLE_BOUNDED_PERCENT: frozenset[LifeCycleMeasurementType] = frozenset(
    {
        LifeCycleMeasurementType.sporulation_efficiency,
        LifeCycleMeasurementType.dyad_fraction,
    }
)


class LifeCycleAssay(StrEnum):
    """HOW a life-cycle percentage was read off a culture.

    - ``microscopy_ascus_count``: asci and cells counted under an optical microscope.
    - ``flow_cytometry_scatter``: spores told from vegetative cells by forward and side
      scatter (cell size and granularity) on a flow cytometer, no stain.
    - ``flow_cytometry_viability_stain``: dead cells told from living ones by uptake of
      membrane-impermeable nucleic-acid dyes (propidium iodide, YO-PRO-1).
    """

    microscopy_ascus_count = "microscopy_ascus_count"
    flow_cytometry_scatter = "flow_cytometry_scatter"
    flow_cytometry_viability_stain = "flow_cytometry_viability_stain"


#: The measurement types each assay can produce; a record mixing others is refused.
LIFE_CYCLE_ASSAY_MEASUREMENTS: dict[
    LifeCycleAssay, frozenset[LifeCycleMeasurementType]
] = {
    LifeCycleAssay.microscopy_ascus_count: frozenset(
        {
            LifeCycleMeasurementType.sporulation_efficiency,
            LifeCycleMeasurementType.dyad_fraction,
        }
    ),
    LifeCycleAssay.flow_cytometry_scatter: frozenset(
        {LifeCycleMeasurementType.sporulation_efficiency}
    ),
    LifeCycleAssay.flow_cytometry_viability_stain: frozenset(
        {LifeCycleMeasurementType.stationary_phase_viability}
    ),
}


class LifeCycleTimeUnit(StrEnum):
    """The unit a life-cycle time point is stated in, as the source states it."""

    hour = "h"
    day = "d"


_LIFE_CYCLE_KEY_RE = re.compile(
    r"^(?P<measurement>[a-z_]+)@(?P<time>\d+(?:\.\d+)?)(?P<unit>h|d)$"
)


def life_cycle_key(
    measurement_type: LifeCycleMeasurementType, time: float, unit: LifeCycleTimeUnit
) -> str:
    """The ``life_cycle`` key of one time point: ``<measurement type>@<time><unit>``.

    ``sporulation_efficiency@24h``, ``stationary_phase_viability@35d``. A whole time is
    written without a decimal point, so one time point has one spelling.
    """
    if not math.isfinite(time) or time < 0:
        raise ValueError(f"a life-cycle time point is finite and >= 0, got {time}")
    written = str(int(time)) if float(time).is_integer() else repr(float(time))
    return f"{LifeCycleMeasurementType(measurement_type).value}@{written}{LifeCycleTimeUnit(unit).value}"


def parse_life_cycle_key(
    key: str,
) -> tuple[LifeCycleMeasurementType, float, LifeCycleTimeUnit]:
    """Split a ``life_cycle`` key into (measurement type, time, unit); refuse others.

    The key must also be the canonical spelling ``life_cycle_key`` writes, so
    ``spo@24.0h`` and ``spo@24h`` cannot both name one time point.
    """
    match = _LIFE_CYCLE_KEY_RE.match(key)
    if match is None:
        raise ValueError(
            f"life-cycle key {key!r} is not '<measurement type>@<time><h|d>'"
        )
    measurement = LifeCycleMeasurementType(match.group("measurement"))
    time = float(match.group("time"))
    unit = LifeCycleTimeUnit(match.group("unit"))
    if life_cycle_key(measurement, time, unit) != key:
        raise ValueError(
            f"life-cycle key {key!r} is not canonical; write "
            f"{life_cycle_key(measurement, time, unit)!r}"
        )
    return measurement, time, unit


class LifeCyclePhenotype(Phenotype, ModelStrict):
    """A culture's progression through the life cycle, as percentages over time.

    One record is one culture followed over time by one assay: an isolate in
    sporulation medium counted at 24 h and 72 h, or a stationary-phase culture stained
    at days 7, 21 and 35. ``life_cycle`` maps ``life_cycle_key(...)`` to the released
    percentage, so the time course stays in the record that measured it and each value
    says what it counts and when.

    Why a new leaf rather than an existing one: ``FitnessPhenotype`` is a positive
    growth ratio that clamps non-positive values, ``EnvironmentResponsePhenotype`` is
    one scalar response per record and has no time axis, and a sporulation efficiency
    is neither a growth rate nor a response to an added compound. The class is
    additive: no served record changes.

    Fields beside the values:

    - ``assay``: how the percentages were read; every key's measurement type must be
      one the assay produces (``LIFE_CYCLE_ASSAY_MEASUREMENTS``).
    - ``n_samples`` / ``sample_unit``: independent cultures behind each value, both set
      or both ``None`` (a ``None`` the source does not state is a typed gap).
    - ``cells_per_sample``: cells counted per culture and time point;
      ``cells_per_sample_is_minimum`` marks a source that states a floor (">100 cells")
      rather than a count.
    """

    graph_level: str = "global"
    label_name: str = "life_cycle"
    label_statistic_name: str | None = None

    life_cycle: dict[str, float] = Field(
        description=(
            "'<measurement type>@<time><h|d>' -> percentage of cells, in sorted key "
            "order; a time point the source did not release (or a ratio it left "
            "undefined) is not a key"
        )
    )
    assay: LifeCycleAssay = Field(description="how the percentages were read")
    n_samples: int | None = Field(
        default=None,
        description="independent cultures behind each value; None when not stated",
    )
    sample_unit: SampleUnit | None = Field(
        default=None, description="what one sample in n_samples is"
    )
    cells_per_sample: int | None = Field(
        default=None,
        description="cells counted per culture and time point; None when not stated",
    )
    cells_per_sample_is_minimum: bool = Field(
        default=False,
        description="True when the source states a floor ('>100 cells') rather than a "
        "count; requires cells_per_sample",
    )

    @field_validator("life_cycle", mode="before")
    @classmethod
    def validate_life_cycle(cls, v: Any) -> Any:  # raw pre-validation input
        """Sort the keys; every key canonical, every value a valid percentage."""
        if not isinstance(v, dict):
            raise ValueError(f"life_cycle must be a dict, got {type(v).__name__}")
        if not v:
            raise ValueError("life_cycle cannot be empty")
        for key, value in v.items():
            measurement, _, _ = parse_life_cycle_key(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"life_cycle[{key!r}] is not a number")
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(
                    f"life_cycle[{key!r}] must be a finite percentage >= 0, got {value}"
                )
            if measurement in LIFE_CYCLE_BOUNDED_PERCENT and value > 100.0:
                raise ValueError(
                    f"life_cycle[{key!r}] = {value}: a {measurement.value} is a part of "
                    "its whole and cannot exceed 100"
                )
        return v if isinstance(v, SortedDict) else SortedDict(v)

    @model_validator(mode="after")
    def _check_life_cycle(self) -> "LifeCyclePhenotype":
        """The assay produces every key's measurement; counts are positive and paired."""
        allowed = LIFE_CYCLE_ASSAY_MEASUREMENTS[self.assay]
        for key in self.life_cycle:
            measurement, _, _ = parse_life_cycle_key(key)
            if measurement not in allowed:
                raise ValueError(
                    f"{self.assay.value} does not measure {measurement.value} "
                    f"(key {key!r})"
                )
        if (self.n_samples is None) != (self.sample_unit is None):
            raise ValueError("n_samples and sample_unit are set together or not at all")
        if self.n_samples is not None and self.n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {self.n_samples}")
        if self.cells_per_sample is not None and self.cells_per_sample < 1:
            raise ValueError(
                f"cells_per_sample must be >= 1, got {self.cells_per_sample}"
            )
        if self.cells_per_sample_is_minimum and self.cells_per_sample is None:
            raise ValueError("cells_per_sample_is_minimum requires cells_per_sample")
        return self

    def __repr__(self) -> str:
        """Summary repr naming the assay and the time points."""
        return (
            f"LifeCyclePhenotype(assay={self.assay.value}, "
            f"keys={list(self.life_cycle)})"
        )


class LifeCycleExperimentReference(ExperimentReference, ModelStrict):
    """Reference for a life-cycle experiment; its environment states the protocol."""

    experiment_reference_type: str = "life_cycle"
    environment_reference: CultureEnvironment
    phenotype_reference: LifeCyclePhenotype


class LifeCycleExperiment(Experiment, ModelStrict):
    """One culture's life-cycle time course under one assay and one protocol.

    ``environment`` is a ``CultureEnvironment`` because a sporulation efficiency is
    meaningless without the protocol that induced it (pre-sporulation medium, vessel,
    shaking, inoculum density); declared, not inherited, so pydantic serializes it.
    """

    experiment_type: str = "life_cycle"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    environment: CultureEnvironment
    phenotype: LifeCyclePhenotype


# --------------------------------------------------------------------------- #
# LIFE CYCLE BLOCK END (De Chiara 2022)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# GENOME ARCHITECTURE BLOCK START (Puddu 2019, yeast expansion row 7)
# The REALIZED genome content of one sequenced sample: repeat-array and replicon copy
# numbers, per-chromosome copy number, a telomere-length proxy and a rearrangement
# count, each read off whole-genome sequencing coverage.
# --------------------------------------------------------------------------- #
#: How far a record's ``ANtot`` aggregate may differ from the sum of its own
#: per-chromosome deviations before the record is refused. The aggregate is the source's
#: own column and the per-chromosome values are the source's own columns, so the identity
#: is a property of the RELEASE, not of this schema: measured over all 8,843 released
#: Puddu 2019 colonies the largest disagreement is 3.1e-15, i.e. float noise.
PLOIDY_DEVIATION_ATOL = 1e-6


class GenomeArchitecturePhenotype(Phenotype, ModelStrict):
    """One sequenced sample's genome-architecture profile, keyed by its assay's symbols.

    The quantity is the genome content the sequencing FOUND, as distinct from the edit
    the strain was designed to carry: a kanMX deletion strain of the yeast knockout
    collection is designed as one absent ORF and is realized as that ORF plus whatever
    repeat expansion, plasmid or mitochondrial copy-number change, aneuploidy and
    chromosomal rearrangement the collection accumulated. Puddu et al. 2019 (Nature
    573:416) measured exactly that for 8,843 colonies of the homozygous diploid
    collection, so the designed perturbation lives in ``Genotype`` and this phenotype
    carries the realized architecture.

    Why its own class rather than a field on an existing one. ``CalMorphPhenotype`` and
    ``MorphologyPhenotype`` hold the right SHAPE (named per-sample values plus a
    dispersion map) and the wrong quantities: both are microscopy morphology vocabularies
    and neither can express a copy number per haploid genome. Nothing already in the
    schema carries a per-chromosome copy number at all, which is why the Hoepfner 2014
    background records a typed gap reading "The schema has no per-chromosome copy number,
    so the aneuploidy and the amplification cannot be recorded per strain". This class is
    additive: no served record changes.

    Key semantics, which is the whole point of the class:

    - ``assay`` names an :class:`~torchcell.datamodels.genome_architecture_features.ArchitectureAssay`
      in ``GENOME_ARCHITECTURE_ASSAYS``, and that assay's symbols are the only permitted
      keys. Every symbol DECLARES its unit basis there, because the numbers in one record
      are not in one unit: a repeat copy number is per haploid genome, mtDNA and a plasmid
      are per cell, a chromosome copy number is per cell with 2.0 as the diploid baseline,
      and a telomere proxy is reads per million. A consumer that averages across keys is
      averaging quantities the source never claimed were comparable.
    - A record carries the features its sample was MEASURED for, not necessarily the whole
      vocabulary: ``required`` coverage is the loader's statement, not this class's.
    - ``genome_architecture_sd`` is the dispersion of the same symbols when the stored
      value is a mean over samples (the wild-type reference profile), with
      ``uncertainty_type`` naming WHAT that number is and ``n_samples`` /``sample_unit``
      the design behind it. It is ``None`` for a single sequenced sample, which has no
      dispersion.
    - ``sample_id`` and ``sample_accession`` identify the sequenced sample the numbers
      came from (the colony id and its archive accession). They are part of the
      measurement: two colonies of one strain are two samples, never two replicates to be
      averaged, and the accession is what makes the stored number traceable to the reads.
    """

    graph_level: str = "global"
    label_name: str = "genome_architecture"
    label_statistic_name: str | None = "genome_architecture_sd"
    assay: str = Field(
        description="the registered genome-architecture assay whose vocabulary names "
        "the keys (a key of "
        "torchcell.datamodels.genome_architecture_features.GENOME_ARCHITECTURE_ASSAYS)"
    )
    genome_architecture: dict[str, float] = Field(
        description="per-sample values keyed by the assay's own symbol; each symbol's "
        "unit basis is declared by the assay, so keys are never pooled",
        repr=False,
    )
    genome_architecture_sd: dict[str, float] | None = Field(
        default=None,
        description="dispersion of the same symbols when the value is a mean over "
        "samples; None for a single sequenced sample",
        repr=False,
    )
    uncertainty_type: UncertaintyType | None = Field(
        default=None,
        description="what the numbers in genome_architecture_sd ARE; required with them",
    )
    n_samples: int | None = Field(
        default=None, description="samples the stored values are taken over"
    )
    sample_unit: SampleUnit | None = Field(
        default=None, description="what one sample in n_samples physically is"
    )
    sample_id: str | None = Field(
        default=None,
        description="the source's own identifier of the sequenced sample, verbatim "
        "(Puddu's colony id 'SD0863b'); None for a profile that is not one sample",
    )
    sample_accession: str | None = Field(
        default=None,
        description="the sequence-archive accession of that sample, verbatim "
        "('ERS838232'); None when the source releases none",
    )

    def __repr__(self) -> str:
        """Summary repr instead of dumping the per-feature dict."""
        return (
            f"GenomeArchitecturePhenotype(assay={self.assay!r}, "
            f"features={len(self.genome_architecture)}, sample_id={self.sample_id!r})"
        )

    @property
    def assay_vocabulary(self) -> ArchitectureAssay:
        """The assay this record names, which is the authority on its keys."""
        return architecture_assay(self.assay)

    @model_validator(mode="after")
    def validate_against_the_assay(self) -> "GenomeArchitecturePhenotype":
        """Keys belong to the named assay, values fit their basis, aggregates agree.

        The assay lookup raises on an unregistered name, so a record can never be
        written against a vocabulary this version of the schema does not hold.
        """
        assay = architecture_assay(self.assay)
        if not self.genome_architecture:
            raise ValueError(
                f"genome_architecture cannot be empty (assay {self.assay!r})"
            )
        self._check_keys("genome_architecture", self.genome_architecture, assay)
        for symbol, value in self.genome_architecture.items():
            assay.validate_value(symbol, float(value))
        if self.genome_architecture_sd is not None:
            self._check_keys(
                "genome_architecture_sd", self.genome_architecture_sd, assay
            )
            for symbol, value in self.genome_architecture_sd.items():
                if not math.isfinite(float(value)) or float(value) < 0.0:
                    raise ValueError(
                        f"genome_architecture_sd[{symbol}] must be a finite "
                        f"non-negative dispersion, got {value}"
                    )
            if self.uncertainty_type is None:
                raise ValueError(
                    "genome_architecture_sd needs uncertainty_type to say what the "
                    "number is (a sample SD and a standard error convert differently)"
                )
        elif self.uncertainty_type is not None:
            raise ValueError(
                "uncertainty_type names the kind of a dispersion this record does not "
                "carry; leave it None"
            )
        self._check_ploidy_deviation(assay)
        return self

    @staticmethod
    def _check_keys(
        field: str, values: dict[str, float], assay: ArchitectureAssay
    ) -> None:
        """Every key is a feature of the named assay."""
        permitted = frozenset(assay.by_symbol)
        outside = sorted(set(values) - permitted)
        if outside:
            raise ValueError(
                f"{field}: {outside} are not features of assay {assay.name}; it "
                f"declares {len(permitted)} symbols"
            )

    def _check_ploidy_deviation(self, assay: ArchitectureAssay) -> None:
        """A stored ploidy-deviation aggregate equals the deviations it aggregates.

        Only checked when the record carries BOTH the aggregate and every chromosome it
        sums over: a reference profile that states the aggregate alone is stating what
        the source published, not a derived sum.
        """
        aggregates = assay.symbols_with_basis(ArchitectureBasis.ploidy_deviation_units)
        chromosomes = assay.symbols_with_basis(
            ArchitectureBasis.chromosome_copies_per_cell
        )
        if not aggregates or not chromosomes <= set(self.genome_architecture):
            return
        expected = sum(
            abs(float(self.genome_architecture[symbol]) - 2.0) for symbol in chromosomes
        )
        for symbol in aggregates & set(self.genome_architecture):
            stored = float(self.genome_architecture[symbol])
            if abs(stored - expected) > PLOIDY_DEVIATION_ATOL:
                raise ValueError(
                    f"{symbol} is {stored} but the record's {len(chromosomes)} "
                    f"chromosome copy numbers deviate from 2.0 by {expected} in total"
                )


class GenomeArchitectureExperimentReference(ExperimentReference, ModelStrict):
    """Reference profile for a genome-architecture experiment.

    ``genome_reference`` is a ``StrainReferenceGenome`` so the diploid baseline every
    chromosome copy number is read against, and the background alleles the collection
    carries, are stated rather than implied.
    """

    experiment_reference_type: str = "genome_architecture"
    genome_reference: StrainReferenceGenome
    phenotype_reference: GenomeArchitecturePhenotype


class GenomeArchitectureExperiment(Experiment, ModelStrict):
    """One sequenced sample's realized genome architecture under a designed genotype."""

    experiment_type: str = "genome_architecture"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: GenomeArchitecturePhenotype


# --------------------------------------------------------------------------- #
# GENOME ARCHITECTURE BLOCK END (Puddu 2019, yeast expansion row 7)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# begin ADDITIVE (#1457 Faure 2022): a protein-fragment complementation readout.
#
# ddPCA reads a protein variant by GROWTH: the variant is fused to one fragment of a
# reporter enzyme (methotrexate-resistant DHFR), the pooled library grows under
# selection for the reconstituted enzyme, and deep sequencing of the variant before
# and after selection gives a log enrichment against the wild-type sequence. Three
# existing homes would each misname it:
#
#   - ``FitnessPhenotype`` is a strictly positive ko/wt growth-rate RATIO that clamps
#     a non-positive value to 0; this number is a natural-log enrichment relative to
#     the wild type and is negative for most variants.
#   - ``EnvironmentResponsePhenotype`` scores a strain's response to an environmental
#     edit. The methotrexate here is the selection that makes the reporter readable,
#     identical on every record; the independent variable is the protein sequence,
#     and what the growth reports is a molecular quantity (complex concentration or
#     free protein concentration), not drug sensitivity.
#   - ``PooledSortSeqExpressionPhenotype`` is the same pooled-library shape read by a
#     different instrument (a sorter and bins, not a growth selection), so the two
#     numbers are not convertible without the conversion being written down.
#
# The leaf keeps the two assays of the technology on ONE class and separates them by
# ``assay``, because BindingPCA and AbundancePCA are the same physical measurement
# (growth-coupled DHFR complementation, read by sequencing) that differ in which
# partner carries the second fragment.
#
# It is also the ONE leaf of the technology across sources (owner ruling, 2026-12-07):
# deepPCA (Diss and Lehner 2018, #1411) is the same DHFR selection read by the same
# sequencing, released per replicate with its input and output counts and scored as
# generations relative to the wild type instead of as a log enrichment. So the scale is
# a stated member (``ProteinFragmentComplementationScoreScale``), both partners are
# fields, and the counts, the library label and the replicate label are optional.
# --------------------------------------------------------------------------- #
class ProteinFragmentComplementationAssay(StrEnum):
    """WHICH complementation design a growth-coupled PCA reading comes from.

    - ``binding_pca``: the variant and an interaction partner each carry one reporter
      fragment, so growth reports the concentration of the complex.
    - ``abundance_pca``: only the variant is fused; the other fragment is expressed
      free and at high level, so growth reports the variant's own concentration.
    """

    binding_pca = "binding_pca"
    abundance_pca = "abundance_pca"


class ProteinFragmentComplementationScoreScale(StrEnum):
    """ON WHAT SCALE a growth-coupled complementation score is released.

    Every score of this technology is one variant's growth in the selection, computed
    from its frequency in the input and the output population and normalized to the
    wild type. Sources differ in the arithmetic, so the scale is a stated member, never
    a field name:

    - ``log_enrichment_relative_to_wild_type``: the natural logarithm of the variant's
      output/input frequency ratio minus the wild type's (DiMSum fitness, Faure 2022).
      Signed; the wild type reads 0.
    - ``generations_relative_to_wild_type``: the variant's number of generations in the
      competition divided by the wild type's (the deepPCA PPI score, Diss and Lehner
      2018). The wild type reads 1.

    The two are monotone readings of the same growth, but one is a difference of logs
    and the other a ratio of doublings, so converting between them needs the number of
    wild-type generations of the competition and is never done on the record.
    """

    log_enrichment_relative_to_wild_type = "log_enrichment_relative_to_wild_type"
    generations_relative_to_wild_type = "generations_relative_to_wild_type"


class ProteinFragmentComplementationPhenotype(Phenotype, ModelStrict):
    """Growth-coupled complementation score of ONE protein variant in a pooled library.

    ``pca_score`` is the estimate AS RELEASED, on ``score_scale`` and defined in words
    by ``score_units`` (Faure 2022: the DiMSum fitness, the natural log of the variant's
    output/input read-frequency ratio normalized to the wild type, merged over
    replicates, 0 for the wild type; Diss and Lehner 2018: the number of generations of
    the variant relative to the wild-type interaction, 1 for the wild type). Nothing is
    rescaled. ``growth_rate`` is the source's own linear transform of the score into a
    rate, stored beside it when the release carries both; it is ``None`` when the
    release gives no rate.

    ``interactor_a`` names the protein whose variants the library carries, and
    ``interactor_b`` the partner carrying the second reporter fragment, both in the
    source's words. ``interactor_b`` is ``None`` for ``abundance_pca``, which has no
    partner. When both partners are mutated (a trans library) the order is the
    source's; which variant of each the strain carries is the genotype's statement.

    ``input_count`` and ``output_count`` are the released observations behind the
    score, in ``count_unit`` (reads, or unique molecular identifiers). Each is a value
    or a typed ``ProvenanceGap``: a release that carries only the merged score gaps
    both, and a reference fixed by the score's normalization gaps them as well.
    ``library_id`` is the source's own label for the variant library when a release
    carries more than one under the same partners.

    ``replicate_id`` says which ONE replicate selection the record is, when the release
    is per replicate; ``n_samples`` and ``sample_unit`` state the replicate design of a
    record that is an aggregate. A record is one or the other, never both.
    ``variant_hamming_distance`` is the released count of amino-acid differences from
    the wild-type sequence (0 for the wild type, 1 for a single, 2 for a double).

    The uncertainty ontology is ``FitnessPhenotype``'s: the released number and its
    type, the replicate design, and the derived ``pca_score_se``.
    """

    graph_level: str = "global"
    label_name: str = "pca_score"
    label_statistic_name: str | None = "pca_score_se"

    assay: ProteinFragmentComplementationAssay = Field(
        description="which complementation design the reading comes from"
    )
    reporter_enzyme: str = Field(
        description="the split reporter whose reconstitution couples the trait to "
        "growth, verbatim (e.g. 'DHFR')"
    )
    interactor_a: str = Field(
        description="the protein whose variants the library carries, verbatim (e.g. "
        "'GRB2-SH3', 'Fos')"
    )
    interactor_b: str | None = Field(
        default=None,
        description="the partner carrying the second reporter fragment in a binding_pca "
        "reading, verbatim (e.g. 'GAB2', 'Jun'); None for abundance_pca",
    )
    score_scale: ProteinFragmentComplementationScoreScale = Field(
        description="the scale pca_score is released on, and so what the wild type reads"
    )
    pca_score: float | None = Field(
        description="the released score, on score_scale, defined by score_units. None "
        "ONLY with a ProvenanceGap"
    )
    pca_score_se: float | None = Field(
        default=None,
        description="standard error of pca_score (derived, ML-facing statistic)",
    )
    pca_score_uncertainty: float | None = Field(
        default=None,
        description="source-reported uncertainty of pca_score, verbatim (meaning "
        "given by pca_score_uncertainty_type)",
    )
    pca_score_uncertainty_type: UncertaintyType | None = Field(
        default=None, description="what pca_score_uncertainty IS (standard_error, ...)"
    )
    growth_rate: float | None = Field(
        default=None,
        description="the source's growth rate inferred from the same reads, in "
        "growth_rate_units; None when the release carries no rate",
    )
    growth_rate_uncertainty: float | None = Field(
        default=None, description="source-reported uncertainty of growth_rate, verbatim"
    )
    growth_rate_uncertainty_type: UncertaintyType | None = Field(
        default=None, description="what growth_rate_uncertainty IS"
    )
    n_samples: int | None = Field(
        default=None,
        description="number of independent replicate selections the estimate merges",
    )
    sample_unit: SampleUnit | None = Field(
        default=None,
        description="what one sample in n_samples is (biological_replicate, ...)",
    )
    variant_hamming_distance: int | None = Field(
        default=None,
        description="released number of amino-acid differences between the measured "
        "variant and the wild-type sequence (0 = wild type); None when unreleased",
    )
    score_units: str = Field(
        description="human-readable definition of pca_score: what is counted, how the "
        "input and output are combined, and what it is normalized against"
    )
    growth_rate_units: str | None = Field(
        default=None,
        description="units of growth_rate; required whenever growth_rate is set",
    )
    input_count: int | None = Field(
        default=None,
        description="observations of this variant in the input (pre-selection) "
        "population, as released, in count_unit. None ONLY with a ProvenanceGap",
    )
    output_count: int | None = Field(
        default=None,
        description="observations of this variant in the output (post-selection) "
        "population, as released, in count_unit. None ONLY with a ProvenanceGap",
    )
    count_unit: str | None = Field(
        default=None,
        description="what input_count and output_count count, e.g. 'reads' or 'unique "
        "UMIs'; set exactly when a count is stored",
    )
    library_id: str | None = Field(
        default=None,
        description="the source's own label for the variant library the record was "
        "selected in, when one publication releases more than one; None otherwise",
    )
    replicate_id: str | None = Field(
        default=None,
        description="which ONE replicate selection this record is, when the release is "
        "per replicate: the source's own replicate label where it prints one, otherwise "
        "the replicate's position in the release. None on a record that states an "
        "aggregate over replicates",
    )

    @field_validator("pca_score", "growth_rate")
    def validate_finite(cls, v: float | None) -> float | None:
        """Reject a non-finite estimate (NaN or infinity is not a measurement)."""
        if v is not None and not math.isfinite(v):
            raise ValueError(f"a released estimate must be finite, got {v}")
        return v

    @field_validator("n_samples")
    def validate_n_samples(cls, v: int | None) -> int | None:
        """n_samples is a positive integer or None."""
        if v is not None and (not isinstance(v, int) or v < 1):
            raise ValueError(f"n_samples must be a positive integer or None, got: {v}")
        return v

    @field_validator("variant_hamming_distance")
    def validate_hamming(cls, v: int | None) -> int | None:
        """A Hamming distance is a non-negative count."""
        if v is not None and v < 0:
            raise ValueError(f"variant_hamming_distance must be >= 0, got {v}")
        return v

    @model_validator(mode="before")
    @classmethod
    def _fill_pca_score_se(cls, data: Any) -> Any:
        """Derive the ML-facing SE from the reported uncertainty (frozen -> fill first)."""
        if not isinstance(data, dict):
            return data
        unc = data.get("pca_score_uncertainty")
        typ = data.get("pca_score_uncertainty_type")
        if unc is None or typ is None or data.get("pca_score_se") is not None:
            return data
        typ = UncertaintyType(typ)
        n = data.get("n_samples")
        if typ in (UncertaintyType.sample_sd, UncertaintyType.variance) and n is None:
            return data
        data["pca_score_se"] = derive_se(unc, typ, n)
        return data

    @model_validator(mode="after")
    def _check(self) -> "ProteinFragmentComplementationPhenotype":
        """Value-or-gap, labelled uncertainties, a partner exactly when one is read."""
        _require_value_or_gap(self, ("pca_score", "input_count", "output_count"))
        for name in ("reporter_enzyme", "score_units", "interactor_a"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} cannot be empty")
        for name in ("input_count", "output_count"):
            count = getattr(self, name)
            if count is not None and count < 0:
                raise ValueError(f"{name} must be non-negative, got {count}")
        counted = self.input_count is not None or self.output_count is not None
        if counted != (self.count_unit is not None):
            raise ValueError("count_unit is set exactly when a count is stored")
        for name in ("count_unit", "library_id", "replicate_id"):
            label = getattr(self, name)
            if label is not None and not label.strip():
                raise ValueError(f"{name} is a released label or None, never blank")
        if self.replicate_id is not None and self.n_samples is not None:
            raise ValueError(
                "a record is one replicate (replicate_id) or an aggregate (n_samples), "
                "never both"
            )
        binding = self.assay is ProteinFragmentComplementationAssay.binding_pca
        if binding != (self.interactor_b is not None):
            raise ValueError(
                "interactor_b is stated for binding_pca and None for abundance_pca, "
                f"got assay={self.assay.value!r} partner={self.interactor_b!r}"
            )
        if self.interactor_b is not None and not self.interactor_b.strip():
            raise ValueError("interactor_b is a released name or None, never blank")
        if (self.growth_rate is None) != (self.growth_rate_units is None):
            raise ValueError("growth_rate and growth_rate_units are set together")
        if self.growth_rate is None and self.growth_rate_uncertainty is not None:
            raise ValueError("growth_rate_uncertainty needs a growth_rate")
        for name in ("pca_score", "growth_rate"):
            unc = getattr(self, f"{name}_uncertainty")
            typ = getattr(self, f"{name}_uncertainty_type")
            if (unc is None) != (typ is None):
                raise ValueError(
                    f"{name}_uncertainty and its type must both be set or both be "
                    "None (no unlabelled uncertainty)"
                )
            if typ in (UncertaintyType.sample_sd, UncertaintyType.variance) and (
                self.n_samples is None or self.sample_unit is None
            ):
                raise ValueError(f"n_samples and sample_unit are required for {typ}")
        return self


class ProteinFragmentComplementationExperimentReference(
    ExperimentReference, ModelStrict
):
    """Reference context for a protein-fragment complementation experiment."""

    experiment_reference_type: str = "protein_fragment_complementation"
    phenotype_reference: ProteinFragmentComplementationPhenotype


class ProteinFragmentComplementationExperiment(Experiment, ModelStrict):
    """Experiment measuring one protein variant's growth-coupled PCA fitness."""

    experiment_type: str = "protein_fragment_complementation"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: ProteinFragmentComplementationPhenotype


# --------------------------------------------------------------------------- #
# end ADDITIVE (#1457 Faure 2022)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# RELEASED LOCUS BLOCK START (owner ruling 2026-12-07, schema audit P7) -- ADDITIVE
#
# One sub-model for a coordinate a release prints, shared by every call-set leaf:
# nucleosome centers (Brogaard 2012, #1472, the anchor), ChIP-exo peaks (#1455) and
# transcript isoforms (#1515). Each leaf keeps its own call class for its own scores
# and counts, and derives it from ``ReleasedLocus``; each leaf's phenotype names its
# build and its counting convention once, in ``ReleasedGenomeBuild``.
# --------------------------------------------------------------------------- #


class CoordinateConvention(StrEnum):
    """How a release counts the coordinates it prints.

    - ``zero_based_half_open``: the first base of a chromosome is 0 and an interval
      ends one past its last base (BED). A single coordinate is the 0-based index of
      its base.
    - ``one_based_closed``: the first base is 1 and an interval includes its end
      (GFF, VCF, SGD). A single coordinate is the 1-based index of its base.

    The member is sourced from the release (its format or its own statement). A
    release that states neither carries a typed gap, never a guessed member.
    """

    zero_based_half_open = "zero_based_half_open"
    one_based_closed = "one_based_closed"


class ReleasedGenomeBuild(ProvenanceGapMixin):
    """The genome build a release names for its coordinates, and how they count.

    A released coordinate is a number on a build the authors aligned to, counted the
    way their file format counts. Both facts belong to the release, not to the
    genomes tier: ``name`` is the build as the source names it (``'UCSC SAC2'``,
    ``'sacCer3'``), a released name and deliberately not an ``AssemblySet`` id, because
    placing a released coordinate on a deposited assembly set is the genome layer's
    act, made downstream, never the loader's. ``coordinate_convention`` is stated once
    here rather than on every locus: one released table has one convention, and a
    release that does not state it needs one typed gap, not one per row.
    """

    name: str = Field(
        description="the genome build as the source names it, verbatim; the released "
        "name, not an assembly-set id"
    )
    coordinate_convention: CoordinateConvention | None = Field(
        description="how the release counts its coordinates; None only with a "
        "ProvenanceGap(field='coordinate_convention') when the release states none"
    )

    @model_validator(mode="after")
    def _check_build(self) -> "ReleasedGenomeBuild":
        """The build is named verbatim and the convention is stated or gapped."""
        if not self.name or self.name != self.name.strip():
            raise ValueError(
                f"ReleasedGenomeBuild needs a verbatim build name, got {self.name!r}"
            )
        _require_value_or_gap(self, ("coordinate_convention",))
        return self


class ReleasedLocus(ModelStrict):
    """One location on a genome, in the coordinates its release prints.

    ``chromosome`` is the chromosome name the release writes. ``start`` and ``end``
    are the release's coordinate columns verbatim, counted the way the owning
    phenotype's ``ReleasedGenomeBuild`` states. A release that prints one coordinate
    per row (a point, such as a nucleosome center) sets ``start`` and leaves ``end``
    ``None``; a release that prints an interval sets both, lower coordinate first.
    ``strand`` is the strand the release prints, ``None`` when it prints none.

    Deliberately not a :class:`GenomicSpan`: that class is 1-based on a deposited
    assembly set, and placing a released coordinate on an assembly is the genome
    layer's act. A call-set leaf derives its call class from this one and adds its own
    scores, counts and labels.
    """

    chromosome: str = Field(description="the chromosome name as the release writes it")
    start: int = Field(
        description="the release's coordinate verbatim: the position of a point "
        "locus, or the lower coordinate of an interval"
    )
    end: int | None = Field(
        default=None,
        description="the upper coordinate of an interval, verbatim; None for a point "
        "locus, where the release prints one coordinate",
    )
    strand: Literal["+", "-"] | None = Field(
        default=None,
        description="the strand the release prints; None when it prints none",
    )

    @model_validator(mode="after")
    def _check_locus(self) -> "ReleasedLocus":
        """A named chromosome and ordered, non-negative coordinates."""
        if not self.chromosome or self.chromosome != self.chromosome.strip():
            raise ValueError(
                f"{type(self).__name__} needs a verbatim chromosome name, got "
                f"{self.chromosome!r}"
            )
        if self.start < 0:
            raise ValueError(
                f"{type(self).__name__} needs a non-negative start, got {self.start}"
            )
        if self.end is not None and self.end < self.start:
            raise ValueError(
                f"{type(self).__name__} needs start <= end, got "
                f"{self.start}..{self.end}"
            )
        return self


def _check_released_loci(
    build: ReleasedGenomeBuild, loci: Sequence[ReleasedLocus]
) -> None:
    """Raise when a locus cannot be read under the build's stated convention.

    ``one_based_closed`` has no coordinate 0; ``zero_based_half_open`` has no empty
    interval, so an ``end`` must exceed its ``start``. A gapped convention checks
    nothing: the coordinates are stored as printed.
    """
    convention = build.coordinate_convention
    if convention is None:
        return
    for locus in loci:
        if convention is CoordinateConvention.one_based_closed and locus.start < 1:
            raise ValueError(
                f"{locus.chromosome}:{locus.start} is not a one_based_closed coordinate"
            )
        if (
            convention is CoordinateConvention.zero_based_half_open
            and locus.end is not None
            and locus.end <= locus.start
        ):
            raise ValueError(
                f"{locus.chromosome}:{locus.start}..{locus.end} is an empty "
                "zero_based_half_open interval"
            )


# --------------------------------------------------------------------------- #
# RELEASED LOCUS BLOCK END (owner ruling 2026-12-07)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# NUCLEOSOME POSITION BLOCK START (Brogaard 2012, issue #1469) -- ADDITIVE
# --------------------------------------------------------------------------- #


class NucleosomeMapKind(StrEnum):
    """Which selection of called nucleosome centers a released map is.

    One mapping data set yields more than one released list of centers, and the
    lists differ in the rule that admitted a position, not in the measurement:

    - ``unique``: at most one nucleosome per stretch of DNA, chosen so that two
      neighbors overlap by no more than a stated number of base pairs (Brogaard
      2012: 40 bp).
    - ``redundant``: every position whose score-to-noise ratio passes a threshold,
      so alternative overlapping positions of one nucleosome are all listed.
    """

    unique = "unique"
    redundant = "redundant"


class NucleosomeCall(ReleasedLocus):
    """One called nucleosome center: a released point locus and its two scores.

    The location is the shared :class:`ReleasedLocus`: ``chromosome`` and ``start``
    are the release's chromosome and position columns verbatim, ``end`` is ``None``
    because a center is one coordinate, and ``strand`` is ``None`` because a center
    has none. ``ncp_score`` is the nucleosome center positioning score of the
    chemical-cleavage deconvolution and ``ncp_score_noise_ratio`` its ratio to the
    local noise estimate, both as printed.
    """

    ncp_score: float = Field(
        description="nucleosome center positioning (NCP) score at the position, verbatim"
    )
    ncp_score_noise_ratio: float = Field(
        description="NCP score divided by the noise estimate at the position, verbatim"
    )

    @model_validator(mode="after")
    def _check_call(self) -> "NucleosomeCall":
        """A point locus with finite, non-negative scores."""
        if self.end is not None or self.strand is not None:
            raise ValueError(
                "NucleosomeCall is a point locus: end and strand stay None, got "
                f"end={self.end!r}, strand={self.strand!r}"
            )
        for name in ("ncp_score", "ncp_score_noise_ratio"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(
                    f"NucleosomeCall.{name} must be finite and non-negative, got "
                    f"{value}"
                )
        return self


class NucleosomePositionPhenotype(Phenotype, ModelStrict):
    """The nucleosome centers one chemical-cleavage map calls across a genome.

    The quantity is where nucleosome centers sit on the genome of one strain in one
    culture condition, read out by site-directed hydroxyl-radical cleavage from a
    cysteine engineered into histone H4 and a deconvolution of the cleavage pattern
    into a nucleosome center positioning (NCP) score per position. Brogaard et al.
    2012 (Nature 486:496) released two lists of called centers from one combined data
    set, a unique map and a redundant map, each row a chromosome, a position, the NCP
    score and the NCP score-to-noise ratio.

    Why its own class. No served phenotype holds a genomic coordinate: the
    expression, proteome and morphology families are keyed by a gene or a feature
    symbol, and ``GenomeArchitecturePhenotype`` holds copy numbers of named features.
    A nucleosome center is a coordinate with a score, so it fits no gene-keyed dict.
    The scores are those of the chemical method, which is why the call fields carry
    its names: a micrococcal-nuclease map measures protected fragments, a different
    technology with a different score, and is a sibling leaf, not a mode of this one.
    This class is additive: no served record changes.

    One record is one released map, the whole list of calls under one selection rule.
    The sample is the mapped culture population, so the calls are features of one
    measurement and not separate experiments: every call shares the genotype, the
    environment and the combined cleavage data. Two maps released from the same data
    are two records, kept apart by ``map_kind``, and neither is derived here from the
    other. A table the source deposited more than once with different rows (Brogaard
    2012's author-manuscript and version-of-record copies) is one record per deposited
    file, kept apart by ``call_ref``.

    - ``nucleosomes`` are the calls in release order. ``None`` only beside a typed
      gap, which is how a reference states that no map of the untagged parent exists.
    - ``genome_build`` is the shared :class:`ReleasedGenomeBuild`: the build the
      source names for its coordinates and the convention they count in.
    - ``call_ref`` is the sha256-pinned released table the calls are read from, the
      pointer ``NaturalLossOfFunctionPerturbation.call_ref`` uses for its matrix.
      ``None`` exactly when ``nucleosomes`` is ``None``.
    - ``n_samples`` counts the independent mapping experiments whose cleavage data
      were combined into the map.

    The growth phase the culture was harvested in is not a field here: it is a
    property of the culture and is stated in ``Environment.growth_phase``.
    """

    graph_level: str = "global"
    label_name: str = "nucleosomes"
    label_statistic_name: str | None = None
    map_kind: NucleosomeMapKind = Field(
        description="which selection of called centers this map is"
    )
    genome_build: ReleasedGenomeBuild = Field(
        description="the genome build the source names for its coordinates and the "
        "convention they count in"
    )
    nucleosomes: list[NucleosomeCall] | None = Field(
        description="the called nucleosome centers of this map, in release order; "
        "None only with a ProvenanceGap(field='nucleosomes')",
        repr=False,
    )
    call_ref: ArtifactRef | None = Field(
        default=None,
        description="the sha256-pinned released table the calls are read from; None "
        "exactly when nucleosomes is None",
    )
    n_samples: int | None = Field(
        default=None,
        description="independent mapping experiments whose cleavage data were "
        "combined into the map",
    )

    def __repr__(self) -> str:
        """Summary repr instead of dumping the call list."""
        n_calls = None if self.nucleosomes is None else len(self.nucleosomes)
        return (
            f"NucleosomePositionPhenotype(map_kind={self.map_kind.value!r}, "
            f"genome_build={self.genome_build.name!r}, nucleosomes={n_calls})"
        )

    @model_validator(mode="after")
    def _check_map(self) -> "NucleosomePositionPhenotype":
        """The calls are stated or gapped and readable, the count is positive."""
        _require_value_or_gap(self, ("nucleosomes",))
        if (self.call_ref is None) != (self.nucleosomes is None):
            raise ValueError(
                "call_ref names the released table the calls are read from: it is "
                "set exactly when nucleosomes is set"
            )
        if self.nucleosomes is not None:
            _check_released_loci(self.genome_build, self.nucleosomes)
        if self.n_samples is not None and self.n_samples < 1:
            raise ValueError(f"n_samples must be at least 1, got {self.n_samples}")
        return self


class NucleosomePositionExperimentReference(ExperimentReference, ModelStrict):
    """Reference for a nucleosome-position experiment.

    ``genome_reference`` is a ``StrainReferenceGenome`` so the background the mapped
    strain was engineered in is stated. The reference phenotype is the map of that
    untagged parent, which the chemical method cannot produce (cleavage needs the
    engineered cysteine), so it carries a typed gap on ``nucleosomes``.
    """

    experiment_reference_type: str = "nucleosome_position"
    genome_reference: StrainReferenceGenome
    phenotype_reference: NucleosomePositionPhenotype


class NucleosomePositionExperiment(Experiment, ModelStrict):
    """One released nucleosome-center map of one strain in one culture condition."""

    experiment_type: str = "nucleosome_position"
    phenotype: NucleosomePositionPhenotype


# --------------------------------------------------------------------------- #
# NUCLEOSOME POSITION BLOCK END (Brogaard 2012, issue #1469)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# SINGLE-CELL NORMALIZED EXPRESSION BLOCK START (issue #1292). ADDITIVE: a new leaf
# under ``Phenotype``, the sibling of ``SingleCellExpressionPhenotype``, with its own
# experiment pair. Nothing above this block changes.
#
# Nadal-Ribelles 2019 (Nat. Microbiol. 4:683, GEO GSE122392) releases its yscRNA-seq
# single cells as a "Table for normalized express value per gene per cell": each
# value is a cell's UMI count of a transcript feature scaled by that cell's size
# factor, a non-negative real number. ``SingleCellExpressionPhenotype`` holds integer
# UMI counts of the 10x Chromium 3' assay and refuses any other number or platform;
# ``RNASeqExpressionPhenotype`` requires TPM beside read counts; and
# ``MrnaNumberFractionPhenotype`` is a fraction in [0, 1]. Dividing the released value
# by the cell's smallest positive value does give integers, but that is a conversion
# the loader would be making, not the quantity the release holds, so the leaf below
# stores the released number and the conversion stays a modeling-time step.
# --------------------------------------------------------------------------- #
class SingleCellNormalizedExpressionPhenotype(Phenotype, ModelStrict):
    """Per-feature normalized expression of single cells, as the release prints it.

    The physical measurement is plate-based single-cell RNA-seq with unique molecular
    identifiers (yscRNA-seq: FACS index-sorted cells, template-switching 5' UMI
    libraries, ERCC spike-ins), released after the authors' cell-wise normalization
    and WITHOUT the integer counts. ``normalized_expression`` is that released number:
    non-negative, linear (not log), in the release's own scale.

    Key semantics:

    - A key is a released feature name, verbatim (``YAL067C``, ``SUT432``,
      ``YIR036W-A, YIR037W`` for a transcript the annotation assigns to two ORFs).
    - The value is a LIST: one number per released row of that name, in release row
      order. A release may print one name on more than one row (Nadal-Ribelles 2019
      prints 25 names on two rows each); every row is kept, none is summed or dropped,
      and a name released once has a one-element list.
    - ``0.0`` is a released value (no molecule of that feature counted in the cell),
      not a missing one, so every released row is a stored number.

    ``n_cells`` is how many cells the stored numbers are taken over and ``cell_ids``
    names them by the release's own cell labels, in release column order. A record of
    one cell has ``n_cells == 1`` and stores that cell's column verbatim. A
    ``phenotype_reference`` over several cells stores the per-row arithmetic mean of
    their released values, a reference summary the loader computes and names.

    ``normalization`` is the closed vocabulary of the scaling the release applied and
    ``measurement_type`` the leaf's one assay tag. A different single-cell platform or
    a different released quantity (log-transformed, imputed, regressed) is a sibling
    leaf or a new vocabulary member with its own record, never a second meaning of
    this field.

    Provenance: Nadal-Ribelles et al. 2019, Nat. Microbiol. See
    ``[[torchcell.datasets.scerevisiae.nadal_ribelles2019]]``.
    """

    graph_level: str = "node"
    label_name: str = "normalized_expression"
    label_statistic_name: str | None = None

    normalized_expression: dict[str, list[float]] = Field(
        description=(
            "SortedDict of released feature name -> the normalized expression of each "
            "released row of that name, in release row order (one element for a name "
            "released once); non-negative, linear, zeros stored"
        ),
        repr=False,
    )
    n_cells: int = Field(
        description="number of cells the values are taken over: 1 for a single cell, "
        "more for a reference that averages cells"
    )
    cell_ids: list[str] = Field(
        description="the release's own labels of those cells, in release column order",
        repr=False,
    )
    normalization: Literal["deseq2_median_ratio_size_factor"] = Field(
        description="the cell-wise scaling the release applied to the UMI counts: "
        "division by the cell's DESeq2 median-ratio size factor"
    )
    measurement_type: Literal["yscrnaseq_normalized_umi_count"] = Field(
        default="yscrnaseq_normalized_umi_count",
        description="the leaf's one assay tag: yscRNA-seq (plate-sorted single cells, "
        "5' UMI libraries) UMI counts per transcript feature after cell-wise "
        "normalization; another platform is a sibling leaf, not another tag",
    )

    def __repr__(self) -> str:
        """Summary repr instead of dumping the per-feature dict."""
        return (
            f"SingleCellNormalizedExpressionPhenotype("
            f"features={len(self.normalized_expression)}, n_cells={self.n_cells})"
        )

    @field_validator("normalized_expression", mode="before")
    @classmethod
    def convert_and_validate_expression(cls, v: Any) -> Any:  # raw pre-validation input
        """Coerce to a SortedDict; refuse an empty map, an empty row list, and any
        value that is not a finite non-negative number.
        """
        if not isinstance(v, dict):
            raise ValueError(
                "normalized_expression must be a per-feature dict, got "
                f"{type(v).__name__}"
            )
        if not v:
            raise ValueError("normalized_expression cannot be empty")
        if not isinstance(v, SortedDict):
            v = SortedDict(v)
        for key, rows in v.items():
            if not isinstance(rows, list) or not rows:
                raise ValueError(
                    f"normalized_expression for {key} must be a non-empty list of the "
                    f"feature's released rows, got {rows!r}"
                )
            for value in rows:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(
                        f"normalized_expression for {key} is not a number: {value!r}"
                    )
                if not math.isfinite(value) or value < 0.0:
                    raise ValueError(
                        f"normalized_expression for {key} must be finite and "
                        f"non-negative, got {value}"
                    )
        return v

    @model_validator(mode="after")
    def _check_cells(self) -> "SingleCellNormalizedExpressionPhenotype":
        """``cell_ids`` lists ``n_cells`` distinct, non-blank cell labels."""
        if self.n_cells < 1:
            raise ValueError(f"n_cells must be a positive integer, got {self.n_cells}")
        if len(self.cell_ids) != self.n_cells:
            raise ValueError(
                f"cell_ids lists {len(self.cell_ids)} cells for n_cells {self.n_cells}"
            )
        if any(not cell.strip() for cell in self.cell_ids):
            raise ValueError("cell_ids holds a blank cell label")
        if len(set(self.cell_ids)) != self.n_cells:
            raise ValueError("a cell label repeats in cell_ids")
        return self


class SingleCellNormalizedExpressionExperimentReference(
    ExperimentReference, ModelStrict
):
    """Reference context for a single-cell normalized-expression experiment."""

    experiment_reference_type: str = "single_cell_normalized_expression"
    phenotype_reference: SingleCellNormalizedExpressionPhenotype


class SingleCellNormalizedExpressionExperiment(Experiment, ModelStrict):
    """One single cell's transcriptome, released as normalized expression values."""

    experiment_type: str = "single_cell_normalized_expression"
    genotype: Genotype | list[Genotype,]  # type: ignore[assignment]  # pydantic intentionally widens base Genotype field in subclass
    phenotype: SingleCellNormalizedExpressionPhenotype


# --------------------------------------------------------------------------- #
# SINGLE-CELL NORMALIZED EXPRESSION BLOCK END (issue #1292)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# RNA-SEQ LOG EXPRESSION BLOCK START (Nagalakshmi 2008, issue #1512) -- ADDITIVE
#
# ``RNASeqLogExpressionPhenotype`` is the leaf pull request #1303 (Grossbach 2022) adds,
# carried here with the identical body so that whichever branch lands second resolves
# to one definition (the Jakobson 2025 precedent). This branch depends on #1303 for it
# and adds only the experiment pair below, which #1303 does not have: its pair narrows
# the genotype to a segregant mosaic.
# --------------------------------------------------------------------------- #


class RNASeqLogExpressionPhenotype(Phenotype, ModelStrict):
    """Per-gene normalized RNA-seq expression on a log2 scale, as released.

    For a release that publishes normalized log2 expression (DESeq2 rlog, optionally
    batch- or length-corrected) and neither TPM nor read counts. The number is absolute
    per sample on the release's own normalized scale, not a ratio against a reference;
    ``measurement_type`` names the normalization chain so two releases are never mixed
    silently. A sibling of ``RNASeqExpressionPhenotype`` (TPM), not a mode of it.
    """

    graph_level: str = "node"
    label_name: str = "expression_log2"
    label_statistic_name: str | None = None

    expression_log2: dict[str, float] = Field(
        description="gene id as released -> normalized log2 expression in this sample",
        repr=False,
    )
    measurement_type: str = Field(
        description="the normalization chain, e.g. "
        "'rnaseq_deseq2_rlog_combat_gene_length_log2'"
    )
    replicate_id: str | None = Field(
        default=None,
        description="which ONE sample (culture) this record is, the release's own label; "
        "None on an aggregate such as a phenotype_reference",
    )

    @model_validator(mode="after")
    def _check_expression(self) -> "RNASeqLogExpressionPhenotype":
        """Non-empty, finite values and a stated measurement type."""
        if not self.expression_log2:
            raise ValueError("expression_log2 cannot be empty")
        for gene, value in self.expression_log2.items():
            if not math.isfinite(value):
                raise ValueError(f"expression_log2 for {gene} is not finite: {value}")
        if not self.measurement_type.strip():
            raise ValueError("measurement_type cannot be blank")
        return self


class RNASeqLogExpressionExperimentReference(ExperimentReference, ModelStrict):
    """Reference context for a log2 RNA-seq expression experiment of a defined strain."""

    experiment_reference_type: str = "rnaseq_log_expression"
    phenotype_reference: RNASeqLogExpressionPhenotype


class RNASeqLogExpressionExperiment(Experiment, ModelStrict):
    """Log2 RNA-seq expression of one culture of a strain with a gene-keyed genotype.

    The same phenotype leaf as ``SegregantRNASeqLogExpressionExperiment`` and a
    different experiment above it: that pair narrows ``genotype`` to a
    ``SegregantGenotype`` (a haplotype mosaic), which a named laboratory strain is
    not. Here the genotype is the base ``Genotype``, empty for the unperturbed strain.
    """

    experiment_type: str = "rnaseq_log_expression"
    phenotype: RNASeqLogExpressionPhenotype


# --------------------------------------------------------------------------- #
# RNA-SEQ LOG EXPRESSION BLOCK END (Nagalakshmi 2008, issue #1512)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# TRANSCRIPT BOUNDARY BLOCK START (Nagalakshmi 2008, issue #1512) -- ADDITIVE
# --------------------------------------------------------------------------- #


class TranscriptBoundaryCall(ReleasedLocus):
    """The called transcript ends of one annotated gene, as a release prints them.

    The location is the shared :class:`ReleasedLocus` and it is the ANNOTATED coding
    region the release keys the call to, not the transcript: ``chromosome`` is the
    release's chromosome name, ``start`` and ``end`` the release's two annotation
    coordinates with the lower one first, and ``strand`` the direction the release
    prints them in (``'+'`` when it prints the start codon's coordinate first and
    lower, ``'-'`` when it prints it first and higher). Both are required here, so the
    printed pair is recovered exactly: on ``'-'`` the start codon is at ``end``.

    ``five_prime_end`` is the coordinate where the transcript begins and
    ``three_prime_end`` the coordinate where it ends, each ``None`` when the release
    prints none for the gene; a call states at least one. The two lengths are the
    untranslated-region lengths the release prints beside them. ``five_prime_utr_flag``
    is the token a release prints in place of a 5' length (Nagalakshmi 2008 prints
    ``Potential_AUG_annotation_error`` where the called 5' end lies inside the
    annotated coding region), verbatim.
    """

    gene: str = Field(description="the gene or ORF name the release prints, verbatim")
    five_prime_end: int | None = Field(
        default=None,
        description="the coordinate where the transcript begins (the start of the 5' "
        "untranslated region), verbatim; None when the release prints none",
    )
    three_prime_end: int | None = Field(
        default=None,
        description="the coordinate where the transcript ends (the end of the 3' "
        "untranslated region), verbatim; None when the release prints none",
    )
    five_prime_utr_length: int | None = Field(
        default=None,
        description="the 5' untranslated region length in nucleotides the release "
        "prints; None when it prints none or prints a flag in its place",
    )
    three_prime_utr_length: int | None = Field(
        default=None,
        description="the 3' untranslated region length in nucleotides the release "
        "prints; None when it prints none",
    )
    five_prime_utr_flag: str | None = Field(
        default=None,
        description="the token the release prints in place of a 5' untranslated "
        "region length, verbatim; None when it prints a length or nothing",
    )

    @model_validator(mode="after")
    def _check_boundary_call(self) -> "TranscriptBoundaryCall":
        """A named gene on a stranded interval, with at least one stated end."""
        if not self.gene or self.gene != self.gene.strip():
            raise ValueError(
                f"TranscriptBoundaryCall needs a verbatim gene name, got {self.gene!r}"
            )
        if self.end is None or self.strand is None:
            raise ValueError(
                f"TranscriptBoundaryCall {self.gene}: the annotated interval and its "
                f"strand are required, got end={self.end!r}, strand={self.strand!r}"
            )
        if self.five_prime_end is None and self.three_prime_end is None:
            raise ValueError(
                f"TranscriptBoundaryCall {self.gene}: a call states a 5' end, a 3' "
                "end or both"
            )
        for name in (
            "five_prime_end",
            "three_prime_end",
            "five_prime_utr_length",
            "three_prime_utr_length",
        ):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(
                    f"TranscriptBoundaryCall {self.gene}: {name} must be "
                    f"non-negative, got {value}"
                )
        if self.five_prime_end is None and (
            self.five_prime_utr_length is not None
            or self.five_prime_utr_flag is not None
        ):
            raise ValueError(
                f"TranscriptBoundaryCall {self.gene}: a 5' length or flag describes "
                "a 5' end that is not stated"
            )
        if self.three_prime_end is None and self.three_prime_utr_length is not None:
            raise ValueError(
                f"TranscriptBoundaryCall {self.gene}: a 3' length describes a 3' end "
                "that is not stated"
            )
        if (
            self.five_prime_utr_length is not None
            and self.five_prime_utr_flag is not None
        ):
            raise ValueError(
                f"TranscriptBoundaryCall {self.gene}: a flag is printed in place of "
                "the 5' length, never beside it"
            )
        flag = self.five_prime_utr_flag
        if flag is not None and (not flag or flag != flag.strip()):
            raise ValueError(
                f"TranscriptBoundaryCall {self.gene}: five_prime_utr_flag must be a "
                f"non-empty verbatim string or None, got {flag!r}"
            )
        return self


class TranscriptBoundaryPhenotype(Phenotype, ModelStrict):
    """Where the transcripts of annotated genes begin and end, called from RNA-seq.

    The quantity is the 5' end and the 3' end of each gene's transcript in one strain
    and one culture condition, called from short-read RNA-seq coverage of
    polyadenylated RNA: the position where the read signal falls off sharply and,
    at the 3' end, reads that carry a poly(A) run next to genomic sequence.
    Nagalakshmi et al. 2008 (Science 320:1344) released one such call per annotated
    ORF beside the ORF's own coordinates.

    Why its own class. The expression families hold one abundance per gene; this holds
    coordinates, which no abundance dict can state, and the abundance released from
    the same reads is a separate record of ``RNASeqLogExpressionPhenotype``.
    ``NucleosomePositionPhenotype`` holds scored point loci of another molecule. A
    paired-end isoform map (one molecule's two ends read together, with a read count)
    is a different measurement: here the two ends of a gene are called independently
    from pooled coverage, either can be absent, and no count supports a call. An end
    map by another technology (5' RACE, cap or poly(A) site sequencing) is a sibling
    leaf, not a mode of this one. This class is additive: no served record changes.

    One record is one released table: every gene with a called end. The calls are
    features of one measurement and not separate experiments, since every row shares
    the genotype, the environment and the pooled reads.

    - ``boundaries`` are the calls in release order. ``None`` only beside a typed
      gap, which is how a reference states that no separate reference map exists.
    - ``genome_build`` is the shared :class:`ReleasedGenomeBuild`: the build the
      source names for its coordinates and the convention they count in.
    - ``call_ref`` is the sha256-pinned released table the calls are read from.
      ``None`` exactly when ``boundaries`` is ``None``.
    """

    graph_level: str = "global"
    label_name: str = "boundaries"
    label_statistic_name: str | None = None
    genome_build: ReleasedGenomeBuild = Field(
        description="the genome build the source names for its coordinates and the "
        "convention they count in"
    )
    boundaries: list[TranscriptBoundaryCall] | None = Field(
        description="the called transcript ends, one entry per released row, in "
        "release order; None only with a ProvenanceGap(field='boundaries')",
        repr=False,
    )
    call_ref: ArtifactRef | None = Field(
        default=None,
        description="the sha256-pinned released table the calls are read from; None "
        "exactly when boundaries is None",
    )

    def __repr__(self) -> str:
        """Summary repr instead of dumping the call list."""
        n_calls = None if self.boundaries is None else len(self.boundaries)
        return (
            f"TranscriptBoundaryPhenotype(genome_build={self.genome_build.name!r}, "
            f"boundaries={n_calls})"
        )

    @model_validator(mode="after")
    def _check_boundaries(self) -> "TranscriptBoundaryPhenotype":
        """The calls are stated or gapped, readable, and tied to their table."""
        _require_value_or_gap(self, ("boundaries",))
        if (self.call_ref is None) != (self.boundaries is None):
            raise ValueError(
                "call_ref names the released table the calls are read from: it is "
                "set exactly when boundaries is set"
            )
        if self.boundaries is not None:
            _check_released_loci(self.genome_build, self.boundaries)
        return self


class TranscriptBoundaryExperimentReference(ExperimentReference, ModelStrict):
    """Reference for a transcript-boundary experiment.

    ``genome_reference`` is a ``StrainReferenceGenome`` so the strain whose RNA was
    sequenced is stated with its ploidy and background. The reference phenotype is the
    boundary map of the unperturbed strain in the reference condition; a release that
    carries no separate reference map states that with a typed gap on ``boundaries``.
    """

    experiment_reference_type: str = "transcript_boundary"
    genome_reference: StrainReferenceGenome
    phenotype_reference: TranscriptBoundaryPhenotype


class TranscriptBoundaryExperiment(Experiment, ModelStrict):
    """One released transcript-boundary table of one strain in one culture condition."""

    experiment_type: str = "transcript_boundary"
    phenotype: TranscriptBoundaryPhenotype


# --------------------------------------------------------------------------- #
# TRANSCRIPT BOUNDARY BLOCK END (Nagalakshmi 2008, issue #1512)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# MNASE NUCLEOSOME BLOCK START (Kaplan 2009, issue #1630) -- ADDITIVE
#
# Micrococcal-nuclease (MNase) sequencing of nucleosome-protected DNA, the sibling
# technology the nucleosome-position block above names. Two leaves, because one
# technology releases two different quantities: the mapped protected fragments of one
# replicate (counts at coordinates) and the normalized occupancy track of one
# condition (a log-ratio at every base pair, averaged over replicates).
# --------------------------------------------------------------------------- #


class ChromatinPreparation(StrEnum):
    """How the chromatin a nuclease digested came to be.

    - ``native``: nucleosomes isolated from cells with no crosslinking step.
    - ``formaldehyde_crosslinked``: cells fixed with formaldehyde before the
      nucleosomes were isolated.
    - ``reconstituted``: nucleosomes assembled in vitro from purified genomic DNA and
      purified histone octamer, with no cell present at assembly or digestion.

    A property of the assayed sample, not of the culture: the medium, temperature
    and strain of a crosslinked and an uncrosslinked sample of one culture are the
    same. A reconstituted sample has a genome (the strain the DNA was purified from)
    and no culture condition that acts on the measurement, which is why the fact is
    stated here and not in ``Environment``.
    """

    native = "native"
    formaldehyde_crosslinked = "formaldehyde_crosslinked"
    reconstituted = "reconstituted"


class OccupancyRun(ReleasedLocus):
    """A run of consecutive released positions and the value printed at each.

    A per-base-pair track prints one row per position. Consecutive rows of one
    chromosome whose positions step by one are stored as one run: ``start`` is the
    first printed position, ``end`` the last, and ``values[i]`` is the value printed
    at position ``start + i``. Nothing is interpolated: a position the release does
    not print ends the run, and the next printed position starts another. The rows
    are recovered exactly by expanding each run, so the run is a layout of the
    released rows and not a summary of them.
    """

    values: list[float] = Field(
        description="the released value at each position of the run, in position "
        "order; values[i] belongs to position start + i",
        repr=False,
    )

    @model_validator(mode="after")
    def _check_run(self) -> "OccupancyRun":
        """A closed run with one finite value per position and no strand."""
        if self.end is None or self.strand is not None:
            raise ValueError(
                "OccupancyRun is a run of positions: end is set and strand stays "
                f"None, got end={self.end!r} strand={self.strand!r}"
            )
        n_positions = self.end - self.start + 1
        if len(self.values) != n_positions:
            raise ValueError(
                f"OccupancyRun {self.chromosome}:{self.start}..{self.end} spans "
                f"{n_positions} positions but carries {len(self.values)} values"
            )
        if not all(math.isfinite(value) for value in self.values):
            raise ValueError(
                f"OccupancyRun {self.chromosome}:{self.start}..{self.end} carries a "
                "non-finite value"
            )
        return self


class MnaseNucleosomeOccupancyPhenotype(Phenotype, ModelStrict):
    """The normalized nucleosome occupancy at every released base pair of a genome.

    The quantity is how often each base pair is covered by a nucleosome-protected
    fragment, relative to the genome-wide average: MNase digests the linker DNA,
    the protected fragments are sequenced and mapped, each read is extended to the
    fragment length, and the per-base-pair coverage is divided by its genomic mean,
    log-transformed, centered on zero and averaged over the replicates of one
    condition (Kaplan et al. 2009, Nature 458:362). A value above 0 is a base pair
    covered more than average, a value below 0 one covered less.

    Why its own class. ``NucleosomePositionPhenotype`` holds called nucleosome
    centers from chemical cleavage, a list of point loci with the scores of that
    method, and names an MNase map as a sibling leaf. This quantity is not a call
    set: it is a continuous value at each base pair, with no called nucleosome, so it
    fits neither that class nor a gene-keyed dict.

    One record is one released track, every row of it. The sample is the digested
    chromatin of one condition, so the positions are features of one measurement and
    not separate experiments.

    - ``occupancy`` are the track's rows as :class:`OccupancyRun` in release order.
      ``None`` only beside a typed gap.
    - ``genome_build`` is the shared :class:`ReleasedGenomeBuild`.
    - ``chromatin_preparations`` names every preparation whose replicates the track
      averages (a track over crosslinked and uncrosslinked replicates names both).
    - ``track_ref`` is the sha256-pinned released file the rows are read from,
      ``None`` exactly when ``occupancy`` is ``None``.
    - ``n_samples`` counts the independent replicates averaged into the track.
    """

    graph_level: str = "global"
    label_name: str = "occupancy"
    label_statistic_name: str | None = None
    genome_build: ReleasedGenomeBuild = Field(
        description="the genome build the source names for its coordinates and the "
        "convention they count in"
    )
    chromatin_preparations: list[ChromatinPreparation] = Field(
        description="every chromatin preparation whose replicates the track "
        "averages; at least one, none repeated"
    )
    occupancy: list[OccupancyRun] | None = Field(
        description="the released per-base-pair values as runs of consecutive "
        "positions, in release order; None only with a "
        "ProvenanceGap(field='occupancy')",
        repr=False,
    )
    track_ref: ArtifactRef | None = Field(
        default=None,
        description="the sha256-pinned released file the track is read from; None "
        "exactly when occupancy is None",
    )
    n_samples: int | None = Field(
        default=None, description="independent replicates averaged into the track"
    )

    def __repr__(self) -> str:
        """Summary repr instead of dumping the track."""
        n_runs = None if self.occupancy is None else len(self.occupancy)
        return (
            "MnaseNucleosomeOccupancyPhenotype("
            f"genome_build={self.genome_build.name!r}, runs={n_runs}, "
            f"positions={self.n_positions})"
        )

    @property
    def n_positions(self) -> int | None:
        """How many released rows the runs hold; ``None`` when the track is gapped."""
        if self.occupancy is None:
            return None
        return sum(len(run.values) for run in self.occupancy)

    @model_validator(mode="after")
    def _check_track(self) -> "MnaseNucleosomeOccupancyPhenotype":
        """The track is stated or gapped, its file named, its preparations distinct."""
        _require_value_or_gap(self, ("occupancy",))
        if (self.track_ref is None) != (self.occupancy is None):
            raise ValueError(
                "track_ref names the released file the track is read from: it is "
                "set exactly when occupancy is set"
            )
        preparations = self.chromatin_preparations
        if not preparations or len(set(preparations)) != len(preparations):
            raise ValueError(
                "chromatin_preparations names at least one preparation and repeats "
                f"none, got {[str(p) for p in preparations]}"
            )
        if self.occupancy is not None:
            _check_released_loci(self.genome_build, self.occupancy)
        if self.n_samples is not None and self.n_samples < 1:
            raise ValueError(f"n_samples must be at least 1, got {self.n_samples}")
        return self


class MnaseNucleosomeOccupancyExperimentReference(ExperimentReference, ModelStrict):
    """Reference for an MNase nucleosome-occupancy experiment.

    ``genome_reference`` is a ``StrainReferenceGenome`` so the strain whose chromatin
    or DNA was assayed is stated with its background.
    """

    experiment_reference_type: str = "mnase_nucleosome_occupancy"
    genome_reference: StrainReferenceGenome
    phenotype_reference: MnaseNucleosomeOccupancyPhenotype


class MnaseNucleosomeOccupancyExperiment(Experiment, ModelStrict):
    """One released MNase occupancy track of one strain in one condition."""

    experiment_type: str = "mnase_nucleosome_occupancy"
    phenotype: MnaseNucleosomeOccupancyPhenotype


class MappedFragmentBlock(ModelStrict):
    """The mapped fragments a release prints on one chromosome, column by column.

    A mapped-fragment table prints one row per distinct fragment: a chromosome, two
    coordinates and a count. The rows of one chromosome are stored as three parallel
    columns in release order, so row ``i`` is ``(starts[i], ends[i], amounts[i])``.
    Both coordinates are the release's columns verbatim. Deliberately not a list of
    :class:`ReleasedLocus`: that class puts the lower coordinate first and states a
    strand the release prints, while a fragment table may print the higher
    coordinate first to give a read's direction without printing a strand, and
    reordering it would replace what was released with a reading of it.
    """

    chromosome: str = Field(description="the chromosome name as the release writes it")
    starts: list[int] = Field(
        description="the release's first coordinate column, verbatim, in row order",
        repr=False,
    )
    ends: list[int] = Field(
        description="the release's second coordinate column, verbatim, in row "
        "order; it may be lower than the start of its row",
        repr=False,
    )
    amounts: list[int] = Field(
        description="the release's count column, verbatim, in row order: reads "
        "mapped at the row's coordinates",
        repr=False,
    )

    @model_validator(mode="after")
    def _check_block(self) -> "MappedFragmentBlock":
        """A named chromosome, three equal non-empty columns, sane values."""
        if not self.chromosome or self.chromosome != self.chromosome.strip():
            raise ValueError(
                "MappedFragmentBlock needs a verbatim chromosome name, got "
                f"{self.chromosome!r}"
            )
        n_rows = len(self.starts)
        if n_rows == 0 or len(self.ends) != n_rows or len(self.amounts) != n_rows:
            raise ValueError(
                f"MappedFragmentBlock {self.chromosome!r} needs three equal, "
                f"non-empty columns, got {n_rows}, {len(self.ends)}, "
                f"{len(self.amounts)}"
            )
        if min(self.starts) < 0 or min(self.ends) < 0:
            raise ValueError(
                f"MappedFragmentBlock {self.chromosome!r} carries a negative coordinate"
            )
        if min(self.amounts) < 1:
            raise ValueError(
                f"MappedFragmentBlock {self.chromosome!r} carries an amount below 1"
            )
        return self


class MnaseMappedFragmentPhenotype(Phenotype, ModelStrict):
    """The mapped nucleosome-protected fragments of one MNase-seq replicate.

    The quantity is the count of sequencing reads at each mapped fragment of one
    independently prepared and sequenced sample: MNase digests the linker DNA, the
    protected fragments are sequenced, uniquely mapped and extended to the fragment
    length. It is the per-replicate measurement that
    :class:`MnaseNucleosomeOccupancyPhenotype` is computed from, the same technology
    with a different released quantity (integer counts at fragment coordinates, not
    a normalized value per base pair), so it is a sibling leaf with its own payload.

    One record is one released replicate table, every row of it.

    - ``fragments`` are the table's rows as one :class:`MappedFragmentBlock` per
      chromosome, in release order. ``None`` only beside a typed gap.
    - ``genome_build`` is the shared :class:`ReleasedGenomeBuild`.
    - ``chromatin_preparation`` is the one preparation of this replicate.
    - ``replicate_id`` is the replicate's label as the release writes it.
    - ``fragment_ref`` is the sha256-pinned released file the rows are read from,
      ``None`` exactly when ``fragments`` is ``None``.
    """

    graph_level: str = "global"
    label_name: str = "fragments"
    label_statistic_name: str | None = None
    genome_build: ReleasedGenomeBuild = Field(
        description="the genome build the source names for its coordinates and the "
        "convention they count in"
    )
    chromatin_preparation: ChromatinPreparation = Field(
        description="how the chromatin of this replicate was prepared"
    )
    replicate_id: str | None = Field(
        default=None,
        description="the replicate's label as the release writes it; None on a "
        "reference that stands for no single replicate",
    )
    fragments: list[MappedFragmentBlock] | None = Field(
        description="the released mapped-fragment rows, one block per chromosome in "
        "release order; None only with a ProvenanceGap(field='fragments')",
        repr=False,
    )
    fragment_ref: ArtifactRef | None = Field(
        default=None,
        description="the sha256-pinned released file the rows are read from; None "
        "exactly when fragments is None",
    )

    def __repr__(self) -> str:
        """Summary repr instead of dumping the rows."""
        return (
            "MnaseMappedFragmentPhenotype("
            f"replicate_id={self.replicate_id!r}, "
            f"chromatin_preparation={self.chromatin_preparation.value!r}, "
            f"rows={self.n_rows})"
        )

    @property
    def n_rows(self) -> int | None:
        """How many released rows the blocks hold; ``None`` when gapped."""
        if self.fragments is None:
            return None
        return sum(len(block.starts) for block in self.fragments)

    @model_validator(mode="after")
    def _check_fragments(self) -> "MnaseMappedFragmentPhenotype":
        """The rows are stated or gapped, their file named, one block per chromosome."""
        _require_value_or_gap(self, ("fragments",))
        if (self.fragment_ref is None) != (self.fragments is None):
            raise ValueError(
                "fragment_ref names the released file the rows are read from: it "
                "is set exactly when fragments is set"
            )
        if self.fragments is not None:
            names = [block.chromosome for block in self.fragments]
            if len(set(names)) != len(names):
                raise ValueError(
                    "fragments holds one block per chromosome, got a repeated name"
                )
        return self


class MnaseMappedFragmentExperimentReference(ExperimentReference, ModelStrict):
    """Reference for an MNase mapped-fragment experiment."""

    experiment_reference_type: str = "mnase_mapped_fragment"
    genome_reference: StrainReferenceGenome
    phenotype_reference: MnaseMappedFragmentPhenotype


class MnaseMappedFragmentExperiment(Experiment, ModelStrict):
    """One released MNase-seq replicate of one strain in one condition."""

    experiment_type: str = "mnase_mapped_fragment"
    phenotype: MnaseMappedFragmentPhenotype


# --------------------------------------------------------------------------- #
# MNASE NUCLEOSOME BLOCK END (Kaplan 2009, issue #1630)
# --------------------------------------------------------------------------- #


PhenotypeType = (
    Phenotype
    | FitnessPhenotype
    | GeneInteractionPhenotype
    | GeneEssentialityPhenotype
    | GradedGeneEssentialityPhenotype  # #909
    | SyntheticLethalityPhenotype
    | SyntheticRescuePhenotype
    | CalMorphPhenotype
    | MicroarrayExpressionPhenotype
    | MicroarrayExpressionScorePhenotype  # issue #1022
    | MicroarrayExpressionRatioPhenotype  # issue #989
    | SingleChannelMicroarrayExpressionPhenotype  # issue #1608
    | MicroarrayGenomicDnaRatioPhenotype  # Gasch 2001 (additive)
    | InductionTimecourseExpressionPhenotype  # Hackett 2020 (additive)
    | RNASeqExpressionPhenotype
    | PseudobulkExpressionPhenotype
    | VisualScorePhenotype
    | MetabolitePhenotype
    | ProteinAbundancePhenotype
    # --- begin #770: the protein fold-change family ---
    | ProteinFoldChangePhenotype
    # --- end #770 ---
    | EnvironmentResponsePhenotype
    | ProductTiterPhenotype
    | SpecificProductivityPhenotype  # Farasat 2014 (additive)
    | ProteinTurnoverPhenotype
    | ProteinSynthesisRatePhenotype  # issue #857
    | MRNATurnoverPhenotype  # issue #1323
    | MRNATurnoverContrastPhenotype  # issue #1323
    | RibosomeFootprintPhenotype  # issue #1519
    | RNASeqRPKMExpressionPhenotype  # issue #1519
    | PhosphositeIntensityPhenotype  # issue #921
    | FluxPhenotype
    | PromoterActivityPhenotype
    | PooledSortSeqExpressionPhenotype  # Vaishnav 2022 (#991)
    | PooledBarcodeMpraPhenotype  # Renganaath 2020 (#1427)
    | BiosensorFluorescencePhenotype  # Zhang 2020 (#990)
    | ProteinFluorescencePhenotype  # Valenti 2025 (#1516)
    | SubcellularLocalizationPhenotype  # Chong 2015 (#1459)
    | MorphologyPhenotype  # issue #774
    | MrnaNumberFractionPhenotype  # issue #854
    | FitnessContrastPhenotype  # issue #913
    | SingleCellExpressionPhenotype  # boocock2025
    | FullLengthSingleCellExpressionPhenotype  # gasch2017 (#1294)
    | DropSeqExpressionPhenotype  # urbonaite2021
    | SplitSeqExpressionPhenotype  # brettner2024 (#1339)
    | LifeCyclePhenotype  # De Chiara 2022
    # ADDITIVE (Puddu 2019 genome architecture)
    | GenomeArchitecturePhenotype
    | ProteinFragmentComplementationPhenotype  # Faure 2022 (#1457)
    # ADDITIVE (Brogaard 2012 nucleosome positions, #1469)
    | NucleosomePositionPhenotype
    | SingleCellNormalizedExpressionPhenotype  # issue #1292
    # ADDITIVE (Nagalakshmi 2008 log2 RNA-seq expression and transcript ends, #1512)
    | RNASeqLogExpressionPhenotype
    | TranscriptBoundaryPhenotype
    # ADDITIVE (Kaplan 2009 MNase nucleosome maps, #1630)
    | MnaseNucleosomeOccupancyPhenotype
    | MnaseMappedFragmentPhenotype
)

ExperimentType = (
    Experiment
    | FitnessExperiment
    | GeneInteractionExperiment
    | GeneEssentialityExperiment
    | SyntheticLethalityExperiment
    | SyntheticRescueExperiment
    | CalMorphExperiment
    | MicroarrayExpressionExperiment
    | MicroarrayExpressionScoreExperiment  # issue #1022
    | MicroarrayExpressionRatioExperiment  # issue #989
    | SingleChannelMicroarrayExpressionExperiment  # issue #1608
    | MicroarrayGenomicDnaRatioExperiment  # Gasch 2001 (additive)
    | InductionTimecourseExpressionExperiment  # Hackett 2020 (additive)
    | RNASeqExpressionExperiment
    | PseudobulkExpressionExperiment
    | VisualScoreExperiment
    | MetaboliteExperiment
    | ProteinAbundanceExperiment
    # --- begin #770: the protein fold-change family ---
    | ProteinFoldChangeExperiment
    # --- end #770 ---
    | EnvironmentResponseExperiment
    | StrainEnvironmentResponseExperiment
    | SegregantGrowthExperiment
    | DiploidMosaicGrowthExperiment  # Sadhu 2016
    | SegregantPerturbationExperiment  # Hale 2024
    | ProductTiterExperiment
    | SpecificProductivityExperiment  # Farasat 2014 (additive)
    | ProteinTurnoverExperiment
    | ProteinSynthesisRateExperiment  # issue #857
    | MRNATurnoverExperiment  # issue #1323
    | MRNATurnoverContrastExperiment  # issue #1323
    | RibosomeFootprintExperiment  # issue #1519
    | RNASeqRPKMExpressionExperiment  # issue #1519
    | FluxExperiment
    | PromoterActivityExperiment
    | PooledSortSeqExpressionExperiment  # Vaishnav 2022 (#991)
    | PooledBarcodeMpraExperiment  # Renganaath 2020 (#1427)
    | BiosensorFluorescenceExperiment  # Zhang 2020 (#990)
    | ProteinFluorescenceExperiment  # Valenti 2025 (#1516)
    | SubcellularLocalizationExperiment  # Chong 2015 (#1459)
    | GradedGeneEssentialityExperiment  # #909
    | PhosphositeIntensityExperiment  # issue #921
    | MorphologyExperiment  # issue #774
    | MrnaNumberFractionExperiment  # issue #854
    | FitnessContrastExperiment  # issue #913
    | SegregantExpressionExperiment  # boocock2025
    | SegregantProteinAbundanceExperiment
    | SegregantRNASeqExpressionExperiment  # albert2018
    | LifeCycleExperiment  # De Chiara 2022
    | PseudobulkUmiCountExperiment  # jackson2020
    | FullLengthSingleCellExpressionExperiment  # gasch2017 (#1294)
    | DropSeqExpressionExperiment  # urbonaite2021
    | SplitSeqExpressionExperiment  # brettner2024 (#1339)
    # ADDITIVE (Puddu 2019 genome architecture)
    | GenomeArchitectureExperiment
    | ProteinFragmentComplementationExperiment  # Faure 2022 (#1457)
    # ADDITIVE (Brogaard 2012 nucleosome positions, #1469)
    | NucleosomePositionExperiment
    | SingleCellNormalizedExpressionExperiment  # issue #1292
    # ADDITIVE (Nagalakshmi 2008 log2 RNA-seq expression and transcript ends, #1512)
    | RNASeqLogExpressionExperiment
    | TranscriptBoundaryExperiment
    # ADDITIVE (Kaplan 2009 MNase nucleosome maps, #1630)
    | MnaseNucleosomeOccupancyExperiment
    | MnaseMappedFragmentExperiment
)

ExperimentReferenceType = (
    ExperimentReference
    | FitnessExperimentReference
    | GeneInteractionExperimentReference
    | GeneEssentialityExperimentReference
    | SyntheticLethalityExperimentReference
    | SyntheticRescueExperimentReference
    | CalMorphExperimentReference
    | MicroarrayExpressionExperimentReference
    | MicroarrayExpressionScoreExperimentReference  # issue #1022
    | MicroarrayExpressionRatioExperimentReference  # issue #989
    | SingleChannelMicroarrayExpressionExperimentReference  # issue #1608
    | MicroarrayGenomicDnaRatioExperimentReference  # Gasch 2001 (additive)
    | InductionTimecourseExpressionExperimentReference  # Hackett 2020 (additive)
    | RNASeqExpressionExperimentReference
    | PseudobulkExpressionExperimentReference
    | VisualScoreExperimentReference
    | MetaboliteExperimentReference
    | ProteinAbundanceExperimentReference
    # --- begin #770: the protein fold-change family ---
    | ProteinFoldChangeExperimentReference
    # --- end #770 ---
    | EnvironmentResponseExperimentReference
    | StrainEnvironmentResponseExperimentReference
    | SegregantGrowthExperimentReference
    | DiploidMosaicGrowthExperimentReference  # Sadhu 2016
    | SegregantPerturbationExperimentReference  # Hale 2024
    | ProductTiterExperimentReference
    | SpecificProductivityExperimentReference  # Farasat 2014 (additive)
    | ProteinTurnoverExperimentReference
    | ProteinSynthesisRateExperimentReference  # issue #857
    | MRNATurnoverExperimentReference  # issue #1323
    | MRNATurnoverContrastExperimentReference  # issue #1323
    | RibosomeFootprintExperimentReference  # issue #1519
    | RNASeqRPKMExpressionExperimentReference  # issue #1519
    | FluxExperimentReference
    | PromoterActivityExperimentReference
    | PooledSortSeqExpressionExperimentReference  # Vaishnav 2022 (#991)
    | PooledBarcodeMpraExperimentReference  # Renganaath 2020 (#1427)
    | BiosensorFluorescenceExperimentReference  # Zhang 2020 (#990)
    | ProteinFluorescenceExperimentReference  # Valenti 2025 (#1516)
    | SubcellularLocalizationExperimentReference  # Chong 2015 (#1459)
    | GradedGeneEssentialityExperimentReference  # #909
    | PhosphositeIntensityExperimentReference  # issue #921
    | MorphologyExperimentReference  # issue #774
    | MrnaNumberFractionExperimentReference  # issue #854
    | FitnessContrastExperimentReference  # issue #913
    | SegregantExpressionExperimentReference  # boocock2025
    | SegregantProteinAbundanceExperimentReference
    | SegregantRNASeqExpressionExperimentReference  # albert2018
    | LifeCycleExperimentReference  # De Chiara 2022
    | PseudobulkUmiCountExperimentReference  # jackson2020
    | FullLengthSingleCellExpressionExperimentReference  # gasch2017 (#1294)
    | DropSeqExpressionExperimentReference  # urbonaite2021
    | SplitSeqExpressionExperimentReference  # brettner2024 (#1339)
    # ADDITIVE (Puddu 2019 genome architecture)
    | GenomeArchitectureExperimentReference
    | ProteinFragmentComplementationExperimentReference  # Faure 2022 (#1457)
    # ADDITIVE (Brogaard 2012 nucleosome positions, #1469)
    | NucleosomePositionExperimentReference
    | SingleCellNormalizedExpressionExperimentReference  # issue #1292
    # ADDITIVE (Nagalakshmi 2008 log2 RNA-seq expression and transcript ends, #1512)
    | RNASeqLogExpressionExperimentReference
    | TranscriptBoundaryExperimentReference
    # ADDITIVE (Kaplan 2009 MNase nucleosome maps, #1630)
    | MnaseNucleosomeOccupancyExperimentReference
    | MnaseMappedFragmentExperimentReference
)


EXPERIMENT_TYPE_MAP = {
    "fitness": FitnessExperiment,
    "gene interaction": GeneInteractionExperiment,
    "gene essentiality": GeneEssentialityExperiment,
    "synthetic lethality": SyntheticLethalityExperiment,
    "synthetic rescue": SyntheticRescueExperiment,
    "calmorph": CalMorphExperiment,
    "microarray_expression": MicroarrayExpressionExperiment,
    "microarray_expression_score": MicroarrayExpressionScoreExperiment,  # issue #1022
    "microarray_expression_ratio": MicroarrayExpressionRatioExperiment,  # issue #989
    "single_channel_microarray_expression": (  # issue #1608
        SingleChannelMicroarrayExpressionExperiment
    ),
    "microarray_genomic_dna_ratio": MicroarrayGenomicDnaRatioExperiment,  # Gasch 2001
    "induction_timecourse_expression": InductionTimecourseExpressionExperiment,  # Hackett 2020
    "rnaseq_expression": RNASeqExpressionExperiment,
    "pseudobulk_expression": PseudobulkExpressionExperiment,
    "visual_score": VisualScoreExperiment,
    "metabolite": MetaboliteExperiment,
    "protein_abundance": ProteinAbundanceExperiment,
    # --- begin #770: the protein fold-change family ---
    "protein_fold_change": ProteinFoldChangeExperiment,
    # --- end #770 ---
    "environment_response": EnvironmentResponseExperiment,
    "strain_environment_response": StrainEnvironmentResponseExperiment,
    "segregant_growth": SegregantGrowthExperiment,
    "diploid_mosaic_growth": DiploidMosaicGrowthExperiment,  # Sadhu 2016
    "segregant_perturbation": SegregantPerturbationExperiment,  # Hale 2024
    "product_titer": ProductTiterExperiment,
    "specific_productivity": SpecificProductivityExperiment,  # Farasat 2014
    "protein_turnover": ProteinTurnoverExperiment,
    "protein_synthesis_rate": ProteinSynthesisRateExperiment,  # issue #857
    "mrna_turnover": MRNATurnoverExperiment,  # issue #1323
    "mrna_turnover_contrast": MRNATurnoverContrastExperiment,  # issue #1323
    "ribosome_footprint": RibosomeFootprintExperiment,  # issue #1519
    "rnaseq_rpkm_expression": RNASeqRPKMExpressionExperiment,  # issue #1519
    "flux": FluxExperiment,
    "promoter_activity": PromoterActivityExperiment,
    "pooled_sort_seq_expression": PooledSortSeqExpressionExperiment,  # #991
    "pooled_barcode_mpra": PooledBarcodeMpraExperiment,  # #1427
    "biosensor_fluorescence": BiosensorFluorescenceExperiment,  # #990
    "protein_fluorescence": ProteinFluorescenceExperiment,  # #1516
    "subcellular_localization": SubcellularLocalizationExperiment,  # #1459
    "graded_gene_essentiality": GradedGeneEssentialityExperiment,
    # --- begin #770: the protein fold-change family ---
    # --- end #770 ---
    "phosphosite_intensity": (  # issue #921
        PhosphositeIntensityExperiment
    ),
    "morphology": MorphologyExperiment,  # issue #774
    "mrna_number_fraction": MrnaNumberFractionExperiment,  # issue #854
    "fitness_contrast": FitnessContrastExperiment,  # issue #913
    "segregant_expression": SegregantExpressionExperiment,  # boocock2025
    "segregant_protein_abundance": SegregantProteinAbundanceExperiment,
    "segregant_rnaseq_expression": SegregantRNASeqExpressionExperiment,  # albert2018
    "life_cycle": LifeCycleExperiment,  # De Chiara 2022
    "pseudobulk_umi_count": PseudobulkUmiCountExperiment,  # jackson2020
    "full_length_single_cell_expression": FullLengthSingleCellExpressionExperiment,  # gasch2017 (#1294)
    "dropseq_expression": DropSeqExpressionExperiment,  # urbonaite2021
    "splitseq_expression": SplitSeqExpressionExperiment,  # brettner2024 (#1339)
    # ADDITIVE (Puddu 2019 genome architecture)
    "genome_architecture": GenomeArchitectureExperiment,
    "protein_fragment_complementation": (  # Faure 2022 (#1457)
        ProteinFragmentComplementationExperiment
    ),
    # ADDITIVE (Brogaard 2012 nucleosome positions, #1469)
    "nucleosome_position": NucleosomePositionExperiment,
    "single_cell_normalized_expression": (  # issue #1292
        SingleCellNormalizedExpressionExperiment
    ),
    # ADDITIVE (Nagalakshmi 2008 log2 RNA-seq expression and transcript ends, #1512)
    "rnaseq_log_expression": RNASeqLogExpressionExperiment,
    "transcript_boundary": TranscriptBoundaryExperiment,
    # ADDITIVE (Kaplan 2009 MNase nucleosome maps, #1630)
    "mnase_nucleosome_occupancy": MnaseNucleosomeOccupancyExperiment,
    "mnase_mapped_fragment": MnaseMappedFragmentExperiment,
}

EXPERIMENT_REFERENCE_TYPE_MAP = {
    "fitness": FitnessExperimentReference,
    "gene interaction": GeneInteractionExperimentReference,
    "gene essentiality": GeneEssentialityExperimentReference,
    "synthetic lethality": SyntheticLethalityExperimentReference,
    "synthetic rescue": SyntheticRescueExperimentReference,
    "calmorph": CalMorphExperimentReference,
    "microarray_expression": MicroarrayExpressionExperimentReference,
    "microarray_expression_score": (  # issue #1022
        MicroarrayExpressionScoreExperimentReference
    ),
    "microarray_expression_ratio": (  # issue #989
        MicroarrayExpressionRatioExperimentReference
    ),
    "single_channel_microarray_expression": (  # issue #1608
        SingleChannelMicroarrayExpressionExperimentReference
    ),
    "microarray_genomic_dna_ratio": (  # Gasch 2001
        MicroarrayGenomicDnaRatioExperimentReference
    ),
    "induction_timecourse_expression": (  # Hackett 2020
        InductionTimecourseExpressionExperimentReference
    ),
    "rnaseq_expression": RNASeqExpressionExperimentReference,
    "pseudobulk_expression": PseudobulkExpressionExperimentReference,
    "visual_score": VisualScoreExperimentReference,
    "metabolite": MetaboliteExperimentReference,
    "protein_abundance": ProteinAbundanceExperimentReference,
    # --- begin #770: the protein fold-change family ---
    "protein_fold_change": ProteinFoldChangeExperimentReference,
    # --- end #770 ---
    "environment_response": EnvironmentResponseExperimentReference,
    "strain_environment_response": StrainEnvironmentResponseExperimentReference,
    "segregant_growth": SegregantGrowthExperimentReference,
    "diploid_mosaic_growth": DiploidMosaicGrowthExperimentReference,  # Sadhu 2016
    "segregant_perturbation": SegregantPerturbationExperimentReference,  # Hale 2024
    "product_titer": ProductTiterExperimentReference,
    "specific_productivity": SpecificProductivityExperimentReference,  # Farasat 2014
    "protein_turnover": ProteinTurnoverExperimentReference,
    "protein_synthesis_rate": ProteinSynthesisRateExperimentReference,  # issue #857
    "mrna_turnover": MRNATurnoverExperimentReference,  # issue #1323
    "mrna_turnover_contrast": MRNATurnoverContrastExperimentReference,  # issue #1323
    "ribosome_footprint": RibosomeFootprintExperimentReference,  # issue #1519
    "rnaseq_rpkm_expression": (  # issue #1519
        RNASeqRPKMExpressionExperimentReference
    ),
    "flux": FluxExperimentReference,
    "promoter_activity": PromoterActivityExperimentReference,
    "pooled_sort_seq_expression": (  # #991
        PooledSortSeqExpressionExperimentReference
    ),
    "pooled_barcode_mpra": PooledBarcodeMpraExperimentReference,  # #1427
    "biosensor_fluorescence": BiosensorFluorescenceExperimentReference,  # #990
    "protein_fluorescence": ProteinFluorescenceExperimentReference,  # #1516
    "subcellular_localization": SubcellularLocalizationExperimentReference,  # #1459
    "graded_gene_essentiality": (GradedGeneEssentialityExperimentReference),
    # --- begin #770: the protein fold-change family ---
    # --- end #770 ---
    "phosphosite_intensity": (  # issue #921
        PhosphositeIntensityExperimentReference
    ),
    "morphology": MorphologyExperimentReference,  # issue #774
    "mrna_number_fraction": MrnaNumberFractionExperimentReference,  # issue #854
    "fitness_contrast": (  # issue #913
        FitnessContrastExperimentReference
    ),
    "segregant_expression": SegregantExpressionExperimentReference,  # boocock2025
    "segregant_protein_abundance": SegregantProteinAbundanceExperimentReference,
    "segregant_rnaseq_expression": (
        SegregantRNASeqExpressionExperimentReference  # albert2018
    ),
    "life_cycle": LifeCycleExperimentReference,  # De Chiara 2022
    "pseudobulk_umi_count": PseudobulkUmiCountExperimentReference,  # jackson2020
    "full_length_single_cell_expression": FullLengthSingleCellExpressionExperimentReference,  # gasch2017 (#1294)
    "dropseq_expression": DropSeqExpressionExperimentReference,  # urbonaite2021
    "splitseq_expression": SplitSeqExpressionExperimentReference,  # brettner2024 (#1339)
    # ADDITIVE (Puddu 2019 genome architecture)
    "genome_architecture": GenomeArchitectureExperimentReference,
    "protein_fragment_complementation": (  # Faure 2022 (#1457)
        ProteinFragmentComplementationExperimentReference
    ),
    # ADDITIVE (Brogaard 2012 nucleosome positions, #1469)
    "nucleosome_position": NucleosomePositionExperimentReference,
    "single_cell_normalized_expression": (  # issue #1292
        SingleCellNormalizedExpressionExperimentReference
    ),
    # ADDITIVE (Nagalakshmi 2008 log2 RNA-seq expression and transcript ends, #1512)
    "rnaseq_log_expression": RNASeqLogExpressionExperimentReference,
    "transcript_boundary": TranscriptBoundaryExperimentReference,
    # ADDITIVE (Kaplan 2009 MNase nucleosome maps, #1630)
    "mnase_nucleosome_occupancy": MnaseNucleosomeOccupancyExperimentReference,
    "mnase_mapped_fragment": MnaseMappedFragmentExperimentReference,
}


#: The 14 experiment-type tags retired by the ontology unification (P2), each with the
#: tag its records now carry. A dev LMDB written under one of these keys is UNREADABLE by
#: ``torchcell.data.aggregate`` and ``torchcell.data.deduplicate`` until it is rebuilt:
#: the maps above no longer hold the key, and the readers name the retired tag and this
#: table instead of guessing a successor.
RETIRED_EXPERIMENT_TYPES: dict[str, str] = {
    "bacterial_fitness": "fitness",
    "bacterial_environment_response": "environment_response",
    "bacterial_gene_interaction": "gene interaction",
    "bacterial_gene_essentiality": "gene essentiality",
    "bacterial_graded_gene_essentiality": "graded_gene_essentiality",
    "bacterial_protein_abundance": "protein_abundance",
    "bacterial_protein_fold_change": "protein_fold_change",
    "bacterial_phosphosite_intensity": "phosphosite_intensity",
    "bacterial_metabolite": "metabolite",
    "bacterial_rnaseq_expression": "rnaseq_expression",
    "bacterial_visual_score": "visual_score",
    "bacterial_morphology": "morphology",
    "bacterial_fitness_contrast": "fitness_contrast",
    "yeast_protein_turnover": "protein_turnover",
}


if __name__ == "__main__":
    pass
