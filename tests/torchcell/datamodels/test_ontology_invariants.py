"""Ontology-integrity invariants for the perturbation hierarchy.

``schema.py`` is not just a schema -- it is the torchcell ONTOLOGY. As it grows
(more datasets, BioCypher adapters) we must PROVE it keeps good structural
properties. These checks are GENERIC: they walk the class tree / enumerate the
``GenePerturbationType`` union, so they keep holding as leaves are added.

The eight invariants (mirroring ``plan.torchcell-perturbation-ontology``):

1. Single-root + acyclic hierarchy (inheritance AND model-composition).
2. Liskov substitution across the union.
3. Union <-> concrete-leaf-set consistency.
4. Discriminator (``perturbation_type``) uniqueness.
5. Round-trip / serialization fidelity through the union.
6. SO-annotation well-formedness.
7. Provenance completeness.
8. Identity well-formedness (CURIE-or-systematic; a sequence_ref round-trips as tc://).
"""

import re
import typing
from typing import Any, cast

import pytest
from pydantic import BaseModel, TypeAdapter

from torchcell.datamodels import schema
from torchcell.datamodels.schema import (
    SGD_S288C_NAMESPACE,
    AllelePerturbation,
    ArtifactRef,
    BarcodedKanMxDeletionPerturbation,
    ChromosomeCopyChange,
    ChromosomeCopyChangeCallPerturbation,
    ConditionalAllelePerturbation,
    ConstructPlacement,
    ConstructSpan,
    ConstructVariantCall,
    CopyNumberVariantPerturbation,
    CrisprActivationPerturbation,
    CrisprConstruct,
    CrisprDeletionPerturbation,
    CrisprInterferencePerturbation,
    DampPerturbation,
    DegronPerturbation,
    DeletionPerturbation,
    DeletionStrainPerturbation,
    EngineeredCopyNumberPerturbation,
    ExpressionModulationPerturbation,
    FeatureKey,
    GeneAdditionPerturbation,
    GenePerturbation,
    GenePerturbationType,
    GenomeVariantCall,
    GenomicSpan,
    HeterologousPathwayPerturbation,
    HeterozygousDeletionPerturbation,
    HostPlacement,
    InduciblePromoterInsertionPerturbation,
    KanMxDeletionPerturbation,
    LocusVariantCallPerturbation,
    MarkedAllelePerturbation,
    MarkerDeletionPerturbation,
    MeanDeletionPerturbation,
    NamedAllelePerturbation,
    NatMxDeletionPerturbation,
    NaturalGeneAbsencePerturbation,
    NaturalGenePresencePerturbation,
    NaturalLossOfFunctionCause,
    NaturalLossOfFunctionPerturbation,
    PresenceAbsencePerturbation,
    PromoterDrivenGeneIntegrationPerturbation,
    PromoterReplacementPerturbation,
    RbsVariantPathwayPerturbation,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SequencePerturbation,
    SequenceVariantPerturbation,
    SgaAllelePerturbation,
    SgaDampPerturbation,
    SgaKanMxDeletionPerturbation,
    SgaNatMxDeletionPerturbation,
    SgaSuppressorAllelePerturbation,
    SgaTsAllelePerturbation,
    SiteVariantCallPerturbation,
    SpanDeletionCallPerturbation,
    SuppressorAllelePerturbation,
    TransposonInsertionPerturbation,
    TsAllelePerturbation,
    VariablePromoterReporterPerturbation,
    VariableUtrReporterPerturbation,
    VariantCallMode,
    VariantCallPerturbation,
    VariantFrequencyBasis,
    VariantSiteKind,
    VariantType,
)
from torchcell.verification.sourced import ProvenanceGap, ProvenanceGapReason

SO_ID_RE = re.compile(r"^SO:\d{7}$")

# A CURIE ``prefix:local`` (a heterologous gene in its source organism's namespace),
# or a host identifier of one of the ``GeneIdNamespace`` members (P1): the identity
# families are the member patterns of ``schema.GENE_ID_NAMESPACE_PATTERNS`` plus the
# CURIE form, and the tests below assert the patterns are pairwise disjoint and that a
# host-form identifier validates against exactly the namespace its record declares.
_CURIE_RE = re.compile(r"^[A-Za-z0-9_.]+:[A-Za-z0-9_.\-]+$")
_NAMESPACE_RES: dict[str, re.Pattern[str]] = {
    namespace: re.compile(pattern)
    for namespace, pattern in schema.GENE_ID_NAMESPACE_PATTERNS.items()
}


def _members(union: object) -> tuple[type[GenePerturbation], ...]:
    """Concrete classes in a (possibly nested) ``X | Y | ...`` union annotation."""
    return cast(tuple[type[GenePerturbation], ...], typing.get_args(union))


def _by_name(cls: type[GenePerturbation]) -> str:
    """Sort key: class name (keeps parametrize ids stable + mypy-typed)."""
    return cls.__name__


UNION_MEMBERS: frozenset[type[GenePerturbation]] = frozenset(
    _members(GenePerturbationType)
)

# ABSTRACT = classes that are NEVER materialized as a stored record. These are the
# three axis ABCs + the root, PLUS the intermediate "family base" classes that only
# ever serve as parents for the marker / Sga leaves (no loader constructs them
# directly -- confirmed by grepping every ``*Perturbation(`` call site). Defining
# abstractness explicitly (rather than "has a perturbation_type default") is what
# lets the union<->leaf test below be exact: a newly added CONCRETE leaf is auto
# discovered via ``__subclasses__`` and, unless it is added here, MUST appear in the
# union or test_union_equals_concrete_leaves fails.
ABSTRACT: frozenset[type[GenePerturbation]] = frozenset(
    {
        GenePerturbation,
        PresenceAbsencePerturbation,
        SequencePerturbation,
        ExpressionModulationPerturbation,
        DampPerturbation,
        TsAllelePerturbation,
        AllelePerturbation,
        SuppressorAllelePerturbation,
        # The called-variant base (#731) defines what a call is and which host it
        # is written against; its three leaves below say WHERE the call sits, and
        # only they are ever stored.
        VariantCallPerturbation,
    }
)


def _all_perturbation_subclasses() -> set[type[GenePerturbation]]:
    """Every (transitive) subclass of ``GenePerturbation``."""
    seen: set[type[GenePerturbation]] = set()
    stack: list[type[GenePerturbation]] = [GenePerturbation]
    while stack:
        parent = stack.pop()
        for child in parent.__subclasses__():
            if child not in seen and issubclass(child, GenePerturbation):
                seen.add(child)
                stack.append(child)
    return seen


CONCRETE_LEAVES: frozenset[type[GenePerturbation]] = frozenset(
    _all_perturbation_subclasses() - ABSTRACT
)

_LEAVES_SORTED: list[type[GenePerturbation]] = sorted(CONCRETE_LEAVES, key=_by_name)
_UNION_SORTED: list[type[GenePerturbation]] = sorted(UNION_MEMBERS, key=_by_name)


# --------------------------------------------------------------------------- #
# Minimal valid instance for every concrete leaf. Placeholder-but-valid values
# for required fields (strain_id, source_organism, ...); identities are CURIE or
# systematic so the identity invariant holds, and sequence types carry a sha256-pinned
# ArtifactRef so the sequence-pointer invariant is actually exercised.
# --------------------------------------------------------------------------- #
_SYS = dict(systematic_gene_name="YAL001C", perturbed_gene_name="TFC3")
_BNUM = dict(
    systematic_gene_name="b0002",
    perturbed_gene_name="thrA",
    gene_namespace="ecoli_k12_mg1655_bnumber",
)
_URI = dict(
    sequence_ref=ArtifactRef(
        tier="genomes",
        key="peter2018_1011_assemblies",
        path="allReferenceGenesWithSNPsAndIndelsInferred.tar.gz",
        member="YAL001C.fasta#AAB",
        sha256="a" * 64,
    )
)

_SNV_CALL = GenomeVariantCall(
    variant_type=VariantType.snv,
    type_statement="SNP",
    reference_sequence="AE015451",
    position_start=3866001,
    position_end=3866001,
    sequence_change="G\u2192A",
    annotation="P293S (CCA\u2192TCA)",
    call_mode=VariantCallMode.clone,
    frequency_statement="1",
    frequency=1.0,
    frequency_basis=VariantFrequencyBasis.fraction,
    caller="breseq 0.33.1",
)
_INTERGENIC_CALL = GenomeVariantCall(
    variant_type=VariantType.insertion,
    type_statement="INS",
    reference_sequence="AE015451",
    position_start=4586057,
    position_end=4586057,
    sequence_change="+C",
    annotation="intergenic (+140/+75)",
    call_mode=VariantCallMode.clone,
    frequency_statement="1",
    frequency=1.0,
    frequency_basis=VariantFrequencyBasis.fraction,
)
_SPAN_CALL = GenomeVariantCall(
    variant_type=VariantType.deletion,
    type_statement="DEL",
    reference_sequence="AE015451",
    position_start=4588139,
    position_end=4593691,
    sequence_change="\u03945,553 bp",
    call_mode=VariantCallMode.clone,
    frequency_statement="1",
    frequency=1.0,
    frequency_basis=VariantFrequencyBasis.fraction,
)

#: The leaf that stores a source's own identifier as released (P3, ontology-unify: the
#: one leaf that replaced the three #691 bacterial released leaves and the #1045 yeast
#: one).
_RELEASED_LEAVES: frozenset[type[GenePerturbation]] = frozenset(
    {ReleasedIdentifierPerturbation}
)

# --------------------------------------------------------------------------- #
# P4 (2026-10-15): an added gene points at its construct through ``placement``, which
# is required with no default and gap-able. The example placement is the one deposited
# construct a served store points at, Cachera 2023's pBTX1, including the ARO4-K229L
# allele as a contig coordinate; the gap is what the other 11 addition loaders carry.
# --------------------------------------------------------------------------- #
_PBTX1_SHA256 = "bbaca60509e079222f7cdd1bb54b70d93445af3a699c65109d94b553fc0087f7"
_PLACEMENT = ConstructPlacement(
    contig_sha256=_PBTX1_SHA256,
    contig_ref=ArtifactRef(
        tier="library",
        key="cacheraCRISPAHighthroughputMethod2023",
        path="si/plasmids/pBTX001(ante113).gb",
        sha256=_PBTX1_SHA256,
        bytes=31895,
    ),
    feature_key=FeatureKey(
        label="ARO4-K229L",
        so_id="SO:0000704",
        span=ConstructSpan.one(2684, 3796, "inline"),
    ),
    host_placement=HostPlacement(
        assembly_set="sgd_S288C_R64-4-1_20230830",
        site_label="XII-5",
        span=None,
        insert_span=None,
        provenance_gaps=[
            ProvenanceGap(
                field="span", reason=ProvenanceGapReason.not_reported_by_primary
            ),
            ProvenanceGap(
                field="insert_span", reason=ProvenanceGapReason.not_reported_by_primary
            ),
        ],
    ),
    variants=[
        ConstructVariantCall(
            variant_type=VariantType.substitution,
            variant_statement="K229L",
            reference_contig_sha256=_PBTX1_SHA256,
            position_start=3368,
            position_end=3370,
            amino_acid_change="K229L",
            codon_number=229,
        )
    ],
)
_PLACEMENT_GAP = ProvenanceGap(
    field="placement", reason=ProvenanceGapReason.not_released_by_primary
)

FACTORY: dict[type[GenePerturbation], dict[str, Any]] = {
    KanMxDeletionPerturbation: {**_SYS},
    BarcodedKanMxDeletionPerturbation: {
        **_SYS,
        "barcode": "ACGTACGTACGTACGTACGT",
        "collection": "Euroscarf MATa deletion set",
    },
    HeterozygousDeletionPerturbation: {**_SYS, "cassette": "kanMX4"},
    ConditionalAllelePerturbation: {
        **_SYS,
        "allele_class": "temperature_sensitive",
        "allele_name": "tfc3-1",
    },
    # #1045: an allele under the name its source released.
    NamedAllelePerturbation: {**_SYS, "allele_name": "tfc3-1"},
    NatMxDeletionPerturbation: {**_SYS},
    MeanDeletionPerturbation: {**_SYS, "num_duplicates": 2},
    MarkerDeletionPerturbation: {**_SYS, "marker": "KlURA3"},
    SgaKanMxDeletionPerturbation: {**_SYS, "strain_id": "AAA"},
    SgaNatMxDeletionPerturbation: {**_SYS, "strain_id": "AAA"},
    SgaDampPerturbation: {**_SYS, "strain_id": "AAA"},
    SgaTsAllelePerturbation: {**_SYS, "strain_id": "AAA"},
    SgaAllelePerturbation: {**_SYS, "strain_id": "AAA"},
    SgaSuppressorAllelePerturbation: {**_SYS, "strain_id": "AAA"},
    GeneAdditionPerturbation: dict(
        systematic_gene_name="Xden:crtYB",
        perturbed_gene_name="crtYB",
        gene_namespace=SGD_S288C_NAMESPACE,
        source_organism="Xanthophyllomyces dendrorhous",
        is_heterologous=True,
        localization="episomal_replicon",
        replicon_statement="YEplac195",
        placement=_PLACEMENT,
    ),
    # #990 Zhang 2020: TRP2 re-integrated at EasyClone XII-5 under pTEF1, one of the
    # five genes of the cluster. An extra copy of a NATIVE gene, so the identity is the
    # real systematic name rather than a CURIE.
    PromoterDrivenGeneIntegrationPerturbation: dict(
        systematic_gene_name="YER090W",
        perturbed_gene_name="TRP2",
        gene_namespace=SGD_S288C_NAMESPACE,
        source_organism="Saccharomyces cerevisiae",
        is_heterologous=False,
        localization="chromosomal_integration",
        promoter_name="pTEF1",
        integration_locus="EasyClone XII-5",
        placement=None,
        provenance_gaps=[_PLACEMENT_GAP],
    ),
    # #991 Vaishnav 2022: the HQ_28 construct of the GSE163045 MolEvol SC-Ura table.
    # The added gene is the plasmid's YFP reporter, so its identity is a CURIE in the
    # namespace of the deposited plasmid, as the heterologous gene-addition example
    # above is one in its source organism's.
    VariablePromoterReporterPerturbation: dict(
        systematic_gene_name="addgene127546:YFP",
        perturbed_gene_name="YFP",
        gene_namespace=SGD_S288C_NAMESPACE,
        source_organism="synthetic construct",
        is_heterologous=True,
        localization="episomal_replicon",
        replicon_statement="CEN plasmid",
        placement=None,
        provenance_gaps=[_PLACEMENT_GAP],
        promoter_variant_id="HQ_28",
        promoter_sequence=(
            "TGCATTTTTTTCACATCAAAAGTAGGTTCTTGCAGCATTCTGATGCACGTATAGGCGCGATGG"
            "ATGGCAGCGGGAATGCGGTTAAGCGGTGGATCAAGGTTACGGCTGTT"
        ),
        scaffold_name="pTpA",
        variable_region_start=18,
        variable_region_end=97,
    ),
    # #1454 Cuperus 2017: a native HIS3 reporter whose variable element is the 5' UTR
    # (native library id YAL001C:38:0). The reporter is an extra copy of a NATIVE gene,
    # so its identity is the real systematic name and is_heterologous is False.
    VariableUtrReporterPerturbation: dict(
        systematic_gene_name="YOR202W",
        perturbed_gene_name="HIS3",
        gene_namespace=SGD_S288C_NAMESPACE,
        source_organism="Saccharomyces cerevisiae",
        is_heterologous=False,
        localization="episomal_replicon",
        replicon_statement="low-copy CEN plasmid (pRS415 / p415-pCYC1)",
        placement=None,
        provenance_gaps=[_PLACEMENT_GAP],
        utr_variant_id="YAL001C:38:0",
        utr_sequence="AGAGGACGTTTGGTTGAAGCCAACTAGCCACAAGAAAA",
        reporter_context="p415-pCYC1-HIS3",
    ),
    NaturalGeneAbsencePerturbation: {
        **_SYS,
        "gene_namespace": SGD_S288C_NAMESPACE,
        "strain_id": "AAB",
        **_URI,
    },
    # Caudal 2024 stores the Peter 2018 pangenome column id (``<n>-<ORF name>``), so
    # the identity is a pangenome ORF id in the pangenome namespace.
    NaturalGenePresencePerturbation: dict(
        systematic_gene_name="13-EC1118_1N26_0012g",
        perturbed_gene_name="13-EC1118_1N26_0012g",
        gene_namespace="scerevisiae_peter2018_pangenome_orf",
        strain_id="AAB",
        **_URI,
    ),
    SequenceVariantPerturbation: {**_SYS, "strain_id": "AAB", **_URI},
    # #988: the parent deletion is stored where the source names no cassette.
    DeletionPerturbation: {**_SYS, "description": "a deletion, marker not stated"},
    # #987: one released loss-of-function call, keyed as its matrix keys the row.
    NaturalLossOfFunctionPerturbation: dict(
        systematic_gene_name="YAL001C",
        perturbed_gene_name="YAL001C",
        gene_namespace=SGD_S288C_NAMESPACE,
        strain_id="AAB",
        cause=NaturalLossOfFunctionCause.nonsense_or_sift,
        call_ref=ArtifactRef(
            tier="genomes",
            key="peter2018_1011_assemblies",
            path="1011LossOfFunction.xls.gz",
            sha256="b" * 64,
        ),
        release_code=1768,
        release_name="YAL001C",
        release_gene_name="TFC3",
        release_span=GenomicSpan(
            chromosome="chrI",
            start=147594,
            end=151166,
            assembly="sgd_S288C_R64-4-1_20230830",
        ),
    ),
    CopyNumberVariantPerturbation: dict(
        systematic_gene_name="pangenome1011:orf1",
        perturbed_gene_name="orf1",
        gene_namespace=SGD_S288C_NAMESPACE,
        copy_number=2.0,
        strain_id="AAB",
        **_URI,
    ),
    EngineeredCopyNumberPerturbation: {
        **_SYS,
        "copy_number": 1.0,
        "reference_copy_number": 2.0,
        "marker": "KanMX",
    },
    # Duveau 2021 Supplementary File 2's YPW2109 ANEUPLOIDY row: one extra chromosome I.
    ChromosomeCopyChangeCallPerturbation: dict(
        systematic_gene_name="chr01:gain_1",
        perturbed_gene_name="chr01_1_230218",
        gene_namespace=SGD_S288C_NAMESPACE,
        reference_sequence="chr01",
        copy_change=ChromosomeCopyChange(chromosome=1, change=1),
        type_statement="ANEUPLOIDY; DUPLICATION",
        released_designation="chr01_1_230218",
    ),
    CrisprDeletionPerturbation: {
        **_SYS,
        "crispr": CrisprConstruct(
            effector="SaCas9", guide_sequence="TGGGATGAACACCATCAAGT"
        ),
    },
    CrisprActivationPerturbation: {
        **_SYS,
        "crispr": CrisprConstruct(
            effector="dLbCas12a-VP", guide_sequence="CCACGGCATGTCAACAGGTGAGT"
        ),
    },
    CrisprInterferencePerturbation: {
        **_SYS,
        "crispr": CrisprConstruct(
            effector="dSpCas9-RD1152", guide_sequence="CGTACTACCAGATAACCTAA"
        ),
    },
    # Hackett 2020: the SMY2049 row of Table EV1, 'KanMX-Z3EVpr-ACA1'.
    InduciblePromoterInsertionPerturbation: {
        "systematic_gene_name": "YER045C",
        "perturbed_gene_name": "ACA1",
        "promoter_name": "Z3EVpr",
        "cassette": "KanMX-Z3EVpr-ACA1",
        "marker": "KanMX",
        "responsive_to": "ZEV",
        "native_promoter_retained": True,
        "strain_id": "SMY2049",
    },
    # Leaves written for the bacterial hosts first (general names since P1): the
    # identity is a locus tag of the namespace the record declares, so each one names a
    # REAL tag of its host (measured from that host's deposited GenBank file), never a
    # placeholder. The folded CRISPR leaves are the yeast entries above, which serve a
    # bacterial host by namespace.
    DeletionStrainPerturbation: {
        **_BNUM,
        "collection": "Keio collection",
        "cassette": "FRT-kan-FRT",
    },
    TransposonInsertionPerturbation: {
        "systematic_gene_name": "PP_0002",
        "perturbed_gene_name": "PP_0002",
        "gene_namespace": "pputida_kt2440_locus_tag",
        "barcode": "ACGTACGTACGTACGTACGT",
        "insertion_position": 12345,
        "insertion_strand": "+",
        "transposon": "mariner Himar1",
    },
    PromoterReplacementPerturbation: {
        **_BNUM,
        "expression_direction": "increased",
        "promoter_name": "Ptac",
        "is_inducible": True,
    },
    # The called-variant leaves (#731). Every value is a row of the Lim 2025 released
    # matrix (the PP_3415 P293S SNP, the PP_4061/PP_4063 intergenic insertion, the
    # 5,553 bp deletion at 4,588,139), so the instances carry real coordinates.
    LocusVariantCallPerturbation: dict(
        systematic_gene_name="PP_3415",
        perturbed_gene_name="PP_3415",
        gene_namespace="pputida_kt2440_locus_tag",
        call=_SNV_CALL,
    ),
    SiteVariantCallPerturbation: dict(
        systematic_gene_name="AE015451:4586057",
        perturbed_gene_name="PP_4061, PP_4063",
        gene_namespace="pputida_kt2440_locus_tag",
        call=_INTERGENIC_CALL,
        site_kind=VariantSiteKind.intergenic,
        flanking_systematic_gene_names=("PP_4061", "PP_4063"),
        flanking_gene_statement="PP_4061, PP_4063",
    ),
    SpanDeletionCallPerturbation: dict(
        systematic_gene_name="PP_4061",
        perturbed_gene_name="PP_4061",
        gene_namespace="pputida_kt2440_locus_tag",
        call=_SPAN_CALL,
        span_designation="AE015451:4588139 \u03945,553 bp",
        span_systematic_gene_names=("PP_4061", "PP_4063"),
    ),
    # Round-2 bacterial leaves (#749, #792, #799). Each identity is a REAL tag of the
    # host it declares, as the five above are.
    MarkedAllelePerturbation: {
        "systematic_gene_name": "BW25113_0344",
        "perturbed_gene_name": "lacZ-SPA",
        "gene_namespace": "ecoli_k12_bw25113_locus_tag",
        "cassette": "kan",
        "insertion_site": "3'-UTR",
        "tag": "SPA",
        "terminus": "C",
        "allele_effect": "hypomorphic",
        "collection": "SPA-tag essential",
    },
    DegronPerturbation: {
        "systematic_gene_name": "BW25113_0344",
        "perturbed_gene_name": "lacZ-DAS",
        "gene_namespace": "ecoli_k12_bw25113_locus_tag",
        "degron": "DAS+4",
        "terminus": "C",
        "protease": "ClpXP",
        "adaptor": "SspB",
    },
    # P3: a gene under the identifier its source released, an ECK accession no assembly
    # is consulted for (Nichols 2011); the host stays in gene_namespace.
    ReleasedIdentifierPerturbation: {
        "systematic_gene_name": "ECK1963",
        "perturbed_gene_name": "HCHA",
        "gene_namespace": "ecoli_k12_bw25113_locus_tag",
        "strain_label": "ECK1963-HCHA",
        "identifier_kind": "ECK accession",
        "released_kind": ReleasedKind.deletion,
        "cassette": "kanamycin",
    },
    HeterologousPathwayPerturbation: dict(
        systematic_gene_name="Efa:mvaE",
        perturbed_gene_name="mvaE",
        gene_namespace="pputida_kt2440_locus_tag",
        source_organism="Enterococcus faecalis",
        is_heterologous=True,
        localization="chromosomal_integration",
        pathway_name="isoprenol via mevalonate",
        copy_number=2.0,
        placement=None,
        provenance_gaps=[_PLACEMENT_GAP],
    ),
    # Farasat 2014: a crtEBI enzyme keyed on its synthetic RBS's predicted translation
    # rate, the released per-variant value of the neurosporene sequence-expression map.
    RbsVariantPathwayPerturbation: dict(
        systematic_gene_name="Rsp:crtE",
        perturbed_gene_name="crtE",
        gene_namespace="ecoli_k12_mg1655_bnumber",
        source_organism="Rhodobacter sphaeroides 2.4.1",
        is_heterologous=True,
        localization="episomal_replicon",
        pathway_name="neurosporene biosynthesis (crtEBI)",
        promoter_name="araC-pBAD",
        copy_number=1.0,
        placement=None,
        predicted_translation_initiation_rate_au=12345.0,
        translation_rate_prediction_method="RBS Calculator v1.1",
        provenance_gaps=[_PLACEMENT_GAP],
    ),
}

_ADAPTER: TypeAdapter[GenePerturbation] = TypeAdapter(GenePerturbationType)


def _instance(cls: type[GenePerturbation]) -> GenePerturbation:
    """A minimal valid instance of a concrete leaf."""
    inst = cls(**FACTORY[cls])
    assert isinstance(inst, GenePerturbation)
    return inst


def _reparse(inst: GenePerturbation) -> GenePerturbation:
    """Round-trip an instance through the ``GenePerturbationType`` union."""
    return _ADAPTER.validate_python(inst.model_dump())


def test_factory_covers_every_concrete_leaf() -> None:
    """The instance factory stays in lockstep with the concrete leaves."""
    assert set(FACTORY) == CONCRETE_LEAVES


# --------------------------------------------------------------------------- #
# 1. Single-root + acyclic hierarchy (inheritance AND model composition).
# --------------------------------------------------------------------------- #
def test_hierarchy_is_single_rooted() -> None:
    """Every perturbation subclass reaches the single root ``GenePerturbation``."""
    for cls in _all_perturbation_subclasses():
        assert issubclass(cls, GenePerturbation)
        assert GenePerturbation in cls.__mro__


def _schema_models() -> set[type[BaseModel]]:
    """All pydantic models DEFINED in schema.py."""
    return {
        obj
        for obj in vars(schema).values()
        if isinstance(obj, type)
        and issubclass(obj, BaseModel)
        and obj.__module__ == schema.__name__
    }


def _referenced_models(annotation: object) -> set[type[BaseModel]]:
    """BaseModel classes referenced anywhere inside a (nested) type annotation."""
    found: set[type[BaseModel]] = set()

    def walk(ann: object) -> None:
        if isinstance(ann, type) and issubclass(ann, BaseModel):
            found.add(ann)
            return
        for arg in typing.get_args(ann):
            walk(arg)

    walk(annotation)
    return found


def test_model_composition_is_acyclic() -> None:
    """The "model contains model" graph over schema.py has no cycle (topo-sortable)."""
    models = _schema_models()
    edges: dict[type[BaseModel], set[type[BaseModel]]] = {}
    for model in models:
        refs: set[type[BaseModel]] = set()
        for field in model.model_fields.values():
            refs |= _referenced_models(field.annotation)
        edges[model] = {r for r in refs if r in models and r is not model}

    # DFS three-colour cycle detection.
    WHITE, GREY, BLACK = 0, 1, 2
    colour = {m: WHITE for m in models}

    def visit(node: type[BaseModel], path: list[str]) -> None:
        colour[node] = GREY
        for nxt in edges[node]:
            if colour[nxt] == GREY:
                cycle = " -> ".join([*path, node.__name__, nxt.__name__])
                raise AssertionError(f"composition cycle: {cycle}")
            if colour[nxt] == WHITE:
                visit(nxt, [*path, node.__name__])
        colour[node] = BLACK

    for model in models:
        if colour[model] == WHITE:
            visit(model, [])


# --------------------------------------------------------------------------- #
# 2. Liskov substitution: a concrete instance IS every base, and substitutes for
#    a parent-typed slot (round-trips through the union preserving its class).
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cls", _LEAVES_SORTED)
def test_liskov_instance_is_every_base(cls: type[GenePerturbation]) -> None:
    inst = _instance(cls)
    for base in cls.__mro__:
        if isinstance(base, type) and issubclass(base, GenePerturbation):
            assert isinstance(inst, base), f"{cls.__name__} not a {base.__name__}"


@pytest.mark.parametrize("cls", _LEAVES_SORTED)
def test_liskov_substitutes_in_union_slot(cls: type[GenePerturbation]) -> None:
    inst = _instance(cls)
    back = _reparse(inst)
    assert type(back) is cls


# --------------------------------------------------------------------------- #
# 3. Union <-> concrete-leaf-set consistency.
# --------------------------------------------------------------------------- #
def test_union_equals_concrete_leaves() -> None:
    assert UNION_MEMBERS == CONCRETE_LEAVES


def test_no_abstract_base_in_union() -> None:
    assert not (UNION_MEMBERS & ABSTRACT)


@pytest.mark.parametrize("member", _UNION_SORTED)
def test_union_members_are_gene_perturbations(member: type[GenePerturbation]) -> None:
    assert issubclass(member, GenePerturbation)


# --------------------------------------------------------------------------- #
# 4. Discriminator uniqueness: perturbation_type is a unique tag per leaf.
# --------------------------------------------------------------------------- #
def test_perturbation_type_defaults_are_unique() -> None:
    tags = [m.model_fields["perturbation_type"].default for m in UNION_MEMBERS]
    assert len(tags) == len(set(tags)), f"duplicate perturbation_type: {tags}"


# --------------------------------------------------------------------------- #
# 5. Round-trip / serialization fidelity through the union.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cls", _LEAVES_SORTED)
def test_round_trip_fidelity(cls: type[GenePerturbation]) -> None:
    inst = _instance(cls)
    dump = inst.model_dump()
    back = _reparse(inst)
    assert type(back) is cls
    assert back.model_dump() == dump
    # JSON path too.
    back_json = _ADAPTER.validate_json(inst.model_dump_json())
    assert type(back_json) is cls


# --------------------------------------------------------------------------- #
# 6. SO-annotation well-formedness.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cls", _LEAVES_SORTED)
def test_mechanism_so_id_well_formed(cls: type[GenePerturbation]) -> None:
    inst = _instance(cls)
    so_id = getattr(inst, "mechanism_so_id", None)
    if so_id is not None:
        assert SO_ID_RE.match(so_id), f"{cls.__name__}: bad SO id {so_id!r}"


# --------------------------------------------------------------------------- #
# 7. Provenance completeness.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cls", _LEAVES_SORTED)
def test_provenance_is_declared(cls: type[GenePerturbation]) -> None:
    inst = _instance(cls)
    assert inst.provenance in {"engineered", "natural"}


# --------------------------------------------------------------------------- #
# 8. Identity well-formedness.
# --------------------------------------------------------------------------- #
def _namespaces_matching(name: str) -> set[str]:
    return {ns for ns, pattern in _NAMESPACE_RES.items() if pattern.match(name)}


@pytest.mark.parametrize("cls", _LEAVES_SORTED)
def test_identity_is_a_host_identifier_of_its_own_namespace_or_a_curie(
    cls: type[GenePerturbation],
) -> None:
    """A host-form identifier belongs to exactly the namespace the record declares; a
    non-host identifier (a CURIE, a released name, a variant site id) is admitted only
    by a leaf whose validator relaxes the host form, and never reads as any host's.
    """
    inst = _instance(cls)
    name = inst.systematic_gene_name
    matching = _namespaces_matching(name)
    if cls in _RELEASED_LEAVES:
        # #691 / #1045: the fourth family, a source's own identifier stored as released,
        # disjoint from the host forms by the leaves' validators (a locus tag is refused)
        # and from the CURIE form.
        assert not _CURIE_RE.match(name), name
        assert inst.gene_namespace in _NAMESPACE_RES
        return
    assert matching <= {inst.gene_namespace}, (name, matching, inst.gene_namespace)
    if not matching:
        assert _CURIE_RE.match(name), name


def test_the_identity_families_do_not_overlap() -> None:
    """Every ``GeneIdNamespace`` pattern is pairwise disjoint from every other, and the
    CURIE form matches none of them: three bacterial hosts, S288C, CEN.PK113-7D and
    the Peter 2018 pangenome are separate identifier spaces.

    This is what makes the namespace field load-bearing rather than decorative:
    ``Genotype`` content identity is the sorted systematic names, so if a b-number
    could also read as a yeast ORF name the two hosts' records would share an id
    space. Checked on the real forms rather than asserted.
    """
    samples = {
        "scerevisiae_s288c_sgd_systematic": [
            "YAL001C",
            "YAL001C-A",
            "Q0010",
            "YNCA0001W",
        ],
        "scerevisiae_cenpk113_7d_locus_tag": [
            "SCEN_A00120",
            "SCEN_Rtrna8N",
            "SCEN_Q0001",
        ],
        "scerevisiae_peter2018_pangenome_orf": ["13-EC1118_1N26_0012g"],
        "ecoli_k12_mg1655_bnumber": ["b0002"],
        "ecoli_k12_bw25113_locus_tag": ["BW25113_0002"],
        "pputida_kt2440_locus_tag": ["PP_0002", "PP_16SA", "PP_t01", "PP_mr01"],
        "ecoli_b_rel606_locus_tag": ["ECB_00002", "ECB_t00085"],
        "ecoli_k12_w3110_refseq_locus_tag": ["Y75_RS00005"],
    }
    assert set(samples) == set(_NAMESPACE_RES)
    for owner, names in samples.items():
        for name in names:
            assert _namespaces_matching(name) == {owner}, name
            assert not _CURIE_RE.match(name), name
    for curie in ("Xden:crtYB", "Efa:mvaE", "addgene127546:YFP", "AE015451:4586057"):
        assert _CURIE_RE.match(curie) and not _namespaces_matching(curie), curie


@pytest.mark.parametrize("cls", _LEAVES_SORTED)
def test_sequence_ref_round_trips_through_its_string_form(
    cls: type[GenePerturbation],
) -> None:
    """A set ``sequence_ref`` is an ArtifactRef whose tc:// string parses back to it."""
    ref = getattr(_instance(cls), "sequence_ref", None)
    if ref is not None:
        assert isinstance(ref, ArtifactRef)
        assert ArtifactRef.parse(str(ref), sha256=ref.sha256, bytes=ref.bytes) == ref


@pytest.mark.parametrize(
    "cls",
    [
        CopyNumberVariantPerturbation,
        NaturalGeneAbsencePerturbation,
        NaturalGenePresencePerturbation,
        SequenceVariantPerturbation,
        GeneAdditionPerturbation,
        HeterologousPathwayPerturbation,
        PromoterDrivenGeneIntegrationPerturbation,
        VariablePromoterReporterPerturbation,
        VariableUtrReporterPerturbation,
    ],
)
def test_sequence_pointer_is_one_ref_field(cls: type[GenePerturbation]) -> None:
    """One field points at sequence, and it carries its own sha256.

    The natural-variation leaves point by ``sequence_ref``; the ADDITION leaves point by
    ``placement`` (P4), which is required with no default so the pointer is stated or
    typed absent rather than silently ``None``. Neither family may carry a loose
    string pair beside it: a uri without its hash, or a contig id without the bytes, is
    the shape that let 26 of 26 served gene-addition stores lose their plasmid pointers.
    """
    fields = cls.model_fields
    loose = {
        "sequence_uri",
        "sequence_sha256",
        "plasmid_contig_id",
        "locus_tag",
        "contig_locus_tag",
        "contig_sha256",
    }
    assert loose.isdisjoint(fields), (cls.__name__, sorted(loose & set(fields)))
    if issubclass(cls, GeneAdditionPerturbation):
        assert fields["placement"].is_required()
        assert "sequence_ref" not in fields
        instance = _instance(cls)
        assert isinstance(instance, GeneAdditionPerturbation)
        placement = instance.placement
        if placement is None:
            assert "placement" in instance.gapped_fields()
        else:
            assert placement.contig_ref.sha256 == placement.contig_sha256
            assert all(
                call.reference_contig_sha256 == placement.contig_sha256
                for call in placement.variants
            )
        return
    assert "sequence_ref" in fields
    assert fields["sequence_ref"].default is None
    assert "sequence_source" in fields


def test_a_loss_of_function_call_points_at_its_matrix_never_a_sequence() -> None:
    """#987: a call is a release matrix's statement, stored as released; it carries the
    matrix (``call_ref``) and the row's own keys, and no allele or presence lookup.
    """
    fields = NaturalLossOfFunctionPerturbation.model_fields
    assert fields["call_ref"].is_required()
    assert {"sequence_ref", "sequence_source", "allele_status"}.isdisjoint(fields)
    assert {"release_code", "release_name", "release_gene_name", "release_span"} <= (
        set(fields)
    )


# --------------------------------------------------------------------------- #
# SOTerm well-formedness (the reusable SO record used by the ontology).
# --------------------------------------------------------------------------- #
def test_soterm_accepts_valid_id() -> None:
    term = schema.SOTerm(so_id="SO:0000159", name="deletion")
    assert term.so_id == "SO:0000159"


def test_soterm_rejects_malformed_id() -> None:
    with pytest.raises(ValueError):
        schema.SOTerm(so_id="SO:159", name="deletion")


# --------------------------------------------------------------------------- #
# EngineeredCopyNumberPerturbation + ploidy: HIP/HOP chemogenomics support.
# --------------------------------------------------------------------------- #
def test_engineered_cnv_discriminator_and_defaults() -> None:
    """The engineered CNV leaf carries its own unique tag + engineered provenance."""
    pert = EngineeredCopyNumberPerturbation(
        systematic_gene_name="YAL001C",
        perturbed_gene_name="TFC3",
        copy_number=1.0,
        reference_copy_number=2.0,
        marker="KanMX",
    )
    assert pert.perturbation_type == "engineered_copy_number"
    assert pert.provenance == "engineered"
    assert pert.state == "present"
    assert pert.mechanism_so_id == "SO:0001019"
    assert pert.mechanism_so_name == "copy_number_variation"


def test_engineered_cnv_uses_real_systematic_validator() -> None:
    """These are reference genes, not pangenome ORFs -- the strict validator applies."""
    with pytest.raises(ValueError):
        EngineeredCopyNumberPerturbation(
            systematic_gene_name="pangenome1011:orf1",
            perturbed_gene_name="orf1",
            copy_number=1.0,
            reference_copy_number=2.0,
        )


def test_engineered_cnv_marker_is_optional() -> None:
    """``marker`` defaults to None (an unmarked dosage change)."""
    pert = EngineeredCopyNumberPerturbation(
        systematic_gene_name="YAL001C",
        perturbed_gene_name="TFC3",
        copy_number=3.0,
        reference_copy_number=1.0,
    )
    assert pert.marker is None


def test_reference_genome_ploidy_default_and_values() -> None:
    """Ploidy defaults to haploid (backward-compatible) and accepts diploid."""
    assert (
        schema.ReferenceGenome(
            species="s",
            strain="w",
            assembly_set="sgd_S288C_R64-4-1_20230830",
            assembly_accession="GCA_000146045.2",
        ).ploidy
        == "haploid"
    )
    assert (
        schema.ReferenceGenome(
            species="s",
            strain="w",
            ploidy="diploid",
            assembly_set="sgd_S288C_R64-4-1_20230830",
            assembly_accession="GCA_000146045.2",
        ).ploidy
        == "diploid"
    )
    with pytest.raises(ValueError):
        schema.ReferenceGenome(
            species="s",
            strain="w",
            ploidy="triploid",  # type: ignore[arg-type]  # the refusal under test
            assembly_set="sgd_S288C_R64-4-1_20230830",
            assembly_accession="GCA_000146045.2",
        )


def test_hip_style_record_round_trips() -> None:
    """HIP: diploid ReferenceGenome + heterozygous deletion as copy 1 of 2."""
    ref = schema.ReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain="BY4743",
        ploidy="diploid",
        assembly_set="sgd_S288C_R64-4-1_20230830",
        assembly_accession="GCA_000146045.2",
    )
    geno = schema.Genotype(
        perturbations=[
            EngineeredCopyNumberPerturbation(
                systematic_gene_name="YAL001C",
                perturbed_gene_name="TFC3",
                copy_number=1.0,
                reference_copy_number=2.0,
                marker="KanMX",
            )
        ]
    )
    assert ref.ploidy == "diploid"
    back = schema.Genotype.model_validate(geno.model_dump())
    assert isinstance(back.perturbations[0], EngineeredCopyNumberPerturbation)
    assert back.perturbations[0].copy_number == 1.0
    assert back.perturbations[0].reference_copy_number == 2.0


def test_hop_style_record_round_trips() -> None:
    """HOP: diploid ReferenceGenome + homozygous deletion stays absence (Deletion).

    Uses the concrete KanMX deletion leaf (the abstract ``DeletionPerturbation`` base is
    not a union member); it remains an AXIS-1 absence, NOT an engineered CNV.
    """
    ref = schema.ReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain="BY4743",
        ploidy="diploid",
        assembly_set="sgd_S288C_R64-4-1_20230830",
        assembly_accession="GCA_000146045.2",
    )
    geno = schema.Genotype(
        perturbations=[
            KanMxDeletionPerturbation(
                systematic_gene_name="YAL001C", perturbed_gene_name="TFC3"
            )
        ]
    )
    assert ref.ploidy == "diploid"
    back = schema.Genotype.model_validate(geno.model_dump())
    assert isinstance(back.perturbations[0], KanMxDeletionPerturbation)
    assert back.perturbations[0].state == "absent"
    assert not isinstance(back.perturbations[0], EngineeredCopyNumberPerturbation)


# --------------------------------------------------------------------------- #
# CRISPR perturbations: expression-modulation axis + CRISPR-deletion mechanism.
# --------------------------------------------------------------------------- #
def test_crispr_deletion_is_a_deletion() -> None:
    """CRISPRd is a THIRD deletion MECHANISM: it IS-A DeletionPerturbation (so any
    "all absences" filter catches it) yet carries the guide the paper released.
    """
    inst = CrisprDeletionPerturbation(
        systematic_gene_name="YAL001C",
        perturbed_gene_name="TFC3",
        crispr=CrisprConstruct(
            effector="SaCas9", guide_sequence="TGGGATGAACACCATCAAGT"
        ),
    )
    assert isinstance(inst, DeletionPerturbation)
    assert isinstance(inst, PresenceAbsencePerturbation)
    assert inst.state == "absent"
    assert inst.mechanism_so_id == "SO:0000159"
    assert inst.provenance == "engineered"
    assert inst.crispr.effector == "SaCas9"
    # Not an expression modulation -- different axis, same tool.
    assert not isinstance(inst, ExpressionModulationPerturbation)


@pytest.mark.parametrize(
    "cls,direction",
    [
        (CrisprActivationPerturbation, "increased"),
        (CrisprInterferencePerturbation, "decreased"),
    ],
)
def test_expression_modulation_direction_defaults(
    cls: type[ExpressionModulationPerturbation], direction: str
) -> None:
    """Activation increases, interference decreases; the gene stays present, mechanism sgRNA."""
    inst = cls(**FACTORY[cls])
    assert isinstance(inst, ExpressionModulationPerturbation)
    assert inst.expression_direction == direction
    assert inst.state == "present"
    assert inst.mechanism_so_id == "SO:0001998"
    assert inst.provenance == "engineered"


def test_expression_direction_validator_rejects_bad_value() -> None:
    """expression_direction is constrained to increased | decreased."""
    with pytest.raises(ValueError):
        CrisprInterferencePerturbation(
            systematic_gene_name="YAL001C",
            perturbed_gene_name="TFC3",
            expression_direction="sideways",
            crispr=CrisprConstruct(effector="dCas9-Mxi1"),
        )


def test_crispr_construct_effector_is_required() -> None:
    """The effector must be sourced -- no default (provenance discipline)."""
    with pytest.raises(ValueError):
        CrisprConstruct()  # type: ignore[call-arg]


def test_crispr_construct_guide_is_optional_for_defer() -> None:
    """A screen that released only target genes (Mormino) scaffolds with guide_sequence=None."""
    c = CrisprConstruct(effector="dCas9-Mxi1", n_guides=3)
    assert c.guide_sequence is None
    assert c.n_guides == 3


def test_crispr_construct_plasmid_pointer_is_a_content_addressed_ref() -> None:
    """A plasmid pointer is an ArtifactRef, so it cannot exist without its sha256."""
    assert "effector_plasmid_uri" not in CrisprConstruct.model_fields
    assert "effector_plasmid_sha256" not in CrisprConstruct.model_fields
    assert CrisprConstruct(effector="dSpCas9-RD1152").effector_plasmid_ref is None
    with pytest.raises(ValueError):
        CrisprConstruct.model_validate(
            {
                "effector": "dSpCas9-RD1152",
                "effector_plasmid_ref": {
                    "tier": "objects",
                    "key": "k",
                    "path": "plasmid.gb",
                },
            }
        )
    ref = ArtifactRef(
        tier="objects", key="k", path="plasmid.gb", member="pMAGIC", sha256="a" * 64
    )
    ok = CrisprConstruct(effector="dSpCas9-RD1152", effector_plasmid_ref=ref)
    assert ok.effector_plasmid_ref == ref
    assert CrisprConstruct.model_validate(ok.model_dump()) == ok


def test_crispr_leaves_round_trip_through_genotype() -> None:
    """All three CRISPR leaves survive a Genotype round-trip preserving their class + guide."""
    geno = schema.Genotype(
        perturbations=[
            CrisprActivationPerturbation(
                systematic_gene_name="YAL001C",
                perturbed_gene_name="TFC3",
                crispr=CrisprConstruct(
                    effector="dLbCas12a-VP", guide_sequence="CCACGGCATGTCAACAGGTGAGT"
                ),
            ),
            CrisprInterferencePerturbation(
                systematic_gene_name="YAL002W",
                perturbed_gene_name="VPS8",
                crispr=CrisprConstruct(
                    effector="dSpCas9-RD1152", guide_sequence="CGTACTACCAGATAACCTAA"
                ),
            ),
            CrisprDeletionPerturbation(
                systematic_gene_name="YAL003W",
                perturbed_gene_name="EFB1",
                crispr=CrisprConstruct(
                    effector="SaCas9", guide_sequence="TGGGATGAACACCATCAAGT"
                ),
            ),
        ]
    )
    back = schema.Genotype.model_validate(geno.model_dump())
    by_type = {p.perturbation_type: p for p in back.perturbations}
    act = by_type["crispr_activation"]
    ci = by_type["crispr_interference"]
    cd = by_type["crispr_deletion"]
    assert isinstance(act, CrisprActivationPerturbation)
    assert isinstance(ci, CrisprInterferencePerturbation)
    assert isinstance(cd, CrisprDeletionPerturbation)
    assert ci.crispr.guide_sequence == "CGTACTACCAGATAACCTAA"
