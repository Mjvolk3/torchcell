# torchcell/verification/runners
# [[torchcell.verification.runners]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/runners
"""Runnable L0-L4 verification over the abstract's built datasets (roadmap WS5/WS6).

This is the in-`src` home for the verification RUNNERS (the harness logic that loads
each built LMDB, runs the per-family verifier from
:mod:`torchcell.verification.{expression,morphology}`, adds the cross-source L4 checks,
and writes a ``verification_report.json`` sibling of each
``experiment_reference_index.json``). Keeping the runners in the package -- not in
``scripts/`` -- lets them be imported, tested, and reused.

Run everything::

    ~/miniconda3/envs/torchcell/bin/python -m torchcell.verification.runners

Or import and call :func:`run_expression`, :func:`run_morphology`, or :func:`run_all`.

The three bioproduction families work the other way round: each of their datasets
already carries its own L0-L3 gate and its own raw-mirror cross-source oracles in the
loader module that owns its readers, so :func:`run_product_titer`,
:func:`run_bacterial_protein_abundance` and :func:`run_bacterial_protein_fold_change`
dispatch to those entry points and add the one rule that is the family's own, the
host-aware locus containment.

The L4 gene universe and the canonical-name resolver belong to the host a record is
written against. The yeast runners use S288C (:func:`_sgd_gene_set`, :func:`_genome`);
a bacterial runner selects both from each record's own ``genome_reference``
(:func:`_gene_set_for_reference`, :func:`_genome_for_reference`), whose
``assembly_set`` names the strain: :func:`_ecoli_k12_gene_set` for MG1655 or BW25113,
:func:`_ecoli_rel606_gene_set` for E. coli B REL606, :func:`_pputida_gene_set` for KT2440,
and W3110's RefSeq loci (:func:`_refseq_primary_gene_set`, #910).
"""

from __future__ import annotations

import gzip
import importlib
import itertools
import json
import os
import os.path as osp
import pickle
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, cast

import lmdb

from torchcell.data.experiment_dataset import resolve_interned
from torchcell.datamodels.schema import BACTERIAL_ASSEMBLY_SETS
from torchcell.sequence.genome.bacterial import (
    BacterialAssembly,
    RefSeqPrimaryAssembly,
    read_genbank,
    read_refseq_gff,
)
from torchcell.sequence.genome.ecoli.dh10b import DH10B_ASSEMBLY
from torchcell.sequence.genome.ecoli.k12 import (
    BW25113_ASSEMBLY,
    MG1655_ASSEMBLY,
    EcoliK12StrainName,
)
from torchcell.sequence.genome.ecoli.rel606 import REL606_ASSEMBLY
from torchcell.sequence.genome.ecoli.w3110 import W3110_ASSEMBLY
from torchcell.sequence.genome.pputida.kt2440 import KT2440_ASSEMBLY
from torchcell.sequence.genome.registry import PETER2018_1011, SGD_S288C_R64, resolve
from torchcell.verification.bacterial_morphology import (
    verify_bacterial_morphology_dataset,
)
from torchcell.verification.dropseq_expression import (
    verify_dropseq_expression_streaming,
)
from torchcell.verification.environment_response import (
    verify_environment_response_dataset,
    verify_environment_response_dataset_streaming,
)
from torchcell.verification.expression import (
    measured_gene_universe,
    verify_expression_dataset,
)
from torchcell.verification.fitness import (
    verify_fitness_dataset,
    verify_fitness_dataset_streaming,
)
from torchcell.verification.full_length_single_cell import (
    verify_full_length_single_cell_streaming,
)
from torchcell.verification.gene_essentiality import (
    essential_gene_set,
    essential_without_viable_deletion_result,
    verify_gene_essentiality_dataset,
)
from torchcell.verification.gene_interaction import (
    ReleasedComparison,
    pair_key,
    verify_gene_interaction_dataset,
)
from torchcell.verification.induction_timecourse import verify_induction_timecourse
from torchcell.verification.levels import l4_cross_source, validate_by_type_tag
from torchcell.verification.metabolite import (
    metabolite_gene_set,
    verify_metabolite_dataset,
)
from torchcell.verification.morphology import (
    perturbed_gene_set,
    verify_morphology_dataset,
)
from torchcell.verification.natural_isolate_response import (
    verify_natural_isolate_response_streaming,
)
from torchcell.verification.perturbation_families import (
    full_deletion_perturbation_types,
    heterologous_identifier,
    site_keyed_perturbation_types,
)
from torchcell.verification.protein import protein_gene_set, verify_protein_dataset
from torchcell.verification.pseudobulk_umi_count import (
    verify_pseudobulk_umi_count_streaming,
)
from torchcell.verification.released import (
    COSTANZO2016_P_VALUE,
    COSTANZO2016_SCORE,
    KUZMIN_FINAL_SCORE,
    KUZMIN_P_VALUE,
    InteractionValues,
    ReleasedFile,
    WorkbookInteractionColumns,
    drifted_files,
    interaction_values_from_sheet,
    interaction_values_from_table,
    interaction_values_from_workbook,
    sgd_inviable_null_annotations,
    sgd_json_digest,
)
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
)
from torchcell.verification.rnaseq import rnaseq_gene_set, verify_rnaseq_dataset
from torchcell.verification.segregant_growth import (
    segregant_gene_set,
    verify_segregant_growth_streaming,
)
from torchcell.verification.single_cell_umi_count import (
    verify_single_cell_umi_count_streaming,
)
from torchcell.verification.sourced import SourcedValue, audit_sourced_value
from torchcell.verification.splitseq_expression import (
    verify_splitseq_expression_streaming,
)
from torchcell.verification.synthetic_lethality import (
    SYNTHETIC_LETHALITY,
    SYNTHETIC_RESCUE,
    ReleasedPairs,
    pair_row_key,
    verify_synthetic_pair_dataset,
)
from torchcell.verification.visual_score import (
    verify_visual_score_dataset,
    visual_score_gene_set,
)

# --------------------------------------------------------------------------- #
# Expression datasets (WS5)
# --------------------------------------------------------------------------- #
EXPRESSION_DATASETS: dict[str, dict[str, Any]] = {
    "dm_microarray_sameith2015": {
        "root": "data/torchcell/dm_microarray_sameith2015",
        # 143 = one record per GSE42536 double-mutant array (one culture): 71 pairs x 2
        # arrays + cin5+yap6 x 1 (#1174, #1178); 72 before 2026-11-24 (pair means).
        "expected_count": 143,
        "provenance": Provenance(
            source_uri="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE42536",
            citation_key="sameithHighresolutionGeneExpression2015",
            method="GEOparse GSE42536 (GPL11232), one record per array, "
            "log2(mutant/refpool) from the Signal Norm channels, spots per gene combined",
            page="BMC Biology 13:112, Methods 'Gene expression profiling' (defers to "
            "Kemmeren 2014); SI 'Double mutants - info'",
        ),
    },
    "sm_microarray_sameith2015": {
        "root": "data/torchcell/sm_microarray_sameith2015",
        # 144 = one record per GSE42536 single-mutant array (one culture): 62 mutants
        # x 2 arrays + 20 x 1 (#1174, #1178); 82 before 2026-11-24 (mutant means).
        "expected_count": 144,
        "provenance": Provenance(
            source_uri="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE42536",
            citation_key="sameithHighresolutionGeneExpression2015",
            method="GEOparse GSE42536 (GPL11232), one record per array, "
            "log2(mutant/refpool) from the Signal Norm channels, spots per gene combined",
            page="BMC Biology 13:112, Methods 'Gene expression profiling' (defers to "
            "Kemmeren 2014); SI 'Single mutants - info'",
        ),
    },
    "microarray_kemmeren2014": {
        "root": "data/torchcell/microarray_kemmeren2014",
        # 3061 = one record per GEO array (2026.11.24, #1178): the 2,633 deletion
        # arrays of GSE42527 + GSE42526 (1,484 Table S1 mutants, 1,149 with two
        # arrays, 335 with one) and the 428 WT arrays of GSE42215, GSE42217, GSE42240
        # and GSE42241; each a full 6169-gene vector. Was 1484, one mean per mutant.
        "expected_count": 3061,
        "provenance": Provenance(
            source_uri="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE42527",
            citation_key="kemmerenLargeScaleGeneticPerturbations2014",
            method="GEOparse GSE42527/GSE42526 + WT GSE42215/GSE42217/GSE42240/"
            "GSE42241 (GPL11232), one record per array, log2(culture/refpool) with "
            "the two spots of a gene averaged",
            page="Cell 2014, Expression Profiling",
        ),
    },
}


# --------------------------------------------------------------------------- #
# Error-model microarray SCORE datasets (#1022). A release that carries a per-gene
# significance score and its p-value in place of a log ratio is its own family
# (MicroarrayExpressionScorePhenotype), so it is not in EXPRESSION_DATASETS, whose
# verifier reads expression_log2_ratio. Each loader owns its released-value re-read,
# so the registry dispatches to the loader's verify_build, as the bioproduction
# registries do.
# --------------------------------------------------------------------------- #
def _verify_hu_score(dataset_root: str, data_root: str) -> VerificationReport:
    """Hu 2007 GSE4654: the released X scores re-read, plus the Kemmeren 2014 L4."""
    from torchcell.datasets.scerevisiae import hu2007

    return hu2007.verify_build(dataset_root, data_root)


EXPRESSION_SCORE_DATASETS: dict[str, dict[str, Any]] = {
    "microarray_score_hu2007": {
        "root": "data/torchcell/microarray_score_hu2007",
        "verify": _verify_hu_score,
        "provenance": Provenance(
            source_uri="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE4654",
            citation_key="huGeneticReconstructionFunctional2007",
            method="GSE4654 family SOFT (GPL3588): error-model X score and p-value "
            "per array element, one record per mid-log TF-deletion strain",
            page="Nat Genet 39:683, Methods; Supplementary Table 1",
        ),
    }
}


def run_expression_score(data_root: str) -> bool:
    """Verify every error-model score dataset (L0-L4); write reports. True if all pass."""
    all_passed = True
    for spec in EXPRESSION_SCORE_DATASETS.values():
        abs_root = osp.join(data_root, spec["root"])
        report = cast("VerificationReport", spec["verify"](abs_root, data_root))
        out = _write_report(report, osp.join(abs_root, "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# Ratio-only two-channel microarray datasets: a release that carries only the per-ID
# log2 ratio against a reference it names (MicroarrayExpressionRatioPhenotype). Not in
# EXPRESSION_DATASETS, whose verifier orients each record against a deleted gene and
# holds every store to one platform gene universe; these records are wild-type cultures
# keyed by their platform's own IDs. Each loader owns its released-value re-read.
# --------------------------------------------------------------------------- #
def _verify_airoldi_ratio(dataset_root: str, data_root: str) -> VerificationReport:
    """Airoldi 2016 GSE57293: the four series matrices re-read against the store."""
    from torchcell.datasets.scerevisiae import airoldi2016

    return airoldi2016.verify_build(dataset_root, data_root)


def _verify_gasch_ratio(dataset_root: str, data_root: str) -> VerificationReport:
    """Gasch 2000: the released complete data set re-read against the store."""
    from torchcell.datasets.scerevisiae import gasch2000

    return gasch2000.verify_build(dataset_root, data_root)


def _verify_spellman_ratio(dataset_root: str, data_root: str) -> VerificationReport:
    """Spellman 1998 GSE22-24: the family SOFT files re-read against the store."""
    from torchcell.datasets.scerevisiae import spellman1998

    return spellman1998.verify_build(dataset_root, data_root)


EXPRESSION_RATIO_DATASETS: dict[str, dict[str, Any]] = {
    "microarray_ratio_airoldi2016": {
        "root": "data/torchcell/microarray_ratio_airoldi2016",
        "verify": _verify_airoldi_ratio,
        "provenance": Provenance(
            source_uri="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE57293",
            citation_key="airoldiSteadystateDynamicGene2016",
            method="GSE57293 series matrices (GPL7293, GPL9294, GPL11382, GPL16244): "
            "the released log2(Cy5/Cy3) per platform ID, one record per array",
            page="Mol Biol Cell 27:1383, Materials and Methods",
        ),
    },
    "microarray_ratio_gasch2000": {
        "root": "data/torchcell/microarray_ratio_gasch2000",
        "verify": _verify_gasch_ratio,
        "expected_count": 165,
        "provenance": Provenance(
            source_uri="http://genome-www.stanford.edu/yeast_stress/data.shtml",
            citation_key="gaschGenomicExpressionPrograms2000",
            method="the released complete data set: the normalized log2(Cy5/Cy3) "
            "per spotted ORF, one record per array (165 of 173 released arrays)",
            page="Mol Biol Cell 11:4241, Materials and Methods",
        ),
    },
    "microarray_ratio_spellman1998": {
        "root": "data/torchcell/microarray_ratio_spellman1998",
        "verify": _verify_spellman_ratio,
        "expected_count": 57,
        "provenance": Provenance(
            source_uri="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE22",
            citation_key="spellmanComprehensiveIdentificationCell1998",
            method="GEO GSE22, GSE23 and GSE24 family SOFT files: the released VALUE "
            "(log2 Cy5/Cy3, flagged spots removed) per spot, one record per array",
            page="Mol Biol Cell 9:3273, Materials and Methods",
        ),
    },
}


def run_expression_ratio(data_root: str) -> bool:
    """Verify every ratio-only microarray dataset (L0-L3); write reports. True if all pass."""
    all_passed = True
    for spec in EXPRESSION_RATIO_DATASETS.values():
        abs_root = osp.join(data_root, spec["root"])
        report = cast("VerificationReport", spec["verify"](abs_root, data_root))
        out = _write_report(report, osp.join(abs_root, "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# Environment-series microarray log-ratio datasets (Brauer 2008): two-colour arrays of
# a strain grown across conditions, each against one reference culture. The phenotype
# is the log-ratio leaf EXPRESSION_DATASETS verifies, but that family's gate orients
# every record against a deleted gene and compares one platform's gene universe, and
# these records have neither. Each loader owns its released-value re-read, so the
# registry dispatches to the loader's verify_build, as the score family does. The
# family is the environment series, not the array technology: Causton 2001's
# single-sample GeneChip time courses (the single-channel leaf, #1608) are verified
# here by their own loader too.
# --------------------------------------------------------------------------- #
def _verify_brauer_expression(dataset_root: str, data_root: str) -> VerificationReport:
    """Brauer 2008 GSE8825: every stored record re-read against the pinned SOFT file."""
    from torchcell.datasets.scerevisiae import brauer2008

    return brauer2008.verify_build(dataset_root, data_root)


def _verify_causton_expression(dataset_root: str, data_root: str) -> VerificationReport:
    """Causton 2001: every stored array re-read against the pinned released table."""
    from torchcell.datasets.scerevisiae import causton2001

    return causton2001.verify_build(dataset_root, data_root)


ENVIRONMENT_EXPRESSION_DATASETS: dict[str, dict[str, Any]] = {
    "microarray_brauer2008": {
        "root": "data/torchcell/microarray_brauer2008",
        "verify": _verify_brauer_expression,
        "provenance": Provenance(
            source_uri="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE8825",
            citation_key="brauerCoordinationGrowthRate2008",
            method="GSE8825 family SOFT (GPL884): log2(chemostat/reference) and the "
            "processed channel signals per released feature name, one record per "
            "array of a nutrient-limited chemostat at a set dilution rate",
            page="Mol Biol Cell 19:352, Materials and Methods",
        ),
    },
    "single_channel_microarray_causton2001": {
        "root": "data/torchcell/single_channel_microarray_causton2001",
        "verify": _verify_causton_expression,
        # One record per released sample column of environ.txt (si/si1.txt).
        "expected_count": 45,
        "provenance": Provenance(
            source_uri="https://doi.org/10.1091/mbc.12.2.323",
            citation_key="caustonRemodelingYeastGenome2001",
            method="the Young-lab table environ.txt: the control-scaled Affymetrix "
            "GeneChip signal floored at 20 and its present/absent call per released "
            "ORF, one record per array of a culture before or after a change of "
            "environment",
            page="Mol Biol Cell 12:323, Materials and Methods",
        ),
    },
}


def run_environment_expression(data_root: str) -> bool:
    """Verify every environment-series microarray dataset (L0-L4). True if all pass."""
    all_passed = True
    for spec in ENVIRONMENT_EXPRESSION_DATASETS.values():
        abs_root = osp.join(data_root, spec["root"])
        report = cast("VerificationReport", spec["verify"](abs_root, data_root))
        out = _write_report(report, osp.join(abs_root, "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# Morphology dataset (WS6). The Ohya LMDB lives under the KG-build tree
# (`database/data/...`), which may be owned by the KG-build user and read-only; we READ
# it there and WRITE the report to the writable `data/torchcell/...` tree.
# --------------------------------------------------------------------------- #
OHYA_SOURCE_ROOT = "data/torchcell/scmd_ohya2005"
OHYA_REPORT_ROOT = "data/torchcell/scmd_ohya2005"
# 4718 mutant strains + 122 released his3 wild-type samples, one record each (#1178)
OHYA_EXPECTED_COUNT = 4840
OHYA_EXPECTED_REPLICATE_RECORDS = 122
OHYA_PROVENANCE = Provenance(
    source_uri="http://www.yeast.ib.k.u-tokyo.ac.jp/SCMD/ (mt4718data.tsv, wt122data.tsv)",
    citation_key="ohyaHighdimensionalLargescalePhenotyping2005a",
    method=(
        "SCMD CalMorph TSV (mt4718 mutants + wt122 wildtype); one record per mutant "
        "strain and per wild-type sample (replicate_id = NAME)"
    ),
    page="Ohya et al. 2005 PNAS; PMID 16365294",
)
# Ohnuki 2022 high-throughput CalMorph morphology (drug-hypersensitive 3Delta quadruple
# deletions). Every one of the 1982 released mutant rows (#1045): the PDR1 and SNQ2
# target rows and the HRD1 row, whose two blank cells are key-absent (declared below as
# the one incomplete record), included.
OHNUKI2022_EXPECTED_INCOMPLETE = 1
OHNUKI2022_SOURCE_ROOT = "data/torchcell/scmd_ohnuki2022"
OHNUKI2022_REPORT_ROOT = "data/torchcell/scmd_ohnuki2022"
# 1982 quadruple mutants + 749 released 3Delta replicates, one record each (#1178)
OHNUKI2022_EXPECTED_COUNT = 2731
OHNUKI2022_EXPECTED_REPLICATE_RECORDS = 749
OHNUKI2022_PROVENANCE = Provenance(
    source_uri=(
        "http://www.yeast.ib.k.u-tokyo.ac.jp/SCMD/ "
        "(quad1982data.tsv, wt749data.tsv; pj=quadruple)"
    ),
    citation_key="ohnukiHighthroughputPlatformYeast2022",
    method=(
        "SCMD2 CalMorph quadruple-set TSV (quad1982 mutants + wt749 3Delta replicates, "
        "one record each, replicate_id = NAME); raw per-strain CalMorph averages; target KanMX deletion in the fixed 3Delta "
        "pdr1Delta::NATMX pdr3Delta::KlURA3 snq2Delta::KlLEU2 background (strain Y13206); "
        "liquid YPD, 25 C. quad1982data.tsv "
        "sha256=5a1d45005c1249a77b0608ee7e6678c045c14464cf67bfc149b24fcaeb4854c0, "
        "wt749data.tsv "
        "sha256=4603aadf6ae5a3187e447c5d0df1f6bfb30a2292ddb687beb9a871b14769094d"
    ),
    page="npj Syst Biol Appl 2022 8:3 (doi:10.1038/s41540-022-00212-1); PMID 35087094",
)

# Expression deletion datasets whose genes should be CONTAINED in Ohya's set.
DELETION_GENE_SOURCES = {
    "microarray_kemmeren2014": "data/torchcell/microarray_kemmeren2014",
    "sm_microarray_sameith2015": "data/torchcell/sm_microarray_sameith2015",
    "dm_microarray_sameith2015": "data/torchcell/dm_microarray_sameith2015",
}
# Empirically Kemmeren=0.970, SM Sameith=0.988; 0.90 leaves headroom for genes
# legitimately profiled for expression but absent from the morphology screen.
MIN_GENE_OVERLAP = 0.90

# --------------------------------------------------------------------------- #
# Ohnuki 2018 morphology dataset (essential-gene heterozygous diploid CalMorph).
# Same CalMorph verifier as Ohya, but the perturbations are 50%-dosage HIP het
# deletions (EngineeredCopyNumberPerturbation), NOT full KOs, and the gene set is
# essential genes -- so the L4 cross-source check is SGD R64 containment (essential
# ORFs are a subset of the reference gene universe), not the nonessential-deletion
# expression-dataset containment used for Ohya.
# --------------------------------------------------------------------------- #
OHNUKI_SOURCE_ROOT = "data/torchcell/scmd_ohnuki2018"
OHNUKI_REPORT_ROOT = "data/torchcell/scmd_ohnuki2018"
# 1112 essential-gene het diploids + 114 released BY4743 wild-type replicates (#1178)
OHNUKI_EXPECTED_COUNT = 1226
OHNUKI_EXPECTED_REPLICATE_RECORDS = 114
OHNUKI_PROVENANCE = Provenance(
    source_uri=(
        "http://www.yeast.ib.k.u-tokyo.ac.jp/SCMD/ "
        "(ess1112data.tsv, wt114data.tsv; SCMD2 portal per Data Availability)"
    ),
    citation_key="ohnukiHighdimensionalSinglecellPhenotyping2018",
    method=(
        "SCMD2 CalMorph TSV (ess1112 essential-gene heterozygous BY4743 diploids + "
        "wt114 WT replicate averages, one record each, replicate_id = NAME); "
        "optimal arm only (liquid YPD, 25 C); genotype = "
        "EngineeredCopyNumberPerturbation(copy 1 of 2, KanMX); ORFs validated vs SGD R64"
    ),
    page=(
        "Ohnuki & Ohya 2018 PLoS Biol 16(5):e2005130 (PMID 29768403); "
        "ess1112data.tsv "
        "sha256=2d168bd1c436c7edae0ab3eb07e99e4c41f3b12f69607a7f3a00092eed7c4b03, "
        "wt114data.tsv "
        "sha256=f48d42da2c727854b83b70e8768cfb42ada0e5118f6074765698d3045862804e"
    ),
)


def _load_interned(abs_root: str) -> dict[str, Any]:
    """Load the sibling ``interned`` env (content-addressed sub-objects) into a RAM dict.

    Empty dict when there is no ``interned`` dir (a legacy inline LMDB), so resolving is a
    no-op there. Mirrors :meth:`ExperimentDataset._load_interned` so these raw cursor readers
    resolve ``{"$ref": ...}`` pointers exactly as ``get_single_item`` does. The interned env
    holds only a handful of constant sub-objects, so loading it whole is cheap even for the
    streaming path (the records are what's large, not the interned set).
    """
    interned_dir = osp.join(abs_root, "processed", "interned")
    if not osp.isdir(interned_dir):
        return {}
    env = lmdb.open(interned_dir, readonly=True, lock=False)
    interned: dict[str, Any] = {}
    with env.begin() as txn:
        for key, value in txn.cursor():
            interned[key.decode()] = pickle.loads(value)
    env.close()
    return interned


def load_records(abs_root: str) -> list[dict[str, Any]]:
    """Read every LMDB entry under ``<abs_root>/processed/lmdb``, resolving interned sub-objects."""
    interned = _load_interned(abs_root)
    env = lmdb.open(osp.join(abs_root, "processed", "lmdb"), readonly=True, lock=False)
    records: list[dict[str, Any]] = []
    with env.begin() as txn:
        cursor = txn.cursor()
        for _, value in cursor:
            records.append(resolve_interned(pickle.loads(value), interned))
    env.close()
    return records


def stream_records(abs_root: str) -> Any:
    """Yield every LMDB entry under ``<abs_root>/processed/lmdb``, resolving interned sub-objects.

    Memory-bounded alternative to :func:`load_records` for very large datasets (e.g.
    the 30M-record Hoepfner HIP-HOP atlas) whose full materialization would exceed RAM.
    The interned set is small and loaded once up front; only the records stream.
    """
    interned = _load_interned(abs_root)
    env = lmdb.open(osp.join(abs_root, "processed", "lmdb"), readonly=True, lock=False)
    try:
        with env.begin() as txn:
            cursor = txn.cursor()
            for _, value in cursor:
                yield resolve_interned(pickle.loads(value), interned)
    finally:
        env.close()


def _write_report(report: VerificationReport, report_dir: str) -> str:
    """Write a report as ``verification_report.json`` in ``report_dir``; return path."""
    os.makedirs(report_dir, exist_ok=True)
    out = osp.join(report_dir, "verification_report.json")
    with open(out, "w") as handle:
        handle.write(report.model_dump_json(indent=2))
    return out


def run_expression(data_root: str) -> bool:
    """Verify all expression datasets (L0-L4) and write their reports. True if all pass."""
    reports: dict[str, VerificationReport] = {}
    universes: dict[str, set[str]] = {}
    for name, spec in EXPRESSION_DATASETS.items():
        abs_root = osp.join(data_root, spec["root"])
        records = load_records(abs_root)
        report = verify_expression_dataset(
            records,
            dataset_name=name,
            provenance=spec["provenance"],
            expected_count=spec["expected_count"],
        )
        reports[name] = report
        universes[name] = measured_gene_universe(records)

    # L4: every expression dataset measures the same platform gene universe.
    ref_name = next(iter(universes))
    ref_universe = universes[ref_name]
    for name, universe in universes.items():
        if name == ref_name:
            continue
        all_genes = sorted(ref_universe | universe)
        shared = [
            (g, 1.0 if g in ref_universe else 0.0, 1.0 if g in universe else 0.0)
            for g in all_genes
        ]
        result = l4_cross_source(shared, tol=0.0).model_copy(
            update={"name": f"gene_universe_vs_{ref_name}"}
        )
        reports[name].add(result)

    all_passed = True
    for name, report in reports.items():
        report_dir = osp.join(
            data_root, EXPRESSION_DATASETS[name]["root"], "preprocess"
        )
        out = _write_report(report, report_dir)
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# Induction time-course expression (Hackett 2020 IDEA, yeast wave 2): two-colour arrays
# of a chemostat time course after one regulator is induced. Not the microarray family:
# no deletion to orient against, a different platform gene universe, and every record
# re-read against two releases (the IDEA site table and Dataset EV2) plus EV1 and GEO.
# --------------------------------------------------------------------------- #
INDUCTION_TIMECOURSE_DATASETS: dict[str, dict[str, Any]] = {
    "induction_timecourse_hackett2020": {
        "root": "data/torchcell/induction_timecourse_hackett2020",
        # 217 IDEA courses x their arrays (1,693) minus the 3 courses whose strain has
        # no Table EV1 row (21 arrays), plus the 10 validation courses (80 arrays).
        "expected_count": 1752,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/hackettLearningCausalNetworks2020/data/"
                "idea_tall_expression_data.zip (IDEA site bucket) and si/"
                "MSB-16-e9174-s006.xlsx (Dataset EV2), strains from si/"
                "MSB-16-e9174-s002.xls (Table EV1)"
            ),
            citation_key="hackettLearningCausalNetworks2020",
            sha256="2fec89f98c602049f2964ca80821d540b50e579fe799d8694fd742731830accc",
            method=(
                "one InductionTimecourseExpressionExperiment per (time course, time "
                "point): the cleaned log2 ratio vs the same culture at t = 0 with the "
                "authors' noise SD, plus the channel medians and the unprocessed, "
                "thresholded, selected and shrunken layers; genotype = the inducible "
                "promoter insertion of Table EV1 on a typed strain background; "
                "environment = the limited chemostat at duration_hours after 1 uM "
                "beta-estradiol"
            ),
            page="Mol Syst Biol 16:e9174 (doi:10.15252/msb.20199174); Methods; Appendix",
        ),
    }
}


def verify_induction_timecourse_dataset(
    name: str, data_root: str, abs_root: str | None = None
) -> VerificationReport:
    """One INDUCTION_TIMECOURSE_DATASETS entry's report (written by the caller)."""
    spec = INDUCTION_TIMECOURSE_DATASETS[name]
    root = abs_root or osp.join(data_root, spec["root"])
    return verify_induction_timecourse(
        lambda: stream_records(root),
        dataset_name=name,
        provenance=spec["provenance"],
        expected_count=spec["expected_count"],
        raw_dir=Path(root) / "raw",
        preprocess_dir=Path(root) / "preprocess",
        library_root=Path(data_root) / "torchcell-library",
        data_root=Path(data_root),
        sgd_genes=_sgd_gene_set(data_root),
    )


def run_induction_timecourse(data_root: str) -> bool:
    """Verify induction time-course expression datasets (L0-L4). True if all pass."""
    all_passed = True
    for name, spec in INDUCTION_TIMECOURSE_DATASETS.items():
        report = verify_induction_timecourse_dataset(name, data_root)
        out = _write_report(report, osp.join(data_root, spec["root"], "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


def _l4_gene_containment(
    ohya_genes: set[str], other_name: str, other_genes: set[str]
) -> LevelResult:
    """L4: fraction of ``other_genes`` in Ohya's deletion set is >= MIN_GENE_OVERLAP."""
    overlap = len(other_genes & ohya_genes) / len(other_genes) if other_genes else 0.0
    return LevelResult(
        level=Level.L4,
        name=f"gene_containment_{other_name}",
        passed=overlap >= MIN_GENE_OVERLAP,
        message=(
            f"{overlap:.3f} of {other_name}'s {len(other_genes)} deletion genes "
            f"are in Ohya (>= {MIN_GENE_OVERLAP})"
        ),
        details={
            "n_other": len(other_genes),
            "n_in_ohya": len(other_genes & ohya_genes),
            "overlap": overlap,
            "missing_examples": sorted(other_genes - ohya_genes)[:20],
        },
    )


def run_morphology(data_root: str) -> bool:
    """Verify the Ohya morphology dataset (L0-L4) and write its report. True if it passes."""
    ohya_abs = osp.join(data_root, OHYA_SOURCE_ROOT)
    ohya_records = load_records(ohya_abs)
    report = verify_morphology_dataset(
        ohya_records,
        dataset_name="scmd_ohya2005",
        provenance=OHYA_PROVENANCE,
        expected_count=OHYA_EXPECTED_COUNT,
        expected_replicate_records=OHYA_EXPECTED_REPLICATE_RECORDS,
    )

    ohya_genes = perturbed_gene_set(ohya_records)
    for name, root in DELETION_GENE_SOURCES.items():
        other_abs = osp.join(data_root, root)
        if not osp.exists(osp.join(other_abs, "processed", "lmdb")):
            continue
        report.add(
            _l4_gene_containment(
                ohya_genes, name, perturbed_gene_set(load_records(other_abs))
            )
        )

    out = _write_report(report, osp.join(data_root, OHYA_REPORT_ROOT, "preprocess"))
    print(report.summary())
    print(f"  -> verified LMDB: {osp.join(ohya_abs, 'processed', 'lmdb')}")
    print(f"  -> wrote report:  {out}\n")
    return report.passed


def run_morphology_ohnuki(data_root: str) -> bool:
    """Verify the Ohnuki 2018 morphology dataset (L0-L4) and write its report.

    Same CalMorph L0-L3 gate as Ohya; L4 is SGD R64 containment (the essential-gene
    heterozygote ORFs are a subset of the S288C reference gene universe).
    """
    ohnuki_abs = osp.join(data_root, OHNUKI_SOURCE_ROOT)
    ohnuki_records = load_records(ohnuki_abs)
    report = verify_morphology_dataset(
        ohnuki_records,
        dataset_name="scmd_ohnuki2018",
        provenance=OHNUKI_PROVENANCE,
        expected_count=OHNUKI_EXPECTED_COUNT,
        expected_replicate_records=OHNUKI_EXPECTED_REPLICATE_RECORDS,
    )
    sgd_genes = _sgd_gene_set(data_root)
    report.add(
        _l4_rnaseq_gene_containment(
            sgd_genes, perturbed_gene_set(ohnuki_records)
        ).model_copy(update={"name": "gene_containment_sgd"})
    )
    out = _write_report(report, osp.join(data_root, OHNUKI_REPORT_ROOT, "preprocess"))
    print(report.summary())
    print(f"  -> verified LMDB: {osp.join(ohnuki_abs, 'processed', 'lmdb')}")
    print(f"  -> wrote report:  {out}\n")
    return report.passed


def run_ohnuki_morphology(data_root: str) -> bool:
    """Verify the Ohnuki 2022 morphology dataset (L0-L4); write its report. True if pass.

    L4 = the screened Ohnuki genes (a diagnostic subset selected from the same 4718
    non-essential morphology genes) are CONTAINED in Ohya 2005's deletion set.
    """
    ohnuki_abs = osp.join(data_root, OHNUKI2022_SOURCE_ROOT)
    ohnuki_records = load_records(ohnuki_abs)
    report = verify_morphology_dataset(
        ohnuki_records,
        dataset_name="scmd_ohnuki2022",
        provenance=OHNUKI2022_PROVENANCE,
        expected_count=OHNUKI2022_EXPECTED_COUNT,
        expected_replicate_records=OHNUKI2022_EXPECTED_REPLICATE_RECORDS,
        expected_incomplete=OHNUKI2022_EXPECTED_INCOMPLETE,
    )
    ohya_abs = osp.join(data_root, OHYA_SOURCE_ROOT)
    if osp.exists(osp.join(ohya_abs, "processed", "lmdb")):
        ohya_genes = perturbed_gene_set(load_records(ohya_abs))
        report.add(
            _l4_gene_containment(
                ohya_genes, "scmd_ohnuki2022", perturbed_gene_set(ohnuki_records)
            )
        )
    out = _write_report(
        report, osp.join(data_root, OHNUKI2022_REPORT_ROOT, "preprocess")
    )
    print(report.summary())
    print(f"  -> verified LMDB: {osp.join(ohnuki_abs, 'processed', 'lmdb')}")
    print(f"  -> wrote report:  {out}\n")
    return report.passed


# --------------------------------------------------------------------------- #
# Visual-score datasets (WS7)
# --------------------------------------------------------------------------- #
VISUAL_SCORE_DATASETS: dict[str, dict[str, Any]] = {
    "carotenoid_ozaydin2013": {
        "root": "data/torchcell/carotenoid_ozaydin2013",
        # One record per scored transformation (#1045, #1176): Sheet 1's 4,607
        # numeric rows (130 ORFs on two plates) plus the 120 numeric 2nd Screen cells
        # of the second round of transformation (118 ORFs, PDR11 by name, the WT row).
        "expected_count": 4727,
        "allow_duplicate_orfs": True,
        "provenance": Provenance(
            source_uri="https://ars.els-cdn.com/content/image/1-s2.0-S109671761200081X-mmc1.xlsx",
            citation_key="ozaydinCarotenoidbasedPhenotypicScreen2013a",
            method="Elsevier ESM xlsx; colony-color visual carotenoid screen (-5..+5)",
            page="SI Sheet 1 'Color scores of all deletions'",
        ),
    }
}


def run_visual_score(data_root: str) -> bool:
    """Verify visual-score datasets (L0-L4) and write reports. True if all pass."""
    ohya_abs = osp.join(data_root, OHYA_SOURCE_ROOT)
    ohya_genes: set[str] = set()
    if osp.exists(osp.join(ohya_abs, "processed", "lmdb")):
        ohya_genes = perturbed_gene_set(load_records(ohya_abs))

    all_passed = True
    for name, spec in VISUAL_SCORE_DATASETS.items():
        abs_root = osp.join(data_root, spec["root"])
        records = load_records(abs_root)
        report = verify_visual_score_dataset(
            records,
            dataset_name=name,
            provenance=spec["provenance"],
            expected_count=int(spec["expected_count"]),
            allow_duplicate_orfs=bool(spec.get("allow_duplicate_orfs", False)),
        )
        if ohya_genes:
            report.add(
                _l4_gene_containment(
                    ohya_genes, "scmd_ohya2005", visual_score_gene_set(records)
                )
            )
        out = _write_report(report, osp.join(abs_root, "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# Metabolite datasets (WS8)
# --------------------------------------------------------------------------- #
METABOLITE_DATASETS: dict[str, dict[str, Any]] = {
    "betaxanthin_cachera2023": {
        "root": "data/torchcell/betaxanthin_cachera2023",
        # One record per colony since #1177: 68,822 colonies of 4,759 gene tokens plus
        # the 12 WT control colonies (scratch build of the pinned QD1_2_4_6.csv,
        # 2026-11-24; 4,759 per-gene means before).
        "expected_count": 68834,
        # The reference is the authors' WT summary (GA1_2_4_6.csv WT row), not 0.
        "reference_centered": False,
        "provenance": Provenance(
            source_uri="https://raw.githubusercontent.com/pc2912/CRI-SPA_repo/2c800ab7b9811456f353d325be75b24e938440c6/QD1_2_4_6.csv",
            citation_key="cacheraCRISPAHighthroughputMethod2023",
            method="CRI-SPA corrected colony HSV yellowness score (24h) as betaxanthin proxy; one record per colony, WT control colonies included, vs the authors' WT summary",
            page="CRI-SPA GitHub QD1_2_4_6.csv (screen repeats 1/2/4/6, per colony)",
        ),
    },
    "amino_acid_mulleder2016": {
        "root": "data/torchcell/amino_acid_mulleder2016",
        # 4,678 released mM rows + 5,053 data_raw cultures, one record each (#1178).
        "expected_count": 9731,
        "reference_centered": False,  # absolute concentrations, not centered scores
        # Must equal the loader's MEASUREMENT_TYPE and RAW_MEASUREMENT_TYPE: the mM rows
        # keep the robust-mean reference, the raw uM cultures the complemented controls.
        "protocol_measurement_types": frozenset(
            {"intracellular_concentration_mM", "cell_extract_concentration_uM"}
        ),
        "provenance": Provenance(
            source_uri="https://data.mendeley.com/datasets/bnzdhd6ck8/1",
            citation_key="mullederFunctionalMetabolomicsDescribes2016",
            method=(
                "LC-SRM intracellular amino-acid concentration (mM), batch-normalised; "
                "plus one raw cell-extract uM record per data_raw culture"
            ),
            page=(
                "Mendeley 10.17632/bnzdhd6ck8.1 Table_S3 intracellular_concentration_mM "
                "and data_raw"
            ),
        ),
    },
    "amino_acid_cooper2010": {
        "root": "data/torchcell/amino_acid_cooper2010",
        # Every one of the 4,382 Table 4 rows is a record (owner rule 2026-10-12: the
        # 22 rows whose released ORF R64 no longer carries as a gene and the 48 second
        # rows of a duplicated identifier are stored as released). Each row is the
        # authors' average of two screening replicates; the per-replicate Tables 3A/3B
        # could not be retrieved (2026-11-26, #1281).
        "expected_count": 4382,
        # 48 identifiers head two rows each, with no released key that tells the rows
        # apart: the L1 collisions are a finding.
        "allow_duplicate_strains": True,
        # linear ratio to the plate mean, reference 1.0 per key; NOT centered on 0
        "reference_centered": False,
        "provenance": Provenance(
            source_uri="torchcell-raw/cooperHighthroughputProfilingAmino2010/data/SupplementalTable4.txt",
            citation_key="cooperHighthroughputProfilingAmino2010",
            sha256="3c56cd492b4cab51249358e90c7e9731982960eb619e45b8850093e616a471fb",
            method=(
                "manual_browser deposit of Genome Research Supplemental Table 4 (login "
                "wall); CE-LIF NBD-F peak area as a linear ratio to the plate mean, "
                "duplicate traces averaged by the authors; legends .doc sha256 "
                "ca4983cda4c34318dbc3a05d10edf8e05df11f1560ffc99442df83a6a4399184"
            ),
            page="Genome Res 20:1288 Supplemental Table 4 (DC1 gr.105825.110)",
        ),
    },
    "metabolite_zelezniak2018": {
        "root": "data/torchcell/metabolite_zelezniak2018",
        # One record per (protocol, strain, released biological replicate) since #1173:
        # protocol 1 95 + 1 WT, protocol 2 51 + 1 WT, protocol 3 41 + 3 WT (scratch
        # build of the pinned release, 2026-11-24; 129 per-(strain, protocol) means before).
        "expected_count": 192,
        "reference_centered": False,  # per-protocol WT baseline, not centered
        # Must equal the loader's ZELEZNIAK_METABOLITE_PROTOCOLS measurement_types
        # (pinned by tests/torchcell/datasets/scerevisiae/test_zelezniak2018.py).
        "protocol_measurement_types": frozenset(
            {
                "lc_srm_signal_batch_corrected_uncalibrated_dataset1",
                "lc_srm_ion_pair_external_calibration_batch_corrected_unit_unstated_dataset2",
                "lc_srm_hilic_external_calibration_batch_corrected_unit_unstated_dataset3",
            }
        ),
        "provenance": Provenance(
            source_uri="https://zenodo.org/api/records/1320289/files/metabolites_dataset.data_prep.tsv/content",
            citation_key="zelezniakMachineLearningPredicts2018",
            method="LC-SRM targeted metabolomics, three protocols kept separate (Dataset 1 uncalibrated signal, Datasets 2/3 externally calibrated); one record per released biological replicate, WT included, vs the same-protocol WT summary",
            page="Zenodo 10.5281/zenodo.1320288 metabolites_dataset.data_prep.tsv",
        ),
    },
    "metabolite_dasilveira2014": {
        "root": "data/torchcell/metabolite_dasilveira2014",
        "expected_count": 130,  # every Quant row: 127 mutants + 3 WT strains (#1171)
        "reference_centered": False,  # relative abundance (a.u.) vs measured WT baseline
        "provenance": Provenance(
            source_uri="https://doi.org/10.1091/mbc.E14-03-0851",
            citation_key="daSystematicLipidomicAnalysis2014",
            method="MS lipidomics relative abundance (a.u.), Table S4 Quant sheet, one record per row (3 WT rows = empty-genotype records); measured WT baseline = mean of the 3 WT rows",
            page="library mirror daSystematicLipidomicAnalysis2014 TableS4 Quant sheet",
        ),
    },
    "organic_acid_yoshida2012": {
        "root": "data/torchcell/organic_acid_yoshida2012",
        "expected_count": 17,
        "reference_centered": False,  # absolute HPLC titers (mM) vs measured WT baseline
        "provenance": Provenance(
            source_uri="https://doi.org/10.1016/j.jbiosc.2011.12.017",
            citation_key="yoshidaIdentificationCharacterizationGenes2012",
            method="HPLC organic-acid titers (mM), static YPD 25C 72h; per-strain mean+/-SD (n=3) vs measured WT (BY4742)",
            page="J Biosci Bioeng 113:556 Table 3 (born-digital pdftotext -layout)",
        ),
    },
    "isobutanol_screen_lopez2024": {
        "root": "data/torchcell/isobutanol_screen_lopez2024",
        # First genome-wide biosensor screen (Table S2): median GFP fluorescence per YKO
        # strain; FC = median fluor(deletion) / median fluor(WT same plate). One record
        # per released row (#1045): all 4805 rows, the one with no ORF form (YLR287-A)
        # on the released-gene-name leaf; 186 ORFs carry two records.
        "expected_count": 4805,
        "allow_duplicate_orfs": True,
        "allow_duplicate_strains": True,
        "reference_centered": False,  # FC ratio vs WT control (reference metabolite_level=1.0)
        "provenance": Provenance(
            source_uri=(
                "https://dataspace.princeton.edu/handle/88435/dsp019s161956t (Montano Lopez "
                "2024 Princeton dissertation; data = supplementary_tables.xlsx sha256 f97cf13c "
                "in the library mirror). DOI-less dissertation -> Publication cites the same-lab "
                "biosensor methods paper (Montano-Lopez et al. Nat Commun 2022, PMID 35022416)"
            ),
            citation_key="lopezSystemsMetabolicEngineering2024",
            method=(
                "GFP alpha-ketoisovalerate/isobutanol-pathway biosensor (Leu1 promoter) "
                "integrated in each BY4741 (ura3D0) YKO strain; median GFP by flow cytometry "
                "in SC liquid at exponential phase, measured once (n=1). Table S2 fold change = "
                "deletion / same-plate WT. MetabolitePhenotype biosensor_gfp_fluorescence_fold_"
                "change, metabolite_level={isobutanol: FC}; genes resolved to current R64"
            ),
            page=(
                "Systems Metabolic Engineering of Isobutanol Production (Princeton 2024) Ch 3.3, "
                "Supplementary Table S2; xlsx sha256 f97cf13c..., thesis.pdf sha256 525e03b4..."
            ),
        ),
    },
    "isobutanol_validated_lopez2024": {
        "root": "data/torchcell/isobutanol_validated_lopez2024",
        # Validated re-screen (Table S3): FC>=2 (66) + FC<=0.5 (161) strains re-measured in
        # TRIPLICATE (n=3); FC average + STD (SE=STD/sqrt3). All 227 block rows are
        # records (#1045), both YBL071W-A rows included, so that ORF carries two records.
        "allow_duplicate_orfs": True,
        "allow_duplicate_strains": True,
        # (the line below is the earlier reading of the same count)
        # 227 block rows - 2 YBL071W-A
        # (contradictory 3.469 up / 0.0757 down, dropped) - 1 unresolved YIR043C = 224.
        "expected_count": 227,
        "reference_centered": False,
        "provenance": Provenance(
            source_uri=(
                "https://dataspace.princeton.edu/handle/88435/dsp019s161956t (Montano Lopez "
                "2024 Princeton dissertation; data = supplementary_tables.xlsx sha256 f97cf13c). "
                "DOI-less dissertation -> Publication cites Montano-Lopez et al. Nat Commun 2022"
            ),
            citation_key="lopezSystemsMetabolicEngineering2024",
            method=(
                "Table S3 = first-screen hits (FC>=2 or FC<=0.5) re-screened in triplicate "
                "(n=3); FC average + sample STD -> SE=STD/sqrt(3). Same biosensor/FC definition "
                "as the first screen. MetabolitePhenotype biosensor_gfp_fluorescence_fold_change"
            ),
            page=(
                "Systems Metabolic Engineering of Isobutanol Production (Princeton 2024) Ch 3.3, "
                "Supplementary Table S3; xlsx sha256 f97cf13c..., thesis.pdf sha256 525e03b4..."
            ),
        ),
    },
    "ffa_xue2025": {
        "root": "data/torchcell/ffa_xue2025",
        # In-house Xue 2025 combinatorial TF-deletion FFA titers. 177 genotype rows -> 519
        # records, one per released replicate (166 rows x 3 + 10 x 2 + 1 x 1), the three
        # wt BY4741 replicates included; the reference is the wt BY4741 summary. Each
        # strain = the POX1-FAA1-FAA4 FFA-overproduction baseline + 0-3 TF deletions
        # (letters decoded via the Abbreviations sheet; N delta = 3 + #TF letters).
        # Combinatorial -> L1 keys on the genotype signature (deletion set) plus the
        # record's replicate_id, not per-ORF.
        "expected_count": 519,
        "reference_centered": False,  # absolute FFA titers (mg/L) vs measured WT baseline
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-library/xue2025/data/Supplementary Data 1_Raw titers.xlsx "
                "(in-house/unpublished; sha256 023de80e...). No DOI -> Publication anchors to "
                "the faa1D faa4D pox1D FFA-chassis paper Runguphan & Keasling 2014 (PMID 23899824)"
            ),
            citation_key="xue2025",
            method=(
                "Combinatorial TF-deletion strains on the POX1-FAA1-FAA4 FFA-overproduction "
                "chassis; 5 free-fatty-acid species (C14:0/C16:0/C18:0/C16:1/C18:1) titered in "
                "mg/L, one record per released replicate (up to 3 per strain; n=1, no SE, "
                "replicate_id = column position). MetabolitePhenotype measurement_type=titer_mg_per_l; genotype = "
                "KanMxDeletionPerturbation per gene (markers unknown/mixed for in-house combos -> "
                "KanMX representative); env SC/30C aerobic (in-house-assumed); ref = measured WT "
                "summary (mean, SE, n=3) over its three replicate records"
            ),
            page=(
                "In-house Xue 2025 Supplementary Data 1_Raw titers.xlsx "
                "sha256=023de80ec51a4d0d1ccd6fc3506e42a44fcea6d3c3101ee7a83a005e49bbc779"
            ),
        ),
    },
    # The first bacterial metabolome. L4 is the BW25113 locus universe, not the Ohya
    # yeast deletion collection (selected from the records' own assembly pin), and the
    # reference is the deposit's measured `wt` profile on the z-score scale, so it is
    # not centered on 0.
    "metabolome_fuhrer2017": {
        "root": "data/torchcell/metabolome_fuhrer2017",
        # 3,806 z-score records (every mutant column of the z-score matrix; the
        # pooled and annotation-absent names are stored as released since 2026-10-12)
        # + 7,764 raw-intensity clone records (#1177: 7,668 Keio clones + 96 wt
        # cultures, technical pair combined; the 3 withdrawn mutants' 6 clones left
        # out) = 11,570.
        "expected_count": 11570,
        "reference_centered": False,
        # Must equal the loader's PROTOCOL_MEASUREMENT_TYPES: the per-strain z-score
        # and the per-clone raw intensity, each against its own wt reference.
        "protocol_measurement_types": frozenset(
            {"fia_tof_ms_ion_modified_z_score", "fia_tof_ms_ion_raw_intensity_clone"}
        ),
        "provenance": Provenance(
            source_uri="https://www.ebi.ac.uk/biostudies/studies/S-BSST5",
            citation_key="fuhrerGenomewideLandscapeGene2017",
            method=(
                "FIA-TOF-MS modified ion z-scores per Keio deletion strain (7,534 ions, "
                "negative and positive mode), two biological replicates per strain; "
                "reference = the deposit's measured `wt` profile on the same scale. "
                "Plus one raw-intensity record per clone (two technical injections "
                "combined) against the mean of the 96 wt cultures. "
                "Deposit column names are gene NAMES, joined to Table EV1A and stored "
                "under the strain's BW25113 locus tag through its Keio JW synonym"
            ),
            page=(
                "Mol Syst Biol 13:907; S-BSST5 zscore_neg.tsv, zscore_pos.tsv, "
                "rawdata_neg_all.tsv, rawdata_pos_all.tsv"
            ),
        ),
    },
    # The paired-modality chemostat metabolome, one record per culture: 24 BW25113 Keio
    # disruptants at 0.2 h-1 (pfkA twice), the wild type at 0.1, 0.4, 0.5 and 0.7 h-1
    # and the five 0.2 h-1 wild-type cultures; the reference is the wild-type
    # 0.2 h-1 control of each record's OWN measurement series, restricted to the
    # metabolites that record also detected, so it is an absolute baseline and not
    # centered on 0. L4 is the BW25113 locus universe, read off the records' own
    # assembly pin.
    "metabolome_ishii2007": {
        "root": "data/torchcell/metabolome_ishii2007",
        # 35 Metabolite columns - 1 empty (GR04x) = 34 records, one per culture
        # (#1178): 24 disruptants at 0.2 h-1 plus the second pfkA culture KO05x, the
        # wild type at 0.1, 0.4, 0.5 and 0.7 h-1 (Environment.dilution_rate_per_hour,
        # #753), and the five 0.2 h-1 wild-type cultures RF02-RF06, told apart by
        # replicate_id.
        "expected_count": 34,
        "reference_centered": False,
        # The four wild-type records share one empty genotype and differ only in
        # dilution rate, so L1 uniqueness keys on (strain, environment).
        "environment_keyed": True,
        "provenance": Provenance(
            source_uri="http://ecoli.iab.keio.ac.jp/Quantitative_data.xls",
            citation_key="ishiiMultipleHighThroughputAnalyses2007",
            sha256=("2b7663f505af2137d31697a4d316eb1f7ffd24274f73e4844d27d03348313888"),
            method=(
                "CE-TOFMS intracellular concentration in mM per glucose-limited "
                "chemostat culture (anion, cation and nucleotide protocols, one "
                "measurement each); reference = the wild-type 0.2 h-1 control column "
                "of the record's own series. The publisher supplement is behind a "
                "Cloudflare challenge, so the data comes from the paper's own "
                "reference 21, the Keio project web site"
            ),
            page="Science 316:593; project web site v1.0.0, sheet 'Metabolite'",
        ),
    },
    # The CRISPRi metabolome. L4 is the MG1655 locus universe (the records' own
    # assembly pin), and the reference is the measured profile of the 15 empty-sgRNA
    # control strains on the per-batch-median scale, so it is not centered on 0.
    "metabolome_rapp2026": {
        "root": "data/torchcell/metabolome_rapp2026",
        # One record per extract (#1178): 3,026 Table S3 samples - argR's 2 (no
        # assigned target) = 3,024, i.e. 1,497 strains x 2 plates + the 15 control
        # wells x 2. phnE's b4104 is kept since #753 on a locus_tag_synonym mapping.
        "expected_count": 3024,
        "reference_centered": False,
        "provenance": Provenance(
            source_uri=("torchcell-raw/rappMetabolomeColiCRISPRi2026/data/si5.xlsx"),
            citation_key="rappMetabolomeColiCRISPRi2026",
            sha256=("fdc5ac2c759ad82d5cfb5ee1bb3c59fea427a88279e1178ad8e894e072498b84"),
            method=(
                "FI-MS fold changes of 1,321 annotated iML1515 m/z features relative "
                "to the per-batch median, one record per extract (two independent "
                "plates per strain, the 30 control extracts included, replicate_id the "
                "Table S3 Sample ID); reference = the mean over the 30 empty-sgRNA "
                "control extracts. Strains are stored under the iML1515 b-number Table "
                "S3 releases"
            ),
            page="Cell Syst 2026 Table S4 (mmc5.xlsx, sheet Table_S4)",
        ),
    },
    # The same CRISPRi library's targeted LC-MS/MS screen, a SECOND PLATFORM: its
    # measurement_type keeps its values from being compared with the FI-MS ones, and the
    # reference is 1.0, the library median the released fold change divides by.
    "targeted_metabolome_rapp2026": {
        "root": "data/torchcell/targeted_metabolome_rapp2026",
        # One record per measured extract (#1178): the DataFile run code names the
        # Table S3 sample, so 411 tokens give 482 records (71 strains measured from
        # both plates), the 4 control wells' 5 included.
        "expected_count": 482,
        "reference_centered": False,
        "provenance": Provenance(
            source_uri="torchcell-raw/rappMetabolomeColiCRISPRi2026/data/si7.xlsx",
            citation_key="rappMetabolomeColiCRISPRi2026",
            sha256=("c4957a1d7966e47bf2f1ab5863aa06e87a8620199db1c2f86075a51e868162de"),
            method=(
                "targeted LC-MS/MS EIC peak-height fold change against the library "
                "median, one injection per strain-metabolite pair and no released "
                "uncertainty, one record per measured extract; reference = 1.0, that "
                "median on the released scale. "
                "MEASURED distinct from the stored FI-MS fold changes (Pearson r "
                "0.6722, median absolute log2 difference 1.1649), so this is a second "
                "platform rather than a copy"
            ),
            page="Cell Syst 2026 Table S6 (mmc7.xlsx, sheet Table_S6)",
        ),
    },
    # The same screen's ABSOLUTE intensities, a different scale from the stored fold
    # change; the reference is the per-batch median intensity that fold change is a
    # ratio to, back-solved as Mean_Int / Mean_FC.
    "metabolite_intensity_rapp2026": {
        "root": "data/torchcell/metabolite_intensity_rapp2026",
        # One record per plate (#1178): 411 Table S5 tokens x R1_Int / R2_Int = 822,
        # the 4 control wells' 8 included.
        "expected_count": 822,
        "reference_centered": False,
        "provenance": Provenance(
            source_uri="torchcell-raw/rappMetabolomeColiCRISPRi2026/data/si6.xlsx",
            citation_key="rappMetabolomeColiCRISPRi2026",
            sha256=("f3a03ddce7b413f5d10ed1ebe8ba4f20c0d32904acd29a1e08edd007893ad62c"),
            method=(
                "absolute FI-MS intensity of each accumulating annotated m/z feature, "
                "one record per plate (R1_Int, R2_Int verbatim); reference = the "
                "per-batch median intensity, MEASURED constant across the strains of a "
                "batch"
            ),
            page="Cell Syst 2026 Table S5 (mmc6.xlsx, sheet TableS5)",
        ),
    },
    # Kochanowski 2017 Table EV6, wild-type BW25113 only: 23 records that differ in
    # environment alone, so L1 keys on (strain, environment); the reference is the first
    # M9 glucose experiment's own levels, not centered on 0.
    "metabolite_kochanowski2017": {
        "root": "data/torchcell/metabolite_kochanowski2017",
        # One record per condition column of sheet 'EV table 6 - 1': 23.
        "expected_count": 23,
        "reference_centered": False,
        "environment_keyed": True,
        "provenance": Provenance(
            source_uri="torchcell-raw/kochanowskiFewRegulatoryMetabolites2017/si/si7.xlsx",
            citation_key="kochanowskiFewRegulatoryMetabolites2017",
            sha256=("b1332411641b7b24cd3531b7d620f3bb99ee0cd513f0fae2f56a4924b3c65149"),
            method=(
                "LC-MS/MS absolute intracellular concentration in mM, one record per "
                "condition holding the 35 absolutely quantified metabolites (795 "
                "values; the 10 the sheet withholds are typed gaps); reference = the "
                "first M9 glucose experiment"
            ),
            page="Mol Syst Biol 13:903 Table EV6 (sheet 'EV table 6 - 1')",
        ),
    },
    # Kochanowski 2017 Table EV6, wild-type BW25113 only: 23 records that differ in
    # environment alone, so L1 keys on (strain, environment); the reference is the first
    # M9 glucose experiment's own levels, not centered on 0.
    "metabolite_relative_kochanowski2017": {
        "root": "data/torchcell/metabolite_relative_kochanowski2017",
        # One record per condition column of sheet 'EV table 6 - 2': 23.
        "expected_count": 23,
        "reference_centered": False,
        "environment_keyed": True,
        "provenance": Provenance(
            source_uri="torchcell-raw/kochanowskiFewRegulatoryMetabolites2017/si/si7.xlsx",
            citation_key="kochanowskiFewRegulatoryMetabolites2017",
            sha256=("b1332411641b7b24cd3531b7d620f3bb99ee0cd513f0fae2f56a4924b3c65149"),
            method=(
                "LC-MS/MS intracellular level relative to M9 glucose, one record per "
                "condition holding the 12 metabolites released only on the relative "
                "scale (274 values; the 2 the sheet withholds are typed gaps); "
                "reference = the first M9 glucose experiment"
            ),
            page="Mol Syst Biol 13:903 Table EV6 (sheet 'EV table 6 - 2')",
        ),
    },
    # Wild-type chemostat amino acids: one record per culture of sheet 1d, no gene
    # perturbation, and a CEN.PK113-7D reference. The gate is the loader module's
    # ``verify_build``; neither the Ohya nor an assembly gene-containment L4 has a
    # perturbed gene to check.
    "amino_acid_yu2021": {
        "root": "data/torchcell/amino_acid_yu2021",
        "expected_count": 27,
        "reference_centered": False,
        "environment_keyed": True,
        "verify_build_module": "torchcell.datasets.scerevisiae.yu2021",
        "provenance": Provenance(
            source_uri=(
                "https://cdn.elifesciences.org/articles/65722/elife-65722-supp1-v2.xlsx"
            ),
            citation_key="yuQuantifyingAbsoluteGene2021",
            sha256="353b11a6b8d75df9ab59a541e45788006e5a75263f8335f7096e9b1db53c0413",
            method=(
                "aTRAQ LC-MS intracellular amino acids (umol/gDW); one record per "
                "CEN.PK113-7D chemostat culture, an NA cell an absent key, vs the mean "
                "of the three carbon-limited NH4 0.1 /h cultures"
            ),
            page="eLife 10:e65722; Supplementary File 1d",
        ),
    },
    "metabolome_boer2010": {
        "root": "data/torchcell/metabolome_boer2010",
        # One record per released Data Set 2 row: 104 experimental samples + 32 samples
        # of the phosphate-limited reference chemostats, nothing dropped or merged.
        "expected_count": 136,
        # Normalized ion counts against the mean of the two paired reference samples.
        "reference_centered": False,
        # Must equal the loader's MEASUREMENT_TYPES values: the two harvest methods are
        # two quantities and a record's reference shares its method.
        "protocol_measurement_types": frozenset(
            {
                "lcms_ms_normalized_ion_count_floor_300_vacuum_filtration",
                "lcms_ms_normalized_ion_count_floor_300_methanol_quench_pellet",
            }
        ),
        # Three strains across 25 chemostats sampled four times each: one strain is in
        # many records, told apart by the released row label (replicate_id), which
        # joins the L1 uniqueness key.
        "provenance": Provenance(
            source_uri="https://pmc-oa-opendata.s3.amazonaws.com/PMC2801714.1/E09-07-0597_Data_Set_2.txt",
            citation_key="boerGrowthlimitingIntracellularMetabolites2010",
            sha256="9104f7fa0a24d3bd34f58f542ec9151009ff3e1d1ab6e0723b0b25cbbd478e6c",
            method=(
                "LC-MS/MS normalized ion counts (floor 300) of nutrient-limited "
                "chemostats, vacuum filtration and methanol-quench pellet kept separate; "
                "one record per released sample, reference chemostat samples included, "
                "vs the mean of the two date- and method-matched reference samples"
            ),
            page="Mol Biol Cell 21:198 Supplemental Data Set 2",
        ),
    },
}


def _ohya_gene_set(data_root: str) -> set[str]:
    """The Ohya 2005 deletion genes the S288C L4 rule compares against (empty if unbuilt)."""
    ohya_abs = osp.join(data_root, OHYA_SOURCE_ROOT)
    if osp.exists(osp.join(ohya_abs, "processed", "lmdb")):
        return perturbed_gene_set(load_records(ohya_abs))
    return set()


def verify_metabolite_entry(
    name: str, data_root: str, *, ohya_genes: set[str] | None = None
) -> VerificationReport:
    """Verify ONE ``METABOLITE_DATASETS`` entry (L0-L4) by the family's shared rules.

    The generic body of :func:`run_metabolite`'s loop, so a single registered store can
    be verified the way the family run verifies it (Kochanowski 2017's ``verify_build``
    calls this for its metabolite store). An entry with ``verify_build_module`` is
    dispatched to that module by :func:`run_metabolite`, not here. ``ohya_genes`` is the
    Ohya 2005 gene set a family run reads once; a single call reads its own.
    """
    spec = METABOLITE_DATASETS[name]
    if ohya_genes is None:
        ohya_genes = _ohya_gene_set(data_root)
    abs_root = osp.join(data_root, spec["root"])
    records = load_records(abs_root)
    report = verify_metabolite_dataset(
        records,
        dataset_name=name,
        provenance=spec["provenance"],
        expected_count=spec.get("expected_count", len(records)),
        reference_centered=spec.get("reference_centered", True),
        protocol_measurement_types=spec.get("protocol_measurement_types"),
        environment_keyed=spec.get("environment_keyed", False),
        allow_duplicate_strains=spec.get("allow_duplicate_strains", False),
    )
    assembly_sets = _dataset_assembly_sets(records)
    if assembly_sets != (SGD_S288C_R64,):
        universe, _ = _dataset_gene_universe(records, data_root)
        report.add(
            _l4_assembly_gene_containment(
                universe,
                assembly_sets,
                metabolite_gene_set(records),
                min_containment=1.0,
            )
        )
    elif ohya_genes:
        report.add(
            _l4_gene_containment(
                ohya_genes, "scmd_ohya2005", metabolite_gene_set(records)
            )
        )
    return report


def run_metabolite(data_root: str) -> bool:
    """Verify metabolite datasets (L0-L4) and write reports. True if all pass.

    L4 is selected by the HOST a dataset's own records name. A yeast dataset's deleted
    genes are checked against the Ohya deletion collection, as before. An
    assembly-pinned dataset (Fuhrer 2017's Keio metabolome) is checked against its own
    strain's locus universe instead: its b-numbers and ``BW25113_`` tags are not yeast
    ORFs, so the Ohya rule would fail it by construction and would say nothing about its
    identifiers.
    """
    ohya_genes = _ohya_gene_set(data_root)

    all_passed = True
    for name, spec in METABOLITE_DATASETS.items():
        abs_root = osp.join(data_root, spec["root"])
        if spec.get("verify_build_module"):
            module = importlib.import_module(spec["verify_build_module"])
            report = module.verify_build(abs_root, data_root=data_root)
            out = _write_report(report, osp.join(abs_root, "preprocess"))
            print(report.summary())
            print(f"  -> wrote {out}\n")
            all_passed = all_passed and report.passed
            continue
        report = verify_metabolite_entry(name, data_root, ohya_genes=ohya_genes)
        out = _write_report(report, osp.join(abs_root, "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


PROTEIN_DATASETS: dict[str, dict[str, Any]] = {
    "proteome_zelezniak2018": {
        "root": "data/torchcell/proteome_zelezniak2018",
        # One record per released sample since #1174: 352 knockout + 12 WT (97
        # per-strain means before).
        "expected_count": 364,
        "provenance": Provenance(
            source_uri="https://zenodo.org/records/1320289/files/proteins_dataset.data_prep.tsv",
            citation_key="zelezniakMachineLearningPredicts2018",
            method="SWATH-MS label-free protein signal, SVA batch-corrected; one record per released sample, WT included, vs the WT summary",
            page="Zenodo 10.5281/zenodo.1320288 proteins_dataset.data_prep.tsv",
        ),
    },
    "proteome_messner2023": {
        "root": "data/torchcell/proteome_messner2023",
        # 4,699 KO strains + 388 HIS3 control cultures, one record per sample (#1178)
        "expected_count": 5087,
        "allow_duplicate_orfs": True,
        "provenance": Provenance(
            source_uri="https://data.mendeley.com/datasets/w8jtmnszd9/1",
            citation_key="messnerProteomicLandscapeGenomewide2023",
            method=(
                "microflow-SWATH-MS (DIA-NN MaxLFQ), plate-median batch-corrected, "
                "no imputation; one record per released KO and HIS3 sample "
                "(replicate_id = Filename) vs a summary over the 388 HIS3 controls; "
                "protein keys are the released UniProt accessions"
            ),
            page="Cell 186:2018; Mendeley 10.17632/w8jtmnszd9.1 yeast5k_noimpute_wide.csv",
        ),
    },
    # Natural isolates: one record per isolate (not per knocked-out ORF), a shared
    # euploid-median reference, and an L4 against the built Caudal 2024 store. The gate
    # is the loader module's ``verify_build`` (also what ``build_dataset_lmdb --verify``
    # runs), so this entry dispatches there rather than to ``verify_protein_dataset``.
    "proteome_muenzner2024": {
        "root": "data/torchcell/proteome_muenzner2024",
        # 794 isolates with a Peter genome plus the S288C-derived FY4 column (#1045);
        # the gate itself pins muenzner2024.EXPECTED_PROTEOME_RECORDS.
        "expected_count": 795,
        "natural_isolates": True,
        "provenance": Provenance(
            source_uri=(
                "https://pmc-oa-opendata.s3.amazonaws.com/PMC11153158.1/"
                "41586_2024_7442_MOESM3_ESM.xlsx"
            ),
            citation_key="muenznerNaturalProteomeDiversity2024",
            sha256="1e78de77ffeb5ffb4f64f3999765db62ec9f6b6729a71f75feb1b955f5d6e005",
            method=(
                "SWATH-MS (DIA-NN MaxLFQ, precursor batch-median corrected), "
                "non-imputed; one acquisition per natural isolate vs a per-protein "
                "median over the 518 euploid isolates of the integrated set; genotype "
                "vs S288C from Peter 2018 by the Caudal 2024 construction"
            ),
            page="Nature 630:149; Supplementary Table 3",
        ),
    },
    # #1176: the 24 h time course, one record per (isolate, replicate culture, time).
    "proteome_timecourse_muenzner2024": {
        "root": "data/torchcell/proteome_timecourse_muenzner2024",
        "expected_count": 30,
        "natural_isolates": True,
        "provenance": Provenance(
            source_uri=(
                "https://pmc-oa-opendata.s3.amazonaws.com/PMC11153158.1/"
                "41586_2024_7442_MOESM3_ESM.xlsx"
            ),
            citation_key="muenznerNaturalProteomeDiversity2024",
            sha256="1e78de77ffeb5ffb4f64f3999765db62ec9f6b6729a71f75feb1b955f5d6e005",
            method=(
                "DIA-NN 1.8 library-free gene quantities of AMC and BBV, 3 biological "
                "replicate cultures x 5 sampling times, keyed by the released gene "
                "names; reference = AMC's per-time-point replicate median"
            ),
            page="Nature 630:149; Supplementary Table 13",
        ),
    },
    # Teyssonniere 2024: 940 Peter isolates plus the release's own Reference (FY4)
    # column, in two released matrices (80% and 30% detection). The reference is that
    # one measured strain, so the gate (the loader module's ``verify_build``) holds the
    # cells without a reference key to the build ledger's count; the L4 is the isolate
    # overlap and genotype agreement with the built Caudal 2024 store.
    "proteome_teyssonniere2024": {
        "root": "data/torchcell/proteome_teyssonniere2024",
        "expected_count": 941,
        "verify_build_module": "torchcell.datasets.scerevisiae.teyssonniere2024",
        "provenance": Provenance(
            source_uri=(
                "https://zenodo.org/api/records/10567083/files/data_upload.zip/content"
            ),
            citation_key="teyssonniereSpecieswideQuantitativeTranscriptomes2024",
            sha256="a44335e5d9174a14bd67687df4f4e86c535d0eb52132b61201b539c0ab6fea38",
            method=(
                "Scanning SWATH-MS (DIA-NN 1.8 MaxLFQ, precursor batch corrected), the "
                "630-protein matrix (80% detection); one sample per strain column vs "
                "the release's own Reference (FY4) column; genotype vs S288C from "
                "Peter 2018"
            ),
            page="doi:10.1073/pnas.2319211121; Zenodo record 10567083 data_upload.zip",
        ),
    },
    # N' SWAT-GFP library: one record per released numeric GFP-intensity cell, two
    # measurement types (generic SpNOP1 promoter, native promoter after the seamless
    # swap) against one shared native profile, so the gate is the loader module's
    # ``verify_build``, which re-reads Table S4 cell by cell.
    "gfp_abundance_yofe2016": {
        "root": "data/torchcell/gfp_abundance_yofe2016",
        # 1,629 generic + 1,568 native numeric cells of 1,759 strains; 321 N/D held out
        "expected_count": 3197,
        "verify_build_module": "torchcell.datasets.scerevisiae.yofe2016",
        "provenance": Provenance(
            source_uri=(
                "https://pmc-oa-opendata.s3.amazonaws.com/PMC4869835.1/"
                "NIHMS67076-supplement-Table_S4.xlsx"
            ),
            citation_key="yofeOneLibraryMake2016",
            sha256="fb6f8ac7788ba4a73b102bcac35c3e032c644563f68a422b4a1dff5615903be4",
            method=(
                "median single-cell GFP intensity (a.u.) of N' SWAT-GFP strains under "
                "the generic SpNOP1 promoter and under native regulation; one record "
                "per released numeric cell"
            ),
            page="Nat Methods 13:371; Supplementary Table 4",
        ),
    },
    # Table S2A-R: every row, a SubcellularLocalizationPhenotype (the
    # localization readout of the same ORF-GFP images; no other family holds it).
    "localization_chong2015": {
        "root": "data/torchcell/localization_chong2015",
        "expected_count": 50983,
        "verify_build_module": "torchcell.datasets.scerevisiae.chong2015",
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/chongYeastProteomeDynamics2015/si/si3.xlsx"
            ),
            citation_key="chongYeastProteomeDynamics2015",
            sha256="14d75350f7faf913607bcb7346909a0aa0bc8aba3d5fc383ea5ac3053c30cf41",
            method=(
                "LOC-score (fraction of the strain's cells assigned to a localization "
                "class by the classifier ensemble) of every class the sheet carries, one "
                "record per ORF-GFP strain and screen (Table S2A-R); the cell count is not "
                "released; the reference is the record's own measurement"
            ),
            page="Cell 161:1413 (doi:10.1016/j.cell.2015.04.051); Table S2A-R",
        ),
    },
    # Chong 2015 (CYCLoPs, #1459): ORF-GFP strains imaged in 18 screens, one record
    # per released (strain, screen) cell. The gate is the loader module's
    # ``verify_build``, which picks the store by its root's name and re-reads the
    # pinned table; a record is one tagged protein, not a knockout proteome, so the
    # ORF gate of ``verify_protein_dataset`` does not apply.
    # Table S1A-C: every non-blank mean-intensity cell.
    "protein_abundance_chong2015": {
        "root": "data/torchcell/protein_abundance_chong2015",
        "expected_count": 70086,
        "verify_build_module": "torchcell.datasets.scerevisiae.chong2015",
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/chongYeastProteomeDynamics2015/si/si2.xls"
            ),
            citation_key="chongYeastProteomeDynamics2015",
            sha256="3547d6ccad23694772f5c0a4b4bc88b952bf8f367d818ea8bf8b200d0bcf820d",
            method=(
                "confocal imaging of the yeast ORF-GFP collection; mean GFP intensity of "
                "one strain in one screen (Table S1A), SE = Table S1B SD / sqrt(Table S1C "
                "cell count); the reference is the record's own measurement"
            ),
            page="Cell 161:1413 (doi:10.1016/j.cell.2015.04.051); Table S1A-C",
        ),
    },
    # Weill 2018 SWAT libraries: one record per tagged strain with a numeric cell in
    # Table S1's "NATIVEpr-GFP intensity" column.
    "protein_abundance_nativepr_gfp_weill2018": {
        "root": "data/torchcell/protein_abundance_nativepr_gfp_weill2018",
        "expected_count": 5300,
        "provenance": Provenance(
            source_uri=(
                "https://pmc-oa-opendata.s3.amazonaws.com/PMC6076999.1/"
                "NIHMS77880-supplement-Supplementary_table_1.xlsx"
            ),
            citation_key="weillGenomewideSWApTagYeast2018a",
            sha256="485a80ce3c7d88338ad85dc26f569229f06aae42ff0830adcac9ec33da56999d",
            method=(
                "automated microscopy, median GFP intensity over the recognized cells "
                "(at least 30) of one N-terminally tagged strain, plate "
                "autofluorescence subtracted; seamless N' GFP library under each gene's native promoter, swapped from the acceptor library; one "
                "record per numeric cell, vs the non-expressing baseline of 0"
            ),
            page='Nat Methods 15:617; Supplementary Table 1, column "NATIVEpr-GFP intensity"',
        ),
    },
    # Weill 2018 SWAT libraries: one record per tagged strain with a numeric cell in
    # Table S1's "NOP1pr-GFP Intensity" column.
    "protein_abundance_nop1pr_gfp_weill2018": {
        "root": "data/torchcell/protein_abundance_nop1pr_gfp_weill2018",
        "expected_count": 5455,
        "provenance": Provenance(
            source_uri=(
                "https://pmc-oa-opendata.s3.amazonaws.com/PMC6076999.1/"
                "NIHMS77880-supplement-Supplementary_table_1.xlsx"
            ),
            citation_key="weillGenomewideSWApTagYeast2018a",
            sha256="485a80ce3c7d88338ad85dc26f569229f06aae42ff0830adcac9ec33da56999d",
            method=(
                "automated microscopy, median GFP intensity over the recognized cells "
                "(at least 30) of one N-terminally tagged strain, plate "
                "autofluorescence subtracted; N' SWAT acceptor library (NOP1pr-GFP and its MTS/SP variants), in BY4741; one "
                "record per numeric cell, vs the non-expressing baseline of 0"
            ),
            page='Nat Methods 15:617; Supplementary Table 1, column "NOP1pr-GFP Intensity"',
        ),
    },
    # Weill 2018 SWAT libraries: one record per tagged strain with a numeric cell in
    # Table S1's "Tef2pr-mCherry intensity" column.
    "protein_abundance_tef2pr_mcherry_weill2018": {
        "root": "data/torchcell/protein_abundance_tef2pr_mcherry_weill2018",
        "expected_count": 5171,
        "provenance": Provenance(
            source_uri=(
                "https://pmc-oa-opendata.s3.amazonaws.com/PMC6076999.1/"
                "NIHMS77880-supplement-Supplementary_table_1.xlsx"
            ),
            citation_key="weillGenomewideSWApTagYeast2018a",
            sha256="485a80ce3c7d88338ad85dc26f569229f06aae42ff0830adcac9ec33da56999d",
            method=(
                "automated microscopy, median mCherry intensity over the recognized cells "
                "(at least 30) of one N-terminally tagged strain, plate "
                "autofluorescence subtracted; TEF2pr-mCherry library swapped from the acceptor library; one "
                "record per numeric cell, vs the non-expressing baseline of 0"
            ),
            page='Nat Methods 15:617; Supplementary Table 1, column "Tef2pr-mCherry intensity"',
        ),
    },
    # Tkach 2012, the GFP collection under MMS and hydroxyurea: one record per released
    # Table S1 number. The strains carry a GFP fusion, not a deletion, so the gate is
    # the loader module's ``verify_build`` (family gate, every number against the
    # pinned bytes, S288C containment as a finding) and not the deletion-overlap L4.
    "protein_abundance_tkach2012": {
        "root": "data/torchcell/protein_abundance_tkach2012",
        # 4,067 Control + 4,067 MMS + 4,069 HU medians; 241 NA cells give no record.
        "expected_count": 12203,
        "verify_build_module": "torchcell.datasets.scerevisiae.tkach2012",
        "provenance": Provenance(
            source_uri=(
                "https://pmc-oa-opendata.s3.amazonaws.com/PMC3434236.1/"
                "NIHMS390373-supplement-5.xls"
            ),
            citation_key="tkachDissectingDNADamage2012",
            sha256="d2c8e1d54c1758846c7ed864d992f405840ad5f793c06fa879e32ca609d1203a",
            method=(
                "median total cellular GFP fluorescence of each GFP-collection strain "
                "(confocal imaging, three images of one well) in medium alone, 0.03% "
                "MMS or 0.2 M hydroxyurea for 2 h; one record per released median, "
                "each its own reference"
            ),
            page="Nat Cell Biol 14:966; Supplementary Table S1",
        ),
    },
    # Table S4: every non-blank log2 ratio, treated or rpd3 over untreated.
    "protein_fold_change_chong2015": {
        "root": "data/torchcell/protein_fold_change_chong2015",
        "expected_count": 56061,
        "verify_build_module": "torchcell.datasets.scerevisiae.chong2015",
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/chongYeastProteomeDynamics2015/si/si4.xls"
            ),
            citation_key="chongYeastProteomeDynamics2015",
            sha256="cfd3e107c8ec986ce5efe126ab3b48893708910a6090f1345c90974b785debc4",
            method=(
                "log2 ratio of mean GFP intensity of one ORF-GFP strain in one treated or "
                "rpd3 screen over the untreated wild type (Table S4); the reference is the "
                "untreated medium at log2 ratio 0"
            ),
            page="Cell 161:1413 (doi:10.1016/j.cell.2015.04.051); Table S4",
        ),
    },
    # The same table's log2 ratios of drug over control, stored as released (270 of
    # them are not log2 of the printed medians). A ``ProteinFoldChangeExperiment``
    # store: its family gate is ``verify_protein_fold_change_dataset``, reached through
    # the same ``verify_build``.
    "protein_fold_change_tkach2012": {
        "root": "data/torchcell/protein_fold_change_tkach2012",
        # 4,062 MMS + 4,063 HU ratios; 171 NA cells give no record.
        "expected_count": 8125,
        "verify_build_module": "torchcell.datasets.scerevisiae.tkach2012",
        "provenance": Provenance(
            source_uri=(
                "https://pmc-oa-opendata.s3.amazonaws.com/PMC3434236.1/"
                "NIHMS390373-supplement-5.xls"
            ),
            citation_key="tkachDissectingDNADamage2012",
            sha256="d2c8e1d54c1758846c7ed864d992f405840ad5f793c06fa879e32ca609d1203a",
            method=(
                "log2 ratio of median total cellular GFP fluorescence, 0.03% MMS or "
                "0.2 M hydroxyurea over medium alone, as printed in Table S1; one "
                "record per released ratio vs the neutral log2 ratio 0 in the control "
                "incubation"
            ),
            page="Nat Cell Biol 14:966; Supplementary Table S1",
        ),
    },
    # Table S1D: every non-blank molecules-per-cell cell.
    "protein_molecules_chong2015": {
        "root": "data/torchcell/protein_molecules_chong2015",
        "expected_count": 52608,
        "verify_build_module": "torchcell.datasets.scerevisiae.chong2015",
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/chongYeastProteomeDynamics2015/si/si2.xls"
            ),
            citation_key="chongYeastProteomeDynamics2015",
            sha256="3547d6ccad23694772f5c0a4b4bc88b952bf8f367d818ea8bf8b200d0bcf820d",
            method=(
                "estimated molecules per cell of one ORF-GFP strain in one screen (Table "
                "S1D, a linear model of GFP intensity) over the Table S1C cell count; no "
                "dispersion is released; the reference is the record's own measurement"
            ),
            page="Cell 161:1413 (doi:10.1016/j.cell.2015.04.051); Table S1D",
        ),
    },
    # Pulse-SILAC turnover of wild-type BY4742: one record holding every Table S1 row,
    # which is its own reference. ``verify_protein_dataset`` reads protein abundance and
    # cannot see a rate, so the gate is the loader module's ``verify_build``.
    "protein_turnover_christiano2014": {
        "root": "data/torchcell/protein_turnover_christiano2014",
        "expected_count": 1,
        "verify_build_module": "torchcell.datasets.scerevisiae.christiano2014",
        "provenance": Provenance(
            source_uri=(
                "https://ars.els-cdn.com/content/image/"
                "1-s2.0-S2211124714009346-mmc2.xlsx"
            ),
            citation_key="christianoGlobalProteomeTurnover2014",
            sha256="b819e33c2fc84ee5c80c0207925e572131aac009ce13e408e45732162e546252",
            method=(
                "pulse SILAC (heavy-lysine chase), dilution-corrected first-order "
                "degradation rate per minute; one wild-type BY4742 record holding all "
                "3,772 Table S1 rows (55 right-censored half-lives at >= 100 h)"
            ),
            page="Cell Rep 9:1959; Table S1 (mmc2.xlsx)",
        ),
    },
    "protein_turnover_lahtvee2017": {
        "root": "data/torchcell/protein_turnover_lahtvee2017",
        "expected_count": 1,
        "verify_build_module": "torchcell.datasets.scerevisiae.lahtvee2017",
        "provenance": Provenance(
            source_uri=(
                "https://ars.els-cdn.com/content/image/"
                "1-s2.0-S2405471217300881-mmc5.xlsx"
            ),
            citation_key="lahtveeAbsoluteQuantificationProtein2017",
            sha256="8d65a92ebd4ffb167a2dbc275cdc0c3f289e678a8980a5b902602dec7fd1d361",
            method=(
                "heavy lysine replaces unlabelled lysine at steady state in the lys1 "
                "deletion strain; fitted degradation rate per protein with the "
                "released 2.5% and 97.5% bounds; one record over all proteins"
            ),
            page="Cell Syst 4:495; Table S5",
        ),
    },
    # Martin-Perez 2017: wild-type DBY10144 only, one record per released sample column
    # (a replicate culture, or a culture at one time point), keyed by the released
    # ``Protein IDs`` cells. The gate is the loader module's ``verify_build``, which
    # re-reads the pinned workbooks and holds every stored cell against them.
    "protein_turnover_martinperez2017": {
        "root": "data/torchcell/protein_turnover_martinperez2017",
        "expected_count": 24,
        "verify_build_module": "torchcell.datasets.scerevisiae.martinperez2017",
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/"
                "martin-perezDeterminantsRegulationProtein2017/data/mmc2.xlsx"
            ),
            citation_key="martin-perezDeterminantsRegulationProtein2017",
            sha256="6d16362656767878b445c1e05b998069ea329ed51f317bcdc1248c9897055f47",
            method=(
                "pulsed SILAC (heavy lysine), MaxQuant; one record per released "
                "half-life column, rate = ln 2 / half-life, vs Data S1A's released "
                "mean half-life"
            ),
            page="Cell Syst 5:283; Data S1A, S2, S4, S5, S6",
        ),
    },
    "proteome_detection30_teyssonniere2024": {
        "root": "data/torchcell/proteome_detection30_teyssonniere2024",
        "expected_count": 941,
        "verify_build_module": "torchcell.datasets.scerevisiae.teyssonniere2024",
        "provenance": Provenance(
            source_uri=(
                "https://zenodo.org/api/records/10567083/files/data_upload.zip/content"
            ),
            citation_key="teyssonniereSpecieswideQuantitativeTranscriptomes2024",
            sha256="a44335e5d9174a14bd67687df4f4e86c535d0eb52132b61201b539c0ab6fea38",
            method=(
                "Scanning SWATH-MS (DIA-NN 1.8 MaxLFQ, precursor batch corrected), the "
                "887-protein matrix (30% detection); one sample per strain column vs "
                "the release's own Reference (FY4) column; genotype vs S288C from "
                "Peter 2018"
            ),
            page="doi:10.1073/pnas.2319211121; Zenodo record 10567083 data_upload.zip",
        ),
    },
    # Lahtvee 2017: the unperturbed CEN.PK113-7D in ten chemostat conditions (Table S3)
    # and one turnover record of its lys1 deletion (Table S5). Both gates are the loader
    # module's ``verify_build``, which re-reads the pinned workbook in ``raw/``.
    "proteome_lahtvee2017": {
        "root": "data/torchcell/proteome_lahtvee2017",
        "expected_count": 10,
        "verify_build_module": "torchcell.datasets.scerevisiae.lahtvee2017",
        "provenance": Provenance(
            source_uri=(
                "https://ars.els-cdn.com/content/image/"
                "1-s2.0-S2405471217300881-mmc3.xlsx"
            ),
            citation_key="lahtveeAbsoluteQuantificationProtein2017",
            sha256="cc0d6c0ed6134d6687bb7c19f8c75558dca3a20854607fafc6bff75bd834cf4f",
            method=(
                "UPS2-calibrated iBAQ of a heavy lysine standard, then H/L ratios; "
                "molecules per pg dry weight; one record per chemostat condition of "
                "unperturbed CEN.PK113-7D vs the REF column"
            ),
            page="Cell Syst 4:495; Table S3",
        ),
    },
    "proteome_martinperez2017": {
        "root": "data/torchcell/proteome_martinperez2017",
        "expected_count": 22,
        "verify_build_module": "torchcell.datasets.scerevisiae.martinperez2017",
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/"
                "martin-perezDeterminantsRegulationProtein2017/data/mmc3.xlsx"
            ),
            citation_key="martin-perezDeterminantsRegulationProtein2017",
            sha256="70a9cd3d62cd9869762511c1beca4dc333537225b4d2c0c99dd9a9e1ac8560e4",
            method=(
                "MaxQuant relative intensity (ppm); one record per single-point "
                "culture, vs Data S2's released mean over the two Op cultures"
            ),
            page="Cell Syst 5:283; Data S2, S4, S5, S6",
        ),
    },
    # A wild-type drug screen: one record per drug-treated run and per DMSO run (one
    # well each, #1178) against the mean of the DMSO runs, no gene perturbation at all. The gate is the loader module's
    # ``verify_build`` (it re-reads the deposited report), named by
    # ``verify_build_module`` so this entry dispatches there.
    "proteome_messner2021": {
        "root": "data/torchcell/proteome_messner2021",
        "expected_count": 94,
        "verify_build_module": "torchcell.datasets.scerevisiae.messner2021",
        "provenance": Provenance(
            source_uri=(
                "https://ftp.pride.ebi.ac.uk/pride/data/archive/2021/03/PXD023613/"
                "20200914_sswath_yeast_drugscreen.tsv"
            ),
            citation_key="messnerUltrafastProteomicsScanning2021",
            sha256="0416225401808bfb17ede25471f047cd6fb17897fd8d5e29cefc8d19a00afdfe",
            method=(
                "Scanning SWATH (DIA-NN 1.7.12 Genes.MaxLFQ.Unique), the paper's three "
                "rules (proteotypic at 1% protein q, detected in > 50% of runs, runs "
                "within 80% of the maximum identifications); one acquisition per drug "
                "run and per DMSO run vs the mean of 24 DMSO runs; UniProt->ORF via "
                "SGD GFF"
            ),
            page="Nat Biotechnol 2021; PRIDE PXD023613 DIA-NN report",
        ),
    },
    # Segregant proteomes: one record per F6 segregant run, a haplotype-mosaic genotype
    # (no knocked-out ORF) and the RM11 parental mean as the reference. The gate is the
    # loader module's ``verify_build``, which re-reads the released matrix, run table and
    # genotype matrix from the store's own ``raw/``.
    "proteome_segregant_jakobson2025": {
        "root": "data/torchcell/proteome_segregant_jakobson2025",
        # 1,269 released runs: 887 stored; 117 QC pools, 50 blanks, 77 parental and 132
        # wild-isolate runs, 3 segregants without a genotype call and 3 without a
        # quantity are held out and ledgered.
        "expected_count": 887,
        "verify_build_module": "torchcell.datasets.scerevisiae.jakobson2025",
        "provenance": Provenance(
            source_uri="https://zenodo.org/records/14933903",
            citation_key="jakobsonGenometoproteomeMapReveals2025",
            sha256="8ea16067c79329a8d178cc06ca382445548b9af3b78f2bf4b55decddbe46c1b2",
            method=(
                "scanning SWATH, DIA-NN 1.8 protein-group quantities "
                "(report.pg_matrix.tsv); one record per F6 haploid segregant run of the "
                "RM11 x YJM975 cross whose phasedGenotype.mat row carries a call, the "
                "mosaic run-length encoded from that row; reference = mean of the RM11 "
                "parental runs; protein keys are the released protein-group ids"
            ),
            page="Science 2025; PRIDE PXD062635 report.pg_matrix.tsv; Zenodo 14933903",
        ),
    },
    "proteome_timecourse_martinperez2017": {
        "root": "data/torchcell/proteome_timecourse_martinperez2017",
        "expected_count": 12,
        "verify_build_module": "torchcell.datasets.scerevisiae.martinperez2017",
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/"
                "martin-perezDeterminantsRegulationProtein2017/data/mmc2.xlsx"
            ),
            citation_key="martin-perezDeterminantsRegulationProtein2017",
            sha256="6d16362656767878b445c1e05b998069ea329ed51f317bcdc1248c9897055f47",
            method=(
                "MaxQuant proteomic-ruler copies per cell; one record per replicate "
                "culture and time point, vs Data S1B's released overall mean"
            ),
            page="Cell Syst 5:283; Data S1B",
        ),
    },
    "proteome_xia2022": {
        "root": "data/torchcell/proteome_xia2022",
        # One record per released sample column: 9 chemostat growth rates x 3
        # biological replicates, wild type, no gene perturbation.
        "expected_count": 27,
        "provenance": Provenance(
            source_uri="si/si4.xlsx",
            citation_key="xiaProteomeAllocationsChange2022",
            sha256="4e6e2eb748f1274894abaf7894855c93151685bf9c3d50b79f0f1d97e898e1d3",
            method=(
                "SILAC spike-in with iBAQ against UPS2, molecules per cell; one record "
                "per released sample of CEN.PK113-7D in glucose-limited chemostats vs "
                "the mean of its growth rate's samples; protein keys are the released "
                "Majority protein IDs"
            ),
            page="Nat Commun 13:2819; Supplementary Data 1",
        ),
    },
    # Wild-type chemostat proteomes: one record per culture, no gene perturbation, 14
    # environments. The gate is the loader module's ``verify_build`` (it re-reads the
    # pinned workbook), so the Ohya deletion-set L4 does not apply.
    "proteome_yu2021": {
        "root": "data/torchcell/proteome_yu2021",
        "expected_count": 42,
        "verify_build_module": "torchcell.datasets.scerevisiae.yu2021",
        "provenance": Provenance(
            source_uri=(
                "https://cdn.elifesciences.org/articles/65722/elife-65722-supp1-v2.xlsx"
            ),
            citation_key="yuQuantifyingAbsoluteGene2021",
            sha256="353b11a6b8d75df9ab59a541e45788006e5a75263f8335f7096e9b1db53c0413",
            method=(
                "TMT-labeled MS scaled to absolute fmol/mgDW (iBAQ, UPS2-anchored); one "
                "record per CEN.PK113-7D chemostat culture, keyed by the released "
                "UniProt accessions, vs the mean of the three carbon-limited NH4 "
                "0.1 /h cultures"
            ),
            page="eLife 10:e65722; Supplementary File 1b",
        ),
    },
}


def run_protein(data_root: str) -> bool:
    """Verify protein-abundance datasets (L0-L4) and write reports. True if all pass."""
    ohya_abs = osp.join(data_root, OHYA_SOURCE_ROOT)
    ohya_genes: set[str] = set()
    if osp.exists(osp.join(ohya_abs, "processed", "lmdb")):
        ohya_genes = perturbed_gene_set(load_records(ohya_abs))

    all_passed = True
    for name, spec in PROTEIN_DATASETS.items():
        abs_root = osp.join(data_root, spec["root"])
        if spec.get("natural_isolates"):
            from torchcell.datasets.scerevisiae.muenzner2024 import verify_build

            report = verify_build(abs_root, data_root=data_root)
            out = _write_report(report, osp.join(abs_root, "preprocess"))
            print(report.summary())
            print(f"  -> wrote {out}\n")
            all_passed = all_passed and report.passed
            continue
        if spec.get("verify_build_module"):
            module = importlib.import_module(spec["verify_build_module"])
            report = module.verify_build(abs_root, data_root=data_root)
            out = _write_report(report, osp.join(abs_root, "preprocess"))
            print(report.summary())
            print(f"  -> wrote {out}\n")
            all_passed = all_passed and report.passed
            continue
        records = load_records(abs_root)
        report = verify_protein_dataset(
            records,
            dataset_name=name,
            provenance=spec["provenance"],
            expected_count=spec.get("expected_count", len(records)),
            allow_duplicate_orfs=spec.get("allow_duplicate_orfs", False),
        )
        if ohya_genes:
            report.add(
                _l4_gene_containment(
                    ohya_genes, "scmd_ohya2005", protein_gene_set(records)
                )
            )
        out = _write_report(report, osp.join(abs_root, "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# RNA-seq pan-transcriptome datasets (WS10)
# --------------------------------------------------------------------------- #
RNASEQ_DATASETS: dict[str, dict[str, Any]] = {
    "caudal_pantranscriptome2024": {
        "root": "data/torchcell/caudal_pantranscriptome2024",
        # one record per culture (#1178): 943 Datafile 1 isolates + 28 Datafile 2
        # replicate cultures of 26 of them, told apart by replicate_id
        "expected_count": 971,
        # every record is one culture of a Peter 2018 isolate
        # (torchcell.sequence.natural_isolate)
        "natural_isolates": True,
        "provenance": Provenance(
            source_uri="http://1002genomes.u-strasbg.fr/files/",
            citation_key="caudalPantranscriptomeRevealsLarge2024",
            method=(
                "Caudal 2024 pan-transcriptome (final_data_annotated_merged); per-isolate "
                "absolute TPM + raw counts, genotype vs S288C from Peter 2018 genomes"
            ),
            page="Nat. Genet. 56:1278; final_data_annotated_merged_04052022.tab",
        ),
    },
    "nadal_ribelles_perturbseq2025": {
        "root": "data/torchcell/nadal_ribelles_perturbseq2025",
        "expected_count": 6188,
        "provenance": Provenance(
            source_uri="https://doi.org/10.5281/zenodo.14062629",
            citation_key="nadal-ribellesSinglecellResolvedGenotypephenotype2025",
            sha256=("c210fe541b0b91bc6eead28aa2265065afceec763ade1abd682c58896299a240"),
            method=(
                "Nadal-Ribelles 2025 genome-scale single-cell Perturb-seq collapsed to "
                "pseudobulk: per (deletion genotype, condition) log2 fold-change vs "
                "same-condition WT (scanpy logfoldchanges; Wilcoxon DE) + per-genotype "
                "dispersion (sd_lvscore_scaledFU2) + n_cells (cell_number); FC_genotype.Rdata "
                "+ ptb_summary.Rdata read with the pure-Python rdata reader"
            ),
            page="Nat. Commun. 16 (2025), doi:10.1038/s41467-025-57600-4; FC_genotype.Rdata",
        ),
    },
    # Dong 2021: the four MAGIC SAM-biosensor strains (WT, R1, R2, R3), three biological
    # replicates each. One record per sequenced LIBRARY, so L1 is `replicate_groups`
    # (the three WT libraries carry no perturbation, hence no strain id to key on), and
    # every record names its library by the release's own column label (WT-1 ... R3-3).
    # Released: 12 library columns x 7,127 gene rows; stored: 12 records, no drop.
    "rnaseq_dong2021": {
        "root": "data/torchcell/rnaseq_dong2021",
        "expected_count": 12,
        "replicate_aware": True,
        "replicate_id_per_library": True,
        "provenance": Provenance(
            source_uri="https://doi.org/10.1016/j.ymben.2021.03.005",
            citation_key="dongIdentificationNovelMetabolic2021",
            sha256="ab1566b84cfde8ed23d640a66d372ea38bf6f206d9bcdf0dafb726982b69aa80",
            method=(
                "Dong 2021 Supplementary Data File 1: one record per RNA-seq library "
                "of the bAID6-SAM-VP16 biosensor strain and its three rounds of "
                "integrated MAGIC CRISPRa cassettes (SNZ3, RFC4, RPS18B); "
                "expression_count is the library's 'Read counts' column verbatim over "
                "all 7,127 released rows, expression_tpm is computed here from it and "
                "the release's own Length column, n_mapped_reads is the 'Total reads' "
                "sheet's 'Mapped reads' cell"
            ),
            page=(
                "Metab. Eng. 66:319; si/si2.xlsx sheets 'Read counts' and 'Total reads'"
            ),
        ),
    },
    # The two bacterial compendia. Both release one row per sequenced LIBRARY, so L1 is
    # `replicate_groups` (`replicate_aware`), and L4 is the pinned strain's locus-tag
    # universe. `min_containment` is 1.0 where every measured id must be a locus of the
    # pin, and PRECISE-1K's floor is the 0.99 its own loader states, since three
    # released b-numbers (b3036, b4223, b4590) are not in ASM584v2 and are kept as given.
    "rnaseq_lamoureux2023": {
        "root": "data/torchcell/rnaseq_lamoureux2023",
        # all 1,035 released samples (#1045 part 3 stores the 176 whose oxygen regime
        # the release does not state, a typed gap on Environment.aerobicity); since
        # #1057 the evolved
        # isolates, the other strains (on a background named as released, on the MG1655
        # coordinates the release aligned them to), the rpoB and crp alleles (on the
        # released-strain leaf) and the non-batch cultures (a typed gap on the rate) are
        # stored, and since #1045 part 2 the pColi and +aldA constructs (a background
        # named as released), the media no library carries (stored as released) and the
        # two-compound supplement label too.
        "expected_count": 1035,
        "replicate_aware": True,
        # #1171: each record names its library by the release's sample_id
        "replicate_id_per_library": True,
        "min_containment": 0.99,
        "provenance": Provenance(
            source_uri="https://doi.org/10.5281/zenodo.8284223",
            citation_key="lamoureuxMultiscaleExpressionRegulation2023",
            sha256="7c7008f2c8bcd66aebecbdb97b8c1a0314637e3873ec09e12c26d0ccaaa35172",
            method=(
                "PRECISE-1K: one record per biological-replicate RNA-seq library of "
                "E. coli K-12 MG1655 (wild type or whole-gene deletions), "
                "log_tpm_qc.csv back-transformed to TPM as 2**x - 1 (the pseudocount "
                "back-solved from the release) with featureCounts counts.csv beside it"
            ),
            page=(
                "Nucleic Acids Res. 51:10184; Zenodo SBRG/precise1k-v1.0.zip, "
                "data/precise1k/{log_tpm_qc,counts,metadata_qc}.csv"
            ),
        ),
    },
    "rnaseq_public_k12_lamoureux2023": {
        "root": "data/torchcell/rnaseq_public_k12_lamoureux2023",
        # all 1,675 curated public samples (#1045 part 3 stores the 317 oxygen cells:
        # 250 blank as a typed gap, 15 aerobic-anaerobic transition as the transition
        # regime, 52 a dissolved-oxygen setpoint as a PhysicalFactor.dissolved_oxygen
        # edit); since #1057 the other K-12 substrains, the evolved isolates and the
        # undefined background labels are stored on a background named as released
        # (MG1655 coordinates), the substitutions and the unresolved deletions on the
        # released-strain leaf, and a non-batch culture with a typed gap on the rate;
        # since #1045 part 2 the plasmid, phage and prose-allele samples (a background
        # named as released), the media no library carries and a blank temperature too.
        "expected_count": 1675,
        "replicate_aware": True,
        # #1171: each record names its library by the release's sample_id
        "replicate_id_per_library": True,
        "min_containment": 0.99,
        "provenance": Provenance(
            source_uri="https://doi.org/10.5281/zenodo.8284223",
            citation_key="lamoureuxMultiscaleExpressionRegulation2023",
            sha256="7c7008f2c8bcd66aebecbdb97b8c1a0314637e3873ec09e12c26d0ccaaa35172",
            method=(
                "Public K-12: one record per reprocessed public RNA-seq library of "
                "E. coli K-12 MG1655 (wild type or whole-gene deletions), keyed by its "
                "SRA experiment accession; expression_count read from "
                "k12_modulome/counts.csv and expression_tpm computed here from it and "
                "the release's own gene spans, because the Public K-12 log2[TPM] matrix "
                "the paper's Data Availability names is not in the release"
            ),
            page=(
                "Nucleic Acids Res. 51:10184; Zenodo SBRG/precise1k-v1.0.zip, "
                "data/k12_modulome/{counts,metadata_qc,multiqc_stats} + "
                "data/annotation/gene_info.csv"
            ),
        ),
    },
    "bulk_dilution_rnaseq_su2023": {
        "root": "data/torchcell/bulk_dilution_rnaseq_su2023",
        # the 59 `bulk` libraries, all of AAS spheroplast RNA
        "expected_count": 59,
        "replicate_aware": True,
        "replicate_id_per_library": True,
        "provenance": Provenance(
            source_uri=(
                "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE201nnn/GSE201387/suppl/"
                "GSE201387_yeast.tpm.tsv.gz"
            ),
            citation_key="suTranscriptomicChangesSingle2023",
            sha256="0cb80a29dadfee378b59b0470fdc19d1f5ef0141506ee8fa42ef111546060cab",
            method=(
                "Su 2023 bulk dilution libraries, made with the single-cell protocol "
                "from diluted bulk RNA of AAS spheroplasts: one "
                "RNASeqExpressionExperiment per released bulk library, its RSEM TPM "
                "column and HTSeq read counts over the same 6,512 features; the "
                "reference is the mean TPM over the 59 bulk libraries"
            ),
            page="BMC Genomics 24:88; GEO GSE201387",
        ),
    },
    # Issue #854: the count-less transcriptome. One record per released sample column,
    # each one biological replicate (13 pairs share a genotype and an environment, #1178);
    # every released row is a key (#1069), so L4 containment is a reported finding.
    "mrna_fraction_balakrishnan2022": {
        "root": "data/torchcell/mrna_fraction_balakrishnan2022",
        # 29 released columns - 1 duplicate 'a4_1' column.
        "expected_count": 28,
        "replicate_aware": True,
        "min_containment": 1.0,
        "provenance": Provenance(
            source_uri=(
                "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE205nnn/GSE205717/suppl/"
                "GSE205717_Processed_data_Table_S3.xlsx"
            ),
            citation_key="balakrishnanPrinciplesGeneRegulation2022",
            sha256="9d7df03bbbcdf1f92e93027014e746da5bcf42bf4d6b4be9061dd1803f71cc20",
            method=(
                "Table S3 sheet '2 - RNAseq-ss (fractions)': one "
                "MrnaNumberFractionExperiment per released sample column (one "
                "biological replicate) of NCM3722 or an NCM3722 derivative, the "
                "column's mRNA number fractions verbatim over all 4,342 released rows; "
                "the reference is the medium's wild-type replicate pair mean"
            ),
            page="Science 378:eabk2066; GEO GSE205717 Table S3",
        ),
    },
    "putida_precise321_lim2022": {
        "root": "data/torchcell/putida_precise321_lim2022",
        # All 321 compendium samples: #1045 part 2 stored the 11 samples whose
        # deletion symbols the annotation does not resolve and the 2 ALE:IL_PP5350
        # samples (193), and part 3 the 128 engineered, evolved, UWC1 and
        # plasmid-bearing samples, each on a background named as released.
        "expected_count": 321,
        "replicate_aware": True,
        "min_containment": 1.0,
        "provenance": Provenance(
            source_uri="https://doi.org/10.1016/j.ymben.2022.04.004",
            citation_key="limMachinelearningPseudomonasPutida2022",
            sha256="10e81a18fdfd08b9e27581f877dd0ae2a169946508b1ed5dabbe444210420970",
            method=(
                "putidaPRECISE321: one record per compendium sample whose genotype can "
                "be written against KT2440, Supplementary Data X matrix "
                "(log2(TPM + 1)) back-transformed to TPM, counts paired from "
                "SBRG/modulome_ppu@f63a0df counts.csv by reproducing the released value"
            ),
            page="Metab. Eng. 72:297; si/si2.xlsx sheets 1-Sample_list and X",
        ),
    },
    # Weinberg 2016 (GEO GSE75897, #1519): five per-gene RPKM tables of ONE flash-frozen
    # BY4741 culture, one record per library. Every record is the unperturbed strain in
    # one environment, so there is no strain id to key on and L1 is `replicate_groups`
    # (distinct profiles, one gene set per group). The four RNA-seq tables print
    # suffixed ORFs without the hyphen (`YAL034WA`, 203 names), stored as released, so
    # L4 containment is a reported finding.
    "ribosome_footprint_weinberg2016": {
        "root": "data/torchcell/ribosome_footprint_weinberg2016",
        # the one ribosome-profiling library (5,295 genes)
        "expected_count": 1,
        "replicate_aware": True,
        "provenance": Provenance(
            source_uri=(
                "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE75nnn/GSE75897/suppl/"
                "GSE75897_RPF_RPKMs.txt.gz"
            ),
            citation_key="weinbergImprovedRibosomeFootprintMRNA2016",
            sha256="b677b54f22cb3856ea3583cf63a1acf075eda7b36bf4cec85d523eecd1a5e19f",
            method=(
                "GSE75897_RPF_RPKMs: one RibosomeFootprintExperiment for the "
                "ribosome-protected-fragment library of log-phase BY4741 in YPD, the "
                "released per-gene RPKM verbatim over all 5,295 rows, zeros included; "
                "the record is its own reference"
            ),
            page="Cell Rep. 14:1787; GEO GSE75897_RPF_RPKMs.txt.gz",
        ),
    },
    # Nagalakshmi 2008 (Science 320:1344): the log2 transcription level Table S4 prints
    # for 5,099 of its 6,604 ORFs, one record of the one BY4741 culture. The record is
    # the unperturbed strain, so there is no strain id to key on and L1 is
    # `replicate_groups`. The names are the release's own ORF names, stored as released.
    "rnaseq_log_expression_nagalakshmi2008": {
        "root": "data/torchcell/rnaseq_log_expression_nagalakshmi2008",
        # one record: every released level of the one culture
        "expected_count": 1,
        "replicate_aware": True,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/nagalakshmiTranscriptionalLandscapeYeast2008/"
                "si/si2.zip (member TableS4.xls; the Science Supporting Online "
                "Material tables, raw mirror, deposited by hand)"
            ),
            citation_key="nagalakshmiTranscriptionalLandscapeYeast2008",
            sha256="3f4fbe1db9fdf88997183a710e0d9023f47826c22dc4bb0811027ad131437260",
            method=(
                "Table S4 column Transcription_level(log2): one "
                "RNASeqLogExpressionExperiment for BY4741 in liquid YPAD at 30 C, the "
                "released log2 median poly(A) RNA-seq tag count of the last 30 bp of "
                "each ORF verbatim for the 5,099 rows that print one (1,505 rows print "
                "none); the record is its own reference"
            ),
            page=(
                "Science 320:1344 (doi:10.1126/science.1158441); Supporting Online "
                "Material, Materials and Methods; Table S4"
            ),
        ),
    },
    "rnaseq_rpkm_weinberg2016": {
        "root": "data/torchcell/rnaseq_rpkm_weinberg2016",
        # one record per mRNA enrichment: Ribo-Zero, unselected, Dynabeads, RiboMinus
        "expected_count": 4,
        "replicate_aware": True,
        "provenance": Provenance(
            source_uri=(
                "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE75nnn/GSE75897/suppl/"
                "GSE75897_RAW.tar"
            ),
            citation_key="weinbergImprovedRibosomeFootprintMRNA2016",
            sha256="3bc40f4984347468ffcbe34ba737a960bb78b4aeb4985eae53671b947bbdd756",
            method=(
                "GSE75897_RiboZero_RPKMs plus the three GSM tables of GSE75897_RAW.tar: "
                "one RNASeqRPKMExpressionExperiment per mRNA enrichment of the same "
                "BY4741 culture, the released per-gene RPKM verbatim over all 5,293 "
                "rows of each table, told apart by rna_selection; the Ribo-Zero "
                "library is the reference"
            ),
            page=(
                "Cell Rep. 14:1787; GEO GSE75897_RiboZero_RPKMs.txt.gz and "
                "GSE75897_RAW.tar"
            ),
        ),
    },
    # Su 2023 (GEO GSE201387): one record per released library of wild-type S288C, so
    # the libraries of a treatment share a genotype and an environment and L1 is the
    # replicate-group rule; each record names its library by the TPM column label.
    "scrnaseq_su2023": {
        "root": "data/torchcell/scrnaseq_su2023",
        # the 117 `single-cell` libraries: AAS 20, GS 47, isotonic 38, hypotonic 12
        "expected_count": 117,
        "replicate_aware": True,
        "replicate_id_per_library": True,
        "provenance": Provenance(
            source_uri=(
                "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE201nnn/GSE201387/suppl/"
                "GSE201387_yeast.tpm.tsv.gz"
            ),
            citation_key="suTranscriptomicChangesSingle2023",
            sha256="0cb80a29dadfee378b59b0470fdc19d1f5ef0141506ee8fa42ef111546060cab",
            method=(
                "Su 2023 full-length RNA-seq of single S288C spheroplasts: one "
                "RNASeqExpressionExperiment per released single-cell library, the "
                "library's RSEM TPM column of GSE201387_yeast.tpm.tsv.gz and its HTSeq "
                "read counts from GSE201387_RAW.tar over the same 6,512 features; the "
                "reference is the mean TPM over the 38 isotonic cells"
            ),
            page="BMC Genomics 24:88; GEO GSE201387",
        ),
    },
    "segregant_rnaseq_albert2018": {
        "root": "data/torchcell/segregant_rnaseq_albert2018",
        # one record per row of Source data 1: 1,012 haploid BY x RM segregants, each
        # with the 5,720 released transcripts and its Source data 3 haplotype mosaic
        "expected_count": 1012,
        # the genotype is a SegregantGenotype (no perturbations): L1 keys on
        # ``segregant_id`` and L0 validates by the record's own type tag
        "segregants": True,
        "provenance": Provenance(
            source_uri="https://doi.org/10.7554/eLife.35471",
            citation_key="albertGeneticsTransregulatoryVariation2018",
            # Source data 1, elife-35471-data1-v2.zip (the expression values)
            sha256="dd1848e3c885a3c76ddcbf4aa251edcb8452bce7236bbbbfc04887667539cfe1",
            method=(
                "Albert 2018 bulk RNA-seq of 1,012 haploid BY x RM segregants: per "
                "segregant, Source data 1 (SI_Data_01_expressionValues.txt, "
                "log2(TPM + 0.5)) back-transformed to TPM for the 5,720 released "
                "transcripts, no read counts released (typed gap); genotype the "
                "Source data 3 hard calls (SI_Data_03_genotypes.txt, -1 = BY, 1 = RM) "
                "at 42,052 markers run-length encoded as haplotype blocks; reference "
                "the panel mean TPM per transcript"
            ),
            page="eLife 7:e35471; Source data 1 and Source data 3",
        ),
    },
}

# S288C reference gene universe (ORF + RNA-coding systematic names) for L4 containment.
SGD_GENE_FASTAS = [
    "orf_coding_all_R64-4-1_20230830.fasta",
    "rna_coding_R64-4-1_20230830.fasta",
]
# Empirically the Caudal measured-gene union is 0.943 contained in the SGD gene set (the
# remainder are accessory/novel ORFs legitimately absent from S288C); 0.90 leaves headroom.
MIN_RNASEQ_GENE_CONTAINMENT = 0.90
#: Peter 2018: the share of sequence-variant and absence names that are current S288C
#: genes. Measured on the 2026-10-11 build: 6,142 of 6,143 (0.9998); the one that is
#: not, YFL057C, is in Peter's reference-gene tarball but not in R64-4-1.
MIN_PETER_S288C_CONTAINMENT = 0.999


def _sgd_gene_set(data_root: str) -> set[str]:
    """Build the S288C systematic-name universe from the SGD ORF + RNA FASTA headers."""
    genes: set[str] = set()
    for name in SGD_GENE_FASTAS:
        with open(resolve(SGD_S288C_R64, name, data_root=data_root)) as handle:
            for line in handle:
                if line.startswith(">"):
                    genes.add(line[1:].split()[0])
    return genes


def _genome(data_root: str) -> Any:
    """The S288C genome, for the resolver the canonical-gene-name rule needs.

    ``overwrite=False`` is mandatory: a rebuild here would race any other process holding
    the same gffutils database.
    """
    from torchcell.sequence.genome.scerevisiae import SCerevisiaeGenome

    return SCerevisiaeGenome(
        genome_root=osp.join(data_root, "data/sgd/genome"),
        go_root=osp.join(data_root, "data/go"),
        overwrite=False,
    )


# --------------------------------------------------------------------------- #
# Bacterial gene universes, and selecting a record's universe by its own reference
# --------------------------------------------------------------------------- #
#: The GenBank assembly each bacterial strain set's locus-tag universe is read from.
BACTERIAL_GENE_ASSEMBLIES: dict[str, BacterialAssembly] = {
    assembly.assembly_set: assembly
    for assembly in (
        MG1655_ASSEMBLY,
        BW25113_ASSEMBLY,
        DH10B_ASSEMBLY,
        KT2440_ASSEMBLY,
        REL606_ASSEMBLY,
        W3110_ASSEMBLY,
    )
}


def _bacterial_gene_set(assembly: BacterialAssembly, data_root: str) -> set[str]:
    """The locus-tag universe of one bacterial GenBank assembly, for L4 containment.

    The bacterial sibling of :func:`_sgd_gene_set`: the locus tag of every ``gene`` row of
    the set's ``_feature_table.txt.gz`` (protein-coding, RNA and pseudogene loci alike,
    since a pseudogene tag is a locus a record may carry), cross-checked against the
    ``_protein.faa.gz``: every protein accession must be the product of a ``CDS`` row
    whose locus tag is one of those genes. A disagreement between the two members is
    refused, never unioned. Both members are resolved (sha256-verified) from the tier.
    A RefSeq-primary assembly has neither member for its RefSeq tags and is read by
    :func:`_refseq_primary_gene_set`.
    """
    if isinstance(assembly, RefSeqPrimaryAssembly):
        return _refseq_primary_gene_set(assembly, data_root)
    table = resolve(
        assembly.assembly_set,
        f"{assembly.genbank_assembly}_feature_table.txt.gz",
        data_root=data_root,
    )
    genes: set[str] = set()
    cds_locus: dict[str, str] = {}
    with gzip.open(table, "rt") as handle:
        columns = handle.readline().removeprefix("# ").rstrip("\n").split("\t")
        feature, accession, locus_tag = (
            columns.index(name)
            for name in ("feature", "product_accession", "locus_tag")
        )
        for line in handle:
            row = line.rstrip("\n").split("\t")
            if row[feature] == "gene":
                genes.add(row[locus_tag])
            elif row[feature] == "CDS" and row[accession]:
                cds_locus[row[accession]] = row[locus_tag]
    proteins: set[str] = set()
    fasta = resolve(
        assembly.assembly_set, assembly.protein_fasta_member, data_root=data_root
    )
    with gzip.open(fasta, "rt") as handle:
        for line in handle:
            if line.startswith(">"):
                proteins.add(line[1:].split()[0])
    no_cds = sorted(proteins - set(cds_locus))
    off_gene = sorted({cds_locus[p] for p in proteins if p in cds_locus} - genes)
    if no_cds or off_gene:
        raise ValueError(
            f"{assembly.assembly_set}: {len(no_cds)} proteins have no CDS row in the "
            f"feature table {no_cds[:10]}; {len(off_gene)} CDS locus tags are no gene "
            f"row {off_gene[:10]}"
        )
    return genes


def _refseq_primary_gene_set(
    assembly: RefSeqPrimaryAssembly, data_root: str
) -> set[str]:
    """The locus-tag universe of a RefSeq-primary assembly (W3110's ``Y75_RS`` tags).

    The sibling of :func:`_bacterial_gene_set` for a set whose GenBank annotation carries
    no locus tag and which deposits no RefSeq feature table or protein FASTA: the locus
    tag of every gene and pseudogene row of the RefSeq GFF3, cross-checked against the
    RefSeq flat file's gene features. A disagreement between the two members is refused,
    never unioned. Both are resolved (sha256-verified) from the tier.
    """
    gff = resolve(assembly.assembly_set, assembly.gff_member, data_root=data_root)
    flat = resolve(
        assembly.assembly_set, assembly.annotation_member, data_root=data_root
    )
    genes = set(read_refseq_gff(gff, assembly.gff_member).old_locus_tags)
    annotation, _ = read_genbank(flat, assembly.annotation_member)
    loci = set(annotation.loci)
    if genes != loci:
        raise ValueError(
            f"{assembly.assembly_set}: {assembly.gff_member} and "
            f"{assembly.annotation_member} disagree: only in the GFF "
            f"{sorted(genes - loci)[:10]}, only in the flat file "
            f"{sorted(loci - genes)[:10]}"
        )
    return genes


def _ecoli_k12_gene_set(data_root: str, strain: EcoliK12StrainName) -> set[str]:
    """The E. coli K-12 locus-tag universe of ``strain``: MG1655 b-numbers or BW25113
    ``BW25113_`` tags (never one standing in for the other).
    """
    return _bacterial_gene_set(
        BACTERIAL_GENE_ASSEMBLIES[BACTERIAL_ASSEMBLY_SETS[strain]], data_root
    )


def _ecoli_rel606_gene_set(data_root: str) -> set[str]:
    """The E. coli B REL606 locus-tag universe (``ECB_`` tags, tRNA and rRNA included);
    a B strain, so no K-12 universe stands in for it.
    """
    return _bacterial_gene_set(REL606_ASSEMBLY, data_root)


def _pputida_gene_set(data_root: str) -> set[str]:
    """The P. putida KT2440 locus-tag universe (``PP_`` tags, RNA tags included)."""
    return _bacterial_gene_set(KT2440_ASSEMBLY, data_root)


def _reference_assembly_set(genome_reference: Mapping[str, Any]) -> str:
    """The assembly set a record's own stored ``genome_reference`` is written against.

    Every ``ReferenceGenome`` pins ``assembly_set`` (or carries a typed gap on it), so
    the set is read off the record and never inferred from the species. A gapped pin
    has no gene universe in the tier and is refused here with the gap stated, as is a
    set this module has no universe for (the CEN.PK113-7D set until its gene set is
    wired), so a record's gene universe and resolver are never borrowed from another
    host.
    """
    assembly_set = genome_reference.get("assembly_set")
    if assembly_set is None:
        gaps = [gap.get("field") for gap in genome_reference.get("provenance_gaps", [])]
        raise ValueError(
            f"genome reference {genome_reference.get('species')!r} "
            f"{genome_reference.get('strain')!r} pins no assembly set (gapped fields: "
            f"{gaps}); no gene universe can be read for it"
        )
    assembly_set = str(assembly_set)
    if assembly_set == SGD_S288C_R64:
        return assembly_set
    if assembly_set not in BACTERIAL_GENE_ASSEMBLIES:
        raise ValueError(
            f"genome reference names assembly set {assembly_set!r}; sets with a gene "
            f"universe here: {sorted([SGD_S288C_R64, *BACTERIAL_GENE_ASSEMBLIES])}"
        )
    return assembly_set


def _gene_set_for_reference(
    genome_reference: Mapping[str, Any], data_root: str
) -> set[str]:
    """The L4 gene universe of the genome a record's own reference names: the S288C
    ORF + RNA set for a yeast reference, the strain's locus-tag set for an
    assembly-pinned bacterial one. Call once per distinct reference of a dataset.
    """
    assembly_set = _reference_assembly_set(genome_reference)
    if assembly_set == SGD_S288C_R64:
        return _sgd_gene_set(data_root)
    return _bacterial_gene_set(BACTERIAL_GENE_ASSEMBLIES[assembly_set], data_root)


def _genome_for_reference(genome_reference: Mapping[str, Any], data_root: str) -> Any:
    """The genome whose ``resolve_gene_name`` the canonical-name rule applies to a record.

    S288C (:func:`_genome`) for a yeast reference; for an assembly-pinned bacterial one,
    the strain's genome from its default cache root with ``overwrite=False``
    (``bacteria_common.bacterial_genome``), so bacterial names are never resolved
    against S288C. Call once per distinct reference: construction reads the tier.
    """
    assembly_set = _reference_assembly_set(genome_reference)
    if assembly_set == SGD_S288C_R64:
        return _genome(data_root)
    # Imported here, not at the top: this module must not import loaders, and the
    # bacteria_common import runs the torchcell.datasets package (every loader).
    from torchcell.datasets.bacteria_common import (
        bacterial_genome,
        host_of_strain,
        strain_of_assembly_set,
    )

    strain = strain_of_assembly_set(assembly_set)
    return bacterial_genome(host_of_strain(strain), strain, data_root)


def _dataset_assembly_sets(records: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    """The assembly sets a dataset's own records are written against, sorted.

    One dataset may hold several: Tong 2020 pins its Keio strains to BW25113 and its
    sRNA-library strains to MG1655, so the L4 universe is the union of both. A yeast
    dataset yields the SGD release id, since that is what
    :func:`_reference_assembly_set` calls its universe.
    """
    return tuple(
        sorted(
            {
                _reference_assembly_set(record["reference"]["genome_reference"])
                for record in records
            }
        )
    )


def _gene_universe_for_assembly_sets(
    assembly_sets: tuple[str, ...], data_root: str
) -> set[str]:
    """The union of the L4 gene universes of the named assembly sets.

    Takes the sets rather than the records, so a STREAMED dataset -- whose records are
    consumed once by its verifier and cannot be walked again to collect references --
    reaches the same universe from the host its first record names.
    """
    universe: set[str] = set()
    for assembly_set in assembly_sets:
        if assembly_set == SGD_S288C_R64:
            universe |= _sgd_gene_set(data_root)
        else:
            universe |= _bacterial_gene_set(
                BACTERIAL_GENE_ASSEMBLIES[assembly_set], data_root
            )
    return universe


def _gene_universe_label(assembly_sets: tuple[str, ...]) -> str:
    """What the L4 containment row should CALL the universe it was handed.

    The row's message is a claim about which reference a measured name belongs to, so it
    has to name that reference: "are S288C reference genes" over a ``PP_`` tag is a claim
    nothing checked.
    """
    if assembly_sets == (SGD_S288C_R64,):
        return "S288C reference"
    return " / ".join(assembly_sets) + " locus"


def _dataset_gene_universe(
    records: Sequence[Mapping[str, Any]], data_root: str
) -> tuple[set[str], tuple[str, ...]]:
    """The union of the L4 gene universes of the genomes a dataset's records name.

    Selected from each record's OWN ``genome_reference``, never from the runner's host:
    the L4 rule fails a record keyed to a name its genome does not carry, which is the
    behavior we want per host and nonsense across hosts. Returns the universe and the
    assembly sets it came from, so the report can name them.
    """
    assembly_sets = _dataset_assembly_sets(records)
    return _gene_universe_for_assembly_sets(assembly_sets, data_root), assembly_sets


def _first_genome_reference(abs_root: str) -> Mapping[str, Any]:
    """The ``genome_reference`` of the first record of a store.

    The streaming path's only way to pick a host: its verifier consumes the records once
    and needs the universe and the resolver before that pass starts, so the host cannot
    be read off every record. A SECOND host in the same store is then caught by the
    per-record genome-membership rule, which fails every record whose systematic names
    are not loci of the universe it was given, rather than silently accepting them.
    """
    references: list[Mapping[str, Any]] = [
        record["reference"]["genome_reference"]
        for record in itertools.islice(stream_records(abs_root), 1)
    ]
    if not references:
        raise ValueError(f"{abs_root} holds no records, so its host cannot be read")
    return references[0]


class _Host(NamedTuple):
    """One host's L4 gene universe, its canonical-name resolver, and the universe's name."""

    universe: set[str]
    resolve_gene_name: Any
    label: str


def _host_for_dataset(
    name: str,
    assembly_sets: tuple[str, ...],
    reference: Mapping[str, Any],
    data_root: str,
    cache: dict[tuple[str, ...], _Host],
) -> _Host:
    """The gene universe, resolver and label of the host a dataset's own records name.

    Built once per assembly set and reused, since each construction reads the tier. A
    dataset pinned to TWO assemblies (Tong 2020's Keio plus its sRNA library) cannot
    share one resolver, so it is refused here and runs its own per-background
    verification in its loader module.
    """
    if assembly_sets not in cache:
        if len(assembly_sets) > 1:
            raise ValueError(
                f"{name}: records name {len(assembly_sets)} assembly sets "
                f"{assembly_sets}; one resolver cannot serve two hosts"
            )
        cache[assembly_sets] = _Host(
            universe=_gene_universe_for_assembly_sets(assembly_sets, data_root),
            resolve_gene_name=_genome_for_reference(
                reference, data_root
            ).resolve_gene_name,
            label=_gene_universe_label(assembly_sets),
        )
    return cache[assembly_sets]


def _l4_assembly_gene_containment(
    universe: set[str],
    assembly_sets: tuple[str, ...],
    measured: set[str],
    *,
    min_containment: float = MIN_RNASEQ_GENE_CONTAINMENT,
) -> LevelResult:
    """L4: the measured genes are loci of the assemblies the records themselves pin.

    The host-aware sibling of :func:`_l4_rnaseq_gene_containment` and of the Ohya
    deletion-set containment: a bacterial dataset's genes are not in the yeast deletion
    collection and are not S288C ORFs, so those two rules would fail it by construction
    while saying nothing about its identifiers.
    """
    overlap = len(measured & universe) / len(measured) if measured else 0.0
    pins = ", ".join(assembly_sets)
    return LevelResult(
        level=Level.L4,
        name="gene_containment_assembly",
        # An empty measured set FAILS, as it does in the two sibling rules: every family
        # this serves measures genes, so an empty set is a broken build, not a vacuous
        # pass. The message says that rather than reporting a fabricated 0.000 overlap.
        passed=bool(measured) and overlap >= min_containment,
        message=(
            f"{overlap:.3f} of {len(measured)} measured genes are loci of {pins} "
            f"(>= {min_containment})"
            if measured
            else f"no measured genes, so containment in {pins} has nothing to check"
        ),
        details={
            "assembly_sets": list(assembly_sets),
            "n_measured": len(measured),
            "n_in_universe": len(measured & universe),
            "n_universe": len(universe),
            "overlap": overlap,
            "missing_examples": sorted(measured - universe)[:20],
        },
    )


def _l4_rnaseq_gene_containment(sgd_genes: set[str], measured: set[str]) -> LevelResult:
    """L4: the measured expression gene universe is contained in the SGD gene set."""
    overlap = len(measured & sgd_genes) / len(measured) if measured else 0.0
    return LevelResult(
        level=Level.L4,
        name="gene_containment_sgd",
        passed=overlap >= MIN_RNASEQ_GENE_CONTAINMENT,
        message=(
            f"{overlap:.3f} of {len(measured)} measured genes are S288C reference genes "
            f"(>= {MIN_RNASEQ_GENE_CONTAINMENT})"
        ),
        details={
            "n_measured": len(measured),
            "n_in_sgd": len(measured & sgd_genes),
            "overlap": overlap,
            "missing_examples": sorted(measured - sgd_genes)[:20],
        },
    )


def _segregant_id_of(record: Mapping[str, Any]) -> str | None:
    """The strain of a segregant record: its ``SegregantGenotype.segregant_id``.

    A haplotype mosaic carries no perturbations, so the (strain, condition) L1 rule of
    an RNA-seq store reads the segregant's released label instead.
    """
    segregant_id = record["experiment"]["genotype"].get("segregant_id")
    return None if segregant_id is None else str(segregant_id)


def verify_rnaseq_store(
    name: str,
    data_root: str,
    abs_root: str | None = None,
    sgd_genes: Callable[[], set[str]] | None = None,
) -> VerificationReport:
    """One RNASEQ_DATASETS entry's report (written by the caller).

    The L4 universe is the genome a dataset's own records name -- the S288C ORF + RNA
    set for a yeast dataset, the pinned strain's locus-tag set for an assembly-pinned
    one; ``sgd_genes`` supplies the S288C set and is called only for a yeast dataset
    (``_sgd_gene_set`` of ``data_root`` by default). An entry marked
    ``natural_isolates`` (Caudal 2024) also gets the four
    isolate-genotype rules every natural-isolate store shares, over the isolates of its
    ``preprocess/data.csv``.

    An entry marked ``segregants`` (Albert 2018) holds one bulk transcriptome per
    haploid segregant: its genotype is a ``SegregantGenotype``, so L1 keys on the
    ``segregant_id`` and L0 validates each record against the class its type tag names.
    """
    spec = RNASEQ_DATASETS[name]
    abs_root = abs_root or osp.join(data_root, spec["root"])
    records = load_records(abs_root)
    report = verify_rnaseq_dataset(
        records,
        dataset_name=name,
        provenance=spec["provenance"],
        expected_count=spec.get("expected_count", len(records)),
        replicate_aware=spec.get("replicate_aware", False),
        replicate_id_per_library=spec.get("replicate_id_per_library", False),
        l0_validator=(
            validate_by_type_tag
            if spec.get("natural_isolates") or spec.get("segregants")
            else None
        ),
        strain_of=_segregant_id_of if spec.get("segregants") else None,
    )
    assembly_sets = _dataset_assembly_sets(records)
    if assembly_sets != (SGD_S288C_R64,):
        universe, _ = _dataset_gene_universe(records, data_root)
        report.add(
            _l4_assembly_gene_containment(
                universe,
                assembly_sets,
                rnaseq_gene_set(records),
                min_containment=spec.get(
                    "min_containment", MIN_RNASEQ_GENE_CONTAINMENT
                ),
            )
        )
    else:
        genes = sgd_genes() if sgd_genes is not None else _sgd_gene_set(data_root)
        report.add(_l4_rnaseq_gene_containment(genes, rnaseq_gene_set(records)))
    if spec.get("natural_isolates"):
        import pandas as pd

        from torchcell.sequence.natural_isolate import (
            NaturalIsolateGenotypes,
            genotype_isolate,
        )
        from torchcell.verification.natural_isolate_genotype import IsolateGenotypeAudit

        strains = pd.read_csv(osp.join(abs_root, "preprocess", "data.csv"))
        audit = IsolateGenotypeAudit(
            NaturalIsolateGenotypes(
                osp.join(abs_root, "raw"),
                osp.join(abs_root, "preprocess"),
                strains["strain_id"].astype(str).tolist(),
                data_root,
            ),
            osp.join(data_root, "torchcell-library"),
        )
        # One audit entry per DISTINCT genotype: the replicate cultures of an isolate
        # share its genotype, so a repeat equal to the isolate's first is skipped and a
        # differing one is added (and fails "an isolate has one genotype").
        first: dict[str, Any] = {}
        for record in records:
            genotype = record["experiment"]["genotype"]
            isolate = genotype_isolate(genotype)
            if isolate is not None and first.get(isolate) == genotype:
                continue
            audit.add(genotype)
            if isolate is not None:
                first.setdefault(isolate, genotype)
        for result in audit.results():
            report.add(result)
    return report


def run_rnaseq(data_root: str) -> bool:
    """Verify RNA-seq expression datasets (L0-L4) and write reports. True if pass.

    ``replicate_aware`` picks the L1 rule (one record per library, for the bacterial
    compendia); ``verify_rnaseq_store`` picks the L4 universe from the records. The
    yeast gene set is read only if a yeast dataset is present, and then once.
    """
    cache: dict[str, set[str]] = {}

    def sgd_genes() -> set[str]:
        if "sgd" not in cache:
            cache["sgd"] = _sgd_gene_set(data_root)
        return cache["sgd"]

    all_passed = True
    for name, spec in RNASEQ_DATASETS.items():
        abs_root = osp.join(data_root, spec["root"])
        report = verify_rnaseq_store(name, data_root, abs_root, sgd_genes)
        out = _write_report(report, osp.join(abs_root, "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# Environment-response chemogenomic datasets (WS15)
# --------------------------------------------------------------------------- #
#: Mukherjee 2021's two released workbooks and the OCR'd article (raw mirror).
_MUKHERJEE2021_DATA1_SHA256 = (
    "429218b695f3c4c718b6738f540a369c5d9930c97d0f0dc354b138d88a7090a9"
)


_MUKHERJEE2021_DATA5_SHA256 = (
    "6c5486e90932c2239df2dcb3ee66b7835351775bed99b81affdfde59d4b4bbf7"
)


_MUKHERJEE2021_PAPER_MD_SHA256 = (
    "a1b8fcc13a6182844dac8ea7a6d259018fd90aa438d2b6ff57a21372db8a5e48"
)


_MUKHERJEE2021_SCANOMATIC_METHOD = (
    "One EnvironmentResponseExperiment per released COLONY VALUE of Data1.xlsx sheet "
    "'Raw_data_scan_o_matic' (73,728 rows = 24 source plates x 2 rounds x 1,536 "
    "positions; one store per released quantity, {columns}): the basal and the 150 mM "
    "acetic acid colony of one array position are two records sharing replicate_id "
    "'<gRNA_name>/<Round_ID>/<SOURCEPLATEID>/<Location_1536>', screen_id = Round_ID, "
    "n_samples=1, assay_type=colony_size_array, sample_unit=colony. 147,456 released cells = 144,079 records (106,997 targeting guides, "
    "240 control-guide colonies, 36,842 spatial-control Ctrl_CC23 colonies) + 1,644 "
    "cells at positions whose gRNA_name, GENE and Seq are all blank (an empty source "
    "well names no strain; 151 of them carry a value) + 1,733 blank value cells; both "
    "held out by rule and itemized in preprocess/dropped_records.json. Genotype = one "
    "guide on its released GENE cell: CrisprInterferencePerturbation(effector "
    "dCas9-Mxi1, the released 20-nt Seq spacer) when GENE, gRNA target prefix and Seq "
    "agree, ReleasedIdentifierPerturbation(strain_label = gRNA name, released_kind "
    "crispr_interference) otherwise; control guides and the spatial control are an "
    "empty genotype told apart by replicate_id. No name is resolved against an "
    "annotation. Environment = solid YNB (the loader's sourced recipe) + "
    "anhydrotetracycline 7.5 ug/mL in 0.03% DMSO + pH 4.5 (+ acetic acid 150 mM on "
    "the AA plate), 30 C, 96 h; aerobicity a typed gap. Reference = Ctrl_CC23 in the "
    "record's own environment, BY4742 on S288C R64, {reference}. Not read: the LPI "
    "columns (AA - CTRL differences of the stored values), Data2 (plate-median "
    "corrected copies and summaries), Data3/Data4 (gene-level calls)"
)


_MUKHERJEE2021_SCANOMATIC_PAGE = (
    "mSystems 2021 6:e00418-21 (doi:10.1128/msystems.00418-21); Data1.xlsx "
    f"sha256={_MUKHERJEE2021_DATA1_SHA256}; paper.md "
    f"sha256={_MUKHERJEE2021_PAPER_MD_SHA256}"
)


_MUKHERJEE2021_SCANOMATIC_URI = (
    "$DATA_ROOT/torchcell-raw/mukherjeeCRISPRInterferenceScreen2021/data/Data1.xlsx "
    "(sheet 'Raw_data_scan_o_matic'; the authors' GitHub BIG_DATA release, raw mirror "
    "with retrieval record)"
)


_MUKHERJEE2021_ABSOLUTE_REFERENCE = (
    "whose absolute value the release states no summary of (its colonies and wells are "
    "stored as empty-genotype records), so the reference environment_response is a "
    "typed ProvenanceGap (absolute readout: reference_centered=False, every reference "
    "a declared gap)"
)


_MUKHERJEE2021_LSC_REFERENCE = (
    "environment_response = 0 by the LSC construction (log2 of the colony over the "
    "interpolated spatial-control surface)"
)


_MUKHERJEE2021_BIOSCREEN_METHOD = (
    "One EnvironmentResponseExperiment per released CULTURE VALUE of one quantity of "
    "Data5.xlsx sheet 'Raw data_validation' (200 Bioscreen wells x 12 culture "
    "columns per quantity: basal Ctrl_<q>_R1-R6, 150 mM AA150_<q>_R1-R3, 125 mM "
    "AA125_<q>_R4-R6; one store per quantity PRECOG extracted from the calibrated "
    "OD600 curve, {columns}), "
    "assay_type=liquid_od_growth, n_samples=1 sample_unit=biological_replicate, "
    "replicate_id '<gRNA_name>/<Container Name>/<column>'. 2,400 released cells = "
    "2,015 records (1,853 targeting, 162 control-guide) + 120 cells of the 10 wells "
    "labeled BLANK (no strain; none carries a value) + 265 blank value cells, both held "
    "out by rule in preprocess/dropped_records.json. Each well's strain is joined by "
    "gRNA name to Data1's guide table (GENE, Seq) and carries the Scan-o-matic stores' "
    "genotype rule. Environment = liquid YNB + anhydrotetracycline 2 ug/mL in DMSO + "
    "pH 4.5 (+ acetic acid 150 or 125 mM), 30 C, aerobic, 96 h. Reference = the "
    "control strain in the record's own environment, "
    "{reference}. Not stored, named in the ledger: the CTRL_GT_Mean_all / "
    "LPI_GT_Mean_all Scan-o-matic summaries (the other two quantities are the two "
    "sibling Bioscreen stores)"
)


def _mukherjee2021_entry(
    store: str, expected_count: int, method: str, absolute: bool
) -> dict[str, Any]:
    """One Mukherjee 2021 ``ENVIRONMENT_RESPONSE_DATASETS`` entry.

    The seven stores share a citation and a genotype rule and differ in source file,
    readout and reference. An ABSOLUTE store (generation time, yield, growth lag)
    declares ``reference_centered=False`` and every reference a typed gap, since the
    release states no summary of the control strain's absolute value; an LSC store is
    0 at its spatial control. No record carries an unedited environment (every plate
    and well carries ATc and the pH 4.5 adjustment).
    """
    bioscreen = store.startswith("bioscreen_")
    reference = (
        _MUKHERJEE2021_ABSOLUTE_REFERENCE if absolute else _MUKHERJEE2021_LSC_REFERENCE
    )
    spec: dict[str, Any] = {
        "root": f"data/torchcell/{store}",
        "expected_count": expected_count,
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/mukherjeeCRISPRInterferenceScreen2021/data/"
                "Data5.xlsx (sheet 'Raw data_validation') + Data1.xlsx (the guide "
                "table); the authors' GitHub BIG_DATA release, raw mirror with "
                "retrieval record"
                if bioscreen
                else _MUKHERJEE2021_SCANOMATIC_URI
            ),
            citation_key="mukherjeeCRISPRInterferenceScreen2021",
            sha256=(
                _MUKHERJEE2021_DATA5_SHA256
                if bioscreen
                else _MUKHERJEE2021_DATA1_SHA256
            ),
            method=method.format(reference=reference),
            page=(
                "mSystems 2021 6:e00418-21 (doi:10.1128/msystems.00418-21); Data5.xlsx "
                f"sha256={_MUKHERJEE2021_DATA5_SHA256}; Data1.xlsx "
                f"sha256={_MUKHERJEE2021_DATA1_SHA256}; paper.md "
                f"sha256={_MUKHERJEE2021_PAPER_MD_SHA256}"
                if bioscreen
                else _MUKHERJEE2021_SCANOMATIC_PAGE
            ),
        ),
    }
    if absolute:
        spec["reference_centered"] = False
        spec["expected_gapped_reference"] = expected_count
    return spec


# --------------------------------------------------------------------------- #
# Environment-response chemogenomic datasets (WS15)
# --------------------------------------------------------------------------- #
ENVIRONMENT_RESPONSE_DATASETS: dict[str, dict[str, Any]] = {
    "yeastphenome": {
        "root": "data/torchcell/yeastphenome",
        # #1045: the curated matrices release the same (strain, condition) in more
        # than one column of one screen, and 8,975 base-condition records with no
        # environmental edit; both are stored as released and declared here.
        # 0, and the two numbers it was are both explained. Job 4606 measured 14,508
        # pairs; 9,671 of those were an AEROBIC and an ANAEROBIC record of one strain
        # in one screen, which the condition signature could not tell apart until it
        # read every field the served environment identity reads (lane W of the
        # ontology unification, [[torchcell.verification.environment-response-identity]]).
        # The 4,837 that remained were ONE medium-fidelity defect, not repeats: the
        # loader truncated the released medium token at '+' and left what the retained
        # half states inside the name, so Galardini 2019's NITROGEN-FREE arm
        # ('SD + His + Leu + Lys + Ura, -N', condition 'standard') and its own control
        # ('SD + His + Leu + Lys + Ura (2)', condition 'standard') were one condition.
        # The token's composition is now typed (lane X, dropout_roles=[nitrogen_source]),
        # so the two are two conditions and the count is 0. Re-keyed over the records the
        # loader now builds, with this module's own _pair_key: 524,682 unique triples,
        # 0 duplicated ([[torchcell.datasets.scerevisiae.yeastphenome]]).
        "expected_duplicated_pairs": 0,
        "expected_unperturbed": 8975,
        # Curated YeastPhenome GROWTH screens (NPV z-score label): 47 deletion screens
        # (haploid BY4741/BY4742, homozygous-diploid BY4743 and heterozygous BY4743) minus
        # already-built primaries, x every growth condition the schema carries (#1045:
        # dosed agents, temperature, time, anaerobic, the standard condition, gapped
        # media) = 133 environments, 524,682 records (one per (ORF, condition, screen));
        # 19 columns whose condition the schema cannot carry are counted in the ledger.
        "expected_count": 524682,
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri="https://doi.org/10.5281/zenodo.7714347",
            citation_key="turcoGlobalAnalysisYeast2023",
            method=(
                "curated YeastPhenome NPV (mode-referenced modified z-score) from "
                "yp-data @ v1.0 (commit 83e2917bf86955ec6ba66dc70ff2ed0fe24ecbe8), the "
                "freeze Zenodo 7714347 archives; label = NPV (valuez.txt); readout method "
                "recorded in units (distinguishes near-replicate screens); temperature + "
                "n_samples/uncertainty/sample_unit are not_carried_by_curation "
                "ProvenanceGaps; exact modified-z formula deferred to Turco2023 note S4"
            ),
            page="Sci Adv 2023 adg5702; yp-data Datasets/<PMID>/<stem>_valuez.txt",
        ),
    },
    "env_chemgen_vanacloig2022": {
        "root": "data/torchcell/env_chemgen_vanacloig2022",
        # One record per biological replicate (#1175, #1178): 3,651 library rows x 135
        # inhibitor replicate columns (45 matrix tokens x 3) = 492,885, minus the 270
        # cells of the two all-missing rows = 492,615 (164,205 rows x conditions x 3);
        # every row, condition and replicate stored as released. Rules + counts:
        # preprocess/dropped_records.json.
        "expected_count": 492615,
        "stream": True,
        # The sensitizing and reporter alleles ride on the reference's
        # StrainReferenceGenome background (#500), so the genotype holds only the
        # screened deletion and no background gene needs excluding.
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/"
                "vanacloig-pedrosComparativeChemicalGenomic2022/data/"
                "GSE186866_ChemGenomics_Raw_Counts_matrix.txt.gz (raw mirror; retrieved "
                "from https://ftp.ncbi.nlm.nih.gov/geo/series/GSE186nnn/GSE186866/suppl/)"
            ),
            citation_key="vanacloig-pedrosComparativeChemicalGenomic2022",
            sha256="e29eb02769ce2180d632020dc612a7f3e14a124fc7f1e0e33f9d41b6f4e4a85a",
            method=(
                "GEO GSE186866 raw up-tag barcode counts; per condition, edgeR 3.26.8 "
                "TMM factors (calcNormFactors defaults, ported to numpy) over its 3 "
                "replicates and paired control columns, then per gene "
                "log2((TMM-CPM_rep+1)/(mean TMM-CPM of the SAME CG00n batch's "
                "inhibitor-free control columns+1)) (the paper's paired design), "
                "pooled over all 16 control columns for MMS and the two QUADRIS doses "
                "(analyzed unpaired); one record per inhibitor biological replicate "
                "column (n_samples=1, replicate_id = the GEO column label, no "
                "dispersion); recomputed readout, NOT the paper's edgeR "
                "glmQLFit logFC. Anaerobic static SynBase (shared MEDIA_LIBRARY object) "
                "at 30 C for 48 h / 6.5 doublings in 1.5 mL 24-well cultures, pH 5.0 "
                "as an EnvironmentPhysicalPerturbation; all 45 matrix tokens at their "
                "Table S1 doses (IC30, or fixed for Benomyl 34.4 uM per Piotrowski "
                "2017, MMS 0.01% and the two QUADRIS doses; DMSO's own condition "
                "2.5% v/v); MBO adjudicated to 2-methyl-3-buten-2-ol. Strain "
                "background: the SGA MATa progeny of Y13206 x the MATa kanMX array. "
                "Stored as released: no row, condition or replicate dropped; the 2 "
                "all-NaN rows hold no value (preprocess/dropped_records.json)"
            ),
            page=(
                "FEMS Yeast Res 2022 foac036; paper.md "
                "sha256=0b5d938b54b8424fa08203a4357bc8f7c7dfae3fbe1a6d07d422848b92f37ba3"
            ),
        ),
    },
    "env_chemgen_piotrowski2017": {
        "root": "data/torchcell/env_chemgen_piotrowski2017",
        # Supplementary Data Set 5: 291 strain rows (289 pool strains; TCD1 and TCD2 are
        # labelled by ORF in the RIKEN columns and by name in the others) x 11,984
        # conditions = 3,487,344 cells, 48,923 of them NA, so 3,438,421 released z-scores;
        # minus the one column Data Set 4 marks In_final_dataset = False (Cond-008510,
        # 289 cells) and the 8 conditions whose dose cell is a range (2,312 cells). Every
        # pool strain is kept under its released ORF (YAL058C-A as YAL058C-A). Rules +
        # counts: preprocess/dropped_records.json; per-condition fates and the pool
        # census: preprocess/conditions.json. 2026.10.15: the 19 code-only conditions
        # (17 RIKEN NPDepo x 289, 2 NCI x 282 = 5,477 cells) are held out under
        # UNIDENTIFIED_COMPOUND_RULE (constitution principle 2), measured by the job 5086
        # dev rebuild.
        "expected_count": 3430343,
        # ~3.4M records -> single-pass streaming gate, as for Hoepfner 2014.
        "stream": True,
        # The pdr1 pdr3 snq2 background rides on the reference's StrainReferenceGenome
        # (the Vanacloig 2022 background object), so no background gene is excluded.
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/piotrowskiFunctionalAnnotationChemical2017/si/"
                "NIHMS884855-supplement-Suppl_Dataset_{5,4,2}.xlsx (raw mirror; PMC "
                "Article Datasets bucket PMC6056180.1)"
            ),
            citation_key="piotrowskiFunctionalAnnotationChemical2017",
            sha256="96e07f956f7edeb07359fc8b1fa5c72a167bf9bb18d1e8a680c76362e97aaefd",
            method=(
                "Supplementary Data Set 5 chemical-genetic interaction z-scores (the "
                "Supplementary Note: LOWESS-normalized log read count against the "
                "screen's DMSO reference profile over the larger of the condition and "
                "reference SDs; positive = resistant, negative = sensitive), one per "
                "(diagnostic-pool barcoded kanMX deletion, condition), mean of the "
                "technical replicates the correlation graph joined (n_samples = 1, the "
                "conservative end of 1-3; no dispersion released). Liquid YP + 2% "
                "galactose at 30 C for 48 h in 200 uL 96-well cultures from 250 "
                "cells/strain; the compound at its Data Set 4 dose (basis fixed) in 1% "
                "DMSO; reference = the screen's DMSO control, z = 0, one per screen "
                "(RIKEN, NCI/NIH/GSK = screen_id); replicate_id = the condition id. "
                "Compound = the curated table row, else the hash of the released "
                "standard InChI, else a typed InChIKey gap. Background = the SGA MATa "
                "progeny of Y13206 x the kanMX array (shared with Vanacloig 2022). "
                "Dropped: 1 column outside the final dataset, 8 range-dose conditions"
            ),
            page=(
                "Nat Chem Biol 2017 13:982-993 (doi:10.1038/nchembio.2436); "
                "paper.md sha256=9314a0dd932c1b20b4dc4297de4ce9452b09f314bf100f05f2fe718fb3415fc1; "
                "Supplementary Note si/si1.docx "
                "sha256=38cddea8f1a497107304599271bcfcabfba7f65a4f7b3b616f26923be119959a"
            ),
        ),
    },
    "env_chemgen_mota2024": {
        "root": "data/torchcell/env_chemgen_mota2024",
        # every scored row of the three tables (#1045): 377 + 422 + 490
        "expected_count": 1289,
        # RNR4 is listed twice in each table and both rows are stored as released
        "expected_duplicated_pairs": 3,
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/motaSharedMoreSpecific2024/si/"
                "12934_2024_2309_MOESM{1,2,3}_ESM.xlsx (raw mirror; Springer ESM is "
                "scriptable and re-yielded all three bit-identically on 2026-09-12)"
            ),
            citation_key="motaSharedMoreSpecific2024",
            method=(
                "BMC open-access supplementary spreadsheets (Additional files 1-3 = Tables "
                "S1/S2/S3). ORDINAL spot-assay susceptibility grade, measurement_type="
                "ordinal: environment_response carries the rank (0/1/2), category the "
                "shared call (no_change / reduced / severely_reduced) and category_label "
                "the source symbol ('0' / '+' / '++'). The reference is the PARENTAL "
                "BY4741 in empty wells of the SAME plates, scored '0' ('an absence of a "
                "detectable susceptibility phenotype'), so its rank is 0.0. 75 mM acetic / "
                "14 mM butyric / 0.30 mM octanoic acid -> SmallMoleculePerturbation, plus a "
                "typed EnvironmentPhysicalPerturbation(factor=ph, magnitude=4.5 pH, "
                "agent=hydrochloric acid) on BOTH environments -- pH is never a medium "
                "name. Media = the shared media.YPD_AGAR (base_medium='YPD'), 30 C, "
                "duration_hours=48.0 (RULE: the time the stored call was made, anchored by "
                "'(++) if no growth was observed after 48 h of incubation'; the 36-48 h "
                "photograph window and the 24 h control reading are recorded as notes). "
                "assay_type=spot_dilution; n_samples and sample_unit carry "
                "ProvenanceGap(not_reported_by_primary) -- the screen states no replicate "
                "count. Every token, including systematic-looking ones, goes through the "
                "SHARED resolve_gene_name: 4 RENAMED names that the old resolver stored "
                "unchecked are corrected (YGR272C->YGR271C-A, YJL021C->YJL020C, "
                "YML010W-A->YML009W-B, YML013C-A->YML012C-A) and 6 RETIRED tokens (13 "
                "records) are dropped. Dedup keeps the MORE SEVERE grade per (ORF, acid), "
                "ties broken lexicographically: the RNR4 source duplicate (3 records) and "
                "the EFG1/YGR272C pair (3 records), which the SI itself says are one gene "
                "('merged with an adjacent ORF into a single reading frame, designated "
                "YGR271C-A'). 1289 raw - 3 - 3 - 13 = 1270"
            ),
            page=(
                "Microb Cell Fact 2024 s12934-024-02309-0 (PMC10903034); "
                "MOESM1 sha256=b23ad28141e70b307048fc69475aedd4e3cf880118ae9d0d806b6d9f91205e42, "
                "MOESM2 sha256=a7a1aaee1c76e52d8fe435326790c89170ab43ec96b92ef272903d8e78a1e81f, "
                "MOESM3 sha256=27f1508641ad5e7cc29ab8611739d4940da355c1dffbe9c9a908c267cdf5d455; "
                "paper.md sha256=a19769f757fd912139551f39736dd2b67581cb03f83a7a9b9385e28516b1f1b6"
            ),
        ),
    },
    "env_chemgen_hoepfner2014": {
        "root": "data/torchcell/env_chemgen_hoepfner2014",
        # STORED AS RELEASED (2026.10.12, the data is the data): every scored cell of
        # every deposited sensitivity column, the 1,702 proprietary CMB ids with no
        # released SMILES and CMB409 Boromycin (unparseable SMILES) included under their
        # released labels with the typed inchikey gap; every row under its released ORF
        # spelling with no genome lookup (retired, non-gene and renamed ORFs included)
        # and no detection threshold. Held out: the six CMB4019 "D-Glucose (starvation)"
        # columns (EXCLUSION_RULE, needs schema; HIP 17,397 + HOP 13,623 scored cells)
        # and any row whose token is not ORF-shaped (NOT_ORF_SHAPED_RULE; 0 scored cells
        # in the deposit). HIP 17,104,778 (2,953 heterozygous kanMX4 deletion
        # experiments, 5,869 rows) + HOP 13,203,796 (2,920 barcoded kanMX4 deletion
        # experiments, 4,970 rows) = 30,308,574 records, measured in-process on the raw
        # matrices with the loader's column census and row reader. Ledger:
        # <root>/dropped_records.json. 2026.10.15: the 1,701 CMB ids with no released
        # name or structure (HIP 2,649 + HOP 2,618 columns, 27,180,760 cells) are held
        # out under UNIDENTIFIED_COMPOUND_RULE (constitution principle 2), leaving HIP
        # 1,760,690 + HOP 1,367,124, measured by the job 5082 dev rebuild.
        # 2026.11.25 (#1177, #1203): the two Benomyl positive-control matrices the paper
        # lists (Dryad HIP_scores-benomyl.txt / HOP_scores-benomyl.txt, 94 + 97
        # one-study columns) add HIP 544,437 + HOP 438,704 = 983,141 records.
        "expected_count": 4110955,
        # ~3.1M records -> single-pass streaming gate.
        "stream": True,
        # HIP heterozygous + HOP homozygous kanMX4 deletion diploid collections (BY4743):
        # no constant background genes in the genotype (the BY4743 alleles ride on the
        # StrainReferenceGenome background, not on Genotype).
        "background_genes": frozenset(),
        "provenance": Provenance(  # noqa: F821  # resolved in runners.py's namespace
            source_uri=(
                "https://datadryad.org/downloads/file_stream/4834608 (HIP_scores.txt); "
                "https://datadryad.org/downloads/file_stream/4834609 (HOP_scores.txt); "
                "https://datadryad.org/downloads/file_stream/4834606 "
                "(HIP_scores-benomyl.txt); "
                "https://datadryad.org/downloads/file_stream/4834607 "
                "(HOP_scores-benomyl.txt); "
                "Dryad doi:10.5061/dryad.v5m8v"
            ),
            citation_key="hoepfnerHighresolutionChemicalDissection2014",
            method=(
                "Novartis HIP-HOP chemogenomic atlas; deposited (adjusted) MADL "
                "sensitivity score = (r_L - med(r_L))/MAD(r_L) per (deletion strain x "
                "compound/concentration) at IC30 in YPD_LIQUID, 30 C, 24-well culture "
                "(CultureEnvironment); 2% DMSO vehicle up to 200 uM, a solvent "
                "ProvenanceGap above it, a pH ProvenanceGap for HCl / NaOH / sodium "
                "acetate; every deposited compound stored: a curated "
                "compound_identity_table row first, else an InChIKey derived from the "
                "released SMILES with RDKit, else (1,702 proprietary CMB ids with no "
                "released SMILES and CMB409 Boromycin) the released label with the typed "
                "inchikey gap; CMB4019 glucose starvation is EXCLUDED (medium change not "
                "expressible with a sourced value; needs schema). "
                "StrainEnvironmentResponseExperiment records on a BY4743 "
                "StrainReferenceGenome whose name and alleles are pending-review gaps. "
                "HIP = HeterozygousDeletionPerturbation (kanMX4, YSC1055, Table S5 "
                "construction lab / batch / plate / well) incl. essential genes, HIP "
                "duration hours, generations and endpoint all gaps (Fig. S2); HOP = "
                "BarcodedKanMxDeletionPerturbation (kanMX4, YSC1056) at 16 h / ~5 "
                "generations; n_samples = 2 (Ad. columns) / 1 (MADL columns), technical "
                "duplicate, reference n_samples = 4 (conservative lower end of the "
                "paper's 4-8 control replicates); screen_id = the deposited study "
                "number; assay_type = pooled_competitive_growth_barcode; Table S5 "
                "background-mutation HIP strains are KEPT and flagged in "
                "<root>/table_s5_affected_strains.json; every row stored under its "
                "released ORF spelling with no genome lookup and no detection rule; a "
                "token that is not ORF-shaped is held out to <root>/dropped_records.json"
            ),
            page=(
                "Microbiol Res 2014 (doi:10.1016/j.micres.2013.11.004); Dryad "
                "doi:10.5061/dryad.v5m8v HIP_scores.txt "
                "sha256=dbc5041defea9c046da0890d5e569f97d5f7afbf50ea0885f539ea8e5980cd24, "
                "HOP_scores.txt "
                "sha256=99b386a84384eae847657ed41bf222c9550a87ef961f0ab191833c918771ffd7, "
                "Table_S1.xls "
                "sha256=115bb31cc5e696588d1ecb4ffa262475e05025e22347f7e004f77fd635898209, "
                "HIP_scores-benomyl.txt "
                "sha256=1692d6cf8f14d85920d037a702e37d0f575104286ded189f6c953915ba293aa7, "
                "HOP_scores-benomyl.txt "
                "sha256=2e219495ed2fecc8ffa0aaffea8ffcd1d040f95fbd92a526ba17fb6d281eb5a4"
            ),
        ),
    },
    "env_chemgen_wildenhain2015": {
        "root": "data/torchcell/env_chemgen_wildenhain2015",
        # (strain, compound-identity) cells minus the strain_label_unresolved cells
        # (TSCII, YGL11, wtn01) and the SID-only compounds' cells (#504). Rules +
        # counts: preprocess/dropped_records.json. 2026.10.15: the five SID-only
        # compounds are held out under UNIDENTIFIED_COMPOUND_RULE; 448,655 records,
        # measured by the job 5087 dev rebuild.
        "expected_count": 448655,
        "background_genes": frozenset(),
        "stream": True,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/"
                "wildenhainPredictionSynergismChemicalGenetic2015/data/1159580.csv.gz "
                "+ data/aid_1159580_description.json (raw mirror)"
            ),
            citation_key="wildenhainPredictionSynergismChemicalGenetic2015",
            sha256="c461c679b63ac56045cef0f03ed9bcbb8e7f9c12146f1fc7cc8ac0c113188d64",
            method=(
                "PubChem BioAssay AID 1159580 datapoint export (member of the FTP range "
                "archive, container sha256 d1fd5dc2bf7c526ad9845e0a14ae9981256fb820aaf42"
                "28b48a3ba0724ee59b0 asserted before the member is read), the extended "
                "CGM of the 2016 Sci Data descriptor (doi:10.1038/sdata.2016.95; 242 "
                "strains, 492,126 tests); released z_score (N(1, IQR) fit within the "
                "strain's own screen) per (strain x compound) at 20 uM in 1.96% v/v DMSO, "
                "SC + 2% glucose, 30 C, static 100 uL 96-well culture read at solvent-"
                "control saturation (StrainEnvironmentResponseExperiment, "
                "CultureEnvironment). Genotypes on a BY4741 StrainReferenceGenome: "
                "kanMX4 Euroscarf deletions; the 33 SGD-essential ORFs as "
                "ConditionalAllelePerturbation with typed gaps; NA/NNK1 mapped to "
                "YKL171W; the wild-type screen as the empty genotype. One reference: "
                "z = 0, no compound. Response = mean over a cell's distinct released "
                "screens, n_samples = screens, sample SD or a typed gap at n=1. "
                "PUBCHEM_ACTIVITY_OUTCOME + bioactivity map onto ResponseCategory. "
                "Held/dropped: the TSCII / YGL11 / wtn01 labels and the SID-only "
                "compounds"
            ),
            page=(
                "Cell Systems 2015 (doi:10.1016/j.cels.2015.12.003); AID description "
                "sha256=23c5f8c56af94786cfe8e22c93fdde0b719ca2165975305944557ab39087b0e4; "
                "paper.md sha256=f46409eb8f23412c9c1015d0f8f5bb581bfddfe2796d319d407585e23c757ac2; "
                "Sci Data 2016 paper.md sha256=89ff4d9bf1d31719ab15c18ab7aca0b7caf10f55c7c239c1b021908c95439e33"
            ),
        ),
    },
    "env_chemgen_auesukaree2009": {
        "root": "data/torchcell/env_chemgen_auesukaree2009",
        "expected_count": 525,
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/auesukareeGenomewideIdentificationGenes2009/"
                "paper/paper.pdf (raw mirror; bytes from Zotero attachment VIJCFVIA, "
                "PMC2747848 file downloads being JS-proof-of-work and not scriptable)"
            ),
            citation_key="auesukareeGenomewideIdentificationGenes2009",
            sha256="01b945443c0ce41642c76fd737e12b4c31cacb5f384049a5c0a7e4bf9e1eb5a1",
            method=(
                "Article Tables 1-6 extracted from the born-digital PDF text layer "
                "(pdftotext -layout; per-class parenthetical counts as self-checksums; the "
                "poppler version is recorded in the raw mirror's manifest). Categorical "
                "spot-assay sensitivity call, and the comparator is WITHIN a strain, not vs "
                "the parent: 'Deletion mutants showing significantly reduced growth on "
                "plates under stress conditions, as compared to those under non-stress "
                "conditions, were defined as sensitive mutants.' So the reference "
                "environment is the UNPERTURBED base environment (shared media.YPD, 30 C, "
                "no perturbation, 72 h) -- 30 C for the heat records too -- and its "
                "phenotype is ResponseCategory.no_change with category_label 'tolerant'; "
                "the experiment is ResponseCategory.sensitive with category_label "
                "'sensitive' (an UNGRADED hit call, deliberately not mapped to the graded "
                "'reduced'). 10% ethanol / 16% methanol / 7% 1-propanol (percent v/v is a "
                "CONVENTION -- the paper writes neither v/v nor w/v) and 1 M NaCl / 5 mM "
                "H2O2 -> SmallMoleculePerturbation (typed Compound); 37 C heat -> raised "
                "Environment.temperature (no perturbation, M2); media = the SHARED "
                "media.YPD, whose three components the paper independently restates; "
                "assay_type=spot_dilution; n_samples=3 ('performed in triplicate'; "
                "biological vs technical is not stated, and sample_unit="
                "biological_replicate is the independent-experiment reading). Gene tokens "
                "go through the SHARED resolve_gene_name and AMBIGUOUS is a hard stop: "
                "PPA1 -> YHR026W (VMA16) and FEN1 -> YCR034W (ELO2) are adjudicated by "
                "source evidence, never first-matched"
            ),
            page=(
                "J Appl Genet 2009 50(3):301-310 (doi:10.1007/BF03195688; PMC2747848); "
                "paper.pdf sha256=01b945443c0ce41642c76fd737e12b4c31cacb5f384049a5c0a7e4bf9e1eb5a1; "
                "paper.md sha256=d0f3885d1f5027fc29beab7a4327ff377d2bc9c42dd5b87f580049eeda4223b2"
            ),
        ),
    },
    "env_chemgen_smith2006": {
        "root": "data/torchcell/env_chemgen_smith2006",
        # 4770 released strains x 3 conditions = 14,310 ordinal records, every one
        # stored under its released name (#1045): the 472 strains flagged NG/LG/NG-CONT
        # on the YEPD growth control are stored with the flag carried in the ledger, and
        # the 49 names the current annotation renames or lacks keep their released name.
        "expected_count": 14310,
        # matalpha haploid single-deletion set (BY4742): no constant background.
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/smithExpressionFunctionalProfiling2006/"
                "data/msb4100051-s1.xls (raw mirror; Supplementary Table 1, retrieved as "
                "one member of the Europe PMC REST supplementaryFiles zip for PMC1681483. "
                "That endpoint re-zips per request, so the CONTAINER hash is not stable; the "
                "record calls retrieve.zip_member with container_sha256=None and pins "
                "the MEMBER hash, which a re-run of the stored record reproduced on "
                "2026-09-13)"
            ),
            citation_key="smithExpressionFunctionalProfiling2006",
            sha256="7048663ffa4890478724e6e371f434baccc7160e6d8250df9a777a26c6b283a4",
            method=(
                "Supplementary Table 1 (.xls, header row 23) per-strain ordinal scores for "
                "the fatty-acid clear-zone screen; one record per (deletion strain x "
                "condition). Clear zone on oleate (YPBO) and myristate (YPBM) scored "
                "4=larger/3=wild type/2=less/1=small-or-absent (assay_type=halo_zone); "
                "growth on acetate (YPBA) scored 3=wild-type/2=moderate/1=little-no with "
                "an undocumented 2.5 kept verbatim (assay_type=colony_size_array). "
                "measurement_type=ordinal: the 1-4 score is stored verbatim on "
                "environment_response, `category` is the shared ResponseCategory call "
                "(4->enhanced, 3->no_change, 2->reduced, 1->severely_reduced on the clear "
                "zone; 3->no_change, 2.5->mildly_reduced, 2->reduced, 1->severely_reduced "
                "on acetate) and `category_label` keeps the screen's own word. Media = the "
                "SHARED media.YPBO / YPBM / YPBA objects, whose typed components carry the "
                "published recipe INCLUDING the fatty acid or acetate as the medium's "
                "carbon_source; the experimental edit is therefore "
                "EnvironmentPhysicalPerturbation(factor=carbon_source, agent=<Compound>, "
                "magnitude=<percent w/v>), the convention condition-SGA uses for galactose, "
                "NOT a SmallMoleculePerturbation (none of the three is a stress on top of a "
                "complete medium; each IS the plate's sole carbon source). 30 C, aerobic, "
                "duration_hours=72.0 -- the source gives a RANGE ('Plates were incubated "
                "for 3-4 days at 30 C') with no companion statistic to back-solve, so the "
                "CLAUDE.md rule takes the CONSERVATIVE lower end rather than the previous "
                "build's unmarked 84.0 h midpoint. n_samples=3 sample_unit="
                "biological_replicate ('Colonies were replicated in triplicate onto "
                "acetate, oleate or myristate agar omnitrays'; the quadruplicate YEPD "
                "pinning is within-plate technical replication and is NOT counted). "
                "Reference = parental BY4742, category no_change / label 'wild_type', no "
                "numeric baseline (the 1-4 scale is an absolute visual ordinal, so the WT "
                "value on it is 3 and asserting 0 would be false). Common names come from "
                "the GENOME's standard name for the resolved ORF via the shared "
                "resolve_gene_name, not the 2005-era Standard Name column (51 of those "
                "resolved to a different gene). Systematic names -> current R64 with "
                "collision-aware alias resolution"
            ),
            page=(
                "Mol Syst Biol 2006 2:2006.0009 (doi:10.1038/msb4100051; PMID 16738555; "
                "PMC1681483); msb4100051-s1.xls "
                "sha256=7048663ffa4890478724e6e371f434baccc7160e6d8250df9a777a26c6b283a4; "
                "paper.md sha256=eb5ab21b842365e2138528bbce936bd68134dd97ee99eb9a58502c25ca2948c6"
            ),
        ),
    },
    "crispr_magic_lian2019": {
        "root": "data/torchcell/crispr_magic_lian2019",
        # 798,912 (guide x round x biological replicate) records of 904,437 cells, one
        # per released replicate (#1177; 266,304 when the loader stored the mean over the
        # three replicates). Rounds are iterative in accumulating backgrounds (R1 bAID /
        # R2 +SIZ1i / R3 +SIZ1i+NAT1a), so the background is NOT constant across the
        # dataset and belongs in the genotype signature -> background_genes stays empty.
        "expected_count": 798912,
        "background_genes": frozenset(),
        # 266,304 records: the eager path materializes them all (~25 min wall clock).
        "stream": True,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/lianMultifunctionalGenomewideCRISPR2019/"
                "data/guide_enrichment_replicates.tsv (DERIVED from NCBI SRA PRJNA504483 by "
                "the versioned pipeline in experiments/016-lian-magic-reprocess/, with a "
                "ProcessingRecord naming its inputs) + si/si_data/"
                "41467_2019_13621_MOESM5_ESM.xlsx (Supplementary Data 3, the CRISPRd design "
                "library; springer_esm retrieval re-verified 2026-09-12)"
            ),
            citation_key="lianMultifunctionalGenomewideCRISPR2019",
            sha256="46eaf7957ef410395177acf842ed0d36c12fd7c7f20ac5f5b2ee7dfd47d698ab",
            method=(
                "The furfural per-guide enrichment is NOT a released supplement; it is "
                "reprocessed from raw reads (SRA PRJNA504483): barcode = read[27:70] (43bp "
                "activation) | read[27:71] (44bp interference/deletion), forward, "
                "exact-match to the 100,493-guide Supplementary Data 4 reference (sha256 "
                "4e3f225a...); CPM(+1)/library; per round per replicate log2(furfural-after "
                "/ untreated-before). Validated "
                "vs the paper's hits (PDR1i round-3 rank 1, SLX5i round-1 rank 1, SAP30d "
                "round-1 rank 2). ONE RECORD PER BIOLOGICAL REPLICATE (#1177): the authors "
                "define the enrichment per replicate ('five-fold enrichment (normalized no. "
                "of guide in the furfural stressed library/normalized no. of guide in the "
                "untreated library) for each replicate'), and the pipeline now emits the "
                "three per-replicate log2 values instead of their mean and SD "
                "(replicate_enrichment.py; the mean and sample SD over the emitted columns "
                "reproduce the previous build's stored numbers to 1.3e-15, asserted at "
                "1e-9). n_samples=1, sample_unit=biological_replicate, no dispersion (typed "
                "not_applicable_single_measurement gaps on both uncertainty fields and the "
                "derived SE), replicate_id = the authors' own SRA library pair for that "
                "replicate (Ff1a/Ff1b ... 3Ff3a/3Ff3b, from the mirrored run report "
                "data/sra_runinfo_PRJNA504483.csv). Per (guide x round x replicate): "
                "genotype = the library "
                "member as a CrisprActivation/Interference/Deletion perturbation (target "
                "gene + guide spacer + orthogonal effector dLbCas12a-VP / dSpCas9-RD1152 / "
                "SaCas9) PLUS the round's integrated background (SIZ1 interference r2/r3, "
                "NAT1 activation r3, guide unspecified). For CRISPRd the 121 nt design "
                "cassette is SPLIT: the last 21 nt is the SaCas9 spacer on "
                "crispr.guide_sequence and the leading 100 nt is the HR donor on "
                "donor_sequence. The boundary is MEASURED against S288C, not assumed: the "
                "two 50 nt donor arms flank a gap of exactly 28 bp in 193/193 resolvable "
                "sampled designs (matching 'the deletion of 28 bp nucleotides'), the last "
                "21 nt starts at that gap, and for all 24,706 non-control designs it sits "
                "in the genome with a canonical SaCas9 NNGRRT PAM immediately 3' (0 "
                "exceptions). The previous build stored the 44 nt amplicon BARCODE (donor "
                "sequence) as the spacer on 62,793 records. The split is read from the "
                "PUBLISHED Supplementary Data 3, whose Sequence column is element-for-"
                "element identical to the archived lab design file and whose first 44 nt "
                "reproduce the enrichment table's d barcode for all 24,806 rows -- the "
                "positional join the loader asserts at build time. Environment = furfural "
                "(5/10/15 mM by round) as a SmallMoleculePerturbation on the SHARED "
                "media.SED_URA_G418 object, 30 C, aerobic, assay_type="
                "pooled_competitive_growth_barcode; duration_hours AND duration_generations "
                "are typed ProvenanceGaps (harvested at mid-log, neither reported). The "
                "medium is SED-URA/G418, CORRECTED from the previous build's SED/G418, "
                "which is the medium for the integrated validation strains in the same "
                "paragraph and lacks the uracil dropout selecting the guide plasmid. "
                "Phenotype = log2_ratio, one replicate's value verbatim; "
                "reference = no-enrichment baseline (log2FC 0) in the bAID host, the one "
                "AGGREGATE this dataset states (n_samples=3, replicate_id=None; kept as "
                "the reference strain: pAID6's integration locus is never stated, so its "
                "three Cas cassettes cannot be sourced as gene-keyed additions, and the "
                "effectors ride on CrisprConstruct.effector instead). Common names from the "
                "genome's standard name via the shared resolve_gene_name. Dropped: 300 "
                "controls, 16 source-corrupted names, 2,670 unresolved-gene guides, 78,489 "
                "undetected guide-round-replicates and 162 self-background records (the "
                "mean build's 26,169 and 48 guide-rounds x3, with six guide-rounds moving "
                "from the value rule to the background rule because the round-scoped "
                "background test now runs first). The 954 records in "
                "150 groups where two CRISPRd designs share a gene AND a 21 nt spacer "
                "(multicopy loci, differing only in their donor arms) are KEPT: "
                "donor_sequence is what tells those strains apart"
            ),
            page=(
                "Nat Commun 2019 10:5794 (doi:10.1038/s41467-019-13621-4; PMID 31857575); "
                "guide_enrichment_replicates.tsv "
                "sha256=46eaf7957ef410395177acf842ed0d36c12fd7c7f20ac5f5b2ee7dfd47d698ab "
                "(its mean-and-SD ancestor guide_enrichment_final.tsv "
                "sha256=f9af849f97a2d460c3a6d628308491ec3966c6cc2a7f6cad130848d2bad32647); "
                "Supplementary Data 3 "
                "sha256=737074a76b9eee2dc015be8b17e29b4fbe65c8be5565e6fcbe71505dca4109e2; "
                "paper.md sha256=63fe2b7101fc48feb297f9e34b83d108b74f03f28bbc280e08c7219bc975086c"
            ),
        ),
    },
    "crispri_mormino2022": {
        "root": "data/torchcell/crispri_mormino2022",
        # 12 individually-isolated CRISPRi strains (Table 1), one categorical
        # acetic-acid biosensor call each. No record is dropped.
        "expected_count": 12,
        # The pMM4_14L biosensor cassette (two GeneAdditionPerturbations integrated at HO)
        # is in EVERY strain and in the comparator, so it is a constant background: it
        # must be excluded from the L1 strain identity and from the L4 gene rules, which
        # a heterologous cassette cannot satisfy by construction.
        "background_genes": frozenset({"BM3R1-HAA1-mTurquoise2", "sfpHluorin"}),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/morminoIdentificationAceticAcid2022/paper.pdf "
                "(raw mirror; BMC counter URL, direct_url, re-verified 2026-09-12) + "
                "paper.md (the sha256-pinned OCR whose machine-readable Table 1 the build "
                "audits every stored row against). No SI data file was released"
            ),
            citation_key="morminoIdentificationAceticAcid2022",
            sha256="388f8e922b0b94fba3a41965035eeee0f6180a110869073a426df96b5e63746a",
            method=(
                "Table 1 'Properties of isolated strains' (12 rows), a module literal whose "
                "every row is CHECKED verbatim against the OCR'd HTML table in paper.md "
                "(sha256 f5d38e48...) before any record is written. Each strain = one "
                "CrisprInterferencePerturbation (target gene, effector dCas9-Mxi1, "
                "n_guides=1, guide_sequence=None -- Mormino releases no per-strain spacer, "
                "the guides live upstream in the Smith 2017 BY4742-derived library) PLUS "
                "the constant pMM4_14L biosensor cassette as two GeneAdditionPerturbations "
                "integrated at the HO locus ('was integrated into the HO locus of the "
                "CRISPRi library strains'). Environment = the SHARED media.SC object "
                "(CORRECTED from the previous build's 'SD, pH 3.5': the paper says "
                "synthetic complete, and SC's own 0.77 g/L CSM / 6.9 g/L YNB w/o AA / 20 "
                "g/L glucose are sourced from THIS paper) carrying three typed edits -- "
                "acetic acid 50 mM (NaOH-titrated to the medium pH), anhydrotetracycline 2 "
                "ug/mL with a DMSO Solvent (the CRISPRi inducer, absent from the previous "
                "build although released), and pH 3.5 as EnvironmentPhysicalPerturbation"
                "(factor=ph) -- at 30 C, aerobic. Phenotype = measurement_type=categorical, "
                "assay_type=biosensor_readout: Table 1's '+' (reporter expression 30% "
                "higher than the CBL) -> ResponseCategory.enhanced, '=' (similar) -> "
                "no_change, with category_label keeping the source symbol. n_samples=2 "
                "sample_unit=biological_replicate ('Screening of the pooled and single cell "
                "cultures sorted by FACS was performed in two biological replicates'). "
                "Reference = the CBL pool (no_change / '='), CORRECTED from the previous "
                "build's CC23 control strain: Table 1's own footnote says '*Reporter "
                "expression 30% higher (+) or similar (=) compared to the CBL', and CC23 is "
                "the comparator for the Growth column and the separate 150 mM experiments. "
                "The Growth and essentiality columns and the figure-only FI / sfpHluorin / "
                "growth values are NOT ingested. 12 targets resolve to current R64 genes"
            ),
            page=(
                "Microb Cell Fact 2022 21:214 (doi:10.1186/s12934-022-01938-7; PMID "
                "36284296; PMC9571444), Table 1; paper.pdf "
                "sha256=388f8e922b0b94fba3a41965035eeee0f6180a110869073a426df96b5e63746a; "
                "paper.md sha256=f5d38e486148527bfba9dc9e40a9eb06ba051766aeca3e8ff67663551bf043c3"
            ),
        ),
    },
    "env_chemgen_costanzo2021": {
        "root": "data/torchcell/env_chemgen_costanzo2021",
        # 4429 released strains x 14 conditions - 366 blank cells = 61,640 (#1045: the
        # 15 strains the annotation retired or does not call a gene are stored).
        "expected_count": 61640,
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/costanzoEnvironmentalRobustnessGlobal2021/"
                "data/Costanzo et al_Data File S1_Conditions_Strains_Fitness.xlsx "
                "(raw mirror; Science SI is HTTP 403 behind a Cloudflare challenge, so "
                "the file is manual-once -> deposited); Methods sourced from the library "
                "mirror's paper.md"
            ),
            citation_key="costanzoEnvironmentalRobustnessGlobal2021",
            sha256="f6c313de416ce8cc6ae87e2020b4389bd4adeb07cdb6a438aecaf1e45e6228ad",
            method=(
                "condition-SGA single-mutant fitness: DIFFERENTIAL mutant fitness = "
                "normalized colony-size fitness in a test condition minus the matched "
                "reference condition ('To obtain condition-specific fitness estimates, we "
                "computed the difference in colony size measured in a particular test "
                "condition versus the matched reference condition for each mutant.'); "
                "measurement_type=differential_fitness, assay_type=colony_size_array, "
                "n_samples=3 sample_unit=screen ('an average of three replicate control "
                "screens conducted per each of 14 test conditions as well as the reference "
                "condition at 26 C'). 26 C is a DERIVATION, not a quote: the clause closes "
                "a list ending with the reference condition, and 26.0 is applied to all 15 "
                "conditions because one screen's three array copies share an incubator "
                "('every double-mutant array generated from a singlequery SGA screen was "
                "copied three times') and the TS array needs a permissive temperature. "
                "Media = the SHARED media.SGA_DM_SELECTION (identical to served Costanzo "
                "2016), except the galactose condition, which is the derived "
                "media.SGA_DM_SELECTION_GALACTOSE with NO perturbation ('an alternative "
                "carbon source' = replacement); the other 13 conditions are "
                "SmallMoleculePerturbations. Environment.duration_hours is a typed "
                "ProvenanceGap (the source's reference sheet splits 3-day vs 5-day "
                "incubation; the differential's choice is in the un-mirrored SI). ORFs are "
                "resolved with the SHARED SCerevisiaeGenome.resolve_gene_name: CURRENT "
                "(4396) + RENAMED (18) kept under the current systematic name, "
                "NON_GENE_FEATURE (12 ORFs, 168 cells) and RETIRED (3 ORFs, 42 cells) "
                "dropped -- 4414 strains x 14 conditions minus empty cells = 61,430"
            ),
            page=(
                "Science 2021 372(6542):eabf8424 (doi:10.1126/science.abf8424; PMID "
                "33958448; PMC9132594); Data File S1 sheet 'Diff. Mutant fitness_Conditions'; "
                "S1 sha256=f6c313de416ce8cc6ae87e2020b4389bd4adeb07cdb6a438aecaf1e45e6228ad; "
                "paper.md sha256=ba22973ed0c53c00c37bcfb9f659d3b0373c451a3f7633158afae274035559fb. "
                "Three deposited concentrations are recorded verbatim and FLAGGED as SI unit "
                "anomalies (bortezomib '1300 mM'; actinomycin D '20 mM'; geldanamycin '10 mM'), "
                "and two bare fractions are read as percent (galactose '0.02' -> 2% w/v; MMS "
                "'0.0001' -> 0.01% v/v); each reading lives in its SourcedValue note, not in "
                "the phenotype's units string"
            ),
        ),
    },
    "env_chemgen_hillenmeyer2008_het": {
        "root": "data/torchcell/env_chemgen_hillenmeyer2008_het",
        # one record per (strain row, environment, control set); every ORF row stored
        # as released (2026.10.12); the one array rule left is the '37c, 45c' heat-shock
        # cycle (needs schema); counted through the loader's own functions
        # (parse_columns, read_matrix_rows, count_records); rules + counts in preprocess/.
        # 2026.10.15: 12 code-only compounds (110,449 records) held out under
        # UNIDENTIFIED_COMPOUND_RULE, measured by the job 5084 dev rebuild.
        # 2026.11.24 (#1178/#1175): one record per (strain row, ARRAY) value cell, no
        # longer the mean over a group's arrays: 2,963,683 -> 4,094,099.
        "expected_count": 4094099,
        "background_genes": frozenset(),
        "stream": True,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/hillenmeyerChemicalGenomicPortrait2008/data/het.ratio_result_nm.pub "
                "(raw mirror with manifest.json; Wayback capture 20151207003548 of the "
                "chemogenomics.stanford.edu FitDb download, re-retrieved bit-identically 2026-09-12)"
            ),
            citation_key="hillenmeyerChemicalGenomicPortrait2008",
            sha256="c0ddefaeb44c9760481dc443d1c2e82570bad4eb1a5458acd74b169bec47cb44",
            method="genome-scale HIP fitness-defect log2_ratio = log2(mean control intensity / treatment intensity), up+down tag mean; positive = fitness defect. HET = HeterozygousDeletionPerturbation (kanMX4, Giaever 2014; construction batch, pool, barcodes gapped; replaced_allele gapped at the BY marker loci), incl. essential genes. One record per (constructed STRAIN = matrix row ORF:batch, ARRAY; 2026.11.24, n_samples 1, replicate_id = the array filename, never a mean over arrays), grouped by environment and CONTROL SET: the SOM defines the score against a matched no-drug control set (same pool, generation count and scanner), so the control-set id is stored on phenotype.screen_id and one reference is emitted per control set with that set's control-array count as n_samples; rows of one ORF are different constructions and are never averaged. Reference genome StrainReferenceGenome BY4743 (named by the hom.txt key file; alleles, mating type and parents pending Brachmann 1998 / Giaever 2002). Every source ORF is stored as the release spells it (2026.10.12; no genome lookup, no ConstructedOrf). Every array's header is cross-checked against its key file: pH conflicts serve the header (Table S1 lists only pH7.5/8), the 18 hom 'minimal media' arrays the key calls 'synthetic complete for BY4743' are served on SC, compound-name conflicts are served under the header (both strings in key_header_checks.json). Conditions per SOM Table S1: temperature on Environment.temperature; pH; nutrient drop-outs as DERIVED SC media (partial levels checked against the release); minimal media as SD with a typed auxotroph-supplement gap; '<compound> irradiated' as compound + radiation; cond2 appended in every branch; base medium YPD_LIQUID; compounds carry a typed vehicle gap. CultureEnvironment: duration_generations = magnitude, pre_culture from the SIGN (negative frozen_stock, positive YPD log phase to OD600 2.0, ~10 generations), culture_format and temperature gapped (Pierce 2006). Molar doses canonicalized exactly (Decimal). STORED AS RELEASED (2026.10.12): compounds with no structure identifier carry the typed inchikey gap, 0gen arrays carry duration 0 with a pre_culture gap, the YDL227C:ctrl_* rows are stored with their batch token, retired and non-gene ORFs are stored verbatim. DROPPED: the one '37c, 45c' heat-shock array (needs schema)",
            page=(
                "Science 2008 320:362 (doi:10.1126/science.1150021); SOM Table S1; raw mirror "
                "manifest.json pinning every file; het.ratio_result_nm.pub sha256=c0ddefaeb44c9760481dc443d1c2e82570bad4eb1a5458acd74b169bec47cb44"
            ),
        ),
    },
    "env_chemgen_hillenmeyer2008_hom": {
        "root": "data/torchcell/env_chemgen_hillenmeyer2008_hom",
        # one record per (strain row, environment, control set); every ORF row stored
        # as released (2026.10.12) except the SOM-withdrawn homozygous PDR5 row; the
        # two unnamed-agent arrays need schema; counted through the loader's own
        # functions; rules + counts in preprocess/. 2026.10.15: 10 code-only compounds
        # (45,760 records) held out under UNIDENTIFIED_COMPOUND_RULE, measured by the job
        # 5085 dev rebuild. 2026.11.24 (#1178/#1175): one record per (strain row,
        # ARRAY) value cell: 1,182,916 -> 1,750,292.
        "expected_count": 1750292,
        "background_genes": frozenset(),
        "stream": True,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/hillenmeyerChemicalGenomicPortrait2008/data/hom.z_result_nm.pub "
                "(raw mirror with manifest.json; Wayback capture 20151207003024 of the "
                "chemogenomics.stanford.edu FitDb download, re-retrieved bit-identically 2026-09-12)"
            ),
            citation_key="hillenmeyerChemicalGenomicPortrait2008",
            sha256="0b7d5e4dad0e5b4336b1dac97fb32ef14d7d0bf9f5d1b0d5ddb382c393362b71",
            method="genome-scale HOP fitness-defect z_score = (mean control - treatment)/SD control; positive = fitness defect. HOM = BarcodedKanMxDeletionPerturbation (kanMX4; construction batch, pool; barcodes gapped; constructed_orf gapped at the BY marker loci). One record per (constructed STRAIN = matrix row ORF:batch, ARRAY; 2026.11.24, n_samples 1, replicate_id = the array filename, never a mean over arrays), grouped by environment and CONTROL SET: the SOM defines the score against a matched no-drug control set (same pool, generation count and scanner), so the control-set id is stored on phenotype.screen_id and one reference is emitted per control set with that set's control-array count as n_samples; rows of one ORF are different constructions and are never averaged. Reference genome StrainReferenceGenome BY4743 (named by the hom.txt key file; alleles, mating type and parents pending Brachmann 1998 / Giaever 2002). Every source ORF is stored as the release spells it (2026.10.12; no genome lookup, no ConstructedOrf). Every array's header is cross-checked against its key file: pH conflicts serve the header (Table S1 lists only pH7.5/8), the 18 hom 'minimal media' arrays the key calls 'synthetic complete for BY4743' are served on SC, compound-name conflicts are served under the header (both strings in key_header_checks.json). Conditions per SOM Table S1: temperature on Environment.temperature; pH; nutrient drop-outs as DERIVED SC media (partial levels checked against the release); minimal media as SD with a typed auxotroph-supplement gap; '<compound> irradiated' as compound + radiation; cond2 appended in every branch; base medium YPD_LIQUID; compounds carry a typed vehicle gap. CultureEnvironment: duration_generations = magnitude, pre_culture from the SIGN (negative frozen_stock, positive YPD log phase to OD600 2.0, ~10 generations), culture_format and temperature gapped (Pierce 2006). Molar doses canonicalized exactly (Decimal). STORED AS RELEASED (2026.10.12): compounds with no structure identifier carry the typed inchikey gap, 0gen arrays carry duration 0 with a pre_culture gap, the YDL227C:ctrl_* rows are stored with their batch token, retired and non-gene ORFs are stored verbatim. DROPPED: hom PDR5 YOR153W:chr15_2 (the SOM: wrong gene deleted, an author withdrawal) and the two 'minimal media:400:um' arrays whose agent is named nowhere (needs schema)",
            page=(
                "Science 2008 320:362 (doi:10.1126/science.1150021); SOM Table S1; raw mirror "
                "manifest.json pinning every file; hom.z_result_nm.pub sha256=0b7d5e4dad0e5b4336b1dac97fb32ef14d7d0bf9f5d1b0d5ddb382c393362b71"
            ),
        ),
    },
    "env_chemgen_parsons2006": {
        "root": "data/torchcell/env_chemgen_parsons2006",
        # Table S7's 4,111 strains x 82 conditions = 337,102 cells minus the 7,848
        # released blanks (#1045), minus the 28,420 ratios of the 7 crude extracts known
        # only by a collection code, held out under UNIDENTIFIED_COMPOUND_RULE
        # (2026.10.16, constitution principle 2; raw-mirror census with the loader's own
        # parser). Each strain under its released ORF (no genome lookup); agelasine E and
        # stichloroside are named and stay stored with a typed inchikey gap. Counts:
        # preprocess/dropped_records.json.
        "expected_count": 300834,
        "background_genes": frozenset(),
        "stream": True,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/parsonsExploringModeofActionBioactive2006/"
                "data/mmc8.xls (Table S7) + mmc5.xls (Table S4) + mmc2.xls (Table S1) "
                "+ mmc3.xls (Table S2) (raw mirror with manifest.json; Elsevier "
                "supplementary objects of PII S0092867406009068)"
            ),
            citation_key="parsonsExploringModeofActionBioactive2006",
            sha256="564e94c963424687edc24ed23b6e3c6882b70c246a2524057cf1dc5f393c848f",
            method=(
                "released Table S7 log2(control / treated) barcode-array ratio per "
                "(Research Genetics MATa haploid deletion x condition), stored AS "
                "RELEASED (positive = depleted under treatment, i.e. sensitive; the "
                "Hillenmeyer HET orientation, opposite to Vanacloig), the up/down-tag "
                "mean of two fluor-reversed chips (n_samples 2, technical_replicate); "
                "environment_response_p_value = 10^-x of the same Table S4 cell (a "
                "modified t test against the strain's other conditions, capped at "
                "-log10 p 300). Environment: liquid YPD (SC for sulfometuron methyl and "
                "brefeldin A, SC - L-lysine for thialysine), 30 C shaken, OD600 0.025 "
                "from the frozen pool, 14 h + 24 h with fresh compound; one "
                "SmallMoleculePerturbation per condition, identity from the Table S1 "
                "CAS number, dose from Table S1 (pM restated as nM exactly; MMS a "
                "basis-free percent), Methods vehicle at the 1% of the solvent control. "
                "Genotype: BarcodedKanMxDeletionPerturbation (kanMX4, barcodes gapped), "
                "each strain under its released Table S7 ORF, no genome lookup. "
                "Reference per medium: the solvent-control pool, log2 ratio 0, on a "
                "BY4741 StrainReferenceGenome (alleles quoted from the SI strain table; "
                "that the pool is BY4741 gapped pending Giaever 2002). No record for a "
                "released blank; a compound with no structure identifier is stored "
                "with a typed inchikey gap (#1045). Table "
                "S4's 121 extra strains are Table S2's multidrug-sensitive set, released "
                "without ratios"
            ),
            page=(
                "Cell 2006 126:611 (doi:10.1016/j.cell.2006.06.040); Supplemental "
                "Experimental Procedures si/si1.md "
                "sha256=36fa1487de02e743eea74d6841d6de46a7fa4b411757eaf6598ee526900f854a; "
                "paper.md sha256=dfc222acef11c4d66807946cb36f8e99f73de5d3af2715967674bc029193c886"
            ),
        ),
    },
    "env_chemgen_yoshikawa2009": {
        "root": "data/torchcell/env_chemgen_yoshikawa2009",
        # Table S1's 4,729 strains x its 4 conditions (the 5% ethanol columns included)
        # x 2 cultures: every released cell, each strain under its released ORF (#1045).
        # Accounting: preprocess/dropped_records.json.
        "expected_count": 37832,
        "background_genes": frozenset(),
        # An ABSOLUTE readout (#776): the reference is the standard strain's own Table 1
        # rate (the nonstress row for the 5% ethanol columns, which Table 1 lacks), and
        # the nonstress condition is a measured base condition, one record per strain
        # and culture (4,729 x 2).
        "reference_centered": False,
        "expected_unperturbed": 9458,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/yoshikawaComprehensivePhenotypicAnalysis2009/"
                "si/FYR_456_sm_tableS1.xls (raw mirror with manifest.json; the "
                "publisher's Table S1, a manual browser download; YeastPhenome's "
                "cell-identical .xlsx deposited beside it as the cross-check)"
            ),
            citation_key="yoshikawaComprehensivePhenotypicAnalysis2009",
            sha256="1861ba647e382f28a39041b2b590276ad30e67ef334b0d8be968415f56d9f759",
            method=(
                "released Table S1 normalized specific growth rate (1/h) of ONE culture "
                "per record (replicate_id '1st experiment' / '2nd experiment', "
                "n_samples 1, biological_replicate), measurement_type growth_rate, "
                "assay liquid_od_growth, with the strain's both-cultures call "
                "(0: sensitive, 1: no-change, 2: tolerant) as category. Static 96-well "
                "YPD at 30 C from a 24 h pre-culture; at 4 h 25 uL of water "
                "(nonstress, no perturbation), 40% (v/v) ethanol (8% v/v) or 5 M NaCl "
                "(1 M) as a SmallMoleculePerturbation; the released 5% ethanol columns "
                "as ethanol 5 (basis-free percent) with a typed duration gap. Reference "
                "per condition: the standard strain (BY4742 his3 deletion) in that "
                "condition (nonstress for 5% ethanol, which Table 1 lacks), Table 1's "
                "average rate with its SD (sample_sd, n 720 wells), on a BY4742 "
                "StrainReferenceGenome whose provenance is gapped (strains derive from "
                "BY4742 or BY4739, unreleased per strain). Genotype: "
                "BarcodedKanMxDeletionPerturbation (Open Biosystems, kanMX4, barcodes "
                "gapped), each strain under its released ORF and name cell, no genome "
                "lookup (#1045). Nothing refused"
            ),
            page=(
                "FEMS Yeast Res 2009 9:32 (doi:10.1111/j.1567-1364.2008.00456.x); "
                "paper.md sha256="
                "6552adf5b44fabc293ff1980069b67c9a6598a0d60c98e90c8ce424c5120f7fa"
            ),
        ),
    },
    "butanol_library_enrichment_reyes2011": {
        "root": "data/torchcell/butanol_library_enrichment_reyes2011",
        # GEO GSE26223: 16 sample tables x 4,062 probes = 64,992 cells, 1,276 of them
        # empty (no value released for that probe on that array), so 63,716 records.
        "expected_count": 63716,
        # The four control transfers (8 arrays, 32,166 released cells) carry no
        # n-butanol: a measured no-challenge arm of the release, stored as released.
        "expected_unperturbed": 32166,
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/reyesGenomicLibraryScreens2011/geo/"
                "GSE26223_family.soft.gz (raw mirror; GEO series GSE26223, platform "
                "GPL8984)"
            ),
            citation_key="reyesGenomicLibraryScreens2011",
            sha256="b8702b543d961005dd9f7097dc4db297c6810f4d3daa6f59f53de8cb92a001be",
            method=(
                "One EnvironmentResponseExperiment per released numeric cell of the 16 "
                "GSE26223 sample tables: the 'normalized log2 ratio (Cy3/Cy5) "
                "representing sample/reference', plasmid DNA of the pooled 2-3 kb "
                "BW25113 genomic library after an enrichment step over plasmid DNA of "
                "the unchallenged library, per array probe (measurement_type="
                "log2_ratio). Each array is its own record (replicate_id = the GEO "
                "sample title, screen_id = the enrichment step); no dispersion is "
                "released. Genotype = BW25113 with one GeneAdditionPerturbation "
                "(episomal_replicon, pSMART-LC Kan, is_heterologous=False) keyed by the "
                "platform's ORF column verbatim (3,551 b-numbers and 511 CFT073, "
                "EDL933 and Sakai identifiers); placement is a typed gap. Environment "
                "= M9 minimal medium with 5 g/L glucose; a challenge step carries "
                "n-butanol at 0.5, 0.9, 1.3 or 1.7 percent v/v as a "
                "SmallMoleculePerturbation and a control step carries none; the "
                "enrichment temperature is a typed gap. Reference = the unchallenged "
                "library, log2 ratio 0 by the definition of the released value"
            ),
            page=(
                "PLoS ONE 2011 6(3):e17678 (doi:10.1371/journal.pone.0017678); "
                "paper.md "
                "sha256=cf6e6be4ad2acea51657a1d8693bf402eea443e0f594314d64a281a003074647"
            ),
        ),
    },
    "barcode_intensity_kofoed2015": {
        "root": "data/torchcell/barcode_intensity_kofoed2015",
        # Table S4: 1,175 scrapate intensities (600 rows x 2 tags, less the 25 "N/A"
        # cells) plus the 1,183 rows of the 37 C block, one record each. The 34 C,
        # 30 C and 25 C blocks (3 x 1,183 rows) are held out by the loader's ledger.
        "expected_count": 2358,
        # An ABSOLUTE readout: each 37 C record's reference states the same barcode's
        # control intensity, and the 1,175 scrapate records (the pool at time 0) have
        # no control, so their references carry a typed gap on the value.
        "reference_centered": False,
        "expected_gapped_reference": 1175,
        # The 1,183 records of the 37 C block: the block's temperature is the modal
        # temperature of the store, so the rule reads them as its base condition.
        "expected_unperturbed": 1183,
        # Table S4 lists 8 (gene, tag) labels on two rows of the growth block; both
        # rows are stored as released (EXPECTED_REPEATED_LABELS in the loader).
        "expected_duplicated_pairs": 8,
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/kofoedUpdatedCollectionSequence2015/si/"
                "si7.xls (raw mirror; PMC open-data copy "
                "supp_g3.115.019174_TableS4.xls)"
            ),
            citation_key="kofoedUpdatedCollectionSequence2015",
            method=(
                "Supplementary Table S4: normalized barcode microarray signal "
                "intensity of each ts allele's uptag and downtag, measurement_type="
                "barcode_intensity. One record per non-'N/A' array-scrapate cell (no "
                "control, typed gap on the reference value) and one per row of the "
                "37 C pooled-growth block (mean of three experiments with its released "
                "sample SD; the reference is the row's control mean and SD). Genotype = "
                "one released-identifier ts allele, keyed by the released gene label; "
                "the tag (uptag / downtag) is the replicate_id"
            ),
            page="G3 5:1879; Supplementary Table S4",
            sha256="dad1df575d3cd7b12fc7fc8283c71e811d66e78370834a830077407ec4cdf456",
        ),
    },
    "crispr_orf_smorf_guo2018": {
        "root": "data/torchcell/crispr_orf_smorf_guo2018",
        # 622 targeting members x 4 screens (essentiality, heat, HU, fluconazole) of
        # Supplementary Data 3's 660 released rows; the 38 non-targeting rows x 4 screens
        # (152 cells) are held out by name in dropped_records.json.
        "expected_count": 2488,
        "background_genes": frozenset({"cas9"}),
        # The essentiality screen's control arm is a strain LACKING Cas9 in the same
        # medium at the same temperature, so its 622 records carry no environmental edit
        # (the loader's UNPERTURBED_RECORDS declares exactly that count).
        "expected_unperturbed": 622,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/guoHighthroughputCreationFunctional2018/"
                "si/si6.xlsx (Supplementary Data 3, the ORF/smORF 5' deletion library in "
                "four screens)"
            ),
            citation_key="guoHighthroughputCreationFunctional2018",
            sha256="ec8d0041a396992124c77f08ab8cf194fcfd0ac85d1a97013276f9fa813fc5d9",
            method=(
                "One EnvironmentResponseExperiment per released (targeting member, "
                "screen) cell of the four blocks the table releases (Essentiality, Heat, "
                "HU, FLU). measurement_type=log2_ratio, assay_type="
                "pooled_competitive_growth_barcode, environment_response = the released "
                "average log2 fold change over 2 independent library transformations, "
                "environment_response_p_value = the released two-tailed Z-test p-value; "
                "the uncertainty fields and the derived SE are typed "
                "not_reported_by_primary gaps. Genotype = the released SYSTEMATIC name "
                "as a CrisprDeletionPerturbation carrying the SpCas9 construct, the 20 nt "
                "N20 spacer and the 80 nt donor split out of the released 235 nt "
                "guide+donor contig at the Methods' own constant blocks (head 18 + N20 20 "
                "+ sgtail 99 + donor 80 + tail 18, each constant checked on every "
                "contig), PLUS the constant Cas9 + NatMX cassette at HO (typed placement "
                "gap). Environment = media.SC_URA, duration_hours=48, aerobicity a typed "
                "gap: 30 C with no edit for the essentiality screen (its control arm is a "
                "strain lacking Cas9), 37 C for the heat screen, 30 C + hydroxyurea for "
                "the HU screen and 30 C + fluconazole for the FLU screen. The reference "
                "genome is the parent YAC2370, which IS the essentiality screen's "
                "control arm (a strain lacking Cas9). Reference = the "
                "screen's control arm, log2 FC 0."
            ),
            page=(
                "Nat Biotechnol 2018 36:540 (doi:10.1038/nbt.4147); Supplementary Data 3 "
                "sha256=ec8d0041a396992124c77f08ab8cf194fcfd0ac85d1a97013276f9fa813fc5d9; "
                "paper.md "
                "sha256=d64d85ccc3e8a1ad9b30ac0366b73cea5f25356eedcbcce8f5eff962b9709657"
            ),
        ),
    },
    "crispr_sgs1_substitution_guo2018": {
        "root": "data/torchcell/crispr_sgs1_substitution_guo2018",
        # 114 targeting members x 4 hydroxyurea doses (5 / 10 / 20 / 40 mM) of
        # Supplementary Data 2's 132 released rows; the 18 non-targeting control rows x
        # 4 doses (72 cells) are held out by name in dropped_records.json.
        "expected_count": 456,
        "background_genes": frozenset({"cas9"}),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/guoHighthroughputCreationFunctional2018/"
                "si/si5.xlsx (Supplementary Data 2, the Sgs1 amino-acid substitution "
                "library at four hydroxyurea doses)"
            ),
            citation_key="guoHighthroughputCreationFunctional2018",
            sha256="ce51e83d500cdaa0cab65a15499c55526919a632fb6844664811935199955cda",
            method=(
                "One EnvironmentResponseExperiment per released (targeting member, "
                "hydroxyurea dose) cell: the table releases four screen blocks (5, 10, "
                "20 and 40 mM HU) over the same 132 members, and each block's cell is "
                "its own record rather than collapsed. measurement_type=log2_ratio, "
                "assay_type=pooled_competitive_growth_barcode, environment_response = "
                "the released average log2 fold change over 2 independent library "
                "transformations, environment_response_p_value = the released two-tailed "
                "Z-test p-value; the two uncertainty fields and the derived SE are typed "
                "not_reported_by_primary gaps (no per-replicate log2 FC, no dispersion). "
                "Genotype = the released residue-substitution label (Ala_H908 style) as a "
                "ReleasedIdentifierPerturbation (released_kind=sequence_allele, "
                "systematic_gene_name='SGS1') PLUS the constant Cas9 + NatMX cassette at "
                "HO (typed placement gap). Environment = media.SC_URA at 30 C with "
                "hydroxyurea at that block's dose, duration_hours=48, aerobicity a typed "
                "gap. The reference genome is the parent YAC2370 (the Cas9 cassette is an "
                "edit in the genotype). Reference = the untreated arm, log2 FC 0."
            ),
            page=(
                "Nat Biotechnol 2018 36:540 (doi:10.1038/nbt.4147); Supplementary Data 2 "
                "sha256=ce51e83d500cdaa0cab65a15499c55526919a632fb6844664811935199955cda; "
                "paper.md "
                "sha256=d64d85ccc3e8a1ad9b30ac0366b73cea5f25356eedcbcce8f5eff962b9709657"
            ),
        ),
    },
    # Guo 2018 (doi:10.1038/nbt.4147): three pooled guide+donor libraries, one dataset
    # per released supplementary table. Each record is one released (library member,
    # screen) cell: the average log2 fold change of that guide+donor's abundance in the
    # screen arm over its control arm, with the source's two-tailed Z-test p-value. The
    # Cas9 cassette at HO is in every screened strain and in the control arm, so "cas9"
    # is a constant background gene for the L1 identity and the L4 gene rules.
    "crispr_sgs1_tiling_guo2018": {
        "root": "data/torchcell/crispr_sgs1_tiling_guo2018",
        # 237 targeting members of Supplementary Data 1's 381 released rows; the 144
        # non-targeting control rows are held out by name in dropped_records.json (a
        # guide+donor that edits no locus has no identified perturbation to state).
        "expected_count": 237,
        "background_genes": frozenset({"cas9"}),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/guoHighthroughputCreationFunctional2018/"
                "si/si4.xlsx (Supplementary Data 1, the SGS1 tiling deletion library)"
            ),
            citation_key="guoHighthroughputCreationFunctional2018",
            sha256="53c6a638d502fe19193a0d649d7bcd6bd1819b7bce4518b4267f6ced5b8af480",
            method=(
                "One EnvironmentResponseExperiment per released targeting row. "
                "measurement_type=log2_ratio, assay_type="
                "pooled_competitive_growth_barcode, environment_response = the released "
                "average log2 fold change over 2 independent library transformations, "
                "environment_response_p_value = the released two-tailed Z-test p-value. "
                "The release states no per-replicate log2 FC and no dispersion (only "
                "per-replicate READ COUNTS), so the two uncertainty fields and the "
                "derived SE are typed not_reported_by_primary gaps and nothing is "
                "recomputed. Genotype = the released allele label (sgs1delta1_20 style) "
                "as a ReleasedIdentifierPerturbation (released_kind=sequence_allele, "
                "systematic_gene_name='SGS1', the only name the table gives, so no "
                "synonym table keys the record) PLUS the constant Cas9 + NatMX cassette "
                "at HO as a GeneAdditionPerturbation with a typed placement gap (the "
                "AC6218 map is not released). That leaf carries no construct field, so "
                "the released 235 nt guide+donor contig stays in the pinned mirror. "
                "Environment = the shared media.SC_URA object (the URA3 guide+donor "
                "plasmid's dropout) at 30 C with hydroxyurea 40 mM, duration_hours=48, "
                "aerobicity a typed gap (the Methods state no oxygen regime). The reference "
                "genome is the PARENT YAC2370, the strain the Cas9 cassette was "
                "integrated into, never YAC2563, which already carries it. Reference "
                "= the untreated arm, log2 FC 0 by the definition of "
                "the released ratio."
            ),
            page=(
                "Nat Biotechnol 2018 36:540 (doi:10.1038/nbt.4147); Supplementary Data 1 "
                "sha256=53c6a638d502fe19193a0d649d7bcd6bd1819b7bce4518b4267f6ced5b8af480; "
                "paper.md "
                "sha256=d64d85ccc3e8a1ad9b30ac0366b73cea5f25356eedcbcce8f5eff962b9709657"
            ),
        ),
    },
    "barflex_colony_size_douglas2012": {
        "root": "data/torchcell/barflex_colony_size_douglas2012",
        # One record per Table S11 row.
        "expected_count": 422,
        # Galactose plates are the induction, not an environmental edit, so all 422
        # records sit on the base condition; the glucose plates are the reference.
        "expected_unperturbed": 422,
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/douglasFunctionalAnalysisBarcoder2012/si/"
                "si16.xlsx (Table S11; raw mirror, retrieved from the PMC open-data "
                "bucket https://pmc-oa-opendata.s3.amazonaws.com/PMC3464120.1/)"
            ),
            citation_key="douglasFunctionalAnalysisBarcoder2012",
            sha256="9705fcefbe24e89428a10546d42c4282207bbb509c1393c130e58514ec79d011",
            method=(
                "'Difference in mean colony size' of the arrayed FLEX strains, "
                "galactose versus glucose plates (0 at the glucose arm by "
                "construction); n_samples = the smaller of the two 'valid Spots' "
                "counts; the plate recipe is not stated (typed gap on is_synthetic)"
            ),
            page="G3 2:1279-1289 (doi:10.1534/g3.112.003400); Table S11",
        ),
    },
    "barflex_overexpression_douglas2012": {
        "root": "data/torchcell/barflex_overexpression_douglas2012",
        # One record per released log2-ratio cell: Table S10 (4,246) plus two measured
        # columns of each hit list, Tables S14 to S18 (104 + 394 + 270 + 152 + 90). Two
        # Table S17 cells are empty and are not measurements.
        "expected_count": 5256,
        # The galactose culture IS the induction, so a pool grown without MMS carries
        # no environmental edit: every record but the 452 MMS cells (S15 to S18's MMS
        # columns). The glucose culture is the ratio's denominator and the reference.
        "expected_unperturbed": 4804,
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/douglasFunctionalAnalysisBarcoder2012/si/"
                "si15.xlsx (Table S10) and si19.xlsx to si23.xlsx (Tables S14 to "
                "S18); raw mirror, retrieved from the PMC open-data bucket "
                "https://pmc-oa-opendata.s3.amazonaws.com/PMC3464120.1/"
            ),
            citation_key="douglasFunctionalAnalysisBarcoder2012",
            method=(
                "log2 ratio of barcode signal intensity (TAG4 microarray), galactose "
                "over glucose, after 20 generations of pooled growth; one record per "
                "released cell, screen_id = '<table>: <column header>'. Genotype = the "
                "galactose-inducible FLEX plasmid ORF (GeneAdditionPerturbation, "
                "episomal, placement a typed gap) + the Barcoder ho cassette + the "
                "dun1 or ura3 query deletion where the column names one, all under the "
                "released identifiers. Table S10's highlighted rows carry the "
                "'Toxic set in liquid' call. n_samples is a typed gap"
            ),
            page=(
                "G3 2:1279-1289 (doi:10.1534/g3.112.003400); Tables S10 and S14 to "
                "S18; each workbook's sha256 is douglas2012.POOLED_PINS"
            ),
        ),
    },
    "crispri_chemgen_smith2016": {
        "root": "data/torchcell/crispri_chemgen_smith2016",
        # One record per released replicate (#1178, 2026.11.24): 7,053 A records (the
        # 14,463 rows of Additional file 10 minus the 7,410 whose Drug label is a
        # ChemDiv / ChemBridge / TimTec catalog id with no released structure, held out
        # under UNIDENTIFIED_COMPOUND_RULE (2026.10.15, constitution principle 2; job
        # 5083 dev rebuild)) plus 10,654 culture records, one per replicate culture
        # Additional file 6 (7,216 = 451 guides x 8 replicates x 2 arms) and Additional
        # file 7 (3,438) release. L1 strain identity keys on (gene, crispr_interference,
        # guide spacer, library_pool), and the readout units plus replicate_id keep an
        # A record and its replicate's two cultures distinct.
        "expected_count": 17707,
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/smithQuantitativeCRISPRInterference2016/"
                "si/si_data/13059_2016_900_MOESM10_ESM.xlsx (Additional file 10, sheet "
                "'Fitness and Effect Data') + 13059_2016_900_MOESM4_ESM.xlsx (Additional "
                "file 4, sheet 'gRNAs', guide->spacer and target) + "
                "13059_2016_900_MOESM5_ESM.xlsx (Additional file 5, sheet 'Metadata', the "
                "sequenced samples and the ATc dose) + 13059_2016_900_MOESM6_ESM.xlsx "
                "(Additional file 6, sheet 'DMSO_replicate_data') + "
                "13059_2016_900_MOESM7_ESM.xlsx (Additional file 7, sheet "
                "'Fluconazole_replicate_data'); raw mirror, springer_esm retrievals "
                "re-verified 2026-09-12 (files 10, 4) and 2026-11-25 (files 5, 6, 7)"
            ),
            citation_key="smithQuantitativeCRISPRInterference2016",
            sha256="02962e51e492b0505e8595fc1c80fab5fca8a8c8f05e05969dbff18ddff71cd0",
            method=(
                "One EnvironmentResponseExperiment per RELEASED REPLICATE (#1178). An A "
                "record per (pool, guide, drug, concentration) row of Additional file 10, "
                "which is replicate 1 of its condition (proved on every build: its counts "
                "equal Additional files 6 / 7's Rep-1 counts, and Additional file 5's "
                "replicate labels for that sample start at 1), so replicate_id='1'. A "
                "CULTURE record per replicate culture Additional file 6 (eight 1% DMSO "
                "replicates of the gene-tiling pools) and Additional file 7 (three 20 uM "
                "fluconazole replicates, two in the mutant pools) release: "
                "environment_response = that culture's 'Rep-k_<arm>_f_mean' (log2 "
                "median-centred guide count), uncertainty = its 'Rep-k_<arm>_f_var' as "
                "UncertaintyType.variance, replicate_id = k, units = CULTURE_UNITS, and "
                "the +ATc culture's environment carries anhydrotetracycline at the dose "
                "Additional file 5's 'ATC (250ng/ml)' header states (0.25 ug/mL). The "
                "source releases no A for replicates 2-8, so A_k = f(+ATc) - f(-ATc) is "
                "left to model time; the authors' combined statistics are not stored "
                "(measured: Combined_A_mean is the plain mean of the per-replicate A, max "
                "|difference| 0.001, and Combined_A_var their sample variance). Not stored, "
                "named in the ledger: the mutant pools' second 1% DMSO replicate (released "
                "only as read counts) and the gene-tiling pools' 10 nM Rapamycin sample "
                "(no released count, fitness or effect). measurement_type=log2_ratio, "
                "assay_type="
                "pooled_competitive_growth_barcode, environment_response = column 'A' = the "
                "ATc-induced fold change (A_ijk = f_ijk+ - f_ijk-, the difference of log2 "
                "median-centred guide read-count fitness between induced +ATc and uninduced "
                "-ATc cultures in that drug; negative = repression is a growth defect). "
                "Uncertainty = column 'var(A)' stored VERBATIM as UncertaintyType.variance "
                "with n_samples=1: every record is ONE replicate, and var(A) is that "
                "replicate's read-resampling variance, so derive_se divides by 1. "
                "Genotype = CrisprInterferencePerturbation(target ORF, "
                "effector dCas9-Mxi1, guide_sequence = the 18/20 nt Specificity_sequence "
                "spacer joined by guide name from Additional file 4 (sha256 e5eb4e3c...), "
                "library_pool = #Pool; the same spacer in two pools is two independent "
                "pooled measurements). Environment = the SHARED media.SC_URA object (the "
                "paper's SCM-Ura; Smith releases no recipe, so SC_URA's own gaps are the "
                "honest state) + the row's Drug at its released dose as a "
                "SmallMoleculePerturbation (uM/nM; the 1% DMSO vehicle control -> 1.0 "
                "percent_v/v), 30 C, aerobic, duration_generations=20.0 ('approximately 20 "
                "culture doublings') with duration_hours a typed ProvenanceGap. An A record "
                "carries no ATc (it is the contrast between the induced and uninduced "
                "cultures); a culture record states its own induction. No Solvent is "
                "asserted, since 'Drugs were dissolved in DMSO' sits in the "
                "individual-strain section. The ~20%-growth-inhibition dose rule is real (Additional file 8 "
                "ReadMe) but DoseBasis has no IC20 member and adding one is a full-rebuild "
                "trigger, so it is documented not typed. Reference = the readout's own zero "
                "in BY4741: the uninduced -ATc baseline (A=0) for an A record, the pool's "
                "median guide (f=0 by the median centring) for a culture record, each with "
                "replicate_id=None. Common names from the genome's standard name. "
                "20 target ORFs all current R64"
            ),
            page=(
                "Genome Biol 2016 17:45 (doi:10.1186/s13059-016-0900-9); Additional file 10 "
                "'Fitness and Effect Data' "
                "sha256=02962e51e492b0505e8595fc1c80fab5fca8a8c8f05e05969dbff18ddff71cd0; "
                "Additional file 4 'gRNAs' "
                "sha256=e5eb4e3c7856782e36edff5ef55e680cb43fa8e9944bf8e40d7cb7b4f376c1e5; "
                "Additional file 5 'Metadata' "
                "sha256=9477066f538248c18b256ed2fec811bbd5914b2039bd2f78baa41000e70eaf9c; "
                "Additional file 6 'DMSO_replicate_data' "
                "sha256=7f70c60de3702e49caa5142b73b32b2de64ad1cbfd4db47e3a58a76b616ae676; "
                "Additional file 7 'Fluconazole_replicate_data' "
                "sha256=3d26fb3e6e613e21e427abeaa7a8cc6a9053b34d4770ecc185db7900053a592b; "
                "paper.md sha256=346be6968eced82706cffb163a76dfc5adf381e602bd11006fea608436ca7b2f"
            ),
        ),
    },
    # Kochanowski 2017 growth of the reporter cultures (Tables EV3, EV5) and of the
    # metabolomics cultures (Table EV6): an absolute readout, each reference stating
    # its own finite value, and every environment carrying an edit.
    "growth_rate_kochanowski2017": {
        "root": "data/torchcell/growth_rate_kochanowski2017",
        # 26 steady-state + 6 stress + 24 cAMP + 12 Crp carbon-source + 23 metabolomics
        # growth rates + 54 diauxic growth rates + 54 diauxic optical densities = 199.
        "expected_count": 199,
        "reference_centered": False,
        "allowed_measurement_types": frozenset({"growth_rate", "optical_density"}),
        # Table EV3-6 prints the Crp deletion on succinate and glycerol as rate 0, SD 0,
        # "no growth": a real zero, not a pseudocount.
        "zero_dispersion_at_zero_value": True,
        "expected_unperturbed": 0,
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "torchcell-raw/kochanowskiFewRegulatoryMetabolites2017/si/si4.xlsx, si6.xlsx and si7.xlsx (Tables EV3, EV5 and EV6)"
            ),
            citation_key="kochanowskiFewRegulatoryMetabolites2017",
            method=(
                "One EnvironmentResponseExperiment per released growth rate (h^-1) or "
                "blank-corrected OD600 of BW25113: the reporter cultures of Table EV3 "
                "(steady state, stress, cAMP titration, Crp carbon sources), the "
                "diauxic-shift time series of Table EV5 and the metabolomics cultures "
                "of Table EV6; reference = the steady-state M9 glucose growth rate for "
                "a growth rate, the first diauxic time point for an optical density"
            ),
            page="Mol Syst Biol 13:903 Tables EV3, EV5 and EV6",
        ),
    },
    "crispri_depletion_momen_roknabadi2020": {
        "root": "data/torchcell/crispri_depletion_momen_roknabadi2020",
        # One record per released replicate cell of Supplementary Data 5's three score
        # sheets: 85,219 replicate cells (6,618 x 3 + 6,650 x 5 + 6,423 x 5) minus the
        # 3,767 released as the text 'nan' (308 + 1,339 + 2,120). The Stouffer average
        # columns are re-derived, not stored; preprocess/dropped_records.json.
        "expected_count": 81452,
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/"
                "momen-roknabadiInducibleCRISPRInterference2020/si/si8.xls "
                "(Supplementary Data 5, the depletion z scores) + si/si7.csv "
                "(Supplementary Data 4, the arm labels and replicate counts); raw "
                "mirror, pmc_cloud retrieval of "
                "https://pmc-oa-opendata.s3.amazonaws.com/PMC7695836.1/"
                "42003_2020_1452_MOESM8_ESM.xls and _MOESM7_ESM.csv"
            ),
            citation_key="momen-roknabadiInducibleCRISPRInterference2020",
            sha256="cb845a039a8d5415d600e5df04e2e8028cc98f0a85658c5af7ad93d4c998fd6b",
            method=(
                "One StrainEnvironmentResponseExperiment per (score sheet x ORF x "
                "released replicate) of Supplementary Data 5: 'Induced versus "
                "Uninduced' (SC-His+ATc vs SC-His-ATc, 3 replicates), "
                "'Adenine_Arginine_All_gRNAs' and 'Adenine_Arginine_PAM_0_150' "
                "(SC-His-Ade-Arg+ATc vs SC-His+ATc, 5 replicates each; screen_id = the "
                "sheet). Genotype = CrisprInterferencePerturbation (effector "
                "dCas9-Mxi1, guide_sequence and n_guides None: a gene score aggregates "
                "its most effective gRNAs) on the released ORF, stored as released with "
                "no genome lookup. Environment = the shared SC minus L-histidine (and "
                "minus adenine and L-arginine) gelled with 0.35% SeaPrep agarose, ATc "
                "0.25 ug/mL as a SmallMoleculePerturbation; temperature, vessel, "
                "agitation and aerobicity typed ProvenanceGaps. Phenotype = "
                "measurement_type z_score, assay_type "
                "pooled_competitive_growth_barcode, n_samples 1, replicate_id the "
                "released column token. Reference = the comparison's control arm at 0 "
                "on a BY4741 StrainReferenceGenome, n_samples = that arm's Supplementary "
                "Data 4 replicate columns. Not stored: the Stouffer average columns "
                "(re-derived on every build to 1.3e-06), the Non-essential-Genes hit "
                "list (no value), and the 3,767 replicate cells released as the text 'nan'"
            ),
            page=(
                "Commun Biol 2020 3:723 (doi:10.1038/s42003-020-01452-9; PMID 33247197; "
                "PMC7695836); si8.xls "
                "sha256=cb845a039a8d5415d600e5df04e2e8028cc98f0a85658c5af7ad93d4c998fd6b; "
                "si7.csv "
                "sha256=1b01c499fc43423b7fa382c233774db65c7f9bb314e793c5470fb4a980f71b90; "
                "paper.md sha256=b5eb7eca3bfc1fb533c534f9a654a87056684ec58026c4403fd4e90495adc006"
            ),
        ),
    },
    "crispri_guide_fitness_mcglincy2021": {
        "root": "data/torchcell/crispri_guide_fitness_mcglincy2021",
        # One record per released guide RNA row of Table S4 (Additional file 5): its
        # 35,248 data rows minus the two that are not guides, the "Empty" row (the
        # pooled estimate over the 167 no-guide barcodes, which is the reference) and
        # the "bad" row (the pooled estimate over the 20,933 barcodes whose guide
        # carries a cloning or synthesis error, which names no guide and no gene).
        # Accounting: preprocess/build_accounting.json.
        "expected_count": 35246,
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/mcglincyGenomescaleCRISPRInterference2021/"
                "si/si5.txt (Table S4, Additional file 5, the guide-level fitness "
                "estimates) + si/si1.txt (Table S1, Additional file 1, the designed "
                "guide library, read to complete and check Table S4's annotation); raw "
                "mirror with manifest.json, retrieved from the PMC open-access object "
                "store (PMC7986282.1)"
            ),
            citation_key="mcglincyGenomescaleCRISPRInterference2021",
            sha256="7a6b3643f1b9ec17c212cd6d5d1932f8213e56259ec616257f82212edeeed41c",
            method=(
                "One EnvironmentResponseExperiment per released guide RNA row of Table "
                "S4. environment_response = column 'lfcMean' (the guide-level "
                "inverse-variance weighted mean of its barcodes' DESeq2 'gens' "
                "coefficients, the paper's fitness score log2 s), "
                "measurement_type=log2_ratio, "
                "assay_type=pooled_competitive_growth_barcode. Uncertainty = column "
                "'lfcSE' as UncertaintyType.standard_error over n_samples = column 'nbc' "
                "(the barcodes averaged). Genotype = one perturbation per target gene "
                "the release names for the guide (column 'Yorfs'; 1, 2 or 3 genes), all "
                "carrying the same CrisprConstruct (effector dCas9-Mxi1, the 20-nt "
                "spacer of the released 'Oligo', n_guides=1): a target whose released "
                "name has the S288C systematic form is a CrisprInterferencePerturbation, "
                "the 140 with a non-ORF SGD feature name are "
                "ReleasedIdentifierPerturbation(released_kind=crispr_interference). The "
                "3,615 guide rows the release assigns no target gene are stored keyed by "
                "the gene their released guide name names. Table S1 is joined on the "
                "guide id and the build refuses unless every row agrees on TargetLoc, "
                "Oligo, Yorfs and both released offsets. Environment = the paper's "
                "minimal medium at 30 C in a turbidostat + 250 ug/L anhydrotetracycline "
                "(the guide inducer) as a SmallMoleculePerturbation, "
                "duration_generations=11.25. Reference = the release's own 'Empty' row "
                "(the 167 no-guide barcodes) in NIY425"
            ),
            page=(
                "BMC Genomics 2021 22:205 (doi:10.1186/s12864-021-07518-0); Table S4 "
                "(Additional file 5) "
                "sha256=7a6b3643f1b9ec17c212cd6d5d1932f8213e56259ec616257f82212edeeed41c; "
                "Table S1 (Additional file 1) "
                "sha256=85130f3d25a6e37ddeb4918e1c2833b1da40233ae8108687c462022786ccb5c4; "
                "paper.md sha256=fa776c371c851f153e41c3c5f0f5c53ac520b23486059b64086292023bccb28e"
            ),
        ),
    },
    "degron_growth_valenti2025": {
        "root": "data/torchcell/degron_growth_valenti2025",
        # Table S1's three growth-ratio columns: 5,161 (rich) + 5,151 (minimal) +
        # 5,135 (respiration) released numbers; the other 63 cells read "N/A".
        "expected_count": 15447,
        # The ratio's denominator is the same strain on the plate without inducer, so
        # the reference states 1.0, not 0.
        "reference_unit_scaled": True,
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/valentiProteomewideYeastDegron2024/si/"
                "table_s1_library.xlsx (J Cell Biol Table S1, sheet SupTable1)"
            ),
            citation_key="valentiProteomewideYeastDegron2024",
            sha256="c651d21870eedf830befb23ee36f7e2d1105bd2d9982c42b9a7cf867322f9abe",
            method=(
                "one record per released number in 'Growth ratio rich media', "
                "'Growth ratio minimal media' and 'Growth ratio respiration media': "
                "the AID*-eGFP strain's colony size on the 5-Ph-IAA plate over its "
                "own colony size on the plate without it (condition_growth_ratio, "
                "reference 1.0); 'N/A' cells are no measurement and make no record"
            ),
            page=(
                "J Cell Biol 224:e202409050 (doi:10.1083/jcb.202409050); Table S1, "
                "column group 'Essentiality'"
            ),
        ),
    },
    "dms_hsp90_flynn2020": {
        "root": "data/torchcell/dms_hsp90_flynn2020",
        # Figure 1-source data 1 and Figure 2-source data 1, sheet 'Selection
        # coefficients': 14,868 variant rows (708 positions x 21 residues) x 7 released
        # 's (...)' columns = 104,076 cells; 102,259 hold a number and are stored, and
        # 1,817 hold the string ' --' (no coefficient released: fewer than 100 reads
        # at time 0), counted in preprocess/dropped_records.json.
        "expected_count": 102259,
        # 's (Standard rep1)' (14,599) and 's (Standard rep2)' (14,609) are the base
        # condition (SD-W, 30 C, no stress), a measured condition of the scan.
        "expected_unperturbed": 29208,
        # No gene is excluded as background. The screened allele is itself keyed
        # 'hsp82' (the plasmid-borne Hsp90 variant), as are the hsp82::leu2 deletion and
        # the ho::pgals-hsp82-his3 shutoff copy, so excluding 'hsp82' would exclude the
        # allele. The three constant DBY288 edits ride in every strain signature and
        # the released ``variant`` tells the strains apart.
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/flynnComprehensiveFitnessMaps2020/si/"
                "si{1,3}.xlsx (raw mirror; eLife Figure 1-source data 1 and Figure "
                "2-source data 1)"
            ),
            citation_key="flynnComprehensiveFitnessMaps2020",
            sha256="8dcee7489a1b76e9dfc15f240e25bb4fde493e3bf4563d55119e10b4002ee8bf",
            method=(
                "Released selection coefficients s of the Hsp90 (hsp82) deep mutational "
                "scan, one record per numeric cell of one 's (...)' column, verbatim: "
                "an empiricIST growth rate fitted from barcode read-count trajectories "
                "of a bulk competition, 0 = the wild-type sequence, -1 = the average "
                "stop codon of that condition; measurement_type=relative_fitness, "
                "assay_type=pooled_competitive_growth_barcode, n_samples=1 (pooled), no "
                "uncertainty released. The two standard-condition competitions are "
                "kept apart (replicate_id rep1 / rep2). Genotype = the plasmid-borne "
                "allele (GeneAdditionPerturbation on p414ADH Δter, variant = WT aa + "
                "position + mutation as released, placement a typed gap) plus the "
                "DBY288 shutoff strain edits under their released names (hsp82::leu2, "
                "hsc82::leu2, ho::pgals-hsp82-his3). Environment = SD-W (SC minus "
                "tryptophan), log phase, 30 C, with one typed edit per stress: 0.8 M "
                "NaCl, 7.5% ethanol, 0.85 mM diamide, ammonium sulfate reduced to "
                "0.0125%, or 37 C. Reference = the wild-type Hsp90 sequence in the "
                "same strain and condition, s = 0. Not stored: the seven 'Counts' "
                "sheets (codon-level read counts, the input of the fit)"
            ),
            page=(
                "eLife 2020 9:e53810 (doi:10.7554/eLife.53810); si/si1.xlsx "
                "sha256=8dcee7489a1b76e9dfc15f240e25bb4fde493e3bf4563d55119e10b4002ee8bf; "
                "si/si3.xlsx "
                "sha256=dd7a1e6329a33833e3479eee994aba1078214714398e722c7cfdc0337fa80e2b; "
                "paper.md "
                "sha256=ff771c550be71e1912e794b7541c02e54097b6e2d70ee7d2ccf2e94d800f32ad"
            ),
        ),
    },
    "dms_ubiquitin_mavor2016": {
        "root": "data/torchcell/dms_ubiquitin_mavor2016",
        # One record per (condition, substitution) cell that carries a fitness value:
        # 5 matrices x 1,596 rows = 7,980 released cells, 973 of them '--' (no barcode
        # or no competition reads), so 7,007 records (DMSO 1,449; caffeine 1,405; DTT
        # 1,401; hydroxyurea 1,389; MG132 1,363). Rules + counts:
        # preprocess/dropped_records.json.
        "expected_count": 7007,
        # The library ubiquitin is plasmid-borne and is the only perturbation, so no
        # background gene needs excluding; SUB328's ubi1 to ubi4 deletions ride on the
        # reference's StrainBackground.
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/mavorDeterminationUbiquitinFitness2016/code/"
                "{DMSO,Caffeine,DTT,HU,MG132}_floored.csv (raw mirror; retrieved from "
                "https://github.com/fraser-lab/PUBS2014 at commit "
                "f7728d7b3db0eeba948edaf153023619c9e3acec, the repository the Materials "
                "and methods names)"
            ),
            citation_key="mavorDeterminationUbiquitinFitness2016",
            method=(
                "EMPIRIC-BC deep mutational scan of ubiquitin in SUB328 under DMSO 0.5%, "
                "caffeine 7.5 mM, DTT 1 mM, hydroxyurea 25 mM and MG132 50 uM. "
                "environment_response = the released matrix cell VERBATIM "
                "(measurement_type=relative_fitness, assay_type="
                "pooled_competitive_growth_barcode): barcode scores 'log2(Mutant Slope/ WT "
                "Slope)' averaged to the amino acid level, floored by the authors at -0.5 "
                "('we set a minimum fitness score of -0.5'). Genotype = one "
                "GeneAdditionPerturbation, the plasmid-borne library ubiquitin "
                "(N18BC-UbLib), with the released row label verbatim in `variant` (G75E, "
                "Q2STOP, and the wild-type labels such as K48K); placement is a typed "
                "ProvenanceGap (no construct sequence released). Environment = SD + G418 "
                "with the condition's compound as a SmallMoleculePerturbation; the "
                "competition temperature is a typed gap. Reference = wild-type ubiquitin "
                "in SUB328 under the same condition, 0 by the score's definition. "
                "n_samples=3 biological replicates for DMSO ('Scores presented are the "
                "average of three biological replicates'), a typed gap for the other four "
                "conditions. The 6,262 released standard-deviation cells are NOT stored: "
                "neither the paper nor the mirrored README states the statistic or its n, "
                "so each record holds ProvenanceGap(deferred_pending_source_review) on "
                "environment_response_uncertainty and the count is written to "
                "dropped_records.json"
            ),
            page=(
                "eLife 2016 5:e15802 (doi:10.7554/eLife.15802); DMSO_floored.csv "
                "sha256=6c8e27ceae59e61d1efba05efe40fe50734d706991f9ba1df1403aad03bf2cb6, "
                "Caffeine_floored.csv "
                "sha256=1381df770fa87dbe303b06ccb03fa57add9d0a60ed622dbf4e5a78086c6cd321, "
                "DTT_floored.csv "
                "sha256=1339c7a975f00e76f0552e8a134cdf2ea045b24be4b80d89130b94d1a8187a9f, "
                "HU_floored.csv "
                "sha256=3ccb70ad77dae13853067765db80289b4cda803b3a9eb5ef1484aaf25c5d38d5, "
                "MG132_floored.csv "
                "sha256=94f7436b0a6989615f486215a9f77386a65db7d5d386da00795fad1d355e7ad4; "
                "paper.md sha256=22b3f265ca135f11fbe924fea9abc1c7c452f992e118d361a105e145fd30dc0f"
            ),
        ),
    },
    "env_chemgen_mira2010": {
        "root": "data/torchcell/env_chemgen_mira2010",
        # one record per released call of Table S1, counted from the pinned bytes:
        # 636 gene rows (629 graded, 311 '+' and 318 '++', + 7 with an empty grade
        # cell) less 7 rows that repeat an earlier row's token AND grade (the source
        # printing one call twice; listed in preprocess/dropped_records.json)
        "expected_count": 629,
        # four tokens are listed again with a DIFFERENT grade (SEC22, VPS52, MRPL36,
        # MRPL49 row 453), each its own record: 629 records over 625 distinct strains
        "expected_duplicated_pairs": 4,
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/miraGenomewideIdentificationSaccharomyces2010/"
                "si/si1.xls (raw mirror; Additional file 1 = Table S1, from the PMC "
                "open-data bucket PMC2972246.1/1475-2859-9-79-S1.XLS)"
            ),
            citation_key="miraGenomewideIdentificationSaccharomyces2010",
            sha256="8588198e77fb2367e324bdf170fce214a9ed2d0270de8d0fb319a4ae1b0a88b1",
            method=(
                "Table S1 lists the BY4741 EUROSCARF haploid single-deletion mutants "
                "found more susceptible to acetic acid than the parental strain on MM4 "
                "agar at pH 4.5, 30 C, by 96-pin spotting at 70, 90 and 110 mM. ORDINAL "
                "grade, measurement_type=ordinal, one record per released call on the 70 mM "
                "plate (the one dose where the two grades differ): '+' = growth reduced "
                "against the parental strain (rank 1.0, category reduced), '++' = no "
                "growth at any dose (rank 2.0, severely_reduced), category_label = the "
                "source symbol. 7 listed genes have an empty grade cell and are stored "
                "as the ungraded call 'sensitive' with a typed gap on "
                "environment_response. Reference = the parental BY4741 on the same "
                "plate, rank 0.0 / no_change. 70 mM acetic acid -> "
                "SmallMoleculePerturbation plus a typed EnvironmentPhysicalPerturbation("
                "factor=ph, magnitude=4.5 pH, agent=hydrochloric acid) on BOTH "
                "environments. n_samples and sample_unit carry "
                "ProvenanceGap(not_reported_by_primary); duration_hours is None ('2 or "
                "3 days', no per-strain value). Every stored row sits under its released "
                "'Gene' token with no genome lookup: 81 upper-case systematic names on "
                "KanMxDeletionPerturbation, 548 other tokens on "
                "ReleasedIdentifierPerturbation. A row repeating an earlier row's "
                "token AND grade is one call printed twice and is stored once (7 "
                "rows, listed in preprocess/dropped_records.json); a token repeated "
                "with a different grade is its own record. The bold control-plate "
                "flag (25 rows) is ledgered, not a record field"
            ),
            page=(
                "Microb Cell Fact 2010 9:79 (doi:10.1186/1475-2859-9-79; PMC2972246); "
                "paper.md sha256=a59bb1a2be83fa383bf90f2181b84d00ff9cf8f23d6071d15217028c96db973d"
            ),
        ),
    },
    "env_metal_depletion_effect_aulakh2025": {
        "root": "data/torchcell/env_metal_depletion_effect_aulakh2025",
        # The same 80,833 ST_15 rows, read on the effect-size column.
        "expected_count": 80833,
        "background_genes": frozenset(),
        # the 4,759 AE rows, which carry the release's own effect 0 and p-values 1 / 1
        "expected_unperturbed": 4759,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/aulakhMolecularLandscapeCellular2025/si/"
                "metallica_manuscript_supplementary_tables.xlsx (Table S15, sheet 'ST_15'; "
                "Zenodo record 18428635, https://zenodo.org/records/18428635) + "
                "metallica_manuscript_supplementary_tables_M.xlsx (Methods Table S9, sheet "
                "'ST_M9', the media recipes); Methods sourced from the library mirror's "
                "paper.md"
            ),
            citation_key="aulakhMolecularLandscapeCellular2025",
            sha256="517fd765133191b77cd5ab978a8fc63ba9c351c5d874ccfeb99e797c1fb1f518",
            method=(
                "One EnvironmentResponseExperiment per ST_15 row. measurement_type="
                "differential_fitness, environment_response = column "
                "mean_effect_size_log2, with p_Welch as the p-value and p_Welch_BH as the "
                "Benjamini-Hochberg adjusted p-value ('The P values derived from Welch’s "
                "t-test for samples with unequal variance were corrected for multiple "
                "testing using the Benjamini-Hochberg method.'). The released column "
                "equals mean_fitness_log2(condition) - mean_fitness_log2(AE) of the same "
                "ORF on all 80,833 rows (max absolute difference 1.1e-14), so the effect "
                "is the same strain on the depleted medium minus on the control medium, "
                "and the Reference = that strain's control medium AE (response 0). "
                "Genotype = the ORF cell as released: KanMxDeletionPerturbation for an "
                "ORF-shaped name, ReleasedIdentifierPerturbation verbatim for the three "
                "spellings that are not (YAL043C-a, YLR287-A, YML009c); no genome is "
                "consulted, and YOR202W is the his3 deletion control strain itself. "
                "Environment = one of 17 solid media of Methods Table S9, 30 C, 48 h "
                "('After 2 days of incubation at $30^{\\circ}\\mathrm{C}$ all plates were "
                "scanned'): the complete SM agarose is the SHARED "
                "media.SM_ALLELE_AULAKH2025 (ST_15 label AE) and the 16 depletion media "
                "derive from it (a salt omitted into dropouts, or restated at its reduced "
                "concentration); Fe_DiP adds 0.05 mM 2,2'-dipyridyl as a "
                "SmallMoleculePerturbation. expected_unperturbed = 4,759: the AE rows are "
                "the released control-medium arm, a measured condition with no edit. "
                "assay_type=colony_size_array ('processed using the Gitter R library to "
                "extract the colony size'); n_samples = the released observation_count, "
                "sample_unit=colony; no dispersion is released, so no uncertainty is "
                "stored. Not stored, each derivable from what is: columns metal, "
                "significant, sig_in_metal, sig_in_any_metal. Not released: the "
                "per-colony sizes"
            ),
            page=(
                "Cell Systems 2025 16:101319 (doi:10.1016/j.cels.2025.101319); Table S15 "
                "sheet 'ST_15' "
                "sha256=517fd765133191b77cd5ab978a8fc63ba9c351c5d874ccfeb99e797c1fb1f518; "
                "Methods Table S9 sheet 'ST_M9' "
                "sha256=806c6d1ed6f56c170a632368d736fa41d2264fa072f44606133c6f0754eb2a40; "
                "paper.md sha256=a1887a24dcb38e28797b05f8d1bea23e5d421e7f246e27f054a9197d2913b5f6"
            ),
        ),
    },
    "env_metal_depletion_fitness_aulakh2025": {
        "root": "data/torchcell/env_metal_depletion_fitness_aulakh2025",
        # Table S15 (sheet ST_15): 80,833 released rows, 4,759 ORFs x 17 conditions with
        # 70 (ORF, condition) cells the release does not carry; every row is stored.
        "expected_count": 80833,
        "background_genes": frozenset(),
        # the 4,759 rows on the control medium AE (SM_AllEle)
        "expected_unperturbed": 4759,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/aulakhMolecularLandscapeCellular2025/si/"
                "metallica_manuscript_supplementary_tables.xlsx (Table S15, sheet 'ST_15'; "
                "Zenodo record 18428635, https://zenodo.org/records/18428635) + "
                "metallica_manuscript_supplementary_tables_M.xlsx (Methods Table S9, sheet "
                "'ST_M9', the media recipes); Methods sourced from the library mirror's "
                "paper.md"
            ),
            citation_key="aulakhMolecularLandscapeCellular2025",
            sha256="517fd765133191b77cd5ab978a8fc63ba9c351c5d874ccfeb99e797c1fb1f518",
            method=(
                "One EnvironmentResponseExperiment per ST_15 row. measurement_type="
                "log2_ratio, environment_response = column mean_fitness_log2: the mean "
                "over the strain's colonies on that medium of log2(grid-corrected colony "
                "size), where the grid is the his3 deletion control strain pinned on "
                "every plate, so 0 = grows like the control strain on the same medium. "
                "Reference = the control-strain grid on the SAME medium (response 0). "
                "Genotype = the ORF cell as released: KanMxDeletionPerturbation for an "
                "ORF-shaped name, ReleasedIdentifierPerturbation verbatim for the three "
                "spellings that are not (YAL043C-a, YLR287-A, YML009c); no genome is "
                "consulted, and YOR202W is the his3 deletion control strain itself. "
                "Environment = one of 17 solid media of Methods Table S9, 30 C, 48 h "
                "('After 2 days of incubation at $30^{\\circ}\\mathrm{C}$ all plates were "
                "scanned'): the complete SM agarose is the SHARED "
                "media.SM_ALLELE_AULAKH2025 (ST_15 label AE) and the 16 depletion media "
                "derive from it (a salt omitted into dropouts, or restated at its reduced "
                "concentration); Fe_DiP adds 0.05 mM 2,2'-dipyridyl as a "
                "SmallMoleculePerturbation. expected_unperturbed = 4,759: the AE rows are "
                "the released control-medium arm, a measured condition with no edit. "
                "assay_type=colony_size_array ('processed using the Gitter R library to "
                "extract the colony size'); n_samples = the released observation_count, "
                "sample_unit=colony; no dispersion is released, so no uncertainty is "
                "stored. Not stored, each derivable from what is: columns metal, "
                "significant, sig_in_metal, sig_in_any_metal. Not released: the "
                "per-colony sizes"
            ),
            page=(
                "Cell Systems 2025 16:101319 (doi:10.1016/j.cels.2025.101319); Table S15 "
                "sheet 'ST_15' "
                "sha256=517fd765133191b77cd5ab978a8fc63ba9c351c5d874ccfeb99e797c1fb1f518; "
                "Methods Table S9 sheet 'ST_M9' "
                "sha256=806c6d1ed6f56c170a632368d736fa41d2264fa072f44606133c6f0754eb2a40; "
                "paper.md sha256=a1887a24dcb38e28797b05f8d1bea23e5d421e7f246e27f054a9197d2913b5f6"
            ),
        ),
    },
    "heat_shock_survival_gibney2013": {
        "root": "data/torchcell/heat_shock_survival_gibney2013",
        # Datasets S1 + S2 release 3,875 + 3,910 = 7,785 rows; 3,548 + 3,669 = 7,217
        # state a Death Rate and are stored, one record each. The other 568 rows state
        # 'n/a' for it (no phenotype value released) and are held out, counted in
        # preprocess/dropped_records.json.
        "expected_count": 7217,
        "background_genes": frozenset(),
        # A RELATIVE readout: the death rate is the slope of a log2 barcode-frequency
        # ratio, 0 for a strain that dies at the pool's rate, so the reference is 0.
        "reference_centered": True,
        # Every record is the same 50 C heat shock on the same medium; the two
        # experiments differ in the pre-culture (30 C, or a further 1 h at 37 C), which
        # the modal-baseline rule does not read. The dataset holds no unshocked arm, so
        # all 7,217 records sit at its own modal temperature; declared, as measured on
        # a scratch build of the release (2026-12-07).
        "expected_unperturbed": 7217,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/gibneyYeastMetabolicSignaling2013/"
                "si/si2.txt and si/si3.txt (raw mirror with manifest.json; the "
                "publisher's Dataset S1 sd01.txt and Dataset S2 sd02.txt; the sha256 "
                "below is si2.txt, si3.txt is "
                "b1984e30aaaf1f5ef16b854a13e8d8047c2d893862064749744107533f0477e9)"
            ),
            citation_key="gibneyYeastMetabolicSignaling2013",
            sha256="1444a5f0ff8cf3eea00c7d2a410e7ae30e152d103e9e887fac0cf06765fe0f27",
            method=(
                "released 'Death Rate' of one strain in one experiment per record: the "
                "slope of log2(barcode frequency at t / at 0 min) on time in hours "
                "over 0 to 15 min at 50 C, measurement_type relative_fitness, assay "
                "pooled_survival_barcode, with the released bootstrap p-value where "
                "the row has one; n_samples 1 (one pooled culture per experiment), no "
                "error of the slope released (typed gaps). Environment: 1-mL aliquots "
                "of a phosphate-limited chemostat culture (SI Table S5 medium, the "
                "MEDIA_LIBRARY object CHEMOSTAT_P_LIMITED_GIBNEY2013) at 50 C for "
                "0.25 h; pre-culture 15 h at 30 C (Dataset S1) or a further 1 h at "
                "37 C (Dataset S2), on PreCulture.temperature. Reference per "
                "experiment: the pooled population, death rate 0, on a "
                "StrainReferenceGenome carrying the prototrophic collection's typed "
                "background (S288C R64). Genotype: BarcodedKanMxDeletionPerturbation "
                "under the released ORF (upper-cased) and name, barcodes deferred to "
                "the collection paper, no genome lookup. Rows that share an ORF "
                "within a file stay distinct by replicate_id (their row position). "
                "Held out: 568 rows with no released death rate"
            ),
            page=(
                "Proc Natl Acad Sci USA 2013 (doi:10.1073/pnas.1318100110); paper.md sha256="
                "2bf50541c616f9f948eb20c7e20aaec653607025888671de2758aa06287f0b58"
            ),
        ),
    },
    "overexpression_toxicity_sopko2006": {
        "root": "data/torchcell/overexpression_toxicity_sopko2006",
        # 769 rows of Table S6 + 768 rows of Table S9 = 1537 ordinal records, every
        # score row stored under its released names. Tables S7 (184 rows) and S8 (120
        # rows) are counted in the release ledger and not stored.
        "expected_count": 1537,
        # Y4741 carrying one GAL1/10 plasmid per strain: no constant background.
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/sopkoMappingPathwaysPhenotypes2006/"
                "si/si2.xls (Table S6) and si/si3.xls (Table S9; sha256="
                "2aea78de282098a8b1b98d9d086a2b30624f597e8f85534117ac5624f06f285e), "
                "the publisher's supplementary workbooks mmc2.xls and mmc3.xls from "
                "ars.els-cdn.com/content/image/1-s2.0-S1097276505018538-mmc<N>.xls"
            ),
            citation_key="sopkoMappingPathwaysPhenotypes2006",
            sha256="6ee1d5d1a11a416e7c29c933f95e1a1f690f20d47e5b465bc07be555e555d053",
            method=(
                "One record per row of Table S6 ('Toxic upon oe') and per row of Table "
                "S9 ('Toxicity Score 1=dead'): a Y4741 strain carrying one yeast ORF as "
                "a GST-6xHis fusion under GAL1/10 on a 2 micron plasmid "
                "(GeneAdditionPerturbation, composition-only with a typed gap on the "
                "construct sequence), spotted in serial dilution on SG plates and "
                "scored from 1 (no growth) to 5 (wild-type growth) against the "
                "empty-vector pEGH strain. measurement_type=ordinal, "
                "assay_type=spot_dilution: the released score is stored verbatim on "
                "environment_response (half steps included) and as category_label; "
                "category is severely_reduced for a score of 1 and reduced for every "
                "other released score. Galactose at 2% is a SmallMoleculePerturbation "
                "on the environment, the inducer of the GAL1/10 construct; temperature "
                "is a typed gap for the confirmation spot dilution. Reference = the "
                "pEGH strain on the same plate, category no_change / label '5', no "
                "numeric baseline. screen_id names the released table; the two tables "
                "disagree on six strains and both are stored as released. A "
                "systematic name a table lists more than once (YLR054C in Table S6; "
                "YGR032W and YOR029W in Table S9) is one record per row with the sheet "
                "row in replicate_id. Names are the released cells, whitespace "
                "stripped; no genome is consulted"
            ),
            page=(
                "Mol Cell 2006 21(3):319-330 (doi:10.1016/j.molcel.2005.12.011); "
                "paper.md sha256=f06e05a00957d83d20cb143ba27acd2cc8a4173dc409228e10c4286aeb33203a; "
                "si/si1.md sha256=8edbf6d7597ab47ffa194b99adb4742486c901aa7ff0ab66e4bda06d76e86a73"
            ),
        ),
    },
    "trna_fitness_domingo2018": {
        "root": "data/torchcell/trna_fitness_domingo2018",
        # one record per data row of Supplementary Table 1, the wild-type row
        # included: 4,176 released, 4,176 stored, nothing held out.
        "expected_count": 4176,
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/domingoPairwiseHigherorderGenetic2018/"
                "si/si2.xlsx (Supplementary Table 1, sheet 'Sheet1'; retrieved from "
                "https://pmc-oa-opendata.s3.amazonaws.com/PMC6193533.1/"
                "NIHMS77059-supplement-Sup_Table_1.xlsx); Methods sourced from the "
                "library mirror's paper.md"
            ),
            citation_key="domingoPairwiseHigherorderGenetic2018",
            sha256="2a65f5a128e914371ab7c5a70f3cde7c6970eee80acf7fb827daf5d81ac5f75b",
            method=(
                "pooled competition of a tRNA-Arg(CCU) (HSX1) variant library on the "
                "centromeric plasmid pJD001 in BY4742 with the chromosomal copy "
                "deleted (natMX4), in SC minus histidine with 1 M NaCl at 37 C; the "
                "released 'fitness' column, 'fitness=ln(fitness) values relative to "
                "the S. Cerevisiae WT genotype', stored as released "
                "(measurement_type=relative_fitness, 0 at the wild-type row); "
                "uncertainty = the released 'SE' column ('SE=standard error of the "
                "fitness estimate'), n_samples=6 output cultures. Each genotype is two "
                "perturbations under the released names: the host deletion "
                "(ReleasedIdentifierPerturbation) and the plasmid copy "
                "(GeneAdditionPerturbation, variant = the row's 'id' cell verbatim, "
                "None for the wild-type row). The eight read-count columns are not "
                "stored; they stay in the pinned file"
            ),
            page=(
                "Nature 2018 558:117-121 (doi:10.1038/s41586-018-0170-7; PMID "
                "29849145; PMC6193533); Supplementary Table 1; si2.xlsx "
                "sha256=2a65f5a128e914371ab7c5a70f3cde7c6970eee80acf7fb827daf5d81ac5f75b; "
                "paper.md "
                "sha256=8b2cff561981d356cc972fc34a1d444272a7b8c03b2a4eded4baf2e511c5495e"
            ),
        ),
    },
    "optical_density_kuroda2019": {
        "root": "data/torchcell/optical_density_kuroda2019",
        # Table S2's 4,451 rows (all five blocks, N.D. included) x its two OD600
        # cells (0% and 1.4% isobutanol)
        "expected_count": 8902,
        "background_genes": frozenset(),
        # An ABSOLUTE readout: the reference is the BY4741/WT row's OD600 in the same
        # condition, and the 0% isobutanol cell is a measured base condition, one
        # record per row.
        "reference_centered": False,
        "expected_unperturbed": 4451,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/kurodaCriticalRolesPentose2019/si/si2.xlsx "
                "(raw mirror; the publisher's mmc2.xlsx, Table S2, sheet '1st screen')"
            ),
            citation_key="kurodaCriticalRolesPentose2019",
            sha256="7ae9774ac16bfd7b26c60b93974772ea1ad4c3f50f8e29d712be54e823852915",
            method=(
                "released OD600 of ONE well per record (n_samples 1), measurement_type "
                "optical_density, assay liquid_od_growth, at 0% (no perturbation) and "
                "at 1.4% (v/v) isobutanol (a SmallMoleculePerturbation), for every "
                "row of the five blocks; the 1.4% record carries the block as "
                "category (N.D. as not_determined). Static sealed 96-well cultures of "
                "200 uL in-house SC with 2% glucose at 30 C for 24 h from a 24 h "
                "pre-culture. Genotype as in tolerance_factor_kuroda2019, each strain "
                "under its released ORF cell, no genome lookup; replicate_id (block "
                "and spreadsheet row) keeps the 45 twice-listed ORF cells apart. "
                "Reference per condition: the BY4741/WT row's OD600. Nothing refused"
            ),
            page=(
                "Cell Syst 2019 9:534-547.e5 (doi:10.1016/j.cels.2019.10.006); "
                "paper.md sha256="
                "e307a7a3e2b69a99b5875d463ce5133c50d9a1bd73c005310e3c209e0192c5a0"
            ),
        ),
    },
    "tolerance_factor_kuroda2019": {
        "root": "data/torchcell/tolerance_factor_kuroda2019",
        # one record per released tolerance factor: Table S2's 4,227 rows that carry
        # one (1,025 Sensitive + 2,684 Normal + 517 Tolerant + 1 BY4741/WT; the 224
        # N.D. rows release none) + Table S1's 6 + Table S3's 164 x 3 + Table S4's
        # 36 x 3. The 45 ORF cells Table S2 lists twice are both stored, kept apart by
        # replicate_id, so no pair is duplicated.
        "expected_count": 4833,
        "background_genes": frozenset(),
        # A RATIO readout: the same strain's OD600 without the alcohol is the
        # denominator, so every reference is exactly 1.0.
        "reference_unit_scaled": True,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/kurodaCriticalRolesPentose2019/si/si2.xlsx "
                "(raw mirror; the publisher's mmc2.xlsx, Table S2) and "
                "$DATA_ROOT/torchcell-library/kurodaCriticalRolesPentose2019/si/si1.md "
                "(MinerU OCR of the publisher's mmc1.pdf, Tables S1, S3 and S4; "
                "sha256=8f16d0bb7137839381c41d2b031839dd19b76768a2f6e6212bdd7bfeb7f85d1f)"
            ),
            citation_key="kurodaCriticalRolesPentose2019",
            sha256="7ae9774ac16bfd7b26c60b93974772ea1ad4c3f50f8e29d712be54e823852915",
            method=(
                "released tolerance factor, (OD600 with the alcohol) / (OD600 without) "
                "of the same strain, measurement_type condition_growth_ratio, assay "
                "liquid_od_growth; screen_id names the table (S2 initial screen at "
                "1.4% v/v isobutanol; S1 wild type; S3 and S4 second screens at other "
                "isobutanol concentrations and in ethanol). Table S2 cells are one "
                "well (n_samples 1) and carry the block as category; S3 and S4 carry "
                "the Methods' n = 3; S1 states no count (typed gap). Static sealed "
                "96-well cultures of 200 uL in-house SC with 2% glucose at 30 C for "
                "24 h from a 24 h pre-culture; the alcohol is one "
                "SmallMoleculePerturbation (isobutanol in percent v/v, ethanol in "
                "basis-free percent). Genotype: Euroscarf BY4741 "
                "BarcodedKanMxDeletionPerturbation under the released ORF cell, a "
                "cell that is not a well-formed systematic name stored verbatim on a "
                "ReleasedIdentifierPerturbation, no genome lookup; the wild type has "
                "no perturbation. Reference = 1.0, the same strain without the "
                "alcohol. Nothing refused; Table S6's 8 RNA-seq samples (FPKM + 1) "
                "are held out pending a schema decision"
            ),
            page=(
                "Cell Syst 2019 9:534-547.e5 (doi:10.1016/j.cels.2019.10.006); "
                "paper.md sha256="
                "e307a7a3e2b69a99b5875d463ce5133c50d9a1bd73c005310e3c209e0192c5a0"
            ),
        ),
    },
    "auxotrophy_growth_rate_mulleder2012": {
        "root": "data/torchcell/auxotrophy_growth_rate_mulleder2012",
        # Supplementary Table 1: 16 marker strains (the prototroph and the 15
        # combinations of his3, leu2, met15 and ura3) x 2 media columns (SC, SM), every
        # released cell. Supplementary Table 2 (13 Tet-OFF genes; the release does not
        # state their background genotype) is counted as released and not stored:
        # preprocess/dropped_records.json.
        "expected_count": 32,
        "background_genes": frozenset(),
        # An ABSOLUTE readout (#776): each reference is the prototroph's own rate in the
        # same column. The condition is the medium alone; SC is the modal medium, so its
        # 16 records are the measured base condition with no environmental edit, and each
        # SM record is a base-medium swap.
        "reference_centered": False,
        "expected_unperturbed": 16,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/mullederPrototrophicDeletionMutant2012/"
                "si/si1.md (raw mirror with manifest.json; the MinerU OCR of the "
                "publisher's supplementary PDF si/si1.pdf, deposited beside it)"
            ),
            citation_key="mullederPrototrophicDeletionMutant2012",
            sha256="21a0f9eb38807c43c95d9ed660cd3e4bae1b86f014e2aada94acac995d103c44",
            method=(
                "Supplementary Table 1 parsed from the sha256-pinned MinerU OCR text of "
                "the supplementary PDF; the pinned header fixes the column order (SC "
                "before SM) and exactly 16 data rows are required. One "
                "EnvironmentResponseExperiment per (strain, medium) cell: the maximum "
                "specific growth rate (h^-1, measurement_type growth_rate) with the "
                "released STDEV as UncertaintyType.sample_sd, n_samples and sample_unit "
                "sourced from the SI. Genotype = one ReleasedIdentifierPerturbation per "
                "marker label of the Sample cell, stored as released (his3, leu2, met15, "
                "ura3 are allele labels, not systematic names, so the genome-reference "
                "rows report them and gate nothing); the prototroph row has an empty "
                "genotype and is both a record and the reference of its column. "
                "Environment = the SC recipe, or the SM recipe supplemented for exactly "
                "the strain's markers; temperature and oxygen regime are typed "
                "ProvenanceGaps"
            ),
            page=(
                "Nat Biotechnol 2012 (doi:10.1038/nbt.2442); "
                "Supplementary Table 1; "
                "si1.pdf sha256=888e2ec0484dc42413cd0370cefad5466554842ec5e547eea3e58435fdf92fb0; "
                "si1.md sha256=21a0f9eb38807c43c95d9ed660cd3e4bae1b86f014e2aada94acac995d103c44; "
                "paper.md sha256=6c416dcf056537b4a7b0ca5f61d3775296fd90e131bd950752b2963d3a58b90f"
            ),
        ),
    },
    "dna_damage_sensitivity_bennett2001": {
        "root": "data/torchcell/dna_damage_sensitivity_bennett2001",
        # Web Table A: 138 released rows x 6 agent columns = 828 ordinal grades, one
        # record per (row, agent); the two G2/M checkpoint columns (276 cells) are
        # counted in preprocess/dropped_records.json and not stored.
        "expected_count": 828,
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/bennettGenesRequiredIonizing2001/si/si1.pdf "
                "(raw mirror; Web Table A, read from the pinned MinerU OCR si/si1.md)"
            ),
            citation_key="bennettGenesRequiredIonizing2001",
            sha256="c50662a3f2f761d0cb46324b663c877e645b95884e9af1259780752e93e8bd48",
            method=(
                "Web Table A parsed from the pinned MinerU OCR of the supplementary PDF "
                "and checked against the table's own totals row. Homozygous diploid "
                "deletion strains replica plated to solid YPD carrying one of six "
                "DNA-damaging agents (gamma rays, bleomycin, MMS, hydroxyurea, "
                "camptothecin, UV); the released grade symbol (=, S, SS, SSS, S/R) is "
                "kept verbatim on category_label and its rank (0-3; S/R has no rank) on "
                "environment_response, MeasurementType.ordinal. The reference is the "
                "wild-type diploid on the same treated plate (the table's '='), rank 0. "
                "n_samples and sample_unit are not_reported_by_primary ProvenanceGaps; "
                "temperature is stated for the gamma plates only and is a typed gap "
                "for the other five agents. Row labels are stored as released"
            ),
            page=(
                "Nat Genet 2001 29:426-434 (doi:10.1038/ng778); Web Table A; "
                "si1.md sha256=38e151f139500bd6476ea8da0aad59e7c046fd859358cb3a97d22459441d0907"
            ),
        ),
    },
    "dun1_sdl_confirmation_douglas2012": {
        "root": "data/torchcell/dun1_sdl_confirmation_douglas2012",
        # Table S14 releases two confirmation assays of the dun1 hits side by side:
        # 51 growth-curve fitness scores (the one '#N/A' row is not a measurement) and
        # 33 spot-dilution calls (19 rows read 'not tested').
        "expected_count": 84,
        # Each assay has its own control and its own baseline, so the family's rules
        # run per readout (merge_readout_reports). In both, galactose is the induction
        # and no record carries an environmental edit.
        "readouts": {
            # fitness = log-phase slope over the control strain's: 1.0 at the control
            "relative_growth_rate": {
                "expected_count": 51,
                "reference_unit_scaled": True,
                "expected_unperturbed": 51,
            },
            # 'yes' or 'no'; the control is the unaffected call
            "categorical": {"expected_count": 33, "expected_unperturbed": 33},
        },
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/douglasFunctionalAnalysisBarcoder2012/si/"
                "si19.xlsx (Table S14; raw mirror, retrieved from the PMC open-data "
                "bucket https://pmc-oa-opendata.s3.amazonaws.com/PMC3464120.1/)"
            ),
            citation_key="douglasFunctionalAnalysisBarcoder2012",
            sha256="a28290a337938bb9b1a76ff747f182cd6f9a402a44b09648c7916ac441b817a2",
            method=(
                "individual confirmation of the dun1 synthetic dosage lethality hits "
                "in the dun1 query strain: triplicate TECAN growth curves in minimal "
                "galactose medium at 30 C (fitness normalized to the control, with "
                "its SD and the table's yes/no call) and serial spot dilutions on "
                "galactose plates (yes/no call, replicate count a typed gap)"
            ),
            page="G3 2:1279-1289 (doi:10.1534/g3.112.003400); Table S14",
        ),
    },
    "env_chemgen_pereira2014": {
        "root": "data/torchcell/env_chemgen_pereira2014",
        # every scored row of the two supplementary tables, 241 (Table S1, WSH) + 216
        # (Table S2, SH), less the 2 PPT2 rows each sheet prints twice (455), plus the
        # 12 of Table 1's 58 cells that reprint no sheet row (46 reprints ledgered, RPL13B
        # on SH matched to Table S2's RPL13b ignoring case, owner ruling 2026-12-17)
        "expected_count": 467,
        # 455 (strain, plate) keys in Tables S1 and S2 plus 9 that only Table 1 prints
        # (8 SH and 1 WSH n.i calls): 467 - 464 = 3 repeated keys, the Table 1 n.i
        # calls that contradict a sheet row (PPT2 and SSQ1 on WSH, BUD21 on SH), stored
        # beside it as printed
        "expected_duplicated_pairs": 3,
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/pereiraGenomewideScreeningSaccharomyces2014/"
                "si/si{1,2}.xlsx (raw mirror; the Springer ESM spreadsheets, Tables S1 "
                "and S2) and the paper's Table 1, quoted verbatim from the mirrored "
                "paper.md"
            ),
            citation_key="pereiraGenomewideScreeningSaccharomyces2014",
            method=(
                "Springer supplementary spreadsheets (Tables S1 and S2), which list only "
                "the susceptible mutants, and the paper's Table 1 (29 mutants, a WSH "
                "and an SH call each, including 12 'n.i' calls). ORDINAL spot-assay "
                "susceptibility grade, measurement_type=ordinal: environment_response "
                "carries the rank (0/1/2), category the shared call (no_change / "
                "reduced / severely_reduced) and category_label the source symbol "
                "('n.i' / '-' / '--'). The reference is the PARENTAL BY4741 on the same "
                "medium, whose call the paper writes 'n.i' (rank 0.0, no_change). WSH: "
                "library wheat straw hydrolysate agar with a typed "
                "EnvironmentPhysicalPerturbation(factor=ph, magnitude=4.5 pH, "
                "agent=sodium hydroxide). SH: library MM4 agar with 30 mM acetic "
                "acid, 4.5 mM furfural and 0.67 mM 5-hydroxymethylfurfural as "
                "SmallMoleculePerturbation; the paper states no pH for the SH plates. "
                "Both perturbation sets ride on the reference environment too. 30 C, "
                "duration_hours=72.0, assay_type=spot_dilution; n_samples=2, the "
                "conservative lower end of 'At least two independent replicates'. "
                "Every stored row or cell is one record under its "
                "released token: a token in the S288C systematic form on "
                "KanMxDeletionPerturbation (13 records), any other on "
                "ReleasedIdentifierPerturbation (454 records); no genome is consulted "
                "and nothing is renamed. 457 released scored rows, less the 2 PPT2 "
                "rows the source printed twice (same token and grade as an earlier "
                "row of the sheet, under a second functional heading; ledgered), plus "
                "the 12 of 58 Table 1 cells that do not reprint a kept sheet row of "
                "the same medium in released token (compared ignoring letter case, "
                "an owner-ruled assumption that matches only RPL13B to RPL13b) and "
                "grade (46 reprints ledgered), 467 records"
            ),
            page=(
                "J Ind Microbiol Biotechnol 2014 41:1753 (doi:10.1007/s10295-014-1519-z); "
                "si1.xlsx sha256=c2f9673aa36a97735599b7dd193c3605b3fc7a503bc78dcc5439a219743f6eee, "
                "si2.xlsx sha256=bbebf38759db762e100a1363c2df1760f1cc09f0a42fefee3ebaeed954fcf8c0; "
                "paper.md sha256=92492a662c56e60a10ad90a930c7926cc222267bd431f7947af5b6c5100e23ff"
            ),
        ),
    },
    "env_chemgen_sousa2013b": {
        "root": "data/torchcell/env_chemgen_sousa2013b",
        # 2,581 screening calls (the 2,583 strain rows of Additional file 3 less the
        # two rows that reprint an earlier row) + the 6 '-' individual-test calls. The
        # 32 '+' individual-test calls are held out (their dose and time are stated
        # only in figure images) and listed in the ledger.
        "expected_count": 2587,
        # 2026.12.17: YML006C (GIS4, sheet rows 422 and 1444) and YKR074W (AIM29, 1420
        # and 1711) are each printed twice, equal in every released cell; the later
        # row is not stored again (ledger printed_twice), so no duplicate remains
        "expected_duplicated_pairs": 0,
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/sousaGenomewideIdentificationGenes2013/"
                "si/si3.xlsx (raw mirror; Additional file 3, "
                "12864_2013_5541_MOESM3_ESM.xlsx, from the PMC open-access bucket "
                "https://pmc-oa-opendata.s3.amazonaws.com/PMC4046756.1/"
                "12864_2013_5541_MOESM3_ESM.xlsx)"
            ),
            citation_key="sousaGenomewideIdentificationGenes2013",
            sha256="3ae3ddc24cc7a11d5c35eeb40933a5263a7f097cc47a55322abc58bbd88a6f16",
            method=(
                "Additional file 3, sheet 'Folha2' (columns Gene, ORF name, Screening "
                "result, Individual Test): 2,583 strain rows, 2,170 '+' and 413 '-'. One "
                "record per screening call, under the 'ORF name' and 'Gene' cells "
                "verbatim (surrounding whitespace stripped): 2,507 systematic ORF names "
                "on KanMxDeletionPerturbation, 76 other spellings on "
                "ReleasedIdentifierPerturbation(kind=deletion); no genome is consulted. "
                "Twelve ORF names are listed on two rows each; a row differing in a released "
                "cell is its own record, and the 2 rows equal to an earlier row in every "
                "cell (sheet rows 1444 and 1711, repeating 422 and 1420) are stored once "
                "and listed in the ledger's printed_twice. "
                "Categorical call vs the wild-type BY4741 (EUROSCARF deletion "
                "collection), measurement_type=categorical, assay_type=other: '+' -> "
                "ResponseCategory.resistant, '-' -> sensitive, category_label the sheet "
                "symbol, screen_id the column header. Screen environment = the SHARED "
                "media.YPD_LIQUID + acetic acid 400 mM (SmallMoleculePerturbation) + pH "
                "3.0 set with HCl (EnvironmentPhysicalPerturbation(factor=ph)), "
                "microaerobic (unagitated 96-well plates), temperature a typed gap (30 C "
                "is stated for the inoculum and the recovery plates, never for the "
                "treatment plate); duration 100 min for a '-' call and 350 min for a '+' "
                "call ('Mutants that were not viable at a specific time point where the "
                "control strain remained viable' ... 'were considered sensitive'). "
                "n_samples and sample_unit are typed gaps on the screen records. "
                "Reference = the wild type in the same environment, "
                "ResponseCategory.no_change with category_label 'viable' (100 min) or "
                "'no longer viable' (350 min). Individual Test column: 38 calls; the 6 "
                "'-' calls are the six strains Figure 2 names as lower (100 mM acetic "
                "acid, pH 3.0, 100 min, 30 C, 200 rpm, n_samples=3 from 'at least 3 "
                "independent experiments') and are stored; the 32 '+' calls were run at "
                "100 mM for 100 min (Figure 2) or 120 mM for 120 min (Additional file 2 "
                "Figure S2C), neither caption names its '+' strains, and they are HELD "
                "OUT, each listed in dropped_records.json. 2,621 released calls = 2,587 "
                "stored + 32 held out + 2 on the reprinted rows"
            ),
            page=(
                "BMC Genomics 2013 14:838 (doi:10.1186/1471-2164-14-838; PMC4046756), "
                "Additional file 3; si3.xlsx "
                "sha256=3ae3ddc24cc7a11d5c35eeb40933a5263a7f097cc47a55322abc58bbd88a6f16; "
                "paper.md sha256=ddc6ab88eae4f688506d0dc3fe325798572dd0f4420246cbf93a67c011a599aa; "
                "si2.docx sha256=81393d565b5b5507bfac1d2970b8c4cf490d231b79466b242508543efb11f0c2"
            ),
        ),
    },
    "fitness_deutschbauer2005": {
        "root": "data/torchcell/fitness_deutschbauer2005",
        # OrfGeneData.txt: 5,922 ORF rows x 8 fitness columns = 47,376 cells, 5,711 of
        # them "ND", so 41,665 released numbers, one record each (31,319 in YPD,
        # 10,346 in minimal medium). Counts: preprocess/cell_accounting.json.
        "expected_count": 41665,
        # Relative fitness against the pool mean, which is 1 by construction: the
        # ratio branch of reference_zero, not the difference-scaled one.
        "reference_unit_scaled": True,
        # The YPD records: the release's own base condition, measured and stored
        # (the minimal-medium records are a base-medium swap, which is an edit).
        "expected_unperturbed": 31319,
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/"
                "deutschbauerMechanismsHaploinsufficiencyRevealed2005/data/OrfGeneData.txt "
                "(raw mirror; retrieved from "
                "http://chemogenomics.stanford.edu/supplements/01yfh/)"
            ),
            citation_key="deutschbauerMechanismsHaploinsufficiencyRevealed2005",
            sha256="e6674be3ff7899f1ee042d882203b4d16af08f84c0cd46f3d5c847aab022d79e",
            method=(
                "strain-level relative fitness of the BY4743 heterozygous and homozygous "
                "deletion pools from Affymetrix TAG3 barcode arrays over 20 generations "
                "(the mean of a strain's tag fitness values); one record per released "
                "numeric cell of the eight fitness columns (per-pool YPD values, the "
                "HET_AV / HOM_AV averages, and the minimal-medium columns), screen_id = "
                "the released column; the slow-growth call rides on category / "
                "category_label where the column has one; no dispersion is released "
                "(typed gap); temperature and aerobicity are typed gaps (deferred to "
                "Giaever 2002). Every ORF stored as released; ND cells hold no value"
            ),
            page="Genetics 2005 169:1915 (doi:10.1534/genetics.104.036871)",
        ),
    },
    "tag_fitness_deutschbauer2005": {
        "root": "data/torchcell/tag_fitness_deutschbauer2005",
        # TagData.txt: 23,578 tag rows x 6 fitness columns = 141,468 cells, 105,832 of
        # them numeric, one record each (71,111 in YPD, 34,721 in minimal medium).
        # Counts: preprocess/cell_accounting.json.
        "expected_count": 105832,
        # Relative fitness against the pool mean, which is 1 by construction: the
        # ratio branch of reference_zero, not the difference-scaled one.
        "reference_unit_scaled": True,
        # The YPD records: the release's own base condition, measured and stored
        # (the minimal-medium records are a base-medium swap, which is an edit).
        "expected_unperturbed": 71111,
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/"
                "deutschbauerMechanismsHaploinsufficiencyRevealed2005/data/TagData.txt "
                "(raw mirror; retrieved from "
                "http://chemogenomics.stanford.edu/supplements/01yfh/)"
            ),
            citation_key="deutschbauerMechanismsHaploinsufficiencyRevealed2005",
            sha256="2d24b494d88a84ec2ab7437cfd7c720a648af06e543511ff99b2f3a8a011a91f",
            method=(
                "tag-level relative fitness of the BY4743 heterozygous and homozygous "
                "deletion pools from Affymetrix TAG3 barcode arrays over 20 generations; "
                "one record per released numeric fitness cell of the six pool columns, "
                "screen_id = the released column, replicate_id = "
                "<TAG_coordinate>:<up_down>:<sense_anti> (the tag row's released "
                "identity), environment_response_p_value = the released F-statistic "
                "probability beside the cell; no dispersion is released (typed gap); "
                "temperature and aerobicity are typed gaps (deferred to Giaever 2002). "
                "Every ORF stored as released; ND cells hold no value"
            ),
            page="Genetics 2005 169:1915 (doi:10.1534/genetics.104.036871)",
        ),
    },
    "relative_growth_rate_mohamed2020": {
        "root": "data/torchcell/relative_growth_rate_mohamed2020",
        # Mohamed 2020 Results text (P. putida KT2440): 10 growth-rate ratios to wild
        # type, for the designed deletion strains CJ782 and MJD1 and for six endpoint
        # populations. A ratio to a control grown in the same assay, so the reference
        # is exactly 1.0 (the ratio branch of the reference rule).
        "expected_count": 10,
        "background_genes": frozenset(),
        "reference_unit_scaled": True,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-library/mohamedAdaptiveLaboratoryEvolution2020/"
                "paper.md (Results text, MinerU OCR of the publisher PDF) + "
                "$DATA_ROOT/torchcell-raw/mohamedAdaptiveLaboratoryEvolution2020/"
                "data/mmc1.xlsx (the mutation matrix of the sequenced populations)"
            ),
            citation_key="mohamedAdaptiveLaboratoryEvolution2020",
            sha256="b42f4af6a544c4f65c004610bf2e075aa78c0b301b2f7de295eda74af0d8d36e",
            method=(
                "One EnvironmentResponseExperiment per ratio the Results text states, "
                "MeasurementType.relative_growth_rate, assay liquid_od_growth. CJ782 "
                "and MJD1 carry their designed deletion; an endpoint population "
                "carries the called variants of its population column in mmc1.xlsx. "
                "The carbon source at its stated concentration is the environment "
                "perturbation on carbon-free M9; the reference is wild-type KT2440 "
                "at 1.0."
            ),
            page=(
                "Metab Eng Commun 2020 11:e00143 (doi:10.1016/j.mec.2020.e00143); "
                "paper.md "
                "sha256=b42f4af6a544c4f65c004610bf2e075aa78c0b301b2f7de295eda74af0d8d36e; "
                "mmc1.xlsx "
                "sha256=ba596e63c9b0bd004d3a53964427b1f37008567dd8378b156f3f81efe737659e"
            ),
        ),
    },
    "tale_growth_rate_mohamed2020": {
        "root": "data/torchcell/tale_growth_rate_mohamed2020",
        # Mohamed 2020 Table S1 (P. putida KT2440): 4 initial wild-type rates, one per
        # condition at its starting concentration, plus 22 final rates, one per TALE or
        # ALE lineage at its ending concentration. An absolute growth rate (h^-1), so
        # the reference states wild type's own rate; Table S1 releases that rate only
        # at the starting concentration, so the 18 lineages that ended at a higher
        # concentration carry a typed gap as their reference value (measured on a
        # trial build, 2026-12-07: 18 gapped, 8 stated). Every record's carbon source
        # is an environment perturbation on the carbon-free M9 base, so none is
        # unperturbed.
        "expected_count": 26,
        "background_genes": frozenset(),
        "reference_centered": False,
        "expected_gapped_reference": 18,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-library/mohamedAdaptiveLaboratoryEvolution2020/"
                "si/si2.md (Table S1, MinerU OCR of the Supplementary Information PDF) "
                "+ $DATA_ROOT/torchcell-raw/mohamedAdaptiveLaboratoryEvolution2020/"
                "data/mmc1.xlsx (the mutation matrix of the sequenced populations)"
            ),
            citation_key="mohamedAdaptiveLaboratoryEvolution2020",
            sha256="e203f182e6ec8d980b88ad58a45beaa55ad3de37ed4c35eed1e1a203c58889a2",
            method=(
                "One EnvironmentResponseExperiment per Table S1 growth rate, "
                "MeasurementType.growth_rate, assay liquid_od_growth. The 4 initial "
                "records are wild-type KT2440 with no perturbation; each of the 22 "
                "final records carries the called variants of that lineage's endpoint "
                "population column in mmc1.xlsx, stored as released. The carbon "
                "source (p-coumarate, ferulate, both, or glucose) at the stated total "
                "concentration is the environment perturbation on carbon-free M9."
            ),
            page=(
                "Metab Eng Commun 2020 11:e00143 (doi:10.1016/j.mec.2020.e00143); "
                "si/si2.md "
                "sha256=e203f182e6ec8d980b88ad58a45beaa55ad3de37ed4c35eed1e1a203c58889a2; "
                "mmc1.xlsx "
                "sha256=ba596e63c9b0bd004d3a53964427b1f37008567dd8378b156f3f81efe737659e"
            ),
        ),
    },
    "sec14_growth_roy2018": {
        "root": "data/torchcell/sec14_growth_roy2018",
        # Supplementary Table 2's 'OD measurements' sheet: 84 wells x 89 plate-reader
        # cycles, one record per released OD600 cell (the well is the replicate_id, the
        # cycle's elapsed time the environment's duration_hours).
        "expected_count": 7476,
        "background_genes": frozenset(),
        # An ABSOLUTE readout (#776): raw OD600. The 42 wells without NPPM are a measured
        # base condition (42 x 89), and the DHY214 parent's own reading is not released,
        # so every record's reference value is a typed gap (#927).
        "reference_centered": False,
        "expected_unperturbed": 3738,
        "expected_gapped_reference": 7476,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/royMultiplexedPrecisionGenome2018/"
                "si/si3.xlsx (raw mirror with manifest.json; Supplementary Table 2 of "
                "doi:10.1038/nbt.4137)"
            ),
            citation_key="royMultiplexedPrecisionGenome2018",
            sha256="4bd0ea6c79a2b07d1391e0f69c48388430f4199a6f5522878964e0dea8c248c1",
            method=(
                "one EnvironmentResponseExperiment per released OD600 cell of the 'OD "
                "measurements' sheet (MeasurementType.optical_density, n_samples 1, "
                "replicate_id = the plate well), stored verbatim. Genotype: a "
                "NamedAllelePerturbation on SEC14 (YMR079W) under the released variant "
                "name, or the empty genotype for an EV well, on DHY214. Environment: "
                "liquid YPD, duration_hours = the cycle's elapsed seconds / 3600, 8 uM "
                "NPPM 4130-1276 (vendor code, typed inchikey gap) on the '-8uM' wells; "
                "the growth temperature is a typed gap. Reference per (cycle, NPPM): "
                "the parent's reading is not released, a typed gap on the value"
            ),
            page="Supplementary Table 2, sheet 'OD measurements'",
        ),
    },
    "rnai_tolerance_crook2016": {
        "root": "data/torchcell/rnai_tolerance_crook2016",
        # Tables 1-3: 2 + 7 + 2 released rows, one record each.
        "expected_count": 11,
        "background_genes": frozenset(),
        # Absolute readout (#776): the stored value is the released growth rate. The
        # paper releases no control growth rate, so all 11 references carry a typed
        # gap on environment_response (#927).
        "reference_centered": False,
        "expected_gapped_reference": 11,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/crookIdentificationGeneKnockdown2016/"
                "paper.pdf (Tables 1-3) + paper.md + si/ESM1.pdf (raw mirror with "
                "manifest.json, retrieved 2026-11-30)"
            ),
            citation_key="crookIdentificationGeneKnockdown2016",
            sha256="5d7bf217323413ec11352bb015a26f0f63cf93a744f54557013e3222e3ba3e04",
            method=(
                "One EnvironmentResponseExperiment per released row of Tables 1-3. "
                "measurement_type=growth_rate (h^-1), assay_type=liquid_od_growth, "
                "uncertainty stored as a standard_error with n_samples=3. Targets are "
                "stored under the identifier the table releases and are not resolved "
                "against a genome. Record shape and sourcing are documented in "
                "torchcell/datasets/scerevisiae/crook2016.py."
            ),
            page=(
                "Appl Microbiol Biotechnol 2016 100:10005-10018 "
                "(doi:10.1007/s00253-016-7791-2), Tables 1-3"
            ),
        ),
    },
    # Mukherjee 2021 (#mukherjee2021): one record per released colony (Data1, four
    # stores, one quantity each) or Bioscreen culture (Data5); see the ledgers in each
    # store's preprocess/dropped_records.json for the held-out cells.
    "generation_time_mukherjee2021": _mukherjee2021_entry(
        "generation_time_mukherjee2021",
        144079,
        _MUKHERJEE2021_SCANOMATIC_METHOD.replace(
            "{columns}",
            "here CTRL_GT_ABS / AA_GT_ABS, measurement_type=growth_rate in h",
        ),
        absolute=True,
    ),
    "cell_yield_mukherjee2021": _mukherjee2021_entry(
        "cell_yield_mukherjee2021",
        144079,
        _MUKHERJEE2021_SCANOMATIC_METHOD.replace(
            "{columns}",
            "here CTRL_Y_ABS / AA_Y_ABS, measurement_type=cell_yield in cells",
        ),
        absolute=True,
    ),
    "lsc_generation_time_mukherjee2021": _mukherjee2021_entry(
        "lsc_generation_time_mukherjee2021",
        144079,
        _MUKHERJEE2021_SCANOMATIC_METHOD.replace(
            "{columns}",
            "here CTRL_GT_NORM / AA_GT_NORM, measurement_type=log2_ratio, log2 "
            "generation time over the spatial control",
        ),
        absolute=False,
    ),
    "lsc_cell_yield_mukherjee2021": _mukherjee2021_entry(
        "lsc_cell_yield_mukherjee2021",
        144079,
        _MUKHERJEE2021_SCANOMATIC_METHOD.replace(
            "{columns}",
            "here CTRL_Y_NORM / AA_Y_NORM, measurement_type=log2_ratio, log2 yield over "
            "the spatial control",
        ),
        absolute=False,
    ),
    "bioscreen_generation_time_mukherjee2021": _mukherjee2021_entry(
        "bioscreen_generation_time_mukherjee2021",
        2015,
        _MUKHERJEE2021_BIOSCREEN_METHOD.replace(
            "{columns}",
            "here the 'Absolute Generation time' columns *_GT_R*, "
            "measurement_type=growth_rate in h",
        ),
        absolute=True,
    ),
    "bioscreen_lag_time_mukherjee2021": _mukherjee2021_entry(
        "bioscreen_lag_time_mukherjee2021",
        2015,
        _MUKHERJEE2021_BIOSCREEN_METHOD.replace(
            "{columns}",
            "here the 'Absolute Lag' columns *_Lag_R*, measurement_type=lag_time, "
            "units a typed gap (the release prints no time unit for the lag)",
        ),
        absolute=True,
    ),
    "bioscreen_yield_mukherjee2021": _mukherjee2021_entry(
        "bioscreen_yield_mukherjee2021",
        2015,
        _MUKHERJEE2021_BIOSCREEN_METHOD.replace(
            "{columns}",
            "here the 'Absolute Yield' columns *_Yield_R*, "
            "measurement_type=optical_density_yield on the calibrated OD600 scale",
        ),
        absolute=True,
    ),
    "furfural_tolerance_xiao2014": {
        "root": "data/torchcell/furfural_tolerance_xiao2014",
        # 26 released maximum-specific-growth-rate rows (Table 1: 5, Table 2: 4,
        # Table S3: 7, Table S4: 10), one record each; nothing is dropped. Three are
        # the 2.0 g/L furfural no-growth dashes, stored as a qualitative call.
        "expected_count": 26,
        # Absolute rates (h^-1). The release gives each strain's own rate and no
        # separate reference reading, so every reference carries a typed gap on
        # environment_response (the wild-type's rate is itself a record).
        "reference_centered": False,
        "expected_gapped_reference": 26,
        # Table S3 is the no-inhibitor control condition (SC + 20 g/L glucose): 7
        # measured rows with no environmental edit.
        "expected_unperturbed": 7,
        # Table 2 measures two unedited parent strains, HZ848 and W303a, at 0.8 g/L
        # furfural. Both genotypes are empty and they differ only in
        # genome_reference.strain, which the pair key does not read, so the second is
        # counted against the first. They are two released rows of two strains.
        "expected_duplicated_pairs": 1,
        # Six rows print an SD of 0.00 at the tables' two-decimal resolution (Table 1:
        # BAD, siz1D, siz1D-SIZ1; Table 2: HZ848-siz1D; Table S4 1.2 g/L: BAD, siz1D).
        # The released 0 is stored as released.
        "expected_zero_dispersion": 6,
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/xiaoGenomewideRNAiScreen2014/paper.md (the "
                "sha256-pinned OCR of the publisher PDF, Tables 1-2) + si/si1.docx (the "
                "released Additional file 1, Tables S3-S4); https://doi.org/10.1186/"
                "1754-6834-7-78"
            ),
            citation_key="xiaoGenomewideRNAiScreen2014",
            sha256="3ac3d99f39323a1fdcf823b41e7b04c52907922d39848d5d1a6884c62694a77e",
            method=(
                "Maximum specific growth rates (h^-1) of BAD (BY4741 with the S. "
                "castellii ago1/dcr1 RNAi pathway at the delta-site) and its deletion, "
                "RNAi-knockdown, complementation and empty-vector strains, plus HZ848 "
                "and W303a with and without siz1 deleted, in SC at 30 C with 0, 0.8, 1.2 "
                "or 2.0 g/L furfural. The rows are a module literal that the build "
                "audits cell by cell against paper.md and si1.docx before any record is "
                "written. Each value is mean +/- SD of n = 3 ('Results are presented as "
                "mean \u00b1 SD (n = 3).'), stored as sample_sd with "
                "sample_unit=biological_replicate. A deletion or knockdown is a "
                "ReleasedIdentifierPerturbation (released_kind deletion / "
                "rnai_knockdown) under the Table 3 name; the machinery and plasmids are "
                "GeneAdditionPerturbations. A dash at 2.0 g/L ('no obvious cell growth "
                "observed after 72 h incubation') is category=severely_reduced with a "
                "typed gap on the value. Table S5's fermentation parameters are a "
                "different measurement family and are not in this store"
            ),
            page=(
                "Biotechnol Biofuels 2014 7:78, Tables 1-3; Additional file 1 Tables "
                "S3-S4; paper.md sha256=3ac3d99f39323a1fdcf823b41e7b04c52907922d39848d5d"
                "1a6884c62694a77e; si1.docx sha256=e0fb2efbc3b4088ecca09f2b9b726b8511b44"
                "a341f9dd4b2e37f69021be6c4da"
            ),
        ),
    },
    "growth_rate_fong2005": {
        "root": "data/torchcell/growth_rate_fong2005",
        # Fong 2005 Table I: the Min and Max growth rate of each of the 11 evolved
        # deletion lineages (22) plus the unevolved wild type's one value. An absolute
        # rate (1/h), so the reference states the wild type's own 0.48; the one shared
        # anaerobic M9 glucose condition carries no environmental edit.
        "expected_count": 23,
        "reference_centered": False,
        "allowed_measurement_types": frozenset({"growth_rate"}),
        "expected_unperturbed": 23,
        # Table I states a Min and a Max for each evolved lineage, so each of the 11
        # lineages has two records of one (study, strain, condition) triple (measured
        # on a trial build, 2026-12-17: 23 records, 12 unique triples).
        "expected_duplicated_pairs": 11,
        "background_genes": frozenset(),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/fongSilicoDesignAdaptive2005c/paper.md "
                "(Table I, MinerU OCR of the article PDF)"
            ),
            citation_key="fongSilicoDesignAdaptive2005c",
            method=(
                "One EnvironmentResponseExperiment per stated Table I Min and Max "
                "growth rate (1/h) of MG1655 and its evolved deletion lineages in "
                "anaerobic M9 with 2 g/L glucose; reference = the unevolved wild "
                "type's 0.48 1/h"
            ),
            page="doi:10.1002/bit.20542; Table I",
        ),
    },
}


def verify_environment_response_entry(
    name: str, data_root: str, *, hosts: dict[tuple[str, ...], _Host] | None = None
) -> VerificationReport:
    """Verify ONE ``ENVIRONMENT_RESPONSE_DATASETS`` entry (L0-L4) and return its report.

    The body of :func:`run_environment_response`'s loop, so a single registered store can
    be verified the way the family run verifies it (a loader's ``verify_build`` calls
    this, which is what ``build_dataset_lmdb --verify`` resolves). ``hosts`` caches the
    gene universes across a family run; a single call builds its own.

    An entry may declare an ABSOLUTE readout (#776): ``reference_centered: False`` makes
    the reference rule check that each reference states its own finite value on the
    record's scale instead of 0, and ``expected_unperturbed`` is how many records are a
    measured base condition with no environmental edit. Both default to the relative
    readout every other entry is (0 at the control, no unperturbed record).

    An entry may instead declare a RATIO readout: ``reference_unit_scaled: True`` runs
    the ratio branch, whose reference is exactly 1.0 (the unit control of a readout that
    divides by a control of the same run).

    ``expected_gapped_reference`` (#927, absolute readouts only) is how many records
    reference a control whose reading the source does not release (a typed gap on the
    reference value); it defaults to 0.
    """
    spec = ENVIRONMENT_RESPONSE_DATASETS[name]
    hosts = {} if hosts is None else hosts
    abs_root = osp.join(data_root, spec["root"])
    background = spec.get("background_genes", frozenset())
    if spec.get("stream"):
        # Large dataset: single-pass, memory-bounded verification (never materialized).
        # The count oracle is read BEFORE the store is opened, as it was when this
        # branch passed the spec straight through: a streaming spec with no
        # expected_count is a registry error and says so without touching the LMDB.
        expected_count = spec["expected_count"]
        reference = _first_genome_reference(abs_root)
        host = _host_for_dataset(
            name, (_reference_assembly_set(reference),), reference, data_root, hosts
        )
        report = verify_environment_response_dataset_streaming(
            stream_records(abs_root),
            dataset_name=name,
            provenance=spec["provenance"],
            expected_count=expected_count,
            sgd_genes=host.universe,
            background_genes=background,
            gene_universe_label=host.label,
            min_containment=MIN_RNASEQ_GENE_CONTAINMENT,
            resolve_gene_name=host.resolve_gene_name,
            reference_centered=spec.get("reference_centered", True),
            reference_unit_scaled=spec.get("reference_unit_scaled", False),
            expected_unperturbed=spec.get("expected_unperturbed", 0),
            expected_gapped_reference=spec.get("expected_gapped_reference", 0),
            expected_zero_dispersion=spec.get("expected_zero_dispersion", 0),
            expected_duplicated_pairs=spec.get("expected_duplicated_pairs", 0),
        )
    else:
        records = load_records(abs_root)
        host = _host_for_dataset(
            name,
            _dataset_assembly_sets(records),
            records[0]["reference"]["genome_reference"],
            data_root,
            hosts,
        )

        def verify(
            subset: list[dict[str, Any]], declared: Mapping[str, Any]
        ) -> VerificationReport:
            return verify_environment_response_dataset(
                subset,
                dataset_name=name,
                provenance=spec["provenance"],
                expected_count=declared.get("expected_count", len(subset)),
                background_genes=background,
                resolve_gene_name=host.resolve_gene_name,
                sgd_genes=host.universe,
                gene_universe_label=host.label,
                min_containment=MIN_RNASEQ_GENE_CONTAINMENT,
                reference_centered=declared.get("reference_centered", True),
                reference_unit_scaled=declared.get("reference_unit_scaled", False),
                expected_unperturbed=declared.get("expected_unperturbed", 0),
                expected_gapped_reference=declared.get("expected_gapped_reference", 0),
                expected_zero_dispersion=declared.get("expected_zero_dispersion", 0),
                expected_duplicated_pairs=declared.get("expected_duplicated_pairs", 0),
                allowed_measurement_types=declared.get("allowed_measurement_types"),
                zero_dispersion_at_zero_value=declared.get(
                    "zero_dispersion_at_zero_value", False
                ),
            )

        if "readouts" in spec:
            by_readout = records_by_readout(records)
            report = merge_readout_reports(
                name,
                spec["provenance"],
                {
                    readout: verify(by_readout.get(readout, []), declared)
                    for readout, declared in spec["readouts"].items()
                },
                observed={r: len(rows) for r, rows in by_readout.items()},
                expected_count=spec["expected_count"],
            )
        else:
            report = verify(records, spec)
    return report


def records_by_readout(
    records: Sequence[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Records grouped by their phenotype's ``measurement_type`` value, in store order."""
    out: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        readout = str(record["experiment"]["phenotype"]["measurement_type"])
        out.setdefault(readout, []).append(record)
    return out


def merge_readout_reports(
    dataset_name: str,
    provenance: Provenance,
    reports: Mapping[str, VerificationReport],
    *,
    observed: Mapping[str, int],
    expected_count: int,
) -> VerificationReport:
    """One report for a store that holds more than one readout (a ``readouts`` entry).

    A source table can release two assays of the same strains side by side (Douglas
    2012 Table S14: a growth-curve fitness score, 1.0 at its control, and a spot
    dilution call). Each readout has its own reference and its own baseline, so the
    family's rules are run on each readout's records under that readout's own
    declarations, and this folds the per-readout reports into one: a rule holds only
    when it holds for every readout, and its message and details name each readout.
    Rule names are unchanged, so each keeps its gate or report class.

    ``count`` is replaced by the store-level row: it holds only when every declared
    readout has its declared count, the store total is ``expected_count``, and the
    store carries no readout the entry does not declare (``observed`` is the store's
    own count per readout). Within one readout ``measurement_type_consistent`` is the
    ordinary single-type rule.
    """
    merged = VerificationReport(dataset_name=dataset_name, provenance=provenance)
    by_rule: dict[str, list[tuple[str, LevelResult]]] = {}
    for readout, report in reports.items():
        for result in report.results:
            by_rule.setdefault(result.name, []).append((readout, result))
    undeclared = {r: n for r, n in observed.items() if r not in reports}
    total = sum(observed.values())
    for rule, parts in by_rule.items():
        passed = all(result.passed for _, result in parts)
        message = "; ".join(f"{readout}: {result.message}" for readout, result in parts)
        details: dict[str, Any] = {readout: result.details for readout, result in parts}
        if rule == "count":
            passed = passed and not undeclared and total == expected_count
            message = (
                f"observed {total}, expected {expected_count} ({message}); "
                f"undeclared readouts: {undeclared}"
            )
            details = {
                "observed": total,
                "expected": expected_count,
                "readouts": details,
                "undeclared_readouts": undeclared,
            }
        merged.add(
            LevelResult(
                level=parts[0][1].level,
                name=rule,
                passed=passed,
                message=message,
                details=details,
            )
        )
    return merged


def run_environment_response(data_root: str) -> bool:
    """Verify environment-response datasets (L0-L4) and write reports. True if all pass.

    The gene universe, the canonical-name resolver and the name the L4 containment row
    gives that universe all belong to the HOST a dataset's own records are written
    against, selected the way :func:`run_fitness` and :func:`run_rnaseq` select theirs.
    Before this, every registered dataset was handed the S288C universe and the S288C
    resolver, so a bacterial dataset could not be registered here at all: its locus tags
    would have been resolved against yeast and failed containment for the wrong reason.
    Every dataset registered today is yeast, so no row changes; what changes is that a
    bacterial one can now be added.

    The streamed datasets pick their host from their first record (see
    :func:`_first_genome_reference`); the materialized ones from all of theirs.
    """
    hosts: dict[tuple[str, ...], _Host] = {}
    all_passed = True
    for name, spec in ENVIRONMENT_RESPONSE_DATASETS.items():
        abs_root = osp.join(data_root, spec["root"])
        report = verify_environment_response_entry(name, data_root, hosts=hosts)
        out = _write_report(report, osp.join(abs_root, "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# Single-mutant fitness datasets
# --------------------------------------------------------------------------- #
FITNESS_DATASETS: dict[str, dict[str, Any]] = {
    "smf_oduibhir2014": {
        "root": "data/torchcell/smf_oduibhir2014",
        "expected_count": 1312,
        "provenance": Provenance(
            source_uri="https://doi.org/10.15252/msb.20145172",
            citation_key="oduibhirCellCyclePopulation2014",
            method=(
                "per-deletion relative growth: fitness = 2^(-log2relT) where log2relT = "
                "log2(doubling_mut/doubling_wt) (Supplementary Dataset S2); WT == 1.0, "
                "sick < 1 (matches stored Costanzo SMF convention); n_samples=2 biological "
                "replicate cultures, no released per-strain SE"
            ),
            page="Mol Syst Biol 10:732; Supplementary Dataset S2 'data set 2.txt'",
            sha256=("37ef19ee249c64c0557c84870e59b2fd7a8bbaf14371fd355775e650f2a39f1c"),
        ),
    },
    "smf_baryshnikova2010": {
        "root": "data/torchcell/smf_baryshnikova2010",
        # All 6023 released alleles (#1045; == baryshnikova2010.EXPECTED_RECORDS, kept
        # literal here because this module must not import loaders).
        "expected_count": 6023,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/baryshnikovaQuantitativeAnalysisFitness2010/"
                "data/SupplementaryData1_SMF.xls (Springer ESM MOESM168, retrieved and "
                "re-hashed before deposit)"
            ),
            citation_key="baryshnikovaQuantitativeAnalysisFitness2010",
            method=(
                "genome-scale SGA single-mutant fitness (Supplementary Data 1, sheet "
                "S1_SMF_standard_100209, publisher xls from Springer ESM MOESM168 deposited "
                "in torchcell-raw/baryshnikovaQuantitativeAnalysisFitness2010): "
                "WT-normalized so the fitness distribution mode == 1.0; uncertainty = "
                "bootstrap SE of the median (SI Note 1); n_samples=80 control screens is "
                "stored for the 4635 ARRAY-side kanMX deletions only, the 1388 query-side "
                "(_damp/_tsq) rows carry a typed ProvenanceGap on n_samples; environment = "
                "SGA_DM_SELECTION at 30 C for deletions and DAmP (Tong and Boone 2006 SGA "
                "protocol step 18) and at 26 C for the TS alleles (Costanzo 2016 SI "
                "semipermissive final selection, back-solved against Costanzo's 26/30 C "
                "SMF columns on 291 shared strain ids); all 6023 released alleles stored "
                "(#1045), with the raw allele id on strain_id so the TS allelic series "
                "stays distinct; each value is the authors' median over control screens "
                "(aggregate-only release, #1178 review)"
            ),
            page="Nat Methods 7:1017; Supplementary Data 1 sheet 'S1_SMF_standard_100209'",
            sha256="086bfadf2684f28940500dd87e3be74c53a957448d2016f7a02370540da8a04e",
        ),
    },
    # The first BACTERIAL fitness dataset in this registry: its L4 universe and its
    # canonical-name resolver come from the MG1655 assembly its own records pin, not
    # from S288C (``_host_for_dataset``).
    "growth_auc_rapp2026": {
        "root": "data/torchcell/growth_auc_rapp2026",
        # Table S2's 1,515 library genes, phnE among them: since #753 its released
        # b4104 is stored as the one locus the pinned MG1655 annotation lists it as a
        # /gene_synonym of, the pseudogene b4583, on a locus_tag_synonym mapping.
        "expected_count": 1515,
        "provenance": Provenance(
            source_uri="torchcell-raw/rappMetabolomeColiCRISPRi2026/data/si3.xlsx",
            citation_key="rappMetabolomeColiCRISPRi2026",
            sha256=("bc7ff53a40a51c955eb599062f3da05cf8ad906b31d45f2acdca89e8bfca7239"),
            method=(
                "trapezoid area under the released 181-point OD600 curve (0-30 h at 10 "
                "min spacing), the mean of the strain's three cultures over the grand "
                "mean of the 48 control cultures; the paper's own statistic (MATLAB "
                "trapz.m), whose AUC < 18 growth-defect split reproduces to within one "
                "strain (measured 490/1,025 against the reported 489/1,026); "
                "uncertainty = the sample SD of the three replicate ratios"
            ),
            page="Cell Syst 2026 Table S2 (mmc3.xlsx, sheet Table_S2)",
        ),
    },
    # --- begin #889: the Costanzo 2016 and Kuzmin 2018/2020 fitness stores ----------- #
    # Each count is the release's, derived by
    # experiments/036-dataset-fixes-before-kg-build/scripts/no_verifier_store_release_counts.py
    # (results/no_verifier_store_release_counts.json). Every store streams: the eager
    # path validates against the 33-way ExperimentType union at 85 records/s, which is
    # 68 hours for dmf_costanzo2016; the streaming twin validates each record as the
    # FitnessExperiment it declares.
    "smf_costanzo2016": {
        "root": "data/torchcell/smf_costanzo2016",
        # one record per (strain, temperature) cell of the SMF spreadsheet that states
        # both a fitness and a stddev, duplicate cells removed
        "expected_count": 20484,
        "stream": True,
        "experiment_class": "FitnessExperiment",
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/data/torchcell/smf_costanzo2016/raw/"
                "strain_ids_and_single_mutant_fitness.xlsx (Data File S1 archive, "
                "thecellmap.org/costanzo2016)"
            ),
            citation_key="costanzoGlobalGeneticInteraction2016",
            sha256="3b9d3351cdde8ee90832797193a1e8838be3ce6778b3761a9e57db2d3a6a9ccc",
            method=(
                "one record per (strain, temperature) cell of the single-mutant fitness "
                "spreadsheet with a stated fitness and stddev at 26 or 30 C; uncertainty "
                "= the released stddev as a bootstrap SE; aggregate-only release (the "
                "authors' mean over control screens); n_samples = 350 screens for an "
                "array strain whose estimate is the array collection's alone, 17 for "
                "every other record (si1.md line 94, #1203)"
            ),
            page="Science 353:aaf1420, Data File S1 (strain ids and single mutant fitness)",
        ),
    },
    "dmf_costanzo2016": {
        "root": "data/torchcell/dmf_costanzo2016",
        # every row of the four Data File S1 interaction tables
        "expected_count": 20705612,
        "stream": True,
        "experiment_class": "FitnessExperiment",
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/data/torchcell/dmf_costanzo2016/raw/{SGA_DAmP,SGA_ExE,"
                "SGA_ExN_NxE,SGA_NxN}.txt (Data File S1, thecellmap.org/costanzo2016)"
            ),
            citation_key="costanzoGlobalGeneticInteraction2016",
            sha256="c413d1bfab7e79a2db142ba3e43572411216f24c23df71bb1e180163da1304ae",
            method=(
                "one record per Data File S1 row: double mutant fitness and its "
                "standard deviation (sample SD over 4 colonies) at the row's array type "
                "and temperature; sha256 above is SGA_NxN.txt, the four pins are in "
                "GENE_INTERACTION_DATASETS['dmi_costanzo2016']"
            ),
            page="Science 353:aaf1420, Data File S1 (pair-wise interaction format)",
        ),
    },
    "smf_kuzmin2018": {
        "root": "data/torchcell/smf_kuzmin2018",
        # the 1,181 array strains (each states an array SMF) + the 361 of 364 digenic
        # query STRAINS that state a query fitness (mad2, set1, srn2 have two each)
        "expected_count": 1542,
        "stream": True,
        "experiment_class": "FitnessExperiment",
        "provenance": Provenance(
            source_uri="$DATA_ROOT/data/torchcell/smf_kuzmin2018/raw/aao1729_data_s1.tsv",
            citation_key="kuzminSystematicAnalysisComplex2018",
            sha256="c82b60f98590071fcb07b74b672958a5863b58e03b78631e6235cb664ee82afb",
            method=(
                "single-mutant fitness of the array strains (column 10) and of the "
                "digenic single-mutant query strains (column 9) of Additional Data S1"
            ),
            page="Science 360:eaao1729, Additional Data S1",
        ),
    },
    "dmf_kuzmin2018": {
        "root": "data/torchcell/dmf_kuzmin2018",
        # 410,399 digenic rows + the 172 trigenic double-mutant query strains that
        # state a query fitness
        "expected_count": 410571,
        "stream": True,
        "experiment_class": "FitnessExperiment",
        "provenance": Provenance(
            source_uri="$DATA_ROOT/data/torchcell/dmf_kuzmin2018/raw/aao1729_data_s1.tsv",
            citation_key="kuzminSystematicAnalysisComplex2018",
            sha256="c82b60f98590071fcb07b74b672958a5863b58e03b78631e6235cb664ee82afb",
            method=(
                "combined mutant fitness (column 11) and SD (column 12) of every "
                "digenic row of Additional Data S1, plus the query fitness (column 9) "
                "of each distinct trigenic double-mutant query strain"
            ),
            page="Science 360:eaao1729, Additional Data S1",
        ),
    },
    "tmf_kuzmin2018": {
        "root": "data/torchcell/tmf_kuzmin2018",
        # every trigenic row
        "expected_count": 91111,
        "stream": True,
        "experiment_class": "FitnessExperiment",
        "provenance": Provenance(
            source_uri="$DATA_ROOT/data/torchcell/tmf_kuzmin2018/raw/aao1729_data_s1.tsv",
            citation_key="kuzminSystematicAnalysisComplex2018",
            sha256="c82b60f98590071fcb07b74b672958a5863b58e03b78631e6235cb664ee82afb",
            method=(
                "combined mutant fitness (column 11) and SD (column 12) of every "
                "trigenic row of Additional Data S1"
            ),
            page="Science 360:eaao1729, Additional Data S1",
        ),
    },
    "smf_kuzmin2020": {
        "root": "data/torchcell/smf_kuzmin2020",
        # the 472 of Table S5's 480 single-mutant rows that state a fitness
        "expected_count": 472,
        "stream": True,
        "experiment_class": "FitnessExperiment",
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/data/torchcell/smf_kuzmin2020/raw/aaz5667-Table-S5.xlsx"
            ),
            citation_key="kuzminExploringWholegenomeDuplicate2020",
            sha256="632405396de8e78807c6e94023780344ff53b2bfe4579a2a7609a4309693c6c0",
            method="the 'Single mutant' rows of Table S5 that state a fitness",
            page="Science 368:eaaz5667, Table S5",
        ),
    },
    "dmf_kuzmin2020": {
        "root": "data/torchcell/dmf_kuzmin2020",
        # 632,797 Tables S1 + S3 digenic rows + the 201 of 240 trigenic double-mutant
        # query strains whose fitness Table S5 states
        "expected_count": 632998,
        "stream": True,
        "experiment_class": "FitnessExperiment",
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/data/torchcell/dmf_kuzmin2020/raw/"
                "aaz5667-Table-S{1,3,5}.xlsx"
            ),
            citation_key="kuzminExploringWholegenomeDuplicate2020",
            sha256="4180577d53d5012c6c747227cbeca8a2d09f59bd8028d3bb2f5fd84601c77def",
            method=(
                "combined mutant fitness and SD of every digenic row of Tables S1 (main "
                "screen) and S3 (pilot screens), each tagged with its screen, plus the "
                "Table S5 fitness of each distinct trigenic double-mutant query strain; "
                "sha256 above is Table S1"
            ),
            page="Science 368:eaaz5667, Tables S1, S3, S5",
        ),
    },
    "tmf_kuzmin2020": {
        "root": "data/torchcell/tmf_kuzmin2020",
        # Tables S1 + S3 trigenic rows
        "expected_count": 301798,
        "stream": True,
        "experiment_class": "FitnessExperiment",
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/data/torchcell/tmf_kuzmin2020/raw/aaz5667-Table-S{1,3}.xlsx"
            ),
            citation_key="kuzminExploringWholegenomeDuplicate2020",
            sha256="4180577d53d5012c6c747227cbeca8a2d09f59bd8028d3bb2f5fd84601c77def",
            method=(
                "combined mutant fitness and SD of every trigenic row of Tables S1 and "
                "S3, each tagged with its screen; sha256 above is Table S1"
            ),
            page="Science 368:eaaz5667, Tables S1 and S3",
        ),
    },
    # --- end #889 --------------------------------------------------------------------- #
}


def run_fitness(data_root: str) -> bool:
    """Verify single-mutant fitness datasets (L0-L4) and write reports. True if all pass.

    The gene universe and the canonical-name resolver belong to the HOST a dataset's own
    records are written against (plan section 5 item 8): a bacterial fitness dataset's
    locus tags resolved against S288C would fail every record for the wrong reason. Both
    are built once per assembly set and reused, since each construction reads the tier.
    """
    hosts: dict[tuple[str, ...], _Host] = {}
    all_passed = True
    for name, spec in FITNESS_DATASETS.items():
        abs_root = osp.join(data_root, spec["root"])
        if spec.get("stream"):
            # #889: single pass, each record validated as its declared class.
            reference = _first_genome_reference(abs_root)
            streamed_host = _host_for_dataset(
                name, (_reference_assembly_set(reference),), reference, data_root, hosts
            )
            streamed = verify_fitness_dataset_streaming(
                stream_records(abs_root),
                dataset_name=name,
                provenance=spec["provenance"],
                expected_count=spec["expected_count"],
                experiment_class=spec["experiment_class"],
                resolve_gene_name=streamed_host.resolve_gene_name,
                sgd_genes=streamed_host.universe,
                gene_universe_label=streamed_host.label,
                min_containment=MIN_RNASEQ_GENE_CONTAINMENT,
            )
            out = _write_report(streamed, osp.join(abs_root, "preprocess"))
            print(streamed.summary())
            print(f"  -> wrote {out}\n")
            all_passed = all_passed and streamed.passed
            continue
        records = load_records(abs_root)
        host = _host_for_dataset(
            name,
            _dataset_assembly_sets(records),
            records[0]["reference"]["genome_reference"],
            data_root,
            hosts,
        )
        report = verify_fitness_dataset(
            records,
            dataset_name=name,
            provenance=spec["provenance"],
            expected_count=spec.get("expected_count", len(records)),
            resolve_gene_name=host.resolve_gene_name,
            sgd_genes=host.universe,
            gene_universe_label=host.label,
            min_containment=MIN_RNASEQ_GENE_CONTAINMENT,
        )
        out = _write_report(report, osp.join(abs_root, "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# Segregant growth datasets (haplotype-mosaic genotypes)
# --------------------------------------------------------------------------- #
SEGREGANT_GROWTH_DATASETS: dict[str, dict[str, Any]] = {
    "bloom2019": {
        "root": "data/torchcell/bloom2019",
        "raw_mirror": "torchcell-raw/bloomRareVariantsContribute2019",
        # the member index is resolved from the genomes tier (Peter 2018 set)
        "assembly_index": "1011Assemblies.tar.gz.member_index.tsv",
        # 13,950 segregants x 40 released columns: 38 conditions, the YPD condition
        # once per phenotyping round (YPD;;1/2/3, replicate_id 1/2/3); 4NQO was
        # removed upstream.
        "expected_count": 558000,
        "provenance": Provenance(
            source_uri="https://doi.org/10.7554/eLife.49212",
            citation_key="bloomRareVariantsContribute2019",
            method=(
                "16 biparental crosses of 1011-collection strains, 13,950 haploid "
                "segregants genotyped by R/qtl argmax hard calls (released "
                "genotype_<cross>.tsv.gz, 1 = parent 1 / 2 = parent 2) and encoded as "
                "haplotype-block mosaics; 38 end-point colony-growth conditions from "
                "phenotypes.tsv.gz: 36 are residuals of colony mean radius regressed on "
                "the same-batch control plate (process_images.R), 2 are absolute radii, "
                "the YPD control stored once per phenotyping round (YPD;;1/2/3); "
                "duplicate plates averaged, missing cells mean-imputed (mapping.R); "
                "raw mirror torchcell-raw/bloomRareVariantsContribute2019 with manifest.json "
                "(Dropbox share zip sha256 78ded0db..., xls sha256 990e7516..., eLife XML "
                "sha256 0cfa345e..., code at joshsbloom/yeast-16-parents c913c9ae)"
            ),
            page="eLife 8:e49212; Methods 'Phenotyping by endpoint colony growth'; Figure 1 source data 1",
            sha256=("3942dbbc9280536f90cf4fc41ce39649cd2c638be623706a152b3a5406765575"),
        ),
    },
    "segregant_growth_bloom2013": {
        "root": "data/torchcell/segregant_growth_bloom2013",
        "raw_mirror": "torchcell-raw/bloomFindingSourcesMissing2013",
        "library": "torchcell-library",
        # the member index is resolved from the genomes tier (Peter 2018 set)
        "assembly_index": "1011Assemblies.tar.gz.member_index.tsv",
        # The release is one value per replicate slot, so the Bloom 2019 gate (one
        # value per segregant-by-column cell, sixteen crosses) does not describe it;
        # the loader's verify_build runs ``segregant_growth_replicates``.
        "verify_build_module": "torchcell.datasets.scerevisiae.bloom2013",
        # pheno_raw.Rdata: 96,745 replicate slots over 1,008 segregants x 46 traits,
        # of which 87,456 hold a value (one record each); 9,289 slots are NA.
        "expected_count": 87456,
        "provenance": Provenance(
            source_uri="https://doi.org/10.1038/nature11867",
            citation_key="bloomFindingSourcesMissing2013",
            method=(
                "1,008 haploid segregants of a BY x RM cross genotyped at 11,623 "
                "markers (released BYxRM_GenoData.txt, B = BY / R = RM hard calls) and "
                "encoded as haplotype-block mosaics; 46 end-point colony-size traits "
                "from pheno_raw.Rdata, one record per released replicate value: 44 are "
                "residuals of colony size regressed on the same strain's growth on "
                "control media, 2 (YPD, YNB) are the unregressed control colony sizes; "
                "the mean table BYxRM_PhenoData.txt is re-derived from the stored "
                "replicates, not stored; conditions from Supplementary Table 1 "
                "(si3.xls sha256 3ceb7fd3...); raw mirror "
                "torchcell-raw/bloomFindingSourcesMissing2013 (pheno_raw.Rdata sha256 "
                "8dd1f28f..., BYxRM_GenoData.txt sha256 b1bd3528..., "
                "BYxRM_PhenoData.txt sha256 f2147bda..., R_code.zip sha256 df223bb1...)"
            ),
            page=(
                "Nature 494:234 (doi:10.1038/nature11867); Methods; Supplementary "
                "Table 1; http://genomics-pubs.princeton.edu/YeastCross_BYxRM/data.shtml"
            ),
            sha256=("8dd1f28f6467a0a3e9fa9817ad81f1d8a53efa225928cc28f7eb0b83b6b7a63a"),
        ),
    },
    # Sadhu 2016: three colony-radius stores released per replicate. Neither the
    # Bloom 2019 gate nor the Bloom 2013 one reads this release (a trait -> strain ->
    # replicate-vector list, and three-state diploid marker matrices), so the loader
    # module's ``verify_build`` runs ``mosaic_growth_replicates``.
    "diploid_mosaic_growth_sadhu2016": {
        "root": "data/torchcell/diploid_mosaic_growth_sadhu2016",
        "verify_build_module": "torchcell.datasets.scerevisiae.sadhu2016",
        "raw_mirror": "torchcell-raw/sadhuCRISPRdirectedMitoticRecombination2016a",
        # phenos.RData Lpheno: 13,056 replicate slots over 384 lines x 16 traits, of
        # which 11,134 hold a value (one record each); all 384 lines are genotyped.
        "expected_count": 11134,
        "provenance": Provenance(
            source_uri="https://doi.org/10.1126/science.aaf5124",
            citation_key="sadhuCRISPRdirectedMitoticRecombination2016a",
            method=(
                "384 diploid lines of a BY x RM hybrid made homozygous distal to a "
                "Cas9 cut on chromosome VII left arm, called at 40,742 markers "
                "(BYxRM_LOH_segs.RData, 0 = BY/BY, 1 = BY/RM, 2 = RM/RM) and encoded "
                "as three-state diploid mosaics with the designed cut of each line's "
                "group (cut_sites.csv); 16 traits from the Lpheno list of "
                "phenos.RData: end-point colony radius in image pixels (EBImage s.radius.mean, not plate-normalized), one record per released replicate value; raw mirror torchcell-raw/sadhuCRISPRdirectedMitoticRecombination2016a (code release joshsbloom/crispr_loh at add64318)"
            ),
            page=(
                "Science 352:1113 (doi:10.1126/science.aaf5124); Supplementary "
                "Materials and Methods; full_panel/README of the code release"
            ),
            sha256="8e5012202ab5a80726342dc851c701f154e16045aefd6bc064095c4eeb910c5a",
        ),
    },
    "fine_mapping_mosaic_growth_sadhu2016": {
        "root": "data/torchcell/fine_mapping_mosaic_growth_sadhu2016",
        "verify_build_module": "torchcell.datasets.scerevisiae.sadhu2016",
        "raw_mirror": "torchcell-raw/sadhuCRISPRdirectedMitoticRecombination2016a",
        # Lphenos.RData: 7,680 replicate slots over 384 lines x 9 traits, 6,733 with a
        # value; 472 of those belong to 26 lines the genotype matrix (358 lines) does
        # not hold and are held out, leaving 6,261 records.
        "expected_count": 6261,
        "provenance": Provenance(
            source_uri="https://doi.org/10.1126/science.aaf5124",
            citation_key="sadhuCRISPRdirectedMitoticRecombination2016a",
            method=(
                "358 genotyped diploid lines of the fine-mapping panel (recombination "
                "events targeted within the manganese QTL interval), called at 40,647 "
                "markers (LOH.384.BYxRM.fm.w.Sanger.RData, 0 = BY/BY, 1 = BY/RM, "
                "2 = RM/RM) and encoded as three-state diploid mosaics; the release "
                "states no cut site per line; 9 traits from Lphenos.RData: end-point "
                "colony radius in image pixels (EBImage s.radius.mean, not plate-normalized), one record per released replicate value; raw mirror torchcell-raw/sadhuCRISPRdirectedMitoticRecombination2016a (code release joshsbloom/crispr_loh at add64318)"
            ),
            page=(
                "Science 352:1113 (doi:10.1126/science.aaf5124); Supplementary "
                "Materials and Methods; fine_mapping/README of the code release"
            ),
            sha256="5d751c35436dcb3655ab75b67e1632a16edf0d982c3974364f41647b08b2784a",
        ),
    },
    "nguyenba2022": {
        "root": "data/torchcell/nguyenba2022",
        # another release layout than Bloom 2019 (a genotype posterior per strain, one
        # phenotype file per environment), so its gate is the loader module's
        # ``verify_build`` (``torchcell.verification.segregant_barcode_fitness``)
        "verify_build_module": "torchcell.datasets.scerevisiae.nguyenba2022",
        "raw_mirror": "torchcell-raw/nguyenbaBarcodedBulkQTL2022",
        # 99,950 strains x 18 environment files = 1,799,100 released rows, of which
        # 38,627 print nan (no fitness inferred) and are not stored
        "expected_count": 1760473,
        "provenance": Provenance(
            source_uri="https://doi.org/10.7554/eLife.73983",
            citation_key="nguyenbaBarcodedBulkQTL2022",
            method=(
                "barcoded bulk QTL (BB-QTL) panel of 99,950 haploid BY4741 x RM11-1a "
                "segregants; per strain and environment the maximum-likelihood "
                "relative fitness of its barcode lineage in a pooled serial-dilution "
                "competition with its released standard error (pheno_data_<env>.txt.gz, "
                "18 environments), and the strain's HMM posterior P(RM) at 41,594 SNPs "
                "(geno_data_1..5.txt.gz) encoded as haplotype blocks on a 0.05 grid; "
                "Dryad 10.5061/dryad.1rn8pk0vd fetched through Zenodo record 6565864; "
                "raw mirror torchcell-raw/nguyenbaBarcodedBulkQTL2022 with "
                "manifest.json (README.txt sha256 below)"
            ),
            page="eLife 11:e73983; Table 1; Methods 'Strains', 'Bulk phenotyping'; "
            "Appendix 2; Dryad README.txt",
            sha256="a4514d32d5fd3058130b05ce4172c10fd3ce20238810e52ab13bffd38ca5612f",
        ),
    },
    "segregant_growth_sadhu2016": {
        "root": "data/torchcell/segregant_growth_sadhu2016",
        "verify_build_module": "torchcell.datasets.scerevisiae.sadhu2016",
        "raw_mirror": "torchcell-raw/sadhuCRISPRdirectedMitoticRecombination2016a",
        # phenos.RData Spheno: 22,272 replicate slots over 768 segregants x 19 traits,
        # 20,387 with a value; 263 of those belong to 8 strains the segregant matrix
        # does not hold and are held out, leaving 20,124 records.
        "expected_count": 20124,
        "provenance": Provenance(
            source_uri="https://doi.org/10.1126/science.aaf5124",
            citation_key="sadhuCRISPRdirectedMitoticRecombination2016a",
            method=(
                "760 genotyped haploid BY x RM segregants (Bloom 2013 panel) "
                "phenotyped beside the LOH panel, hard calls at 28,220 markers "
                "(1000BYxRM_with_names.RData, -1 = BY, 1 = RM) encoded as "
                "haplotype-block mosaics; 19 traits from the Spheno list of "
                "phenos.RData: end-point colony radius in image pixels (EBImage s.radius.mean, not plate-normalized), one record per released replicate value; raw mirror torchcell-raw/sadhuCRISPRdirectedMitoticRecombination2016a (code release joshsbloom/crispr_loh at add64318)"
            ),
            page=(
                "Science 352:1113 (doi:10.1126/science.aaf5124); Supplementary "
                "Materials and Methods; full_panel/README of the code release"
            ),
            sha256="8e5012202ab5a80726342dc851c701f154e16045aefd6bc064095c4eeb910c5a",
        ),
    },
}


def run_segregant_growth(data_root: str) -> bool:
    """Verify segregant growth datasets (L0-L4) and write reports. True if all pass."""
    from torchcell.sequence.genome.scerevisiae import SCerevisiaeGenome

    sgd_genes = _sgd_gene_set(data_root)
    genome = SCerevisiaeGenome(
        genome_root=osp.join(data_root, "data/sgd/genome"),
        go_root=osp.join(data_root, "data/go"),
        overwrite=False,
    )
    all_passed = True
    for name, spec in SEGREGANT_GROWTH_DATASETS.items():
        abs_root = osp.join(data_root, spec["root"])
        if spec.get("verify_build_module"):
            module = importlib.import_module(spec["verify_build_module"])
            report = module.verify_build(abs_root, data_root=data_root)
            out = _write_report(report, osp.join(abs_root, "preprocess"))
            print(report.summary())
            print(f"  -> wrote {out}\n")
            all_passed = all_passed and report.passed
            continue
        report = verify_segregant_growth_streaming(
            stream_records(abs_root),
            dataset_name=name,
            provenance=spec["provenance"],
            expected_count=spec["expected_count"],
            raw_dir=osp.join(abs_root, "raw"),
            raw_mirror=osp.join(data_root, spec["raw_mirror"]),
            assembly_index_path=resolve(
                PETER2018_1011, spec["assembly_index"], data_root=data_root
            ),
            genome=genome,
            sgd_genes=sgd_genes,
            gene_set=segregant_gene_set(osp.join(abs_root, "preprocess")),
        )
        out = _write_report(report, osp.join(abs_root, "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# Natural-isolate environment response (Peter 2018 phenome, yeast wave 1): an
# isolate's genotype is ~5,000 perturbations off S288C shared by every condition,
# so the screened-deletion rules of the environment-response family do not hold.
# --------------------------------------------------------------------------- #
NATURAL_ISOLATE_RESPONSE_DATASETS: dict[str, dict[str, Any]] = {
    "isolate_growth_peter2018": {
        "root": "data/torchcell/isolate_growth_peter2018",
        "raw_mirror": "torchcell-raw/peterGenomeEvolution10112018",
        # 971 phenotyped isolates x 35 released conditions; the YPD 30 C control is the
        # ratio's denominator and is not released as a value.
        "expected_count": 33985,
        # measured on the 2026-10-11 build: see the dataset's dendron note
        "min_s288c_containment": MIN_PETER_S288C_CONTAINMENT,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/peterGenomeEvolution10112018/data/"
                "phenoMatrix_35ConditionsNormalizedByYPD.tab.gz (raw mirror; retrieved "
                "from http://1002genomes.u-strasbg.fr/files/, md5 equal to the host's "
                "md5.txt)"
            ),
            citation_key="peterGenomeEvolution10112018",
            sha256="7696369a6ad4ea98ed99708b2df59a2916ae34846f909648f241c1194c7347d9",
            method=(
                "growth ratio of 971 natural isolates on 35 solid-medium conditions over "
                "the same isolate on YPD 30 C (end-point colony size, Gitter, 40 h); "
                "conditions from Supplementary Table 2 (si/si3.xls sha256 b11de13b...); "
                "genotype per isolate off S288C built by torchcell.sequence.natural_isolate "
                "from the genomes-tier set peter2018_1011_assemblies"
            ),
            page=(
                "Nature 556:339 (doi:10.1038/s41586-018-0030-5); Methods 'Phenotyping'; "
                "Data availability; Supplementary Table 2"
            ),
        ),
    }
}


def verify_natural_isolate_dataset(
    name: str, data_root: str, abs_root: str | None = None
) -> VerificationReport:
    """One NATURAL_ISOLATE_RESPONSE_DATASETS entry's report (written by the caller).

    ``abs_root`` defaults to the registry root under ``data_root``; the loader's
    ``verify_build`` passes the store it just built.
    """
    from torchcell.datasets.scerevisiae import peter2018
    from torchcell.sequence.natural_isolate import NaturalIsolateGenotypes

    spec = NATURAL_ISOLATE_RESPONSE_DATASETS[name]
    root = abs_root or osp.join(data_root, spec["root"])
    raw_dir = osp.join(root, "raw")
    release = peter2018.read_release(
        osp.join(raw_dir, peter2018.PHENO_NAME), peter2018.build_conditions()
    )
    return verify_natural_isolate_response_streaming(
        stream_records(root),
        dataset_name=name,
        provenance=spec["provenance"],
        expected_count=spec["expected_count"],
        raw_dir=raw_dir,
        raw_mirror=osp.join(data_root, spec["raw_mirror"]),
        library_root=osp.join(data_root, "torchcell-library"),
        genotypes=NaturalIsolateGenotypes(
            raw_dir, osp.join(root, "preprocess"), sorted(release.index), data_root
        ),
        sgd_genes=_sgd_gene_set(data_root),
        min_s288c_containment=spec["min_s288c_containment"],
    )


def run_natural_isolate_response(data_root: str) -> bool:
    """Verify natural-isolate environment-response datasets (L0-L4). True if all pass."""
    all_passed = True
    for name, spec in NATURAL_ISOLATE_RESPONSE_DATASETS.items():
        report = verify_natural_isolate_dataset(name, data_root)
        out = _write_report(report, osp.join(data_root, spec["root"], "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# Segregant single-cell expression datasets (haplotype-mosaic genotypes, UMI counts)
# --------------------------------------------------------------------------- #
#: Each entry names the loader module whose ``verify_build`` gates its store
#: (``verify_build_module``): Boocock 2025's de novo cells and pooled panel
#: (``segregant_expression``), and N'Guessan 2025's reference-panel pseudobulk
#: (``segregant_expression_reference_panel``).
SEGREGANT_EXPRESSION_DATASETS: dict[str, dict[str, Any]] = {
    "boocock2025": {
        "root": "data/torchcell/boocock2025",
        "verify_build_module": "torchcell.datasets.scerevisiae.boocock2025",
        # audit_sourced_value joins <library>/<citation_key>/<source_uri>
        "library": "torchcell-library",
        "assembly_index": "1011Assemblies.tar.gz.member_index.tsv",
        # 393 pooled segregants + 27,744 (A) + 44,784 (B) + 6,595 (3004) cells.
        "expected_count": 79516,
        "provenance": Provenance(
            source_uri="https://doi.org/10.7554/eLife.95566",
            citation_key="boocockSinglecellEQTLMapping2025",
            method=(
                "one-pot 10x single-cell RNA-seq of MATa segregants of the Bloom 2019 "
                "crosses A (BY x RM), B (YJM145 x YPS163) and 3004 (CBS2888 x YJM981); "
                "per de novo cell, the released HMM posterior P(parent 2) at the "
                "LD-pruned markers (segData.RDS Gsub) encoded as blocks on a 0.05 grid "
                "and the UMI counts of the analysis transcripts (segData.RDS Yr); per "
                "pooled BY x RM segregant (393, matched by segMatch.RDS), its cells "
                "summed and its whole-genome hard calls (gdata_42k.RData); raw mirror "
                "torchcell-raw/boocockSinglecellEQTLMapping2025 with manifest.json "
                "(Zenodo 10.5281/zenodo.12695127 tar members, Dropbox lookup genotypes, "
                "Supplementary file 1, code at joshsbloom/single_cell_eQTL 9c5f66a3)"
            ),
            page="eLife 2025; Methods 'Sporulation and single-cell sorting', "
            "'Single-cell variant counting and genotype inference', 'One-pot eQTL "
            "mapping'; Supplementary file 1 tables S1 and S4",
            sha256="a2920750e12fb9977f36a687bb9f73aa0382527de84270b44609a3338bbeafe4",
        ),
    },
    "nguessan2025": {
        "root": "data/torchcell/nguessan2025",
        "verify_build_module": "torchcell.datasets.scerevisiae.nguessan2025",
        "library": "torchcell-library",
        "assembly_index": "1011Assemblies.tar.gz.member_index.tsv",
        # one record per batch-1 strain with a significant cell match: 14,263 assigned
        # cells over 2,951 strains (the release inventory; the loader refuses others)
        "expected_count": 2951,
        "provenance": Provenance(
            source_uri="https://doi.org/10.7554/eLife.93906",
            citation_key="nguessanRefiningResolutionYeast2025",
            method=(
                "one-pot 10x single-cell RNA-seq of batch 1 (4,489 strains) of the "
                "Nguyen Ba 2022 BB-QTL BY4741 x RM11-1a panel grown in YPD to log "
                "phase; per batch-1 strain with a significant cell match "
                "(arnaud00013/sc-eQTL @ 1e0e2109 barcode-to-strain table), its cells' "
                "UMI counts summed and the panel's posterior P(RM) at 41,594 SNPs "
                "(Dryad 10.5061/dryad.1rn8pk0vd geno_data_1.txt.gz, deposited by hand, "
                "#1014) encoded as blocks on a 0.05 grid; raw mirror "
                "torchcell-raw/nguessanRefiningResolutionYeast2025 with manifest.json"
            ),
            page="eLife 2025; Methods 'Yeast strains and segregants', 'Yeast growth "
            "and single-cell RNA-sequencing protocol', 'Assigning single cells to the "
            "reference panel strains'; Table 1",
            sha256="97cf5c178323798ef84fe4763f9a3d7361b6d37907fbfe320d607996feab861b",
        ),
    },
}


def run_segregant_expression(data_root: str) -> bool:
    """Verify segregant single-cell expression datasets (L0-L4). True if all pass.

    Each store is gated by the ``verify_build`` of the module its entry names.
    """
    all_passed = True
    for spec in SEGREGANT_EXPRESSION_DATASETS.values():
        abs_root = osp.join(data_root, spec["root"])
        module = importlib.import_module(spec["verify_build_module"])
        report = module.verify_build(abs_root, data_root=data_root)
        out = _write_report(report, osp.join(abs_root, "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# --- begin jackson2020: pseudobulk single-cell UMI counts (yeast wave 2, row 6) ---
# A record is the summed UMI counts of one barcoded strain in one culture, so the
# verifier re-sums the released matrix and compares every stored number.
# --------------------------------------------------------------------------- #
#: Jackson 2020: the share of the 6,827 gene features whose id is an SGD systematic
#: name. Measured on the 2026-10-11 build: 6,822 of 6,827; the five that are not are
#: YIL080W (absent from R64-4-1) and YAR062W, YFL057C, YIL168W, YIR044C (each merged
#: into a neighbour that a second released column already maps to, kept distinct).
MIN_JACKSON_FEATURE_CONTAINMENT = 0.999

PSEUDOBULK_UMI_COUNT_DATASETS: dict[str, dict[str, Any]] = {
    "tf_deletion_pseudobulk_jackson2020": {
        "root": "data/torchcell/tf_deletion_pseudobulk_jackson2020",
        # 72 strains x 11 conditions = 792, less the 8 (strain, condition) pairs that
        # hold no cell in the released matrix
        "expected_count": 784,
        "min_feature_containment": MIN_JACKSON_FEATURE_CONTAINMENT,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/jacksonGeneRegulatoryNetwork2020/data/"
                "elife-51254-code2.tsv.gz (raw mirror; eLife Source code 2, PMC Article "
                "Datasets bucket PMC7004572.1, bytes equal to the library mirror's)"
            ),
            citation_key="jacksonGeneRegulatoryNetwork2020",
            sha256="4bb210b7a1e2e9724e475ab516de646fbc36f2638ac6ade3bf15bf66ffb8c011",
            method=(
                "raw single-cell UMI counts (10x Chromium 3' v2) of 72 barcoded "
                "prototrophic FY4/FY5 diploid deletion strains (11 TFs + HO, six "
                "constructions each) pooled in 11 shake-flask conditions, summed per "
                "(strain, condition) as the paper's pseudobulk; strains from "
                "Supplementary file 1 Table 2 (barcodes checked against Source code 4), "
                "media from Table 4, release labels from figure_common_settings.R "
                "(Source code 1)"
            ),
            page=(
                "eLife 9:e51254 (doi:10.7554/eLife.51254); Materials and methods "
                "'Pseudobulk differential gene expression'; Table 1; Supplementary "
                "file 1; GEO GSE125162"
            ),
        ),
    }
}


def verify_pseudobulk_umi_count_dataset(
    name: str, data_root: str, abs_root: str | None = None
) -> VerificationReport:
    """One PSEUDOBULK_UMI_COUNT_DATASETS entry's report (written by the caller).

    ``abs_root`` defaults to the registry root under ``data_root``; the loader's
    ``verify_build`` passes the store it just built.
    """
    spec = PSEUDOBULK_UMI_COUNT_DATASETS[name]
    root = abs_root or osp.join(data_root, spec["root"])
    return verify_pseudobulk_umi_count_streaming(
        stream_records(root),
        dataset_name=name,
        provenance=spec["provenance"],
        expected_count=spec["expected_count"],
        raw_dir=osp.join(root, "raw"),
        library_root=osp.join(data_root, "torchcell-library"),
        genome=_genome(data_root),
        sgd_genes=_sgd_gene_set(data_root),
        min_feature_containment=spec["min_feature_containment"],
    )


def run_pseudobulk_umi_count(data_root: str) -> bool:
    """Verify pseudobulk UMI-count datasets (L0-L4). True if all pass."""
    all_passed = True
    for name, spec in PSEUDOBULK_UMI_COUNT_DATASETS.items():
        report = verify_pseudobulk_umi_count_dataset(name, data_root)
        out = _write_report(report, osp.join(data_root, spec["root"], "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --- end jackson2020 ---


# --------------------------------------------------------------------------- #
# --- begin gasch2017 (#1294): full-length single-cell read counts ---
# A record is one released cell column, so the verifier re-reads the released matrix
# and compares every stored number.
# --------------------------------------------------------------------------- #
#: Gasch 2017: the share of the 6,697 released gene ids that are SGD systematic names
#: on the pinned R64 annotation. A report-class finding (``feature_containment``): the
#: ids are stored as released whatever this reads. Measured on a 2026-11-30 build of
#: the store: 6,697 of 6,697.
MIN_GASCH_FEATURE_CONTAINMENT = 0.99

FULL_LENGTH_SINGLE_CELL_DATASETS: dict[str, dict[str, Any]] = {
    "single_cell_nacl_gasch2017": {
        "root": "data/torchcell/single_cell_nacl_gasch2017",
        # one record per released cell column: 83 unstressed + 80 stressed
        "expected_count": 163,
        "min_feature_containment": MIN_GASCH_FEATURE_CONTAINMENT,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/gaschSinglecellRNASequencing2017/data/"
                "GSE102475_GASCH_NaCl-scRNAseq_NormData.txt.gz (raw mirror; GEO "
                "GSE102475 supplementary file, "
                "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE102nnn/GSE102475/suppl/)"
            ),
            citation_key="gaschSinglecellRNASequencing2017",
            sha256="7959f3fcebd73c2bc390a31f973891097e8273117d27082119a532891302c05d",
            method=(
                "SCnorm-normalized read counts of 163 single BY4741 cells captured on "
                "the Fluidigm C1 (83 from a mid-log YPD culture, 80 from the same "
                "culture 30 min after NaCl to 0.7 M): full-length cDNA, Nextera XT, "
                "paired-end reads, duplicate fragments removed with Picard, counted "
                "with featureCounts; one record per released cell column, all 6,697 "
                "gene rows and 92 ERCC rows kept"
            ),
            page=(
                "PLoS Biol 15:e2004050 (doi:10.1371/journal.pbio.2004050); Methods "
                "'Strains and growth conditions' and 'Single-cell sorting, library "
                "preparation, and sequencing'; GEO GSE102475"
            ),
        ),
    }
}


def verify_full_length_single_cell_dataset(
    name: str, data_root: str, abs_root: str | None = None
) -> VerificationReport:
    """One FULL_LENGTH_SINGLE_CELL_DATASETS entry's report (written by the caller).

    ``abs_root`` defaults to the registry root under ``data_root``; the loader's
    ``verify_build`` passes the store it just built.
    """
    spec = FULL_LENGTH_SINGLE_CELL_DATASETS[name]
    root = abs_root or osp.join(data_root, spec["root"])
    return verify_full_length_single_cell_streaming(
        stream_records(root),
        dataset_name=name,
        provenance=spec["provenance"],
        expected_count=spec["expected_count"],
        raw_dir=osp.join(root, "raw"),
        library_root=osp.join(data_root, "torchcell-library"),
        genome=_genome(data_root),
        sgd_genes=_sgd_gene_set(data_root),
        min_feature_containment=spec["min_feature_containment"],
    )


def run_full_length_single_cell(data_root: str) -> bool:
    """Verify full-length single-cell datasets (L0-L4). True if all pass."""
    all_passed = True
    for name, spec in FULL_LENGTH_SINGLE_CELL_DATASETS.items():
        report = verify_full_length_single_cell_dataset(name, data_root)
        out = _write_report(report, osp.join(data_root, spec["root"], "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --- end gasch2017 ---


# --------------------------------------------------------------------------- #
# --- begin jariani2020: per-cell UMI counts of one wild-type strain ---
# A record is one released cell (one column of one GEO processed_counts table), so the
# verifier re-reads the five tables and compares every stored number.
# --------------------------------------------------------------------------- #
SINGLE_CELL_UMI_COUNT_DATASETS: dict[str, dict[str, Any]] = {
    "scrnaseq_lag_phase_jariani2020": {
        "root": "data/torchcell/scrnaseq_lag_phase_jariani2020",
        # the five released tables hold 1,695 + 1,096 + 1,172 + 1,469 + 686 cells
        "expected_count": 6118,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/jarianiNewProtocolSinglecell2020/data/"
                "GSM4297054..GSM4297058_processed_counts_*.csv.gz (raw mirror; members "
                "of GEO GSE144820_RAW.tar)"
            ),
            citation_key="jarianiNewProtocolSinglecell2020",
            # GSE144820_RAW.tar, the container the five tables were cut from
            sha256="12114c897156ed51ae7fe529bec30cab08a5a293ae92c8ef25c4e16f8d4411a6",
            method=(
                "10x Chromium Single Cell 3' v2 UMI counts (zymolyase added to the "
                "reverse-transcription mix) of the wild-type strain AN63 at four "
                "points of a maltose-glucose-maltose shift plus a mixed control "
                "library; one record per released cell, 7,105 feature names stored as "
                "released, one reference per library (the sum of its cells)"
            ),
            page=(
                "eLife 9:e55320 (doi:10.7554/eLife.55320); Results 'Media shift schema "
                "for scRNA-seq experiment'; Materials and methods 'scRNA-seq using the "
                "10x genomics platform'; GEO GSE144820"
            ),
        ),
    }
}


def verify_single_cell_umi_count_dataset(
    name: str, data_root: str, abs_root: str | None = None
) -> VerificationReport:
    """One SINGLE_CELL_UMI_COUNT_DATASETS entry's report (written by the caller).

    ``abs_root`` defaults to the registry root under ``data_root``; the loader's
    ``verify_build`` passes the store it just built. No genome is constructed: the
    family stores released names, and its one annotation row reads the SGD name set.
    """
    spec = SINGLE_CELL_UMI_COUNT_DATASETS[name]
    root = abs_root or osp.join(data_root, spec["root"])
    return verify_single_cell_umi_count_streaming(
        stream_records(root),
        dataset_name=name,
        provenance=spec["provenance"],
        expected_count=spec["expected_count"],
        raw_dir=osp.join(root, "raw"),
        library_root=osp.join(data_root, "torchcell-library"),
        sgd_genes=_sgd_gene_set(data_root),
    )


def run_single_cell_umi_count(data_root: str) -> bool:
    """Verify per-cell UMI-count datasets (L0-L4). True if all pass."""
    all_passed = True
    for name, spec in SINGLE_CELL_UMI_COUNT_DATASETS.items():
        report = verify_single_cell_umi_count_dataset(name, data_root)
        out = _write_report(report, osp.join(data_root, spec["root"], "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --- end jariani2020 ---


# --------------------------------------------------------------------------- #
# --- begin urbonaite2021: Drop-seq single-cell UMI counts ---
# A record is one released cell, so the verifier re-reads the released matrix and
# compares every stored number.
# --------------------------------------------------------------------------- #
#: Urbonaite 2021: the share of the 4,777 released feature names that are SGD
#: systematic names. A report-class finding, never a gate: the release names a feature
#: by its gene symbol where the Ensembl annotation has one (LSR1, TLC1) and tRNAs by
#: their tRNA name, and every name is stored as released.
MIN_URBONAITE_FEATURE_CONTAINMENT = 0.99

DROPSEQ_EXPRESSION_DATASETS: dict[str, dict[str, Any]] = {
    "drug_treatment_dropseq_urbonaite2021": {
        "root": "data/torchcell/drug_treatment_dropseq_urbonaite2021",
        # one record per released cell: 233 DMSO + 258 Guanine + 85 MPA + 268
        # Guanine_MPA
        "expected_count": 844,
        "min_feature_containment": MIN_URBONAITE_FEATURE_CONTAINMENT,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/"
                "urbonaiteYeastoptimizedSinglecellTranscriptomics2021/data/"
                "GSE165686_yeastdropseq_dge.mtx.gz (raw mirror; GEO GSE165686 "
                "supplementary file, with its features, barcodes and metadata tables)"
            ),
            citation_key="urbonaiteYeastoptimizedSinglecellTranscriptomics2021",
            sha256="a7c9239d84d148d165b43291fe314ccb964ce582c067f184930043551f3a41e8",
            method=(
                "yeastDrop-Seq (Drop-seq adapted to yeast) UMI counts of single BY4741 "
                "cells grown 18 h in CSM minimal medium with 10 uM DMSO, DMSO + "
                "mycophenolic acid, DMSO + guanine + mycophenolic acid, or guanine; "
                "one record per released cell, features under their released names; "
                "the reference is the DMSO sample's cells summed"
            ),
            page=(
                "Commun Biol 4:822 (doi:10.1038/s42003-021-02320-w); Methods 'Cell "
                "growth conditions' and 'Single-cell RNA-seq data processing'; Fig. 2 "
                "legend; GEO GSE165686"
            ),
        ),
    }
}


def verify_dropseq_expression_dataset(
    name: str, data_root: str, abs_root: str | None = None
) -> VerificationReport:
    """One DROPSEQ_EXPRESSION_DATASETS entry's report (written by the caller).

    ``abs_root`` defaults to the registry root under ``data_root``; the loader's
    ``verify_build`` passes the store it just built.
    """
    spec = DROPSEQ_EXPRESSION_DATASETS[name]
    root = abs_root or osp.join(data_root, spec["root"])
    return verify_dropseq_expression_streaming(
        stream_records(root),
        dataset_name=name,
        provenance=spec["provenance"],
        expected_count=spec["expected_count"],
        raw_dir=osp.join(root, "raw"),
        library_root=osp.join(data_root, "torchcell-library"),
        sgd_genes=_sgd_gene_set(data_root),
        min_feature_containment=spec["min_feature_containment"],
    )


def run_dropseq_expression(data_root: str) -> bool:
    """Verify Drop-seq single-cell expression datasets (L0-L4). True if all pass."""
    all_passed = True
    for name, spec in DROPSEQ_EXPRESSION_DATASETS.items():
        report = verify_dropseq_expression_dataset(name, data_root)
        out = _write_report(report, osp.join(data_root, spec["root"], "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --- end urbonaite2021 ---


# --------------------------------------------------------------------------- #
# --- begin brettner2024: SPLiT-seq barcode-combination UMI counts ---
# A record is one released barcode combination of a sublibrary, so the verifier
# re-reads the release, classifies every column with the loader's hold-out rule and
# compares every stored number. The released total and the per-rule held-out counts
# are literals here, so a change to either is a change to this file.
# --------------------------------------------------------------------------- #
#: Brettner 2024: the share of the 6,421 released feature names of Experiment 3 that
#: are SGD systematic names (5,995 are). A report-class finding, never a gate: the
#: release names rRNA, ncRNA and mitochondrial features by symbol (ETS1-1, LSR1,
#: Q0020), and every name is stored as released.
MIN_BRETTNER_FEATURE_CONTAINMENT = 0.93

SPLITSEQ_EXPRESSION_DATASETS: dict[str, dict[str, Any]] = {
    "growth_curve_split_seq_brettner2024": {
        "root": "data/torchcell/growth_curve_split_seq_brettner2024",
        # one record per barcode combination with a count in a well of Experiment 3
        # that holds one described strain: exp3s1 459,691 + exp3s2 503,743
        "expected_count": 963434,
        # columns with at least one count over the seven released matrices
        "expected_released": 4928695,
        # released combinations no sourced strain can be given to (HOLD_OUT_RULES)
        "expected_held_out": {
            "exp1_two_species_per_well": 1934776,
            "exp2_two_species_per_well": 760541,
            "exp2_two_strains_per_well": 799972,
            "exp3_strain_not_described": 360328,
            "exp3_well_without_sample": 109644,
        },
        "min_feature_containment": MIN_BRETTNER_FEATURE_CONTAINMENT,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/"
                "brettnerUltraHighthroughputMassively2024/data/GSE251966_RAW.tar "
                "(raw mirror; GEO GSE251966 supplementary tar, with the OSF xh8s3 "
                "analysis script and round-1 whitelist and Supporting Information "
                "Table 2)"
            ),
            citation_key="brettnerUltraHighthroughputMassively2024",
            sha256="8ea6341dc74833fc6b122eb4eda7ecf96f2b602b289176757a0baa35649c336e",
            method=(
                "SPLiT-seq (split-pool combinatorial barcoding) UMI counts of diploid "
                "S288C and haploid BY4741 in SCD, sampled 17, 19, 21 and 23 h after "
                "inoculation; STARsolo UniqueAndMult-Uniform counts, unfiltered; one "
                "record per barcode combination with a count (not a called cell), "
                "features under their released names; one reference per strain, its "
                "17 h combinations pooled"
            ),
            page=(
                "Yeast 41:242 (doi:10.1002/yea.3927); Methods 5.1.1 'Yeast cell "
                "culture', 5.1.3 'Reverse transcription' and 5.2.1 'Transcriptome "
                "alignment'; Data availability statement; GEO GSE251966"
            ),
        ),
    }
}


def verify_splitseq_expression_dataset(
    name: str, data_root: str, abs_root: str | None = None
) -> VerificationReport:
    """One SPLITSEQ_EXPRESSION_DATASETS entry's report (written by the caller).

    ``abs_root`` defaults to the registry root under ``data_root``; the loader's
    ``verify_build`` passes the store it just built.
    """
    spec = SPLITSEQ_EXPRESSION_DATASETS[name]
    root = abs_root or osp.join(data_root, spec["root"])
    return verify_splitseq_expression_streaming(
        stream_records(root),
        dataset_name=name,
        provenance=spec["provenance"],
        expected_count=spec["expected_count"],
        expected_released=spec["expected_released"],
        expected_held_out=spec["expected_held_out"],
        raw_dir=osp.join(root, "raw"),
        library_root=osp.join(data_root, "torchcell-library"),
        sgd_genes=_sgd_gene_set(data_root),
        min_feature_containment=spec["min_feature_containment"],
    )


def run_splitseq_expression(data_root: str) -> bool:
    """Verify SPLiT-seq expression datasets (L0-L4). True if all pass."""
    all_passed = True
    for name, spec in SPLITSEQ_EXPRESSION_DATASETS.items():
        report = verify_splitseq_expression_dataset(name, data_root)
        out = _write_report(report, osp.join(data_root, spec["root"], "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --- end brettner2024 ---


# --------------------------------------------------------------------------- #
# ADDITIVE (Puddu 2019 genome architecture): the WGS genome-architecture family.
# One entry per store; the verifier re-reads the released workbook, so the spec pins
# the sheet, its sha256 and the paper statistics the store must reproduce.
# --------------------------------------------------------------------------- #
GENOME_ARCHITECTURE_DATASETS: dict[str, dict[str, Any]] = {
    "genome_architecture_puddu2019": {
        "root": "data/torchcell/genome_architecture_puddu2019",
        "raw_mirror": "torchcell-raw/pudduGenomeArchitectureStability2019",
        # Every one of the 8,843 released colonies (#1171): the 8,835 knockout colonies
        # under their released deletion names, the 9 on ORFs R64 has since retired
        # included, and the 8 wild-type BY4743 colonies with an empty genotype.
        "expected_count": 8843,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/pudduGenomeArchitectureStability2019/"
                "si/si3.xlsx (raw mirror; the PMC Article Datasets object "
                "EMS83962-supplement-Supp_Tab.xlsx)"
            ),
            citation_key="pudduGenomeArchitectureStability2019",
            sha256=("fa369c18a31c9ec7f0ade8b63f0be6a595821ac360aa72b1e1dcd46ed8994214"),
            method=(
                "per-colony copy number of the rDNA and CUP1 arrays, mtDNA, the 2 "
                "micron plasmid and Ty1-Ty5, a telomere-read proxy, the copy number of "
                "all 16 chromosomes, their summed deviation from 2n and a rearrangement "
                "count, each from Illumina HiSeqX coverage (Supplementary Table 3); the "
                "deleted gene and the detected barcodes from Supplementary Table 6"
            ),
            page=(
                "Nature 573:416 (doi:10.1038/s41586-019-1549-9); Methods "
                "'Quantification of ...'; Supplementary Tables 1-4 and 6"
            ),
        ),
    }
}


def verify_genome_architecture_dataset(
    name: str, data_root: str, abs_root: str | None = None
) -> VerificationReport:
    """One GENOME_ARCHITECTURE_DATASETS entry's report (written by the caller).

    ``abs_root`` defaults to the registry root under ``data_root``; the loader's
    ``verify_build`` passes the store it just built. The released workbook is re-read
    from the store's own ``raw/`` directory, so L2 compares the records to the bytes the
    build consumed.
    """
    import torchcell.datasets.scerevisiae.puddu2019 as puddu
    from torchcell.verification.genome_architecture import (
        verify_genome_architecture_records,
    )

    spec = GENOME_ARCHITECTURE_DATASETS[name]
    root = abs_root or osp.join(data_root, spec["root"])
    workbook = osp.join(root, "raw", puddu.SI_TABLES_FILENAME)
    colonies = puddu.read_colonies(workbook)
    from torchcell.datamodels.genome_architecture_features import PUDDU2019_WGS_COVERAGE

    symbols = list(PUDDU2019_WGS_COVERAGE.by_symbol)
    released = {
        str(row["SDname"]): {symbol: float(row[symbol]) for symbol in symbols}
        for row in colonies.to_dict("records")
    }
    # The 8 wild-type colonies are records now, so the L4 rho0 count and aneuploid
    # fraction are over the store itself, which is the paper's own 8,843 colonies.
    report = verify_genome_architecture_records(
        list(stream_records(root)),
        dataset_name=name,
        provenance=spec["provenance"],
        expected_count=spec["expected_count"],
        required_features=frozenset(symbols),
        released=released,
        paper_values=list(puddu.PAPER_SOURCED_VALUES.values()),
        workbook_values=list(puddu.WORKBOOK_SOURCED_VALUES.values()),
        library_root=osp.join(data_root, "torchcell-library"),
        workbook_cells=puddu.workbook_cell_strings(workbook),
        rho0_feature="mitochondria",
        rho0_threshold=1.0,
        expected_rho0=puddu.PAPER_RHO0_COLONIES,
        expected_aneuploid_fraction=puddu.PAPER_ANEUPLOID_FRACTION,
        # Table 2 prints the wild-type mean and SD to two decimals, and its SD is the
        # n-denominator SD of the 8 wild-type colonies (puddu2019 WORKBOOK_SOURCED_VALUES).
        reference_replicate_tol=0.005,
        reference_sd_ddof=0,
        sgd_genes=_sgd_gene_set(data_root),
        gene_universe_label="SGD S288C R64-4-1",
        resolve_gene_name=_genome(data_root).resolve_gene_name,
    )
    return report


def run_genome_architecture(data_root: str) -> bool:
    """Verify genome-architecture datasets (L0-L4). True if all pass."""
    all_passed = True
    for name, spec in GENOME_ARCHITECTURE_DATASETS.items():
        report = verify_genome_architecture_dataset(name, data_root)
        out = _write_report(report, osp.join(data_root, spec["root"], "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# ADDITIVE (Brogaard 2012, #1469): the nucleosome-position family. One record is one
# released table of called nucleosome centers; the verifier re-reads every released
# table from the store's own raw directory and compares every call with its row.
# --------------------------------------------------------------------------- #
NUCLEOSOME_POSITION_DATASETS: dict[str, dict[str, Any]] = {
    "nucleosome_position_brogaard2012": {
        "root": "data/torchcell/nucleosome_position_brogaard2012",
        "raw_mirror": "torchcell-raw/brogaardMapNucleosomePositions2012",
        # One record per released table: Supplementary Table 2 (the unique map) and
        # Supplementary Table 3 (the redundant map), each deposited twice with
        # different rows, by the NIH author manuscript on PMC (si5, si4) and by the
        # Nature version of record (si7, si8).
        "expected_count": 4,
        # Released rows per table, each a stored call:
        # 67,543 + 351,264 + 67,548 + 344,720 = 831,075.
        "expected_calls": {
            "si/si5.txt": 67543,
            "si/si4.txt": 351264,
            "si/si7.txt": 67548,
            "si/si8.txt": 344720,
        },
        # The unique-map caller kept a center only if it was "at least +/-107 bp
        # away from any previously selected nucleosomes" (Supplementary Methods 9,
        # si/si3.md), which is the stated "maximum of 40 bp overlap between two
        # neighboring nucleosomes". Measured on both released unique tables: the
        # closest pair is 107 bp apart.
        "unique_min_spacing_bp": 107,
        # "all positions that have NCP score/noise ratio >=0.40" (Supplementary
        # Methods 9). Measured: the smallest ratio is 0.4 in the author manuscript's
        # redundant table and 0.41 in the version of record's.
        "redundant_min_ratio": 0.40,
        # Within each deposit every unique-map row is printed in the redundant map
        # with the same two scores (measured: 67,543 of 67,543; 67,548 of 67,548).
        "expected_shared": {
            "si/si5.txt": ("si/si4.txt", 67543),
            "si/si7.txt": ("si/si8.txt", 67548),
        },
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/brogaardMapNucleosomePositions2012/"
                "si/si5.txt (Supplementary Table 2, the unique map; the pinned "
                "digest) and si/si4.txt (Supplementary Table 3, the redundant map), "
                "the PMC author manuscript's copies; si/si7.txt and si/si8.txt, the "
                "Nature version of record's copies"
            ),
            citation_key="brogaardMapNucleosomePositions2012",
            sha256=("8e2b583c32a1b34a1f736286d00ae3f5ea345da576cf56a295c2b0d5144af4d8"),
            method=(
                "one record per released table: every called nucleosome center of the "
                "table as chromosome, position, NCP score and NCP score/noise ratio, "
                "in release order, from site-directed hydroxyl-radical cleavage at "
                "histone H4S47C in BY4741 and a deconvolution of six combined mapping "
                "experiments"
            ),
            page=(
                "Nature 486:496 (doi:10.1038/nature11142); Supplementary Methods 9, "
                "'Selection of unique and redundant nucleosome sets'; Supplementary "
                "Tables 2 and 3"
            ),
        ),
    }
}


def verify_nucleosome_position_dataset(
    name: str, data_root: str, abs_root: str | None = None
) -> VerificationReport:
    """One NUCLEOSOME_POSITION_DATASETS entry's report (written by the caller).

    ``abs_root`` defaults to the registry root under ``data_root``; the loader's
    ``verify_build`` passes the store it just built. Every released table is re-read
    from the store's own ``raw/`` directory by the verifier's own reader, so L2
    compares every stored call with the bytes the build consumed.
    """
    import torchcell.datasets.scerevisiae.brogaard2012 as brogaard
    from torchcell.verification.nucleosome_position import (
        read_released_rows,
        verify_nucleosome_position_records,
    )

    spec = NUCLEOSOME_POSITION_DATASETS[name]
    root = abs_root or osp.join(data_root, spec["root"])
    released = {
        table.relpath: read_released_rows(osp.join(root, "raw", table.filename))
        for table in brogaard.RELEASED_MAPS
    }
    return verify_nucleosome_position_records(
        list(stream_records(root)),
        dataset_name=brogaard.NucleosomePositionBrogaard2012Dataset.__name__,
        provenance=spec["provenance"],
        expected_count=spec["expected_count"],
        expected_calls=spec["expected_calls"],
        released=released,
        unique_min_spacing_bp=spec["unique_min_spacing_bp"],
        redundant_min_ratio=spec["redundant_min_ratio"],
        expected_shared=spec["expected_shared"],
        sourced_values=list(brogaard.SOURCED_VALUES.values()),
        library_root=osp.join(data_root, "torchcell-library"),
    )


def run_nucleosome_position(data_root: str) -> bool:
    """Verify nucleosome-position datasets (L0-L4). True if all pass."""
    all_passed = True
    for name, spec in NUCLEOSOME_POSITION_DATASETS.items():
        report = verify_nucleosome_position_dataset(name, data_root)
        out = _write_report(report, osp.join(data_root, spec["root"], "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# ADDITIVE (Nagalakshmi 2008): the transcript-boundary family. One record is one
# released table of called transcript ends; the verifier re-reads the released table
# from the store's own raw directory and compares every call with its row.
# --------------------------------------------------------------------------- #
TRANSCRIPT_BOUNDARY_DATASETS: dict[str, dict[str, Any]] = {
    "transcript_boundary_nagalakshmi2008": {
        "root": "data/torchcell/transcript_boundary_nagalakshmi2008",
        "raw_mirror": "torchcell-raw/nagalakshmiTranscriptionalLandscapeYeast2008",
        # One record: Table S4, every row that prints a 5' end, a 3' end or both.
        "expected_count": 1,
        # 5,238 of the 6,604 released rows print an end; the other 1,366 print none.
        "expected_calls": {"si/si2.zip::TableS4.xls": 5238},
        # Counted from the workbook: 4,560 rows print a 5' end (4,419 with a length
        # and 141 with the flag in its place) and 5,212 print a 3' end and its length.
        "expected_ends": {
            "si/si2.zip::TableS4.xls": {
                "five_prime_end": 4560,
                "three_prime_end": 5212,
                "five_prime_utr_length": 4419,
                "three_prime_utr_length": 5212,
                "five_prime_utr_flag": 141,
            }
        },
        # The one token Table S4 prints in place of a 5' length: the called 5' end
        # lies inside the annotated ORF (measured: all 141).
        "inside_flags": ("Potential_AUG_annotation_error",),
        # "boundaries of 5212 transcribed yeast genes" (paper.md).
        "paper_three_prime_genes": 5212,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/nagalakshmiTranscriptionalLandscapeYeast2008/"
                "si/si2.zip (member TableS4.xls; the Science Supporting Online "
                "Material tables, raw mirror, deposited by hand)"
            ),
            citation_key="nagalakshmiTranscriptionalLandscapeYeast2008",
            sha256="3f4fbe1db9fdf88997183a710e0d9023f47826c22dc4bb0811027ad131437260",
            method=(
                "one record for Table S4: every ORF row that prints a called "
                "transcript end as the ORF name, its annotated interval and strand, "
                "the 5' end, the 3' end, the two untranslated-region lengths and the "
                "token printed in place of a 5' length, in release order, called "
                "from poly(A) RNA-seq coverage of BY4741 in liquid YPAD at 30 C"
            ),
            page=(
                "Science 320:1344 (doi:10.1126/science.1158441); Supporting Online "
                "Material, Materials and Methods; Table S4"
            ),
        ),
    }
}


def verify_transcript_boundary_dataset(
    name: str, data_root: str, abs_root: str | None = None
) -> VerificationReport:
    """One TRANSCRIPT_BOUNDARY_DATASETS entry's report (written by the caller).

    ``abs_root`` defaults to the registry root under ``data_root``; the loader's
    ``verify_build`` passes the store it just built. Table S4 is re-read from the
    store's own ``raw/`` directory, and the released rows are laid out here from the
    printed cells, so L2 compares every stored call with the bytes the build consumed.
    """
    import torchcell.datasets.scerevisiae.nagalakshmi2008 as nagalakshmi
    from torchcell.verification.transcript_boundary import (
        ReleasedRow,
        table_id,
        verify_transcript_boundary_records,
    )

    spec = TRANSCRIPT_BOUNDARY_DATASETS[name]
    root = abs_root or osp.join(data_root, spec["root"])
    rows: list[ReleasedRow] = [
        (
            row.name,
            row.chromosome,
            min(row.sgd_start, row.sgd_end),
            max(row.sgd_start, row.sgd_end),
            "+" if row.sgd_start < row.sgd_end else "-",
            row.five_prime_utr_start,
            row.three_prime_utr_end,
            row.five_prime_utr_length,
            row.three_prime_utr_length,
            row.five_prime_utr_flag,
        )
        for row in nagalakshmi.table_s4_rows(osp.join(root, "raw"))
        if row.five_prime_utr_start is not None or row.three_prime_utr_end is not None
    ]
    table = table_id(nagalakshmi.table_s4_ref().model_dump(mode="json"))
    return verify_transcript_boundary_records(
        list(stream_records(root)),
        dataset_name=nagalakshmi.TranscriptBoundaryNagalakshmi2008Dataset.__name__,
        provenance=spec["provenance"],
        expected_count=spec["expected_count"],
        expected_calls=spec["expected_calls"],
        expected_ends=spec["expected_ends"],
        released={table: rows},
        inside_flags=frozenset(spec["inside_flags"]),
        paper_three_prime_genes=spec["paper_three_prime_genes"],
        sourced_values=list(nagalakshmi.SOURCED_VALUES.values()),
        library_root=osp.join(data_root, "torchcell-library"),
    )


def run_transcript_boundary(data_root: str) -> bool:
    """Verify transcript-boundary datasets (L0-L4). True if all pass."""
    all_passed = True
    for name, spec in TRANSCRIPT_BOUNDARY_DATASETS.items():
        report = verify_transcript_boundary_dataset(name, data_root)
        out = _write_report(report, osp.join(data_root, spec["root"], "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# ADDITIVE (Kaplan 2009, #1630): the MNase-seq nucleosome family, two leaves. One
# record is one released table (a per-base-pair occupancy track, or a replicate's
# mapped-read table); the verifier streams the records and re-reads every released
# table from the store's own raw directory with its own reader, one at a time.
# --------------------------------------------------------------------------- #
MNASE_NUCLEOSOME_DATASETS: dict[str, dict[str, Any]] = {
    "mnase_nucleosome_occupancy_kaplan2009": {
        "root": "data/torchcell/mnase_nucleosome_occupancy_kaplan2009",
        "raw_mirror": "torchcell-raw/kaplanDNAencodedNucleosomeOrganization2009",
        "leaf": "occupancy",
        # One record per released normalized track: GSM351491 (in vitro), GSM351492
        # (YPD), GSM351493 (YP galactose), GSM351494 (YP ethanol).
        "expected_count": 4,
        # Released rows per track, each a stored value:
        # 10,774,972 + 10,812,065 + 10,802,647 + 10,809,478 = 43,199,162.
        "expected_rows": {
            "geo/GSM351491_InVitro_normalized.tab.gz": 10774972,
            "geo/GSM351492_YPD_normalized.tab.gz": 10812065,
            "geo/GSM351493_YPGal_normalized.tab.gz": 10802647,
            "geo/GSM351494_YPEtOH_normalized.tab.gz": 10809478,
        },
        # "for each replicate we took the log of the ratio at every base pair and
        # set the genomic mean to zero by subtracting the mean from every base pair"
        # (Methods). A released track averages its replicates over the positions it
        # prints, so its mean is near zero and not exactly zero. Measured on the
        # four released tracks: -0.0021, -0.0044, -0.0038, -0.0043.
        "max_abs_track_mean": 0.01,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/kaplanDNAencodedNucleosomeOrganization2009/"
                "geo/GSM351491_InVitro_normalized.tab.gz (the pinned digest), "
                "GSM351492_YPD_normalized.tab.gz, GSM351493_YPGal_normalized.tab.gz "
                "and GSM351494_YPEtOH_normalized.tab.gz, the supplementary files of "
                "GEO series GSE13622"
            ),
            citation_key="kaplanDNAencodedNucleosomeOrganization2009",
            sha256="465b3be7ba118d184d543d924ad2a75f8cf0b4b015f48ebc162c87863f90a70c",
            method=(
                "one record per released track: the normalized nucleosome occupancy "
                "at every printed base pair, as runs of consecutive positions in "
                "release order, from MNase digestion and parallel sequencing of "
                "nucleosomes of BY4741 in three media and of nucleosomes "
                "reconstituted in vitro on YLC8 genomic DNA"
            ),
            page="Nature 458:362 (doi:10.1038/nature07667); Methods; GEO GSE13622",
        ),
    },
    "mnase_mapped_fragment_kaplan2009": {
        "root": "data/torchcell/mnase_mapped_fragment_kaplan2009",
        "raw_mirror": "torchcell-raw/kaplanDNAencodedNucleosomeOrganization2009",
        "leaf": "fragments",
        # One record per released replicate table: 2 in vitro, 6 YPD, 3 YP
        # galactose, 4 YP ethanol.
        "expected_count": 15,
        # Released rows per replicate table, each stored: 32,950,627 in all.
        "expected_rows": {
            "geo/GSM351491_InVitro_MS_R1.tab.gz": 2592455,
            "geo/GSM351491_InVitro_R2.tab.gz": 2727215,
            "geo/GSM351492_YPD_CL_R2.tab.gz": 2223118,
            "geo/GSM351492_YPD_CL_R3.tab.gz": 1740426,
            "geo/GSM351492_YPD_NOCL_R1.tab.gz": 1609793,
            "geo/GSM351492_YPD_NOCL_R2.tab.gz": 2351785,
            "geo/GSM351492_YPD_NOCL_R3.tab.gz": 2301113,
            "geo/GSM351492_YPD_NOCL_R4.tab.gz": 2544572,
            "geo/GSM351493_YPGal_CL_R1.tab.gz": 2783196,
            "geo/GSM351493_YPGal_NOCL_R1.tab.gz": 1722136,
            "geo/GSM351493_YPGal_NOCL_R2.tab.gz": 1995647,
            "geo/GSM351494_YPEtOH_CL_R1.tab.gz": 1992248,
            "geo/GSM351494_YPEtOH_CL_R2.tab.gz": 2495411,
            "geo/GSM351494_YPEtOH_NOCL_R1.tab.gz": 1566778,
            "geo/GSM351494_YPEtOH_NOCL_R2.tab.gz": 2304734,
        },
        # "Unique reads mapped to the yeast genome, and extended to the average
        # fragment length in the experiment (140-170 bp)" (the GEO sample records).
        # Measured on all fifteen released tables: End and Start differ by 146 on
        # every row, in either order.
        "expected_span_bp": 146,
        "stated_fragment_length_bp": (140, 170),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/kaplanDNAencodedNucleosomeOrganization2009/"
                "geo/GSM351491_InVitro_MS_R1.tab.gz (the pinned digest) and the "
                "fourteen other replicate mapped-read tables of GEO series GSE13622"
            ),
            citation_key="kaplanDNAencodedNucleosomeOrganization2009",
            sha256="b32729744beb38d088f710614cc3fa7ad026db0117acacdb4390a834a656baec",
            method=(
                "one record per released replicate table: every mapped fragment row "
                "as chromosome, start, end and read count, in release order, from "
                "MNase digestion and parallel sequencing of one independently "
                "prepared nucleosome sample"
            ),
            page="Nature 458:362 (doi:10.1038/nature07667); Methods; GEO GSE13622",
        ),
    },
}


def verify_mnase_nucleosome_dataset(
    name: str, data_root: str, abs_root: str | None = None
) -> VerificationReport:
    """One MNASE_NUCLEOSOME_DATASETS entry's report (written by the caller).

    ``abs_root`` defaults to the registry root under ``data_root``; the loader's
    ``verify_build`` passes the store it just built. The records are streamed, and
    each record's released table is re-read from the store's own ``raw/`` directory
    by the verifier's own reader when its record arrives, so one record and one
    table are in memory at a time and L2 compares every stored row with the bytes
    the build consumed.
    """
    import torchcell.datasets.scerevisiae.kaplan2009 as kaplan
    from torchcell.verification.mnase_nucleosome import (
        OCCUPANCY,
        Rows,
        read_released_rows,
        verify_mnase_nucleosome_records,
    )

    spec = MNASE_NUCLEOSOME_DATASETS[name]
    root = abs_root or osp.join(data_root, spec["root"])
    leaf = spec["leaf"]
    tables = kaplan.RELEASED_TRACKS if leaf == OCCUPANCY else kaplan.RELEASED_REPLICATES
    dataset_class = (
        kaplan.MnaseNucleosomeOccupancyKaplan2009Dataset
        if leaf == OCCUPANCY
        else kaplan.MnaseMappedFragmentKaplan2009Dataset
    )
    filenames = {table.relpath: table.filename for table in tables}

    def released(table: str) -> Rows | None:
        if table not in filenames:
            return None
        return read_released_rows(osp.join(root, "raw", filenames[table]), leaf)

    return verify_mnase_nucleosome_records(
        stream_records(root),
        leaf=leaf,
        dataset_name=dataset_class.__name__,
        provenance=spec["provenance"],
        expected_count=spec["expected_count"],
        expected_rows=spec["expected_rows"],
        released=released,
        max_abs_track_mean=spec.get("max_abs_track_mean"),
        expected_span_bp=spec.get("expected_span_bp"),
        stated_fragment_length_bp=spec.get("stated_fragment_length_bp"),
        sourced_values=list(kaplan.SOURCED_VALUES.values()),
        library_root=osp.join(data_root, "torchcell-library"),
    )


def run_mnase_nucleosome(data_root: str) -> bool:
    """Verify the MNase-seq nucleosome datasets (L0-L4). True if all pass."""
    all_passed = True
    for name, spec in MNASE_NUCLEOSOME_DATASETS.items():
        report = verify_mnase_nucleosome_dataset(name, data_root)
        out = _write_report(report, osp.join(data_root, spec["root"], "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# Pooled sort-seq expression datasets (#991): a massively parallel reporter assay,
# where the identity of a record is the SEQUENCE rather than a well.
# --------------------------------------------------------------------------- #
POOLED_SORT_SEQ_DATASETS: dict[str, dict[str, Any]] = {
    "pooled_promoter_expression_vaishnav2022": {
        "root": "data/torchcell/pooled_promoter_expression_vaishnav2022",
        "raw_mirror": "torchcell-raw/vaishnavEvolutionEvolvabilityEngineering2022",
        # Every seqID group the release lists; the 104 whose ExpressionLevel cell
        # is "NA" are records with a typed gap on the label, not refusals.
        "expected_count": 71158,
        # The 18 uniform sort bins the estimate is a read-weighted mean index of; the
        # released values run 0.32 to 17.0, so the scale is the bound, not the data.
        "maximum": 18.0,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/vaishnavEvolutionEvolvabilityEngineering2022/"
                "geo/GSE163045_MolEvol_seq_data_SCUra_only.splitByOrigID.meanEL.all"
                ".txt.gz (GEO GSE163045) and zenodo/Random_testdata_defined_media.csv "
                "(Zenodo 4436477)"
            ),
            citation_key="vaishnavEvolutionEvolvabilityEngineering2022",
            sha256=("9193507ae0500a8bf0f75388a9bb3e58dd21b84a519b8346d0b1995e242a36f2"),
            method=(
                "one record per released seqID that carries an ExpressionLevel: the "
                "read-weighted mean sort-bin index of one 110 bp promoter construct, "
                "with the Zenodo test set's expt token and read count on the 5,327 "
                "measurements it re-releases"
            ),
            page=(
                "Nature 603:455 (doi:10.1038/s41586-022-04506-6); Methods, "
                "'Experimental measurement of sequence-expression pairs using a "
                "Sort-seq strategy'"
            ),
        ),
    }
}


def verify_pooled_sort_seq_dataset(
    name: str, data_root: str, abs_root: str | None = None
) -> VerificationReport:
    """One POOLED_SORT_SEQ_DATASETS entry's report (written by the caller).

    ``abs_root`` defaults to the registry root under ``data_root``; the loader's
    verification entry point passes the store it just built. The released table is
    re-read from the store's own ``raw/`` directory, so L2 compares the stored estimates
    to the bytes the build consumed, and the three provenance audits re-read the paper
    and the deferral target in the library mirror.
    """
    import torchcell.datasets.scerevisiae.vaishnav2022 as vaishnav
    from torchcell.verification.pooled_sort_seq import (
        l2_released_values,
        l4_read_count_coverage,
        verify_pooled_sort_seq_dataset_streaming,
    )
    from torchcell.verification.sourced import audit_sourced_value, library_available

    spec = POOLED_SORT_SEQ_DATASETS[name]
    root = abs_root or osp.join(data_root, spec["root"])
    report = verify_pooled_sort_seq_dataset_streaming(
        lambda: stream_records(root),
        dataset_name=vaishnav.PooledPromoterExpressionVaishnav2022Dataset.__name__,
        provenance=spec["provenance"],
        expected_count=spec["expected_count"],
        maximum=spec["maximum"],
    )
    measurements = vaishnav.read_measurements(
        osp.join(root, "raw", vaishnav.MOLEVOL_NAME),
        osp.join(root, "raw", vaishnav.TESTDATA_NAME),
    )
    import pandas as pd

    # The cell is a float or NaN; casting before ``pd.isna`` keeps the argument a
    # ``float`` under every pandas-stubs release (CI's union of scalar types differs
    # from the local one, and a bare itertuples attribute matches neither).
    released: dict[str, float | None] = {}
    for row in measurements.itertuples(index=False):
        level = cast(float, row.expression_level)
        released[str(row.seqID)] = None if pd.isna(level) else float(level)
    report.add(l2_released_values(stream_records(root), released))
    report.add(l4_read_count_coverage(stream_records(root)))
    library_root = osp.join(data_root, "torchcell-library")
    if library_available(library_root):
        for value in vaishnav.SOURCED_VALUES.values():
            report.add(audit_sourced_value(value, library_root))
    return report


def run_pooled_sort_seq(data_root: str) -> bool:
    """Verify pooled sort-seq datasets (L0-L4). True if all pass."""
    all_passed = True
    for name, spec in POOLED_SORT_SEQ_DATASETS.items():
        report = verify_pooled_sort_seq_dataset(name, data_root)
        out = _write_report(report, osp.join(data_root, spec["root"], "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# Protein-fragment complementation datasets (#1457): a pooled library of protein
# variants read through growth, where the identity of a record is the variant sequence.
# --------------------------------------------------------------------------- #
PROTEIN_FRAGMENT_COMPLEMENTATION_DATASETS: dict[str, dict[str, Any]] = {
    "protein_fragment_complementation_faure2022": {
        "root": "data/torchcell/protein_fragment_complementation_faure2022",
        "raw_mirror": "torchcell-raw/faureMappingEnergeticAllosteric2022",
        # The four yeast libraries of Table S6: GRB2-SH3 Binding 33,442 and Abundance
        # 63,367, PSD95-PDZ3 Binding 8,252 and Abundance 6,977. The table's other
        # 495,533 rows (GB1, an in vitro selection with no host) are held out.
        "expected_count": 112038,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/faureMappingEnergeticAllosteric2022/"
                "si/si9.xlsx (41586_2022_4586_MOESM9_ESM.xlsx, Supplementary Table 6, "
                "sheet TableS6)"
            ),
            citation_key="faureMappingEnergeticAllosteric2022",
            sha256=("b5b244fb88661fb7cf1ea32080ebaf8e483169ab3537d26d1d0c583ab885f36f"),
            method=(
                "one record per released Table S6 row of a yeast library: the DiMSum "
                "fitness of one amino-acid variant of GRB2-SH3 or PSD95-PDZ3 in "
                "BindingPCA or AbundancePCA, with its released standard error, growth "
                "rate and mutation order"
            ),
            page=(
                "doi:10.1038/s41586-022-04586-4; Supplementary Table 6 and the "
                "Supplementary Methods"
            ),
        ),
    }
}


def verify_protein_fragment_complementation_dataset(
    name: str, data_root: str, abs_root: str | None = None
) -> VerificationReport:
    """One PROTEIN_FRAGMENT_COMPLEMENTATION_DATASETS entry's report.

    ``abs_root`` defaults to the registry root under ``data_root``. Table S6 is re-read
    from the store's own ``raw/`` directory, so L2 compares the stored numbers with the
    bytes the build consumed. Each sourced value is audited in the library mirror: a
    paper quote in the OCR text, a Supplementary Methods quote in the paragraphs of the
    pinned ``.docx``, and a column description in the cells of the workbook's README.
    """
    import openpyxl

    import torchcell.datasets.scerevisiae.faure2022 as faure
    from torchcell.verification.protein_fragment_complementation import (
        ReleasedValues,
        VariantKey,
        audit_quote_in_text,
        l2_released_values,
        verify_protein_fragment_complementation_dataset_streaming,
    )
    from torchcell.verification.sourced import library_available

    spec = PROTEIN_FRAGMENT_COMPLEMENTATION_DATASETS[name]
    root = abs_root or osp.join(data_root, spec["root"])
    report = verify_protein_fragment_complementation_dataset_streaming(
        lambda: stream_records(root),
        dataset_name=faure.ProteinFragmentComplementationFaure2022Dataset.__name__,
        provenance=spec["provenance"],
        expected_count=spec["expected_count"],
    )
    released: dict[VariantKey, ReleasedValues] = {
        (row.protein, faure.ASSAYS[row.pca_type].value, row.aa_seq): (
            row.fitness,
            row.sigma,
            row.growth_rate,
            row.growth_rate_sigma,
            row.nham_aa,
        )
        for row in faure.read_rows(osp.join(root, "raw", faure.TABLE_S6_NAME))
    }
    report.add(l2_released_values(stream_records(root), released))

    def readme_cells(path: Path) -> list[str]:
        book = openpyxl.load_workbook(path, read_only=True)
        cells = [
            str(cell)
            for row in book[faure.TABLE_S6_README_SHEET].iter_rows(values_only=True)
            for cell in row
            if cell is not None
        ]
        book.close()
        return cells

    library_root = osp.join(data_root, "torchcell-library")
    if library_available(library_root):
        for value in faure.SOURCED_VALUES.values():
            source = str(value.provenance.source_uri)
            if source.endswith(".docx"):
                report.add(
                    audit_quote_in_text(value, library_root, faure.docx_paragraphs)
                )
            elif source.endswith(".xlsx"):
                report.add(audit_quote_in_text(value, library_root, readme_cells))
            else:
                report.add(audit_sourced_value(value, library_root))
    return report


def run_protein_fragment_complementation(data_root: str) -> bool:
    """Verify protein-fragment complementation datasets (L0-L3). True if all pass."""
    all_passed = True
    for name, spec in PROTEIN_FRAGMENT_COMPLEMENTATION_DATASETS.items():
        report = verify_protein_fragment_complementation_dataset(name, data_root)
        out = _write_report(report, osp.join(data_root, spec["root"], "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# Protein-fluorescence datasets (#1516): a tagged protein's own signal, summarized
# over a strain's imaged cells in one session.
# --------------------------------------------------------------------------- #
PROTEIN_FLUORESCENCE_DATASETS: dict[str, dict[str, Any]] = {
    "protein_copy_number_taniguchi2010": {
        "root": "data/torchcell/protein_copy_number_taniguchi2010",
        # Table S6: 1,018 data rows, 1,018 distinct b-numbers, one record each.
        "expected_count": 1018,
        "expected_duplicated": 0,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/taniguchiQuantifyingColiProteome2010/si/"
                "si2/TableS6.xls (Science supporting online material, Table S6)"
            ),
            citation_key="taniguchiQuantifyingColiProteome2010",
            sha256="c170d9b14e9d6e446eb05602b7d8b7f9dbb3686b29718b037a92878ba495b197",
            method=(
                "one record per Table S6 row, a DY330 strain with a C-terminal Venus "
                "fusion on the released b-number; the center is 'Mean_Protein' (YFP "
                "copies per average cell volume, autofluorescence deconvolved), the "
                "spread 'SD_Protein' over the strain's cells and the standard error "
                "the released bootstrap 'Mean err_Protein'; the number of cells per "
                "strain is not released and is a typed gap; the reference is the "
                "fluorophore-free control, zero copies on the released scale"
            ),
            page=(
                "Science 329:533 (doi:10.1126/science.1188308); Table S6 and the "
                "SOM section 'Determination of protein copy number distribution'"
            ),
        ),
    },
    "protein_fluorescence_valenti2025": {
        "root": "data/torchcell/protein_fluorescence_valenti2025",
        # Eight (session, quantity) column triplets of Table S1: 4 x 5,168 +
        # 2 x 5,166 + 2 x 5,169 released (center, SD, n); 18 triplets read "N/A".
        "expected_count": 41342,
        "expected_duplicated": 0,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/valentiProteomewideYeastDegron2024/si/"
                "table_s1_library.xlsx (J Cell Biol Table S1, sheet SupTable1)"
            ),
            citation_key="valentiProteomewideYeastDegron2024",
            sha256="c651d21870eedf830befb23ee36f7e2d1105bd2d9982c42b9a7cf867322f9abe",
            method=(
                "one record per released (center, SD, n) triplet of one AID*-eGFP "
                "strain in one imaging session (before and after the 30 min "
                "induction, before and after the 24 h induction) and one per-cell "
                "quantity (mean or total GFP intensity); the center is stored as "
                "released with no autofluorescence subtracted, and the reference is "
                "the non-fluorescent control of the same session from the legend"
            ),
            page=(
                "J Cell Biol 224:e202409050 (doi:10.1083/jcb.202409050); Table S1, "
                "the four 'cell fluorescence quantification' column groups and the "
                "sheet 'Legends'"
            ),
        ),
    },
}


def _protein_fluorescence_release(
    name: str, root: str
) -> tuple[Mapping[Any, Sequence[Any]], list[Any]]:
    """The released triplets of one entry and its quotes from the mirrored OCR text.

    Each loader owns the reading of its pinned release, re-read here from the store's
    own ``raw/`` directory. The quotes returned are those the library mirror holds as
    text; a spreadsheet-cell quote is pinned by the raw file's sha256 instead.
    """
    if name == "protein_copy_number_taniguchi2010":
        import torchcell.datasets.ecoli.taniguchi2010 as taniguchi

        rows = taniguchi.read_table(osp.join(root, "raw", taniguchi.TABLE_S6_FILE))
        return (
            taniguchi.released_triplets(rows),
            list(taniguchi.SOURCED_VALUES.values()),
        )
    import torchcell.datasets.scerevisiae.valenti2025 as valenti

    table = valenti.read_library_table(osp.join(root, "raw", valenti.S1_FILENAME))
    return (
        valenti.released_triplets(table),
        [
            value
            for value in valenti.SOURCED_VALUES.values()
            if value.provenance.source_uri == valenti.PAPER_MD
        ],
    )


def verify_protein_fluorescence_dataset(
    name: str,
    data_root: str,
    abs_root: str | None = None,
    *,
    hosts: dict[tuple[str, ...], _Host] | None = None,
) -> VerificationReport:
    """One PROTEIN_FLUORESCENCE_DATASETS entry's report (written by the caller).

    ``abs_root`` defaults to the registry root under ``data_root``; the loader's
    verification entry point passes the store it just built. The released table is
    re-read from the store's own ``raw/`` directory, so L2 compares the stored triplets
    with the bytes the build consumed, and the values sourced from the paper's text
    are re-read in the library mirror. The host's gene universe feeds the genome-reference
    rules, which are reported and never gate.
    """
    from torchcell.verification.protein_fluorescence import (
        l2_released_values,
        verify_protein_fluorescence_dataset_streaming,
    )
    from torchcell.verification.sourced import audit_sourced_value, library_available

    spec = PROTEIN_FLUORESCENCE_DATASETS[name]
    hosts = {} if hosts is None else hosts
    root = abs_root or osp.join(data_root, spec["root"])
    reference = _first_genome_reference(root)
    host = _host_for_dataset(
        name, (_reference_assembly_set(reference),), reference, data_root, hosts
    )
    report = verify_protein_fluorescence_dataset_streaming(
        lambda: stream_records(root),
        dataset_name=name,
        provenance=spec["provenance"],
        expected_count=spec["expected_count"],
        expected_duplicated=spec["expected_duplicated"],
        resolve_gene_name=host.resolve_gene_name,
        sgd_genes=host.universe,
        gene_universe_label=host.label,
        min_containment=MIN_RNASEQ_GENE_CONTAINMENT,
    )
    released, quotes = _protein_fluorescence_release(name, root)
    report.add(l2_released_values(stream_records(root), released))
    library_root = osp.join(data_root, "torchcell-library")
    if library_available(library_root):
        # The spreadsheet-cell quotes are pinned by the raw file's sha256, which the
        # build verifies; the text audit covers the quotes read from the OCR text.
        for value in quotes:
            report.add(audit_sourced_value(value, library_root))
    return report


def run_protein_fluorescence(data_root: str) -> bool:
    """Verify protein-fluorescence datasets (L0-L4). True if all pass."""
    hosts: dict[tuple[str, ...], _Host] = {}
    all_passed = True
    for name, spec in PROTEIN_FLUORESCENCE_DATASETS.items():
        report = verify_protein_fluorescence_dataset(name, data_root, hosts=hosts)
        out = _write_report(report, osp.join(data_root, spec["root"], "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# Promoter-activity datasets on yeast: one promoter driving a reporter, read per strain
# --------------------------------------------------------------------------- #
_DUVEAU2021_MIRROR = (
    "$DATA_ROOT/torchcell-raw/duveauMutationalSourcesTransregulatory2021/si/"
)
_DUVEAU2021_PAGE = (
    "eLife 10:e67806 (doi:10.7554/eLife.67806); Materials and methods, 'Measuring "
    "YFP expression by flow cytometry' and 'Mutant strains selected for mapping'"
)
PROMOTER_ACTIVITY_DATASETS: dict[str, dict[str, Any]] = {
    "promoter_activity_single_site_duveau2021": {
        "root": "data/torchcell/promoter_activity_single_site_duveau2021",
        "dataset_class": "PromoterActivitySingleSiteDuveau2021Dataset",
        "loader_module": "torchcell.datasets.scerevisiae.duveau2021",
        # One record per Supplementary File 6 data row.
        "expected_count": 41,
        "provenance": Provenance(
            source_uri=_DUVEAU2021_MIRROR + "si11.xls (Supplementary File 6)",
            citation_key="duveauMutationalSourcesTransregulatory2021",
            sha256="84aa1806572828a268bfb533d3b4afdd4e966a98eea4a40aea02a6f0e6182e44",
            method=(
                "one record per single-site mutant row: the mutation rebuilt in "
                "progenitor YPW1139 (PTDH3-YFP at ho), phenotype = released median YFP "
                "fluorescence relative to the progenitor, with the released SD and n"
            ),
            page=_DUVEAU2021_PAGE,
        ),
    },
    "promoter_activity_ems_duveau2021": {
        "root": "data/torchcell/promoter_activity_ems_duveau2021",
        "dataset_class": "PromoterActivityEmsDuveau2021Dataset",
        "loader_module": "torchcell.datasets.scerevisiae.duveau2021",
        # 97 released EMS strains, every one stored (the ANEUPLOIDY and MULTIGENIC
        # rows of four of them on their own leaves).
        "expected_count": 97,
        "provenance": Provenance(
            source_uri=_DUVEAU2021_MIRROR + "si7.xls (Supplementary File 2)",
            citation_key="duveauMutationalSourcesTransregulatory2021",
            sha256="322eebdb8e775ccbdb3b08ef8687b3afa4ada42595a0c4261fa9d7620cc96bfb",
            method=(
                "one record per EMS mutant strain: every mutation row released for "
                "the strain as one variant call on its progenitor (YPW1139 or YPW1), "
                "phenotype = released median YFP fluorescence relative to the "
                "progenitor, with the released SD and n"
            ),
            page=_DUVEAU2021_PAGE,
        ),
    },
    "promoter_activity_ems_retest_duveau2021": {
        "root": "data/torchcell/promoter_activity_ems_retest_duveau2021",
        "dataset_class": "PromoterActivityEmsRetestDuveau2021Dataset",
        "loader_module": "torchcell.datasets.scerevisiae.duveau2021",
        # 41 Supplementary File 6 rows name 40 EMS strains (YPW54 heads two rows with
        # one reading), every one stored.
        "expected_count": 40,
        "provenance": Provenance(
            source_uri=_DUVEAU2021_MIRROR
            + "si11.xls (Supplementary File 6, EMS Mutants columns) and si7.xls "
            "(Supplementary File 2, the strain's mutation list)",
            citation_key="duveauMutationalSourcesTransregulatory2021",
            sha256="84aa1806572828a268bfb533d3b4afdd4e966a98eea4a40aea02a6f0e6182e44",
            method=(
                "one record per EMS mutant strain re-measured beside the single-site "
                "mutants: every File 2 mutation row of the strain as one variant call "
                "on the progenitor its released Collection names, phenotype = the "
                "File 6 median YFP fluorescence relative to the progenitor, with the "
                "released SD and n"
            ),
            page=_DUVEAU2021_PAGE,
        ),
    },
    "promoter_reporter_keren2013": {
        "root": "data/torchcell/promoter_reporter_keren2013",
        "dataset_class": "PromoterReporterKeren2013Dataset",
        "loader_module": "torchcell.datasets.scerevisiae.keren2013",
        # The loader keeps its quotes in one dict rather than as module attributes.
        "sourced_values_attr": "SOURCED_VALUES",
        # L2 re-reads Table S3 from the store's raw/ and compares every reading.
        "released_values": True,
        # L4: the measured promoters' genes against the S288C gene universe.
        "sgd_gene_containment": True,
        "raw_mirror": "torchcell-raw/kerenPromotersMaintainTheir2013",
        # Every numeric cell of Table S3: 859 strains x 10 conditions = 8,590 cells,
        # less the 177 the release writes as "NaN" (no number to store).
        "expected_count": 8413,
        # The released activity is background-subtracted and floored at the
        # condition's detection level; the smallest released number is 0.
        "minimum": 0.0,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/kerenPromotersMaintainTheir2013/si/"
                "si2.xlsx (msb201359-s2.xlsx, PMC3817408), sheet 'Table S3'"
            ),
            citation_key="kerenPromotersMaintainTheir2013",
            sha256=("df8963a15f24b4f0892fb72c28f00524ca13108f40998e8d8d35df2cdf8359cc"),
            method=(
                "one record per numeric Table S3 cell: the promoter activity of one "
                "library strain (a native promoter driving Venus at the HIS3 locus) "
                "in one of the ten growth conditions"
            ),
            page=(
                "Mol Syst Biol 9:701 (doi:10.1038/msb.2013.59); Supplementary "
                "Tables S1-S3"
            ),
        ),
    },
}


def verify_promoter_activity_dataset(
    name: str, data_root: str, abs_root: str | None = None
) -> VerificationReport:
    """One PROMOTER_ACTIVITY_DATASETS entry's report (written by the caller).

    The genome is opened only if a record names a promoter gene to resolve; a store
    whose records carry the promoter by name alone never touches it. The sourced
    values of the entry's ``loader_module`` are re-read against the library mirror
    when it is mounted: every ``SourcedValue`` attribute of the module, or the values
    of the dict its ``sourced_values_attr`` names. An entry may declare two more
    rules:

    - ``released_values`` (Keren 2013): L2 re-reads the released workbook from the
      store's own ``raw/`` directory with the loader's ``read_release`` and compares
      every stored number with the release's number for its reading
      (``l2_released_values``), so the store holds exactly what the release holds.
    - ``sgd_gene_containment`` (Keren 2013): L4, the measured promoters' genes
      against the S288C gene universe, a report-class finding.

    ``minimum`` (default 0.0) is the floor of the value-fidelity rule.
    """
    from torchcell.verification.promoter_activity import (
        l2_released_values,
        verify_promoter_activity_dataset_streaming,
    )
    from torchcell.verification.sourced import audit_sourced_value, library_available

    spec = PROMOTER_ACTIVITY_DATASETS[name]
    loader = importlib.import_module(spec["loader_module"])
    root = abs_root or osp.join(data_root, spec["root"])
    opened: list[Any] = []

    def resolve_gene_name(gene: str) -> Any:
        """Open the genome on the first gene to resolve, once for the whole store."""
        if not opened:
            opened.append(_genome(data_root))
        return opened[0].resolve_gene_name(gene)

    report = verify_promoter_activity_dataset_streaming(
        lambda: stream_records(root),
        dataset_name=spec["dataset_class"],
        provenance=spec["provenance"],
        expected_count=spec["expected_count"],
        resolve_gene_name=resolve_gene_name,
        minimum=spec.get("minimum", 0.0),
    )
    if spec.get("released_values", False):
        release = loader.read_release(osp.join(root, "raw", loader.TABLES_NAME))
        measured = release[release["activity"].notna()]
        released: dict[str, float] = {}
        for row in measured.itertuples(index=False):
            well_id = loader.reading_id(str(row.condition), str(row.internal_id))
            released[well_id] = float(cast(float, row.activity))
        report.add(l2_released_values(stream_records(root), released))
    if spec.get("sgd_gene_containment", False):
        report.add(
            _l4_rnaseq_gene_containment(
                _sgd_gene_set(data_root),
                {
                    str(record["experiment"]["phenotype"]["promoter_gene"])
                    for record in stream_records(root)
                },
            )
        )
    library_root = osp.join(data_root, "torchcell-library")
    if library_available(library_root):
        attr = spec.get("sourced_values_attr")
        values = (
            vars(loader).values() if attr is None else getattr(loader, attr).values()
        )
        for value in values:
            if isinstance(value, SourcedValue):
                report.add(audit_sourced_value(value, library_root))
    return report


def run_promoter_activity(data_root: str) -> bool:
    """Verify yeast promoter-activity datasets (L0-L4). True if all pass."""
    all_passed = True
    for name, spec in PROMOTER_ACTIVITY_DATASETS.items():
        report = verify_promoter_activity_dataset(name, data_root)
        out = _write_report(report, osp.join(data_root, spec["root"], "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# Pooled barcode-count MPRA datasets (#1427): the sort-seq family's sibling, where a
# record is one library sequence's RNA and DNA barcode counts in one released sample.
# --------------------------------------------------------------------------- #
POOLED_BARCODE_MPRA_DATASETS: dict[str, dict[str, Any]] = {
    "pooled_barcode_mpra_renganaath2020": {
        "root": "data/torchcell/pooled_barcode_mpra_renganaath2020",
        "raw_mirror": "torchcell-raw/renganaathSystematicIdentificationCisregulatory2020",
        # Every (oligo, sample) cell pair of the count workbook: 6,463 TSS oligos in
        # 14 samples plus 9,592 Upstream oligos in 6. The 32,110 whose DNA cell is
        # empty are records with a typed gap on dna_count, not refusals.
        "expected_count": 148034,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/"
                "renganaathSystematicIdentificationCisregulatory2020/si/si9.xls "
                "(eLife Supplementary file 2, the oligo count workbook) and "
                "si/si8.xlsx (the oligo design table)"
            ),
            citation_key="renganaathSystematicIdentificationCisregulatory2020",
            sha256=("14204570070934b57cdc69812973ceb9b4e77e341652ab130fb3b63da4aa9e4e"),
            method=(
                "one record per released (oligo, sample) cell pair of the count "
                "workbook: the RNA and the DNA barcode counts of one library oligo in "
                "one sample, as released, with the oligo's designed sequence from the "
                "design table on the genotype"
            ),
            page="eLife 9:e62669 (doi:10.7554/eLife.62669)",
        ),
    }
}


def verify_pooled_barcode_mpra_dataset(
    name: str, data_root: str, abs_root: str | None = None
) -> VerificationReport:
    """One POOLED_BARCODE_MPRA_DATASETS entry's report (written by the caller).

    ``abs_root`` defaults to the registry root under ``data_root``; the loader's
    verification entry point passes the store it just built. The released workbook is
    re-read from the store's own ``raw/`` directory, so L2 compares the stored counts
    to the bytes the build consumed, and the provenance audits re-read the paper in the
    library mirror.
    """
    from pathlib import Path

    import pandas as pd

    import torchcell.datasets.scerevisiae.renganaath2020 as renganaath
    from torchcell.verification.pooled_barcode_mpra import (
        SampleKey,
        l2_released_counts,
        l4_sample_coverage,
        verify_pooled_barcode_mpra_dataset_streaming,
    )
    from torchcell.verification.sourced import audit_sourced_value, library_available

    spec = POOLED_BARCODE_MPRA_DATASETS[name]
    root = abs_root or osp.join(data_root, spec["root"])
    report = verify_pooled_barcode_mpra_dataset_streaming(
        lambda: stream_records(root),
        dataset_name=renganaath.PooledBarcodeMpraRenganaath2020Dataset.__name__,
        provenance=spec["provenance"],
        expected_count=spec["expected_count"],
    )
    counts = renganaath.read_counts(Path(root) / "raw" / renganaath.COUNTS_NAME)
    released: dict[SampleKey, tuple[int | None, int | None]] = {}
    for row in counts.itertuples(index=False):
        rna, dna = row.rna_count, row.dna_count
        released[(str(row.library_id), str(row.sequence_id), str(row.replicate_id))] = (
            None if pd.isna(rna) else int(cast(int, rna)),
            None if pd.isna(dna) else int(cast(int, dna)),
        )
    report.add(l2_released_counts(stream_records(root), released))
    report.add(l4_sample_coverage(stream_records(root)))
    library_root = osp.join(data_root, "torchcell-library")
    if library_available(library_root):
        for value in renganaath.SOURCED_VALUES.values():
            report.add(audit_sourced_value(value, library_root))
    return report


def run_pooled_barcode_mpra(data_root: str) -> bool:
    """Verify pooled barcode-count MPRA datasets (L0-L4). True if all pass."""
    all_passed = True
    for name, spec in POOLED_BARCODE_MPRA_DATASETS.items():
        report = verify_pooled_barcode_mpra_dataset(name, data_root)
        out = _write_report(report, osp.join(data_root, spec["root"], "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# Single-cell normalized expression (#1292): one record per released single cell,
# storing the cell's released column. The verifier re-reads the released tables, so
# L2 compares every stored value with the bytes the build consumed.
# --------------------------------------------------------------------------- #
SINGLE_CELL_NORMALIZED_EXPRESSION_DATASETS: dict[str, dict[str, Any]] = {
    "single_cell_expression_nadal_ribelles2019": {
        "root": "data/torchcell/single_cell_expression_nadal_ribelles2019",
        "raw_mirror": (
            "torchcell-raw/nadal-ribellesSensitiveHighthroughputSinglecell2019"
        ),
        # 127 BY4741 + 48 YJM789 released cell columns (GEO GSE122392)
        "expected_count": 175,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/"
                "nadal-ribellesSensitiveHighthroughputSinglecell2019/data/"
                "GSE122392_normExpression_YPD_NatMicro.tab.gz and "
                "GSE122392_normExpression_YJM_NatMicro.tab.gz (GEO GSE122392 "
                "supplementary files), with GSE122392_series_matrix.txt.gz"
            ),
            citation_key="nadal-ribellesSensitiveHighthroughputSinglecell2019",
            sha256="2d64664d20c027bb5659d4caeed76f3470254aeb5ab84c78a775efba0c90a61c",
            method=(
                "one record per released cell column: the column's 7,272 normalized "
                "expression values (yscRNA-seq UMI counts over the cell's DESeq2 "
                "size factor) verbatim, keyed by the released geneName, a name on "
                "two rows keeping both values; one reference per strain, the "
                "per-row mean of its cells"
            ),
            page=(
                "Nat. Microbiol. 4:683 (doi:10.1038/s41564-018-0346-9); Methods "
                "'Normalization'; Data availability; GEO GSE122392"
            ),
        ),
    }
}


def verify_single_cell_normalized_expression_dataset(
    name: str, data_root: str, abs_root: str | None = None
) -> VerificationReport:
    """One SINGLE_CELL_NORMALIZED_EXPRESSION_DATASETS entry's report.

    ``abs_root`` defaults to the registry root under ``data_root``; the loader's
    ``verify_build`` passes the store it just built. The released tables and the
    series matrix are re-read from the store's own ``raw/`` directory. The L4
    ``gene_containment_sgd`` row compares the released names with the S288C
    annotation and is a finding, never a gate: the release's rows are transcripts of
    the Xu et al. annotation (SUTs, CUTs and multi-ORF transcripts among them).
    """
    import torchcell.datasets.scerevisiae.nadal_ribelles2019 as nadal
    from torchcell.verification.single_cell_normalized_expression import (
        verify_single_cell_normalized_expression_streaming,
    )
    from torchcell.verification.sourced import audit_sourced_value, library_available

    spec = SINGLE_CELL_NORMALIZED_EXPRESSION_DATASETS[name]
    root = abs_root or osp.join(data_root, spec["root"])
    raw = osp.join(root, "raw")
    tables = {
        strain: nadal.read_expression_table(osp.join(raw, table_name))
        for strain, table_name in nadal.STRAIN_TABLES.items()
    }
    positions = nadal.row_positions(tables["BY4741"].feature_names)
    released = {
        cell_id: nadal.column_expression(positions, column)
        for table in tables.values()
        for cell_id, column in zip(table.cell_ids, table.values, strict=True)
    }
    report = verify_single_cell_normalized_expression_streaming(
        lambda: stream_records(root),
        dataset_name=nadal.SingleCellExpressionNadalRibelles2019Dataset.__name__,
        provenance=spec["provenance"],
        expected_count=spec["expected_count"],
        released=released,
        normalization=nadal.NORMALIZATION,
        measurement_type=nadal.MEASUREMENT_TYPE,
    )
    matrix_text = nadal.series_matrix_text(osp.join(raw, nadal.SERIES_MATRIX_NAME))
    missing = [quote for quote in nadal.GEO_QUOTES if quote not in matrix_text]
    report.add(
        LevelResult(
            level=Level.L3,
            name="geo_statements_present",
            passed=not missing,
            message=(
                f"all {len(nadal.GEO_QUOTES)} quoted GEO statements are in the "
                "series matrix"
                if not missing
                else f"{len(missing)} quoted GEO statements are not in the series "
                "matrix"
            ),
            details={"missing": missing},
        )
    )
    library_root = osp.join(data_root, "torchcell-library")
    if library_available(library_root):
        for value in nadal.SOURCED_VALUES.values():
            report.add(audit_sourced_value(value, library_root))
    by4741 = tables["BY4741"]
    undetected = sum(
        1
        for row in range(len(by4741.feature_names))
        if all(column[row] == 0.0 for column in by4741.values)
    )
    report.add(
        LevelResult(
            level=Level.L4,
            name="paper_undetected_feature_rows",
            passed=(
                undetected == nadal.PAPER_UNDETECTED_ROWS_BY4741
                and len(by4741.feature_names) == nadal.N_FEATURE_ROWS
            ),
            message=(
                f"{undetected} of {len(by4741.feature_names)} released rows are 0 in "
                f"all {len(by4741.cell_ids)} BY4741 cells; the paper states "
                f"{nadal.PAPER_UNDETECTED_ROWS_BY4741} of {nadal.N_FEATURE_ROWS}"
            ),
            details={
                "undetected": undetected,
                "n_rows": len(by4741.feature_names),
                "paper_undetected": nadal.PAPER_UNDETECTED_ROWS_BY4741,
            },
        )
    )
    report.add(_l4_rnaseq_gene_containment(_sgd_gene_set(data_root), set(positions)))
    return report


def run_single_cell_normalized_expression(data_root: str) -> bool:
    """Verify single-cell normalized-expression datasets (L0-L4). True if all pass."""
    all_passed = True
    for name, spec in SINGLE_CELL_NORMALIZED_EXPRESSION_DATASETS.items():
        report = verify_single_cell_normalized_expression_dataset(name, data_root)
        out = _write_report(report, osp.join(data_root, spec["root"], "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# Perturbation-on-segregant datasets (a CRISPRi guide on a haplotype mosaic)
# --------------------------------------------------------------------------- #
SEGREGANT_PERTURBATION_DATASETS: dict[str, dict[str, Any]] = {
    "crispri_segregant_goldstein2025": {
        "root": "data/torchcell/crispri_segregant_goldstein2025",
        # 3,063,933 R_ATC + 3,003,157 R_CON gene-targeting lineages of Supplemental
        # Information 10 and 11; the 74,658 control-gRNA lineages (37,912 + 36,746) are
        # the normalization reference and are ledgered, as Hale 2024's are (#1171).
        "expected_count": 6067090,
        "release": "goldstein2025",
        "provenance": Provenance(
            source_uri="https://doi.org/10.1093/genetics/iyaf136",
            citation_key="goldsteinGlobalEpistasisBudding2025",
            method=(
                "the Hale 2024 double-barcoded pool (BY4716 x 322134S segregants and "
                "the BY parent, each carrying one integrated dCas9-Mxi1 CRISPRi guide) "
                "re-assayed in SC-Ura with 2% glycerol and 2% ethanol at 30 C; one "
                "record per double-barcode lineage per assay (R_ATC induced with 250 "
                "ng/mL aTc, R_CON uninduced); phenotype = released PyFitSeq relative "
                "fitness over 0, 2, 4, 6 generations after the control-gRNA median and "
                "R_CON-mean normalization, uncertainty = PyFitSeq estimation error; "
                "background = run-length-encoded HMM hard calls of the deposit's "
                "5,717-marker matrix (byte-identical to Hale 2024 Supplemental Data 2) "
                "against BY (S288C R64-4-1) and 3S (genomes tier "
                "hale2024_322134S_variants); raw mirror "
                "torchcell-raw/goldsteinGlobalEpistasisBudding2025 (figshare "
                "10.25386/genetics.29150642)"
            ),
            page="Genetics iyaf136; Materials and methods; Supplemental Information "
            "10, 11; source_data.zip; READ_ME.txt",
            sha256="e1b9c18c1b53cff085ba156f8369dda23e81590774cd87a1f7d3f132791fcbc4",
        ),
    },
    "crispri_segregant_hale2024": {
        "root": "data/torchcell/crispri_segregant_hale2024",
        # 2,923,436 ATC1 + 2,857,376 ATC2 + 2,911,823 CON gene-targeting lineages; the
        # 106,796 control-gRNA lineages are the normalization reference and are ledgered.
        "expected_count": 8692635,
        "provenance": Provenance(
            source_uri="https://doi.org/10.1038/s41467-024-48626-1",
            citation_key="haleGenomescaleAnalysisInteractions2024",
            method=(
                "169 barcoded BY4716 x 322134S segregants and the BY parent, each "
                "carrying one integrated dCas9-Mxi1 CRISPRi guide (8,046 guides, 1,721 "
                "genes); one record per double-barcode lineage per assay (ATC1, ATC2 "
                "induced with 250 ng/mL ATC, CON uninduced); phenotype = released "
                "PyFitSeq relative fitness after the paper's control-gRNA and CON-mean "
                "normalization, uncertainty = PyFitSeq estimation error (observed-"
                "information SE); background = run-length-encoded HMM hard calls of "
                "Supplemental Data 12 against BY (S288C R64-4-1) and 3S (its variant "
                "table, genomes tier hale2024_322134S_variants); raw mirror "
                "torchcell-raw/haleGenomescaleAnalysisInteractions2024 (PMC-cloud and "
                "Figshare 10.6084/m9.figshare.24578995.v1 byte-identical)"
            ),
            page="Nat Commun 15:4234; Methods 'Fitness assay', 'Fitness estimation'; "
            "Supplemental Data 1, 2, 3, 6, 7, 8, 12, 13",
            sha256="8e60ce440713273e6845874fc7eaf4d386174f4f12cbc6e622d76c83e1172a67",
        ),
    },
}


def verify_segregant_perturbation_dataset(
    name: str, data_root: str
) -> VerificationReport:
    """Verify one perturbation-on-segregant store (L0-L4) and write its report."""
    from torchcell.datasets.scerevisiae import hale2024
    from torchcell.sequence.genome.registry import HALE2024_3S_VARIANTS
    from torchcell.verification.segregant_perturbation import (
        goldstein_release,
        hale_release,
        verify_segregant_perturbation_streaming,
    )

    spec = SEGREGANT_PERTURBATION_DATASETS[name]
    # Goldstein 2025 releases no guide table: its guides are Hale 2024's, so the L4
    # guide rule reads Supplemental Data 3 from the Hale 2024 raw mirror.
    goldstein = spec.get("release") == "goldstein2025"
    release = goldstein_release() if goldstein else hale_release()
    guide_library = (
        osp.join(data_root, hale2024.RAW_DIR_REL, hale2024.raw_relpath(hale2024.SD3))
        if goldstein
        else None
    )
    abs_root = osp.join(data_root, spec["root"])
    genome = _genome(data_root)
    s288c = resolve(SGD_S288C_R64, hale2024.S288C_ASSEMBLY_FSA, data_root=data_root)
    variants = resolve(HALE2024_3S_VARIANTS, hale2024.SD13, data_root=data_root)
    report = verify_segregant_perturbation_streaming(
        stream_records(abs_root),
        dataset_name=name,
        provenance=spec["provenance"],
        expected_count=spec["expected_count"],
        raw_dir=osp.join(abs_root, "raw"),
        preprocess_dir=osp.join(abs_root, "preprocess"),
        s288c_fasta=s288c,
        variant_table=variants,
        parent_files={hale2024.S288C_ASSEMBLY_FSA: s288c, hale2024.SD13: variants},
        library_root=osp.join(data_root, "torchcell-library"),
        raw_root=osp.join(data_root, "torchcell-raw"),
        resolve_gene_name=genome.resolve_gene_name,
        sgd_genes=_sgd_gene_set(data_root),
        release=release,
        guide_library=guide_library,
    )
    _write_report(report, osp.join(abs_root, "preprocess"))
    return report


def run_segregant_perturbation(data_root: str) -> bool:
    """Verify every perturbation-on-segregant dataset. True if all pass."""
    all_passed = True
    for name in SEGREGANT_PERTURBATION_DATASETS:
        report = verify_segregant_perturbation_dataset(name, data_root)
        print(report.summary())
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# #889: gene interaction, gene essentiality and SynLethDB pair families
#
# These three registries hold the yeast stores the 2026.10.10 pre-build sweep found no
# verifier for. Each entry pins the released files the family verifier re-reads (the
# store's own raw/ bytes, sha256 as consumed by the served build) and the sentences
# that define them, so the L2 rules compare a store to its release rather than to its
# loader. Every count is the release's, derived by
# experiments/036-dataset-fixes-before-kg-build/scripts/no_verifier_store_release_counts.py.
# --------------------------------------------------------------------------- #
_COSTANZO2016_SI = Provenance(
    source_uri="si/si1.md",
    citation_key="costanzoGlobalGeneticInteraction2016",
    sha256="1828703b0ff739fdf1c0d9232fe4fd81a3ce95a1b111780f55ef63bfa676880e",
)
_KUZMIN2018_SI = Provenance(
    source_uri="si/si1.md",
    citation_key="kuzminSystematicAnalysisComplex2018",
    sha256="2ec80d05d823976e12add17699ad759bcd983768d2f53e7eb6c0185b963b8291",
)
_KUZMIN2020_SI = Provenance(
    source_uri="si/si1.md",
    citation_key="kuzminExploringWholegenomeDuplicate2020",
    sha256="69179c57ada82e99faa40a800fa311e0ad300ac3bde8ea1f310e6c7caf9567fe",
)
_SYNLETHDB_PAPER = Provenance(
    source_uri="paper.md",
    citation_key="wangSynLethDB20Webbased2022",
    sha256="acaee2c7e16480fb39656cdf6a5e7ac621c34f08b41433dcab2cebe7daf1f20a",
)

COSTANZO2016_DATA_FILE_S1: list[ReleasedFile] = [
    ReleasedFile(
        name="SGA_DAmP.txt",
        sha256="581eafbc7a30155f5af7777101e6f94cfd03fcf0242ee76ecce47aa88d75ebc8",
    ),
    ReleasedFile(
        name="SGA_ExE.txt",
        sha256="84dfe41a09192479842dc0055373c35afcb5246c8e11bb9724326615f5162f7d",
    ),
    ReleasedFile(
        name="SGA_ExN_NxE.txt",
        sha256="d8b183a80da1d52bbf66c134d4707c1c243c2cf1689859aee72c28e4d4adffca",
    ),
    ReleasedFile(
        name="SGA_NxN.txt",
        sha256="c413d1bfab7e79a2db142ba3e43572411216f24c23df71bb1e180163da1304ae",
    ),
]
KUZMIN2018_DATA_S1: list[ReleasedFile] = [
    ReleasedFile(
        name="aao1729_data_s1.tsv",
        sha256="c82b60f98590071fcb07b74b672958a5863b58e03b78631e6235cb664ee82afb",
    )
]
KUZMIN2020_TABLES_S1_S3: list[ReleasedFile] = [
    ReleasedFile(
        name="aaz5667-Table-S1.xlsx",
        sha256="4180577d53d5012c6c747227cbeca8a2d09f59bd8028d3bb2f5fd84601c77def",
    ),
    ReleasedFile(
        name="aaz5667-Table-S3.xlsx",
        sha256="625420bed5de3563c9f1b4f1909a627aa4d8dd1b629c3f8a3596eb99e132c54f",
    ),
]

_COSTANZO2016_QUOTES: list[SourcedValue] = [
    SourcedValue(
        value="Data File S1 holds every tested pair, unfiltered",
        provenance=_COSTANZO2016_SI,
        quote=(
            "We note that Data Files S1-S2 contain raw interaction data corresponding "
            "to all tested gene pairs."
        ),
        note="why the count is every released row and why both signs must be present",
    ),
    SourcedValue(
        value="column 6 is the stored score",
        provenance=_COSTANZO2016_SI,
        quote="Genetic interaction score (ε)",
        note="Data File S1 column list, 'Supplementary Data File Descriptions'",
    ),
]
_KUZMIN2018_QUOTES: list[SourcedValue] = [
    SourcedValue(
        value="Additional Data S1 is the raw dataset",
        provenance=_KUZMIN2018_SI,
        quote="# Additional Data S1. Raw genetic interaction dataset.",
        note="why the count is every released row of the arm and why both signs are "
        "expected",
    ),
    SourcedValue(
        value="column 7 is the stored score",
        provenance=_KUZMIN2018_SI,
        quote="7. Final genetic interaction score (trigenic tau / digenic epsilon).",
        note="Additional Data S1 column 7; the loaders read its released header "
        "'Adjusted genetic interaction score (epsilon or tau)'",
    ),
    SourcedValue(
        value="digenic rows are double mutants",
        provenance=_KUZMIN2018_SI,
        quote=(
            "‘digenic’ for double mutants resulting from a cross between a single "
            "mutant control query and a single mutant array strain"
        ),
    ),
    SourcedValue(
        value="trigenic rows are triple mutants",
        provenance=_KUZMIN2018_SI,
        quote=(
            "‘trigenic’ for triple mutants resulting from a cross between a double "
            "mutant query and a single mutant array strain"
        ),
    ),
]
_KUZMIN2020_QUOTES: list[SourcedValue] = [
    SourcedValue(
        value="Table S1 is the main screen",
        provenance=_KUZMIN2020_SI,
        quote="# Table S1. Raw genetic interaction dataset.",
    ),
    SourcedValue(
        value="Table S3 is the pilot screens",
        provenance=_KUZMIN2020_SI,
        quote="# Table S3. Raw genetic interaction dataset from pilot screens.",
    ),
    SourcedValue(
        value="column 7 is the stored score",
        provenance=_KUZMIN2020_SI,
        quote="7. Final genetic interaction score (trigenic tau / digenic epsilon).",
        note="Tables S1 and S3 column 7; released header 'Adjusted genetic interaction "
        "score (epsilon or tau)'",
    ),
]


_SHARIFPOOR2012_KEY = "sharifpoorFunctionalWiringYeast2012"
_SHARIFPOOR2012_PAPER = Provenance(
    source_uri="paper.md",
    citation_key=_SHARIFPOOR2012_KEY,
    sha256="9f86112fa64eee41e9c88b418399de7d707fbee7d02de0d38a6bc20c9b55a245",
)
#: The supplementary workbook all three Sharifpoor 2012 stores read (their raw/ copy).
SHARIFPOOR2012_WORKBOOK = [
    ReleasedFile(
        name="si3.xlsx",
        sha256="c80d9f8a82e6fdf0db1440da7a78dcf03890d7f26d57f89791b834a0c58ea327",
    )
]
_SHARIFPOOR2012_SDL_QUOTES: list[SourcedValue] = [
    SourcedValue(
        value="Table S3 holds the pairs past |epsilon| >= 0.2, P < 0.05",
        provenance=_SHARIFPOOR2012_PAPER,
        quote=(
            "SDL and SDS interactions were defined as gene pairs that satisfy the "
            "following SGA score cut off: |ε|≥ 0.2, P<0.05 (Table S3)."
        ),
        note="why the count is every Table S3 row; every released score is negative, "
        "so the sign rule is one-sided",
    ),
    SourcedValue(
        value=8,
        provenance=_SHARIFPOOR2012_PAPER,
        quote=(
            "Screens were performed in a 1536 colony format, where each colony is "
            "represented 4 times on the array, producing 8 replicates per gene."
        ),
        note="the stored n_samples",
    ),
]
_SHARIFPOOR2012_SPOT_QUOTES: list[SourcedValue] = [
    SourcedValue(
        value="Table S4 is the quantified spot assay",
        provenance=_SHARIFPOOR2012_PAPER,
        quote=(
            "Spot assays were quantified and assigned confidence scores according to "
            "the calculated standard deviation (Table S4)."
        ),
        note="why the count is every Table S4 row that prints a value; the release "
        "prints confirmed lethal pairs only, so the sign rule is one-sided",
    )
]
_SHARIFPOOR2012_SGA_QUOTES: list[SourcedValue] = [
    SourcedValue(
        value="Table S7 is the kinome double-mutant SGA dataset",
        provenance=_SHARIFPOOR2012_PAPER,
        quote=(
            "We included genetic interaction data for 45 kinases from Costanzo et al, "
            "2010 (Costanzo et al., 2010) (37 of which provided SDL interactions) and "
            "performed genome-wide SGA screens for an additional 30 kinase queries "
            "(Table S7, Fig S5)."
        ),
        note="why the count is every Table S7 measurement, each stored once",
    )
]


def _interaction_spec(
    name: str,
    *,
    expected_count: int,
    order: int,
    released_files: list[ReleasedFile],
    score_column: str,
    combined_type: str | None,
    selection: str,
    companion: str,
    quotes: list[SourcedValue],
    provenance: Provenance,
) -> dict[str, Any]:
    """One GENE_INTERACTION_DATASETS entry (every Costanzo/Kuzmin store has a p-value)."""
    return {
        "root": f"data/torchcell/{name}",
        "expected_count": expected_count,
        "order": order,
        "released_files": released_files,
        "score_column": score_column,
        "p_value_column": COSTANZO2016_P_VALUE
        if combined_type is None
        else KUZMIN_P_VALUE,
        "combined_type": combined_type,
        "selection": selection,
        "companion": companion,
        "quotes": quotes,
        "provenance": provenance,
    }


GENE_INTERACTION_DATASETS: dict[str, dict[str, Any]] = {
    "dmi_costanzo2016": _interaction_spec(
        "dmi_costanzo2016",
        expected_count=20705612,
        order=2,
        released_files=COSTANZO2016_DATA_FILE_S1,
        score_column=COSTANZO2016_SCORE,
        combined_type=None,
        selection="every row of the four Data File S1 tables",
        companion="dmf_costanzo2016",
        quotes=_COSTANZO2016_QUOTES,
        provenance=Provenance(
            source_uri=(
                "$DATA_ROOT/data/torchcell/dmi_costanzo2016/raw/{SGA_DAmP,SGA_ExE,"
                "SGA_ExN_NxE,SGA_NxN}.txt"
            ),
            citation_key="costanzoGlobalGeneticInteraction2016",
            method=(
                "one record per Data File S1 row: the genetic interaction score "
                "(epsilon) and its P-value for the (query strain, array strain) pair at "
                "the row's array type and temperature; reference score 0"
            ),
            page="Science 353:aaf1420, Data File S1 (pair-wise interaction format)",
        ),
    ),
    "dmi_kuzmin2018": _interaction_spec(
        "dmi_kuzmin2018",
        expected_count=410399,
        order=2,
        released_files=KUZMIN2018_DATA_S1,
        score_column=KUZMIN_FINAL_SCORE,
        combined_type="digenic",
        selection="the 'digenic' rows of Additional Data S1",
        companion="dmf_kuzmin2018",
        quotes=_KUZMIN2018_QUOTES,
        provenance=Provenance(
            source_uri="$DATA_ROOT/data/torchcell/dmi_kuzmin2018/raw/aao1729_data_s1.tsv",
            citation_key="kuzminSystematicAnalysisComplex2018",
            sha256=KUZMIN2018_DATA_S1[0].sha256,
            method=(
                "one record per digenic row of Additional Data S1: the final genetic "
                "interaction score (digenic epsilon, column 7) and its p value "
                "(column 8); the ho deletion of a single-mutant control query is "
                "dropped from the genotype"
            ),
            page="Science 360:eaao1729, Additional Data S1",
        ),
    ),
    "tmi_kuzmin2018": _interaction_spec(
        "tmi_kuzmin2018",
        expected_count=91111,
        order=3,
        released_files=KUZMIN2018_DATA_S1,
        score_column=KUZMIN_FINAL_SCORE,
        combined_type="trigenic",
        selection="the 'trigenic' rows of Additional Data S1",
        companion="tmf_kuzmin2018",
        quotes=_KUZMIN2018_QUOTES,
        provenance=Provenance(
            source_uri="$DATA_ROOT/data/torchcell/tmi_kuzmin2018/raw/aao1729_data_s1.tsv",
            citation_key="kuzminSystematicAnalysisComplex2018",
            sha256=KUZMIN2018_DATA_S1[0].sha256,
            method=(
                "one record per trigenic row of Additional Data S1: the final genetic "
                "interaction score (trigenic tau, column 7) and its p value (column 8)"
            ),
            page="Science 360:eaao1729, Additional Data S1",
        ),
    ),
    # A chemical-genetic interaction: ONE gene (its AID degron) scored against a
    # genotoxic agent in the environment, so order 1, at the graph level the records
    # carry. Table S4's normalized colony sizes are not loaded as a fitness store (the
    # loader's docstring says why), so there is no companion and no L4 companion row.
    "degron_cgi_gameiro2025": {
        "root": "data/torchcell/degron_cgi_gameiro2025",
        # 5,620 Table S4 ORFs x 3 genotoxic agents (MMS, HU, CPT), every CGI cell
        "expected_count": 16860,
        "order": 1,
        "graph_level": "hyperedge",
        "released_files": [
            ReleasedFile(
                name="si5.xlsx",
                sha256=(
                    "c664ceaac504dde6f06f4459dd7dbd736b33ea4bae90246cbd0177a487f6e07d"
                ),
            )
        ],
        "workbook_columns": WorkbookInteractionColumns(
            header_row=13,
            column_pairs=((9, 10), (14, 15), (19, 20)),
            score_header="CGI.score",
            p_value_header="p.value",
            failed_p_value="#NUM!",
        ),
        "selection": "the three (CGI.score, p.value) column pairs of Table S4",
        "companion": None,
        "sourced_values_module": "torchcell.datasets.scerevisiae.gameiro2025",
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/data/torchcell/degron_cgi_gameiro2025/raw/si5.xlsx "
                "(Table S4, https://doi.org/10.1083/jcb.202409007)"
            ),
            citation_key="gameiroGenomewideConditionalDegron2024",
            sha256="c664ceaac504dde6f06f4459dd7dbd736b33ea4bae90246cbd0177a487f6e07d",
            method=(
                "one record per (Table S4 ORF, genotoxic agent): the released "
                "chemical-genetic interaction score of the AID-v2 strain (C-terminal "
                "AID*-3myc, GAL1pr-OsTIR1(F74G), 1 uM 5-Ph-IAA) with MMS, HU or CPT on "
                "YP Raf/Gal at 30 C and its Benjamini-Hochberg adjusted p-value; the one "
                "HU p-value released as '#NUM!' (YDR141C) is a typed gap; reference "
                "score 0; n_samples = 4 technical replicate colonies"
            ),
            page="J Cell Biol 224:e202409007, Table S4; Materials and methods",
        ),
    },
    "dmi_kuzmin2020": _interaction_spec(
        "dmi_kuzmin2020",
        expected_count=632797,
        order=2,
        released_files=KUZMIN2020_TABLES_S1_S3,
        score_column=KUZMIN_FINAL_SCORE,
        combined_type="digenic",
        selection="the 'digenic' rows of Tables S1 and S3",
        companion="dmf_kuzmin2020",
        quotes=_KUZMIN2020_QUOTES,
        provenance=Provenance(
            source_uri=(
                "$DATA_ROOT/data/torchcell/dmi_kuzmin2020/raw/aaz5667-Table-S{1,3}.xlsx"
            ),
            citation_key="kuzminExploringWholegenomeDuplicate2020",
            sha256=KUZMIN2020_TABLES_S1_S3[0].sha256,
            method=(
                "one record per digenic row of Tables S1 (main screen) and S3 (pilot "
                "screens), each tagged with its screen_id: the final genetic "
                "interaction score (digenic epsilon) and its p-value"
            ),
            page="Science 368:eaaz5667, Tables S1 and S3",
        ),
    ),
    "dmi_sharifpoor2012": {
        "root": "data/torchcell/dmi_sharifpoor2012",
        # one record per Table S7 measurement: 7,427 rows less the 36 that print an
        # earlier row's measurement again (equal in columns A to F; dropped_records.json)
        "expected_count": 7391,
        "order": 2,
        "released_files": SHARIFPOOR2012_WORKBOOK,
        "sheet": {
            "sheet": "Table S7-SGA dataset",
            "header": (
                "Query ORF",
                "Query gene name",
                "Array ORF",
                "Array gene name",
                "SGA score",
                "p-value",
            ),
            "score_column": "SGA score",
            "p_value_column": "p-value",
            "skip_repeated_rows": True,
        },
        "selection": "every Table S7 row but the 36 that repeat an earlier row",
        "companion": None,
        # 11 pairs are printed on two rows with different values; both rows are stored
        "released_repeated_rows": 11,
        "quotes": _SHARIFPOOR2012_SGA_QUOTES,
        "provenance": Provenance(
            source_uri="$DATA_ROOT/data/torchcell/dmi_sharifpoor2012/raw/si3.xlsx",
            citation_key=_SHARIFPOOR2012_KEY,
            method=(
                "one record per Table S7 row: the SGA score (epsilon) and its p-value "
                "for the (query strain, deletion array strain) pair, thresholded by "
                "the authors; reference score 0"
            ),
            page="Genome Res 22:791, Supplementary Table S7",
            sha256="c80d9f8a82e6fdf0db1440da7a78dcf03890d7f26d57f89791b834a0c58ea327",
        ),
    },
    "sdl_sharifpoor2012": {
        "root": "data/torchcell/sdl_sharifpoor2012",
        # every row of Table S3: 934 (kinase deletion, GST-ORF overexpression) pairs,
        # no pair printed twice
        "expected_count": 934,
        "order": 2,
        "released_files": SHARIFPOOR2012_WORKBOOK,
        "sheet": {
            "sheet": "Table S3-SDL dataset",
            "header": (
                "Kinase (ORF)",
                "Kinase (Gene)",
                "SDL (ORF)",
                "SDL (Gene)",
                "ε-Score",
                "P-Value",
            ),
            "score_column": "ε-Score",
            "p_value_column": "P-Value",
        },
        "selection": "every row of Table S3",
        # the release prints interaction scores only: no fitness store beside it
        "companion": None,
        "one_sided": True,
        "quotes": _SHARIFPOOR2012_SDL_QUOTES,
        "provenance": Provenance(
            source_uri="$DATA_ROOT/data/torchcell/sdl_sharifpoor2012/raw/si3.xlsx",
            citation_key=_SHARIFPOOR2012_KEY,
            method=(
                "one record per Table S3 row: the SGA score (epsilon) and its P-value "
                "for a NatR kinase deletion carrying a GAL1/10-GST-ORF overexpression "
                "plasmid, on galactose at 30 C; reference score 0"
            ),
            page="Genome Res 22:791, Supplementary Table S3",
            sha256="c80d9f8a82e6fdf0db1440da7a78dcf03890d7f26d57f89791b834a0c58ea327",
        ),
    },
    "sdl_spot_assay_sharifpoor2012": {
        "root": "data/torchcell/sdl_spot_assay_sharifpoor2012",
        # 626 of the 691 Table S4 rows print a value; the 65 PHO85 rows print the
        # citation 'Sopko et al, 2006' in its place and are held out (ledgered)
        "expected_count": 626,
        "order": 2,
        "released_files": SHARIFPOOR2012_WORKBOOK,
        "sheet": {
            "sheet": "Table S4-SDL confirmed",
            "header": (
                "Kinase (ORF)",
                "Kinase (Gene)",
                "SDL (ORF)",
                "SDL (Gene)",
                "Raw difference -spot dilution score (Obs-Exp)",
                "Confidence  Bin (Based on Z-score)",
            ),
            "score_column": "Raw difference -spot dilution score (Obs-Exp)",
            "p_value_column": None,
            "no_value_cells": ("Sopko et al, 2006",),
        },
        "selection": "the Table S4 rows whose value cell is a number",
        "companion": None,
        # two pairs are printed on two rows each; both rows are stored
        "released_repeated_rows": 2,
        "one_sided": True,
        "quotes": _SHARIFPOOR2012_SPOT_QUOTES,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/data/torchcell/sdl_spot_assay_sharifpoor2012/raw/si3.xlsx"
            ),
            citation_key=_SHARIFPOOR2012_KEY,
            method=(
                "one record per Table S4 row with a value: the raw spot-dilution "
                "difference (observed minus expected) for a kinase deletion carrying a "
                "GAL1/10-GST-ORF overexpression plasmid, on galactose at 30 C for 3 "
                "days; no p-value is released; reference score 0"
            ),
            page="Genome Res 22:791, Supplementary Table S4",
            sha256="c80d9f8a82e6fdf0db1440da7a78dcf03890d7f26d57f89791b834a0c58ea327",
        ),
    },
    "tmi_kuzmin2020": _interaction_spec(
        "tmi_kuzmin2020",
        expected_count=301798,
        order=3,
        released_files=KUZMIN2020_TABLES_S1_S3,
        score_column=KUZMIN_FINAL_SCORE,
        combined_type="trigenic",
        selection="the 'trigenic' rows of Tables S1 and S3",
        companion="tmf_kuzmin2020",
        quotes=_KUZMIN2020_QUOTES,
        provenance=Provenance(
            source_uri=(
                "$DATA_ROOT/data/torchcell/tmi_kuzmin2020/raw/aaz5667-Table-S{1,3}.xlsx"
            ),
            citation_key="kuzminExploringWholegenomeDuplicate2020",
            sha256=KUZMIN2020_TABLES_S1_S3[0].sha256,
            method=(
                "one record per trigenic row of Tables S1 and S3, each tagged with its "
                "screen_id: the final genetic interaction score (trigenic tau) and its "
                "p-value"
            ),
            page="Science 368:eaaz5667, Tables S1 and S3",
        ),
    ),
}


def _audit_quotes(quotes: Sequence[SourcedValue], data_root: str) -> list[LevelResult]:
    """One L3 ``provenance_audit`` row per quote, against the library's pinned bytes."""
    library_root = osp.join(data_root, "torchcell-library")
    return [audit_sourced_value(quote, library_root) for quote in quotes]


def companion_pair_keys(abs_root: str) -> set[bytes]:
    """Every (strain, environment) key digest of a companion fitness store."""
    return {pair_key(record["experiment"]) for record in stream_records(abs_root)}


def verify_gene_interaction_entry(
    name: str, data_root: str, *, hosts: dict[tuple[str, ...], _Host] | None = None
) -> VerificationReport:
    """Verify ONE ``GENE_INTERACTION_DATASETS`` entry (L0-L4) and return its report.

    The body of :func:`run_gene_interaction`'s loop, so a single registered store can be
    verified the way the family run verifies it (a loader's ``verify_build`` calls this,
    which is what ``build_dataset_lmdb --verify`` resolves).

    The SGA entries (``_interaction_spec``) read their released table as tab-delimited
    or Excel columns by name and name a companion fitness store. An entry may instead
    declare ``workbook_columns`` (the released values are the (score, p-value) column
    pairs of a workbook sheet), ``sheet`` (the released values are the score and
    p-value columns of one named sheet under a title block, read by
    ``interaction_values_from_sheet``), ``companion: None`` (the release has no
    fitness store built from the same table, so the L4 companion row is omitted),
    ``graph_level``
    (the level its records carry when the order is not an SGA one) and
    ``sourced_values_module`` (the loader module whose ``SOURCED_VALUES`` are the
    quotes to audit, imported here so this module does not import a loader at load).
    ``released_repeated_rows`` (the rows the release prints beyond the first of a
    pair, stored row for row) and ``one_sided`` (a release of aggravating scores only)
    pass through to the uniqueness and sign rules.
    """
    spec = GENE_INTERACTION_DATASETS[name]
    hosts = {} if hosts is None else hosts
    abs_root = osp.join(data_root, spec["root"])
    raw_dir = osp.join(abs_root, "raw")
    reference = _first_genome_reference(abs_root)
    host = _host_for_dataset(
        name, (_reference_assembly_set(reference),), reference, data_root, hosts
    )
    drift = drifted_files(raw_dir, spec["released_files"])
    values: InteractionValues | None
    if drift:
        values = None
    elif "workbook_columns" in spec:
        (workbook,) = spec["released_files"]
        values = interaction_values_from_workbook(
            raw_dir, workbook, spec["workbook_columns"]
        )
    elif "sheet" in spec:
        (workbook,) = spec["released_files"]
        values = interaction_values_from_sheet(raw_dir, workbook, **spec["sheet"])
    else:
        values = interaction_values_from_table(
            raw_dir,
            spec["released_files"],
            score_column=spec["score_column"],
            p_value_column=spec["p_value_column"],
            combined_type=spec["combined_type"],
        )
    released = ReleasedComparison(
        files=[f.name for f in spec["released_files"]],
        drift=drift,
        values=values,
        description=spec["selection"],
    )
    companion = spec["companion"]
    if "sourced_values_module" in spec:
        module = importlib.import_module(spec["sourced_values_module"])
        quotes = list(module.SOURCED_VALUES)
    else:
        quotes = spec["quotes"]
    return verify_gene_interaction_dataset(
        stream_records(abs_root),
        dataset_name=name,
        provenance=spec["provenance"],
        expected_count=spec["expected_count"],
        order=spec["order"],
        graph_level=spec.get("graph_level"),
        released=released,
        companion_keys=(
            None
            if companion is None
            else companion_pair_keys(osp.join(data_root, "data/torchcell", companion))
        ),
        companion_name=companion,
        released_repeated_rows=spec.get("released_repeated_rows", 0),
        one_sided=spec.get("one_sided", False),
        extra_results=_audit_quotes(quotes, data_root),
        resolve_gene_name=host.resolve_gene_name,
        sgd_genes=host.universe,
        gene_universe_label=host.label,
        min_containment=MIN_RNASEQ_GENE_CONTAINMENT,
    )


def run_gene_interaction(data_root: str) -> bool:
    """Verify the gene-interaction stores (L0-L4) and write reports. True if all pass.

    Each store streams once; its released table and its companion fitness store's keys
    are read first, the companion by a second stream that validates nothing. An entry
    with a ``sheet`` reads its release from one named sheet of a supplementary workbook;
    one with ``companion`` None has no fitness store beside it (the release prints
    interaction scores only) and gets no companion row.
    """
    hosts: dict[tuple[str, ...], _Host] = {}
    all_passed = True
    for name, spec in GENE_INTERACTION_DATASETS.items():
        report = verify_gene_interaction_entry(name, data_root, hosts=hosts)
        out = _write_report(report, osp.join(data_root, spec["root"], "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


GENE_ESSENTIALITY_DATASETS: dict[str, dict[str, Any]] = {
    "gene_essentiality_sgd": {
        "root": "data/torchcell/gene_essentiality_sgd",
        # every one of the 1,329 inviable null S288C annotations of the SGD per-gene
        # JSON release: 1,287 whole-gene deletions and, since #1045, the 42 named
        # alleles on NamedAllelePerturbation
        "expected_count": 1329,
        "sgd_genes_dir": "data/sgd/genome/genes",
        # sha256 over the sorted "<file> <sha256>" lines of the 6,607 gene JSONs
        "sgd_genes_digest": (
            "1cb4ed59556b1534e28eb79ad21135cdb5a149f78dca8df4924f473e39eef409"
        ),
        # the viable full-deletion strains an essential gene must not have
        "viable_deletion_store": "smf_costanzo2016",
        "provenance": Provenance(
            source_uri="$DATA_ROOT/data/sgd/genome/genes/<systematic name>.json (SGD API)",
            citation_key="cherrySGDSaccharomycesGenome1998",
            method=(
                "one record per SGD phenotype annotation with mutant_type 'null', "
                "strain 'S288C' and phenotype 'inviable' whose allele is the "
                "whole-gene deletion '<gene>-Δ' (others ledgered): a single-gene "
                "deletion, is_essential True, viable reference, the annotation's "
                "condition carried and an unstated medium or temperature a typed gap; "
                "the publication is the annotation's own PubMed reference"
            ),
            page="SGD locus phenotype_details",
        ),
    }
}


def viable_deletion_genes(abs_root: str) -> dict[str, str]:
    """``gene -> strain id`` of every full-deletion single mutant a fitness store grew.

    What counts as a full deletion is DERIVED from the schema
    (:func:`~torchcell.verification.perturbation_families.full_deletion_perturbation_types`,
    the subclasses of ``DeletionPerturbation``) rather than listed here. The list this
    replaced held the two SGA leaves alone, so a Keio-based cross-check could not reuse
    the rule although ``DeletionStrainPerturbation`` asserts the same absence, and a new
    deletion leaf would have been dropped silently. On the one store the rule reads today
    (``smf_costanzo2016``, whose only deletion leaf is ``sga_kanmx_deletion``) the derived
    set answers exactly as the list did.
    """
    full_deletions = full_deletion_perturbation_types()
    viable: dict[str, str] = {}
    for record in stream_records(abs_root):
        perturbations = record["experiment"]["genotype"]["perturbations"]
        fitness = record["experiment"]["phenotype"]["fitness"]
        if len(perturbations) != 1 or fitness is None or not fitness > 0:
            continue
        perturbation = perturbations[0]
        if perturbation["perturbation_type"] in full_deletions:
            viable.setdefault(
                str(perturbation["systematic_gene_name"]),
                str(perturbation.get("strain_id")),
            )
    return viable


def run_gene_essentiality(data_root: str) -> bool:
    """Verify the gene-essentiality stores (L0-L4) and write reports. True if all pass."""
    hosts: dict[tuple[str, ...], _Host] = {}
    all_passed = True
    for name, spec in GENE_ESSENTIALITY_DATASETS.items():
        abs_root = osp.join(data_root, spec["root"])
        records = load_records(abs_root)
        host = _host_for_dataset(
            name,
            _dataset_assembly_sets(records),
            records[0]["reference"]["genome_reference"],
            data_root,
            hosts,
        )
        genes_dir = osp.join(data_root, spec["sgd_genes_dir"])
        observed = sgd_json_digest(genes_dir)
        released = (
            sgd_inviable_null_annotations(genes_dir)
            if observed == spec["sgd_genes_digest"]
            else None
        )
        with open(
            osp.join(abs_root, "preprocess", "dropped_records.json"), encoding="utf-8"
        ) as handle:
            ledger = json.load(handle)
        ledgered = Counter(
            (str(row["systematic_name"]), str(row["pubmed_id"]))
            for row in ledger["rows"]
        )
        viable_store = spec["viable_deletion_store"]
        cross = essential_without_viable_deletion_result(
            essential_gene_set(records, unconditional_only=True),
            viable_deletion_genes(osp.join(data_root, "data/torchcell", viable_store)),
            viable_store=viable_store,
            scope="unconditionally essential",
        )
        report = verify_gene_essentiality_dataset(
            records,
            dataset_name=name,
            provenance=spec["provenance"],
            expected_count=spec["expected_count"],
            released=released,
            pinned_digest=spec["sgd_genes_digest"],
            observed_digest=observed,
            ledgered=ledgered,
            extra_results=[cross],
            resolve_gene_name=host.resolve_gene_name,
            sgd_genes=host.universe,
            gene_universe_label=host.label,
            min_containment=MIN_RNASEQ_GENE_CONTAINMENT,
        )
        out = _write_report(report, osp.join(abs_root, "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


SYNTHETIC_PAIR_DATASETS: dict[str, dict[str, Any]] = {
    "syn_leth_db_yeast": {
        "root": "data/torchcell/syn_leth_db_yeast",
        # every one of the 14,000 released rows (#1045); 3 name one gene on both sides
        "expected_count": 14000,
        "expected_self_pairs": 3,
        "kind": SYNTHETIC_LETHALITY,
        "released_file": ReleasedFile(
            name="Yeast_SL.csv",
            sha256="091e04dbab80044324970feea4a5fc933df0ab7c887042fd87419173129c56ca",
        ),
        "score_definition": "the normalized confidence score of an SL pair",
        "stated_count": SourcedValue(
            value=14000,
            provenance=_SYNLETHDB_PAPER,
            quote="14 000 of Saccharomyces cerevisiae",
            note="the yeast SL pairs SynLethDB 2.0 holds",
        ),
        "quotes": [
            SourcedValue(
                value="the statistic score is a normalized confidence score",
                provenance=_SYNLETHDB_PAPER,
                quote=(
                    "we integrated the scores of different types of sources into a "
                    "normalized confdence score for every SL pair"
                ),
                note="OCR drops the 'fi' ligature ('confdence'); kept verbatim",
            )
        ],
        "provenance": Provenance(
            source_uri="$DATA_ROOT/data/torchcell/syn_leth_db_yeast/raw/Yeast_SL.csv",
            citation_key="wangSynLethDB20Webbased2022",
            sha256="091e04dbab80044324970feea4a5fc933df0ab7c887042fd87419173129c56ca",
            method=(
                "one record per released row of the SynLethDB 2.0 yeast SL file: both "
                "sides stored under their released name and Entrez id (#1045), "
                "is_synthetic_lethal True, r.statistic_score, r.pubmed_id; the "
                "accounting in preprocess/dropped_records.json"
            ),
            page="Nucleic Acids Res 51:D1 (SynLethDB 2.0), Yeast_SL.csv",
        ),
    },
    "syn_rescue_db_yeast": {
        "root": "data/torchcell/syn_rescue_db_yeast",
        # every one of the 6,948 released rows (#1045); 6 name one gene on both sides
        "expected_count": 6948,
        "expected_self_pairs": 6,
        "kind": SYNTHETIC_RESCUE,
        "released_file": ReleasedFile(
            name="Yeast_SR.csv",
            sha256="d84fba780cfa55d59f4844324f5c203f85f09bcfe50bfff6de06169ade2a18f4",
        ),
        "stated_count": None,
        # SynLethDB 2.0 defines its confidence score for SL pairs only; the SR file's
        # scores (74 rows, all from BioGRID, -1.0 to -0.2) have no sourced definition,
        # so the loader stores each as a typed gap (#903) and released_rows compares
        # the released score as None
        "score_definition": None,
        "quotes": [],
        "provenance": Provenance(
            source_uri="$DATA_ROOT/data/torchcell/syn_rescue_db_yeast/raw/Yeast_SR.csv",
            citation_key="wangSynLethDB20Webbased2022",
            sha256="d84fba780cfa55d59f4844324f5c203f85f09bcfe50bfff6de06169ade2a18f4",
            method=(
                "one record per released row of the SynLethDB yeast SR file: both "
                "sides stored under their released name and Entrez id (#1045), "
                "is_synthetic_rescue True, no score (the 74 released r.statistic_score "
                "values are typed gaps, #903), r.pubmed_id; the accounting in "
                "preprocess/dropped_records.json"
            ),
            page="SynLethDB 2.0 download, Yeast_SR.csv",
        ),
    },
}


def released_synlethdb_pairs(
    csv_path: str, ledger: Mapping[str, Any], *, keep_scores: bool = True
) -> tuple[Counter[Any], int]:
    """The kept rows of a SynLethDB file as (name pair, score, PubMed id), and its row count.

    Each side is the released ``n1.name`` / ``n2.name``, verbatim, as the loader stores
    it (#1045); a row the loader's ledger drops is skipped by its source row number, so
    the comparison covers exactly the rows the loader kept (none, since #1045). With
    ``keep_scores`` False (a file the source defines no score for, the SR file) every
    released score reads None, which is what ``score_defined_by_source`` asks of the
    store (#903).
    """
    import pandas as pd

    frame = pd.read_csv(
        csv_path,
        dtype={
            "r.pubmed_id": "str",
            "n1.identifier": "int64",
            "n2.identifier": "int64",
        },
    )
    dropped = {row["source_row"] for rule in ledger["rules"] for row in rule["rows"]}
    rows: Counter[Any] = Counter()
    for index, name_1, name_2, score, pubmed_id in zip(
        frame.index,
        frame["n1.name"],
        frame["n2.name"],
        frame["r.statistic_score"],
        frame["r.pubmed_id"],
        strict=True,
    ):
        if index in dropped:
            continue
        rows[
            pair_row_key(
                str(name_1),
                str(name_2),
                None if pd.isna(score) or not keep_scores else float(score),
                str(pubmed_id),
            )
        ] += 1
    return rows, int(frame.shape[0])


def drop_ledger_result(csv_path: str, ledger: Mapping[str, Any]) -> LevelResult:
    """L3 ``drop_ledger``: every ledgered drop meets its stated rule on the released row.

    Since #1045 the loader drops nothing and the ledger's ``rules`` is empty, so the
    rule passes on an empty ledger. On an older ledger ``same_gene_on_both_sides`` is
    checked on the released row (the same name and id on both sides); any other rule
    is checked only for its count.
    """
    import pandas as pd

    frame = pd.read_csv(
        csv_path, dtype={"n1.identifier": "int64", "n2.identifier": "int64"}
    )
    wrong: list[str] = []
    unchecked = 0
    for rule in ledger["rules"]:
        for row in rule["rows"]:
            released = frame.loc[row["source_row"]]
            ids = (int(released["n1.identifier"]), int(released["n2.identifier"]))
            if ids != (row["n1_entrez"], row["n2_entrez"]):
                wrong.append(f"row {row['source_row']}: ledger ids {ids} differ")
            elif rule["rule"] == "same_gene_on_both_sides":
                if ids[0] != ids[1] or released["n1.name"] != released["n2.name"]:
                    wrong.append(f"row {row['source_row']}: two different genes")
            else:
                unchecked += 1
    n_drops = sum(len(rule["rows"]) for rule in ledger["rules"])
    accounted = n_drops == ledger["dropped_records"]
    return LevelResult(
        level=Level.L3,
        name="drop_ledger",
        passed=accounted and not wrong,
        message=(
            f"each of the {n_drops} ledgered drops meets its rule on the released row"
            + (f" ({unchecked} checked by count only)" if unchecked else "")
            if accounted and not wrong
            else f"{len(wrong)} ledgered drops do not meet their rule; ledger lists "
            f"{n_drops} rows against dropped_records {ledger['dropped_records']}"
        ),
        details={
            "n_drops": n_drops,
            "dropped_records": ledger["dropped_records"],
            "n_checked_by_count_only": unchecked,
            "wrong": wrong[:20],
        },
    )


def run_synthetic_pairs(data_root: str) -> bool:
    """Verify the SynLethDB stores (L0-L4) and write reports. True if all pass."""
    hosts: dict[tuple[str, ...], _Host] = {}
    all_passed = True
    for name, spec in SYNTHETIC_PAIR_DATASETS.items():
        abs_root = osp.join(data_root, spec["root"])
        records = load_records(abs_root)
        host = _host_for_dataset(
            name,
            _dataset_assembly_sets(records),
            records[0]["reference"]["genome_reference"],
            data_root,
            hosts,
        )
        file = spec["released_file"]
        csv_path = osp.join(abs_root, "raw", file.name)
        with open(
            osp.join(abs_root, "preprocess", "dropped_records.json"), encoding="utf-8"
        ) as handle:
            ledger = json.load(handle)
        drift = drifted_files(osp.join(abs_root, "raw"), [file])
        rows, n_rows = (
            (None, None)
            if drift
            else released_synlethdb_pairs(
                csv_path, ledger, keep_scores=spec["score_definition"] is not None
            )
        )
        stated: SourcedValue | None = spec["stated_count"]
        released = ReleasedPairs(
            files=[file.name],
            drift=drift,
            rows=rows,
            n_released_rows=n_rows,
            n_dropped=ledger["dropped_records"],
            stated_count=None if stated is None else int(stated.value),
            stated_count_quote=None if stated is None else stated.quote,
        )
        extra = [] if drift else [drop_ledger_result(csv_path, ledger)]
        quotes = list(spec["quotes"]) + ([] if stated is None else [stated])
        report = verify_synthetic_pair_dataset(
            records,
            kind=spec["kind"],
            dataset_name=name,
            provenance=spec["provenance"],
            expected_count=spec["expected_count"],
            released=released,
            score_definition=spec["score_definition"],
            extra_results=extra + _audit_quotes(quotes, data_root),
            resolve_gene_name=host.resolve_gene_name,
            sgd_genes=host.universe,
            gene_universe_label=host.label,
            min_containment=MIN_RNASEQ_GENE_CONTAINMENT,
            expected_self_pairs=spec.get("expected_self_pairs", 0),
        )
        out = _write_report(report, osp.join(abs_root, "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# Product titer and bacterial protein abundance (the bioproduction families)
#
# Both families are bacterial, and each dataset's L0-L3 gate plus its cross-source
# oracles live in the loader module that owns its readers: the raw-mirror joins a titer
# oracle needs (a released per-target table, a fed-batch time course, a titer quoted in
# the Results prose) cannot be written once for the family, and the proteome datasets
# additionally re-audit every ``SourcedValue`` quote against pinned library bytes. So
# these two runners DISPATCH to each dataset's own entry point rather than re-stating
# its checks in a second place, and add the one rule that is the family's own: every
# host identifier a record carries is a locus of the assembly that record's own
# ``genome_reference`` pins.
# --------------------------------------------------------------------------- #
def _verify_carruthers_titer(dataset_root: str, data_root: str) -> VerificationReport:
    """Carruthers 2025 isoprenol titer: the shared titer gate plus its own two rules."""
    from torchcell.datasets.pputida import carruthers2025

    return carruthers2025.verify_build(dataset_root, data_root, family="titer")


def _verify_carruthers_campaign_proteome(
    dataset_root: str, data_root: str
) -> VerificationReport:
    """Carruthers 2025 campaign proteome: the shared protein gate plus its own three."""
    from torchcell.datasets.pputida import carruthers2025

    return carruthers2025.verify_build(
        dataset_root, data_root, family="campaign_proteome"
    )


def _verify_carruthers_proteome(
    dataset_root: str, data_root: str
) -> VerificationReport:
    """Carruthers 2025 proteome: the shared protein gate plus its own three rules."""
    from torchcell.datasets.pputida import carruthers2025

    return carruthers2025.verify_build(dataset_root, data_root, family="proteome")


def _verify_yunus_titer(dataset_root: str, data_root: str) -> VerificationReport:
    """Yunus 2026 isoprenol titer: the shared titer gate plus its own two rules."""
    from torchcell.datasets.pputida import yunus2026

    return yunus2026.verify_build(dataset_root, data_root, family="titer")


def _verify_yunus_panel_proteome(
    dataset_root: str, data_root: str
) -> VerificationReport:
    """Yunus 2026 per-strain protein panel: the shared gate plus its own three rules."""
    from torchcell.datasets.pputida import yunus2026

    return yunus2026.verify_build(dataset_root, data_root, family="panel_proteome")


def _verify_menasalvas_proteome(
    dataset_root: str, data_root: str
) -> VerificationReport:
    """Menasalvas 2025 deposited proteome: the shared gate plus its own L1-L4 rows."""
    from torchcell.datasets.pputida import menasalvas2025

    return menasalvas2025.verify_build(dataset_root, data_root, family="proteome")


def _verify_menasalvas_metabolite_growth(
    dataset_root: str, data_root: str
) -> VerificationReport:
    """Menasalvas 2025 data S1-1, growth phase: the metabolite gate of that phase."""
    from torchcell.datasets.pputida import menasalvas2025

    return menasalvas2025.verify_build(
        dataset_root, data_root, family="metabolite_growth"
    )


def _verify_menasalvas_metabolite_production(
    dataset_root: str, data_root: str
) -> VerificationReport:
    """Menasalvas 2025 data S1-1, production phase: that phase's metabolite gate."""
    from torchcell.datasets.pputida import menasalvas2025

    return menasalvas2025.verify_build(
        dataset_root, data_root, family="metabolite_production"
    )


def _verify_carruthers_proteome_fold_change(
    dataset_root: str, data_root: str
) -> VerificationReport:
    """Carruthers 2025 differential proteomics: the fold-change gate plus its own rows."""
    from torchcell.datasets.pputida import carruthers2025

    return carruthers2025.verify_build(dataset_root, data_root, family="fold_change")


def _verify_lim_proteome_fold_change(
    dataset_root: str, data_root: str
) -> VerificationReport:
    """Lim 2025's four isolate-over-IPL400 contrasts: the fold-change gate plus its rows.

    ``dataset_root`` is unused, as in :func:`_verify_lim_proteome`: the loader's own entry
    point resolves the root itself.
    """
    from torchcell.datasets.pputida import lim2025

    return lim2025.run_fold_change_verification(data_root)


def _verify_banerjee_proteome(dataset_root: str, data_root: str) -> VerificationReport:
    """Banerjee 2025 proteome: the shared gate plus its four own L1-L4 rows."""
    from torchcell.datasets.pputida import banerjee2025

    return banerjee2025.verify_build(dataset_root, data_root)


def _verify_desiqueira_titer(dataset_root: str, data_root: str) -> VerificationReport:
    """The de Siqueira 2025 titer battery, with its Results-text cross-source row."""
    from torchcell.datasets.pputida import desiqueira2025

    return desiqueira2025.verify_build(dataset_root, data_root, family="titer")


def _verify_desiqueira_proteome(
    dataset_root: str, data_root: str
) -> VerificationReport:
    """The de Siqueira 2025 proteome: the shared gate, its pin and its containment."""
    from torchcell.datasets.pputida import desiqueira2025

    return desiqueira2025.verify_build(dataset_root, data_root, family="proteome")


def _verify_desiqueira_proteome_percent(
    dataset_root: str, data_root: str
) -> VerificationReport:
    """The de Siqueira 2025 percent-of-total proteome, the paper's own scale."""
    from torchcell.datasets.pputida import desiqueira2025

    return desiqueira2025.verify_build(
        dataset_root, data_root, family="proteome_percent"
    )


def _verify_desiqueira_proteome_log10_percent(
    dataset_root: str, data_root: str
) -> VerificationReport:
    """The de Siqueira 2025 mean-log10-percent proteome, the third released scale."""
    from torchcell.datasets.pputida import desiqueira2025

    return desiqueira2025.verify_build(
        dataset_root, data_root, family="proteome_log10_percent"
    )


def _verify_brunk_metabolome(dataset_root: str, data_root: str) -> VerificationReport:
    """Brunk 2016 (uM) metabolome: the shared metabolite gate plus its own L1/L3/L4."""
    from torchcell.datasets.ecoli import brunk2016

    return brunk2016.verify_build(dataset_root, data_root, family="metabolome")


def _verify_brunk_exometabolite(
    dataset_root: str, data_root: str
) -> VerificationReport:
    """Brunk 2016 g/L exometabolome: the same gate on the HPLC block."""
    from torchcell.datasets.ecoli import brunk2016

    return brunk2016.verify_build(dataset_root, data_root, family="exometabolite")


def _verify_brunk_proteome(dataset_root: str, data_root: str) -> VerificationReport:
    """Brunk 2016 SRM proteome: the shared protein gate plus the Table S1 OCR repair."""
    from torchcell.datasets.ecoli import brunk2016

    return brunk2016.verify_build(dataset_root, data_root, family="proteome")


def _verify_brunk_titer(dataset_root: str, data_root: str) -> VerificationReport:
    """Brunk 2016 fuel titers: the released g/L values re-read from the workbook."""
    from torchcell.datasets.ecoli import brunk2016

    return brunk2016.verify_build(dataset_root, data_root, family="titer")


def _verify_foo_titer(dataset_root: str, data_root: str) -> VerificationReport:
    """Foo 2014: the Table 1 titers and the two L4 joins that re-derive them."""
    from torchcell.datasets.ecoli import foo2014

    return foo2014.verify_build(dataset_root, data_root)


def _verify_fang_titer(dataset_root: str, data_root: str) -> VerificationReport:
    """Fang 2025 FFA titers: the shared titer gate, the panel ledger and its two L4s."""
    from torchcell.datasets.ecoli import fang2025

    return fang2025.verify_titer_build(dataset_root, data_root)


def _verify_niu_pinene_fold_change(
    dataset_root: str, data_root: str
) -> VerificationReport:
    """Niu 2019: the 40 released pinene ratios, re-read from the deposited SI bytes."""
    from torchcell.datasets.ecoli import niu2019

    return niu2019.verify_pinene_build(dataset_root, data_root)


def _verify_banerjee_isoprenol_titer(
    dataset_root: str, data_root: str
) -> VerificationReport:
    """Banerjee 2024: the 20 prose-stated isoprenol titers and their quote audit."""
    from torchcell.datasets.pputida import banerjee2024

    return banerjee2024.verify_build(dataset_root, data_root)


def _verify_kang_titer(dataset_root: str, data_root: str) -> VerificationReport:
    """Kang 2026: the Table 1 / Table S4 / Table S9 titers and their two L4 joins."""
    from torchcell.datasets.pputida import kang2026

    return kang2026.verify_build(dataset_root, data_root)


def _verify_werner_beta_ketoadipate_titer(
    dataset_root: str, data_root: str
) -> VerificationReport:
    """Werner 2023: the Data S1 titers, yields and productivities, joined to the workbook."""
    from torchcell.datasets.pputida import werner2023

    return werner2023.verify_build(dataset_root, data_root)


def _verify_banerjee_indigoidine_titer(
    dataset_root: str, data_root: str
) -> VerificationReport:
    """Banerjee 2020: the six prose-stated indigoidine titers and their quote audit."""
    from torchcell.datasets.pputida import banerjee2020

    return banerjee2020.verify_build(dataset_root, data_root)


def _verify_ling_muconate_titer(
    dataset_root: str, data_root: str
) -> VerificationReport:
    """Ling 2022: the 71 per-replicate muconate titers, re-read from the Source Data."""
    from torchcell.datasets.pputida import ling2022

    return ling2022.verify_build(dataset_root, data_root)


def _verify_thompson_valerolactam_titer(
    dataset_root: str, data_root: str
) -> VerificationReport:
    """Thompson 2019: the 24 h titers and the L4 join to the Results prose."""
    from torchcell.datasets.pputida import thompson2019_valerolactam

    return thompson2019_valerolactam.verify_titer_build(dataset_root, data_root)


def _verify_schmidt_titer(dataset_root: str, data_root: str) -> VerificationReport:
    """Schmidt 2025: the three 3-hydroxyacid titers and their L4 join to the prose."""
    from torchcell.datasets.pputida import schmidt2025

    return schmidt2025.verify_build(dataset_root, data_root)


def _verify_opgenorth_titer(dataset_root: str, data_root: str) -> VerificationReport:
    """Opgenorth 2019 fatty-alcohol titers: the shared titer gate and the master join."""
    from torchcell.datasets.ecoli import opgenorth2019

    return opgenorth2019.verify_build(dataset_root, data_root)


def _verify_valencia_titer(dataset_root: str, data_root: str) -> VerificationReport:
    """Valencia 2022 FFA and FAME titers: the shared titer gate and the workbook join."""
    from torchcell.datasets.pputida import valencia2022

    return valencia2022.verify_build(dataset_root, data_root, family="titer")


def _verify_valencia_degradation(
    dataset_root: str, data_root: str
) -> VerificationReport:
    """Valencia 2022 Figure 2 residual fatty acids, joined back to the workbook."""
    from torchcell.datasets.pputida import valencia2022

    return valencia2022.verify_build(dataset_root, data_root, family="degradation")


def _verify_jervis_pgllib(dataset_root: str, data_root: str) -> VerificationReport:
    """Jervis 2019 Table S2 pGLlib limonene fold changes: that table's L0-L3 gate."""
    from torchcell.datasets.ecoli import jervis2019

    return jervis2019.verify_build(dataset_root, data_root, jervis2019.TABLE_S2)


def _verify_jervis_pmvalib(dataset_root: str, data_root: str) -> VerificationReport:
    """Jervis 2019 Table S4 pMVA2lib limonene fold changes: that table's L0-L3 gate."""
    from torchcell.datasets.ecoli import jervis2019

    return jervis2019.verify_build(dataset_root, data_root, jervis2019.TABLE_S4)


def _verify_lim_proteome(dataset_root: str, data_root: str) -> VerificationReport:
    """Lim 2025 proteome: the shared protein gate, its containment and quote audits.

    ``dataset_root`` is unused: this entry point resolves its own root under
    ``data_root``, and the registry's root is what the runner reads and writes.
    """
    from torchcell.datasets.pputida import lim2025

    return lim2025.run_proteome_verification(data_root)


def _verify_caglar_proteome(dataset_root: str, data_root: str) -> VerificationReport:
    """Caglar 2017 proteome: the shared protein gate, the VST back-solve and REL606.

    ``dataset_root`` is unused, as in :func:`_verify_lim_proteome`: this entry point
    takes the family name and resolves the root itself.
    """
    from torchcell.datasets.ecoli import caglar2017

    return caglar2017.run_verification("proteome", data_root)


def _verify_caglar_protein_fold_change(
    dataset_root: str, data_root: str
) -> VerificationReport:
    """Caglar 2017 protein fold changes: the shared fold-change gate plus REL606.

    ``dataset_root`` is unused, as in :func:`_verify_caglar_proteome`: this entry point
    takes the family name and resolves the root itself.
    """
    from torchcell.datasets.ecoli import caglar2017

    return caglar2017.run_verification("protein_fold_change", data_root)


def _verify_ishii_proteome(dataset_root: str, data_root: str) -> VerificationReport:
    """Ishii 2007 proteome: the shared protein gate plus the BW25113 containment.

    ``dataset_root`` is unused, as in :func:`_verify_caglar_proteome`: the loader's own
    entry point takes the family name and resolves the root itself.
    """
    from torchcell.datasets.ecoli import ishii2007

    return ishii2007.run_verification("proteome_ishii2007", data_root)


def _fong_provenance(method: str) -> Provenance:
    """Fong 2005 Table I, read from the pinned MinerU text of the article."""
    from torchcell.datasets.ecoli import fong2005

    return Provenance(
        source_uri=f"$DATA_ROOT/{fong2005.RAW_DIR_REL}/{fong2005.PAPER_MD}",
        citation_key=fong2005.CITATION_KEY,
        sha256=fong2005.PAPER_MD_SHA256,
        method=method,
        page="doi:10.1002/bit.20542; Table I",
    )


def _verify_fong_titer(dataset_root: str, data_root: str) -> VerificationReport:
    """Fong 2005 lactate titers: the family L0-L3 gate over the Table I Min and Max."""
    from torchcell.datamodels.schema import ConcentrationUnit
    from torchcell.datasets.ecoli import fong2005
    from torchcell.verification.product_titer import verify_product_titer_dataset

    return verify_product_titer_dataset(
        load_records(dataset_root),
        dataset_name=fong2005.LactateTiterFong2005Dataset.__name__,
        provenance=_fong_provenance(
            "lactate titer (g/L) by HPLC of the culture supernatant; one "
            "ProductTiterExperiment per stated Table I Min and Max of the 11 evolved "
            "deletion lineages (22) plus the unevolved wild type's one value"
        ),
        expected_count=23,
        titer_unit=ConcentrationUnit.g_per_l.value,
        titer_unit_detail="Table I prints the lactate titer in g/L, stored verbatim",
        se_tol=1e-9,
        pathway_gene_counts=(0,),
        product_names=(fong2005.product().name,),
    )


#: Every landed ``ProductTiterExperiment`` dataset, with the entry point that verifies it.
PRODUCT_TITER_DATASETS: dict[str, dict[str, Any]] = {
    "biofuel_titer_brunk2016": {
        "root": "data/torchcell/biofuel_titer_brunk2016",
        "verify": _verify_brunk_titer,
    },
    "isopentenol_titer_foo2014": {
        "root": "data/torchcell/isopentenol_titer_foo2014",
        "verify": _verify_foo_titer,
    },
    "ffa_titer_fang2025": {
        "root": "data/torchcell/ffa_titer_fang2025",
        "verify": _verify_fang_titer,
    },
    "pinene_fold_change_niu2019": {
        "root": "data/torchcell/pinene_fold_change_niu2019",
        "verify": _verify_niu_pinene_fold_change,
    },
    "isoprenol_titer_carruthers2025": {
        "root": "data/torchcell/isoprenol_titer_carruthers2025",
        "verify": _verify_carruthers_titer,
    },
    "isoprenol_titer_desiqueira2025": {
        "root": "data/torchcell/isoprenol_titer_desiqueira2025",
        "verify": _verify_desiqueira_titer,
    },
    "isoprenyl_acetate_titer_kang2026": {
        "root": "data/torchcell/isoprenyl_acetate_titer_kang2026",
        "verify": _verify_kang_titer,
    },
    "free_fatty_acid_titer_valencia2022": {
        "root": "data/torchcell/free_fatty_acid_titer_valencia2022",
        "verify": _verify_valencia_titer,
        "expected_count": 2373,
    },
    "indigoidine_titer_banerjee2020": {
        "root": "data/torchcell/indigoidine_titer_banerjee2020",
        # 6 records: one per indigoidine titer the article body states numerically;
        # the count is checked inside verify_build (EXPECTED_RECORDS).
        "verify": _verify_banerjee_indigoidine_titer,
    },
    "beta_ketoadipate_titer_werner2023": {
        "root": "data/torchcell/beta_ketoadipate_titer_werner2023",
        "verify": _verify_werner_beta_ketoadipate_titer,
        "expected_count": 549,
    },
    "isoprenol_titer_banerjee2024": {
        "root": "data/torchcell/isoprenol_titer_banerjee2024",
        "verify": _verify_banerjee_isoprenol_titer,
    },
    "isoprenol_titer_yunus2026": {
        "root": "data/torchcell/isoprenol_titer_yunus2026",
        "verify": _verify_yunus_titer,
    },
    "three_hydroxyacid_titer_schmidt2025": {
        "root": "data/torchcell/three_hydroxyacid_titer_schmidt2025",
        "verify": _verify_schmidt_titer,
    },
    "dodecanol_titer_opgenorth2019": {
        "root": "data/torchcell/dodecanol_titer_opgenorth2019",
        # 884 = 221 engineered cultures x 4 GC-MS fatty alcohols. The EDD master
        # releases 952 (238 cultures x 4); the 17 C0-S9017 QC-strain cultures (68 cells)
        # are held out because this paper states no genotype for JBEI-9017 (ref 17).
        "expected_count": 884,
        "verify": _verify_opgenorth_titer,
    },
    "lactate_titer_fong2005": {
        "root": "data/torchcell/lactate_titer_fong2005",
        "verify": _verify_fong_titer,
    },
    "muconate_titer_ling2022": {
        "root": "data/torchcell/muconate_titer_ling2022",
        # 71 = 22 shake-flask Yield calculation blocks x 3 samples + 5 bioreactors.
        "expected_count": 71,
        "verify": _verify_ling_muconate_titer,
    },
    "valerolactam_titer_thompson2019": {
        "root": "data/torchcell/valerolactam_titer_thompson2019",
        "verify": _verify_thompson_valerolactam_titer,
    },
}

#: Every landed ``ProteinAbundanceExperiment`` dataset. Caglar 2017 is here
#: with the three P. putida proteomes: it is the same experiment class on a different
#: host, and the containment rule reads its REL606 pin off its own records.
BACTERIAL_PROTEIN_ABUNDANCE_DATASETS: dict[str, dict[str, Any]] = {
    "proteome_brunk2016": {
        "root": "data/torchcell/proteome_brunk2016",
        "verify": _verify_brunk_proteome,
    },
    "proteome_banerjee2025": {
        "root": "data/torchcell/proteome_banerjee2025",
        "verify": _verify_banerjee_proteome,
    },
    "campaign_proteome_carruthers2025": {
        "root": "data/torchcell/campaign_proteome_carruthers2025",
        "verify": _verify_carruthers_campaign_proteome,
    },
    "proteome_carruthers2025": {
        "root": "data/torchcell/proteome_carruthers2025",
        "verify": _verify_carruthers_proteome,
    },
    "proteome_desiqueira2025": {
        "root": "data/torchcell/proteome_desiqueira2025",
        "verify": _verify_desiqueira_proteome,
    },
    "proteome_percent_desiqueira2025": {
        "root": "data/torchcell/proteome_percent_desiqueira2025",
        "verify": _verify_desiqueira_proteome_percent,
    },
    "proteome_log10_percent_desiqueira2025": {
        "root": "data/torchcell/proteome_log10_percent_desiqueira2025",
        "verify": _verify_desiqueira_proteome_log10_percent,
    },
    "proteome_lim2025": {
        "root": "data/torchcell/proteome_lim2025",
        "verify": _verify_lim_proteome,
    },
    "proteome_caglar2017": {
        "root": "data/torchcell/proteome_caglar2017",
        "verify": _verify_caglar_proteome,
    },
    "proteome_ishii2007": {
        "root": "data/torchcell/proteome_ishii2007",
        "verify": _verify_ishii_proteome,
    },
    "proteome_menasalvas2025": {
        "root": "data/torchcell/proteome_menasalvas2025",
        "verify": _verify_menasalvas_proteome,
    },
    "crispri_panel_proteome_yunus2026": {
        "root": "data/torchcell/crispri_panel_proteome_yunus2026",
        "verify": _verify_yunus_panel_proteome,
    },
}


#: Every landed ``MetaboliteExperiment`` dataset whose L4 is its own assembly's
#: locus universe rather than the yeast deletion collection, and whose gate is the
#: loader's own ``verify_build`` rather than :func:`verify_metabolite_dataset`. The
#: E. coli metabolome rows stay in :data:`METABOLITE_DATASETS`, where their L4 keys on
#: :func:`metabolite_gene_set`; a production host's records cannot, because that set
#: counts a heterologous pathway token (``MvaSEf``) and a site-keyed variant id
#: (``<replicon>:<position>``) as a locus of the host assembly and would fail L4 for
#: the wrong reason. :func:`host_perturbed_gene_set` is the set that excludes both.
BACTERIAL_METABOLITE_DATASETS: dict[str, dict[str, Any]] = {
    "metabolome_brunk2016": {
        "root": "data/torchcell/metabolome_brunk2016",
        "verify": _verify_brunk_metabolome,
    },
    "exometabolite_brunk2016": {
        "root": "data/torchcell/exometabolite_brunk2016",
        "verify": _verify_brunk_exometabolite,
    },
    "free_fatty_acid_degradation_valencia2022": {
        "root": "data/torchcell/free_fatty_acid_degradation_valencia2022",
        "verify": _verify_valencia_degradation,
        "expected_count": 108,
    },
    "limonene_fold_change_pgllib_jervis2019": {
        "root": "data/torchcell/limonene_fold_change_pgllib_jervis2019",
        "verify": _verify_jervis_pgllib,
        "expected_count": 60,
    },
    "limonene_fold_change_pmvalib_jervis2019": {
        "root": "data/torchcell/limonene_fold_change_pmvalib_jervis2019",
        "verify": _verify_jervis_pmvalib,
        "expected_count": 39,
    },
    "metabolite_growth_menasalvas2025": {
        "root": "data/torchcell/metabolite_growth_menasalvas2025",
        "verify": _verify_menasalvas_metabolite_growth,
    },
    "metabolite_production_menasalvas2025": {
        "root": "data/torchcell/metabolite_production_menasalvas2025",
        "verify": _verify_menasalvas_metabolite_production,
    },
}


#: Every landed ``ProteinFoldChangeExperiment`` dataset. Separate from the
#: abundance registry because the two store different measurements: a ratio against a
#: named denominator, not an absolute level, so the family's own L0-L3 gate is
#: ``torchcell.verification.protein_fold_change``.
BACTERIAL_PROTEIN_FOLD_CHANGE_DATASETS: dict[str, dict[str, Any]] = {
    "proteome_fold_change_carruthers2025": {
        "root": "data/torchcell/proteome_fold_change_carruthers2025",
        "verify": _verify_carruthers_proteome_fold_change,
    },
    "protein_fold_change_caglar2017": {
        "root": "data/torchcell/protein_fold_change_caglar2017",
        "verify": _verify_caglar_protein_fold_change,
    },
    "proteome_fold_change_lim2025": {
        "root": "data/torchcell/proteome_fold_change_lim2025",
        "verify": _verify_lim_proteome_fold_change,
    },
}


# --- begin #909: the graded essentiality family -------------------------------- #
def _verify_goodall_graded(dataset_root: str, data_root: str) -> VerificationReport:
    """Goodall 2018's unclear calls: the graded store's L0-L3 and the quote audit."""
    from torchcell.datasets.ecoli import goodall2018

    return goodall2018.verify_graded_build(dataset_root, data_root)


def _verify_royet_graded(dataset_root: str, data_root: str) -> VerificationReport:
    """Royet 2025 Table S4: the graded store's L0-L3 and the quote audit."""
    from torchcell.datasets.pputida import royet2025

    return royet2025.verify_graded_build(dataset_root, data_root)


#: Categorical essentiality calls stored as released (``GradedGeneEssentialityPhenotype``).
#: A family of its own, apart from the boolean stores, so a grade never pools with a
#: boolean; the family L4 is the bioproduction families' perturbed-gene containment.
BACTERIAL_GRADED_ESSENTIALITY_DATASETS: dict[str, dict[str, Any]] = {
    "graded_gene_essentiality_goodall2018": {
        "root": "data/torchcell/graded_gene_essentiality_goodall2018",
        "verify": _verify_goodall_graded,
    },
    "graded_gene_essentiality_royet2025": {
        "root": "data/torchcell/graded_gene_essentiality_royet2025",
        "verify": _verify_royet_graded,
    },
}
# --- end #909 ---------------------------------------------------------------- #


# --- begin Farasat 2014: the specific-productivity family ---------------------- #
def _verify_farasat_specific_productivity(
    dataset_root: str, data_root: str
) -> VerificationReport:
    """Farasat 2014 neurosporene specific productivities: the family L0-L3 gate."""
    from torchcell.datamodels.schema import SpecificProductivityUnit
    from torchcell.datasets.ecoli import farasat2014
    from torchcell.verification.specific_productivity import (
        verify_specific_productivity_dataset,
    )

    records = load_records(dataset_root)
    s7 = farasat2014.TABLES[0]
    return verify_specific_productivity_dataset(
        records,
        dataset_name=(farasat2014.NeurosporeneProductivityFarasat2014Dataset.__name__),
        provenance=Provenance(
            source_uri=f"$DATA_ROOT/{farasat2014.RAW_DIR_REL}/{s7.filename}",
            citation_key=farasat2014.CITATION_KEY,
            sha256=s7.sha256,
            method=(
                "neurosporene specific productivity (ug/gDCW/h) by hot acetone "
                "extraction and A470 spectrophotometry; one "
                "SpecificProductivityExperiment per released crtEBI RBS-library "
                "variant across Supplementary Tables S7 (73), S9 (19) and S11 (28)"
            ),
            page="Mol Syst Biol 10:731; Supplementary Tables S7, S9, S11",
        ),
        expected_count=farasat2014.EXPECTED_RECORDS,
        productivity_unit=SpecificProductivityUnit.ug_per_gdcw_per_h.value,
        productivity_unit_detail=(
            "a biomass-specific rate is ug of neurosporene per gDCW per hour"
        ),
        se_tol=1e-6,
        pathway_gene_counts=(len(farasat2014.PATHWAY_GENES),),
        product_names=(farasat2014.product_compound().name,),
    )


def _verify_fong_secretion_rate(
    dataset_root: str, data_root: str
) -> VerificationReport:
    """Fong 2005 lactate secretion rates: the family L0-L3 gate, on the molar unit."""
    from torchcell.datamodels.schema import SpecificProductivityUnit
    from torchcell.datasets.ecoli import fong2005
    from torchcell.verification.specific_productivity import (
        verify_specific_productivity_dataset,
    )

    return verify_specific_productivity_dataset(
        load_records(dataset_root),
        dataset_name=fong2005.LactateSecretionRateFong2005Dataset.__name__,
        provenance=_fong_provenance(
            "lactate secretion rate (mmol/g-DW.h); one "
            "SpecificProductivityExperiment per stated Table I Min and Max of the 11 "
            "evolved deletion lineages (22) plus the unevolved wild type's one value"
        ),
        expected_count=23,
        productivity_unit=SpecificProductivityUnit.mmol_per_gdcw_per_h.value,
        productivity_unit_detail=(
            "Table I prints the secretion rate in mmol/g-DW.h, a molar "
            "biomass-specific rate stored verbatim"
        ),
        se_tol=1e-9,
        pathway_gene_counts=(0,),
        product_names=(fong2005.product().name,),
    )


#: Every landed ``SpecificProductivityExperiment`` dataset. A biomass-specific product
#: formation rate is a different physical quantity from a titer, so its own family and
#: its own L0-L3 gate (``torchcell.verification.specific_productivity``); the family L4
#: is the bioproduction families' perturbed-gene containment, which an all-heterologous
#: pathway satisfies with an empty host-locus set.
SPECIFIC_PRODUCTIVITY_DATASETS: dict[str, dict[str, Any]] = {
    "lactate_secretion_rate_fong2005": {
        "root": "data/torchcell/lactate_secretion_rate_fong2005",
        "verify": _verify_fong_secretion_rate,
    },
    "neurosporene_productivity_farasat2014": {
        "root": "data/torchcell/neurosporene_productivity_farasat2014",
        "verify": _verify_farasat_specific_productivity,
    },
}
# --- end Farasat 2014 -------------------------------------------------------- #


def host_perturbed_gene_set(records: Sequence[Mapping[str, Any]]) -> set[str]:
    """Every perturbed identifier a dataset's records assert is a locus of their host.

    The perturbed systematic names MINUS the heterologous ones and the intergenic
    calls. A ``HeterologousPathwayPerturbation`` carries ``source_organism``, and when
    that organism is not the record's own species the identifier is a gene of ANOTHER
    genome (``MvaSEf``, ``ATF1``) -- which is exactly what the class exists to say, so
    checking it against the host's locus universe would fail every production record for
    the wrong reason. An extra copy of a NATIVE gene names its real locus tag and stays
    in.

    A ``SiteVariantCallPerturbation`` (issue #731) is excluded for the same
    kind of reason: its identifier is the derived site id ``<replicon>:<position>``,
    because the call sits in no locus at all, so it is not a claim about a gene of the
    assembly and cannot be checked as one. Its flanking loci ARE such claims and are
    checked, which is what keeps the exclusion from hiding a bad identifier.

    Both tests are derived rather than named: the site-keyed leaves are the ones that
    declare ``flanking_systematic_gene_names`` and the heterologous test is the shared
    :func:`~torchcell.verification.perturbation_families.heterologous_identifier`, which
    the yeast families now use for the same question.
    """
    site_keyed = site_keyed_perturbation_types()
    genes: set[str] = set()
    for record in records:
        species = record["reference"]["genome_reference"]["species"]
        for perturbation in record["experiment"]["genotype"]["perturbations"]:
            if perturbation.get("perturbation_type") in site_keyed:
                genes |= {
                    str(tag)
                    for tag in perturbation.get("flanking_systematic_gene_names", ())
                }
                continue
            name = perturbation.get("systematic_gene_name")
            if name is None or heterologous_identifier(perturbation, species):
                continue
            genes.add(str(name))
    return genes


def bacterial_protein_locus_set(records: Sequence[Mapping[str, Any]]) -> set[str]:
    """The host loci a protein-abundance dataset names: its quantified proteins and its
    perturbed genes.

    Both are identifiers the records claim are loci of their own pinned assembly, so
    containment over their union is the whole L4 question for this family and is never
    empty (a panel whose arms are environmental, like Caglar's, perturbs no gene but
    quantifies thousands of proteins).
    """
    measured = host_perturbed_gene_set(records)
    for record in records:
        measured |= set(record["experiment"]["phenotype"]["protein_abundance"])
    return measured


def bacterial_protein_fold_change_locus_set(
    records: Sequence[Mapping[str, Any]],
) -> set[str]:
    """The host loci a fold-change dataset names: its tested proteins and its
    perturbed genes.

    The same union the abundance family checks, read off ``protein_fold_change``
    instead of ``protein_abundance``: both are identifiers a loader resolved against
    the record's own pinned assembly, so one that is not a locus of it is a build error.
    """
    measured = host_perturbed_gene_set(records)
    for record in records:
        measured |= set(record["experiment"]["phenotype"]["protein_fold_change"])
    return measured


def _verify_one_bacterial(
    spec: Mapping[str, Any],
    data_root: str,
    *,
    measured_set: Callable[[Sequence[Mapping[str, Any]]], set[str]],
    l4_name: str,
) -> VerificationReport:
    """One bioproduction dataset: its own gate plus the family L4; writes its report.

    ``min_containment`` is 1.0 and not a floor with headroom: every identifier these
    records carry was written by a loader that resolved it against the pinned assembly,
    so one that is not a locus of that assembly is a build error, not an accepted edge.
    """
    abs_root = osp.join(data_root, spec["root"])
    report = cast("VerificationReport", spec["verify"](abs_root, data_root))
    records = load_records(abs_root)
    universe, assembly_sets = _dataset_gene_universe(records, data_root)
    report.add(
        _l4_assembly_gene_containment(
            universe, assembly_sets, measured_set(records), min_containment=1.0
        ).model_copy(update={"name": l4_name})
    )
    out = _write_report(report, osp.join(abs_root, "preprocess"))
    print(report.summary())
    print(f"  -> verified LMDB: {osp.join(abs_root, 'processed', 'lmdb')}")
    print(f"  -> wrote report:  {out}\n")
    return report


class _BacterialFamily(NamedTuple):
    """One bioproduction registry with the L4 rule the family adds to every report."""

    datasets: Mapping[str, Mapping[str, Any]]
    measured_set: Callable[[Sequence[Mapping[str, Any]]], set[str]]
    l4_name: str


def _bacterial_families() -> tuple[_BacterialFamily, ...]:
    """The five bioproduction registries with their family rule.

    Read out of the module globals on every call, so a test that replaces one registry
    is seen by the single-dataset lookup exactly as it is by the family runners.
    """
    return (
        _BacterialFamily(
            PRODUCT_TITER_DATASETS,
            host_perturbed_gene_set,
            "perturbed_gene_containment_assembly",
        ),
        _BacterialFamily(
            BACTERIAL_PROTEIN_ABUNDANCE_DATASETS,
            bacterial_protein_locus_set,
            "protein_and_perturbed_locus_containment_assembly",
        ),
        _BacterialFamily(
            BACTERIAL_METABOLITE_DATASETS,
            host_perturbed_gene_set,
            "perturbed_gene_containment_assembly",
        ),
        _BacterialFamily(
            BACTERIAL_PROTEIN_FOLD_CHANGE_DATASETS,
            bacterial_protein_fold_change_locus_set,
            "protein_and_perturbed_locus_containment_assembly",
        ),
        _BacterialFamily(
            BACTERIAL_GRADED_ESSENTIALITY_DATASETS,
            host_perturbed_gene_set,
            "perturbed_gene_containment_assembly",
        ),
        _BacterialFamily(
            SPECIFIC_PRODUCTIVITY_DATASETS,
            host_perturbed_gene_set,
            "perturbed_gene_containment_assembly",
        ),
    )


def bacterial_registry_names() -> frozenset[str]:
    """Every dataset name a bioproduction registry holds, so one can be verified alone."""
    return frozenset(
        name for family in _bacterial_families() for name in family.datasets
    )


def verify_bacterial_dataset(name: str, data_root: str) -> VerificationReport:
    """Verify ONE bioproduction dataset by registry name and write its report.

    The per-dataset half of :func:`run_product_titer` and its three siblings, so a
    single rebuild can be verified without reading every other store in its family
    (``build_dataset_lmdb --verify``). Raises ``KeyError`` when no registry holds the
    name.
    """
    for family in _bacterial_families():
        if name in family.datasets:
            return _verify_one_bacterial(
                family.datasets[name],
                data_root,
                measured_set=family.measured_set,
                l4_name=family.l4_name,
            )
    raise KeyError(f"no bioproduction registry holds {name!r}")


def _run_bacterial_family(
    datasets: Mapping[str, Mapping[str, Any]],
    data_root: str,
    *,
    measured_set: Callable[[Sequence[Mapping[str, Any]]], set[str]],
    l4_name: str,
) -> bool:
    """Verify one bioproduction family, dataset by dataset. True if all pass."""
    all_passed = True
    for spec in datasets.values():
        report = _verify_one_bacterial(
            spec, data_root, measured_set=measured_set, l4_name=l4_name
        )
        all_passed = all_passed and report.passed
    return all_passed


def run_product_titer(data_root: str) -> bool:
    """Verify every product-titer dataset (L0-L4) and write reports. True if all pass."""
    return _run_bacterial_family(
        PRODUCT_TITER_DATASETS,
        data_root,
        measured_set=host_perturbed_gene_set,
        l4_name="perturbed_gene_containment_assembly",
    )


def run_specific_productivity(data_root: str) -> bool:
    """Verify every specific-productivity dataset (L0-L4) and write reports. All pass."""
    return _run_bacterial_family(
        SPECIFIC_PRODUCTIVITY_DATASETS,
        data_root,
        measured_set=host_perturbed_gene_set,
        l4_name="perturbed_gene_containment_assembly",
    )


def run_bacterial_protein_abundance(data_root: str) -> bool:
    """Verify every bacterial protein-abundance dataset (L0-L4). True if all pass."""
    return _run_bacterial_family(
        BACTERIAL_PROTEIN_ABUNDANCE_DATASETS,
        data_root,
        measured_set=bacterial_protein_locus_set,
        l4_name="protein_and_perturbed_locus_containment_assembly",
    )


def run_bacterial_metabolite(data_root: str) -> bool:
    """Verify every bacterial-host metabolite dataset (L0-L4). True if all pass."""
    return _run_bacterial_family(
        BACTERIAL_METABOLITE_DATASETS,
        data_root,
        measured_set=host_perturbed_gene_set,
        l4_name="perturbed_gene_containment_assembly",
    )


def run_bacterial_graded_essentiality(data_root: str) -> bool:
    """Verify every graded essentiality dataset (L0-L4). True if all pass (#909)."""
    return _run_bacterial_family(
        BACTERIAL_GRADED_ESSENTIALITY_DATASETS,
        data_root,
        measured_set=host_perturbed_gene_set,
        l4_name="perturbed_gene_containment_assembly",
    )


def run_bacterial_protein_fold_change(data_root: str) -> bool:
    """Verify every bacterial protein fold-change dataset (L0-L4). True if all pass."""
    return _run_bacterial_family(
        BACTERIAL_PROTEIN_FOLD_CHANGE_DATASETS,
        data_root,
        measured_set=bacterial_protein_fold_change_locus_set,
        l4_name="protein_and_perturbed_locus_containment_assembly",
    )


# --------------------------------------------------------------------------- #
# Phosphosite intensities (#921): one record per released sample, each carrying the
# release's whole site list keyed by its released proteins, residue and positions. No
# locus key exists to contain in an assembly (the sites are stored as released, never
# resolved), so the bacterial families' L4 does not apply; the family gate is
# ``torchcell.verification.phosphosite`` and each loader's ``verify_build`` adds its
# release's own pins and its cross-table L4.
# --------------------------------------------------------------------------- #
PHOSPHOSITE_INTENSITY_DATASETS: dict[str, dict[str, Any]] = {
    "phosphosite_intensity_potel2018": {
        "root": "data/torchcell/phosphosite_intensity_potel2018",
        "verify_build_module": "torchcell.datasets.ecoli.potel2018",
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/potelWidespreadBacterialProtein2018/data/"
                "41592_2018_BFnmeth4580_MOESM4_ESM.xlsx"
            ),
            citation_key="potelWidespreadBacterialProtein2018",
            sha256="f69ca61a0f0dba3987b26bcdf4bd9b0c8fcf8744495233bad678a23cf5682481",
            method=(
                "Fe3+-IMAC LC-MS/MS, MaxQuant 1.5.5.1 summed XIC per sample; one "
                "PhosphositeIntensityExperiment per released sample column, "
                "every site as released, a released 0 as not_quantified"
            ),
            page="Nat Methods 15:187; Supplementary Table 2",
        ),
    }
}


def verify_phosphosite_intensity_dataset(
    name: str, data_root: str
) -> VerificationReport:
    """One PHOSPHOSITE_INTENSITY_DATASETS entry's report, from its loader's gate."""
    spec = PHOSPHOSITE_INTENSITY_DATASETS[name]
    module = importlib.import_module(spec["verify_build_module"])
    return cast(
        "VerificationReport",
        module.verify_build(osp.join(data_root, spec["root"]), data_root=data_root),
    )


def run_phosphosite_intensity(data_root: str) -> bool:
    """Verify phosphosite-intensity datasets (L0-L4) and write reports. True if all pass."""
    all_passed = True
    for name, spec in PHOSPHOSITE_INTENSITY_DATASETS.items():
        report = verify_phosphosite_intensity_dataset(name, data_root)
        out = _write_report(report, osp.join(data_root, spec["root"], "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# mRNA turnover (#1323): per-gene degradation rates from metabolic RNA labeling, with
# the total and labeled levels they are estimated from. Not an expression family (those
# hold a standing level and their verifiers read a ratio or a count) and not the
# protein family (whose turnover verifier reads protein keys against a proteome). The
# family gate is ``torchcell.verification.mrna_turnover``; each loader's
# ``verify_build`` adds its release's accounting, its cell re-read and its cross-table
# L4, and ``expected_count`` is the count measured when the store was registered.
# --------------------------------------------------------------------------- #
MRNA_TURNOVER_DATASETS: dict[str, dict[str, Any]] = {
    "mrna_turnover_sun2013": {
        "root": "data/torchcell/mrna_turnover_sun2013",
        "verify_build_module": "torchcell.datasets.scerevisiae.sun2013",
        # 50 of the 53 released comparisons: 46 deletion strains against wild type
        # and four drug time points. The three held out (release rows 45, 47, 48)
        # wait on an owner decision; the loader's DESIGN states each reason.
        "expected_count": 50,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/sunGlobalAnalysisEukaryotic2013/si/"
                "si2.xlsx, si3.txt, si4.txt and si5.txt (Mol Cell Tables S2 to S5)"
            ),
            citation_key="sunGlobalAnalysisEukaryotic2013",
            sha256="e748ef78e406e4b8d49cf1a522eb3c210204c8920f3485415291b11fc8bf6289",
            method=(
                "cDTA (4sU labeling, microarrays): per-ORF total level, labeled "
                "level and degradation rate of each arm with their intervals; one "
                "MRNATurnoverExperiment per stored comparison"
            ),
            page="Mol Cell 52:52 (doi:10.1016/j.molcel.2013.09.010); Tables S2 to S5",
        ),
    },
    "mrna_turnover_contrast_sun2013": {
        "root": "data/torchcell/mrna_turnover_contrast_sun2013",
        "verify_build_module": "torchcell.datasets.scerevisiae.sun2013",
        # The same 50 stored comparisons, one MRNATurnoverContrastExperiment each,
        # carrying the released sample-versus-reference statistics.
        "expected_count": 50,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/sunGlobalAnalysisEukaryotic2013/si/"
                "si2.xlsx, si3.txt, si4.txt and si5.txt (Mol Cell Tables S2 to S5)"
            ),
            citation_key="sunGlobalAnalysisEukaryotic2013",
            sha256="e748ef78e406e4b8d49cf1a522eb3c210204c8920f3485415291b11fc8bf6289",
            method=(
                "cDTA (4sU labeling, microarrays): the eight contrast columns of "
                "each of Tables S3 to S5 and the Table S2 global folds; one "
                "MRNATurnoverContrastExperiment per stored comparison"
            ),
            page="Mol Cell 52:52 (doi:10.1016/j.molcel.2013.09.010); Tables S2 to S5",
        ),
    },
}


def verify_mrna_turnover_dataset(name: str, data_root: str) -> VerificationReport:
    """One MRNA_TURNOVER_DATASETS entry's report: its loader's gate and the count pin."""
    spec = MRNA_TURNOVER_DATASETS[name]
    module = importlib.import_module(spec["verify_build_module"])
    report = cast(
        "VerificationReport",
        module.verify_build(osp.join(data_root, spec["root"]), data_root=data_root),
    )
    report.add(registry_count_result(report, spec["expected_count"]))
    return report


def run_mrna_turnover(data_root: str) -> bool:
    """Verify mRNA-turnover datasets (L0-L4) and write reports. True if all pass."""
    all_passed = True
    for name, spec in MRNA_TURNOVER_DATASETS.items():
        report = verify_mrna_turnover_dataset(name, data_root)
        out = _write_report(report, osp.join(data_root, spec["root"], "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# Per-object morphology (Handfield 2013): one record per object an image pipeline
# identified, so a store is read once and never materialized. The gate is
# ``torchcell.verification.object_morphology``; the per-group object counts it compares
# the store with come from the release's own summary, re-read from the store's ``raw/``.
# --------------------------------------------------------------------------- #
OBJECT_MORPHOLOGY_DATASETS: dict[str, dict[str, Any]] = {
    "object_features_handfield2013": {
        "root": "data/torchcell/object_features_handfield2013",
        "loader_module": "torchcell.datasets.scerevisiae.handfield2013",
        # 1,818,979 released object rows less the 3,128 rows of the 9 wells whose
        # strain Table_Summary.txt does not name.
        "expected_count": 1815851,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/handfieldUnsupervisedClusteringSubcellular2013/"
                "data/HOwtdata.tar.gz (Internet Archive capture of the authors' "
                "'Complete Cell Feature Table')"
            ),
            citation_key="handfieldUnsupervisedClusteringSubcellular2013",
            sha256="188ae630984ac24296392e0787d8e9d604ef983c808cfe2e610c2b458624e03b",
            method=(
                "confocal images of the RFP-marked yeast GFP collection, segmented on "
                "the RFP channel; one MorphologyExperiment per released object row "
                "of a named well, its determined feature values under their released "
                "column headers, its Cell_type as object_class"
            ),
            page=(
                "PLoS Comput Biol 9:e1003085 (doi:10.1371/journal.pcbi.1003085); "
                "Methods, Data and code availability"
            ),
        ),
    }
}


def verify_object_morphology_dataset(
    name: str, data_root: str, abs_root: str | None = None
) -> VerificationReport:
    """One OBJECT_MORPHOLOGY_DATASETS entry's report (written by the caller).

    ``abs_root`` defaults to the registry root under ``data_root``; the loader's
    ``verify_build`` passes the store it just built. The release's summary is re-read
    from the store's own ``raw/`` directory.
    """
    from torchcell.verification.object_morphology import (
        verify_object_morphology_records,
    )

    spec = OBJECT_MORPHOLOGY_DATASETS[name]
    loader = importlib.import_module(spec["loader_module"])
    root = abs_root or osp.join(data_root, spec["root"])
    return verify_object_morphology_records(
        stream_records(root),
        dataset_name=name,
        provenance=spec["provenance"],
        expected_count=spec["expected_count"],
        released_objects=loader.released_object_counts(
            osp.join(root, "raw", loader.SUMMARY_NAME)
        ),
        group_of=loader.well_of,
        sgd_genes=_sgd_gene_set(data_root),
        gene_universe_label="SGD S288C R64-4-1",
        resolve_gene_name=_genome(data_root).resolve_gene_name,
    )


def run_object_morphology(data_root: str) -> bool:
    """Verify per-object morphology datasets (L0-L4), write reports. True if all pass."""
    all_passed = True
    for name, spec in OBJECT_MORPHOLOGY_DATASETS.items():
        report = verify_object_morphology_dataset(name, data_root)
        out = _write_report(report, osp.join(data_root, spec["root"], "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# Natural-isolate panels (De Chiara 2022): each record's genotype is one of the
# 1,011 Peter 2018 isolates as a perturbation set off S288C, interned once per isolate
# and shared by its records. The loader's own ``verify_build`` is the gate: it validates
# each shared genotype once, compares every stored value with its released cell, and
# replaces the deletion-keyed L4 rules (which would read ~5,000 natural edits per record
# as off-genome deletions) with a sequence-variant containment floor.
# --------------------------------------------------------------------------- #
def _verify_dechiara(dataset_root: str, data_root: str) -> VerificationReport:
    from torchcell.datasets.scerevisiae import dechiara2022

    return dechiara2022.verify_build(dataset_root, data_root=data_root)


def _dechiara_provenance(block: str) -> Provenance:
    return Provenance(
        source_uri=(
            "$DATA_ROOT/torchcell-raw/dechiaraDomesticationReprogrammedBudding2022/si/"
            "41559_2022_1671_MOESM4_ESM.xlsx (raw mirror; retrieved from "
            "https://static-content.springer.com/esm/art%3A10.1038%2Fs41559-022-01671-9/"
            "MediaObjects/41559_2022_1671_MOESM4_ESM.xlsx)"
        ),
        citation_key="dechiaraDomesticationReprogrammedBudding2022",
        sha256="b2eb2e28cdd2c3037ce14bb1eb8f58ee84609157dd592b3904595b24daf8c99e",
        method=(
            f"Supplementary Table 3 {block}; genotype per isolate from Peter 2018's "
            "gene-keyed stores in the genomes tier (sequence variants, accessory "
            "presences, core absences off S288C), interned once per isolate"
        ),
        page="Nat Ecol Evol 6:448-460, Supplementary Tables (MOESM4)",
    )


def _verify_dutta(dataset_root: str, data_root: str) -> VerificationReport:
    from torchcell.datasets.scerevisiae import dutta2026

    return dutta2026.verify_build(dataset_root, data_root=data_root)


def _verify_tengolics(dataset_root: str, data_root: str) -> VerificationReport:
    from torchcell.datasets.scerevisiae import tengolics2024

    return tengolics2024.verify_build(dataset_root, data_root=data_root)


def _tengolics_provenance(workbook: str, sha256: str, block: str) -> Provenance:
    return Provenance(
        source_uri=(
            "$DATA_ROOT/torchcell-raw/tengolicsMetabolicDomesticationSyndrome2024/si/"
            f"{workbook} (raw mirror; retrieved from the PMC open-access bucket, "
            "PMC10945815.1)"
        ),
        citation_key="tengolicsMetabolicDomesticationSyndrome2024",
        sha256=sha256,
        method=(
            f"{block}; one record per released profile (a strain-level aggregate or "
            "one replicate culture, per released value column) of the strains Dataset "
            "S6 gives a Peter 2018 isolate id for; reference = the population mean of "
            "the stored profiles of the layer and measurement type; genotype per "
            "isolate from Peter 2018's gene-keyed stores in the genomes tier, "
            "interned once per isolate"
        ),
        page="PNAS 121:e2313354121 (doi:10.1073/pnas.2313354121), Datasets S1 to S3",
    )


def _verify_smith2008(dataset_root: str, data_root: str) -> VerificationReport:
    """Smith 2008 parental arrays: Dataset S1 re-read, plus the RM isolate rules."""
    from torchcell.datasets.scerevisiae import smith2008

    return smith2008.verify_build(dataset_root, data_root=data_root)


def _verify_gasch2001_ratio(dataset_root: str, data_root: str) -> VerificationReport:
    """Gasch 2001: the supplement's clustered table re-read against the store.

    The loader's gate picks the store (mRNA arrays or genomic DNA comparisons) by the
    root's name.
    """
    from torchcell.datasets.scerevisiae import gasch2001

    return gasch2001.verify_build(dataset_root, data_root)


NATURAL_ISOLATE_DATASETS: dict[str, dict[str, Any]] = {
    "life_cycle_dechiara2022": {
        "root": "data/torchcell/life_cycle_dechiara2022",
        # 850 KAc + 826 PBS sporulation + 749 PBS viability + 807 SDC + 807 CR
        # protocol time courses over 905 isolates; measured on the dev store.
        "expected_count": 4039,
        "provenance": _dechiara_provenance(
            "'Sporulation' and 'Chronological life span' columns (13 time points)"
        ),
        "verify": _verify_dechiara,
    },
    "doubling_time_dechiara2022": {
        "root": "data/torchcell/doubling_time_dechiara2022",
        # every non-missing 'Doubling time - absolute values' cell of 43 environments
        "expected_count": 36295,
        "provenance": _dechiara_provenance("'Doubling time - absolute values' (h)"),
        "verify": _verify_dechiara,
    },
    "amino_acid_tengolics2024": {
        "root": "data/torchcell/amino_acid_tengolics2024",
        # 652 of the 780 released Dataset S1 profiles: 54 of 71 strains have a Peter
        # 2018 isolate id in Dataset S6 (counted on the pinned si2.xlsx and si7.xlsx).
        "expected_count": 652,
        "provenance": _tengolics_provenance(
            "si2.xlsx",
            "e7976ea81ed483e4afbc8655ebbe92f503cb9903f3021cea5b7ede7cfbe65ed0",
            "Dataset S1, 19 amino acids by targeted LC-MS",
        ),
        "verify": _verify_tengolics,
    },
    "cell_yield_dechiara2022": {
        "root": "data/torchcell/cell_yield_dechiara2022",
        # every non-missing 'Yield - absolute values' cell (9 fewer than doubling time)
        "expected_count": 36286,
        "provenance": _dechiara_provenance("'Yield - absolute values' (cells)"),
        "verify": _verify_dechiara,
    },
    "isolate_barseq_dutta2026": {
        "root": "data/torchcell/isolate_barseq_dutta2026",
        # 424 Supplementary data 2 rows (unsupplemented YPD) + 61,638 Supplementary
        # data 6A rows over 153 compounds, of 201,574 released; the loader's ledger
        # counts the 139,512 held-out rows by rule.
        "expected_count": 62062,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/duttaPopulationscaleChemicalResponse2026/"
                "data/si3.xlsx (raw mirror, pmc_cloud retrieval)"
            ),
            citation_key="duttaPopulationscaleChemicalResponse2026",
            sha256="850e398d9cdef77c2215f097a9e7d9cea487e621ca5e253f26acecdaef459fc4",
            method=(
                "pooled Bar-seq of barcoded Peter 2018 isolates grown 24 h in YPD with "
                "a compound: log2 of relative barcode abundance at 24 h over the "
                "matched 0 h pool (Supplementary data 2 and 6A); genotype per isolate "
                "from Peter 2018's gene-keyed stores in the genomes tier plus the "
                "Supplementary data 1 barcode cassette at HO"
            ),
            page="Nat Commun (doi:10.1038/s41467-026-73532-z), Supplementary data 1-12",
        ),
        "verify": _verify_dutta,
    },
    "tca_metabolite_tengolics2024": {
        "root": "data/torchcell/tca_metabolite_tengolics2024",
        # 532 of the 822 released Dataset S3 profiles: 51 of 75 strains.
        "expected_count": 532,
        "provenance": _tengolics_provenance(
            "si4.xlsx",
            "1673054553a4aea8f08af0d2b25e5d7042e3f79d08e2e9899fbac99fd0987f58",
            "Dataset S3, 7 TCA cycle intermediates and pyruvate by targeted LC-MS/MS",
        ),
        "verify": _verify_tengolics,
    },
    "untargeted_metabolome_tengolics2024": {
        "root": "data/torchcell/untargeted_metabolome_tengolics2024",
        # 890 of the 1,328 released Dataset S2 profiles: 50 of 70 strains.
        "expected_count": 890,
        "provenance": _tengolics_provenance(
            "si3.xlsx",
            "4e54000ff50000355e1c9907a84adef525c39165a1437e30f513f932dff939f3",
            "Dataset S2, 78 putative metabolites by flow-injection high-resolution MS",
        ),
        "verify": _verify_tengolics,
    },
    "genomic_dna_ratio_gasch2001": {
        "root": "data/torchcell/genomic_dna_ratio_gasch2001",
        # the 3 released genomic DNA comparison columns (mec1 twice, dun1 once), the
        # same two-channel arrays hybridized with DNA: a
        # MicroarrayGenomicDnaRatioPhenotype, gated by the same loader re-read.
        "expected_count": 3,
        "verify": _verify_gasch2001_ratio,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/gaschGenomicExpressionResponses2001/data/"
                "DNAcomplete_dataset.cdt (raw mirror; Wayback capture of the Stanford "
                "Mec1 supplement site)"
            ),
            citation_key="gaschGenomicExpressionResponses2001",
            method="the supplement's complete clustered data set: the released "
            "log2(Red/Green) per YORF of each genomic DNA comparison column, mutant "
            "DNA over wild-type DNA, one record per array",
            page="Mol Biol Cell 12:2987, Materials and Methods",
        ),
    },
    "microarray_ratio_gasch2001": {
        "root": "data/torchcell/microarray_ratio_gasch2001",
        # Not an isolate panel: filed here, beside Smith 2008's ratio arrays, because
        # this family's runner is the loader gate plus the registry count.
        # 49 of the 52 released array columns are mRNA comparisons, one record each;
        # the other 3 are the genomic DNA store below.
        "expected_count": 49,
        "verify": _verify_gasch2001_ratio,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/gaschGenomicExpressionResponses2001/data/"
                "DNAcomplete_dataset.cdt (raw mirror; Wayback capture of the Stanford "
                "Mec1 supplement site)"
            ),
            citation_key="gaschGenomicExpressionResponses2001",
            method="the supplement's complete clustered data set: the released "
            "log2(Red/Green) per YORF of each mRNA array column, one record per array",
            page="Mol Biol Cell 12:2987, Materials and Methods",
        ),
    },
    "microarray_ratio_smith2008": {
        "root": "data/torchcell/microarray_ratio_smith2008",
        # one record per Dataset S1 column: BY and RM (Peter 2018 isolate AAA), glucose
        # and ethanol, 6 arrays each. Dataset S2's 218 segregant arrays are held out
        # (their genotypes are deferred to Brem and Kruglyak 2005), counted in the
        # loader's ledger.
        "expected_count": 24,
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/smithGeneEnvironmentInteraction2008/si/"
                "si1.xls (raw mirror; retrieved from https://journals.plos.org/"
                "plosbiology/article/file?id=10.1371/journal.pbio.0060083.sd001"
                "&type=supplementary)"
            ),
            citation_key="smithGeneEnvironmentInteraction2008",
            sha256="af693c6842ccdc3b0721fdbc70e21a801987b1f5cf647dd87d56007d1ea9b16b",
            method=(
                "Dataset S1: dye-corrected log2(experimental/reference) of the 24 "
                "parental two-color Agilent arrays against a pooled reference RNA, one "
                "record per array column, all 4,342 released transcripts; RM genotype "
                "from Peter 2018's gene-keyed stores in the genomes tier"
            ),
            page="PLoS Biol 6:e83 (doi:10.1371/journal.pbio.0060083), Materials and "
            "Methods; Dataset S1; Table S2",
        ),
        "verify": _verify_smith2008,
    },
}


def registry_count_result(report: VerificationReport, expected: int) -> LevelResult:
    """L1 ``registry_count``: the store's record count is the registry's pinned one.

    The loader's own ``count`` row compares the store with the release it was built
    from; this row compares it with the count measured when the store was registered,
    so a release-and-store drift that agree with each other still fails.
    """
    (count,) = [r for r in report.results if r.name == "count"]
    observed = int(count.details["observed"])
    return LevelResult(
        level=Level.L1,
        name="registry_count",
        passed=observed == expected,
        message=f"observed {observed}, registry pins {expected}",
        details={"observed": observed, "expected": expected},
    )


def run_natural_isolate(data_root: str) -> bool:
    """Verify the natural-isolate panel stores (L0-L4) and write reports."""
    all_passed = True
    for spec in NATURAL_ISOLATE_DATASETS.values():
        abs_root = osp.join(data_root, spec["root"])
        report = cast("VerificationReport", spec["verify"](abs_root, data_root))
        report.add(registry_count_result(report, spec["expected_count"]))
        out = _write_report(report, osp.join(abs_root, "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


# --------------------------------------------------------------------------- #
# Assay-vocabulary morphology datasets (Kofoed 2015): a ``MorphologyPhenotype`` whose
# features are the symbols of a registered ``MorphologyAssay``, not the CalMorph
# vocabulary the three SCMD runners above gate. The verifier is the assay-generic one
# Campos 2018 uses (``bacterial_morphology``; nothing in it is bacterial).
# --------------------------------------------------------------------------- #
MORPHOLOGY_ASSAY_DATASETS: dict[str, dict[str, Any]] = {
    "pbody_kofoed2015": {
        "root": "data/torchcell/pbody_kofoed2015",
        # Table S5: 170 rows, 169 allele rows stored; the one 'Wildtype' row is the
        # reference of every record, not a record.
        "expected_count": 169,
        # The assay's one feature, which every row of Table S5 states.
        "required_features": frozenset({"Percent of cells with P-bodies"}),
        "provenance": Provenance(
            source_uri=(
                "$DATA_ROOT/torchcell-raw/kofoedUpdatedCollectionSequence2015/si/"
                "si8.xls (raw mirror; PMC open-data copy "
                "supp_g3.115.019174_TableS5.xls)"
            ),
            citation_key="kofoedUpdatedCollectionSequence2015",
            method=(
                "Supplementary Table S5 'Results of Lsm1-GFP P-body formation screen': "
                "the fraction of cells with Lsm1-GFP foci after 2 hr at 37 C, one "
                "record per listed ts allele with the row's own N as n_samples "
                "(sample_unit cell). Genotype = the released-identifier ts allele plus "
                "the LSM1-GFP fluorescent protein tag; the reference phenotype is the "
                "'Wildtype' row"
            ),
            page="G3 5:1879; Supplementary Table S5",
            sha256="6784c57f71ca78f991a4c1d8fd4d721ffc7fdfc6c1bcda569bc8f6f0b0b89c7f",
        ),
    }
}


def verify_morphology_assay_entry(
    name: str, data_root: str, *, hosts: dict[tuple[str, ...], _Host] | None = None
) -> VerificationReport:
    """Verify ONE ``MORPHOLOGY_ASSAY_DATASETS`` entry (L0-L4) and return its report.

    The gene universe and the resolver are the host's the records name, selected as
    :func:`verify_environment_response_entry` selects them.
    """
    spec = MORPHOLOGY_ASSAY_DATASETS[name]
    hosts = {} if hosts is None else hosts
    records = load_records(osp.join(data_root, spec["root"]))
    host = _host_for_dataset(
        name,
        _dataset_assembly_sets(records),
        records[0]["reference"]["genome_reference"],
        data_root,
        hosts,
    )
    return verify_bacterial_morphology_dataset(
        records,
        dataset_name=name,
        provenance=spec["provenance"],
        expected_count=spec["expected_count"],
        required_features=spec["required_features"],
        sgd_genes=host.universe,
        gene_universe_label=host.label,
        resolve_gene_name=host.resolve_gene_name,
        min_containment=MIN_RNASEQ_GENE_CONTAINMENT,
    )


def run_morphology_assay(data_root: str) -> bool:
    """Verify assay-vocabulary morphology datasets (L0-L4). True if all pass."""
    hosts: dict[tuple[str, ...], _Host] = {}
    all_passed = True
    for name, spec in MORPHOLOGY_ASSAY_DATASETS.items():
        report = verify_morphology_assay_entry(name, data_root, hosts=hosts)
        out = _write_report(report, osp.join(data_root, spec["root"], "preprocess"))
        print(report.summary())
        print(f"  -> wrote {out}\n")
        all_passed = all_passed and report.passed
    return all_passed


def run_all(data_root: str) -> bool:
    """Run every dataset-family verification. True only if all pass."""
    expression_ok = run_expression(data_root)
    expression_score_ok = run_expression_score(data_root)
    expression_ratio_ok = run_expression_ratio(data_root)
    environment_expression_ok = run_environment_expression(data_root)
    induction_ok = run_induction_timecourse(data_root)
    morphology_ok = run_morphology(data_root)
    morphology_ohnuki_ok = run_morphology_ohnuki(data_root)
    ohnuki_ok = run_ohnuki_morphology(data_root)
    visual_ok = run_visual_score(data_root)
    metabolite_ok = run_metabolite(data_root)
    protein_ok = run_protein(data_root)
    rnaseq_ok = run_rnaseq(data_root)
    environment_ok = run_environment_response(data_root)
    fitness_ok = run_fitness(data_root)
    interaction_ok = run_gene_interaction(data_root)
    essentiality_ok = run_gene_essentiality(data_root)
    synthetic_pairs_ok = run_synthetic_pairs(data_root)
    segregant_ok = run_segregant_growth(data_root)
    natural_isolate_ok = run_natural_isolate_response(data_root)
    segregant_expression_ok = run_segregant_expression(data_root)
    pseudobulk_umi_ok = run_pseudobulk_umi_count(data_root)
    full_length_single_cell_ok = run_full_length_single_cell(data_root)
    single_cell_umi_ok = run_single_cell_umi_count(data_root)
    dropseq_ok = run_dropseq_expression(data_root)
    splitseq_ok = run_splitseq_expression(data_root)
    segregant_perturbation_ok = run_segregant_perturbation(data_root)
    titer_ok = run_product_titer(data_root)
    specific_productivity_ok = run_specific_productivity(data_root)
    bacterial_protein_ok = run_bacterial_protein_abundance(data_root)
    bacterial_metabolite_ok = run_bacterial_metabolite(data_root)
    bacterial_fold_change_ok = run_bacterial_protein_fold_change(data_root)
    graded_essentiality_ok = run_bacterial_graded_essentiality(data_root)
    phosphosite_ok = run_phosphosite_intensity(data_root)
    natural_isolate_panel_ok = run_natural_isolate(data_root)
    pooled_sort_seq_ok = run_pooled_sort_seq(data_root)
    mrna_turnover_ok = run_mrna_turnover(data_root)
    protein_fragment_complementation_ok = run_protein_fragment_complementation(
        data_root
    )
    protein_fluorescence_ok = run_protein_fluorescence(data_root)
    promoter_activity_ok = run_promoter_activity(data_root)
    morphology_assay_ok = run_morphology_assay(data_root)
    nucleosome_position_ok = run_nucleosome_position(data_root)
    mnase_nucleosome_ok = run_mnase_nucleosome(data_root)
    pooled_barcode_mpra_ok = run_pooled_barcode_mpra(data_root)
    object_morphology_ok = run_object_morphology(data_root)
    single_cell_normalized_ok = run_single_cell_normalized_expression(data_root)
    transcript_boundary_ok = run_transcript_boundary(data_root)
    return (
        expression_ok
        and expression_score_ok
        and expression_ratio_ok
        and environment_expression_ok
        and induction_ok
        and morphology_ok
        and morphology_ohnuki_ok
        and ohnuki_ok
        and visual_ok
        and metabolite_ok
        and protein_ok
        and rnaseq_ok
        and environment_ok
        and fitness_ok
        and interaction_ok
        and essentiality_ok
        and synthetic_pairs_ok
        and segregant_ok
        and natural_isolate_ok
        and segregant_expression_ok
        and pseudobulk_umi_ok
        and full_length_single_cell_ok
        and single_cell_umi_ok
        and dropseq_ok
        and splitseq_ok
        and segregant_perturbation_ok
        and titer_ok
        and specific_productivity_ok
        and bacterial_protein_ok
        and bacterial_metabolite_ok
        and bacterial_fold_change_ok
        and graded_essentiality_ok
        and phosphosite_ok
        and natural_isolate_panel_ok
        and pooled_sort_seq_ok
        and mrna_turnover_ok
        and protein_fragment_complementation_ok
        and protein_fluorescence_ok
        and promoter_activity_ok
        and morphology_assay_ok
        and nucleosome_position_ok
        and mnase_nucleosome_ok
        and pooled_barcode_mpra_ok
        and object_morphology_ok
        and single_cell_normalized_ok
        and transcript_boundary_ok
    )


def main() -> int:
    """Verify all abstract datasets; write reports; return a shell exit code."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    all_passed = run_all(data_root)
    print("=" * 60)
    print("ALL DATASETS PASS" if all_passed else "SOME DATASETS FAILED")
    return 0 if all_passed else 1


if __name__ == "__main__":
    import sys

    sys.exit(main())
