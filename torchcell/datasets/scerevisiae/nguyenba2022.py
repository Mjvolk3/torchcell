# torchcell/datasets/scerevisiae/nguyenba2022
# [[torchcell.datasets.scerevisiae.nguyenba2022]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/nguyenba2022
# Test file: tests/torchcell/datasets/scerevisiae/test_nguyenba2022.py
"""Nguyen Ba 2022 barcoded bulk QTL (BB-QTL): competitive fitness of 99,950 barcoded
BY x RM segregants in 18 liquid environments (eLife 11:e73983,
doi:10.7554/eLife.73983; citation key ``nguyenbaBarcodedBulkQTL2022``).

One record is one segregant in one environment: the released maximum-likelihood
relative fitness and its standard error. The release (Dryad
doi:10.5061/dryad.1rn8pk0vd, fetched through its Zenodo copy, record 6565864) holds 18
``pheno_data_<env>.txt.gz`` files of 99,950 rows each, 1,799,100 rows. 38,627 of them
print ``nan`` for both the fitness and the standard error: the README says "Missing
data from strains for which we could not infer fitness is coded as 'nan'", so those
rows carry no measurement and are counted, not stored. 1,799,100 - 38,627 = 1,760,473
records. Each file closes with a line ``Individuals with phenotypes: <n>``, and the
loader refuses a file whose count of finite rows differs from it.

GENOTYPE (``SegregantGenotype``). ``geno_data_<1..5>.txt.gz`` hold one row per strain:
``Number`` then the "inferred posterior probability of each strain in our panel having
the RM allele" at 41,594 SNPs (``SNP_list.txt``, positions on
S288C_reference_genome_R64-3-1_20210421). The same files are the reference panel of
N'Guessan 2025 (``nguessan2025.py``), and a strain is stored here exactly as it is
there: runs of constant called parent (P(RM) > 0.5 calls RM, parent 2) and constant
P(called parent) on the 0.05 grid, same cross label, same ``segregant_id`` (the
release's ``Number``), so the two datasets' mosaics of one strain are equal block for
block. Measured on the first 60 strains: 64 to 2,396 blocks, median 202. The marker
matrix pin of a record is the sha256 of the geno file its row was read from. Parents:
YAN696 (BY4741 background) on the S288C reference sequence, YAN695 (RM11-1a
background) on the Peter 2018 assembly ``AAA``, the same two pins Bloom 2019, Boocock
2025 and N'Guessan 2025 use. ``segregant_info.txt`` also gives each strain's library
location and its two barcodes; no schema field holds them, so they stay in the pinned
file, keyed by the ``Number`` every record carries.

PHENOTYPE (``EnvironmentResponsePhenotype``, ``MeasurementType.relative_fitness``,
``AssayType.pooled_competitive_growth_barcode``; the Hale 2024 pair, no schema change).
The pool was passaged 1:2^7 daily and sequenced at 7, 14, 28, 42 and 49 generations in
two replicate assays; one fitness per strain is fitted jointly to both replicates
("the fitness $y_{i}$ is constrained to be the same across replicates"), so the release
has one value per strain and environment, not one per replicate, and
``n_samples = 2``. The standard error is the inverse observed Fisher information
scaled by the overdispersion factor (Appendix 2), stored verbatim as
``UncertaintyType.standard_error``. Zero is the assay's reference lineage, whose
fitness the fit constrains to 0 ("the lineage with highest total read counts"), which
is the reference record's value. The files print 19 or more significant digits; the
stored value is the nearest float64.

ENVIRONMENT. Table 1 names every condition. The seven temperature conditions are YPD
at 23 to 37 C; every other assay is at 30 C ("All assays were conducted at 30 C,
except when stated otherwise"). SDS, copper(II) sulfate, ethanol, suloctidil,
guanidinium chloride and lithium acetate are ``SmallMoleculePerturbation``s on liquid
YPD, 4-nitroquinoline 1-oxide on the paper's SD. Raffinose and mannose are YP media
with the sugar replacing glucose. The paper prints no recipe for SD beyond "synthetic
defined medium, 2% glucose", for the ``ynb`` condition beyond "YNB, w/o AAs, w/
ammonium sulfate" and "yeast nitrogen base, 2% glucose", or for molasses beyond
"diluted to 20% (w/v) sugars"; each is a loader-local ``Media`` that states what the
paper states and nothing else (molasses joins no library medium, so its
``is_synthetic`` is a typed gap). Suloctidil, guanidinium chloride and lithium acetate
have no row in the compound identity table yet and carry its typed ``inchikey`` gap.
``duration_generations = 49``; the hours are not stated.

NOT LOADED: the QTL and epistasis model tables (SI files; derived analyses), the
reconstruction-strain competitions (figure source data), the BYref and RMref parental
reference lineages (phenotyped in every assay, absent from the Dryad files) and the raw
reads (PRJNA767876).

RAW MIRROR. ``$DATA_ROOT/torchcell-raw/nguyenbaBarcodedBulkQTL2022/dryad/``: the 26
Dryad files, fetched from Zenodo record 6565864 by
``torchcell.literature.retrieve.dryad_zenodo`` and recorded in ``manifest.json``. Each
is pinned below; ``download()`` refuses a manifest that records another digest.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import os.path as osp
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from torchcell.data import (
    ExperimentDataset,
    Organism,
    check_manifest_pin,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import YP, YPD_LIQUID, restated
from torchcell.datamodels.pydant import ModelStrict
from torchcell.datamodels.schema import (
    ArtifactRef,
    AssayType,
    ComponentDefinition,
    Compound,
    Concentration,
    ConcentrationUnit,
    Environment,
    EnvironmentPerturbationType,
    EnvironmentResponsePhenotype,
    Experiment,
    ExperimentReference,
    MeasurementType,
    Media,
    MediaComponent,
    MediaComponentRole,
    Publication,
    ReferenceGenome,
    SampleUnit,
    SegregantGenotype,
    SegregantGrowthExperiment,
    SegregantGrowthExperimentReference,
    SegregantParent,
    SmallMoleculePerturbation,
    Temperature,
    UncertaintyType,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.datasets.scerevisiae.bloom2019 import (
    PARENT_PETER_ID,
    Marker,
    ParentAssemblyRefs,
)
from torchcell.datasets.scerevisiae.boocock2025 import POSTERIOR_STEP
from torchcell.datasets.scerevisiae.nguessan2025 import (
    CHROMOSOME_TOKEN,
    CROSS,
    encode_reference_posterior,
    read_snp_markers,
    round_trip_error,
)
from torchcell.literature.manifest import Manifest
from torchcell.sequence import GeneSet
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
)
from torchcell.sequence.genome.scerevisiae import SCerevisiaeGenome
from torchcell.verification.report import Provenance
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #
CITATION_KEY = "nguyenbaBarcodedBulkQTL2022"
PAPER_DOI = "10.7554/eLife.73983"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
#: MinerU OCR of the eLife version of record, in the literature mirror.
PAPER_MD_SHA256 = "e17faf8d4647cb814e63c67d1f10d92a9263a28ab58f0bd3216541fd25aeb7f2"
DRYAD_DOI = "10.5061/dryad.1rn8pk0vd"
#: The Zenodo copy of the Dryad deposit the raw stage fetched the files from.
ZENODO_RECORD = 6565864
#: Mirror subdirectory the Dryad files sit in.
DRYAD_DIR = "dryad"

README_NAME = "README.txt"
SNP_LIST_NAME = "SNP_list.txt"
SEGREGANT_INFO_NAME = "segregant_info.txt"
GENO_NAMES = tuple(f"geno_data_{i}.txt.gz" for i in range(1, 6))

#: Table 1's condition names, in table order; ``pheno_data_<name>.txt.gz`` is the file.
CONDITION_NAMES = (
    "23C",
    "25C",
    "27C",
    "30C",
    "33C",
    "35C",
    "37C",
    "sds",
    "raff",
    "mann",
    "cu",
    "eth",
    "suloc",
    "4NQO",
    "ynb",
    "mol",
    "gu",
    "li",
)


def pheno_name(condition: str) -> str:
    """The released phenotype file of one condition."""
    return f"pheno_data_{condition}.txt.gz"


#: sha256 of every Dryad file, as the raw mirror's manifest records them (Zenodo
#: record 6565864, retrieved 2026-12-08). The one pin of each file.
RAW_SHA256: dict[str, str] = {
    README_NAME: "a4514d32d5fd3058130b05ce4172c10fd3ce20238810e52ab13bffd38ca5612f",
    SNP_LIST_NAME: "333550aa3a7eecd2c90b5550c36cc7f59257d878142a423fa24402724c3b59b6",
    SEGREGANT_INFO_NAME: "0d46317ec9e8c37ae903d1337699baeaacd7f2c8329812498474719dd9c765bc",
    "geno_data_1.txt.gz": "25dc87034c470d7c109b61c8a52897a1e854953909a416f34e89d3ff7a36a366",
    "geno_data_2.txt.gz": "7bdaf625a6e47eb589efd446ee2d8996d363a608a8463df347da1734b92fe3b1",
    "geno_data_3.txt.gz": "abbf698a5237a22e160484d5391e01ef717772442e4bcd03c00b0409eb5c7ac9",
    "geno_data_4.txt.gz": "b988f6018d0c4e1474538f2eeb76f8450ea3a1058a3ee644c7cd68fab2a42cb5",
    "geno_data_5.txt.gz": "e421e1c436f16a052c900ced457aa719db96928d62a5ffab1171a9809c7fa045",
    "pheno_data_23C.txt.gz": "de15ec3920c3c8b6c8169acf6b521b69674a956f927da31bfd5a0f329b5f472b",
    "pheno_data_25C.txt.gz": "4e502d42f558c2f0f4949e2e431ebd788f59fa30bcb670a97ef13ce513b6e234",
    "pheno_data_27C.txt.gz": "2fff6da9282870a429bf1be065bf9bf55a25ac48fb39b835b39eb3b099033c65",
    "pheno_data_30C.txt.gz": "edf8ff976dc5c0342cc36c83da8c1507adcdf59210b0426c10cb652b047fa3f7",
    "pheno_data_33C.txt.gz": "22315a86816ec9c106a3bb8fdfa56b4cf06959ffe7881f9f4bd1ea6d8fe8480a",
    "pheno_data_35C.txt.gz": "97b2371a599fd96988be5cbd4a050ffcb7d33f5e506908f96ef96882e160cf89",
    "pheno_data_37C.txt.gz": "817d3a80f4bf0b0e4cb6197448f7ca2239e3c0a0711fc6c5f32238d137efbbb5",
    "pheno_data_sds.txt.gz": "9c3f64489d2a43b5d5607473e6b05d2a9247ab50126fc14f348182521d1a25fb",
    "pheno_data_raff.txt.gz": "9b9f16ebc01deff61377cefc25523a10646f8393030518feb86751df6413a041",
    "pheno_data_mann.txt.gz": "685f7c6f916089462df6cf8c7a8e3ac4310a0f077161be8a241e2167d8acadf7",
    "pheno_data_cu.txt.gz": "aec75f108f989bad5d5058eae085920fbd8de1d44125616b170ac1f07038454d",
    "pheno_data_eth.txt.gz": "abb17828295d31886648b4d438928f718b51673ecc58ccb188a912622febbacf",
    "pheno_data_suloc.txt.gz": "49f556100ec2342c139990cd9b78bd818ed302bf04e6c690eee26db425ad12de",
    "pheno_data_4NQO.txt.gz": "b852dd17fcdf4cc799a5175d4ec256ea4f4a93f9b84e874b9e7922bb76dc7719",
    "pheno_data_ynb.txt.gz": "923c699ac9dc22c3d1d14d1d926e3c18aaa32c342dc04c97aa704dc5e7016b69",
    "pheno_data_mol.txt.gz": "0581d70d5433b06c0636b3d4df0578ea2c8000c927bc38a2ee8079ac99a2a558",
    "pheno_data_gu.txt.gz": "2eb6c00136ae440117209afefc6bf72fc9a907fe18a9992bb7fbfe4f1f00c0e4",
    "pheno_data_li.txt.gz": "348f7cec34645527dd0979e4eb65c688d1af9dfa06fe91bd011639eac86502d0",
}

# --------------------------------------------------------------------------- #
# Release sizes, counted on the pinned files (the G3 inventory,
# ``experiments/database/results/nguyenba2022_inventory.json``)
# --------------------------------------------------------------------------- #
#: Strains in ``segregant_info.txt`` and rows in every phenotype file.
N_SEGREGANTS = 99950
#: SNP rows of ``SNP_list.txt`` (41,610 rows less the 16 ``END`` rows), the number of
#: posteriors on every geno row.
N_MARKERS = 41594
#: Rows of each phenotype file with a finite fitness, which is the number its closing
#: ``Individuals with phenotypes`` line prints. The other rows print ``nan``.
EXPECTED_STORED: dict[str, int] = {
    "23C": 98329,
    "25C": 98430,
    "27C": 98389,
    "30C": 98390,
    "33C": 95754,
    "35C": 94549,
    "37C": 95574,
    "sds": 97959,
    "raff": 98172,
    "mann": 97989,
    "cu": 98224,
    "eth": 97937,
    "suloc": 98345,
    "4NQO": 99411,
    "ynb": 98456,
    "mol": 98609,
    "gu": 97862,
    "li": 98094,
}
#: 18 files of 99,950 rows.
RELEASED_ROWS = N_SEGREGANTS * len(CONDITION_NAMES)
#: Stored records: the rows with a released fitness.
EXPECTED_RECORDS = sum(EXPECTED_STORED.values())
#: Rows the release prints as ``nan`` (no fitness could be inferred): not stored.
NAN_ROWS = RELEASED_ROWS - EXPECTED_RECORDS

PHENO_HEADER = ("Number", "Fitness", "Std Error")
PHENO_TRAILER = "Individuals with phenotypes:"
SEGREGANT_INFO_COLUMNS = (
    "Number",
    "Index",
    "Batch",
    "Set",
    "Plate",
    "Well",
    "Barcode1",
    "Barcode2",
)

#: Chromosome names in karyotype order, as the markers carry them.
_CHROMOSOMES = tuple(CHROMOSOME_TOKEN.values())


# --------------------------------------------------------------------------- #
# Sourced values
# --------------------------------------------------------------------------- #
def _paper_sv(value: object, quote: str, *, note: str | None = None) -> SourcedValue:
    """A SourcedValue anchored to the mirrored Nguyen Ba 2022 ``paper.md``."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri="paper.md", citation_key=CITATION_KEY, sha256=PAPER_MD_SHA256
        ),
        quote=quote,
        note=note,
    )


def _readme_sv(value: object, quote: str, *, note: str | None = None) -> SourcedValue:
    """A SourcedValue anchored to the Dryad README in this key's raw mirror."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=f"{DRYAD_DIR}/{README_NAME}",
            citation_key=CITATION_KEY,
            sha256=RAW_SHA256[README_NAME],
        ),
        quote=quote,
        note=note,
    )


#: Table 1's row of every condition, verbatim (the OCR's degree and micro signs kept).
CONDITION_ROW: dict[str, str] = {
    "23C": "| 23 C | YPD, 23 °C | 112 | 185 |",
    "25C": "| 25 C | YPD, 25 °C | 134 | 189 |",
    "27C": "| 27 C | YPD, 27 °C | 149 | 255 |",
    "30C": "| 30 C | YPD, 30 °C | 159 | 247 |",
    "33C": "| 33 C | YPD, 33 °C | 147 | 216 |",
    "35C": "| 35 C | YPD, 35 °C | 117 | 250 |",
    "37C": "| 37 C | YPD, 37 °C | 128 | 265 |",
    "sds": "| sds | YPD, 0.005% (w/v) SDS | 175 | 263 |",
    "raff": "| raff | YP, 2% (w/v) raffinose | 167 | 221 |",
    "mann": "| mann | YP, 2% (w/v) mannose | 169 | 341 |",
    "cu": "| cu | YPD, 1 mM copper(II) sulfate | 143 | 225 |",
    "eth": "| eth | YPD, 5% (v/v) ethanol | 149 | 247 |",
    "suloc": "| suloc | YPD, 50 µM suloctidil | 173 | 314 |",
    "4NQO": "| 4NQO | SD, 0.05 µg/ml 4-nitroquinoline 1-oxide | 153 | 394 |",
    "ynb": "| ynb | YNB, w/o AAs, w/ ammonium sulfate | 145 | 303 |",
    "mol": "| mol | molasses, diluted to 20% (w/v) sugars | 111 | 235 |",
    "gu": "| gu | YPD, 6 mM guanidinium chloride | 185 | 277 |",
    "li": "| li | YPD, 20 mM lithium acetate | 83 | 42 |",
}

# Quotes are verbatim substrings of the MinerU ``paper.md`` (LaTeX markup kept; the
# OCR's non-breaking space written as \xa0).
SOURCED: dict[str, SourcedValue] = {
    **{
        f"condition_{name}": _paper_sv(name, row) for name, row in CONDITION_ROW.items()
    },
    "default_temperature_c": _paper_sv(
        30.0, "All assays were conducted at 30\xa0°C, except when stated otherwise."
    ),
    "ypd": _paper_sv(
        "1% yeast extract, 2% peptone, 2% glucose",
        "YPD: 1% yeast extract, 2% peptone, 2% glucose.",
    ),
    "yp": _paper_sv(
        "1% yeast extract, 2% peptone", "YP: 1% yeast extract, 2% peptone."
    ),
    "sd": _paper_sv(
        "synthetic defined medium, 2% glucose",
        "SD: synthetic defined medium, 2% glucose.",
        note="the only statement of the SD recipe in the paper; whether it carries "
        "amino acids is not stated",
    ),
    "ynb": _paper_sv(
        "yeast nitrogen base, 2% glucose", "YNB: yeast nitrogen base, 2% glucose."
    ),
    "media_classes": _paper_sv(
        "minimal, natural, and rich media",
        "including minimal, natural, and rich media with several carbon sources and a "
        "range of chemical and temperature stressors",
        note="the paper does not say which of the 18 conditions is the natural medium",
    ),
    "liquid_flasks": _paper_sv(
        "liquid",
        "passaging 781\xa0µL into 100\xa0mL fresh media in 500\xa0mL baffled flasks",
        note="liquid batch culture with daily 1:2^7 dilution; the baffled flask is the "
        "paper's only statement about aeration, read as aerobic",
    ),
    "n_replicates": _paper_sv(
        2,
        "We performed two replicates of each assay and sampled for 49 generations "
        "(seven timepoints).",
    ),
    "duration_generations": _paper_sv(
        49.0,
        "We performed two replicates of each assay and sampled for 49 generations "
        "(seven timepoints).",
    ),
    "sequenced_timepoints": _paper_sv(
        (7, 14, 28, 42, 49),
        "Only five timepoints (representing 7, 14, 28, 42, and 49 generations) were "
        "sequenced.",
    ),
    "fitness_definition": _paper_sv(
        "relative fitness",
        "This fitness is in turn defined as the average number of descendants an "
        "individual of that genotype will leave in each daily dilution minus the "
        "population average (which is by definition 1).",
    ),
    "fitness_shared_across_replicates": _paper_sv(
        "one fitness per strain, fitted to both replicates",
        "but the fitness $y_{i}$ is constrained to be the same across replicates.",
    ),
    "reference_lineage": _paper_sv(
        0.0,
        "we constrain $y_{\\mathrm{ref}} = 0$ to solve the system uniquely. In each "
        "assay, we assign the lineage with highest total read counts to be the "
        "reference lineage.",
    ),
    "standard_error": _paper_sv(
        "standard_error",
        "This is done by evaluating the negative Hessian at the maximum likelihood "
        "estimates (i.e. the observed Fisher information):",
    ),
    "standard_error_overdispersion": _paper_sv(
        "standard_error",
        "the standard errors need to be corrected for the overdispersion factor "
        "$(SE = \\sqrt{\\psi\\sigma_{i}^{2}})$",
    ),
    "n_lineages": _paper_sv(
        99950,
        "they are combined at equal frequency into a master pool containing all 99,950 "
        "lineages",
    ),
    "n_snps": _paper_sv(
        41594, "which differ at 41,594 single-nucleotide polymorphisms (SNPs)"
    ),
    "genotype_hmm": _paper_sv(
        "HMM posterior",
        "we developed a Hidden Markov Model (HMM) to infer the complete segregant "
        "genotypes from this data (see Appendix 1)",
    ),
    "parent_strains": _paper_sv(
        ("YAN696", "YAN695"),
        "The two parental strains used in this study, YAN696 and YAN695, are derived "
        "from the BY4741",
    ),
    "by_background": _paper_sv(
        "BY4741", "(S288C: MATa, his3Δ1, ura3Δ0, leu2Δ0, met17Δ0)"
    ),
    "by_landing_pad": _paper_sv(
        "YAN696",
        "A landing pad was introduced into this strain with CaURA3MX-NAT-pGAL1-Cre, "
        "yielding YAN696",
    ),
    "by_met17": _paper_sv(
        "MET17",
        "The BY4741 strain was first converted to methionine prototrophy by "
        "transforming the MET17 gene into Δmet17, generating YAN599.",
    ),
    "rm_spore": _paper_sv(
        "YAN515",
        "(YAN515: MATα, ura3Δ0, leu2Δ0, his3Δ1, AMN1(A1103T), ho::LwpTEF-NAT-tSynth7)",
    ),
    "rm_final": _paper_sv(
        "YAN695",
        "the G418 resistance marker was introduced between the Cre gene and the CaURA3 "
        "gene, yielding the final RM11-1a strain YAN695",
    ),
}

#: Quotes from the Dryad README (raw mirror): what each released file holds.
RELEASE_SOURCED: dict[str, SourcedValue] = {
    "geno_posterior": _readme_sv(
        "P(RM allele)",
        "Inferred posterior probability of each strain in our panel having the RM "
        "allele at each of the",
    ),
    "geno_row_key": _readme_sv(
        "Number",
        "of one strain. The first column contains the identifying number of that "
        "strain, as in the 'Number'",
    ),
    "snp_reference": _readme_sv(
        "S288C_reference_genome_R64-3-1_20210421",
        "on which this dataset is based is S288C_reference_genome_R64-3-1_20210421 by "
        "the Saccharomyces",
    ),
    "pheno_columns": _readme_sv(
        "fitness and standard error",
        "Each file contain the inferred fitness with its associated standard error for "
        "each strain in our panel",
    ),
    "pheno_environment": _readme_sv(
        "one environment per file",
        "in a given environment, identified in the file name. Missing data from "
        "strains for which we could",
    ),
    "nan_is_missing": _readme_sv("nan", "not infer fitness is coded as 'nan'."),
}

_PAPER_PROVENANCE = Provenance(
    source_uri="paper.md", citation_key=CITATION_KEY, sha256=PAPER_MD_SHA256
)
DURATION_HOURS_GAP = ProvenanceGap(
    field="duration_hours",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_PAPER_PROVENANCE,
    note="the Methods give the assay length in generations (49, seven daily "
    "timepoints at about seven generations per day) and no duration in hours",
)

N_SAMPLES = 2
DURATION_GENERATIONS = 49.0
DEFAULT_TEMPERATURE_C = 30.0

UNITS = (
    "maximum-likelihood relative fitness y_i of one barcode lineage in a pooled "
    "serial-dilution competition (Appendix 2): 'the average number of descendants an "
    "individual of that genotype will leave in each daily dilution minus the "
    "population average', fitted jointly to the barcode read counts of two replicate "
    "assays at 7, 14, 28, 42 and 49 generations, with the assay's reference lineage "
    "fixed at 0; the uncertainty is the released standard error (inverse observed "
    "Fisher information scaled by the overdispersion factor)"
)
UNITS_REFERENCE = (
    "the assay's reference lineage, whose fitness the fit constrains to 0 ('the "
    "lineage with highest total read counts'); every released fitness is relative to it"
)

CALL_METHOD = (
    "Nguyen Ba 2022's HMM genotype of the strain from low-coverage whole-genome "
    "sequencing: the inferred posterior probability of the RM allele at 41,594 SNPs "
    f"(Dryad doi:{DRYAD_DOI} geno_data_*.txt.gz, rows keyed by segregant_info.txt "
    "Number), encoded as runs of constant called parent (P(RM) > 0.5 calls RM) and "
    f"constant P(called parent) on a {POSTERIOR_STEP} grid; an exact 0.5 is written "
    "as parent 1 at 0.5. Block coordinates are the SNP positions as released "
    f"({SNP_LIST_NAME}), on the reference the Dryad README names: "
    "S288C_reference_genome_R64-3-1_20210421"
)

#: The parents' genotypes as the Strains section states them (the sentences are in
#: ``SOURCED``: ``by_background``, ``by_met17``, ``by_landing_pad``, ``rm_spore``,
#: ``rm_final``).
PARENT_BACKGROUND = {
    "YAN696": (
        "derived from BY4741 (S288C: MATa, his3Δ1, ura3Δ0, leu2Δ0, "
        "met17Δ0): converted to methionine prototrophy by transforming the MET17 "
        "gene into Δmet17; CAN1 replaced with the MATa mating type reporter "
        "pSTE2-SpHIS5; landing pad CaURA3MX-NAT-pGAL1-Cre"
    ),
    "YAN695": (
        "derived from RM11-1a through YAN515 (MATα, ura3Δ0, leu2Δ0, "
        "his3Δ1, AMN1(A1103T), ho::LwpTEF-NAT-tSynth7): the NAT marker swapped "
        "for the landing pad pGAL1-Cre-CaURA3MX, with the G418 resistance marker "
        "between the Cre gene and the CaURA3 gene"
    ),
}


# --------------------------------------------------------------------------- #
# Media and conditions
# --------------------------------------------------------------------------- #
_PCT_WV = ConcentrationUnit.percent_w_v


def _glucose(statement: SourcedValue) -> MediaComponent:
    """2% glucose as the Table 1 legend states it for SD and YNB."""
    return MediaComponent(
        compound=resolved_compound("D-glucose"),
        role=MediaComponentRole.carbon_source,
        concentration=Concentration(value=2.0, unit=_PCT_WV),
        provenance=[statement],
        note="the legend writes '2% glucose' with no basis; recorded as w/v, the basis "
        "Table 1 states for its other sugars",
    )


def _yp_sugar(sugar: str, condition: str) -> Media:
    """Liquid YP with 2% (w/v) of one sugar in place of glucose."""
    return Media(
        name=f"YP + 2% {sugar}, liquid",
        state="liquid",
        is_synthetic=False,
        base_medium="YP",
        components=[
            *YP.components,
            MediaComponent(
                compound=resolved_compound(sugar),
                role=MediaComponentRole.carbon_source,
                concentration=Concentration(value=2.0, unit=_PCT_WV),
                provenance=[SOURCED[f"condition_{condition}"]],
            ),
        ],
        provenance=[
            SOURCED["yp"],
            SOURCED[f"condition_{condition}"],
            SOURCED["liquid_flasks"],
        ],
    )


YPD_NGUYENBA2022: Media = restated(YPD_LIQUID, SOURCED["ypd"], SOURCED["liquid_flasks"])
"""Liquid YPD of the assays: library ``YPD_LIQUID`` (the same three ingredients at the
same percentages) plus the paper's own sentences. Same ``media_identity``."""

YP_RAFFINOSE_LIQUID: Media = _yp_sugar("raffinose", "raff")
YP_MANNOSE_LIQUID: Media = _yp_sugar("mannose", "mann")

SD_NGUYENBA2022: Media = Media(
    name="SD (synthetic defined medium, 2% glucose), liquid, Nguyen Ba 2022",
    state="liquid",
    is_synthetic=True,
    base_medium="SD",
    components=[_glucose(SOURCED["sd"])],
    provenance=[SOURCED["sd"], SOURCED["condition_4NQO"], SOURCED["liquid_flasks"]],
)
"""The paper's SD: only the glucose is stated, so only the glucose is a component.

Not the library ``SD`` object: that one states ammonium sulfate at 5 g/L and YNB at
1.7 g/L, which this paper does not print, and the paper lists a separate YNB medium, so
its SD may carry supplements the library's minimal SD does not."""

YNB_NGUYENBA2022: Media = Media(
    name="YNB w/o amino acids, with ammonium sulfate, 2% glucose, liquid, "
    "Nguyen Ba 2022",
    state="liquid",
    is_synthetic=True,
    base_medium="SD",
    components=[
        _glucose(SOURCED["ynb"]),
        MediaComponent(
            compound=resolved_compound("ammonium sulfate"),
            role=MediaComponentRole.nitrogen_source,
            provenance=[SOURCED["condition_ynb"]],
            note="amount not stated",
        ),
        MediaComponent(
            compound=Compound(name="yeast nitrogen base (w/o amino acids)"),
            role=MediaComponentRole.other,
            definition=ComponentDefinition.composition_deferred,
            provenance=[SOURCED["condition_ynb"], SOURCED["ynb"]],
            note="amount and supplier not stated",
        ),
    ],
    provenance=[SOURCED["ynb"], SOURCED["condition_ynb"], SOURCED["liquid_flasks"]],
)
"""The ``ynb`` condition: the three ingredients of the library's minimal ``SD`` (its
base), with only the glucose amount stated."""

MOLASSES_NGUYENBA2022: Media = Media(
    name="molasses, diluted to 20% (w/v) sugars",
    state="liquid",
    is_synthetic=None,
    components=[
        MediaComponent(
            compound=Compound(name="molasses"),
            role=MediaComponentRole.complex_ingredient,
            definition=ComponentDefinition.intrinsically_undefined,
            provenance=[SOURCED["condition_mol"]],
            note="diluted to 20% (w/v) sugars; the dilution is stated on the sugar "
            "content, so no concentration of molasses itself is recorded",
        )
    ],
    provenance=[SOURCED["condition_mol"], SOURCED["liquid_flasks"]],
    provenance_gaps=[
        ProvenanceGap(
            field="is_synthetic",
            reason=ProvenanceGapReason.not_reported_by_primary,
            looked_in=_PAPER_PROVENANCE,
            note="the paper names 'minimal, natural, and rich media' without saying "
            "which class molasses is, and prints no source, grade or recipe for it; "
            "no library medium matches, so it is stored as released",
        )
    ],
)
"""Molasses as Table 1 names it: a released label, joined to no library medium."""


class ConditionSpec(ModelStrict):
    """One Table 1 condition: its released file, medium, temperature and additions."""

    name: str
    file_name: str
    media: Media
    temperature_c: float
    perturbations: list[EnvironmentPerturbationType]


def _dose(
    label: str, value: float, unit: ConcentrationUnit, *, pubchem_cid: int | None = None
) -> SmallMoleculePerturbation:
    return SmallMoleculePerturbation(
        compound=resolved_compound(label, pubchem_cid=pubchem_cid),
        concentration=Concentration(value=value, unit=unit),
    )


def build_conditions() -> dict[str, ConditionSpec]:
    """The 18 conditions of Table 1, keyed by the name the release files carry.

    ``SDS`` is the table's label for the identity table's ``sodium dodecyl sulfate``
    row (CID 3423265) and ``copper(II) sulfate`` for its ``copper sulfate`` row (CID
    24462); the CID routes each label to that row. Suloctidil, guanidinium chloride and
    lithium acetate have no row and keep the resolver's typed ``inchikey`` gap.
    """
    ypd = YPD_NGUYENBA2022
    mm = ConcentrationUnit.millimolar
    layout: dict[str, tuple[Media, float, list[EnvironmentPerturbationType]]] = {
        "23C": (ypd, 23.0, []),
        "25C": (ypd, 25.0, []),
        "27C": (ypd, 27.0, []),
        "30C": (ypd, 30.0, []),
        "33C": (ypd, 33.0, []),
        "35C": (ypd, 35.0, []),
        "37C": (ypd, 37.0, []),
        "sds": (
            ypd,
            DEFAULT_TEMPERATURE_C,
            [_dose("SDS", 0.005, _PCT_WV, pubchem_cid=3423265)],
        ),
        "raff": (YP_RAFFINOSE_LIQUID, DEFAULT_TEMPERATURE_C, []),
        "mann": (YP_MANNOSE_LIQUID, DEFAULT_TEMPERATURE_C, []),
        "cu": (
            ypd,
            DEFAULT_TEMPERATURE_C,
            [_dose("copper(II) sulfate", 1.0, mm, pubchem_cid=24462)],
        ),
        "eth": (
            ypd,
            DEFAULT_TEMPERATURE_C,
            [_dose("ethanol", 5.0, ConcentrationUnit.percent_v_v)],
        ),
        "suloc": (
            ypd,
            DEFAULT_TEMPERATURE_C,
            [_dose("suloctidil", 50.0, ConcentrationUnit.micromolar)],
        ),
        "4NQO": (
            SD_NGUYENBA2022,
            DEFAULT_TEMPERATURE_C,
            [_dose("4-nitroquinoline 1-oxide", 0.05, ConcentrationUnit.ug_per_ml)],
        ),
        "ynb": (YNB_NGUYENBA2022, DEFAULT_TEMPERATURE_C, []),
        "mol": (MOLASSES_NGUYENBA2022, DEFAULT_TEMPERATURE_C, []),
        "gu": (ypd, DEFAULT_TEMPERATURE_C, [_dose("guanidinium chloride", 6.0, mm)]),
        "li": (ypd, DEFAULT_TEMPERATURE_C, [_dose("lithium acetate", 20.0, mm)]),
    }
    if tuple(layout) != CONDITION_NAMES:
        raise ValueError("the condition layout is not Table 1's 18 names in order")
    return {
        name: ConditionSpec(
            name=name,
            file_name=pheno_name(name),
            media=media,
            temperature_c=temperature,
            perturbations=perturbations,
        )
        for name, (media, temperature, perturbations) in layout.items()
    }


# --------------------------------------------------------------------------- #
# Release readers
# --------------------------------------------------------------------------- #
def read_segregant_numbers(path: str | Path) -> list[int]:
    """``segregant_info.txt``: every strain's ``Number``, in file order.

    Refuses another header or a ``Number`` that repeats: the phenotype and genotype
    files are keyed by it.
    """
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if tuple(table.columns) != SEGREGANT_INFO_COLUMNS:
        raise ValueError(
            f"{path}: header {tuple(table.columns)} is not the deposited "
            f"{SEGREGANT_INFO_COLUMNS}"
        )
    numbers = [int(n) for n in table["Number"]]
    if len(set(numbers)) != len(numbers):
        raise ValueError(f"{path}: a Number repeats")
    return numbers


class PhenotypeTable(ModelStrict):
    """One ``pheno_data_<env>.txt.gz``: per strain, the fitness and its standard error.

    ``fitness`` and ``std_error`` are float64 arrays aligned with ``numbers`` (NaN
    where the release prints ``nan``); ``n_with_phenotype`` is the count the file's
    closing line prints.
    """

    numbers: list[int]
    fitness: Any
    std_error: Any
    n_with_phenotype: int

    @property
    def measured(self) -> np.ndarray[Any, Any]:
        """Boolean mask of the rows that carry a released fitness."""
        return np.asarray(np.isfinite(self.fitness))


def read_phenotypes(path: str | Path) -> PhenotypeTable:
    """Read one phenotype file and check it against its own closing count.

    The layout: the header ``Number / Fitness / Std Error``, one tab-separated row per
    strain, then one line ``Individuals with phenotypes: <n>``. A row is either
    measured (both values finite, the standard error not negative) or missing (both
    ``nan``); anything else raises, and so does a count of measured rows other than
    the closing line's ``n``.
    """
    with gzip.open(path, "rt") as handle:
        lines = handle.read().splitlines()
    if tuple(lines[0].split("\t")) != PHENO_HEADER:
        raise ValueError(f"{path}: header {lines[0]!r} is not {PHENO_HEADER}")
    trailer = lines[-1]
    if not trailer.startswith(PHENO_TRAILER):
        raise ValueError(
            f"{path}: the last line {trailer!r} is not the phenotype count"
        )
    n_with_phenotype = int(trailer.removeprefix(PHENO_TRAILER).strip())
    numbers: list[int] = []
    fitness: list[float] = []
    std_error: list[float] = []
    for line in lines[1:-1]:
        fields = line.split("\t")
        if len(fields) != len(PHENO_HEADER):
            raise ValueError(f"{path}: row {line!r} does not have three fields")
        numbers.append(int(fields[0]))
        fitness.append(float(fields[1]))
        std_error.append(float(fields[2]))
    if len(set(numbers)) != len(numbers):
        raise ValueError(f"{path}: a Number repeats")
    fit = np.array(fitness, dtype=np.float64)
    err = np.array(std_error, dtype=np.float64)
    missing = np.isnan(fit)
    if not np.array_equal(missing, np.isnan(err)):
        raise ValueError(f"{path}: a row has one of fitness and standard error as nan")
    if not (np.isfinite(fit[~missing]).all() and np.isfinite(err[~missing]).all()):
        raise ValueError(f"{path}: a measured row holds an infinite value")
    if (err[~missing] < 0).any():
        raise ValueError(f"{path}: a negative standard error")
    if int((~missing).sum()) != n_with_phenotype:
        raise ValueError(
            f"{path}: {int((~missing).sum())} rows carry a fitness, but the file's "
            f"closing line counts {n_with_phenotype}"
        )
    return PhenotypeTable(
        numbers=numbers, fitness=fit, std_error=err, n_with_phenotype=n_with_phenotype
    )


POSTERIOR_TOLERANCE = 1e-6


def iter_genotype_rows(
    path: str | Path, n_markers: int
) -> Iterator[tuple[int, np.ndarray[Any, Any]]]:
    """Stream ``geno_data_*.txt.gz``: (``Number``, P(RM) per SNP in file column order).

    A row of the wrong length, a non-finite value or a value outside [0, 1] by more
    than ``POSTERIOR_TOLERANCE`` raises; the release prints float noise such as
    1.00000000001, stored as released.
    """
    with gzip.open(path, "rt") as handle:
        for line in handle:
            first, _, rest = line.partition("\t")
            number = int(float(first))
            values = np.array(rest.rstrip("\n").split("\t"), dtype=np.float64)
            if values.size != n_markers:
                raise ValueError(
                    f"{path}: strain {number} has {values.size} posteriors, "
                    f"expected {n_markers}"
                )
            if (
                not np.isfinite(values).all()
                or (values < -POSTERIOR_TOLERANCE).any()
                or (values > 1 + POSTERIOR_TOLERANCE).any()
            ):
                raise ValueError(
                    f"{path}: strain {number} holds a value outside [0, 1]"
                )
            yield number, values


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/nguyenbaBarcodedBulkQTL2022``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def raw_relpath(name: str) -> str:
    """Mirror-relative path of one Dryad file."""
    return f"{DRYAD_DIR}/{name}"


def load_manifest(data_root: str | None = None) -> Manifest:
    """Read the raw mirror's ``manifest.json``."""
    return Manifest.model_validate_json(
        (raw_mirror_dir(data_root) / "manifest.json").read_text()
    )


def manifest_sha256(manifest: Manifest, relpath: str) -> str:
    """The recorded sha256 of one mirror file."""
    for record in manifest.files:
        if record.path == relpath:
            return record.sha256
    raise KeyError(f"{relpath} is not in the raw-mirror manifest")


# --------------------------------------------------------------------------- #
# Parents
# --------------------------------------------------------------------------- #
def build_parents(
    assemblies: ParentAssemblyRefs,
) -> tuple[SegregantParent, SegregantParent]:
    """YAN696 (BY4741) on the S288C reference; YAN695 (RM11-1a) on assembly ``AAA``."""
    rm_id = PARENT_PETER_ID["RMx"]
    if rm_id is None or rm_id not in assemblies.index:
        raise RuntimeError(f"RM11-1a: Peter id {rm_id} is not in the member index")
    tarball = assemblies.tarball
    return (
        SegregantParent(
            name="YAN696",
            peter_strain_id=None,
            assembly_ref=assemblies.s288c,
            engineered_background=PARENT_BACKGROUND["YAN696"],
        ),
        SegregantParent(
            name="YAN695",
            peter_strain_id=rm_id,
            assembly_ref=ArtifactRef(
                tier=tarball.tier,
                key=tarball.key,
                path=tarball.path,
                member=assemblies.index[rm_id],
                sha256=tarball.sha256,
                bytes=tarball.bytes,
                media_type=tarball.media_type,
            ),
            engineered_background=PARENT_BACKGROUND["YAN695"],
        ),
    )


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@register_dataset
class SegregantFitnessNguyenBa2022Dataset(ExperimentDataset):
    """Nguyen Ba 2022: one record per (segregant, environment) with a released fitness.

    99,950 strains x 18 environments = 1,799,100 released rows, 1,760,473 stored; the
    other 38,627 rows print ``nan`` (no fitness could be inferred).
    """

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/nguyenba2022",
        io_workers: int = 0,
        genome: SCerevisiaeGenome | None = None,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """A genome is REQUIRED (the gene set is the genes the markers span)."""
        self.genome = genome
        self.conditions = build_conditions()
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return SegregantGrowthExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return SegregantGrowthExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The 26 Dryad files: README, SNP list, strain table, 5 geno, 18 pheno."""
        return list(RAW_SHA256)

    def download(self) -> None:
        """Symlink the mirror files into ``raw/``, each verified against its pin."""
        data_root = _data_root()
        manifest = load_manifest(data_root)
        os.makedirs(self.raw_dir, exist_ok=True)
        for name, pin in RAW_SHA256.items():
            relpath = raw_relpath(name)
            check_manifest_pin(relpath, manifest_sha256(manifest, relpath), pin)
            src = raw_mirror_dir(data_root) / relpath
            if not src.exists():
                raise RuntimeError(f"required raw artifact missing from mirror: {src}")
            link_verified(src, osp.join(self.raw_dir, name), pin)
        log.info("Nguyen Ba 2022 raw files linked into %s", self.raw_dir)

    # ---- environment / phenotype / reference ---------------------------------
    @staticmethod
    def environment_for(spec: ConditionSpec) -> Environment:
        """The condition's medium, temperature and additions; 49 generations."""
        return Environment(
            media=spec.media,
            temperature=Temperature(value=spec.temperature_c),
            perturbations=list(spec.perturbations),
            aerobicity="aerobic",
            duration_generations=DURATION_GENERATIONS,
            provenance_gaps=[DURATION_HOURS_GAP],
        )

    @staticmethod
    def phenotype_for(fitness: float, std_error: float) -> EnvironmentResponsePhenotype:
        """One strain's released fitness and standard error in one environment."""
        return EnvironmentResponsePhenotype(
            measurement_type=MeasurementType.relative_fitness,
            assay_type=AssayType.pooled_competitive_growth_barcode,
            environment_response=fitness,
            environment_response_uncertainty=std_error,
            environment_response_uncertainty_type=UncertaintyType.standard_error,
            n_samples=N_SAMPLES,
            sample_unit=SampleUnit.biological_replicate,
            units=UNITS,
        )

    def reference_for(
        self, environment: Environment
    ) -> SegregantGrowthExperimentReference:
        """0 = the assay's reference lineage; the environment is the assay's own."""
        return SegregantGrowthExperimentReference(
            dataset_name=self.name,
            genome_reference=ReferenceGenome(
                species="Saccharomyces cerevisiae",
                strain="S288C",
                ploidy="haploid",
                assembly_set=SGD_S288C_R64,
                assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
            ),
            environment_reference=environment,
            phenotype_reference=EnvironmentResponsePhenotype(
                measurement_type=MeasurementType.relative_fitness,
                assay_type=AssayType.pooled_competitive_growth_barcode,
                environment_response=0.0,
                units=UNITS_REFERENCE,
            ),
        )

    # ---- release ---------------------------------------------------------------
    def read_release(self) -> tuple[list[int], dict[str, PhenotypeTable]]:
        """The strain table and the 18 phenotype tables, checked against each other."""
        numbers = read_segregant_numbers(osp.join(self.raw_dir, SEGREGANT_INFO_NAME))
        if len(numbers) != N_SEGREGANTS:
            raise ValueError(
                f"{SEGREGANT_INFO_NAME} holds {len(numbers)} strains, expected "
                f"{N_SEGREGANTS}"
            )
        tables: dict[str, PhenotypeTable] = {}
        for name, spec in self.conditions.items():
            table = read_phenotypes(osp.join(self.raw_dir, spec.file_name))
            if table.numbers != numbers:
                raise ValueError(
                    f"{spec.file_name}: its Number column is not {SEGREGANT_INFO_NAME}'s"
                )
            if table.n_with_phenotype != EXPECTED_STORED[name]:
                raise ValueError(
                    f"{spec.file_name}: {table.n_with_phenotype} strains with a "
                    f"phenotype, expected {EXPECTED_STORED[name]}"
                )
            tables[name] = table
        return numbers, tables

    def _iter_genotypes(
        self,
        markers: list[Marker],
        order: list[int],
        parents: tuple[SegregantParent, SegregantParent],
    ) -> Iterator[tuple[int, SegregantGenotype]]:
        """Every strain's mosaic, in geno file order, each asserted to round-trip."""
        for geno_name in GENO_NAMES:
            path = osp.join(self.raw_dir, geno_name)
            for number, values in iter_genotype_rows(path, len(markers)):
                posterior = values[order]
                blocks = encode_reference_posterior(posterior, markers)
                parents_ok, error = round_trip_error(blocks, markers, posterior)
                if not parents_ok or error > POSTERIOR_STEP / 2 + 1e-9:
                    raise ValueError(f"strain {number}: posterior round trip failed")
                yield (
                    number,
                    SegregantGenotype(
                        cross=CROSS,
                        segregant_id=str(number),
                        parent_1=parents[0],
                        parent_2=parents[1],
                        blocks=blocks,
                        call_method=CALL_METHOD,
                        marker_matrix_sha256=RAW_SHA256[geno_name],
                    ),
                )

    # ---- build -----------------------------------------------------------------
    @post_process
    def process(self) -> None:
        """One record per strain and environment with a released fitness."""
        verify_raw_files(
            self.raw_dir, {name: RAW_SHA256[name] for name in self.raw_file_names}
        )
        os.makedirs(self.preprocess_dir, exist_ok=True)
        numbers, tables = self.read_release()
        row_of = {number: row for row, number in enumerate(numbers)}
        markers, order = read_snp_markers(osp.join(self.raw_dir, SNP_LIST_NAME))
        if len(markers) != N_MARKERS:
            raise ValueError(
                f"{SNP_LIST_NAME} holds {len(markers)} SNPs, expected {N_MARKERS}"
            )
        parents = build_parents(ParentAssemblyRefs.from_tier(_data_root()))
        environments = {
            name: self.environment_for(spec) for name, spec in self.conditions.items()
        }
        references = {
            name: self.reference_for(environment)
            for name, environment in environments.items()
        }
        publication = Publication(doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}")

        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        seen: set[int] = set()
        stored = dict.fromkeys(self.conditions, 0)
        index_rows: list[dict[str, Any]] = []
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for number, genotype in self._iter_genotypes(markers, order, parents):
                if number not in row_of:
                    raise ValueError(
                        f"geno strain {number} is not in {SEGREGANT_INFO_NAME}"
                    )
                if number in seen:
                    raise ValueError(f"geno strain {number} appears twice")
                seen.add(number)
                row = row_of[number]
                n_records = 0
                for name, table in tables.items():
                    fitness = float(table.fitness[row])
                    if np.isnan(fitness):
                        continue
                    experiment = SegregantGrowthExperiment(
                        dataset_name=self.name,
                        genotype=genotype,
                        environment=environments[name],
                        phenotype=self.phenotype_for(
                            fitness, float(table.std_error[row])
                        ),
                    )
                    txn.put(
                        f"{idx}".encode(),
                        self._intern_record(
                            experiment, references[name], publication, itxn
                        ),
                    )
                    idx += 1
                    n_records += 1
                    stored[name] += 1
                index_rows.append(
                    {
                        "segregant_id": str(number),
                        "n_blocks": genotype.n_blocks,
                        "n_records": n_records,
                    }
                )
        env.close()
        interned_env.close()
        missing = set(numbers) - seen
        if missing:
            raise ValueError(
                f"{len(missing)} strains of {SEGREGANT_INFO_NAME} have no genotype row "
                f"(first {sorted(missing)[:5]})"
            )
        if stored != EXPECTED_STORED or idx != EXPECTED_RECORDS:
            raise ValueError(
                f"wrote {idx} records {stored}, expected {EXPECTED_RECORDS} "
                f"{EXPECTED_STORED}"
            )
        pd.DataFrame(index_rows).to_csv(
            osp.join(self.preprocess_dir, "data.csv"), index=False
        )
        with open(osp.join(self.preprocess_dir, "counts.json"), "w") as handle:
            json.dump(
                {
                    "released_rows": len(numbers) * len(tables),
                    "stored_records": idx,
                    "nan_rows_not_stored": len(numbers) * len(tables) - idx,
                    "stored_by_condition": stored,
                },
                handle,
                indent=2,
            )
        log.info("Wrote %d Nguyen Ba 2022 records", idx)

    def _intern_record(
        self,
        experiment: Experiment,
        reference: ExperimentReference,
        publication: Publication,
        itxn: Any,
    ) -> bytes:
        """Also intern the genotype: one mosaic per strain, not one per environment."""
        import pickle

        rec: dict[str, Any] = {
            "experiment": experiment.model_dump(),
            "reference": reference.model_dump(),
            "publication": publication.model_dump(),
        }
        genotype = experiment.genotype
        hint = getattr(genotype, "segregant_id", "genotype")
        self._maybe_intern(rec["experiment"], "genotype", genotype, hint, itxn)
        self._maybe_intern(
            rec["experiment"],
            "environment",
            experiment.environment,
            experiment.environment.media.name,
            itxn,
        )
        self._maybe_intern(rec, "reference", reference, reference.dataset_name, itxn)
        self._maybe_intern(
            rec, "publication", publication, publication.doi or "publication", itxn
        )
        return pickle.dumps(rec)

    # ---- gene set --------------------------------------------------------------
    @staticmethod
    def extract_systematic_gene_names(genotype: dict[str, Any]) -> list[str]:
        """Not applicable: a mosaic genotype has no gene-keyed perturbations."""
        raise NotImplementedError(
            "a SegregantGenotype carries no gene perturbations; "
            "SegregantFitnessNguyenBa2022Dataset.compute_gene_set returns the S288C "
            "genes its markers span"
        )

    def compute_gene_set(self) -> GeneSet:
        """S288C genes overlapping the panel's marker span, per chromosome."""
        if self.genome is None:
            raise RuntimeError(
                "SegregantFitnessNguyenBa2022Dataset requires a genome for its gene set"
            )
        markers, _ = read_snp_markers(osp.join(self.raw_dir, SNP_LIST_NAME))
        spans: dict[str, tuple[int, int]] = {}
        for chrom in _CHROMOSOMES:
            positions = [m.position for m in markers if m.chromosome == chrom]
            if positions:
                spans[chrom] = (min(positions), max(positions))
        gene_set = GeneSet()
        db = self.genome.db
        for gene_id in self.genome.gene_set:
            feature = db[gene_id]
            span = spans.get(str(feature.chrom))
            if span is not None and feature.start <= span[1] and feature.end >= span[0]:
                gene_set.add(gene_id)
        if not gene_set:
            raise ValueError("no S288C gene overlaps the marker span")
        return gene_set

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing happens inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Records are assembled inside process()."""
        raise NotImplementedError(
            "SegregantFitnessNguyenBa2022Dataset builds its records in process()"
        )


def sourced_values() -> list[SourcedValue]:
    """Every quote of the paper the records rest on (``RELEASE_SOURCED`` holds the
    Dryad README's).
    """
    return list(SOURCED.values())


def verify_build(dataset_root: str, *, data_root: str | None = None) -> Any:
    """L0-L4 report for a built store (``segregant_barcode_fitness``)."""
    from torchcell.verification import runners
    from torchcell.verification.segregant_barcode_fitness import (
        verify_segregant_barcode_fitness_streaming,
    )

    root = data_root or _data_root()
    spec = runners.SEGREGANT_GROWTH_DATASETS["nguyenba2022"]
    genome = SCerevisiaeGenome(
        genome_root=osp.join(root, "data/sgd/genome"),
        go_root=osp.join(root, "data/go"),
        overwrite=False,
    )
    with open(osp.join(dataset_root, "preprocess", "gene_set.json")) as handle:
        gene_set = set(json.load(handle))
    parents = build_parents(ParentAssemblyRefs.from_tier(root))
    return verify_segregant_barcode_fitness_streaming(
        runners.stream_records(dataset_root),
        dataset_name="nguyenba2022",
        provenance=spec["provenance"],
        expected_count=spec["expected_count"],
        raw_dir=osp.join(dataset_root, "raw"),
        library_root=osp.join(root, "torchcell-library"),
        raw_root=osp.join(root, "torchcell-raw"),
        expected_parents=[parent.model_dump() for parent in parents],
        genome=genome,
        sgd_genes=runners._sgd_gene_set(root),
        gene_set=gene_set,
        sourced=sourced_values(),
        release_sourced=list(RELEASE_SOURCED.values()),
    )


def main() -> None:
    """Build/load the dataset for interactive debugging."""
    data_root = _data_root()
    genome = SCerevisiaeGenome(
        genome_root=osp.join(data_root, "data/sgd/genome"),
        go_root=osp.join(data_root, "data/go"),
        overwrite=False,
    )
    dataset = SegregantFitnessNguyenBa2022Dataset(
        root=osp.join(data_root, "data/torchcell/nguyenba2022"), genome=genome
    )
    print(f"len = {len(dataset)}")


if __name__ == "__main__":
    main()
