# torchcell/datasets/scerevisiae/jakobson2025.py
# [[torchcell.datasets.scerevisiae.jakobson2025]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/jakobson2025.py
"""Jakobson 2025: proteomes of the RM11 x YJM975 F6 haploid segregant panel.

Jakobson et al. 2025 (Science, doi 10.1126/science.adu3198) measured protein
abundance by scanning SWATH mass spectrometry in F6 haploid progeny of a cross between
the vineyard isolate RM11 and the clinical isolate YJM975, grown in minimal glucose
medium with uracil. This loader stores the DIA-NN protein-group matrix of the PRIDE
deposit PXD062635, one record per segregant run, on the haplotype mosaic the Zenodo
deposit 14933903 releases for that segregant.

Raw files (raw mirror ``$DATA_ROOT/torchcell-raw/<citation key>/``, each sha256
pinned here and checked against the mirror manifest):

- ``si/report.pg_matrix.tsv``: 2,856 protein groups x 1,269 runs (member of the PRIDE
  ``result_all-segregants.zip``). A cell is the DIA-NN protein-group quantity of one
  run; an empty cell is a protein group DIA-NN did not quantify in that run.
- ``si/metadata_all-segregants.tsv``: run -> plate, position, batch and strain.
- ``data/phasedGenotype.mat``: 1,152 F6 strains x 12,054 markers, coded 1 (RM allele),
  -1 (YJM allele) and 0 (missing); row ``n`` is strain ``F6_haploid_<n>``.
- ``data/variantInfoStructure.csv``: chromosome and position of each marker column.

The coding of the genotype matrix is not written in the paper; it is sourced from the
authors' analysis code (the GitHub repository the Data and code availability section
names), three files of which are mirrored under ``code/`` and quoted in ``SOURCED``.

What one record is: one mass-spectrometry run of one F6 segregant. The value map is
keyed by the released ``Protein.Group`` string (UniProt accessions, ``;`` joined for
a group of several), verbatim; the ``Genes`` and ``Protein.Names`` annotations of
each group are written to ``preprocess/protein_groups.csv``. An empty cell is a
per-key gap on the record, never a zero.

This matrix is NOT the paper's filtered and plate-median adjusted table (1,225
proteins x 1,042 samples, data S2): data S1 to S6 sit behind the publisher's download
page and are not in the mirror. The DIA-NN matrix is the deposit's own output, before
the paper's sample and precursor filters.

Released runs that are not stored (``HeldOutReason``; every run and every cell is
counted in ``preprocess/ledger.json``, and ``RELEASE`` pins the counts):

- quality-control pool injections and blank wells carry no strain;
- the RM11 and YJM975 parental replicates and the 22 SGRP wild isolates are haploid
  uracil-auxotroph derivatives whose construction is stated in table S2 and data S1,
  which are not in the mirror; the RM11 replicates supply the reference phenotype
  (their per-protein-group mean, with n and the standard error of the mean);
- an F6 run whose strain has no called marker, or no quantified protein group.

The marker table lists 113 coordinates twice (two variant rows of one multi-allelic
site). In 51 measured strains the two markers of such a coordinate are called to
different parents; those calls are stored on ``SegregantGenotype.site_conflict_blocks``
(one entry per marker) and every other called marker is run-length encoded in
``blocks``, so each released call is on the record.

The genome is not consulted: marker positions are the release's, protein groups are
the release's, and nothing is resolved against an annotation.
"""

from __future__ import annotations

import json
import logging
import math
import os
import os.path as osp
import re
import statistics
from collections.abc import Iterator, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from torchcell.data import (
    ExperimentDataset,
    Organism,
    check_manifest_pin,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.pydant import ModelStrict
from torchcell.datamodels.schema import (
    ArtifactRef,
    ComponentDefinition,
    Compound,
    Concentration,
    ConcentrationUnit,
    Environment,
    Experiment,
    ExperimentReference,
    HaplotypeBlock,
    Media,
    MediaComponent,
    MediaComponentRole,
    ProteinAbundancePhenotype,
    Publication,
    ReferenceGenome,
    SegregantGenotype,
    SegregantParent,
    SegregantProteinAbundanceExperiment,
    SegregantProteinAbundanceExperimentReference,
    Temperature,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.datasets.scerevisiae.bloom2019 import ParentAssemblyRefs
from torchcell.datasets.scerevisiae.hale2024 import (
    CHROMOSOMES,
    CalledMarkers,
    encode_blocks,
    expand_blocks,
)
from torchcell.literature.manifest import Manifest
from torchcell.sequence import GeneSet
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
)
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
)
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #
CITATION_KEY = "jakobsonGenometoproteomeMapReveals2025"
PAPER_DOI = "10.1126/science.adu3198"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "28453625f83ffe9d3dc409cf1f10d0cba26b767a5e5f858aa4d88e63e58dca0c"
PRIDE_ACCESSION = "PXD062635"
ZENODO_RECORD = "https://zenodo.org/records/14933903"
CODE_REPOSITORY = "https://github.com/cjakobson/pqtl-mapping"
CODE_COMMIT = "aa82e3ab5ba62a737c5ce18c0076b3a8bd33bfd5"


class ReleasedFile(ModelStrict):
    """One mirrored file: its path under the key folder, pinned sha256 and role."""

    name: str
    relpath: str
    sha256: str
    role: str


PG_MATRIX_FILE = "report.pg_matrix.tsv"
METADATA_FILE = "metadata_all-segregants.tsv"
GENOTYPE_FILE = "phasedGenotype.mat"
VARIANT_FILE = "variantInfoStructure.csv"
PG_MATRIX_SHA256 = "8ea16067c79329a8d178cc06ca382445548b9af3b78f2bf4b55decddbe46c1b2"
METADATA_SHA256 = "000c7f08350a0e4ce18c127f2b6bdcabe7b426ffb7ad997f9a4f24cd53ab036c"
GENOTYPE_SHA256 = "fd9d70c10f46d8d168e2e570ef05129af7be0c2a85214b46dc30b023ebc2f6e1"
VARIANT_SHA256 = "a69e767fb969d88add2ee1f6bd2a4439d3265ddfdfe4195511edf41d98f7d548"

#: The four files ``process()`` reads.
RELEASED_FILES: dict[str, ReleasedFile] = {
    PG_MATRIX_FILE: ReleasedFile(
        name=PG_MATRIX_FILE,
        relpath=f"si/{PG_MATRIX_FILE}",
        sha256=PG_MATRIX_SHA256,
        role="PRIDE PXD062635: DIA-NN protein-group x run matrix",
    ),
    METADATA_FILE: ReleasedFile(
        name=METADATA_FILE,
        relpath=f"si/{METADATA_FILE}",
        sha256=METADATA_SHA256,
        role="PRIDE PXD062635: run -> plate, position, batch, strain",
    ),
    GENOTYPE_FILE: ReleasedFile(
        name=GENOTYPE_FILE,
        relpath=f"data/{GENOTYPE_FILE}",
        sha256=GENOTYPE_SHA256,
        role="Zenodo 14933903: F6 strain x marker phased genotype matrix",
    ),
    VARIANT_FILE: ReleasedFile(
        name=VARIANT_FILE,
        relpath=f"data/{VARIANT_FILE}",
        sha256=VARIANT_SHA256,
        role="Zenodo 14933903: chromosome and position of each marker column",
    ),
}

#: The authors' analysis code the genotype coding is quoted from (not read by
#: ``process()``; each is a quote source of ``SOURCED``).
CODE_FILES: dict[str, ReleasedFile] = {
    "plot_locus_effect.m": ReleasedFile(
        name="plot_locus_effect.m",
        relpath="code/plot_locus_effect.m",
        sha256="384285db42104612f8fdd63f9f8bbd92fad5fe59da0973b5ddae77ebcb82f177",
        role="plotting/plot/plot_locus_effect.m: which code is which parent",
    ),
    "parse_od.m": ReleasedFile(
        name="parse_od.m",
        relpath="code/parse_od.m",
        sha256="738835c94fbf680531bf2870db13752c51322efab653722dc1ed86069fbbcf5a",
        role="plotting/parse/parse_od.m: F6_haploid_<n> indexes the F6 arrays",
    ),
    "linear_mixed_model_pqtl_od.m": ReleasedFile(
        name="linear_mixed_model_pqtl_od.m",
        relpath="code/linear_mixed_model_pqtl_od.m",
        sha256="9d41f6ae91905a51dcec670ab81c0a8dbe5c560ef667b06b535e8179feb86791",
        role="mapping/linear_mixed_model_pqtl_od.m: 0 is a missing genotype",
    ),
}


def _paper_sv(value: object, quote: str, *, note: str | None = None) -> SourcedValue:
    """A SourcedValue anchored to the mirrored Jakobson 2025 ``paper.md``."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=PAPER_MD, citation_key=CITATION_KEY, sha256=PAPER_MD_SHA256
        ),
        quote=quote,
        note=note,
    )


def _code_sv(
    value: object, name: str, quote: str, *, note: str | None = None
) -> SourcedValue:
    """A SourcedValue anchored to a line of the authors' mirrored analysis code."""
    code = CODE_FILES[name]
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=code.relpath,
            citation_key=CITATION_KEY,
            sha256=code.sha256,
            method=f"line of {code.role.split(':')[0]} at commit {CODE_COMMIT} of "
            f"{CODE_REPOSITORY}",
        ),
        quote=quote,
        note=note,
    )


MEDIUM_QUOTE = "yeast were propagated in minimal glucose medium with uracil (20 g/liter glucose; $6 . 7 { \\mathrm { g } } /$ /liter yeast nitrogen base; 20 mg/liter uracil;"
GROWTH_QUOTE = "Plates were sealed with a Breathe Easier sealing membrane (Sigma Aldrich) and incubated on four shakers (Heidolph Titramax 1000, $7 5 0 ~ \\mathrm { r p m }$ , $3 0 ^ { \\circ } \\mathrm { C }$ , 8 hours)."
CROSS_QUOTE = "progeny from a cross between RM11 and YJM975 were arrayed from single-colony isolates and subjected to whole-genome sequencing."
SELECTION_QUOTE = "strains from the original panel that were auxotrophic only for uracil (leucine auxotrophy also segregates)."
PARENTS_QUOTE = "we included at least three biological replicates of the RM11 (YDJ6649) and YJM975 (YDJ6635) haploid parental isolates in each 96-well plate of our measurement campaign."
SGRP_QUOTE = "Also included were representative haploid wild isolates (22 strains in up to $n = 6$ replicates) from throughout the world, as cataloged in the SGRP collection (26)."
LAYOUT_QUOTE = "The plate layouts and strain identifiers for the proteomics campaign can be found in data S1. A table of other yeast strains used in this study can be found in table\xa0S2."
ACQUISITION_QUOTE = "recorded by mass spectrometry using scanning SWATH (22) on an Agilent Infinity II HPLC combined with a SCIEX 6600 TripleTOF platform"
DIANN_QUOTE = "Mass spectrometry data were processed using an experimentally derived gas-phase fractionation spectral library using the DIA-NN software (25) (version 1.8)"
EXCLUSION_QUOTE = "Blanks and poorly growing samples (Z-scored $\\mathrm { O D } _ { 6 0 0 } < - 2 . 5 )$ were excluded"
DEPOSIT_QUOTE = "All mass spectrometry proteomics data have been deposited to the ProteomeXchange Consortium through the PRIDE $( 7 7 )$ partner repository with the dataset identifier PXD062635."
CODE_QUOTE = "Custom genetic mapping and protein structure analysis code is also available on GitHub (https://github.com/cjakobson/pqtl-mapping)."
GENOTYPED_QUOTE = "S. cerevisiae strains for genetic mapping were generated and genotyped previously (21)."
QC_QUOTE = "a quality control sample consisting of a pool of all samples was injected"
RM_ALLELE_QUOTE = "qtl_genotype{1,1}=find(phasedGenotype(:,qtl_to_use)==1);"
YJM_ALLELE_QUOTE = "qtl_genotype{2,1}=find(phasedGenotype(:,qtl_to_use)==-1);"
ALLELE_LABEL_QUOTE = "xticklabels({'RM','YJM','RM allele','YJM allele'})"
MISSING_CALL_QUOTE = "vNoGenotype=sum(genotypes==0,2)==nCols;"
F6_INDEX_QUOTE = "f6_od(strain_idx)=strain_od;"

SOURCED: dict[str, SourcedValue] = {
    "medium": _paper_sv(
        "minimal glucose medium with uracil: 20 g/L glucose, 6.7 g/L yeast nitrogen "
        "base, 20 mg/L uracil",
        MEDIUM_QUOTE,
    ),
    "growth": _paper_sv(
        "96-deep-well plate under a gas-permeable membrane, 750 rpm, 30 C, 8 hours",
        GROWTH_QUOTE,
    ),
    "temperature": _paper_sv(30.0, GROWTH_QUOTE),
    "duration_hours": _paper_sv(8.0, GROWTH_QUOTE),
    "cross": _paper_sv("RM11 x YJM975, F6 haploid progeny", CROSS_QUOTE),
    "genotyped_previously": _paper_sv(
        "the panel and its genotypes come from the paper's reference 21",
        GENOTYPED_QUOTE,
        note="the variant-calling and phasing method and the reference the marker "
        "positions are written against are deferred to reference 21, which is not in "
        "the mirror",
    ),
    "selection": _paper_sv(
        "the proteomics panel is the uracil-auxotroph subset of the F6 panel",
        SELECTION_QUOTE,
    ),
    "parents": _paper_sv(
        "RM11 (YDJ6649) and YJM975 (YDJ6635) haploid parental isolates", PARENTS_QUOTE
    ),
    "wild_isolates": _paper_sv("22 haploid SGRP wild isolates", SGRP_QUOTE),
    "strain_tables": _paper_sv(
        "plate layouts and strain identifiers are in data S1, strains in table S2",
        LAYOUT_QUOTE,
        note="neither data S1 nor table S2 is in the mirror (publisher download page)",
    ),
    "quality_control": _paper_sv("a QC injection is a pool of all samples", QC_QUOTE),
    "acquisition": _paper_sv(
        "scanning SWATH on a SCIEX 6600 TripleTOF", ACQUISITION_QUOTE
    ),
    "quantification": _paper_sv("DIA-NN version 1.8", DIANN_QUOTE),
    "paper_exclusions": _paper_sv(
        "the paper's analysis excludes blanks and poorly growing samples; the "
        "deposited matrix carries them",
        EXCLUSION_QUOTE,
    ),
    "deposit": _paper_sv(PRIDE_ACCESSION, DEPOSIT_QUOTE),
    "code": _paper_sv(CODE_REPOSITORY, CODE_QUOTE),
    "rm_allele_code": _code_sv(1, "plot_locus_effect.m", RM_ALLELE_QUOTE),
    "yjm_allele_code": _code_sv(-1, "plot_locus_effect.m", YJM_ALLELE_QUOTE),
    "allele_labels": _code_sv(
        "box 3 (genotype 1) is the RM allele, box 4 (genotype -1) the YJM allele",
        "plot_locus_effect.m",
        ALLELE_LABEL_QUOTE,
        note="the boxes are plotted in the order [RM parent, YJM parent, "
        "qtl_genotype{1}, qtl_genotype{2}]",
    ),
    "missing_call_code": _code_sv(
        0, "linear_mixed_model_pqtl_od.m", MISSING_CALL_QUOTE
    ),
    "f6_index": _code_sv(
        "the number in F6_haploid_<n> is the 1-based index of the F6 arrays",
        "parse_od.m",
        F6_INDEX_QUOTE,
        note="strain_idx is the third '_' field of the strain name; f6od.mat (1 x "
        "1152) equals the metadata workbook's OD600 at exactly these indexes, and "
        "phasedGenotype.mat rows are aligned with f6od in the mapping code",
    ),
}

# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
_DOSE_NOTE = "dose from the minimal glucose medium recipe quoted on the medium"


def jakobson_medium() -> Media:
    """Minimal glucose medium with uracil, each component at its stated dose."""
    return Media(
        name="minimal glucose medium with uracil (Jakobson 2025), liquid",
        state="liquid",
        is_synthetic=True,
        base_medium="SM",
        components=[
            MediaComponent(
                compound=Compound(name="yeast nitrogen base"),
                role=MediaComponentRole.other,
                concentration=Concentration(value=6.7, unit=ConcentrationUnit.g_per_l),
                definition=ComponentDefinition.composition_deferred,
                provenance=[SOURCED["medium"]],
                note="the recipe names 'yeast nitrogen base' with no product or "
                "formulation; " + _DOSE_NOTE,
            ),
            MediaComponent(
                compound=resolved_compound("D-glucose"),
                role=MediaComponentRole.carbon_source,
                concentration=Concentration(value=20.0, unit=ConcentrationUnit.g_per_l),
                provenance=[SOURCED["medium"]],
                note="glucose recorded as D-glucose; " + _DOSE_NOTE,
            ),
            MediaComponent(
                compound=resolved_compound("uracil"),
                role=MediaComponentRole.nucleobase,
                concentration=Concentration(
                    value=20.0, unit=ConcentrationUnit.ug_per_ml
                ),
                provenance=[SOURCED["medium"]],
                note="'20 mg/liter uracil', written in the equal unit ug/mL; "
                + _DOSE_NOTE,
            ),
        ],
        provenance=[SOURCED["medium"], SOURCED["growth"]],
    )


def jakobson_environment() -> Environment:
    """The 8 hour deep-well culture at 30 C under a gas-permeable membrane."""
    return Environment(
        media=jakobson_medium(),
        temperature=Temperature(value=SOURCED["temperature"].value),
        duration_hours=SOURCED["duration_hours"].value,
        aerobicity="aerobic",
    )


# --------------------------------------------------------------------------- #
# Runs
# --------------------------------------------------------------------------- #
class RunKind(StrEnum):
    """What the released ``strain`` label of a run names."""

    segregant = "segregant"
    quality_control_pool = "quality_control_pool"
    blank = "blank"
    parental_isolate = "parental_isolate"
    wild_isolate = "wild_isolate"


SEGREGANT_PREFIX = "F6_haploid_"
_QC_LABEL = re.compile(r"1kSegregants\.MSbatch\d+_P00_QC\.\d+")
_ISOLATE_LABEL = re.compile(r"(?P<isolate>.+)_\.(?P<ydj>YDJ\d+)\._\d+_[A-H]_\d+")
PARENT_STRAIN_ID = {"RM11": "YDJ6649", "YJM975": "YDJ6635"}


def run_kind(strain: str) -> RunKind:
    """Classify a released strain label; a label of no known shape raises."""
    if re.fullmatch(rf"{SEGREGANT_PREFIX}\d+", strain):
        return RunKind.segregant
    if _QC_LABEL.fullmatch(strain):
        return RunKind.quality_control_pool
    if re.fullmatch(r"BLANK_\d+_[A-H]_\d+", strain):
        return RunKind.blank
    match = _ISOLATE_LABEL.fullmatch(strain)
    if match is None:
        raise ValueError(f"strain label {strain!r} has no known shape")
    isolate = match.group("isolate")
    if isolate in PARENT_STRAIN_ID:
        if match.group("ydj") != PARENT_STRAIN_ID[isolate]:
            raise ValueError(f"{strain!r}: parent {isolate} under another YDJ id")
        return RunKind.parental_isolate
    return RunKind.wild_isolate


def isolate_name(strain: str) -> str:
    """The isolate part of a parental or wild isolate label (``RM11``, ``Y55``)."""
    match = _ISOLATE_LABEL.fullmatch(strain)
    if match is None:
        raise ValueError(f"{strain!r} is not an isolate label")
    return match.group("isolate")


def segregant_index(strain: str) -> int:
    """The 1-based F6 index of ``F6_haploid_<n>``."""
    if run_kind(strain) is not RunKind.segregant:
        raise ValueError(f"{strain!r} is not an F6 segregant label")
    return int(strain[len(SEGREGANT_PREFIX) :])


class Run(ModelStrict):
    """One row of the PRIDE metadata table."""

    run: str
    plate: str
    position: str
    batch: str
    strain: str

    @property
    def kind(self) -> RunKind:
        """What the strain label names."""
        return run_kind(self.strain)


METADATA_COLUMNS = (
    "Species",
    "Tissue",
    "Instrument information",
    "Run",
    "plate.sample",
    "position.sample",
    "project.name.batch",
    "strain",
)


def read_metadata(path: str | Path) -> list[Run]:
    """The runs in file order; a repeated run or strain label raises."""
    frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if tuple(frame.columns) != METADATA_COLUMNS:
        raise ValueError(f"{path}: columns are {list(frame.columns)}")
    runs = [
        Run(
            run=row["Run"],
            plate=row["plate.sample"],
            position=row["position.sample"],
            batch=row["project.name.batch"],
            strain=row["strain"],
        )
        for row in frame.to_dict("records")
    ]
    for label, values in (
        ("Run", [r.run for r in runs]),
        ("strain", [r.strain for r in runs]),
    ):
        if len(set(values)) != len(values):
            raise ValueError(f"{path}: a {label} repeats")
    return runs


# --------------------------------------------------------------------------- #
# The protein-group matrix
# --------------------------------------------------------------------------- #
PG_ID_COLUMNS = (
    "Protein.Group",
    "Protein.Ids",
    "Protein.Names",
    "Genes",
    "First.Protein.Description",
)
RUN_COLUMN_SUFFIX = ".dia"


class ProteinGroupMatrix(BaseModel):
    """``report.pg_matrix.tsv``: annotations and a groups x runs float array.

    ``values[i, j]`` is protein group ``i`` in run ``j``; ``nan`` is an empty cell.
    A numpy array is held as is (3.6 million cells), so this is not a ``ModelStrict``.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    protein_groups: list[str]
    protein_ids: list[str]
    protein_names: list[str]
    genes: list[str]
    runs: list[str]
    values: np.ndarray[Any, np.dtype[np.float64]]

    def column(self, j: int) -> list[float | None]:
        """Run ``j``'s cells in protein-group order (None for an empty cell)."""
        return [None if math.isnan(v) else float(v) for v in self.values[:, j]]

    def n_measured(self) -> int:
        """Cells that carry a number."""
        return int(np.count_nonzero(~np.isnan(self.values)))


def read_pg_matrix(path: str | Path) -> ProteinGroupMatrix:
    """Read the matrix; run columns are named by the acquisition file's basename."""
    frame = pd.read_csv(path, sep="\t", dtype={c: str for c in PG_ID_COLUMNS})
    if tuple(frame.columns[: len(PG_ID_COLUMNS)]) != PG_ID_COLUMNS:
        raise ValueError(f"{path}: first columns are {list(frame.columns[:5])}")
    run_columns = list(frame.columns[len(PG_ID_COLUMNS) :])
    runs: list[str] = []
    for column in run_columns:
        if not column.endswith(RUN_COLUMN_SUFFIX):
            raise ValueError(f"{path}: run column {column!r} is not a .dia path")
        runs.append(column.rsplit("/", 1)[-1][: -len(RUN_COLUMN_SUFFIX)])
    groups = frame["Protein.Group"].tolist()
    if len(set(groups)) != len(groups) or frame["Protein.Group"].isna().any():
        raise ValueError(f"{path}: a Protein.Group is empty or repeats")
    values = frame[run_columns].to_numpy(dtype=np.float64)
    if np.isinf(values).any() or (values[~np.isnan(values)] <= 0).any():
        raise ValueError(f"{path}: a quantity is not a positive finite number")
    return ProteinGroupMatrix(
        protein_groups=groups,
        protein_ids=frame["Protein.Ids"].fillna("").tolist(),
        protein_names=frame["Protein.Names"].fillna("").tolist(),
        genes=frame["Genes"].fillna("").tolist(),
        runs=runs,
        values=values,
    )


# --------------------------------------------------------------------------- #
# Genotype
# --------------------------------------------------------------------------- #
RM_PARENT = "RM11"
YJM_PARENT = "YJM975"
CROSS = f"{RM_PARENT} x {YJM_PARENT}"
#: Released code -> the 0/1 call of ``CalledMarkers`` (0 = parent 1, 1 = parent 2).
CALL_OF_CODE = {1: 0, -1: 1}
MISSING_CODE = 0
#: Peter 2018 standardized names of the two parents in the 1,011-genome panel.
PARENT_PETER_ID = {RM_PARENT: "AAA", YJM_PARENT: "YBA"}
PARENT_BACKGROUND = {
    RM_PARENT: "RM11 (YDJ6649), haploid parental isolate, auxotrophic only for uracil",
    YJM_PARENT: "YJM975 (YDJ6635), haploid parental isolate, auxotrophic only for "
    "uracil",
}
CALL_METHOD = (
    "phased genotype matrix of the F6 panel released as phasedGenotype.mat (Zenodo "
    "14933903): 1 = RM allele, -1 = YJM allele, 0 = missing, as the authors' code "
    "reads it (plot_locus_effect.m, linear_mixed_model_pqtl_od.m); marker "
    "chromosome and position from variantInfoStructure.csv; whole-genome sequencing, "
    "variant calling and phasing are deferred by the paper to its reference 21; "
    "missing markers are uncalled and lie in no block"
)


class GenotypeRelease(BaseModel):
    """The marker coordinates and the strains x markers code array (1, -1, 0)."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    chromosomes: list[str]
    positions: list[int]
    codes: np.ndarray[Any, np.dtype[np.int16]]

    @property
    def n_strains(self) -> int:
        """Rows of the matrix: F6 strain indexes 1..n."""
        return int(self.codes.shape[0])

    def called_markers(self, index: int) -> CalledMarkers:
        """F6 strain ``index``'s called markers in genome order (missing skipped)."""
        if not 1 <= index <= self.n_strains:
            raise ValueError(f"F6 index {index} is outside 1..{self.n_strains}")
        row = self.codes[index - 1]
        keep = np.flatnonzero(row != MISSING_CODE)
        return CalledMarkers(
            chromosomes=[self.chromosomes[i] for i in keep],
            positions=[self.positions[i] for i in keep],
            calls=[CALL_OF_CODE[int(row[i])] for i in keep],
        )


VARIANT_COLUMNS = ["index", "chr", "pos"]


def read_genotypes(mat_path: str | Path, variant_path: str | Path) -> GenotypeRelease:
    """Read the code matrix and its marker coordinates and check they agree.

    Marker ``index`` must count 1..n in file order, chromosomes must be contiguous and
    ascending, and positions must not decrease within a chromosome (the release
    repeats a coordinate for a second allele set of one site).
    """
    from scipy.io import loadmat

    codes = np.asarray(loadmat(str(mat_path))["phasedGenotype"])
    if codes.ndim != 2 or not np.isin(codes, (-1, 0, 1)).all():
        raise ValueError(f"{mat_path}: phasedGenotype is not a matrix of -1, 0, 1")
    variants = pd.read_csv(variant_path, usecols=VARIANT_COLUMNS)
    if len(variants) != codes.shape[1]:
        raise ValueError(
            f"{variant_path}: {len(variants)} markers for {codes.shape[1]} columns"
        )
    if variants["index"].tolist() != list(range(1, len(variants) + 1)):
        raise ValueError(f"{variant_path}: index does not count 1..n in file order")
    chrom = variants["chr"].astype(int).tolist()
    position = variants["pos"].astype(int).tolist()
    unknown = sorted(set(chrom) - set(CHROMOSOMES))
    if unknown:
        raise ValueError(f"{variant_path}: chromosome codes {unknown} not 1..17")
    for i in range(1, len(chrom)):
        if chrom[i] < chrom[i - 1]:
            raise ValueError(f"{variant_path}: chromosomes are not in order at {i + 1}")
        if chrom[i] == chrom[i - 1] and position[i] < position[i - 1]:
            raise ValueError(f"{variant_path}: positions decrease at marker {i + 1}")
    return GenotypeRelease(
        chromosomes=[CHROMOSOMES[c] for c in chrom],
        positions=position,
        codes=codes.astype(np.int16),
    )


def split_site_conflicts(
    markers: CalledMarkers,
) -> tuple[CalledMarkers, list[HaplotypeBlock]]:
    """Separate the markers of a coordinate whose called markers disagree.

    The release lists some coordinates twice (two variant rows of one multi-allelic
    site). Where a strain's called markers at one coordinate name different parents,
    each of them becomes a one-marker ``site_conflict_blocks`` entry, in release
    order; every other called marker is returned for run-length encoding.
    """
    keep: list[int] = []
    conflicts: list[HaplotypeBlock] = []
    n = len(markers.calls)
    start = 0
    for i in range(1, n + 1):
        if (
            i < n
            and markers.chromosomes[i] == markers.chromosomes[start]
            and markers.positions[i] == markers.positions[start]
        ):
            continue
        site = range(start, i)
        if len({markers.calls[k] for k in site}) > 1:
            conflicts.extend(
                HaplotypeBlock(
                    chromosome=markers.chromosomes[k],
                    start=markers.positions[k],
                    end=markers.positions[k],
                    parent=1 if markers.calls[k] == 0 else 2,
                    posterior=1.0,
                    n_markers=1,
                )
                for k in site
            )
        else:
            keep.extend(site)
        start = i
    kept = CalledMarkers(
        chromosomes=[markers.chromosomes[k] for k in keep],
        positions=[markers.positions[k] for k in keep],
        calls=[markers.calls[k] for k in keep],
    )
    return kept, conflicts


def parent_assembly_refs(data_root: str | None = None) -> ParentAssemblyRefs:
    """The genomes-tier refs both parents are pinned to (a seam for hermetic tests)."""
    return ParentAssemblyRefs.from_tier(data_root or _data_root())


def build_parents(
    assemblies: ParentAssemblyRefs,
) -> tuple[SegregantParent, SegregantParent]:
    """RM11 (parent 1) and YJM975 (parent 2), each on its 1,011-panel assembly."""
    parents: list[SegregantParent] = []
    tarball = assemblies.tarball
    for name in (RM_PARENT, YJM_PARENT):
        peter = PARENT_PETER_ID[name]
        if peter not in assemblies.index:
            raise RuntimeError(f"{name}: Peter id {peter} is not in the member index")
        parents.append(
            SegregantParent(
                name=name,
                peter_strain_id=peter,
                assembly_ref=ArtifactRef(
                    tier=tarball.tier,
                    key=tarball.key,
                    path=tarball.path,
                    member=assemblies.index[peter],
                    sha256=tarball.sha256,
                    bytes=tarball.bytes,
                    media_type=tarball.media_type,
                ),
                engineered_background=PARENT_BACKGROUND[name],
            )
        )
    return parents[0], parents[1]


def segregant_genotype(
    strain: str,
    markers: CalledMarkers,
    parents: tuple[SegregantParent, SegregantParent],
) -> SegregantGenotype:
    """One strain's mosaic; blocks plus site conflicts must reproduce its called row.

    Re-expanding the blocks gives back every called marker outside a conflicting
    coordinate, and the conflict blocks carry one entry per marker inside one.
    """
    kept, conflicts = split_site_conflicts(markers)
    blocks = encode_blocks(kept)
    if expand_blocks(blocks, kept) != kept.calls:
        raise ValueError(f"{strain}: block round trip does not reproduce the row")
    if len(kept.calls) + len(conflicts) != len(markers.calls):
        raise ValueError(f"{strain}: blocks and site conflicts lose a called marker")
    return SegregantGenotype(
        cross=CROSS,
        segregant_id=strain,
        parent_1=parents[0],
        parent_2=parents[1],
        blocks=blocks,
        call_method=CALL_METHOD,
        marker_matrix_sha256=GENOTYPE_SHA256,
        site_conflict_blocks=conflicts,
    )


# --------------------------------------------------------------------------- #
# Phenotype
# --------------------------------------------------------------------------- #
MEASUREMENT_TYPE = "scanning_swath_ms_diann_1.8_protein_group_quantity"
SINGLE_MEASUREMENT_SE_GAP = ProvenanceGap(
    field="protein_abundance_se",
    reason=ProvenanceGapReason.not_applicable_single_measurement,
    note="one record is one run's released quantity; one measurement has no SE",
)


def _empty_cell_gap(keys: list[str], note: str) -> ProvenanceGap:
    """The per-key gap for protein groups with no released quantity."""
    return ProvenanceGap(
        field="protein_abundance",
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=Provenance(
            source_uri=RELEASED_FILES[PG_MATRIX_FILE].relpath,
            citation_key=CITATION_KEY,
            sha256=PG_MATRIX_SHA256,
        ),
        keys=keys,
        note=note,
    )


def run_phenotype(
    protein_groups: Sequence[str], cells: Sequence[float | None], run: str
) -> ProteinAbundancePhenotype:
    """One run's quantities; an empty cell is a per-key gap, never a value."""
    values = {g: v for g, v in zip(protein_groups, cells, strict=True) if v is not None}
    missing = [g for g, v in zip(protein_groups, cells, strict=True) if v is None]
    gaps = [SINGLE_MEASUREMENT_SE_GAP]
    if missing:
        gaps.insert(
            0,
            _empty_cell_gap(
                missing, "the release leaves these protein groups empty in this run"
            ),
        )
    return ProteinAbundancePhenotype(
        protein_abundance=values,
        protein_abundance_se=None,
        n_replicates={g: 1 for g in values},
        measurement_type=MEASUREMENT_TYPE,
        replicate_id=run,
        provenance_gaps=gaps,
    )


def reference_phenotype(
    matrix: ProteinGroupMatrix, columns: Sequence[int]
) -> ProteinAbundancePhenotype:
    """Per-protein-group mean over the RM11 parental runs, with n and the SE.

    A protein group quantified in one parental run has no SE; one quantified in none
    is a per-key gap on the value.
    """
    if not columns:
        raise ValueError("no RM11 parental run for the reference")
    means: dict[str, float] = {}
    counts: dict[str, int] = {}
    errors: dict[str, float] = {}
    absent: list[str] = []
    for i, group in enumerate(matrix.protein_groups):
        cells = [float(matrix.values[i, j]) for j in columns]
        numbers = [v for v in cells if not math.isnan(v)]
        if not numbers:
            absent.append(group)
            continue
        means[group] = statistics.fmean(numbers)
        counts[group] = len(numbers)
        if len(numbers) >= 2:
            errors[group] = statistics.stdev(numbers) / math.sqrt(len(numbers))
    gaps: list[ProvenanceGap] = []
    if absent:
        gaps.append(
            _empty_cell_gap(absent, "no RM11 parental run quantifies these groups")
        )
    single = [g for g in means if g not in errors]
    if single:
        gaps.append(
            ProvenanceGap(
                field="protein_abundance_se",
                reason=ProvenanceGapReason.not_applicable_single_measurement,
                keys=single,
                note="one RM11 parental run quantifies the group; one value has no SE",
            )
        )
    return ProteinAbundancePhenotype(
        protein_abundance=means,
        protein_abundance_se=errors,
        n_replicates=counts,
        measurement_type=MEASUREMENT_TYPE,
        replicate_id=None,
        provenance_gaps=gaps,
    )


# --------------------------------------------------------------------------- #
# Held-out runs and the release ledger
# --------------------------------------------------------------------------- #
class HeldOutReason(StrEnum):
    """Why a released run is not a stored record."""

    quality_control_pool = "quality_control_pool"
    blank = "blank"
    parental_isolate = "parental_isolate"
    wild_isolate = "wild_isolate"
    segregant_without_genotype_call = "segregant_without_genotype_call"
    segregant_without_quantity = "segregant_without_quantity"


_ISOLATE_REASON = (
    "the run is a haploid, uracil-auxotroph derivative of a natural isolate; its "
    "construction is stated in table S2 and data S1, which are not in the mirror, so "
    "the strain's edits against the sequenced isolate are not stated by what is held"
)
HELD_OUT_TEXT: dict[HeldOutReason, str] = {
    HeldOutReason.quality_control_pool: "the injection is a pool of all samples: it "
    "has no strain and no genotype",
    HeldOutReason.blank: "a blank well: the release names no strain for the run",
    HeldOutReason.parental_isolate: _ISOLATE_REASON
    + "; the RM11 runs supply the reference phenotype",
    HeldOutReason.wild_isolate: _ISOLATE_REASON,
    HeldOutReason.segregant_without_genotype_call: "every marker of the strain's "
    "phasedGenotype row is 0 (missing), so the release states no genotype for it",
    HeldOutReason.segregant_without_quantity: "the run's column of the protein-group "
    "matrix is empty: there is no measurement to store",
}
_KIND_REASON = {
    RunKind.quality_control_pool: HeldOutReason.quality_control_pool,
    RunKind.blank: HeldOutReason.blank,
    RunKind.parental_isolate: HeldOutReason.parental_isolate,
    RunKind.wild_isolate: HeldOutReason.wild_isolate,
}


class HeldOutRun(ModelStrict):
    """A released run that is not stored: its strain, why, and its cells."""

    run: str
    strain: str
    reason: HeldOutReason
    measured_cells: int
    empty_cells: int
    detail: str | None = None


class ReleaseCounts(ModelStrict):
    """What the pinned release must reproduce; a build that differs refuses."""

    n_protein_groups: int
    n_runs: int
    n_measured_cells: int
    n_genotype_strains: int
    n_markers: int
    n_records: int
    held_out_runs: dict[HeldOutReason, int]


RELEASE = ReleaseCounts(
    n_protein_groups=2856,
    n_runs=1269,
    n_measured_cells=2719387,
    n_genotype_strains=1152,
    n_markers=12054,
    n_records=887,
    held_out_runs={
        HeldOutReason.quality_control_pool: 117,
        HeldOutReason.blank: 50,
        HeldOutReason.parental_isolate: 77,
        HeldOutReason.wild_isolate: 132,
        HeldOutReason.segregant_without_genotype_call: 3,
        HeldOutReason.segregant_without_quantity: 3,
    },
)


def release_ledger(
    matrix: ProteinGroupMatrix,
    held_out: Sequence[HeldOutRun],
    n_records: int,
    spec: ReleaseCounts,
) -> dict[str, Any]:
    """Every released run and cell counted as stored or held out; refuses off spec."""
    cells = len(matrix.protein_groups) * len(matrix.runs)
    measured = matrix.n_measured()
    by_reason: dict[str, dict[str, int]] = {}
    for reason in HeldOutReason:
        rows = [h for h in held_out if h.reason is reason]
        if rows:
            by_reason[reason.value] = {
                "runs": len(rows),
                "measured_cells": sum(h.measured_cells for h in rows),
                "empty_cells": sum(h.empty_cells for h in rows),
            }
    held_measured = sum(h.measured_cells for h in held_out)
    held_empty = sum(h.empty_cells for h in held_out)
    observed = (
        len(matrix.protein_groups),
        len(matrix.runs),
        measured,
        n_records,
        {r: c["runs"] for r, c in by_reason.items()},
    )
    expected = (
        spec.n_protein_groups,
        spec.n_runs,
        spec.n_measured_cells,
        spec.n_records,
        {r.value: n for r, n in spec.held_out_runs.items()},
    )
    if observed != expected:
        raise ValueError(
            "(protein groups, runs, measured cells, records, held-out runs) "
            f"{observed}, expected {expected}"
        )
    if n_records + len(held_out) != len(matrix.runs):
        raise ValueError("records and held-out runs do not partition the runs")
    return {
        "released_protein_groups": len(matrix.protein_groups),
        "released_runs": len(matrix.runs),
        "released_cells": cells,
        "released_measured_cells": measured,
        "released_empty_cells": cells - measured,
        "stored_records": n_records,
        "stored_values": measured - held_measured,
        "stored_empty_cell_gaps": cells - measured - held_empty,
        "held_out_runs": len(held_out),
        "held_out_measured_cells": held_measured,
        "held_out_empty_cells": held_empty,
        "held_out_by_reason": by_reason,
        "held_out_reason_text": {r.value: HELD_OUT_TEXT[r] for r in HeldOutReason},
        "held_out": [h.model_dump(mode="json") for h in held_out],
    }


# --------------------------------------------------------------------------- #
# Mirror helpers
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/jakobsonGenometoproteomeMapReveals2025``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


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
# Dataset
# --------------------------------------------------------------------------- #
@register_dataset
class ProteomeSegregantJakobson2025Dataset(ExperimentDataset):
    """Jakobson 2025: one DIA-NN proteome per RM11 x YJM975 F6 segregant run."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/proteome_segregant_jakobson2025",
        io_workers: int = 0,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Build (or open) the store; the default root is the build CLI's."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return SegregantProteinAbundanceExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return SegregantProteinAbundanceExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The matrix, the run metadata, the genotype matrix and its marker table."""
        return list(RELEASED_FILES)

    def download(self) -> None:
        """Symlink the mirror files into ``raw/``, each checked against its pin."""
        data_root = _data_root()
        manifest = load_manifest(data_root)
        os.makedirs(self.raw_dir, exist_ok=True)
        for name, released in RELEASED_FILES.items():
            check_manifest_pin(
                released.relpath,
                manifest_sha256(manifest, released.relpath),
                released.sha256,
            )
            src = raw_mirror_dir(data_root) / released.relpath
            if not src.exists():
                raise RuntimeError(f"required raw artifact missing from mirror: {src}")
            link_verified(src, osp.join(self.raw_dir, name), released.sha256)

    @post_process
    def process(self) -> None:
        """Build one record per F6 segregant run whose mosaic can be stated."""
        verify_raw_files(
            self.raw_dir,
            {name: released.sha256 for name, released in RELEASED_FILES.items()},
        )
        os.makedirs(self.preprocess_dir, exist_ok=True)
        matrix = read_pg_matrix(osp.join(self.raw_dir, PG_MATRIX_FILE))
        runs = read_metadata(osp.join(self.raw_dir, METADATA_FILE))
        release = read_genotypes(
            osp.join(self.raw_dir, GENOTYPE_FILE), osp.join(self.raw_dir, VARIANT_FILE)
        )
        check_release(matrix, runs, release, RELEASE)
        parents = build_parents(parent_assembly_refs())
        environment = jakobson_environment()
        rm_columns = [
            j
            for j, run in enumerate(runs)
            if run.kind is RunKind.parental_isolate
            and isolate_name(run.strain) == RM_PARENT
        ]
        reference = self.reference_class(
            dataset_name=self.name,
            genome_reference=ReferenceGenome(
                species="Saccharomyces cerevisiae",
                strain="S288C",
                ploidy="haploid",
                assembly_set=SGD_S288C_R64,
                assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
            ),
            environment_reference=environment,
            phenotype_reference=reference_phenotype(matrix, rm_columns),
        )
        publication = Publication(doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}")

        held_out: list[HeldOutRun] = []
        index_rows: list[dict[str, Any]] = []
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for run, genotype, experiment in self._records(
                matrix, runs, release, parents, environment, held_out
            ):
                txn.put(
                    f"{len(index_rows)}".encode(),
                    self._intern_record(experiment, reference, publication, itxn),
                )
                index_rows.append(
                    {
                        "run": run.run,
                        "strain": run.strain,
                        "plate": run.plate,
                        "position": run.position,
                        "batch": run.batch,
                        "n_blocks": genotype.n_blocks,
                        "n_site_conflict_markers": len(genotype.site_conflict_blocks),
                    }
                )
        env.close()
        interned_env.close()
        ledger = release_ledger(matrix, held_out, len(index_rows), RELEASE)
        with open(osp.join(self.preprocess_dir, "ledger.json"), "w") as handle:
            json.dump(ledger, handle, indent=2)
        with open(osp.join(self.preprocess_dir, "measured_genes.json"), "w") as fh:
            json.dump(sorted(matrix.protein_groups), fh)
        pd.DataFrame(
            {
                "Protein.Group": matrix.protein_groups,
                "Protein.Ids": matrix.protein_ids,
                "Protein.Names": matrix.protein_names,
                "Genes": matrix.genes,
            }
        ).to_csv(osp.join(self.preprocess_dir, "protein_groups.csv"), index=False)
        pd.DataFrame(index_rows).to_csv(
            osp.join(self.preprocess_dir, "data.csv"), index=False
        )

    def _records(
        self,
        matrix: ProteinGroupMatrix,
        runs: Sequence[Run],
        release: GenotypeRelease,
        parents: tuple[SegregantParent, SegregantParent],
        environment: Environment,
        held_out: list[HeldOutRun],
    ) -> Iterator[tuple[Run, SegregantGenotype, Experiment]]:
        """``(run, genotype, record)`` per stored run, in matrix column order."""
        for j, run in enumerate(runs):
            cells = matrix.column(j)
            n_empty = sum(v is None for v in cells)

            def hold(reason: HeldOutReason, detail: str | None = None) -> None:
                held_out.append(
                    HeldOutRun(
                        run=run.run,
                        strain=run.strain,
                        reason=reason,
                        measured_cells=len(cells) - n_empty,
                        empty_cells=n_empty,
                        detail=detail,
                    )
                )

            if run.kind is not RunKind.segregant:
                hold(_KIND_REASON[run.kind])
                continue
            markers = release.called_markers(segregant_index(run.strain))
            if not markers.calls:
                hold(HeldOutReason.segregant_without_genotype_call)
                continue
            if n_empty == len(cells):
                hold(HeldOutReason.segregant_without_quantity)
                continue
            genotype = segregant_genotype(run.strain, markers, parents)
            fields: dict[str, Any] = {
                "dataset_name": self.name,
                "genotype": genotype,
                "environment": environment,
                "phenotype": run_phenotype(matrix.protein_groups, cells, run.run),
            }
            yield run, genotype, self.experiment_class(**fields)

    # ---- gene set ----------------------------------------------------------------
    @staticmethod
    def extract_systematic_gene_names(genotype: dict[str, Any]) -> list[str]:
        """Not applicable: a mosaic genotype has no gene-keyed perturbations."""
        raise NotImplementedError(
            "a SegregantGenotype carries no gene perturbations; compute_gene_set "
            "returns the released protein-group ids"
        )

    def compute_gene_set(self) -> GeneSet:
        """The released protein-group ids, written during process()."""
        with open(osp.join(self.preprocess_dir, "measured_genes.json")) as handle:
            groups = json.load(handle)
        if not groups:
            raise ValueError("the matrix names no protein group")
        return GeneSet(groups)

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing happens inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Records are assembled inside process()."""
        raise NotImplementedError(f"{self.name} builds its records in process()")


def check_release(
    matrix: ProteinGroupMatrix,
    runs: Sequence[Run],
    release: GenotypeRelease,
    spec: ReleaseCounts,
) -> None:
    """The matrix columns are the metadata runs in order, and the shapes are pinned."""
    if matrix.runs != [run.run for run in runs]:
        raise ValueError("matrix run columns are not the metadata runs in file order")
    observed = (release.n_strains, len(release.positions))
    if observed != (spec.n_genotype_strains, spec.n_markers):
        raise ValueError(
            f"genotype matrix is {observed}, expected "
            f"{(spec.n_genotype_strains, spec.n_markers)}"
        )


def sourced_values() -> list[SourcedValue]:
    """Every quote the records rest on (``paper.md`` and the mirrored code)."""
    return list(SOURCED.values())


# --------------------------------------------------------------------------- #
# Verification (L0-L4) of a built store
# --------------------------------------------------------------------------- #
DATASET_NAME = "proteome_segregant_jakobson2025"


def _result(
    level: Level, name: str, passed: bool, message: str, **details: Any
) -> LevelResult:
    return LevelResult(
        level=level, name=name, passed=passed, message=message, details=details
    )


def check_runs(
    records: Sequence[dict[str, Any]], ledger: dict[str, Any], spec: ReleaseCounts
) -> list[LevelResult]:
    """L1: one record per stored run, and records plus held-out runs are the release."""
    labels = [rec["experiment"]["phenotype"]["replicate_id"] for rec in records]
    strains = [rec["experiment"]["genotype"]["segregant_id"] for rec in records]
    held = {r: c["runs"] for r, c in ledger["held_out_by_reason"].items()}
    expected_held = {r.value: n for r, n in spec.held_out_runs.items()}
    partition = (
        ledger["stored_records"] == len(records)
        and len(records) + ledger["held_out_runs"] == ledger["released_runs"]
        and ledger["released_runs"] == spec.n_runs
        and held == expected_held
    )
    return [
        _result(
            Level.L1,
            "run_uniqueness",
            len(set(labels)) == len(labels) and None not in labels,
            f"{len(set(labels))} distinct run labels over {len(labels)} records "
            f"({len(set(strains))} segregants)",
            n_runs=len(set(labels)),
            n_segregants=len(set(strains)),
        ),
        _result(
            Level.L1,
            "release_partition",
            partition,
            f"{len(records)} records + {ledger['held_out_runs']} held-out runs of "
            f"{ledger['released_runs']} released runs (pinned {spec.n_runs}); held "
            f"out by reason {held}",
            held_out_by_reason=held,
            expected_held_out_by_reason=expected_held,
        ),
    ]


def check_values_match_release(
    records: Sequence[dict[str, Any]], matrix: ProteinGroupMatrix
) -> list[LevelResult]:
    """L2: each record is its run's matrix column, cell for cell, acquired once."""
    column_of = {run: j for j, run in enumerate(matrix.runs)}
    n_values = 0
    bad_runs: list[str] = []
    bad_shape = 0
    for rec in records:
        phenotype = rec["experiment"]["phenotype"]
        run = phenotype["replicate_id"]
        released = {
            g: v
            for g, v in zip(
                matrix.protein_groups, matrix.column(column_of[run]), strict=True
            )
            if v is not None
        }
        n_values += len(phenotype["protein_abundance"])
        if phenotype["protein_abundance"] != released:
            bad_runs.append(run)
        counts = set(phenotype["n_replicates"].values())
        if counts != {1} or phenotype["protein_abundance_se"] is not None:
            bad_shape += 1
    return [
        _result(
            Level.L2,
            "values_match_release",
            not bad_runs,
            f"{n_values} stored quantities over {len(records)} runs equal their "
            f"{PG_MATRIX_FILE} cells; {len(bad_runs)} runs differ",
            n_values=n_values,
            differing_runs=bad_runs[:20],
        ),
        _result(
            Level.L2,
            "single_acquisition",
            bad_shape == 0,
            f"{bad_shape} records are not one run's quantities (n_replicates 1, no SE)",
            n_bad=bad_shape,
        ),
    ]


def check_genotypes_match_release(
    records: Sequence[dict[str, Any]], release: GenotypeRelease
) -> LevelResult:
    """L2: each stored mosaic is the strain's phasedGenotype row, re-encoded."""
    bad: list[str] = []
    n_blocks = 0
    n_conflicts = 0
    for rec in records:
        stored = SegregantGenotype.model_validate(rec["experiment"]["genotype"])
        markers = release.called_markers(segregant_index(stored.segregant_id))
        kept, conflicts = split_site_conflicts(markers)
        n_blocks += len(stored.blocks)
        n_conflicts += len(stored.site_conflict_blocks)
        if (
            stored.blocks != encode_blocks(kept)
            or stored.site_conflict_blocks != conflicts
            or stored.marker_matrix_sha256 != GENOTYPE_SHA256
        ):
            bad.append(stored.segregant_id)
    return _result(
        Level.L2,
        "genotypes_match_release",
        not bad,
        f"{n_blocks} blocks and {n_conflicts} site-conflict markers over "
        f"{len(records)} records re-derive from {GENOTYPE_FILE}; {len(bad)} differ",
        n_blocks=n_blocks,
        n_site_conflict_markers=n_conflicts,
        differing=sorted(set(bad))[:20],
    )


def check_reference(
    records: Sequence[dict[str, Any]], matrix: ProteinGroupMatrix, runs: Sequence[Run]
) -> list[LevelResult]:
    """L3: one shared reference, the RM11 parental mean; one measurement type."""
    rm_columns = [
        j
        for j, run in enumerate(runs)
        if run.kind is RunKind.parental_isolate
        and isolate_name(run.strain) == RM_PARENT
    ]
    expected = reference_phenotype(matrix, rm_columns)
    bad = 0
    for rec in records:
        stored = rec["reference"]["phenotype_reference"]
        if (
            stored["protein_abundance"] != expected.protein_abundance
            or stored["protein_abundance_se"] != expected.protein_abundance_se
            or stored["n_replicates"] != expected.n_replicates
        ):
            bad += 1
    types = sorted(
        {rec["experiment"]["phenotype"]["measurement_type"] for rec in records}
    )
    return [
        _result(
            Level.L3,
            "reference_is_rm11_parental_mean",
            bad == 0,
            f"{len(records) - bad}/{len(records)} records carry the mean of the "
            f"{len(rm_columns)} {RM_PARENT} parental runs over "
            f"{len(expected.protein_abundance)} protein groups",
            n_parental_runs=len(rm_columns),
            n_reference_groups=len(expected.protein_abundance),
            n_bad=bad,
        ),
        _result(
            Level.L3,
            "measurement_type_consistent",
            types == [MEASUREMENT_TYPE],
            f"measurement types {types}",
            measurement_types=types,
        ),
    ]


def check_sourced(library_root: str, raw_root: str) -> LevelResult:
    """L3: every quote is a verbatim substring of its sha256-pinned mirror file.

    ``paper.md`` quotes are read in the library mirror, code quotes in the raw mirror.
    """
    from torchcell.verification.sourced import audit_sourced_value

    results = [
        audit_sourced_value(
            sv, library_root if sv.provenance.source_uri == PAPER_MD else raw_root
        )
        for sv in sourced_values()
    ]
    failed = [r.details for r in results if not r.passed]
    return _result(
        Level.L3,
        "sourced_quotes_verbatim",
        not failed,
        f"{len(results) - len(failed)}/{len(results)} quotes verbatim in the mirrors",
        failed=failed,
    )


def check_parents(
    records: Sequence[dict[str, Any]], parents: tuple[SegregantParent, SegregantParent]
) -> LevelResult:
    """L4: both parents of every record are the genomes-tier 1,011-panel members."""
    expected = tuple(parent.model_dump(mode="json") for parent in parents)
    bad = 0
    for rec in records:
        stored = SegregantGenotype.model_validate(rec["experiment"]["genotype"])
        pair = (
            stored.parent_1.model_dump(mode="json"),
            stored.parent_2.model_dump(mode="json"),
        )
        if pair != expected:
            bad += 1
    return _result(
        Level.L4,
        "parents_on_genomes_tier",
        bad == 0,
        f"{len(records) - bad}/{len(records)} records pin {RM_PARENT} "
        f"({PARENT_PETER_ID[RM_PARENT]}) and {YJM_PARENT} "
        f"({PARENT_PETER_ID[YJM_PARENT]}) to the genomes-tier assembly members",
        n_bad=bad,
    )


def verify_build(
    dataset_root: str, *, data_root: str | None = None
) -> VerificationReport:
    """L0-L4 report for a built ``proteome_segregant_jakobson2025`` store.

    The released matrix, run table and genotype matrix are re-read from the store's
    own ``raw/`` (pinned by sha256), so every L2 rule compares the stored records
    with the release and not with the loader's intermediate state.
    """
    from torchcell.verification.levels import (
        l0_structural,
        l1_count,
        validate_by_type_tag,
    )
    from torchcell.verification.runners import load_records

    root = data_root or _data_root()
    raw_dir = osp.join(dataset_root, "raw")
    verify_raw_files(
        raw_dir, {name: released.sha256 for name, released in RELEASED_FILES.items()}
    )
    records = load_records(dataset_root)
    matrix = read_pg_matrix(osp.join(raw_dir, PG_MATRIX_FILE))
    runs = read_metadata(osp.join(raw_dir, METADATA_FILE))
    release = read_genotypes(
        osp.join(raw_dir, GENOTYPE_FILE), osp.join(raw_dir, VARIANT_FILE)
    )
    with open(osp.join(dataset_root, "preprocess", "ledger.json")) as handle:
        ledger = json.load(handle)
    report = VerificationReport(
        dataset_name=DATASET_NAME,
        provenance=Provenance(
            source_uri=ZENODO_RECORD,
            citation_key=CITATION_KEY,
            sha256=PG_MATRIX_SHA256,
            method=(
                "scanning SWATH, DIA-NN 1.8 protein-group quantities "
                f"({PG_MATRIX_FILE}); one record per F6 segregant run of the "
                f"{CROSS} cross whose {GENOTYPE_FILE} row carries a call, vs the "
                f"mean of the {RM_PARENT} parental runs"
            ),
            page=f"PRIDE {PRIDE_ACCESSION} {PG_MATRIX_FILE}; Zenodo 14933903",
        ),
    )
    report.add(
        l0_structural((rec["experiment"] for rec in records), validate_by_type_tag)
    )
    report.add(l1_count(len(records), RELEASE.n_records))
    for result in check_runs(records, ledger, RELEASE):
        report.add(result)
    for result in check_values_match_release(records, matrix):
        report.add(result)
    report.add(check_genotypes_match_release(records, release))
    for result in check_reference(records, matrix, runs):
        report.add(result)
    report.add(
        check_sourced(
            osp.join(root, "torchcell-library"), osp.join(root, "torchcell-raw")
        )
    )
    report.add(check_parents(records, build_parents(parent_assembly_refs(root))))
    return report


def main() -> None:
    """Build the store under ``$DATA_ROOT/data/torchcell``."""
    data_root = _data_root()
    dataset = ProteomeSegregantJakobson2025Dataset(
        root=osp.join(data_root, "data/torchcell/proteome_segregant_jakobson2025")
    )
    print(f"{type(dataset).__name__}: len = {len(dataset)}")


if __name__ == "__main__":
    main()
