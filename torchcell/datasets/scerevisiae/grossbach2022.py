# torchcell/datasets/scerevisiae/grossbach2022
# [[torchcell.datasets.scerevisiae.grossbach2022]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/grossbach2022
# Test file: tests/torchcell/datasets/scerevisiae/test_grossbach2022.py
"""Grossbach 2022: transcriptome, proteome and phosphoproteome of BY x RM segregants
(Mol Syst Biol 18:e10712, doi:10.15252/msb.202110712; citation key
``grossbachImpactGenomicVariation2022``).

RELEASE. The Expanded View files mirrored from Europe PMC (PMC9109056) into
``$DATA_ROOT/torchcell-raw/grossbachImpactGenomicVariation2022/data/``. Three are read:

* ``MSB-18-e10712-s003.xlsx`` (the trait data, the paper's Dataset EV1): five sheets,
  one row per trait and one ``LG<n>`` column per culture. ``transcriptome`` 5,429 genes
  x 150 cultures, ``protein residuals`` 1,857 x 150, ``proteome`` 1,862 x 170,
  ``phosphoresiduals`` 879 x 150, ``phosphopeptides`` 2,116 x 169. An empty cell is
  the literal ``NA``.
* ``MSB-18-e10712-s007.xlsx`` (sample metadata, Dataset EV3): ``culture`` -> ``strain``
  for 180 cultures of 124 strains.
* ``MSB-18-e10712-s008.xlsx`` (genotypes, Dataset EV2): sheet ``fullGenotype``, 25,590
  BY/RM polymorphisms (``CHROM``, ``POS``, ``REF``, ``ALT``) x 112 strain columns, the
  allele coded 0 = BY, 1 = RM, ``NA`` missing.

RECORDS. One record per (sheet, culture), five dataset classes, one per sheet. Every
released cell of a stored culture is in its record: a number as the value, an ``NA`` as
a per-key ``ProvenanceGap`` on the value map (reason ``not_reported_by_primary``). The
residual sheets are per culture in the release, although the Methods say the residuals
"were averaged per strain and then used as traits": the release is what is stored.

GENOTYPE. A ``SegregantGenotype`` per strain from its ``fullGenotype`` column, run-length
encoded per chromosome over its CALLED polymorphisms (an ``NA`` is skipped, as Hale 2024
does; ``n_markers`` counts called polymorphisms, re-expansion reproduces the column and
the build asserts it). Parent 1 = BY4716 on the SGD S288C R64-4-1 sequence, parent 2 =
RM11-1a on its Peter 2018 assembly (``AAA``). The two parent strains are columns of the
same matrix (BY4716 all 0, RM11-1a all 1) and are stored the same way. The finer
``fullGenotype`` is used rather than the 3,593 collapsed ``mappingGenotype`` regions;
the two agree at 2,571,236 of 2,571,358 cells both call (122 differ) and 2,624
polymorphisms fall outside every mapping region (measured 2026-11-30).

HELD OUT (principle 2, the genotype cannot be stated). Nine cultures of ``proteome`` and
``phosphopeptides`` are of strains with no ``fullGenotype`` column: segregants 7.6.c,
10.4.d, 23.4.d, 2.7.d and the strains BY4724, RM11-1b (two cultures) and RM11-1-1 (two
cultures). ``fullGenotype`` holds "the genetic information of all known polymorphisms"
for "the strains used in our study for QTL-mapping", so these strains carry no released
genotype, and a ``SegregantGenotype`` needs at least one called block. The ledger lists
each culture with its strain and cells; they are admitted when a genotype is released.

REFERENCE. Per sheet, the per-trait mean over the BY4716 cultures (the parent isogenic
to the S288C reference genome), with ``replicate_id`` None; a trait no BY4716 culture
carries is a per-key gap (none in this release).
"""

from __future__ import annotations

import json
import logging
import math
import os
import os.path as osp
import statistics
from collections.abc import Iterator, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar

import openpyxl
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
    Media,
    MediaComponent,
    MediaComponentRole,
    MolecularLayer,
    MolecularTraitResidualPhenotype,
    Phenotype,
    Phosphopeptide,
    PhosphopeptideAbundancePhenotype,
    ProteinAbundancePhenotype,
    Publication,
    ReferenceGenome,
    RNASeqLogExpressionPhenotype,
    SegregantGenotype,
    SegregantMolecularTraitResidualExperiment,
    SegregantMolecularTraitResidualExperimentReference,
    SegregantParent,
    SegregantPhosphopeptideAbundanceExperiment,
    SegregantPhosphopeptideAbundanceExperimentReference,
    SegregantProteinAbundanceExperiment,
    SegregantProteinAbundanceExperimentReference,
    SegregantRNASeqLogExpressionExperiment,
    SegregantRNASeqLogExpressionExperimentReference,
    Temperature,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.datasets.scerevisiae.bloom2019 import PARENT_PETER_ID, ParentAssemblyRefs
from torchcell.datasets.scerevisiae.hale2024 import (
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
CITATION_KEY = "grossbachImpactGenomicVariation2022"
PAPER_DOI = "10.15252/msb.202110712"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
#: The MinerU ``paper.md`` of the library mirror (``torchcell-library/<key>/``).
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "5cf68cc84f814d9e41e8c9e8279fdaca55d6d5e70c402a471c5ba06b70041c49"
#: Europe PMC's supplementary-files endpoint the mirror's files were read from.
SUPPLEMENT_URL = (
    "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC9109056/supplementaryFiles"
)


class ReleasedFile(ModelStrict):
    """One Expanded View file this loader reads: its mirror path and pinned sha256."""

    name: str
    relpath: str
    sha256: str
    role: str


TRAITS_FILE = "MSB-18-e10712-s003.xlsx"
METADATA_FILE = "MSB-18-e10712-s007.xlsx"
GENOTYPE_FILE = "MSB-18-e10712-s008.xlsx"
TRAITS_SHA256 = "4d33f227fb7bb028cb7f3494def95b2bf680f15b1a96200dc3cf86fa2cd1eeba"
METADATA_SHA256 = "4f40f8a3275a98502519e1c764c4c67ec0255b6fbbb481c8709bbb61fb9ec1d7"
GENOTYPE_SHA256 = "d04ecbfaf00679cd56373faaa17d7e7cebecb544361e0316668cc24a7bd5dfe2"

RELEASED_FILES: dict[str, ReleasedFile] = {
    TRAITS_FILE: ReleasedFile(
        name=TRAITS_FILE,
        relpath=f"data/{TRAITS_FILE}",
        sha256=TRAITS_SHA256,
        role="Dataset EV1: per-culture trait matrices (five sheets)",
    ),
    METADATA_FILE: ReleasedFile(
        name=METADATA_FILE,
        relpath=f"data/{METADATA_FILE}",
        sha256=METADATA_SHA256,
        role="Dataset EV3: culture -> strain and measurement batches",
    ),
    GENOTYPE_FILE: ReleasedFile(
        name=GENOTYPE_FILE,
        relpath=f"data/{GENOTYPE_FILE}",
        sha256=GENOTYPE_SHA256,
        role="Dataset EV2: BY/RM allele calls per strain",
    ),
}


def _paper_sv(value: object, quote: str, *, note: str | None = None) -> SourcedValue:
    """A SourcedValue anchored to the mirrored Grossbach 2022 ``paper.md``."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=PAPER_MD, citation_key=CITATION_KEY, sha256=PAPER_MD_SHA256
        ),
        quote=quote,
        note=note,
    )


def _release_sv(
    value: object, name: str, sheet: str, quote: str, *, note: str | None = None
) -> SourcedValue:
    """A SourcedValue anchored to a cell of a ``Description`` sheet of a raw file."""
    released = RELEASED_FILES[name]
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=released.relpath,
            citation_key=CITATION_KEY,
            sha256=released.sha256,
            method=f"cell text of sheet {sheet!r} of the raw-mirror workbook",
        ),
        quote=quote,
        note=note,
    )


# Quotes are verbatim substrings of the MinerU ``paper.md`` (LaTeX markup kept) or of
# a ``Description`` cell of the named workbook.
MEDIUM_QUOTE = (
    "pre-cultured in in-house made synthetic dextrose medium (S.D., containing per "
    "liter: $1 . 7 \\ \\mathrm { g }$ yeast nitrogen base without amino acids (Chemie "
    "Brunschwig), $_ { 5 \\mathrm { ~ g ~ } }$ ammonium sulfate, $2 \\%$ glucose "
    "$\\mathrm { ( w / v ) }$ , $_ { 0 . 0 3 \\mathrm { ~ g ~ } }$ isoleucine, $_ { 0 . "
    "1 5 \\mathrm { ~ g ~ } }$ valine, $\\phantom { - } 0 . 0 4 \\ \\mathrm { g }$ "
    "adenine, $_ { 0 . 0 2 \\ \\mathrm { g } }$ arginine, $_ { 0 . 0 2 \\ \\mathrm { g "
    "} }$ histidine, $_ { 0 . 1 \\ \\mathrm { g } }$ leucine, $_ { 0 . 0 3 \\ \\mathrm "
    "{ g } }$ lysine, $_ { 0 . 0 2 \\ \\mathrm { g } }$ methionine, $_ { 0 . 0 5 "
    "\\mathrm { ~ g ~ } }$ phenylalanine, $_ { 0 . 2 \\ \\mathrm { g } }$ threonine, "
    "$\\phantom { - } 0 . 0 4 \\ \\mathrm { g }$ tryptophan, $_ { 0 . 0 3 \\mathrm { ~ "
    "g ~ } }$ tyrosine, $_ { 0 . 0 2 \\ \\mathrm { g } }$ uracil, $_ { 0 . 1 \\ "
    "\\mathrm { g } }$ glutamic acid, and $_ { 0 . 1 \\ \\mathrm { g } }$ aspartic acid)"
)
GROWTH_QUOTE = (
    "and then grown in $1 1 5 ~ \\mathrm { m l }$ fresh S.D. medium at $3 0 ^ { \\circ "
    "} \\mathrm { C }$ until a maximal optical density at $6 0 0 ~ \\mathrm { { n m } }$ "
    "(OD600) of 0.8 $( \\pm 0 . 1 )$"
)

SOURCED: dict[str, SourcedValue] = {
    "medium": _paper_sv(
        "synthetic dextrose (S.D.) with YNB, ammonium sulfate, 2% glucose and 15 "
        "supplements, per liter",
        MEDIUM_QUOTE,
    ),
    "temperature": _paper_sv(30.0, GROWTH_QUOTE),
    "parents": _paper_sv(
        "BY4716 (S288C derivative) x RM11-1a",
        "BY4716, an S288C derivative (MATα lys2Δ0), and RM11-1a (MATa leu2Δ0 ura3Δ0 "
        "ho::KAN) (Brem et al, 2002).",
    ),
    "replicates": _paper_sv(
        "replicate cultures of six segregants and both parents",
        "Six different segregants were processed with three replicates each, and the "
        "parent strains had six (BY) and eight (RM) replicates each.",
    ),
    "rnaseq": _paper_sv(
        "DESeq2 rlog, ComBat for culture batch, gene-length corrected log2",
        "Raw read counts were normalized using the rlog method of DESeq2 (Love et al, "
        "2014). Normalized data were further corrected for effects due to culture "
        "batches using the non-parametric empirical Bayes framework Com-Bat (Johnson et "
        "al, 2007) (Dataset EV1). Normalized and batchcorrected read counts were "
        "corrected for gene length",
    ),
    "proteome": _paper_sv(
        "SWATH-MS, mapDIA, ComBat for culture and MS batch",
        "Finally, abundance data were further corrected for effects due to culture "
        "batches and proteomics measurement batches using the non-parametric empirical "
        "Bayes framework ComBat (Johnson et al, 2007).",
    ),
    "phosphoproteome": _paper_sv(
        "TiO2-enriched SWATH-MS, mapDIA phosphopeptide clusters, ComBat",
        "Data were corrected for culture batch and phosphoproteomics measurement batch "
        "effects using ComBat (Johnson et al, 2007).",
    ),
    "residual": _paper_sv(
        "robust MM regression of the standardized trait on its upstream layer",
        "Then, for each pair, normalized phosphopeptide data were regressed on protein "
        "data using a robust linear regression using a MM estimate (Yohai, 1987)",
    ),
    "residual_same_procedure": _paper_sv(
        "the protein-on-transcript residual uses the same procedure",
        "The same procedure has been applied for both traits and will be detailed below "
        "using the phosphopeptide abundance example.",
    ),
    "residual_averaged": _paper_sv(
        "the paper averages residuals per strain before mapping; the release is per "
        "culture",
        "The residuals of these regressions were averaged per strain and then used as "
        "traits in subsequent analyses.",
    ),
    "genotype_markers": _paper_sv(
        25590,
        "This resulted in 25,590 polymorphisms that were considered as genetic markers.",
    ),
    "genotype_imputation": _paper_sv(
        "missing calls imputed from two flanking same-parent polymorphisms within 20 kb",
        "Finally, missing genotype values were inferred from the two neighboring "
        "polymorphisms if those were each within $2 0 ~ \\mathrm { k b }$ of the "
        "polymorphism of interest and were inherited from the same parental strain",
    ),
}

RELEASE_SOURCED: dict[str, SourcedValue] = {
    "allele_coding": _release_sv(
        "0 = BY allele, 1 = RM allele, NA missing",
        GENOTYPE_FILE,
        "Description",
        "The allele 0 corresponds to the BY-allele, while 1 corresponds to the "
        "RM-allele. NAs indicate missing information.",
    ),
    "full_genotype": _release_sv(
        "fullGenotype holds every known BY/RM polymorphism",
        GENOTYPE_FILE,
        "Description",
        "fullGenotype: This sheet contains the information of all known polymorphisms "
        "between the BY and RM parental strains.",
    ),
    "genotyped_strains": _release_sv(
        "the genotype file covers the strains used for QTL mapping",
        GENOTYPE_FILE,
        "Description",
        "This file contains all genotype information of the strains used in our study "
        "for QTL-mapping.",
    ),
    "culture": _release_sv(
        "LG<n> columns are cultures, matched to strains in the metadata",
        TRAITS_FILE,
        "Description",
        "Columns starting with LG: Each of these columns contains the observations for "
        "the sample with the same name. Samples can be matched to strains using the "
        "accompanying metadata.",
    ),
    "peptide": _release_sv(
        "a phosphopeptide trait name is sequence, (nP), _index",
        TRAITS_FILE,
        "Description",
        "This name is made up of the stripped peptide sequence (e.g. 'FGSDDEEADAEAEK'), "
        "the number of phosphogroups in round brackets (e.g. '(1P)') and an additional "
        "number (e.g. '_1') making sure that each trait name is unique.",
    ),
    "gene": _release_sv(
        "the gene column names the gene whose product was quantified",
        TRAITS_FILE,
        "Description",
        "This refers to the gene whose molecular product was quantified.",
    ),
}

# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
_GL = ConcentrationUnit.g_per_l
_DOSE_NOTE = "dose per liter from the S.D. recipe quoted on the medium"
_AMINO_NOTE = (
    "the recipe names the amino acid without its isomer; recorded as the L-isomer, "
    "the proteinogenic form every synthetic yeast medium supplies"
)

#: (compound, g per liter, role) in the recipe's order.
_SUPPLEMENTS: tuple[tuple[str, float, MediaComponentRole], ...] = (
    ("L-isoleucine", 0.03, MediaComponentRole.amino_acid),
    ("L-valine", 0.15, MediaComponentRole.amino_acid),
    ("adenine", 0.04, MediaComponentRole.nucleobase),
    ("L-arginine", 0.02, MediaComponentRole.amino_acid),
    ("L-histidine", 0.02, MediaComponentRole.amino_acid),
    ("L-leucine", 0.1, MediaComponentRole.amino_acid),
    ("L-lysine", 0.03, MediaComponentRole.amino_acid),
    ("L-methionine", 0.02, MediaComponentRole.amino_acid),
    ("L-phenylalanine", 0.05, MediaComponentRole.amino_acid),
    ("L-threonine", 0.2, MediaComponentRole.amino_acid),
    ("L-tryptophan", 0.04, MediaComponentRole.amino_acid),
    ("L-tyrosine", 0.03, MediaComponentRole.amino_acid),
    ("uracil", 0.02, MediaComponentRole.nucleobase),
    ("L-glutamic acid", 0.1, MediaComponentRole.amino_acid),
    ("L-aspartic acid", 0.1, MediaComponentRole.amino_acid),
)


def grossbach_medium() -> Media:
    """The in-house S.D. medium of the Methods, every component at its stated dose."""
    components = [
        MediaComponent(
            compound=Compound(name="yeast nitrogen base (w/o amino acids)"),
            role=MediaComponentRole.other,
            concentration=Concentration(value=1.7, unit=_GL),
            definition=ComponentDefinition.composition_deferred,
            note="Chemie Brunschwig YNB without amino acids; " + _DOSE_NOTE,
        ),
        MediaComponent(
            compound=resolved_compound("ammonium sulfate"),
            role=MediaComponentRole.nitrogen_source,
            concentration=Concentration(value=5.0, unit=_GL),
            note=_DOSE_NOTE,
        ),
        MediaComponent(
            compound=resolved_compound("D-glucose"),
            role=MediaComponentRole.carbon_source,
            concentration=Concentration(value=2.0, unit=ConcentrationUnit.percent_w_v),
            note="'2 % glucose (w/v)' in the recipe; glucose recorded as D-glucose",
        ),
    ]
    for name, grams, role in _SUPPLEMENTS:
        components.append(
            MediaComponent(
                compound=resolved_compound(name),
                role=role,
                concentration=Concentration(value=grams, unit=_GL),
                note=_DOSE_NOTE + ("; " + _AMINO_NOTE if name.startswith("L-") else ""),
            )
        )
    return Media(
        name="S.D. (in-house synthetic dextrose, Grossbach 2022)",
        state="liquid",
        is_synthetic=True,
        base_medium="SD",
        components=components,
        provenance=[SOURCED["medium"], SOURCED["temperature"]],
    )


AEROBICITY_GAP = ProvenanceGap(
    field="aerobicity",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=Provenance(
        source_uri=PAPER_MD, citation_key=CITATION_KEY, sha256=PAPER_MD_SHA256
    ),
    note="the Methods state 115 ml S.D. at 30 C to OD600 0.8 and name no vessel, "
    "shaking or oxygen regime",
)


def grossbach_environment() -> Environment:
    """S.D. at 30 C to OD600 0.8; the oxygen regime is a typed gap."""
    return Environment(
        media=grossbach_medium(),
        temperature=Temperature(value=SOURCED["temperature"].value),
        aerobicity=None,
        provenance_gaps=[AEROBICITY_GAP],
    )


# --------------------------------------------------------------------------- #
# Trait sheets
# --------------------------------------------------------------------------- #
class SheetLayer(StrEnum):
    """Which released quantity a trait sheet holds (and so which leaf stores it)."""

    transcript = "transcript"
    protein = "protein"
    phosphopeptide = "phosphopeptide"
    protein_residual = "protein_residual"
    phospho_residual = "phospho_residual"


class TraitSheet(ModelStrict):
    """One sheet of the trait workbook and the counts the build must reproduce.

    ``held_out_*`` count the cultures of strains with no released genotype and their
    measured and ``NA`` cells (see the module docstring).
    """

    sheet: str
    layer: SheetLayer
    id_columns: tuple[str, ...]
    n_traits: int
    n_cultures: int
    n_na_cells: int
    n_held_out_cultures: int
    n_held_out_measured: int
    n_held_out_na: int

    @property
    def n_records(self) -> int:
        """Stored records: the sheet's cultures minus the held-out ones."""
        return self.n_cultures - self.n_held_out_cultures

    @property
    def n_stored_values(self) -> int:
        """Stored numbers: measured cells of the stored cultures."""
        cells = self.n_traits * self.n_cultures
        return cells - self.n_na_cells - self.n_held_out_measured


SHEETS: dict[SheetLayer, TraitSheet] = {
    SheetLayer.transcript: TraitSheet(
        sheet="transcriptome",
        layer=SheetLayer.transcript,
        id_columns=("gene",),
        n_traits=5429,
        n_cultures=150,
        n_na_cells=0,
        n_held_out_cultures=0,
        n_held_out_measured=0,
        n_held_out_na=0,
    ),
    SheetLayer.protein_residual: TraitSheet(
        sheet="protein residuals",
        layer=SheetLayer.protein_residual,
        id_columns=("gene",),
        n_traits=1857,
        n_cultures=150,
        n_na_cells=4343,
        n_held_out_cultures=0,
        n_held_out_measured=0,
        n_held_out_na=0,
    ),
    SheetLayer.protein: TraitSheet(
        sheet="proteome",
        layer=SheetLayer.protein,
        id_columns=("gene",),
        n_traits=1862,
        n_cultures=170,
        n_na_cells=4813,
        n_held_out_cultures=9,
        n_held_out_measured=16544,
        n_held_out_na=214,
    ),
    SheetLayer.phospho_residual: TraitSheet(
        sheet="phosphoresiduals",
        layer=SheetLayer.phospho_residual,
        id_columns=("peptide", "protein"),
        n_traits=879,
        n_cultures=150,
        n_na_cells=4346,
        n_held_out_cultures=0,
        n_held_out_measured=0,
        n_held_out_na=0,
    ),
    SheetLayer.phosphopeptide: TraitSheet(
        sheet="phosphopeptides",
        layer=SheetLayer.phosphopeptide,
        id_columns=("peptide", "protein"),
        n_traits=2116,
        n_cultures=169,
        n_na_cells=8531,
        n_held_out_cultures=9,
        n_held_out_measured=18483,
        n_held_out_na=561,
    ),
}

NA_TOKEN = "NA"
CULTURE_PREFIX = "LG"


class TraitMatrix(ModelStrict):
    """One released trait sheet: trait ids (and proteins), cultures, and the cells.

    ``values[i][j]`` is trait ``i`` in culture ``j``: the released float, or None for a
    released ``NA``. ``proteins`` is the ``protein`` column for the peptide-keyed
    sheets and None for the gene-keyed ones.
    """

    sheet: str
    traits: list[str]
    proteins: list[str] | None
    cultures: list[str]
    values: list[list[float | None]]

    def column(self, j: int) -> list[float | None]:
        """Every trait's cell in culture ``j``, in trait order."""
        return [row[j] for row in self.values]

    def n_na(self) -> int:
        """Released ``NA`` cells."""
        return sum(v is None for row in self.values for v in row)


def _cell_float(value: Any, where: str) -> float | None:
    """A released cell: a number, or None for the literal ``NA``; anything else raises."""
    if value == NA_TOKEN:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}: cell {value!r} is neither a number nor 'NA'")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{where}: cell {value!r} is not finite")
    return number


def read_trait_sheet(path: str | Path, spec: TraitSheet) -> TraitMatrix:
    """Read one trait sheet cell by cell; the header must be the spec's ids then LGs."""
    book = openpyxl.load_workbook(path, read_only=True)
    rows = book[spec.sheet].iter_rows(values_only=True)
    header = [str(h) for h in next(rows)]
    n_id = len(spec.id_columns)
    if tuple(header[:n_id]) != spec.id_columns:
        raise ValueError(f"{spec.sheet}: id columns {header[:n_id]}")
    cultures = header[n_id:]
    if not all(c.startswith(CULTURE_PREFIX) for c in cultures):
        raise ValueError(f"{spec.sheet}: a sample column does not start with 'LG'")
    if len(set(cultures)) != len(cultures):
        raise ValueError(f"{spec.sheet}: repeated culture columns")
    traits: list[str] = []
    proteins: list[str] = []
    values: list[list[float | None]] = []
    for row in rows:
        trait = row[0]
        if not isinstance(trait, str) or not trait:
            raise ValueError(f"{spec.sheet}: trait id {trait!r} is not a string")
        traits.append(trait)
        if n_id == 2:
            protein = row[1]
            if not isinstance(protein, str) or not protein:
                raise ValueError(f"{spec.sheet}: {trait} has protein {protein!r}")
            proteins.append(protein)
        if len(row) != len(header):
            raise ValueError(f"{spec.sheet}: {trait} has {len(row)} cells")
        values.append([_cell_float(v, f"{spec.sheet}/{trait}") for v in row[n_id:]])
    book.close()
    if len(set(traits)) != len(traits):
        raise ValueError(f"{spec.sheet}: repeated trait ids")
    return TraitMatrix(
        sheet=spec.sheet,
        traits=traits,
        proteins=proteins if n_id == 2 else None,
        cultures=cultures,
        values=values,
    )


def read_culture_strains(path: str | Path) -> dict[str, str]:
    """The metadata's ``culture`` -> ``strain`` (each culture once)."""
    book = openpyxl.load_workbook(path, read_only=True)
    rows = book["metadata"].iter_rows(values_only=True)
    header = next(rows)
    if tuple(header[:2]) != ("culture", "strain"):
        raise ValueError(f"metadata header starts {header[:2]}")
    strains: dict[str, str] = {}
    for row in rows:
        culture, strain = row[0], row[1]
        if not isinstance(culture, str) or not isinstance(strain, str):
            raise ValueError(f"metadata row {row[:2]} is not two strings")
        if culture in strains:
            raise ValueError(f"metadata repeats culture {culture}")
        strains[culture] = strain
    book.close()
    return strains


class GenotypeRelease(ModelStrict):
    """``fullGenotype``: polymorphism coordinates and each strain's 0/1/None calls."""

    chromosomes: list[str]
    positions: list[int]
    calls: dict[str, list[int | None]]

    def called_markers(self, strain: str) -> CalledMarkers:
        """The strain's called polymorphisms in genome order (``NA`` skipped)."""
        column = self.calls[strain]
        keep = [i for i, call in enumerate(column) if call is not None]
        return CalledMarkers(
            chromosomes=[self.chromosomes[i] for i in keep],
            positions=[self.positions[i] for i in keep],
            calls=[int(column[i]) for i in keep],  # type: ignore[arg-type]  # None filtered above
        )


GENOTYPE_ID_COLUMNS = ("CHROM", "POS", "REF", "ALT")


def read_full_genotype(path: str | Path) -> GenotypeRelease:
    """Read ``fullGenotype``; positions must strictly increase within each chromosome."""
    book = openpyxl.load_workbook(path, read_only=True)
    rows = book["fullGenotype"].iter_rows(values_only=True)
    header = [str(h) for h in next(rows)]
    if tuple(header[:4]) != GENOTYPE_ID_COLUMNS:
        raise ValueError(f"fullGenotype header starts {header[:4]}")
    strains = header[4:]
    if len(set(strains)) != len(strains):
        raise ValueError("fullGenotype repeats a strain column")
    chromosomes: list[str] = []
    positions: list[int] = []
    columns: list[list[int | None]] = [[] for _ in strains]
    for row in rows:
        chrom, pos = row[0], row[1]
        if not isinstance(chrom, str) or not isinstance(pos, int):
            raise ValueError(f"fullGenotype row {row[:2]}")
        chromosomes.append(chrom)
        positions.append(pos)
        for k, value in enumerate(row[4:]):
            if value == NA_TOKEN:
                columns[k].append(None)
            elif value in (0, 1) and not isinstance(value, bool):
                columns[k].append(int(value))
            else:
                raise ValueError(f"fullGenotype {chrom}:{pos} call {value!r}")
    book.close()
    seen: set[str] = set()
    for i, chrom in enumerate(chromosomes):
        if i and chrom == chromosomes[i - 1]:
            if positions[i] <= positions[i - 1]:
                raise ValueError(f"fullGenotype {chrom} is not in position order")
        else:
            if chrom in seen:
                raise ValueError(f"fullGenotype {chrom} is not contiguous")
            seen.add(chrom)
    return GenotypeRelease(
        chromosomes=chromosomes,
        positions=positions,
        calls=dict(zip(strains, columns, strict=True)),
    )


# --------------------------------------------------------------------------- #
# Genotype
# --------------------------------------------------------------------------- #
CROSS = "BY4716 x RM11-1a"
BY_PARENT = "BY4716"
RM_PARENT = "RM11-1a"
PARENT_BACKGROUND = {
    BY_PARENT: "BY4716, an S288C derivative (MATα lys2Δ0)",
    RM_PARENT: "RM11-1a (MATa leu2Δ0 ura3Δ0 ho::KAN)",
}
CALL_METHOD = (
    "RNA-seq genotype calls (GATK UnifiedGenotyper at the parental polymorphisms, "
    "GQ <= 40 or DP <= 4 missing) filtered to 25,590 markers, missing calls imputed "
    "from two flanking same-parent polymorphisms within 20 kb; released as Dataset EV2 "
    "sheet fullGenotype (0 = BY, 1 = RM, NA missing); NA cells uncalled"
)


def parent_assembly_refs() -> ParentAssemblyRefs:
    """The genomes-tier refs both parents are pinned to (a seam for hermetic tests)."""
    return ParentAssemblyRefs.from_tier(_data_root())


def build_parents(
    assemblies: ParentAssemblyRefs,
) -> tuple[SegregantParent, SegregantParent]:
    """BY4716 on the S288C reference; RM11-1a on its 1011-panel assembly (``AAA``)."""
    rm_id = PARENT_PETER_ID["RMx"]
    if rm_id is None or rm_id not in assemblies.index:
        raise RuntimeError(f"RM11-1a: Peter id {rm_id} is not in the member index")
    tarball = assemblies.tarball
    return (
        SegregantParent(
            name=BY_PARENT,
            peter_strain_id=None,
            assembly_ref=assemblies.s288c,
            engineered_background=PARENT_BACKGROUND[BY_PARENT],
        ),
        SegregantParent(
            name=RM_PARENT,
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
            engineered_background=PARENT_BACKGROUND[RM_PARENT],
        ),
    )


def segregant_genotype(
    release: GenotypeRelease,
    strain: str,
    parents: tuple[SegregantParent, SegregantParent],
) -> SegregantGenotype:
    """One strain's mosaic; re-expanding the blocks must reproduce its called column."""
    markers = release.called_markers(strain)
    blocks = encode_blocks(markers)
    if expand_blocks(blocks, markers) != markers.calls:
        raise ValueError(f"{strain}: block round trip does not reproduce the column")
    return SegregantGenotype(
        cross=CROSS,
        segregant_id=strain,
        parent_1=parents[0],
        parent_2=parents[1],
        blocks=blocks,
        call_method=CALL_METHOD,
        marker_matrix_sha256=GENOTYPE_SHA256,
    )


# --------------------------------------------------------------------------- #
# Phenotypes
# --------------------------------------------------------------------------- #
MEASUREMENT_TYPE: dict[SheetLayer, str] = {
    SheetLayer.transcript: "rnaseq_star_deseq2_rlog_combat_gene_length_log2",
    SheetLayer.protein: "swath_ms_openswath_mapdia_combat",
    SheetLayer.phosphopeptide: "tio2_swath_ms_openswath_mapdia_combat",
}
REGRESSION = (
    "per trait pair, both traits standardized over the samples measured for both, the "
    "response regressed on the predictor by robust linear regression (MM estimate, "
    "MASS::rlm); the residual of each culture as released"
)
LAYERS: dict[SheetLayer, tuple[MolecularLayer, MolecularLayer]] = {
    SheetLayer.protein_residual: (
        MolecularLayer.protein_abundance,
        MolecularLayer.transcript_abundance,
    ),
    SheetLayer.phospho_residual: (
        MolecularLayer.phosphopeptide_abundance,
        MolecularLayer.protein_abundance,
    ),
}
SINGLE_MEASUREMENT_SE_GAP = ProvenanceGap(
    field="protein_abundance_se",
    reason=ProvenanceGapReason.not_applicable_single_measurement,
    note="one record is one culture's released value; one measurement has no SE",
)


def _na_gap(field: str, keys: list[str]) -> ProvenanceGap:
    """The per-key gap for the traits the release prints as ``NA`` in this record."""
    return ProvenanceGap(
        field=field,
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=Provenance(
            source_uri=RELEASED_FILES[TRAITS_FILE].relpath,
            citation_key=CITATION_KEY,
            sha256=TRAITS_SHA256,
        ),
        keys=keys,
        note="the release prints 'NA' for these traits in this culture",
    )


def build_phenotype(
    layer: SheetLayer,
    matrix: TraitMatrix,
    cells: Sequence[float | None],
    replicate_id: str | None,
    *,
    n_replicates: Sequence[int] | None = None,
    standard_errors: Sequence[float | None] | None = None,
) -> Phenotype:
    """The leaf for one culture (or for the reference mean, ``replicate_id`` None).

    ``cells`` is aligned with ``matrix.traits``; None is a released ``NA`` (or, on the
    reference, a trait no BY4716 culture carries) and becomes a per-key gap.
    """
    values = {t: v for t, v in zip(matrix.traits, cells, strict=True) if v is not None}
    missing = [t for t, v in zip(matrix.traits, cells, strict=True) if v is None]
    if layer is SheetLayer.transcript:
        field = "expression_log2"
        gaps = [_na_gap(field, missing)] if missing else []
        return RNASeqLogExpressionPhenotype(
            expression_log2=values,
            measurement_type=MEASUREMENT_TYPE[layer],
            replicate_id=replicate_id,
            provenance_gaps=gaps,
        )
    if layer is SheetLayer.protein:
        gaps = [_na_gap("protein_abundance", missing)] if missing else []
        counts = (
            {t: 1 for t in values}
            if n_replicates is None
            else {
                t: n
                for t, n in zip(matrix.traits, n_replicates, strict=True)
                if t in values
            }
        )
        se: dict[str, float] | None = None
        if standard_errors is None:
            gaps.append(SINGLE_MEASUREMENT_SE_GAP)
        else:
            se = {
                t: s
                for t, s in zip(matrix.traits, standard_errors, strict=True)
                if s is not None and t in values
            }
            no_se = [t for t in values if t not in se]
            if no_se:
                gaps.append(
                    ProvenanceGap(
                        field="protein_abundance_se",
                        reason=ProvenanceGapReason.not_applicable_single_measurement,
                        keys=no_se,
                        note="one BY4716 culture carries the protein; one value has "
                        "no SE",
                    )
                )
        return ProteinAbundancePhenotype(
            protein_abundance=values,
            protein_abundance_se=se,
            n_replicates=counts,
            measurement_type=MEASUREMENT_TYPE[layer],
            replicate_id=replicate_id,
            provenance_gaps=gaps,
        )
    if matrix.proteins is None and layer in (
        SheetLayer.phosphopeptide,
        SheetLayer.phospho_residual,
    ):
        raise ValueError(f"{matrix.sheet}: a peptide sheet carries no protein column")
    if layer is SheetLayer.phosphopeptide:
        assert matrix.proteins is not None
        gaps = [_na_gap("phosphopeptide_abundance", missing)] if missing else []
        return PhosphopeptideAbundancePhenotype(
            phosphopeptide_abundance=values,
            phosphopeptides={
                t: Phosphopeptide.from_trait(t, p)
                for t, p in zip(matrix.traits, matrix.proteins, strict=True)
            },
            measurement_type=MEASUREMENT_TYPE[layer],
            replicate_id=replicate_id,
            provenance_gaps=gaps,
        )
    response, predictor = LAYERS[layer]
    proteins = matrix.proteins if matrix.proteins is not None else matrix.traits
    gaps = [_na_gap("residual", missing)] if missing else []
    return MolecularTraitResidualPhenotype(
        residual=values,
        trait_protein=dict(zip(matrix.traits, proteins, strict=True)),
        response_layer=response,
        predictor_layer=predictor,
        regression=REGRESSION,
        replicate_id=replicate_id,
        provenance_gaps=gaps,
    )


def reference_phenotype(
    layer: SheetLayer, matrix: TraitMatrix, by_columns: Sequence[int]
) -> Phenotype:
    """Per-trait mean over the BY4716 cultures (SE and n on the protein leaf)."""
    if not by_columns:
        raise ValueError(f"{matrix.sheet}: no BY4716 culture for the reference")
    means: list[float | None] = []
    counts: list[int] = []
    errors: list[float | None] = []
    for row in matrix.values:
        present = [row[j] for j in by_columns if row[j] is not None]
        numbers = [float(v) for v in present if v is not None]
        counts.append(len(numbers))
        means.append(statistics.fmean(numbers) if numbers else None)
        errors.append(
            statistics.stdev(numbers) / math.sqrt(len(numbers))
            if len(numbers) >= 2
            else None
        )
    if layer is SheetLayer.protein:
        return build_phenotype(
            layer, matrix, means, None, n_replicates=counts, standard_errors=errors
        )
    return build_phenotype(layer, matrix, means, None)


# --------------------------------------------------------------------------- #
# Mirror helpers
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/grossbachImpactGenomicVariation2022``."""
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


class HeldOutCulture(ModelStrict):
    """A released culture not stored: its strain, why, and its cells."""

    culture: str
    strain: str
    reason: str
    measured_cells: int
    na_cells: int


HELD_OUT_REASON = (
    "strain has no column in Dataset EV2 fullGenotype, so no SegregantGenotype can be "
    "stated (the genotype file covers 'the strains used in our study for QTL-mapping')"
)


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
class _Grossbach2022Dataset(ExperimentDataset):
    """One Grossbach 2022 trait sheet: one record per culture with a released genotype."""

    organism = Organism.scerevisiae
    layer: ClassVar[SheetLayer]
    default_root: ClassVar[str]

    def __init__(
        self,
        root: str | None = None,
        io_workers: int = 0,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Build (or open) the store; the root defaults to the class's dev root."""
        super().__init__(
            root or self.default_root, io_workers, transform, pre_transform, **kwargs
        )

    @property
    def sheet(self) -> TraitSheet:
        """The trait sheet this class stores and the counts it must reproduce."""
        return SHEETS[self.layer]

    @property
    def raw_file_names(self) -> list[str]:
        """The trait workbook, the culture metadata and the genotype workbook."""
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
        """Build one record per culture whose strain has a released genotype."""
        verify_raw_files(
            self.raw_dir,
            {name: released.sha256 for name, released in RELEASED_FILES.items()},
        )
        os.makedirs(self.preprocess_dir, exist_ok=True)
        spec = self.sheet
        matrix = read_trait_sheet(osp.join(self.raw_dir, TRAITS_FILE), spec)
        culture_strain = read_culture_strains(osp.join(self.raw_dir, METADATA_FILE))
        release = read_full_genotype(osp.join(self.raw_dir, GENOTYPE_FILE))
        check_matrix(matrix, spec, culture_strain)
        parents = build_parents(parent_assembly_refs())
        environment = grossbach_environment()
        by_columns = [
            j for j, c in enumerate(matrix.cultures) if culture_strain[c] == BY_PARENT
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
            phenotype_reference=reference_phenotype(self.layer, matrix, by_columns),
        )
        publication = Publication(doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}")

        held_out: list[HeldOutCulture] = []
        index_rows: list[dict[str, Any]] = []
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for culture, genotype, experiment in self._records(
                matrix, culture_strain, release, parents, environment, held_out
            ):
                txn.put(
                    f"{len(index_rows)}".encode(),
                    self._intern_record(experiment, reference, publication, itxn),
                )
                index_rows.append(
                    {
                        "culture": culture,
                        "strain": genotype.segregant_id,
                        "n_blocks": genotype.n_blocks,
                    }
                )
        env.close()
        interned_env.close()
        ledger = release_ledger(matrix, spec, held_out, len(index_rows))
        with open(osp.join(self.preprocess_dir, "ledger.json"), "w") as handle:
            json.dump(ledger, handle, indent=2)
        with open(osp.join(self.preprocess_dir, "measured_genes.json"), "w") as fh:
            json.dump(sorted(set(matrix.proteins or matrix.traits)), fh)
        pd.DataFrame(index_rows).to_csv(
            osp.join(self.preprocess_dir, "data.csv"), index=False
        )

    def _records(
        self,
        matrix: TraitMatrix,
        culture_strain: dict[str, str],
        release: GenotypeRelease,
        parents: tuple[SegregantParent, SegregantParent],
        environment: Environment,
        held_out: list[HeldOutCulture],
    ) -> Iterator[tuple[str, SegregantGenotype, Experiment]]:
        """``(culture, genotype, record)`` per stored culture, in column order."""
        genotypes: dict[str, SegregantGenotype] = {}
        for j, culture in enumerate(matrix.cultures):
            strain = culture_strain[culture]
            cells = matrix.column(j)
            if strain not in release.calls:
                n_na = sum(v is None for v in cells)
                held_out.append(
                    HeldOutCulture(
                        culture=culture,
                        strain=strain,
                        reason=HELD_OUT_REASON,
                        measured_cells=len(cells) - n_na,
                        na_cells=n_na,
                    )
                )
                continue
            if strain not in genotypes:
                genotypes[strain] = segregant_genotype(release, strain, parents)
            fields: dict[str, Any] = {
                "dataset_name": self.name,
                "genotype": genotypes[strain],
                "environment": environment,
                "phenotype": build_phenotype(self.layer, matrix, cells, culture),
            }
            yield culture, genotypes[strain], self.experiment_class(**fields)

    # ---- gene set ----------------------------------------------------------------
    @staticmethod
    def extract_systematic_gene_names(genotype: dict[str, Any]) -> list[str]:
        """Not applicable: a mosaic genotype has no gene-keyed perturbations."""
        raise NotImplementedError(
            "a SegregantGenotype carries no gene perturbations; compute_gene_set "
            "returns the released ids of the genes whose products are measured"
        )

    def compute_gene_set(self) -> GeneSet:
        """The released gene (or protein) ids of the sheet, written during process()."""
        with open(osp.join(self.preprocess_dir, "measured_genes.json")) as handle:
            genes = json.load(handle)
        if not genes:
            raise ValueError("the sheet names no gene")
        return GeneSet(genes)

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing happens inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Records are assembled inside process()."""
        raise NotImplementedError(f"{self.name} builds its records in process()")


def check_matrix(
    matrix: TraitMatrix, spec: TraitSheet, culture_strain: dict[str, str]
) -> None:
    """The sheet's trait, culture and NA counts are the release's.

    Every culture of the sheet must also be in the metadata.
    """
    unknown = sorted(set(matrix.cultures) - set(culture_strain))
    if unknown:
        raise ValueError(f"{spec.sheet}: cultures {unknown} are not in the metadata")
    observed = (len(matrix.traits), len(matrix.cultures), matrix.n_na())
    expected = (spec.n_traits, spec.n_cultures, spec.n_na_cells)
    if observed != expected:
        raise ValueError(
            f"{spec.sheet}: (traits, cultures, NA cells) {observed}, expected {expected}"
        )


def release_ledger(
    matrix: TraitMatrix,
    spec: TraitSheet,
    held_out: Sequence[HeldOutCulture],
    n_records: int,
) -> dict[str, Any]:
    """Released cells, stored values and gaps, held-out cultures: every cell counted.

    Refuses when the stored and held-out counts do not partition the release or do
    not match the spec.
    """
    cells = len(matrix.traits) * len(matrix.cultures)
    na = matrix.n_na()
    held_measured = sum(h.measured_cells for h in held_out)
    held_na = sum(h.na_cells for h in held_out)
    stored_values = cells - na - held_measured
    stored_gaps = na - held_na
    observed = (len(held_out), held_measured, held_na, n_records)
    expected = (
        spec.n_held_out_cultures,
        spec.n_held_out_measured,
        spec.n_held_out_na,
        spec.n_records,
    )
    if observed != expected:
        raise ValueError(
            f"{spec.sheet}: (held-out cultures, measured, NA, records) {observed}, "
            f"expected {expected}"
        )
    if n_records + len(held_out) != len(matrix.cultures):
        raise ValueError(
            f"{spec.sheet}: records and held-out do not partition cultures"
        )
    return {
        "sheet": spec.sheet,
        "released_traits": len(matrix.traits),
        "released_cultures": len(matrix.cultures),
        "released_cells": cells,
        "released_na_cells": na,
        "stored_records": n_records,
        "stored_values": stored_values,
        "stored_na_gaps": stored_gaps,
        "held_out_cultures": [h.model_dump() for h in held_out],
        "held_out_measured_cells": held_measured,
        "held_out_na_cells": held_na,
    }


@register_dataset
class TranscriptomeGrossbach2022Dataset(_Grossbach2022Dataset):
    """Grossbach 2022 ``transcriptome``: 150 cultures x 5,429 genes, normalized log2."""

    organism = Organism.scerevisiae
    layer = SheetLayer.transcript
    default_root = "data/torchcell/grossbach2022_transcriptome"

    def __init__(
        self,
        root: str = "data/torchcell/grossbach2022_transcriptome",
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
        return SegregantRNASeqLogExpressionExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return SegregantRNASeqLogExpressionExperimentReference


@register_dataset
class ProteomeGrossbach2022Dataset(_Grossbach2022Dataset):
    """Grossbach 2022 ``proteome``: 161 stored cultures x 1,862 proteins (SWATH-MS)."""

    organism = Organism.scerevisiae
    layer = SheetLayer.protein
    default_root = "data/torchcell/grossbach2022_proteome"

    def __init__(
        self,
        root: str = "data/torchcell/grossbach2022_proteome",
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


@register_dataset
class PhosphoproteomeGrossbach2022Dataset(_Grossbach2022Dataset):
    """Grossbach 2022 ``phosphopeptides``: 160 stored cultures x 2,116 phosphopeptides."""

    organism = Organism.scerevisiae
    layer = SheetLayer.phosphopeptide
    default_root = "data/torchcell/grossbach2022_phosphoproteome"

    def __init__(
        self,
        root: str = "data/torchcell/grossbach2022_phosphoproteome",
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
        return SegregantPhosphopeptideAbundanceExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return SegregantPhosphopeptideAbundanceExperimentReference


@register_dataset
class ProteinResidualGrossbach2022Dataset(_Grossbach2022Dataset):
    """Grossbach 2022 ``protein residuals``: protein on transcript, 150 x 1,857."""

    organism = Organism.scerevisiae
    layer = SheetLayer.protein_residual
    default_root = "data/torchcell/grossbach2022_protein_residual"

    def __init__(
        self,
        root: str = "data/torchcell/grossbach2022_protein_residual",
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
        return SegregantMolecularTraitResidualExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return SegregantMolecularTraitResidualExperimentReference


@register_dataset
class PhosphoResidualGrossbach2022Dataset(_Grossbach2022Dataset):
    """Grossbach 2022 ``phosphoresiduals``: phosphopeptide on protein, 150 x 879."""

    organism = Organism.scerevisiae
    layer = SheetLayer.phospho_residual
    default_root = "data/torchcell/grossbach2022_phospho_residual"

    def __init__(
        self,
        root: str = "data/torchcell/grossbach2022_phospho_residual",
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
        return SegregantMolecularTraitResidualExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return SegregantMolecularTraitResidualExperimentReference


DATASET_CLASSES: tuple[type[_Grossbach2022Dataset], ...] = (
    TranscriptomeGrossbach2022Dataset,
    ProteomeGrossbach2022Dataset,
    PhosphoproteomeGrossbach2022Dataset,
    ProteinResidualGrossbach2022Dataset,
    PhosphoResidualGrossbach2022Dataset,
)


def sourced_values() -> list[SourcedValue]:
    """Every ``paper.md`` quote the records rest on."""
    return list(SOURCED.values())


def release_sourced_values() -> list[SourcedValue]:
    """Every quote of a raw workbook's ``Description`` sheet the records rest on."""
    return list(RELEASE_SOURCED.values())


def verify_build(dataset_root: str, data_root: str | None = None) -> Any:
    """Verify one built store (L0-L4) and write its report; the gate ``--verify`` runs.

    The store is picked by the root's basename (one of the five ``default_root``
    slugs); a root that is none of them, or not under ``data_root``, refuses.
    """
    from torchcell.verification import runners

    data_root = data_root or _data_root()
    name = osp.basename(osp.normpath(dataset_root))
    spec = runners.SEGREGANT_MULTIOMICS_DATASETS.get(name)
    if spec is None:
        raise ValueError(f"{dataset_root} is not a Grossbach 2022 store root")
    if osp.normpath(osp.join(data_root, spec["root"])) != osp.normpath(dataset_root):
        raise ValueError(f"{dataset_root} is not {spec['root']} under {data_root}")
    return runners.verify_segregant_multiomics_dataset(name, data_root)


def main() -> None:
    """Build every Grossbach 2022 store under ``$DATA_ROOT/data/torchcell``."""
    data_root = _data_root()
    for cls in DATASET_CLASSES:
        dataset = cls(root=osp.join(data_root, cls.default_root))
        print(f"{cls.__name__}: len = {len(dataset)}")


if __name__ == "__main__":
    main()
