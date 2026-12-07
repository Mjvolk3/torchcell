# torchcell/datasets/scerevisiae/boer2010
# [[torchcell.datasets.scerevisiae.boer2010]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/boer2010
# Test file: tests/torchcell/datasets/scerevisiae/test_boer2010.py
"""Boer 2010 intracellular metabolome of nutrient-limited chemostats (LC-MS/MS).

Boer, Crutchfield, Bradley, Botstein and Rabinowitz, "Growth-limiting Intracellular
Metabolites in Yeast Growing under Diverse Nutrient Limitations", Mol Biol Cell 21:198
(2010), doi 10.1091/mbc.e09-07-0597. Three isogenic FY (S288C) strains were grown in
chemostats under five limiting nutrients (glucose, ammonium, phosphate, leucine,
uracil) at about five dilution rates each, and every chemostat was sampled four times
for LC-MS/MS of 106 metabolite columns.

ONE RECORD PER RELEASED SAMPLE, AND NO VALUE IS AVERAGED. Supplemental Data Set 2
(``si/si7.txt`` in the raw mirror) releases the normalized ion count of every metabolite
in every sample, one row per sample. Each row is one ``MetaboliteExperiment``:
``metabolite_level = {released column header -> normalized ion count}``,
``n_replicates = {header -> 1}``, ``metabolite_level_se = None`` (one sample has no
dispersion) and ``replicate_id`` = the row label verbatim (``NH4_0.055_filter_b``).
The 104 experimental rows AND the 32 rows of the phosphate-limited reference chemostats
are records: 136 rows -> 136 records, nothing dropped, nothing merged. In month 8 the
reference chemostats are released a second time as the experimental rows
``PO4_0.056_*`` and ``PO4_0.061_*``; the two copies agree on most columns and not all,
and both are stored as released.

THE VALUES ARE STORED AS RELEASED, FLOOR INCLUDED. The authors set absent peaks and
normalized ion counts below 300 to 300 (``SOURCED_VALUES["floor"]``), so a stored 300 is
a censored value, and 2,401 of the 14,416 released cells sit at it. The phenotype class
has no censoring field; the floor is a property of ``measurement_type`` and is stated
there.

TWO HARVEST METHODS ARE TWO MEASUREMENT TYPES. Every chemostat was sampled by vacuum
filtration (``Method = filter``) and by methanol quenching followed by centrifugation
(``Method = pellet``). Yields of nucleotides differ between the two, and the authors
form ratios only within a method, so the method is part of ``measurement_type`` and the
two are never one quantity.

THE REFERENCE IS A SUMMARY, AND IT SAYS SO. The authors convert a sample to a relative
concentration by dividing it by the phosphate-limited reference sample "matched for
date of analysis and methanol quenching or vacuum filtration", and each experimental
sample is paired to two reference samples. In the release that pairing is the rows with
``Exp/Ref = ref`` sharing the sample's ``Month``, ``Which`` and ``Method``, exactly two
per sample (``process()`` refuses any other count). ``phenotype_reference`` is the mean
of those two rows with ``SD / sqrt(2)`` and ``n_replicates = 2``, ``replicate_id = None``;
the two rows it summarizes are themselves records, and a reference row's own reference
is the pair it belongs to. ``environment_reference`` is the phosphate-limited medium at
the mean of the two rows' released dilution rates. The ratio itself is a modeling-time
derivation and is not stored.

GENOTYPE. ``SOURCED_VALUES["strains"]`` names the three strains. The prototroph DBY11069
(glucose, ammonium and phosphate limitation, and the reference chemostats) is the
reference strain and its records carry an empty genotype. The leucine auxotroph DBY11167
and the uracil auxotroph DBY7284 each carry one ``ReleasedIdentifierPerturbation`` on
the gene symbol the paper writes (``leu2``, ``ura3``), with the strain name in
``strain_label`` and the allele designation (``leu2Δ1``, ``ura3-52``) in
``identifier_kind``. No genome or synonym table is consulted. The paper names each
allele and does not state what it removes or changes, so ``released_kind`` is a typed
gap: the delta of ``leu2Δ1`` marks a deletion allele, and ``ReleasedKind.deletion``
("the gene is deleted") would claim an extent the paper does not state.

THE LEU2 ALLELE COMES FROM A RE-OCR. The MinerU text of the paper (``paper.md``)
replaced every symbol-font glyph with a control byte, so the leucine strain reads
``MATa leu2``, the byte 0x08, ``1`` there (``STRAIN_QUOTE`` keeps the byte, and every
other paper quote stays pinned to ``paper.md``). By owner ruling, the allele alone is
quoted from the versioned re-OCR of ``paper.pdf`` (MinerU 4.2.3, image OCR, 300 DPI),
``ocr/mineru-4.2.3-standard-ocr-dpi300/paper.md``, which prints the glyph as
the LaTeX command for a capital delta (``SOURCED_VALUES["leu2_allele"]``).

ENVIRONMENT. One ``Media`` per limiting nutrient from SI Table S4 (grams per liter),
each component sourced to its table row in ``si/si2.md``; the vitamin and mineral mix is
deferred by the table to Saldanha et al. 2004, which is not mirrored, so it is a
``composition_deferred`` component. pH 5.0 is an ``EnvironmentPhysicalPerturbation``;
the cultures were sparged with air (aerobic). ``dilution_rate_per_hour`` is the row's
released ``Gr`` value. The growth temperature is stated nowhere in the paper or SI (every
degree value is an extraction or autosampler setting), so it is a typed gap.

WHAT THE RELEASE CARRIES THAT IS NOT STORED (counted by
``experiments/database/scripts/boer2010_release_inventory.py``):

- Data Set 1 (``si6.txt``), 25 condition rows by 106 metabolites of mean-centered log2
  ratios: an aggregate (median of eight sample-over-reference ratios per condition) of
  the samples stored here, left to modeling time like every released mean of released
  replicates. It is also the only file with KEGG ids, under partly different metabolite
  spellings, which is why ``target_metabolite_ids`` is a deferred gap.
- Table S2 (``si4.xls``), 12 batch cultures by 125 compounds of raw ion counts comparing
  extraction methods: HELD OUT, 12 released profiles. The legend says "using yeast
  growing exponentially in glucose minimal media" and names no strain, so no genotype
  can be stated (constitution principle 2: an identity the release does not state).
  ``SOURCED_VALUES["table_s2_held_out"]`` quotes the legend, and
  ``release_accounting.json`` counts the held-out profiles.
- Table S3 (``si5.xls``), 25 condition rows of culture properties (Klett, cell count,
  cell volume, residual nutrient) as average and SD: not metabolite levels.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import os.path as osp
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from torchcell.data import (
    ExperimentDataset,
    Organism,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.schema import (
    SGD_S288C_NAMESPACE,
    ComponentDefinition,
    Compound,
    Concentration,
    ConcentrationUnit,
    Environment,
    EnvironmentPhysicalPerturbation,
    Experiment,
    ExperimentReference,
    Genotype,
    Media,
    MediaComponent,
    MediaComponentRole,
    MetaboliteExperiment,
    MetaboliteExperimentReference,
    MetabolitePhenotype,
    PhysicalFactor,
    Publication,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
)
from torchcell.datasets.dataset_registry import register_dataset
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

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

DOI = "10.1091/mbc.e09-07-0597"
CITATION_KEY = "boerGrowthlimitingIntracellularMetabolites2010"

# The mirrored OCR markdown every quote below is anchored to (library mirror).
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "454e2a04122c437665895fcb2ce2b47dacae1a8d3d28a77ae90f2f6e121bf701"
SI_MD = "si/si2.md"
SI_MD_SHA256 = "c257fdf93fdf42356d117233f68c5a9a1486ea3a901aa338df334d6e6072b138"
#: The versioned re-OCR of ``paper.pdf`` (MinerU 4.2.3, image OCR, 300 DPI), written
#: beside ``paper.md``. Quoted for the DBY11167 allele only (owner ruling).
PAPER_REOCR_MD = "ocr/mineru-4.2.3-standard-ocr-dpi300/paper.md"
PAPER_REOCR_MD_SHA256 = (
    "23d2e419fec2eb7e2a03d4a66bb88586ac66f14ec6813380985a47c52bccb0b6"
)

# Supplemental Data Set 2, the one raw file this loader consumes (raw mirror).
DATASET2_NAME = "si7.txt"
DATASET2_RELPATH = f"si/{DATASET2_NAME}"
DATASET2_SHA256 = "9104f7fa0a24d3bd34f58f542ec9151009ff3e1d1ab6e0723b0b25cbbd478e6c"
DATASET2_SOURCE_URL = (
    "https://pmc-oa-opendata.s3.amazonaws.com/PMC2801714.1/E09-07-0597_Data_Set_2.txt"
)

#: The six sample-description columns of Data Set 2, after the unnamed label column.
META_COLUMNS: tuple[str, ...] = ("Month", "Which", "Gr", "Nutr", "Exp/Ref", "Method")

#: ``Nutr`` code of an experimental row -> the limiting nutrient (a Table S4 column).
NUTRIENT_CODES: dict[str, str] = {
    "GLU": "glucose",
    "NH4": "ammonium",
    "PO4": "phosphate",
    "LEU": "leucine",
    "URA": "uracil",
}
#: ``Nutr`` codes of the phosphate-limited reference chemostats, one per analysis run.
REFERENCE_CODES: frozenset[str] = frozenset({"R", "R2", "R3"})
REFERENCE_LIMITATION = "phosphate"

#: ``Method`` cell -> what the stored number is. Both are normalized ion counts with a
#: floor of 300; the harvest method differs and the two are never compared directly.
MEASUREMENT_TYPES: dict[str, str] = {
    "filter": "lcms_ms_normalized_ion_count_floor_300_vacuum_filtration",
    "pellet": "lcms_ms_normalized_ion_count_floor_300_methanol_quench_pellet",
}

#: The strain grown under each limiting nutrient (``SOURCED_VALUES["strains"]``).
REFERENCE_STRAIN = "DBY11069"
STRAIN_BY_LIMITATION: dict[str, str] = {
    "glucose": REFERENCE_STRAIN,
    "ammonium": REFERENCE_STRAIN,
    "phosphate": REFERENCE_STRAIN,
    "leucine": "DBY11167",
    "uracil": "DBY7284",
}

#: Table S2 (``si4.xls``, ``Raw_data`` tab): 12 cultures (3 per harvest x solvent
#: condition) by 125 compounds, held out because the legend names no strain.
TABLE_S2_HELD_OUT_PROFILES = 12

#: Reference samples each sample is paired to (``SOURCED_VALUES["reference_pairing"]``).
REFERENCE_SAMPLES_PER_SAMPLE = 2
CULTURE_PH = 5.0


# --------------------------------------------------------------------------- #
# Sourced metadata: every hardcoded value is anchored to a verbatim quote.
# --------------------------------------------------------------------------- #
_PAPER = Provenance(
    source_uri=PAPER_MD,
    citation_key=CITATION_KEY,
    sha256=PAPER_MD_SHA256,
    method="MinerU OCR of the publisher PDF (mirrored artifact)",
)
_SI = Provenance(
    source_uri=SI_MD,
    citation_key=CITATION_KEY,
    sha256=SI_MD_SHA256,
    method="MinerU OCR of the supporting-information PDF (mirrored artifact)",
)
_PAPER_REOCR = Provenance(
    source_uri=PAPER_REOCR_MD,
    citation_key=CITATION_KEY,
    sha256=PAPER_REOCR_MD_SHA256,
    method="MinerU 4.2.3 image OCR of the publisher PDF at 300 DPI (versioned re-OCR "
    "beside paper.md)",
)


def _sv(value: Any, quote: str, note: str | None = None) -> SourcedValue:
    """A ``SourcedValue`` anchored to the mirrored ``paper.md`` by sha256."""
    return SourcedValue(value=value, provenance=_PAPER, quote=quote, note=note)


def _si_sv(value: Any, quote: str, note: str | None = None) -> SourcedValue:
    """A ``SourcedValue`` anchored to the mirrored ``si/si2.md`` by sha256."""
    return SourcedValue(value=value, provenance=_SI, quote=quote, note=note)


#: The strain sentence, verbatim. ``\x08`` is the control byte the OCR wrote where the
#: PDF has a symbol-font glyph between ``leu2`` and ``1``.
STRAIN_QUOTE = (
    "Three isogenic FY derivative strains (Winston et al., 1995) were used: for "
    "carbon, nitrogen, and phosphorus limitation, the prototrophic strain DBY11069 "
    "(MATa); for leucine limitation, the leucine auxotroph DBY11167 (MATa leu2\x081); "
    "and for uracil limitation, the uracil auxotroph DBY7284 (MATa ura3-52)."
)
#: The DBY11167 allele, verbatim from the re-OCR (line 43), which keeps the glyph.
LEU2_ALLELE = "leu2Δ1"
LEU2_ALLELE_QUOTE = (
    "for leucine limitation, the leucine auxotroph DBY11167 (MATa leu2 $\\Delta$ 1)"
)

SOURCED_VALUES: dict[str, SourcedValue] = {
    "strains": _sv(
        dict(STRAIN_BY_LIMITATION),
        STRAIN_QUOTE,
        note="carbon = glucose, nitrogen = ammonium, phosphorus = phosphate; the "
        "reference chemostats are phosphate limited, so they are DBY11069. The "
        "byte 0x08 between 'leu2' and '1' is a glyph this OCR lost; the allele is "
        "quoted from the re-OCR in SOURCED_VALUES['leu2_allele']",
    ),
    "leu2_allele": SourcedValue(
        value=LEU2_ALLELE,
        provenance=_PAPER_REOCR,
        quote=LEU2_ALLELE_QUOTE,
        note="the re-OCR writes the glyph paper.md lost as LaTeX '$\\Delta$'; the "
        "allele designation is leu2, delta, 1",
    ),
    "culture": _sv(
        {"ph": CULTURE_PH, "aerobicity": "aerobic", "mode": "chemostat"},
        "Cultures were grown in continuous mode in 500-ml chemostats (Sixfors; "
        "Infors AG, Bottmingen, Switzerland), with a working volume of 300 ml. "
        "Cultures were stirred at 400 rpm, sparged with five standard liters per "
        "minute of humidified air, and maintained at pH 5.0 with the automatic "
        "addition of 0.1 or 0.2 M KOH.",
    ),
    "media_table": _sv(
        "SI Table S4",
        "Media composition was adapted from Brauer et al. (2008) and can be found "
        "in Supplemental Table S4.",
    ),
    "sampling": _sv(
        4,
        "Each chemostat was sampled for metabolites four times over the course of 2 d.",
        note="four rows per chemostat in Data Set 2: two per harvest method",
    ),
    "methods": _sv(
        sorted(MEASUREMENT_TYPES),
        "Two sampling methods were performed, each once per day:",
        note="'filter' = the vacuum filtering method, 'pellet' = the methanol "
        "quenching method, whose cells are collected by centrifugation",
    ),
    "floor": _sv(
        300,
        "After normalization, absent values (where no peak was detected) and "
        "normalized ion counts below 300 were set to 300 to remove variation in "
        "compounds that were near the limit of detection.",
    ),
    "dataset2": _sv(
        DATASET2_NAME,
        "Normalized ion counts for each metabolite in every sample are provided in "
        "Supplemental Dataset 2.",
    ),
    "reference_matching": _sv(
        ["Month", "Method"],
        "Normalized ion counts were then converted to relative concentrations by "
        "dividing the value for the experimental samples by the corresponding "
        "value from the phosphorus-limited reference chemostat (matched for date "
        "of analysis and methanol quenching or vacuum filtration):",
        note="in Data Set 2 the matched reference rows share the sample's Month, "
        "Which and Method",
    ),
    "reference_pairing": _sv(
        REFERENCE_SAMPLES_PER_SAMPLE,
        "Because each experimental chemostat was sampled four times, and each "
        "experimental sample was paired to two independent phosphorus-limited "
        "reference samples, this gave eight values for each condition.",
    ),
    "dataset2_legend": _si_sv(
        "normalized ion counts, floor 300",
        "Dataset 2. Normalized ion counts for each metabolite in every sample. Rows "
        "are samples and columns are the measured metabolites. Values of less than "
        "300 normalized ion counts have been set to a floor of 300.",
    ),
    "table_s4_units": _si_sv("g/L", "Table S4. Media composition (in grams per liter)"),
    "table_s2_held_out": _si_sv(
        TABLE_S2_HELD_OUT_PROFILES,
        "A two-by-two comparison of cell harvesting method (“MeOH quench” versus "
        "“filters”) and extraction solvent composition (“MeOH” versus “ACN”) was "
        "performed, using yeast growing exponentially in glucose minimal media (N = "
        "3 independent cultures for each condition).",
        note="Table S2 (si4.xls, Raw_data tab) releases 12 cultures by 125 compounds "
        "of raw ion counts; the legend names no strain, so no genotype can be stated "
        "and the 12 profiles are held out (constitution principle 2)",
    ),
}

_TEMPERATURE_GAP = ProvenanceGap(
    field="temperature",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_PAPER,
    note="the growth temperature is stated nowhere in the paper or the SI; every "
    "degree value is an extraction, centrifuge or autosampler setting. The paper "
    "defers only the media composition to Brauer et al. 2008",
)
_SE_GAP = ProvenanceGap(
    field="metabolite_level_se",
    reason=ProvenanceGapReason.not_applicable_single_measurement,
    note="the record is one released sample; it has no dispersion of its own",
)
_TARGET_IDS_GAP = ProvenanceGap(
    field="target_metabolite_ids",
    reason=ProvenanceGapReason.deferred_pending_source_review,
    note="Data Set 2 names its columns and gives no identifier. Data Set 1 "
    "(si/si6.txt) gives a KEGG id per metabolite under partly different spellings; "
    "the column-to-KEGG and KEGG-to-Yeast9 joins are a follow-up, never guessed",
)

_RELEASED_KIND_GAPS: dict[str, ProvenanceGap] = {
    "ura3": ProvenanceGap(
        field="released_kind",
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=_PAPER,
        note="the paper calls DBY7284 a uracil auxotroph and names the allele "
        "ura3-52; it does not state what the allele is",
    ),
    "leu2": ProvenanceGap(
        field="released_kind",
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=_PAPER_REOCR,
        note="the paper calls DBY11167 a leucine auxotroph and names the allele "
        "leu2Δ1; the delta marks a deletion allele, and the paper does not state "
        "what it removes (the whole gene or a segment), which released_kind "
        "'deletion' would claim",
    ),
}
_IDENTIFIER_KINDS: dict[str, str] = {
    "ura3": "gene symbol of the allele designation 'ura3-52' (Materials and Methods)",
    "leu2": f"gene symbol of the allele designation '{LEU2_ALLELE}' (Materials and "
    "Methods)",
}
#: The gene symbol each auxotrophic strain's allele designation is written on.
AUXOTROPHY_GENE: dict[str, str] = {"DBY11167": "leu2", "DBY7284": "ura3"}


# --------------------------------------------------------------------------- #
# The media: SI Table S4, one column per limiting nutrient, in grams per liter
# --------------------------------------------------------------------------- #
#: Table S4's column order.
TABLE_S4_COLUMNS: tuple[str, ...] = (
    "ammonium",
    "phosphate",
    "glucose",
    "leucine",
    "uracil",
)


class TableS4Row(BaseModel):
    """One compound row of SI Table S4: its name, role, amounts and verbatim row."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    compound: str
    role: MediaComponentRole
    grams_per_liter: tuple[float | None, ...]
    quote: str


_BULK = MediaComponentRole.bulk_salt
TABLE_S4: tuple[TableS4Row, ...] = (
    TableS4Row(
        compound="calcium chloride dihydrate",
        role=_BULK,
        grams_per_liter=(0.10, 0.10, 0.10, 0.10, 0.10),
        quote="<tr><td> $CaCl_2 \\cdot 2H_2O$ </td><td>0.10</td><td>0.10</td>"
        "<td>0.10</td><td>0.10</td><td>0.10</td></tr>",
    ),
    TableS4Row(
        compound="sodium chloride",
        role=_BULK,
        grams_per_liter=(0.10, 0.10, 0.10, 0.10, 0.10),
        quote="<tr><td>NaCl</td><td>0.10</td><td>0.10</td><td>0.10</td><td>0.10</td>"
        "<td>0.10</td></tr>",
    ),
    TableS4Row(
        compound="magnesium sulfate heptahydrate",
        role=_BULK,
        grams_per_liter=(0.50, 0.50, 0.50, 0.50, 0.50),
        quote="<tr><td> $MgSO_4 \\cdot 7H_2O$ </td><td>0.50</td><td>0.50</td>"
        "<td>0.50</td><td>0.50</td><td>0.50</td></tr>",
    ),
    TableS4Row(
        compound="potassium dihydrogen phosphate",
        role=_BULK,
        grams_per_liter=(1.0, 0.010, 1.0, 1.0, 1.0),
        quote="<tr><td> $KH_2PO_4$ </td><td>1.0</td><td>0.010</td><td>1.0</td>"
        "<td>1.0</td><td>1.0</td></tr>",
    ),
    TableS4Row(
        compound="potassium chloride",
        role=_BULK,
        grams_per_liter=(None, 1.0, None, None, None),
        quote="<tr><td>KCl</td><td></td><td>1.0</td><td></td><td></td><td></td></tr>",
    ),
    TableS4Row(
        compound="ammonium sulfate",
        role=MediaComponentRole.nitrogen_source,
        grams_per_liter=(0.050, 5.0, 5.0, 5.0, 5.0),
        quote="<tr><td> $(NH4)_2SO_4$ </td><td>0.050</td><td>5.0</td><td>5.0</td>"
        "<td>5.0</td><td>5.0</td></tr>",
    ),
    TableS4Row(
        compound="glucose",
        role=MediaComponentRole.carbon_source,
        grams_per_liter=(21.0, 22.0, 0.8, 22.0, 22.0),
        quote="<tr><td>Glucose</td><td>21</td><td>22</td><td>0.8</td><td>22</td>"
        "<td>22</td></tr>",
    ),
    TableS4Row(
        compound="leucine",
        role=MediaComponentRole.amino_acid,
        grams_per_liter=(None, None, None, 0.011, None),
        quote="<tr><td>Leucine</td><td></td><td></td><td></td><td>0.011</td>"
        "<td></td></tr>",
    ),
    TableS4Row(
        compound="uracil",
        role=MediaComponentRole.nucleobase,
        grams_per_liter=(None, None, None, None, 0.0026),
        quote="<tr><td>Uracil</td><td></td><td></td><td></td><td></td>"
        "<td>0.0026</td></tr>",
    ),
)

VITAMINS_QUOTE = (
    '<tr><td>Vitamins and minerals</td><td colspan="5">As described previously '
    "(Saldanha et al, 2004)</td></tr>"
)


def _medium(limitation: str) -> Media:
    """The Table S4 medium of one limiting nutrient, every amount in g/L."""
    column = TABLE_S4_COLUMNS.index(limitation)
    components: list[MediaComponent] = []
    for row in TABLE_S4:
        amount = row.grams_per_liter[column]
        if amount is None:
            continue
        components.append(
            MediaComponent(
                compound=resolved_compound(row.compound),
                role=row.role,
                concentration=Concentration(
                    value=amount, unit=ConcentrationUnit.g_per_l
                ),
                provenance=[
                    _si_sv(amount, row.quote),
                    SOURCED_VALUES["table_s4_units"],
                ],
            )
        )
    components.append(
        MediaComponent(
            compound=Compound(name="vitamins and minerals (Saldanha et al. 2004)"),
            role=MediaComponentRole.other,
            definition=ComponentDefinition.composition_deferred,
            provenance=[_si_sv("Saldanha et al, 2004", VITAMINS_QUOTE)],
            note="Table S4 defers the vitamin and trace-mineral mix to Saldanha et "
            "al. 2004, which is not mirrored; neither identity nor amount is listed",
        )
    )
    return Media(
        name=f"Boer 2010 {limitation}-limited chemostat medium (SI Table S4)",
        state="liquid",
        is_synthetic=True,
        components=components,
        provenance=[SOURCED_VALUES["media_table"]],
    )


#: One medium per limiting nutrient. Loader-local on purpose: ``media.py`` is a value
#: surface of the served graph.
MEDIA: dict[str, Media] = {name: _medium(name) for name in TABLE_S4_COLUMNS}


def build_environment(limitation: str, dilution_rate_per_hour: float) -> Environment:
    """A chemostat of one limiting nutrient at one dilution rate; pH 5.0, aerobic."""
    return Environment(
        media=MEDIA[limitation],
        temperature=None,
        perturbations=[
            EnvironmentPhysicalPerturbation(
                factor=PhysicalFactor.ph,
                magnitude=Concentration(value=CULTURE_PH, unit=ConcentrationUnit.ph),
            )
        ],
        aerobicity="aerobic",
        dilution_rate_per_hour=dilution_rate_per_hour,
        provenance_gaps=[_TEMPERATURE_GAP],
    )


def build_genotype(strain: str) -> Genotype:
    """The strain's difference from the prototroph DBY11069, as the paper names it."""
    if strain == REFERENCE_STRAIN:
        return Genotype(perturbations=[])
    gene = AUXOTROPHY_GENE[strain]
    return Genotype(
        perturbations=[
            ReleasedIdentifierPerturbation(
                systematic_gene_name=gene,
                perturbed_gene_name=gene,
                gene_namespace=SGD_S288C_NAMESPACE,
                identifier_kind=_IDENTIFIER_KINDS[gene],
                strain_label=strain,
                released_kind=None,
                provenance_gaps=[_RELEASED_KIND_GAPS[gene]],
            )
        ]
    )


# --------------------------------------------------------------------------- #
# Data Set 2
# --------------------------------------------------------------------------- #
class SampleRow(BaseModel):
    """One sample row of Data Set 2, every cell as released."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    row_index: int
    label: str
    month: int
    which: str
    growth_rate: float
    nutrient_code: str
    role: str
    method: str
    levels: dict[str, float]

    @property
    def is_reference(self) -> bool:
        """True for a row of a phosphate-limited reference chemostat."""
        return self.role == "ref"

    @property
    def limitation(self) -> str:
        """The limiting nutrient of the row's chemostat."""
        if self.is_reference:
            return REFERENCE_LIMITATION
        return NUTRIENT_CODES[self.nutrient_code]

    @property
    def strain(self) -> str:
        """The strain grown in the row's chemostat."""
        return STRAIN_BY_LIMITATION[self.limitation]

    @property
    def pairing_key(self) -> tuple[int, str, str]:
        """``(Month, Which, Method)``: what a sample shares with its reference rows."""
        return (self.month, self.which, self.method)


def read_dataset2(path: str | Path) -> list[SampleRow]:
    """Parse Data Set 2 into one ``SampleRow`` per released row, in file order.

    Nothing is skipped: a row with the wrong field count, a blank or non-finite cell,
    an unknown code, a repeated label or a repeated column header raises.
    """
    with open(path, newline="", encoding="ascii") as handle:
        table = list(csv.reader(handle, delimiter="\t"))
    header = table[0]
    n_meta = len(META_COLUMNS)
    if header[0] != "" or tuple(header[1 : 1 + n_meta]) != META_COLUMNS:
        raise ValueError(
            f"unexpected Data Set 2 header: {header[: 1 + n_meta]!r}, expected "
            f"an unnamed label column then {META_COLUMNS!r}"
        )
    metabolites = header[1 + n_meta :]
    if not metabolites or len(set(metabolites)) != len(metabolites):
        raise ValueError("Data Set 2 metabolite column headers are empty or repeat")
    rows: list[SampleRow] = []
    labels: set[str] = set()
    for row_index, cells in enumerate(table[1:]):
        if len(cells) != len(header):
            raise ValueError(
                f"Data Set 2 row {row_index} has {len(cells)} fields, the header "
                f"has {len(header)}"
            )
        label = cells[0]
        if not label or label in labels:
            raise ValueError(f"Data Set 2 row label {label!r} is blank or repeats")
        labels.add(label)
        month, which, growth_rate, code, role, method = cells[1 : 1 + n_meta]
        if role not in ("exp", "ref") or method not in MEASUREMENT_TYPES:
            raise ValueError(f"{label}: unknown Exp/Ref {role!r} or Method {method!r}")
        if (role == "ref") != (code in REFERENCE_CODES) or (
            role == "exp" and code not in NUTRIENT_CODES
        ):
            raise ValueError(f"{label}: Nutr {code!r} disagrees with Exp/Ref {role!r}")
        levels = {
            name: float(cell)
            for name, cell in zip(metabolites, cells[1 + n_meta :], strict=True)
        }
        bad = [name for name, value in levels.items() if not math.isfinite(value)]
        if bad:
            raise ValueError(f"{label}: non-finite cells {bad}")
        rows.append(
            SampleRow(
                row_index=row_index,
                label=label,
                month=int(month),
                which=which,
                growth_rate=float(growth_rate),
                nutrient_code=code,
                role=role,
                method=method,
                levels=levels,
            )
        )
    return rows


class ReferenceSummary(BaseModel):
    """The reference rows one sample is paired to, summarized per metabolite."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    labels: tuple[str, ...]
    method: str
    dilution_rate_per_hour: float
    mean: dict[str, float]
    se: dict[str, float]
    n: int


def reference_summaries(
    rows: Sequence[SampleRow],
) -> dict[tuple[int, str, str], ReferenceSummary]:
    """``{(Month, Which, Method): summary}`` over the reference rows of each key.

    Every key holds exactly ``REFERENCE_SAMPLES_PER_SAMPLE`` rows (the paper's two
    independent reference chemostats); another count raises. The summary is the mean,
    ``SD / sqrt(n)`` with the sample SD, and the mean released dilution rate.
    """
    grouped: dict[tuple[int, str, str], list[SampleRow]] = {}
    for row in rows:
        if row.is_reference:
            grouped.setdefault(row.pairing_key, []).append(row)
    summaries: dict[tuple[int, str, str], ReferenceSummary] = {}
    for key, members in grouped.items():
        n = len(members)
        if n != REFERENCE_SAMPLES_PER_SAMPLE:
            raise ValueError(
                f"reference key {key} has {n} rows "
                f"({[m.label for m in members]}), expected "
                f"{REFERENCE_SAMPLES_PER_SAMPLE}"
            )
        mean: dict[str, float] = {}
        se: dict[str, float] = {}
        for name in members[0].levels:
            values = [member.levels[name] for member in members]
            center = sum(values) / n
            variance = sum((value - center) ** 2 for value in values) / (n - 1)
            mean[name] = center
            se[name] = math.sqrt(variance) / math.sqrt(n)
        summaries[key] = ReferenceSummary(
            labels=tuple(member.label for member in members),
            method=members[0].method,
            dilution_rate_per_hour=sum(m.growth_rate for m in members) / n,
            mean=mean,
            se=se,
            n=n,
        )
    return summaries


@register_dataset
class MetabolomeBoer2010Dataset(ExperimentDataset):
    """Boer 2010 chemostat metabolome: one record per released Data Set 2 sample."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/metabolome_boer2010",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        genome: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset. ``genome`` is accepted for the registry's uniform
        constructor and never read: no identifier is resolved at load time.
        """
        self.genome = genome
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return MetaboliteExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return MetaboliteExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """Supplemental Data Set 2, required before processing."""
        return [DATASET2_NAME]

    # ---- retrieval ------------------------------------------------------------ #
    def download(self) -> None:
        """Link Data Set 2 from the sha256-verified raw mirror; no network path here.

        The mirror copy was captured from the PMC open-data bucket
        (``DATASET2_SOURCE_URL``, recorded in the mirror's ``manifest.json``).
        """
        os.makedirs(self.raw_dir, exist_ok=True)
        dest = osp.join(self.raw_dir, DATASET2_NAME)
        if osp.exists(dest):
            return
        source = (
            Path(os.environ["DATA_ROOT"])
            / "torchcell-raw"
            / CITATION_KEY
            / DATASET2_RELPATH
        )
        if not source.exists():
            raise FileNotFoundError(
                f"raw mirror file {source} is absent; it was retrieved from "
                f"{DATASET2_SOURCE_URL} (sha256 {DATASET2_SHA256})"
            )
        link_verified(source, dest, DATASET2_SHA256)
        log.info("Linked %s from the raw mirror (sha256 verified)", DATASET2_NAME)

    # ---- record builders ------------------------------------------------------ #
    @staticmethod
    def _sample_phenotype(row: SampleRow) -> MetabolitePhenotype:
        """One sample's normalized ion counts, verbatim: n = 1 and no dispersion."""
        return MetabolitePhenotype(
            metabolite_level=dict(row.levels),
            metabolite_level_se=None,
            n_replicates=dict.fromkeys(row.levels, 1),
            measurement_type=MEASUREMENT_TYPES[row.method],
            target_metabolite_ids=None,
            replicate_id=row.label,
            provenance_gaps=[_SE_GAP, _TARGET_IDS_GAP],
        )

    @staticmethod
    def _reference_phenotype(summary: ReferenceSummary) -> MetabolitePhenotype:
        """The paired reference rows' mean, ``SD / sqrt(n)`` and ``n``."""
        return MetabolitePhenotype(
            metabolite_level=dict(summary.mean),
            metabolite_level_se=dict(summary.se),
            n_replicates=dict.fromkeys(summary.mean, summary.n),
            measurement_type=MEASUREMENT_TYPES[summary.method],
            target_metabolite_ids=None,
            provenance_gaps=[_TARGET_IDS_GAP],
        )

    def create_experiment(  # type: ignore[override]
        self, row: SampleRow, summary: ReferenceSummary
    ) -> tuple[MetaboliteExperiment, MetaboliteExperimentReference, Publication]:
        """Build the experiment, reference and publication of one released sample."""
        experiment = MetaboliteExperiment(
            dataset_name=self.name,
            genotype=build_genotype(row.strain),
            environment=build_environment(row.limitation, row.growth_rate),
            phenotype=self._sample_phenotype(row),
        )
        reference = MetaboliteExperimentReference(
            dataset_name=self.name,
            genome_reference=ReferenceGenome(
                species="Saccharomyces cerevisiae",
                strain=REFERENCE_STRAIN,
                assembly_set=SGD_S288C_R64,
                assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
            ),
            environment_reference=build_environment(
                REFERENCE_LIMITATION, summary.dilution_rate_per_hour
            ),
            phenotype_reference=self._reference_phenotype(summary),
        )
        publication = Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")
        return experiment, reference, publication

    # ---- build ---------------------------------------------------------------- #
    @post_process
    def process(self) -> None:
        """Parse Data Set 2 and write one record per released row.

        The file in ``raw/`` is verified against its sha256 pin before any row is
        read; a mismatch raises ``RawSha256MismatchError`` and no store is written.
        Every record is built before anything is written.
        """
        verify_raw_files(self.raw_dir, {DATASET2_NAME: DATASET2_SHA256})
        rows = read_dataset2(osp.join(self.raw_dir, DATASET2_NAME))
        summaries = reference_summaries(rows)
        records = []
        for row in rows:
            if row.pairing_key not in summaries:
                raise ValueError(
                    f"{row.label}: no reference rows share its (Month, Which, "
                    f"Method) {row.pairing_key}"
                )
            records.append(self.create_experiment(row, summaries[row.pairing_key]))

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        # LIFO exit: the interned txn commits before the records txn (crash safety).
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for idx, (experiment, reference, publication) in enumerate(records):
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, reference, publication, itxn),
                )
        env.close()
        interned_env.close()

        self._write_data_csv(rows, summaries)
        self._write_accounting(rows)
        self._write_sourced_values()
        log.info(
            "Boer2010: %d released rows -> %d records (%d experimental, %d reference)",
            len(rows),
            len(records),
            sum(not row.is_reference for row in rows),
            sum(row.is_reference for row in rows),
        )

    def _write_data_csv(
        self,
        rows: Sequence[SampleRow],
        summaries: dict[tuple[int, str, str], ReferenceSummary],
    ) -> None:
        """``preprocess/data.csv``: one stored sample per line, cells as released."""
        metabolites = list(rows[0].levels)
        with open(osp.join(self.preprocess_dir, "data.csv"), "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "row_index",
                    "label",
                    *META_COLUMNS,
                    "limitation",
                    "strain",
                    "reference_rows",
                    *metabolites,
                ]
            )
            for row in rows:
                writer.writerow(
                    [
                        row.row_index,
                        row.label,
                        row.month,
                        row.which,
                        row.growth_rate,
                        row.nutrient_code,
                        row.role,
                        row.method,
                        row.limitation,
                        row.strain,
                        ";".join(summaries[row.pairing_key].labels),
                        *[row.levels[name] for name in metabolites],
                    ]
                )

    def _write_accounting(self, rows: Sequence[SampleRow]) -> None:
        """``preprocess/release_accounting.json``: released rows against stored."""
        floor = float(SOURCED_VALUES["floor"].value)
        payload = {
            "released_rows": len(rows),
            "stored_records": len(rows),
            "experimental_rows": sum(not row.is_reference for row in rows),
            "reference_rows": sum(row.is_reference for row in rows),
            "metabolite_columns": len(rows[0].levels),
            "released_cells": sum(len(row.levels) for row in rows),
            "cells_at_floor": sum(
                value == floor for row in rows for value in row.levels.values()
            ),
            "rows_by_limitation": {
                name: sum(row.limitation == name for row in rows)
                for name in TABLE_S4_COLUMNS
            },
            "rows_by_strain": {
                strain: sum(row.strain == strain for row in rows)
                for strain in sorted(set(STRAIN_BY_LIMITATION.values()))
            },
            "dropped_rows": 0,
            "held_out": {
                "table_s2_si4_xls": {
                    "released_profiles": TABLE_S2_HELD_OUT_PROFILES,
                    "stored_records": 0,
                    "reason": "the legend names no strain (constitution principle "
                    "2: an identity the release does not state)",
                    "quote": SOURCED_VALUES["table_s2_held_out"].quote,
                }
            },
        }
        out = osp.join(self.preprocess_dir, "release_accounting.json")
        with open(out, "w") as handle:
            json.dump(payload, handle, indent=2)

    def _write_sourced_values(self) -> None:
        """``preprocess/sourced_values.json``: every hardcoded value's quote."""
        payload = {
            key: value.model_dump(mode="json")
            for key, value in sorted(SOURCED_VALUES.items())
        }
        out = osp.join(self.preprocess_dir, "sourced_values.json")
        with open(out, "w") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df


def main() -> None:
    """Build/load the dataset for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    root = osp.join(os.environ["DATA_ROOT"], "data/torchcell/metabolome_boer2010")
    dataset = MetabolomeBoer2010Dataset(root=root)
    print(f"len = {len(dataset)}")
    print(dataset[0])


if __name__ == "__main__":
    main()
