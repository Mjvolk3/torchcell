# torchcell/datasets/pputida/mohamed2020
# [[torchcell.datasets.pputida.mohamed2020]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/pputida/mohamed2020
# Test file: tests/torchcell/datasets/pputida/test_mohamed2020.py
"""Mohamed 2020 hydroxycinnamic-acid TALE of P. putida KT2440.

Mohamed et al. 2020 (Metab. Eng. Commun., doi:10.1016/j.mec.2020.e00143) evolved KT2440
on rising p-coumaric acid (pCA), ferulic acid (FA) and an equal-mass pCA + FA mixture
(six lineages each) and on constant glucose (four lineages), resequenced 79 samples, and
rebuilt two deletion strains. Two dataset classes hold what is released as a number and
keyed to a genotype the release states:

- :class:`TaleGrowthRateMohamed2020Dataset` -- ``EnvironmentResponseExperiment`` with
  ``MeasurementType.growth_rate``, 26 records from Table S1 of the Supplementary
  Information (``si/si2.md``, the MinerU text of ``mmc2.pdf``): the four per-condition
  initial growth rates of wild-type KT2440 at the starting concentration, and the 22
  per-lineage final growth rates at the ending concentration.
- :class:`RelativeGrowthRateMohamed2020Dataset` -- ``EnvironmentResponseExperiment``
  with ``MeasurementType.relative_growth_rate``, 10 records: every growth-rate ratio to
  wild type the Results text states for a named strain (CJ782 = KT2440 dPP_3350, MJD1 =
  KT2440 dttgB, and endpoint populations TALE#7, #19, #23, #25, #27, #31).

THE GENOTYPE OF AN ENDPOINT POPULATION IS ITS POPULATION COLUMN. Supplementary data
file 1 (``mmc1.xlsx``) releases 257 mutation rows over four condition sheets (47 pCA,
111 FA, 75 pCA + FA, 24 glucose) crossed against 79 sample columns as 370 calls. A
column is named ``A<ALE> F<flask> I<isolate> R1``; ``I0`` is a population sample ("
Frequencies which are <1 in the table indicate sequencing of a population sample of that
given flask"), and every one of the 22 lineages has exactly one ``I0`` column, which the
paper calls its endpoint population. Each such column's calls are written on the
lineage's record with ``VariantCallMode.population`` and the released frequency. The
authors filtered population calls ("a filter was applied to exclude mutations with a
frequency of less than 0.50, unless the same mutation was found in an isolate"), so a
population genotype is the set of calls the release kept, not every allele in the flask.
The released row shape decides the leaf:

1. ``Details`` starts ``intergenic`` (34 rows) -> ``SiteVariantCallPerturbation`` keyed
   on ``NC_002947.4:<position>``, flanking loci resolved, ``Gene`` cell verbatim.
2. ``DEL`` naming more than one locus (4 rows: 3, 55, 56 and 180 loci) ->
   ``SpanDeletionCallPerturbation``, one per named locus. The release does not say
   whether the first and last named locus are removed whole or in part.
3. every other row (219) -> ``LocusVariantCallPerturbation`` on its one locus,
   including the two single-locus rows with an empty ``Details`` (``rpoN`` 11 bp
   deletion, ``kefB-III`` SNP), whose effect the release does not state.

The ``Gene`` cell names a symbol more often than a locus tag; each token goes through
the pinned assembly's name resolver and a stored tag that differs from the released
token carries ``DerivedIdentifierMapping(route="gene_symbol")``. A single-locus token
with no KT2440 locus tag is stored as a site-keyed call with the released name verbatim
(none occurs in the pinned file; all 403 distinct tokens resolve). No end coordinate is
asserted: the sheet gives a position and a length fused into ``Sequence Change``.

THE FLASK OF THE GROWTH RATE AND THE FLASK SEQUENCED. Table S1's "Total number of flasks
passaged" is one more than the population column's flask number for 17 of the 18 TALE
lineages (ALE 15: 115 passaged, ``F112`` sequenced) and 12 to 15 more for the four
glucose lineages (ALE 37: 141 passaged, ``F126`` sequenced). The record carries the
population the authors name as the endpoint; both numbers are in
``preprocess/tale_lineages.csv``.

WHAT IS NOT STORED, WITH COUNTS.

- The 57 clone columns (``I1``, ``I2``) and their 180 calls: no growth number is released
  per clone, so no record carries them. They are typed in
  ``preprocess/called_variants.json``.
- Five lag-phase fold changes the Results text states (CJ782 4.1, TALE#7 5.4, TALE#23
  4.9, TALE#25 4.4 at 20 g/L pCA; TALE#23 1.9 at 30 g/L FA). ``MeasurementType`` has no
  member for a wild-type-relative lag ratio.
- One growth-rate ratio, TALE#27 dttgB (MJD3) at 19% of wild type. MJD3 is a ttgB
  deletion made in a clone from the TALE#27 population, and the release does not say
  which sequenced isolate, so its genotype is not stated.
- The 49 rows of ``Starting Strain mutations`` (differences between the authors'
  KT2440 and the reference sequence, shared by every strain including the wild-type
  reference) and the 13 rows of ``Filtered mutations`` (calls the authors mark "likley
  inaccurate"): typed in ``preprocess/side_sheets.json``, on no genotype.
- Table S1's AVG and STDEV rows (8) and the Results' across-strain averages: aggregates
  over lineages that are themselves records.

TABLE S1'S INITIAL RATE IS ONE NUMBER PER CONDITION. The cell reads ``0.12 ±0.01`` and
spans the six lineages of a condition. Neither the caption nor the Methods says what the
``±`` is or how many cultures it summarizes. Page 2 of ``si/si2.pdf`` prints the same
caption the OCR text carries, ending at "glucose ALE", and no footnote: the ``*`` on
"Final growth rate with ending conc." is explained nowhere either. So the uncertainty,
its type and ``n_samples`` are ``not_reported_by_primary`` gaps.

REFERENCES. ``growth_rate`` is an absolute readout, so a reference states wild-type
KT2440's own rate in the record's condition. That is the record itself for the four
initial rates and the initial glucose rate for the four glucose lineages (the glucose
concentration is constant). No wild-type rate is released at an aromatic ending
concentration, so those 18 references carry a typed gap on ``environment_response``.
A ``relative_growth_rate`` reference is 1.0 by construction.
"""

from __future__ import annotations

import json
import logging
import os
import os.path as osp
import re
from collections import Counter
from collections.abc import Callable, Sequence
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Literal, Protocol

import openpyxl
import pandas as pd
from pydantic import BaseModel, ConfigDict
from tqdm import tqdm

from torchcell.data import (
    ExperimentDataset,
    Organism,
    check_manifest_pin,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.schema import (
    BACTERIAL_ASSEMBLY_SETS,
    AssayType,
    BacterialAssemblySet,
    BacterialGeneNamespace,
    ComponentDefinition,
    Compound,
    Concentration,
    ConcentrationUnit,
    DeletionStrainPerturbation,
    DerivedIdentifierMapping,
    Environment,
    EnvironmentPhysicalPerturbation,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    EnvironmentResponsePhenotype,
    Experiment,
    ExperimentReference,
    GenePerturbationType,
    GenomeVariantCall,
    Genotype,
    LocusVariantCallPerturbation,
    MeasurementType,
    Media,
    MediaComponent,
    MediaComponentRole,
    PhysicalFactor,
    Publication,
    SampleUnit,
    SiteVariantCallPerturbation,
    SpanDeletionCallPerturbation,
    StrainConstruction,
    Temperature,
    VariantCallMode,
    VariantFrequencyBasis,
    VariantSiteKind,
    VariantType,
)
from torchcell.datasets.bacteria_common import (
    LOCUS_TAG_PATTERNS,
    assembly_reference,
    bacterial_genome,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import Manifest
from torchcell.verification.report import Provenance
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

log = logging.getLogger(__name__)

CITATION_KEY = "mohamedAdaptiveLaboratoryEvolution2020"
PAPER_DOI = "10.1016/j.mec.2020.e00143"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
LIBRARY_DIR_REL = f"torchcell-library/{CITATION_KEY}"
TALE_GROWTH_RATE_ROOT_REL = "data/torchcell/tale_growth_rate_mohamed2020"
RELATIVE_GROWTH_RATE_ROOT_REL = "data/torchcell/relative_growth_rate_mohamed2020"

#: Supplementary data file 1, the mutation matrix (raw mirror ``data/mmc1.xlsx``).
MMC1_XLSX = "mmc1.xlsx"
MMC1_XLSX_SHA256 = "ba596e63c9b0bd004d3a53964427b1f37008567dd8378b156f3f81efe737659e"
#: MinerU text of the Supplementary Information PDF (library mirror ``si/si2.md``).
SI2_MD = "si2.md"
SI2_MD_SHA256 = "e203f182e6ec8d980b88ad58a45beaa55ad3de37ed4c35eed1e1a203c58889a2"
#: MinerU text of the article (library mirror ``paper.md``).
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "b42f4af6a544c4f65c004610bf2e075aa78c0b301b2f7de295eda74af0d8d36e"
#: The Supplementary Information PDF itself, named by the gaps its OCR text leaves.
SI2_PDF_SHA256 = "81f8990aa440e5a87e10eebe9fb022deb3a8aa5511e4e06912a70b51da71d26f"

KT2440_NAMESPACE: BacterialGeneNamespace = "pputida_kt2440_locus_tag"
KT2440_ASSEMBLY_SET: BacterialAssemblySet = "pputida_KT2440_ASM756v2"


class RawFile(BaseModel):
    """One pinned file the loader consumes, and the mirror tree it is linked from."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    sha256: str
    tree: Literal["raw", "library"]
    relpath: str


RAW_FILES: tuple[RawFile, ...] = (
    RawFile(
        name=MMC1_XLSX, sha256=MMC1_XLSX_SHA256, tree="raw", relpath=f"data/{MMC1_XLSX}"
    ),
    RawFile(name=SI2_MD, sha256=SI2_MD_SHA256, tree="library", relpath=f"si/{SI2_MD}"),
    RawFile(name=PAPER_MD, sha256=PAPER_MD_SHA256, tree="library", relpath=PAPER_MD),
)
DATA_SHA256: dict[str, str] = {raw.name: raw.sha256 for raw in RAW_FILES}
_TREE_DIR_REL: dict[str, str] = {"raw": RAW_DIR_REL, "library": LIBRARY_DIR_REL}


class TableExtractionError(ValueError):
    """Table S1 in ``si/si2.md`` does not have the shape the loader pins."""


class SheetExtractionError(ValueError):
    """A sheet of ``mmc1.xlsx`` does not have the shape the loader pins."""


class QuoteMissingError(ValueError):
    """A sourced value's quote is not in the pinned text it cites."""


def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirrors and build trees live under it)."""
    return os.environ["DATA_ROOT"]


def mirror_dir(tree: str, data_root: str | None = None) -> Path:
    """The raw or the library mirror directory of this citation key."""
    return Path(data_root or _data_root()) / _TREE_DIR_REL[tree]


def manifest_sha256(tree: str, relpath: str, data_root: str | None = None) -> str:
    """The sha256 one mirror's ``manifest.json`` records for ``relpath``."""
    manifest = Manifest.model_validate_json(
        (mirror_dir(tree, data_root) / "manifest.json").read_text()
    )
    for record in manifest.files:
        if record.path == relpath:
            return record.sha256
    raise KeyError(f"{relpath} is not in the {tree} mirror manifest")


def link_mirror_files(raw_dir: str, data_root: str) -> None:
    """Link every consumed file into ``raw/`` after checking its manifest pin."""
    os.makedirs(raw_dir, exist_ok=True)
    for raw in RAW_FILES:
        check_manifest_pin(
            raw.relpath, manifest_sha256(raw.tree, raw.relpath, data_root), raw.sha256
        )
        src = mirror_dir(raw.tree, data_root) / raw.relpath
        link_verified(src, osp.join(raw_dir, raw.name), raw.sha256)


# --------------------------------------------------------------------------- #
# Sourced values (verbatim quotes of the pinned OCR text)
# --------------------------------------------------------------------------- #
_PAPER_PROVENANCE = Provenance(
    source_uri=PAPER_MD,
    citation_key=CITATION_KEY,
    sha256=PAPER_MD_SHA256,
    method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
)
_SI_PROVENANCE = Provenance(
    source_uri=f"si/{SI2_MD}",
    citation_key=CITATION_KEY,
    sha256=SI2_MD_SHA256,
    method="MinerU OCR of the Supplementary Information PDF (torchcell-library mirror)",
)
_SI_PDF_PROVENANCE = Provenance(
    source_uri="si/si2.pdf",
    citation_key=CITATION_KEY,
    sha256=SI2_PDF_SHA256,
    page="2 (Table S1)",
)


def _paper(value: Any, quote: str, *, note: str | None = None) -> SourcedValue:
    """A value bound to a verbatim quote of the pinned ``paper.md``."""
    return SourcedValue(
        value=value, quote=quote, note=note, provenance=_PAPER_PROVENANCE
    )


def _si(value: Any, quote: str, *, note: str | None = None) -> SourcedValue:
    """A value bound to a verbatim quote of the pinned ``si/si2.md``."""
    return SourcedValue(value=value, quote=quote, note=note, provenance=_SI_PROVENANCE)


_Q_FIG4B = (
    "P. putida ΔPP\\_3350 (strain CJ782), TALE#7, TALE#23, and TALE#25 endpoint "
    "populations exhibit 4.1-, 5.4-, 4.9-, and 4.4-fold decreases in lag phase and "
    "1.8-, 2.1-, 1.7-, and 2.3-fold increases in growth rate, respectively, in 20 g/L "
    "pCA (Fig. 4b)."
)
_Q_FIG4C = (
    "with FA-evolved TALE#23 displaying a 2.2-fold increase in growth rate and a "
    "1.9-fold decrease in lag phase as compared to wild type P. putida (Fig. 4c)."
)
_Q_FIG5_MJD1 = (
    "P. putida ΔttgB (strain MJD1) grows at 80%, i.e., a 20% reduction, and 104%, "
    "i.e., a 4% increase, of the growth rate as compared to wild type at 10 and 20 g/L "
    "pCA þ FA, respectively (Fig. 5b-c)."
)
_Q_FIG5_TALE27 = (
    "at 20 g/L pCA þ FA, TALE#27 grows at 209% of the wild type rate, which is "
    "drastically reduced to 19% upon deletion of ttgB (Fig. 5c)."
)
_Q_FIG2A = (
    "1.37-FC) performing the best on 10 g/L pCA and TALE#19 (evolved in FA, 1.72-FC) "
    "performing best on 20 g/L pCA (Fig. 2a)."
)

SOURCED_VALUES: dict[str, SourcedValue] = {
    "medium": _paper(
        "modified M9: 1X M9 salts, 2 mM MgSO4, 100 uM CaCl2, 1X trace elements",
        "P. putida KT2440 provided by Dr. Pablo I. Nikel was cultivated in modified M9 "
        "minimal media (1X M9 salts, 2 mM $\\mathrm{MgSO_{4},}$ 100 μM "
        "CaCl<sub>2</sub>, 1X trace elements) (Merck, Germany).",
    ),
    "m9_salts": _paper(
        {
            "Na2HPO4 anhydrous": "68 g/L",
            "KH2PO4": "30 g/L",
            "NaCl": "5 g/L",
            "(NH4)2SO4": "20 g/L",
        },
        "M9 salts (10X) consisted of 68 g/L $\\mathrm{Na_{2}HPO_{4}}$ anhydrous, 30 "
        "$\\mathrm{g / L KH_2PO_4}$ 5 g/L NaCl, and 20 $\\mathrm{g / L(NH_4)_2SO_4}$",
        note="the 10X stock; the medium is 1X, so each salt is a tenth of this",
    ),
    "trace_elements": _paper(
        "2000X stock: FeSO4.7H2O, ZnSO4.7H2O, CoCl2.6H2O, Na2MoO4.2H2O, CaCl2.H2O, "
        "CuSO4.2H2O, H3BO3, EDTA, KI, MnCl2.4H2O",
        "Trace elements (2000X) consisted of 3 g/L $\\mathrm{FeSO_{4}\\cdot7H_{2}O}$ , "
        "4.5 g/L $\\mathrm{ZnSO_{4}\\cdot7H_{2}O_{3}}$ 0.3 g/L "
        "$\\mathrm{CoCl_{2}\\cdot6H_{2}O_{3}}$ 0.4 g/L "
        "$\\mathrm{Na_{2}MoO_{4}\\cdot2H_{2}O_{3}}$ 4.5 g/L "
        "CaCl<sub>2</sub>⋅H<sub>2</sub>O, 0.2 g/L CuSO<sub>4</sub>⋅2H<sub>2</sub>O, 1 "
        "$\\mathrm{g / L H_3BO_3}$ 15 g/L EDTA, 0.1 g/L KI, and 0.7 g/L  "
        "$MnCl_{2}.4H_{2}O$ adjusted to pH 4 with HCl.",
        note="the OCR renders several hydrate subscripts with a trailing '3'",
    ),
    "carbon_sources": _paper(
        {"glucose": 10.0, "pCA": 8.0, "FA": 10.0, "pCA + FA": (3.0, 3.0)},
        "in 15 mL of M9 medium with 10 g/L glucose, 8 g/L pCA, 10 g/L FA, or an equal "
        "mass mixture of 3 g/L pCA and 3 g/L FA in 30 mL test tubes with four "
        "biological replicates for the glucose ALE and six biological replicates for "
        "each aromatic TALE (Table S1).",
        note="g/L; the mixture is equal mass, so each acid is half a stated total",
    ),
    "tale_temperature": _paper(
        30.0,
        "Cultures were incubated at $30^{\\circ}\\mathrm{C}$ in a heat block, mixed at "
        "1100 rpm with full aeration",
    ),
    "growth_rate_definition": _paper(
        "slope of ln(OD600) vs time over at least three readings of a flask",
        "During the exponential phase, the slope of the natural logarithm of "
        "$\\mathrm{OD}_{600\\mathrm{nm}}$ as a function of time of at least three "
        "$\\mathrm{OD}_{600\\mathrm{nm}}$ measurements from each flask was used to "
        "compute the growth rate.",
    ),
    "reference_sequence": _paper(
        "NC_002947.4",
        "the NCBI NC\\_002947 version 4 reference genome for P. putida KT2440",
    ),
    "variant_caller": _paper(
        "in-house script (Phaneuf et al., 2019) based on bowties2 (Deatherage and "
        "Barrick, 2014)",
        "The sequencing files were analyzed using a previously described in-house "
        "script (Phaneuf et al., 2019) based on bowties2 (Deatherage and Barrick, 2014)",
    ),
    "population_filter": _paper(
        0.50,
        "For population samples, a filter was applied to exclude mutations with a "
        "frequency of less than 0.50, unless the same mutation was found in an isolate.",
    ),
    "sequenced_samples": _paper(
        "1-2 intermediate isolates, the endpoint population, a single endpoint isolate",
        "1–2 intermediate isolates, the endpoint population, and a single endpoint "
        "isolate were selected and prepared for whole genome sequencing as follows.",
    ),
    "table_s1_caption": _si(
        {"pCA": 6, "FA": 6, "pCA + FA": 6, "glucose": 4},
        "Table S1. TALE and ALE experimental conditions. Six independent and parallel "
        "replicates were performed for the p-Coumaric acid (pCA) TALE, ferulic acid "
        "(FA) TALE, and equimolar pCA and FA TALE. Four independent and parallel "
        "replicates were performed for the glucose ALE",
        note="lineages per condition; the OCR text ends here, mid caption",
    ),
    "population_strain": _si(
        "an endpoint TALE strain is a mixed population",
        "| TALE#7 | Pseudomonas putida KT2440 subjected to TALE in p-coumaric acid, "
        "replicate #4, mixed population | This study |",
    ),
    "cj782": _si(
        "PP_3350", "| CJ782 | Pseudomonas putida KT2440 ∆PP_3350 | This study |"
    ),
    "mjd1": _si("ttgB", "| MJD1 | Pseudomonas putida KT2440 ∆ttgB | This study |"),
    "ttgb_locus": _paper(
        "PP_1385", "sequences flanking the ttgB (PP\\_1385) open reading frame."
    ),
    "assay_bioscreen": _paper(
        "BioscreenC, 300 uL, 30 C",
        "incubated in 100-well honeycomb plates in a BioscreenC™ (Growth Curves USA, "
        "USA) at $30^{\\circ}\\mathrm{C},$ maximum continuous shaking",
    ),
    "assay_biolector": _paper(
        "BioLector, 800 uL, 30 C",
        "incubated in 48-well flower plates in a BioLector® at "
        "$30^{\\circ}\\mathrm{C}$ and 1500 rpm (m2p-labs GmbH, Germany).",
    ),
    "assay_test_tube": _paper(
        "30 mL test tubes, 15 mL, 30 C, biological duplicates",
        "at a 1:100 dilution in 30 mL test tubes with biological duplicates and "
        "incubated at 30 °C with aeration provided by a magnetic stir bar",
    ),
    "n_fig2": _paper(
        2, "Error bars represent the absolute difference between biological duplicates."
    ),
    "n_fig4": _paper(
        2, "Error bars represent the absolute difference of two biological replicates."
    ),
    "n_fig5": _paper(
        3,
        "Error bars represent the absolute difference of three biological replicates.",
    ),
    "fig4b": _paper((1.8, 2.1, 1.7, 2.3), _Q_FIG4B),
    "fig4c": _paper(2.2, _Q_FIG4C),
    "fig5_mjd1": _paper((0.80, 1.04), _Q_FIG5_MJD1),
    "fig5_tale27": _paper(2.09, _Q_FIG5_TALE27),
    "fig2a": _paper((1.37, 1.72), _Q_FIG2A),
}


def verify_quotes(raw_dir: str) -> int:
    """Confirm every sourced quote is in the pinned text it cites; return the count."""
    texts = {
        PAPER_MD: Path(raw_dir, PAPER_MD).read_text(encoding="utf-8"),
        f"si/{SI2_MD}": Path(raw_dir, SI2_MD).read_text(encoding="utf-8"),
    }
    for key, value in SOURCED_VALUES.items():
        if value.quote not in texts[value.provenance.source_uri]:
            raise QuoteMissingError(
                f"{key}: quote not found in {value.provenance.source_uri}"
            )
    return len(SOURCED_VALUES)


# --------------------------------------------------------------------------- #
# Table S1 (si/si2.md)
# --------------------------------------------------------------------------- #
ConditionLabel = Literal["pCA TALE", "FA TALE", "pCA+FA TALE", "Glucose ALE"]

#: ``{Table S1 condition: its carbon sources as compound-identity names}``.
CONDITION_CARBONS: dict[str, tuple[str, ...]] = {
    "pCA TALE": ("p-coumaric acid",),
    "FA TALE": ("ferulic acid",),
    "pCA+FA TALE": ("p-coumaric acid", "ferulic acid"),
    "Glucose ALE": ("D-glucose",),
}
#: ``{Table S1 condition: its ALE numbers}``, the lineages the build requires.
CONDITION_ALES: dict[str, tuple[int, ...]] = {
    "pCA TALE": (1, 3, 5, 7, 9, 11),
    "FA TALE": (13, 15, 17, 19, 21, 23),
    "pCA+FA TALE": (25, 27, 29, 31, 33, 35),
    "Glucose ALE": (37, 38, 39, 40),
}
N_LINEAGES = 22
N_SUMMARY_ROWS = 8
_S1_CAPTION = "Table S1. TALE and ALE experimental conditions."
_S1_HEADER_STARTS = (
    "Condition",
    "ALE #",
    "Starting conc.",
    "Initial growth rate",
    "Average ending conc.",
    "Final growth rate",
    "Fold-change",
    "Total number of flasks",
    "Cumulative cell division",
    "No. of cell generations",
)
_CONC_RE = re.compile(r"^(?P<value>\d+(?:\.\d+)?)(?: \(constant\))?$")
_INITIAL_RE = re.compile(r"^(?P<mean>\d+\.\d+)\s*±\s*(?P<spread>\d+\.\d+)$")


class _TableParser(HTMLParser):
    """Collect an HTML table as rows of ``(text, rowspan)`` cells."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[tuple[str, int]]] = []
        self._span = 1
        self._text: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Open a row or a cell."""
        if tag == "tr":
            self.rows.append([])
        elif tag == "td":
            self._span = int(dict(attrs).get("rowspan") or 1)
            self._text = []

    def handle_data(self, data: str) -> None:
        """Accumulate the text of the open cell."""
        if self._text is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        """Close a cell."""
        if tag == "td" and self._text is not None:
            text = " ".join("".join(self._text).split())
            self.rows[-1].append((text, self._span))
            self._text = None


def html_table_rows(html: str) -> list[list[str]]:
    """An OCR ``<table>`` as full rows, every ``rowspan`` cell repeated down its span."""
    parser = _TableParser()
    parser.feed(html)
    pending: dict[int, tuple[str, int]] = {}
    out: list[list[str]] = []
    for cells in parser.rows:
        row: list[str] = []
        queue = list(cells)
        column = 0
        while queue or column in pending:
            if column in pending:
                text, left = pending[column]
                row.append(text)
                if left == 1:
                    del pending[column]
                else:
                    pending[column] = (text, left - 1)
            else:
                text, span = queue.pop(0)
                row.append(text)
                if span > 1:
                    pending[column] = (text, span - 1)
            column += 1
        out.append(row)
    return out


class TaleLineage(BaseModel):
    """One Table S1 lineage row, every cell as released plus its parsed numbers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    condition: str
    ale_number: int
    starting_conc_statement: str
    starting_conc_g_per_l: float
    initial_statement: str
    initial_growth_rate: float
    initial_spread: float
    ending_conc_statement: str
    ending_conc_g_per_l: float
    final_growth_rate: float
    fold_change_statement: str
    flasks_passaged: int
    ccd_e12: float
    generations: float


class TableS1(BaseModel):
    """Table S1 as parsed: the 22 lineage rows and the 8 AVG / STDEV rows."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    lineages: tuple[TaleLineage, ...]
    summary_rows: tuple[tuple[str, ...], ...]


def _number(cell: str, pattern: re.Pattern[str], group: str, *, where: str) -> float:
    match = pattern.match(cell)
    if match is None:
        raise TableExtractionError(f"Table S1 {where}: unparsed cell {cell!r}")
    return float(match.group(group))


def parse_table_s1(si_text: str) -> TableS1:
    """Read Table S1 out of the pinned ``si/si2.md`` text.

    The OCR writes the caption as one line and the table as the next non-empty line, a
    single ``<table>`` element. Every lineage of :data:`CONDITION_ALES` must be present,
    in order, or the build stops.
    """
    lines = [line for line in si_text.splitlines() if line.strip()]
    captions = [i for i, line in enumerate(lines) if line.startswith(_S1_CAPTION)]
    if len(captions) != 1:
        raise TableExtractionError(f"{len(captions)} Table S1 captions; expected 1")
    html = lines[captions[0] + 1]
    if not html.startswith("<table>"):
        raise TableExtractionError("the line after the Table S1 caption is no table")
    rows = html_table_rows(html)
    header, body = rows[0], rows[1:]
    if len(header) != len(_S1_HEADER_STARTS) or not all(
        cell.startswith(start)
        for cell, start in zip(header, _S1_HEADER_STARTS, strict=True)
    ):
        raise TableExtractionError(f"Table S1 header is {header}")
    lineages: list[TaleLineage] = []
    summary: list[tuple[str, ...]] = []
    for row in body:
        if len(row) != len(header):
            raise TableExtractionError(f"Table S1 row has {len(row)} cells: {row}")
        if row[1] in {"AVG", "STDEV"}:
            summary.append(tuple(row))
            continue
        where = f"{row[0]} ALE {row[1]}"
        if row[0] not in CONDITION_ALES:
            raise TableExtractionError(f"Table S1 {where}: unknown condition")
        initial = _INITIAL_RE.match(row[3])
        if initial is None:
            raise TableExtractionError(f"Table S1 {where}: initial rate {row[3]!r}")
        lineages.append(
            TaleLineage(
                condition=row[0],
                ale_number=int(row[1]),
                starting_conc_statement=row[2],
                starting_conc_g_per_l=_number(row[2], _CONC_RE, "value", where=where),
                initial_statement=row[3],
                initial_growth_rate=float(initial.group("mean")),
                initial_spread=float(initial.group("spread")),
                ending_conc_statement=row[4],
                ending_conc_g_per_l=_number(row[4], _CONC_RE, "value", where=where),
                final_growth_rate=float(row[5]),
                fold_change_statement=row[6],
                flasks_passaged=int(row[7]),
                ccd_e12=float(row[8]),
                generations=float(row[9]),
            )
        )
    found = {
        condition: tuple(x.ale_number for x in lineages if x.condition == condition)
        for condition in CONDITION_ALES
    }
    if found != CONDITION_ALES:
        raise TableExtractionError(f"Table S1 lineages are {found}")
    if len(summary) != N_SUMMARY_ROWS:
        raise TableExtractionError(f"{len(summary)} AVG / STDEV rows; expected 8")
    return TableS1(lineages=tuple(lineages), summary_rows=tuple(summary))


# --------------------------------------------------------------------------- #
# Supplementary data file 1 (mmc1.xlsx)
# --------------------------------------------------------------------------- #
#: ``{sheet name as the workbook writes it: Table S1 condition}``.
MUTATION_SHEETS: dict[str, str] = {
    "Coumaric acid TALE": "pCA TALE",
    "Ferulic acid TALE ": "FA TALE",
    "Coumaric and ferulic mix TALE": "pCA+FA TALE",
    "Putida ALE glucose ": "Glucose ALE",
}
SHEET_STARTING_STRAIN = "Starting Strain mutations"
SHEET_FILTERED = "Filtered mutations"
_MUTATION_HEADER = (
    "Position",
    "Mutation Type",
    "Sequence Change",
    "Gene",
    "Product",
    "Details",
)
_SAMPLE_RE = re.compile(r"^A(?P<ale>\d+) F(?P<flask>\d+) I(?P<isolate>\d+) R\d+$")
VARIANT_TYPE_BY_STATEMENT: dict[str, VariantType] = {
    "SNP": VariantType.snv,
    "DEL": VariantType.deletion,
    "INS": VariantType.insertion,
}
VariantRepresentation = Literal[
    "locus_variant_call", "site_variant_call", "span_deletion_call"
]


def released_row_representation(
    *, mutation_type: str, detail: str, n_loci: int
) -> VariantRepresentation:
    """Which called-variant leaf a released row's shape maps to.

    An ``intergenic`` detail places the call between loci. A deletion naming several
    loci removes loci. Everything else names one locus the call sits in; any other
    shape is refused rather than guessed.
    """
    if detail.startswith("intergenic"):
        return "site_variant_call"
    if n_loci > 1:
        if VARIANT_TYPE_BY_STATEMENT[mutation_type] is VariantType.deletion:
            return "span_deletion_call"
        raise SheetExtractionError(
            f"a {mutation_type} row names {n_loci} loci and is not intergenic"
        )
    return "locus_variant_call"


class CalledVariant(BaseModel):
    """One released mutation row, verbatim, with its per-sample frequency cells."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sheet: str
    condition: str
    position: int
    mutation_type: str
    sequence_change: str
    gene_field: str
    product: str | None
    detail: str
    loci: tuple[str, ...]
    representation: VariantRepresentation
    samples: dict[str, str]


class SampleColumn(BaseModel):
    """One sequenced sample: its released column name and what the name encodes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    column: str
    condition: str
    ale_number: int
    flask: int
    isolate: int
    n_calls: int

    @property
    def is_population(self) -> bool:
        """``I0`` is a population sample of the flask, any other number a clone."""
        return self.isolate == 0


class MutationMatrix(BaseModel):
    """The four mutation sheets: every row and every sample column."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    calls: tuple[CalledVariant, ...]
    samples: tuple[SampleColumn, ...]
    unnamed_columns: dict[str, list[str]]

    @property
    def n_calls(self) -> int:
        """Per-sample calls over all rows."""
        return sum(len(call.samples) for call in self.calls)

    def endpoint_population(self, ale_number: int) -> SampleColumn:
        """The one population column of a lineage."""
        found = [
            s for s in self.samples if s.ale_number == ale_number and s.is_population
        ]
        if len(found) != 1:
            raise SheetExtractionError(
                f"ALE {ale_number} has {len(found)} population columns; expected 1"
            )
        return found[0]


def _frequency_statement(cell: Any) -> str:
    """The frequency cell as text: ``1`` for the integer, the decimal otherwise."""
    return str(cell)


def read_mutation_matrix(path: str | Path) -> MutationMatrix:
    """Read the four mutation sheets of ``mmc1.xlsx`` without dropping a row."""
    workbook = openpyxl.load_workbook(path, data_only=True, read_only=True)
    calls: list[CalledVariant] = []
    samples: list[SampleColumn] = []
    unnamed: dict[str, list[str]] = {}
    for sheet, condition in MUTATION_SHEETS.items():
        rows = [
            row
            for row in workbook[sheet].iter_rows(values_only=True)
            if any(cell is not None for cell in row)
        ]
        header = rows[0]
        if tuple(header[: len(_MUTATION_HEADER)]) != _MUTATION_HEADER:
            raise SheetExtractionError(f"{sheet!r} header is {header[:6]}")
        columns: dict[int, str] = {}
        for index, name in enumerate(header):
            if index < len(_MUTATION_HEADER) or name is None:
                continue
            if _SAMPLE_RE.match(str(name)) is None:
                unnamed.setdefault(sheet, []).append(str(name))
                if any(row[index] is not None for row in rows[1:]):
                    raise SheetExtractionError(
                        f"{sheet!r} column {name!r} is no sample but holds values"
                    )
                continue
            columns[index] = str(name)
        counts: Counter[str] = Counter()
        for row in rows[1:]:
            gene_field = str(row[3])
            detail = "" if row[5] is None else str(row[5])
            loci = tuple(token.strip() for token in gene_field.split(","))
            cells = {
                name: _frequency_statement(row[index])
                for index, name in columns.items()
                if row[index] is not None
            }
            counts.update(cells.keys())
            calls.append(
                CalledVariant(
                    sheet=sheet,
                    condition=condition,
                    position=int(row[0]),
                    mutation_type=str(row[1]),
                    sequence_change=str(row[2]),
                    gene_field=gene_field,
                    product=None if row[4] is None else str(row[4]),
                    detail=detail,
                    loci=loci,
                    representation=released_row_representation(
                        mutation_type=str(row[1]), detail=detail, n_loci=len(loci)
                    ),
                    samples=cells,
                )
            )
        for name in columns.values():
            match = _SAMPLE_RE.match(name)
            assert match is not None
            samples.append(
                SampleColumn(
                    column=name,
                    condition=condition,
                    ale_number=int(match.group("ale")),
                    flask=int(match.group("flask")),
                    isolate=int(match.group("isolate")),
                    n_calls=counts[name],
                )
            )
    workbook.close()
    return MutationMatrix(
        calls=tuple(calls), samples=tuple(samples), unnamed_columns=unnamed
    )


def read_side_sheets(path: str | Path) -> dict[str, list[list[str | None]]]:
    """The two sheets no genotype carries, as their non-empty rows, verbatim."""
    workbook = openpyxl.load_workbook(path, data_only=True, read_only=True)
    out: dict[str, list[list[str | None]]] = {}
    for sheet in (SHEET_STARTING_STRAIN, SHEET_FILTERED):
        out[sheet] = [
            [None if cell is None else str(cell) for cell in row]
            for row in workbook[sheet].iter_rows(values_only=True)
            if any(cell is not None for cell in row)
        ]
    workbook.close()
    return out


def side_sheet_counts(sheets: dict[str, list[list[str | None]]]) -> dict[str, int]:
    """Mutation rows of the two side sheets: rows whose first filled cell is a number."""
    return {
        sheet: sum(1 for row in rows if next(c for c in row if c is not None).isdigit())
        for sheet, rows in sheets.items()
    }


# --------------------------------------------------------------------------- #
# Identifier resolution and perturbations
# --------------------------------------------------------------------------- #
class _Resolution(Protocol):
    """What the loader reads off a genome's name resolution."""

    @property
    def systematic_name(self) -> str | None:
        """The locus tag the name resolves to, when it resolves to one."""


def resolve_tokens(
    resolve: Callable[[str], _Resolution], tokens: Sequence[str]
) -> dict[str, str | None]:
    """``{released Gene token: its KT2440 locus tag, or None}``.

    The released token is what is stored either way; the tag only decides which leaf
    carries the call. Nothing is dropped for failing to resolve.
    """
    pattern = LOCUS_TAG_PATTERNS[KT2440_NAMESPACE]
    out: dict[str, str | None] = {}
    for token in dict.fromkeys(tokens):
        tag = resolve(token).systematic_name
        out[token] = tag if tag is not None and pattern.match(tag) else None
    return out


def _mapping(released: str, tag: str) -> DerivedIdentifierMapping | None:
    """How ``tag`` was reached from the released token, or None when they agree."""
    if released == tag:
        return None
    return DerivedIdentifierMapping(source_identifier=released, route="gene_symbol")


def population_call(row: CalledVariant, column: str) -> GenomeVariantCall:
    """One population sample's call of one released row, every cell verbatim.

    ``position_end`` equals ``position_start`` on every call: the sheet gives a position
    and a length fused into ``Sequence Change`` and never an end coordinate.
    """
    statement = row.samples[column]
    return GenomeVariantCall(
        variant_type=VARIANT_TYPE_BY_STATEMENT[row.mutation_type],
        type_statement=row.mutation_type,
        reference_sequence=SOURCED_VALUES["reference_sequence"].value,
        position_start=row.position,
        position_end=row.position,
        sequence_change=row.sequence_change,
        annotation=row.detail or None,
        call_mode=VariantCallMode.population,
        frequency_statement=statement,
        frequency=float(statement),
        frequency_basis=VariantFrequencyBasis.fraction,
        caller=SOURCED_VALUES["variant_caller"].value,
    )


class PopulationAccounting(BaseModel):
    """What one population column's calls became on the records that carry them."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    column: str
    ale_number: int
    flask: int
    n_called_rows: int
    n_perturbations: int
    n_locus_variants: int
    n_site_variants: int
    n_span_deletion_loci: int
    n_unresolved_tokens: int


def population_perturbations(
    sample: SampleColumn, calls: Sequence[CalledVariant], loci: dict[str, str | None]
) -> tuple[list[GenePerturbationType], PopulationAccounting]:
    """One population column's calls as called-variant perturbations, in position order."""
    rows = sorted(
        (call for call in calls if sample.column in call.samples),
        key=lambda call: call.position,
    )
    written: list[GenePerturbationType] = []
    counts: Counter[str] = Counter()
    unresolved = 0
    for row in rows:
        call = population_call(row, sample.column)
        tags = [loci[token] for token in row.loci]
        unresolved += sum(tag is None for tag in tags)
        if row.representation == "site_variant_call":
            counts["site"] += 1
            written.append(
                SiteVariantCallPerturbation(
                    systematic_gene_name=SiteVariantCallPerturbation.site_id(call),
                    perturbed_gene_name=row.gene_field,
                    gene_namespace=KT2440_NAMESPACE,
                    call=call,
                    site_kind=VariantSiteKind.intergenic,
                    flanking_systematic_gene_names=tuple(
                        tag for tag in tags if tag is not None
                    ),
                    flanking_gene_statement=row.gene_field,
                )
            )
        elif row.representation == "span_deletion_call":
            span = [tag for tag in tags if tag is not None]
            if len(span) != len(tags):
                raise SheetExtractionError(
                    f"{row.sheet!r} position {row.position}: a span deletion names a "
                    "locus with no KT2440 tag, which the span leaf cannot key"
                )
            designation = SpanDeletionCallPerturbation.designation(call)
            for released, tag in zip(row.loci, span, strict=True):
                counts["span"] += 1
                written.append(
                    SpanDeletionCallPerturbation(
                        systematic_gene_name=tag,
                        perturbed_gene_name=released,
                        gene_namespace=KT2440_NAMESPACE,
                        identifier_mapping=_mapping(released, tag),
                        call=call,
                        span_designation=designation,
                        span_systematic_gene_names=tuple(span),
                        deleted_span=None,
                    )
                )
        elif tags[0] is None:
            counts["site"] += 1
            written.append(
                SiteVariantCallPerturbation(
                    systematic_gene_name=SiteVariantCallPerturbation.site_id(call),
                    perturbed_gene_name=row.gene_field,
                    gene_namespace=KT2440_NAMESPACE,
                    call=call,
                    site_kind=VariantSiteKind.locus_not_in_assembly,
                    released_locus_statement=row.gene_field,
                )
            )
        else:
            counts["locus"] += 1
            written.append(
                LocusVariantCallPerturbation(
                    systematic_gene_name=tags[0],
                    perturbed_gene_name=row.loci[0],
                    gene_namespace=KT2440_NAMESPACE,
                    identifier_mapping=_mapping(row.loci[0], tags[0]),
                    call=call,
                )
            )
    return written, PopulationAccounting(
        column=sample.column,
        ale_number=sample.ale_number,
        flask=sample.flask,
        n_called_rows=len(rows),
        n_perturbations=len(written),
        n_locus_variants=counts["locus"],
        n_site_variants=counts["site"],
        n_span_deletion_loci=counts["span"],
        n_unresolved_tokens=unresolved,
    )


def population_genotypes(
    matrix: MutationMatrix,
    resolve: Callable[[str], _Resolution],
    ale_numbers: Sequence[int],
) -> tuple[dict[int, Genotype], list[PopulationAccounting]]:
    """``{ALE number: the genotype of its endpoint population}`` and the accounting."""
    samples = [matrix.endpoint_population(number) for number in ale_numbers]
    columns = {sample.column for sample in samples}
    tokens = [
        token
        for call in matrix.calls
        if columns & set(call.samples)
        for token in call.loci
    ]
    loci = resolve_tokens(resolve, tokens)
    genotypes: dict[int, Genotype] = {}
    accounting: list[PopulationAccounting] = []
    for sample in samples:
        perturbations, account = population_perturbations(sample, matrix.calls, loci)
        genotypes[sample.ale_number] = Genotype(perturbations=perturbations)
        accounting.append(account)
    return genotypes, accounting


def deletion_genotype(strain: str) -> Genotype:
    """CJ782 (KT2440 dPP_3350) or MJD1 (KT2440 dttgB) as one designed deletion."""
    if strain == "CJ782":
        tag = symbol = str(SOURCED_VALUES["cj782"].value)
    elif strain == "MJD1":
        tag = str(SOURCED_VALUES["ttgb_locus"].value)
        symbol = str(SOURCED_VALUES["mjd1"].value)
    else:
        raise ValueError(f"{strain!r} is not a deletion strain of this study")
    return Genotype(
        perturbations=[
            DeletionStrainPerturbation(
                systematic_gene_name=tag,
                perturbed_gene_name=symbol,
                gene_namespace=KT2440_NAMESPACE,
                construction=StrainConstruction(strain_accession=strain),
            )
        ]
    )


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
_GL = ConcentrationUnit.g_per_l
_MM = ConcentrationUnit.millimolar


def _salt(
    name: str,
    role: MediaComponentRole,
    value: float,
    unit: ConcentrationUnit,
    read: str,
    source: str,
) -> MediaComponent:
    cited = SOURCED_VALUES[source]
    return MediaComponent(
        compound=resolved_compound(name),
        role=role,
        concentration=Concentration(value=value, unit=unit),
        provenance=[
            SourcedValue(value=read, quote=cited.quote, provenance=cited.provenance)
        ],
    )


MOHAMED2020_M9_NO_CARBON = Media(
    name="M9 (ammonium sulfate + 2000X trace elements), no carbon source "
    "(Mohamed 2020)",
    state="liquid",
    is_synthetic=True,
    base_medium="M9",
    components=[
        _salt(
            "ammonium sulfate",
            MediaComponentRole.nitrogen_source,
            2.0,
            _GL,
            "20 g/L in the 10X stock: 2 g/L",
            "m9_salts",
        ),
        _salt(
            "disodium hydrogen phosphate",
            MediaComponentRole.bulk_salt,
            6.8,
            _GL,
            "68 g/L in the 10X stock: 6.8 g/L",
            "m9_salts",
        ),
        _salt(
            "potassium dihydrogen phosphate",
            MediaComponentRole.bulk_salt,
            3.0,
            _GL,
            "30 g/L in the 10X stock: 3 g/L",
            "m9_salts",
        ),
        _salt(
            "sodium chloride",
            MediaComponentRole.bulk_salt,
            0.5,
            _GL,
            "5 g/L in the 10X stock: 0.5 g/L",
            "m9_salts",
        ),
        _salt(
            "magnesium sulfate",
            MediaComponentRole.bulk_salt,
            2.0,
            _MM,
            "2 mM",
            "medium",
        ),
        _salt(
            "calcium chloride",
            MediaComponentRole.bulk_salt,
            0.1,
            _MM,
            "100 uM: 0.1 mM",
            "medium",
        ),
        MediaComponent(
            compound=Compound(name="2000X trace element solution (Mohamed 2020)"),
            role=MediaComponentRole.trace_element,
            definition=ComponentDefinition.composition_deferred,
            concentration=Concentration(value=0.05, unit=ConcentrationUnit.percent_v_v),
            provenance=[
                SourcedValue(
                    value="1X of a 2000X stock: 0.05% v/v",
                    quote=SOURCED_VALUES["medium"].quote,
                    provenance=SOURCED_VALUES["medium"].provenance,
                ),
                SOURCED_VALUES["trace_elements"],
            ],
            note="the composition is stated (the second quote) and not expanded into "
            "components",
        ),
    ],
    dropouts=[resolved_compound("ammonium chloride")],
    provenance=[
        SOURCED_VALUES["medium"],
        SourcedValue(
            value="the carbon source is the variable",
            quote=SOURCED_VALUES["carbon_sources"].quote,
            provenance=SOURCED_VALUES["carbon_sources"].provenance,
            note="each record carries its carbon source as "
            "EnvironmentPhysicalPerturbation(factor=carbon_source). Ammonium sulfate "
            "replaces the M9 base's ammonium chloride, which is the dropout",
        ),
    ],
)
"""Mohamed 2020's modified M9 without its carbon source."""

DURATION_GAP = ProvenanceGap(
    field="duration_hours",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_PAPER_PROVENANCE,
    note="the readout is a growth rate over the exponential phase, and a TALE flask was "
    "passaged when its OD600 reached about 1.3; no culture duration is stated",
)


def carbon_environment(carbons: Sequence[str], total_g_per_l: float) -> Environment:
    """The modified M9 at 30 C with ``carbons`` sharing ``total_g_per_l`` by equal mass.

    Table S1 and the Results give the mixture as a total, and the paper states the two
    acids are present in equal mass, so each carries half.
    """
    each = total_g_per_l / len(carbons)
    return Environment(
        media=MOHAMED2020_M9_NO_CARBON,
        temperature=Temperature(value=SOURCED_VALUES["tale_temperature"].value),
        perturbations=[
            EnvironmentPhysicalPerturbation(
                factor=PhysicalFactor.carbon_source,
                magnitude=Concentration(value=each, unit=_GL),
                agent=resolved_compound(name),
            )
            for name in carbons
        ],
        duration_hours=None,
        provenance_gaps=[DURATION_GAP],
    )


# --------------------------------------------------------------------------- #
# Phenotypes
# --------------------------------------------------------------------------- #
ASSAY_TYPE = AssayType.liquid_od_growth
GROWTH_RATE_UNITS = (
    "h^-1: growth rate (slope of ln(OD600) vs time during exponential growth) on the "
    "automated TALE platform, as Table S1 of the Supplementary Information prints it"
)
RELATIVE_UNITS = (
    "growth rate of the strain divided by the growth rate of wild-type KT2440 in the "
    "same medium and assay, as the Results text states it"
)
_SINGLE = ProvenanceGapReason.not_applicable_single_measurement
LINEAGE_GAPS: tuple[ProvenanceGap, ...] = tuple(
    ProvenanceGap(
        field=field,
        reason=_SINGLE,
        looked_in=_SI_PROVENANCE,
        note="one final growth rate is released per lineage",
    )
    for field in (
        "environment_response_uncertainty",
        "environment_response_uncertainty_type",
    )
)
_INITIAL_NOTE = (
    "Table S1 prints one initial rate per condition as 'mean ± spread' across the rows "
    "of its lineages; neither the caption (page 2 of si/si2.pdf prints the same caption "
    "as si/si2.md, ending at 'glucose ALE', and no footnote) nor the Methods says what "
    "the ± is or how many cultures it summarizes"
)
INITIAL_GAPS: tuple[ProvenanceGap, ...] = tuple(
    ProvenanceGap(
        field=field,
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=_SI_PDF_PROVENANCE,
        note=_INITIAL_NOTE,
    )
    for field in (
        "environment_response_uncertainty",
        "environment_response_uncertainty_type",
        "n_samples",
    )
)
NO_WILD_TYPE_RATE_GAP = ProvenanceGap(
    field="environment_response",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_SI_PROVENANCE,
    note="Table S1 releases a wild-type rate only at the starting concentration; none "
    "at an aromatic ending concentration",
)
RELATIVE_GAPS: tuple[ProvenanceGap, ...] = tuple(
    ProvenanceGap(
        field=field,
        reason=ProvenanceGapReason.not_released_by_primary,
        looked_in=_PAPER_PROVENANCE,
        note="the spread is drawn as error bars in the figure; no number is released",
    )
    for field in (
        "environment_response_uncertainty",
        "environment_response_uncertainty_type",
    )
)


def initial_phenotype(lineage: TaleLineage) -> EnvironmentResponsePhenotype:
    """Wild-type KT2440's initial growth rate in one condition, as Table S1 prints it."""
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.growth_rate,
        assay_type=ASSAY_TYPE,
        environment_response=lineage.initial_growth_rate,
        n_samples=None,
        sample_unit=None,
        units=GROWTH_RATE_UNITS,
        provenance_gaps=list(INITIAL_GAPS),
    )


def final_phenotype(lineage: TaleLineage) -> EnvironmentResponsePhenotype:
    """One lineage's final growth rate at its ending concentration: n = 1."""
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.growth_rate,
        assay_type=ASSAY_TYPE,
        environment_response=lineage.final_growth_rate,
        n_samples=1,
        sample_unit=SampleUnit.biological_replicate,
        replicate_id=f"ALE {lineage.ale_number}",
        units=GROWTH_RATE_UNITS,
        provenance_gaps=list(LINEAGE_GAPS),
    )


def missing_reference_phenotype() -> EnvironmentResponsePhenotype:
    """The wild-type rate at an aromatic ending concentration: a typed gap."""
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.growth_rate,
        assay_type=ASSAY_TYPE,
        environment_response=None,
        units=GROWTH_RATE_UNITS,
        provenance_gaps=[NO_WILD_TYPE_RATE_GAP],
    )


def relative_phenotype(value: float, n_samples: int) -> EnvironmentResponsePhenotype:
    """A strain's growth rate as a ratio to wild type (1.0 for the wild type itself)."""
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.relative_growth_rate,
        assay_type=ASSAY_TYPE,
        environment_response=value,
        n_samples=n_samples,
        sample_unit=SampleUnit.biological_replicate,
        units=RELATIVE_UNITS,
        provenance_gaps=list(RELATIVE_GAPS),
    )


class RelativeRate(BaseModel):
    """One growth-rate ratio to wild type the Results text states for a named strain."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    strain: str
    ale_number: int | None
    condition: str
    total_g_per_l: float
    value: float
    source: str
    assay: str
    n_source: str


def _pick(source: str, index: int | None) -> float:
    value = SOURCED_VALUES[source].value
    return float(value if index is None else value[index])


#: The ten stored ratios, in the order the Results state them. ``n_source`` is the
#: sourced replicate count of the figure the sentence cites, from that figure's caption.
RELATIVE_RATES: tuple[RelativeRate, ...] = (
    RelativeRate(
        strain="TALE#31",
        ale_number=31,
        condition="pCA TALE",
        total_g_per_l=10.0,
        value=_pick("fig2a", 0),
        source="fig2a",
        assay="assay_test_tube",
        n_source="n_fig2",
    ),
    RelativeRate(
        strain="TALE#19",
        ale_number=19,
        condition="pCA TALE",
        total_g_per_l=20.0,
        value=_pick("fig2a", 1),
        source="fig2a",
        assay="assay_test_tube",
        n_source="n_fig2",
    ),
    *(
        RelativeRate(
            strain=strain,
            ale_number=ale,
            condition="pCA TALE",
            total_g_per_l=20.0,
            value=_pick("fig4b", index),
            source="fig4b",
            assay="assay_bioscreen",
            n_source="n_fig4",
        )
        for index, (strain, ale) in enumerate(
            (("CJ782", None), ("TALE#7", 7), ("TALE#23", 23), ("TALE#25", 25))
        )
    ),
    RelativeRate(
        strain="TALE#23",
        ale_number=23,
        condition="FA TALE",
        total_g_per_l=30.0,
        value=_pick("fig4c", None),
        source="fig4c",
        assay="assay_bioscreen",
        n_source="n_fig4",
    ),
    *(
        RelativeRate(
            strain="MJD1",
            ale_number=None,
            condition="pCA+FA TALE",
            total_g_per_l=total,
            value=_pick("fig5_mjd1", index),
            source="fig5_mjd1",
            assay="assay_biolector",
            n_source="n_fig5",
        )
        for index, total in enumerate((10.0, 20.0))
    ),
    RelativeRate(
        strain="TALE#27",
        ale_number=27,
        condition="pCA+FA TALE",
        total_g_per_l=20.0,
        value=_pick("fig5_tale27", None),
        source="fig5_tale27",
        assay="assay_biolector",
        n_source="n_fig5",
    ),
)


class HeldOut(BaseModel):
    """A released number no record carries, with the rule that keeps it out."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rule: str
    reason: str
    n_items: int
    items: tuple[str, ...]
    source: str


HELD_OUT: tuple[HeldOut, ...] = (
    HeldOut(
        rule="lag_phase_ratio_has_no_measurement_type",
        reason="the Results state five wild-type-relative lag-phase fold decreases; "
        "MeasurementType has no member for a lag ratio",
        n_items=5,
        items=(
            "CJ782 4.1-fold, 20 g/L pCA",
            "TALE#7 5.4-fold, 20 g/L pCA",
            "TALE#23 4.9-fold, 20 g/L pCA",
            "TALE#25 4.4-fold, 20 g/L pCA",
            "TALE#23 1.9-fold, 30 g/L FA",
        ),
        source="fig4b",
    ),
    HeldOut(
        rule="genotype_not_stated_by_the_release",
        reason="MJD3 is a ttgB deletion in a clone from the TALE#27 population; the "
        "release does not say which sequenced isolate, so its calls are not stated",
        n_items=1,
        items=("TALE#27 dttgB (MJD3) at 19% of wild type, 20 g/L pCA + FA",),
        source="fig5_tale27",
    ),
)


class ReleaseAccount(BaseModel):
    """Released measurements against stored records, for one dataset class."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset: str
    released_measurements: int
    kept_records: int
    held_out: tuple[HeldOut, ...]
    mutation_rows: int
    mutation_calls: int
    sample_columns: int
    population_columns: int
    clone_columns: int
    calls_on_population_columns: int
    calls_on_clone_columns: int
    population_columns_on_records: int
    side_sheet_rows: dict[str, int]
    table_s1_summary_rows: int

    def check(self) -> None:
        """Released measurements are the kept records plus the counted held-out ones."""
        held = sum(item.n_items for item in self.held_out)
        if self.kept_records + held != self.released_measurements:
            raise RuntimeError(
                f"{self.dataset}: {self.kept_records} kept + {held} held out != "
                f"{self.released_measurements} released"
            )


def release_account(
    dataset: str,
    *,
    kept: int,
    held_out: Sequence[HeldOut],
    matrix: MutationMatrix,
    accounting: Sequence[PopulationAccounting],
    side_rows: dict[str, int],
) -> ReleaseAccount:
    """Count the release against one class's records."""
    population = [s for s in matrix.samples if s.is_population]
    clones = [s for s in matrix.samples if not s.is_population]
    account = ReleaseAccount(
        dataset=dataset,
        released_measurements=kept + sum(item.n_items for item in held_out),
        kept_records=kept,
        held_out=tuple(held_out),
        mutation_rows=len(matrix.calls),
        mutation_calls=matrix.n_calls,
        sample_columns=len(matrix.samples),
        population_columns=len(population),
        clone_columns=len(clones),
        calls_on_population_columns=sum(s.n_calls for s in population),
        calls_on_clone_columns=sum(s.n_calls for s in clones),
        population_columns_on_records=len(accounting),
        side_sheet_rows=side_rows,
        table_s1_summary_rows=N_SUMMARY_ROWS,
    )
    account.check()
    return account


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
PUBLICATION = Publication(
    pubmed_id=None,
    pubmed_url=None,
    doi=PAPER_DOI,
    doi_url=f"https://doi.org/{PAPER_DOI}",
)
Record = tuple[
    Genotype, Environment, EnvironmentResponsePhenotype, EnvironmentResponsePhenotype
]


class _Mohamed2020Dataset(ExperimentDataset):
    """Shared plumbing of the two Mohamed 2020 classes."""

    organism = Organism.pputida

    def __init__(
        self,
        root: str,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        pputida_genome: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; ``pputida_genome`` is injected by the build entry points."""
        self.pputida_genome: Any | None = pputida_genome
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return EnvironmentResponseExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return EnvironmentResponseExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The mutation workbook and the two OCR texts, linked from the mirrors."""
        return [raw.name for raw in RAW_FILES]

    def download(self) -> None:
        """Link each mirror file into ``raw/`` after checking its manifest pin."""
        link_mirror_files(self.raw_dir, _data_root())

    def _genome(self) -> Any:
        """The injected KT2440 genome, or the pinned assembly's default cache."""
        if self.pputida_genome is None:
            self.pputida_genome = bacterial_genome("pputida", "KT2440")
        expected = BACTERIAL_ASSEMBLY_SETS["KT2440"]
        if self.pputida_genome.ASSEMBLY_SET != expected:
            raise ValueError(
                f"{type(self).__name__} needs the {expected} genome, got "
                f"{self.pputida_genome.ASSEMBLY_SET}"
            )
        return self.pputida_genome

    def _read_release(self) -> tuple[TableS1, MutationMatrix, dict[str, int]]:
        """Verify the pins and quotes, then parse Table S1 and the workbook."""
        verify_raw_files(self.raw_dir, DATA_SHA256)
        verify_quotes(self.raw_dir)
        table = parse_table_s1(Path(self.raw_dir, SI2_MD).read_text(encoding="utf-8"))
        xlsx = osp.join(self.raw_dir, MMC1_XLSX)
        matrix = read_mutation_matrix(xlsx)
        sheets = read_side_sheets(xlsx)
        os.makedirs(self.preprocess_dir, exist_ok=True)
        out = Path(self.preprocess_dir)
        (out / "called_variants.json").write_text(
            json.dumps([call.model_dump() for call in matrix.calls], indent=2)
        )
        (out / "sample_columns.json").write_text(
            json.dumps([sample.model_dump() for sample in matrix.samples], indent=2)
        )
        (out / "side_sheets.json").write_text(json.dumps(sheets, indent=2))
        (out / "table_s1.json").write_text(table.model_dump_json(indent=2))
        return table, matrix, side_sheet_counts(sheets)

    def _write(
        self,
        records: Sequence[Record],
        account: ReleaseAccount,
        accounting: Sequence[PopulationAccounting],
        rows: Sequence[dict[str, Any]],
    ) -> None:
        """Write the records to the LMDB and the ledgers beside it."""
        genome_reference = assembly_reference("KT2440")
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for index, (genotype, environment, phenotype, reference) in enumerate(
                tqdm(records, desc=self.name)
            ):
                experiment = EnvironmentResponseExperiment(
                    dataset_name=self.name,
                    genotype=genotype,
                    environment=environment,
                    phenotype=phenotype,
                )
                experiment_reference = EnvironmentResponseExperimentReference(
                    dataset_name=self.name,
                    genome_reference=genome_reference,
                    environment_reference=environment.model_copy(),
                    phenotype_reference=reference,
                )
                txn.put(
                    f"{index}".encode(),
                    self._intern_record(
                        experiment, experiment_reference, PUBLICATION, itxn
                    ),
                )
        env.close()
        interned_env.close()
        out = Path(self.preprocess_dir)
        (out / "release_account.json").write_text(account.model_dump_json(indent=2))
        (out / "population_perturbations.json").write_text(
            json.dumps([row.model_dump() for row in accounting], indent=2)
        )
        pd.DataFrame(rows).to_csv(out / "records.csv", index=False)
        log.info("%s: %d records", self.name, len(records))

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


@register_dataset
class TaleGrowthRateMohamed2020Dataset(_Mohamed2020Dataset):
    """Table S1 growth rates of the Mohamed 2020 TALE and ALE lineages: 26 records.

    Four initial rates of wild-type KT2440 (one per condition, at the starting
    concentration) and 22 final rates (one per lineage, at its ending concentration, on
    the genotype of its endpoint population).
    """

    organism = Organism.pputida

    def __init__(self, root: str = TALE_GROWTH_RATE_ROOT_REL, **kwargs: Any) -> None:
        """Initialize at the class's default build root."""
        super().__init__(root, **kwargs)

    @post_process
    def process(self) -> None:
        """Parse Table S1 and the workbook, build the 26 records, write the LMDB."""
        table, matrix, side_rows = self._read_release()
        genotypes, accounting = population_genotypes(
            matrix,
            self._genome().resolve_gene_name,
            [lineage.ale_number for lineage in table.lineages],
        )
        records: list[Record] = []
        rows: list[dict[str, Any]] = []
        for condition, carbons in CONDITION_CARBONS.items():
            lineages = [x for x in table.lineages if x.condition == condition]
            first = lineages[0]
            if len({x.initial_statement for x in lineages}) != 1:
                raise TableExtractionError(f"{condition}: several initial rates")
            initial = initial_phenotype(first)
            start = carbon_environment(carbons, first.starting_conc_g_per_l)
            records.append((Genotype(perturbations=[]), start, initial, initial))
            rows.append(
                {
                    "record": len(records) - 1,
                    "kind": "initial",
                    "condition": condition,
                    "strain": "KT2440",
                    "total_g_per_l": first.starting_conc_g_per_l,
                    "growth_rate": first.initial_growth_rate,
                    "statement": first.initial_statement,
                }
            )
            for lineage in lineages:
                constant = lineage.ending_conc_g_per_l == lineage.starting_conc_g_per_l
                sample = matrix.endpoint_population(lineage.ale_number)
                records.append(
                    (
                        genotypes[lineage.ale_number],
                        carbon_environment(carbons, lineage.ending_conc_g_per_l),
                        final_phenotype(lineage),
                        initial if constant else missing_reference_phenotype(),
                    )
                )
                rows.append(
                    {
                        "record": len(records) - 1,
                        "kind": "final",
                        "condition": condition,
                        "strain": f"ALE {lineage.ale_number} endpoint population",
                        "total_g_per_l": lineage.ending_conc_g_per_l,
                        "growth_rate": lineage.final_growth_rate,
                        "statement": str(lineage.final_growth_rate),
                        "population_column": sample.column,
                        "sequenced_flask": sample.flask,
                        "flasks_passaged": lineage.flasks_passaged,
                        "n_perturbations": len(
                            genotypes[lineage.ale_number].perturbations
                        ),
                    }
                )
        account = release_account(
            self.name,
            kept=len(records),
            held_out=(),
            matrix=matrix,
            accounting=accounting,
            side_rows=side_rows,
        )
        self._write(records, account, accounting, rows)


@register_dataset
class RelativeGrowthRateMohamed2020Dataset(_Mohamed2020Dataset):
    """Growth-rate ratios to wild type the Mohamed 2020 Results state: 10 records.

    CJ782 (KT2440 dPP_3350) and MJD1 (KT2440 dttgB) as designed deletions, and six
    endpoint populations on their population column's called variants.
    """

    organism = Organism.pputida

    def __init__(
        self, root: str = RELATIVE_GROWTH_RATE_ROOT_REL, **kwargs: Any
    ) -> None:
        """Initialize at the class's default build root."""
        super().__init__(root, **kwargs)

    @post_process
    def process(self) -> None:
        """Build one record per stated ratio and write the LMDB."""
        _, matrix, side_rows = self._read_release()
        ales = sorted({r.ale_number for r in RELATIVE_RATES if r.ale_number})
        genotypes, accounting = population_genotypes(
            matrix, self._genome().resolve_gene_name, ales
        )
        records: list[Record] = []
        rows: list[dict[str, Any]] = []
        for rate in RELATIVE_RATES:
            n_samples = int(SOURCED_VALUES[rate.n_source].value)
            genotype = (
                deletion_genotype(rate.strain)
                if rate.ale_number is None
                else genotypes[rate.ale_number]
            )
            records.append(
                (
                    genotype,
                    carbon_environment(
                        CONDITION_CARBONS[rate.condition], rate.total_g_per_l
                    ),
                    relative_phenotype(rate.value, n_samples),
                    relative_phenotype(1.0, n_samples),
                )
            )
            rows.append(
                {
                    "record": len(records) - 1,
                    "strain": rate.strain,
                    "carbon": rate.condition,
                    "total_g_per_l": rate.total_g_per_l,
                    "relative_growth_rate": rate.value,
                    "n_samples": n_samples,
                    "source": rate.source,
                    "assay": SOURCED_VALUES[rate.assay].value,
                    "n_perturbations": len(genotype.perturbations),
                }
            )
        account = release_account(
            self.name,
            kept=len(records),
            held_out=HELD_OUT,
            matrix=matrix,
            accounting=accounting,
            side_rows=side_rows,
        )
        self._write(records, account, accounting, rows)


def verify_build(dataset_root: str, data_root: str | None = None) -> Any:
    """The environment-response family's L0-L4 gate for one of this module's stores.

    What ``build_dataset_lmdb --verify`` calls. The registry entry of
    ``runners.ENVIRONMENT_RESPONSE_DATASETS`` named by the store root's basename
    declares the readout (absolute with gapped references, or a ratio to wild type); a
    root that is neither store of this module is refused.
    """
    from torchcell.verification.runners import verify_environment_response_entry

    name = osp.basename(osp.normpath(dataset_root))
    stores = {
        osp.basename(TALE_GROWTH_RATE_ROOT_REL),
        osp.basename(RELATIVE_GROWTH_RATE_ROOT_REL),
    }
    if name not in stores:
        raise ValueError(
            f"{dataset_root} is not a Mohamed 2020 store: {sorted(stores)}"
        )
    return verify_environment_response_entry(name, data_root or _data_root())
