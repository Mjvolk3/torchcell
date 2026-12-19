# torchcell/datasets/pputida/czajka2022
# [[torchcell.datasets.pputida.czajka2022]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/pputida/czajka2022
# Test file: tests/torchcell/datasets/pputida/test_czajka2022.py
r"""Czajka 2022: the three 13C-MFA net-flux maps of the indigoidine P. putida strains.

Czajka, Banerjee, Eng et al. 2022 (Metab Eng Commun 15:e00206,
doi:10.1016/j.mec.2022.e00206, citation key ``czajkaTuningHighPerforming2022``)
fit a core 13C metabolic-flux-analysis (13C-MFA) network to parallel-labeling GC-MS
data for three P. putida KT2440 strains and release the per-reaction best fits in
Supplementary Tables S4 (WT), S5 (Eng) and S6 (PSP) of the supplementary PDF
(``si/si4.pdf``). Each table column is: reaction, best fit, standard error, lower
bound, upper bound and absolute flux, with a final ``SSR`` goodness-of-fit row.

RECORD = one strain's released flux map, 3 in all, each a ``FluxExperiment``:

- GENOTYPE: the strain's edits relative to the KT2440 reference assembly.
  - WT (Table S4) is wild-type KT2440: ``Genotype(perturbations=[])``.
  - Eng (Table S5) carries the chromosomal indigoidine cassette
    ``PP_5402::arap-Sc.bpsA,Bc.sfp``: two ``HeterologousPathwayPerturbation`` (``bpsA``,
    ``sfp``).
  - PSP (Table S6) is Eng plus the plasmid-borne (pTE327) IPTG-inducible 14-gene dCpf1
    CRISPRi array: the same two cassette genes and one
    ``CrisprInterferencePerturbation`` per distinct array target. The array targets are
    released by name in Czajka's Methods; Czajka defers the strain's construction to
    Banerjee 2020 (Table 1 cites it), whose Supplementary Data 1 (the dCpf1 target list)
    gives each name's KT2440 locus tag. That deferral is the provenance chain for the
    tags (this paper -> Banerjee 2020 Supplementary Data 1). Czajka's Methods list the
    14 slots with ``mqo-II`` printed twice, so 13 DISTINCT targets are typed; the
    verbatim ``{...14 gene CRISPRi array}`` string is kept on the ``StrainBackground``
    so nothing Czajka wrote is lost. Documented as a finding below.
- ENVIRONMENT: M9 production medium with 10 g/L glucose at 30 C, aerobic (shaking
  flask, 200 rpm). Arabinose (3 g/L) and IPTG (0.5 mM) are in the production medium, and
  the PSP culture additionally carries 50 ug/L kanamycin for plasmid selection, each a
  ``SmallMoleculePerturbation``. The glucose was 13C-labeled (parallel tracers); the
  compound table has no isotopologue entry, so the label is stated in a note.
  ``duration_hours`` is a typed gap: the fit represents the growth phase (<= 6 h), not a
  single harvest time.
- PHENOTYPE: ``FluxPhenotype``, ``measurement_type`` =
  ``c13_mfa_net_flux_percent_of_specific_glucose_uptake`` (the released best-fit column
  is normalized to the strain's specific glucose uptake = 100, the same scale and the
  same measurement-type string Ishii 2007 uses). ``net_flux`` is the best-fit column,
  ``net_flux_lower`` / ``net_flux_upper`` the released LB / UB at the stated 95%
  confidence level. Keys are the reaction strings verbatim (so WT's two
  ``Glc.ex -> Glc.pp`` rows, one annotated with its absolute rate, do not collide).
- REFERENCE: KT2440 on the same medium with a gapped flux map. No separate reference
  (parent-strain) flux map is released; the three strains ARE the measurements.

THE THREE TEXT-LAYER CELLS (owner ruling 2026-12-18, verbatim: "approve the pdftotext
exception for czajka - I think we can build this in as extra verification and
consensus layer."). The ruling covers these three cells of this dataset only; the
pipeline rule against reading a PDF with another library is unchanged. The MinerU OCR
lost the
wrapped second line of three cells of the ``CO2_unlabeled <-> CO2`` row:
Table S5 (page 35) its standard error (``220190``) and upper bound (``-124``), and
Table S6 (page 40) its standard error (``186820``). Those are read from the embedded
text layer of the sha256-pinned ``si/si4.pdf`` by :func:`extract_co2_text_layer_cells`
(``pdftotext -layout``, joining the two lines of each cell), recorded in the raw
mirror's ``derived/`` with their own provenance, and read back at build. The upper
bound ``-124`` is stored as that reaction's ``net_flux_upper`` (the OCR printed only
``-``). The two standard errors are part of the standard-error column, which this
dataset documents as NOT stored (see below), so they are recorded with the rest of that
column in the not-stored ledger rather than in a record field. Every other value comes
from the MinerU text. Plausibility against the row's other columns: Eng
-168 <= -148 <= -124 and PSP -134 <= -106 <= -71.

NOT STORED, each with its count, in ``preprocess/not_stored.json``:

- the standard-error column (3 maps; FluxPhenotype stores a flux fit's uncertainty as
  the released confidence interval, ``net_flux_lower`` / ``net_flux_upper``, not as a
  scalar statistic, by the served class's explicit design; the interval IS stored). The
  three text-layer-recovered cells are recorded here with their pdftotext provenance.
- the absolute-flux column (3 maps), which is the derived rescaling of the stored
  best-fit column by the strain's absolute glucose uptake (best fit / 100 x uptake).
- the ``SSR`` goodness-of-fit rows (3), a whole-fit chi-square diagnostic, not a
  per-reaction flux, with the expected range the paper states.
- the gluconate / 2KG molar-yield table beneath Table S6 (3 strains x 2 yields), a
  derived growth statistic, not a flux.

NOT LOADED HERE, and why (documented, not held-out flux rows): the RNA-seq differential
expression TSVs (``si2.zip``, ``si3.zip``) re-release the Banerjee 2020 libraries (G1
finding; a separate concern, deduplicated by content), the extracellular metabolite
pools and succinate (Fig. S9, Fig. 3) and the indigoidine titers (Fig. 2c, Fig. 3d) are
figure data with no released per-record table, Tables S7-S9 are the amino-acid fragment
labeling data that are the FIT INPUT, Table S10 is cofactor/energy totals derived from
the maps, and the INCA ``.mat`` models (``si5``-``si7``) hold the optimizer object whose
raw per-rate values differ from the published fit the tables report.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
import os
import os.path as osp
import re
import shutil
import subprocess
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar, Final

from pydantic import BaseModel, ConfigDict

from torchcell.data import (
    ExperimentDataset,
    Organism,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.data.experiment_dataset import verify_sha256
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.schema import (
    Concentration,
    ConcentrationUnit,
    CrisprConstruct,
    CrisprInterferencePerturbation,
    Environment,
    EnvironmentPerturbationType,
    Experiment,
    ExperimentReference,
    FluxExperiment,
    FluxExperimentReference,
    FluxPhenotype,
    GenePerturbationType,
    Genotype,
    HeterologousPathwayPerturbation,
    Localization,
    Media,
    MediaComponent,
    MediaComponentRole,
    Publication,
    ReferenceGenome,
    SmallMoleculePerturbation,
    StrainBackground,
    Temperature,
    TemperatureUnit,
)
from torchcell.datasets.bacteria_common import assembly_reference
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import (
    ArtifactRecord,
    Manifest,
    RetrievalMethod,
    RetrievalRecord,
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
    audit_sourced_value,
)

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #
CITATION_KEY: Final = "czajkaTuningHighPerforming2022"
PAPER_DOI: Final = "10.1016/j.mec.2022.e00206"
PAPER_TITLE: Final = (
    "Tuning a high performing multiplexed-CRISPRi Pseudomonas putida strain to "
    "further enhance indigoidine production"
)
PAPER_MD: Final = "paper.md"
PAPER_MD_SHA256: Final = (
    "9ff7253927d0a1d62108f8e3056584192d30657d39d860b7db76bf9754dcf38e"
)

#: The re-OCR'd supplementary text. The standard-tier re-OCR named by the pipeline left
#: Tables S4-S6 broken (the later reactions split into math blocks), while the advanced
#: tier parsed every reaction row as a table. The two advanced DPIs (300 and 600) agree
#: byte-for-byte on all three tables, which is strong independent evidence the flux
#: values are faithful, so the advanced-300 variant is the one pinned and read.
SI4_OCR_RELPATH: Final = "ocr/mineru-4.2.3-advanced-ocr-dpi300/si/si4.md"
SI4_OCR_SHA256: Final = (
    "7add1799a6af041ffda7380a8eceb822607978bca9e9ea0d9985e38fdea2f081"
)
SI4_OCR_FILENAME: Final = "si4_advanced_ocr.md"

#: The owner's ruling that permits the text-layer read of the three cells, verbatim.
CO2_TEXT_LAYER_RULING_DATE: Final = "2026-12-18"
CO2_TEXT_LAYER_RULING_QUOTE: Final = (
    "approve the pdftotext exception for czajka - I think we can build this in as "
    "extra verification and consensus layer."
)

#: The supplementary PDF, source of the three text-layer cells (owner ruling above).
SI4_PDF_RELPATH: Final = "si/si4.pdf"
SI4_PDF_SHA256: Final = (
    "93b859c2471c5b389ae17bd98a0ceefa315b2b13c546057d58bde68438a37128"
)

#: Banerjee 2020 Supplementary Data 1 (the dCpf1-CRISPR target list), the cited
#: construction source Czajka Table 1 defers the PSP strain to. It is the provenance for
#: the array genes' KT2440 locus tags (this paper -> Banerjee 2020 Supplementary Data 1).
BANERJEE2020_KEY: Final = "banerjeeGenomescaleMetabolicRewiring2020"
BANERJEE2020_SI5_RELPATH: Final = "si/si5.xlsx"
BANERJEE2020_SI5_SHA256: Final = (
    "9439bfe865bb51bf3b52938811c2a74278f64bf163c3e413387aaa9507a6ec43"
)

#: The derived text-layer cells the committed deposit extracts from the pinned PDF.
CO2_DERIVED_RELPATH: Final = "derived/co2_unlabeled_text_layer.json"
CO2_DERIVED_FILENAME: Final = "co2_unlabeled_text_layer.json"

RAW_DIR_REL: Final = f"torchcell-raw/{CITATION_KEY}"
LIBRARY_DIR_REL: Final = f"torchcell-library/{CITATION_KEY}"
BANERJEE2020_LIBRARY_DIR_REL: Final = f"torchcell-library/{BANERJEE2020_KEY}"
DATASET_ROOT_REL: Final = "data/torchcell/flux_czajka2022"

PAPER: Final = Provenance(
    source_uri=PAPER_MD, citation_key=CITATION_KEY, sha256=PAPER_MD_SHA256
)
SI4_OCR: Final = Provenance(
    source_uri=SI4_OCR_RELPATH, citation_key=CITATION_KEY, sha256=SI4_OCR_SHA256
)
PUBLICATION: Final = Publication(doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}")

# --------------------------------------------------------------------------- #
# Strains, genome
# --------------------------------------------------------------------------- #
PARENT_STRAIN: Final = "KT2440"
ASSEMBLY_SET: Final = "pputida_KT2440_ASM756v2"
KT2440_NAMESPACE: Final = "pputida_kt2440_locus_tag"
MEASUREMENT_TYPE: Final = "c13_mfa_net_flux_percent_of_specific_glucose_uptake"
CONFIDENCE_LEVEL: Final = 0.95


def _paper(
    value: Any, quote: str, *, page: str, note: str | None = None
) -> SourcedValue:
    """A value backed by a verbatim quote of the OCR'd paper (``paper.md``)."""
    return SourcedValue(
        value=value,
        provenance=PAPER.model_copy(update={"page": page}),
        quote=quote,
        note=note,
    )


SOURCED_VALUES: Final[dict[str, SourcedValue]] = {
    "confidence_level": _paper(
        0.95,
        "The chi-squared goodness of fit method, which assumes that the minimized "
        "variance-weighted sum of squared residuals (SSR) follows a chi-square "
        "distribution, was used to assess the confidence of flux best fits at 95% "
        "confidence interval (Young, 2014).",
        page="Methods, Flux modeling",
    ),
    "normalization": _paper(
        "specific glucose uptake = 100",
        "The fluxes were simulated by normalizing the specific glucose depletion as 100 "
        "mmol/gDCW/h, allowing for direct comparisons of the relative flux (absolute "
        "flux values were included in Tables S4\u2013S6.",
        page="Results",
    ),
    "medium": _paper(
        {"base": "M9 minimal medium", "glucose_g_per_l": 10.0},
        "P. putida strains were grown in LB medium or M9 minimal medium [per liter, 2 "
        "$g(NH_{4})_{2}SO_{4},6.8gNa_{2}HPO_{4},$ 3 g KH\u2082PO\u2084, 0.5 g NaCl, 1 mL "
        "trace elements solution (Teknova, Hollister, CA), 100 \u03bcL 1 M "
        "$\\mathrm{CaCl}_2$ , 2 mL 1 M $\\mathrm{MgSO_{4}}$ supplemented with 10 g/L of "
        "glucose.",
        page="Methods, Chemicals and growth medium",
    ),
    "inducers": _paper(
        {"arabinose_g_per_l": 3.0, "iptg_mM": 0.5, "kanamycin_ug_per_l": 50.0},
        "Arabinose (3 g/L), IPTG (0.5 mM), and kanamycin (50 \u03bcg/L) were added as "
        "necessary for indigoidine production and were included at inoculation.",
        page="Methods, Chemicals and growth medium",
    ),
    "temperature": _paper(
        30.0,
        "P. putida cultivated for metabolomic and fluxomic analyses were grown in 14 mL "
        "of liquid volume in 50 mL unbaffled shaking flasks at $30^{\\circ}\\mathrm{C}$ "
        "and 200 rpm.",
        page="Methods, Cell cultivation",
    ),
    "tracer": _paper(
        "13C-labeled glucose (parallel tracers)",
        "Fluxomic experiments substituted the unlabeled glucose in the subculture with "
        "either $1,2^{-13}\\mathrm{C}$ glucose, a 80:20 mixture of $6-^{13}C$ "
        "glucose:U\u2013 $^{13}C_{6}$ glucose or a 80:20 mixture of $1-^{13}C$ "
        "glucose:U\u2013 $^{13}\\mathrm{C}_{6}$ glucose",
        page="Methods, Cell cultivation",
    ),
    "wt_strain": _paper(
        "P. putida KT2440",
        "| WT | P. putidaKT2440 | (Banerjee et al., 2020; Nieto et al., 1990) |",
        page="Table 1",
    ),
    "eng_strain": _paper(
        "KT2440 PP_5402::arap-Sc.bpsA,Bc.sfp",
        "| $Eng\\ strain^a$ | KT2440 PP_5402::arap-Sc.bpsA,Bc.sfp | (Banerjee et al., "
        "2020);JBEI-137,184 |",
        page="Table 1",
    ),
    "psp_strain": _paper(
        "KT2440 PP_5402::arap-Sc.bpsA,Bc.sfp {p/pTE327 neo BBR1 lacuv5p-dcpf1 14 gene "
        "CRISPRi array}",
        "| $PSP\\ strain^a$ | KT2440 PP_5402::arap-Sc.bpsA,Bc.sfp {p/pTE327 neo BBR1 "
        "lacuv5p-dcpf1 14 gene CRISPRi array} | (Banerjee et al., 2020);JBEI-105,555 |",
        page="Table 1",
    ),
    "array_targets": _paper(
        [
            "gcd",
            "tal",
            "lldp",
            "ppsA",
            "maeB",
            "mdh",
            "mqo-II",
            "mqo-II",
            "putA",
            "argE",
            "speC",
            "anmK",
            "phaA",
            "phaC-II",
        ],
        "The gRNA targeted 14 genes for downregulation (gcd, tal, lldp, ppsA, maeB, mdh, "
        "mqo-II, mqo-II, putA, argE, speC, anmK, phaA, phaC-II).",
        page="Table 1 footnote / Strains and plasmids",
        note="14 slots with mqo-II printed twice; 13 distinct targets are typed",
    ),
    "effector": _paper(
        "dCpf1 (Francisella novicida U112 Cpf1-D917N)",
        "dcpf1 is the endonuclease de-activated allele of Francisella novicida U112 cpf1 "
        "(Cpf1-D917N).",
        page="Strains and plasmids",
    ),
    "maeB_tag": _paper(
        "PP_5085",
        "CRISPRi targeting of the malic enzyme (maeB/PP\\_5085) achieved a 50% reduction "
        "in reaction flux in the PSP strain.",
        page="Results",
    ),
}

#: The KT2440 locus tag of each distinct CRISPRi array target, sourced from Banerjee
#: 2020 Supplementary Data 1 (the deferral Czajka Table 1 makes for PSP construction).
#: ``maeB`` is also given a tag in Czajka's own Results ("maeB/PP_5085").
ARRAY_TAGS: Final = SourcedValue(
    value={
        "gcd": "PP_1444",
        "tal": "PP_2168",
        "lldp": "PP_4735",
        "ppsA": "PP_2082",
        "maeB": "PP_5085",
        "mdh": "PP_0654",
        "mqo-II": "PP_1251",
        "putA": "PP_4947",
        "argE": "PP_5186",
        "speC": "PP_0864",
        "anmK": "PP_0434",
        "phaA": "PP_5003",
        "phaC-II": "PP_5005",
    },
    provenance=Provenance(
        source_uri=BANERJEE2020_SI5_RELPATH,
        citation_key=BANERJEE2020_KEY,
        sha256=BANERJEE2020_SI5_SHA256,
        page="Supplementary Data 1: dCpf1-CRISPR Gene Target List",
    ),
    quote=(
        "Gene ID | Gene | Gene Name: PP 1444 gcd; PP 2082 ppsA; PP 0654 mdh; "
        "PP 1251 mqo-II; PP 5085 maeB; PP 2168 tal; PP 0864 speC; PP 4947 putA; "
        "PP 5186 argE; PP 0434 anmK; PP 5003 phaA; PP 5005 phaC-II; PP 4735 lldP"
    ),
    note="the provenance chain is Czajka Table 1 -> Banerjee 2020 Supplementary Data 1",
)

# --------------------------------------------------------------------------- #
# Flux-table parsing (the pinned OCR text)
# --------------------------------------------------------------------------- #
#: Which supplementary table holds each strain's fit.
STRAIN_TABLE: Final[dict[str, str]] = {"WT": "S4", "Eng": "S5", "PSP": "S6"}
_TABLE_ORDER: Final = ("S4", "S5", "S6", "S7")
_INT = re.compile(r"^-?\d+$")


class WorkbookFormatError(ValueError):
    """The OCR table does not match the pinned layout."""


class StrainMap(BaseModel):
    """One strain's parsed flux map: best fits and their released bounds."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    strain: str
    net_flux: dict[str, int]
    net_flux_lower: dict[str, int]
    net_flux_upper: dict[str, int]
    ssr: dict[str, int]
    absolute_flux: dict[str, str]
    std_err: dict[str, str]


def _table_rows(lines: list[str], tag: str) -> list[list[str]]:
    """The pipe-delimited body rows of ``Table <tag>``, HTML-unescaped, 6 cells each."""
    heads: dict[str, int] = {}
    for i, line in enumerate(lines):
        match = re.match(r"^(?:## )?Table (S[4567])\.", line)
        if match:
            heads[match.group(1)] = i
    if tag not in heads:
        raise WorkbookFormatError(f"Table {tag} not found in the OCR text")
    start = heads[tag]
    end = min(
        (heads[other] for other in _TABLE_ORDER if heads.get(other, -1) > start),
        default=len(lines),
    )
    rows: list[list[str]] = []
    for line in lines[start + 1 : end]:
        if not line.startswith("|") or line.startswith("| ---"):
            continue
        cells = [html.unescape(c.strip()) for c in line.strip().strip("|").split("|")]
        if len(cells) == 6 and "Reaction" not in cells[0]:
            rows.append(cells)
    return rows


def parse_strain_map(
    lines: list[str], strain: str, co2_cells: dict[str, dict[str, int]]
) -> StrainMap:
    """Parse one strain's table into typed maps, applying the text-layer overrides.

    The ``CO2_unlabeled <-> CO2`` upper bound of the Eng fit is ``-`` in the OCR (its
    second line wrapped off the page), so it is read from ``co2_cells`` (the pinned
    PDF's text layer). The matching standard errors are kept in ``std_err`` for the
    not-stored ledger.
    """
    rows = _table_rows(lines, STRAIN_TABLE[strain])
    net_flux: dict[str, int] = {}
    lower: dict[str, int] = {}
    upper: dict[str, int] = {}
    ssr: dict[str, int] = {}
    absolute: dict[str, str] = {}
    std_err: dict[str, str] = {}
    for reaction, best, serr, lb, ub, absf in rows:
        if reaction == "SSR":
            if not (_INT.match(best) and _INT.match(lb) and _INT.match(ub)):
                raise WorkbookFormatError(f"{strain} SSR row not numeric: {rows!r}")
            ssr["best"] = int(best)
            ssr["lower"] = int(lb)
            ssr["upper"] = int(ub)
            continue
        if reaction in net_flux:
            raise WorkbookFormatError(f"{strain}: reaction {reaction!r} appears twice")
        override_serr = _co2_override(strain, reaction, "std_err", co2_cells)
        override_ub = _co2_override(strain, reaction, "ub", co2_cells)
        std_err[reaction] = str(override_serr) if override_serr is not None else serr
        if override_ub is not None:
            ub = str(override_ub)
        if not (_INT.match(best) and _INT.match(lb) and _INT.match(ub)):
            raise WorkbookFormatError(
                f"{strain}: non-integer best/LB/UB in {reaction!r}: {best},{lb},{ub}"
            )
        net_flux[reaction] = int(best)
        lower[reaction] = int(lb)
        upper[reaction] = int(ub)
        absolute[reaction] = absf
    if not net_flux:
        raise WorkbookFormatError(f"{strain}: no reactions parsed")
    return StrainMap(
        strain=strain,
        net_flux=net_flux,
        net_flux_lower=lower,
        net_flux_upper=upper,
        ssr=ssr,
        absolute_flux=absolute,
        std_err=std_err,
    )


def _co2_override(
    strain: str, reaction: str, field: str, co2_cells: dict[str, dict[str, int]]
) -> int | None:
    """The text-layer value for the CO2_unlabeled row, if this cell was overridden."""
    if reaction != "CO2_unlabeled <-> CO2":
        return None
    key = {"WT": "wt", "Eng": "eng", "PSP": "psp"}[strain]
    cell = co2_cells.get(f"{key}_co2_unlabeled", {})
    value = cell.get(field)
    return int(value) if value is not None else None


# --------------------------------------------------------------------------- #
# The three text-layer cells (owner ruling 2026-12-18, CO2_TEXT_LAYER_RULING_QUOTE)
# --------------------------------------------------------------------------- #
def _pdftotext_version() -> str:
    """The pdftotext (poppler) version, for the extraction's provenance."""
    out = subprocess.run(
        ["pdftotext", "-v"], capture_output=True, text=True, check=False
    )
    text = (out.stderr or "") + (out.stdout or "")
    match = re.search(r"pdftotext version (\S+)", text)
    return match.group(1) if match else "unknown"


def _page_tokens(page_lines: list[str]) -> list[list[tuple[int, str]]]:
    """Each page line as a list of (column, text) tokens."""
    return [
        [(m.start(), m.group()) for m in re.finditer(r"\S+", line)]
        for line in page_lines
    ]


def _co2_row(
    page_lines: list[str], page: int
) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    """The ``CO2_unlabeled`` row and its wrapped continuation line, tokenized."""
    lines = _page_tokens(page_lines)
    for i, toks in enumerate(lines):
        if toks and toks[0][1] == "CO2_unlabeled":
            return toks, (lines[i + 1] if i + 1 < len(lines) else [])
    raise WorkbookFormatError(f"CO2_unlabeled row not found on page {page}")


def _join_wrapped(first: tuple[int, str], cont: list[tuple[int, str]]) -> str:
    """Join a first-line token with any continuation digit sharing its END column.

    The table numbers right-align, so a wrapped low-order digit shares the cell's end
    column with the first line's token.
    """

    def end(tok: tuple[int, str]) -> int:
        return tok[0] + len(tok[1])

    hits = [c for c in cont if abs(end(c) - end(first)) <= 1]
    return f"{first[1]}{hits[0][1]}" if hits else first[1]


def _numeric_columns(toks: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """The five data columns (best, std_err, lb, ub, absolute), past column 55."""
    return [t for t in toks if t[0] >= 55]


def co2_cells_from_pages(
    page35: list[str], page40: list[str]
) -> dict[str, dict[str, int]]:
    """Join the three wrapped ``CO2_unlabeled <-> CO2`` cells from the two page texts.

    Table S5 (page 35) wraps its standard error ("22019"/"0" -> 220190) and its upper
    bound ("-"/"124" -> -124); Table S6 (page 40) wraps its standard error
    ("1868"/"20" -> 186820). Nothing is typed by hand.
    """
    eng_a, eng_b = _co2_row(page35, 35)
    eng_cols = _numeric_columns(eng_a)  # best, std_err, lb, ub, absolute
    psp_a, psp_b = _co2_row(page40, 40)
    psp_cols = _numeric_columns(psp_a)
    return {
        "eng_co2_unlabeled": {
            "std_err": int(_join_wrapped(eng_cols[1], eng_b)),
            "ub": int(_join_wrapped(eng_cols[3], eng_b)),
        },
        "psp_co2_unlabeled": {"std_err": int(_join_wrapped(psp_cols[1], psp_b))},
    }


def _pdftotext_page(pdf_path: str | Path, page: int) -> list[str]:
    """``pdftotext -layout`` of one page, as raw lines."""
    out = subprocess.run(
        ["pdftotext", "-layout", "-f", str(page), "-l", str(page), str(pdf_path), "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.split("\n")


def extract_co2_text_layer_cells(pdf_path: str | Path) -> dict[str, dict[str, int]]:
    """Read the three wrapped ``CO2_unlabeled`` cells from the pinned PDF's text layer."""
    verify_sha256(pdf_path, SI4_PDF_SHA256)
    return co2_cells_from_pages(
        _pdftotext_page(pdf_path, 35), _pdftotext_page(pdf_path, 40)
    )


def _co2_provenance() -> dict[str, Any]:
    """The provenance record of the text-layer extraction."""
    return {
        "method": "pdftotext_layout_text_layer",
        "tool": "pdftotext",
        "tool_version": _pdftotext_version(),
        "source_file": SI4_PDF_RELPATH,
        "source_sha256": SI4_PDF_SHA256,
        "pages": {"eng_co2_unlabeled": 35, "psp_co2_unlabeled": 40},
        "ruling": {
            "by": "owner",
            "date": CO2_TEXT_LAYER_RULING_DATE,
            "quote": CO2_TEXT_LAYER_RULING_QUOTE,
            "scope": "these three cells only",
        },
        "extracted_at": datetime.now(UTC).isoformat(),
    }


# --------------------------------------------------------------------------- #
# Record builders (pure)
# --------------------------------------------------------------------------- #
PRODUCTION_MEDIUM_GAPS: Final = [
    ProvenanceGap(
        field="duration_hours",
        reason=ProvenanceGapReason.not_reported_by_primary,
        note=(
            "the fit represents the growth phase (<= 6 h), not a single harvest time; "
            "the paper states no single culture duration for the fit"
        ),
    )
]


def production_medium() -> Media:
    """M9 minimal medium with 10 g/L glucose, the defined production base."""
    medium = SOURCED_VALUES["medium"]
    return Media(
        name="M9 minimal medium",
        state="liquid",
        is_synthetic=True,
        base_medium="M9",
        components=[
            MediaComponent(
                compound=resolved_compound("D-glucose"),
                role=MediaComponentRole.carbon_source,
                concentration=Concentration(
                    value=float(medium.value["glucose_g_per_l"]),
                    unit=ConcentrationUnit.g_per_l,
                ),
                provenance=[medium],
                note=(
                    "the glucose was 13C-labeled (parallel tracers); the compound table "
                    "has no isotopologue entry, so the label is stated here"
                ),
            )
        ],
        provenance=[medium],
    )


def environment() -> Environment:
    """The production culture: M9 + 10 g/L glucose at 30 C, aerobic, with its inducers.

    All three strains were subcultured into the same M9 production medium, which carries
    3 g/L arabinose and 0.5 mM IPTG, so the environment is shared. Kanamycin (released
    as 50 ug/L, for pTE327 selection in PSP) is NOT a typed perturbation here: the
    ConcentrationUnit vocabulary has no ug/L member and converting the released value is
    forbidden, so the selection is recorded in the PSP genotype string (``neo``) instead
    of being converted.
    """
    inducers = SOURCED_VALUES["inducers"]
    perturbations: list[EnvironmentPerturbationType] = [
        SmallMoleculePerturbation(
            compound=resolved_compound("arabinose"),
            concentration=Concentration(
                value=float(inducers.value["arabinose_g_per_l"]),
                unit=ConcentrationUnit.g_per_l,
            ),
        ),
        SmallMoleculePerturbation(
            compound=resolved_compound("IPTG"),
            concentration=Concentration(
                value=float(inducers.value["iptg_mM"]),
                unit=ConcentrationUnit.millimolar,
            ),
        ),
    ]
    return Environment(
        media=production_medium(),
        temperature=Temperature(
            value=float(SOURCED_VALUES["temperature"].value),
            unit=TemperatureUnit.celsius,
        ),
        perturbations=perturbations,
        aerobicity="aerobic",
        duration_hours=None,
        provenance_gaps=list(PRODUCTION_MEDIUM_GAPS),
    )


def _indigoidine_cassette() -> list[GenePerturbationType]:
    """The two chromosomal indigoidine-pathway genes of the Eng/PSP cassette."""
    cassette: list[GenePerturbationType] = []
    for gene in ("bpsA", "sfp"):
        cassette.append(
            HeterologousPathwayPerturbation(
                systematic_gene_name=gene,
                perturbed_gene_name=gene,
                gene_namespace=KT2440_NAMESPACE,
                pathway_name="indigoidine biosynthesis (PP_5402::arap-Sc.bpsA,Bc.sfp)",
                source_organism=None,
                is_heterologous=True,
                localization=Localization.chromosomal_integration,
                integration_locus="PP_5402",
                construct_name="PP_5402::arap-Sc.bpsA,Bc.sfp",
                placement=None,
                provenance_gaps=[
                    ProvenanceGap(
                        field="source_organism",
                        reason=ProvenanceGapReason.not_reported_by_primary,
                        note=(
                            "Table 1 abbreviates the origin as 'Sc.'/'Bc.' only and "
                            "states no full organism name for the part"
                        ),
                    ),
                    ProvenanceGap(
                        field="placement",
                        reason=ProvenanceGapReason.not_released_by_primary,
                        note=(
                            "no construct sequence is released; Table 1 names the "
                            "integration locus (PP_5402) and the parts only"
                        ),
                    ),
                ],
            )
        )
    return cassette


def _crispri_array() -> list[GenePerturbationType]:
    """One CRISPRi perturbation per distinct array target (13; mqo-II printed twice)."""
    tags: dict[str, str] = dict(ARRAY_TAGS.value)
    names = list(dict.fromkeys(SOURCED_VALUES["array_targets"].value))
    array: list[GenePerturbationType] = []
    for name in names:
        array.append(
            CrisprInterferencePerturbation(
                systematic_gene_name=tags[name],
                perturbed_gene_name=name,
                gene_namespace=KT2440_NAMESPACE,
                crispr=CrisprConstruct(
                    effector=str(SOURCED_VALUES["effector"].value),
                    guide_sequence=None,
                    library_pool="pTE327 14-gene dCpf1 CRISPRi array",
                ),
            )
        )
    return array


def genotype(strain: str) -> Genotype:
    """The strain's edits relative to the KT2440 reference assembly."""
    if strain == "WT":
        return Genotype(perturbations=[])
    if strain == "Eng":
        return Genotype(perturbations=_indigoidine_cassette())
    return Genotype(perturbations=_indigoidine_cassette() + _crispri_array())


def strain_background(strain: str) -> StrainBackground:
    """The strain's KT2440 background, carrying its verbatim Table 1 genotype string."""
    sourced = {
        "WT": SOURCED_VALUES["wt_strain"],
        "Eng": SOURCED_VALUES["eng_strain"],
        "PSP": SOURCED_VALUES["psp_strain"],
    }[strain]
    provenance = [sourced]
    parents: list[str] | None
    if strain == "WT":
        parents = None
    elif strain == "Eng":
        parents = ["KT2440"]
    else:
        parents = ["Eng strain"]
        provenance.append(ARRAY_TAGS)
    return StrainBackground(
        name=strain,
        reference_strain=PARENT_STRAIN,
        assembly_set=ASSEMBLY_SET,
        parents=parents,
        genotype_statement=str(sourced.value),
        provenance=provenance,
    )


def flux_phenotype(strain_map: StrainMap) -> FluxPhenotype:
    """One strain's released best-fit map and its 95% confidence bounds."""
    return FluxPhenotype(
        net_flux=dict(strain_map.net_flux),
        net_flux_lower=dict(strain_map.net_flux_lower),
        net_flux_upper=dict(strain_map.net_flux_upper),
        confidence_level=CONFIDENCE_LEVEL,
        measurement_type=MEASUREMENT_TYPE,
        n_samples=None,
        provenance_gaps=[
            ProvenanceGap(
                field="n_samples",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note=(
                    "the fit is over parallel labeling experiments; the Methods list "
                    "three tracer schemes and Fig. S7 shows two, with no single stated "
                    "count per strain's fit"
                ),
            )
        ],
    )


def reference_phenotype() -> FluxPhenotype:
    """KT2440's reference map: not released separately (a typed gap)."""
    return FluxPhenotype(
        net_flux=None,
        confidence_level=CONFIDENCE_LEVEL,
        measurement_type=MEASUREMENT_TYPE,
        provenance_gaps=[
            ProvenanceGap(
                field="net_flux",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note=(
                    "no separate reference (parent-strain) flux map is released; the "
                    "three strains are the measurements"
                ),
            ),
            ProvenanceGap(
                field="n_samples",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="no reference fit is released",
            ),
        ],
    )


def build_reference(
    dataset_name: str, genome_reference: ReferenceGenome
) -> FluxExperimentReference:
    """KT2440 on the production medium, its flux map a typed gap."""
    return FluxExperimentReference(
        dataset_name=dataset_name,
        genome_reference=genome_reference,
        environment_reference=environment(),
        phenotype_reference=reference_phenotype(),
    )


# --------------------------------------------------------------------------- #
# Mirror paths and raw deposit
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/czajkaTuningHighPerforming2022``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def library_dir(data_root: str | None = None) -> Path:
    """This key's directory in the OCR library mirror."""
    return Path(data_root or _data_root()) / LIBRARY_DIR_REL


def _sha256(path: str | Path) -> str:
    """Streaming sha256 of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_co2_cells(data_root: str | None = None) -> dict[str, dict[str, int]]:
    """The deposited text-layer cells, read from the raw mirror (no PDF read)."""
    path = raw_mirror_dir(data_root) / CO2_DERIVED_RELPATH
    payload = json.loads(path.read_text())
    return {k: v for k, v in payload.items() if k != "provenance"}


def deposit_raw_mirror(data_root: str | None = None) -> Path:
    """Deposit the consumed raw inputs into the raw mirror (idempotent by sha256).

    Copies the pinned advanced-OCR text of ``si4``, runs the committed text-layer
    extraction of the three ``CO2_unlabeled`` cells from the pinned PDF into
    ``derived/``, and writes the manifest. ``pdftotext`` runs here, offline, never in
    ``process`` or in a test.
    """
    root = raw_mirror_dir(data_root)
    lib = library_dir(data_root)

    ocr_src = lib / SI4_OCR_RELPATH
    verify_sha256(ocr_src, SI4_OCR_SHA256)
    ocr_dest = root / "si" / SI4_OCR_FILENAME
    ocr_dest.parent.mkdir(parents=True, exist_ok=True)
    if ocr_dest.exists():
        verify_sha256(ocr_dest, SI4_OCR_SHA256)
    else:
        shutil.copy2(ocr_src, ocr_dest)

    pdf_src = root / SI4_PDF_RELPATH
    verify_sha256(pdf_src, SI4_PDF_SHA256)
    cells = extract_co2_text_layer_cells(pdf_src)
    derived = root / CO2_DERIVED_RELPATH
    derived.parent.mkdir(parents=True, exist_ok=True)
    derived.write_text(
        json.dumps({**cells, "provenance": _co2_provenance()}, indent=2, sort_keys=True)
    )

    manifest = Manifest(
        citation_key=CITATION_KEY,
        doi=PAPER_DOI,
        title=PAPER_TITLE,
        files=[
            ArtifactRecord(
                path=f"si/{SI4_OCR_FILENAME}",
                role="raw_data",
                bytes=ocr_dest.stat().st_size,
                sha256=SI4_OCR_SHA256,
                source=f"{CITATION_KEY}/{SI4_OCR_RELPATH}",
                original_filename="si4.md",
                retrieval=RetrievalRecord(
                    method=RetrievalMethod.manual_browser,
                    source_url=f"mineru-ocr://{CITATION_KEY}/{SI4_OCR_RELPATH}",
                    retriever="torchcell.literature.ocr.ocr_pdfs_into",
                    params={"variant": "mineru-4.2.3-advanced-ocr-dpi300"},
                    sha256=SI4_OCR_SHA256,
                    retrieved_at=datetime.now(UTC).isoformat(),
                ),
            ),
            ArtifactRecord(
                path=CO2_DERIVED_RELPATH,
                role="raw_data",
                bytes=derived.stat().st_size,
                sha256=_sha256(derived),
                source=f"text-layer of {CITATION_KEY}/{SI4_PDF_RELPATH}",
                original_filename=CO2_DERIVED_FILENAME,
                retrieval=RetrievalRecord(
                    method=RetrievalMethod.manual_browser,
                    source_url=f"pdftotext://{CITATION_KEY}/{SI4_PDF_RELPATH}",
                    retriever=f"{__name__}.extract_co2_text_layer_cells",
                    params={
                        "pages": "35,40",
                        "ruling": (
                            f"owner {CO2_TEXT_LAYER_RULING_DATE}: "
                            f"{CO2_TEXT_LAYER_RULING_QUOTE}"
                        ),
                    },
                    sha256=_sha256(derived),
                    retrieved_at=datetime.now(UTC).isoformat(),
                ),
            ),
        ],
        si_data_sources=[
            f"{CITATION_KEY}/{SI4_OCR_RELPATH}",
            f"{CITATION_KEY}/{SI4_PDF_RELPATH}",
            f"{BANERJEE2020_KEY}/{BANERJEE2020_SI5_RELPATH}",
        ],
        provenance_complete=True,
        created_at=datetime.now(UTC).isoformat(),
    )
    (root / "flux_manifest.json").write_text(manifest.model_dump_json(indent=2))
    return root


# --------------------------------------------------------------------------- #
# The dataset
# --------------------------------------------------------------------------- #
STRAINS: Final = ("WT", "Eng", "PSP")
EXPECTED_RECORDS: Final = 3


@register_dataset
class FluxCzajka2022Dataset(ExperimentDataset):
    """Czajka 2022's three released 13C-MFA net-flux maps (WT, Eng, PSP)."""

    organism = Organism.pputida

    REFERENCE_STRAIN: ClassVar[str] = PARENT_STRAIN

    def __init__(
        self,
        root: str = DATASET_ROOT_REL,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize at the dev-tree root."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return FluxExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return FluxExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The consumed OCR text and the derived text-layer cells."""
        return [SI4_OCR_FILENAME, CO2_DERIVED_FILENAME]

    def download(self) -> None:
        """Link the deposited OCR text and derived cells into ``raw/``, sha-verified."""
        data_root = _data_root()
        mirror = raw_mirror_dir(data_root)
        os.makedirs(self.raw_dir, exist_ok=True)
        link_verified(
            mirror / "si" / SI4_OCR_FILENAME,
            osp.join(self.raw_dir, SI4_OCR_FILENAME),
            SI4_OCR_SHA256,
        )
        derived = mirror / CO2_DERIVED_RELPATH
        link_verified(
            derived, osp.join(self.raw_dir, CO2_DERIVED_FILENAME), _sha256(derived)
        )

    @post_process
    def process(self) -> None:
        """One FluxExperiment per strain, 3 in all; no PDF is read here."""
        verify_raw_files(self.raw_dir, {SI4_OCR_FILENAME: SI4_OCR_SHA256})
        lines = (
            Path(osp.join(self.raw_dir, SI4_OCR_FILENAME))
            .read_text(encoding="utf-8")
            .split("\n")
        )
        co2 = json.loads(Path(osp.join(self.raw_dir, CO2_DERIVED_FILENAME)).read_text())
        co2_cells = {k: v for k, v in co2.items() if k != "provenance"}
        maps = {s: parse_strain_map(lines, s, co2_cells) for s in STRAINS}

        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for index, strain in enumerate(STRAINS):
                reference = build_reference(
                    self.name,
                    assembly_reference(
                        PARENT_STRAIN, background=strain_background(strain)
                    ),
                )
                experiment = FluxExperiment(
                    dataset_name=self.name,
                    genotype=genotype(strain),
                    environment=environment(),
                    phenotype=flux_phenotype(maps[strain]),
                )
                txn.put(
                    f"{index}".encode(),
                    self._intern_record(experiment, reference, PUBLICATION, itxn),
                )
        env.close()
        interned_env.close()
        self._write_not_stored(maps)

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside ``process`` for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in ``process``."""
        raise NotImplementedError("FluxCzajka2022Dataset builds records in process()")

    def _write_not_stored(self, maps: dict[str, StrainMap]) -> None:
        """Document every released flux-table column this dataset does not store."""
        out = Path(self.processed_dir).parent / "preprocess"
        out.mkdir(parents=True, exist_ok=True)
        payload = {
            "standard_error_column": {
                "why": (
                    "FluxPhenotype stores a flux fit's uncertainty as the released "
                    "confidence interval (net_flux_lower/upper), not as a scalar "
                    "statistic, by the served class's design; the interval is stored"
                ),
                "n_values": {s: len(m.std_err) for s, m in maps.items()},
                "text_layer_recovered_cells": {
                    "Eng CO2_unlabeled <-> CO2 std_err": maps["Eng"].std_err[
                        "CO2_unlabeled <-> CO2"
                    ],
                    "PSP CO2_unlabeled <-> CO2 std_err": maps["PSP"].std_err[
                        "CO2_unlabeled <-> CO2"
                    ],
                },
                "values": {s: m.std_err for s, m in maps.items()},
            },
            "absolute_flux_column": {
                "why": (
                    "the derived rescaling of the stored best-fit column by the "
                    "strain's absolute glucose uptake (best fit / 100 x uptake)"
                ),
                "n_values": {s: len(m.absolute_flux) for s, m in maps.items()},
                "values": {s: m.absolute_flux for s, m in maps.items()},
            },
            "ssr_rows": {
                "why": "whole-fit chi-square goodness-of-fit, not a per-reaction flux",
                "values": {s: m.ssr for s, m in maps.items()},
            },
        }
        (out / "not_stored.json").write_text(json.dumps(payload, indent=2))


# --------------------------------------------------------------------------- #
# L0-L4 verification
# --------------------------------------------------------------------------- #
Record = Mapping[str, Any]

VERIFIER_PROVENANCE: Final = Provenance(
    source_uri=f"$DATA_ROOT/{RAW_DIR_REL}/si/{SI4_OCR_FILENAME}",
    citation_key=CITATION_KEY,
    sha256=SI4_OCR_SHA256,
    method="one FluxExperiment per released flux table (S4 WT, S5 Eng, S6 PSP): the "
    "best fit, LB and UB of every reaction row, verbatim; the standard-error and "
    "absolute-flux columns and the SSR rows are in the not-stored ledger; no separate "
    "reference map is released, a typed gap",
    page="Supplementary Tables S4-S6",
)


def _record_strain(record: Record) -> str:
    """The strain a stored record measures, read off its reference background."""
    return str(record["reference"]["genome_reference"]["background"]["name"])


def _l1_one_record_per_table(records: Sequence[Record]) -> LevelResult:
    """L1: the store holds exactly one record for each released flux table."""
    strains = [_record_strain(r) for r in records]
    return LevelResult(
        level=Level.L1,
        name="one_record_per_released_table",
        passed=sorted(strains) == sorted(STRAINS),
        message=f"{len(records)} records carry strains {sorted(strains)}",
        details={"strains": strains},
    )


def _l2_values_equal_tables(
    records: Sequence[Record], maps: Mapping[str, StrainMap]
) -> LevelResult:
    """L2: every stored number equals the re-read table cell."""
    mismatched: list[str] = []
    n_values = 0
    for record in records:
        strain = _record_strain(record)
        phenotype = record["experiment"]["phenotype"]
        for field in ("net_flux", "net_flux_lower", "net_flux_upper"):
            released = getattr(maps[strain], field)
            n_values += len(released)
            if phenotype[field] != released:
                mismatched.append(f"{strain}.{field}")
    return LevelResult(
        level=Level.L2,
        name="value_fidelity_to_released_tables",
        passed=not mismatched,
        message=f"{n_values} stored values equal Tables S4-S6; mismatched {mismatched}",
        details={"n_values": n_values, "mismatched": mismatched},
    )


def _l3_interval_and_reference(records: Sequence[Record]) -> LevelResult:
    """L3: one measurement type, ordered 95% bounds, and a gapped reference map."""
    types = {r["experiment"]["phenotype"]["measurement_type"] for r in records}
    disordered: list[str] = []
    for record in records:
        phenotype = record["experiment"]["phenotype"]
        if phenotype["confidence_level"] != CONFIDENCE_LEVEL:
            disordered.append(f"{_record_strain(record)}: confidence_level")
        for reaction, best in phenotype["net_flux"].items():
            low = phenotype["net_flux_lower"][reaction]
            high = phenotype["net_flux_upper"][reaction]
            if not low <= best <= high:
                disordered.append(f"{_record_strain(record)}: {reaction}")
    reference_gapped = [
        r["reference"]["phenotype_reference"]["net_flux"] is None
        and any(
            gap["field"] == "net_flux"
            for gap in r["reference"]["phenotype_reference"]["provenance_gaps"]
        )
        for r in records
    ]
    passed = types == {MEASUREMENT_TYPE} and not disordered and all(reference_gapped)
    return LevelResult(
        level=Level.L3,
        name="flux_interval_and_gapped_reference",
        passed=passed,
        message=f"types {sorted(types)}; {len(disordered)} best fits outside their "
        f"bounds; {sum(reference_gapped)} of {len(records)} references carry the "
        "unreleased-map gap",
        details={"disordered": disordered},
    )


def _l4_array_targets_are_kt2440_genes(
    records: Sequence[Record], universe: set[str]
) -> LevelResult:
    """L4 (a finding, never a gate): each CRISPRi target tag is a KT2440 gene row."""
    loci = {
        str(p["systematic_gene_name"])
        for r in records
        for p in r["experiment"]["genotype"]["perturbations"]
        if not p.get("is_heterologous")
    }
    missing = sorted(loci - universe)
    return LevelResult(
        level=Level.L4,
        name="perturbed_locus_in_kt2440_annotation",
        passed=True,
        message=f"{len(loci) - len(missing)} of {len(loci)} keyed loci are KT2440 gene "
        f"rows; missing {missing} (reported as a finding: the genome never gates)",
        details={"loci": sorted(loci), "missing": missing},
    )


def verify_build(dataset_root: str, data_root: str | None = None) -> VerificationReport:
    """L0-L4 over the built store; writes ``preprocess/verification_report.json``."""
    from pydantic import TypeAdapter

    from torchcell.datamodels.schema import ExperimentType
    from torchcell.verification.levels import l0_structural, l1_count
    from torchcell.verification.runners import (
        BACTERIAL_GENE_ASSEMBLIES,
        _bacterial_gene_set,
        load_records,
    )

    base = data_root or _data_root()
    records = load_records(dataset_root)
    validate: Callable[[Any], object] = TypeAdapter(ExperimentType).validate_python
    report = VerificationReport(
        dataset_name=osp.basename(osp.normpath(dataset_root)),
        provenance=VERIFIER_PROVENANCE,
    )
    report.add(l0_structural((r["experiment"] for r in records), validate))
    report.add(l1_count(len(records), EXPECTED_RECORDS))
    report.add(_l1_one_record_per_table(records))
    ocr = raw_mirror_dir(base) / "si" / SI4_OCR_FILENAME
    verify_sha256(str(ocr), SI4_OCR_SHA256)
    lines = ocr.read_text(encoding="utf-8").split("\n")
    co2_cells = read_co2_cells(base)
    maps = {s: parse_strain_map(lines, s, co2_cells) for s in STRAINS}
    report.add(_l2_values_equal_tables(records, maps))
    report.add(_l3_interval_and_reference(records))
    for value in SOURCED_VALUES.values():
        report.add(audit_sourced_value(value, Path(base) / "torchcell-library"))
    universe = _bacterial_gene_set(BACTERIAL_GENE_ASSEMBLIES[ASSEMBLY_SET], base)
    report.add(_l4_array_targets_are_kt2440_genes(records, universe))
    out = osp.join(dataset_root, "preprocess", "verification_report.json")
    os.makedirs(osp.dirname(out), exist_ok=True)
    with open(out, "w") as handle:
        handle.write(report.model_dump_json(indent=2))
    return report


def main(argv: list[str] | None = None) -> int:
    """Deposit the raw mirror, build the dev store, or verify it."""
    parser = argparse.ArgumentParser(description="Czajka 2022 13C-MFA flux loader")
    parser.add_argument(
        "--deposit", action="store_true", help="deposit the consumed raw inputs"
    )
    parser.add_argument("--build", action="store_true", help="build the dev store")
    parser.add_argument("--verify", action="store_true", help="verify the dev store")
    parser.add_argument("--root", default=DATASET_ROOT_REL)
    args = parser.parse_args(argv)
    if args.deposit:
        print(deposit_raw_mirror())
    if args.build:
        dataset = FluxCzajka2022Dataset(root=args.root)
        print(f"{len(dataset)} records")
    if args.verify:
        report = verify_build(args.root)
        print(report.summary())
        return 0 if report.passed else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
