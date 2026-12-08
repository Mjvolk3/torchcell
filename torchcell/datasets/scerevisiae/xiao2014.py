# torchcell/datasets/scerevisiae/xiao2014
# [[torchcell.datasets.scerevisiae.xiao2014]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/xiao2014
# Test file: tests/torchcell/datasets/scerevisiae/test_xiao2014.py
"""Xiao 2014 furfural-tolerance maximum specific growth rates (26 released rows).

Xiao & Zhao 2014 (Biotechnol Biofuels 7:78, doi:10.1186/1754-6834-7-78) used the
RNAi-assisted genome evolution (RAGE) method in *S. cerevisiae* BY4741 (strain BAD,
carrying an integrated *S. castellii* Argonaute/Dicer RNAi pathway) to select for
furfural-resistant clones, recovering RNAi knockdowns of SIZ1 and GCN4, and then
characterized deletion, knockdown and complementation strains. The per-record release
is NOT a genome-wide screen (the title notwithstanding): the SI holds no per-gene
enrichment matrix, only the maximum-specific-growth-rate tables. This loader stores
those growth rates.

RECORD = one released table row as an ``EnvironmentResponseExperiment``
(``measurement_type=growth_rate``, ``assay_type=liquid_od_growth``, units "h^-1"), the
sibling model of the Crook 2016 RNAi-tolerance loader. 26 rows:

- Table 1 (article ``paper.md``, 0.8 g/L furfural in SC): 5 rows
  BAD, siz1D, siz1D-P, siz1D-SIZ1, gcn4D.
- Table 2 (article ``paper.md``, 0.8 g/L furfural, other backgrounds): 4 rows
  HZ848, HZ848-siz1D, W303a, W303a-siz1D.
- Table S3 (SI ``si/si1.docx``, SC + 20 g/L glucose, NO inhibitor = control): 7 rows
  BAD, siz1D, gcn4D, siz1D-GCN4-kd, BAD-P, SIZ1-kd, GCN4-kd.
- Table S4 (SI ``si/si1.docx``, 1.2 g/L furfural): 5 rows; (2.0 g/L furfural): 5 rows.
  At 2.0 g/L the BAD, gcn4D and GCN4-kd cells are a dash: "For those mutants with no
  obvious cell growth observed after 72 h incubation, the maximum specific growth rates
  are represented by dash." Those three are STORED, not dropped, as a qualitative call
  (``environment_response=None``, ``category=severely_reduced``, ``category_label='-'``).

Uncertainty is ``sample_sd`` (every table states "mean +/- SD (n = 3)" or "standard
deviation of the mean (n=3)"), ``n_samples=3``, ``sample_unit=biological_replicate``.

GENOTYPE, from Table 3 ("Strains and plasmids"), every identifier stored verbatim and
no genome consulted:

- the *S. castellii* RNAi machinery (ago1, dcr1 integrated at the delta-site) as two
  ``GeneAdditionPerturbation``, present in BAD and every BAD-derived strain and absent
  from the HZ848 and W303a backgrounds of Table 2;
- a deletion as a ``ReleasedIdentifierPerturbation`` (``released_kind=deletion``) with
  the source's disruption marker in ``cassette`` (siz1D::leu2, gcn4D::leu2,
  HZ848 siz1D::ura3, W303a siz1D::hygromycin B) and the background in ``strain_id``;
- an RNAi knockdown (SIZ1-kd, GCN4-kd, siz1D-GCN4-kd) as a
  ``ReleasedIdentifierPerturbation`` with ``released_kind=rnai_knockdown`` on the target
  plus a ``GeneAdditionPerturbation`` for the pRS416-TTrcx-<gene> dsRNA cassette plasmid;
- a plasmid-borne addition (the pRS416-TTrcx / pRS416e URA3 marker of the empty-vector
  controls BAD-P and siz1D-P, which is what keeps them distinct from BAD and siz1D; the
  SIZ1 copy of the complementation strain siz1D-SIZ1) as a ``GeneAdditionPerturbation``.

The two pure parent backgrounds HZ848 and W303a carry no designed edit, so their
genotype is empty; the strain name is kept in the record's ``genome_reference.strain``.

ENVIRONMENT: SC (Methods: the tolerance assay is run in SC, pH 5.6, 30 C), the furfural
dose as a ``SmallMoleculePerturbation`` (0.8 / 1.2 / 2.0 g/L), and no environmental
perturbation for the Table S3 control condition. ``screen_id`` is the source table so
a strain's rate at one dose stays distinct from its rate at another.

COUNTS: 26 released growth-rate rows -> 26 stored records (23 numeric, 3 qualitative
no-growth). Nothing is filtered, collapsed or deduplicated. Table S5's fermentation
parameters (biomass, ethanol, glycerol, productivity, yield, carbon balance for BAD and
siz1D) are a DISTINCT bioprocess-measurement family, not maximum specific growth rate;
they are named in ``dropped_records.json`` and held out of this single-phenotype loader
as a separate candidate.

DATA SOURCE: the raw mirror ``$DATA_ROOT/torchcell-raw/xiaoGenomewideRNAiScreen2014/``
holds the publisher PDF (``paper.pdf``), its MinerU 4.2.3 OCR (``paper.md``) and the
PMC/Springer SI (``si/si1.docx``), each sha256-pinned here and in the mirror manifest.
Tables 1-2 are read from ``paper.md`` and Tables S3-S4 from ``si/si1.docx`` (stdlib
``zipfile`` over ``word/document.xml``; no new dependency), and every stored row is
audited cell by cell against those pinned files on each build.
"""

from __future__ import annotations

import json
import logging
import os
import os.path as osp
import re
import zipfile
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel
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
from torchcell.datamodels.media import SC
from torchcell.datamodels.schema import (
    AssayType,
    Concentration,
    ConcentrationUnit,
    Environment,
    EnvironmentPerturbationType,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    EnvironmentResponsePhenotype,
    Experiment,
    ExperimentReference,
    GeneAdditionPerturbation,
    GeneIdNamespace,
    Genotype,
    Localization,
    MeasurementType,
    Publication,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    ResponseCategory,
    SampleUnit,
    SmallMoleculePerturbation,
    Temperature,
    UncertaintyType,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import Manifest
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

DOI = "10.1186/1754-6834-7-78"
CITATION_KEY = "xiaoGenomewideRNAiScreen2014"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"

PDF_FILENAME = "paper.pdf"
PDF_REL = "paper.pdf"
PDF_SHA256 = "ed88cbabf41ca3aff61b5e4fd7e69d963df85c7052717de0d4433ef870538c9c"
PAPER_MD = "paper.md"
PAPER_MD_REL = "paper.md"
PAPER_MD_SHA256 = "3ac3d99f39323a1fdcf823b41e7b04c52907922d39848d5d1a6884c62694a77e"
SI_DOCX = "si1.docx"
SI_DOCX_REL = "si/si1.docx"
SI_DOCX_SHA256 = "e0fb2efbc3b4088ecca09f2b9b726b8511b44a341f9dd4b2e37f69021be6c4da"

GENE_NS: GeneIdNamespace = "scerevisiae_s288c_sgd_systematic"


# --------------------------------------------------------------------------- #
# Sourced values
# --------------------------------------------------------------------------- #
def _paper(
    value: Any, quote: str, *, page: str, note: str | None = None
) -> SourcedValue:
    """Bind a value to a verbatim quote in the sha256-pinned OCR of the article."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU 4.2.3 OCR of the publisher PDF (torchcell-library mirror)",
            page=page,
        ),
    )


def _si(value: Any, quote: str, *, page: str, note: str | None = None) -> SourcedValue:
    """Bind a value to a verbatim quote in the sha256-pinned SI docx (raw released SI)."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=SI_DOCX_REL,
            citation_key=CITATION_KEY,
            sha256=SI_DOCX_SHA256,
            method="raw released SI (word/document.xml of the PMC/Springer .docx)",
            page=page,
        ),
    )


TEMPERATURE_C = _paper(
    30.0,
    "stationary-phase cells grown in SC medium were transferred into 5 mL of SC medium "
    "containing a specific inhibitor (0.8 g/L furfural, 1.2 g/L furfural, 2.0 g/L "
    "furfural, 1.26 g/L HMF or 1.72 mg/L menadione) in a 15-mL round-bottom Falcon tube "
    "(30°C, 250 rpm).",
    page="Methods, 'Tolerance assay - calculation of maximum specific growth rates'",
)
MEDIUM_STATEMENT = _paper(
    "SC",
    "Maximum specific growth rate was used as an indicator for the cellular tolerance "
    "towards various inhibitors [12,50,51]. For calculating the maximum specific growth "
    "rates of S. cerevisiae strains, stationary-phase cells grown in SC medium were "
    "transferred into 5 mL of SC medium containing a specific inhibitor",
    page="Methods, 'Tolerance assay - calculation of maximum specific growth rates'",
    note="the tolerance assay is run in SC (not SC-URA, which is used only for the RAGE "
    "plate selection); the initial pH of SC is 5.6 ('The initial pH value of SC medium "
    "was adjusted to 5.6 using 12 M NaOH')",
)
N_REPLICATES = _paper(
    3,
    "Results are presented as mean ± SD (n = 3).",
    page="Table 1 note (also Table 2 note; SI Tables S3-S4 state 'n=3')",
)
UNCERTAINTY_KIND = _paper(
    "sample_sd",
    "Results are presented as mean ± SD (n = 3).",
    page="Table 1 and Table 2 notes",
    note="the SI captions say the same ('Error bars represent the standard deviation of "
    "the mean (n=3)'), so the released +/- is a sample standard deviation",
)
MACHINERY_ORGANISM = _paper(
    "Saccharomyces castellii",
    "Helper plasmid for integration of S. castellii RNAi pathway into delta-site",
    page="Table 3 (Strains and plasmids), helper-plasmid row",
    note="BAD is 'BY4741/δ::TEF1p-ago1-TPI1p-dcr1' (Table 3): the Argonaute (ago1) "
    "and Dicer (dcr1) of the S. castellii RNAi pathway integrated at the delta-site",
)
MACHINERY_LOCUS = _paper(
    "delta-site",
    "BY4741/δ::TEF1p-ago1-TPI1p-dcr1",
    page="Table 3 (Strains and plasmids), BAD row",
    note="the integration is at the Ty1 delta-site, as the BAD genotype string states",
)
CASSETTE_SOURCE = _paper(
    "Saccharomyces cerevisiae",
    "The genomic DNA derived RNAi library was constructed with additional modifications "
    "to prevent self-ligation of vectors and fragments [20].",
    page="Results, 'RAGE screen and isolation of furfural resistant strains'",
    note="each knockdown cassette insert is a fragment of S. cerevisiae genomic DNA, so "
    "the added DNA is native rather than heterologous",
)
FURFURAL_DOSE: dict[str, SourcedValue] = {
    "0.8": _paper(
        0.8,
        "we isolated and confirmed four clones with increased furfural tolerance",
        page="Results; Methods state the tolerance assay doses '0.8 g/L furfural'",
        note="Table 1 and Table 2 report growth rates 'in the presence of 0.8 g/L "
        "furfural' (Table 2 heading: 'in SC medium containing 0.8 g/L furfural')",
    ),
    "1.2": _paper(
        1.2,
        "1.2 g/L furfural",
        page="Methods, tolerance-assay inhibitor list; SI Table S4 'Furfural "
        "concentration (g/L)' column, value 1.2",
    ),
    "2.0": _paper(
        2.0,
        "2.0 g/L furfural",
        page="Methods, tolerance-assay inhibitor list; SI Table S4 'Furfural "
        "concentration (g/L)' column, value 2.0",
    ),
}
NO_GROWTH_RULE = _si(
    "no obvious cell growth observed after 72 h incubation",
    "For those mutants with no obvious cell growth observed after 72 h incubation, the "
    "maximum specific growth rates are represented by dash.",
    page="Table S4 caption",
)

UNITS = "h^-1 (maximum specific growth rate)"


# --------------------------------------------------------------------------- #
# The released rows, as the article and SI print them
# --------------------------------------------------------------------------- #
class ReleasedRow(BaseModel):
    """One released growth-rate cell: a strain measured in one condition."""

    strain: str
    table: str
    furfural_g_per_l: float | None
    growth_rate: float | None
    uncertainty: float | None
    no_growth: bool = False


RELEASED_ROWS: list[ReleasedRow] = [
    # Table 1 (article paper.md): 0.8 g/L furfural in SC
    ReleasedRow(
        strain="BAD",
        table="Table 1",
        furfural_g_per_l=0.8,
        growth_rate=0.15,
        uncertainty=0.00,
    ),
    ReleasedRow(
        strain="siz1Δ",
        table="Table 1",
        furfural_g_per_l=0.8,
        growth_rate=0.26,
        uncertainty=0.00,
    ),
    ReleasedRow(
        strain="siz1Δ-P",
        table="Table 1",
        furfural_g_per_l=0.8,
        growth_rate=0.26,
        uncertainty=0.01,
    ),
    ReleasedRow(
        strain="siz1Δ-SIZ1",
        table="Table 1",
        furfural_g_per_l=0.8,
        growth_rate=0.19,
        uncertainty=0.00,
    ),
    ReleasedRow(
        strain="gcn4Δ",
        table="Table 1",
        furfural_g_per_l=0.8,
        growth_rate=0.16,
        uncertainty=0.01,
    ),
    # Table 2 (article paper.md): 0.8 g/L furfural, other backgrounds
    ReleasedRow(
        strain="HZ848",
        table="Table 2",
        furfural_g_per_l=0.8,
        growth_rate=0.15,
        uncertainty=0.01,
    ),
    ReleasedRow(
        strain="HZ848-siz1Δ",
        table="Table 2",
        furfural_g_per_l=0.8,
        growth_rate=0.19,
        uncertainty=0.00,
    ),
    ReleasedRow(
        strain="W303a",
        table="Table 2",
        furfural_g_per_l=0.8,
        growth_rate=0.19,
        uncertainty=0.01,
    ),
    ReleasedRow(
        strain="W303a-siz1Δ",
        table="Table 2",
        furfural_g_per_l=0.8,
        growth_rate=0.30,
        uncertainty=0.01,
    ),
    # Table S3 (SI docx): SC + 20 g/L glucose, no inhibitor (control condition)
    ReleasedRow(
        strain="BAD",
        table="Table S3",
        furfural_g_per_l=None,
        growth_rate=0.33,
        uncertainty=0.03,
    ),
    ReleasedRow(
        strain="siz1Δ",
        table="Table S3",
        furfural_g_per_l=None,
        growth_rate=0.33,
        uncertainty=0.02,
    ),
    ReleasedRow(
        strain="gcn4Δ",
        table="Table S3",
        furfural_g_per_l=None,
        growth_rate=0.34,
        uncertainty=0.02,
    ),
    ReleasedRow(
        strain="siz1Δ-GCN4-kd",
        table="Table S3",
        furfural_g_per_l=None,
        growth_rate=0.35,
        uncertainty=0.03,
    ),
    ReleasedRow(
        strain="BAD-P",
        table="Table S3",
        furfural_g_per_l=None,
        growth_rate=0.37,
        uncertainty=0.01,
    ),
    ReleasedRow(
        strain="SIZ1-kd",
        table="Table S3",
        furfural_g_per_l=None,
        growth_rate=0.39,
        uncertainty=0.01,
    ),
    ReleasedRow(
        strain="GCN4-kd",
        table="Table S3",
        furfural_g_per_l=None,
        growth_rate=0.39,
        uncertainty=0.04,
    ),
    # Table S4 (SI docx): 1.2 g/L furfural
    ReleasedRow(
        strain="BAD",
        table="Table S4 (1.2 g/L furfural)",
        furfural_g_per_l=1.2,
        growth_rate=0.16,
        uncertainty=0.00,
    ),
    ReleasedRow(
        strain="siz1Δ",
        table="Table S4 (1.2 g/L furfural)",
        furfural_g_per_l=1.2,
        growth_rate=0.18,
        uncertainty=0.00,
    ),
    ReleasedRow(
        strain="gcn4Δ",
        table="Table S4 (1.2 g/L furfural)",
        furfural_g_per_l=1.2,
        growth_rate=0.16,
        uncertainty=0.01,
    ),
    ReleasedRow(
        strain="SIZ1-kd",
        table="Table S4 (1.2 g/L furfural)",
        furfural_g_per_l=1.2,
        growth_rate=0.18,
        uncertainty=0.03,
    ),
    ReleasedRow(
        strain="GCN4-kd",
        table="Table S4 (1.2 g/L furfural)",
        furfural_g_per_l=1.2,
        growth_rate=0.18,
        uncertainty=0.02,
    ),
    # Table S4 (SI docx): 2.0 g/L furfural (three "no growth" dashes)
    ReleasedRow(
        strain="BAD",
        table="Table S4 (2.0 g/L furfural)",
        furfural_g_per_l=2.0,
        growth_rate=None,
        uncertainty=None,
        no_growth=True,
    ),
    ReleasedRow(
        strain="siz1Δ",
        table="Table S4 (2.0 g/L furfural)",
        furfural_g_per_l=2.0,
        growth_rate=0.15,
        uncertainty=0.01,
    ),
    ReleasedRow(
        strain="gcn4Δ",
        table="Table S4 (2.0 g/L furfural)",
        furfural_g_per_l=2.0,
        growth_rate=None,
        uncertainty=None,
        no_growth=True,
    ),
    ReleasedRow(
        strain="SIZ1-kd",
        table="Table S4 (2.0 g/L furfural)",
        furfural_g_per_l=2.0,
        growth_rate=0.17,
        uncertainty=0.01,
    ),
    ReleasedRow(
        strain="GCN4-kd",
        table="Table S4 (2.0 g/L furfural)",
        furfural_g_per_l=2.0,
        growth_rate=None,
        uncertainty=None,
        no_growth=True,
    ),
]


# --------------------------------------------------------------------------- #
# Reading + auditing the pinned files
# --------------------------------------------------------------------------- #
def _fmt(value: float | None, unc: float | None, no_growth: bool) -> str:
    """The cell string a released row must equal, verbatim, in its source file."""
    if no_growth:
        return "-"
    assert value is not None and unc is not None
    return f"{value:.2f} ± {unc:.2f}"


def read_article_tables(article_text: str) -> dict[str, dict[str, str]]:
    """Tables 1 and 2 from ``paper.md``: strain -> growth-rate cell, verbatim."""
    out: dict[str, dict[str, str]] = {"Table 1": {}, "Table 2": {}}
    strains = {
        "Table 1": ["BAD", "siz1Δ", "siz1Δ-P", "siz1Δ-SIZ1", "gcn4Δ"],
        "Table 2": ["HZ848", "HZ848-siz1Δ", "W303a", "W303a-siz1Δ"],
    }
    for line in article_text.splitlines():
        if not line.startswith("| "):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 2:
            continue
        name, value = cells
        for table, names in strains.items():
            if name in names:
                out[table][name] = value
    return out


def read_si_tables(si_docx_path: str) -> dict[str, dict[str, str]]:
    """Tables S3 and S4 from the SI ``.docx``: keyed strain -> growth-rate cell.

    S4's key is ``'<dose> | <strain>'`` (the dose carries from the first column of the
    group); S3's key is the strain name.
    """
    with zipfile.ZipFile(si_docx_path) as archive:
        xml = archive.read("word/document.xml").decode("utf-8")
    out: dict[str, dict[str, str]] = {"Table S3": {}, "Table S4": {}}
    tables = re.findall(r"<w:tbl>.*?</w:tbl>", xml, flags=re.S)
    for table in tables:
        rows = []
        for row_xml in re.findall(r"<w:tr[ >].*?</w:tr>", row_cells(table), flags=re.S):
            cells = [
                "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", cell))
                for cell in re.findall(r"<w:tc>.*?</w:tc>", row_xml, flags=re.S)
            ]
            rows.append([c.strip() for c in cells])
        header = rows[0] if rows else []
        if header[:2] == ["Strain", "Maximum specific growth rate (h-1)"]:
            for cells in rows[1:]:
                if len(cells) == 2 and cells[0]:
                    out["Table S3"][cells[0]] = cells[1]
        elif header[:1] == ["Furfural concentration (g/L)"]:
            dose = ""
            for cells in rows[1:]:
                if len(cells) == 3:
                    if cells[0]:
                        dose = cells[0]
                    out["Table S4"][f"{dose} | {cells[1]}"] = cells[2]
    return out


def row_cells(table_xml: str) -> str:
    """Pass-through used so the table regex and the row regex stay independent."""
    return table_xml


def si_full_text(si_docx_path: str) -> str:
    """All of the SI docx's text runs joined, for verbatim caption checks."""
    with zipfile.ZipFile(si_docx_path) as archive:
        xml = archive.read("word/document.xml").decode("utf-8")
    return "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", xml))


def audit_released_rows(article_text: str, si_docx_path: str) -> int:
    """Check every stored row against its pinned source cell; return rows checked.

    Raises ``RuntimeError`` on the first row whose source cell does not match the
    stored value, so a caller that reaches the return has verified every row.
    """
    article = read_article_tables(article_text)
    si = read_si_tables(si_docx_path)
    caption = NO_GROWTH_RULE.quote
    if caption not in si_full_text(si_docx_path):
        raise RuntimeError("the Table S4 no-growth caption is not in the SI docx")
    for row in RELEASED_ROWS:
        expected = _fmt(row.growth_rate, row.uncertainty, row.no_growth)
        if row.table in ("Table 1", "Table 2"):
            actual = article[row.table].get(row.strain)
        elif row.table == "Table S3":
            actual = si["Table S3"].get(row.strain)
        else:
            dose = "1.2" if "1.2" in row.table else "2.0"
            actual = si["Table S4"].get(f"{dose} | {row.strain}")
        if actual != expected:
            raise RuntimeError(
                f"{row.table} / {row.strain}: file prints {actual!r}, stored {expected!r}"
            )
    return len(RELEASED_ROWS)


# --------------------------------------------------------------------------- #
# Mirror access
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> str:
    """The key's raw-mirror directory under ``$DATA_ROOT``."""
    return osp.join(data_root or _data_root(), RAW_DIR_REL)


def raw_files() -> list[tuple[str, str, str]]:
    """Every mirror file the build links into ``raw/``: (mirror path, pin, raw name)."""
    return [
        (PDF_REL, PDF_SHA256, PDF_FILENAME),
        (PAPER_MD_REL, PAPER_MD_SHA256, PAPER_MD),
        (SI_DOCX_REL, SI_DOCX_SHA256, SI_DOCX),
    ]


def load_manifest(data_root: str | None = None) -> Manifest:
    """Read the raw mirror's ``manifest.json``."""
    path = osp.join(raw_mirror_dir(data_root), "manifest.json")
    with open(path) as handle:
        return Manifest.model_validate_json(handle.read())


def manifest_sha256(manifest: Manifest, relpath: str) -> str:
    """The recorded sha256 of one mirror file."""
    for record in manifest.files:
        if record.path == relpath:
            return record.sha256
    raise KeyError(f"{relpath} is not in the raw-mirror manifest")


def _read_text(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        return handle.read()


# --------------------------------------------------------------------------- #
# Genotype pieces
# --------------------------------------------------------------------------- #
def _placement_gap() -> ProvenanceGap:
    """The typed absence of a deposited construct contig for an added plasmid/cassette."""
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        looked_in=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU 4.2.3 OCR of the publisher PDF (torchcell-library mirror)",
            page="Table 3 (Strains and plasmids) and SI Tables S1-S2 (primers, plasmid "
            "construction)",
        ),
        note="Table 3 names each plasmid and the RNAi integration cassette and SI "
        "Tables S1-S2 give the construction primers, but no construct contig, map or "
        "accession is deposited, so there are no whole-construct bytes to point at",
    )


def _reference_response_gap() -> ProvenanceGap:
    """The reference rate: the comparator is the wild-type, itself its own record."""
    return ProvenanceGap(
        field="environment_response",
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU 4.2.3 OCR of the publisher PDF (torchcell-library mirror)",
            page="Tables 1-2 and SI Tables S3-S4",
        ),
        note="the comparator is the wild-type/parent strain of the same background, "
        "whose own absolute maximum specific growth rate is itself a stored record of "
        "this dataset; the release gives absolute per-strain rates, not a separate "
        "reference rate, so the reference carries a typed gap rather than a value",
    )


def _no_growth_response_gap() -> ProvenanceGap:
    """A 2.0 g/L furfural dash: no growth occurred, so no numeric rate exists."""
    return ProvenanceGap(
        field="environment_response",
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=Provenance(
            source_uri=SI_DOCX_REL,
            citation_key=CITATION_KEY,
            sha256=SI_DOCX_SHA256,
            method="raw released SI (word/document.xml of the PMC/Springer .docx)",
            page="Table S4 (2.0 g/L furfural rows; caption)",
        ),
        note="the released cell is a dash: '"
        + NO_GROWTH_RULE.quote
        + "' No maximum specific growth rate exists (no growth, no OD slope); the "
        "qualitative outcome is kept in category/category_label",
    )


def rnai_machinery() -> list[GeneAdditionPerturbation]:
    """ago1 + dcr1 of the S. castellii RNAi pathway integrated at the delta-site."""
    return [
        GeneAdditionPerturbation(
            systematic_gene_name=name,
            gene_namespace=GENE_NS,
            perturbed_gene_name=name,
            source_organism=MACHINERY_ORGANISM.value,
            is_heterologous=True,
            localization=Localization.chromosomal_integration,
            construct_name="pRS-delta-KanMX-LoxP-TEF1p-AGO1-PGK1t-TPI1p-DCR1-GPD1t",
            integration_locus=MACHINERY_LOCUS.value,
            placement=None,
            provenance_gaps=[_placement_gap()],
        )
        for name in ("ago1", "dcr1")
    ]


def deletion(
    gene: str, cassette: str, strain_id: str
) -> ReleasedIdentifierPerturbation:
    """A released gene deletion with its disruption marker and background, verbatim."""
    return ReleasedIdentifierPerturbation(
        systematic_gene_name=gene,
        gene_namespace=GENE_NS,
        perturbed_gene_name=gene,
        identifier_kind=f"Table 3 strain-genotype entry, verbatim ('{gene}::{cassette}')",
        released_kind=ReleasedKind.deletion,
        cassette=cassette,
        strain_id=strain_id,
    )


def knockdown(gene: str, strain_label: str) -> ReleasedIdentifierPerturbation:
    """A released RNAi knockdown of the target gene (depends on #1309's enum member)."""
    return ReleasedIdentifierPerturbation(
        systematic_gene_name=gene,
        gene_namespace=GENE_NS,
        perturbed_gene_name=gene,
        identifier_kind=(
            f"Table 3 strain-genotype entry, verbatim "
            f"(BAD/pRS416-TTrcx-{gene.lower()}, a dsRNA knockdown cassette)"
        ),
        strain_label=strain_label,
        released_kind=ReleasedKind.rnai_knockdown,
        strain_id="BY4741",
    )


def plasmid_addition(
    gene: str, construct: str, *, source_organism: str, is_heterologous: bool
) -> GeneAdditionPerturbation:
    """Plasmid-borne added DNA (a marker, a complementing copy, or a dsRNA cassette)."""
    return GeneAdditionPerturbation(
        systematic_gene_name=gene,
        gene_namespace=GENE_NS,
        perturbed_gene_name=gene,
        source_organism=source_organism,
        is_heterologous=is_heterologous,
        localization=Localization.episomal_replicon,
        replicon_statement="centromeric plasmid",
        construct_name=construct,
        placement=None,
        provenance_gaps=[_placement_gap()],
    )


def genotype_for(strain: str) -> Genotype:
    """The strain of one released row, decomposed per Table 3; no genome consulted."""
    native = "Saccharomyces cerevisiae"
    if strain == "BAD":
        perturbations: list[Any] = [*rnai_machinery()]
    elif strain == "BAD-P":
        perturbations = [
            *rnai_machinery(),
            plasmid_addition(
                "URA3", "pRS416-TTrcx", source_organism=native, is_heterologous=False
            ),
        ]
    elif strain == "siz1Δ":
        perturbations = [*rnai_machinery(), deletion("SIZ1", "leu2", "BY4741")]
    elif strain == "siz1Δ-P":
        perturbations = [
            *rnai_machinery(),
            deletion("SIZ1", "leu2", "BY4741"),
            plasmid_addition(
                "URA3", "pRS416e", source_organism=native, is_heterologous=False
            ),
        ]
    elif strain == "siz1Δ-SIZ1":
        perturbations = [
            *rnai_machinery(),
            deletion("SIZ1", "leu2", "BY4741"),
            plasmid_addition(
                "SIZ1", "pRS416e-siz1", source_organism=native, is_heterologous=False
            ),
        ]
    elif strain == "gcn4Δ":
        perturbations = [*rnai_machinery(), deletion("GCN4", "leu2", "BY4741")]
    elif strain == "SIZ1-kd":
        perturbations = [
            *rnai_machinery(),
            knockdown("SIZ1", strain),
            plasmid_addition(
                "SIZ1",
                "pRS416-TTrcx-siz1",
                source_organism=CASSETTE_SOURCE.value,
                is_heterologous=False,
            ),
        ]
    elif strain == "GCN4-kd":
        perturbations = [
            *rnai_machinery(),
            knockdown("GCN4", strain),
            plasmid_addition(
                "GCN4",
                "pRS416-TTrcx-gcn4",
                source_organism=CASSETTE_SOURCE.value,
                is_heterologous=False,
            ),
        ]
    elif strain == "siz1Δ-GCN4-kd":
        perturbations = [
            *rnai_machinery(),
            deletion("SIZ1", "leu2", "BY4741"),
            knockdown("GCN4", strain),
            plasmid_addition(
                "GCN4",
                "pRS416-TTrcx-gcn4",
                source_organism=CASSETTE_SOURCE.value,
                is_heterologous=False,
            ),
        ]
    elif strain == "HZ848":
        perturbations = []
    elif strain == "HZ848-siz1Δ":
        perturbations = [deletion("SIZ1", "ura3", "HZ848")]
    elif strain == "W303a":
        perturbations = []
    elif strain == "W303a-siz1Δ":
        perturbations = [deletion("SIZ1", "hygromycin B", "W303a")]
    else:
        raise KeyError(f"no genotype mapping for strain {strain!r}")
    return Genotype(perturbations=perturbations)


def background_strain(strain: str) -> str:
    """The reference-genome strain name a row is keyed to (released verbatim)."""
    if strain.startswith("HZ848"):
        return "HZ848"
    if strain.startswith("W303a"):
        return "W303a"
    return "BY4741"


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def environment_for(row: ReleasedRow) -> Environment:
    """SC at 30 C with the furfural dose (none for the Table S3 control condition)."""
    perturbations: list[EnvironmentPerturbationType] = []
    if row.furfural_g_per_l is not None:
        perturbations.append(
            SmallMoleculePerturbation(
                compound=resolved_compound("furfural"),
                concentration=Concentration(
                    value=row.furfural_g_per_l, unit=ConcentrationUnit.g_per_l
                ),
            )
        )
    return Environment(
        media=SC,
        temperature=Temperature(value=TEMPERATURE_C.value),
        perturbations=perturbations,
    )


def phenotype_for(row: ReleasedRow) -> EnvironmentResponsePhenotype:
    """The stored growth rate, or a qualitative no-growth call for a dash row."""
    if row.no_growth:
        return EnvironmentResponsePhenotype(
            measurement_type=MeasurementType.growth_rate,
            assay_type=AssayType.liquid_od_growth,
            environment_response=None,
            category=ResponseCategory.severely_reduced,
            category_label="-",
            n_samples=N_REPLICATES.value,
            sample_unit=SampleUnit.biological_replicate,
            units=UNITS,
            screen_id=row.table,
            provenance_gaps=[_no_growth_response_gap()],
        )
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.growth_rate,
        assay_type=AssayType.liquid_od_growth,
        environment_response=row.growth_rate,
        environment_response_uncertainty=row.uncertainty,
        environment_response_uncertainty_type=UncertaintyType(UNCERTAINTY_KIND.value),
        n_samples=N_REPLICATES.value,
        sample_unit=SampleUnit.biological_replicate,
        units=UNITS,
        screen_id=row.table,
    )


def reference_for(
    environment: Environment, row: ReleasedRow, dataset_name: str
) -> EnvironmentResponseExperimentReference:
    """The comparator of a row: the wild-type background in the same environment."""
    return EnvironmentResponseExperimentReference(
        dataset_name=dataset_name,
        genome_reference=ReferenceGenome(
            species="Saccharomyces cerevisiae",
            strain=background_strain(row.strain),
            assembly_set=SGD_S288C_R64,
            assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
        ),
        environment_reference=environment.model_copy(),
        phenotype_reference=EnvironmentResponsePhenotype(
            measurement_type=MeasurementType.growth_rate,
            assay_type=AssayType.liquid_od_growth,
            environment_response=None,
            n_samples=N_REPLICATES.value,
            sample_unit=SampleUnit.biological_replicate,
            units=UNITS,
            screen_id=row.table,
            provenance_gaps=[_reference_response_gap()],
        ),
    )


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@register_dataset
class FurfuralToleranceXiao2014Dataset(ExperimentDataset):
    """Xiao 2014 furfural-tolerance maximum specific growth rates (26 released rows)."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/furfural_tolerance_xiao2014",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; every strain is stored under the identifier Table 3 releases."""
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
        """The publisher PDF, its OCR (Tables 1-2) and the SI docx (Tables S3-S4)."""
        return [PDF_FILENAME, PAPER_MD, SI_DOCX]

    def download(self) -> None:
        """Link the mirror files into ``raw/`` after verifying each against its pin."""
        data_root = _data_root()
        manifest = load_manifest(data_root)
        os.makedirs(self.raw_dir, exist_ok=True)
        for relpath, expected, name in raw_files():
            check_manifest_pin(relpath, manifest_sha256(manifest, relpath), expected)
            src = osp.join(raw_mirror_dir(data_root), relpath)
            if not osp.exists(src):
                raise RuntimeError(f"required raw artifact missing from mirror: {src}")
            link_verified(src, osp.join(self.raw_dir, name), expected)
        log.info("Xiao 2014 artifacts linked into %s (sha256 verified)", self.raw_dir)

    @post_process
    def process(self) -> None:
        """Build one record per released table row; write LMDB."""
        verify_raw_files(
            self.raw_dir,
            {
                PDF_FILENAME: PDF_SHA256,
                PAPER_MD: PAPER_MD_SHA256,
                SI_DOCX: SI_DOCX_SHA256,
            },
        )
        audit_released_rows(
            _read_text(osp.join(self.raw_dir, PAPER_MD)),
            osp.join(self.raw_dir, SI_DOCX),
        )
        publication = Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for row in tqdm(RELEASED_ROWS, desc="xiao2014"):
                environment = environment_for(row)
                experiment = EnvironmentResponseExperiment(
                    dataset_name=self.name,
                    genotype=genotype_for(row.strain),
                    environment=environment,
                    phenotype=phenotype_for(row),
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(
                        experiment,
                        reference_for(environment, row, self.name),
                        publication,
                        itxn,
                    ),
                )
                idx += 1
        env.close()
        interned_env.close()

        drop_log = {
            "dataset": self.name,
            "source_records": len(RELEASED_ROWS),
            "kept_records": idx,
            "dropped_records": len(RELEASED_ROWS) - idx,
            "rules": [
                {
                    "rule": "none",
                    "scope": "row",
                    "description": (
                        "no retention rule removes a Xiao record: all 26 released "
                        "growth-rate rows (Table 1: 5, Table 2: 4, Table S3: 7, "
                        "Table S4: 10) are stored, including the three 2.0 g/L furfural "
                        "'no growth' dashes (BAD, gcn4Δ, GCN4-kd), which are stored "
                        "as a qualitative severely_reduced call, not dropped"
                    ),
                    "n_records": 0,
                    "items": [],
                },
                {
                    "rule": "fermentation_parameters_are_a_distinct_family",
                    "scope": "table",
                    "description": (
                        "Table S5 releases fermentation parameters for BAD and siz1Δ "
                        "(biomass, residual glucose, ethanol, glycerol, ethanol "
                        "productivity, ethanol yield, 4-column carbon-balance estimate) "
                        "after 30 h in SC + 20 g/L glucose + 0.8 g/L furfural. These are "
                        "a bioprocess-measurement family, not maximum specific growth "
                        "rate, and would need their own phenotype leaves and dataset "
                        "class; they are held out of this single-phenotype loader and "
                        "left as a separate candidate"
                    ),
                    "n_records": 0,
                    "items": [{"table": "Table S5", "strains": ["BAD", "siz1Δ"]}],
                },
                {
                    "rule": "figure_only_growth_rates_have_no_released_numeric_value",
                    "scope": "figure",
                    "description": (
                        "Figures 5, 6A and 6B report maximum specific growth rates (the "
                        "SAME family stored here) for conditions the tables never "
                        "tabulate: Figure 5 (siz1Δ and siz1Δ-GCN4-kd at 0.8 g/L furfural: "
                        "'No significant difference in the maximum specific growth rates "
                        "was found between strain siz1Δ-GCN4-kd and the siz1Δ strain in "
                        "the presence of 0.8 g/L furfural'), Figure 6A (siz1Δ and control "
                        "at 1.26 g/L HMF) and Figure 6B (siz1Δ and wild type at 1.72 mg/L "
                        "menadione: 'the maximum specific growth rate of the siz1Δ mutant "
                        "was 28% higher than that of the wild type'), each n=3. These are "
                        "released only as bar-chart figures; no numeric per-record value "
                        "is printed in any table or in the OCR text (only a lone relative "
                        "percentage in prose), so there is nothing numeric to store. A bar "
                        "height is not a printed value, so this is not a re-OCR case; the "
                        "rows are named here rather than stored or guessed"
                    ),
                    "n_records": 0,
                    "items": [
                        {"figure": "Figure 5", "inhibitor": "0.8 g/L furfural"},
                        {"figure": "Figure 6A", "inhibitor": "1.26 g/L HMF"},
                        {"figure": "Figure 6B", "inhibitor": "1.72 mg/L menadione"},
                    ],
                },
            ],
        }
        with open(osp.join(self.preprocess_dir, "dropped_records.json"), "w") as handle:
            handle.write(json.dumps(drop_log, indent=2, ensure_ascii=False))
        log.info("Wrote %d Xiao2014 furfural-tolerance records to LMDB", idx)

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


DATASET_SLUG = "furfural_tolerance_xiao2014"


def verify_build(dataset_root: str, data_root: str | None = None) -> Any:
    """The environment-response family's L0-L4 gate for this store.

    What ``build_dataset_lmdb --verify`` calls; the registry entry declares the
    absolute readout and the unperturbed control rows.
    """
    from torchcell.verification.runners import verify_environment_response_entry

    root = data_root or os.environ["DATA_ROOT"]
    return verify_environment_response_entry(DATASET_SLUG, root)


def main() -> None:
    """Build/load the dataset for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    root = osp.join(data_root, "data/torchcell/furfural_tolerance_xiao2014")
    dataset = FurfuralToleranceXiao2014Dataset(root=root)
    print(f"len = {len(dataset)}")
    print(json.dumps(dataset[0]["experiment"], indent=2, default=str)[:3000])


if __name__ == "__main__":
    main()
