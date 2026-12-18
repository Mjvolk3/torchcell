# torchcell/datasets/pputida/valencia2022.py
# [[torchcell.datasets.pputida.valencia2022]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/pputida/valencia2022
"""Valencia 2022: chain-length-tailored free fatty acid and oleochemical production
in engineered *Pseudomonas putida* KT2440.

doi:10.1038/s42003-022-04336-2 (Commun Biol 2022), PMC9744835. Every per-replicate
number comes from the paper's Supplementary Data 1 workbook, mirrored under the raw key
as ``data/42003_2022_4336_MOESM4_ESM.xlsx`` (sha256 pinned in :data:`RAW_XLSX_SHA256`).
The workbook has fifteen sheets, one per figure panel; the loader stores every released
data row under its released strain, plasmid, medium, replicate (A/B/C) and fatty acid.

TWO released measurement families, so TWO dataset classes, by the physical measurement:

- **Production titer** (:class:`FreeFattyAcidTiterValencia2022Dataset`,
  ``ProductTiterExperiment``). The fourteen titer sheets (Figs. 3-6 and Supplementary
  Fig. 3) each release a titer in g/L of one free fatty acid (FFA) or fatty-acid methyl
  ester (FAME) a strain MADE. The product is a typed ``Compound``; the titer is the
  released number verbatim in ``g/L``; each record is ONE replicate culture
  (``n_samples=1``, ``replicate_id`` the released culture label ``"<figure panel> <A/B/C>"``,
  see ONE RECORD IS ONE CULTURE OF ONE PANEL below), so it carries no dispersion
  (a typed single-measurement gap). No single parental titer is released as a reference
  denominator, so the reference carries ``titer=None`` with a typed gap, the Banerjee
  2024 precedent.

- **FFA degradation** (:class:`FreeFattyAcidDegradationValencia2022Dataset`,
  ``MetaboliteExperiment``). Figure 2 spikes six even-chain FFAs (C6-C16) at 250 uM each
  into the culture and quantifies, after 48 h, how much of each REMAINS: a residual
  substrate concentration, not a product the strain made, so it is a ``MetabolitePhenotype``
  keyed by the measured FFA (Banerjee 2024's residual-glucose precedent), never a
  ``ProductTiterPhenotype``. The value stored is the released absolute concentration in
  uM; the media-only ``Blank Media`` rows are the spiked baseline, carried as the
  per-FFA reference (mean + SE over the three blank cultures). The released % remaining
  is the uM normalized to that baseline and is recorded in the preprocess ledger.

GENOTYPE. A strain is zero or more CoA-ligase DELETIONS by the locus tags the paper
names (``PP_0763``, ``PP_4549``, ``PP_4550``; ``3KO`` is all three), each a
``DeletionStrainPerturbation`` stored under the released locus tag, the genome never
consulted. The production strains additionally carry a pBADT plasmid: a ``'TesA``
acyl-ACP thioesterase variant from *E. coli* (Table 1: 113 wild-type, 114 L109P, 115
R3.M4, 116 CM-5, 117 RD-2), a ``MmFAMT`` fatty-acid methyltransferase from
*Mycobacterium marinum* (plasmid 125 = 115 + MmFAMT), or an RFP empty-vector negative
control, each a ``HeterologousPathwayPerturbation`` with its construct placement a typed
gap (the plasmids are deposited in the JBEI registry, not released with the article).

HELD OUT. The ``Blank Media`` rows carry no cell and no genotype, so they are not stored
as records (constitution principle 2); each is counted in the released total and serves
as the media-only control. 132 of the 2613 released rows are blank media; the degradation
family stores 108 of its 126 rows and the titer family 2373 of its 2487.

ONE RECORD IS ONE CULTURE OF ONE PANEL, which is why ``replicate_id`` carries the sheet
name. The workbook releases a sheet per figure panel, and several panels report the SAME
(strain, plasmid, medium) arm again: each panel is its own production run of three
cultures, not a reprint of another panel's. Before this was stored, 56 groups of 2 or 3
titer records (45 pairs and 11 triples, 67 records beyond the first of each group) shared
one ``Experiment`` content id, so those 67 released measurements were in the LMDB and
absent from the graph. Measured over the pinned workbook, 2026-12-17:

- WHAT DIFFERS IS THE SHEET AND NOTHING ELSE. Every member of a group sits in a
  DIFFERENT sheet (no group has two members in one sheet), and the groups span exactly
  the panels that repeat an arm: Figure 3b + 4b (21), Figure 3a + 4a (16),
  Figure 3a + 5a (7), Figure 3a + 4a + 5a (6), Figure 3b + 4b + 5c (5), Figure 4b + 5c
  (1). Compared cell by cell over every released column of
  ``data/42003_2022_4336_MOESM4_ESM.xlsx``, the members of a group are byte-identical in
  ``Strain``, ``Plasmid``, ``Media``, ``Triplicate``, ``FFA``/``FAMES`` and
  ``Titer (g/L)``; the one column not shared is ``Thioester``, which Figures 3a, 3b and
  Supplementary Figure 3a print and Figures 4a, 4b, 5a and 5c do not (17 groups, each a
  plasmid-115 row whose printed label is ``R3.M4``, already cross-checked against Table 1
  by ``_check_thioester``). No released COLUMN distinguishes the members.
- THE PANELS ARE SEPARATE RUNS, SO THESE ARE DISTINCT CULTURES. 882 (strain, plasmid,
  medium, product, A/B/C) keys are shared between two titer panels; 137 of them agree in
  titer, and all 137 agreements are at 0.000 g/L. Not one shared key agrees at a nonzero
  titer, which a panel reprinting another panel's cultures could not produce. 741 of the
  2373 stored rows read exactly 0.0 g/L, so two distinct cultures coinciding there is
  what the release's floor gives. Figures 3a, 3b, 4a and 4b each carry their own 27
  ``Blank Media`` rows and each Supplementary Figure 3 panel its own 3, which is the
  Methods' "every production run had blank media controls (n = 3)"; the Methods also
  state every quantification used "three biologically independent samples (n = 3) where
  each replicate was started from a different colony", and the Results compare one
  panel's 3KO cultures with another's as a reproducibility statement ("aside from the
  3KO strains which performed similarly to what was reported in Fig. 3").
- WHAT IS STORED. ``replicate_id`` is the released culture label
  ``"<sheet name> <Triplicate>"`` (``"Figure 3a A"``, ``"Supplementary Figure 3b C"``),
  both halves verbatim from the release: the schema's documented use of the field, which
  is the source's own replicate label scoped by its position in the release (the Nichols
  2011 ``"Table S2 row <n>"`` precedent), and what makes (strain, condition,
  ``replicate_id``) name one culture. Nothing synthetic is introduced, no record is
  dropped or merged, and the record count is unchanged at 2373. All 2373 are now distinct
  on (deletions, plasmid genes, medium, product, ``replicate_id``), so this dataset
  declares NO entry in ``EXPECTED_CONTENT_ID_COLLISIONS``: none of the 56 groups is one
  measurement printed twice.

The degradation family needs no panel scope: Figure 2 is a single sheet, one run, and its
108 stored rows are unique on (strain, FFA, A/B/C), with 0 content-id collisions measured.
Its ``replicate_id`` stays the released A/B/C label.
"""

from __future__ import annotations

import os
import os.path as osp
import statistics
from collections.abc import Callable
from typing import Any, ClassVar, Final

import openpyxl
import pandas as pd
from tqdm import tqdm

from torchcell.data import ExperimentDataset, Organism, post_process, verify_sha256
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import EZ_RICH_TEKNOVA
from torchcell.datamodels.schema import (
    Compound,
    Concentration,
    ConcentrationUnit,
    CultureEnvironment,
    CultureFormat,
    DeletionStrainPerturbation,
    EndpointRule,
    Experiment,
    ExperimentReference,
    Genotype,
    HeterologousPathwayPerturbation,
    Localization,
    Media,
    MediaComponent,
    MediaComponentRole,
    MetaboliteExperiment,
    MetaboliteExperimentReference,
    MetabolitePhenotype,
    ProductTiterExperiment,
    ProductTiterExperimentReference,
    ProductTiterPhenotype,
    Publication,
    SampleUnit,
    SmallMoleculePerturbation,
    Temperature,
)
from torchcell.datasets.bacteria_common import assembly_reference
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.verification.levels import l3_convention, l4_cross_source
from torchcell.verification.report import Provenance, VerificationReport
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

# --------------------------------------------------------------------------- #
# Identity
# --------------------------------------------------------------------------- #
CITATION_KEY: Final = "valenciaEngineeringPseudomonasPutida2022"
DOI: Final = "10.1038/s42003-022-04336-2"
PUBMED_ID: Final = "36509863"
TITLE: Final = (
    "Engineering Pseudomonas putida KT2440 for chain length tailored free fatty "
    "acid and oleochemical production"
)
RAW_DIR_REL: Final = f"torchcell-raw/{CITATION_KEY}"

#: The raw workbook the loader consumes (Supplementary Data 1), relative to the raw key.
RAW_XLSX_RELPATH: Final = "data/42003_2022_4336_MOESM4_ESM.xlsx"
RAW_XLSX_BASENAME: Final = osp.basename(RAW_XLSX_RELPATH)
#: Pinned sha256 of that workbook (asserted in the loader's own tests; bacteria have no
#: shared raw-pin test).
RAW_XLSX_SHA256: Final = (
    "88752082bc6064da193218da3215e2e9c80eddae206538864313ae51611d8a18"
)

#: The paper text the schema-value quotes are read from (library mirror, OCR markdown).
PAPER_MD_RELPATH: Final = "paper.md"
PAPER_MD_SHA256: Final = (
    "b6c6a43f3dd75c4527dc4c454da9cc28b997468cab5be0d96bd416a19f18201e"
)

REFERENCE_STRAIN: Final = "KT2440"
#: The namespace every released CoA-ligase locus tag is stored under (the host genome
#: the deletion is written against, never consulted to decide a record).
KT2440_NAMESPACE: Final = "pputida_kt2440_locus_tag"

# --------------------------------------------------------------------------- #
# Verbatim quotes (read from paper.md; see module docstring)
# --------------------------------------------------------------------------- #
_Q_FIG2_MEDIA: Final = (
    "Tested strains were inoculated in 5 mL of EZ Rich medium supplemented with "
    "10 mM glucose and grown overnight at 30 °C and 200 RPM."
)
_Q_FIG2_SPIKE: Final = (
    "spiked with 250 μM of each even-chained FFA between C6 and C16. Following "
    "this, cultures were grown at 30 °C for 48 h."
)
_Q_PROD_MEDIA: Final = (
    "For FFA and FAMEs production assays either EZ Rich medium supplemented with "
    "100 mM glycerol, Terrific Broth medium (EMD Millipore), or diluted sorghum "
    "hydrolysate was used."
)
_Q_PROD_INDUCE: Final = (
    "grown at 30 °C for 4 h before adding arabinose to a final concentration "
    "of 0.2% v/v."
)
_Q_PROD_DURATION: Final = (
    "Following induction with arabinose, cultures were grown for an additional 48 h "
    "before quantifying FFA and FAME production via GC/MS."
)
_Q_IPM: Final = (
    "A 1:10 isopropyl myristate overlay was added to FAME-producing cultures at the "
    "time of induction."
)
_Q_THIOESTERASE: Final = (
    "five engineered variants of ‘TesA, a leaderless version of acyl-ACP "
    "thioesterase I from E. coli"
)
_Q_MMFAMT: Final = "a fatty acid methyltransferase from Mycobacterium marinum, MmFAMT"
_Q_PBADT: Final = "an arabinose-inducible pBADT vector"
_Q_LIGASES: Final = "CoA ligase genes PP\\_0763, PP\\_4549, and PP\\_4550"
_Q_SORGHUM: Final = (
    "the hydrolysate contained 11.8 g/L glucose, 6.4 g/ L xylose, 4.2 g/L acetic "
    "acid, 4.3 g/L lactic acid"
)
_Q_KANAMYCIN: Final = "kanamycin (50 μg/mL)"
#: Why a replicate label is panel-scoped: each panel is its own run of three colonies.
_Q_COLONIES: Final = (
    "All experiments involving the quantification of FFAs or FAMEs from bacterial "
    "liquid cultures were conducted with three biologically independent samples (n = 3) "
    "where each replicate was started from a different colony."
)
_Q_RUN_BLANKS: Final = "every production run had blank media controls (n = 3)"
#: The Results compare one panel's 3KO cultures with another panel's, so they are not
#: the same cultures reprinted.
_Q_FIG4_REPEATS_FIG3: Final = "aside from the 3KO strains which performed similarly to what was reported in Fig. 3"


def _provenance(
    *, source_uri: str, sha256: str, page: str, method: str = "PMC OCR (MinerU)"
) -> Provenance:
    """A ``Provenance`` pointing at a pinned mirror artifact for a sourced value."""
    return Provenance(
        source_uri=source_uri,
        citation_key=CITATION_KEY,
        sha256=sha256,
        method=method,
        page=page,
    )


def _paper_sourced(value: Any, quote: str, page: str) -> SourcedValue:
    """A ``SourcedValue`` whose quote is verbatim in the pinned ``paper.md``."""
    return SourcedValue(
        value=value,
        provenance=_provenance(
            source_uri=PAPER_MD_RELPATH, sha256=PAPER_MD_SHA256, page=page
        ),
        quote=quote,
    )


# --------------------------------------------------------------------------- #
# Sourced schema values (not released columns)
# --------------------------------------------------------------------------- #
TEMPERATURE_C: Final = 30.0
PRODUCTION_DURATION_HOURS: Final = 48.0
DEGRADATION_DURATION_HOURS: Final = 48.0
ARABINOSE_PERCENT_V_V: Final = 0.2
GLYCEROL_MM: Final = 100.0
GLUCOSE_MM_DEGRADATION: Final = 10.0
KANAMYCIN_UG_PER_ML: Final = 50.0
SPIKED_FFA_UM: Final = 250.0
SHAKING_RPM: Final = 200.0
#: Fig. 3-5 cultures: 5 mL in 50 mL round-bottom borosilicate tubes.
TUBE_VOLUME_UL: Final = 5000.0
TUBE_VESSEL: Final = "50 mL 25 mm x 150 mm round-bottom borosilicate culture tube"
#: Fig. 6 cultures: 12.5 mL in 250 mL unbaffled shake flasks.
FLASK_VOLUME_UL: Final = 12500.0
FLASK_VESSEL: Final = "250 mL unbaffled shake flask"

QUANTIFICATION_METHOD: Final = "GC/MS"

_ECOLI: Final = "Escherichia coli"
_MMARINUM: Final = "Mycobacterium marinum"

#: The hardcoded genotype/environment facts that are NOT released columns, each bound to
#: its verbatim quote in the pinned ``paper.md`` so every typed value traces to the
#: source (the perturbation leaves carry these as plain typed fields, with no
#: SourcedValue slot of their own). The loader's own tests assert each quote is verbatim.
SOURCED_FACTS: Final[dict[str, SourcedValue]] = {
    "coa_ligase_loci": _paper_sourced(
        ["PP_0763", "PP_4549", "PP_4550"],
        quote=_Q_LIGASES,
        page="Results, 'Engineering P. putida to avoid catabolism'",
    ),
    "thioesterase_source": _paper_sourced(
        _ECOLI,
        quote=_Q_THIOESTERASE,
        page="Results, 'Engineering P. putida to produce medium- and long-chain FFAs'",
    ),
    "methyltransferase_source": _paper_sourced(
        _MMARINUM,
        quote=_Q_MMFAMT,
        page="Results, 'Engineering P. putida to produce FFA-derived FAMEs'",
    ),
    "pbadt_promoter": _paper_sourced(
        "araBAD (pBADT, arabinose-inducible)",
        quote=_Q_PBADT,
        page="Results, 'Engineering P. putida to produce medium- and long-chain FFAs'",
    ),
    "arabinose_induction": _paper_sourced(
        {"percent_v_v": ARABINOSE_PERCENT_V_V},
        quote=_Q_PROD_INDUCE,
        page="Methods, 'FFA and FAME production assays'",
    ),
}

# --------------------------------------------------------------------------- #
# Strains -> CoA-ligase deletions (released locus tags)
# --------------------------------------------------------------------------- #
#: The paper names three CoA-ligase loci directly; nothing is resolved against the
#: genome. ``3KO`` is the triple knockout, the chassis of every production strain.
STRAIN_DELETIONS: Final[dict[str, tuple[str, ...]]] = {
    "wt": (),
    "PP_0763": ("PP_0763",),
    "PP_4549": ("PP_4549",),
    "PP_0763 PP_4549": ("PP_0763", "PP_4549"),
    "PP_4549-50": ("PP_4549", "PP_4550"),
    "3KO": ("PP_0763", "PP_4549", "PP_4550"),
}
BLANK_MEDIA: Final = "Blank Media"


# --------------------------------------------------------------------------- #
# Plasmids -> heterologous genes (Table 1)
# --------------------------------------------------------------------------- #
class _PlasmidGene:
    """One gene carried on a pBADT plasmid, with its source and verbatim variant."""

    __slots__ = ("symbol", "display", "source_organism", "variant", "pathway")

    def __init__(
        self,
        symbol: str,
        display: str,
        source_organism: str | None,
        variant: str | None,
        pathway: str,
    ) -> None:
        self.symbol = symbol
        self.display = display
        self.source_organism = source_organism
        self.variant = variant
        self.pathway = pathway


_TESA_PATHWAY: Final = "acyl-ACP thioesterase ('TesA) free fatty acid production"
_FAME_PATHWAY: Final = "MmFAMT fatty acid methyl ester (FAME) production"
_RFP_PATHWAY: Final = "pBADT-RFP empty-vector negative control"

#: Table 1 of the paper: the 'TesA variant each pBADT plasmid number carries, plus the
#: RFP control and plasmid 125 (115 + MmFAMT). The workbook's ``Thioester`` column is
#: cross-checked against this map at build time.
_TESA_VARIANTS: Final[dict[str, tuple[str, str | None, str]]] = {
    # plasmid -> (display name, verbatim mutation (None = wild type), thioester label)
    "113": ("'TesA (wild type, leaderless)", None, "tesA' wt"),
    "114": ("'TesA L109P", "L109P", "L109P"),
    "115": ("'TesA R3.M4", "M141L, Y145K, L146K", "R3.M4"),
    "116": ("'TesA CM-5", "E142D, Y145G", "CM5"),
    "117": ("'TesA RD-2", "M141L, E142D, Y145G, L146K", "RD-2"),
}


def _tesA_gene(plasmid: str) -> _PlasmidGene:
    """The 'TesA thioesterase gene a 'TesA plasmid (113-117 or the 115 of 125) carries."""
    display, variant, _ = _TESA_VARIANTS[plasmid]
    symbol = "tesA" if variant is None else f"tesA_{_TESA_VARIANTS[plasmid][2]}"
    return _PlasmidGene(symbol, display, _ECOLI, variant, _TESA_PATHWAY)


def _plasmid_genes(plasmid: str) -> tuple[_PlasmidGene, ...]:
    """The gene(s) on one pBADT plasmid, by the plasmid label the workbook prints."""
    if plasmid == "RFP":
        return (_PlasmidGene("RFP", "RFP", None, None, _RFP_PATHWAY),)
    if plasmid in _TESA_VARIANTS:
        return (_tesA_gene(plasmid),)
    if plasmid == "125":
        return (
            _tesA_gene("115"),
            _PlasmidGene("MmFAMT", "MmFAMT", _MMARINUM, None, _FAME_PATHWAY),
        )
    raise RuntimeError(f"unknown plasmid label {plasmid!r}")


# --------------------------------------------------------------------------- #
# Fatty acids and methyl esters -> typed Compound
# --------------------------------------------------------------------------- #
#: Released FFA code -> the canonical chemical name resolved through the shared compound
#: layer. The monounsaturated C14:1 and C16:1 carry no double-bond position in the paper,
#: so their names and InChIKeys stay what the source gives (a typed InChIKey gap).
_FFA_NAMES: Final[dict[str, str]] = {
    "C6": "hexanoic acid",
    "C8": "octanoic acid",
    "C10": "decanoic acid",
    "C12": "dodecanoic acid",
    "C12:1": "dodec-cis-5-enoic acid",
    "C14": "tetradecanoic acid",
    "C14:1": "tetradecenoic acid",
    "C16": "hexadecanoic acid",
    "C16:1": "hexadecenoic acid",
    "Isovalerate": "isovaleric acid",
}
#: Released FAME code -> the methyl ester name.
_FAME_NAMES: Final[dict[str, str]] = {
    "C6": "methyl hexanoate",
    "C8": "methyl octanoate",
    "C10": "methyl decanoate",
    "C12": "methyl dodecanoate",
    "C12:1": "methyl dodecenoate",
}
#: The six even-chain FFAs spiked into the Figure 2 degradation assay.
_DEGRADATION_FFAS: Final[tuple[str, ...]] = ("C6", "C8", "C10", "C12", "C14", "C16")


def _product_compound(code: str, *, is_fame: bool) -> Compound:
    """The measured product as a typed ``Compound`` through the shared compound layer."""
    name = _FAME_NAMES[code] if is_fame else _FFA_NAMES[code]
    return resolved_compound(name)


# --------------------------------------------------------------------------- #
# Media
# --------------------------------------------------------------------------- #
def _glycerol_component() -> MediaComponent:
    return MediaComponent(
        compound=resolved_compound("glycerol"),
        role=MediaComponentRole.carbon_source,
        concentration=Concentration(
            value=GLYCEROL_MM, unit=ConcentrationUnit.millimolar
        ),
        provenance=[
            _paper_sourced(
                "100 mM glycerol", quote=_Q_PROD_MEDIA, page="Methods, 'Growth media'"
            )
        ],
    )


def _kanamycin_component() -> MediaComponent:
    return MediaComponent(
        compound=resolved_compound("kanamycin"),
        role=MediaComponentRole.selection_agent,
        concentration=Concentration(
            value=KANAMYCIN_UG_PER_ML, unit=ConcentrationUnit.ug_per_ml
        ),
        provenance=[
            _paper_sourced(
                "kanamycin (50 ug/mL)",
                quote=_Q_KANAMYCIN,
                page="Methods, 'Culture conditions and plasmid transformations'",
            )
        ],
    )


def _glucose_component() -> MediaComponent:
    return MediaComponent(
        compound=resolved_compound("D-glucose"),
        role=MediaComponentRole.carbon_source,
        concentration=Concentration(
            value=GLUCOSE_MM_DEGRADATION, unit=ConcentrationUnit.millimolar
        ),
        provenance=[
            _paper_sourced(
                "10 mM glucose",
                quote=_Q_FIG2_MEDIA,
                page="Methods, 'FFA degradation assays'",
            )
        ],
    )


#: Sorghum hydrolysate's stated carbon species (4x diluted into 1x M9 salts).
_SORGHUM_CARBON: Final[tuple[tuple[str, float], ...]] = (
    ("D-glucose", 11.8),
    ("D-xylose", 6.4),
    ("acetic acid", 4.2),
    ("lactic acid", 4.3),
)


def _ez_rich_glycerol() -> Media:
    """EZ Rich defined medium (Teknova) + 100 mM glycerol + 50 ug/mL kanamycin."""
    return Media(
        name="EZ Rich defined medium (Teknova) + 100 mM glycerol + 50 ug/mL "
        "kanamycin (Valencia 2022)",
        state="liquid",
        is_synthetic=True,
        base_medium="EZ_RICH_TEKNOVA",
        components=[
            *EZ_RICH_TEKNOVA.components,
            _glycerol_component(),
            _kanamycin_component(),
        ],
        provenance=[
            _paper_sourced(
                "EZ Rich medium supplemented with 100 mM glycerol",
                quote=_Q_PROD_MEDIA,
                page="Methods, 'Growth media'",
            )
        ],
    )


def _terrific_broth() -> Media:
    """Terrific Broth (EMD Millipore) + 50 ug/mL kanamycin; a complex medium."""
    return Media(
        name="Terrific Broth (EMD Millipore) + 50 ug/mL kanamycin (Valencia 2022)",
        state="liquid",
        is_synthetic=False,
        base_medium=None,
        components=[
            MediaComponent(
                compound=Compound(name="Terrific Broth (EMD Millipore)"),
                role=MediaComponentRole.complex_ingredient,
                provenance=[
                    _paper_sourced(
                        "Terrific Broth medium (EMD Millipore)",
                        quote=_Q_PROD_MEDIA,
                        page="Methods, 'Growth media'",
                    )
                ],
                note="a commercial complex medium; the source prints no per-component "
                "composition and names no catalog number",
            ),
            _kanamycin_component(),
        ],
        provenance=[
            _paper_sourced(
                "Terrific Broth medium (EMD Millipore)",
                quote=_Q_PROD_MEDIA,
                page="Methods, 'Growth media'",
            )
        ],
    )


def _sorghum_hydrolysate() -> Media:
    """4x diluted sorghum hydrolysate in 1x M9 salts + 50 ug/mL kanamycin."""
    carbon = [
        MediaComponent(
            compound=resolved_compound(name),
            role=MediaComponentRole.carbon_source,
            concentration=Concentration(value=g_l, unit=ConcentrationUnit.g_per_l),
            provenance=[
                _paper_sourced(
                    f"{g_l} g/L {name}",
                    quote=_Q_SORGHUM,
                    page="Results, 'Shake flask production runs and media comparisons'",
                )
            ],
        )
        for name, g_l in _SORGHUM_CARBON
    ]
    return Media(
        name="4x diluted sorghum hydrolysate in 1x M9 salts + 50 ug/mL kanamycin "
        "(Valencia 2022)",
        state="liquid",
        is_synthetic=False,
        base_medium=None,
        components=[*carbon, _kanamycin_component()],
        provenance=[
            _paper_sourced(
                "diluted sorghum hydrolysate",
                quote=_Q_PROD_MEDIA,
                page="Methods, 'Growth media'",
            )
        ],
    )


def _ez_rich_glucose() -> Media:
    """EZ Rich defined medium (Teknova) + 10 mM glucose, the degradation-assay medium.

    No kanamycin: the degradation strains carry no plasmid.
    """
    return Media(
        name="EZ Rich defined medium (Teknova) + 10 mM glucose (Valencia 2022)",
        state="liquid",
        is_synthetic=True,
        base_medium="EZ_RICH_TEKNOVA",
        components=[*EZ_RICH_TEKNOVA.components, _glucose_component()],
        provenance=[
            _paper_sourced(
                "EZ Rich medium (Teknova) supplemented with 10 mM glucose",
                quote=_Q_FIG2_MEDIA,
                page="Methods, 'FFA degradation assays'",
            )
        ],
    )


#: The three production media keyed by the label the workbook prints.
_PRODUCTION_MEDIA: Final[dict[str, Callable[[], Media]]] = {
    "EZ Rich": _ez_rich_glycerol,
    "TB": _terrific_broth,
    "Diluted Sorghum Hydrolysate": _sorghum_hydrolysate,
}


# --------------------------------------------------------------------------- #
# Environments
# --------------------------------------------------------------------------- #
def _arabinose_inducer() -> SmallMoleculePerturbation:
    """The 0.2% v/v L-arabinose that induces the pBADT araBAD promoter."""
    return SmallMoleculePerturbation(
        compound=resolved_compound("L-arabinose"),
        concentration=Concentration(
            value=ARABINOSE_PERCENT_V_V, unit=ConcentrationUnit.percent_v_v
        ),
    )


def _spiked_ffa(code: str) -> SmallMoleculePerturbation:
    """One of the six FFAs spiked at 250 uM into the Figure 2 degradation assay."""
    return SmallMoleculePerturbation(
        compound=resolved_compound(_FFA_NAMES[code]),
        concentration=Concentration(
            value=SPIKED_FFA_UM, unit=ConcentrationUnit.micromolar
        ),
    )


def _culture_format(
    *, vessel: str, volume_ul: float, ipm_overlay: bool
) -> CultureFormat:
    """The vessel/volume/agitation of a production culture, IPM overlay noted when used.

    A FAME-producing (plasmid 125) culture carries a 1:10 isopropyl myristate overlay,
    recorded in the provenance note rather than as a typed field (``CultureFormat`` has
    no overlay slot); its presence is otherwise recoverable from the record's plasmid.
    """
    prov = [
        _paper_sourced(
            "250-mL unbaffled shake flasks" if "flask" in vessel else "culture tubes",
            quote=_Q_IPM if ipm_overlay else _Q_PROD_DURATION,
            page="Methods, 'FFA and FAME production assays'",
        )
    ]
    if ipm_overlay:
        prov.append(
            _paper_sourced(
                "1:10 isopropyl myristate overlay (plasmid 125 FAME cultures)",
                quote=_Q_IPM,
                page="Methods, 'FFA and FAME production assays'",
            )
        )
    return CultureFormat(
        vessel=vessel,
        working_volume_ul=volume_ul,
        shaking_rpm=SHAKING_RPM,
        endpoint=EndpointRule.fixed_duration,
        provenance=prov,
    )


def _production_environment(
    medium_key: str, *, vessel: str, volume_ul: float, ipm_overlay: bool
) -> CultureEnvironment:
    """The induced production culture: a medium, the arabinose inducer, 30 C, 48 h."""
    return CultureEnvironment(
        media=_PRODUCTION_MEDIA[medium_key](),
        temperature=Temperature(value=TEMPERATURE_C),
        perturbations=[_arabinose_inducer()],
        aerobicity="aerobic",
        duration_hours=PRODUCTION_DURATION_HOURS,
        culture_format=_culture_format(
            vessel=vessel, volume_ul=volume_ul, ipm_overlay=ipm_overlay
        ),
    )


def _degradation_environment() -> CultureEnvironment:
    """The Figure 2 assay: EZ Rich + 10 mM glucose spiked with six FFAs, 30 C, 48 h."""
    return CultureEnvironment(
        media=_ez_rich_glucose(),
        temperature=Temperature(value=TEMPERATURE_C),
        perturbations=[_spiked_ffa(code) for code in _DEGRADATION_FFAS],
        aerobicity="aerobic",
        duration_hours=DEGRADATION_DURATION_HOURS,
        culture_format=CultureFormat(
            vessel=TUBE_VESSEL,
            working_volume_ul=TUBE_VOLUME_UL,
            shaking_rpm=SHAKING_RPM,
            endpoint=EndpointRule.fixed_duration,
            provenance=[
                _paper_sourced(
                    "spiked with 250 uM of each even-chained FFA between C6 and C16",
                    quote=_Q_FIG2_SPIKE,
                    page="Methods, 'FFA degradation assays'",
                )
            ],
        ),
    )


# --------------------------------------------------------------------------- #
# Genotype
# --------------------------------------------------------------------------- #
def _deletion_perturbations(strain: str) -> list[Any]:
    """The CoA-ligase deletions of a strain, by the locus tags the paper names."""
    return [
        DeletionStrainPerturbation(
            systematic_gene_name=locus,
            perturbed_gene_name=locus,
            gene_namespace=KT2440_NAMESPACE,
            cassette=None,
            collection=None,
        )
        for locus in STRAIN_DELETIONS[strain]
    ]


def _placement_gap() -> ProvenanceGap:
    """The typed absence of a construct sequence for a pBADT plasmid."""
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        note="the plasmids are deposited in the JBEI registry (public-registry.jbei.org, "
        "Supplementary Tables 10 and 11) and no construct sequence or map is released "
        "with the article, so the placement is a withheld-artifact gap",
    )


def _plasmid_perturbations(plasmid: str) -> list[HeterologousPathwayPerturbation]:
    """Each gene of one pBADT plasmid as its own heterologous-pathway perturbation."""
    perturbations: list[HeterologousPathwayPerturbation] = []
    for gene in _plasmid_genes(plasmid):
        gaps = [_placement_gap()]
        source_organism = gene.source_organism
        if source_organism is None:
            gaps.append(
                ProvenanceGap(
                    field="source_organism",
                    reason=ProvenanceGapReason.not_reported_by_primary,
                    note="the paper names the pBADT-RFP plasmid as a negative control "
                    "and states no organism for the RFP gene",
                )
            )
        perturbations.append(
            HeterologousPathwayPerturbation(
                systematic_gene_name=gene.symbol,
                perturbed_gene_name=gene.display,
                gene_namespace=KT2440_NAMESPACE,
                source_organism=source_organism,
                is_heterologous=True,
                localization=Localization.episomal_replicon,
                replicon_statement="arabinose-inducible pBADT vector (episomal plasmid)",
                construct_name=f"pBADT-{plasmid}",
                integration_locus=None,
                placement=None,
                variant=gene.variant,
                pathway_name=gene.pathway,
                promoter_name="araBAD (pBADT, arabinose-inducible)",
                copy_number=1.0,
                provenance_gaps=gaps,
            )
        )
    return perturbations


def _production_genotype(strain: str, plasmid: str) -> Genotype:
    """A production strain: its CoA-ligase deletions plus its pBADT plasmid genes."""
    return Genotype(
        perturbations=[
            *_deletion_perturbations(strain),
            *_plasmid_perturbations(plasmid),
        ]
    )


def _degradation_genotype(strain: str) -> Genotype:
    """A degradation strain: its CoA-ligase deletions only (no plasmid)."""
    return Genotype(perturbations=_deletion_perturbations(strain))


# --------------------------------------------------------------------------- #
# Phenotypes
# --------------------------------------------------------------------------- #
_SINGLE_CULTURE_NOTE: Final = (
    "a record is ONE released replicate culture (A/B/C), and one measurement has no "
    "dispersion of its own; the release's error bars are the SEM over the three "
    "biological replicates of a sample (Fig. caption 'n = 3'), which a per-replicate "
    "record does not carry"
)
_YIELD_NOTE: Final = (
    "Supplementary Data 1 releases a titer only; a yield on substrate and a volumetric "
    "productivity are not released per replicate (yields appear only as aggregates in "
    "Supplementary Tables 4-7, for EZ Rich + glycerol)"
)


def _single_culture_gaps() -> list[ProvenanceGap]:
    """The uncertainty and yield/productivity gaps every per-culture titer carries."""
    gaps = [
        ProvenanceGap(
            field=field,
            reason=ProvenanceGapReason.not_applicable_single_measurement,
            note=_SINGLE_CULTURE_NOTE,
        )
        for field in ("titer_uncertainty", "titer_uncertainty_type")
    ]
    gaps.extend(
        ProvenanceGap(
            field=field,
            reason=ProvenanceGapReason.not_reported_by_primary,
            note=_YIELD_NOTE,
        )
        for field in (
            "product_yield",
            "product_yield_unit",
            "productivity",
            "productivity_unit",
        )
    )
    return gaps


def _titer_phenotype(
    product: Compound, titer_g_per_l: float, replicate_id: str
) -> ProductTiterPhenotype:
    """One released replicate's titer, verbatim, in g/L."""
    return ProductTiterPhenotype(
        product=product,
        titer=titer_g_per_l,
        titer_unit=ConcentrationUnit.g_per_l,
        n_samples=1,
        sample_unit=SampleUnit.biological_replicate,
        replicate_id=replicate_id,
        quantification_method=QUANTIFICATION_METHOD,
        provenance_gaps=_single_culture_gaps(),
    )


def _titer_reference_phenotype(product: Compound) -> ProductTiterPhenotype:
    """The reference titer: ``None`` with a typed gap (no parental titer released).

    The paper releases no single parental-strain titer as a denominator; the media-only
    ``Blank Media`` rows are held-out controls, not the parent of an engineered strain.
    Stating a number would invent a measurement, so the reference titer is a declared
    absence, the Banerjee 2024 precedent.
    """
    return ProductTiterPhenotype(
        product=product,
        titer=None,
        titer_unit=ConcentrationUnit.g_per_l,
        n_samples=None,
        sample_unit=None,
        replicate_id=None,
        quantification_method=QUANTIFICATION_METHOD,
        provenance_gaps=[
            ProvenanceGap(
                field="titer",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="the paper releases no single parental-strain titer as a reference "
                "denominator; it compares many engineered strains, and the media-only "
                "controls are held-out blanks",
            ),
            *(
                ProvenanceGap(
                    field=field,
                    reason=ProvenanceGapReason.not_reported_by_primary,
                    note=_YIELD_NOTE,
                )
                for field in (
                    "product_yield",
                    "product_yield_unit",
                    "productivity",
                    "productivity_unit",
                )
            ),
        ],
    )


_DEGRADATION_MEASUREMENT: Final = "ffa_residual_concentration_um_gcms_48h"
_DEGRADATION_REFERENCE_MEASUREMENT: Final = "spiked_media_ffa_concentration_um_gcms_48h"


def _degradation_phenotype(
    ffa_name: str, concentration_um: float, replicate_id: str
) -> MetabolitePhenotype:
    """One released replicate's residual FFA concentration, verbatim, in uM."""
    return MetabolitePhenotype(
        metabolite_level={ffa_name: concentration_um},
        n_replicates={ffa_name: 1},
        measurement_type=_DEGRADATION_MEASUREMENT,
        replicate_id=replicate_id,
    )


def _degradation_reference_phenotype(
    ffa_name: str, values: list[float]
) -> MetabolitePhenotype:
    """The spiked-media baseline for one FFA: mean uM over the three blank cultures."""
    mean = statistics.fmean(values)
    se = statistics.stdev(values) / (len(values) ** 0.5)
    return MetabolitePhenotype(
        metabolite_level={ffa_name: mean},
        metabolite_level_se={ffa_name: se},
        n_replicates={ffa_name: len(values)},
        measurement_type=_DEGRADATION_REFERENCE_MEASUREMENT,
        replicate_id=None,
    )


def _publication() -> Publication:
    """The paper every record cites."""
    return Publication(
        pubmed_id=PUBMED_ID,
        pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{PUBMED_ID}/",
        doi=DOI,
        doi_url=f"https://doi.org/{DOI}",
    )


# --------------------------------------------------------------------------- #
# Workbook reading
# --------------------------------------------------------------------------- #
#: Each titer sheet: its name, the FAME flag, and the fixed medium (None = a Media
#: column the sheet prints per row).
_TITER_SHEETS: Final[tuple[tuple[str, bool, str | None], ...]] = (
    ("Figure 3a", False, "EZ Rich"),
    ("Figure 3b", False, "TB"),
    ("Figure 4a", False, "EZ Rich"),
    ("Figure 4b", False, "TB"),
    ("Figure 5a", False, "EZ Rich"),
    ("Figure 5b", True, "EZ Rich"),
    ("Figure 5c", False, "TB"),
    ("Figure 5d", True, "TB"),
    ("Figure 6a", False, None),
    ("Figure 6b", True, None),
    ("Supplementary Figure 3a", False, "TB"),
    ("Supplementary Figure 3b", False, "TB"),
)
_DEGRADATION_SHEET: Final = "Figure 2"

#: The replicate labels the ``Triplicate`` column prints, on every sheet of the release.
RELEASED_REPLICATE_LABELS: Final[frozenset[str]] = frozenset({"A", "B", "C"})


def _culture_id(sheet: str, triplicate: str) -> str:
    """The released culture a titer row states: its figure panel and its A/B/C label.

    Several panels report the same (strain, plasmid, medium) arm again, and each panel
    is its own production run of three colonies, so the ``Triplicate`` letter alone names
    a culture only WITHIN a panel (see the module docstring's measured evidence). Both
    halves are released verbatim: the workbook's sheet name, which is the figure panel,
    and the letter the row prints.
    """
    if triplicate not in RELEASED_REPLICATE_LABELS:
        raise RuntimeError(
            f"{sheet}: replicate label {triplicate!r} is not one of "
            f"{sorted(RELEASED_REPLICATE_LABELS)}"
        )
    return f"{sheet} {triplicate}"


#: Release accounting, proven against the pinned workbook (the loader's build guards).
#: Titer: the twelve titer sheets release 2487 rows; 114 are media-only blanks held out
#: (no cell, no genotype; constitution principle 2), 2373 are stored. Degradation:
#: Figure 2 releases 126 rows, 18 blank, 108 stored.
EXPECTED_TITER_RELEASED: Final = 2487
EXPECTED_TITER_BLANK: Final = 114
EXPECTED_TITER_STORED: Final = 2373
EXPECTED_DEGRADATION_RELEASED: Final = 126
EXPECTED_DEGRADATION_BLANK: Final = 18
EXPECTED_DEGRADATION_STORED: Final = 108


def _normalize_plasmid(value: Any) -> str:
    """The workbook stores a plasmid label as an int (115) or a string ('RFP')."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, int):
        return str(value)
    return str(value).strip()


def _sheet_records(
    path: str, sheet: str
) -> tuple[tuple[str, ...], list[dict[str, Any]]]:
    """``(header, rows)`` of one sheet; rows are dicts keyed by the header, read-only."""
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        if sheet not in book.sheetnames:
            raise RuntimeError(f"{osp.basename(path)} has no sheet {sheet!r}")
        stream = book[sheet].iter_rows(values_only=True)
        header = tuple(str(c).strip() for c in next(stream) if c is not None)
        rows: list[dict[str, Any]] = []
        for raw in stream:
            if not any(cell is not None for cell in raw):
                continue
            rows.append({header[i]: raw[i] for i in range(len(header))})
        return header, rows
    finally:
        book.close()


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
class _Valencia2022Dataset(ExperimentDataset):
    """Shared raw-file handling for the two released families."""

    organism: ClassVar[Organism] = Organism.pputida

    def __init__(
        self,
        root: str,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset at ``root`` (the dev build tree)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def raw_file_names(self) -> list[str]:
        """The one deposited workbook this loader reads."""
        return [RAW_XLSX_BASENAME]

    def _raw_mirror_xlsx(self) -> str:
        """Absolute path of the pinned workbook in the raw mirror."""
        return osp.join(os.environ["DATA_ROOT"], RAW_DIR_REL, RAW_XLSX_RELPATH)

    def download(self) -> None:
        """Link the pinned workbook into ``raw/`` after verifying its sha256."""
        src = self._raw_mirror_xlsx()
        if not osp.exists(src):
            raise RuntimeError(f"required raw workbook missing from mirror: {src}")
        verify_sha256(src, RAW_XLSX_SHA256)
        os.makedirs(self.raw_dir, exist_ok=True)
        dest = osp.join(self.raw_dir, RAW_XLSX_BASENAME)
        if osp.islink(dest) or osp.exists(dest):
            os.remove(dest)
        os.symlink(osp.abspath(src), dest)

    def _xlsx_path(self) -> str:
        """The workbook under ``raw/``, sha256-verified before any read."""
        path = osp.join(self.raw_dir, RAW_XLSX_BASENAME)
        verify_sha256(path, RAW_XLSX_SHA256)
        return path

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process()."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process()."""
        raise NotImplementedError

    def _write_ledger(self, rows: list[dict[str, Any]], name: str) -> None:
        """Write the per-record build ledger to ``preprocess/<name>``."""
        os.makedirs(self.preprocess_dir, exist_ok=True)
        pd.DataFrame(rows).to_csv(osp.join(self.preprocess_dir, name), index=False)


@register_dataset
class FreeFattyAcidTiterValencia2022Dataset(_Valencia2022Dataset):
    """Valencia 2022 FFA and FAME production titers: one record per released replicate."""

    organism: ClassVar[Organism] = Organism.pputida

    def __init__(
        self,
        root: str = "data/torchcell/free_fatty_acid_titer_valencia2022",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize with the titer family's default dev-tree root."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """The Experiment schema class this dataset produces."""
        return ProductTiterExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """The ExperimentReference schema class this dataset produces."""
        return ProductTiterExperimentReference

    @post_process
    def process(self) -> None:
        """Write one titer record per non-blank (sheet, strain, plasmid, media, FFA, replicate)."""
        path = self._xlsx_path()
        reference_genome = assembly_reference(REFERENCE_STRAIN)
        pub = _publication()
        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        released = 0
        blank = 0
        ledger: list[dict[str, Any]] = []
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for sheet, is_fame, fixed_medium in _TITER_SHEETS:
                header, rows = _sheet_records(path, sheet)
                code_col = "FAMES" if is_fame else "FFA"
                has_media_col = "Media" in header
                for row in tqdm(rows, desc=f"valencia2022-titer-{sheet}"):
                    released += 1
                    strain = str(row["Strain"]).strip()
                    if strain == BLANK_MEDIA:
                        blank += 1
                        continue
                    plasmid = _normalize_plasmid(row["Plasmid"])
                    self._check_thioester(row, plasmid, sheet)
                    medium_key = (
                        str(row["Media"]).strip() if has_media_col else fixed_medium
                    )
                    if medium_key is None:
                        raise RuntimeError(f"{sheet}: no medium for a row")
                    code = str(row[code_col]).strip()
                    triplicate = str(row["Triplicate"]).strip()
                    replicate_id = _culture_id(sheet, triplicate)
                    titer = float(row["Titer (g/L)"])
                    ipm = plasmid == "125"
                    vessel, volume = (
                        (FLASK_VESSEL, FLASK_VOLUME_UL)
                        if sheet.startswith("Figure 6")
                        else (TUBE_VESSEL, TUBE_VOLUME_UL)
                    )
                    environment = _production_environment(
                        medium_key, vessel=vessel, volume_ul=volume, ipm_overlay=ipm
                    )
                    product = _product_compound(code, is_fame=is_fame)
                    experiment = ProductTiterExperiment(
                        dataset_name=self.name,
                        genotype=_production_genotype(strain, plasmid),
                        environment=environment,
                        phenotype=_titer_phenotype(product, titer, replicate_id),
                    )
                    reference = ProductTiterExperimentReference(
                        dataset_name=self.name,
                        genome_reference=reference_genome,
                        environment_reference=environment,
                        phenotype_reference=_titer_reference_phenotype(product),
                    )
                    txn.put(
                        f"{idx}".encode(),
                        self._intern_record(experiment, reference, pub, itxn),
                    )
                    idx += 1
                    ledger.append(
                        {
                            "sheet": sheet,
                            "strain": strain,
                            "plasmid": plasmid,
                            "medium": medium_key,
                            "product_kind": "FAME" if is_fame else "FFA",
                            "fatty_acid": code,
                            "triplicate": triplicate,
                            "replicate_id": replicate_id,
                            "titer_g_per_l": titer,
                            "deletions": " ".join(STRAIN_DELETIONS[strain]),
                        }
                    )
        env.close()
        interned_env.close()
        if released != EXPECTED_TITER_RELEASED:
            raise RuntimeError(
                f"expected {EXPECTED_TITER_RELEASED} released titer rows, read {released}"
            )
        if blank != EXPECTED_TITER_BLANK:
            raise RuntimeError(
                f"expected {EXPECTED_TITER_BLANK} blank-media titer rows, held out {blank}"
            )
        if idx != EXPECTED_TITER_STORED:
            raise RuntimeError(
                f"expected {EXPECTED_TITER_STORED} stored titer records, wrote {idx}"
            )
        self._write_ledger(ledger, "titer_rows.csv")

    @staticmethod
    def _check_thioester(row: dict[str, Any], plasmid: str, sheet: str) -> None:
        """Cross-check the sheet's ``Thioester`` label against Table 1's plasmid map."""
        if "Thioester" not in row:
            return
        label = row["Thioester"]
        label_str = "" if label is None else str(label).strip()
        if plasmid == "RFP":
            if label_str:
                raise RuntimeError(f"{sheet}: RFP row carries thioester {label_str!r}")
            return
        expected = _TESA_VARIANTS[plasmid][2]
        if label_str != expected:
            raise RuntimeError(
                f"{sheet}: plasmid {plasmid} thioester {label_str!r} != {expected!r}"
            )


@register_dataset
class FreeFattyAcidDegradationValencia2022Dataset(_Valencia2022Dataset):
    """Valencia 2022 Figure 2 FFA degradation: residual FFA concentration per replicate."""

    organism: ClassVar[Organism] = Organism.pputida

    def __init__(
        self,
        root: str = "data/torchcell/free_fatty_acid_degradation_valencia2022",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize with the degradation family's default dev-tree root."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """The Experiment schema class this dataset produces."""
        return MetaboliteExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """The ExperimentReference schema class this dataset produces."""
        return MetaboliteExperimentReference

    @post_process
    def process(self) -> None:
        """Write one record per non-blank (strain, FFA, replicate); blanks are the reference."""
        path = self._xlsx_path()
        _, rows = _sheet_records(path, _DEGRADATION_SHEET)
        reference_genome = assembly_reference(REFERENCE_STRAIN)
        pub = _publication()
        environment = _degradation_environment()

        blank_values: dict[str, list[float]] = {}
        for row in rows:
            if str(row["Strain"]).strip() == BLANK_MEDIA:
                code = str(row["FFA"]).strip()
                blank_values.setdefault(code, []).append(
                    float(row["Concentration (uM)"])
                )
        if set(blank_values) != set(_DEGRADATION_FFAS):
            raise RuntimeError(
                f"Figure 2 blank media covers {sorted(blank_values)}; expected "
                f"{sorted(_DEGRADATION_FFAS)}"
            )
        references = {
            code: MetaboliteExperimentReference(
                dataset_name=self.name,
                genome_reference=reference_genome,
                environment_reference=environment,
                phenotype_reference=_degradation_reference_phenotype(
                    _FFA_NAMES[code], values
                ),
            )
            for code, values in blank_values.items()
        }

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        released = 0
        blank = 0
        ledger: list[dict[str, Any]] = []
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for row in tqdm(rows, desc="valencia2022-degradation"):
                released += 1
                strain = str(row["Strain"]).strip()
                if strain == BLANK_MEDIA:
                    blank += 1
                    continue
                code = str(row["FFA"]).strip()
                replicate_id = str(row["Triplicate"]).strip()
                concentration = float(row["Concentration (uM)"])
                percent_remaining = float(row["% Remaining"])
                ffa_name = _FFA_NAMES[code]
                experiment = MetaboliteExperiment(
                    dataset_name=self.name,
                    genotype=_degradation_genotype(strain),
                    environment=environment,
                    phenotype=_degradation_phenotype(
                        ffa_name, concentration, replicate_id
                    ),
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, references[code], pub, itxn),
                )
                idx += 1
                ledger.append(
                    {
                        "strain": strain,
                        "fatty_acid": code,
                        "metabolite": ffa_name,
                        "replicate_id": replicate_id,
                        "concentration_um": concentration,
                        "percent_remaining": percent_remaining,
                        "deletions": " ".join(STRAIN_DELETIONS[strain]),
                    }
                )
        env.close()
        interned_env.close()
        if released != EXPECTED_DEGRADATION_RELEASED:
            raise RuntimeError(
                f"expected {EXPECTED_DEGRADATION_RELEASED} released Figure 2 rows, "
                f"read {released}"
            )
        if blank != EXPECTED_DEGRADATION_BLANK:
            raise RuntimeError(
                f"expected {EXPECTED_DEGRADATION_BLANK} blank-media rows, held out {blank}"
            )
        if idx != EXPECTED_DEGRADATION_STORED:
            raise RuntimeError(
                f"expected {EXPECTED_DEGRADATION_STORED} stored degradation records, "
                f"wrote {idx}"
            )
        self._write_ledger(ledger, "degradation_rows.csv")


# --------------------------------------------------------------------------- #
# Verification (L0-L4)
# --------------------------------------------------------------------------- #
#: The tolerance of the workbook join: a stored float is the released cell itself.
_L4_TOL: Final = 1e-12
TITER_ROOT: Final = "data/torchcell/free_fatty_acid_titer_valencia2022"
DEGRADATION_ROOT: Final = "data/torchcell/free_fatty_acid_degradation_valencia2022"


def _mirror_workbook(data_root: str) -> str:
    """The pinned workbook in the raw mirror under ``data_root``, sha256-verified."""
    path = osp.join(data_root, RAW_DIR_REL, RAW_XLSX_RELPATH)
    verify_sha256(path, RAW_XLSX_SHA256)
    return path


def _workbook_provenance(page: str, method: str) -> Provenance:
    """A report ``Provenance`` pointing at the pinned Supplementary Data 1 workbook."""
    return _provenance(
        source_uri=RAW_XLSX_RELPATH, sha256=RAW_XLSX_SHA256, page=page, method=method
    )


def _deleted_loci(experiment: dict[str, Any]) -> tuple[str, ...]:
    """The deleted locus tags one stored genotype carries, sorted."""
    return tuple(
        sorted(
            str(perturbation["systematic_gene_name"])
            for perturbation in experiment["genotype"]["perturbations"]
            if perturbation["perturbation_type"] == "deletion_strain"
        )
    )


def _plasmid_symbols(experiment: dict[str, Any]) -> tuple[str, ...]:
    """The plasmid gene symbols one stored genotype carries, sorted."""
    return tuple(
        sorted(
            str(perturbation["systematic_gene_name"])
            for perturbation in experiment["genotype"]["perturbations"]
            if perturbation["perturbation_type"] == "heterologous_pathway"
        )
    )


def _released_titer_rows(path: str) -> list[tuple[tuple[Any, ...], float]]:
    """Every non-blank titer row of the workbook, in release order: ``(identity, g/L)``.

    The identity is what the row states: deletions, plasmid genes, medium name, product
    name and the panel-scoped culture label, which is what makes a row's identity unique
    across the release (the module docstring's 56 cross-panel groups).
    """
    released: list[tuple[tuple[Any, ...], float]] = []
    media_names = {key: builder().name for key, builder in _PRODUCTION_MEDIA.items()}
    for sheet, is_fame, fixed_medium in _TITER_SHEETS:
        header, rows = _sheet_records(path, sheet)
        has_media_col = "Media" in header
        for row in rows:
            strain = str(row["Strain"]).strip()
            if strain == BLANK_MEDIA:
                continue
            plasmid = _normalize_plasmid(row["Plasmid"])
            code = str(row["FAMES" if is_fame else "FFA"]).strip()
            medium_key = str(row["Media"]).strip() if has_media_col else fixed_medium
            if medium_key is None:
                raise RuntimeError(f"{sheet}: no medium for a row")
            identity = (
                tuple(sorted(STRAIN_DELETIONS[strain])),
                tuple(sorted(gene.symbol for gene in _plasmid_genes(plasmid))),
                media_names[medium_key],
                _product_compound(code, is_fame=is_fame).name,
                _culture_id(sheet, str(row["Triplicate"]).strip()),
            )
            released.append((identity, float(row["Titer (g/L)"])))
    return released


def titer_report(records: list[dict[str, Any]], data_root: str) -> VerificationReport:
    """The titer family's L0-L4 report over already-loaded records."""
    from torchcell.verification.product_titer import verify_product_titer_dataset

    products = {_product_compound(code, is_fame=False).name for code in _FFA_NAMES} | {
        _product_compound(code, is_fame=True).name for code in _FAME_NAMES
    }
    report = verify_product_titer_dataset(
        records,
        dataset_name="free_fatty_acid_titer_valencia2022",
        provenance=_workbook_provenance(
            "Figures 3a-6b and Supplementary Figure 3a-b sheets",
            "FFA and FAME titer in g/L by GC/MS, one record per released replicate "
            "culture (Triplicate A/B/C), the Blank Media rows held out",
        ),
        expected_count=EXPECTED_TITER_STORED,
        titer_unit=ConcentrationUnit.g_per_l.value,
        titer_unit_detail="the workbook column is 'Titer (g/L)', stored verbatim",
        se_tol=1e-9,
        pathway_gene_counts={1, 2},
        product_names=products,
    )
    released = sorted(_released_titer_rows(_mirror_workbook(data_root)))
    stored = sorted(
        (
            (
                _deleted_loci(record["experiment"]),
                _plasmid_symbols(record["experiment"]),
                str(record["experiment"]["environment"]["media"]["name"]),
                str(record["experiment"]["phenotype"]["product"]["name"]),
                str(record["experiment"]["phenotype"]["replicate_id"]),
            ),
            float(record["experiment"]["phenotype"]["titer"]),
        )
        for record in records
    )
    report.add(
        l3_convention(
            "every_record_is_one_workbook_row",
            len(stored) == len(released)
            and all(s[0] == r[0] for s, r in zip(stored, released, strict=False)),
            detail=f"{len(stored)} stored records against {len(released)} non-blank "
            "rows; deletions, plasmid genes, medium, product and the panel-scoped "
            "culture label compared as sorted multisets (the store's key order is not "
            "the release order)",
        )
    )
    identities = [identity for identity, _ in stored]
    report.add(
        l3_convention(
            "every_record_is_a_distinct_culture",
            len(set(identities)) == len(identities),
            detail=f"{len(set(identities))} distinct (deletions, plasmid genes, medium, "
            f"product, replicate_id) identities over {len(identities)} records; the "
            "replicate label is panel-scoped ('Figure 3a A') because several panels "
            "report the same arm again as their own production run, and two records "
            "with one identity would serialize to one Experiment content id and so to "
            "one graph node",
        )
    )
    report.add(
        l3_convention(
            "the_reference_titer_is_a_declared_absence",
            all(
                record["reference"]["phenotype_reference"]["titer"] is None
                and "titer"
                in {
                    gap["field"]
                    for gap in record["reference"]["phenotype_reference"][
                        "provenance_gaps"
                    ]
                }
                for record in records
            ),
            detail="no parental titer is released as a denominator, so the reference "
            "titer is None with a typed gap",
        )
    )
    report.add(
        l4_cross_source(
            (
                ((index, *r[0]), s[1], r[1])
                for index, (s, r) in enumerate(zip(stored, released, strict=False))
            ),
            tol=_L4_TOL,
        ).model_copy(update={"name": "stored_titer_is_the_mirror_workbook_cell"})
    )
    return report


def degradation_report(
    records: list[dict[str, Any]], data_root: str
) -> VerificationReport:
    """The Figure 2 degradation family's L0-L4 report over already-loaded records.

    The shared yeast metabolite gate keys uniqueness on (strain, replicate), and here
    one culture is released once per fatty acid, so the levels are assembled directly
    with the fatty acid in the key.

    No panel scope is needed on this family's ``replicate_id``, unlike the titer family's:
    Figure 2 is the only degradation sheet, so a strain's A/B/C letters name three
    cultures of one run, and ``one_record_per_strain_fatty_acid_and_replicate`` is the
    check that holds it (108 records, 108 keys, 0 content-id collisions measured).
    """
    from torchcell.verification.levels import l0_structural, l1_count, l2_value_fidelity
    from torchcell.verification.report import Level, LevelResult

    experiments = [record["experiment"] for record in records]
    phenotypes = [experiment["phenotype"] for experiment in experiments]
    report = VerificationReport(
        dataset_name="free_fatty_acid_degradation_valencia2022",
        provenance=_workbook_provenance(
            _DEGRADATION_SHEET,
            "residual FFA concentration in uM by GC/MS 48 h after a 250 uM spike, one "
            "record per released replicate culture and fatty acid; the Blank Media "
            "rows are the per-FFA reference (mean and SE of three)",
        ),
    )
    report.add(l0_structural(experiments, MetaboliteExperiment.model_validate))
    report.add(l1_count(len(records), EXPECTED_DEGRADATION_STORED))
    keys = [
        (
            _deleted_loci(experiment),
            next(iter(experiment["phenotype"]["metabolite_level"])),
            str(experiment["phenotype"]["replicate_id"]),
        )
        for experiment in experiments
    ]
    report.add(
        LevelResult(
            level=Level.L1,
            name="one_record_per_strain_fatty_acid_and_replicate",
            passed=len(set(keys)) == len(keys),
            message=f"{len(set(keys))} unique (strain, fatty acid, replicate) keys "
            f"over {len(keys)} records",
            details={"n_keys": len(set(keys)), "n_records": len(keys)},
        )
    )
    report.add(
        l2_value_fidelity(
            [float(v) for p in phenotypes for v in p["metabolite_level"].values()],
            minimum=0.0,
        )
    )
    report.add(
        l3_convention(
            "every_record_is_one_fatty_acid_of_one_culture",
            all(
                len(p["metabolite_level"]) == 1
                and p["n_replicates"] == dict.fromkeys(p["metabolite_level"], 1)
                and p["metabolite_level_se"] is None
                and p["measurement_type"] == _DEGRADATION_MEASUREMENT
                for p in phenotypes
            ),
            detail="a labeled replicate carries one value, n = 1 and no dispersion",
        )
    )

    _, rows = _sheet_records(_mirror_workbook(data_root), _DEGRADATION_SHEET)
    blanks: dict[str, list[float]] = {}
    released: list[tuple[tuple[Any, ...], float]] = []
    for row in rows:
        name = _FFA_NAMES[str(row["FFA"]).strip()]
        value = float(row["Concentration (uM)"])
        strain = str(row["Strain"]).strip()
        if strain == BLANK_MEDIA:
            blanks.setdefault(name, []).append(value)
            continue
        released.append(
            (
                (
                    tuple(sorted(STRAIN_DELETIONS[strain])),
                    name,
                    str(row["Triplicate"]).strip(),
                ),
                value,
            )
        )
    released_by_key = dict(released)
    report.add(
        l3_convention(
            "the_reference_is_the_blank_media_mean_of_the_same_fatty_acid",
            all(
                set(record["reference"]["phenotype_reference"]["metabolite_level"])
                == {key[1]}
                and abs(
                    record["reference"]["phenotype_reference"]["metabolite_level"][
                        key[1]
                    ]
                    - statistics.fmean(blanks[key[1]])
                )
                <= 1e-9
                and record["reference"]["phenotype_reference"]["n_replicates"]
                == {key[1]: len(blanks[key[1]])}
                for record, key in zip(records, keys, strict=True)
            ),
            detail="each record's reference is keyed by its own fatty acid and equals "
            "the mean of the three Blank Media cultures re-read from the mirror",
        )
    )
    report.add(
        l3_convention(
            "every_record_is_one_workbook_row",
            sorted(keys) == sorted(released_by_key),
            detail=f"{len(keys)} stored records against {len(released)} non-blank "
            "Figure 2 rows, joined on deletions, fatty acid and replicate label",
        )
    )
    report.add(
        l4_cross_source(
            (
                (
                    key,
                    float(next(iter(p["metabolite_level"].values()))),
                    released_by_key[key],
                )
                for key, p in zip(keys, phenotypes, strict=True)
                if key in released_by_key
            ),
            tol=_L4_TOL,
        ).model_copy(update={"name": "stored_level_is_the_mirror_workbook_cell"})
    )
    return report


def verify_build(dataset_root: str, data_root: str, family: str) -> VerificationReport:
    """Run one family's L0-L4 gate over a built tree and write the report.

    ``family`` is ``"titer"`` or ``"degradation"``. The report is written to
    ``<dataset_root>/preprocess/verification_report.json``.
    """
    from torchcell.verification.runners import load_records

    records = [dict(record) for record in load_records(dataset_root)]
    if family == "titer":
        report = titer_report(records, data_root)
    elif family == "degradation":
        report = degradation_report(records, data_root)
    else:
        raise ValueError(f"unknown Valencia 2022 family {family!r}")
    out = osp.join(dataset_root, "preprocess", "verification_report.json")
    os.makedirs(osp.dirname(out), exist_ok=True)
    with open(out, "w") as handle:
        handle.write(report.model_dump_json(indent=2))
    return report
