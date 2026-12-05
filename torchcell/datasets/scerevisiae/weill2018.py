# torchcell/datasets/scerevisiae/weill2018
# [[torchcell.datasets.scerevisiae.weill2018]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/weill2018
# Test file: tests/torchcell/datasets/scerevisiae/test_weill2018.py
"""Weill 2018: fluorophore intensity of the N' SWAT libraries (Nat Methods 15:617).

Weill, Yofe, Sass et al., "Genome-wide SWAp-Tag yeast libraries for proteome
exploration" (doi:10.1038/s41592-018-0044-9). Supplementary Table 1 lists the 5,457
strains of the genome-wide N' SWAT library and, for each, the median fluorophore
intensity of the tagged protein in three libraries made from that one strain set:

* ``NOP1pr-GFP Intensity``: the acceptor library (URA-Nop1p-GFP cassette at the N
  terminus, or downstream of a generic SP or MTS for the SWAT-SP and SWAT-MTS strains);
* ``NATIVEpr-GFP intensity``: the same strains after the seamless swap that restores
  the native promoter and leaves GFP;
* ``Tef2pr-mCherry intensity``: the same strains after the swap to NAT-Tef2-mCherry.

RECORD = one (tagged strain) ``ProteinAbundanceExperiment`` whose phenotype carries one
key, the tagged ORF, with the released score. One dataset class per library, because
the three are three physical strain collections and two fluorophores whose arbitrary
units do not share a scale.

What the score is: "We measured the median GFP/mCherry intensity for each strain ...
We obtained the baseline autofluorescence level of each plate from strains not
expressing GFP. We then calculated each strain's final score by subtraction of this
value". The reference of every record is therefore the strain that does not express
the fluorophore, whose score is 0 by construction. Imaging "was performed once", so
``n_replicates`` is 1 and the standard error is a typed gap.

Released identity, stored as released:

* every numeric cell is a record, a released ``0`` included (42, 118 and 297 cells in
  the three columns; 222 of them sit beside the localization cell ``missing``, which is
  a contradiction inside the release and is kept as released);
* a ``#N/A`` cell carries no value and is no record (2, 157 and 286 cells);
* the ORF is stored upper-cased (seven cells are written ``YNL055c``-style), the gene
  name verbatim; no annotation is consulted.

Released by Table S1 and NOT stored here, each counted in the build's
``release_accounting.json``:

* ``Tef2pr-VC and Cyto-VN intensity`` (5,000 numeric cells): the signal of a split
  Venus reconstituted in a diploid made by mating with a cytosolic VN strain. It
  reports N' topology together with abundance, so it is not a protein abundance, and
  the schema has no phenotype for a complementation signal;
* the four localization columns of this study (manual categorical calls): the schema
  has no subcellular-localization phenotype;
* the eight columns the legend attributes to other papers (C' localization, C' GFP
  intensity, FACS, ribosome profiling, mass spectrometry, protein half life, mRNA,
  mRNA half life): those values belong to their primary releases.

Environment. The paper states no growth medium for the library screens; it defers the
screening protocol ("as previously described12") to Breker 2013, whose strains were
grown to logarithmic phase in SD at 30 C. The medium, temperature and growth phase
here are that deferral, each carrying both quotes. Breker's "appropriate supplements
for selection" are not named for these libraries and are not asserted.

Genotype. ``MarkedAllelePerturbation`` with the fused tag at the N terminus. The
installed promoter (S. pombe NOP1, TEF2, or the restored native one) has no typed field
on that leaf; it is carried by the released cassette and library names (``cassette``,
``collection``), and the release's own ``Tagging type`` token is ``insertion_site``.
The swapped libraries are MATalpha haploid progeny of an SGA cross with a donor strain,
so their background is that cross, not BY4741.
"""

from __future__ import annotations

import logging
import os
import os.path as osp
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, Literal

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
from torchcell.datamodels.media import SD, restated
from torchcell.datamodels.schema import (
    SGD_S288C_NAMESPACE,
    CultureGrowthPhase,
    Environment,
    EukaryoticStrainBackground,
    Experiment,
    ExperimentReference,
    Genotype,
    MarkedAllelePerturbation,
    MatingType,
    ProteinAbundanceExperiment,
    ProteinAbundanceExperimentReference,
    ProteinAbundancePhenotype,
    Publication,
    StrainReferenceGenome,
    Temperature,
)
from torchcell.datamodels.strain_background import (
    BRACHMANN_1998,
    STANDARD_BY_GENOTYPES,
    standard_allele,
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

# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #
CITATION_KEY = "weillGenomewideSWApTagYeast2018a"
DOI = "10.1038/s41592-018-0044-9"
PMID = "29988094"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"

PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "51976448a1d7828f7251676c6462ab546045b5f332d484f824ccbfc9ea4fdac2"
#: Weill 2018 reference 12, the screening protocol the paper defers to.
BREKER_2013_KEY = "brekerNovelSinglecellScreening2013"
BREKER_2013_SHA256 = "6e5873190d244850f55b3da16fa9bcd3daf02324b009cb393307ea498c375b91"

#: Supplementary Table 1 as the raw mirror holds it (PMC open-data object
#: ``PMC6076999.1/NIHMS77880-supplement-Supplementary_table_1.xlsx``).
TABLE_S1_FILENAME = "si3.xlsx"
TABLE_S1_SHA256 = "485a80ce3c7d88338ad85dc26f569229f06aae42ff0830adcac9ec33da56999d"
TABLE_S1_RAW_REL = f"si/{TABLE_S1_FILENAME}"
LEGEND_SHEET = "Tables legend"
DATA_SHEET = "Data"
ACCOUNTING_FILENAME = "release_accounting.json"


def _paper(value: Any, quote: str, *, note: str | None = None) -> SourcedValue:
    """Bind a value to a verbatim quote in the sha256-pinned paper OCR mirror."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
            page="Abstract / Results / Methods / Reporting Summary",
        ),
    )


def _breker(value: Any, quote: str, *, note: str | None = None) -> SourcedValue:
    """Bind a value to a verbatim quote in Breker 2013, the deferred protocol."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=BREKER_2013_KEY,
            sha256=BREKER_2013_SHA256,
            method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
            page="Materials and methods: High-throughput fluorescence microscopy",
        ),
    )


# --------------------------------------------------------------------------- #
# Sourced constants
# --------------------------------------------------------------------------- #
MASTER_STRAIN = _paper(
    "BY4741",
    "The BY4741 laboratory strain<sup>38</sup>, which is the basis for most systematic "
    "yeast libraries, was used as the master strain for the collection.",
)
N_TERMINUS = _paper(
    "N", "carrying the SWAT NOP1promoter-GFP module at the N terminus of proteins"
)
MTS_INSERTION = _paper(
    "SWAT-MTS",
    "With the cassette inserted 15 nt (five amino acids) downstream of the original "
    "MTS cleavage site",
    note="where the module sits in a SWAT-MTS strain; the SWAT-SP placement is "
    "deferred to the paper's reference 5 and is not restated here",
)
SGA_CROSS = _paper(
    "SGA cross of the SWAT-GFP collection with a donor strain",
    "We carried out SGA procedures<sup>41</sup> for mating of the parental SWAT-GFP "
    "collections with donor strains bearing",
)
DONOR_BACKGROUND = _paper(
    "SGA compatible query strain",
    "Donor strains were constructed on the background of an SGA<sup>41</sup> "
    "compatible query strain and contained a galactose-induced I-SceI endonuclease and "
    "a donor plasmid.",
)
DONOR_STRAIN = _paper(
    "yMS2085", "resulting in can1Δ::GAL1pr-SceI::STE2pr-SpHIS5 (strain yMS2085)"
)
MAT_ALPHA_SELECTION = _paper(
    MatingType.alpha,
    "After double-mutant selection, all libraries were selected for MATα haploids "
    "except for the CET1pr-VN library, which was selected for MATa.",
)
TAG_SWAP = _paper(
    "I-SceI induced tag swap",
    "Then tag swapping was prompted by growth on yeast extract peptone (YEP)-galactose "
    "(2%) media for 1–2 d to induce I-SceI expression.",
)
MEDIAN_INTENSITY = _paper(
    "median",
    "We measured the median GFP/mCherry intensity for each strain using single-cell "
    "recognition software",
)
MIN_CELLS = _paper(30, "Strains with fewer than 30 recognized cells were excluded.")
BASELINE_SUBTRACTION = _paper(
    0.0,
    "We obtained the baseline autofluorescence level of each plate from strains not "
    "expressing GFP. We then calculated each strain’s final score by subtraction of "
    "this value from each strain median GFP/mCherry intensity.",
    note="the released score is the median minus the plate's autofluorescence, so a "
    "strain not expressing the fluorophore scores 0 by construction; that is the "
    "reference of every record",
)
IMAGED_ONCE = _paper(
    1,
    "quantification of protein abundance and localization based on microscopic imaging "
    "of yeast strains was performed once",
)
SCREEN_DEFERRAL = _paper(
    BREKER_2013_KEY,
    "We carried out high-content screening of strain collections using an automated "
    "microscopy setup (ScanR system; Olympus) as previously described12.",
    note="the paper states no growth medium, temperature or growth phase for the "
    "library screens; reference 12 is Breker, Gymrek and Schuldiner 2013",
)
BREKER_OVERNIGHT = _breker(
    30.0,
    "Liquid cultures were grown overnight in SD medium in a shaking incubator (LiCONiC "
    "Instruments) at 30°C.",
)
BREKER_LOG_PHASE = _breker(
    CultureGrowthPhase.exponential,
    "Plates were then transferred back to the incubator and were allowed to grow for "
    "3.5 h at 30°C to reach logarithmic growth phase",
)
BREKER_SD = _breker(
    "SD",
    "grown in 50 µl SD (0.67% yeast nitrogen base without amino acids [Conda "
    "Pronadisa] and 2% dextrose) containing the appropriate supplements for selection "
    "in 384-well plates",
    note="the supplements are not named, and Weill 2018 does not say which its "
    "libraries received; none is asserted",
)

#: Every quote this loader relies on, for the mirror audit.
SOURCED_VALUES: tuple[SourcedValue, ...] = (
    MASTER_STRAIN,
    N_TERMINUS,
    MTS_INSERTION,
    SGA_CROSS,
    DONOR_BACKGROUND,
    DONOR_STRAIN,
    MAT_ALPHA_SELECTION,
    TAG_SWAP,
    MEDIAN_INTENSITY,
    MIN_CELLS,
    BASELINE_SUBTRACTION,
    IMAGED_ONCE,
    SCREEN_DEFERRAL,
    BREKER_OVERNIGHT,
    BREKER_LOG_PHASE,
    BREKER_SD,
)

# --------------------------------------------------------------------------- #
# The release: Table S1's header, the legend rows the loader relies on, its counts
# --------------------------------------------------------------------------- #
#: The 20 header cells of the ``Data`` sheet, exactly as released.
HEADER: tuple[str, ...] = (
    "ORF",
    "Gene",
    "Description",
    "Tagging type",
    "NOP1pr-GFP localization ",
    "TEF2pr-mCherry localization",
    "NATIVEpr-GFP localization",
    "Known C' Localization combined",
    "Tef2pr-VC and Cyto-VN localization",
    "NOP1pr-GFP Intensity",
    "NATIVEpr-GFP intensity",
    "Tef2pr-mCherry intensity",
    "Tef2pr-VC and Cyto-VN intensity",
    "C' GFP intensity",
    "FACS",
    "Ribosome",
    "Mass Spectroscopy",
    "Raw Half life",
    "mRNA",
    "mRNA half life",
)
TAGGING_TYPES: tuple[str, ...] = ("SWAT", "SWAT-MTS", "SWAT-SP")
NOT_AVAILABLE = "#N/A"
#: The split-Venus column, read only so its cells are counted as released.
VC_VN_INTENSITY = "Tef2pr-VC and Cyto-VN intensity"
#: This study's four localization columns, counted as released and not stored.
LOCALIZATION_COLUMNS: tuple[str, ...] = (
    "NOP1pr-GFP localization ",
    "TEF2pr-mCherry localization",
    "NATIVEpr-GFP localization",
    "Tef2pr-VC and Cyto-VN localization",
)
#: Columns whose values the legend attributes to other papers.
OTHER_PAPER_COLUMNS: tuple[str, ...] = (
    "Known C' Localization combined",
    "C' GFP intensity",
    "FACS",
    "Ribosome",
    "Mass Spectroscopy",
    "Raw Half life",
    "mRNA",
    "mRNA half life",
)
#: The legend sentence that names every library of the table.
LEGEND_LIBRARIES = (
    "N’ SWAT libraries: NOP1pr-GFP, NOP1pr-MTS-GFP, NOP1pr-SP-GFP, TEF2pr-mCherry, "
    "TEF2pr-MTS-mCherry, TEF2pr-SP-mCherry, NATIVEpr-GFP and TEF2pr-VC/cyto-VN."
)
#: Legend rows (name cell stripped -> description cell) the loader's reading rests on.
LEGEND_ROWS: dict[str, str] = {
    "Tagging type": "SWAT/SWAT-SP/SWAT-MTS",
    "NOP1pr-GFP GFP Intensity": "Median of GFP intensity of strains tagged with basic "
    "SWAT, SWAT-MTS or SWAT-SP cassettes (URA-Nop1p-GFP). (Microscopy)(This study).",
    "NATIVEpr-GFP intensity": "Median of GFP intensity of SWAT strains after swap with "
    "Seamless GFP donor  (Native promoter-GFP). (Microscopy)(This study).",
    "Tef2pr-mCherry intensity": "Median of mCherry intensity of SWAT strains after "
    "swap withTef2-mCherry donor (NAT-Tef2-mCherry). (Microscopy)(This study).",
    "Tef2pr-VC and Cyto-VN intensity": "Median of GFP intensity of SWAT strains after "
    "swap with Tef2-VC donor (Hygro-Tef2-VC), and mating with a cytosolic -VN marker "
    "strain. (Microscopy)(This study).",
}
N_STRAINS = 5457
N_TAGGING_TYPE: dict[str, int] = {"SWAT": 4788, "SWAT-MTS": 364, "SWAT-SP": 305}
N_VC_VN_NUMERIC = 5000

LibraryKey = Literal["nop1pr_gfp", "nativepr_gfp", "tef2pr_mcherry"]


class Library(BaseModel):
    """One library of Table S1: its column, its construct as released, its counts."""

    model_config = ConfigDict(frozen=True)

    key: LibraryKey
    intensity_column: str
    localization_column: str
    fluorophore: Literal["GFP", "mCherry"]
    measurement_type: str
    cassette: str | None
    tags: dict[str, str]
    collections: dict[str, str]
    swapped: bool
    n_numeric: int
    n_zero: int
    n_not_available: int


NOP1PR_GFP = Library(
    key="nop1pr_gfp",
    intensity_column="NOP1pr-GFP Intensity",
    localization_column="NOP1pr-GFP localization ",
    fluorophore="GFP",
    measurement_type="microscopy_median_gfp_intensity_autofluorescence_subtracted",
    cassette="URA-Nop1p-GFP",
    tags={"SWAT": "GFP", "SWAT-MTS": "MTS-GFP", "SWAT-SP": "SP-GFP"},
    collections={
        "SWAT": "NOP1pr-GFP",
        "SWAT-MTS": "NOP1pr-MTS-GFP",
        "SWAT-SP": "NOP1pr-SP-GFP",
    },
    swapped=False,
    n_numeric=5455,
    n_zero=42,
    n_not_available=2,
)
NATIVEPR_GFP = Library(
    key="nativepr_gfp",
    intensity_column="NATIVEpr-GFP intensity",
    localization_column="NATIVEpr-GFP localization",
    fluorophore="GFP",
    measurement_type="microscopy_median_gfp_intensity_autofluorescence_subtracted",
    cassette=None,
    tags=dict.fromkeys(TAGGING_TYPES, "GFP"),
    collections=dict.fromkeys(TAGGING_TYPES, "NATIVEpr-GFP"),
    swapped=True,
    n_numeric=5300,
    n_zero=118,
    n_not_available=157,
)
TEF2PR_MCHERRY = Library(
    key="tef2pr_mcherry",
    intensity_column="Tef2pr-mCherry intensity",
    localization_column="TEF2pr-mCherry localization",
    fluorophore="mCherry",
    measurement_type="microscopy_median_mcherry_intensity_autofluorescence_subtracted",
    cassette="NAT-Tef2-mCherry",
    tags={"SWAT": "mCherry", "SWAT-MTS": "MTS-mCherry", "SWAT-SP": "SP-mCherry"},
    collections={
        "SWAT": "TEF2pr-mCherry",
        "SWAT-MTS": "TEF2pr-MTS-mCherry",
        "SWAT-SP": "TEF2pr-SP-mCherry",
    },
    swapped=True,
    n_numeric=5171,
    n_zero=297,
    n_not_available=286,
)
LIBRARIES: tuple[Library, ...] = (NOP1PR_GFP, NATIVEPR_GFP, TEF2PR_MCHERRY)


class ReleaseRow(BaseModel):
    """One strain row of Table S1, cells as released (``None`` is a ``#N/A`` cell)."""

    model_config = ConfigDict(frozen=True)

    orf: str
    gene: str
    tagging_type: str
    intensities: dict[str, float | None]
    vc_vn_intensity: float | None
    localizations: dict[str, str]


class ReleaseError(ValueError):
    """Table S1 does not read as the pinned release reads."""


def _intensity(cell: Any, column: str, orf: str) -> float | None:
    """A numeric cell as a float, ``#N/A`` as ``None``; anything else is refused."""
    if isinstance(cell, bool):
        raise ReleaseError(f"{orf} {column!r}: boolean cell {cell!r}")
    if isinstance(cell, int | float):
        return float(cell)
    if cell == NOT_AVAILABLE:
        return None
    raise ReleaseError(f"{orf} {column!r}: cell {cell!r} is neither a number nor #N/A")


def parse_release(
    legend: list[tuple[Any, ...]], data: list[tuple[Any, ...]]
) -> list[ReleaseRow]:
    """Rows of the two sheets as ``ReleaseRow`` objects, header and legend checked."""
    stated = {
        str(row[0]).strip(): str(row[1])
        for row in legend
        if len(row) > 1 and row[0] is not None and row[1] is not None
    }
    for name, description in LEGEND_ROWS.items():
        if stated.get(name) != description:
            raise ReleaseError(
                f"legend row {name!r} reads {stated.get(name)!r}, not {description!r}"
            )
    if not any(LEGEND_LIBRARIES in str(row[0]) for row in legend if row):
        raise ReleaseError("the legend no longer names the libraries of the table")
    header = tuple(data[0])
    if header != HEADER:
        raise ReleaseError(f"Data header is {header!r}")
    column = {name: index for index, name in enumerate(HEADER)}
    rows: list[ReleaseRow] = []
    for cells in data[1:]:
        orf = cells[column["ORF"]]
        gene = cells[column["Gene"]]
        tagging_type = cells[column["Tagging type"]]
        if not isinstance(orf, str) or not isinstance(gene, str):
            raise ReleaseError(f"row without an ORF and a gene name: {cells[:4]!r}")
        if tagging_type not in TAGGING_TYPES:
            raise ReleaseError(f"{orf}: tagging type {tagging_type!r}")
        rows.append(
            ReleaseRow(
                orf=orf,
                gene=gene,
                tagging_type=tagging_type,
                intensities={
                    lib.key: _intensity(
                        cells[column[lib.intensity_column]], lib.intensity_column, orf
                    )
                    for lib in LIBRARIES
                },
                vc_vn_intensity=_intensity(
                    cells[column[VC_VN_INTENSITY]], VC_VN_INTENSITY, orf
                ),
                localizations={
                    name: str(cells[column[name]]) for name in LOCALIZATION_COLUMNS
                },
            )
        )
    return rows


def read_release(path: str | Path) -> list[ReleaseRow]:
    """Read Table S1 (cached cell values; an error cell arrives as ``#N/A``)."""
    import openpyxl

    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    legend = list(workbook[LEGEND_SHEET].iter_rows(values_only=True))
    data = list(workbook[DATA_SHEET].iter_rows(values_only=True))
    workbook.close()
    return parse_release(legend, data)


def check_release(rows: list[ReleaseRow]) -> None:
    """The pinned release's strain, tagging-type and per-column cell counts."""
    if len(rows) != N_STRAINS:
        raise ReleaseError(f"{len(rows)} strain rows, not {N_STRAINS}")
    types = Counter(row.tagging_type for row in rows)
    if dict(types) != N_TAGGING_TYPE:
        raise ReleaseError(f"tagging types {dict(types)}, not {N_TAGGING_TYPE}")
    for lib in LIBRARIES:
        cells = [row.intensities[lib.key] for row in rows]
        counts = (
            sum(cell is not None for cell in cells),
            sum(cell == 0 for cell in cells),
            sum(cell is None for cell in cells),
        )
        expected = (lib.n_numeric, lib.n_zero, lib.n_not_available)
        if counts != expected:
            raise ReleaseError(
                f"{lib.intensity_column!r}: (numeric, zero, #N/A) = {counts}, "
                f"not {expected}"
            )
        if any(cell is not None and cell < 0 for cell in cells):
            raise ReleaseError(f"{lib.intensity_column!r}: a negative score")
    vc_vn = sum(row.vc_vn_intensity is not None for row in rows)
    if vc_vn != N_VC_VN_NUMERIC:
        raise ReleaseError(f"{vc_vn} numeric split-Venus cells, not {N_VC_VN_NUMERIC}")


def stored_orf(released: str) -> str:
    """The release's ORF cell as stored: upper-cased (``YNL055c`` -> ``YNL055C``)."""
    return released.upper()


# --------------------------------------------------------------------------- #
# Strain backgrounds and the reference genome
# --------------------------------------------------------------------------- #
ACCEPTOR_BACKGROUND = "BY4741"
SWAPPED_BACKGROUND = "BY4741 SWAT-GFP x yMS2085 donor, MATalpha haploid progeny"
_ALLELE_NOTE = (
    "the paper names BY4741 and cites Brachmann 1998 for it; the allele list is the "
    "literature-standard BY4741 genotype, not restated by the paper"
)
_SWAPPED_ALLELE_NOTE = (
    "the swapped libraries are haploid progeny of an SGA cross between a BY4741 "
    "SWAT-GFP strain and a donor built on an SGA query strain; the paper prints no "
    "genotype for the progeny, so no allele is asserted"
)


def acceptor_background() -> EukaryoticStrainBackground:
    """BY4741, the master strain the acceptor modules were transformed into."""
    genotype = STANDARD_BY_GENOTYPES[ACCEPTOR_BACKGROUND]
    return EukaryoticStrainBackground(
        name=ACCEPTOR_BACKGROUND,
        reference_strain="S288C",
        assembly_set=SGD_S288C_R64,
        parents=list(genotype.parents),
        construction=None,
        mating_type=genotype.mating_type,
        ploidy=genotype.ploidy,
        alleles=[
            standard_allele(
                name, zygosity, resolve_with=BRACHMANN_1998, note=_ALLELE_NOTE
            )
            for name, zygosity in genotype.alleles.items()
        ],
        provenance=[MASTER_STRAIN],
    )


def swapped_background() -> EukaryoticStrainBackground:
    """The MATalpha haploid progeny of the SGA cross that carried out a tag swap.

    The paper gives the cross, the donor strain's ``can1`` locus and the mating type
    selected, and no genotype for the progeny: ``alleles`` is empty and
    ``genotype_statement`` holds the one locus the source writes out.
    """
    return EukaryoticStrainBackground(
        name=SWAPPED_BACKGROUND,
        reference_strain="S288C",
        assembly_set=SGD_S288C_R64,
        parents=[ACCEPTOR_BACKGROUND, DONOR_STRAIN.value],
        construction="SGA cross of a BY4741 SWAT-GFP strain with a donor strain "
        "(SGA query background, donor plasmid, galactose-induced I-SceI), MATalpha "
        "haploid selection, then the I-SceI induced tag swap; " + _SWAPPED_ALLELE_NOTE,
        genotype_statement="can1Δ::GAL1pr-SceI::STE2pr-SpHIS5",
        mating_type=MAT_ALPHA_SELECTION.value,
        ploidy="haploid",
        alleles=[],
        provenance=[
            SGA_CROSS,
            DONOR_BACKGROUND,
            DONOR_STRAIN,
            MAT_ALPHA_SELECTION,
            TAG_SWAP,
        ],
    )


def reference_genome(lib: Library) -> StrainReferenceGenome:
    """S288C R64 with the library's background."""
    background = swapped_background() if lib.swapped else acceptor_background()
    return StrainReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=background.name,
        ploidy="haploid",
        background=background,
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


# --------------------------------------------------------------------------- #
# Record parts
# --------------------------------------------------------------------------- #
SWAT_SD = restated(SD, SCREEN_DEFERRAL, BREKER_SD, BREKER_OVERNIGHT)


def environment() -> Environment:
    """Logarithmic growth in SD at 30 C, by the paper's deferral to Breker 2013."""
    return Environment(
        media=SWAT_SD,
        temperature=Temperature(value=BREKER_OVERNIGHT.value),
        growth_phase=BREKER_LOG_PHASE.value,
    )


def genotype(row: ReleaseRow, lib: Library) -> Genotype:
    """The strain's tagged allele, named as the release names it (no genome consulted)."""
    return Genotype(
        perturbations=[
            MarkedAllelePerturbation(
                systematic_gene_name=stored_orf(row.orf),
                perturbed_gene_name=row.gene,
                gene_namespace=SGD_S288C_NAMESPACE,
                cassette=lib.cassette,
                insertion_site=row.tagging_type,
                tag=lib.tags[row.tagging_type],
                terminus=N_TERMINUS.value,
                allele_effect="not_stated",
                collection=lib.collections[row.tagging_type],
            )
        ]
    )


def phenotype(orf: str, score: float, lib: Library) -> ProteinAbundancePhenotype:
    """The strain's released score for its one tagged protein, imaged once."""
    return ProteinAbundancePhenotype(
        protein_abundance={orf: score},
        n_replicates={orf: IMAGED_ONCE.value},
        measurement_type=lib.measurement_type,
        provenance_gaps=[
            ProvenanceGap(
                field="protein_abundance_se",
                reason=ProvenanceGapReason.not_applicable_single_measurement,
                note="one acquisition per strain; the score is the median over the "
                "recognized cells (at least 30) and no dispersion is released",
            )
        ],
    )


def reference(
    orf: str, lib: Library, dataset_name: str
) -> ProteinAbundanceExperimentReference:
    """The strain not expressing the fluorophore: score 0 by construction."""
    return ProteinAbundanceExperimentReference(
        dataset_name=dataset_name,
        genome_reference=reference_genome(lib),
        environment_reference=environment(),
        phenotype_reference=ProteinAbundancePhenotype(
            protein_abundance={orf: BASELINE_SUBTRACTION.value},
            n_replicates={orf: 1},
            measurement_type=lib.measurement_type,
            provenance_gaps=[
                ProvenanceGap(
                    field="protein_abundance_se",
                    reason=ProvenanceGapReason.not_released_by_primary,
                    note="the plate autofluorescence baseline was subtracted and is "
                    "not released, nor is the number of non-expressing strains per "
                    "plate; n_replicates is the conservative lower end",
                )
            ],
        ),
    )


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirrors and the build tree live under it)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/weillGenomewideSWApTagYeast2018a``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def load_manifest(data_root: str | None = None) -> Manifest:
    """Read the raw mirror's ``manifest.json``."""
    path = raw_mirror_dir(data_root) / "manifest.json"
    if not path.exists():
        raise RuntimeError(f"raw mirror manifest missing: {path}")
    return Manifest.model_validate_json(path.read_text())


def manifest_sha256(manifest: Manifest, relpath: str) -> str:
    """The recorded sha256 of one mirror file."""
    for record in manifest.files:
        if record.path == relpath:
            return record.sha256
    raise KeyError(f"{relpath} is not in the raw-mirror manifest")


# --------------------------------------------------------------------------- #
# Ledger
# --------------------------------------------------------------------------- #
class HeldOut(BaseModel):
    """Cells Table S1 releases that no dataset class of this module stores."""

    what: str
    n_cells: int
    reason: str


class ReleaseAccounting(BaseModel):
    """Released cells of one library's column against the records stored for it."""

    dataset: str
    intensity_column: str
    strain_rows: int
    numeric_cells: int
    zero_cells: int
    not_available_cells: int
    stored_records: int
    upper_cased_orfs: list[str]
    table_cells_not_stored: list[HeldOut]


def held_out(rows: list[ReleaseRow]) -> list[HeldOut]:
    """What the table releases beyond the three stored intensity columns."""
    out = [
        HeldOut(
            what=VC_VN_INTENSITY,
            n_cells=sum(row.vc_vn_intensity is not None for row in rows),
            reason="split-Venus complementation signal of a diploid mated with a "
            "cytosolic VN strain: it reports N' topology together with abundance, "
            "and the schema has no phenotype for it",
        )
    ]
    for name in LOCALIZATION_COLUMNS:
        out.append(
            HeldOut(
                what=name,
                n_cells=sum(row.localizations[name] != NOT_AVAILABLE for row in rows),
                reason="manual categorical localization call; the schema has no "
                "subcellular-localization phenotype",
            )
        )
    return out


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
class _SwatLibraryDataset(ExperimentDataset):
    """One library's column of Table S1: env x tagged strain -> the released score."""

    organism = Organism.scerevisiae
    LIBRARY: ClassVar[Library]

    def __init__(
        self,
        root: str,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset (no genome: every strain is stored as released)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProteinAbundanceExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProteinAbundanceExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """Supplementary Table 1 under its mirror file name."""
        return [TABLE_S1_FILENAME]

    def download(self) -> None:
        """Link Table S1 into ``raw/`` after verifying it against its pin.

        The pin is canonical; the manifest is the retrieval record and must carry the
        same digest, else ``ManifestPinMismatchError`` names both.
        """
        data_root = _data_root()
        manifest = load_manifest(data_root)
        check_manifest_pin(
            TABLE_S1_RAW_REL,
            manifest_sha256(manifest, TABLE_S1_RAW_REL),
            TABLE_S1_SHA256,
        )
        src = raw_mirror_dir(data_root) / TABLE_S1_RAW_REL
        if not src.exists():
            raise RuntimeError(f"required raw artifact missing from mirror: {src}")
        os.makedirs(self.raw_dir, exist_ok=True)
        link_verified(src, osp.join(self.raw_dir, TABLE_S1_FILENAME), TABLE_S1_SHA256)
        log.info("Weill 2018 Table S1 linked into %s (sha256 verified)", self.raw_dir)

    # ---- the file boundary (tests stub this) -------------------------------------- #
    def _read_release(self) -> list[ReleaseRow]:
        return read_release(osp.join(self.raw_dir, TABLE_S1_FILENAME))

    # ---- build -------------------------------------------------------------------- #
    @post_process
    def process(self) -> None:
        """One record per numeric cell of the library's intensity column; LMDB + ledger."""
        verify_raw_files(self.raw_dir, {TABLE_S1_FILENAME: TABLE_S1_SHA256})
        lib = self.LIBRARY
        rows = self._read_release()
        check_release(rows)
        stored = [stored_orf(row.orf) for row in rows]
        if len(set(stored)) != len(stored):
            raise RuntimeError("two released ORFs coincide once upper-cased")
        publication = Publication(
            pubmed_id=PMID,
            pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{PMID}/",
            doi=DOI,
            doi_url=f"https://doi.org/{DOI}",
        )
        shared_environment = environment()

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for row in tqdm(rows, desc=f"weill2018 {lib.key}"):
                score = row.intensities[lib.key]
                if score is None:
                    continue
                orf = stored_orf(row.orf)
                experiment = ProteinAbundanceExperiment(
                    dataset_name=self.name,
                    genotype=genotype(row, lib),
                    environment=shared_environment,
                    phenotype=phenotype(orf, score, lib),
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(
                        experiment, reference(orf, lib, self.name), publication, itxn
                    ),
                )
                idx += 1
        env.close()
        interned_env.close()

        accounting = self._accounting(rows, idx)
        with open(osp.join(self.preprocess_dir, ACCOUNTING_FILENAME), "w") as handle:
            handle.write(accounting.model_dump_json(indent=2))
        log.info(
            "Weill2018 %s: wrote %d records from %d strain rows",
            lib.key,
            idx,
            len(rows),
        )

    def _accounting(self, rows: list[ReleaseRow], stored: int) -> ReleaseAccounting:
        """Every numeric cell of the column is a record; every ``#N/A`` cell is none."""
        cells = [row.intensities[self.LIBRARY.key] for row in rows]
        accounting = ReleaseAccounting(
            dataset=self.name,
            intensity_column=self.LIBRARY.intensity_column,
            strain_rows=len(rows),
            numeric_cells=sum(cell is not None for cell in cells),
            zero_cells=sum(cell == 0 for cell in cells),
            not_available_cells=sum(cell is None for cell in cells),
            stored_records=stored,
            upper_cased_orfs=[
                row.orf for row in rows if stored_orf(row.orf) != row.orf
            ],
            table_cells_not_stored=held_out(rows),
        )
        if accounting.numeric_cells != stored:
            raise RuntimeError(
                f"{accounting.numeric_cells} numeric cells but {stored} records"
            )
        return accounting

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


@register_dataset
class ProteinAbundanceNop1prGfpWeill2018Dataset(_SwatLibraryDataset):
    """N' SWAT acceptor library (NOP1pr-GFP): median GFP score per tagged strain."""

    organism = Organism.scerevisiae
    LIBRARY = NOP1PR_GFP

    def __init__(
        self,
        root: str = "data/torchcell/protein_abundance_nop1pr_gfp_weill2018",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the NOP1pr-GFP library dataset."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)


@register_dataset
class ProteinAbundanceNativeprGfpWeill2018Dataset(_SwatLibraryDataset):
    """Seamless NATIVEpr-GFP library: median GFP score per tagged strain."""

    organism = Organism.scerevisiae
    LIBRARY = NATIVEPR_GFP

    def __init__(
        self,
        root: str = "data/torchcell/protein_abundance_nativepr_gfp_weill2018",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the NATIVEpr-GFP library dataset."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)


@register_dataset
class ProteinAbundanceTef2prMcherryWeill2018Dataset(_SwatLibraryDataset):
    """TEF2pr-mCherry library: median mCherry score per tagged strain."""

    organism = Organism.scerevisiae
    LIBRARY = TEF2PR_MCHERRY

    def __init__(
        self,
        root: str = "data/torchcell/protein_abundance_tef2pr_mcherry_weill2018",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the TEF2pr-mCherry library dataset."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)


DATASET_CLASSES: tuple[type[_SwatLibraryDataset], ...] = (
    ProteinAbundanceNop1prGfpWeill2018Dataset,
    ProteinAbundanceNativeprGfpWeill2018Dataset,
    ProteinAbundanceTef2prMcherryWeill2018Dataset,
)


def main() -> None:
    """Build/load the three datasets for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    for cls in DATASET_CLASSES:
        root = osp.join(
            data_root,
            "data/torchcell",
            f"protein_abundance_{cls.LIBRARY.key}_weill2018",
        )
        dataset = cls(root=root)
        print(f"{cls.__name__}: len = {len(dataset)}")
        print(dataset[0])


if __name__ == "__main__":
    main()
