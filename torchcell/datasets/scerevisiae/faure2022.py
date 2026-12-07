# torchcell/datasets/scerevisiae/faure2022
# [[torchcell.datasets.scerevisiae.faure2022]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/faure2022
# Test file: tests/torchcell/datasets/scerevisiae/test_faure2022.py
"""Faure 2022 doubledeepPCA: binding and abundance fitness of protein-domain variants (#1457).

One record is ONE released row of Supplementary Table 6: one amino-acid variant of a
human protein domain (the GRB2 C-terminal SH3 domain or the third PDZ domain of
PSD95), expressed in BY4742 from a URA3 plasmid as a fusion to a fragment of
methotrexate-resistant DHFR, and its DiMSum fitness in one of the two growth
selections, BindingPCA or AbundancePCA. The variant is the genotype
(``GeneAdditionPerturbation``, whose ``variant`` holds the released ``aa_seq``
verbatim) and the fitness is the phenotype (``ProteinFragmentComplementationPhenotype``).

RELEASE, and what this loader consumes
--------------------------------------
``si/si9.xlsx`` (41586_2022_4586_MOESM9_ESM.xlsx, sha256 ``b5b244fb...``), sheet
``TableS6``, nine columns: ``protein``, ``pca_type``, ``aa_seq``, ``Nham_aa``, ``WT``,
``fitness``, ``sigma``, ``growthrate``, ``growthrate_sigma``. MEASURED on the file:

- 607,571 rows. No (``protein``, ``pca_type``, ``aa_seq``) occurs twice.
- GRB2-SH3: 33,442 Binding and 63,367 Abundance rows. PSD95-PDZ3: 8,252 Binding and
  6,977 Abundance rows. Those 112,038 rows are the yeast experiments and every one is
  stored, the five wild-type rows (``WT`` = TRUE, ``Nham_aa`` = 0) included.
- GB1: 495,533 Binding rows, HELD OUT (below).
- ``Nham_aa`` equals the Hamming distance of ``aa_seq`` from the wild-type row of the
  same (``protein``, ``pca_type``) on all 607,571 rows, and ``WT`` is TRUE exactly
  where ``Nham_aa`` is 0. ``Nham_aa`` is stored (``variant_hamming_distance``); ``WT``
  carries nothing ``Nham_aa`` does not.
- ``fitness`` and ``sigma`` are numbers on every row; ``growthrate`` and
  ``growthrate_sigma`` are numbers on every yeast row and ``NA`` on every GB1 row.

HELD OUT: the 495,533 GB1 rows
------------------------------
The GB1 rows are not a yeast experiment. The Supplementary Methods say so: the
pre-processed GB1 data were taken from a previous study's supplement, read counts
from an in vitro selection of GB1 variants binding IgG, and the main text calls them
previously published in vitro mutagenesis data. A record needs a host with a
sequence and an annotation; an in vitro selection has no host, so these rows cannot
be written as genotype x environment to phenotype records of any organism. They are
counted (``EXPECTED_HELD_OUT_ROWS``), named by the rule that excludes them
(``protein`` == ``GB1``, the one protein the source says it did not assay in yeast),
and left for the owner. The loader refuses any protein name it does not know, so
nothing is held out silently.

NOT loaded
----------
``si/si10.xlsx`` (Table S7, 3,691 rows): free energies of folding and binding INFERRED
by fitting a thermodynamic model (MoCHI) to the Table S6 fitness values. They are
model parameters, not measurements, and a later admission would need its own leaf.

GENOTYPE
--------
The library member is the domain variant fused to the C-terminus of the DHFR3
fragment. ``systematic_gene_name`` is the release's ``protein`` value and ``variant``
is the release's ``aa_seq``, both verbatim (the trailing ``*`` is the release's own
stop character). ``construct_name`` is the wild-type assay plasmid the library was
cloned into the backbone of (pGJJ034, pGJJ046, pGJJ072, pGJJ068). The same plasmid
carries the second DHFR fragment: fused to the ligand in BindingPCA (GAB2 residues
498 to 530; full-length CRIPT), free and driven by the GPD promoter in AbundancePCA.
That constant partner is named on the phenotype (``interactor_b``) and in
``SOURCED_VALUES`` rather than repeated as a second perturbation on 112,038 records.
No plasmid sequence is deposited, so ``placement`` is a typed gap.

PHENOTYPE
---------
``pca_score`` is ``fitness`` and ``pca_score_uncertainty`` is ``sigma``, which the
workbook's README names "Fitness standard error" (``UncertaintyType.standard_error``).
``growth_rate`` and its error are ``growthrate`` and ``growthrate_sigma``, per hour.
``score_scale`` is ``log_enrichment_relative_to_wild_type``: the leaf is shared with
scores released as generations relative to the wild type (Diss and Lehner 2018), so the
scale is stated, never implied by a field name. ``interactor_a`` is the release's
``protein``. ``input_count`` and ``output_count`` are typed gaps: Table S6 carries the
merged estimate and no read count.
``n_samples`` and ``sample_unit`` are typed gaps: every assay was run in biological
triplicate, but DiMSum merges the replicates a variant was observed in and the
release carries no per-variant replicate count, so stating 3 on every record would
be a guess. The standard error needs no ``n`` to be read.

REFERENCE
---------
The fitness is normalised to the wild-type sequence of the same library, so the
reference phenotype of a record is the released wild-type row of its own
(``protein``, ``pca_type``), in the same competition medium. The wild-type row is
also a stored record.

ENVIRONMENT
-----------
The competition medium: SC without uracil, methionine and adenine, 200 ug/mL
methotrexate, 2% DMSO. The source's recipe is a complete supplement mixture drop-out;
the shared ``SC`` object with the three dropouts is used, as ``SC_URA`` is elsewhere,
and the verbatim recipe is in ``SOURCED_VALUES``. The source states 30 C only for the
input cycle the competition was inoculated from (cells "resuspended in the pre-warmed
output media") and never states the competition cycle's temperature, so
``temperature`` is a typed gap (``ProvenanceGap(field='temperature')``), not an
inferred 30 C; the input-cycle sentence is kept as a sourced value. The agitation
("constant agitation at 200 rpm") is likewise stated only for the input cycle, so
``aerobicity`` is a typed gap too, never a guessed ``aerobic`` (#1045). The competition length is released only as a
range, so ``duration_generations`` is left unset.
"""

from __future__ import annotations

import logging
import os
import os.path as osp
import pickle
import shutil
import zipfile
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import lmdb
import openpyxl
from pydantic import BaseModel, ConfigDict
from tqdm import tqdm

from torchcell.data import ExperimentDataset, Organism, post_process, verify_raw_files
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import SC, dropout
from torchcell.datamodels.schema import (
    Concentration,
    ConcentrationUnit,
    DoseBasis,
    Environment,
    Experiment,
    ExperimentReference,
    GeneAdditionPerturbation,
    Genotype,
    Localization,
    Media,
    ProteinFragmentComplementationAssay,
    ProteinFragmentComplementationExperiment,
    ProteinFragmentComplementationExperimentReference,
    ProteinFragmentComplementationPhenotype,
    ProteinFragmentComplementationScoreScale,
    Publication,
    ReferenceGenome,
    SmallMoleculePerturbation,
    Solvent,
    UncertaintyType,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import sha256_file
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

CITATION_KEY = "faureMappingEnergeticAllosteric2022"
PAPER_DOI = "10.1038/s41586-022-04586-4"
PAPER_TITLE = (
    "Mapping the energetic and allosteric landscapes of protein binding domains"
)
DATASET_ROOT_REL = "data/torchcell/protein_fragment_complementation_faure2022"

#: Supplementary Table 6 (41586_2022_4586_MOESM9_ESM.xlsx), the one file consumed.
TABLE_S6_NAME = "si9.xlsx"
TABLE_S6_REL = f"si/{TABLE_S6_NAME}"
TABLE_S6_SHA256 = "b5b244fb88661fb7cf1ea32080ebaf8e483169ab3537d26d1d0c583ab885f36f"
TABLE_S6_SHEET = "TableS6"
TABLE_S6_README_SHEET = "README"
TABLE_S6_COLUMNS = (
    "protein",
    "pca_type",
    "aa_seq",
    "Nham_aa",
    "WT",
    "fitness",
    "sigma",
    "growthrate",
    "growthrate_sigma",
)
RAW_FILES: dict[str, str] = {TABLE_S6_NAME: TABLE_S6_SHA256}

#: Text artifacts of the library mirror the quotes are read from.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "be7fbff05a34e8c0b6ae27934d5d1b5fd4cf0ce8aa4d84787eb0ccdbf616bf4a"
METHODS_DOCX = "si/si1.docx"
METHODS_DOCX_SHA256 = "2146fdb27d824293f4dc5f902d4f142153699ecf5fa378ad16ea812016604f53"

#: Released rows of Table S6, the rows stored, and the rows held out, counted on the file.
EXPECTED_ROWS = 607571
EXPECTED_RECORDS = 112038
EXPECTED_HELD_OUT_ROWS = 495533
EXPECTED_BY_LIBRARY: dict[tuple[str, str], int] = {
    ("GRB2-SH3", "Binding"): 33442,
    ("GRB2-SH3", "Abundance"): 63367,
    ("PSD95-PDZ3", "Binding"): 8252,
    ("PSD95-PDZ3", "Abundance"): 6977,
}

#: The one protein of Table S6 the source did not assay in yeast (see the module doc).
HELD_OUT_PROTEINS = frozenset({"GB1"})
RELEASED_ABSENT_CELL = "NA"

STRAIN = "BY4742"
REPORTER_ENZYME = "DHFR"
SOURCE_ORGANISM = "Homo sapiens"
LOCALIZATION = Localization.episomal_replicon
REPLICON_STATEMENT = (
    "URA3 cassette plasmid for yeast auxotrophic selection during the selection assays"
)
INPUT_CYCLE_TEMPERATURE_C = 30.0
METHOTREXATE_UG_PER_ML = 200.0
DMSO_PERCENT = 2.0
SCORE_UNITS = (
    "DiMSum fitness: natural logarithm of the variant's Output/Input read-frequency "
    "ratio normalised to the wild-type sequence, merged over replicates by weighted "
    "averaging (0 = wild type)"
)
GROWTH_RATE_UNITS = "per hour"
SCORE_SCALE = (
    ProteinFragmentComplementationScoreScale.log_enrichment_relative_to_wild_type
)

ASSAYS: dict[str, ProteinFragmentComplementationAssay] = {
    "Binding": ProteinFragmentComplementationAssay.binding_pca,
    "Abundance": ProteinFragmentComplementationAssay.abundance_pca,
}


class Library(BaseModel):
    """One (protein, pca_type) library of the release and the constants it implies."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    protein: str
    pca_type: str
    construct_name: str
    interactor_b: str | None


LIBRARIES: dict[tuple[str, str], Library] = {
    (lib.protein, lib.pca_type): lib
    for lib in (
        Library(
            protein="GRB2-SH3",
            pca_type="Binding",
            construct_name="pGJJ034",
            interactor_b="GAB2",
        ),
        Library(
            protein="GRB2-SH3",
            pca_type="Abundance",
            construct_name="pGJJ046",
            interactor_b=None,
        ),
        Library(
            protein="PSD95-PDZ3",
            pca_type="Binding",
            construct_name="pGJJ072",
            interactor_b="CRIPT",
        ),
        Library(
            protein="PSD95-PDZ3",
            pca_type="Abundance",
            construct_name="pGJJ068",
            interactor_b=None,
        ),
    )
}

_PAPER = Provenance(
    source_uri=PAPER_MD,
    citation_key=CITATION_KEY,
    sha256=PAPER_MD_SHA256,
    method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
)
_METHODS = Provenance(
    source_uri=METHODS_DOCX,
    citation_key=CITATION_KEY,
    sha256=METHODS_DOCX_SHA256,
    method="paragraph text of word/document.xml (the w:t runs of each w:p "
    "concatenated); the Supplementary Methods",
)
_README = Provenance(
    source_uri=TABLE_S6_REL,
    citation_key=CITATION_KEY,
    sha256=TABLE_S6_SHA256,
    method="cell text of the README sheet of the Table S6 workbook, read with "
    "openpyxl (read_only)",
    page="sheet README",
)

#: Every schema value this loader hardcodes, each with the verbatim quote behind it.
SOURCED_VALUES: dict[str, SourcedValue] = {
    "strain": SourcedValue(
        value=STRAIN,
        provenance=_PAPER,
        quote="Saccharomyces cerevisiae BY4742 (MATα his3Δ1 leu2Δ0 lys2Δ0 ura3Δ0)",
        note="Reporting Summary, cell line source; the Supplementary Methods grow "
        "three independent pre-cultures of BY4742 for every assay",
    ),
    "media": SourcedValue(
        value="SC -URA/MET/ADE",
        provenance=_METHODS,
        quote="SC -URA/MET/ADE: 6.7 g/L Yeast Nitrogen base without amino acid, 20 "
        "g/L glucose, 0.74 g/L complete supplement mixture drop-out without uracil, "
        "adenine and methionine. Filter sterilised.",
        note="stored as the shared SC object with uracil, methionine and adenine "
        "dropped; the source's supplement is a commercial complete supplement mixture",
    ),
    "competition_medium": SourcedValue(
        value=f"methotrexate {METHOTREXATE_UG_PER_ML:g} ug/mL, DMSO {DMSO_PERCENT:g}%",
        provenance=_METHODS,
        quote="Competition medium: SC –URA/MET/ADE + 200 ug/mL methotrexate "
        "(BioShop Canada Inc., Canada), 2% DMSO.",
        note="the selection every record was measured under",
    ),
    "input_cycle_temperature": SourcedValue(
        value=INPUT_CYCLE_TEMPERATURE_C,
        provenance=_METHODS,
        quote="Cells were grown for 4 generations at 30ºC under constant "
        "agitation at 200 rpm.",
        note="the input cycle, NOT the competition the fitness is measured in; the "
        "competition cycle's temperature is never stated, so Environment.temperature "
        "is a typed gap",
    ),
    "competition_duration": SourcedValue(
        value="~5-5.2 generations",
        provenance=_METHODS,
        quote="After ~5-5.2 generations of competition cycle, each output replicate "
        "culture was splitted into two and harvested",
        note="a range, so Environment.duration_generations is left unset",
    ),
    "reporter": SourcedValue(
        value=REPORTER_ENZYME,
        provenance=_METHODS,
        quote="two halves of the murine methotrexate-resistant DHFR (DHFR1,2 and "
        "DHFR3)",
        note="the split reporter; both fragments sit on the assay plasmid",
    ),
    "replicon": SourcedValue(
        value=REPLICON_STATEMENT,
        provenance=_METHODS,
        quote=REPLICON_STATEMENT,
        note="the source's words for the assay plasmid; its origin of replication "
        "is not stated",
    ),
    "binding_assay": SourcedValue(
        value=ProteinFragmentComplementationAssay.binding_pca.value,
        provenance=_PAPER,
        quote="the binding between two proteins is quantified by fusing them to "
        "different fragments of a reporter enzyme, dihydrofolate reductase (DHFR)",
    ),
    "abundance_assay": SourcedValue(
        value=ProteinFragmentComplementationAssay.abundance_pca.value,
        provenance=_PAPER,
        quote="only one protein is expressed and fused to a DHFR fragment with the "
        "other DHFR fragment being highly expressed",
    ),
    "construct_GRB2-SH3_Abundance": SourcedValue(
        value="pGJJ046",
        provenance=_METHODS,
        quote="To construct the GRB2-SH3 AbundancePCA plasmid (pGJJ046) the 56 amino "
        "acid long SH3 domain of GRB2 (UniProt P62993, from amino acid 159 to 224 of "
        "the human protein GRB2) was fused to the C-terminus of the DHFR3 fragment "
        "of the AbundancePCA plasmid (pGJJ045).",
        note="also the source organism of the domain",
    ),
    "construct_GRB2-SH3_Binding": SourcedValue(
        value="pGJJ034",
        provenance=_METHODS,
        quote="the final wild-type GRB2-SH3 BindingPCA plasmid pGJJ034 (with both "
        "GRB2-SH3 and GAB2 linear peptide fused to both fragments of DHFR)",
        note="binding partner GAB2",
    ),
    "construct_PSD95-PDZ3_Abundance": SourcedValue(
        value="pGJJ068",
        provenance=_METHODS,
        quote="To construct the PSD95-PDZ3 AbundancePCA plasmid (pGJJ068) the "
        "sequence of the third PDZ domain of PSD95 (UniProt P78352, from amino acid "
        "354 to 437 of the human DLG4 gene) was fused to the C-terminus of the DHFR3 "
        "fragment of the AbundancePCA plasmid (pGJJ045).",
        note="also the source organism of the domain",
    ),
    "construct_PSD95-PDZ3_Binding": SourcedValue(
        value="pGJJ072",
        provenance=_METHODS,
        quote="obtaining the final wild-type PSD95-PDZ3 BindingPCA plasmid pGJJ072",
        note="binding partner CRIPT: the entire human gene CRIPT was fused to the "
        "DHFR1,2 half of the BindingPCA plasmid pGJJ001",
    ),
    "score_units": SourcedValue(
        value=SCORE_UNITS,
        provenance=_METHODS,
        quote="DiMSum calculates fitness scores for each variant i in replicate r as "
        "the natural logarithm of the enrichment score normalised to the wild-type "
        "or reference variant (wt):",
    ),
    "score_scale": SourcedValue(
        value=SCORE_SCALE.value,
        provenance=_METHODS,
        quote="DiMSum calculates fitness scores for each variant i in replicate r as "
        "the natural logarithm of the enrichment score normalised to the wild-type "
        "or reference variant (wt):",
        note="a difference of natural-log enrichments, so the wild type reads 0; the "
        "enrichment score is defined one sentence earlier as 'the ratio between its "
        "frequency before and after selection'",
    ),
    "score_is_growth": SourcedValue(
        value="linear in the growth rate",
        provenance=_METHODS,
        quote="Growth rates and fitness scores can therefore be seen to be related "
        "by a simple linear transformation:",
        note="why the score shares a leaf with a generations-relative-to-wild-type "
        "score (Diss and Lehner 2018): both read the variant's growth in the DHFR "
        "selection from input and output frequencies, on different scales",
    ),
    "read_counts": SourcedValue(
        value="not released in Table S6",
        provenance=_METHODS,
        quote="Supplementary Table 6 contains DiMSum fitness estimates and "
        "associated errors for all experiments",
        note="the table carries the merged estimate and its error, no Input or "
        "Output read count, so input_count and output_count are typed gaps",
    ),
    "replicate_merge": SourcedValue(
        value="weighted average over replicates",
        provenance=_METHODS,
        quote="Final DiMSum fitness and error estimates for all variants are "
        "obtained by merging between replicates using weighted averaging.",
        note="why one row is one estimate and no per-variant replicate count exists",
    ),
    "replicate_design": SourcedValue(
        value=3,
        provenance=_PAPER,
        quote="All experiments were performed in biological triplicate",
        note="the design, not a per-variant count: n_samples stays a typed gap",
    ),
    "growth_rate_units": SourcedValue(
        value=GROWTH_RATE_UNITS,
        provenance=_METHODS,
        quote="∆T is the time difference (in hours) between measurements",
    ),
    "fitness_uncertainty_type": SourcedValue(
        value=UncertaintyType.standard_error.value,
        provenance=_README,
        quote="Fitness standard error",
        note="README description of column sigma",
    ),
    "growth_rate_uncertainty_type": SourcedValue(
        value=UncertaintyType.standard_error.value,
        provenance=_README,
        quote="Inferred growth rate standard error",
        note="README description of column growthrate_sigma",
    ),
    "held_out_gb1": SourcedValue(
        value="GB1 rows are a re-analysis of a previous in vitro study",
        provenance=_METHODS,
        quote="The pre-processed DMS data for GB1 were obtained from the "
        "supplementary information of a previous study19 "
        "(github.com/jotwin/ProteinGthermo).",
        note="the rule that holds out the 495,533 GB1 rows",
    ),
    "held_out_gb1_in_vitro": SourcedValue(
        value="in vitro",
        provenance=_PAPER,
        # The OCR text has a no-break space (U+00A0) inside "in vitro"; the escape
        # keeps the quote verbatim against the pinned bytes.
        quote="previously published in\u00a0vitro mutagenesis data for the binding of "
        "nearly all single and double amino acid substitutions of protein G domain "
        "B1 to IgG-",
    ),
}

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def docx_paragraphs(path: str | Path) -> list[str]:
    """Paragraph texts of a ``.docx`` in order: each ``w:p``'s ``w:t`` runs joined.

    The rendering every Supplementary Methods quote is checked against, so a quote
    verifies against the pinned bytes of ``word/document.xml``.
    """
    with zipfile.ZipFile(path) as book:
        root = ElementTree.fromstring(book.read("word/document.xml"))
    return [
        "".join(run.text or "" for run in paragraph.iter(f"{_W}t"))
        for paragraph in root.iter(f"{_W}p")
    ]


class Row(BaseModel):
    """One parsed Table S6 row, typed; the released cells the loader consumes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    protein: str
    pca_type: str
    aa_seq: str
    nham_aa: int
    is_wt: bool
    fitness: float
    sigma: float
    growth_rate: float | None
    growth_rate_sigma: float | None


def _opt_float(cell: Any) -> float | None:
    """A released number, or None for the verbatim absent cell ``NA``."""
    if cell is None or cell == RELEASED_ABSENT_CELL:
        return None
    return float(cell)


def read_rows(path: str | Path) -> list[Row]:
    """Every yeast row of Table S6, typed; GB1 (in vitro) rows are held out.

    Refuses a protein name that is neither a known yeast library nor the held-out
    GB1, and refuses a header whose columns are not the pinned nine, so a shifted or
    re-exported sheet cannot pass silently. The released, held-out and returned row
    counts are each checked against their pin, so released = stored + held out holds
    on the file.
    """
    book = openpyxl.load_workbook(path, read_only=True)
    rows_iter = book[TABLE_S6_SHEET].iter_rows(values_only=True)
    header = tuple(str(c) for c in next(rows_iter)[: len(TABLE_S6_COLUMNS)])
    if header != TABLE_S6_COLUMNS:
        raise ValueError(f"Table S6 header is {header}, expected {TABLE_S6_COLUMNS}")
    out: list[Row] = []
    seen = 0
    held_out = 0
    for raw in rows_iter:
        if all(cell is None for cell in raw):
            continue
        seen += 1
        protein = str(raw[0])
        pca_type = str(raw[1])
        if protein in HELD_OUT_PROTEINS:
            held_out += 1
            continue
        if (protein, pca_type) not in LIBRARIES:
            raise ValueError(
                f"unknown library ({protein!r}, {pca_type!r}): not a known yeast "
                "library and not the held-out GB1 (the loader never drops a row "
                "silently)"
            )
        out.append(
            Row(
                protein=protein,
                pca_type=pca_type,
                aa_seq=str(raw[2]),
                nham_aa=int(raw[3]),
                is_wt=raw[4] is True,
                fitness=float(raw[5]),
                sigma=float(raw[6]),
                growth_rate=_opt_float(raw[7]),
                growth_rate_sigma=_opt_float(raw[8]),
            )
        )
    book.close()
    if seen != EXPECTED_ROWS:
        raise ValueError(f"Table S6 has {seen} rows, expected {EXPECTED_ROWS}")
    if held_out != EXPECTED_HELD_OUT_ROWS:
        raise ValueError(
            f"{held_out} GB1 rows held out, expected {EXPECTED_HELD_OUT_ROWS}"
        )
    if len(out) != EXPECTED_RECORDS:
        raise ValueError(f"{len(out)} yeast rows, expected {EXPECTED_RECORDS}")
    return out


def competition_medium() -> Media:
    """SC without uracil, methionine and adenine (the drop-out of the source recipe)."""
    return dropout(
        SC,
        "uracil",
        "methionine",
        "adenine",
        name="SC-Ura/Met/Ade (synthetic complete minus uracil, methionine and adenine)",
    )


def _temperature_gap() -> ProvenanceGap:
    """The typed absence of the competition cycle's temperature."""
    return ProvenanceGap(
        field="temperature",
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=_METHODS,
        note=(
            "30 C is stated for the input cycle ('Cells were grown for 4 generations "
            "at 30ºC under constant agitation at 200 rpm.'); the competition cycle is "
            "inoculated from it 'in the pre-warmed output media' and no temperature is "
            "stated for it in the Supplementary Methods, the main Methods or Tables "
            "S1 to S5"
        ),
    )


def _aerobicity_gap() -> ProvenanceGap:
    """The typed absence of the competition cycle's oxygen regime."""
    return ProvenanceGap(
        field="aerobicity",
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=_METHODS,
        note=(
            "'constant agitation at 200 rpm' is stated for the input cycle only; no "
            "vessel, agitation or oxygen regime is stated for the competition cycle, "
            "so 'aerobic' is not guessed"
        ),
    )


def environment() -> Environment:
    """The competition selection: SC-Ura/Met/Ade with methotrexate in DMSO.

    The competition temperature and oxygen regime are typed gaps
    (``_temperature_gap``, ``_aerobicity_gap``).
    """
    return Environment(
        media=competition_medium(),
        temperature=None,
        aerobicity=None,
        provenance_gaps=[_temperature_gap(), _aerobicity_gap()],
        perturbations=[
            SmallMoleculePerturbation(
                compound=resolved_compound("methotrexate"),
                concentration=Concentration(
                    value=METHOTREXATE_UG_PER_ML,
                    unit=ConcentrationUnit.ug_per_ml,
                    basis=DoseBasis.fixed,
                ),
                solvent=Solvent(
                    name="DMSO",
                    percent=DMSO_PERCENT,
                    compound=resolved_compound("DMSO"),
                ),
            )
        ],
    )


def _placement_gap() -> ProvenanceGap:
    """The typed absence of the assay-plasmid bytes.

    The Supplementary Methods describe the plasmids by name (pGJJ034, pGJJ046, ...)
    and by their construction, but neither the paper nor the GEO deposit (GSE184042,
    sequencing reads) releases a plasmid map, so the construct artifact is withheld.
    The released sequence is the amino-acid variant, which is stored on ``variant``.
    """
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        looked_in=_METHODS,
        note=(
            "the Supplementary Methods name the assay plasmids (pGJJ034, pGJJ046, "
            "pGJJ072, pGJJ068) and their construction but deposit no map; GSE184042 "
            "holds sequencing reads, not plasmid sequences; the released variant "
            "sequence is stored on the perturbation"
        ),
    )


def genotype(library: Library, aa_seq: str) -> Genotype:
    """The construct: the domain variant fused to a DHFR fragment on the assay plasmid."""
    return Genotype(
        perturbations=[
            GeneAdditionPerturbation(
                systematic_gene_name=library.protein,
                gene_namespace="scerevisiae_s288c_sgd_systematic",
                perturbed_gene_name=library.protein,
                source_organism=SOURCE_ORGANISM,
                is_heterologous=True,
                localization=LOCALIZATION,
                replicon_statement=REPLICON_STATEMENT,
                construct_name=library.construct_name,
                placement=None,
                provenance_gaps=[_placement_gap()],
                variant=aa_seq,
            )
        ]
    )


def _sample_gap(field: str) -> ProvenanceGap:
    """The typed absence of a per-variant replicate count / sample unit."""
    return ProvenanceGap(
        field=field,
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=_METHODS,
        note=(
            "every assay was run in biological triplicate, but DiMSum merges the "
            "replicates each variant was observed in by weighted averaging and the "
            "release carries no per-variant replicate count, so a per-record n would "
            "be a guess"
        ),
    )


def _count_gap(field: str) -> ProvenanceGap:
    """The typed absence of an Input or Output read count in the release."""
    return ProvenanceGap(
        field=field,
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=_README,
        note=(
            "Table S6 releases the DiMSum fitness merged over replicates and its "
            "error; it has no column of Input or Output read counts, and a merged "
            "estimate has no single count pair"
        ),
    )


def phenotype(row: Row, library: Library) -> ProteinFragmentComplementationPhenotype:
    """One row's released PCA fitness, with its standard errors and a gapped n."""
    growth_rate_type = (
        UncertaintyType.standard_error if row.growth_rate is not None else None
    )
    return ProteinFragmentComplementationPhenotype(
        assay=ASSAYS[row.pca_type],
        reporter_enzyme=REPORTER_ENZYME,
        interactor_a=library.protein,
        interactor_b=library.interactor_b,
        score_scale=SCORE_SCALE,
        pca_score=row.fitness,
        pca_score_uncertainty=row.sigma,
        pca_score_uncertainty_type=UncertaintyType.standard_error,
        growth_rate=row.growth_rate,
        growth_rate_uncertainty=row.growth_rate_sigma,
        growth_rate_uncertainty_type=growth_rate_type,
        variant_hamming_distance=row.nham_aa,
        score_units=SCORE_UNITS,
        growth_rate_units=GROWTH_RATE_UNITS if row.growth_rate is not None else None,
        provenance_gaps=[
            _sample_gap("n_samples"),
            _sample_gap("sample_unit"),
            _count_gap("input_count"),
            _count_gap("output_count"),
        ],
    )


@register_dataset
class ProteinFragmentComplementationFaure2022Dataset(ExperimentDataset):
    """Faure 2022 ddPCA: 112,038 binding/abundance fitness records of domain variants."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = DATASET_ROOT_REL,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset; no genome is needed (the genotype is a construct)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProteinFragmentComplementationExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProteinFragmentComplementationExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The one consumed file, Supplementary Table 6."""
        return list(RAW_FILES)

    def download(self) -> None:
        """Copy Table S6 from the raw mirror into ``raw_dir`` and verify its sha256."""
        os.makedirs(self.raw_dir, exist_ok=True)
        dest = Path(self.raw_dir) / TABLE_S6_NAME
        if dest.exists():
            return
        src = (
            Path(os.environ["DATA_ROOT"])
            / "torchcell-raw"
            / CITATION_KEY
            / TABLE_S6_REL
        )
        if not src.exists():
            raise RuntimeError(f"raw mirror file not found: {src}")
        if sha256_file(src) != TABLE_S6_SHA256:
            raise RuntimeError(f"{src} does not have the recorded sha256")
        shutil.copy2(src, dest)
        log.info("copied %s (sha256 %s)", dest, TABLE_S6_SHA256)

    @post_process
    def process(self) -> None:
        """Build one record per stored Table S6 row and write the LMDB."""
        verify_raw_files(self.raw_dir, RAW_FILES)
        rows = read_rows(Path(self.raw_dir) / TABLE_S6_NAME)
        by_library: Counter[tuple[str, str]] = Counter(
            (r.protein, r.pca_type) for r in rows
        )
        if dict(by_library) != EXPECTED_BY_LIBRARY:
            raise ValueError(
                f"stored rows by library {dict(by_library)} != {EXPECTED_BY_LIBRARY}"
            )
        wild_type = {(r.protein, r.pca_type): r for r in rows if r.is_wt}
        if len(wild_type) != len(LIBRARIES):
            raise ValueError(
                f"{len(wild_type)} wild-type rows, expected {len(LIBRARIES)}"
            )

        env = environment()
        env_dump = env.model_dump()
        publication = Publication(doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}")
        pub_dump = publication.model_dump()
        genome_reference = ReferenceGenome(
            species="Saccharomyces cerevisiae",
            strain=STRAIN,
            assembly_set=SGD_S288C_R64,
            assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
        )

        references = {
            key: phenotype(row, LIBRARIES[key]) for key, row in wild_type.items()
        }

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        lmdb_env = lmdb.open(osp.join(self.processed_dir, "lmdb"), map_size=int(1e12))
        with lmdb_env.begin(write=True) as txn:
            for index, row in enumerate(tqdm(rows, total=len(rows), desc="faure2022")):
                library = LIBRARIES[(row.protein, row.pca_type)]
                measured = phenotype(row, library)
                experiment = ProteinFragmentComplementationExperiment(
                    dataset_name=self.name,
                    genotype=genotype(library, row.aa_seq),
                    environment=env,
                    phenotype=measured,
                )
                reference = ProteinFragmentComplementationExperimentReference(
                    dataset_name=self.name,
                    genome_reference=genome_reference,
                    environment_reference=env.model_copy(),
                    phenotype_reference=references[(row.protein, row.pca_type)],
                )
                txn.put(
                    f"{index}".encode(),
                    pickle.dumps(
                        {
                            "experiment": experiment.model_dump(),
                            "reference": reference.model_dump(),
                            "publication": pub_dump,
                        }
                    ),
                )
        lmdb_env.close()
        log.info(
            "Wrote %d Faure 2022 ddPCA records to LMDB (env media %s)",
            len(rows),
            env_dump["media"]["name"],
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing happens inside ``process`` for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is inline in ``process`` for this dataset."""
        raise NotImplementedError


def main(argv: list[str] | None = None) -> int:
    """CLI: ``build`` the dev LMDB over the raw mirror."""
    import argparse

    from dotenv import load_dotenv

    load_dotenv()
    parser = argparse.ArgumentParser(
        prog="python -m torchcell.datasets.scerevisiae.faure2022"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build", help="build the dev LMDB")
    args = parser.parse_args(argv)
    data_root = os.environ["DATA_ROOT"]
    if args.command == "build":
        dataset = ProteinFragmentComplementationFaure2022Dataset(
            root=osp.join(data_root, DATASET_ROOT_REL)
        )
        print(f"len = {len(dataset)}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
