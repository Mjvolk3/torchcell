# torchcell/datasets/scerevisiae/diss2018
# [[torchcell.datasets.scerevisiae.diss2018]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/diss2018
# Test file: tests/torchcell/datasets/scerevisiae/test_diss2018.py
"""Diss and Lehner 2018 deepPCA: Fos-Jun interaction scores of single and double mutants.

"The genetic landscape of a physical interaction" (eLife 7:e32472, doi
10.7554/eLife.32472). The leucine zippers of human FOS and JUN are each fused to one
fragment of a methotrexate-resistant murine DHFR on one plasmid (pGD012) in BY4742, 32
codons of each zipper are mutated, the pooled library is grown under methotrexate, and
the plasmid is sequenced before (input) and after (output) the competition. The
released protein-protein interaction (PPI) score of a variant is computed from its
unique-UMI frequency in the two populations and scaled so the wild-type pair reads one.

TWO DATASET CLASSES, ONE PER LIBRARY THE PAPER SELECTED.

- ``PpiTransDiss2018Dataset``: the trans library (one substitution in Fos, one in Jun),
  Supplementary file 1 (``si/si1.xlsx``, sheet ``table1.txt``), 107,618 double-mutant
  rows over 607 Fos and 608 Jun single mutants.
- ``PpiCisDiss2018Dataset``: the cis library (two substitutions in Fos, wild-type
  Jun), Supplementary file 4 (``si/si4.xlsx``, sheet ``Table4.txt``), 17,467
  double-mutant rows over 218 Fos single mutants.

ONE RECORD PER RELEASED REPLICATE. Each table releases, per replicate (1, 2, 3), the
input and output unique-UMI count and the PPI score of the double mutant
(``do_i<k>``, ``do_o<k>``, ``do_ppi<k>``) and of the two single mutants the row combines
(``s1_*``, ``s2_*``). A record is one variant in one replicate competition: its score,
its two counts and ``replicate_id`` = the replicate number the column names carry. The
released across-replicate means (``s1_mppi``, ``s2_mppi``, ``do_mppi``) are not stored;
they are the arithmetic mean of the three stored values (measured: within 8e-15 on
every row of both tables).

SINGLE MUTANTS ARE STORED ONCE EACH. A single mutant is its own strain in the pool (one
substituted zipper beside the wild-type partner), and the tables print its three
replicates on every double-mutant row that contains it. ``single_mutants`` enforces
that every row prints the same nine numbers for the same single mutant (a table that
disagrees with itself stops the build) and yields each single mutant once. In the cis
table a Fos single mutant can appear as ``id1`` on some rows and ``id2`` on others; the
two roles are the same strain and must agree. Counts on the pinned bytes:

    trans  107,618 rows x 3 = 322,854 double-mutant records
           (607 + 608) single mutants x 3 = 3,645 records        -> 326,499
    cis     17,467 rows x 3 =  52,401 double-mutant records
           218 single mutants x 3 = 654 records                   ->  53,055

WHAT THE RELEASE CARRIES THAT IS NOT STORED (measured by
``experiments/database/scripts/diss2018_release_accounting.py``).

- Supplementary file 3, the restricted trans library (19,462 rows, 221 Fos and 215 Jun
  single mutants; 59,694 per-replicate scores). Every one of its rows is a row of
  Supplementary file 1 with the same 18 double-mutant and single-mutant counts and
  the same nine PPI scores, bit for bit: "all analyses for the trans library were
  repeated after filtering out all variants for which the amino acid substitutions
  require more than one nucleotide change". It is a second copy of measurements the
  trans class already holds, so it is not loaded a second time.
- The epistasis columns of all three tables: the per-replicate multiplicative and
  thermodynamic-model scores, their means, the one-sample t-test p-value, the
  permutation FDR and its SD, and the hit call. They are model outputs computed from
  the stored scores, and they are a different quantity from the measured score
  (``GeneInteractionPhenotype`` is their family). 144,547 rows x 2 models x 3
  replicates = 867,282 per-replicate epistasis scores are held out pending an owner
  decision on whether a residue-pair epistasis score enters as a gene-interaction
  record.
- The wild type and stop-codon variants: the authors excluded them before release
  ("The WT and variants containing stop codons were also excluded from downstream
  analyses"), so no table has a row for them.
- Cis variants the authors filtered before release: "all amino acid variants with more
  than two substitutions were filtered out along with amino acid substitution that
  require more than one nucleotide substitution from the WT sequence". The table's own
  title row reads "Data from the restricted cis library"; no row of the doped library
  outside that filter is released, so there is nothing further to store.
- The 14 variants re-tested one by one in a plate reader (Figure 1D, "R = 0.95 for 14
  variants chosen randomly"): no table releases their values. Supplementary file 2
  (variance explained per position by amino-acid property indices) is a model fit, not
  a per-variant measurement, and Supplementary file 5 lists primers.

THE PAPER'S PROSE AND THE FILE DIFFER BY SEVEN ROWS. The Results state "we obtained data
for 107,625 of the 369,664 possible double mutants" and "n = 108,840 mutation
combinations"; Supplementary file 1 holds 107,618 double-mutant rows and 1,215 single
mutants (108,833). The record count is taken from the file; the seven rows the prose
counts are not in any released table, so they cannot be stored.

GENOTYPE. Both zippers ride on one plasmid, so every record carries two
``GeneAdditionPerturbation`` entries, FOS and JUN, heterologous (Homo sapiens), on an
episomal replicon in BY4742. ``variant`` is the released variant id verbatim (``1aA`` =
heptad 1, register a, mutated to alanine), ``None`` for the wild-type partner of a
single mutant, and the two released ids joined by ``;`` for a cis double mutant, where
both substitutions sit in the one FOS gene. The released ``pos``, ``wt`` and ``mut``
columns restate the id (position = 7 x (heptad - 1) + register index; ``wt`` is the
zipper's wild-type residue there; ``mut`` is the id's last letter) and
``read_release`` enforces all three on every row against ``FOS_ZIPPER_WT`` and
``JUN_ZIPPER_WT``, so the id alone is the stored statement. The plasmid's sequence
is not deposited (the paper describes its construction and names it pGD012), so
``placement`` is a typed gap. No genome annotation is consulted anywhere.

REFERENCE. The reference is the wild-type Fos-Jun pair in the same replicate pool. Its
score is one by the score's own normalization ("which keeps the WT PPI score as one in
all replicates"), and the release carries no wild-type counts, so the reference
phenotype states ``interaction_score = 1.0`` for that replicate with no counts.

ENVIRONMENT. Competition medium, "SC -ura/ade/met + 200 ug/mL methotrexate, 2% DMSO",
30 C, shaken flasks. THE METHOTREXATE UNIT IS READ THROUGH THE OCR, AND FLAGGED: the
mirror's ``paper.md`` prints ``200** m**g/mL``, where the unbolded ``m`` is the PDF's
Symbol-font glyph for the micro sign. The same text prints the 0.2 micrometer filter
membrane as ``0.2** m**m``, the mating type as ``MAT**a`` and the deletions as
``his3**D**1`` (alpha and Delta in the same font), so the glyph is read as micro and
the value stored is 200 ug/mL. The quote is kept byte for byte; the reading is in the
``SourcedValue`` note for review. The paper states "2% DMSO" with no basis, stored in
the plain percent unit.

THE SCORE'S FORMULA is in Figure 1B, an image the OCR does not transcribe; the legend's
words ("a PPI score that represents the number of generation of each variant relative
to the wild-type interaction") and the Methods' background-growth correction are what
``SCORE_UNITS`` states.
"""

from __future__ import annotations

import logging
import os
import os.path as osp
import pickle
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, NamedTuple

import lmdb
import pandas as pd
from pydantic import BaseModel, ConfigDict
from tqdm import tqdm

from torchcell.data import (
    ExperimentDataset,
    Organism,
    copy_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import SC, dropout
from torchcell.datamodels.schema import (
    Concentration,
    ConcentrationUnit,
    Environment,
    Experiment,
    ExperimentReference,
    GeneAdditionPerturbation,
    Genotype,
    Localization,
    Media,
    ProteinInteractionScoreExperiment,
    ProteinInteractionScoreExperimentReference,
    ProteinInteractionScorePhenotype,
    Publication,
    ReferenceGenome,
    SmallMoleculePerturbation,
    Temperature,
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

CITATION_KEY = "dissGeneticLandscapePhysical2018"
PAPER_DOI = "10.7554/eLife.32472"
PAPER_TITLE = "The genetic landscape of a physical interaction"
TRANS_ROOT_REL = "data/torchcell/ppi_trans_diss2018"
CIS_ROOT_REL = "data/torchcell/ppi_cis_diss2018"

#: Supplementary file 1 (the full trans library) and Supplementary file 4 (the cis
#: library), as the raw mirror holds them under ``si/``.
TRANS_NAME = "si1.xlsx"
TRANS_REL = f"si/{TRANS_NAME}"
TRANS_SHA256 = "d5f722dd29dbfc72a9f7bd01b562650114ac052256e82ce41ea56fcd9549aa54"
TRANS_SHEET = "table1.txt"
CIS_NAME = "si4.xlsx"
CIS_REL = f"si/{CIS_NAME}"
CIS_SHA256 = "71bac3f22a4ec2de1427b8588ed2695729a14235245aa22d6889843bea423676"
CIS_SHEET = "Table4.txt"

#: The raw files each class reads, with the sha256 each build verifies.
TRANS_RAW_FILES: dict[str, str] = {TRANS_NAME: TRANS_SHA256}
CIS_RAW_FILES: dict[str, str] = {CIS_NAME: CIS_SHA256}

#: Shape pins of the real release, measured on the pinned bytes.
TRANS_EXPECTED_ROWS = 107618
TRANS_EXPECTED_SINGLES = 1215
CIS_EXPECTED_ROWS = 17467
CIS_EXPECTED_SINGLES = 218

REPLICATES = ("1", "2", "3")
STRAIN = "BY4742"
CONSTRUCT_NAME = "pGD012"
SOURCE_ORGANISM = "Homo sapiens"
FOS = "FOS"
JUN = "JUN"
#: The names the paper uses for the two proteins whose interaction the score reads.
INTERACTOR_A = "Fos"
INTERACTOR_B = "Jun"
MEASUREMENT_TYPE = "deeppca_dhfr_pca_ppi_score"
COUNT_UNIT = "unique UMIs"
TEMPERATURE_C = 30.0
METHOTREXATE_UG_PER_ML = 200.0
DMSO_PERCENT = 2.0
WILD_TYPE_SCORE = 1.0

#: Wild-type residue at each of the 32 mutated positions of each zipper, in released
#: position order (position 1 = heptad 1 register a ... position 32 = heptad 5 register
#: d). Read off the ``wt1`` / ``wt2`` columns of Supplementary file 1 and enforced on
#: every row of both tables.
FOS_ZIPPER_WT = "TDTLQAETDQLEDEKSALQTEIANLLKEKEKL"
JUN_ZIPPER_WT = "IARLEEKVKTLKAQNSELASTANMLREQVAQL"
ZIPPER_WT: dict[str, str] = {FOS: FOS_ZIPPER_WT, JUN: JUN_ZIPPER_WT}
_REGISTER = "abcdefg"
_VARIANT_ID = re.compile(r"([1-5])([a-g])([A-Z])")

SCORE_UNITS = (
    "deepPCA protein-protein interaction score of one replicate competition: computed "
    "from the variant's unique-UMI frequency in the output (after two cycles of growth "
    "under methotrexate) and input populations by the formula of Figure 1B, 'the "
    "number of generation of each variant relative to the wild-type interaction', then "
    "corrected for background growth so that the wild-type Fos-Jun pair reads 1 in "
    "every replicate (dimensionless; comparable within its library)"
)

#: The 38 leading columns both tables share, in order. The 16 epistasis columns that
#: follow are named differently in the two tables and are not read.
_ID_COLUMNS = ["id1", "id2", "pos1", "pos2", "wt1", "wt2", "mut1", "mut2"]
_ROLES = ("s1", "s2", "do")
_COUNT_COLUMNS = [f"{r}_{io}{k}" for r in _ROLES for io in "io" for k in REPLICATES]
_SCORE_COLUMNS = [
    c for r in _ROLES for c in (*[f"{r}_ppi{k}" for k in REPLICATES], f"{r}_mppi")
]
LEADING_COLUMNS = [*_ID_COLUMNS, *_COUNT_COLUMNS, *_SCORE_COLUMNS]
N_COLUMNS = 54

_PAPER = Provenance(
    source_uri="paper.md",
    citation_key=CITATION_KEY,
    sha256="e3e7da929aea49c71a78b8c5acf96ca120882a7e6ab56934e1d49cfe7cd20b8d",
    method="MinerU OCR of the published PDF (mirror)",
)


def _paper(value: Any, quote: str, *, note: str | None = None) -> SourcedValue:
    return SourcedValue(value=value, provenance=_PAPER, quote=quote, note=note)


#: Every schema value this loader hardcodes, each with the verbatim quote behind it.
SOURCED_VALUES: dict[str, SourcedValue] = {
    "strain": _paper(
        STRAIN,
        "All experiments were performed in BY4742 (MAT",
        note="the host of every record; the OCR breaks the sentence at the Symbol-font "
        "alpha that follows",
    ),
    "replicates": _paper(
        len(REPLICATES),
        "All experiments were performed in triplicates starting from the "
        "transformation of the variant libraries into yeast.",
        note="a replicate is an independent yeast transformation of the library "
        "carried through its own competition; the tables number them 1 to 3",
    ),
    "medium": _paper(
        "SC -ura/ade/met",
        "SC –ura/ade/met: 6.7 g/L Yeast Nitrogen base without amino acid, 20 g/L "
        "glucose, 0.74 g/L complete supplement mixture drop-out without uracile, "
        "adenine and methionine.",
        note="synthetic complete with uracil, adenine and methionine dropped out",
    ),
    "competition_medium": _paper(
        METHOTREXATE_UG_PER_ML,
        "Competition medium: SC –ura/ade/met + 200** m**g/mL methotrexate (BioShop "
        "Canada Inc., Canada), 2% DMSO.",
        note="READ THROUGH THE OCR, FLAGGED FOR REVIEW: the unbolded 'm' between the "
        "bold runs is the PDF's Symbol-font glyph for the micro sign (the same text "
        "prints the 0.2 micrometer filter membrane as '0.2** m**m' and the alpha and "
        "Delta of the genotype as 'a' and 'D'), so the dose is stored as 200 ug/mL; "
        "the same sentence states the 2% DMSO",
    ),
    "temperature": _paper(
        TEMPERATURE_C,
        "of competition medium containing methotrexate and added to 1 L of the same "
        "medium and incubated at 30˚C in 5 L flasks under constant agitation at 200 "
        "rpm.",
        note="the trans competition; a shaken flask, so the environment is aerobic",
    ),
    "cis_competition": _paper(
        TEMPERATURE_C,
        "The competition was performed in the same way as for the trans library, "
        "except for the following minor changes.",
        note="the cis competition defers to the trans one; the listed changes are "
        "culture volumes and the optical densities reached",
    ),
    "construct": _paper(
        CONSTRUCT_NAME,
        "The resulting sequence-confirmed plasmid was named pGD012.",
        note="the plasmid carrying both fusions; the libraries are variants of it",
    ),
    "genes": _paper(
        SOURCE_ORGANISM,
        "FOS and JUN basic leucine zipper domains, as defined by SMART (Letunic et "
        "al., 2015), were amplified from human cDNA",
        note="the two added genes are human, so heterologous in yeast",
    ),
    "replicon": _paper(
        Localization.episomal_replicon.value,
        "The backbone fragments containing the CYC terminator, selection cassette and "
        "propagation elements were amplified from pAG415GPD-ccdB-EGFP and "
        "pAG416GPD-ccdB-EGFP (Addgene plasmid # 14196), respectively",
        note="the plasmid replicates on its own propagation elements",
    ),
    "assay": _paper(
        MEASUREMENT_TYPE,
        "Briefly, the two proteins of interest are fused to complementary halves of a "
        "methotrexate-resistant variant of murine dihydrofolate reductase and "
        "expressed in yeast.",
        note="a DHFR protein-fragment complementation assay",
    ),
    "counts": _paper(
        COUNT_UNIT,
        "The frequency of each variant in each sample was then calculated by counting "
        "the number of unique UMIs associated to each unique amino acid variant",
        note="what the released input and output columns count",
    ),
    "score": _paper(
        SCORE_UNITS,
        "input and output populations to be measured and a PPI score that represents "
        "the number of generation of each variant relative to the wild-type "
        "interaction to be computed.",
        note="the Figure 1 legend; the formula itself is in the figure image",
    ),
    "wild_type_score": _paper(
        WILD_TYPE_SCORE,
        "which keeps the WT PPI score as one in all replicates",
        note="the reference phenotype: the wild-type pair's score in each replicate",
    ),
    "wild_type_excluded": _paper(
        "no wild-type or stop-codon row",
        "The WT and variants containing stop codons were also excluded from "
        "downstream analyses.",
        note="the authors' own exclusion; why the reference carries no counts",
    ),
    "restricted_trans": _paper(
        "Supplementary file 3 repeats rows of Supplementary file 1",
        "all analyses for the trans library were repeated after filtering out all "
        "variants for which the amino acid substitutions require more than one "
        "nucleotide change from the WT amino acid.",
        note="measured: all 19,462 rows carry the counts and scores of their "
        "Supplementary file 1 row bit for bit, so the table is not loaded again",
    ),
}

REPLICON_STATEMENT = (
    "propagation elements were amplified from pAG415GPD-ccdB-EGFP and "
    "pAG416GPD-ccdB-EGFP (Addgene plasmid # 14196)"
)


class Library(BaseModel):
    """One released table: where it is, how big it is and where its variants sit."""

    model_config = ConfigDict(frozen=True)

    label: str
    file_name: str
    sheet: str
    expected_rows: int
    expected_singles: int
    gene1: str
    gene2: str


TRANS = Library(
    label="trans",
    file_name=TRANS_NAME,
    sheet=TRANS_SHEET,
    expected_rows=TRANS_EXPECTED_ROWS,
    expected_singles=TRANS_EXPECTED_SINGLES,
    gene1=FOS,
    gene2=JUN,
)
CIS = Library(
    label="cis",
    file_name=CIS_NAME,
    sheet=CIS_SHEET,
    expected_rows=CIS_EXPECTED_ROWS,
    expected_singles=CIS_EXPECTED_SINGLES,
    gene1=FOS,
    gene2=FOS,
)


class Measurement(NamedTuple):
    """One variant in one replicate competition, as the table prints it."""

    fos_ids: tuple[str, ...]
    jun_ids: tuple[str, ...]
    replicate_id: str
    input_count: int
    output_count: int
    score: float


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/<citation key>/``, the deposit this loader reads."""
    base = data_root or os.environ["DATA_ROOT"]
    return Path(base) / "torchcell-raw" / CITATION_KEY


def variant_position(variant_id: str) -> int:
    """The released 1-based position (1 to 32) a variant id names.

    ``1aA`` is heptad 1, register a: position 1. A string that is not a heptad digit, a
    register letter and one amino-acid letter raises.
    """
    match = _VARIANT_ID.fullmatch(variant_id)
    if match is None:
        raise RuntimeError(f"{variant_id!r} is not a released variant id")
    return 7 * (int(match.group(1)) - 1) + _REGISTER.index(match.group(2)) + 1


def _check_identity(table: pd.DataFrame, slot: str, gene: str) -> None:
    """The ``pos``, ``wt`` and ``mut`` columns of one slot restate its id column."""
    wild_type = ZIPPER_WT[gene]
    for variant_id, pos, wt, mut in zip(
        table[f"id{slot}"],
        table[f"pos{slot}"],
        table[f"wt{slot}"],
        table[f"mut{slot}"],
        strict=True,
    ):
        position = variant_position(str(variant_id))
        if (
            position != int(pos)
            or position > len(wild_type)
            or wild_type[position - 1] != wt
            or str(variant_id)[-1] != mut
            or mut == wt
        ):
            raise RuntimeError(
                f"id{slot} {variant_id!r} disagrees with pos {pos}, wt {wt!r}, mut "
                f"{mut!r} for {gene}"
            )


def read_release(path: str | Path, library: Library) -> pd.DataFrame:
    """The released table, every row kept, with its shape and identities enforced.

    Refused rather than repaired: a table whose leading columns are not the 38 this
    loader reads, whose row count is not the pinned one, that repeats a variant pair,
    that has an empty cell in a consumed column, or whose ``pos`` / ``wt`` / ``mut``
    columns disagree with the id beside them.
    """
    table = pd.read_excel(
        path, sheet_name=library.sheet, keep_default_na=False, na_values=[]
    )
    if (
        list(table.columns[: len(LEADING_COLUMNS)]) != LEADING_COLUMNS
        or len(table.columns) != N_COLUMNS
    ):
        raise RuntimeError(
            f"unexpected columns in sheet {library.sheet!r}: {list(table.columns)}"
        )
    if len(table) != library.expected_rows:
        raise RuntimeError(
            f"{len(table)} rows in sheet {library.sheet!r}, expected "
            f"{library.expected_rows}"
        )
    if table.duplicated(["id1", "id2"]).any():
        raise RuntimeError(f"sheet {library.sheet!r} repeats a variant pair")
    for column in _COUNT_COLUMNS:
        if not pd.api.types.is_integer_dtype(table[column]):
            raise RuntimeError(f"count column {column!r} is not all integers")
    for column in _SCORE_COLUMNS:
        if not pd.api.types.is_float_dtype(table[column]) or table[column].isna().any():
            raise RuntimeError(f"score column {column!r} is not all numbers")
    _check_identity(table, "1", library.gene1)
    _check_identity(table, "2", library.gene2)
    return table


def _value_columns(role: str) -> list[str]:
    return [f"{role}_{kind}{k}" for kind in ("i", "o", "ppi") for k in REPLICATES]


def single_mutants(table: pd.DataFrame, library: Library) -> pd.DataFrame:
    """Each single mutant once: gene, id and its nine released per-replicate numbers.

    The tables print a single mutant's three inputs, outputs and scores on every row
    that contains it. Enforced: all rows print the same nine numbers for it, in either
    slot when the two slots are the same gene (the cis table). Ordered by gene, then
    released position, then id.
    """
    names = ["gene", "id", *_value_columns("single")]
    parts = []
    for slot, role, gene in (("1", "s1", library.gene1), ("2", "s2", library.gene2)):
        part = table[[f"id{slot}", *_value_columns(role)]].drop_duplicates()
        part.insert(0, "gene", gene)
        part.columns = pd.Index(names)
        parts.append(part)
    singles = pd.concat(parts, ignore_index=True).drop_duplicates()
    if singles.duplicated(["gene", "id"]).any():
        clash = singles[singles.duplicated(["gene", "id"], keep=False)]
        raise RuntimeError(
            "a single mutant is printed with different values on different rows: "
            f"{sorted(set(clash.id))[:5]}"
        )
    if len(singles) != library.expected_singles:
        raise RuntimeError(
            f"{len(singles)} single mutants in the {library.label} table, expected "
            f"{library.expected_singles}"
        )
    singles["position"] = [variant_position(str(i)) for i in singles.id]
    return singles.sort_values(["gene", "position", "id"]).reset_index(drop=True)[names]


def _ids(gene: str, pairs: tuple[tuple[str, str], ...]) -> tuple[str, ...]:
    return tuple(variant_id for g, variant_id in pairs if g == gene)


def measurements(table: pd.DataFrame, library: Library) -> Iterator[Measurement]:
    """Every record of one library: the double mutants row by row, then the singles.

    Three measurements per double-mutant row (one per replicate, in table order), then
    three per single mutant (in ``single_mutants`` order).
    """
    for row in table.itertuples(index=False):
        pairs = ((library.gene1, str(row.id1)), (library.gene2, str(row.id2)))
        for k in REPLICATES:
            yield Measurement(
                fos_ids=_ids(FOS, pairs),
                jun_ids=_ids(JUN, pairs),
                replicate_id=k,
                input_count=int(getattr(row, f"do_i{k}")),
                output_count=int(getattr(row, f"do_o{k}")),
                score=float(getattr(row, f"do_ppi{k}")),
            )
    for row in single_mutants(table, library).itertuples(index=False):
        single = ((str(row.gene), str(row.id)),)
        for k in REPLICATES:
            yield Measurement(
                fos_ids=_ids(FOS, single),
                jun_ids=_ids(JUN, single),
                replicate_id=k,
                input_count=int(getattr(row, f"single_i{k}")),
                output_count=int(getattr(row, f"single_o{k}")),
                score=float(getattr(row, f"single_ppi{k}")),
            )


def medium() -> Media:
    """SC with uracil, adenine and methionine dropped out, as the paper's recipe says."""
    return dropout(
        SC,
        "uracil",
        "adenine",
        "methionine",
        name="SC -ura/ade/met",
        provenance=[SOURCED_VALUES["medium"]],
    )


def environment() -> Environment:
    """The competition medium at 30 C: SC -ura/ade/met, methotrexate and DMSO."""
    return Environment(
        media=medium(),
        temperature=Temperature(value=TEMPERATURE_C),
        perturbations=[
            SmallMoleculePerturbation(
                compound=resolved_compound("methotrexate"),
                concentration=Concentration(
                    value=METHOTREXATE_UG_PER_ML, unit=ConcentrationUnit.ug_per_ml
                ),
            ),
            SmallMoleculePerturbation(
                compound=resolved_compound("DMSO"),
                concentration=Concentration(
                    value=DMSO_PERCENT, unit=ConcentrationUnit.percent
                ),
            ),
        ],
        aerobicity="aerobic",
    )


def placement_gap() -> ProvenanceGap:
    """The typed absence of construct bytes for pGD012 and its variant libraries."""
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        looked_in=_PAPER,
        note=(
            "the Methods describe how pGD012 was assembled from pGD002, pGD006 and "
            "pGD009 and Supplementary file 5 lists the primers, but neither the paper "
            "nor its supplementary files deposit the plasmid's sequence"
        ),
    )


def zipper(gene: str, variant_ids: tuple[str, ...]) -> GeneAdditionPerturbation:
    """One zipper on pGD012: wild type (no ids) or carrying the released variant ids."""
    return GeneAdditionPerturbation(
        systematic_gene_name=f"{CONSTRUCT_NAME}:{gene}",
        gene_namespace="scerevisiae_s288c_sgd_systematic",
        perturbed_gene_name=gene,
        source_organism=SOURCE_ORGANISM,
        is_heterologous=True,
        localization=Localization.episomal_replicon,
        replicon_statement=REPLICON_STATEMENT,
        construct_name=CONSTRUCT_NAME,
        placement=None,
        provenance_gaps=[placement_gap()],
        variant=";".join(variant_ids) if variant_ids else None,
    )


def genotype(fos_ids: tuple[str, ...], jun_ids: tuple[str, ...]) -> Genotype:
    """The plasmid's two zippers, each wild type or carrying its released variants."""
    return Genotype(perturbations=[zipper(FOS, fos_ids), zipper(JUN, jun_ids)])


def phenotype(
    measurement: Measurement, library: Library
) -> ProteinInteractionScorePhenotype:
    """One replicate's released score with the two counts behind it."""
    return ProteinInteractionScorePhenotype(
        interaction_score=measurement.score,
        measurement_type=MEASUREMENT_TYPE,
        score_units=SCORE_UNITS,
        interactor_a=INTERACTOR_A,
        interactor_b=INTERACTOR_B,
        input_count=measurement.input_count,
        output_count=measurement.output_count,
        count_unit=COUNT_UNIT,
        library_id=library.label,
        replicate_id=measurement.replicate_id,
    )


def reference_phenotype(
    replicate_id: str, library: Library
) -> ProteinInteractionScorePhenotype:
    """The wild-type pair in one replicate: one by normalization, no released counts."""
    return ProteinInteractionScorePhenotype(
        interaction_score=WILD_TYPE_SCORE,
        measurement_type=MEASUREMENT_TYPE,
        score_units=SCORE_UNITS,
        interactor_a=INTERACTOR_A,
        interactor_b=INTERACTOR_B,
        library_id=library.label,
        replicate_id=replicate_id,
    )


class _Diss2018Dataset(ExperimentDataset):
    """Shared build of one deepPCA library; the subclasses name the library."""

    organism = Organism.scerevisiae
    library: Library
    mirror_rel: str

    def __init__(
        self,
        root: str,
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
        return ProteinInteractionScoreExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProteinInteractionScoreExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The one supplementary workbook this library was released in."""
        return list(self._pins())

    def _pins(self) -> dict[str, str]:
        raise NotImplementedError

    def download(self) -> None:
        """Copy the workbook from the raw mirror into ``raw_dir``, verifying its sha256."""
        os.makedirs(self.raw_dir, exist_ok=True)
        for name, sha in self._pins().items():
            dest = Path(self.raw_dir) / name
            if dest.exists():
                continue
            src = raw_mirror_dir() / self.mirror_rel
            if not src.exists():
                raise RuntimeError(f"raw mirror file not found: {src}")
            copy_verified(src, dest, sha)
            log.info("copied %s (sha256 %s)", dest, sha)

    @post_process
    def process(self) -> None:
        """Build one record per variant per replicate and write the LMDB."""
        verify_raw_files(self.raw_dir, self._pins())
        library = self.library
        table = read_release(Path(self.raw_dir) / library.file_name, library)
        env = environment()
        publication = Publication(doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}")
        genome_reference = ReferenceGenome(
            species="Saccharomyces cerevisiae",
            strain=STRAIN,
            assembly_set=SGD_S288C_R64,
            assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
        )
        pub_dump = publication.model_dump()
        references = {
            k: ProteinInteractionScoreExperimentReference(
                dataset_name=self.name,
                genome_reference=genome_reference,
                environment_reference=env.model_copy(),
                phenotype_reference=reference_phenotype(k, library),
            ).model_dump()
            for k in REPLICATES
        }
        total = 3 * (library.expected_rows + library.expected_singles)
        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        rows: list[dict[str, Any]] = []
        lmdb_env = lmdb.open(osp.join(self.processed_dir, "lmdb"), map_size=int(1e12))
        with lmdb_env.begin(write=True) as txn:
            for index, measurement in enumerate(
                tqdm(measurements(table, library), total=total, desc=self.name)
            ):
                experiment = ProteinInteractionScoreExperiment(
                    dataset_name=self.name,
                    genotype=genotype(measurement.fos_ids, measurement.jun_ids),
                    environment=env,
                    phenotype=phenotype(measurement, library),
                )
                txn.put(
                    f"{index}".encode(),
                    pickle.dumps(
                        {
                            "experiment": experiment.model_dump(),
                            "reference": references[measurement.replicate_id],
                            "publication": pub_dump,
                        }
                    ),
                )
                rows.append(
                    {
                        "fos": ";".join(measurement.fos_ids),
                        "jun": ";".join(measurement.jun_ids),
                        "replicate_id": measurement.replicate_id,
                        "input_count": measurement.input_count,
                        "output_count": measurement.output_count,
                        "interaction_score": measurement.score,
                    }
                )
        lmdb_env.close()
        if len(rows) != total:
            raise RuntimeError(f"{len(rows)} records written, expected {total}")
        pd.DataFrame(rows).to_csv(
            osp.join(self.preprocess_dir, "data.csv"), index=False
        )
        log.info("Wrote %d Diss 2018 %s records to LMDB", len(rows), library.label)

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing happens inside ``process`` for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is inline in ``process`` for this dataset."""
        raise NotImplementedError


@register_dataset
class PpiTransDiss2018Dataset(_Diss2018Dataset):
    """Diss 2018 trans library: Fos x Jun single and double mutants, per replicate."""

    organism = Organism.scerevisiae
    library = TRANS
    mirror_rel = TRANS_REL

    def __init__(self, root: str = TRANS_ROOT_REL, **kwargs: Any) -> None:
        """Initialize the trans-library dataset at ``root``."""
        super().__init__(root, **kwargs)

    def _pins(self) -> dict[str, str]:
        return dict(TRANS_RAW_FILES)


@register_dataset
class PpiCisDiss2018Dataset(_Diss2018Dataset):
    """Diss 2018 cis library: Fos single and double mutants, per replicate."""

    organism = Organism.scerevisiae
    library = CIS
    mirror_rel = CIS_REL

    def __init__(self, root: str = CIS_ROOT_REL, **kwargs: Any) -> None:
        """Initialize the cis-library dataset at ``root``."""
        super().__init__(root, **kwargs)

    def _pins(self) -> dict[str, str]:
        return dict(CIS_RAW_FILES)


def verify_build(dataset_root: str, *, data_root: str | None = None) -> Any:
    """L0-L4 for one Diss 2018 store; the store is named by its root's basename.

    Runs the pooled protein-interaction score verifier
    (``torchcell.verification.protein_interaction_score``) with the registry entry of
    the store at ``dataset_root``, re-reading the released table from that store's own
    ``raw/`` directory. A root that is neither library's store is refused.
    """
    from torchcell.verification.runners import (
        PROTEIN_INTERACTION_SCORE_DATASETS,
        verify_protein_interaction_score_dataset,
    )

    name = osp.basename(osp.normpath(dataset_root))
    if name not in PROTEIN_INTERACTION_SCORE_DATASETS:
        raise ValueError(
            f"{dataset_root!r} is not a Diss 2018 store: expected a root named one of "
            f"{sorted(PROTEIN_INTERACTION_SCORE_DATASETS)}"
        )
    base = data_root or os.environ["DATA_ROOT"]
    return verify_protein_interaction_score_dataset(name, base, abs_root=dataset_root)
