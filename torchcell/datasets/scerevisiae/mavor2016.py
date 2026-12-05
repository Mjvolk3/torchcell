# torchcell/datasets/scerevisiae/mavor2016
# [[torchcell.datasets.scerevisiae.mavor2016]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/mavor2016
# Test file: tests/torchcell/datasets/scerevisiae/test_mavor2016.py
"""Mavor 2016 ubiquitin deep mutational scan under five chemical conditions.

Mavor, Barlow, Thompson et al. 2016 (eLife 5:e15802, doi:10.7554/eLife.15802) competed
a barcoded plasmid library of single amino-acid substitutions of ubiquitin (EMPIRIC-BC)
in yeast strain SUB328, whose chromosomal ubiquitin loci are deleted, under DMSO,
caffeine, DTT, hydroxyurea and MG132. The release is the repository the Materials and
methods names (github.com/fraser-lab/PUBS2014, pinned at commit
``f7728d7b3db0eeba948edaf153023619c9e3acec`` in the raw mirror): per condition, one
``<condition>_floored.csv`` fitness matrix and one standard-deviation matrix, each
1,596 rows (76 positions x 20 amino acids and STOP) of ``<label> , <value>``, where
``--`` marks a cell with no value.

RECORD = one (condition, substitution) cell that carries a fitness value, as an
``EnvironmentResponseExperiment``:

- GENOTYPE: one ``GeneAdditionPerturbation``, the plasmid-borne ubiquitin gene of the
  library, with the released row label verbatim in ``variant`` (``G75E``, ``Q2STOP``,
  and the 76 wild-type labels such as ``K48K``). No genome is consulted: ubiquitin is
  stored under the name the paper gives it, since the library gene is not one of the
  four chromosomal loci. The construct sequence is not released, so ``placement`` is a
  typed gap. The SUB328 background (its ``ubi1`` to ``ubi4`` deletions and the pUB146
  and pUB100 plasmids) is stated once, on the reference's ``StrainBackground``, as the
  genotype string the paper prints.
- ENVIRONMENT: SD (synthetic, 2% glucose) + G418 with the condition's compound at the
  dose the paper states (DMSO 0.5%, caffeine 7.5 mM, DTT 1 mM, hydroxyurea 25 mM,
  MG132 50 uM). The competition temperature and the vehicle of the four drugs are not
  stated and are typed gaps.
- PHENOTYPE: ``measurement_type=relative_fitness``,
  ``assay_type=pooled_competitive_growth_barcode``; the value is the released cell,
  verbatim. The wild-type comparator is 0 by the score's definition
  (``log2(Mutant Slope/ WT Slope)``).

ACCOUNTING (counted from the pinned files; ``RELEASED_VALUED_CELLS``):

- fitness cells released: 5 x 1,596 = 7,980; cells that carry a value: 7,007
  (DMSO 1,449; caffeine 1,405; DTT 1,401; hydroxyurea 1,389; MG132 1,363). Every
  valued cell is one record. The 973 ``--`` cells carry no measurement ("mutations
  without fitness values (due to lack of barcode or competition sequencing reads)").
- standard-deviation cells that carry a value: 6,262 (DMSO 1,159; caffeine 1,276; DTT
  1,281; hydroxyurea 1,269; MG132 1,277). NONE is stored, and that is a deliberate,
  counted hold-out of a released value, not a silent one. The paper does not define
  the statistic; the repository's module README does
  (``04_create_matrix/README.md`` at the pinned commit, sha256
  ``dc31fd9181aaf3af1f661a1602e3028f0b870bc976107fbbd145ce154a7e9342``): the script
  "calculates the standard devation of the barcodes mapping to a given amino acid
  substitution", and ``heatmap_BCs.py`` (sha256
  ``8dd2d8e0c160f61581107ff6ceff10b0437fc8acb0069e180dcf37657d868b51``) computes it
  as ``np.std`` (divisor n, not n - 1). It is therefore a dispersion of barcode
  scores over a per-substitution barcode count that no released file carries, and
  ``DMSO_mean_stdev.csv`` combines the three DMSO replicates in a way neither the
  paper nor the README describes. No ``UncertaintyType`` member names that
  statistic: ``sample_sd`` divides by ``sqrt(n_samples)``, and ``n_samples`` here is
  the biological-replicate count (3 for DMSO), not the barcode count, so storing it
  as ``sample_sd`` would derive a false SE. Each record therefore holds a
  ``ProvenanceGap`` on ``environment_response_uncertainty`` with reason
  ``deferred_pending_source_review`` (recoverable by a schema decision on how a
  barcode-level dispersion with an unreleased count is typed); the two matrices stay
  pinned raw files so the count is proved at every build and written to
  ``dropped_records.json``.

Values are stored as released. The floor is the authors' own ("we set a minimum
fitness score of -0.5"), 76 wild-type cells per condition read exactly ``0.0`` in four
conditions, and MG132 releases measured values for 71 wild-type labels; none of this
is altered or filtered.
"""

from __future__ import annotations

import json
import logging
import os
import os.path as osp
from collections.abc import Callable
from pathlib import Path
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
from torchcell.datamodels.media import SD
from torchcell.datamodels.schema import (
    AssayType,
    Concentration,
    ConcentrationUnit,
    Environment,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    EnvironmentResponsePhenotype,
    Experiment,
    ExperimentReference,
    GeneAdditionPerturbation,
    Genotype,
    Localization,
    MeasurementType,
    Media,
    MediaComponent,
    MediaComponentRole,
    Publication,
    SampleUnit,
    SmallMoleculePerturbation,
    StrainBackground,
    StrainReferenceGenome,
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

DOI = "10.7554/eLife.15802"
CITATION_KEY = "mavorDeterminationUbiquitinFitness2016"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
SOURCE_REPOSITORY = "https://github.com/fraser-lab/PUBS2014"
SOURCE_COMMIT = "f7728d7b3db0eeba948edaf153023619c9e3acec"

#: The article OCR in the literature mirror, which every quote below is read from.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "22b3f265ca135f11fbe924fea9abc1c7c452f992e118d361a105e145fd30dc0f"

#: The first mirror file by name, for the shared manifest-pin refusal test.
DMSO_FLOORED_FILENAME = "DMSO_floored.csv"
DMSO_FLOORED_REL = f"code/{DMSO_FLOORED_FILENAME}"
DMSO_FLOORED_SHA256 = "6c8e27ceae59e61d1efba05efe40fe50734d706991f9ba1df1403aad03bf2cb6"

#: Every raw file the build reads, ``{file name: sha256}``, in download order.
RAW_PINS: dict[str, str] = {
    DMSO_FLOORED_FILENAME: DMSO_FLOORED_SHA256,
    "DMSO_mean_stdev.csv": (
        "cd0285408941300a9faeda53572f445d7bfdabf1fd516607f69a3a99d15743eb"
    ),
    "Caffeine_floored.csv": (
        "1381df770fa87dbe303b06ccb03fa57add9d0a60ed622dbf4e5a78086c6cd321"
    ),
    "Caffeine_stdev.csv": (
        "6da391dd6bd4000a84addd4f79f928eea58b2c55879a1a5e15585364a6b49242"
    ),
    "DTT_floored.csv": (
        "1339c7a975f00e76f0552e8a134cdf2ea045b24be4b80d89130b94d1a8187a9f"
    ),
    "DTT_stdev.csv": (
        "70a95cbadad495ae5e30b916605299843a34e41a82ee61a185d4cd5bda4d53e5"
    ),
    "HU_floored.csv": (
        "3ccb70ad77dae13853067765db80289b4cda803b3a9eb5ef1484aaf25c5d38d5"
    ),
    "HU_stdev.csv": (
        "08223c0eacda33b722be011942c7fa69cf902eab031b3b7070770cd126235524"
    ),
    "MG132_floored.csv": (
        "94f7436b0a6989615f486215a9f77386a65db7d5d386da00795fad1d355e7ad4"
    ),
    "MG132_stdev.csv": (
        "6e606157f80585756e43f23d38385f25d1fa75cb4c6dc94d3b71ab3c58d1ba5b"
    ),
}

#: The cell separator and the no-value marker of every released matrix.
SEPARATOR = " , "
NO_VALUE = "--"

#: Rows in each released matrix: 76 positions x (20 amino acids + STOP).
ROWS_PER_MATRIX = 1596


class Condition(BaseModel):
    """One released condition: its two matrices, its compound and its dose."""

    key: str
    fitness_file: str
    sd_file: str
    compound_label: str
    dose: float
    unit: ConcentrationUnit
    has_stated_vehicle: bool


#: The five conditions in the order the paper introduces them. ``compound_label`` is
#: the paper's own spelling; ``key`` is the file-name stem the repository uses.
CONDITIONS: tuple[Condition, ...] = (
    Condition(
        key="DMSO",
        fitness_file="DMSO_floored.csv",
        sd_file="DMSO_mean_stdev.csv",
        compound_label="DMSO",
        dose=0.5,
        unit=ConcentrationUnit.percent,
        has_stated_vehicle=True,
    ),
    Condition(
        key="Caffeine",
        fitness_file="Caffeine_floored.csv",
        sd_file="Caffeine_stdev.csv",
        compound_label="caffeine",
        dose=7.5,
        unit=ConcentrationUnit.millimolar,
        has_stated_vehicle=False,
    ),
    Condition(
        key="DTT",
        fitness_file="DTT_floored.csv",
        sd_file="DTT_stdev.csv",
        compound_label="dithiothreitol",
        dose=1.0,
        unit=ConcentrationUnit.millimolar,
        has_stated_vehicle=False,
    ),
    Condition(
        key="HU",
        fitness_file="HU_floored.csv",
        sd_file="HU_stdev.csv",
        compound_label="hydroxyurea",
        dose=25.0,
        unit=ConcentrationUnit.millimolar,
        has_stated_vehicle=False,
    ),
    Condition(
        key="MG132",
        fitness_file="MG132_floored.csv",
        sd_file="MG132_stdev.csv",
        compound_label="MG132",
        dose=50.0,
        unit=ConcentrationUnit.micromolar,
        has_stated_vehicle=False,
    ),
)

#: Valued cells per condition, counted from the pinned files: (fitness, SD). The
#: real-data test builds from the mirror and compares the store with these.
RELEASED_VALUED_CELLS: dict[str, tuple[int, int]] = {
    "DMSO": (1449, 1159),
    "Caffeine": (1405, 1276),
    "DTT": (1401, 1281),
    "HU": (1389, 1269),
    "MG132": (1363, 1277),
}


def _provenance(page: str) -> Provenance:
    """A pointer into the sha256-pinned article OCR of the literature mirror."""
    return Provenance(
        source_uri=PAPER_MD,
        citation_key=CITATION_KEY,
        sha256=PAPER_MD_SHA256,
        method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
        page=page,
    )


def _paper(
    value: Any, quote: str, page: str, *, note: str | None = None
) -> SourcedValue:
    """Bind a value to a verbatim quote in the pinned article OCR."""
    return SourcedValue(
        value=value, quote=quote, note=note, provenance=_provenance(page)
    )


_YEAST_LIBRARY = "Materials and methods, 'Yeast library'"
_GROWTH = "Materials and methods, 'Library growth and sample collection'"
_PIPELINE = "Materials and methods, 'Sequencing and data analysis' pipeline"
_DOSES = "Results, 'Chemical perturbations sensitize many positions in Ub'"

#: The strain sentence as the OCR carries it: the delta of each allele reads ``**D**``.
_STRAIN_QUOTE = (
    "Yeast strain SUB328 (MATa lys2-801 leu2-3,2–112 ura3-52 his3-**D**200 trp1-1 "
    "ubi1-**D**1::TRP1 ubi2-**D**2:: ura3 ubi3-**D**ub-2 ubi4-**D**2::LEU2 (pUB146) "
    "(pUB100)) (Finley et al., 1994) was used, which expresses ubiquitin from a "
    "galactose-inducible promoter in pUB146. pUB100 expresses the Ubi1 tail."
)
STRAIN = _paper(
    "SUB328",
    _STRAIN_QUOTE,
    _YEAST_LIBRARY,
    note="the OCR renders each capital delta of the genotype as a bold 'D'; the "
    "string is kept as the pinned bytes carry it",
)
#: The genotype string between the parentheses of the strain sentence, verbatim.
GENOTYPE_STATEMENT = (
    "MATa lys2-801 leu2-3,2–112 ura3-52 his3-**D**200 trp1-1 ubi1-**D**1::TRP1 "
    "ubi2-**D**2:: ura3 ubi3-**D**ub-2 ubi4-**D**2::LEU2 (pUB146) (pUB100)"
)
LIBRARY = _paper(
    "N18BC-UbLib",
    "This pooled library was transformed into E. coli to create the final N18BC-UbLib.",
    _YEAST_LIBRARY,
    note="the barcoded pool of the eight ubiquitin point-mutant libraries of Roscoe "
    "2013",
)
GENE = _paper(
    "ubiquitin",
    "A library of ubiquitin genes was saturated with point mutations (Roscoe et al., "
    "2013).",
    _YEAST_LIBRARY,
    note="the library gene is plasmid-borne and is named only as ubiquitin (Ub); it "
    "is not one of the four chromosomal loci, which SUB328 lacks",
)
SOURCE_ORGANISM = _paper(
    "Saccharomyces cerevisiae",
    "we first introduced three mutations to match the S. cerevisiae sequence",
    "Materials and methods, 'Rosetta predictions of ubiquitin stability changes'",
    note="the scanned protein is the yeast ubiquitin sequence: the released row "
    "labels carry S19, D24 and S28, the three residues that differ from human",
)
REPLICON = _paper(
    "plasmid",
    "The mutants in the library are all expressed on the same plasmid and the same "
    "promoter",
    "Discussion",
)
MEDIUM = _paper(
    "SD (synthetic, 2% glucose) + G418",
    "The library was transferred into SD (synthetic, 2% glucose) + G418 as described "
    "(Roscoe et al., 2013).",
    _GROWTH,
    note="served as the shared media.SD components plus G418; the G418 concentration "
    "is deferred to Roscoe 2013 and is not stated here",
)
PERTURBATION_PRESENT = _paper(
    "perturbation present throughout, refreshed every 12 hr",
    "The libraries were then maintained in log-phase growth by diluting cells into "
    "fresh SD +G418 every 12 hr, in the presence of the perturbation. The "
    "perturbation was refreshed with each dilution.",
    _GROWTH,
)
DOSE_CAFFEINE_DTT = _paper(
    {"caffeine": "7.5 mM", "dithiothreitol": "1 mM"},
    "For Caffeine (7.5 mM), and DTT (1 mM) we determined the IC25 for each drug by "
    "following growth via optical density",
    _DOSES,
)
DOSE_HU = _paper("25 mM", "Since HU (25 mM) induced a lag phase", _DOSES)
DOSE_DMSO_MG132 = _paper(
    {"DMSO": "0.5%", "MG132": "50 uM"},
    "DMSO (0.5%) and MG132 (50 uM) did not inhibit growth.",
    _DOSES,
    note="the percent basis of the DMSO dose (v/v or w/v) is not stated, so the unit "
    "is the basis-free percent",
)
SCORE_DEFINITION = _paper(
    "log2(Mutant Slope/ WT Slope)",
    "Fitness scores are determined by calculating the slope of the regression line "
    "of the three counts for each barcode. The score reported is log",
    _PIPELINE,
    note="the sentence continues '2(Mutant Slope/ WT Slope)' after the OCR's "
    "subscript markup; the wild type is therefore 0 by definition",
)
AGGREGATION = _paper(
    "barcode scores averaged to the amino acid level",
    "This script takes the Barcode scores and averages them to the amino acid level.",
    _PIPELINE,
)
FLOOR = _paper(
    -0.5,
    "Based on the average value of the stop codon substitutions, we set a minimum "
    "fitness score of -0.5 (Figure 3B).",
    "Results, 'Determining the Ub fitness landscape in DMSO'",
    note="the floor is the authors' own and is in the released files; the loader "
    "stores each cell as released and applies no floor",
)
N_REPLICATES_DMSO = _paper(
    3,
    "Scores presented are the average of three biological replicates.",
    "Figure 3 legend",
    note="stated for the DMSO landscape only; no replicate count is stated for the "
    "other four conditions",
)
NO_VALUE_MEANING = _paper(
    "no barcode or no competition reads",
    "mutations without fitness values (due to lack of barcode or competition "
    "sequencing reads) are shown in grey",
    "Figure 3 legend",
)

UNITS = (
    "EMPIRIC-BC fitness score of one amino-acid substitution of ubiquitin: barcode "
    "scores log2(mutant slope / wild-type slope) averaged to the amino acid level, "
    "wild type = 0, floored by the authors at -0.5"
)


def _gap(
    field: str, reason: ProvenanceGapReason, page: str, note: str
) -> ProvenanceGap:
    """A typed absence, pointing at the part of the article that was read."""
    return ProvenanceGap(
        field=field, reason=reason, looked_in=_provenance(page), note=note
    )


_UNCERTAINTY_GAP_NOTE = (
    "the release carries a standard-deviation matrix for this condition "
    "(DMSO_mean_stdev.csv, <condition>_stdev.csv); the article does not define it, "
    "and the repository's 04_create_matrix/README.md (commit "
    f"{SOURCE_COMMIT}, sha256 "
    "dc31fd9181aaf3af1f661a1602e3028f0b870bc976107fbbd145ce154a7e9342) says the "
    "script 'calculates the standard devation of the barcodes mapping to a given "
    "amino acid substitution' (np.std, divisor n, in heatmap_BCs.py); the barcode "
    "count is not released and the DMSO replicate combination is not described, so "
    "no UncertaintyType member fits (sample_sd would divide by the replicate count "
    "n_samples and derive a false SE); the value is held out, counted in "
    "dropped_records.json, pending a schema decision on that statistic"
)


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/mavorDeterminationUbiquitinFitness2016``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirror and the build tree live there)."""
    return os.environ["DATA_ROOT"]


def load_manifest(data_root: str | None = None) -> Manifest:
    """Read the raw mirror's ``manifest.json``."""
    path = raw_mirror_dir(data_root) / "manifest.json"
    return Manifest.model_validate_json(path.read_text())


def manifest_sha256(manifest: Manifest, relpath: str) -> str:
    """The recorded sha256 of one mirror file."""
    for record in manifest.files:
        if record.path == relpath:
            return record.sha256
    raise KeyError(f"{relpath} is not in the raw-mirror manifest")


def read_matrix(path: str | Path) -> dict[str, str]:
    """One released matrix as ``{row label: cell}``, both verbatim, in file order.

    Every line is ``<label> , <cell>``. A line of another shape or a repeated label is
    refused rather than repaired.
    """
    cells: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split(SEPARATOR)
        if len(parts) != 2:
            raise ValueError(f"{path}: not a '<label> , <value>' line: {line!r}")
        label, cell = parts
        if label in cells:
            raise ValueError(f"{path}: row label {label!r} is repeated")
        cells[label] = cell
    return cells


def valued(cells: dict[str, str]) -> dict[str, float]:
    """The cells that carry a number, as floats, in file order."""
    return {label: float(cell) for label, cell in cells.items() if cell != NO_VALUE}


class DropLog(BaseModel):
    """The build's accounting of released cells against stored records."""

    dataset: str
    source_records: int
    kept_records: int
    dropped_records: int
    rules: list[dict[str, Any]]


def strain_background() -> StrainBackground:
    """SUB328, with the genotype string the paper prints and no typed alleles.

    The alleles are left to the verbatim statement: the paper names ``ubi1`` to
    ``ubi4`` and the auxotrophic markers by allele designation only, and the two
    plasmids by name with no sequence.
    """
    return StrainBackground(
        name=STRAIN.value,
        reference_strain="S288C",
        assembly_set=SGD_S288C_R64,
        genotype_statement=GENOTYPE_STATEMENT,
        provenance=[STRAIN],
    )


def reference_genome() -> StrainReferenceGenome:
    """The SUB328 reference every record's comparator is written against."""
    return StrainReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=STRAIN.value,
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
        background=strain_background(),
    )


def medium() -> Media:
    """SD (synthetic, 2% glucose) + G418; the G418 amount is not stated here."""
    return Media(
        name=MEDIUM.value,
        state="liquid",
        is_synthetic=True,
        base_medium="SD",
        components=[
            *SD.components,
            MediaComponent(
                compound=resolved_compound("G418 (geneticin)"),
                role=MediaComponentRole.selection_agent,
                provenance=[MEDIUM],
                note="concentration not stated in this paper, which defers the "
                "culture method to Roscoe et al., 2013",
            ),
        ],
        provenance=[MEDIUM],
    )


def environment(condition: Condition) -> Environment:
    """The competition environment of one condition."""
    gaps = []
    if not condition.has_stated_vehicle:
        gaps.append(
            _gap(
                "solvent",
                ProvenanceGapReason.not_reported_by_primary,
                _DOSES,
                "the paper states the dose and not what the compound was dissolved in",
            )
        )
    return Environment(
        media=medium(),
        temperature=None,
        perturbations=[
            SmallMoleculePerturbation(
                compound=resolved_compound(condition.compound_label),
                concentration=Concentration(value=condition.dose, unit=condition.unit),
                provenance_gaps=gaps,
            )
        ],
        provenance_gaps=[
            _gap(
                "temperature",
                ProvenanceGapReason.deferred_pending_source_review,
                _GROWTH,
                "30 C is stated for the galactose pre-growth only; the competition "
                "in SD + G418 is 'as described (Roscoe et al., 2013)', which is not "
                "mirrored",
            )
        ],
    )


def ubiquitin_variant(label: str) -> GeneAdditionPerturbation:
    """The plasmid-borne library ubiquitin carrying the released substitution."""
    return GeneAdditionPerturbation(
        systematic_gene_name=GENE.value,
        perturbed_gene_name=GENE.value,
        gene_namespace="scerevisiae_s288c_sgd_systematic",
        source_organism=SOURCE_ORGANISM.value,
        is_heterologous=False,
        localization=Localization.episomal_replicon,
        replicon_statement=REPLICON.quote,
        construct_name=LIBRARY.value,
        placement=None,
        variant=label,
        provenance_gaps=[
            _gap(
                "placement",
                ProvenanceGapReason.not_released_by_primary,
                _YEAST_LIBRARY,
                "the library plasmid is described by its construction (N18 barcodes "
                "ligated into the Roscoe 2013 libraries) and no sequence or map is "
                "released",
            )
        ],
    )


def phenotype(
    condition: Condition, value: float, *, is_reference: bool = False
) -> EnvironmentResponsePhenotype:
    """The fitness score of one cell, or the wild-type comparator (0 by definition)."""
    n_samples = N_REPLICATES_DMSO.value if condition.key == "DMSO" else None
    gaps = []
    if n_samples is None:
        gaps.append(
            _gap(
                "n_samples",
                ProvenanceGapReason.not_reported_by_primary,
                "Figure 3 legend; Materials and methods, 'Transformation'",
                "three biological replicates are stated for DMSO only; the paper "
                "gives no replicate count for this condition",
            )
        )
    if not is_reference:
        gaps.append(
            _gap(
                "environment_response_uncertainty",
                ProvenanceGapReason.deferred_pending_source_review,
                _PIPELINE,
                _UNCERTAINTY_GAP_NOTE,
            )
        )
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.relative_fitness,
        assay_type=AssayType.pooled_competitive_growth_barcode,
        environment_response=value,
        n_samples=n_samples,
        sample_unit=SampleUnit.biological_replicate if n_samples else None,
        units=UNITS,
        provenance_gaps=gaps,
    )


@register_dataset
class DmsUbiquitinMavor2016Dataset(ExperimentDataset):
    """Mavor 2016 ubiquitin deep mutational scan, five chemical conditions."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/dms_ubiquitin_mavor2016",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; every substitution is stored under its released label."""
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
        """The five fitness matrices and the five standard-deviation matrices."""
        return list(RAW_PINS)

    def download(self) -> None:
        """Link the mirror files into ``raw/`` after verifying each against its pin.

        ``RAW_PINS`` holds the pins; the manifest is the retrieval record and must
        carry the same digests, else ``ManifestPinMismatchError`` names both.
        """
        data_root = _data_root()
        manifest = load_manifest(data_root)
        os.makedirs(self.raw_dir, exist_ok=True)
        for name, expected in RAW_PINS.items():
            relpath = f"code/{name}"
            check_manifest_pin(relpath, manifest_sha256(manifest, relpath), expected)
            src = raw_mirror_dir(data_root) / relpath
            link_verified(src, osp.join(self.raw_dir, name), expected)
        log.info("Mavor 2016 matrices linked into %s (sha256 verified)", self.raw_dir)

    def _reference(
        self, condition: Condition
    ) -> EnvironmentResponseExperimentReference:
        """Wild-type ubiquitin in SUB328 under the same condition, score 0."""
        return EnvironmentResponseExperimentReference(
            dataset_name=self.name,
            genome_reference=reference_genome(),
            environment_reference=environment(condition),
            phenotype_reference=phenotype(condition, 0.0, is_reference=True),
        )

    @post_process
    def process(self) -> None:
        """Build one record per valued (condition, substitution) cell; write LMDB."""
        verify_raw_files(self.raw_dir, RAW_PINS)
        publication = Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        released_cells = 0
        per_condition: list[dict[str, Any]] = []
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for condition in CONDITIONS:
                cells = read_matrix(osp.join(self.raw_dir, condition.fitness_file))
                sd_cells = read_matrix(osp.join(self.raw_dir, condition.sd_file))
                if list(sd_cells) != list(cells):
                    raise RuntimeError(
                        f"{condition.sd_file} and {condition.fitness_file} do not "
                        "carry the same row labels in the same order"
                    )
                scores = valued(cells)
                n_sd = len(valued(sd_cells))
                released_cells += len(cells)
                per_condition.append(
                    {
                        "condition": condition.key,
                        "rows": len(cells),
                        "fitness_cells_with_value": len(scores),
                        "fitness_cells_without_value": len(cells) - len(scores),
                        "sd_cells_with_value_not_stored": n_sd,
                    }
                )
                condition_environment = environment(condition)
                reference = self._reference(condition)
                for label, score in tqdm(scores.items(), desc=condition.key):
                    experiment = EnvironmentResponseExperiment(
                        dataset_name=self.name,
                        genotype=Genotype(perturbations=[ubiquitin_variant(label)]),
                        environment=condition_environment,
                        phenotype=phenotype(condition, score),
                    )
                    txn.put(
                        f"{idx}".encode(),
                        self._intern_record(experiment, reference, publication, itxn),
                    )
                    idx += 1
        env.close()
        interned_env.close()

        drop_log = DropLog(
            dataset=self.name,
            source_records=released_cells,
            kept_records=idx,
            dropped_records=released_cells - idx,
            rules=[
                {
                    "rule": "cell_without_value",
                    "scope": "row",
                    "description": (
                        "a '--' fitness cell carries no measurement (no barcode or "
                        "no competition reads for that substitution), so there is "
                        "nothing to store; every cell that carries a number is a "
                        "record"
                    ),
                    "n_records": released_cells - idx,
                    "items": per_condition,
                },
                {
                    "rule": "standard_deviation_held_out",
                    "scope": "field",
                    "description": _UNCERTAINTY_GAP_NOTE,
                    "n_records": sum(
                        row["sd_cells_with_value_not_stored"] for row in per_condition
                    ),
                    "items": per_condition,
                },
            ],
        )
        with open(osp.join(self.preprocess_dir, "dropped_records.json"), "w") as handle:
            handle.write(drop_log.model_dump_json(indent=2))
        log.info("Wrote %d Mavor 2016 ubiquitin records to LMDB", idx)

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


def main() -> None:
    """Build/load the dataset for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    root = osp.join(data_root, "data/torchcell/dms_ubiquitin_mavor2016")
    dataset = DmsUbiquitinMavor2016Dataset(root=root)
    print(f"len = {len(dataset)}")
    print(json.dumps(dataset[0]["experiment"], indent=2, default=str)[:3000])


if __name__ == "__main__":
    main()
