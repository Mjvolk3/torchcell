# torchcell/datasets/ecoli/jervis2019
# [[torchcell.datasets.ecoli.jervis2019]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/ecoli/jervis2019
# Test file: tests/torchcell/datasets/ecoli/test_jervis2019.py
"""Jervis 2019 limonene production of RBS-tuned mevalonate-pathway clones in E. coli.

Jervis et al. 2019 (ACS Synth. Biol. 8, doi 10.1021/acssynbio.8b00398, citation key
``jervisMachineLearningDesigned2019a``) tuned a recombinant (S)-limonene pathway in
E. coli K-12 DH10B by varying the synthetic ribosome binding site (RBS) controlling
each pathway gene and screening limonene production by GC-QTOF-MS. Two RBS libraries
were built and a subset of each sequenced and screened; the two released
supplementary tables are each a dataset class:

- Table S2 (``si/si2.xlsx`` sheet "Table S2"): 60 sequenced pGLlib clones, the
  trAg-gpps and trMs-limS RBSs varied, limonene reported as fold change relative to
  the original pGL plasmid. Class :class:`LimoneneFoldChangePglLibJervis2019Dataset`.
- Table S4 (``si/si2.xlsx`` sheet "Table S4"): 39 sequenced pMVAlib clones, the
  Ef-mvaE, Ef-mvaS, Sp-mvaK1 and Ec-idi RBSs varied, limonene reported as fold change
  relative to pMVA2. Class :class:`LimoneneFoldChangePmvaLibJervis2019Dataset`.

99 records in all (60 + 39). Each record is one sequenced clone: its per-gene RBS
sequence (``rbs_sequence``) with that gene's predicted translation initiation rate
(TIR, au, RBS Library Calculator v2.0) as a :class:`RbsVariantPathwayPerturbation`, and
the measured limonene production fold change as a :class:`MetabolitePhenotype` keyed by
the product name "limonene" with a ``measurement_type`` that names the control the
fold change is relative to and the assay. Nothing is dropped: every clone row of both
tables is a record.

WHY TWO CLASSES. The two libraries share the host, the GC-QTOF-MS assay and the
1 mL deep-well-plate growth condition, but they tune different genes and report
limonene relative to different controls (pGL vs pMVA2), so each has its own
experiment reference (the control strain, fold change 1.0) and its own gene set.

WHAT THE RELEASE CARRIES THAT THIS LOADER DOES NOT STORE, with reasons, because a
held-out value is never silent:

- The GitHub repository snapshot ``si/si3`` (opt-mva-master) holds the machine-learning
  training and full-prediction sets (one-hot encodings over the whole library, with OD
  and in some sheets an absolute mg/L column). The training sets are the SAME sequenced
  clones Tables S2 and S4 release, in a modeling representation; the full sets are model
  PREDICTIONS over every library member, not measurements. They are duplicate content
  or derived artifacts, not additional measured records.
- The 5 mL and 25 mL rescreen titers (Figures 1D, 3B/C, S3, S10, S11, S13) are a
  DIFFERENT growth scale and condition, released only as figures, not a per-clone table.
- The pMVA plasmid-series screen (Figure S7) and the inducer-concentration screen
  (Figure S2) are different experiments, released only as figures.

THE PRODUCT IS (S)-LIMONENE, STORED UNDER ITS RELEASED NAME. ``resolved_compound`` does
not resolve limonene to an InChIKey (candidate gate G5 recorded the gap), so the product
``Compound`` carries a typed gap on ``inchikey`` and the released name "limonene". The
genome never gates a record: the heterologous pathway gene symbols are stored verbatim
and no annotation is read.

THE MEASUREMENT IS A FOLD CHANGE, NOT A TITER. Tables S2 and S4 report limonene as a
dimensionless fold change relative to a named control plasmid (Methods: "Reported titers
are shown as either 'fold-change' (FC) relative to a control, or as an absolute
concentration in the organic phase (mg/Lorg)"); the per-clone value in these two tables
is the fold change. It is a :class:`MetabolitePhenotype` (a quantitative product level
keyed by product name with a free ``measurement_type``), the class designed for a
heterologous product whose number is a defined assay score rather than an absolute
abundance; the ``measurement_type`` string carries the control and the assay. The screen
is single colonies ("360 individual colonies were screened" / "156 colonies were
screened"), so each clone's fold change is one 1 mL deep-well-plate culture:
``n_replicates`` is 1 and there is no released standard error.
"""

from __future__ import annotations

import logging
import os
import os.path as osp
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, Final, Literal

import openpyxl
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict

from torchcell.data import (
    ExperimentDataset,
    Organism,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import TB_GLUCOSE
from torchcell.datamodels.schema import (
    Concentration,
    ConcentrationUnit,
    CultureEnvironment,
    CultureFormat,
    EndpointRule,
    Experiment,
    ExperimentReference,
    Genotype,
    Localization,
    MetaboliteExperiment,
    MetaboliteExperimentReference,
    MetabolitePhenotype,
    Publication,
    RbsVariantPathwayPerturbation,
    ReferenceGenome,
    SmallMoleculePerturbation,
    Temperature,
)
from torchcell.datasets.bacteria_common import assembly_reference
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.verification.levels import (
    l0_structural,
    l1_count,
    l2_value_fidelity,
    l3_convention,
    l4_cross_source,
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
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #
CITATION_KEY: Final = "jervisMachineLearningDesigned2019a"
DOI: Final = "10.1021/acssynbio.8b00398"
TITLE: Final = (
    "Machine Learning of Designed Translational Control Allows Predictive Pathway "
    "Optimization in Escherichia coli"
)

RAW_DIR_REL: Final = f"torchcell-raw/{CITATION_KEY}"

#: The host-genome namespace the pGL and pMVA2 plasmids were built in; the heterologous
#: pathway symbols are not host locus tags, so the host-identifier cross-check never
#: fires on them.
NAMESPACE: Final = "ecoli_k12_dh10b_locus_tag"
REFERENCE_STRAIN: Literal["DH10B"] = "DH10B"

RBS_CALCULATOR: Final = "RBS Library Calculator v2.0"
QUANTIFICATION: Final = "GC-QTOF-MS (limonene vs sec-butylbenzene internal standard)"
PRODUCT_NAME: Final = "limonene"

#: The released supplementary workbook holding both tables.
SI_XLSX: Final = "si/si2.xlsx"
SI_XLSX_SHA256: Final = (
    "9037bc026f74f0c5af3a7850dfd70bf96aa520e3c256c0b3c101d370d9c52b2e"
)
#: The article body, cited by the environment and assay quotes.
PAPER_MD: Final = "paper.md"
PAPER_MD_SHA256: Final = (
    "97b78936157c9498bc4f78e0a74fca6cd71270840d0fb62d8ff2ff526ef02d26"
)
#: Table S1 (enzyme sources) and Methods text, in the SI OCR.
SI1_MD: Final = "si/si1.md"
SI1_MD_SHA256: Final = (
    "f9a0a1b7dd7dba4aedb8b1980bca39dca980f45f4a07789a6f490c679c351db5"
)


def _paper_quote(value: Any, quote: str, note: str | None = None) -> SourcedValue:
    """A value justified by a verbatim substring of the pinned ``paper.md``."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=PAPER_MD, citation_key=CITATION_KEY, sha256=PAPER_MD_SHA256
        ),
        quote=quote,
        note=note,
    )


def _si1_quote(value: Any, quote: str, note: str | None = None) -> SourcedValue:
    """A value justified by a verbatim substring of the pinned ``si/si1.md``."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=SI1_MD, citation_key=CITATION_KEY, sha256=SI1_MD_SHA256
        ),
        quote=quote,
        note=note,
    )


Q_HOST: Final = _paper_quote(
    REFERENCE_STRAIN,
    "Escherichia coli DH10\u03b2 (New England Biolabs) was used for both cloning and "
    "(S)- limonene production experiments.",
)
Q_RBS_CALCULATOR: Final = _paper_quote(
    RBS_CALCULATOR,
    "RBS variant libraries were designed for each ORF in both the pMVA2 and pGL "
    "plasmids using the RBS Library Calculator v2.0 function.",
)
Q_ASSAY: Final = _paper_quote(
    QUANTIFICATION,
    "sec-butylbenzene (Sigma) was used as an internal standard to allow for accurate "
    "quantification",
)
Q_FOLD_CHANGE: Final = _paper_quote(
    "limonene production reported as fold change relative to a control",
    "Reported titers are shown as either \u201cfold-change\u201d (FC) relative to a "
    "control, or as an absolute concentration in the organic phase",
)
Q_SINGLE_SCREEN: Final = _paper_quote(
    1,
    "360 individual colonies were screened",
    note="the pGLlib primary screen is single 1 mL deep-well-plate cultures, one per "
    "colony; the pMVA2lib1 primary screen likewise ('156 colonies were screened'), so "
    "each sequenced clone's fold change is one culture (n=1, no released SD)",
)
Q_GROWTH: Final = _paper_quote(
    "1 mL cultures in 96-deep-well plates, 30 C, 1000 rpm, 24 h induced",
    "grown at 37 \u00b0C with shaking at 1000 rpm (DWP)",
)
Q_INDUCTION: Final = _paper_quote(
    "25 uM IPTG and 200 nM aTet, 24 h at 30 C",
    "cultures were induced by the addition of Isopropyl-\u03b2-D-thiogalactoside (IPTG; "
    "25 \u03bcM) and anhydrotetracycline (aTet; 200 nM for plate growth, or 50 nM for "
    "5 mL cultures), where appropriate, and overlaid with dodecane (40% for plate "
    "growth, or 20% for 5 mL cultures) then incubated for a further 24h at 30\u00b0C",
)
Q_ANTIBIOTICS: Final = _paper_quote(
    "ampicillin 100 ug/mL and/or kanamycin 50 ug/mL",
    "containing ampicillin (100 \u03bcg/mL) and/or kanamycin (50 \u03bcg/mL)",
)

#: Growth-condition constants (Methods, Limonene Production).
TEMPERATURE_C: Final = 30.0
SHAKING_RPM: Final = 1000.0
WORKING_VOLUME_UL: Final = 1000.0
DURATION_HOURS: Final = 24.0
IPTG_UM: Final = 25.0
ATET_NM: Final = 200.0
AMPICILLIN_UG_PER_ML: Final = 100.0
KANAMYCIN_UG_PER_ML: Final = 50.0


# --------------------------------------------------------------------------- #
# Per-gene static facts (released source organism, promoter, heterologous flag)
# --------------------------------------------------------------------------- #
class GeneSpec(BaseModel):
    """One pathway gene whose RBS is varied: its released token and static facts."""

    model_config = ConfigDict(frozen=True)

    token: str
    #: 0-based column of this gene's RBS SEQUENCE in the sheet row.
    seq_col: int
    #: 0-based column of this gene's predicted TIR in the sheet row.
    tir_col: int
    source_organism: str
    is_heterologous: bool
    promoter_name: str
    source_quote: SourcedValue


#: Table S1 (Enzymes used in this study) states each gene's source organism; the quote
#: is that gene's OWN verbatim row, so each SourcedValue's quote contains its value.
def _si1_source_quote(value: str, row: str) -> SourcedValue:
    return _si1_quote(
        value,
        row,
        note="Table S1 (Enzymes used in this study), the row for this gene, states its "
        "source organism verbatim",
    )


# The two genes of the pGL GPPS/LimS module (Ptet, aTet-inducible); RBS seq/TIR columns
# of Table S2: clone=0, gpps seq=1, limS seq=2, gpps TIR=3, limS TIR=4, FC=5.
PGL_GENES: Final = (
    GeneSpec(
        token="trAg-gpps",
        seq_col=1,
        tir_col=3,
        source_organism="Abies grandis",
        is_heterologous=True,
        promoter_name="Ptet",
        source_quote=_si1_source_quote(
            "Abies grandis",
            "| trAg-GPPS | Geranyl diphosphate synthase | Abies grandis | Q8LKJ2 | 5 |",
        ),
    ),
    GeneSpec(
        token="trMs-limS",
        seq_col=2,
        tir_col=4,
        source_organism="Mentha spicata",
        is_heterologous=True,
        promoter_name="Ptet",
        source_quote=_si1_source_quote(
            "Mentha spicata",
            "| trMs-limS | 4S-limonene synthase | Mentha spicata | Q40322 | 6 |",
        ),
    ),
)
PGL_FC_COL: Final = 5

# The four genes of the pMVA2 MVA module (Ptrc/PlacUV5, IPTG-inducible); columns of
# Table S4: clone=0, mvaE seq=1, mvaS seq=2, mvaK1 seq=3, idi seq=4, mvaE TIR=5,
# mvaS TIR=6, mvaK1 TIR=7, idi TIR=8, FC=9.
PMVA_GENES: Final = (
    GeneSpec(
        token="Ef-mvaE",
        seq_col=1,
        tir_col=5,
        source_organism="Enterococcus faecalis",
        is_heterologous=True,
        promoter_name="Ptrc",
        source_quote=_si1_source_quote(
            "Enterococcus faecalis",
            "| Ef-mvaE | Acetyl-CoA acetyltransferase/HMG-CoA reductase | Enterococcus "
            "faecalis | Q9FD70 | 1 |",
        ),
    ),
    GeneSpec(
        token="Ef-mvaS",
        seq_col=2,
        tir_col=6,
        source_organism="Enterococcus faecalis",
        is_heterologous=True,
        promoter_name="Ptrc",
        source_quote=_si1_source_quote(
            "Enterococcus faecalis",
            "| Ef-mvaS | Hydroxymethylglutaryl-CoA synthase | Enterococcus faecalis | "
            "Q9FD71* (A110G) | 2 |",
        ),
    ),
    GeneSpec(
        token="Sp-mvaK1",
        seq_col=3,
        tir_col=7,
        source_organism="Streptococcus pneumoniae",
        is_heterologous=True,
        promoter_name="Ptrc",
        source_quote=_si1_source_quote(
            "Streptococcus pneumoniae",
            "| Sp-mvaK1 | Mevalonate kinase | Streptococcus pneumoniae | A0A0H2UNK6 "
            "| 3 |",
        ),
    ),
    GeneSpec(
        token="Ec-idi",
        seq_col=4,
        tir_col=8,
        source_organism="Escherichia coli",
        is_heterologous=False,
        promoter_name="Ptrc",
        source_quote=_si1_quote(
            "Escherichia coli",
            "| Ec-idi | Isopentenyl-diphosphate Delta-isomerase | E. coli | Q46822 | 4 |",
            note="Table S1's idi row; the table abbreviates the source organism 'E. "
            "coli', stored as the full binomial 'Escherichia coli' the paper body uses",
        ),
    ),
)
PMVA_FC_COL: Final = 9

PATHWAY_NAME: Final = "(S)-limonene via the mevalonate pathway"


# --------------------------------------------------------------------------- #
# One table specification
# --------------------------------------------------------------------------- #
class TableSpec(BaseModel):
    """One released supplementary table of RBS-tuned limonene fold changes."""

    model_config = ConfigDict(frozen=True)

    sheet: str
    #: Clone-id prefix every data row's id starts with (``RBS`` / ``MVA2RBS``).
    id_prefix: str
    genes: tuple[GeneSpec, ...]
    fc_col: int
    #: The control plasmid the fold change is relative to.
    control: str
    n_expected: int

    @property
    def measurement_type(self) -> str:
        """The assay string stored on every phenotype of this table."""
        return f"limonene_production_fold_change_relative_to_{self.control}_gc_qtof_ms"


TABLE_S2: Final = TableSpec(
    sheet="Table S2",
    id_prefix="RBS",
    genes=PGL_GENES,
    fc_col=PGL_FC_COL,
    control="pGL",
    n_expected=60,
)
TABLE_S4: Final = TableSpec(
    sheet="Table S4",
    id_prefix="MVA2RBS",
    genes=PMVA_GENES,
    fc_col=PMVA_FC_COL,
    control="pMVA2",
    n_expected=39,
)


# --------------------------------------------------------------------------- #
# Reading one released table
# --------------------------------------------------------------------------- #
class CloneRow(BaseModel):
    """One sequenced clone: its id, per-gene (RBS sequence, TIR) and limonene FC."""

    model_config = ConfigDict(frozen=True)

    clone_id: str
    #: gene token -> (realized RBS sequence, predicted TIR au)
    rbs: dict[str, tuple[str, float]]
    fold_change: float


def _is_data_row(cells: list[Any], spec: TableSpec) -> bool:
    """A data row's first cell is a clone id of this table's prefix form."""
    head = cells[0]
    if not isinstance(head, str):
        return False
    text = head.strip()
    if not text.startswith(spec.id_prefix):
        return False
    rest = text[len(spec.id_prefix) :]
    return rest.isdigit()


def read_table(path: str | Path, spec: TableSpec) -> list[CloneRow]:
    """Read every released clone row of one sheet, in file order."""
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook[spec.sheet]
        rows = [list(row) for row in sheet.iter_rows(values_only=True)]
    finally:
        workbook.close()
    out: list[CloneRow] = []
    for cells in rows:
        if not _is_data_row(cells, spec):
            continue
        rbs: dict[str, tuple[str, float]] = {}
        for gene in spec.genes:
            sequence = str(cells[gene.seq_col]).strip().upper()
            tir = float(cells[gene.tir_col])
            rbs[gene.token] = (sequence, tir)
        out.append(
            CloneRow(
                clone_id=str(cells[0]).strip(),
                rbs=rbs,
                fold_change=float(cells[spec.fc_col]),
            )
        )
    if len(out) != spec.n_expected:
        raise RuntimeError(
            f"sheet {spec.sheet!r} read {len(out)} clone rows, not the "
            f"{spec.n_expected} released"
        )
    return out


# --------------------------------------------------------------------------- #
# Record construction (no genome tier is read here)
# --------------------------------------------------------------------------- #
def product_compound() -> Any:
    """(S)-limonene under its released name, with its typed inchikey gap."""
    return resolved_compound(PRODUCT_NAME)


def _placement_gap() -> ProvenanceGap:
    """The construct is episomal, so there is no host genomic placement to pin."""
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        looked_in=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="Methods, Plasmid Design and RBS Variant Library Design",
        ),
        note="the pathway genes sit on the episomal plasmids pGL and pMVA2, not in the "
        "host chromosome, so there is no host genomic placement; the realized RBS "
        "sequence this record stores is on the plasmid, and no per-clone plasmid "
        "coordinate is released",
    )


def rbs_perturbation(
    gene: GeneSpec, sequence: str, tir_au: float
) -> RbsVariantPathwayPerturbation:
    """One pathway gene with its realized RBS sequence and predicted translation rate."""
    return RbsVariantPathwayPerturbation(
        systematic_gene_name=gene.token,
        perturbed_gene_name=gene.token,
        gene_namespace=NAMESPACE,
        pathway_name=PATHWAY_NAME,
        source_organism=gene.source_organism,
        is_heterologous=gene.is_heterologous,
        localization=Localization.episomal_replicon,
        promoter_name=gene.promoter_name,
        copy_number=1.0,
        placement=None,
        predicted_translation_initiation_rate_au=tir_au,
        translation_rate_prediction_method=RBS_CALCULATOR,
        rbs_sequence=sequence,
        provenance_gaps=[_placement_gap()],
    )


def genotype(spec: TableSpec, row: CloneRow) -> Genotype:
    """The clone's genotype: one RBS-tuned perturbation per varied pathway gene."""
    return Genotype(
        perturbations=[
            rbs_perturbation(gene, *row.rbs[gene.token]) for gene in spec.genes
        ]
    )


def environment() -> CultureEnvironment:
    """The single 1 mL deep-well-plate production condition every clone shares.

    Terrific Broth with 0.4% glucose, 30 C, 1000 rpm in a sealed 96-deep-well plate,
    induced with 25 uM IPTG and 200 nM aTet and incubated 24 h. Ampicillin (100 ug/mL)
    and kanamycin (50 ug/mL) maintain the two plasmids.
    """
    return CultureEnvironment(
        media=TB_GLUCOSE,
        temperature=Temperature(value=TEMPERATURE_C),
        culture_format=CultureFormat(
            vessel="96-deep-well plate",
            working_volume_ul=WORKING_VOLUME_UL,
            shaking_rpm=SHAKING_RPM,
            endpoint=EndpointRule.fixed_duration,
            provenance=[Q_GROWTH, Q_INDUCTION],
        ),
        perturbations=[
            SmallMoleculePerturbation(
                compound=resolved_compound("IPTG"),
                concentration=Concentration(
                    value=IPTG_UM, unit=ConcentrationUnit.micromolar
                ),
            ),
            SmallMoleculePerturbation(
                compound=resolved_compound("anhydrotetracycline"),
                concentration=Concentration(
                    value=ATET_NM, unit=ConcentrationUnit.nanomolar
                ),
            ),
            SmallMoleculePerturbation(
                compound=resolved_compound("ampicillin"),
                concentration=Concentration(
                    value=AMPICILLIN_UG_PER_ML, unit=ConcentrationUnit.ug_per_ml
                ),
            ),
            SmallMoleculePerturbation(
                compound=resolved_compound("kanamycin"),
                concentration=Concentration(
                    value=KANAMYCIN_UG_PER_ML, unit=ConcentrationUnit.ug_per_ml
                ),
            ),
        ],
        duration_hours=DURATION_HOURS,
    )


def phenotype(spec: TableSpec, row: CloneRow) -> MetabolitePhenotype:
    """The measured limonene production fold change (one 1 mL culture, n=1)."""
    return MetabolitePhenotype(
        metabolite_level={PRODUCT_NAME: row.fold_change},
        n_replicates={PRODUCT_NAME: 1},
        measurement_type=spec.measurement_type,
    )


def reference_phenotype(spec: TableSpec) -> MetabolitePhenotype:
    """The control plasmid's phenotype: fold change 1.0 by definition of the ratio."""
    return MetabolitePhenotype(
        metabolite_level={PRODUCT_NAME: 1.0},
        n_replicates={PRODUCT_NAME: 1},
        measurement_type=spec.measurement_type,
    )


def dh10b_reference() -> ReferenceGenome:
    """The DH10B host, pinned to its deposited GenBank assembly."""
    return assembly_reference(REFERENCE_STRAIN)


def experiment(
    dataset_name: str, spec: TableSpec, row: CloneRow
) -> MetaboliteExperiment:
    """One clone's limonene fold-change experiment (genotype + condition + value)."""
    return MetaboliteExperiment(
        dataset_name=dataset_name,
        genotype=genotype(spec, row),
        environment=environment(),
        phenotype=phenotype(spec, row),
    )


class BuildAccounting(BaseModel):
    """What the build read, what it kept and what it declined, written to preprocess."""

    dataset: str
    sheet: str
    source_rows: int
    kept_records: int
    dropped_records: int
    notes: list[str]

    def check(self) -> None:
        """Every released clone row of the table is a record; nothing is dropped."""
        if self.kept_records + self.dropped_records != self.source_rows:
            raise RuntimeError(
                f"{self.kept_records} kept + {self.dropped_records} dropped is not the "
                f"{self.source_rows} source rows"
            )
        if self.dropped_records != 0:
            raise RuntimeError("this build declines no released row")


def _link_mirror_file(raw_dir: str, data_root: str | None = None) -> None:
    """Hard-link the pinned workbook into ``raw/`` after verifying its sha256."""
    os.makedirs(raw_dir, exist_ok=True)
    root = Path(data_root or os.environ["DATA_ROOT"]) / RAW_DIR_REL
    dest = osp.join(raw_dir, SI_XLSX)
    os.makedirs(osp.dirname(dest), exist_ok=True)
    link_verified(root / SI_XLSX, dest, SI_XLSX_SHA256)


class _Jervis2019LimoneneDataset(ExperimentDataset):
    """Shared base: one limonene fold-change table of Jervis 2019, under DH10B."""

    organism = Organism.ecoli

    REFERENCE_STRAIN: ClassVar[Literal["DH10B"]] = REFERENCE_STRAIN
    TABLE: ClassVar[TableSpec]

    def __init__(
        self,
        root: str,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; no genome is read, the released symbols are stored as released."""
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
        """The one deposited supplementary workbook (Tables S2 and S4)."""
        return [SI_XLSX]

    def download(self) -> None:
        """Link the pinned workbook into ``raw/`` after verifying its sha256."""
        _link_mirror_file(self.raw_dir)
        log.info("Jervis 2019 workbook linked into %s", self.raw_dir)

    @post_process
    def process(self) -> None:
        """Build one metabolite record per released clone row; write LMDB."""
        verify_raw_files(self.raw_dir, {SI_XLSX: SI_XLSX_SHA256})
        spec = self.TABLE
        rows = read_table(osp.join(self.raw_dir, SI_XLSX), spec)
        reference = MetaboliteExperimentReference(
            dataset_name=self.name,
            genome_reference=dh10b_reference(),
            environment_reference=environment(),
            phenotype_reference=reference_phenotype(spec),
        )
        pub = Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for row in rows:
                record = experiment(self.name, spec, row)
                txn.put(
                    f"{idx}".encode(), self._intern_record(record, reference, pub, itxn)
                )
                idx += 1
        env.close()
        interned_env.close()

        accounting = BuildAccounting(
            dataset=self.name,
            sheet=spec.sheet,
            source_rows=len(rows),
            kept_records=idx,
            dropped_records=len(rows) - idx,
            notes=[
                f"every sequenced {spec.control}-library clone row of {spec.sheet} is a "
                f"record ({spec.n_expected} in all); nothing is dropped",
                "each varied gene carries its realized per-clone RBS sequence and that "
                "gene's predicted TIR (au, RBS Library Calculator v2.0); the construct "
                "is episomal so placement is a typed gap and no genome is read",
                "limonene is stored under its released name with a typed inchikey gap; "
                "the value is a fold change relative to the control, one 1 mL "
                "deep-well-plate culture per clone (n=1)",
                "the GitHub training/prediction CSVs (si/si3) are the same clones in a "
                "modeling representation or model predictions, and the 5/25 mL "
                "rescreens are a different scale, so neither is a record of this table",
            ],
        )
        accounting.check()
        with open(
            osp.join(self.preprocess_dir, "build_accounting.json"), "w"
        ) as handle:
            handle.write(accounting.model_dump_json(indent=2))
        log.info(
            "Jervis2019 %s: %d records under their released clone ids", self.name, idx
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


@register_dataset
class LimoneneFoldChangePglLibJervis2019Dataset(_Jervis2019LimoneneDataset):
    """Jervis 2019 Table S2: limonene fold change of 60 sequenced pGLlib clones."""

    organism = Organism.ecoli
    TABLE: ClassVar[TableSpec] = TABLE_S2

    def __init__(
        self,
        root: str = "data/torchcell/limonene_fold_change_pgllib_jervis2019",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the pGLlib limonene fold-change dataset."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)


@register_dataset
class LimoneneFoldChangePmvaLibJervis2019Dataset(_Jervis2019LimoneneDataset):
    """Jervis 2019 Table S4: limonene fold change of 39 sequenced pMVAlib clones."""

    organism = Organism.ecoli
    TABLE: ClassVar[TableSpec] = TABLE_S4

    def __init__(
        self,
        root: str = "data/torchcell/limonene_fold_change_pmvalib_jervis2019",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the pMVAlib limonene fold-change dataset."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)


# --------------------------------------------------------------------------- #
# Verification: the L0-L3 record gate plus the mirror-workbook cross-check
# --------------------------------------------------------------------------- #
def _mirror_table_path(data_root: str | None = None) -> Path:
    """The pinned supplementary workbook in this key's raw mirror."""
    root = Path(data_root or os.environ["DATA_ROOT"]) / RAW_DIR_REL
    return root / SI_XLSX


def _rbs_signature(experiment: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    """A clone's identity: its (gene, realized RBS sequence) pairs, sorted.

    The RBS variants of one table share their gene set and perturbation type, so a
    genotype keyed on those alone would collapse every clone to one strain. The realized
    RBS sequence is what tells the clones apart, so it is what the record is keyed on.
    """
    return tuple(
        sorted(
            (str(p["systematic_gene_name"]), str(p["rbs_sequence"]))
            for p in experiment["genotype"]["perturbations"]
        )
    )


def _mirror_signature(row: CloneRow) -> tuple[tuple[str, str], ...]:
    """The same (gene, RBS sequence) identity read back from a mirror clone row."""
    return tuple(sorted((token, seq) for token, (seq, _tir) in row.rbs.items()))


def verify_build(
    dataset_root: str, data_root: str, spec: TableSpec
) -> VerificationReport:
    """Assemble the L0-L4 report for one Jervis 2019 limonene fold-change table.

    ``spec`` names the released table the built store came from (``TABLE_S2`` for the
    pGLlib clones or ``TABLE_S4`` for the pMVA2lib clones). L4 host-gene containment is
    added by the bacterial family runner; this function supplies L0-L3 and the
    cross-check that every stored fold change is its mirror-workbook cell.
    """
    from torchcell.verification.runners import load_records

    records = [dict(record) for record in load_records(dataset_root)]
    experiments = [record["experiment"] for record in records]
    phenotypes = [experiment["phenotype"] for experiment in experiments]
    references = [record["reference"]["phenotype_reference"] for record in records]
    name = osp.basename(osp.normpath(dataset_root))
    provenance = Provenance(
        source_uri=f"{RAW_DIR_REL}/{SI_XLSX}",
        citation_key=CITATION_KEY,
        sha256=SI_XLSX_SHA256,
        method=(
            f"{spec.sheet} of the pinned supplementary workbook: one limonene "
            f"fold-change record per sequenced {spec.control}-library clone row "
            "(n=1 deep-well-plate culture, no released SD)"
        ),
    )
    report = VerificationReport(dataset_name=name, provenance=provenance)
    report.add(l0_structural(experiments, MetaboliteExperiment.model_validate))
    report.add(l1_count(len(records), spec.n_expected))

    signatures = [_rbs_signature(experiment) for experiment in experiments]
    rows = read_table(_mirror_table_path(data_root), spec)
    mirror_signatures = [_mirror_signature(row) for row in rows]
    # Distinct released clones can carry the same per-gene RBS sequences (different
    # clone ids, different measured values), so a signature is not a unique key; the
    # stored and released clone sets are compared as multisets.
    n_shared = len(signatures) - len(set(signatures))
    report.add(
        LevelResult(
            level=Level.L1,
            name="one_record_per_sequenced_clone",
            passed=Counter(signatures) == Counter(mirror_signatures)
            and len(signatures) == len(rows),
            message=(
                f"{len(signatures)} records against {len(rows)} released clone rows; "
                f"{len(set(signatures))} unique per-gene RBS-sequence signatures, "
                f"{n_shared} records repeat a signature released under another clone id"
            ),
            details={
                "n_unique": len(set(signatures)),
                "n_records": len(signatures),
                "n_repeated_signature": n_shared,
            },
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
            "each_record_is_one_n1_culture_against_a_unit_reference",
            all(
                set(p["metabolite_level"]) == {PRODUCT_NAME}
                and p["n_replicates"] == {PRODUCT_NAME: 1}
                and p["metabolite_level_se"] is None
                and p["measurement_type"] == spec.measurement_type
                and set(r["metabolite_level"]) == {PRODUCT_NAME}
                and abs(float(r["metabolite_level"][PRODUCT_NAME]) - 1.0) <= 1e-12
                and r["measurement_type"] == spec.measurement_type
                for p, r in zip(phenotypes, references, strict=True)
            ),
            detail=(
                "a record stores one limonene fold change at n=1 with no dispersion, "
                "and its reference is the control plasmid at fold change 1.0"
            ),
        )
    )

    report.add(
        l3_convention(
            "every_record_joins_a_mirror_clone_by_its_rbs_sequences",
            Counter(signatures) == Counter(mirror_signatures),
            detail=(
                f"{len(signatures)} stored RBS-sequence signatures against "
                f"{len(rows)} {spec.sheet} clone rows re-read from the mirror, "
                "equal as multisets"
            ),
        )
    )
    # Clones that share a signature are paired by sorted value within the signature.
    stored_by_sig: dict[Any, list[float]] = {}
    for sig, p in zip(signatures, phenotypes, strict=True):
        stored_by_sig.setdefault(sig, []).append(
            float(p["metabolite_level"][PRODUCT_NAME])
        )
    mirror_by_sig: dict[Any, list[float]] = {}
    for sig, row in zip(mirror_signatures, rows, strict=True):
        mirror_by_sig.setdefault(sig, []).append(row.fold_change)
    pairs = [
        ((sig, i), a, b)
        for sig, vals in stored_by_sig.items()
        for i, (a, b) in enumerate(
            zip(sorted(vals), sorted(mirror_by_sig.get(sig, [])), strict=False)
        )
    ]
    report.add(
        l4_cross_source(pairs, tol=1e-9).model_copy(
            update={"name": "stored_fold_change_is_the_mirror_workbook_cell"}
        )
    )

    out = osp.join(dataset_root, "preprocess", "verification_report.json")
    os.makedirs(osp.dirname(out), exist_ok=True)
    with open(out, "w") as handle:
        handle.write(report.model_dump_json(indent=2))
    return report


def _build(data_root: str | None = None) -> None:
    """Build both datasets into ``$DATA_ROOT`` and print their record counts."""
    load_dotenv()
    root = data_root or os.environ["DATA_ROOT"]
    for cls in (
        LimoneneFoldChangePglLibJervis2019Dataset,
        LimoneneFoldChangePmvaLibJervis2019Dataset,
    ):
        dataset = cls(root=osp.join(root, "data/torchcell", cls.TABLE.sheet))
        log.info("built %d records for %s", len(dataset), cls.__name__)
        dataset.close_lmdb()


if __name__ == "__main__":
    _build()
