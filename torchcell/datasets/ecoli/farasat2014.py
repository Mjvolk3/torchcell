# torchcell/datasets/ecoli/farasat2014
# [[torchcell.datasets.ecoli.farasat2014]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/ecoli/farasat2014
# Test file: tests/torchcell/datasets/ecoli/test_farasat2014.py
"""Farasat 2014 neurosporene specific productivities of RBS-tuned crtEBI pathways.

Farasat et al. 2014 (Mol Syst Biol 10:731, doi 10.15252/msb.20134955, citation key
``farasatEfficientSearchMapping2014``) built a sequence-expression-activity map for a
3-enzyme carotenoid (neurosporene) biosynthesis pathway in E. coli by varying the
synthetic ribosome binding site (RBS) controlling each of crtE, crtB and crtI on a
ColE1 pBAD plasmid and measuring each variant's neurosporene specific productivity. One
dataset class, :class:`NeurosporeneProductivityFarasat2014Dataset`, serves every
released crtEBI RBS-library variant as a :class:`SpecificProductivityExperiment`.

WHAT THE RELEASE CARRIES, AND WHAT THIS LOADER STORES. The paper releases neurosporene
specific productivities (ug/gDCW/h) for crtEBI RBS-library variants in three
supplementary tables that share one measurement type, one perturbation structure and
one growth condition:

- Supplementary Table S7 (``si/si18.xlsx``): 73 Search-mode variants (plasmid pIF6).
- Supplementary Table S9 (``si/si20.xlsx``): 19 interpolation-test variants.
- Supplementary Table S11 (``si/si22.xlsx``): 28 Zoom-mode variants (plasmid pIF7).

120 records in all. Each is one pathway variant: the EcHW2f chassis (MG1655-derived)
carrying a pBAD crtEBI operon whose three enzymes' synthetic RBSs set the released
per-enzyme predicted translation initiation rates (TIR, au, RBS Calculator v1.1), with
the measured neurosporene specific productivity (ug/gDCW/h) its phenotype. Nothing is
dropped: every row of all three tables is a record.

WHAT THE PAPER RELEASES THAT THIS CLASS DOES NOT STORE, with counts, because a
held-out row is never silent. Three further neurosporene tables are DIFFERENT
experiments, not held-out rows of this one, and would be their own loaders:

- Supplementary Table S12 (``si/si23.xlsx``): 4 pathway variants under a tunable
  P_lacO1 promoter across an IPTG series. The perturbation adds a promoter and the
  environment adds a varying inducer dose, so the genotype x environment structure is
  not this class's single pBAD condition.
- Supplementary Table S14 (``si/si25.xlsx``): balanced and imbalanced pathways at 16
  genomic dxs expression levels. The perturbation adds a fourth enzyme (dxs), so the
  genotype structure is not crtEBI alone.
- Supplementary Fig S6: the best variant's productivity under optimized media/aeration
  (441 ug/gDCW/h), a single point in a different medium, with no released table.

THE PRODUCT IS NEUROSPORENE, STORED UNDER ITS RELEASED NAME. ``resolved_compound`` does
not resolve neurosporene to an InChIKey (candidate gate G5 recorded the gap), so the
product ``Compound`` carries a typed gap on ``inchikey`` and the released name
"neurosporene". The genome never gates a record: the heterologous crtE/crtB/crtI
symbols are stored verbatim and no annotation is read.

THE MEASUREMENT IS A BIOMASS-SPECIFIC PRODUCTIVITY, NOT A TITER. The released number is
neurosporene mass per dry cell weight per hour (Methods: "Neurosporene content was
calculated by normalizing neurosporene production by dry cell weight. Neurosporene
productivity was determined by dividing by 7 h."), a different physical quantity from a
titer (a concentration) and from a volumetric productivity (per culture volume). It is
a :class:`SpecificProductivityPhenotype`, the leaf added for this physical measurement.
The ``std`` column is a sample standard deviation over the ``number of repeats``
replicate cultures (Fig 4A/4E captions: "averages and standard deviations from at least
three measurements" / "from two measurements"); the derived SE follows.
"""

from __future__ import annotations

import logging
import os
import os.path as osp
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
from torchcell.datamodels.media import LB
from torchcell.datamodels.schema import (
    BacterialGeneNamespace,
    Concentration,
    ConcentrationUnit,
    CultureEnvironment,
    CultureFormat,
    EndpointRule,
    Experiment,
    ExperimentReference,
    Genotype,
    Localization,
    PreCulture,
    PreCultureSource,
    RbsVariantPathwayPerturbation,
    ReferenceGenome,
    SampleUnit,
    SmallMoleculePerturbation,
    SpecificProductivityExperiment,
    SpecificProductivityExperimentReference,
    SpecificProductivityPhenotype,
    SpecificProductivityUnit,
    StrainBackground,
    Temperature,
    UncertaintyType,
)
from torchcell.datasets.bacteria_common import assembly_reference
from torchcell.datasets.dataset_registry import register_dataset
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
CITATION_KEY: Final = "farasatEfficientSearchMapping2014"
DOI: Final = "10.15252/msb.20134955"
TITLE: Final = (
    "Efficient search, mapping, and optimization of multi-protein genetic systems in "
    "diverse bacteria"
)

RAW_DIR_REL: Final = f"torchcell-raw/{CITATION_KEY}"
DATASET_SLUG: Final = "neurosporene_productivity_farasat2014"
DEV_TREE_RELPATH: Final = f"data/torchcell/{DATASET_SLUG}"

#: The host-genome namespace the pBAD crtEBI construct was built in (EcHW2f is a
#: MG1655 derivative); crtE/crtB/crtI are heterologous symbols, so the host-identifier
#: cross-check never fires on them.
NAMESPACE: BacterialGeneNamespace = "ecoli_k12_mg1655_bnumber"
REFERENCE_STRAIN: Literal["MG1655"] = "MG1655"
ASSEMBLY_SET: Final = "ecoli_K12_MG1655_ASM584v2"
CHASSIS_STRAIN: Final = "EcHW2f"

PATHWAY_NAME: Final = "neurosporene biosynthesis (crtEBI)"
SOURCE_ORGANISM: Final = "Rhodobacter sphaeroides 2.4.1"
PROMOTER: Final = "araC-pBAD"
PATHWAY_GENES: Final = ("crtE", "crtB", "crtI")
RBS_CALCULATOR: Final = "RBS Calculator v1.1"
QUANTIFICATION: Final = "hot acetone extraction and spectrophotometry (A470)"

#: The OCR of the article body, cited by every quote below.
PAPER_MD: Final = "paper.md"
PAPER_MD_SHA256: Final = (
    "70a48ae4644667da5e9216d456162b45a62afb152e3c8b77cfddbb0a8ac931a3"
)
#: The Supplementary Table Legends, which name the TIR predictor.
SI_LEGENDS_MD: Final = "si/si30.md"
SI_LEGENDS_SHA256: Final = (
    "f61b4855179046ad2182a56ad5aa557f60462c425b22966834fe0a182ee2bbe6"
)


class TableSpec(BaseModel):
    """One released supplementary table of crtEBI neurosporene productivities."""

    model_config = ConfigDict(frozen=True)

    table: str
    filename: str
    sha256: str
    #: The clone plasmid/cassette name of every variant in this table; ``None`` when the
    #: release names no per-variant construct for the table.
    construct_name: str | None
    #: True when the table prints a per-variant plasmid id (Table S7 does).
    has_plasmid_column: bool
    #: Expected released data-row count, for the count proof.
    n_expected: int


#: The three tables, in release order. ``si/si18.xlsx`` = S7, ``si/si20.xlsx`` = S9,
#: ``si/si22.xlsx`` = S11.
TABLES: Final = (
    TableSpec(
        table="S7",
        filename="si/si18.xlsx",
        sha256="b1ab3bec290fdbdf232281ac9771f9cd7b98617e0c9edf3cb17ab3412c653289",
        construct_name="pIF6",
        has_plasmid_column=True,
        n_expected=73,
    ),
    TableSpec(
        table="S9",
        filename="si/si20.xlsx",
        sha256="b89239f3a97fc6ef5e2ada947688e31962282755011bcceeb2ee91c26e221fda",
        construct_name=None,
        has_plasmid_column=False,
        n_expected=19,
    ),
    TableSpec(
        table="S11",
        filename="si/si22.xlsx",
        sha256="59913b237583dc477fe54613772c56c0e6c0e2fcf8bc8dc60248a62e8ccd259f",
        construct_name="pIF7",
        has_plasmid_column=False,
        n_expected=28,
    ),
)

EXPECTED_RECORDS: Final = sum(spec.n_expected for spec in TABLES)  # 120

#: Column indices (0-based within the openpyxl row tuple) shared by all three tables.
#: The productivity block sits at the same offsets; only the id columns before it
#: differ (S7 carries index + plasmid, S9/S11 carry index alone).
_COL_CRTE: Final = 3
_COL_CRTB: Final = 4
_COL_CRTI: Final = 5
_COL_PRODUCTIVITY: Final = 6
_COL_STD: Final = 7
_COL_CV: Final = 8
_COL_N: Final = 9


# --------------------------------------------------------------------------- #
# Verbatim source quotes (audit anchors)
# --------------------------------------------------------------------------- #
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


Q_CHASSIS: Final = _paper_quote(
    CHASSIS_STRAIN, "transformed into E. coli MG1655-derived EcHW2f strain"
)
Q_SOURCE_ORGANISM: Final = _paper_quote(
    SOURCE_ORGANISM,
    "crtEBI-coding sequences originated from Rhodobacter sphaeroides 2.4.1 and were "
    "codon-optimized",
)
Q_ASSAY: Final = _paper_quote(
    QUANTIFICATION,
    "Neurosporene content was calculated by normalizing neurosporene production by dry "
    "cell weight. Neurosporene productivity was determined by dividing by 7 h.",
)
Q_MEDIA: Final = _paper_quote(
    "LB Miller + 50 ug/ml chloramphenicol + 10 mM arabinose, 7 h",
    "dissolved in fresh LB miller (50 lg/ml chloramphenicol, and 10 mM arabinose), and "
    "grown for another 7 h",
)
Q_PRECULTURE: Final = _paper_quote(
    "16 h at 30 C, 250 RPM in 5 ml culture tubes",
    "pathway variants were incubated for 16 h at 30°C, 250 RPM orbital shaking in 5 ml "
    "culture tubes",
)
Q_TIR_METHOD: Final = SourcedValue(
    value=RBS_CALCULATOR,
    provenance=Provenance(
        source_uri=SI_LEGENDS_MD, citation_key=CITATION_KEY, sha256=SI_LEGENDS_SHA256
    ),
    quote="Translation initiation rates are predicted using RBS Calculator v1.1",
)

#: Temperature, agitation and durations of the production condition.
TEMPERATURE_C: Final = 30.0
SHAKING_RPM: Final = 250.0
WORKING_VOLUME_UL: Final = 5000.0
PRODUCTION_HOURS: Final = 7.0
PRECULTURE_HOURS: Final = 16.0
CHLORAMPHENICOL_UG_PER_ML: Final = 50.0
ARABINOSE_MM: Final = 10.0


# --------------------------------------------------------------------------- #
# Reading the released tables
# --------------------------------------------------------------------------- #
class VariantRow(BaseModel):
    """One released crtEBI pathway variant: its identity, TIRs and productivity."""

    model_config = ConfigDict(frozen=True)

    table: str
    record_id: str
    construct_name: str | None
    #: Predicted translation initiation rate (au) of each gene's RBS, keyed by gene.
    tir_au: dict[str, float]
    #: True when a gene's TIR carried the GTG-start-codon marker (S9 asterisk).
    gtg_start: dict[str, bool]
    productivity: float
    std: float
    cv_percent: float
    n_repeats: int


def _parse_tir(value: Any) -> tuple[float, bool]:
    """Parse a translation-rate cell to (au, gtg_start).

    S9 prints some CrtE rates as strings with a thousands comma and a trailing ``*``
    (``'1,046*'``), the marker the table's footnote reads "the in-frame GTG start codon
    had a higher translation initiation rate than ATG start codon". The GTG TIR is the
    value used, so it is the stored number; the marker is kept as a flag.
    """
    if isinstance(value, (int, float)):
        return float(value), False
    text = str(value).strip()
    gtg = text.endswith("*")
    text = text.rstrip("*").replace(",", "").strip()
    return float(text), gtg


def _is_data_row(cells: list[Any], id_index: int) -> bool:
    """A data row has an integer index and a numeric (or parseable) CrtE rate."""
    if id_index >= len(cells) or not isinstance(cells[id_index], int):
        return False
    if _COL_CRTE >= len(cells) or cells[_COL_CRTE] is None:
        return False
    try:
        _parse_tir(cells[_COL_CRTE])
    except (TypeError, ValueError):
        return False
    return True


def read_table(path: str | Path, spec: TableSpec) -> list[VariantRow]:
    """Read every released data row of one table, in file order."""
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook.active
        rows = [list(row) for row in sheet.iter_rows(values_only=True)]
    finally:
        workbook.close()
    id_index = 1 if spec.has_plasmid_column else 2
    out: list[VariantRow] = []
    for cells in rows:
        if not _is_data_row(cells, id_index):
            continue
        index = int(cells[id_index])
        if spec.has_plasmid_column:
            plasmid = str(cells[2]).strip()
            record_id = f"{spec.table}:{plasmid}"
        else:
            record_id = f"{spec.table}:{index}"
        tir: dict[str, float] = {}
        gtg: dict[str, bool] = {}
        for gene, col in zip(PATHWAY_GENES, (_COL_CRTE, _COL_CRTB, _COL_CRTI)):
            au, is_gtg = _parse_tir(cells[col])
            tir[gene] = au
            gtg[gene] = is_gtg
        out.append(
            VariantRow(
                table=spec.table,
                record_id=record_id,
                construct_name=spec.construct_name,
                tir_au=tir,
                gtg_start=gtg,
                productivity=float(cells[_COL_PRODUCTIVITY]),
                std=float(cells[_COL_STD]),
                cv_percent=float(cells[_COL_CV]),
                n_repeats=int(cells[_COL_N]),
            )
        )
    if len(out) != spec.n_expected:
        raise RuntimeError(
            f"table {spec.table} ({spec.filename}) read {len(out)} rows, "
            f"not the {spec.n_expected} released"
        )
    return out


def read_all_tables(raw_dir: str | Path) -> list[VariantRow]:
    """Every crtEBI RBS-variant row across S7, S9 and S11, in release order."""
    raw = Path(raw_dir)
    rows: list[VariantRow] = []
    for spec in TABLES:
        rows.extend(read_table(raw / spec.filename, spec))
    return rows


# --------------------------------------------------------------------------- #
# Record construction (no genome tier is read here)
# --------------------------------------------------------------------------- #
def product_compound() -> Any:
    """The product neurosporene, under its released name with its typed inchikey gap."""
    return resolved_compound("neurosporene")


def _placement_gap() -> ProvenanceGap:
    """No per-variant construct sequence is deposited (only the degenerate library)."""
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        looked_in=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="the Methods and Supplementary Tables S2, S6, S10",
        ),
        note="the SI deposits the degenerate RBS library template (Tables S6, S10), not "
        "each clone's realized RBS sequence, so no per-variant construct bytes exist to "
        "pin; the released per-variant value is the predicted translation rate",
    )


def rbs_perturbation(gene: str, tir_au: float) -> RbsVariantPathwayPerturbation:
    """One heterologous crtEBI enzyme with its RBS's predicted translation rate."""
    return RbsVariantPathwayPerturbation(
        systematic_gene_name=gene,
        perturbed_gene_name=gene,
        gene_namespace=NAMESPACE,
        pathway_name=PATHWAY_NAME,
        source_organism=SOURCE_ORGANISM,
        is_heterologous=True,
        localization=Localization.episomal_replicon,
        construct_name=None,
        promoter_name=PROMOTER,
        copy_number=1.0,
        placement=None,
        predicted_translation_initiation_rate_au=tir_au,
        translation_rate_prediction_method=RBS_CALCULATOR,
        provenance_gaps=[_placement_gap()],
    )


def genotype(row: VariantRow) -> Genotype:
    """The variant's genotype: one RBS-tuned perturbation per crtEBI enzyme."""
    return Genotype(
        perturbations=[
            rbs_perturbation(gene, row.tir_au[gene]) for gene in PATHWAY_GENES
        ]
    )


def _aerobicity_gap() -> ProvenanceGap:
    """The paper names agitation (250 RPM) but no oxygen regime word."""
    return ProvenanceGap(
        field="aerobicity",
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="Methods, neurosporene productivity assay",
        ),
        note="the production culture is shaken at 250 RPM in 5 ml tubes, but the Methods "
        "state no oxygen regime (aerobic/anaerobic/microaerobic) in words",
    )


def environment() -> CultureEnvironment:
    """The single production condition every variant shares: 7 h LB + pBAD induction.

    LB Miller with 50 ug/ml chloramphenicol and 10 mM arabinose (the pBAD inducer), at
    30 C, 250 RPM, in 5 ml culture tubes, measured over the 7 h post-induction period.
    The 16 h LB outgrowth that precedes it is the ``pre_culture``.
    """
    return CultureEnvironment(
        media=LB,
        temperature=Temperature(value=TEMPERATURE_C),
        culture_format=CultureFormat(
            vessel="5 ml culture tube",
            working_volume_ul=WORKING_VOLUME_UL,
            shaking_rpm=SHAKING_RPM,
            endpoint=EndpointRule.fixed_duration,
            provenance=[Q_MEDIA, Q_PRECULTURE],
        ),
        pre_culture=PreCulture(
            source=PreCultureSource.timed_culture,
            medium=LB,
            duration_hours=PRECULTURE_HOURS,
            provenance=[Q_PRECULTURE],
        ),
        perturbations=[
            SmallMoleculePerturbation(
                compound=resolved_compound("arabinose"),
                concentration=Concentration(
                    value=ARABINOSE_MM, unit=ConcentrationUnit.millimolar
                ),
            ),
            SmallMoleculePerturbation(
                compound=resolved_compound("chloramphenicol"),
                concentration=Concentration(
                    value=CHLORAMPHENICOL_UG_PER_ML, unit=ConcentrationUnit.ug_per_ml
                ),
            ),
        ],
        aerobicity=None,
        duration_hours=PRODUCTION_HOURS,
        provenance_gaps=[_aerobicity_gap()],
    )


def phenotype(row: VariantRow) -> SpecificProductivityPhenotype:
    """The measured neurosporene specific productivity, with its sample SD and n."""
    return SpecificProductivityPhenotype(
        product=product_compound(),
        specific_productivity=row.productivity,
        specific_productivity_unit=SpecificProductivityUnit.ug_per_gdcw_per_h,
        specific_productivity_uncertainty=row.std,
        specific_productivity_uncertainty_type=UncertaintyType.sample_sd,
        n_samples=row.n_repeats,
        sample_unit=SampleUnit.biological_replicate,
        replicate_id=None,
        quantification_method=QUANTIFICATION,
    )


def chassis_background() -> StrainBackground:
    """The EcHW2f chassis: a MG1655-derived MAGE strain carrying the pBAD crtEBI plasmid.

    ``genotype_statement`` is Supplementary Table S2's verbatim EcHW2f row; MG1655 is
    the pinned reference the strain is an edit against. No alleles are typed: the source
    states only the genotype string, and the genome never gates a record.
    """
    return StrainBackground(
        name=CHASSIS_STRAIN,
        reference_strain=REFERENCE_STRAIN,
        assembly_set=ASSEMBLY_SET,
        parents=["MG1655"],
        construction=(
            "MG1655-derived MAGE strain (Wang et al. 2009) carrying a ColE1 pBAD "
            "crtEBI combinatorial-library plasmid"
        ),
        genotype_statement="K12 MG1655 λ-prophage::bioA/bioB, KanR::mutS",
        alleles=[],
        provenance=[Q_CHASSIS],
    )


def chassis_reference(data_root: str | None = None) -> ReferenceGenome:
    """The EcHW2f chassis pinned to the MG1655 GenBank assembly."""
    return assembly_reference(
        REFERENCE_STRAIN, background=chassis_background(), data_root=data_root
    )


def _specific_productivity_gap() -> ProvenanceGap:
    """No baseline neurosporene productivity is released for a parent strain."""
    return ProvenanceGap(
        field="specific_productivity",
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="Methods and Supplementary Tables S7, S9, S11",
        ),
        note="the release states no neurosporene specific productivity for a parent or "
        "pathway-free chassis; the base E. coli makes no neurosporene but that rate is "
        "not measured, so it is a typed gap rather than a guessed zero",
    )


def reference_phenotype() -> SpecificProductivityPhenotype:
    """The baseline phenotype: a typed absence, since no parent rate is released."""
    return SpecificProductivityPhenotype(
        product=product_compound(),
        specific_productivity=None,
        specific_productivity_unit=SpecificProductivityUnit.ug_per_gdcw_per_h,
        provenance_gaps=[_specific_productivity_gap()],
    )


def experiment(dataset_name: str, row: VariantRow) -> SpecificProductivityExperiment:
    """One variant's specific-productivity experiment (genotype + condition + rate)."""
    return SpecificProductivityExperiment(
        dataset_name=dataset_name,
        genotype=genotype(row),
        environment=environment(),
        phenotype=phenotype(row),
    )


class BuildAccounting(BaseModel):
    """What the build read, what it kept and what it declined, written to preprocess."""

    dataset: str
    source_rows: int
    kept_records: int
    dropped_records: int
    per_table: dict[str, int]
    notes: list[str]

    def check(self) -> None:
        """Every released row of the three tables is a record; nothing is dropped."""
        if self.kept_records + self.dropped_records != self.source_rows:
            raise RuntimeError(
                f"{self.kept_records} kept + {self.dropped_records} dropped is not the "
                f"{self.source_rows} source rows"
            )
        if self.dropped_records != 0:
            raise RuntimeError("this build declines no released row")


def _link_mirror_files(raw_dir: str, data_root: str | None = None) -> None:
    """Hard-link each pinned table into ``raw/`` after verifying its sha256."""
    os.makedirs(raw_dir, exist_ok=True)
    root = Path(data_root or os.environ["DATA_ROOT"]) / RAW_DIR_REL
    for spec in TABLES:
        dest = osp.join(raw_dir, spec.filename)
        os.makedirs(osp.dirname(dest), exist_ok=True)
        link_verified(root / spec.filename, dest, spec.sha256)


@register_dataset
class NeurosporeneProductivityFarasat2014Dataset(ExperimentDataset):
    """Farasat 2014 neurosporene specific productivities of 120 crtEBI RBS variants."""

    organism = Organism.ecoli

    REFERENCE_STRAIN: ClassVar[Literal["MG1655"]] = REFERENCE_STRAIN

    def __init__(
        self,
        root: str = DEV_TREE_RELPATH,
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
        return SpecificProductivityExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return SpecificProductivityExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The three deposited supplementary tables (S7, S9, S11)."""
        return [spec.filename for spec in TABLES]

    def download(self) -> None:
        """Link the pinned tables into ``raw/`` after verifying their sha256."""
        _link_mirror_files(self.raw_dir)
        log.info("Farasat 2014 tables linked into %s", self.raw_dir)

    @post_process
    def process(self) -> None:
        """Build one specific-productivity record per released variant; write LMDB."""
        verify_raw_files(self.raw_dir, {spec.filename: spec.sha256 for spec in TABLES})
        rows = read_all_tables(self.raw_dir)
        reference = SpecificProductivityExperimentReference(
            dataset_name=self.name,
            genome_reference=chassis_reference(),
            environment_reference=environment(),
            phenotype_reference=reference_phenotype(),
        )
        pub = self._publication()

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for row in rows:
                record = experiment(self.name, row)
                txn.put(
                    f"{idx}".encode(), self._intern_record(record, reference, pub, itxn)
                )
                idx += 1
        env.close()
        interned_env.close()

        accounting = BuildAccounting(
            dataset=self.name,
            source_rows=len(rows),
            kept_records=idx,
            dropped_records=len(rows) - idx,
            per_table={spec.table: spec.n_expected for spec in TABLES},
            notes=[
                "nothing is dropped: every released crtEBI RBS-variant row of "
                "Supplementary Tables S7 (73), S9 (19) and S11 (28) is a record, 120 "
                "in all",
                "each variant's three crtEBI enzymes carry their released predicted "
                "translation initiation rate (au, RBS Calculator v1.1); the realized "
                "per-variant RBS sequence is not released, so it is a typed placement "
                "gap and no genome is read",
                "Supplementary Tables S12 (promoter/IPTG series) and S14 (dxs "
                "balancing) and Supplementary Fig S6 (optimized media) are different "
                "experiments, not records of this single-condition crtEBI class",
            ],
        )
        accounting.check()
        with open(
            osp.join(self.preprocess_dir, "build_accounting.json"), "w"
        ) as handle:
            handle.write(accounting.model_dump_json(indent=2))
        log.info(
            "Farasat2014 neurosporene: %d records across S7/S9/S11 under their "
            "released ids",
            idx,
        )

    @staticmethod
    def _publication() -> Any:
        """This paper, by DOI (the mirror records no PubMed id)."""
        from torchcell.datamodels.schema import Publication

        return Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


def _build(data_root: str | None = None) -> None:
    """Build the dataset into ``$DATA_ROOT`` and print its record count."""
    load_dotenv()
    root = osp.join(data_root or os.environ["DATA_ROOT"], DEV_TREE_RELPATH)
    dataset = NeurosporeneProductivityFarasat2014Dataset(root=root)
    log.info("built %d records at %s", len(dataset), root)
    dataset.close_lmdb()


if __name__ == "__main__":
    _build()
