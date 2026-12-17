# torchcell/datasets/ecoli/fong2005
# [[torchcell.datasets.ecoli.fong2005]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/ecoli/fong2005
# Test file: tests/torchcell/datasets/ecoli/test_fong2005.py
"""Fong 2005 growth-coupled lactate: Table I of the article is the whole release.

Fong et al. 2005 (Biotechnol. Bioeng., doi:10.1002/bit.20542, citation key
``fongSilicoDesignAdaptive2005c``) built three OptKnock-designed gene-deletion strains
of E. coli K-12 MG1655 and adaptively evolved them under anaerobic conditions in M9 +
2 g/L glucose for 60 days, yielding 11 evolved lactate-production lineages. The only
per-strain release is Table I, printed in the article body; the mirror holds no
supplement. Three dataset classes split Table I by the physical measurement:

- :class:`LactateTiterFong2005Dataset` -- ``ProductTiterExperiment``, the lactate titer
  (g/L) columns.
- :class:`LactateSecretionRateFong2005Dataset` -- ``SpecificProductivityExperiment``,
  the lactate secretion rate (mmol/g-DW.h) columns.
- :class:`GrowthRateFong2005Dataset` -- ``EnvironmentResponseExperiment``
  (``MeasurementType.growth_rate``, ``units="1/h"``), the growth rate (1/h) columns.

THE DATA IS A MIN AND A MAX PER STRAIN, STORED AS TWO RECORDS. Table I's note states
"Minimum (Min) and maximum (Max) values for each parameter are the minimum and maximum
values occurring for a given strain throughout the course of evolution." Each stated Min
and each stated Max is a real measured value the strain exhibited at a (unstated) point
in the 60-day evolution, so both are stored, one record each. They are not replicate
cultures, so ``replicate_id`` is None on both; they are kept distinct by their values,
which differ for every evolved lineage (the experiment node id is the sha256 of the
whole record, value included). Which of a strain's two records is the Min and which the
Max is the value ordering and is also written verbatim to ``preprocess/table1_rows.csv``
beside its source row, so nothing released is lost.

THE GENES ARE STORED AS RELEASED SYMBOLS, NOT RESOLVED TO b-NUMBERS. Fong names the
deleted genes by symbol (``pta``, ``adhE``, ``pfkA``, ``glk``); the Methods state that
"only the major isozyme, pfkA" was deleted from the two ``pfk`` designs, so ``pfkA`` is
the stored symbol. Each is a :class:`ReleasedIdentifierPerturbation`
(``identifier_kind='gene symbol'``, ``released_kind=deletion``) on the MG1655 host
namespace: no annotation is consulted, and the join of a symbol to a b-number is a
downstream act over the gene set (owner rule of 2026-10-12, the data is the data). The
host is ``ecoli_k12_mg1655_bnumber`` because "The wild-type E. coli strain K12 MG1655
(ATCC# 700926) was used as the starting strain for all experiments."

PARALLEL LINEAGES OF ONE DESIGN ARE DISTINCT STRAINS. Table I lists 5 ``pta-adhE``, 3
``pta-pfk`` and 3 ``pta-adhE-pfk-glk`` lineages, independently evolved. Their designed
genotype repeats within a design, but each is a different evolved isolate with its own
(unsequenced) accumulated mutations, so ``strain_label`` (``"pta-adhE 1"``..) rides on
every perturbation and keeps the lineages distinct genotypes.

THE EVOLVED MUTATIONS ARE NOT INVENTED. Fong sequenced none of the evolved lineages, so
each genotype is the designed deletions only; the accumulated mutations are unknown, not
written. The genome_reference is the unevolved MG1655 assembly.

THE WILD TYPE IS BOTH A RECORD AND THE REFERENCE. Table I's "Unevolved wild-type" row
states only the Max of each parameter (its Min cells are blank), so it contributes one
record per dataset (max GR 0.48, max titer 0.0, max secretion 0.0, each verbatim) with
an empty genotype, and the same released values are the ``phenotype_reference`` of every
record in that dataset (the Foo 2014 precedent, where the control is both).

GLUCOSE UPTAKE RATE IS MEASURED BUT NOT RELEASED PER STRAIN. The Methods say the batch
assay measured growth rate, glucose uptake rate and by-product secretion rate, but
Table I carries no glucose-uptake column (the figures show only per-design averages), so
no glucose-uptake record is stored. The three released columns are the three datasets.

UNCERTAINTY IS A BOUND, NOT A TYPED PER-VALUE STATISTIC. The only error statement is
Table I's note, "Error of less than 5% in all parameters was determined through replicate
testing." That is a relative bound across all parameters, not a per-value SD, SE or CI,
and ``UncertaintyType`` has no member for it, so the uncertainty fields are typed
``ProvenanceGap``s rather than a guessed statistic; the note is recorded in the ledger.

THE SECRETION RATE IS A MOLAR SPECIFIC PRODUCTIVITY. The lactate secretion rate
(mmol/g-DW.h) is a biomass-specific product formation rate, the physical quantity
``SpecificProductivityPhenotype`` holds, expressed on a molar basis. The molar unit
``SpecificProductivityUnit.mmol_per_gdcw_per_h`` is added for it, so the released number
is stored verbatim rather than converted to the existing mass unit.
"""

from __future__ import annotations

import logging
import os
import os.path as osp
from collections.abc import Callable
from typing import Any, ClassVar, Literal

import pandas as pd
from pydantic import BaseModel
from tqdm import tqdm

from torchcell.data import (
    ExperimentDataset,
    Organism,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import M9_GLUCOSE_FONG2005
from torchcell.datamodels.schema import (
    Compound,
    ConcentrationUnit,
    CultureEnvironment,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    EnvironmentResponsePhenotype,
    Experiment,
    ExperimentReference,
    Genotype,
    MeasurementType,
    ProductTiterExperiment,
    ProductTiterExperimentReference,
    ProductTiterPhenotype,
    Publication,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SpecificProductivityExperiment,
    SpecificProductivityExperimentReference,
    SpecificProductivityPhenotype,
    SpecificProductivityUnit,
    Temperature,
)
from torchcell.datasets.bacteria_common import assembly_reference
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.verification.report import Provenance
from torchcell.verification.sourced import ProvenanceGap, ProvenanceGapReason

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

DOI = "10.1002/bit.20542"
CITATION_KEY = "fongSilicoDesignAdaptive2005c"
TITLE = (
    "In silico design and adaptive evolution of Escherichia coli for production of "
    "lactic acid"
)
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"

#: The article OCR in the raw mirror. Table I lives in the article body, so every value
#: and quote below is a substring of these sha256-pinned bytes.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "384ec92b3ba6b1637c93efbc005401ded1e0f6a1c343efec670ce1e9cf2eb88c"

NAMESPACE: Literal["ecoli_k12_mg1655_bnumber"] = "ecoli_k12_mg1655_bnumber"
REFERENCE_STRAIN: Literal["MG1655"] = "MG1655"
HOST_SPECIES = "Escherichia coli"
#: The product, resolved to the shared lactic-acid compound entity (the paper names the
#: product both "lactate" and "lactic acid"; one entity joins every lactate record).
PRODUCT_NAME = "lactic acid"
TEMPERATURE_C = 37.0
AEROBICITY = "anaerobic"

#: Table I's "Unevolved wild-type" row (Min cells blank), verbatim.
_Q_WILD_TYPE_ROW = "| Unevolved wild-type |  | 0.48 |  | 0.0 |  | 0.0 |"
#: Table I's twelve data rows, verbatim: the stored values are parsed OUT of these
#: pinned bytes, so a drifted OCR fails the quote check before any value is used. Column
#: order after the strain label: Min GR, Max GR, Min titer, Max titer, Min secretion,
#: Max secretion (a blank cell is a column the row does not release).
_TABLE1_ROWS: tuple[str, ...] = (
    _Q_WILD_TYPE_ROW,
    "| pta-adhE 1 | 0.19 | 0.25 | 1.25 | 1.66 | 22.9 | 30.6 |",
    "| pta-adhE 2 | 0.19 | 0.25 | 1.25 | 1.75 | 20.5 | 30.0 |",
    "| pta-adhE 3 | 0.19 | 0.28 | 1.25 | 1.67 | 22.8 | 34.9 |",
    "| pta-adhE 4 | 0.18 | 0.26 | 1.25 | 1.69 | 22.1 | 30.6 |",
    "| pta-adhE 5 | 0.16 | 0.24 | 1.25 | 1.66 | 17.0 | 31.6 |",
    "| pta-pfk 1 | 0.09 | 0.26 | 0.91 | 1.32 | 8.2 | 16.6 |",
    "| pta-pfk 2 | 0.09 | 0.26 | 0.90 | 1.32 | 8.2 | 20.2 |",
    "| pta-pfk 3 | 0.09 | 0.26 | 0.85 | 1.32 | 8.2 | 17.7 |",
    "| pta-adhE-pfk-glk 1 | 0.11 | 0.24 | 0.88 | 1.32 | 9.6 | 17.4 |",
    "| pta-adhE-pfk-glk 2 | 0.12 | 0.25 | 0.87 | 1.32 | 10.5 | 18.6 |",
    "| pta-adhE-pfk-glk 3 | 0.12 | 0.26 | 0.87 | 1.32 | 10.6 | 19.7 |",
)
#: The caption and the uncertainty note, verbatim, re-read before any value is used.
_Q_CAPTION = (
    "Table I. Phenotype measurements for individual strains on 2 g/L glucose minimal "
    "medium with designed evolution strains designated by deleted genes."
)
_Q_UNCERTAINTY = (
    "Error of less than 5% in all parameters was determined through replicate testing."
)
_Q_PFKA = "only the major isozyme, pfkA"
_Q_HOST = (
    "The wild-type E. coli strain K12 MG1655 (ATCC# 700926) was used as the starting "
    "strain for all experiments."
)

WILD_TYPE_LABEL = "Unevolved wild-type"
#: Each strain DESIGN (the label with its trailing lineage number removed) and the gene
#: symbols it deletes, as released. ``pfk`` is ``pfkA`` by the Methods (:data:`_Q_PFKA`).
DESIGN_GENES: dict[str, tuple[str, ...]] = {
    "pta-adhE": ("pta", "adhE"),
    "pta-pfk": ("pta", "pfkA"),
    "pta-adhE-pfk-glk": ("pta", "adhE", "pfkA", "glk"),
}

_UNCERTAINTY_NOTE = (
    "Table I states only 'Error of less than 5% in all parameters was determined "
    "through replicate testing' (verbatim), a relative bound across all parameters, "
    "not a per-value SD, SE or CI; UncertaintyType has no member for a relative bound, "
    "so the uncertainty is a typed gap rather than a guessed statistic. The Min and Max "
    "are timecourse extremes, not an average over replicates, and the paper states no "
    "replicate count or what one replicate is, so n_samples and sample_unit are typed "
    "gaps too."
)


class Table1Row(BaseModel):
    """One parsed Table I row: the strain, its genes and its stated values."""

    strain: str
    design: str | None
    genes: tuple[str, ...]
    growth_rate_min: float | None
    growth_rate_max: float | None
    titer_min: float | None
    titer_max: float | None
    secretion_min: float | None
    secretion_max: float | None
    quote: str


def _cell(value: str) -> float | None:
    """A Table I cell: a float, or None when the cell is blank."""
    value = value.strip()
    return None if value == "" else float(value)


def _design_of(strain: str) -> tuple[str | None, tuple[str, ...]]:
    """(design, gene symbols) for a strain label; (None, ()) for the wild type."""
    if strain == WILD_TYPE_LABEL:
        return None, ()
    design = strain.rsplit(" ", 1)[0]
    if design not in DESIGN_GENES:
        raise ValueError(f"unknown Fong 2005 strain design in {strain!r}")
    return design, DESIGN_GENES[design]


def parse_table1() -> list[Table1Row]:
    """Parse Table I from the module's verbatim rows into typed records."""
    rows: list[Table1Row] = []
    for raw in _TABLE1_ROWS:
        cells = [c.strip() for c in raw.strip().strip("|").split("|")]
        if len(cells) != 7:
            raise ValueError(f"Table I row has {len(cells)} cells, expected 7: {raw!r}")
        strain = cells[0]
        design, genes = _design_of(strain)
        rows.append(
            Table1Row(
                strain=strain,
                design=design,
                genes=genes,
                growth_rate_min=_cell(cells[1]),
                growth_rate_max=_cell(cells[2]),
                titer_min=_cell(cells[3]),
                titer_max=_cell(cells[4]),
                secretion_min=_cell(cells[5]),
                secretion_max=_cell(cells[6]),
                quote=raw,
            )
        )
    return rows


def _paper_md_path(data_root: str | None = None) -> str:
    """Absolute path of the pinned article OCR in the raw mirror."""
    root = data_root or os.environ["DATA_ROOT"]
    return osp.join(root, RAW_DIR_REL, PAPER_MD)


def verify_paper_quotes(data_root: str | None = None) -> int:
    """Re-read every verbatim quote out of the pinned ``paper.md`` bytes.

    Verifies the sha256 first, then that every row, the caption, the uncertainty note,
    the pfkA statement and the host statement are substrings of the pinned bytes.
    Returns the number of quotes checked.
    """
    path = _paper_md_path(data_root)
    verify_raw_files(osp.dirname(path), {PAPER_MD: PAPER_MD_SHA256})
    text = open(path, encoding="utf-8").read()
    quotes = (*_TABLE1_ROWS, _Q_CAPTION, _Q_UNCERTAINTY, _Q_PFKA, _Q_HOST)
    for quote in quotes:
        if quote not in text:
            raise ValueError(
                f"quote not found in pinned {PAPER_MD}: {quote!r}; the OCR has drifted"
            )
    return len(quotes)


def publication() -> Publication:
    """This paper, by DOI (the mirror manifest records no PubMed id)."""
    return Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")


def product() -> Compound:
    """The lactic-acid product entity every lactate record joins on."""
    compound = resolved_compound(PRODUCT_NAME)
    if compound.inchikey is None:
        raise RuntimeError(
            f"{PRODUCT_NAME!r} no longer resolves to a compound with an InChIKey"
        )
    return compound


def _deletion(gene: str, strain_label: str) -> ReleasedIdentifierPerturbation:
    """One designed gene deletion, stored as the released gene symbol."""
    return ReleasedIdentifierPerturbation(
        systematic_gene_name=gene,
        perturbed_gene_name=gene,
        gene_namespace=NAMESPACE,
        identifier_kind="gene symbol",
        strain_label=strain_label,
        released_kind=ReleasedKind.deletion,
    )


def genotype(row: Table1Row) -> Genotype:
    """The genotype of one strain: its designed deletions, or empty for the wild type."""
    return Genotype(perturbations=[_deletion(gene, row.strain) for gene in row.genes])


def environment() -> CultureEnvironment:
    """The single anaerobic M9 + 2 g/L glucose condition every record shares."""
    return CultureEnvironment(
        media=M9_GLUCOSE_FONG2005,
        temperature=Temperature(value=TEMPERATURE_C),
        aerobicity=AEROBICITY,
    )


def _gap(field: str, data_root: str | None = None) -> ProvenanceGap:
    """A typed absence of a per-value uncertainty, pointing at the pinned bytes."""
    return ProvenanceGap(
        field=field,
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="Table I and its note",
            page="Table I",
        ),
        note=_UNCERTAINTY_NOTE,
    )


def titer_phenotype(titer_g_per_l: float) -> ProductTiterPhenotype:
    """One stated lactate titer in g/L, with the typed uncertainty absences."""
    return ProductTiterPhenotype(
        product=product(),
        titer=titer_g_per_l,
        titer_unit=ConcentrationUnit.g_per_l,
        provenance_gaps=[
            _gap("titer_uncertainty"),
            _gap("titer_uncertainty_type"),
            _gap("n_samples"),
            _gap("sample_unit"),
        ],
    )


def secretion_phenotype(rate_mmol: float) -> SpecificProductivityPhenotype:
    """One stated lactate secretion rate in mmol/g-DW.h, with typed uncertainty gaps."""
    return SpecificProductivityPhenotype(
        product=product(),
        specific_productivity=rate_mmol,
        specific_productivity_unit=SpecificProductivityUnit.mmol_per_gdcw_per_h,
        provenance_gaps=[
            _gap("specific_productivity_uncertainty"),
            _gap("specific_productivity_uncertainty_type"),
            _gap("n_samples"),
            _gap("sample_unit"),
        ],
    )


def growth_rate_phenotype(rate_per_h: float) -> EnvironmentResponsePhenotype:
    """One stated absolute growth rate in 1/h, with the typed dispersion absences."""
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.growth_rate,
        environment_response=rate_per_h,
        units="1/h",
        provenance_gaps=[
            ProvenanceGap(
                field="assay_type",
                reason=ProvenanceGapReason.not_reported_by_primary,
                looked_in=Provenance(
                    source_uri=PAPER_MD,
                    citation_key=CITATION_KEY,
                    sha256=PAPER_MD_SHA256,
                    method="Materials and Methods, Phenotype Assessment",
                    page="Phenotype Assessment",
                ),
                note="the A600-over-time growth rate is a reading of the batch curve; "
                "no AssayType member is a released fact",
            ),
            _gap("environment_response_se"),
            _gap("environment_response_uncertainty"),
            _gap("environment_response_uncertainty_type"),
        ],
    )


#: One dataset's quantity: the two column accessors, the phenotype builder, the wild-type
#: reference value, and the extreme labels, so the three datasets share one build loop.
class _Quantity(BaseModel):
    """A column pair of Table I and how to turn a stated cell into a record."""

    model_config = {"arbitrary_types_allowed": True}

    name: str
    min_attr: str
    max_attr: str
    build: Callable[[float], Any]
    reference_value: float


def _quantities() -> dict[str, _Quantity]:
    return {
        "titer": _Quantity(
            name="titer",
            min_attr="titer_min",
            max_attr="titer_max",
            build=titer_phenotype,
            reference_value=0.0,
        ),
        "secretion": _Quantity(
            name="secretion",
            min_attr="secretion_min",
            max_attr="secretion_max",
            build=secretion_phenotype,
            reference_value=0.0,
        ),
        "growth_rate": _Quantity(
            name="growth_rate",
            min_attr="growth_rate_min",
            max_attr="growth_rate_max",
            build=growth_rate_phenotype,
            reference_value=0.48,
        ),
    }


def _link_paper_md(raw_dir: str) -> None:
    """Hard-link the pinned ``paper.md`` into ``raw/`` after verifying its sha256."""
    os.makedirs(raw_dir, exist_ok=True)
    source = os.path.join(os.environ["DATA_ROOT"], RAW_DIR_REL, PAPER_MD)
    link_verified(source, osp.join(raw_dir, PAPER_MD), PAPER_MD_SHA256)


class _Fong2005Dataset(ExperimentDataset):
    """Shared build for one Table I quantity; subclasses set the quantity and classes."""

    organism = Organism.ecoli
    REFERENCE_STRAIN: ClassVar[Literal["MG1655"]] = REFERENCE_STRAIN

    #: Subclass hooks.
    QUANTITY: ClassVar[str]
    EXPERIMENT_CLASS: ClassVar[type[Experiment]]
    REFERENCE_CLASS: ClassVar[type[ExperimentReference]]
    EXPECTED_RECORDS: ClassVar[int] = 23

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
        return self.EXPERIMENT_CLASS

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return self.REFERENCE_CLASS

    @property
    def raw_file_names(self) -> list[str]:
        """The pinned article OCR, which carries Table I."""
        return [PAPER_MD]

    def download(self) -> None:
        """Link ``paper.md`` into ``raw/`` after verifying it against its pin."""
        _link_paper_md(self.raw_dir)
        log.info("Fong 2005 paper.md linked into %s", self.raw_dir)

    @post_process
    def process(self) -> None:
        """Build one record per stated Min and Max of this quantity; write LMDB."""
        verify_paper_quotes()
        quantity = _quantities()[self.QUANTITY]
        rows = parse_table1()
        shared_environment = environment()
        reference = self.REFERENCE_CLASS(
            dataset_name=self.name,
            genome_reference=assembly_reference(REFERENCE_STRAIN),
            environment_reference=shared_environment,
            phenotype_reference=quantity.build(quantity.reference_value),
        )
        pub = publication()

        ledger: list[dict[str, Any]] = []
        records: list[tuple[Genotype, Any]] = []
        for row in rows:
            row_genotype = genotype(row)
            for extreme, attr in (
                ("min", quantity.min_attr),
                ("max", quantity.max_attr),
            ):
                value = getattr(row, attr)
                if value is None:
                    continue
                records.append((row_genotype, quantity.build(value)))
                ledger.append(
                    {
                        "strain": row.strain,
                        "design": row.design,
                        "genes": ";".join(row.genes),
                        "quantity": quantity.name,
                        "extreme": extreme,
                        "value": value,
                        "quote": row.quote,
                    }
                )

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for idx, (row_genotype, phenotype) in enumerate(
                tqdm(records, desc=f"fong2005-{self.QUANTITY}")
            ):
                experiment = self.EXPERIMENT_CLASS(
                    dataset_name=self.name,
                    genotype=row_genotype,
                    environment=shared_environment,
                    phenotype=phenotype,
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, reference, pub, itxn),
                )
        env.close()
        interned_env.close()

        pd.DataFrame(ledger).to_csv(
            osp.join(self.preprocess_dir, "table1_rows.csv"), index=False
        )
        log.info("Fong 2005 %s: %d records", self.QUANTITY, len(records))

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""


@register_dataset
class LactateTiterFong2005Dataset(_Fong2005Dataset):
    """Fong 2005 lactate titers (g/L): the Min and Max per strain, plus the wild type."""

    organism = Organism.ecoli
    QUANTITY = "titer"
    EXPERIMENT_CLASS = ProductTiterExperiment
    REFERENCE_CLASS = ProductTiterExperimentReference

    def __init__(
        self,
        root: str = "data/torchcell/lactate_titer_fong2005",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize at the dev-tree root of this store."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProductTiterExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProductTiterExperimentReference


@register_dataset
class LactateSecretionRateFong2005Dataset(_Fong2005Dataset):
    """Fong 2005 lactate secretion rates (mmol/g-DW.h): the Min and Max per strain."""

    organism = Organism.ecoli
    QUANTITY = "secretion"
    EXPERIMENT_CLASS = SpecificProductivityExperiment
    REFERENCE_CLASS = SpecificProductivityExperimentReference

    def __init__(
        self,
        root: str = "data/torchcell/lactate_secretion_rate_fong2005",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize at the dev-tree root of this store."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return SpecificProductivityExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return SpecificProductivityExperimentReference


@register_dataset
class GrowthRateFong2005Dataset(_Fong2005Dataset):
    """Fong 2005 absolute growth rates (1/h): the Min and Max per strain."""

    organism = Organism.ecoli
    QUANTITY = "growth_rate"
    EXPERIMENT_CLASS = EnvironmentResponseExperiment
    REFERENCE_CLASS = EnvironmentResponseExperimentReference

    def __init__(
        self,
        root: str = "data/torchcell/growth_rate_fong2005",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize at the dev-tree root of this store."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return EnvironmentResponseExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return EnvironmentResponseExperimentReference
