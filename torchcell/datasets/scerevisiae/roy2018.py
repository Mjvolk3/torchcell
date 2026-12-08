# torchcell/datasets/scerevisiae/roy2018
# [[torchcell.datasets.scerevisiae.roy2018]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/roy2018
# Test file: tests/torchcell/datasets/scerevisiae/test_roy2018.py
"""Roy 2018 Supplementary Table 2: OD600 growth of individual SEC14 variants +/- NPPM.

Roy et al. 2018 (Nat Biotechnol 36:512-520, doi:10.1038/nbt.4137, citation key
``royMultiplexedPrecisionGenome2018``) validated the MAGESTIC SEC14 drug-resistance
screen by reconstructing 11 ``SEC14`` (YMR079W) amino-acid variants one at a time in the
strain ``DHY214`` and following each culture's OD600 in a Tecan GENios plate reader over
~20 h, with and without 8 uM of the Sec14 inhibitor NPPM ``4130-1276``. The reader's raw
absorbance trace for every well is released in Supplementary Table 2 (``si3.xlsx``,
sheet ``OD measurements``), the one per-record value table the paper deposits: the
saturation screen (Fig. 4c) and the natural-variant screen (Fig. 5) are released only as
raw reads in ENA ``PRJEB23616``, with no per-variant value table in the mirror.

WHAT IS STORED. One ``EnvironmentResponseExperiment`` per released OD600 cell: 84 well
columns x 89 plate-reader cycles = 7,476 records, ``MeasurementType.optical_density``
(absolute absorbance, unnormalized), ``AssayType.liquid_od_growth``. The cycle's elapsed
time (``Secs`` / 3600) is ``Environment.duration_hours``, so one well's 89 readings are
89 records that differ only in that time, the way an induction time course keys its
arrays. The well label is the record's ``replicate_id``, which keeps the 2-4 clones of
one variant (e.g. ``A1``..``A4`` for A104D) distinct.

IDENTITY, as released. Each SEC14 variant is a ``NamedAllelePerturbation`` on
``YMR079W`` (``perturbed_gene_name`` ``SEC14``, ``allele_name`` the variant verbatim,
e.g. ``A104D``, ``strain_id`` ``DHY214``); the paper names the amino-acid change and
states it introduced no accompanying synonymous change, so no nucleotide coordinate is
released to key a called-variant leaf. The empty guide-vector (``EV``) wells are the WT
strain and are stored with an empty genotype. NPPM wells (ReadMe rows A-D) carry a
``SmallMoleculePerturbation`` of ``4130-1276`` at 8 uM; its InChIKey is a typed
``ProvenanceGap`` because the vendor code resolves to no structure. No-chemical wells
(rows E-H) carry no environment perturbation.

THE REFERENCE IS A TYPED GAP. The parent/WT single OD600 is not released as a reference
value (the WT is the EV wells, stored as their own records), so each environment's
reference carries a ``ProvenanceGap`` on ``environment_response``, as Baba 2006's growth
loader does.

COUNTS. Supplementary Table 2 carries 84 well columns x 89 cycles = 7,476 numeric OD600
cells, all stored, so 7,476 records (42 NPPM wells, 42 no-chemical wells). No row is
dropped, collapsed or deduplicated.

NOT STORED (other data the paper carries, each out of scope for this per-record value
table): the SEC14 saturation heatmap (Fig. 4c) and the RM11 natural-variant fold-changes
(Fig. 5), released only as raw ENA reads under ``PRJEB23616``; Supplementary Table 1
(``si2.pdf``), 24 per-plate ADE2-locus colony counts and NGS percentages for the
LexA-Fkh1 donor-recruitment method validation, an editing-efficiency assay rather than a
gene->phenotype measurement; ``si1.docx``, the supplementary figures, whose Supplementary
Tables 3 (an ANOVA summary) and 4 (the edit genotype of 15 sequenced clones) carry no
phenotype value.

Uncertainty: one reading per well per cycle, no per-value dispersion, so the uncertainty
fields are typed gaps and ``n_samples`` is 1 (one well).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import os.path as osp
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar, Final

import openpyxl
from pydantic import BaseModel, ConfigDict

from torchcell.data import (
    ExperimentDataset,
    Organism,
    check_manifest_pin,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import YPD_LIQUID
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
    Genotype,
    MeasurementType,
    NamedAllelePerturbation,
    Publication,
    ReferenceGenome,
    SampleUnit,
    SmallMoleculePerturbation,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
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

CITATION_KEY: Final = "royMultiplexedPrecisionGenome2018"
DOI: Final = "10.1038/nbt.4137"
DOI_URL: Final = f"https://doi.org/{DOI}"
TITLE: Final = (
    "Multiplexed precision genome editing with trackable genomic barcodes in yeast"
)
RAW_DIR_REL: Final = f"torchcell-raw/{CITATION_KEY}"
LIBRARY_DIR_REL: Final = f"torchcell-library/{CITATION_KEY}"
DATASET_ROOT_REL: Final = "data/torchcell/sec14_growth_roy2018"

#: The one consumed raw file: Supplementary Table 2, sheet "OD measurements".
SI3_RELPATH: Final = "si/si3.xlsx"
SI3_BASENAME: Final = "si3.xlsx"
SI3_SHA256: Final = "4bd0ea6c79a2b07d1391e0f69c48388430f4199a6f5522878964e0dea8c248c1"
OD_SHEET: Final = "OD measurements"
#: The sheet's four leading non-well columns, verbatim, in order.
META_HEADERS: Final = ("Cycle_Header", "Secs", "hours", "Temp")

#: The MinerU OCR of the publisher PDF the paper quotes are cut from.
PAPER_MD: Final = "paper.md"
PAPER_MD_SHA256: Final = (
    "be40456141e8532641ccf0eaaa867d7a2091d07262b84272894c4d0ba8b6ddea"
)

SEC14_SYSTEMATIC: Final = "YMR079W"
SEC14_COMMON: Final = "SEC14"
BACKGROUND_STRAIN: Final = "DHY214"
NPPM_CODE: Final = "4130-1276"
EV_LABEL: Final = "EV"
NPPM_SUFFIX: Final = "-8uM"
NPPM_MICROMOLAR: Final = 8.0

UNITS: Final = "OD600 (absorbance at 600 nm of a 100-ul culture in a 96-well plate)"

#: Build oracles, measured on the pinned sheet.
EXPECTED_WELLS: Final = 84
EXPECTED_CYCLES: Final = 89
EXPECTED_RECORDS: Final = EXPECTED_WELLS * EXPECTED_CYCLES  # 7,476
#: Per-plate rows of Supplementary Table 1 (si2.pdf, OCR si/si2.md), counted on the
#: OCR text; not stored (an editing-efficiency validation, not a gene->phenotype value).
SUPP_TABLE_1_PLATE_ROWS: Final = 24
#: The 11 reconstructed variants the paper names, plus the EV control.
EXPECTED_VARIANTS: Final = frozenset(
    {
        "A104C", "A104D", "A104V", "A104Y", "E124F", "E124G",
        "E124M", "E124R", "L126C", "L126E", "L126I",
    }
)  # fmt: skip


# --------------------------------------------------------------------------- #
# Verbatim quotes
# --------------------------------------------------------------------------- #
def _paper(
    value: Any, quote: str, *, page: str, note: str | None = None
) -> SourcedValue:
    """Bind a value to a verbatim quote in the sha256-pinned paper OCR mirror.

    Every per-record environment fact is sourced here, not from the xlsx ReadMe, so the
    quote is a substring of greppable text the audit can verify; the ReadMe states the
    same facts (YPD, 8 uM 4130-1276, EV = WT) but lives in a binary workbook.
    """
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
            page=page,
        ),
    )


_METHODS_PAGE: Final = "Online Methods, 'Validation of SEC14 variants'"
_Q_MEDIA: Final = (
    "plus empty vector (EV) controls were cultured to saturation overnight in YPD "
    "liquid media"
)
_Q_DOSE: Final = (
    "either in the absence or presence of $8 \\mu \\mathrm { M } 4 1 3 0 { - } 1 2 7 6$"
)
_Q_READOUT: Final = (
    "monitored in a GENios plate reader (Tecan) by taking OD600 measurements every"
)
_Q_GENE: Final = (
    "the essential eukaryotic gene SEC14 (YMR079W) with amino acid substitutions"
)
_Q_STRAIN: Final = (
    "Briefly, the strain DHY214 was transformed with a plasmid expressing both "
    "constitutive Cas9 and a guide RNA directed to the SEC14 locus"
)

SOURCED_VALUES: Final[dict[str, SourcedValue]] = {
    "media": _paper(
        "YPD",
        _Q_MEDIA,
        page=_METHODS_PAGE,
        note="rich YPD liquid, 100 ul per 96-well; the EV wells are the WT strain and "
        "are stored with an empty genotype",
    ),
    "nppm_dose": _paper(
        NPPM_MICROMOLAR,
        _Q_DOSE,
        page=_METHODS_PAGE,
        note="8 uM 4130-1276 for the NPPM wells (ReadMe rows A-D); the no-chemical "
        "wells (rows E-H) carry no environment perturbation",
    ),
    "readout": _paper("OD600", _Q_READOUT, page=_METHODS_PAGE),
    "gene": _paper(SEC14_SYSTEMATIC, _Q_GENE, page="Results, 'Saturation editing'"),
    "strain": _paper(BACKGROUND_STRAIN, _Q_STRAIN, page=_METHODS_PAGE),
}

_SI3_LOOKED_IN: Final = Provenance(
    source_uri=SI3_RELPATH,
    citation_key=CITATION_KEY,
    sha256=SI3_SHA256,
    page="Supplementary Table 2, sheet 'OD measurements'",
)
_PAPER_LOOKED_IN: Final = Provenance(
    source_uri=PAPER_MD,
    citation_key=CITATION_KEY,
    sha256=PAPER_MD_SHA256,
    method="Results and Online Methods read in full",
)


def _gap(
    field: str, note: str, looked_in: Provenance = _PAPER_LOOKED_IN
) -> ProvenanceGap:
    return ProvenanceGap(
        field=field,
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=looked_in,
        note=note,
    )


#: Per-record gaps: a single reading has no dispersion to state.
RECORD_GAPS: Final = (
    _gap(
        "environment_response_uncertainty",
        "one OD600 per well per cycle; no per-value dispersion is released",
        looked_in=_SI3_LOOKED_IN,
    ),
    _gap(
        "environment_response_se",
        "no dispersion is released to reduce to an SE",
        looked_in=_SI3_LOOKED_IN,
    ),
)
#: The GENios reader setpoint is not stated; the logged Temp column spans 29.7-30.2 C.
#: The 30 C the Methods state elsewhere belongs to the Infinite-reader 48-well assays.
TEMPERATURE_GAP: Final = _gap(
    "temperature",
    "no growth-temperature setpoint is stated; the sheet's logged reader Temp column "
    "ranges 29.7-30.2 C",
    looked_in=_SI3_LOOKED_IN,
)
REFERENCE_VALUE_GAP: Final = _gap(
    "environment_response",
    "the parent/WT single OD600 is not released as a reference value; the EV control "
    "wells are the WT and are stored as their own records",
    looked_in=_SI3_LOOKED_IN,
)


# --------------------------------------------------------------------------- #
# Reading Supplementary Table 2
# --------------------------------------------------------------------------- #
class WellColumn(BaseModel):
    """One well column of the OD sheet: its header parsed into its released parts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    header: str
    well: str
    variant: str
    nppm: bool


class OdTable(BaseModel):
    """The parsed OD sheet: well columns, per-cycle elapsed seconds, and the OD matrix."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    wells: tuple[WellColumn, ...]
    seconds: tuple[int, ...]
    #: ``od[cycle_index][well_index]`` as released, same order as ``wells``.
    od: tuple[tuple[float, ...], ...]


def _parse_header(header: str) -> WellColumn:
    """``A1-A104D-8uM`` -> (well A1, variant A104D, nppm True); no variant has a '-'."""
    parts = header.split("-")
    if len(parts) not in (2, 3):
        raise ValueError(f"unparsable well header {header!r}")
    nppm = len(parts) == 3
    if nppm and parts[2] != "8uM":
        raise ValueError(f"unexpected concentration in {header!r}")
    return WellColumn(header=header, well=parts[0], variant=parts[1], nppm=nppm)


def read_od_table(path: str | Path) -> OdTable:
    """Read the ``OD measurements`` sheet into a typed, fully populated table."""
    workbook = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    if OD_SHEET not in workbook.sheetnames:
        raise ValueError(f"{path} has no {OD_SHEET!r} sheet")
    sheet = workbook[OD_SHEET]
    rows = [list(row) for row in sheet.iter_rows(values_only=True)]
    workbook.close()
    if not rows:
        raise ValueError("the OD sheet is empty")
    header = [str(cell) for cell in rows[0]]
    if tuple(header[: len(META_HEADERS)]) != META_HEADERS:
        raise ValueError(f"unexpected leading headers {header[: len(META_HEADERS)]!r}")
    wells = tuple(_parse_header(h) for h in header[len(META_HEADERS) :])
    seconds: list[int] = []
    od: list[tuple[float, ...]] = []
    for row in rows[1:]:
        secs = row[1]
        if not isinstance(secs, (int, float)):
            raise ValueError(f"non-numeric Secs cell {secs!r}")
        seconds.append(int(secs))
        values = row[len(META_HEADERS) :]
        if len(values) != len(wells):
            raise ValueError("a data row's width does not match the header")
        cycle: list[float] = []
        for cell in values:
            if not isinstance(cell, (int, float)):
                raise ValueError(f"non-numeric OD cell {cell!r}")
            cycle.append(float(cell))
        od.append(tuple(cycle))
    return OdTable(wells=wells, seconds=tuple(seconds), od=tuple(od))


# --------------------------------------------------------------------------- #
# Environments, genotypes and records (pure)
# --------------------------------------------------------------------------- #
def _nppm_perturbation() -> SmallMoleculePerturbation:
    """8 uM of the Sec14 inhibitor NPPM 4130-1276 (vendor code; InChIKey gapped)."""
    return SmallMoleculePerturbation(
        compound=resolved_compound(NPPM_CODE, known_proprietary=True),
        concentration=Concentration(
            value=NPPM_MICROMOLAR, unit=ConcentrationUnit.micromolar
        ),
    )


def environment(seconds: int, *, nppm: bool) -> Environment:
    """Liquid YPD at the cycle's elapsed time; the growth temperature is a typed gap."""
    return Environment(
        media=YPD_LIQUID,
        temperature=None,
        duration_hours=seconds / 3600.0,
        perturbations=[_nppm_perturbation()] if nppm else [],
        provenance_gaps=[TEMPERATURE_GAP],
    )


def genotype(variant: str) -> Genotype:
    """An ``EV`` well is the WT (empty genotype); else the named SEC14 allele."""
    if variant == EV_LABEL:
        return Genotype(perturbations=[])
    return Genotype(
        perturbations=[
            NamedAllelePerturbation(
                systematic_gene_name=SEC14_SYSTEMATIC,
                perturbed_gene_name=SEC14_COMMON,
                allele_name=variant,
                strain_id=BACKGROUND_STRAIN,
            )
        ]
    )


def phenotype(value: float, well: str) -> EnvironmentResponsePhenotype:
    """One released OD600 reading, verbatim, with its typed gaps."""
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.optical_density,
        assay_type=AssayType.liquid_od_growth,
        environment_response=value,
        units=UNITS,
        n_samples=1,
        sample_unit=SampleUnit.biological_replicate,
        replicate_id=well,
        provenance_gaps=list(RECORD_GAPS),
    )


def reference_phenotype() -> EnvironmentResponsePhenotype:
    """The parent's OD600 in this condition: not released, a typed gap on the value."""
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.optical_density,
        assay_type=AssayType.liquid_od_growth,
        environment_response=None,
        units=UNITS,
        provenance_gaps=[REFERENCE_VALUE_GAP, *RECORD_GAPS],
    )


# --------------------------------------------------------------------------- #
# The dataset
# --------------------------------------------------------------------------- #
@register_dataset
class Sec14GrowthRoy2018Dataset(ExperimentDataset):
    """Roy 2018 Supplementary Table 2: 7,476 released OD600 readings of SEC14 variants."""

    organism = Organism.scerevisiae

    REFERENCE_STRAIN: ClassVar[str] = BACKGROUND_STRAIN

    def __init__(
        self,
        root: str = DATASET_ROOT_REL,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize at the dev-tree root; it keys every record by the released names."""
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
        """The one consumed file, Supplementary Table 2."""
        return [SI3_BASENAME]

    def download(self) -> None:
        """Link Supplementary Table 2 from the raw mirror after verifying its sha256."""
        data_root = os.environ["DATA_ROOT"]
        recorded = _manifest_sha256(data_root, SI3_RELPATH)
        check_manifest_pin(SI3_RELPATH, recorded, SI3_SHA256)
        os.makedirs(self.raw_dir, exist_ok=True)
        src = Path(data_root) / RAW_DIR_REL / SI3_RELPATH
        if not src.exists():
            raise RuntimeError(f"required raw artifact missing from mirror: {src}")
        link_verified(src, osp.join(self.raw_dir, SI3_BASENAME), SI3_SHA256)

    @post_process
    def process(self) -> None:
        """One record per released OD600 cell; write the LMDB and the ledgers."""
        verify_raw_files(self.raw_dir, {SI3_BASENAME: SI3_SHA256})
        table = read_od_table(osp.join(self.raw_dir, SI3_BASENAME))
        self._check_shape(table)

        genome_reference = ReferenceGenome(
            species="Saccharomyces cerevisiae",
            strain=BACKGROUND_STRAIN,
            assembly_set=SGD_S288C_R64,
            assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
        )
        publication = Publication(doi=DOI, doi_url=DOI_URL)

        #: Cache the per-(cycle, nppm) environment and reference; interning dedups them.
        environments: dict[tuple[int, bool], Environment] = {}
        references: dict[tuple[int, bool], EnvironmentResponseExperimentReference] = {}

        def env_for(secs: int, nppm: bool) -> Environment:
            key = (secs, nppm)
            if key not in environments:
                environments[key] = environment(secs, nppm=nppm)
            return environments[key]

        def ref_for(secs: int, nppm: bool) -> EnvironmentResponseExperimentReference:
            key = (secs, nppm)
            if key not in references:
                references[key] = EnvironmentResponseExperimentReference(
                    dataset_name=self.name,
                    genome_reference=genome_reference,
                    environment_reference=env_for(secs, nppm).model_copy(),
                    phenotype_reference=reference_phenotype(),
                )
            return references[key]

        genotypes = {w.header: genotype(w.variant) for w in table.wells}

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env_lmdb, interned_env = self._open_write_lmdb(
            osp.join(self.processed_dir, "lmdb")
        )
        index = 0
        with env_lmdb.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for cycle_idx, secs in enumerate(table.seconds):
                for well_idx, well in enumerate(table.wells):
                    experiment = EnvironmentResponseExperiment(
                        dataset_name=self.name,
                        genotype=genotypes[well.header],
                        environment=env_for(secs, well.nppm),
                        phenotype=phenotype(table.od[cycle_idx][well_idx], well.well),
                    )
                    txn.put(
                        f"{index}".encode(),
                        self._intern_record(
                            experiment, ref_for(secs, well.nppm), publication, itxn
                        ),
                    )
                    index += 1
        env_lmdb.close()
        interned_env.close()
        if index != EXPECTED_RECORDS:
            raise RuntimeError(f"wrote {index} records, expected {EXPECTED_RECORDS}")
        self._write_ledgers(table, index)
        log.info("Roy 2018 SEC14 growth: %d records", index)

    @staticmethod
    def _check_shape(table: OdTable) -> None:
        """The pinned sheet is 84 wells x 89 cycles, 11 named variants plus EV."""
        if len(table.wells) != EXPECTED_WELLS:
            raise RuntimeError(f"{len(table.wells)} wells, expected {EXPECTED_WELLS}")
        if len(table.seconds) != EXPECTED_CYCLES:
            raise RuntimeError(
                f"{len(table.seconds)} cycles, expected {EXPECTED_CYCLES}"
            )
        variants = {w.variant for w in table.wells if w.variant != EV_LABEL}
        if variants != EXPECTED_VARIANTS:
            raise RuntimeError(f"variant set {sorted(variants)} is not the pinned 11")
        if not any(w.variant == EV_LABEL for w in table.wells):
            raise RuntimeError("no EV control well found")

    def _write_ledgers(self, table: OdTable, n_records: int) -> None:
        """The accounting ledger (with counts) and the sourcing table."""
        out = Path(self.preprocess_dir)
        out.mkdir(parents=True, exist_ok=True)
        n_nppm = sum(1 for w in table.wells if w.nppm)
        (out / "accounting.json").write_text(
            json.dumps(
                {
                    "dataset": self.name,
                    "released_cells": len(table.wells) * len(table.seconds),
                    "stored_records": n_records,
                    "wells": len(table.wells),
                    "cycles": len(table.seconds),
                    "nppm_wells": n_nppm,
                    "no_chemical_wells": len(table.wells) - n_nppm,
                    "not_stored": [
                        {
                            "what": "SEC14 saturation heatmap (Fig. 4c) and RM11 "
                            "natural-variant fold-changes (Fig. 5)",
                            "count": None,
                            "why": "released only as raw reads in ENA PRJEB23616; no "
                            "per-variant value table is mirrored",
                        },
                        {
                            "what": "Supplementary Table 1 (si2.pdf) ADE2 colony "
                            "counts / NGS percentages, per-plate rows",
                            "count": SUPP_TABLE_1_PLATE_ROWS,
                            "why": "an editing-efficiency method validation, not a "
                            "gene->phenotype measurement",
                        },
                    ],
                },
                indent=2,
            )
        )
        (out / "sourced_values.json").write_text(
            json.dumps(
                {k: v.model_dump(mode="json") for k, v in SOURCED_VALUES.items()},
                indent=2,
            )
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process()."""
        raise NotImplementedError(
            "Sec14GrowthRoy2018Dataset builds records in process()"
        )


# --------------------------------------------------------------------------- #
# Raw-mirror manifest
# --------------------------------------------------------------------------- #
def _manifest_sha256(data_root: str, relpath: str) -> str:
    """The recorded sha256 of one raw-mirror file from ``manifest.json``."""
    path = Path(data_root) / RAW_DIR_REL / "manifest.json"
    manifest = json.loads(path.read_text())
    for record in manifest.get("files", []):
        if record.get("path") == relpath:
            sha = record.get("sha256")
            if not isinstance(sha, str):
                raise ValueError(f"{relpath} has no sha256 in the raw-mirror manifest")
            return sha
    raise KeyError(f"{relpath} is not in the raw-mirror manifest")


# --------------------------------------------------------------------------- #
# L0-L2 verification (the environment-response family runner is wired at register)
# --------------------------------------------------------------------------- #
Record = Mapping[str, Any]

VERIFIER_PROVENANCE: Final = Provenance(
    source_uri=SI3_RELPATH,
    citation_key=CITATION_KEY,
    sha256=SI3_SHA256,
    method="one EnvironmentResponseExperiment per released OD600 cell of the "
    "'OD measurements' sheet, MeasurementType.optical_density; the parent's reading "
    "is a typed gap on every reference",
    page="Supplementary Table 2, sheet 'OD measurements'",
)


def _l0_count(records: Sequence[Record]) -> LevelResult:
    """L0: the store holds exactly one record per released OD600 cell."""
    return LevelResult(
        level=Level.L0,
        name="record_count",
        passed=len(records) == EXPECTED_RECORDS,
        message=f"{len(records)} records (expected {EXPECTED_RECORDS})",
        details={"expected": EXPECTED_RECORDS, "actual": len(records)},
    )


def _l2_values_equal_table(records: Sequence[Record], table: OdTable) -> LevelResult:
    """L2: every stored reading equals its sheet cell, keyed by (well, elapsed time)."""
    by_well = {w.well: w for w in table.wells}
    well_index = {w.header: i for i, w in enumerate(table.wells)}
    index_by_header = {w.well: well_index[w.header] for w in table.wells}
    cell: dict[tuple[str, int], float] = {}
    for cycle_idx, secs in enumerate(table.seconds):
        for w in table.wells:
            cell[(w.well, secs)] = table.od[cycle_idx][index_by_header[w.well]]
    mismatched: list[str] = []
    for record in records:
        phen = record["experiment"]["phenotype"]
        well = phen["replicate_id"]
        secs = round(record["experiment"]["environment"]["duration_hours"] * 3600.0)
        column = by_well[well]
        expected = cell[(well, secs)]
        perts = record["experiment"]["genotype"]["perturbations"]
        if column.variant == EV_LABEL:
            allele_ok = perts == []
        else:
            allele_ok = (
                len(perts) == 1
                and perts[0]["systematic_gene_name"] == SEC14_SYSTEMATIC
                and perts[0]["allele_name"] == column.variant
            )
        has_nppm = bool(record["experiment"]["environment"]["perturbations"])
        if (
            phen["environment_response"] != expected
            or not allele_ok
            or has_nppm != column.nppm
        ):
            mismatched.append(f"{well}@{secs}s")
    return LevelResult(
        level=Level.L2,
        name="value_and_identity_fidelity_to_table_2",
        passed=not mismatched,
        message=f"{len(records) - len(mismatched)} of {len(records)} records equal "
        "their released cell and identity",
        details={"mismatched": mismatched[:20]},
    )


def verify_build(dataset_root: str, data_root: str | None = None) -> VerificationReport:
    """L0 count and L2 value/identity fidelity, plus the sourced-value audit."""
    from torchcell.verification.runners import load_records

    base = data_root or os.environ["DATA_ROOT"]
    records = load_records(dataset_root)
    report = VerificationReport(
        dataset_name=osp.basename(osp.normpath(dataset_root)),
        provenance=VERIFIER_PROVENANCE,
    )
    report.add(_l0_count(records))
    table = read_od_table(Path(base) / RAW_DIR_REL / SI3_RELPATH)
    report.add(_l2_values_equal_table(records, table))
    for value in SOURCED_VALUES.values():
        report.add(audit_sourced_value(value, Path(base) / "torchcell-library"))
    out = osp.join(dataset_root, "preprocess", "verification_report.json")
    os.makedirs(osp.dirname(out), exist_ok=True)
    with open(out, "w") as handle:
        handle.write(report.model_dump_json(indent=2))
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI: ``build`` the dev store or ``verify`` it."""
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(
        prog="python -m torchcell.datasets.scerevisiae.roy2018"
    )
    parser.add_argument("command", choices=("build", "verify"))
    args = parser.parse_args(argv)
    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    root = osp.join(data_root, DATASET_ROOT_REL)
    if args.command == "build":
        print(f"len = {len(Sec14GrowthRoy2018Dataset(root=root))}")
        return 0
    report = verify_build(root, data_root)
    print(report.summary())
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
