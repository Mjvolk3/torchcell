# torchcell/datasets/scerevisiae/yofe2016.py
# [[torchcell.datasets.scerevisiae.yofe2016]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/yofe2016.py
"""Yofe 2016 N' SWAT-GFP library single-cell GFP abundance (nmeth.3795).

``GfpAbundanceYofe2016Dataset`` emits one ``ProteinAbundanceExperiment`` per released
numeric GFP-intensity cell of Supplementary Table S4. Each of the 1,759 N-terminally
GFP-tagged strains carries two released abundance columns, the median single-cell GFP
intensity (a.u.) under the GENERIC SpNOP1 promoter (SWAT-GFP / SWAT-SP-GFP acceptor
module) and under the NATIVE promoter (after the seamless swap). A record is written for
every numeric cell; a cell the release writes ``N/D`` (not determined) is not a number
and is held out of the store, counted in the ledger.

The perturbation is the N-terminal GFP tag, stored on ``MarkedAllelePerturbation`` (a
selectable cassette integrated at a terminus, the open reading frame intact, fusing an
in-frame tag). The generic condition carries the SWAT acceptor module in ``cassette``;
the native (seamless) condition carries ``cassette=None`` because the swap excises every
acceptor feature and restores native regulation. The generic condition additionally
replaces the native promoter with the generic SpNOP1 promoter; that promoter-replacement
is named in the ``cassette`` text and the ``measurement_type``, and a finer sequence-level
representation of it is left to the registration / schema stage (documented in the note).

The abundance is a reporter intensity, so the record is NOT mixed with a mass-spec
proteome: ``measurement_type`` names the promoter condition and the single-cell GFP
median (``single_cell_gfp_median_intensity_au_...``) so the two Yofe conditions and any
MS proteome stay distinct leaves of the ProteinAbundance family.

REFERENCE. Yofe releases no untagged-parent proteome, so there is no per-protein control
measurement. The paper frames the whole abundance result as native-regulation versus the
generic promoter (Fig. 2b). The shared reference phenotype is therefore the
native-promoter (seamless) abundance profile over every strain that has a numeric native
value, on the untagged BY4741 master strain's genome; it is the native-regulation baseline
the generic measurements are contrasted against.

MEDIUM. The growth / imaging medium is deferred to the cited high-throughput-microscopy
method paper (reference 26, Cohen and Schuldiner 2011), which is not mirrored. The medium
is therefore a typed gap (``name`` / ``state`` / ``is_synthetic`` each None beside a
``ProvenanceGap``), never a guessed recipe; the imaging temperature is gapped for the same
reason.

Source: Supplementary Table S4 (``si/si4.xlsx``), deposited in the raw mirror
``$DATA_ROOT/torchcell-raw/yofeOneLibraryMake2016/`` with a per-file provenance record;
every sourced statement is a verbatim substring of the mirrored ``paper.md``.
"""

from __future__ import annotations

import logging
import os
import os.path as osp
import pickle
from collections import Counter
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lmdb
import openpyxl
import pandas as pd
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
from torchcell.datamodels.schema import (
    SGD_S288C_NAMESPACE,
    Environment,
    Experiment,
    ExperimentReference,
    Genotype,
    MarkedAllelePerturbation,
    Media,
    ProteinAbundanceExperiment,
    ProteinAbundanceExperimentReference,
    ProteinAbundancePhenotype,
    Publication,
    ReferenceGenome,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import (
    ArtifactRecord,
    Manifest,
    RetrievalMethod,
    RetrievalRecord,
)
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
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

CITATION_KEY = "yofeOneLibraryMake2016"
DOI = "10.1038/nmeth.3795"
PUBMED_ID = "26928762"
TITLE = (
    "One library to make them all: streamlining the creation of yeast libraries via a "
    "SWAp-Tag strategy"
)

# The library mirror's OCR of the paper. Canonical = these bytes + sha256, not the URL.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "3a4df2a87dca103ccf7fb9674e7e80ddf542ea557975e081a01393542a359e93"

# The one raw file this loader consumes: Supplementary Table S4, captured from the PMC
# OA bucket (PMC4869835) and deposited in the raw mirror.
PMC_PREFIX = "PMC4869835.1"
SI4_FILENAME = "si4.xlsx"
SI4_REL = f"si/{SI4_FILENAME}"
SI4_SHA256 = "fb6f8ac7788ba4a73b102bcac35c3e032c644563f68a422b4a1dff5615903be4"
SI4_ORIGINAL_FILENAME = "NIHMS67076-supplement-Table_S4.xlsx"
SHEET_NAME = "Table S4"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
RAW_RETRIEVED_AT = "2026-12-07T02:23:13.898441+00:00"
PMC_RETRIEVER = "torchcell.literature.retrieve.pmc_cloud_object"
ROLE_RAW_DATA = "si_data"

RAW_FILES = [SI4_FILENAME]

#: Stored records: the 1,629 generic + 1,568 native numeric cells of Table S4's 1,759
#: strains (3,518 cells, 321 of them ``N/D`` and held out), counted from the file.
EXPECTED_RECORDS = 3197

# The released columns of Table S4 that this loader consumes (0-indexed).
COL_ORF = 0
COL_GENE = 1
COL_GENERIC_INTENSITY = 6
COL_NATIVE_INTENSITY = 7
COL_LIBRARY_TYPE = 8
RELEASE_MISSING = "N/D"

# measurement_type names the promoter condition and the single-cell GFP median, so the
# two Yofe conditions never pool with each other or with a mass-spec proteome.
GENERIC_MEASUREMENT_TYPE = "single_cell_gfp_median_intensity_au_generic_spnop1_promoter"
NATIVE_MEASUREMENT_TYPE = "single_cell_gfp_median_intensity_au_native_promoter_seamless"

# The two released library sets (the Library type column), stored verbatim on the
# perturbation's ``collection``.
LIBRARY_SWAT_GFP = "SWAT-GFP"
LIBRARY_SWAT_SP_GFP = "SWAT-SP-GFP"


def pmc_cloud_url(filename: str) -> str:
    """The PMC OA bucket URL of one supplementary file."""
    return f"https://pmc-oa-opendata.s3.amazonaws.com/{PMC_PREFIX}/{filename}"


def pmc_cloud_key(filename: str) -> str:
    """The bucket key the ``pmc_cloud_object`` retriever is called with."""
    return f"{PMC_PREFIX}/{filename}"


# --------------------------------------------------------------------------- #
# Sourced statements (verbatim substrings of the mirrored OCR, audited by the tests)
# --------------------------------------------------------------------------- #
def _paper_provenance() -> Provenance:
    """Provenance pinned to the mirrored ``paper.md``."""
    return Provenance(
        source_uri=PAPER_MD, citation_key=CITATION_KEY, sha256=PAPER_MD_SHA256
    )


def _paper_sv(value: object, quote: str, note: str | None = None) -> SourcedValue:
    """A SourcedValue pinned to the mirrored ``paper.md``."""
    return SourcedValue(
        value=value, provenance=_paper_provenance(), quote=quote, note=note
    )


SOURCED_VALUES: dict[str, SourcedValue] = {
    "master_strain": _paper_sv(
        "BY4741",
        "was used as the master strain for the collection.",
        "the untagged master / reference strain of the collection",
    ),
    "generic_promoter": _paper_sv(
        "SpNOP1pr",
        "the constitutive SpNOP1 promoter",
        "the generic promoter of the SWAT-GFP acceptor module",
    ),
    "single_cell_median": _paper_sv(
        GENERIC_MEASUREMENT_TYPE,
        "We measured the median GFP intensity for each strain",
        "the measured quantity: the median of single-cell GFP intensity by microscopy",
    ),
    "single_measurement": _paper_sv(
        1,
        "Strains with fewer than 30 recognized cells were excluded.",
        "one microscopy sample per strain (a median over single cells), so "
        "n_replicates is 1 and a per-record SE does not exist",
    ),
    "seamless_native": _paper_sv(
        NATIVE_MEASUREMENT_TYPE,
        "this resulted in restoration of the native promoter",
        "the native-promoter condition after the seamless swap",
    ),
    "sp_insertion_site": _paper_sv(
        "five amino acids downstream of the predicted signal-peptide cleavage site",
        "five amino acids downstream from the predicted SP cleavage point",
        "insertion site of the SWAT-SP-GFP module",
    ),
    "n_insertion_site": _paper_sv(
        "N-terminus, downstream of the protein start codon",
        "upstream and downstream of the protein start codon for normal",
        "insertion site of the SWAT-GFP module",
    ),
}

# The medium is deferred to the microscopy method paper (reference 26), not mirrored.
COHEN_SCHULDINER_2011 = Provenance(
    source_uri="https://doi.org/10.1007/978-1-61779-276-2_7",
    method=(
        "Cohen & Schuldiner 2011, Advanced methods for high-throughput microscopy "
        "screening of genetically modified yeast libraries, Methods Mol. Biol. "
        "781:127-159 (Yofe 2016 reference 26); not mirrored"
    ),
)
MEDIUM_DEFERRAL_NOTE = (
    "Yofe 2016 defers the microscopy growth / imaging medium to the method it was "
    "'as previously described26' after (reference 26, Cohen & Schuldiner 2011), which "
    "is not mirrored; the medium is a typed gap, never a guessed recipe"
)


def _gapped_medium() -> Media:
    """The growth / imaging medium: a typed gap deferring to reference 26."""
    return Media(
        name=None,
        state=None,
        is_synthetic=None,
        provenance_gaps=[
            ProvenanceGap(
                field=field,
                reason=ProvenanceGapReason.deferred_pending_source_review,
                looked_in=_paper_provenance(),
                resolve_with=COHEN_SCHULDINER_2011,
                note=MEDIUM_DEFERRAL_NOTE,
            )
            for field in ("name", "state", "is_synthetic")
        ],
    )


def _environment() -> Environment:
    """The experiment environment: a gapped medium and a gapped temperature."""
    return Environment(
        media=_gapped_medium(),
        temperature=None,
        provenance_gaps=[
            ProvenanceGap(
                field="temperature",
                reason=ProvenanceGapReason.deferred_pending_source_review,
                looked_in=_paper_provenance(),
                resolve_with=COHEN_SCHULDINER_2011,
                note=MEDIUM_DEFERRAL_NOTE,
            )
        ],
    )


def _se_gap() -> ProvenanceGap:
    """The per-record SE gap: one median over single cells is a single measurement."""
    return ProvenanceGap(
        field="protein_abundance_se",
        reason=ProvenanceGapReason.not_applicable_single_measurement,
        looked_in=_paper_provenance(),
        note=SOURCED_VALUES["single_measurement"].note,
    )


GENOME_REFERENCE = ReferenceGenome(
    species="Saccharomyces cerevisiae",
    strain="BY4741",
    assembly_set=SGD_S288C_R64,
    assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
)
PUBLICATION = Publication(
    pubmed_id=PUBMED_ID,
    pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{PUBMED_ID}/",
    doi=DOI,
    doi_url=f"https://doi.org/{DOI}",
)


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _env_data_root() -> str:
    """``DATA_ROOT`` from the environment or the repo ``.env``."""
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/yofeOneLibraryMake2016``."""
    return Path(data_root or _env_data_root()) / RAW_DIR_REL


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


def deposit_raw_mirror(source: str | Path, data_root: str | None = None) -> Path:
    """Copy Table S4 into the raw mirror and write its ``manifest.json``."""
    from torchcell.data import copy_verified

    root = raw_mirror_dir(data_root)
    dest = root / SI4_REL
    dest.parent.mkdir(parents=True, exist_ok=True)
    copy_verified(source, dest, SI4_SHA256)
    url = pmc_cloud_url(SI4_ORIGINAL_FILENAME)
    record = ArtifactRecord(
        path=SI4_REL,
        role=ROLE_RAW_DATA,
        bytes=dest.stat().st_size,
        sha256=SI4_SHA256,
        source=url,
        original_filename=SI4_ORIGINAL_FILENAME,
        retrieval=RetrievalRecord(
            method=RetrievalMethod.pmc_cloud,
            source_url=url,
            retriever=PMC_RETRIEVER,
            params={"key": pmc_cloud_key(SI4_ORIGINAL_FILENAME)},
            sha256=SI4_SHA256,
            retrieved_at=RAW_RETRIEVED_AT,
        ),
    )
    manifest = Manifest(
        citation_key=CITATION_KEY,
        doi=DOI,
        title=TITLE,
        files=[record],
        si_data_sources=[url],
        si_expected=[
            "Supplementary Table S4 (strains of the SWAT libraries) -- deposited; the "
            "loader reads the two GFP-intensity columns"
        ],
        provenance_complete=True,
        created_at=datetime.now(UTC).isoformat(),
    )
    (root / "manifest.json").write_text(manifest.model_dump_json(indent=2))
    return root


# --------------------------------------------------------------------------- #
# Release parsing
# --------------------------------------------------------------------------- #
class ReleaseRow(BaseModel):
    """One released strain of Table S4."""

    orf: str
    gene: str
    library_type: str
    generic_intensity: float | None
    native_intensity: float | None


class YofeLedger(BaseModel):
    """What the release carried and what the store holds, counted from the file."""

    n_release_strains: int
    n_release_cells: int
    n_generic_measured: int
    n_generic_not_determined: int
    n_native_measured: int
    n_native_not_determined: int
    n_stored_records: int
    n_held_out_not_determined: int
    library_counts: dict[str, int]
    n_reference_proteins: int


def _as_value(cell: object) -> float | None:
    """A released intensity cell as a float, or None when it is ``N/D``."""
    if cell is None:
        return None
    text = str(cell).strip()
    if text == "" or text == RELEASE_MISSING:
        return None
    return float(text)


def read_table_s4(path: str | Path) -> list[ReleaseRow]:
    """Parse Table S4 into one ``ReleaseRow`` per released strain.

    The sheet is a one-line title, a header row, then one row per strain. A fully empty
    row is skipped (it carries nothing). A repeated ORF, a row with content but a blank
    ORF, a blank gene, or an intensity cell that is neither numeric nor ``N/D`` raises:
    the release is one row per ORF, every row naming its ORF and gene, with two intensity
    columns each numeric or ``N/D``. No identifier is filled in for the release.
    """
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet = workbook[SHEET_NAME]
    rows = list(sheet.iter_rows(values_only=True))
    workbook.close()
    out: list[ReleaseRow] = []
    seen: set[str] = set()
    for raw in rows[2:]:
        if all(cell in (None, "") for cell in raw):
            continue
        if raw[COL_ORF] in (None, ""):
            raise ValueError(f"Table S4 row with content has a blank ORF: {raw!r}")
        orf = str(raw[COL_ORF]).strip()
        if orf in seen:
            raise ValueError(f"Table S4 repeats ORF {orf!r}")
        seen.add(orf)
        gene_cell = raw[COL_GENE]
        if gene_cell in (None, "") or str(gene_cell).strip() == "":
            raise ValueError(f"Table S4 row {orf!r} has a blank gene")
        gene = str(gene_cell).strip()
        library_type = str(raw[COL_LIBRARY_TYPE]).strip()
        out.append(
            ReleaseRow(
                orf=orf,
                gene=gene,
                library_type=library_type,
                generic_intensity=_as_value(raw[COL_GENERIC_INTENSITY]),
                native_intensity=_as_value(raw[COL_NATIVE_INTENSITY]),
            )
        )
    if not out:
        raise ValueError("Table S4 parsed to zero strains")
    return out


def _perturbation(row: ReleaseRow, is_generic: bool) -> MarkedAllelePerturbation:
    """The N-terminal GFP-tag perturbation of one strain under one promoter condition."""
    is_sp = row.library_type == LIBRARY_SWAT_SP_GFP
    insertion_site = (
        SOURCED_VALUES["sp_insertion_site"].value
        if is_sp
        else SOURCED_VALUES["n_insertion_site"].value
    )
    if is_generic:
        if is_sp:
            cassette: str | None = (
                "SWAT-SP-GFP acceptor module (URA3, truncated hygromycin B marker, "
                "generic SpNOP1 promoter, Kar2 signal peptide) upstream of the GFP tag"
            )
        else:
            cassette = (
                "SWAT-GFP acceptor module (URA3, truncated hygromycin B marker, "
                "generic SpNOP1 promoter) upstream of the GFP tag"
            )
    else:
        # The seamless swap excises every acceptor feature and restores native
        # regulation, so no selectable cassette remains.
        cassette = None
    return MarkedAllelePerturbation(
        systematic_gene_name=row.orf,
        perturbed_gene_name=row.gene,
        gene_namespace=SGD_S288C_NAMESPACE,
        tag="GFP",
        terminus="N",
        allele_effect="not_stated",
        cassette=cassette,
        insertion_site=str(insertion_site),
        collection=row.library_type,
    )


def _phenotype(
    orf: str, value: float, measurement_type: str
) -> ProteinAbundancePhenotype:
    """One strain's GFP-intensity abundance under one promoter condition."""
    return ProteinAbundancePhenotype(
        protein_abundance={orf: value},
        protein_abundance_se=None,
        n_replicates={orf: 1},
        measurement_type=measurement_type,
        provenance_gaps=[_se_gap()],
    )


def _reference_phenotype(rows: list[ReleaseRow]) -> ProteinAbundancePhenotype:
    """The shared native-regulation reference: the native (seamless) abundance profile."""
    abundance = {
        row.orf: row.native_intensity
        for row in rows
        if row.native_intensity is not None
    }
    return ProteinAbundancePhenotype(
        protein_abundance={k: float(v) for k, v in abundance.items()},
        protein_abundance_se=None,
        n_replicates={k: 1 for k in abundance},
        measurement_type=NATIVE_MEASUREMENT_TYPE,
        provenance_gaps=[_se_gap()],
    )


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@register_dataset
class GfpAbundanceYofe2016Dataset(ExperimentDataset):
    """N' SWAT-GFP single-cell abundance: one record per released numeric cell.

    Table S4 releases 1,759 strains with two GFP-intensity columns each (3,518 cells);
    321 cells are ``N/D`` (not determined) and held out, leaving 3,197 stored records.
    """

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/gfp_abundance_yofe2016",
        io_workers: int = 0,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset (one record per released numeric GFP-intensity cell)."""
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
        """The single supplementary workbook this loader consumes."""
        return RAW_FILES

    def download(self) -> None:
        """Link Table S4 from the raw mirror into ``raw/`` (manifest pin == module pin)."""
        os.makedirs(self.raw_dir, exist_ok=True)
        data_root = _env_data_root()
        manifest = load_manifest(data_root)
        check_manifest_pin(SI4_REL, manifest_sha256(manifest, SI4_REL), SI4_SHA256)
        link_verified(
            raw_mirror_dir(data_root) / SI4_REL,
            osp.join(self.raw_dir, SI4_FILENAME),
            SI4_SHA256,
        )
        log.info("Yofe 2016 Table S4 linked into %s", self.raw_dir)

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing happens inside ``process()``."""
        return df

    def create_experiment(self) -> None:
        """Records are built inside ``process()``."""
        raise NotImplementedError("records are built inside process()")

    @post_process
    def process(self) -> None:
        """Build one record per released numeric GFP-intensity cell and write the ledger."""
        verify_raw_files(self.raw_dir, {SI4_FILENAME: SI4_SHA256})
        os.makedirs(self.preprocess_dir, exist_ok=True)
        rows = read_table_s4(osp.join(self.raw_dir, SI4_FILENAME))

        environment = _environment()
        reference_phenotype = _reference_phenotype(rows)
        reference = ProteinAbundanceExperimentReference(
            dataset_name=self.name,
            genome_reference=GENOME_REFERENCE,
            environment_reference=environment.model_copy(),
            phenotype_reference=reference_phenotype,
        )

        n_generic = sum(1 for r in rows if r.generic_intensity is not None)
        n_native = sum(1 for r in rows if r.native_intensity is not None)
        library_counts: dict[str, int] = {}
        for row in rows:
            library_counts[row.library_type] = (
                library_counts.get(row.library_type, 0) + 1
            )
        n_stored = n_generic + n_native
        ledger = YofeLedger(
            n_release_strains=len(rows),
            n_release_cells=2 * len(rows),
            n_generic_measured=n_generic,
            n_generic_not_determined=len(rows) - n_generic,
            n_native_measured=n_native,
            n_native_not_determined=len(rows) - n_native,
            n_stored_records=n_stored,
            n_held_out_not_determined=2 * len(rows) - n_stored,
            library_counts=library_counts,
            n_reference_proteins=len(reference_phenotype.protein_abundance),
        )
        with open(osp.join(self.preprocess_dir, "yofe2016_ledger.json"), "w") as f:
            f.write(ledger.model_dump_json(indent=2))
        pd.DataFrame({"orf": [r.orf for r in rows]}).to_csv(
            osp.join(self.preprocess_dir, "data.csv"), index=False
        )
        log.info(
            "Table S4: %d strains, %d generic + %d native measured, %d N/D held out",
            len(rows),
            n_generic,
            n_native,
            ledger.n_held_out_not_determined,
        )

        def records() -> Iterator[tuple[Experiment, ExperimentReference]]:
            for row in rows:
                if row.generic_intensity is not None:
                    yield (
                        ProteinAbundanceExperiment(
                            dataset_name=self.name,
                            genotype=Genotype(
                                perturbations=[_perturbation(row, is_generic=True)]
                            ),
                            environment=environment,
                            phenotype=_phenotype(
                                row.orf, row.generic_intensity, GENERIC_MEASUREMENT_TYPE
                            ),
                        ),
                        reference,
                    )
                if row.native_intensity is not None:
                    yield (
                        ProteinAbundanceExperiment(
                            dataset_name=self.name,
                            genotype=Genotype(
                                perturbations=[_perturbation(row, is_generic=False)]
                            ),
                            environment=environment,
                            phenotype=_phenotype(
                                row.orf, row.native_intensity, NATIVE_MEASUREMENT_TYPE
                            ),
                        ),
                        reference,
                    )

        n = self._write_records(records(), n_stored)
        log.info("Wrote %d Yofe 2016 abundance records", n)

    def _write_records(
        self, records: Iterator[tuple[Experiment, ExperimentReference]], n: int
    ) -> int:
        """Write ``(experiment, reference)`` pairs to ``processed/lmdb``."""
        env = lmdb.open(osp.join(self.processed_dir, "lmdb"), map_size=int(2e11))
        idx = 0
        with env.begin(write=True) as txn:
            for experiment, reference in tqdm(records, total=n, desc="yofe2016"):
                txn.put(
                    f"{idx}".encode(),
                    pickle.dumps(
                        {
                            "experiment": experiment.model_dump(),
                            "reference": reference.model_dump(),
                            "publication": PUBLICATION.model_dump(),
                        }
                    ),
                )
                idx += 1
        env.close()
        return idx


def read_store(root: str) -> list[dict[str, Any]]:
    """Every stored record of a built dataset, as decoded dicts (test helper)."""
    env = lmdb.open(osp.join(root, "processed", "lmdb"), readonly=True, lock=False)
    out: list[dict[str, Any]] = []
    with env.begin() as txn:
        cursor = txn.cursor()
        for _, value in cursor:
            out.append(pickle.loads(value))
    env.close()
    return out


# --------------------------------------------------------------------------- #
# Verification (L0-L4)
# --------------------------------------------------------------------------- #
#: (orf, gene, library type, measurement type, value): one stored record's identity.
Cell = tuple[str, str, str, str, float]


def release_cells(rows: list[ReleaseRow]) -> list[Cell]:
    """The numeric cells of Table S4 in the order the loader stores them."""
    out: list[Cell] = []
    for row in rows:
        if row.generic_intensity is not None:
            out.append(
                (
                    row.orf,
                    row.gene,
                    row.library_type,
                    GENERIC_MEASUREMENT_TYPE,
                    row.generic_intensity,
                )
            )
        if row.native_intensity is not None:
            out.append(
                (
                    row.orf,
                    row.gene,
                    row.library_type,
                    NATIVE_MEASUREMENT_TYPE,
                    row.native_intensity,
                )
            )
    return out


def stored_cells(records: list[dict[str, Any]]) -> list[Cell]:
    """Each stored record as the released cell it claims to be."""
    out: list[Cell] = []
    for record in records:
        experiment = record["experiment"]
        phenotype = experiment["phenotype"]
        perturbation = experiment["genotype"]["perturbations"][0]
        out.append(
            (
                perturbation["systematic_gene_name"],
                perturbation["perturbed_gene_name"],
                perturbation["collection"],
                phenotype["measurement_type"],
                float(
                    phenotype["protein_abundance"][perturbation["systematic_gene_name"]]
                ),
            )
        )
    return out


def check_values_match_release(
    records: list[dict[str, Any]], rows: list[ReleaseRow]
) -> LevelResult:
    """L2: the store is exactly the numeric cells of Table S4, names and values."""
    # The LMDB key order is not the release order, so compare as multisets: a released
    # cell the store lacks is missing, a stored cell the release lacks is unexpected (a
    # changed value counts once on each side).
    released = Counter(release_cells(rows))
    stored = Counter(stored_cells(records))
    n_missing = sum((released - stored).values())
    n_unexpected = sum((stored - released).values())
    n_stored = sum(stored.values())
    n_released = sum(released.values())
    return LevelResult(
        level=Level.L2,
        name="values_match_table_s4",
        passed=n_missing == 0 and n_unexpected == 0,
        message=(
            f"{n_stored} stored records vs {n_released} released numeric cells: "
            f"{n_missing} released cells missing, {n_unexpected} stored cells unexpected"
        ),
        details={
            "n_stored": n_stored,
            "n_released": n_released,
            "n_missing": n_missing,
            "n_unexpected": n_unexpected,
        },
    )


def check_ledger(records: list[dict[str, Any]], ledger: YofeLedger) -> LevelResult:
    """L1: every released cell is either stored or counted as ``N/D`` held out."""
    holds = (
        ledger.n_stored_records == len(records)
        and ledger.n_release_cells == 2 * ledger.n_release_strains
        and ledger.n_generic_measured + ledger.n_native_measured == len(records)
        and ledger.n_release_cells - ledger.n_held_out_not_determined == len(records)
        and sum(ledger.library_counts.values()) == ledger.n_release_strains
    )
    return LevelResult(
        level=Level.L1,
        name="release_cells_accounted",
        passed=holds,
        message=(
            f"{ledger.n_release_strains} strains, {ledger.n_release_cells} cells = "
            f"{len(records)} stored + {ledger.n_held_out_not_determined} N/D held out"
        ),
        details=ledger.model_dump(),
    )


def check_record_shape(records: list[dict[str, Any]]) -> LevelResult:
    """L3: one N' GFP-tagged ORF, one protein key, one measurement, per record.

    The generic (SpNOP1) record carries the acceptor cassette and the native (seamless)
    record carries none; the single protein key is the tagged ORF itself.
    """
    bad = 0
    for record in records:
        experiment = record["experiment"]
        phenotype = experiment["phenotype"]
        perturbations = experiment["genotype"]["perturbations"]
        measurement_type = phenotype["measurement_type"]
        ok = (
            len(perturbations) == 1
            and perturbations[0]["tag"] == "GFP"
            and perturbations[0]["terminus"] == "N"
            and list(phenotype["protein_abundance"])
            == [perturbations[0]["systematic_gene_name"]]
            and list(phenotype["n_replicates"].values()) == [1]
            and phenotype["protein_abundance_se"] is None
            and measurement_type in (GENERIC_MEASUREMENT_TYPE, NATIVE_MEASUREMENT_TYPE)
            and (perturbations[0]["cassette"] is None)
            == (measurement_type == NATIVE_MEASUREMENT_TYPE)
        )
        bad += 0 if ok else 1
    return LevelResult(
        level=Level.L3,
        name="one_tagged_orf_one_measurement",
        passed=bad == 0,
        message=f"{len(records) - bad} of {len(records)} records hold the shape",
        details={"n_records": len(records), "n_bad": bad},
    )


def check_reference(
    records: list[dict[str, Any]], rows: list[ReleaseRow]
) -> LevelResult:
    """L3: every record's reference is the released native (seamless) profile."""
    native = {
        row.orf: row.native_intensity
        for row in rows
        if row.native_intensity is not None
    }
    bad = sum(
        1
        for record in records
        if record["reference"]["phenotype_reference"]["protein_abundance"] != native
        or record["reference"]["phenotype_reference"]["measurement_type"]
        != NATIVE_MEASUREMENT_TYPE
    )
    return LevelResult(
        level=Level.L3,
        name="reference_is_released_native_profile",
        passed=bad == 0,
        message=(
            f"{len(records) - bad} of {len(records)} records reference the "
            f"{len(native)}-protein native profile"
        ),
        details={"n_reference_proteins": len(native), "n_bad": bad},
    )


def check_sgd_containment(
    records: list[dict[str, Any]], sgd_genes: set[str]
) -> LevelResult:
    """L4 (a finding, never a gate): released ORF names that are S288C loci."""
    orfs = {cell[0] for cell in stored_cells(records)}
    outside = sorted(orfs - sgd_genes)
    return LevelResult(
        level=Level.L4,
        name="gene_containment_sgd",
        passed=not outside,
        message=(
            f"{len(orfs) - len(outside)} of {len(orfs)} tagged ORFs are S288C "
            f"systematic names; outside: {outside[:10]}"
        ),
        details={"n_orfs": len(orfs), "outside": outside},
    )


def verify_build(
    dataset_root: str,
    *,
    data_root: str | None = None,
    expected_count: int = EXPECTED_RECORDS,
) -> VerificationReport:
    """L0-L4 report for a built ``gfp_abundance_yofe2016`` store.

    The protein family's shared gate does not fit this store: it holds two measurement
    types (generic and native promoter) and every record shares one reference profile,
    so the rules here re-read Table S4 from ``raw/`` and compare cell by cell.
    """
    from pydantic import TypeAdapter

    from torchcell.datamodels.schema import ExperimentType
    from torchcell.verification.levels import l0_structural, l1_count, l2_value_fidelity
    from torchcell.verification.runners import _sgd_gene_set

    root = data_root or _env_data_root()
    records = read_store(dataset_root)
    rows = read_table_s4(osp.join(dataset_root, "raw", SI4_FILENAME))
    ledger = YofeLedger.model_validate_json(
        Path(dataset_root, "preprocess", "yofe2016_ledger.json").read_text()
    )
    report = VerificationReport(
        dataset_name="gfp_abundance_yofe2016",
        provenance=Provenance(
            source_uri=pmc_cloud_url(SI4_ORIGINAL_FILENAME),
            citation_key=CITATION_KEY,
            sha256=SI4_SHA256,
            method=(
                "median single-cell GFP intensity (a.u.) of N' SWAT-GFP strains under "
                "the generic SpNOP1 promoter and under native regulation after the "
                "seamless swap; one record per released numeric cell, N/D held out"
            ),
            page="Nat Methods 13:371; Supplementary Table 4",
            retrieved=RAW_RETRIEVED_AT,
        ),
    )
    validate: Callable[[Any], object] = TypeAdapter(ExperimentType).validate_python
    report.add(l0_structural((r["experiment"] for r in records), validate))
    report.add(l1_count(len(records), expected_count))
    report.add(check_ledger(records, ledger))
    report.add(
        l2_value_fidelity(
            (cell[4] for cell in stored_cells(records)), allow_nan=False, minimum=0.0
        )
    )
    report.add(check_values_match_release(records, rows))
    report.add(check_record_shape(records))
    report.add(check_reference(records, rows))
    report.add(check_sgd_containment(records, _sgd_gene_set(root)))
    return report
