# torchcell/datasets/scerevisiae/weinberg2016
# [[torchcell.datasets.scerevisiae.weinberg2016]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/weinberg2016
# Test file: tests/torchcell/datasets/scerevisiae/test_weinberg2016.py
"""Weinberg 2016: ribosome-footprint and mRNA abundances of log-phase BY4741 in YPD.

Weinberg DE, Shah P, Eichhorn SW, Hussmann JA, Plotkin JB, Bartel DP. "Improved
Ribosome-Footprint and mRNA Measurements Provide Insights into Dynamics and Regulation
of Yeast Translation." Cell Rep 2016;14:1787-1799. doi:10.1016/j.celrep.2016.01.043.

WHAT IS RELEASED. GEO series GSE75897 carries five per-gene RPKM tables, each two
tab-separated columns (gene name, RPKM to two decimals) with no header, all from one
flash-frozen culture ("Aliquots of the same sample"):

====================================  =====  =====  ==================================
file                                  rows   zeros  library
====================================  =====  =====  ==================================
``GSE75897_RPF_RPKMs.txt.gz``         5,295  43     ribosome-protected fragments
``GSE75897_RiboZero_RPKMs.txt.gz``    5,293  29     RNA-seq, Ribo-Zero rRNA depletion
``GSM1969533_Unselected_RPKMs``       5,293  43     RNA-seq, total RNA, no enrichment
``GSM1969534_Dynabeads_RPKMs``        5,293  24     RNA-seq, poly(A) selection
``GSM1969535_RiboMinus_RPKMs``        5,293  89     RNA-seq, RiboMinus rRNA depletion
====================================  =====  =====  ==================================

The three ``GSM`` tables are members of ``GSE75897_RAW.tar``. That is 26,467 per-gene
values in five libraries. Each library is ONE record (a whole-genome vector for one
wild-type sample), so the two classes below store 1 + 4 = 5 records and every one of
the 26,467 values, zeros included. Nothing is dropped, merged or renamed.

TWO CLASSES, BY PHYSICAL MEASUREMENT.

- ``RibosomeFootprintWeinberg2016Dataset`` (``RibosomeFootprintPhenotype``, the RPKM
  leaf of the abstract ``RibosomeProfilingPhenotype``): the RPF table, 1 record,
  5,295 genes.
- ``RnaSeqRpkmWeinberg2016Dataset`` (``RNASeqRPKMExpressionPhenotype``, the RPKM
  sibling of the served TPM leaf): the four RNA-seq tables, 4 records of 5,293 genes
  each, told apart by ``rna_selection``.

Owner ruling, 2026-12-07: footprints and the matched mRNA libraries stay in separate
leaves, and each release is stored in the unit it prints (RPKM here); a conversion to
TPM happens at model time.

Translation efficiency ("TE = RPF RPKM / mRNA RPKM", Equation S6) and initiation
efficiency are derived from these two and are not released per gene, so neither is
stored.

GENE NAMES ARE STORED AS RELEASED. The RPF table prints suffixed ORFs with a hyphen
(``YAL034W-A``); the four RNA-seq tables print the same ORFs without it
(``YAL034WA``), 203 names each, and lack two names the RPF table carries (``YER109C``,
``YOR031W``). The loader does not reconcile the two spellings: that is a downstream
join, and the release's own bytes are what a record must reproduce.

HOST AND ENVIRONMENT. "S. cerevisiae strain BY4741 (MATa his3D1 leu2D0 met15D0
ura3D0) was grown at 30 C in 500 ml YPD to OD600 0.5". Every record is the unperturbed
strain (``Genotype(perturbations=[])``) in liquid YPD at 30 C. The paper prints no YPD
recipe, so the record carries the library ``YPD_LIQUID`` composition with the paper's
own sentence appended (:func:`torchcell.datamodels.media.restated`).

REFERENCE. A wild-type-only dataset has no perturbation to contrast, so the reference
phenotype is a released library of the same class: the RPF record is its own
reference, and the RNA-seq reference is the Ribo-Zero library, which the paper names
as "the only method that enriched for mRNAs without introducing substantial and
systematic biases".

WHAT THE SOURCE DOES NOT STATE. Each table is one library: no replicate, no per-gene
uncertainty and no read count is released, and neither phenotype class has a field
for one, so nothing is guessed. The mapped-read total behind each RPKM is not in the
tables either.
"""

from __future__ import annotations

import gzip
import hashlib
import logging
import os
import os.path as osp
import tarfile
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from torchcell.data import (
    ExperimentDataset,
    Organism,
    check_manifest_pin,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.media import YPD_LIQUID, restated
from torchcell.datamodels.schema import (
    Environment,
    Experiment,
    ExperimentReference,
    Genotype,
    Media,
    Publication,
    ReferenceGenome,
    RibosomeFootprintExperiment,
    RibosomeFootprintExperimentReference,
    RibosomeFootprintPhenotype,
    RNASeqRPKMExpressionExperiment,
    RNASeqRPKMExpressionExperimentReference,
    RNASeqRPKMExpressionPhenotype,
    Temperature,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import Manifest
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
)
from torchcell.verification.report import Provenance
from torchcell.verification.sourced import SourcedValue, audit_sourced_value

log = logging.getLogger(__name__)

__all__ = [
    "CITATION_KEY",
    "LIBRARIES",
    "RibosomeFootprintWeinberg2016Dataset",
    "RnaSeqRpkmWeinberg2016Dataset",
    "audit_quotes",
    "load_manifest",
    "raw_mirror_dir",
    "read_rpkm_table",
]

# --------------------------------------------------------------------------- #
# Paper, mirror and raw-file pins
# --------------------------------------------------------------------------- #
CITATION_KEY = "weinbergImprovedRibosomeFootprintMRNA2016"
DOI = "10.1016/j.celrep.2016.01.043"
PUBMED_ID = "26876183"
GEO_SERIES = "GSE75897"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
LIBRARY_DIR_REL = "torchcell-library"

#: The three files of GEO GSE75897's supplementary directory, as mirrored.
RPF_FILENAME = "GSE75897_RPF_RPKMs.txt.gz"
RPF_SHA256 = "b677b54f22cb3856ea3583cf63a1acf075eda7b36bf4cec85d523eecd1a5e19f"
RIBOZERO_FILENAME = "GSE75897_RiboZero_RPKMs.txt.gz"
RIBOZERO_SHA256 = "619621fe04a9922ca2a3e538a35aec72b92f27f7330f5e9fb99f185ccf0cca6a"
RAW_TAR_FILENAME = "GSE75897_RAW.tar"
RAW_TAR_SHA256 = "3bc40f4984347468ffcbe34ba737a960bb78b4aeb4985eae53671b947bbdd756"

RAW_PINS: dict[str, str] = {
    RPF_FILENAME: RPF_SHA256,
    RIBOZERO_FILENAME: RIBOZERO_SHA256,
    RAW_TAR_FILENAME: RAW_TAR_SHA256,
}

#: MinerU OCR of the article in the paper mirror; every quote below is a substring.
PAPER_TEXT_REL = "paper.md"
PAPER_TEXT_SHA256 = "d82ab3a3caee34e359226443b0af6f33dea6bb001acfa7f280dd269e9612662e"
SI_TEXT_REL = "si/si1.md"
SI_TEXT_SHA256 = "3368e70ab8de4355a2859e42a4fbd4806af201a37ec7a4e334c4262c361784c4"

HOST_STRAIN = "BY4741"
RPF_MEASUREMENT_TYPE = "ribosome_profiling_rpf_rpkm"
RNASEQ_MEASUREMENT_TYPE = "rnaseq_rpkm"


# --------------------------------------------------------------------------- #
# Sourced values: each quote is a verbatim substring of the pinned OCR text
# --------------------------------------------------------------------------- #
def _paper(
    value: Any, quote: str, *, page: str, note: str | None = None
) -> SourcedValue:
    """Bind a value to the pinned MinerU OCR of the article."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=PAPER_TEXT_REL,
            citation_key=CITATION_KEY,
            sha256=PAPER_TEXT_SHA256,
            method="MinerU OCR of the published article (paper mirror)",
            page=page,
        ),
    )


def _si(value: Any, quote: str, *, page: str, note: str | None = None) -> SourcedValue:
    """Bind a value to the pinned MinerU OCR of the Supplemental Information."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=SI_TEXT_REL,
            citation_key=CITATION_KEY,
            sha256=SI_TEXT_SHA256,
            method="MinerU OCR of the Supplemental Information (paper mirror)",
            page=page,
        ),
    )


_PAGE_CULTURE = (
    "Experimental Procedures, 'Yeast Culture, Harvesting, and Lysate Preparation'"
)
_PAGE_RNASEQ = "Experimental Procedures, 'RNA-Seq'"
_PAGE_RPF = "Experimental Procedures, 'Ribosome Profiling'"

STRAIN = _paper(
    HOST_STRAIN,
    "S. cerevisiae strain BY4741 (MATa his3D1 leu2D0 met15D0 ura3D0) was grown at 30",
    page=_PAGE_CULTURE,
    note="the OCR prints the deletion deltas as 'D'",
)
#: The OCR renders the degree sign of "30 C" as the control byte 0x04.
TEMPERATURE_C = _paper(
    30.0,
    "was grown at 30\x04C in 500 ml YPD to OD<sub>600</sub> 0.5",
    page=_PAGE_CULTURE,
)
MEDIUM = _paper(
    "YPD, liquid",
    "in 500 ml YPD to OD<sub>600</sub> 0.5",
    page=_PAGE_CULTURE,
    note="no recipe is printed; the record carries the library YPD_LIQUID composition",
)
ONE_SAMPLE = _paper(
    "every RNA-seq library is an aliquot of one total-RNA sample",
    "Aliquots of the same sample were subjected to either no enrichment",
    page=_PAGE_RNASEQ,
)
RPF_LIBRARY = _paper(
    RPF_MEASUREMENT_TYPE,
    "RPFs were isolated from an aliquot of frozen yeast lysate and sequenced on the "
    "Illumina HiSeq platform, as described (Subtelny et al., 2014).",
    page=_PAGE_RPF,
)
RPF_UNIT = _paper(
    "RPKM",
    "the overall RPF density on each gene (i.e., RPKM of RPFs)",
    page="Results, RPF density and translation efficiency",
)
TE_IS_DERIVED = _si(
    "TE = RPF RPKM / mRNA RPKM",
    "\\mathrm{TE} = \\frac{\\mathrm{RPF RPKM}}{\\mathrm{mRNA RPKM}}\\tag{S6}",
    page="Supplemental Experimental Procedures, Equation S6",
    note="translation efficiency is a ratio of the two stored quantities, not stored",
)
REFERENCE_SELECTION = _paper(
    "rrna_depleted_ribo_zero_gold",
    "rRNA depletion using the Ribo-Zero kit was the only method that enriched for "
    "mRNAs without introducing substantial and systematic biases",
    page="Discussion",
    note="why the Ribo-Zero library is the RNA-seq reference phenotype",
)
GEO_DEPOSIT = _paper(
    GEO_SERIES,
    "Sequencing data have been deposited in the GEO database under accession number "
    "GEO: GSE75897.",
    page="Accession Numbers",
)


class LibraryKind(StrEnum):
    """Which physical measurement a released table is."""

    ribosome_footprint = "ribosome_footprint"
    rnaseq = "rnaseq"


class LibrarySpec(BaseModel):
    """One released RPKM table: where its bytes are and what it must contain."""

    model_config = ConfigDict(frozen=True)

    key: str
    kind: LibraryKind
    #: The mirrored file that holds the table (the table itself, or the series tar).
    raw_file: str
    #: The tar member, when ``raw_file`` is the series tar; None for a bare table.
    tar_member: str | None
    #: sha256 of the gzipped table bytes (the bare file, or the tar member).
    table_sha256: str
    rows: int
    zero_values: int
    #: ``rna_selection`` of an RNA-seq library, sourced; None for the RPF library.
    selection: SourcedValue | None


LIBRARIES: tuple[LibrarySpec, ...] = (
    LibrarySpec(
        key="rpf",
        kind=LibraryKind.ribosome_footprint,
        raw_file=RPF_FILENAME,
        tar_member=None,
        table_sha256=RPF_SHA256,
        rows=5295,
        zero_values=43,
        selection=None,
    ),
    LibrarySpec(
        key="ribo_zero",
        kind=LibraryKind.rnaseq,
        raw_file=RIBOZERO_FILENAME,
        tar_member=None,
        table_sha256=RIBOZERO_SHA256,
        rows=5293,
        zero_values=29,
        selection=_paper(
            "rrna_depleted_ribo_zero_gold",
            "rRNA depletion using 10 mg total RNA and the Ribo-Zero Gold Yeast rRNA "
            "Removal Kit (Illumina)",
            page=_PAGE_RNASEQ,
            note="the OCR prints the microgram sign as 'm'",
        ),
    ),
    LibrarySpec(
        key="unselected",
        kind=LibraryKind.rnaseq,
        raw_file=RAW_TAR_FILENAME,
        tar_member="GSM1969533_Unselected_RPKMs.txt.gz",
        table_sha256="6b0b54cde0f328f2a9704a6a2f546895c780d1ef243ee9f5a9e5366f9b33d8ab",
        rows=5293,
        zero_values=43,
        selection=_paper(
            "total_rna_unselected",
            "no enrichment (the total RNA sample)",
            page=_PAGE_RNASEQ,
        ),
    ),
    LibrarySpec(
        key="dynabeads",
        kind=LibraryKind.rnaseq,
        raw_file=RAW_TAR_FILENAME,
        tar_member="GSM1969534_Dynabeads_RPKMs.txt.gz",
        table_sha256="e8c02426325efe5cc1f8a44bf3274e7183cfdcdd0eb6c36ebb4ad4ce8c97ca6b",
        rows=5293,
        zero_values=24,
        selection=_paper(
            "poly_a_selected_dynabeads_oligo_dt25",
            "poly(A) selection using 30 mg total RNA and 100 ml Dynabeads oligo(dT)25 "
            "(Life Technologies)",
            page=_PAGE_RNASEQ,
            note="the OCR prints the microgram and microliter signs as 'm'",
        ),
    ),
    LibrarySpec(
        key="ribominus",
        kind=LibraryKind.rnaseq,
        raw_file=RAW_TAR_FILENAME,
        tar_member="GSM1969535_RiboMinus_RPKMs.txt.gz",
        table_sha256="e90887a5f2eaf8a7cae280e4867951eebf0f484517cdf5c754bd84eff5ea6547",
        rows=5293,
        zero_values=89,
        selection=_paper(
            "rrna_depleted_ribominus",
            "rRNA depletion using 4 mg total RNA and the RiboMinus Yeast Transcriptome "
            "Isolation Kit (Life Technologies)",
            page=_PAGE_RNASEQ,
            note="the OCR prints the microgram sign as 'm'",
        ),
    ),
)

#: The RNA-seq library whose phenotype is the reference of the RNA-seq class.
REFERENCE_LIBRARY = "ribo_zero"


def libraries(kind: LibraryKind) -> tuple[LibrarySpec, ...]:
    """The released tables of one physical measurement, in release order."""
    return tuple(spec for spec in LIBRARIES if spec.kind is kind)


def text_sourced_values() -> tuple[SourcedValue, ...]:
    """Every quote the loader binds to the OCR text, the per-library ones included."""
    selections = tuple(s.selection for s in LIBRARIES if s.selection is not None)
    return (
        STRAIN,
        TEMPERATURE_C,
        MEDIUM,
        ONE_SAMPLE,
        RPF_LIBRARY,
        RPF_UNIT,
        TE_IS_DERIVED,
        REFERENCE_SELECTION,
        GEO_DEPOSIT,
        *selections,
    )


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirror and build tree live under it)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/weinbergImprovedRibosomeFootprintMRNA2016``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def load_manifest(data_root: str | None = None) -> Manifest:
    """Read the raw mirror's ``manifest.json`` (written at retrieval)."""
    path = raw_mirror_dir(data_root) / "manifest.json"
    return Manifest.model_validate_json(path.read_text())


def manifest_sha256(manifest: Manifest, relpath: str) -> str:
    """The recorded sha256 of one mirror file."""
    for record in manifest.files:
        if record.path == relpath:
            return record.sha256
    raise KeyError(f"{relpath} is not in the raw-mirror manifest")


def audit_quotes(data_root: str | None = None) -> list[str]:
    """Quotes that are NOT verbatim in their sha256-pinned OCR file (empty when sound)."""
    library_root = Path(data_root or _data_root()) / LIBRARY_DIR_REL
    return [
        sv.quote
        for sv in text_sourced_values()
        if not audit_sourced_value(sv, library_root).passed
    ]


# --------------------------------------------------------------------------- #
# Reading a released table
# --------------------------------------------------------------------------- #
def read_rpkm_table(gzipped: bytes) -> dict[str, float]:
    """Parse one released table: ``gene<TAB>RPKM`` per line, no header.

    Every line is kept under the name it prints. A line that is not two tab-separated
    fields, a value that is not a number, or a name printed twice is a format the
    loader has not seen and stops the build rather than being skipped.
    """
    values: dict[str, float] = {}
    text = gzip.decompress(gzipped).decode("ascii")
    for number, line in enumerate(text.splitlines(), start=1):
        fields = line.split("\t")
        if len(fields) != 2:
            raise ValueError(f"line {number}: {len(fields)} fields, not 2: {line!r}")
        name, value = fields
        if not name or name in values:
            raise ValueError(f"line {number}: empty or repeated gene name {name!r}")
        values[name] = float(value)
    return values


def table_bytes(raw_dir: str | Path, spec: LibrarySpec) -> bytes:
    """The gzipped bytes of one library's table, checked against its own pin."""
    path = Path(raw_dir) / spec.raw_file
    if spec.tar_member is None:
        data = path.read_bytes()
    else:
        with tarfile.open(path) as archive:
            member = archive.extractfile(spec.tar_member)
            if member is None:
                raise RuntimeError(
                    f"{spec.tar_member} is not a file in {spec.raw_file}"
                )
            data = member.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != spec.table_sha256:
        raise RuntimeError(
            f"{spec.key}: table sha256 {digest} is not the pinned {spec.table_sha256}"
        )
    return data


def library_values(raw_dir: str | Path, spec: LibrarySpec) -> dict[str, float]:
    """One library's released values, with its row and zero counts asserted."""
    values = read_rpkm_table(table_bytes(raw_dir, spec))
    zeros = sum(1 for value in values.values() if value == 0.0)
    if len(values) != spec.rows or zeros != spec.zero_values:
        raise RuntimeError(
            f"{spec.key}: {len(values)} rows and {zeros} zeros, not the pinned "
            f"{spec.rows} and {spec.zero_values}"
        )
    return values


# --------------------------------------------------------------------------- #
# Record parts
# --------------------------------------------------------------------------- #
WEINBERG_YPD: Media = restated(YPD_LIQUID, MEDIUM)
"""Liquid YPD: the library composition plus this paper's own sentence."""


def environment() -> Environment:
    """The one culture every library comes from: liquid YPD at 30 C."""
    return Environment(
        media=WEINBERG_YPD, temperature=Temperature(value=float(TEMPERATURE_C.value))
    )


def genome_reference() -> ReferenceGenome:
    """BY4741, whose systematic names are written against the S288C R64 release."""
    return ReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=str(STRAIN.value),
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


def publication() -> Publication:
    """This paper, by DOI and PubMed id."""
    return Publication(
        pubmed_id=PUBMED_ID,
        pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{PUBMED_ID}/",
        doi=DOI,
        doi_url=f"https://doi.org/{DOI}",
    )


def footprint_phenotype(values: dict[str, float]) -> RibosomeFootprintPhenotype:
    """The RPF density vector of the one ribosome-profiling library."""
    return RibosomeFootprintPhenotype(
        footprint_rpkm=values, measurement_type=str(RPF_LIBRARY.value)
    )


def rnaseq_phenotype(
    spec: LibrarySpec, values: dict[str, float]
) -> RNASeqRPKMExpressionPhenotype:
    """The mRNA abundance vector of one RNA-seq library."""
    if spec.selection is None:
        raise ValueError(f"{spec.key} is not an RNA-seq library")
    return RNASeqRPKMExpressionPhenotype(
        expression_rpkm=values,
        rna_selection=str(spec.selection.value),
        measurement_type=RNASEQ_MEASUREMENT_TYPE,
    )


def stored_vector(experiment: Experiment) -> dict[str, float]:
    """The per-gene vector one built record carries, whichever leaf it is."""
    phenotype = experiment.phenotype
    if isinstance(phenotype, RibosomeFootprintPhenotype):
        return phenotype.footprint_rpkm
    if isinstance(phenotype, RNASeqRPKMExpressionPhenotype):
        return phenotype.expression_rpkm
    raise TypeError(f"{type(phenotype).__name__} is not a Weinberg 2016 phenotype")


class BuildAccounting(BaseModel):
    """What one build read and stored: records, and values per library."""

    dataset: str
    released_tables: int
    stored_records: int
    released_values: dict[str, int]
    stored_values: dict[str, int]
    stored_zero_values: dict[str, int]

    def check(self) -> None:
        """One record per released table, holding every released value."""
        if self.stored_records != self.released_tables:
            raise RuntimeError(
                f"{self.stored_records} records for {self.released_tables} tables"
            )
        if self.stored_values != self.released_values:
            raise RuntimeError(
                f"stored {self.stored_values} != released {self.released_values}"
            )


# --------------------------------------------------------------------------- #
# The datasets
# --------------------------------------------------------------------------- #
class _Weinberg2016Dataset(ExperimentDataset):
    """Shared retrieval and build of the two Weinberg 2016 classes."""

    organism = Organism.scerevisiae
    #: Every record is the unperturbed BY4741 strain.
    has_gene_perturbations = False
    KIND: LibraryKind

    def __init__(
        self,
        root: str,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; no genome is read, the released gene names are the keys."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def raw_file_names(self) -> list[str]:
        """The mirrored files that hold this class's tables, each once."""
        return list(dict.fromkeys(spec.raw_file for spec in libraries(self.KIND)))

    def download(self) -> None:
        """Link the mirrored files into ``raw/`` after verifying their pins."""
        manifest = load_manifest()
        os.makedirs(self.raw_dir, exist_ok=True)
        for name in self.raw_file_names:
            check_manifest_pin(name, manifest_sha256(manifest, name), RAW_PINS[name])
            link_verified(
                raw_mirror_dir() / name, osp.join(self.raw_dir, name), RAW_PINS[name]
            )

    def _records(
        self, values: dict[str, dict[str, float]]
    ) -> tuple[ExperimentReference, list[Experiment]]:
        """The reference and one experiment per library, in release order."""
        raise NotImplementedError

    @post_process
    def process(self) -> None:
        """Build one record per released table of this class; write LMDB."""
        verify_raw_files(
            self.raw_dir, {name: RAW_PINS[name] for name in self.raw_file_names}
        )
        specs = libraries(self.KIND)
        values = {spec.key: library_values(self.raw_dir, spec) for spec in specs}
        reference, experiments = self._records(values)
        pub = publication()

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for index, experiment in enumerate(experiments):
                txn.put(
                    f"{index}".encode(),
                    self._intern_record(experiment, reference, pub, itxn),
                )
        env.close()
        interned_env.close()

        # Count what the records carry, not what was parsed, so a value lost between
        # the table and the record is caught.
        stored = {
            spec.key: stored_vector(experiment)
            for spec, experiment in zip(specs, experiments, strict=True)
        }
        accounting = BuildAccounting(
            dataset=self.name,
            released_tables=len(specs),
            stored_records=len(experiments),
            released_values={spec.key: spec.rows for spec in specs},
            stored_values={key: len(v) for key, v in stored.items()},
            stored_zero_values={
                key: sum(1 for x in v.values() if x == 0.0) for key, v in stored.items()
            },
        )
        accounting.check()
        with open(
            osp.join(self.preprocess_dir, "build_accounting.json"), "w"
        ) as handle:
            handle.write(accounting.model_dump_json(indent=2))
        log.info(
            "%s: %d records, values %s",
            self.name,
            accounting.stored_records,
            accounting.stored_values,
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError(f"{type(self).__name__} builds records in process()")


@register_dataset
class RibosomeFootprintWeinberg2016Dataset(_Weinberg2016Dataset):
    """Weinberg 2016 ribosome-protected-fragment RPKM of BY4741 in YPD (1 record)."""

    organism = Organism.scerevisiae
    KIND = LibraryKind.ribosome_footprint

    def __init__(
        self,
        root: str = "data/torchcell/ribosome_footprint_weinberg2016",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize at the default dev-tree root."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return RibosomeFootprintExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return RibosomeFootprintExperimentReference

    def _records(
        self, values: dict[str, dict[str, float]]
    ) -> tuple[ExperimentReference, list[Experiment]]:
        """The one RPF library, which is also its own reference."""
        experiments: list[Experiment] = [
            RibosomeFootprintExperiment(
                dataset_name=self.name,
                genotype=Genotype(perturbations=[]),
                environment=environment(),
                phenotype=footprint_phenotype(values[spec.key]),
            )
            for spec in libraries(self.KIND)
        ]
        reference = RibosomeFootprintExperimentReference(
            dataset_name=self.name,
            genome_reference=genome_reference(),
            environment_reference=environment(),
            phenotype_reference=footprint_phenotype(values["rpf"]),
        )
        return reference, experiments


@register_dataset
class RnaSeqRpkmWeinberg2016Dataset(_Weinberg2016Dataset):
    """Weinberg 2016 RNA-seq RPKM under four mRNA enrichments (4 records)."""

    organism = Organism.scerevisiae
    KIND = LibraryKind.rnaseq

    def __init__(
        self,
        root: str = "data/torchcell/rnaseq_rpkm_weinberg2016",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize at the default dev-tree root."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return RNASeqRPKMExpressionExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return RNASeqRPKMExpressionExperimentReference

    def _records(
        self, values: dict[str, dict[str, float]]
    ) -> tuple[ExperimentReference, list[Experiment]]:
        """One record per enrichment; the Ribo-Zero library is the reference."""
        by_key = {spec.key: spec for spec in libraries(self.KIND)}
        experiments: list[Experiment] = [
            RNASeqRPKMExpressionExperiment(
                dataset_name=self.name,
                genotype=Genotype(perturbations=[]),
                environment=environment(),
                phenotype=rnaseq_phenotype(spec, values[spec.key]),
            )
            for spec in by_key.values()
        ]
        reference = RNASeqRPKMExpressionExperimentReference(
            dataset_name=self.name,
            genome_reference=genome_reference(),
            environment_reference=environment(),
            phenotype_reference=rnaseq_phenotype(
                by_key[REFERENCE_LIBRARY], values[REFERENCE_LIBRARY]
            ),
        )
        return reference, experiments
