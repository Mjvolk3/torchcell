# torchcell/datasets/ecoli/reyes2011
# [[torchcell.datasets.ecoli.reyes2011]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/ecoli/reyes2011
# Test file: tests/torchcell/datasets/ecoli/test_reyes2011.py
"""Reyes 2011 n-butanol genomic-library enrichment: raw mirror, sourcing, loader.

Reyes, Almario and Kao 2011 (PLoS ONE 6(3): e17678, doi:10.1371/journal.pone.0017678,
citation key ``reyesGenomicLibraryScreens2011``) cloned 2 to 3 kb fragments of *E. coli*
K-12 BW25113 genomic DNA into the pSMART-LC Kan vector, carried the pooled library
through four serial batch transfers at increasing n-butanol (0.5, 0.9, 1.3 and 1.7%
v/v) beside four control transfers without n-butanol, and after each step hybridized
the library's plasmid DNA against the unchallenged library on a two-color Agilent
array. The release is GEO series GSE26223: 16 samples (8 enrichment steps, each on two
arrays), each a table of 4,062 probes with one ``normalized log2 ratio (Cy3/Cy5)
representing sample/reference``.

WHAT IS STORED. One ``EnvironmentResponseExperiment`` per released numeric cell of the
16 sample tables, ``MeasurementType.log2_ratio``. The 16 tables carry 64,992 cells, of
which 1,276 are empty (no value released for that probe on that array), so 63,716
records. Each array is its own record (``replicate_id`` is the GEO sample title,
``screen_id`` the enrichment step), never a mean of the two arrays of a step.

THE GENOTYPE. A probe reports the abundance of the library plasmids whose insert
carries that probe's sequence, so the strain a record describes is BW25113 with an
extra plasmid-borne copy of the probed gene: ``GeneAdditionPerturbation``
(``localization=episomal_replicon``, ``is_heterologous=False`` because every insert is
BW25113's own DNA). ``systematic_gene_name`` is the platform's ``ORF`` column verbatim
and ``perturbed_gene_name`` its ``GENE_SYMBOL``. The catalog array also carries probes
designed against CFT073, EDL933 and Sakai genes; the authors released 511 such rows
(``c_####``, ``Z####``, ``ECs####`` and one ``ABE-`` accession) beside 3,551 b-numbers,
and all 4,062 are stored under the released identifier. No annotation is consulted.
``placement`` is a typed gap: the library is a pool of random fragments, no clone was
sequenced, and the insert that carries a gene (its ends, its neighbors) is not released.

THE ENVIRONMENT. GEO states the enrichment medium ("M9 minimal media (5 g/L glucose)");
the paper's Methods do not. A challenge step carries one ``SmallMoleculePerturbation``
(n-butanol at the step's concentration); a control step carries none. Step ``k`` takes
the ``k``-th of the four concentrations the sources list in increasing order, which is
the reading "serial transfers ... in increasing concentration" supports; Figure S1,
the scheme, is a raster with no text layer. A step's culture descends from every
earlier step's, a history the environment cannot state and ``screen_id`` names. The
enrichment temperature is not stated and is a typed gap. The reference is the
unchallenged library, which the paper grew in LB at 37 C; its log2 ratio against itself
is 0 by the definition of the released value.

NOT STORED. ``GSE26223_RAW.tar`` holds the 16 GenePix result files (15,744 scanned
features each, both channels, unnormalized). They are the scanner output the released
values were computed from, not a second set of measurements, and the loader does not
read them.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import os.path as osp
import re
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, ConfigDict

from torchcell.data import (
    ExperimentDataset,
    Organism,
    check_manifest_pin,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.data.experiment_dataset import file_sha256
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.schema import (
    AssayType,
    Concentration,
    ConcentrationUnit,
    Environment,
    EnvironmentPerturbationType,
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
    Temperature,
)
from torchcell.datasets.bacteria_common import assembly_reference
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import (
    ArtifactRecord,
    Manifest,
    RetrievalMethod,
    RetrievalRecord,
)
from torchcell.sequence.genome.ecoli.k12 import EcoliK12StrainName
from torchcell.verification.report import Provenance, VerificationReport
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

log = logging.getLogger(__name__)

CITATION_KEY: Final = "reyesGenomicLibraryScreens2011"
PAPER_DOI: Final = "10.1371/journal.pone.0017678"
PUBMED_ID: Final = "21408113"
GEO_SERIES: Final = "GSE26223"
GEO_PLATFORM: Final = "GPL8984"
DATASET_ROOT_REL: Final = "data/torchcell/butanol_library_enrichment_reyes2011"
REGISTRY_NAME: Final = "butanol_library_enrichment_reyes2011"
RAW_DIR_REL: Final = f"torchcell-raw/{CITATION_KEY}"
MG1655_NAMESPACE: Final = "ecoli_k12_mg1655_bnumber"
REFERENCE_STRAIN: Final[EcoliK12StrainName] = "BW25113"

PAPER_MD: Final = "paper.md"
PAPER_MD_SHA256: Final = (
    "cf6e6be4ad2acea51657a1d8693bf402eea443e0f594314d64a281a003074647"
)

SOFT_RELPATH: Final = "geo/GSE26223_family.soft.gz"
SOFT_NAME: Final = "GSE26223_family.soft.gz"
SOFT_SHA256: Final = "b8702b543d961005dd9f7097dc4db297c6810f4d3daa6f59f53de8cb92a001be"
SOFT_URL: Final = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE26nnn/GSE26223/soft/"
    "GSE26223_family.soft.gz"
)
SOFT_RETRIEVED_AT: Final = "2026-12-08T00:28:40+00:00"

EXPECTED_SAMPLES: Final = 16
EXPECTED_PROBES: Final = 4062
EXPECTED_CELLS: Final = 64992
EXPECTED_EMPTY_CELLS: Final = 1276
EXPECTED_RECORDS: Final = 63716

UNITS: Final = (
    "normalized log2 ratio (Cy3/Cy5) representing sample/reference: plasmid DNA of the "
    "library after an enrichment step over plasmid DNA of the unchallenged library, "
    "per array probe"
)
SOURCE_ORGANISM: Final = "Escherichia coli K-12 BW25113"
VECTOR: Final = "pSMART-LC Kan"

PUBLICATION: Final = Publication(
    pubmed_id=PUBMED_ID,
    pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{PUBMED_ID}/",
    doi=PAPER_DOI,
    doi_url=f"https://doi.org/{PAPER_DOI}",
)


# --------------------------------------------------------------------------- #
# Sourcing
# --------------------------------------------------------------------------- #
_PAPER_PROVENANCE: Final = Provenance(
    source_uri=PAPER_MD,
    citation_key=CITATION_KEY,
    sha256=PAPER_MD_SHA256,
    method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
)
_SOFT_PROVENANCE: Final = Provenance(
    source_uri=SOFT_RELPATH,
    citation_key=CITATION_KEY,
    sha256=SOFT_SHA256,
    method=f"GEO {GEO_SERIES} family SOFT, gunzipped (raw mirror)",
)


def _paper(value: Any, quote: str, *, note: str | None = None) -> SourcedValue:
    """A value bound to a verbatim quote in the sha256-pinned ``paper.md``."""
    return SourcedValue(
        value=value, quote=quote, note=note, provenance=_PAPER_PROVENANCE
    )


def _soft(value: Any, quote: str, *, note: str | None = None) -> SourcedValue:
    """A value bound to a verbatim quote in the sha256-pinned GEO family SOFT file."""
    return SourcedValue(
        value=value, quote=quote, note=note, provenance=_SOFT_PROVENANCE
    )


PAPER_SOURCED: Final[dict[str, SourcedValue]] = {
    "host_strain": _paper(
        "BW25113", "The E. coli K-12 strain, BW25113", note="the library's DNA and host"
    ),
    "insert_bp": _paper(
        (2000, 3000),
        "The genomic DNA was fragmented to pieces between 2000 and 3000 base pairs "
        "using sonication",
    ),
    "vector": _paper(
        VECTOR,
        "The library of repaired DNA fragments were ligated to the pSMART-LC Kan "
        "vector (Lucigen Corporation)",
    ),
    "library_colonies": _paper(
        14000,
        "Cells (approximately 14,000 colonies) were recovered from the plates and "
        "frozen stocks of the genomic library were made",
    ),
    "butanol_percent_v_v": _paper(
        (0.5, 0.9, 1.3, 1.7),
        "The genomic library was exposed to increasing concentrations of n-butanol "
        "(0.5%, 0.9%, 1.3%, and 1.7% (v/v)) via batch serial transfers.",
        note="the Methods print the first as 0% ('0%, 0.9%, 1.3% and 1.7% n-butanol "
        "v/v'); the Results and the GEO growth protocol both give 0.5",
    ),
    "controls": _paper(
        "no n-butanol",
        "To reduce false positives, control enrichments in the absence of n-butanol "
        "were included.",
    ),
    "reference_culture": _paper(
        {"medium": "LB", "celsius": 37.0},
        "The genomic library was inoculated in 25 ml of LB and incubated at "
        "$37^{\\circ}\\mathrm{C}$ until $\\mathrm{OD}_{600}$ of approximately 0.6 was "
        "reached. A sample was collected to be used as the reference.",
    ),
    "reference_channel": _paper(
        "unchallenged library",
        "using the unchallenged (original) E. coli genomic library as reference",
    ),
    "sampling": _paper(
        "one sample per transfer at OD600 of about 0.7",
        "For each serial transfer, when the cultures reached the desired "
        "$\\mathrm{OD}_{600}$ (approximately 0.7), a sample was taken",
    ),
    "normalization": _paper(
        "LOWESS",
        "The Microarray Data Analysis System software was used to normalize the data "
        "using LOWESS based normalization algorithm [60,61].",
    ),
    "deposit": _paper(
        GEO_SERIES,
        "All raw data is MIAME compliant and have been deposited in the GEO database "
        "with accession number GSE26223.",
    ),
}

SOFT_SOURCED: Final[dict[str, SourcedValue]] = {
    "value": _soft(
        "log2(sample/reference)",
        "#VALUE = normalized log2 ratio (Cy3/Cy5) representing sample/reference",
    ),
    "medium": _soft(
        {"base": "M9", "glucose_g_per_l": 5.0},
        "The cells were grown in M9 minimal media (5 g/L glucose), and in increasing "
        "concentration of n-butanol (0.5, 0.9, 1.3 and 1.7% v/v).",
        note="the M9 salts recipe is not stated in GEO or in the paper",
    ),
    "design": _soft(
        {"arrays_per_step": 2, "replicate_kind": "technical"},
        "Two technical replicas.  Samples 1, 3, 5, and 7 are the serial transfers "
        "(samples 15, 13, 11, and 9 are their respective replicas).  Samples 2, 4, 6 "
        "and 8 are the controls grown in absence of n-butanol (samples 16, 14, 12 and "
        "10 are their respective replicas)",
    ),
    "reference_channel": _soft(
        "Non-challenged Library", "!Sample_source_name_ch2 = Non-challenged Library"
    ),
    "molecule": _soft(
        "plasmid DNA", "!Sample_characteristics_ch1 = extracted molecule: plasmid DNA"
    ),
    "processing": _soft(
        "GenePix Pro 6.0, MIDAS LOWESS",
        "The image analysis performed using GenePix Pro 6.0 Software (Molecular "
        "Devices), normalized with MIDAS (LOWESS method)",
    ),
}

_PAPER_LOOKED_IN: Final = Provenance(
    source_uri=PAPER_MD,
    citation_key=CITATION_KEY,
    sha256=PAPER_MD_SHA256,
    method="Results and Materials and Methods read in full",
)
_SOFT_LOOKED_IN: Final = Provenance(
    source_uri=SOFT_RELPATH,
    citation_key=CITATION_KEY,
    sha256=SOFT_SHA256,
    method="series, platform and all 16 sample headers and tables",
)


def _gap(
    field: str, note: str, looked_in: Provenance = _SOFT_LOOKED_IN
) -> ProvenanceGap:
    return ProvenanceGap(
        field=field,
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=looked_in,
        note=note,
    )


RECORD_GAPS: Final = (
    _gap(
        "environment_response_uncertainty",
        "one normalized log2 ratio per probe per array; no per-value dispersion is "
        "released",
    ),
    _gap("environment_response_se", "no dispersion is released to reduce to an SE"),
)
PLACEMENT_GAP: Final = _gap(
    "placement",
    "the library is a pool of random 2 to 3 kb BW25113 fragments in pSMART-LC Kan; no "
    "clone was sequenced and no insert coordinates are released, so which fragment "
    "carries a probed gene is not stated",
    looked_in=_PAPER_LOOKED_IN,
)
TEMPERATURE_GAP: Final = _gap(
    "temperature",
    "37 C is stated for the overnight cultures and for the LB culture the reference "
    "was taken from, not for the serial transfers",
    looked_in=_PAPER_LOOKED_IN,
)


# --------------------------------------------------------------------------- #
# Reading the family SOFT file
# --------------------------------------------------------------------------- #
class SoftFormatError(ValueError):
    """The family SOFT file is not laid out as the loader pins it."""


class Probe(BaseModel):
    """One GPL8984 platform row, as released."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    platform_id: str
    probe_name: str
    orf: str
    gene_symbol: str


class Sample(BaseModel):
    """One GEO sample: its released title, parsed, and its value column as text."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    accession: str
    title: str
    arm: str
    step: int
    replicate: int
    cells: tuple[tuple[str, str], ...]

    @property
    def screen(self) -> str:
        """The enrichment step without its array suffix (``Control_Step_2``)."""
        return self.title.rsplit("-", 1)[0]


class Release(BaseModel):
    """The platform rows the samples use and the 16 sample tables."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    probes: dict[str, Probe]
    samples: tuple[Sample, ...]


_TITLE: Final = re.compile(r"^(Butanol_Challenge|Control)_Step_([1-4])-([12])$")
_PLATFORM_COLUMNS: Final = ("ID", "NAME", "ORF", "GENE_SYMBOL")


def _table(lines: list[str], begin: str, end: str, start: int) -> tuple[list[str], int]:
    """The lines strictly between ``begin`` and ``end`` at or after ``start``."""
    first = lines.index(begin, start) + 1
    last = lines.index(end, first)
    return lines[first:last], last


def read_soft(path: str | Path) -> Release:
    """Parse the platform table and every sample table of the gzipped family SOFT."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        lines = handle.read().split("\n")
    platform, cursor = _table(lines, "!platform_table_begin", "!platform_table_end", 0)
    header = platform[0].split("\t")
    missing = [name for name in _PLATFORM_COLUMNS if name not in header]
    if missing:
        raise SoftFormatError(f"platform table lacks columns {missing}")
    column = {name: header.index(name) for name in _PLATFORM_COLUMNS}
    platform_rows = {
        cells[column["ID"]]: cells
        for cells in (row.split("\t") for row in platform[1:])
    }

    samples: list[Sample] = []
    while True:
        starts = [
            i for i in range(cursor, len(lines)) if lines[i].startswith("^SAMPLE = ")
        ]
        if not starts:
            break
        accession = lines[starts[0]].split(" = ", 1)[1]
        title_line = next(
            line for line in lines[starts[0] :] if line.startswith("!Sample_title = ")
        )
        title = title_line.split(" = ", 1)[1]
        match = _TITLE.match(title)
        if match is None:
            raise SoftFormatError(f"{accession}: unreadable sample title {title!r}")
        table, cursor = _table(
            lines, "!sample_table_begin", "!sample_table_end", starts[0]
        )
        if table[0] != "ID_REF\tVALUE":
            raise SoftFormatError(f"{accession}: sample table header {table[0]!r}")
        cells = tuple((row.split("\t")[0], row.split("\t")[1]) for row in table[1:])
        samples.append(
            Sample(
                accession=accession,
                title=title,
                arm=match.group(1),
                step=int(match.group(2)),
                replicate=int(match.group(3)),
                cells=cells,
            )
        )

    used = {platform_id for sample in samples for platform_id, _ in sample.cells}
    unknown = sorted(used - platform_rows.keys())
    if unknown:
        raise SoftFormatError(f"sample rows name unknown platform ids {unknown[:5]}")
    probes = {
        platform_id: Probe(
            platform_id=platform_id,
            probe_name=platform_rows[platform_id][column["NAME"]],
            orf=platform_rows[platform_id][column["ORF"]],
            gene_symbol=platform_rows[platform_id][column["GENE_SYMBOL"]],
        )
        for platform_id in sorted(used, key=int)
    }
    return Release(probes=probes, samples=tuple(samples))


# --------------------------------------------------------------------------- #
# Record builders
# --------------------------------------------------------------------------- #
def m9_glucose() -> Media:
    """The enrichment medium as GEO states it: M9 with 5 g/L glucose."""
    statement = SOFT_SOURCED["medium"]
    return Media(
        name="M9 minimal media (5 g/L glucose) (Reyes 2011, GEO GSE26223)",
        state="liquid",
        is_synthetic=True,
        base_medium="M9",
        components=[
            MediaComponent(
                compound=resolved_compound("D-glucose"),
                role=MediaComponentRole.carbon_source,
                concentration=Concentration(
                    value=float(statement.value["glucose_g_per_l"]),
                    unit=ConcentrationUnit.g_per_l,
                ),
                provenance=[statement],
            )
        ],
        provenance=[statement],
    )


def lb_reference_medium() -> Media:
    """The LB the unchallenged library grew in; the paper names no formulation."""
    return Media(
        name="LB (formulation not stated) (Reyes 2011 reference culture)",
        state="liquid",
        is_synthetic=False,
        base_medium="LB",
        components=[],
        provenance=[PAPER_SOURCED["reference_culture"]],
    )


def butanol_percent(step: int) -> float:
    """The n-butanol concentration (% v/v) of challenge step ``step`` (1 to 4)."""
    return float(PAPER_SOURCED["butanol_percent_v_v"].value[step - 1])


def environment(arm: str, step: int) -> Environment:
    """M9 glucose, with n-butanol at the step's concentration on the challenge arm."""
    perturbations: list[EnvironmentPerturbationType] = []
    if arm == "Butanol_Challenge":
        perturbations.append(
            SmallMoleculePerturbation(
                compound=resolved_compound("n-butanol"),
                concentration=Concentration(
                    value=butanol_percent(step), unit=ConcentrationUnit.percent_v_v
                ),
            )
        )
    return Environment(
        media=m9_glucose(),
        temperature=None,
        perturbations=perturbations,
        provenance_gaps=[TEMPERATURE_GAP],
    )


def reference_environment() -> Environment:
    """The unchallenged library's culture: LB at 37 C."""
    statement = PAPER_SOURCED["reference_culture"]
    return Environment(
        media=lb_reference_medium(),
        temperature=Temperature(value=float(statement.value["celsius"])),
    )


def phenotype(value: float, sample: Sample) -> EnvironmentResponsePhenotype:
    """One released normalized log2 ratio of one array, verbatim."""
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.log2_ratio,
        assay_type=AssayType.other,
        environment_response=value,
        units=UNITS,
        n_samples=1,
        sample_unit=SampleUnit.technical_replicate,
        screen_id=sample.screen,
        replicate_id=sample.title,
        provenance_gaps=list(RECORD_GAPS),
    )


def reference_phenotype() -> EnvironmentResponsePhenotype:
    """The unchallenged library against itself: log2 ratio 0 by definition."""
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.log2_ratio,
        assay_type=AssayType.other,
        environment_response=0.0,
        units=UNITS,
        provenance_gaps=list(RECORD_GAPS),
    )


def genotype(probe: Probe) -> Genotype:
    """BW25113 with a library plasmid carrying the probed gene, as released."""
    return Genotype(
        perturbations=[
            GeneAdditionPerturbation(
                systematic_gene_name=probe.orf,
                perturbed_gene_name=probe.gene_symbol,
                gene_namespace=MG1655_NAMESPACE,
                source_organism=SOURCE_ORGANISM,
                is_heterologous=False,
                localization=Localization.episomal_replicon,
                replicon_statement=PAPER_SOURCED["vector"].quote,
                construct_name=VECTOR,
                placement=None,
                provenance_gaps=[PLACEMENT_GAP],
            )
        ]
    )


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/reyesGenomicLibraryScreens2011``."""
    return Path(data_root or os.environ["DATA_ROOT"]) / RAW_DIR_REL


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


def deposit_soft(source: str | Path, data_root: str | None = None) -> Path:
    """Add the family SOFT file to the raw mirror and record its retrieval.

    The mirror was opened with ``GSE26223_RAW.tar`` only; the released values live in
    the series' family SOFT file, which the paper's GEO accession names. ``source`` is
    a local copy fetched from :data:`SOFT_URL`. Idempotent by sha256: a matching mirror
    file is kept and a differing one raises. Every other manifest record is kept.
    """
    if file_sha256(source) != SOFT_SHA256:
        raise RuntimeError(f"{source} is not the pinned family SOFT file")
    root = raw_mirror_dir(data_root)
    dest = root / SOFT_RELPATH
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if file_sha256(dest) != SOFT_SHA256:
            raise RuntimeError(f"{dest} exists with a different sha256; refusing")
    else:
        shutil.copy2(source, dest)
    manifest = load_manifest(data_root)
    record = ArtifactRecord(
        path=SOFT_RELPATH,
        role="raw_data",
        bytes=dest.stat().st_size,
        sha256=SOFT_SHA256,
        source=SOFT_URL,
        original_filename=SOFT_NAME,
        retrieval=RetrievalRecord(
            method=RetrievalMethod.direct_url,
            source_url=SOFT_URL,
            retriever="torchcell.literature.retrieve.direct_url",
            params={"url": SOFT_URL},
            sha256=SOFT_SHA256,
            retrieved_at=SOFT_RETRIEVED_AT,
        ),
    )
    kept = [r for r in manifest.files if r.path != SOFT_RELPATH]
    sources = [s for s in manifest.si_data_sources if s != SOFT_URL]
    updated = manifest.model_copy(
        update={
            "files": [*kept, record],
            "si_data_sources": [*sources, SOFT_URL],
            "created_at": datetime.now(UTC).isoformat(),
        }
    )
    (root / "manifest.json").write_text(updated.model_dump_json(indent=2))
    return dest


# --------------------------------------------------------------------------- #
# The dataset
# --------------------------------------------------------------------------- #
@register_dataset
class ButanolLibraryEnrichmentReyes2011Dataset(ExperimentDataset):
    """Reyes 2011 GSE26223: 63,716 log2 ratios of a plasmid library under n-butanol."""

    organism = Organism.ecoli

    def __init__(
        self,
        root: str = DATASET_ROOT_REL,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize at the dev-tree root."""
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
        """The one consumed file, the GSE26223 family SOFT."""
        return [SOFT_NAME]

    def download(self) -> None:
        """Link the SOFT file from the raw mirror after checking its manifest pin."""
        data_root = os.environ["DATA_ROOT"]
        check_manifest_pin(
            SOFT_RELPATH,
            manifest_sha256(load_manifest(data_root), SOFT_RELPATH),
            SOFT_SHA256,
        )
        os.makedirs(self.raw_dir, exist_ok=True)
        link_verified(
            raw_mirror_dir(data_root) / SOFT_RELPATH,
            osp.join(self.raw_dir, SOFT_NAME),
            SOFT_SHA256,
        )

    @post_process
    def process(self) -> None:
        """One record per released numeric cell of the 16 sample tables."""
        verify_raw_files(self.raw_dir, {SOFT_NAME: SOFT_SHA256})
        release = read_soft(osp.join(self.raw_dir, SOFT_NAME))
        n_cells = sum(len(sample.cells) for sample in release.samples)
        if (len(release.samples), len(release.probes), n_cells) != (
            EXPECTED_SAMPLES,
            EXPECTED_PROBES,
            EXPECTED_CELLS,
        ):
            raise RuntimeError(
                f"{len(release.samples)} samples, {len(release.probes)} probes and "
                f"{n_cells} cells, expected {EXPECTED_SAMPLES}, {EXPECTED_PROBES} and "
                f"{EXPECTED_CELLS}"
            )

        reference = EnvironmentResponseExperimentReference(
            dataset_name=self.name,
            genome_reference=assembly_reference(REFERENCE_STRAIN),
            environment_reference=reference_environment(),
            phenotype_reference=reference_phenotype(),
        )
        genotypes = {
            platform_id: genotype(probe)
            for platform_id, probe in release.probes.items()
        }
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        index = 0
        empty: dict[str, list[str]] = {}
        stored: dict[str, int] = {}
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for sample in release.samples:
                sample_environment = environment(sample.arm, sample.step)
                stored[sample.accession] = 0
                empty[sample.accession] = []
                for platform_id, text in sample.cells:
                    if text == "":
                        empty[sample.accession].append(release.probes[platform_id].orf)
                        continue
                    experiment = EnvironmentResponseExperiment(
                        dataset_name=self.name,
                        genotype=genotypes[platform_id],
                        environment=sample_environment,
                        phenotype=phenotype(float(text), sample),
                    )
                    txn.put(
                        f"{index}".encode(),
                        self._intern_record(experiment, reference, PUBLICATION, itxn),
                    )
                    index += 1
                    stored[sample.accession] += 1
        env.close()
        interned_env.close()
        n_empty = sum(len(orfs) for orfs in empty.values())
        if (index, n_empty) != (EXPECTED_RECORDS, EXPECTED_EMPTY_CELLS):
            raise RuntimeError(
                f"wrote {index} records and skipped {n_empty} empty cells, expected "
                f"{EXPECTED_RECORDS} and {EXPECTED_EMPTY_CELLS}"
            )
        self._write_ledgers(release, stored, empty)
        log.info("Reyes 2011 library enrichment: %d records", index)

    def _write_ledgers(
        self, release: Release, stored: dict[str, int], empty: dict[str, list[str]]
    ) -> None:
        """The count ledger (every released cell accounted for) and the sourcing table."""
        out = Path(self.preprocess_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "not_stored.json").write_text(
            json.dumps(
                {
                    "dataset": self.name,
                    "released_cells": sum(len(s.cells) for s in release.samples),
                    "stored_records": sum(stored.values()),
                    "samples": [
                        {
                            "accession": s.accession,
                            "title": s.title,
                            "released_cells": len(s.cells),
                            "stored": stored[s.accession],
                            "empty": len(empty[s.accession]),
                        }
                        for s in release.samples
                    ],
                    "not_stored": [
                        {
                            "what": "sample-table cells whose VALUE is empty",
                            "cells": sum(len(orfs) for orfs in empty.values()),
                            "why": "no value is released for that probe on that "
                            "array, so there is no measurement to store",
                            "orfs_by_sample": empty,
                        }
                    ],
                },
                indent=2,
            )
        )
        (out / "sourced_values.json").write_text(
            json.dumps(
                {
                    "paper": {
                        k: v.model_dump(mode="json") for k, v in PAPER_SOURCED.items()
                    },
                    "geo_soft": {
                        k: v.model_dump(mode="json") for k, v in SOFT_SOURCED.items()
                    },
                },
                indent=2,
            )
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process()."""
        raise NotImplementedError(
            "ButanolLibraryEnrichmentReyes2011Dataset builds records in process()"
        )


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #
def verify_build(
    dataset_root: str, *, data_root: str | None = None
) -> VerificationReport:
    """L0-L4 over the built store, as the environment-response family run verifies it.

    The registry entry (``runners.ENVIRONMENT_RESPONSE_DATASETS[REGISTRY_NAME]``) is the
    one specification; ``dataset_root`` must be the store that entry names.
    """
    from torchcell.verification import runners

    root = data_root or os.environ["DATA_ROOT"]
    expected = osp.join(
        root, runners.ENVIRONMENT_RESPONSE_DATASETS[REGISTRY_NAME]["root"]
    )
    if osp.abspath(dataset_root) != osp.abspath(expected):
        raise ValueError(f"{dataset_root} is not the registered store {expected}")
    return runners.verify_environment_response_entry(REGISTRY_NAME, root)
