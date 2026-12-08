# torchcell/datasets/scerevisiae/si2017
# [[torchcell.datasets.scerevisiae.si2017]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/si2017
# Test file: tests/torchcell/datasets/scerevisiae/test_si2017.py
"""Si 2017 genome-scale cDNA overexpression / RNAi-knockdown glycerol-utilization screen.

Si, Chao, Min, Wu, Ren & Zhao 2017 (Nat Commun 8:15187, doi:10.1038/ncomms15187; PMID
28469255) built an automated genome-scale engineering platform in *S. cerevisiae*
CEN.PK2-1c (the CAD strain, an integrated RNAi pathway). One full-length-enriched cDNA
library was cloned after the constitutive promoter P_TEF1 on the episomal URA3 plasmid
pRS416: a cDNA in the SENSE direction overexpresses its gene, the same cDNA ANTISENSE
knocks it down through the RNAi pathway (Fig. 1b). The pooled plasmid library was
competitively enriched in synthetic SC-U 3% glycerol medium, and each modulation part's
relative frequency was tracked by amplicon sequencing before and after enrichment.

RECORD = one (gene x modulation mode) ``EnvironmentResponseExperiment``. Supplementary
Data 2 (``si/si3.xlsx``, sheet "a. Frequency of all parts") releases 6,269 gene rows,
each carrying an overexpression (OE) part and a knockdown (KD) part, so 6,269 x 2 =
12,538 released measurements, every one stored:

- GENOTYPE, three perturbations, none resolved against a genome:
  * the modulated gene as a ``ReleasedIdentifierPerturbation`` under the systematic ORF
    name the table releases verbatim (``YLR390W-A``), ``released_kind`` =
    ``cdna_overexpression`` for an OE part or ``rnai_knockdown`` for a KD part
    (``rnai_knockdown`` is the member open PR #1309 adds for Crook 2016; this loader
    DEPENDS ON #1309 and reuses it, it is not a second definition);
  * the plasmid-borne cassette as a ``GeneAdditionPerturbation`` (the added DNA: a
    full-length cDNA of the gene, sense for OE and antisense for KD, under P_TEF1 on the
    episomal plasmid pRS416), ``placement=None`` with a typed gap (no construct contig
    is deposited);
  * the RNAi machinery (Dicer + Argonaute) integrated into CEN.PK2-1c that defines the
    CAD strain, a constant chromosomal background of every library member.
- ENVIRONMENT: ``SI_SC_U_GLYCEROL`` (library ``SC`` minus uracil, the 2% glucose carbon
  source replaced by 3% glycerol, the pRS416 URA3 selection), 30 C, aerobic.
- PHENOTYPE: ``measurement_type=abundance_fold_change`` (additive this build),
  ``assay_type=pooled_competitive_growth_barcode``, ``environment_response`` = the
  LINEAR after/before frequency fold change, where frequency = (read count + 0.5)/(total
  read count of the same modulation mode) (Methods). The fold change is computed from the
  released integer read counts with the paper's own formula, not read from a cached
  spreadsheet cell, so the build does not depend on Excel's formula cache; the computed
  value is audited against a few named rows. ``n_samples=1``, ``sample_unit=pooled``, no
  dispersion (the pooled screen releases one before/after comparison). The reference is
  the un-enriched baseline, fold change 1.0 by the definition of the ratio, on the
  CEN.PK113-7D assembly.

WHAT IS NOT A RECORD, deliberately:

- the isobutanol titre and cellulase-display phenotypes the candidate row names are
  FIGURE-ONLY (Fig. 2b/2c/2d): the paper plots them with no released per-strain matrix,
  so digitizing them would invent values. Only the glycerol screen releases a genome-wide
  per-part data table (Supplementary Data 2).
- the acetic-acid (HAc) tolerance membership of Supplementary Data 3 (``si/si4.xlsx``) is
  a separate boolean round-membership table and is not loaded here.
- the raw per-barcode read counts per location of Supplementary Data 1 (``si/si2.xlsx``)
  are the inputs to the Supplementary Data 2 frequencies, not a second measurement.

DATA SOURCE: the raw mirror
``$DATA_ROOT/torchcell-raw/siAutomatedMultiplexGenomescale2017/`` holds the PMC-cloud
supplementary workbook ``si/si3.xlsx`` (Supplementary Data 2), sha256-pinned here and in
the mirror manifest. Verbatim quotes are bound to the sha256-pinned MinerU OCR of the
article (``paper.md``). No PDF text layer is read.
"""

from __future__ import annotations

import logging
import os
import os.path as osp
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import openpyxl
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
from torchcell.datamodels.media import SC_URA
from torchcell.datamodels.schema import (
    SGD_S288C_NAMESPACE,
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
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SampleUnit,
    Temperature,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import Manifest
from torchcell.sequence.genome.registry import (
    SCEREVISIAE_CENPK113_7D,
    SCEREVISIAE_CENPK113_7D_GENBANK_ACCESSION,
)
from torchcell.verification.report import Provenance
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

DOI = "10.1038/ncomms15187"
PMID = "28469255"

CITATION_KEY = "siAutomatedMultiplexGenomescale2017"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"

SI3_FILENAME = "si3.xlsx"
SI3_REL = "si/si3.xlsx"
SI3_SHA256 = "86e3b44a44312a1b5a6a5d1c02aa3408d7391cec9855f90a8d55cd3c7aa40729"
SI3_SHEET = "a. Frequency of all parts"

PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "4bbdce30184abf108c82694aafdc092d5c7cdc3a454ee7dcfff023c5e22f2909"

GENE_NAMESPACE: Final = SGD_S288C_NAMESPACE
HOST_STRAIN = "CEN.PK2-1c"
SCREEN_ID = "glycerol_utilization_enrichment"
FREQUENCY_UNITS = (
    "(after-enrichment frequency)/(before-enrichment frequency); "
    "frequency = (read count + 0.5)/(total read count of the same modulation mode)"
)


def _paper(
    value: Any, quote: str, *, page: str, note: str | None = None
) -> SourcedValue:
    """Bind a value to a verbatim quote in the sha256-pinned OCR of the article."""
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


HOST_STATEMENT = _paper(
    HOST_STRAIN,
    "S. cerevisiae strain CEN.PK2-1c (MATa ura3-52 trp1-289 leu2-3,112 his3D1 MAL2-8C "
    "SUC2) was purchased from EUROSCARF (Frankfurt, Germany). The CAD strain was "
    "constructed previously<sup>5</sup> via integration of an RNAi pathway into the "
    "CEN.PK2-1c genome.",
    page="Methods, 'Strains and cultivation conditions'",
)
MODE_STATEMENT = _paper(
    "sense cDNA = overexpression; antisense cDNA = RNAi knockdown",
    "When a full-length cDNA molecule is inserted in the sense direction under the "
    "control of a constitutive promoter, the resultant construct will lead to gene "
    "overexpression of the contained open reading frame (Fig. 1b). When inserted in the "
    "reversed direction, on the other hand, the resultant construct will transcribe an "
    "anti-sense RNA of the target gene, and elicit gene silencing in the presence of "
    "RNAi machinery<sup>5</sup> (Fig. 1b).",
    page="Methods, 'Construction of a genome-wide modulation library from cDNA'",
)
PLASMID_STATEMENT = _paper(
    "pRS416",
    "Plasmid DNA of the modulation part library constructed on pRS416 was used to "
    "transform the CAD strain following the same transformation procedure as the "
    "EGII-displaying library.",
    page="Methods, 'Screening of isobutanol-overproducing mutants'",
)
MEDIUM_STATEMENT = _paper(
    "SC-U 3% glycerol",
    "The same strain library used for isobutanol production screening was used for "
    "enrichment in the synthetic SC-U 3% glycerol medium.",
    page="Methods, 'Screening of fast glycerol-utilizing mutants'",
)
FREQUENCY_STATEMENT = _paper(
    FREQUENCY_UNITS,
    "Reads aligned to the same modulation mode of the same gene were counted, and "
    "frequency was calculated as ¼ (read count of individual part þ 0.5)/"
    "(total read count of all parts of the same modulation mode). The same formula was "
    "also used to calculate frequencies in the plasmid library before glycerol "
    "enrichment.",
    page="Methods, 'Screening of fast glycerol-utilizing mutants'",
)
AEROBIC_STATEMENT = _paper(
    "aerobic",
    "S. cerevisiae strains were cultured at 30 -C and with 250 r.p.m. agitation in "
    "baffled shake-flasks for aerobic growth, and at 30 -C and 100 r.p.m. in un-baffled "
    "shake-flasks for oxygen-limited fermentation.",
    page="Methods, 'Strains and cultivation conditions'",
    note="the glycerol enrichment is a respiratory selection on glycerol as the sole "
    "carbon source, run under the standard aerobic shake-flask condition stated here",
)
TEMPERATURE_C = _paper(
    30.0,
    "S. cerevisiae strains were cultured at 30 -C and with 250 r.p.m. agitation in "
    "baffled shake-flasks for aerobic growth",
    page="Methods, 'Strains and cultivation conditions'",
)
MACHINERY_STATEMENT = _paper(
    "Saccharomyces castellii Dicer + Argonaute integrated into CEN.PK2-1c",
    "The CAD strain was constructed previously<sup>5</sup> via integration of an RNAi "
    "pathway into the CEN.PK2-1c genome.",
    page="Methods, 'Strains and cultivation conditions'",
    note="the heterologous Dicer/Argonaute RNAi pathway of Drinnenberg et al. "
    "(reference 5) from Saccharomyces castellii, integrated into the CEN.PK2-1c genome "
    "to make the CAD strain; a constant chromosomal background of every library member",
)


# --------------------------------------------------------------------------- #
# The medium: SC minus uracil with 3% glycerol as the sole carbon source
# --------------------------------------------------------------------------- #
def _glycerol_medium() -> Media:
    """``SC-U`` with its 2% glucose carbon source replaced by 3% (w/v) glycerol."""
    glucose = resolved_compound("D-glucose")
    glycerol = resolved_compound("glycerol")
    components = [
        component
        for component in SC_URA.components
        if component.compound.name != glucose.name
    ]
    components.append(
        MediaComponent(
            compound=glycerol,
            role=MediaComponentRole.carbon_source,
            concentration=Concentration(value=3.0, unit=ConcentrationUnit.percent_w_v),
            provenance=[MEDIUM_STATEMENT],
            note="3% glycerol, the sole carbon source of the enrichment medium",
        )
    )
    return SC_URA.model_copy(
        update={
            "name": "SC-U 3% glycerol (synthetic complete minus uracil, glucose "
            "replaced by 3% glycerol; URA3 pRS416 plasmid selection)",
            "components": components,
            "provenance": [*SC_URA.provenance, MEDIUM_STATEMENT],
        }
    )


SI_SC_U_GLYCEROL: Media = _glycerol_medium()
"""Si 2017's glycerol enrichment medium. Loader-local (``media.py`` is a value surface
of the served graph)."""


# --------------------------------------------------------------------------- #
# The released rows (Supplementary Data 2, sheet "a. Frequency of all parts")
# --------------------------------------------------------------------------- #
class ReleasedPart(BaseModel):
    """One (gene, modulation mode) released part: its read counts and derived frequency.

    ``read_before`` / ``read_after`` are the literal integer read counts the workbook
    releases for this gene's part in the given modulation mode. ``freq_before`` /
    ``freq_after`` and ``fold_change`` are computed here with the paper's own formula
    from those counts and the per-mode totals, so the stored value does not depend on a
    cached spreadsheet cell.
    """

    gene: str
    mode: str
    read_before: int
    read_after: int
    freq_before: float
    freq_after: float
    fold_change: float


def read_released_parts(xlsx_path: str) -> list[ReleasedPart]:
    """Read every gene row of Supplementary Data 2 into one OE part and one KD part.

    Column layout (0-based), as the workbook prints it: 0 gene, 1 OE read before, 2 KD
    read before, 3 OE read after, 4 KD read after. Frequencies and the fold change are
    computed from these counts with the Methods formula.
    """
    workbook = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    sheet = workbook[SI3_SHEET]
    rows = [tuple(row) for row in sheet.iter_rows(values_only=True)]
    workbook.close()
    # Rows 0-1 are the two header bands; row 2 is the "Total" SUM row; data from row 3.
    data = [
        row
        for row in rows[3:]
        if row[0] not in (None, "Total") and isinstance(row[0], str)
    ]
    totals = {
        "oe_before": sum(int(row[1] or 0) for row in data),
        "kd_before": sum(int(row[2] or 0) for row in data),
        "oe_after": sum(int(row[3] or 0) for row in data),
        "kd_after": sum(int(row[4] or 0) for row in data),
    }

    def _freq(count: int, total: int) -> float:
        return (count + 0.5) / total

    parts: list[ReleasedPart] = []
    for row in data:
        gene = str(row[0])
        oe_before, kd_before = int(row[1] or 0), int(row[2] or 0)
        oe_after, kd_after = int(row[3] or 0), int(row[4] or 0)
        oe_fb = _freq(oe_before, totals["oe_before"])
        oe_fa = _freq(oe_after, totals["oe_after"])
        kd_fb = _freq(kd_before, totals["kd_before"])
        kd_fa = _freq(kd_after, totals["kd_after"])
        parts.append(
            ReleasedPart(
                gene=gene,
                mode="overexpression",
                read_before=oe_before,
                read_after=oe_after,
                freq_before=oe_fb,
                freq_after=oe_fa,
                fold_change=oe_fa / oe_fb,
            )
        )
        parts.append(
            ReleasedPart(
                gene=gene,
                mode="knockdown",
                read_before=kd_before,
                read_after=kd_after,
                freq_before=kd_fb,
                freq_after=kd_fa,
                fold_change=kd_fa / kd_fb,
            )
        )
    return parts


# --------------------------------------------------------------------------- #
# Genotype
# --------------------------------------------------------------------------- #
_RELEASED_KIND = {
    "overexpression": ReleasedKind.cdna_overexpression,
    "knockdown": ReleasedKind.rnai_knockdown,
}


def _placement_gap() -> ProvenanceGap:
    """The typed absence of a deposited construct contig for a cassette."""
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        looked_in=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
            page="Methods and Supplementary Data 1-2",
        ),
        note="each modulation part is a full-length cDNA fragment on pRS416; no "
        "per-part construct contig is deposited (Supplementary Data 1 releases only "
        "amplicon read counts), so the cassette carries no placement",
    )


def rnai_machinery() -> GeneAdditionPerturbation:
    """Dicer + Argonaute integrated into CEN.PK2-1c: the CAD strain's constant background."""
    return GeneAdditionPerturbation(
        systematic_gene_name="RNAi_pathway",
        gene_namespace=GENE_NAMESPACE,
        perturbed_gene_name="RNAi_pathway",
        source_organism="Saccharomyces castellii",
        is_heterologous=True,
        localization=Localization.chromosomal_integration,
        construct_name="integrated Dicer + Argonaute RNAi pathway (CAD strain)",
        placement=None,
        provenance_gaps=[_placement_gap()],
    )


def modulation_cassette(part: ReleasedPart) -> GeneAdditionPerturbation:
    """The plasmid-borne cDNA cassette as ADDED DNA (sense for OE, antisense for KD)."""
    direction = "sense" if part.mode == "overexpression" else "antisense"
    return GeneAdditionPerturbation(
        systematic_gene_name=part.gene,
        gene_namespace=GENE_NAMESPACE,
        perturbed_gene_name=part.gene,
        source_organism="Saccharomyces cerevisiae",
        is_heterologous=False,
        localization=Localization.episomal_replicon,
        replicon_statement="episomal plasmid pRS416",
        construct_name=(
            f"P_TEF1 {direction} full-length cDNA {part.mode} cassette "
            f"({part.gene}) on pRS416"
        ),
        placement=None,
        provenance_gaps=[_placement_gap()],
    )


def released_target(part: ReleasedPart) -> ReleasedIdentifierPerturbation:
    """The modulated gene under the systematic ORF name Supplementary Data 2 releases."""
    return ReleasedIdentifierPerturbation(
        systematic_gene_name=part.gene,
        gene_namespace=GENE_NAMESPACE,
        perturbed_gene_name=part.gene,
        identifier_kind="gene systematic name of Supplementary Data 2, verbatim",
        strain_label=f"{part.mode} modulation part",
        released_kind=_RELEASED_KIND[part.mode],
        strain_id=HOST_STRAIN,
    )


def genotype_for(part: ReleasedPart) -> Genotype:
    """The library member: the modulated gene + its cassette + the RNAi machinery."""
    return Genotype(
        perturbations=[
            released_target(part),
            modulation_cassette(part),
            rnai_machinery(),
        ]
    )


def environment() -> Environment:
    """SC-U 3% glycerol at 30 C, aerobic serial-transfer enrichment."""
    return Environment(
        media=SI_SC_U_GLYCEROL,
        temperature=Temperature(value=TEMPERATURE_C.value),
        perturbations=[],
        aerobicity=AEROBIC_STATEMENT.value,
    )


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """The data root under which the raw mirror lives (``$DATA_ROOT``)."""
    return os.environ.get("DATA_ROOT", "data")


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """The raw-mirror directory for this citation key under ``data_root``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def load_manifest(data_root: str | None = None) -> Manifest:
    """Read the raw-mirror manifest (the retrieval record for the pinned files)."""
    path = raw_mirror_dir(data_root) / "manifest.json"
    with open(path) as handle:
        return Manifest.model_validate_json(handle.read())


def manifest_sha256(manifest: Manifest, relpath: str) -> str:
    """The sha256 the manifest records for ``relpath`` (raises if it names no such file)."""
    for record in manifest.files:
        if record.path == relpath:
            return record.sha256
    raise KeyError(f"{relpath} not in manifest for {CITATION_KEY}")


@register_dataset
class RnaiOverexpressionGlycerolSi2017Dataset(ExperimentDataset):
    """Si 2017 genome-scale OE/KD glycerol-utilization enrichment screen (12,538 rows)."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/rnai_overexpression_glycerol_si2017",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; one record per released (gene, modulation mode) part."""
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
        """The supplementary workbook the loader reads (Supplementary Data 2)."""
        return [SI3_FILENAME]

    def download(self) -> None:
        """Link the mirror workbook into ``raw/`` after verifying it against its pin."""
        data_root = _data_root()
        manifest = load_manifest(data_root)
        os.makedirs(self.raw_dir, exist_ok=True)
        check_manifest_pin(SI3_REL, manifest_sha256(manifest, SI3_REL), SI3_SHA256)
        src = raw_mirror_dir(data_root) / SI3_REL
        if not src.exists():
            raise RuntimeError(f"required raw artifact missing from mirror: {src}")
        link_verified(src, osp.join(self.raw_dir, SI3_FILENAME), SI3_SHA256)
        log.info("Si 2017 workbook linked into %s (sha256 verified)", self.raw_dir)

    def _reference(self, env: Environment) -> EnvironmentResponseExperimentReference:
        """The un-enriched baseline: fold change 1.0 by the definition of the ratio."""
        return EnvironmentResponseExperimentReference(
            dataset_name=self.name,
            genome_reference=ReferenceGenome(
                species="Saccharomyces cerevisiae",
                strain=HOST_STRAIN,
                assembly_set=SCEREVISIAE_CENPK113_7D,
                assembly_accession=SCEREVISIAE_CENPK113_7D_GENBANK_ACCESSION,
            ),
            environment_reference=env.model_copy(),
            phenotype_reference=EnvironmentResponsePhenotype(
                measurement_type=MeasurementType.abundance_fold_change,
                assay_type=AssayType.pooled_competitive_growth_barcode,
                environment_response=1.0,
                n_samples=1,
                sample_unit=SampleUnit.pooled,
                units=FREQUENCY_UNITS,
                screen_id=SCREEN_ID,
            ),
        )

    @post_process
    def process(self) -> None:
        """Build one record per released (gene, modulation mode) part; write LMDB."""
        verify_raw_files(self.raw_dir, {SI3_FILENAME: SI3_SHA256})
        parts = read_released_parts(osp.join(self.raw_dir, SI3_FILENAME))
        publication = Publication(
            pubmed_id=PMID,
            pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{PMID}/",
            doi=DOI,
            doi_url=f"https://doi.org/{DOI}",
        )
        env = environment()
        reference = self._reference(env)

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        write_env, interned_env = self._open_write_lmdb(
            osp.join(self.processed_dir, "lmdb")
        )
        idx = 0
        with write_env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for part in tqdm(parts, desc="si2017"):
                experiment = EnvironmentResponseExperiment(
                    dataset_name=self.name,
                    genotype=genotype_for(part),
                    environment=env,
                    phenotype=EnvironmentResponsePhenotype(
                        measurement_type=MeasurementType.abundance_fold_change,
                        assay_type=AssayType.pooled_competitive_growth_barcode,
                        environment_response=part.fold_change,
                        n_samples=1,
                        sample_unit=SampleUnit.pooled,
                        units=FREQUENCY_UNITS,
                        screen_id=SCREEN_ID,
                    ),
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, reference, publication, itxn),
                )
                idx += 1
        write_env.close()
        interned_env.close()
        log.info("Wrote %d Si2017 glycerol-screen records to LMDB", idx)

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


DATASET_SLUG = "rnai_overexpression_glycerol_si2017"
