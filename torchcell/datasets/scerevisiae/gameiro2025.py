# torchcell/datasets/scerevisiae/gameiro2025.py
# [[torchcell.datasets.scerevisiae.gameiro2025]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/gameiro2025.py
"""Gameiro 2025 genome-wide AID degron libraries (doi 10.1083/jcb.202409007).

SCOPE OF THIS LOADER. Gameiro 2025 releases three per-ORF measurement tables:

- Table S1 (si2.xlsx): the genome-wide N- vs C-terminal HaloTag competition screen,
  one ``relative fitness alpha`` per ORF over 5,247 ORFs.
- Table S3 (si4.xlsx): characterization of the AID-v1 library, 5,604 ORFs, with mNG
  fluorescence (degradation) and colony-size (fitness) readouts.
- Table S4 (si5.xlsx): the genome-wide DNA-damage-response (DDR) screens of the AID-v2
  library, 5,620 ORFs, with normalized colony sizes in eight conditions and three
  chemical-genetic interaction (CGI) scores per ORF (one per genotoxic agent).

THIS MODULE loads the headline Table S4 readout, the CGI scores, one record per
(ORF, genotoxic agent): 5,620 x 3 = 16,860 ``GeneInteractionExperiment`` records. The
CGI is a chemical-genetic epistasis score between the AID depletion of the ORF and the
genotoxic agent, computed on normalized median-centered colony sizes with the
multiplicative model (Materials and methods). Every released CGI cell is stored; the one
HU p-value the release carries as ``#NUM!`` (gene YDR141C/DOP1) is stored with a typed
``ProvenanceGap`` on ``gene_interaction_p_value`` rather than a guessed number.

NOT LOADED HERE, and why (each is a separate modular loader, not a silent drop; the
counts are stated in the PR and the dataset note):

- Table S4's eight normalized colony-size columns (8 x 5,620 = 44,960 cells) and the
  control-vs-5-Ph-IAA ``p.value`` column beside them (5,620 cells; one BH-adjusted test
  per ORF of the degradation fitness defect). The sizes are the inputs the CGI is
  computed from. Their stored form is a normalized median-centered
  colony size, for which there is no exact ``MeasurementType`` member today
  (``colony_size`` is defined as an ABSOLUTE size); storing them faithfully needs an
  additive measurement-type member, an owner/schema decision out of this loader's scope.
- Table S4's three ``class.CGI`` columns (3 x 5,620) are thresholded calls: Hit iff
  size(5-Ph-IAA, GA) <= 0.9, CGI <= -0.2 and p < 0.05 (Materials and methods). Every
  one of the 16,860 calls reproduces from the released size, CGI score and p-value, so
  they are reconstructable, not independent measurements; the size they need is one of
  the held-out colony-size columns above.
- Table S4's ``class.fitness`` column (5,620 calls, 791 'Impaired fitness') goes with the
  held-out colony sizes and their p-value. It is NOT exactly reconstructable from the
  stated rule (size(5-Ph-IAA)/size(control) < 0.8 and p < 0.05): YGR245C is released as
  'Not affected' although its released values meet the rule. It is the authors' call,
  and a follow-up loader of the colony-size columns stores it as released.
- Table S4's ``description`` column is SGD free-text annotation, not a measurement.
- Table S1 (competition, 5,247 ORFs) and Table S3 (AID-v1, 5,604 ORFs) are separate
  measurement families (a two-genotype HaloTag differential fitness; a fluorescence
  degradation readout with no existing phenotype leaf). Each is a follow-up loader.

THE GENOME NEVER GATES A RECORD. Every ORF is stored under the systematic name the
release prints, verbatim; no annotation is consulted.

DATA SOURCE: ``$DATA_ROOT/torchcell-raw/gameiroGenomewideConditionalDegron2024/si/``.
The build reads only the publisher ``si5.xlsx`` (Table S4) and verifies its sha256.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import os.path as osp
from collections.abc import Callable
from pathlib import Path
from typing import Any

import openpyxl
from pydantic import BaseModel, ConfigDict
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
from torchcell.datamodels.schema import (
    Compound,
    Concentration,
    ConcentrationUnit,
    DegronPerturbation,
    Environment,
    Experiment,
    ExperimentReference,
    GeneInteractionExperiment,
    GeneInteractionExperimentReference,
    GeneInteractionPhenotype,
    Genotype,
    Media,
    Publication,
    ReferenceGenome,
    SampleUnit,
    SmallMoleculePerturbation,
    Temperature,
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

# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #
CITATION_KEY = "gameiroGenomewideConditionalDegron2024"
DOI = "10.1083/jcb.202409007"
TITLE = "Genome-wide conditional degron libraries for functional genomics"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
DATASET_ROOT_REL = "data/torchcell/degron_cgi_gameiro2025"
REGISTRY_NAME = "degron_cgi_gameiro2025"

PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "826b99e53322d81eb927c4cd866fc98d2e8b0b81f93707edf93a8f8bc50672f8"

#: Table S4, the one raw file this loader reads (the DDR screen workbook).
S4_NAME = "si5.xlsx"
S4_REL = f"si/{S4_NAME}"
S4_SHA256 = "c664ceaac504dde6f06f4459dd7dbd736b33ea4bae90246cbd0177a487f6e07d"


def _paper(value: Any, quote: str, *, note: str | None = None) -> SourcedValue:
    """Bind a value to a verbatim quote in the sha256-pinned paper OCR mirror."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
            page="Materials and methods",
        ),
    )


# --------------------------------------------------------------------------- #
# Sourced constants
# --------------------------------------------------------------------------- #
_STRAIN_SENTENCE = (
    "Unless stated otherwise, yeast strains were grown at 30°C, and 5-Ph-IAA "
    "(30-003-10; BioAcademia) was used at 1 μM final concentration."
)
_MEDIA_SENTENCE = (
    "1 μM 5-Ph-IAA and GAs: control (YP Raf/Gal + hygromycin/ clonNat), 5-Ph-IAA "
    "(YP Raf/Gal + hygromycin/clonNat/5-Ph-IAA), GA (YP Raf/Gal + hygromycin/clonNat/"
    "GA), and 5-Ph-IAA + GA (YP Raf/Gal + hygromycin/clonNat/5-Ph-IAA/GA) plates, "
    "where GA stands for CPT (250 μM; 7689-03-4; Sigma-Aldrich), HU (150 mM; "
    "127-07-1; Sigma-Aldrich), or MMS (0.02% vol/vol; 66-27-3; Sigma-Aldrich)."
)
_CONSTRUCT_SENTENCE = (
    "To construct the AID-v2 library, the donor plasmid pRS41K-AID\\*-3myc was "
    "transformed into the donor strain yEG222. The resulting strains were crossed with "
    "the C-SWAT library."
)
_DONOR_SENTENCE = (
    "To construct the AID-v1 library, the donor plasmid pRS41KmNG-AID\\*-3myc was "
    "transformed into the donor strains yEG222 (carrying the GAL1pr-OsTIR1(F74G)-natMX "
    "construct) and yMaM1205."
)
_REPLICATE_SENTENCE = (
    "The AID-v2 library was assembled in 1,536-colony format on "
    "SC(MSG)-Leu + hygromycin/clonNAT plates using a pinning robot (Rotor; Singer "
    "Instruments), with four technical replicates per strain placed next to each other "
    "in a 2 × 2 group."
)
_CGI_SENTENCE = (
    "Finally, colony sizes in the double perturbation condition (5- Ph-IAA, GA) were "
    "compared against the product of sizes from the single perturbation (5-Ph-IAA and "
    "GA) with a two-sided t test and P values were adjusted for multiple testing using "
    "the Benjamini-Hochberg method."
)

TEMPERATURE_C = _paper(30.0, _STRAIN_SENTENCE)
IAA_MICROMOLAR = _paper(1.0, _STRAIN_SENTENCE)
DEGRON_TOKEN = _paper("AID*-3myc", _CONSTRUCT_SENTENCE)
DEGRON_TERMINUS = _paper("C", _CONSTRUCT_SENTENCE)
DEGRON_ADAPTOR = _paper("OsTIR1(F74G)", _DONOR_SENTENCE)
N_REPLICATES = _paper(4, _REPLICATE_SENTENCE)
P_VALUE_ADJUSTMENT = _paper("benjamini_hochberg", _CGI_SENTENCE)

#: The release label of each genotoxic agent, its canonical compound name, its dose, and
#: the (score, p-value) column indices of its CGI block in Table S4.
_GA_SENTENCE = _MEDIA_SENTENCE


class GenotoxicAgent(BaseModel):
    """One DDR screen: the agent, its dose, and its CGI columns in Table S4."""

    model_config = ConfigDict(frozen=True)

    label: str
    compound_name: str
    dose_value: float
    dose_unit: ConcentrationUnit
    score_col: int
    p_value_col: int


GENOTOXIC_AGENTS: tuple[GenotoxicAgent, ...] = (
    GenotoxicAgent(
        label="MMS",
        compound_name="methyl methanesulfonate",
        dose_value=0.02,
        dose_unit=ConcentrationUnit.percent_v_v,
        score_col=9,
        p_value_col=10,
    ),
    GenotoxicAgent(
        label="HU",
        compound_name="hydroxyurea",
        dose_value=150.0,
        dose_unit=ConcentrationUnit.millimolar,
        score_col=14,
        p_value_col=15,
    ),
    GenotoxicAgent(
        label="CPT",
        compound_name="camptothecin",
        dose_value=250.0,
        dose_unit=ConcentrationUnit.micromolar,
        score_col=19,
        p_value_col=20,
    ),
)

# --------------------------------------------------------------------------- #
# Table S4 reader
# --------------------------------------------------------------------------- #
SHEET_NAME = "Table S4"
HEADER_ROW = 13  # 0-indexed; the row carrying 'systematic.name'
EXPECTED_DATA_ROWS = 5620
GA_P_VALUE_NAN_TOKEN = "#NUM!"
#: The header cells the loader keys on, by column index, verified before any read.
_EXPECTED_HEADER = {
    0: "systematic.name",
    1: "standard.name",
    9: "CGI.score",
    10: "p.value",
    14: "CGI.score",
    15: "p.value",
    19: "CGI.score",
    20: "p.value",
}


class ReleaseRow(BaseModel):
    """One Table S4 data row: the ORF, its name, and each agent's (score, p-value)."""

    model_config = ConfigDict(frozen=True)

    systematic_name: str
    standard_name: str | None
    scores: dict[str, float]
    p_values: dict[str, float | None]


def _as_float(value: Any) -> float:
    """Coerce an openpyxl int/float cell to float; raise on anything else."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"expected a numeric cell, got {value!r}")
    return float(value)


def read_release(path: str | Path) -> list[ReleaseRow]:
    """Read and validate Table S4, returning one ``ReleaseRow`` per released ORF."""
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    worksheet = workbook.worksheets[0]
    if worksheet.title != SHEET_NAME:
        raise RuntimeError(f"first sheet is {worksheet.title!r}, not {SHEET_NAME!r}")
    rows = list(worksheet.iter_rows(values_only=True))
    workbook.close()
    header = rows[HEADER_ROW]
    for col, expected in _EXPECTED_HEADER.items():
        got = header[col]
        if got != expected:
            raise RuntimeError(
                f"Table S4 header column {col} is {got!r}, expected {expected!r}"
            )
    data = [r for r in rows[HEADER_ROW + 1 :] if any(c is not None for c in r)]
    if len(data) != EXPECTED_DATA_ROWS:
        raise RuntimeError(
            f"Table S4 row-count checksum failed: {len(data)} != {EXPECTED_DATA_ROWS}"
        )
    out: list[ReleaseRow] = []
    for row in data:
        systematic = row[0]
        if not isinstance(systematic, str) or not systematic:
            raise RuntimeError(f"a Table S4 row has no systematic name: {row[:3]!r}")
        standard = row[1]
        if standard is not None and not isinstance(standard, str):
            raise RuntimeError(f"{systematic}: standard.name is {standard!r}")
        scores: dict[str, float] = {}
        p_values: dict[str, float | None] = {}
        for agent in GENOTOXIC_AGENTS:
            scores[agent.label] = _as_float(row[agent.score_col])
            raw_p = row[agent.p_value_col]
            if raw_p == GA_P_VALUE_NAN_TOKEN:
                p_values[agent.label] = None
            else:
                p_values[agent.label] = _as_float(raw_p)
        out.append(
            ReleaseRow(
                systematic_name=systematic,
                standard_name=standard,
                scores=scores,
                p_values=p_values,
            )
        )
    return out


# --------------------------------------------------------------------------- #
# Media, environment, genotype, phenotype
# --------------------------------------------------------------------------- #
YP_RAF_GAL = Media(
    name="YP Raf/Gal",
    state="solid",
    is_synthetic=False,
    base_medium="YP",
    components=[],
    provenance=[
        _paper(
            "YP Raf/Gal",
            _MEDIA_SENTENCE,
            note="YP with raffinose and galactose as the carbon source (to induce the "
            "GAL1pr-OsTIR1 construct); the arrayed DDR screen plates. Hygromycin and "
            "clonNAT are selection markers, not scored as media components.",
        )
    ],
)


def _iaa_perturbation() -> SmallMoleculePerturbation:
    """1 uM 5-Ph-IAA, the auxin analog that activates OsTIR1(F74G)-mediated depletion.

    ``resolved_compound`` attaches a typed ``inchikey`` gap on 5-Ph-IAA: the compound
    layer has no curated structure for it (gate G5, issue #1464). The released name is
    the identity; the structure is a typed absence, never a guess.
    """
    return SmallMoleculePerturbation(
        compound=resolved_compound("5-Ph-IAA"),
        concentration=Concentration(
            value=IAA_MICROMOLAR.value, unit=ConcentrationUnit.micromolar
        ),
        solvent=None,
    )


def _ga_perturbation(agent: GenotoxicAgent) -> SmallMoleculePerturbation:
    """The genotoxic agent of one DDR screen at its released dose."""
    compound: Compound = resolved_compound(agent.compound_name)
    return SmallMoleculePerturbation(
        compound=compound,
        concentration=Concentration(value=agent.dose_value, unit=agent.dose_unit),
        solvent=None,
    )


_IMAGING_SENTENCE = (
    "Colony arrays were grown at 30°C and photographed after 24 and 48 h with a colony "
    "imager (Phenobooth; Singer Instruments)."
)
#: The paper photographs the arrays at two times and neither Table S4's preamble, its
#: column headers, Fig. 4, Fig. S5 nor the Methods say which feeds the released colony
#: sizes and CGI scores, so the growth duration is a typed absence, not 24 or 48.
DURATION_GAP = ProvenanceGap(
    field="duration_hours",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=Provenance(
        source_uri=PAPER_MD,
        citation_key=CITATION_KEY,
        sha256=PAPER_MD_SHA256,
        method="Materials and methods, Fig. 4 and Fig. S5 legends, and the Table S4 "
        "preamble and headers read in full",
    ),
    note=f"'{_IMAGING_SENTENCE}' Table S4 does not state which time point its colony "
    "sizes and CGI scores were computed from.",
)


def environment(agent: GenotoxicAgent) -> Environment:
    """The double-perturbation plate the CGI is scored on: YP Raf/Gal, 30 C, IAA + GA."""
    return Environment(
        media=YP_RAF_GAL,
        temperature=Temperature(value=TEMPERATURE_C.value),
        perturbations=[_iaa_perturbation(), _ga_perturbation(agent)],
        duration_hours=None,
        provenance_gaps=[DURATION_GAP],
    )


def genotype(row: ReleaseRow) -> Genotype:
    """One AID-v2 strain: the ORF C-terminally fused to the AID*-3myc degron.

    The strain is stored under the systematic name the release prints, verbatim; no
    annotation is consulted. ``perturbed_gene_name`` is the release's standard name when
    it prints one, else the ORF (the systematic name is always present).
    """
    orf = row.systematic_name
    return Genotype(
        perturbations=[
            DegronPerturbation(
                systematic_gene_name=orf,
                perturbed_gene_name=row.standard_name or orf,
                gene_namespace="scerevisiae_s288c_sgd_systematic",
                degron=str(DEGRON_TOKEN.value),
                terminus="C",
                protease=None,
                adaptor=str(DEGRON_ADAPTOR.value),
                inducing_condition=("GAL1pr-OsTIR1(F74G) expression and 1 uM 5-Ph-IAA"),
                cassette=None,
                collection="AID-v2 library",
            )
        ]
    )


_P_VALUE_NAN_GAP = ProvenanceGap(
    field="gene_interaction_p_value",
    reason=ProvenanceGapReason.not_released_by_primary,
    note="Table S4 releases this agent's p.value for this ORF as '#NUM!', a failed "
    "computation rather than a number; stored as a typed absence, never a guess.",
)


def phenotype(agent: GenotoxicAgent, row: ReleaseRow) -> GeneInteractionPhenotype:
    """The released CGI score of one (ORF, agent), with its released p-value or a gap."""
    p_value = row.p_values[agent.label]
    return GeneInteractionPhenotype(
        gene_interaction=row.scores[agent.label],
        gene_interaction_p_value=p_value,
        screen_id=agent.label,
        n_samples=int(N_REPLICATES.value),
        sample_unit=SampleUnit.colony,
        provenance_gaps=[] if p_value is not None else [_P_VALUE_NAN_GAP],
    )


def reference(
    agent: GenotoxicAgent, dataset_name: str
) -> GeneInteractionExperimentReference:
    """The no-interaction reference: a CGI of 0 on the same double-perturbation plate."""
    return GeneInteractionExperimentReference(
        dataset_name=dataset_name,
        genome_reference=ReferenceGenome(
            species="Saccharomyces cerevisiae",
            strain="S288C",
            assembly_set=SGD_S288C_R64,
            assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
        ),
        environment_reference=environment(agent),
        phenotype_reference=GeneInteractionPhenotype(
            gene_interaction=0.0, screen_id=agent.label
        ),
    )


SOURCED_VALUES: tuple[SourcedValue, ...] = (
    TEMPERATURE_C,
    IAA_MICROMOLAR,
    DEGRON_TOKEN,
    DEGRON_TERMINUS,
    DEGRON_ADAPTOR,
    N_REPLICATES,
    P_VALUE_ADJUSTMENT,
)


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirrors and build tree live under it)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/gameiroGenomewideConditionalDegron2024``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def _sha256(path: str | Path) -> str:
    """Streaming sha256 of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(data_root: str | None = None) -> Manifest:
    """Read the raw mirror's ``manifest.json``."""
    path = raw_mirror_dir(data_root) / "manifest.json"
    if not path.exists():
        raise RuntimeError(f"raw mirror manifest missing: {path}")
    return Manifest.model_validate_json(path.read_text())


def manifest_sha256(manifest: Manifest, relpath: str) -> str:
    """The recorded sha256 of one mirror file."""
    for record in manifest.files:
        if record.path == relpath:
            return record.sha256
    raise KeyError(f"{relpath} is not in the raw-mirror manifest")


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
EXPECTED_RECORDS = EXPECTED_DATA_ROWS * len(GENOTOXIC_AGENTS)


@register_dataset
class DegronChemicalInteractionGameiro2025Dataset(ExperimentDataset):
    """Gameiro 2025 AID-v2 DDR chemical-genetic interactions: 5,620 ORFs x 3 agents."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/degron_cgi_gameiro2025",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset (no genome: every ORF is stored as released)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return GeneInteractionExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return GeneInteractionExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The publisher's Table S4 workbook under its own file name."""
        return [S4_NAME]

    def download(self) -> None:
        """Link Table S4 into ``raw/`` after verifying it against its pin.

        The pin is canonical; the manifest is the retrieval record and must carry the
        same digest, else ``ManifestPinMismatchError`` names both.
        """
        data_root = _data_root()
        manifest = load_manifest(data_root)
        check_manifest_pin(S4_REL, manifest_sha256(manifest, S4_REL), S4_SHA256)
        src = raw_mirror_dir(data_root) / S4_REL
        if not src.exists():
            raise RuntimeError(f"required raw artifact missing from mirror: {src}")
        os.makedirs(self.raw_dir, exist_ok=True)
        link_verified(src, osp.join(self.raw_dir, S4_NAME), S4_SHA256)
        log.info("Gameiro 2025 Table S4 linked into %s (sha256 verified)", self.raw_dir)

    def _read_release(self) -> list[ReleaseRow]:
        return read_release(osp.join(self.raw_dir, S4_NAME))

    @post_process
    def process(self) -> None:
        """One record per (ORF, genotoxic agent); every released CGI cell; LMDB + log."""
        verify_raw_files(self.raw_dir, {S4_NAME: S4_SHA256})
        rows = self._read_release()
        expected = len(rows) * len(GENOTOXIC_AGENTS)
        publication = Publication(
            doi=DOI, doi_url=f"https://doi.org/{DOI}", title=TITLE
        )
        references = {a.label: reference(a, self.name) for a in GENOTOXIC_AGENTS}
        environments = {a.label: environment(a) for a in GENOTOXIC_AGENTS}

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for row in tqdm(rows, desc="gameiro2025"):
                strain = genotype(row)
                for agent in GENOTOXIC_AGENTS:
                    experiment = GeneInteractionExperiment(
                        dataset_name=self.name,
                        genotype=strain,
                        environment=environments[agent.label],
                        phenotype=phenotype(agent, row),
                    )
                    txn.put(
                        f"{idx}".encode(),
                        self._intern_record(
                            experiment, references[agent.label], publication, itxn
                        ),
                    )
                    idx += 1
        env.close()
        interned_env.close()

        if idx != expected:
            raise RuntimeError(f"wrote {idx} records, expected {expected}")
        with open(osp.join(self.preprocess_dir, "dropped_records.json"), "w") as handle:
            json.dump(
                {
                    "rule": "every released CGI cell is one record; none dropped",
                    "n_orfs": len(rows),
                    "n_agents": len(GENOTOXIC_AGENTS),
                    "n_kept": idx,
                    "n_dropped": 0,
                },
                handle,
                indent=2,
            )
        log.info(
            "Gameiro2025: wrote %d CGI records (%d ORFs x %d agents)",
            idx,
            len(rows),
            len(GENOTOXIC_AGENTS),
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


def verify_build(dataset_root: str, *, data_root: str | None = None) -> Any:
    """The store's L0-L4 report, from its ``GENE_INTERACTION_DATASETS`` registry entry.

    ``build_dataset_lmdb --verify`` resolves this. The registry roots a store at
    ``<data_root>/data/torchcell/<name>``, so a ``dataset_root`` that is not that path
    is refused rather than verified as another store.
    """
    from torchcell.verification import runners

    root = _data_root() if data_root is None else data_root
    expected = osp.join(root, DATASET_ROOT_REL)
    if osp.normpath(dataset_root) != osp.normpath(expected):
        raise ValueError(f"{dataset_root} is not the registered store root {expected}")
    return runners.verify_gene_interaction_entry(REGISTRY_NAME, root)


def main() -> None:
    """Build/load the dataset for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    root = osp.join(data_root, DATASET_ROOT_REL)
    dataset = DegronChemicalInteractionGameiro2025Dataset(root=root)
    print(f"len = {len(dataset)}")
    print(dataset[0])


if __name__ == "__main__":
    main()
