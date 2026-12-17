# torchcell/datasets/ecoli/opgenorth2019.py
# [[torchcell.datasets.ecoli.opgenorth2019]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/ecoli/opgenorth2019.py
# Test file: tests/torchcell/datasets/ecoli/test_opgenorth2019.py
r"""Opgenorth 2019: per-culture fatty-alcohol titers of the two-cycle dodecanol campaign.

Opgenorth et al. 2019, "Lessons from Two Design-Build-Test-Learn Cycles of Dodecanol
Production in Escherichia coli Aided by Machine Learning", ACS Synthetic Biology,
doi:10.1021/acssynbio.9b00020 (citation key ``opgenorthLessonsTwoDesign2019a``), row of
the ranked bacterial candidate table, host E. coli MG1655 delta-fadE.

WHAT IS STORED, AND FROM WHERE. The authors committed their whole analysis input, the
aggregated Experiment Data Depot (EDD) export ``data/EDD_Ajinomoto_Data.csv``, in the
public JBEI/Ajinomoto repository (commit ``f6d4033``), mirrored under this key. That one
file is the authoritative per-culture table: 238 cultures (one row each, a globally
unique line name such as ``C1-S11-B1.1-R1``), covering Cycle 1 (``C1-``, 128 cultures),
Cycle 2 (``C2-``, 93) and the cross-batch quality-control strain (``C0-S9017``, 17). Each
row carries all four GC-MS fatty-alcohol titers in g/L at the 27 h endpoint
(``dodecan-1-ol``, ``tetradecan-1-ol``, ``hexadecan-1-ol``, ``octadecan-1-ol``), so the
master releases **238 cultures x 4 fatty alcohols = 952** per-culture GC-MS cells. This
loader stores the **221 engineered cultures x 4 = 884** ``ProductTiterExperiment``
records (one per (culture, alcohol)) and HOLDS OUT the 17 ``C0-S9017`` cultures (68
cells): they are the external QC strain JBEI-9017 from Haushalter et al. (ref 17), for
which THIS paper states no genotype, so storing them would mean inventing one. The 68
held-out cells are counted in the release and proven absent from the store by the
verifier, never silently dropped. The long-format per-batch EDD
exports (``ajinomoto.csv`` for Cycle 1, ``Cycle2Batch3.csv`` / ``Cycle2Batch4.csv`` /
``Cycle2Batch5.csv`` for Cycle 2) are the inputs aggregated into that master; they are
pinned in the raw mirror but not read here, because the master already carries every
culture they do, keyed and curated by the authors.

ONE CULTURE IS ONE RECORD. Each master row is a single biological-replicate culture, so
every record carries ``n_samples=1``, ``sample_unit=biological_replicate``, no
uncertainty (a single measurement has no dispersion of its own; the paper's "run in
triplicate" is a property of a replicate group, not of one culture), and
``replicate_id`` set to the row's globally unique line name. The titer IS the released
cell, g/L verbatim, no arithmetic.

THE GENOTYPE, AND WHAT IS A TYPED GAP. The host of the engineered strains is E. coli
MG1655 delta-fadE (the production host, quoted from the Methods), so every STORED record
carries a ``fadE`` deletion as a ``ReleasedIdentifierPerturbation`` (symbol-named, no
annotation consulted), plus ``pta`` and/or ``poxB`` deletions for the nine Cycle 2
cultures whose ``Notes`` column and line names state them (``delPta`` / ``delPoxB`` /
``delPtaelPoxB``). The engineered pathway is one ``HeterologousPathwayPerturbation`` per
culture for the thioesterase ``UcFatB1`` the paper names for the operon of every design
("a large increase in thioesterase (UcFatB1) expression"; the abstract's operon is "a
thioesterase (UcFatB1), an acyl-ACP/acyl-CoA reductase (Maqu_2507, Maqu_2220, or Acr1),
and an acyl-CoA synthetase (FadD)"), carried on the plasmid all designs share (p15A
origin, Ptrc promoter), with ``copy_number`` the released plasmid copy-number estimate
(the master's ``Copy Number`` column) and ``construct_name`` the released strain token
(``C1-S11``), which is what keeps the distinct strains distinct records. UcFatB1 is
stored as the representative heterologous thioesterase of the shared operon; the operon's
other genes (the native ``fadD`` acyl-CoA synthetase shared by every design, which of the
three reductases Acr1 / Maqu_2220 / Maqu_2507 a strain carries, and the per-gene RBS
strengths the campaign tuned) are the per-strain composition deposited in the JBEI
registry (folder 385) and Table S1, which answer only to a browser login and carry no
machine-readable per-S-number map, so they are NOT typed here: a needs-upstream-data gap
recovered through ``construct_name``, never guessed. (``fadD`` is the native gene; its
per-strain presence rides ``construct_name`` with the reductase rather than a separate
perturbation, since the registry map that would place both is the same gated deposit.) ``source_organism`` is a typed ``ProvenanceGap`` on
every pathway perturbation (the paper names ``UcFatB1`` by token alone; #915), and
``placement`` is a typed gap (no deposited construct).

THE HELD-OUT QC STRAIN. ``C0-S9017`` (17 cultures) is the cross-batch quality-control
strain JBEI-9017, "a long-chain alcohol-producing strain ... studied by Haushalter et
al." (ref 17), run in replicate in each BioLector batch as a control, NOT one of the
engineered dodecanol designs (its ``Pathway`` code is 0 in the master, against 1-3 for
the designs). This paper states no host background and no pathway for it, and it is a
long-chain (not C12) producer with an orthogonal system, so a ``fadE`` deletion and a
``UcFatB1`` pathway would both be invented. Rather than guess a genotype, its 68 released
cells are HELD OUT: counted in the release, left out of the store, and proven absent by
the verifier (the lessons' named-reason holdout for "an identity the release does not
state"). Storing them would need a schema way to carry an engineered strain whose edits
this source does not state, which would be a separate, owner-signed change.

THE ENVIRONMENT. M9-MOPS medium with 2% glucose, 30 C, 27 h in a 48-well BioLector flat-
bottom plate (1 mL culture), induced with IPTG. The inducer dose is the master's own
``IPTG`` column: 0.1 mM for all but the fifteen Cycle 2 Batch 5 cultures at 0.5 mM and
the twelve at 1.0 mM, so the induced dose rides each record's environment.

WHAT THIS PAPER CARRIES THAT IS NOT STORED HERE, each a different phenotype family that
is its own loader, never a drop of this product-titer dataset (counts are per-culture
cells of the same 238-culture master):

* HPLC organic-acid and glucose levels (``D-Glucose``, ``Acetate``, ``Pyruvate``,
  ``Formate``, ``Succinate``, ``D-Lactate``) -- metabolite concentrations, a
  ``MetabolitePhenotype`` family;
* OD600 optical density (Cycle 2 cultures) -- no phenotype class holds an optical
  density (the standing #776 gap);
* targeted-proteomics amounts of the six pathway proteins -- a
  ``ProteinAbundancePhenotype`` family;
* the predicted RBS strengths (``TIR`` and ``EMOPEC`` columns) -- model predictions, not
  measurements.

Design, the record accounting and the L0-L4 table: [[torchcell.datasets.ecoli.opgenorth2019]].
"""

from __future__ import annotations

import hashlib
import logging
import os
import os.path as osp
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Final

import pandas as pd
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
    CultureEnvironment,
    CultureFormat,
    EndpointRule,
    Experiment,
    ExperimentReference,
    Genotype,
    HeterologousPathwayPerturbation,
    Localization,
    Media,
    ProductTiterExperiment,
    ProductTiterExperimentReference,
    ProductTiterPhenotype,
    Publication,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SampleUnit,
    SmallMoleculePerturbation,
    Temperature,
)
from torchcell.datasets.bacteria_common import assembly_reference
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import Manifest
from torchcell.verification.levels import l3_convention, l4_cross_source
from torchcell.verification.report import Provenance, VerificationReport
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #
CITATION_KEY: Final = "opgenorthLessonsTwoDesign2019a"
DOI: Final = "10.1021/acssynbio.9b00020"
TITLE: Final = (
    "Lessons from Two Design-Build-Test-Learn Cycles of Dodecanol Production in "
    "Escherichia coli Aided by Machine Learning"
)
RAW_DIR_REL: Final = f"torchcell-raw/{CITATION_KEY}"
PAPER_MD: Final = "paper.md"
PAPER_MD_SHA256: Final = (
    "44ca7edbcd56c2e51802e2606d2c3c52639cf3feed052ce2d8cf60cca72297e3"
)

#: The one master file this loader reads, with its pinned sha256 and raw-mirror relpath.
SOURCE_FILENAME: Final = "EDD_Ajinomoto_Data.csv"
SOURCE_REL: Final = f"code/{SOURCE_FILENAME}"
SOURCE_SHA256: Final = (
    "baaca0ffa4ded98358efed7611b08b7994f49c7e93fd042b1073e43b85b7c02c"
)
GITHUB_REPO: Final = "https://github.com/JBEI/Ajinomoto"
GITHUB_COMMIT: Final = "f6d4033c745bda3763bb538c60b6dc17c2f6e986"

MG1655_NAMESPACE: Final = "ecoli_k12_mg1655_bnumber"
REFERENCE_STRAIN: Final = "MG1655"

#: The four GC-MS fatty-alcohol columns of the master, each a named product the strain
#: made, stored as its own record. Order fixed so record ids are reproducible.
FATTY_ALCOHOLS: Final[tuple[str, ...]] = (
    "dodecan-1-ol",
    "tetradecan-1-ol",
    "hexadecan-1-ol",
    "octadecan-1-ol",
)
QUANTIFICATION_METHOD: Final = "GC-MS"
PATHWAY_NAME: Final = (
    "1-dodecanol production (fatty acyl-ACP/acyl-CoA reductase pathway)"
)
THIOESTERASE: Final = "UcFatB1"
PROMOTER: Final = "Ptrc"

#: The cross-batch quality-control strain JBEI-9017 (line names ``C0-S9017-...``). The
#: paper runs it "in replicate in each BioLector batch" as an external control; it is
#: "a long-chain alcohol-producing strain, JBEI-9017, studied by Haushalter et al."
#: (ref 17), NOT one of the engineered dodecanol designs. This paper states no genotype
#: for it (its host background and pathway are deposited in Haushalter et al. 2015), so
#: its cultures fail the minimal record criterion (a stated perturbation) and are HELD
#: OUT: their released titers are counted but not stored under an invented genotype.
QC_STRAIN_PREFIX: Final = "C0-"

EXPECTED_CULTURES: Final = 238
#: Cultures whose genotype this paper states (every ``C1-``/``C2-`` engineered design).
EXPECTED_HELD_OUT_CULTURES: Final = 17
EXPECTED_STORED_CULTURES: Final = EXPECTED_CULTURES - EXPECTED_HELD_OUT_CULTURES
#: Released GC-MS cells (one per culture x fatty alcohol); the full master, nothing lost.
EXPECTED_RELEASED_CELLS: Final = EXPECTED_CULTURES * len(FATTY_ALCOHOLS)
#: Stored records: the engineered cultures only, one per (culture, fatty alcohol).
EXPECTED_RECORDS: Final = EXPECTED_STORED_CULTURES * len(FATTY_ALCOHOLS)


def is_held_out(line_name: str) -> bool:
    """True for the external QC strain JBEI-9017, whose genotype this paper never states.

    Decided from the released line name alone (the ``C0-`` cycle prefix the authors gave
    their cross-batch control), never from an annotation: the strain is held out because
    THIS source carries no genotype for it, the named-reason holdout the lessons allow.
    """
    return line_name.startswith(QC_STRAIN_PREFIX)


#: How the master encodes the three host-deletion annotations of its ``Notes`` column.
NOTES_DELETIONS: Final[dict[str, tuple[str, ...]]] = {
    "delPta": ("pta",),
    "delPoxB": ("poxB",),
    "delPtaelPoxB": ("pta", "poxB"),
}

PAPER: Final = Provenance(
    source_uri=PAPER_MD, citation_key=CITATION_KEY, sha256=PAPER_MD_SHA256
)

# --------------------------------------------------------------------------- #
# Verbatim quotes (each a substring of the sha256-pinned paper.md)
# --------------------------------------------------------------------------- #
_Q_HOST = (
    "Plasmids were transformed into the production strain, E. coli MG1655 \u0394fadE, "
    "and colonies were picked"
)
_Q_MEDIUM = "grown in M9-MOPS medium with 2% glucose"
_Q_TEMPERATURE_DURATION = (
    "The BioLector was run at 1000 rpm at $30^{\\circ}\\mathrm{C}$ and ambient chamber "
    "pressure. The total time for each run was 27 h"
)
_Q_IPTG = "induced with 0.1 mM IPTG at the start of the incubation period"
_Q_VESSEL = "48-well flatbottom plate"
_Q_VOLUME = "The total culture volume was 1 mL"
_Q_TRIPLICATE = (
    "The dodecanol production experiments were run in triplicate on a BioLector "
    "microbioreactor"
)
_Q_GCMS = (
    "Dodecanol and other fatty alcohols captured in the dodecane overlay were analyzed "
    "by GC\u2212MS."
)
_Q_PLASMID = (
    "36 Cycle 1 plasmids, all of which have a p15A origin and $P_{trc}$ promoter for a "
    "single operon"
)
_Q_THIOESTERASE = "a large increase in thioesterase (UcFatB1) expression"
_Q_QC_9017 = (
    "a long-chain alcohol-producing strain, JBEI-9017, studied by Haushalter et al."
)

#: Every verbatim quote constant, keyed by name, for the audit test.
EVERY_QUOTE: Final[dict[str, str]] = {
    "_Q_HOST": _Q_HOST,
    "_Q_MEDIUM": _Q_MEDIUM,
    "_Q_TEMPERATURE_DURATION": _Q_TEMPERATURE_DURATION,
    "_Q_IPTG": _Q_IPTG,
    "_Q_VESSEL": _Q_VESSEL,
    "_Q_VOLUME": _Q_VOLUME,
    "_Q_TRIPLICATE": _Q_TRIPLICATE,
    "_Q_GCMS": _Q_GCMS,
    "_Q_PLASMID": _Q_PLASMID,
    "_Q_THIOESTERASE": _Q_THIOESTERASE,
    "_Q_QC_9017": _Q_QC_9017,
}


# --------------------------------------------------------------------------- #
# Mirror helpers
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirror + build tree live under it)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/<citation key>``: the pinned master file lives here."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def library_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-library/<citation key>``: the OCR the quotes cite."""
    return Path(data_root or _data_root()) / "torchcell-library" / CITATION_KEY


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
    return Manifest.model_validate_json(path.read_text())


def manifest_sha256(manifest: Manifest, relpath: str) -> str:
    """The recorded sha256 of one mirror file."""
    for record in manifest.files:
        if record.path == relpath:
            return record.sha256
    raise KeyError(f"{relpath} is not in the raw-mirror manifest")


def _link_mirror_files(raw_dir: str, pins: Iterable[tuple[str, str, str]]) -> None:
    """Link each pinned mirror file into ``raw/`` after checking it against the manifest."""
    data_root = _data_root()
    manifest = load_manifest(data_root)
    os.makedirs(raw_dir, exist_ok=True)
    for relpath, filename, expected in pins:
        check_manifest_pin(relpath, manifest_sha256(manifest, relpath), expected)
        src = raw_mirror_dir(data_root) / relpath
        if not src.exists():
            raise RuntimeError(f"required raw artifact missing from mirror: {src}")
        link_verified(src, osp.join(raw_dir, filename), expected)


def verify_quotes(data_root: str | None = None) -> int:
    """Assert every verbatim quote is a substring of the sha256-pinned ``paper.md``.

    The environment and genotype facts are carried as sourced constants, so this is
    what makes them auditable: the OCR mirror is hashed against its pin and each quote
    must be verbatim in it. Returns the number checked.
    """
    path = library_mirror_dir(data_root) / PAPER_MD
    digest = _sha256(path)
    if digest != PAPER_MD_SHA256:
        raise RuntimeError(
            f"{path} hashes {digest}, not the pinned {PAPER_MD_SHA256}; the OCR mirror "
            "moved and every quote must be re-read before it is trusted"
        )
    text = path.read_text(encoding="utf-8")
    missing = [name for name, quote in EVERY_QUOTE.items() if quote not in text]
    if missing:
        raise RuntimeError(
            f"{len(missing)} of {len(EVERY_QUOTE)} quotes are not verbatim in the "
            f"pinned paper.md: {missing}"
        )
    return len(EVERY_QUOTE)


# --------------------------------------------------------------------------- #
# Reading the master file
# --------------------------------------------------------------------------- #
_LINE_COL: Final = ("Protocol Name", "Measurement Type")


def _meta(name: str) -> tuple[str, str]:
    """A metadata column of the master's two-row header."""
    return ("Metadata", name)


def read_master(path: str | Path) -> pd.DataFrame:
    """The 238 per-culture rows of the EDD master, with the spurious header row dropped.

    The export carries a two-row column header (protocol, then measurement/metadata
    name) and one leftover ``Line Name`` row above the data. The frame is returned
    exactly as released: no row is filtered and no value is altered.
    """
    frame = pd.read_csv(path, header=[0, 1])
    frame = frame[frame[_LINE_COL] != "Line Name"].reset_index(drop=True)
    if len(frame) != EXPECTED_CULTURES:
        raise RuntimeError(
            f"{path} holds {len(frame)} cultures, not the pinned {EXPECTED_CULTURES}"
        )
    for alcohol in FATTY_ALCOHOLS:
        column = ("GC-MS", alcohol)
        if column not in frame.columns:
            raise RuntimeError(f"the master has no GC-MS column {alcohol!r}")
        if int(frame[column].notna().sum()) != EXPECTED_CULTURES:
            raise RuntimeError(
                f"GC-MS {alcohol} is not released for every culture: "
                f"{int(frame[column].notna().sum())} of {EXPECTED_CULTURES}"
            )
    return frame


def strain_token(line_name: str) -> str:
    """The released strain identity of a culture line, e.g. ``C1-S11-B1.1-R1`` -> ``C1-S11``."""
    token = line_name.split("-B", 1)[0]
    if not token or token == line_name:
        raise RuntimeError(f"line name {line_name!r} has no strain token")
    return token


# --------------------------------------------------------------------------- #
# Schema objects
# --------------------------------------------------------------------------- #
def publication() -> Publication:
    """This paper, by DOI (the mirror records no PubMed id)."""
    return Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")


def production_medium() -> Media:
    """M9-MOPS with 2% glucose, as the Methods state it.

    The full salt recipe is not printed in the article; the carbon source and base are
    stated and carried verbatim, and ``components`` stays empty rather than a guessed
    recipe (``name`` and ``state`` are the required fields).
    """
    return Media(
        name="M9-MOPS medium with 2% glucose (Opgenorth 2019)",
        state="liquid",
        is_synthetic=True,
        base_medium="M9-MOPS",
        provenance=[
            SourcedValue(
                value="M9-MOPS medium with 2% glucose",
                quote=_Q_MEDIUM,
                provenance=PAPER,
            )
        ],
    )


def iptg_perturbation(iptg_mm: float) -> SmallMoleculePerturbation:
    """The IPTG induction at one released dose (mM), through the shared compound layer."""
    return SmallMoleculePerturbation(
        compound=resolved_compound("IPTG"),
        concentration=Concentration(value=iptg_mm, unit=ConcentrationUnit.millimolar),
    )


def production_environment(iptg_mm: float) -> CultureEnvironment:
    """The BioLector production environment at one released IPTG dose."""
    return CultureEnvironment(
        media=production_medium(),
        temperature=Temperature(value=30.0),
        perturbations=[iptg_perturbation(iptg_mm)],
        duration_hours=27.0,
        culture_format=CultureFormat(
            vessel="48-well flatbottom plate",
            working_volume_ul=1000.0,
            shaking_rpm=1000.0,
            endpoint=EndpointRule.fixed_duration,
            provenance=[
                SourcedValue(
                    value="48-well flatbottom plate", quote=_Q_VESSEL, provenance=PAPER
                ),
                SourcedValue(value="1 mL", quote=_Q_VOLUME, provenance=PAPER),
                SourcedValue(
                    value="1000 rpm, 27 h",
                    quote=_Q_TEMPERATURE_DURATION,
                    provenance=PAPER,
                ),
            ],
        ),
    )


def _placement_gap() -> ProvenanceGap:
    """No deposited construct places the pathway cassette."""
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        looked_in=PAPER,
        note=(
            "the plasmid map and per-strain cassette are deposited in the JBEI registry "
            "(folder 385) and Table S1, which answer only to a browser login and carry "
            "no machine-readable placement; the strain identity rides construct_name"
        ),
    )


def _source_organism_gap() -> ProvenanceGap:
    """The paper names ``UcFatB1`` by token alone; its organism is a typed gap (#915)."""
    return ProvenanceGap(
        field="source_organism",
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=PAPER,
        note=(
            "the paper names the pathway thioesterase as 'UcFatB1' and states no source "
            "organism in prose; per-gene origins are in the registry-deposited design"
        ),
    )


def pathway_perturbation(
    token: str, copy_number: float
) -> HeterologousPathwayPerturbation:
    """The engineered dodecanol plasmid of one strain, keyed by its released construct.

    Only the thioesterase ``UcFatB1`` is typed, the one pathway gene the paper names for
    every design; the per-strain reductase choice and RBS strengths are the
    registry-deposited gap documented on ``placement``. ``construct_name`` is the
    released strain token, which keeps the distinct strains distinct records.
    """
    return HeterologousPathwayPerturbation(
        systematic_gene_name=THIOESTERASE,
        perturbed_gene_name=THIOESTERASE,
        gene_namespace=MG1655_NAMESPACE,
        source_organism=None,
        pathway_name=PATHWAY_NAME,
        construct_name=token,
        copy_number=copy_number,
        is_heterologous=True,
        localization=Localization.episomal_replicon,
        integration_locus=None,
        placement=None,
        variant=None,
        promoter_name=PROMOTER,
        provenance_gaps=[_source_organism_gap(), _placement_gap()],
    )


def _deletion(symbol: str) -> ReleasedIdentifierPerturbation:
    """One host deletion named by its released gene symbol (no annotation consulted)."""
    return ReleasedIdentifierPerturbation(
        systematic_gene_name=symbol,
        perturbed_gene_name=symbol,
        gene_namespace=MG1655_NAMESPACE,
        identifier_kind="gene symbol",
        released_kind=ReleasedKind.deletion,
    )


def strain_genotype(token: str, copy_number: float, notes: str | None) -> Genotype:
    """The host deletion(s) plus the engineered pathway of one culture."""
    perturbations: list[Any] = [_deletion("fadE")]
    if notes is not None and str(notes) != "nan":
        label = str(notes).strip()
        if label not in NOTES_DELETIONS:
            raise RuntimeError(f"unexpected Notes host-deletion label {label!r}")
        perturbations.extend(_deletion(symbol) for symbol in NOTES_DELETIONS[label])
    perturbations.append(pathway_perturbation(token, copy_number))
    return Genotype(perturbations=perturbations)


def titer_phenotype(
    product: Compound, titer_g_per_l: float, replicate_id: str
) -> ProductTiterPhenotype:
    """One culture's titer of one fatty alcohol, verbatim in g/L.

    A single culture, so no dispersion: ``titer_uncertainty`` / ``titer_uncertainty_type``
    are typed absences, and yield / productivity are typed absences (neither is released).
    """
    return ProductTiterPhenotype(
        product=product,
        titer=titer_g_per_l,
        titer_unit=ConcentrationUnit.g_per_l,
        titer_uncertainty=None,
        titer_uncertainty_type=None,
        n_samples=1,
        sample_unit=SampleUnit.biological_replicate,
        replicate_id=replicate_id,
        quantification_method=QUANTIFICATION_METHOD,
        provenance_gaps=[
            ProvenanceGap(
                field=field,
                reason=ProvenanceGapReason.not_applicable_single_measurement,
                looked_in=PAPER,
                note=(
                    "a record is ONE released culture; the paper's dispersion "
                    "statement ('run in triplicate') is a property of a replicate group"
                ),
            )
            for field in ("titer_uncertainty", "titer_uncertainty_type")
        ]
        + [
            ProvenanceGap(
                field=field,
                reason=ProvenanceGapReason.not_reported_by_primary,
                looked_in=PAPER,
                note="the campaign releases the titer only; no yield or productivity",
            )
            for field in (
                "product_yield",
                "product_yield_unit",
                "productivity",
                "productivity_unit",
            )
        ],
    )


def titer_reference(product: Compound) -> ProductTiterExperimentReference:
    """The reference: host MG1655 delta-fadE, whose empty-host titer is never released.

    The campaign releases no pathway-free titer, so the reference states its host and
    condition and carries ``titer=None`` with a typed gap, as the ProductTiterPhenotype
    contract allows.
    """
    phenotype = ProductTiterPhenotype(
        product=product,
        titer=None,
        titer_unit=ConcentrationUnit.g_per_l,
        titer_uncertainty=None,
        titer_uncertainty_type=None,
        n_samples=None,
        sample_unit=None,
        replicate_id=None,
        quantification_method=QUANTIFICATION_METHOD,
        provenance_gaps=[
            ProvenanceGap(
                field="titer",
                reason=ProvenanceGapReason.not_reported_by_primary,
                looked_in=PAPER,
                note=(
                    "no pathway-free MG1655 delta-fadE titer is released; the reference "
                    "names the host and condition without inventing a parental value"
                ),
            )
        ],
    )
    return ProductTiterExperimentReference(
        dataset_name="dodecanol_titer_opgenorth2019",
        genome_reference=assembly_reference(REFERENCE_STRAIN),
        environment_reference=production_environment(0.1),
        phenotype_reference=phenotype,
    )


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@register_dataset
class DodecanolTiterOpgenorth2019Dataset(ExperimentDataset):
    """Opgenorth 2019 per-culture fatty-alcohol titers: 238 cultures x 4 alcohols."""

    organism = Organism.ecoli

    def __init__(
        self,
        root: str = "data/torchcell/dodecanol_titer_opgenorth2019",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset at ``root``."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProductTiterExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProductTiterExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The one authoritative EDD master this loader reads."""
        return [SOURCE_FILENAME]

    def download(self) -> None:
        """Link the pinned master into ``raw/`` after verifying it against the manifest."""
        _link_mirror_files(
            self.raw_dir, ((SOURCE_REL, SOURCE_FILENAME, SOURCE_SHA256),)
        )
        log.info("Opgenorth 2019 master linked into %s", self.raw_dir)

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """No tabular preprocessing hook: records are built in :meth:`process`."""
        return df

    def create_experiment(self) -> None:
        """Records are written by :meth:`process`; the hook exists for the base class."""
        raise NotImplementedError(
            "DodecanolTiterOpgenorth2019Dataset writes its records in process()"
        )

    @post_process
    def process(self) -> None:
        """Write one titer record per (culture, fatty alcohol); write LMDB."""
        verify_raw_files(self.raw_dir, {SOURCE_FILENAME: SOURCE_SHA256})
        verify_quotes()
        frame = read_master(osp.join(self.raw_dir, SOURCE_FILENAME))

        products = {alcohol: resolved_compound(alcohol) for alcohol in FATTY_ALCOHOLS}
        references = {
            alcohol: titer_reference(products[alcohol]) for alcohol in FATTY_ALCOHOLS
        }
        pub = publication()

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        held_out = 0
        accounting: list[dict[str, Any]] = []
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for _, row in tqdm(
                frame.iterrows(), total=len(frame), desc="opgenorth2019"
            ):
                line_name = str(row[_LINE_COL])
                if is_held_out(line_name):
                    # JBEI-9017 external QC strain: this paper states no genotype for it,
                    # so its released titers are counted (below) but not stored under an
                    # invented genotype. See is_held_out and the module docstring.
                    held_out += len(FATTY_ALCOHOLS)
                    continue
                token = strain_token(line_name)
                copy_number = float(row[_meta("Copy Number")])
                iptg_mm = float(row[_meta("IPTG")])
                notes = row[_meta("Notes")]
                notes_label: str | None = None if pd.isna(notes) else str(notes)
                genotype = strain_genotype(token, copy_number, notes_label)
                environment = production_environment(iptg_mm)
                for alcohol in FATTY_ALCOHOLS:
                    titer = float(row[("GC-MS", alcohol)])
                    experiment = ProductTiterExperiment(
                        dataset_name=self.name,
                        genotype=genotype,
                        environment=environment,
                        phenotype=titer_phenotype(products[alcohol], titer, line_name),
                    )
                    txn.put(
                        f"{idx}".encode(),
                        self._intern_record(experiment, references[alcohol], pub, itxn),
                    )
                    accounting.append(
                        {
                            "line_name": line_name,
                            "strain_token": token,
                            "product": alcohol,
                            "titer_g_per_l": titer,
                            "iptg_mm": iptg_mm,
                            "copy_number": copy_number,
                            "notes": notes_label,
                        }
                    )
                    idx += 1
        env.close()
        interned_env.close()

        if idx != EXPECTED_RECORDS:
            raise RuntimeError(
                f"wrote {idx} records, not the expected {EXPECTED_RECORDS} "
                f"({EXPECTED_STORED_CULTURES} engineered cultures x "
                f"{len(FATTY_ALCOHOLS)} fatty alcohols)"
            )
        expected_held_out = EXPECTED_HELD_OUT_CULTURES * len(FATTY_ALCOHOLS)
        if held_out != expected_held_out:
            raise RuntimeError(
                f"held out {held_out} QC cells, not the expected {expected_held_out} "
                f"({EXPECTED_HELD_OUT_CULTURES} C0-S9017 cultures x "
                f"{len(FATTY_ALCOHOLS)} fatty alcohols)"
            )
        if idx + held_out != EXPECTED_RELEASED_CELLS:
            raise RuntimeError(
                f"{idx} stored + {held_out} held out != the {EXPECTED_RELEASED_CELLS} "
                "released master cells; a cell was lost"
            )
        pd.DataFrame(accounting).to_csv(
            osp.join(self.preprocess_dir, "titer_records.csv"), index=False
        )


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #
_L4_TOL: Final = 1e-12


def titer_report(
    records: list[dict[str, Any]],
    frame: pd.DataFrame,
    expected_count: int = EXPECTED_RECORDS,
) -> VerificationReport:
    """The L0-L4 report over already-loaded records and the released master frame.

    L0-L3 are the shared product-titer gate. L4 joins every stored titer back to its
    master cell by (line name, fatty alcohol): the store must hold exactly the released
    cells of the engineered cultures, each value verbatim. The external QC strain
    JBEI-9017 (``C0-`` lines) is held out because this paper states no genotype for it;
    its released cells are counted and proven absent from the store, never silently
    dropped. No rule here reads a genome.
    """
    from torchcell.verification.product_titer import verify_product_titer_dataset

    alcohol_of = {
        resolved_compound(alcohol).name: alcohol for alcohol in FATTY_ALCOHOLS
    }
    report = verify_product_titer_dataset(
        records,
        dataset_name="dodecanol_titer_opgenorth2019",
        provenance=Provenance(
            source_uri=SOURCE_REL,
            citation_key=CITATION_KEY,
            sha256=SOURCE_SHA256,
            method=(
                "GC-MS fatty-alcohol titer in g/L at the 27 h endpoint, one record per "
                "(culture, alcohol) cell of the aggregated EDD master's engineered "
                "cultures; the external QC strain JBEI-9017 is held out (no genotype "
                "stated in this source)"
            ),
        ),
        expected_count=expected_count,
        titer_unit=ConcentrationUnit.g_per_l.value,
        titer_unit_detail="the master's GC-MS columns are g/L, stored verbatim",
        se_tol=1e-9,
        pathway_gene_counts={1},
        product_names=set(alcohol_of),
    )
    released = {
        (str(row[_LINE_COL]), alcohol): float(row[("GC-MS", alcohol)])
        for _, row in frame.iterrows()
        for alcohol in FATTY_ALCOHOLS
    }
    held_out = {key for key in released if is_held_out(key[0])}
    expected_stored = set(released) - held_out
    stored_keys = [
        (
            str(record["experiment"]["phenotype"]["replicate_id"]),
            alcohol_of.get(str(record["experiment"]["phenotype"]["product"]["name"])),
        )
        for record in records
    ]
    report.add(
        l3_convention(
            "every_engineered_record_is_one_master_cell",
            len(stored_keys) == len(set(stored_keys))
            and set(stored_keys) == expected_stored,
            detail=(
                f"{len(stored_keys)} stored records ({len(set(stored_keys))} distinct "
                f"(line name, alcohol) keys) against {len(expected_stored)} engineered "
                f"released cells ({len(released)} released, {len(held_out)} QC held out)"
            ),
        )
    )
    report.add(
        l3_convention(
            "the_qc_strain_is_held_out_and_counted",
            not (set(stored_keys) & held_out)
            and len(set(stored_keys)) + len(held_out) == len(released),
            detail=(
                f"{len(held_out)} JBEI-9017 QC cells (C0-) held out, "
                f"{len(set(stored_keys))} engineered cells stored, "
                f"summing to the {len(released)} released master cells with none lost; "
                "no QC cell appears among the stored keys"
            ),
        )
    )
    report.add(
        l3_convention(
            "the_reference_titer_is_a_declared_absence",
            all(
                record["reference"]["phenotype_reference"]["titer"] is None
                and "titer"
                in {
                    gap["field"]
                    for gap in record["reference"]["phenotype_reference"][
                        "provenance_gaps"
                    ]
                }
                for record in records
            ),
            detail="no pathway-free host titer is released, so the reference titer is "
            "None with a typed gap",
        )
    )
    report.add(
        l4_cross_source(
            (
                (key, float(record["experiment"]["phenotype"]["titer"]), released[key])
                for key, record in zip(stored_keys, records, strict=True)
                if key in released
            ),
            tol=_L4_TOL,
        ).model_copy(update={"name": "stored_titer_is_the_master_cell"})
    )
    return report


def verify_build(dataset_root: str, data_root: str | None = None) -> VerificationReport:
    """Run L0 to L4 over a built tree and write ``preprocess/verification_report.json``.

    The master is re-read from the raw mirror after its sha256 is checked against the
    pin, so the join is against the released bytes and not the store's own ``raw/``.
    """
    from torchcell.verification.runners import load_records

    master = raw_mirror_dir(data_root) / SOURCE_REL
    digest = _sha256(master)
    if digest != SOURCE_SHA256:
        raise RuntimeError(
            f"{master} has sha256 {digest}, not the pinned {SOURCE_SHA256}"
        )
    records = [dict(record) for record in load_records(dataset_root)]
    report = titer_report(records, read_master(master))
    out = osp.join(dataset_root, "preprocess", "verification_report.json")
    os.makedirs(osp.dirname(out), exist_ok=True)
    with open(out, "w") as handle:
        handle.write(report.model_dump_json(indent=2))
    return report
