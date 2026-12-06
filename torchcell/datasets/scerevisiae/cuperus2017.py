# torchcell/datasets/scerevisiae/cuperus2017
# [[torchcell.datasets.scerevisiae.cuperus2017]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/cuperus2017
# Test file: tests/torchcell/datasets/scerevisiae/test_cuperus2017.py
"""Cuperus 2017 pooled growth-selection reporter assay of 5' UTR libraries (#1454).

One record is ONE library sequence's growth-selection enrichment: a 5' UTR sited between
a constant CYC1 promoter and the HIS3 reporter's start codon on a low-copy CEN plasmid
(pRS415 / p415-pCYC1) in BY4741, measured by a competitive growth selection in SD-His-Leu
with 1.5 mM 3-AT. The UTR sequence is the genotype
(``VariableUtrReporterPerturbation``) and the released log2 enrichment is the phenotype
(``PooledGrowthSelectionReporterPhenotype``), the two classes #1454 asked for.

RELEASE, and what this loader consumes
--------------------------------------
Two pinned xlsx tables in the raw mirror, MEASURED on the files:

- ``si/si12.xlsx`` (Supplemental Table S1, sheet ``Supplemental_Table_1_Random_Lib``,
  sha256 ``ef007e1f...``): the random library. 489,348 data rows, four columns
  (``Random UTR sequence``, ``Log2 growth rate``, ``Input reads``, ``Selection reads``).
  Every row carries all four; no row is blank. 489,348 distinct 50-nt sequences, which is
  the number the paper reports detected ("a library of more than half a million 5' UTR
  variants (of which 489,348 were detected)").
- ``si/si14.xlsx`` (Supplemental Table S3 file, sheet ``Native_HIS3_Growth_Rates``,
  titled "Supplemental Table 2. Native 5' UTR sequences.", sha256 ``62571edb...``): the
  native library. 11,856 data rows, five columns (``Native UTR`` id, ``UTR sequence``,
  ``Growth rate (Log2)``, ``Input reads``, ``Selection reads``). Every row carries a
  growth rate and both read counts; 11,856 distinct ``Native UTR`` ids.

The random library has no per-sequence id other than the sequence, so the released
50-nt sequence IS the record's identity (``sequence_id``); the native library names each
row (``YAL001C:38:0``, an ORF plus the fragment's length and offset), which is its
``sequence_id``. The ORF name embedded in a native id is the source's own label of where
the fragment came from, NOT a perturbation of that ORF: the genome never gates a record,
so the id is stored verbatim as an identifier and no annotation is consulted.

NOT loaded by this loader, each named in the dataset note:

- the model-evolved sequences (Supplemental Table S4 in ``si15.pdf``, and the in-silico
  evolution trajectories ``si18.xlsx`` / ``si19.xlsx``): these were NOT mirrored into the
  raw deposit for this key. The two growth-rate libraries above are the raw files the
  loader consumes; the forward-engineering validation is a separate small measurement at
  a 3-AT TITRATION (1.5 / 3 / 5 mM), a different environment design, and its trajectories
  carry sequences with no measured phenotype. A later revision may admit it from the SI.
- ``si13.xlsx`` (Kozak scores): a mean enrichment PER 5-mer, an aggregate, not a
  per-sequence measurement.
- ``si16``/``si17`` (primer sequences; 13 individually-tested validation sequences): the
  primers are not measurements, and the 13 validation sequences are Figure S1's accuracy
  check, re-reporting a calculated enrichment of sequences already in the library.

STRAIN, MEDIUM, READOUT
-----------------------
BY4741 ("Yeast experiments used the BY4741 strain"), his3-deficient, carrying the HIS3
reporter on a LEU2 CEN plasmid ("pCYC1-HIS3 was cloned into the pRS series of yeast
vectors with the LEU2 nutrient marker (pRS415)"). The selection medium is SD-His-Leu with
1.5 mM 3-AT ("the selection medium (SD-His-Leu + 1.5 mM 3-AT)"), built as SC with
histidine and leucine dropped plus 3-amino-1,2,4-triazole, a competitive His3 inhibitor,
as a selection agent. Growth at 30 C ("shaken at 30 C in media lacking histidine and
leucine"). The readout is a growth selection, not an optical signal, which is the
``ReporterReadout.growth_selection`` member #1454 added.

WHAT IS NOT STORED, and why
---------------------------
``log2_growth_rate_uncertainty`` and its type are a typed ``ProvenanceGap``: the release
carries a single log2 value per sequence with no per-sequence dispersion. ``n_samples``
and ``sample_unit`` are gapped for the same reason: the selection was run in triplicate
("in triplicate"), but the table releases a single input/selection read-count pair per
sequence, not per-replicate counts, and a read is not a replicate of the construct. The
read counts live in ``input_reads`` / ``selection_reads``.

REFERENCE. The released value is already a ratio of selection reads over input reads (a
within-library enrichment), so the reference phenotype restates the record's own reading
rather than inventing a baseline, as the Vaishnav 2022 pooled loader does.
"""

from __future__ import annotations

import argparse
import logging
import os
import os.path as osp
import pickle
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import lmdb
import pandas as pd
from tqdm import tqdm

from torchcell.data import ExperimentDataset, Organism, post_process, verify_raw_files
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import SC, dropout
from torchcell.datamodels.schema import (
    Concentration,
    ConcentrationUnit,
    Environment,
    Experiment,
    ExperimentReference,
    Genotype,
    Localization,
    Media,
    MediaComponent,
    MediaComponentRole,
    PooledGrowthSelectionReporterExperiment,
    PooledGrowthSelectionReporterExperimentReference,
    PooledGrowthSelectionReporterPhenotype,
    Publication,
    ReferenceGenome,
    ReporterReadout,
    Temperature,
    VariableUtrReporterPerturbation,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import sha256_file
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

CITATION_KEY = "cuperusDeepLearningRegulatory2017"
PAPER_DOI = "10.1101/gr.224964.117"
PAPER_PMID = "29097404"
PAPER_TITLE = (
    "Deep learning of the regulatory grammar of yeast 5' untranslated regions from "
    "500,000 random sequences"
)

RANDOM_NAME = "si12.xlsx"
RANDOM_REL = "si/si12.xlsx"
RANDOM_SHA256 = "ef007e1fc54f167e937bf9a0f34bb26ab238087a1d50dfc99fb5433027a753b0"
RANDOM_SHEET = "Supplemental_Table_1_Random_Lib"
RANDOM_RECORDS = 489348
RANDOM_LIBRARY_ID = "YTLR200"
RANDOM_ROOT_REL = "data/torchcell/random_utr_growth_cuperus2017"

NATIVE_NAME = "si14.xlsx"
NATIVE_REL = "si/si14.xlsx"
NATIVE_SHA256 = "62571edb459a6631a74dcaf6d2a8b89371f9be1e5d37176228cba1e9374b0f82"
NATIVE_SHEET = "Native_HIS3_Growth_Rates"
NATIVE_RECORDS = 11856
NATIVE_LIBRARY_ID = "YTLN200"
NATIVE_ROOT_REL = "data/torchcell/native_utr_growth_cuperus2017"

#: The raw files each dataset reads, with the sha256 its build verifies.
RANDOM_RAW_FILES: dict[str, str] = {RANDOM_NAME: RANDOM_SHA256}
NATIVE_RAW_FILES: dict[str, str] = {NATIVE_NAME: NATIVE_SHA256}

REPORTER_GENE = "HIS3"
#: HIS3's S. cerevisiae systematic name; the reporter is an extra plasmid-borne copy of a
#: NATIVE gene (BY4741 is his3), so it is not heterologous.
REPORTER_SYSTEMATIC_NAME = "YOR202W"
REPORTER_SOURCE_ORGANISM = "Saccharomyces cerevisiae"
REPORTER_CONTEXT = "p415-pCYC1-HIS3"
CONSTRUCT_NAME = "p415-pCYC1-HIS3 (pRS415 LEU2 CEN plasmid)"
LOCALIZATION = Localization.episomal_replicon
REPLICON_STATEMENT = "low-copy CEN plasmid (pRS415 / p415-pCYC1)"
STRAIN = "BY4741"

SELECTION_AGENT = "3-amino-1,2,4-triazole"
SELECTION_AGENT_MM = 1.5
MEDIUM_NAME = "SD-His-Leu + 1.5 mM 3-AT (Cuperus 2017 HIS3 growth selection)"

SELECTION_UNITS = (
    "log2 enrichment of a sequence over a competitive growth selection: the log ratio of "
    "its pseudocount-adjusted, total-normalized read fraction after selection to that "
    "before (input), proportional to His3-driven growth in SD-His-Leu + 1.5 mM 3-AT over "
    "~6.2 doublings; not normalized to any reference sequence, so comparable within its "
    "own library and selection only"
)

_PAPER = Provenance(
    source_uri="paper.md",
    citation_key=CITATION_KEY,
    sha256="4044f184b8957e3efd11c2b7e09781a0e7850723d15d12766147598d2040c5f9",
    method="MinerU OCR of the published PDF (mirror)",
)

#: Every schema value this loader hardcodes, each with the verbatim quote behind it.
SOURCED_VALUES: dict[str, SourcedValue] = {
    "strain": SourcedValue(
        value=STRAIN,
        provenance=_PAPER,
        quote="Yeast experiments used the BY4741 strain.",
        note="the host of every record; his3-deficient, carrying the HIS3 reporter plasmid",
    ),
    "construct": SourcedValue(
        value=CONSTRUCT_NAME,
        provenance=_PAPER,
        quote=(
            "pCYC1-HIS3 was cloned into the pRS series<sup>10</sup> of yeast vectors with the LEU2 "
            "nutrient marker (pRS415)."
        ),
        note="the reporter, its plasmid and the episomal localization of the addition",
    ),
    "promoter_context": SourcedValue(
        value=REPORTER_CONTEXT,
        provenance=_PAPER,
        quote=(
            "Random 50 nt were introduced directly upstream of the HIS3 coding "
            "sequence, replacing the 56 nt of the 5′ UTR of the CYC1 promoter."
        ),
        note="the variable element is the 5' UTR between a constant CYC1 promoter and HIS3",
    ),
    "media": SourcedValue(
        value=MEDIUM_NAME,
        provenance=_PAPER,
        quote=(
            "Cells from the input population were collected for sequencing and for back "
            "dilution into the selection medium (SD–His–Leu + 1.5 mM 3-AT) in "
            "triplicate"
        ),
        note=(
            "built as SC with histidine and leucine dropped plus 3-amino-1,2,4-triazole; "
            "a named-nutrient dropout is taken against SC, the convention this repo uses"
        ),
    ),
    "temperature": SourcedValue(
        value=30.0,
        provenance=_PAPER,
        quote=(
            "The plates were shaken at 30°C in media lacking histidine and leucine "
            "and with 3-Amino-1,2,4 triazole"
        ),
        note="a shaking culture, so the environment is aerobic",
    ),
    "readout": SourcedValue(
        value=ReporterReadout.growth_selection.value,
        provenance=_PAPER,
        quote=(
            "the relative enrichment or depletion of a variant over time correlating "
            "with its HIS3 expression"
        ),
        note=(
            "a growth-selection enrichment, not an optical signal, which is the "
            "ReporterReadout member #1454 added"
        ),
    ),
    "selection_units": SourcedValue(
        value=SELECTION_UNITS,
        provenance=_PAPER,
        quote=(
            "we first added a “pseudocount” of one to the counts of each UTR "
            "in both inputs and selections and normalized the adjusted counts of each "
            "UTR by the total counts in each time point (input or selection), "
            "calculating the log enrichment of each sequence in the selection relative "
            "to the input."
        ),
        note="what the stored log2_growth_rate number IS",
    ),
    "not_normalized": SourcedValue(
        value="within-library only",
        provenance=_PAPER,
        quote=(
            "Because enrichment scores are not normalized to any specific sequence, they "
            "can differ between experiments for a single 5' UTR depending on the size of "
            "the library undergoing selection and the strength of selection"
        ),
        note="why a value is comparable within its own library and selection, not across",
    ),
    "random_library_id": SourcedValue(
        value=RANDOM_LIBRARY_ID,
        provenance=_PAPER,
        quote="The final library (YTLR200) was assembled using Gibson assembly",
        note="the source's own label for the random 5' UTR library",
    ),
    "native_library_id": SourcedValue(
        value=NATIVE_LIBRARY_ID,
        provenance=_PAPER,
        quote=("resulting in about 200,000 colonies (YTLN200)."),
        note="the source's own label for the native 5' UTR library",
    ),
    "random_detected": SourcedValue(
        value=RANDOM_RECORDS,
        provenance=_PAPER,
        quote=(
            "We constructed a library of more than half a million 5′ UTR variants (of "
            "which 489,348 were detected)"
        ),
        note="the released random-library record count, matched against the file",
    ),
}

_UNCERTAINTY_GAP_NOTE = (
    "the release carries a single log2 enrichment per sequence with no per-sequence "
    "dispersion; the Methods and SI report no standard deviation or standard error for "
    "the library enrichments, so the uncertainty type cannot be labeled and no unlabeled "
    "uncertainty is stored"
)
_SAMPLE_GAP_NOTE = (
    "the selection was run in triplicate, but the release carries a single input and "
    "selection read-count pair per sequence, not per-replicate counts, and a read is not "
    "a replicate of the construct; the read counts are stored in input_reads / "
    "selection_reads"
)


def phenotype_gaps() -> list[ProvenanceGap]:
    """The typed absences every record carries: the uncertainty and the replicate design."""
    return [
        ProvenanceGap(
            field="log2_growth_rate_uncertainty",
            reason=ProvenanceGapReason.not_reported_by_primary,
            note=_UNCERTAINTY_GAP_NOTE,
        ),
        ProvenanceGap(
            field="log2_growth_rate_uncertainty_type",
            reason=ProvenanceGapReason.not_reported_by_primary,
            note=_UNCERTAINTY_GAP_NOTE,
        ),
        ProvenanceGap(
            field="n_samples",
            reason=ProvenanceGapReason.not_reported_by_primary,
            note=_SAMPLE_GAP_NOTE,
        ),
        ProvenanceGap(
            field="sample_unit",
            reason=ProvenanceGapReason.not_reported_by_primary,
            note=_SAMPLE_GAP_NOTE,
        ),
    ]


def placement_gap() -> ProvenanceGap:
    """The typed absence of construct bytes for the reporter plasmid.

    The release carries the variable 5' UTR of each construct, which is stored on the
    record (``utr_sequence``), not pointed at. What is absent is the plasmid the UTR sits
    in: the method names it (pRS415 / p415-pCYC1) but deposits no map, so the artifact is
    withheld rather than unreported.
    """
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        looked_in=_PAPER,
        note=(
            "the method names the backbone (pRS415, p415-pCYC1-HIS3) but deposits no "
            "map; the released sequence is the variable 5' UTR, stored on the record"
        ),
    )


def selection_medium() -> Media:
    """SD-His-Leu with 1.5 mM 3-AT: SC minus histidine and leucine plus the inhibitor."""
    base = dropout(SC, "L-histidine", name="SC-His")
    base = dropout(base, "L-leucine", name="SC-His-Leu")
    inhibitor = MediaComponent(
        compound=resolved_compound(SELECTION_AGENT),
        role=MediaComponentRole.selection_agent,
        concentration=Concentration(
            value=SELECTION_AGENT_MM, unit=ConcentrationUnit.millimolar
        ),
        note="competitive His3 inhibitor; sets the selection stringency",
    )
    return base.model_copy(
        update={"name": MEDIUM_NAME, "components": [*base.components, inhibitor]}
    )


def environment() -> Environment:
    """SD-His-Leu + 1.5 mM 3-AT at 30 C, shaking, with no environmental edit."""
    return Environment(
        media=selection_medium(),
        temperature=Temperature(value=float(SOURCED_VALUES["temperature"].value)),
        aerobicity="aerobic",
    )


def genotype(utr_variant_id: str, utr_sequence: str) -> Genotype:
    """The construct: a HIS3 reporter whose 5' UTR carries this released sequence."""
    return Genotype(
        perturbations=[
            VariableUtrReporterPerturbation(
                systematic_gene_name=REPORTER_SYSTEMATIC_NAME,
                gene_namespace="scerevisiae_s288c_sgd_systematic",
                perturbed_gene_name=REPORTER_GENE,
                source_organism=REPORTER_SOURCE_ORGANISM,
                is_heterologous=False,
                localization=LOCALIZATION,
                replicon_statement=REPLICON_STATEMENT,
                construct_name=CONSTRUCT_NAME,
                placement=None,
                provenance_gaps=[placement_gap()],
                utr_variant_id=utr_variant_id,
                utr_sequence=utr_sequence,
                reporter_context=REPORTER_CONTEXT,
            )
        ]
    )


def phenotype(
    log2_growth_rate: float,
    input_reads: int,
    selection_reads: int,
    sequence_id: str,
    library_id: str,
) -> PooledGrowthSelectionReporterPhenotype:
    """One sequence's released growth-selection enrichment."""
    return PooledGrowthSelectionReporterPhenotype(
        log2_growth_rate=log2_growth_rate,
        input_reads=input_reads,
        selection_reads=selection_reads,
        sequence_id=sequence_id,
        library_id=library_id,
        readout=ReporterReadout.growth_selection,
        reporter_gene=REPORTER_GENE,
        selection_units=SELECTION_UNITS,
        provenance_gaps=phenotype_gaps(),
    )


def read_random(path: str | Path) -> pd.DataFrame:
    """One row per released random-library sequence, with its enrichment and read counts.

    The 50-nt sequence is both the record identity and the stored UTR sequence, since the
    release carries no separate id. Enforced: the four expected columns, every sequence
    present and distinct, and the released record count.
    """
    table = pd.read_excel(path, sheet_name=RANDOM_SHEET, header=1, dtype=str)
    expected = [
        "Random UTR sequence",
        "Log2 growth rate",
        "Input reads",
        "Selection reads",
    ]
    if list(table.columns[:4]) != expected:
        raise RuntimeError(
            f"unexpected columns in the random table: {list(table.columns)}"
        )
    table = table.dropna(subset=["Random UTR sequence"]).reset_index(drop=True)
    if len(table) != RANDOM_RECORDS:
        raise RuntimeError(f"{len(table)} random rows, expected {RANDOM_RECORDS}")
    if table["Random UTR sequence"].duplicated().any():
        raise RuntimeError("the random library carries a duplicate sequence")
    out = pd.DataFrame(
        {
            "sequence_id": table["Random UTR sequence"].astype(str),
            "utr_sequence": table["Random UTR sequence"].astype(str),
            "log2_growth_rate": table["Log2 growth rate"].astype(float),
            "input_reads": table["Input reads"].astype(int),
            "selection_reads": table["Selection reads"].astype(int),
        }
    )
    out["library_id"] = RANDOM_LIBRARY_ID
    return out


def read_native(path: str | Path) -> pd.DataFrame:
    """One row per released native-library fragment, with its enrichment and read counts.

    The ``Native UTR`` id (``YAL001C:38:0``) is the record identity, verbatim; the ``UTR
    sequence`` column is the stored sequence. Enforced: the five expected columns, every
    id present and distinct, and the released record count.
    """
    table = pd.read_excel(path, sheet_name=NATIVE_SHEET, header=1, dtype=str)
    expected = [
        "Native UTR",
        "UTR sequence",
        "Growth rate (Log2)",
        "Input reads",
        "Selection reads",
    ]
    if list(table.columns[:5]) != expected:
        raise RuntimeError(
            f"unexpected columns in the native table: {list(table.columns)}"
        )
    table = table.dropna(subset=["Native UTR"]).reset_index(drop=True)
    if len(table) != NATIVE_RECORDS:
        raise RuntimeError(f"{len(table)} native rows, expected {NATIVE_RECORDS}")
    if table["Native UTR"].duplicated().any():
        raise RuntimeError("the native library carries a duplicate id")
    out = pd.DataFrame(
        {
            "sequence_id": table["Native UTR"].astype(str),
            "utr_sequence": table["UTR sequence"].astype(str),
            "log2_growth_rate": table["Growth rate (Log2)"].astype(float),
            "input_reads": table["Input reads"].astype(int),
            "selection_reads": table["Selection reads"].astype(int),
        }
    )
    out["library_id"] = NATIVE_LIBRARY_ID
    return out


def _publication() -> Publication:
    return Publication(
        pubmed_id=PAPER_PMID,
        pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{PAPER_PMID}/",
        doi=PAPER_DOI,
        doi_url=f"https://doi.org/{PAPER_DOI}",
    )


def _genome_reference() -> ReferenceGenome:
    return ReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=STRAIN,
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/<citation key>/``, the deposit this loader reads."""
    base = data_root or os.environ["DATA_ROOT"]
    return Path(base) / "torchcell-raw" / CITATION_KEY


class _Cuperus2017Dataset(ExperimentDataset):
    """Shared build logic for the two Cuperus 2017 growth-selection libraries."""

    organism = Organism.scerevisiae

    _RAW_NAME: str
    _RAW_REL: str
    _RAW_FILES: dict[str, str]
    _READER: Callable[[str | Path], pd.DataFrame]
    _DESC: str

    def __init__(
        self,
        root: str,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset; no genome is needed (the genotype is a construct)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return PooledGrowthSelectionReporterExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return PooledGrowthSelectionReporterExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The single pinned xlsx this dataset reads."""
        return list(self._RAW_FILES)

    def download(self) -> None:
        """Copy the pinned raw-mirror file into ``raw_dir`` and verify its sha256."""
        os.makedirs(self.raw_dir, exist_ok=True)
        mirror = raw_mirror_dir()
        dest = Path(self.raw_dir) / self._RAW_NAME
        if dest.exists():
            return
        src = mirror / self._RAW_REL
        if not src.exists():
            raise RuntimeError(f"raw mirror file not found: {src}")
        if sha256_file(src) != self._RAW_FILES[self._RAW_NAME]:
            raise RuntimeError(f"{src} does not have the recorded sha256")
        shutil.copy2(src, dest)
        log.info("copied %s (sha256 %s)", dest, self._RAW_FILES[self._RAW_NAME])

    @post_process
    def process(self) -> None:
        """Build one record per released library sequence and write the LMDB."""
        verify_raw_files(self.raw_dir, self._RAW_FILES)
        measurements = type(self)._READER(Path(self.raw_dir) / self._RAW_NAME)
        env = environment()
        publication = _publication()
        genome_reference = _genome_reference()
        pub_dump = publication.model_dump()
        env_dump = env.model_dump()

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        lmdb_env = lmdb.open(osp.join(self.processed_dir, "lmdb"), map_size=int(1e12))
        with lmdb_env.begin(write=True) as txn:
            for index, row in enumerate(
                tqdm(
                    measurements.itertuples(index=False),
                    total=len(measurements),
                    desc=self._DESC,
                )
            ):
                measured = phenotype(
                    float(cast(float, row.log2_growth_rate)),
                    int(cast(int, row.input_reads)),
                    int(cast(int, row.selection_reads)),
                    str(row.sequence_id),
                    str(row.library_id),
                )
                experiment = PooledGrowthSelectionReporterExperiment(
                    dataset_name=self.name,
                    genotype=genotype(str(row.sequence_id), str(row.utr_sequence)),
                    environment=env,
                    phenotype=measured,
                )
                reference = PooledGrowthSelectionReporterExperimentReference(
                    dataset_name=self.name,
                    genome_reference=genome_reference,
                    environment_reference=env.model_copy(),
                    phenotype_reference=measured,
                )
                txn.put(
                    f"{index}".encode(),
                    pickle.dumps(
                        {
                            "experiment": experiment.model_dump(),
                            "reference": reference.model_dump(),
                            "publication": pub_dump,
                        }
                    ),
                )
        lmdb_env.close()
        measurements.assign(environment=str(env_dump["media"]["name"])).drop(
            columns=["utr_sequence"]
        ).to_csv(osp.join(self.preprocess_dir, "data.csv"), index=False)
        log.info("Wrote %d Cuperus 2017 records to LMDB", len(measurements))

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing happens inside ``process`` for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is inline in ``process`` for this dataset."""
        raise NotImplementedError


@register_dataset
class RandomUtrGrowthCuperus2017Dataset(_Cuperus2017Dataset):
    """Cuperus 2017 growth-selection enrichment of 489,348 random 5' UTRs in SD-His-Leu."""

    organism = Organism.scerevisiae

    _RAW_NAME = RANDOM_NAME
    _RAW_REL = RANDOM_REL
    _RAW_FILES = RANDOM_RAW_FILES
    _READER = staticmethod(read_random)
    _DESC = "cuperus2017-random"

    def __init__(
        self,
        root: str = RANDOM_ROOT_REL,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the random-library dataset."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)


@register_dataset
class NativeUtrGrowthCuperus2017Dataset(_Cuperus2017Dataset):
    """Cuperus 2017 growth-selection enrichment of 11,856 native 5' UTR fragments."""

    organism = Organism.scerevisiae

    _RAW_NAME = NATIVE_NAME
    _RAW_REL = NATIVE_REL
    _RAW_FILES = NATIVE_RAW_FILES
    _READER = staticmethod(read_native)
    _DESC = "cuperus2017-native"

    def __init__(
        self,
        root: str = NATIVE_ROOT_REL,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the native-library dataset."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)


def main(argv: list[str] | None = None) -> int:
    """CLI: ``build`` either dev LMDB."""
    from dotenv import load_dotenv

    load_dotenv()
    parser = argparse.ArgumentParser(
        prog="python -m torchcell.datasets.scerevisiae.cuperus2017"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="build a dev LMDB")
    build.add_argument("library", choices=["random", "native"])
    args = parser.parse_args(argv)
    data_root = os.environ["DATA_ROOT"]
    if args.library == "random":
        dataset: _Cuperus2017Dataset = RandomUtrGrowthCuperus2017Dataset(
            root=osp.join(data_root, RANDOM_ROOT_REL)
        )
    else:
        dataset = NativeUtrGrowthCuperus2017Dataset(
            root=osp.join(data_root, NATIVE_ROOT_REL)
        )
    print(f"len = {len(dataset)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
