# torchcell/datasets/scerevisiae/domingo2018
# [[torchcell.datasets.scerevisiae.domingo2018]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/domingo2018
# Test file: tests/torchcell/datasets/scerevisiae/test_domingo2018.py
"""Domingo 2018: fitness of 4,176 tRNA-Arg(CCU) (HSX1) genotypes in one pooled competition.

Domingo J, Diss G, Lehner B. 2018, "Pairwise and higher-order genetic interactions
during the evolution of a tRNA", Nature 558:117-121, doi:10.1038/s41586-018-0170-7
(citation key ``domingoPairwiseHigherorderGenetic2018``).

RELEASE. One per-record artifact, Supplementary Table 1 (``si/si2.xlsx`` in the raw
mirror, sheet ``Sheet1``): 4 legend rows, a blank row, a header row and 4,176 data rows,
one per tRNA genotype. Row 1 is the S. cerevisiae wild-type sequence (``num_vars`` 0,
``fitness`` 0, blank ``id``); the other 4,175 carry 1 to 10 of the 14 substitutions at
ten positions that occur in six other yeast species.

RECORD = one data row, wild type included: 4,176 released, 4,176 stored, nothing held
out.

GENOTYPE. Two perturbations per record, both under the names the paper writes; no
annotation is consulted.

- The host deletion, ``ReleasedIdentifierPerturbation`` of ``HSX1`` with
  ``released_kind=deletion`` and ``cassette="natMX4"``, in BY4742 (``HOST_STRAIN``).
- The plasmid copy, ``GeneAdditionPerturbation`` of ``HSX1`` on the centromeric plasmid
  pJD001 (``PLASMID``). ``variant`` is the row's ``id`` cell verbatim (``G1A,U2G``),
  ``None`` for the wild-type row whose ``id`` cell is blank. ``placement`` is a typed
  gap: the paper names pJD001 and its pRS413 backbone and releases no plasmid sequence.

The released ``seq`` column (the 72-nt RNA) has no field of its own. It is fully
determined by the wild-type row's sequence and the ``id`` substitutions, and
``audit_rows`` proves that for every row at build time, together with the agreement of
``num_vars``, ``pos_vars``, ``ntd_vars`` and ``ntd_wt`` with ``id``; a row that broke
any of these would stop the build rather than be stored under a wrong variant.

PHENOTYPE. ``EnvironmentResponsePhenotype`` with ``MeasurementType.relative_fitness``:
the released ``fitness`` column, which the table legend defines as "ln(fitness) values
relative to the S. Cerevisiae WT genotype" and the Methods as ``ln(n_g / n_wt)``, with
``n`` the number of generations a genotype grew during selection. It is stored as
released. ``FitnessPhenotype`` is not used: its ``fitness`` is a positive ko/wt ratio
and its validator clamps a non-positive value to 0, which would erase the 4,111
negative values and the wild type's 0; exponentiating first would store a number the
authors did not release and leave the released SE on the wrong scale. The measurement
type is an owner-review item: ``relative_fitness`` was written
for Hale 2024's PyFitSeq lineage fitness, and this is a natural log of a ratio of
generation counts. Both are signed, 0 at the reference, and read from pooled read
counts; ``UNITS`` states the exact definition.

Uncertainty = the released ``SE`` column ("SE=standard error of the fitness estimate"),
stored as ``UncertaintyType.standard_error`` with ``n_samples = 6`` output cultures
(two independent transformations, three selection cultures each).

The eight read-count columns (``reads_IN_1`` ... ``reads_OUT_23``) are the inputs the
authors computed ``fitness`` and ``SE`` from. No served phenotype field holds a read
count, so they are not stored; they stay in the pinned file.

REFERENCE. The wild-type row: ``environment_response`` 0.0 and that row's released SE.

ENVIRONMENT. SC minus histidine (``SC_HIS``, a ``dropout`` of the shared ``SC``) with
1 M NaCl at 37 C for 26.5 h (6.5 generations). The paper states no recipe for SC-HIS
and no oxygen regime for the 500 ml selection cultures, so ``aerobicity`` is a typed
gap.
"""

from __future__ import annotations

import json
import logging
import os
import os.path as osp
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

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
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import SC, dropout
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
    Publication,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SampleUnit,
    SmallMoleculePerturbation,
    Temperature,
    UncertaintyType,
)
from torchcell.datasets.dataset_registry import register_dataset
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

DOI = "10.1038/s41586-018-0170-7"
PMID = "29849145"

CITATION_KEY = "domingoPairwiseHigherorderGenetic2018"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"

#: Supplementary Table 1, the only file the loader reads.
TABLE_FILENAME = "si2.xlsx"
TABLE_REL = "si/si2.xlsx"
TABLE_SHA256 = "2a65f5a128e914371ab7c5a70f3cde7c6970eee80acf7fb827daf5d81ac5f75b"
TABLE_URL = (
    "https://pmc-oa-opendata.s3.amazonaws.com/PMC6193533.1/"
    "NIHMS77059-supplement-Sup_Table_1.xlsx"
)
TABLE_SHEET = "Sheet1"
#: 0-based sheet row of the column header (four legend rows and a blank row precede it).
TABLE_HEADER_ROW = 5
TABLE_COLUMNS = (
    "seq",
    "num_vars",
    "pos_vars",
    "ntd_vars",
    "ntd_wt",
    "reads_IN_1",
    "reads_IN_2",
    "reads_OUT_11",
    "reads_OUT_12",
    "reads_OUT_13",
    "reads_OUT_21",
    "reads_OUT_22",
    "reads_OUT_23",
    "id",
    "fitness",
    "SE",
)
#: Data rows of Supplementary Table 1, counted from the pinned file.
RELEASED_ROWS = 4176

#: The MinerU OCR of the article in the literature mirror, where every quote is found.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "8b2cff561981d356cc972fc34a1d444272a7b8c03b2a4eded4baf2e511c5495e"

#: The S. cerevisiae tRNA-Arg(CCU) sequence, as the wild-type row releases it (RNA).
WT_SEQUENCE = "GUUCCGUUGGCGUAAUGGUAACGCGUCUCCCUCCUAAGGAGAAGACUGCGGGUUCGAGUCCCGUACGGAACG"

GENE = "HSX1"


def _paper(
    value: Any, quote: str, page: str, *, note: str | None = None
) -> SourcedValue:
    """Bind a value to a verbatim quote in the sha256-pinned paper OCR."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the article PDF (torchcell-library mirror)",
            page=page,
        ),
    )


def _table(value: Any, quote: str, *, note: str | None = None) -> SourcedValue:
    """Bind a value to a verbatim legend row of the pinned Supplementary Table 1."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=TABLE_REL,
            citation_key=CITATION_KEY,
            sha256=TABLE_SHA256,
            method="openpyxl read of Sheet1 (raw mirror)",
            page="Supplementary Table 1, legend rows 2 to 4",
        ),
    )


_STRAIN_QUOTE = (
    "The HSX1 deletion strain was obtained by replacing the HSX1 gene with a "
    "nourseothricin resistance cassette in the haploid laboratory strain BY4742 (MATα "
    "his3Δ1 leu2Δ0 lys2Δ0 ura3Δ0 HSX1::natMX4) and later confirmed using colony PCR."
)
_PLASMID_QUOTE = (
    "cloned into a version of the yeast centromeric plasmid pRS413 (HIS3 marker)33 that "
    "contained the HSX1 gene flanked by 218 bp of upstream and 202\u00a0bp of downstream "
    "genomic sequences (pJD001)"
)
_CONDITION_QUOTE = (
    "Synthetic complete medium lacking histidine (SC-HIS) 1\u00a0M NaCl at "
    "$37^{\\circ}\\mathrm{C}$ was therefore used as the selective condition for the "
    "library selection experiment."
)
_DURATION_QUOTE = (
    "Cells were grown in selective conditions for \\~6.5 generations (\\~26.5 h)."
)
_REPLICATE_QUOTE = (
    "Each independent input library was divided into three different output libraries "
    "(six replicates in total)."
)

HOST_STRAIN = _paper("BY4742", _STRAIN_QUOTE, "Methods, 'Selection experiment'")
DELETION_CASSETTE = _paper(
    "natMX4",
    _STRAIN_QUOTE,
    "Methods, 'Selection experiment'",
    note="the genotype string writes 'HSX1::natMX4'; the sentence calls it a "
    "nourseothricin resistance cassette",
)
PLASMID = _paper("pJD001", _PLASMID_QUOTE, "Methods, 'Plasmid library construction'")
REPLICON_STATEMENT = _paper(
    "yeast centromeric plasmid pRS413 (HIS3 marker)",
    _PLASMID_QUOTE,
    "Methods, 'Plasmid library construction'",
    note="the HIS3 marker complements the host's his3Δ1 and is why the medium lacks "
    "histidine; it is stated here and is not a separate perturbation",
)
MEDIUM = _paper(
    "SC-HIS",
    _CONDITION_QUOTE,
    "Methods, 'Selection experiment'",
    note="the paper gives no recipe for SC-HIS; served as a histidine dropout of the "
    "shared media.SC object",
)
NACL_MOLAR = _paper(1.0, _CONDITION_QUOTE, "Methods, 'Selection experiment'")
TEMPERATURE_C = _paper(37.0, _CONDITION_QUOTE, "Methods, 'Selection experiment'")
DURATION_HOURS = _paper(26.5, _DURATION_QUOTE, "Methods, 'Competition assay'")
DURATION_GENERATIONS = _paper(6.5, _DURATION_QUOTE, "Methods, 'Competition assay'")
N_SAMPLES = _paper(
    6,
    _REPLICATE_QUOTE,
    "Methods, 'Competition assay'",
    note="two independent transformations (inputs), three selection cultures each; the "
    "released SE propagates over these six outputs ('propagated error from the n = 6 "
    "replicates', Extended Data Fig. 10)",
)
FITNESS_DEFINITION = _table(
    "ln(fitness) relative to the S. cerevisiae wild-type genotype",
    '# columns with "reads" in the headers correspond to raw input reads (after '
    "filtering, see Methods); fitness=ln(fitness) values relative to the S. Cerevisiae "
    "WT genotype, SE=standard error of the fitness estimate",
)
UNCERTAINTY_TYPE = _table(
    UncertaintyType.standard_error.value,
    '# columns with "reads" in the headers correspond to raw input reads (after '
    "filtering, see Methods); fitness=ln(fitness) values relative to the S. Cerevisiae "
    "WT genotype, SE=standard error of the fitness estimate",
)

UNITS = (
    "ln(n_g / n_wt): natural log of the number of generations genotype g grew during "
    "selection over the wild-type tRNA's, from input and output read counts of one "
    "pooled competition; 0 = wild type; the sequenced tag is the tRNA variant itself"
)

SC_HIS = dropout(
    SC,
    "L-histidine",
    name="SC-His (synthetic complete minus histidine; HIS3 plasmid selection)",
)
"""SC with histidine dropped (selects the HIS3-bearing pJD001)."""


def _aerobicity_gap() -> ProvenanceGap:
    """The typed absence of an oxygen regime for the selection cultures."""
    return ProvenanceGap(
        field="aerobicity",
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the article PDF (torchcell-library mirror)",
            page="Methods, 'Competition assay'",
        ),
        note="the competition is described as 500 ml cultures at 37 C; no shaking, "
        "vessel or oxygen regime is stated",
    )


def _placement_gap() -> ProvenanceGap:
    """The typed absence of a construct sequence for pJD001."""
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        looked_in=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the article PDF (torchcell-library mirror)",
            page="Methods, 'Plasmid library construction'",
        ),
        note="pJD001 is described (pRS413 carrying HSX1 with 218 bp upstream and 202 "
        "bp downstream) and no plasmid sequence or accession is released",
    )


# --------------------------------------------------------------------------- #
# The released table
# --------------------------------------------------------------------------- #
_SUBSTITUTION_RE = re.compile(r"([ACGU])(\d+)([ACGU])")


def read_table(path: str | Path) -> pd.DataFrame:
    """The data rows of Supplementary Table 1, columns as released."""
    frame = pd.read_excel(
        path, sheet_name=TABLE_SHEET, header=TABLE_HEADER_ROW, engine="openpyxl"
    )
    if tuple(frame.columns) != TABLE_COLUMNS:
        raise ValueError(
            f"Supplementary Table 1 header is {tuple(frame.columns)}, expected "
            f"{TABLE_COLUMNS}"
        )
    return frame


def variant_of(cell: Any) -> str | None:
    """The row's ``id`` cell verbatim, or ``None`` for the blank wild-type cell."""
    if pd.isna(cell):
        return None
    return str(cell)


def apply_variant(variant: str | None) -> str:
    """The 72-nt sequence ``variant`` gives when applied to ``WT_SEQUENCE``.

    Each substitution is ``<wild-type base><1-based position><new base>``; a stated
    wild-type base that is not the one at that position raises.
    """
    bases = list(WT_SEQUENCE)
    if variant is None:
        return WT_SEQUENCE
    for token in variant.split(","):
        match = _SUBSTITUTION_RE.fullmatch(token)
        if match is None:
            raise ValueError(f"unreadable substitution {token!r} in {variant!r}")
        wild_type, position, new = match.group(1), int(match.group(2)), match.group(3)
        if bases[position - 1] != wild_type:
            raise ValueError(
                f"{token!r} names wild-type base {wild_type} at position {position}, "
                f"where the wild-type sequence has {bases[position - 1]}"
            )
        bases[position - 1] = new
    return "".join(bases)


def audit_rows(frame: pd.DataFrame) -> None:
    """Every row's ``seq`` and mutation columns say the same thing as its ``id``.

    This is what lets ``variant`` stand for the released ``seq``: the sequence is
    recomputed from the wild-type row and ``id`` and must equal ``seq`` in all rows.
    Nothing is dropped here; a disagreement stops the build.
    """
    rows: list[Any] = list(frame.itertuples(index=False))
    for row in rows:
        variant = variant_of(row.id)
        if apply_variant(variant) != row.seq:
            raise ValueError(f"seq of row id={row.id!r} is not WT + its substitutions")
        tokens = [] if variant is None else variant.split(",")
        stated = (str(row.pos_vars), row.ntd_vars, row.ntd_wt)
        expected = ("0", "-", "-")
        if variant is not None:
            expected = (
                ",".join(t[1:-1] for t in tokens),
                ",".join(t[-1] for t in tokens),
                ",".join(t[0] for t in tokens),
            )
        if stated != expected or int(row.num_vars) != len(tokens):
            raise ValueError(
                f"mutation columns of row id={row.id!r} disagree with id: "
                f"num_vars={row.num_vars}, pos/ntd/wt={stated}"
            )


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirror and build tree live under it)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/domingoPairwiseHigherorderGenetic2018``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def load_manifest(data_root: str | None = None) -> dict[str, str]:
    """``{mirror path: recorded sha256}`` from the raw mirror's ``manifest.json``.

    The manifest is read as JSON for the one thing the loader checks, each file's
    recorded digest: the onboarding pipeline's retrieval record carries its command
    beside the fields ``torchcell.literature.manifest.Manifest`` models, so that model
    refuses the file as written.
    """
    path = raw_mirror_dir(data_root) / "manifest.json"
    files = json.loads(path.read_text())["files"]
    return {record["path"]: record["sha256"] for record in files}


def manifest_sha256(manifest: dict[str, str], relpath: str) -> str:
    """The recorded sha256 of one mirror file."""
    if relpath not in manifest:
        raise KeyError(f"{relpath} is not in the raw-mirror manifest")
    return manifest[relpath]


class DropLog(BaseModel):
    """The build's retention accounting (no rule drops a Domingo record)."""

    dataset: str
    source_records: int
    kept_records: int
    dropped_records: int
    rules: list[dict[str, Any]]


def host_deletion() -> ReleasedIdentifierPerturbation:
    """The ``HSX1::natMX4`` deletion every strain of the library carries."""
    return ReleasedIdentifierPerturbation(
        systematic_gene_name=GENE,
        gene_namespace=SGD_S288C_NAMESPACE,
        perturbed_gene_name=GENE,
        identifier_kind="gene name, as the Methods write it",
        released_kind=ReleasedKind.deletion,
        cassette=DELETION_CASSETTE.value,
        strain_id=HOST_STRAIN.value,
    )


def plasmid_allele(variant: str | None) -> GeneAdditionPerturbation:
    """The pJD001 copy of HSX1 carrying ``variant`` (``None`` = the wild-type tRNA)."""
    return GeneAdditionPerturbation(
        systematic_gene_name=GENE,
        gene_namespace=SGD_S288C_NAMESPACE,
        perturbed_gene_name=GENE,
        source_organism="Saccharomyces cerevisiae",
        is_heterologous=False,
        localization=Localization.episomal_replicon,
        replicon_statement=REPLICON_STATEMENT.value,
        construct_name=PLASMID.value,
        placement=None,
        variant=variant,
        provenance_gaps=[_placement_gap()],
    )


def environment() -> Environment:
    """SC-His with 1 M NaCl at 37 C for 26.5 h (6.5 generations)."""
    return Environment(
        media=SC_HIS,
        temperature=Temperature(value=TEMPERATURE_C.value),
        perturbations=[
            SmallMoleculePerturbation(
                compound=resolved_compound("sodium chloride"),
                concentration=Concentration(
                    value=NACL_MOLAR.value, unit=ConcentrationUnit.molar
                ),
            )
        ],
        aerobicity=None,
        duration_hours=DURATION_HOURS.value,
        duration_generations=DURATION_GENERATIONS.value,
        provenance_gaps=[_aerobicity_gap()],
    )


def phenotype(fitness: float, standard_error: float) -> EnvironmentResponsePhenotype:
    """One row's released ``fitness`` and ``SE``."""
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.relative_fitness,
        assay_type=AssayType.pooled_competitive_growth_barcode,
        environment_response=fitness,
        environment_response_uncertainty=standard_error,
        environment_response_uncertainty_type=UncertaintyType(UNCERTAINTY_TYPE.value),
        n_samples=N_SAMPLES.value,
        sample_unit=SampleUnit.biological_replicate,
        units=UNITS,
    )


@register_dataset
class TrnaFitnessDomingo2018Dataset(ExperimentDataset):
    """Domingo 2018 tRNA-Arg(CCU) fitness landscape (4,176 genotypes, one condition)."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/trna_fitness_domingo2018",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; every genotype is stored under the names the release gives."""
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
        """Supplementary Table 1."""
        return [TABLE_FILENAME]

    def download(self) -> None:
        """Link Supplementary Table 1 into ``raw/`` after verifying it against its pin.

        ``TABLE_SHA256`` is the pin; the manifest is the retrieval record and must
        carry the same digest, else ``ManifestPinMismatchError`` names both.
        """
        data_root = _data_root()
        manifest = load_manifest(data_root)
        os.makedirs(self.raw_dir, exist_ok=True)
        check_manifest_pin(
            TABLE_REL, manifest_sha256(manifest, TABLE_REL), TABLE_SHA256
        )
        src = raw_mirror_dir(data_root) / TABLE_REL
        if not src.exists():
            raise RuntimeError(f"required raw artifact missing from mirror: {src}")
        link_verified(src, osp.join(self.raw_dir, TABLE_FILENAME), TABLE_SHA256)
        log.info("Domingo 2018 table linked into %s (sha256 verified)", self.raw_dir)

    def _reference(
        self, env: Environment, wild_type_se: float
    ) -> EnvironmentResponseExperimentReference:
        """The wild-type tRNA on pJD001: the 0 every ``fitness`` value is relative to."""
        return EnvironmentResponseExperimentReference(
            dataset_name=self.name,
            genome_reference=ReferenceGenome(
                species="Saccharomyces cerevisiae",
                strain=HOST_STRAIN.value,
                assembly_set=SGD_S288C_R64,
                assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
            ),
            environment_reference=env.model_copy(),
            phenotype_reference=phenotype(0.0, wild_type_se),
        )

    @post_process
    def process(self) -> None:
        """Build one record per row of Supplementary Table 1; write the LMDB."""
        verify_raw_files(self.raw_dir, {TABLE_FILENAME: TABLE_SHA256})
        frame = read_table(osp.join(self.raw_dir, TABLE_FILENAME))
        audit_rows(frame)
        wild_type = frame[frame["id"].isna()]
        if len(wild_type) != 1 or wild_type["seq"].iloc[0] != WT_SEQUENCE:
            raise ValueError(
                "Supplementary Table 1 must carry exactly one wild-type row (blank "
                f"id) with the pinned wild-type sequence, found {len(wild_type)}"
            )
        publication = Publication(
            pubmed_id=PMID,
            pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{PMID}/",
            doi=DOI,
            doi_url=f"https://doi.org/{DOI}",
        )
        env = environment()
        reference = self._reference(env, float(wild_type["SE"].iloc[0]))

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        lmdb_env, interned_env = self._open_write_lmdb(
            osp.join(self.processed_dir, "lmdb")
        )
        idx = 0
        with lmdb_env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            rows: list[Any] = list(frame.itertuples(index=False))
            for row in tqdm(rows, desc="domingo2018"):
                experiment = EnvironmentResponseExperiment(
                    dataset_name=self.name,
                    genotype=Genotype(
                        perturbations=[
                            host_deletion(),
                            plasmid_allele(variant_of(row.id)),
                        ]
                    ),
                    environment=env,
                    phenotype=phenotype(float(row.fitness), float(row.SE)),
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, reference, publication, itxn),
                )
                idx += 1
        lmdb_env.close()
        interned_env.close()

        drop_log = DropLog(
            dataset=self.name,
            source_records=len(frame),
            kept_records=idx,
            dropped_records=len(frame) - idx,
            rules=[
                {
                    "rule": "none",
                    "scope": "row",
                    "description": (
                        "no retention rule removes a Domingo record: every data row "
                        "of Supplementary Table 1 is stored, the wild-type row "
                        "included, under the gene name and substitution string the "
                        "release gives"
                    ),
                    "n_records": 0,
                    "items": [],
                }
            ],
        )
        with open(osp.join(self.preprocess_dir, "dropped_records.json"), "w") as handle:
            handle.write(drop_log.model_dump_json(indent=2))
        log.info("Wrote %d Domingo 2018 tRNA fitness records to LMDB", idx)

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


def main() -> None:
    """Build/load the dataset for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    root = osp.join(data_root, "data/torchcell/trna_fitness_domingo2018")
    dataset = TrnaFitnessDomingo2018Dataset(root=root)
    print(f"len = {len(dataset)}")
    print(json.dumps(dataset[0]["experiment"], indent=2, default=str)[:3000])


if __name__ == "__main__":
    main()
