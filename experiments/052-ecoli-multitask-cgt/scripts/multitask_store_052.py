# experiments/052-ecoli-multitask-cgt/scripts/multitask_store_052.py
# [[experiments.052-ecoli-multitask-cgt.scripts.multitask_store_052]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/052-ecoli-multitask-cgt/scripts/multitask_store_052
"""Build the experiment 052 training table: nine label blocks on one MG1655 gene axis.

THE SAMPLE UNIT IS A GENE, not a record. One cell per strain: every record of a block
that names exactly one gene is resolved to an MG1655 protein-coding token and the
replicate records of the same gene are averaged to one label, with the replicate count
kept. A block that measured the same feature in several media or screens does NOT average
across them: every distinct condition gets its own column, named ``feature|condition``, so
nothing is pooled over unlike conditions (Wang 2018 has five screens, Baba 2006 yield has
three medium-time arms).

The nine blocks are read from the DEV stores under ``$DATA_ROOT/data/torchcell/``, not
from the graph, and each block's accounting is compared against
``results/query_census_052.json``, which was written from the served graph. The two agree
by construction only after three named reasons are subtracted, so the comparison is
reported with both numbers rather than asserted:

1. The census counts a record as single-gene before resolution; a record whose stored
   name does not resolve (a retired BW25113 locus, a name with no one-to-one ECK pair) is
   still in the census's ``single_gene_records``.
2. A resolved gene that is not one of the 4,290 protein-coding tokens is set aside here.
   The census reports that number as ``genes_that_are_tokens``, which is what the store's
   gene count is compared against.
3. The census ran the query, so multi-perturbation records never reached it; the dev
   store holds them and this script excludes and counts them itself.

Written to ``$DATA_ROOT/data/torchcell/experiments/052-ecoli-multitask-cgt/store/``:

``multitask_store_052.npz``  ``genes`` (b-numbers, the row axis), ``token_index`` (the row
                             of each gene in the 4,290-token cell graph), and per block
                             ``y__<slug>`` float32 ``(n_genes, width)`` with NaN for
                             unmeasured, ``cols__<slug>`` the column names, and
                             ``nrep__<slug>`` int8 the records averaged into each entry.
                             ``*__target`` is the three-column view of the Rapp metabolome
                             the campaign predicts.

and the build record to ``results/multitask_store_052.json``.

Run from the repo root:
    python experiments/052-ecoli-multitask-cgt/scripts/multitask_store_052.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import os.path as osp
import sys
import time
from collections import Counter
from typing import Any

import numpy as np
from dotenv import load_dotenv
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

load_dotenv()

from torchcell.datasets.ecoli.baba2006 import (  # noqa: E402
    GeneEssentialityBaba2006Dataset,
)
from torchcell.datasets.ecoli.baba2006_growth import (  # noqa: E402
    GrowthYieldBaba2006Dataset,
)
from torchcell.datasets.ecoli.campos2018 import (  # noqa: E402
    GrowthRateCampos2018Dataset,
    MorphologyCampos2018Dataset,
)
from torchcell.datasets.ecoli.fuhrer2017 import (
    MetabolomeFuhrer2017Dataset,  # noqa: E402
)
from torchcell.datasets.ecoli.rapp2026 import MetabolomeRapp2026Dataset  # noqa: E402
from torchcell.datasets.ecoli.rapp2026_platforms import (  # noqa: E402
    GrowthAucRapp2026Dataset,
    TargetedMetabolomeRapp2026Dataset,
)
from torchcell.datasets.ecoli.wang2018 import (  # noqa: E402
    CrispriGeneFitnessWang2018Dataset,
)
from torchcell.metabolism.ecoli_gem import load_ecoli_gem  # noqa: E402

HERE = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(
    0,
    osp.join(
        osp.dirname(osp.dirname(HERE)), "051-ecoli-cgt-metabolic-module", "scripts"
    ),
)

from ecoli_cgt_data import EMBEDDING_NAMES, load_embedding  # noqa: E402
from query_census_052 import CODES, GeneResolver  # noqa: E402

from generate_052_cql import BLOCKS, SERVED_COUNTS, SHORT_NAMES  # noqa: E402  isort:skip

EXPERIMENT = "052-ecoli-multitask-cgt"
DATA_ROOT = os.environ["DATA_ROOT"]
RESULTS = osp.join(HERE, "..", "results")
STORES = osp.join(DATA_ROOT, "data", "torchcell")
STORE_DIR = osp.join(DATA_ROOT, "data", "torchcell", "experiments", EXPERIMENT, "store")
STORE_NAME = "multitask_store_052.npz"

#: Dev store slug and loader class of each block, in block order.
STORE_SLUGS: dict[str, str] = {
    "MetabolomeRapp2026Dataset": "metabolome_rapp2026",
    "GrowthAucRapp2026Dataset": "growth_auc_rapp2026",
    "TargetedMetabolomeRapp2026Dataset": "targeted_metabolome_rapp2026",
    "CrispriGeneFitnessWang2018Dataset": "crispri_gene_fitness_wang2018",
    "MetabolomeFuhrer2017Dataset": "metabolome_fuhrer2017",
    "GrowthRateCampos2018Dataset": "ecoli_growth_rate_campos2018",
    "MorphologyCampos2018Dataset": "ecoli_morphology_campos2018",
    "GrowthYieldBaba2006Dataset": "growth_yield_baba2006",
    "GeneEssentialityBaba2006Dataset": "gene_essentiality_baba2006",
}
LOADERS: dict[str, Any] = {
    "MetabolomeRapp2026Dataset": MetabolomeRapp2026Dataset,
    "GrowthAucRapp2026Dataset": GrowthAucRapp2026Dataset,
    "TargetedMetabolomeRapp2026Dataset": TargetedMetabolomeRapp2026Dataset,
    "CrispriGeneFitnessWang2018Dataset": CrispriGeneFitnessWang2018Dataset,
    "MetabolomeFuhrer2017Dataset": MetabolomeFuhrer2017Dataset,
    "GrowthRateCampos2018Dataset": GrowthRateCampos2018Dataset,
    "MorphologyCampos2018Dataset": MorphologyCampos2018Dataset,
    "GrowthYieldBaba2006Dataset": GrowthYieldBaba2006Dataset,
    "GeneEssentialityBaba2006Dataset": GeneEssentialityBaba2006Dataset,
}

#: The one condition of a block that measured one condition, pinned by the medium name
#: the dev store carries. A record whose medium name is not this stops the build.
ONE_CONDITION: dict[str, tuple[str, str]] = {
    "MetabolomeRapp2026Dataset": ("rapp_m9_glucose", "M9 glucose (Rapp 2026)"),
    "GrowthAucRapp2026Dataset": ("rapp_m9_glucose", "M9 glucose (Rapp 2026)"),
    "TargetedMetabolomeRapp2026Dataset": ("rapp_m9_glucose", "M9 glucose (Rapp 2026)"),
    "MetabolomeFuhrer2017Dataset": (
        "fuhrer_m9_glucose_casein",
        "glucose M9 minimal medium with casein hydrolysate (Fuhrer 2017",
    ),
    "GrowthRateCampos2018Dataset": (
        "campos_m9_casamino_glucose",
        "M9 with 0.1% (w/v) casamino acids and 0.2% (w/v) glucose (Campos 2018)",
    ),
    "MorphologyCampos2018Dataset": (
        "campos_m9_casamino_glucose",
        "M9 with 0.1% (w/v) casamino acids and 0.2% (w/v) glucose (Campos 2018)",
    ),
    "GeneEssentialityBaba2006Dataset": (
        "baba_lb_lennox_agar",
        "LB agar, Lennox amounts",
    ),
}

#: Wang 2018 screened five conditions whose stored media text does not separate three of
#: them (the three glucose MOPS arms carry the same medium name and differ in the added
#: agent), so the condition is taken from the phenotype's own ``screen_id``, which names
#: the screen. Measured 2026-12-29 over all 20,158 dev-store records: essentiality 4,142
#: in LB, the other four 4,004 each in MOPS.
WANG_CONDITIONS: dict[str, str] = {
    "essentiality": "lb_miller_essentiality",
    "auxotrophy": "mops_glucose_auxotrophy",
    "trp_biosynthesis": "mops_casamino_trp_biosynthesis",
    "furfural_tolerance": "mops_glucose_furfural",
    "isobutanol_tolerance": "mops_glucose_isobutanol",
}

#: Baba 2006 yield measured OD600 in three medium-time arms; the duration separates the
#: two MOPS readings, so the condition is (base medium, duration). Measured over all
#: 11,735 dev-store records: LB 22 h (3,912), MOPS 24 h (3,912), MOPS 48 h (3,911).
BABA_YIELD_CONDITIONS: dict[tuple[str, float], str] = {
    ("LB", 22.0): "baba_lb_lennox_22h",
    ("MOPS_MINIMAL", 24.0): "baba_mops_glucose_24h",
    ("MOPS_MINIMAL", 48.0): "baba_mops_glucose_48h",
}

#: The three features of the Rapp 2026 FI-MS metabolome the campaign predicts, in the
#: store's own feature keys, with the iML1515 metabolite the BiGG id maps to. Pantothenate
#: is the primary target; succinate and tyrosine are reported beside it.
TARGET_FEATURES: tuple[tuple[str, str, str], ...] = (
    ("pnto", "pntoR[M+H]+", "pnto__R_c"),
    ("succ", "succ[M-H]-", "succ_c"),
    ("tyr", "tyrL[M+H]+", "tyr__L_c"),
)
#: Name of the derived three-column view the trainer's target head reads.
TARGET_SLUG = "target"
#: Blocks whose label is binary, scored with BCE rather than standardized MSE.
BINARY_BLOCKS: tuple[str, ...] = ("baba_ess",)


class SetAside(BaseModel):
    """Records of one block that do not become label values, by reason."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    wild_type_zero_perturbations: int
    two_or_more_perturbations: int
    gene_unresolved: dict[str, int]
    gene_not_a_token: int

    @property
    def gene_level_total(self) -> int:
        """Single-gene records set aside for a gene reason (not for the clause)."""
        return sum(self.gene_unresolved.values()) + self.gene_not_a_token


class CensusComparison(BaseModel):
    """This block's counts against ``results/query_census_052.json``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    census_served: int
    store_records_read: int
    census_single_gene_records: int
    store_single_gene_records: int
    single_gene_records_agree: bool
    census_genes_resolved: int
    census_genes_that_are_tokens: int
    store_genes: int
    genes_agree: bool
    explanation: str


class BlockRecord(BaseModel):
    """Everything the build knows about one label block."""

    model_config = ConfigDict(extra="forbid")

    dataset: str
    slug: str
    layer: str
    short_name: str
    label_name: str
    is_binary: bool
    records_read: int
    records_kept: int
    set_aside: SetAside
    genes: int
    width: int
    conditions: list[str]
    columns_per_condition: dict[str, int]
    values_measured: int
    nan_share_full_matrix: float
    nan_share_block_genes: float
    replicate_count_histogram: dict[str, int] = Field(
        description="Records averaged into one (gene, column) entry -> how many entries."
    )
    nonbinary_genes: int = Field(
        default=0,
        description=(
            "Binary block only: genes whose records disagree, so the mean is neither 0 "
            "nor 1. The mean is stored (BCE reads a soft target) and the gene is left "
            "out of AUROC and average precision, which need a 0/1 label."
        ),
    )
    nonbinary_examples: list[str] = Field(default_factory=list)
    census: CensusComparison


class TargetView(BaseModel):
    """The three-column target view carved out of the Rapp 2026 metabolome block."""

    model_config = ConfigDict(extra="forbid")

    slug: str
    source_block: str
    columns: list[str]
    features: dict[str, str]
    bigg_ids: dict[str, str]
    iml1515_metabolite_ids: dict[str, str]
    iml1515_metabolite_indices: dict[str, int]
    genes_with_any_target: int
    nan_share: float
    note: str


class StoreRecord(BaseModel):
    """The build record the trainer, the baselines and the report read."""

    model_config = ConfigDict(extra="forbid")

    experiment: str
    built_at: str
    host: str
    seconds: float
    store_path: str
    store_sha256: str
    embeddings: list[str]
    gene_tokens: int
    genes: int
    genes_in_iml1515: int
    blocks: list[BlockRecord]
    target: TargetView
    growth_auc_reference_fitness: float
    dead_threshold: float
    dead_base_rate_all_genes: float
    aggregation_rule: str
    condition_rule: str


class MultitaskStore:
    """The written table, read back: the gene axis and one matrix per block."""

    def __init__(self, path: str, record: dict[str, Any]) -> None:
        """Hold the npz arrays and the build record they were written with."""
        self.path = path
        self.record = record
        with np.load(path, allow_pickle=True) as handle:
            self.genes: list[str] = [str(g) for g in handle["genes"]]
            self.token_index: NDArray[np.int64] = handle["token_index"].astype(np.int64)
            self.y: dict[str, NDArray[np.float32]] = {}
            self.columns: dict[str, list[str]] = {}
            self.nrep: dict[str, NDArray[np.int8]] = {}
            for key in handle.files:
                if key.startswith("y__"):
                    slug = key[3:]
                    self.y[slug] = handle[key]
                    self.columns[slug] = [str(c) for c in handle[f"cols__{slug}"]]
                    self.nrep[slug] = handle[f"nrep__{slug}"]
        self.gene_row = {gene: i for i, gene in enumerate(self.genes)}

    @property
    def digest(self) -> dict[str, Any]:
        """The identity of this store, for a run record."""
        return {
            "path": self.path,
            "sha256": self.record["store_sha256"],
            "built_at": self.record["built_at"],
            "genes": len(self.genes),
            "blocks": {slug: len(cols) for slug, cols in sorted(self.columns.items())},
        }

    def measured(self, slug: str) -> NDArray[np.bool_]:
        """Genes with at least one measured value in one block."""
        return ~np.isnan(self.y[slug]).all(axis=1)


def load_store(path: str | None = None) -> MultitaskStore:
    """Read the built table and its record."""
    path = path or osp.join(STORE_DIR, STORE_NAME)
    record = json.load(open(osp.join(RESULTS, "multitask_store_052.json")))
    if osp.abspath(record["store_path"]) != osp.abspath(path):
        raise ValueError(
            f"the build record was written for {record['store_path']}, not {path}"
        )
    return MultitaskStore(path, record)


class Accumulator:
    """Per-(gene, column) running sum and record count, with columns added as seen."""

    def __init__(self, n_rows: int) -> None:
        """Start with no columns; ``ensure`` grows the matrices."""
        self.n_rows = n_rows
        self.index: dict[str, int] = {}
        self.columns: list[str] = []
        self.total: NDArray[np.float64] = np.zeros((n_rows, 0), dtype=np.float64)
        self.count: NDArray[np.int32] = np.zeros((n_rows, 0), dtype=np.int32)

    def ensure(self, names: list[str]) -> None:
        """Add any of ``names`` that has no column yet, in the order given."""
        new = [name for name in names if name not in self.index]
        if not new:
            return
        for name in new:
            self.index[name] = len(self.columns)
            self.columns.append(name)
        self.total = np.concatenate(
            [self.total, np.zeros((self.n_rows, len(new)), dtype=np.float64)], axis=1
        )
        self.count = np.concatenate(
            [self.count, np.zeros((self.n_rows, len(new)), dtype=np.int32)], axis=1
        )

    def add(self, row: int, names: list[str], values: list[float]) -> None:
        """Add one record's values to the running sum of its gene's row."""
        self.ensure(names)
        columns = [self.index[name] for name in names]
        self.total[row, columns] += values
        self.count[row, columns] += 1


def slug_of(dataset: str) -> str:
    """The block's short code, the same one the census uses."""
    return CODES[dataset]


def medium_name(experiment: dict[str, Any]) -> str:
    """The stored medium name of one record."""
    return str(experiment["environment"]["media"]["name"])


def condition(dataset: str, experiment: dict[str, Any]) -> str:
    """The condition column group of one record, from measured record fields only."""
    if dataset in ONE_CONDITION:
        name, prefix = ONE_CONDITION[dataset]
        found = medium_name(experiment)
        if not found.startswith(prefix):
            raise ValueError(
                f"{dataset}: medium {found!r} does not start with the pinned {prefix!r}; "
                "the block measured a condition this script does not know"
            )
        return name
    if dataset == "CrispriGeneFitnessWang2018Dataset":
        screen = str(experiment["phenotype"]["screen_id"])
        if screen not in WANG_CONDITIONS:
            raise ValueError(f"Wang 2018 screen {screen!r} is not in WANG_CONDITIONS")
        return WANG_CONDITIONS[screen]
    if dataset == "GrowthYieldBaba2006Dataset":
        environment = experiment["environment"]
        key = (
            str(environment["media"]["base_medium"]),
            float(environment["duration_hours"]),
        )
        if key not in BABA_YIELD_CONDITIONS:
            raise ValueError(
                f"Baba 2006 yield arm {key} is not in BABA_YIELD_CONDITIONS"
            )
        return BABA_YIELD_CONDITIONS[key]
    raise ValueError(f"no condition rule for {dataset}")


def label_values(
    experiment: dict[str, Any], suffix: str
) -> tuple[list[str], list[float]]:
    """One record's ``feature|condition`` column names and float values."""
    phenotype = experiment["phenotype"]
    name = str(phenotype["label_name"])
    value = phenotype[name]
    if isinstance(value, dict):
        features = sorted(value)
        return (
            [f"{feature}|{suffix}" for feature in features],
            [float(value[feature]) for feature in features],
        )
    return [f"{name}|{suffix}"], [float(value)]


def read_block(
    dataset: str, token_index: dict[str, int], resolver: GeneResolver
) -> tuple[Accumulator, SetAside, int, int, Counter[str]]:
    """Read every record of one dev store into a per-gene accumulator."""
    loader = LOADERS[dataset](root=osp.join(STORES, STORE_SLUGS[dataset]))
    accumulator = Accumulator(len(token_index))
    wild_type = 0
    multi = 0
    unresolved: Counter[str] = Counter()
    not_token = 0
    kept = 0
    conditions: Counter[str] = Counter()
    for index in range(len(loader)):
        experiment = loader[index]["experiment"]
        perturbations = experiment["genotype"]["perturbations"]
        if not perturbations:
            wild_type += 1
            continue
        if len(perturbations) > 1:
            multi += 1
            continue
        perturbation = perturbations[0]
        found = resolver.resolve(
            str(perturbation["systematic_gene_name"]),
            str(perturbation["gene_namespace"]),
        )
        if found.b_number is None:
            unresolved[str(found.reason)] += 1
            continue
        row = token_index.get(found.b_number)
        if row is None:
            not_token += 1
            continue
        suffix = condition(dataset, experiment)
        conditions[suffix] += 1
        names, values = label_values(experiment, suffix)
        accumulator.add(row, names, values)
        kept += 1
    set_aside = SetAside(
        wild_type_zero_perturbations=wild_type,
        two_or_more_perturbations=multi,
        gene_unresolved=dict(sorted(unresolved.items())),
        gene_not_a_token=not_token,
    )
    return accumulator, set_aside, len(loader), kept, conditions


def census_block(census: dict[str, Any], dataset: str) -> dict[str, Any]:
    """The census entry of one block."""
    for block in census["datasets"]:
        if block["dataset"] == dataset:
            return block
    raise KeyError(f"{dataset} is not in the census")


def sha256_of(path: str) -> str:
    """The sha256 of a written file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    """Read the nine dev stores, write the table and the build record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", nargs="+", default=list(EMBEDDING_NAMES))
    args = parser.parse_args()
    started = time.time()

    embeddings = {name: load_embedding(name) for name in args.embeddings}
    token_lists = {tuple(e["genes"]) for e in embeddings.values()}
    if len(token_lists) != 1:
        raise ValueError("the embeddings do not cover one common, ordered gene list")
    tokens = sorted(token_lists.pop())
    token_index = {gene: i for i, gene in enumerate(tokens)}
    resolver = GeneResolver()
    census = json.load(open(osp.join(RESULTS, "query_census_052.json")))

    accumulators: dict[str, Accumulator] = {}
    records: list[BlockRecord] = []
    raw: dict[str, dict[str, Any]] = {}
    for dataset, layer, _, _ in BLOCKS:
        slug = slug_of(dataset)
        accumulator, set_aside, n_read, kept, conditions = read_block(
            dataset, token_index, resolver
        )
        accumulators[slug] = accumulator
        raw[slug] = {
            "dataset": dataset,
            "layer": layer,
            "set_aside": set_aside,
            "records_read": n_read,
            "records_kept": kept,
            "conditions": conditions,
        }
        print(
            f"{slug:<11} read {n_read:>6} kept {kept:>6} "
            f"columns {len(accumulator.columns):>5} "
            f"genes {int((accumulator.count > 0).any(axis=1).sum()):>5}",
            flush=True,
        )

    present = np.zeros(len(tokens), dtype=bool)
    for accumulator in accumulators.values():
        present |= (accumulator.count > 0).any(axis=1)
    rows = np.flatnonzero(present)
    genes = [tokens[i] for i in rows]

    gem = load_ecoli_gem()
    gem_genes = set(gem.gene_set)
    met_index = {m.id: i for i, m in enumerate(gem.model.metabolites)}

    payload: dict[str, NDArray[Any]] = {
        "genes": np.asarray(genes, dtype=object),
        "token_index": rows.astype(np.int64),
    }
    for dataset, _, _, _ in BLOCKS:
        slug = slug_of(dataset)
        accumulator = accumulators[slug]
        order = np.argsort(np.asarray(accumulator.columns, dtype=object), kind="stable")
        columns = [accumulator.columns[i] for i in order]
        count = accumulator.count[np.ix_(rows, order)]
        total = accumulator.total[np.ix_(rows, order)]
        y = np.full(count.shape, np.nan, dtype=np.float32)
        measured = count > 0
        y[measured] = (total[measured] / count[measured]).astype(np.float32)
        payload[f"y__{slug}"] = y
        payload[f"cols__{slug}"] = np.asarray(columns, dtype=object)
        payload[f"nrep__{slug}"] = np.clip(count, 0, 127).astype(np.int8)

        block_genes = int(measured.any(axis=1).sum())
        info = raw[slug]
        entry = census_block(census, info["dataset"])
        set_aside = info["set_aside"]
        store_single = info["records_kept"] + set_aside.gene_level_total
        histogram = Counter(int(c) for c in count[measured].reshape(-1))
        odd = (
            np.flatnonzero(measured[:, 0] & (y[:, 0] != 0.0) & (y[:, 0] != 1.0))
            if slug in BINARY_BLOCKS
            else np.asarray([], dtype=np.int64)
        )
        per_condition: Counter[str] = Counter()
        for column in columns:
            per_condition[column.split("|", 1)[1]] += 1
        records.append(
            BlockRecord(
                dataset=info["dataset"],
                slug=slug,
                layer=info["layer"],
                short_name=SHORT_NAMES[info["dataset"]],
                label_name=columns[0].split("|", 1)[0] if len(columns) == 1 else "",
                is_binary=slug in BINARY_BLOCKS,
                records_read=info["records_read"],
                records_kept=info["records_kept"],
                set_aside=set_aside,
                genes=block_genes,
                width=len(columns),
                conditions=sorted(per_condition),
                columns_per_condition=dict(sorted(per_condition.items())),
                values_measured=int(measured.sum()),
                nan_share_full_matrix=float(1.0 - measured.mean()),
                nan_share_block_genes=float(
                    1.0 - measured[measured.any(axis=1)].mean()
                ),
                replicate_count_histogram={
                    str(k): v for k, v in sorted(histogram.items())
                },
                nonbinary_genes=int(odd.size),
                nonbinary_examples=[genes[i] for i in odd],
                census=CensusComparison(
                    census_served=SERVED_COUNTS[info["dataset"]],
                    store_records_read=info["records_read"],
                    census_single_gene_records=entry["single_gene_records"],
                    store_single_gene_records=store_single,
                    single_gene_records_agree=store_single
                    == entry["single_gene_records"],
                    census_genes_resolved=entry["distinct_genes_resolved"],
                    census_genes_that_are_tokens=entry["genes_that_are_tokens"],
                    store_genes=block_genes,
                    genes_agree=block_genes == entry["genes_that_are_tokens"],
                    explanation=(
                        "store single-gene records = records kept + records whose gene "
                        "did not resolve + records whose gene is not a token; store "
                        "genes are compared against the census's genes_that_are_tokens, "
                        "because a token is a protein-coding locus and the census "
                        "resolves to loci"
                    ),
                ),
            )
        )

    rapp = payload["cols__rapp_met"].tolist()
    target_columns = [
        f"{feature}|{ONE_CONDITION['MetabolomeRapp2026Dataset'][0]}"
        for _, feature, _ in TARGET_FEATURES
    ]
    missing = [c for c in target_columns if c not in rapp]
    if missing:
        raise ValueError(f"the Rapp metabolome block has no column {missing}")
    picked = [rapp.index(c) for c in target_columns]
    y_target = payload["y__rapp_met"][:, picked]
    payload["y__target"] = y_target
    payload["cols__target"] = np.asarray(target_columns, dtype=object)
    payload["nrep__target"] = payload["nrep__rapp_met"][:, picked]

    bigg = MetabolomeRapp2026Dataset(
        root=osp.join(STORES, STORE_SLUGS["MetabolomeRapp2026Dataset"])
    )[0]["experiment"]["phenotype"]["target_metabolite_ids"]
    growth = GrowthAucRapp2026Dataset(
        root=osp.join(STORES, STORE_SLUGS["GrowthAucRapp2026Dataset"])
    )
    reference_fitness = float(growth[0]["reference"]["phenotype_reference"]["fitness"])
    auc = payload["y__rapp_auc"].reshape(-1)
    auc = auc[~np.isnan(auc)]

    os.makedirs(STORE_DIR, exist_ok=True)
    store_path = osp.join(STORE_DIR, STORE_NAME)
    np.savez(store_path, **payload)

    record = StoreRecord(
        experiment=EXPERIMENT,
        built_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        host=os.uname().nodename,
        seconds=round(time.time() - started, 1),
        store_path=store_path,
        store_sha256=sha256_of(store_path),
        embeddings=list(args.embeddings),
        gene_tokens=len(tokens),
        genes=len(genes),
        genes_in_iml1515=len(set(genes) & gem_genes),
        blocks=records,
        target=TargetView(
            slug=TARGET_SLUG,
            source_block="rapp_met",
            columns=target_columns,
            features={name: feature for name, feature, _ in TARGET_FEATURES},
            bigg_ids={name: str(bigg[feature]) for name, feature, _ in TARGET_FEATURES},
            iml1515_metabolite_ids={
                name: metabolite for name, _, metabolite in TARGET_FEATURES
            },
            iml1515_metabolite_indices={
                name: met_index[metabolite] for name, _, metabolite in TARGET_FEATURES
            },
            genes_with_any_target=int((~np.isnan(y_target)).any(axis=1).sum()),
            nan_share=float(np.isnan(y_target).mean()),
            note=(
                "the three target columns are ALSO columns of the rapp_met block, so an "
                "arm that trains rapp_met trains them twice, once through the target "
                "head and once through the metabolome head"
            ),
        ),
        growth_auc_reference_fitness=reference_fitness,
        dead_threshold=0.5 * reference_fitness,
        dead_base_rate_all_genes=float((auc < 0.5 * reference_fitness).mean()),
        aggregation_rule=(
            "one row per gene; replicate records of the same gene and condition are "
            "averaged to the mean label and their count is kept in nrep__<slug>; no "
            "average is taken across conditions, each of which has its own columns"
        ),
        condition_rule=(
            "feature|condition; the condition is the pinned medium of a single-condition "
            "block, the phenotype's screen category for Wang 2018, and (base medium, "
            "duration) for Baba 2006 yield"
        ),
    )
    out = osp.join(RESULTS, "multitask_store_052.json")
    with open(out, "w") as handle:
        handle.write(record.model_dump_json(indent=1))
    print(f"store -> {store_path} ({osp.getsize(store_path) / 1e6:.0f} MB)")
    print(f"record -> {osp.abspath(out)}")
    for block in record.blocks:
        print(
            f"{block.slug:<11} kept {block.records_kept:>6} genes {block.genes:>5} "
            f"width {block.width:>5} NaN {block.nan_share_full_matrix:5.3f} "
            f"census genes {'agree' if block.census.genes_agree else 'DIFFER'} "
            f"records {'agree' if block.census.single_gene_records_agree else 'DIFFER'}"
        )
    print(
        f"{record.genes} genes, {record.genes_in_iml1515} in iML1515, "
        f"{record.target.genes_with_any_target} with a target label"
    )


if __name__ == "__main__":
    main()
