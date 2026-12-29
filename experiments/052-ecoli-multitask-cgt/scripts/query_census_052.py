# experiments/052-ecoli-multitask-cgt/scripts/query_census_052.py
# [[experiments.052-ecoli-multitask-cgt.scripts.query_census_052]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/052-ecoli-multitask-cgt/scripts/query_census_052
"""Run the experiment 052 query read-only and census what it returns.

The query (``queries/ecoli_multitask_052.cql``, from ``generate_052_cql.py``) unions
nine served dataset blocks. This script runs it against the live read-only store in ONE
session with the partition markers stripped, deserializes every record with the schema
classes, resolves each perturbed gene to an MG1655 b-number, and writes the census the
report reads. Nothing is written to the graph and no container is started or stopped.

RESOLUTION IS BY THE PERTURBATION'S OWN ``gene_namespace``, not by the layer and not by
the reference genome. ``GrowthYieldBaba2006Dataset`` has a BW25113 ``genome_reference``
and stores b-numbers under ``ecoli_k12_mg1655_bnumber``, while its sibling
``GeneEssentialityBaba2006Dataset`` stores JW numbers under
``ecoli_k12_bw25113_locus_tag``, so a per-layer rule would mis-route half of one paper.
An MG1655 name resolves straight to a b-number; a
BW25113 name resolves to a ``BW25113_`` locus tag and then crosses to MG1655 through the
one-to-one ECK pairs of the two GenBank annotations
(``EcoliK12BW25113Genome.mg1655_eck_crosswalk``). Only ``CURRENT`` and ``RENAMED`` count
as resolved; every refusal is reported with its reason and never guessed.

THE RAW PULL IS ABOUT 10 GB AND IS STREAMED, NOT STORED. The Fuhrer block alone carries
7,534 ion values per record against a 456 KB reference, which is 8.4 GB of the total.
What is cached under ``$DATA_ROOT`` is the per-record DIGEST this census needs (dataset,
perturbation names and types, label name and width, medium, temperature) as JSONL, so
the result files can be rebuilt with ``--from-cache`` without touching the graph again.

Writes to ``results/``:

``query_census_052.json``      per dataset: served, returned, excluded by reason,
                               wild-type records, distinct genes, unresolved names with
                               reasons, perturbation types, label name and width, media,
                               temperature, records-per-gene distribution, and the
                               coverage of iML1515 and the 4,290 MG1655 gene tokens.
``cell_census_052.csv``        one row per gene: records in each of the nine label sets.
``label_set_overlap_052.csv``  the 9 x 9 gene-overlap matrix.

Run from the repo root, under slurm on GilaHyper (``gh_query_census_052.slurm``):
    python experiments/052-ecoli-multitask-cgt/scripts/query_census_052.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import os.path as osp
import re
import socket
import sys
import time
from collections import Counter, defaultdict
from typing import Any

from dotenv import load_dotenv
from neo4j import GraphDatabase
from pydantic import BaseModel, ConfigDict, Field

load_dotenv()

from torchcell.database.connection import neo4j_connection_settings  # noqa: E402
from torchcell.datamodels.interned_constant import (  # noqa: E402
    INTERNED_CONSTANT_NEO4J_LABEL,
    collect_pointers,
    resolve_pointers,
    verified_constant,
)
from torchcell.datamodels.schema import (  # noqa: E402
    EXPERIMENT_REFERENCE_TYPE_MAP,
    EXPERIMENT_TYPE_MAP,
)
from torchcell.graph.ecoli_graph import MG1655_ASSEMBLY_SET  # noqa: E402
from torchcell.metabolism.ecoli_gem import (  # noqa: E402
    ECOLI_GEM_IDS_NOT_IN_GENOME,
    load_ecoli_gem,
)
from torchcell.sequence.genome.ecoli.k12 import ECOLI_K12_BW25113  # noqa: E402
from torchcell.sequence.genome.standard import load_genome  # noqa: E402

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from generate_052_cql import (  # noqa: E402
    BLOCKS,
    KG_RELEASE,
    KG_VERSION,
    PERTURBATIONS_PER_GENOTYPE,
    QUERY_NAME,
    SERVED_COUNTS,
    SHORT_NAMES,
)

EXPERIMENT = "052-ecoli-multitask-cgt"
HERE = osp.dirname(osp.abspath(__file__))
RESULTS = osp.join(HERE, "..", "results")
DATABASE = "torchcell"
#: Bolt page size; the same the repo's query loader uses.
FETCH_SIZE = 1000
#: Short code of each block, for the overlap matrix columns and the cell census.
CODES: dict[str, str] = {
    "MetabolomeRapp2026Dataset": "rapp_met",
    "GrowthAucRapp2026Dataset": "rapp_auc",
    "TargetedMetabolomeRapp2026Dataset": "rapp_tgt",
    "CrispriGeneFitnessWang2018Dataset": "wang_fit",
    "MetabolomeFuhrer2017Dataset": "fuhr_met",
    "GrowthRateCampos2018Dataset": "camp_gr",
    "MorphologyCampos2018Dataset": "camp_morph",
    "GrowthYieldBaba2006Dataset": "baba_yield",
    "GeneEssentialityBaba2006Dataset": "baba_ess",
}
LAYER: dict[str, str] = {dataset: layer for dataset, layer, _, _ in BLOCKS}
#: The schema ``gene_namespace`` each K-12 strain's identifiers are stored under. The
#: namespace is what the RECORD carries (the served perturbation node also carries a
#: ``host_genome``, and the two agree), and it is what decides the resolution route.
MG1655_NAMESPACE = "ecoli_k12_mg1655_bnumber"
BW25113_NAMESPACE = "ecoli_k12_bw25113_locus_tag"
#: The FI-MS feature of the Rapp 2026 metabolome this experiment predicts, and its two
#: sibling targets, as the report's target column names them.
TARGET_FEATURES: tuple[str, ...] = ("succ[M-H]-",)


class GeneResolution(BaseModel):
    """What became of one stored gene identifier."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stored_name: str
    gene_namespace: str
    b_number: str | None
    route: str
    reason: str | None = None


class Excluded(BaseModel):
    """Records the clause left out of one block, by reason."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    two_or_more_gene_level_perturbations: int
    non_gene_level_perturbation: int
    by_perturbation_count: dict[str, int]


class DatasetCensus(BaseModel):
    """The census of one query block."""

    model_config = ConfigDict(extra="forbid")

    dataset: str
    layer: str
    short_name: str
    served: int
    returned: int
    single_gene_records: int
    wild_type_records: int
    excluded: Excluded
    perturbation_types: dict[str, int]
    gene_namespaces: dict[str, int]
    distinct_stored_names: int
    distinct_genes_resolved: int
    unresolved: list[GeneResolution]
    label_name: str
    label_width_min: int
    label_width_max: int
    label_width_mode: int
    media: list[str]
    temperature_celsius: list[float]
    strains: list[str]
    reference_assembly_sets: list[str]
    records_per_gene: dict[str, int] = Field(
        description="Records per gene, as a histogram of records -> number of genes."
    )
    genes_in_iml1515: int
    genes_that_are_tokens: int


class QueryCensus(BaseModel):
    """Everything the report reads about what the query returned."""

    model_config = ConfigDict(extra="forbid")

    experiment: str
    query: str
    kg_version: str
    kg_release: str
    neo4j_uri: str
    host: str
    ran_at: str
    query_seconds: float
    records_returned: int
    bytes_streamed: int
    datasets: list[DatasetCensus]
    genes_total: int
    genes_by_n_label_sets: dict[str, int]
    genes_by_layer: dict[str, int]
    iml1515_genes: int
    iml1515_gpr_ids_not_loci: list[str]
    iml1515_covered: int
    gene_tokens: int
    gene_tokens_covered: int
    target_features_present: dict[str, bool]
    label_names_by_dataset: dict[str, int] = Field(
        description="Distinct label names the whole block returned, per dataset."
    )


def single_session_query(text: str) -> str:
    """The query with every ``{partition}`` marker removed, for one session."""
    return re.sub(r"\s*\{partition\}", "", text)


class ConstantCache:
    """Interned constants fetched by id once, each verified against its own id."""

    def __init__(self, session: Any) -> None:
        """Hold the read session the fetches run in."""
        self.session = session
        self.store: dict[str, Any] = {}

    def need(self, blob: dict[str, Any]) -> None:
        """Fetch every pointer of ``blob`` that is not cached yet."""
        refs: set[str] = set()
        collect_pointers(blob, refs)
        missing = sorted(refs - self.store.keys())
        if not missing:
            return
        result = self.session.run(
            f"UNWIND $ids AS ref MATCH (n:{INTERNED_CONSTANT_NEO4J_LABEL} {{id: ref}}) "
            "RETURN ref, n.kind AS kind, n.serialized_data AS payload",
            ids=missing,
        )
        for record in result:
            self.store[record["ref"]] = verified_constant(
                record["ref"], record["kind"], record["payload"]
            )
        still = sorted(set(missing) - self.store.keys())
        if still:
            raise KeyError(f"{len(still)} interned constants are missing, {still[:3]}")


class GeneResolver:
    """Stored identifier plus namespace to an MG1655 b-number, with the route named."""

    def __init__(self) -> None:
        """Load both K-12 genomes and the ECK join between their annotations."""
        self.mg1655 = load_genome(MG1655_ASSEMBLY_SET)
        self.bw25113 = load_genome(ECOLI_K12_BW25113)
        crosswalk = self.bw25113.mg1655_eck_crosswalk()
        self.eck_pairs = {pair.bw25113: pair.mg1655 for pair in crosswalk.pairs}
        self.cache: dict[tuple[str, str], GeneResolution] = {}

    def resolve(self, stored_name: str, gene_namespace: str) -> GeneResolution:
        """Resolve one identifier, caching by ``(name, namespace)``."""
        key = (stored_name, gene_namespace)
        hit = self.cache.get(key)
        if hit is None:
            hit = self._resolve(stored_name, gene_namespace)
            self.cache[key] = hit
        return hit

    def _resolve(self, stored_name: str, gene_namespace: str) -> GeneResolution:
        """The resolution itself: one route per namespace, no fallback between them."""
        if gene_namespace == MG1655_NAMESPACE:
            found = self.mg1655.resolve_gene_name(stored_name)
            if not found.is_current_gene:
                return GeneResolution(
                    stored_name=stored_name,
                    gene_namespace=gene_namespace,
                    b_number=None,
                    route="mg1655_direct",
                    reason=f"mg1655_name_{found.status.value}",
                )
            return GeneResolution(
                stored_name=stored_name,
                gene_namespace=gene_namespace,
                b_number=found.systematic_name,
                route=f"mg1655_{found.status.value}",
            )
        if gene_namespace == BW25113_NAMESPACE:
            found = self.bw25113.resolve_gene_name(stored_name)
            if not found.is_current_gene:
                return GeneResolution(
                    stored_name=stored_name,
                    gene_namespace=gene_namespace,
                    b_number=None,
                    route="bw25113_then_eck",
                    reason=f"bw25113_name_{found.status.value}",
                )
            locus = found.systematic_name
            partner = self.eck_pairs.get(str(locus))
            if partner is None:
                return GeneResolution(
                    stored_name=stored_name,
                    gene_namespace=gene_namespace,
                    b_number=None,
                    route="bw25113_then_eck",
                    reason="no_one_to_one_eck_pair",
                )
            return GeneResolution(
                stored_name=stored_name,
                gene_namespace=gene_namespace,
                b_number=partner,
                route=f"bw25113_{found.status.value}_eck",
            )
        raise ValueError(f"no resolution route for namespace {gene_namespace!r}")


def digest(
    experiment: Any, reference: Any, dataset: str, names_seen: dict[str, set[str]]
) -> dict[str, Any]:
    """The per-record facts the census needs, read off the validated schema objects.

    A vector label is a ``name -> value`` mapping, so its width is the mapping's size and
    its names go into ``names_seen`` rather than into the digest line: the Fuhrer block
    would otherwise repeat 7,534 ion names on every one of its 11,570 lines.
    """
    phenotype = experiment.phenotype
    label_name = phenotype.label_name
    value = getattr(phenotype, label_name)
    width = len(value) if isinstance(value, dict) else 1
    names_seen.setdefault(dataset, set()).update(
        value if isinstance(value, dict) else [label_name]
    )
    environment = reference.environment_reference
    return {
        "dataset": dataset,
        "perturbations": [
            {
                "stored_name": str(perturbation.systematic_gene_name),
                "perturbation_type": perturbation.perturbation_type,
                "gene_namespace": perturbation.gene_namespace,
            }
            for perturbation in experiment.genotype.perturbations
        ],
        "label_name": label_name,
        "label_width": width,
        "media": environment.media.name,
        "temperature_celsius": environment.temperature.value,
        "strain": reference.genome_reference.strain,
        "reference_assembly_set": reference.genome_reference.assembly_set,
    }


def stream(cache_path: str) -> dict[str, Any]:
    """Run the query once and write a digest line per record; return the accounting."""
    query = single_session_query(
        open(osp.join(HERE, "..", "queries", QUERY_NAME)).read()
    )
    settings = neo4j_connection_settings()
    driver = GraphDatabase.driver(
        settings.uri, auth=(settings.username, settings.password)
    )
    started = time.time()
    n_records = 0
    n_bytes = 0
    references: dict[str, Any] = {}
    names_seen: dict[str, set[str]] = {}
    os.makedirs(osp.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w") as handle:
        with driver.session(
            database=DATABASE, default_access_mode="READ", fetch_size=FETCH_SIZE
        ) as session:
            constants = ConstantCache(session)
            for record in session.run(query):
                raw_experiment = record["e_serialized"]
                raw_reference = record["ref_serialized"]
                n_bytes += len(raw_experiment) + len(raw_reference)
                blob = json.loads(raw_experiment)
                constants.need(blob)
                blob = resolve_pointers(blob, constants.store)
                experiment = EXPERIMENT_TYPE_MAP[
                    blob["experiment_type"]
                ].model_validate(blob)
                # One reference per dataset arm (1 to 320 of them), so validating it
                # once per distinct payload instead of once per record is what keeps
                # the 456 KB Fuhrer reference from being parsed 11,570 times.
                reference = references.get(raw_reference)
                if reference is None:
                    payload = json.loads(raw_reference)
                    constants.need(payload)
                    payload = resolve_pointers(payload, constants.store)
                    reference = EXPERIMENT_REFERENCE_TYPE_MAP[
                        payload["experiment_reference_type"]
                    ].model_validate(payload)
                    references[raw_reference] = reference
                handle.write(
                    json.dumps(
                        digest(experiment, reference, blob["dataset_name"], names_seen)
                    )
                    + "\n"
                )
                n_records += 1
    driver.close()
    return {
        "records": n_records,
        "bytes": n_bytes,
        "seconds": time.time() - started,
        "uri": settings.uri,
        "label_names": {
            dataset: sorted(names) for dataset, names in names_seen.items()
        },
    }


def census(
    cache_path: str, meta: dict[str, Any]
) -> tuple[QueryCensus, dict[str, Counter[str]], list[str]]:
    """Build the census, the per-gene counts and the gene list from the cached digests."""
    resolver = GeneResolver()
    gem = load_ecoli_gem()
    gem_genes = {
        gene for gene in gem.gene_set if gene not in ECOLI_GEM_IDS_NOT_IN_GENOME
    }
    tokens = {
        locus
        for locus in sorted(resolver.mg1655.gene_set)
        if (protein := resolver.mg1655[locus].protein) is not None
        and len(protein.seq) > 0
    }

    returned: Counter[str] = Counter()
    wild_type: Counter[str] = Counter()
    single_gene: Counter[str] = Counter()
    types: dict[str, Counter[str]] = defaultdict(Counter)
    namespaces: dict[str, Counter[str]] = defaultdict(Counter)
    stored_names: dict[str, set[str]] = defaultdict(set)
    unresolved: dict[str, dict[str, GeneResolution]] = defaultdict(dict)
    widths: dict[str, Counter[int]] = defaultdict(Counter)
    label_names: dict[str, set[str]] = defaultdict(set)
    media: dict[str, set[str]] = defaultdict(set)
    temperatures: dict[str, set[float]] = defaultdict(set)
    strains: dict[str, set[str]] = defaultdict(set)
    assemblies: dict[str, set[str]] = defaultdict(set)
    per_gene: dict[str, Counter[str]] = defaultdict(Counter)

    with open(cache_path) as handle:
        for line in handle:
            row = json.loads(line)
            dataset = row["dataset"]
            returned[dataset] += 1
            widths[dataset][row["label_width"]] += 1
            label_names[dataset].add(row["label_name"])
            media[dataset].add(row["media"])
            temperatures[dataset].add(row["temperature_celsius"])
            strains[dataset].add(row["strain"])
            assemblies[dataset].add(row["reference_assembly_set"])
            if not row["perturbations"]:
                wild_type[dataset] += 1
                continue
            single_gene[dataset] += 1
            for perturbation in row["perturbations"]:
                name = perturbation["stored_name"]
                namespace = perturbation["gene_namespace"]
                types[dataset][perturbation["perturbation_type"]] += 1
                namespaces[dataset][namespace] += 1
                stored_names[dataset].add(name)
                found = resolver.resolve(name, namespace)
                if found.b_number is None:
                    unresolved[dataset][name] = found
                    continue
                per_gene[dataset][found.b_number] += 1

    blocks: list[DatasetCensus] = []
    for dataset, layer, _, _ in BLOCKS:
        served = SERVED_COUNTS[dataset]
        multi = {k: n for k, n in PERTURBATIONS_PER_GENOTYPE[dataset].items() if k > 1}
        names = sorted(label_names[dataset])
        if len(names) != 1:
            raise ValueError(f"{dataset} returned {len(names)} label names: {names}")
        genes = per_gene[dataset]
        histogram = Counter(genes.values())
        blocks.append(
            DatasetCensus(
                dataset=dataset,
                layer=layer,
                short_name=SHORT_NAMES[dataset],
                served=served,
                returned=returned[dataset],
                single_gene_records=single_gene[dataset],
                wild_type_records=wild_type[dataset],
                excluded=Excluded(
                    two_or_more_gene_level_perturbations=sum(multi.values()),
                    non_gene_level_perturbation=0,
                    by_perturbation_count={str(k): n for k, n in sorted(multi.items())},
                ),
                perturbation_types=dict(types[dataset].most_common()),
                gene_namespaces=dict(namespaces[dataset].most_common()),
                distinct_stored_names=len(stored_names[dataset]),
                distinct_genes_resolved=len(genes),
                unresolved=[
                    unresolved[dataset][k] for k in sorted(unresolved[dataset])
                ],
                label_name=names[0],
                label_width_min=min(widths[dataset]),
                label_width_max=max(widths[dataset]),
                label_width_mode=widths[dataset].most_common(1)[0][0],
                media=sorted(media[dataset]),
                temperature_celsius=sorted(temperatures[dataset]),
                strains=sorted(strains[dataset]),
                reference_assembly_sets=sorted(assemblies[dataset]),
                records_per_gene={str(k): n for k, n in sorted(histogram.items())},
                genes_in_iml1515=len(set(genes) & gem_genes),
                genes_that_are_tokens=len(set(genes) & tokens),
            )
        )

    all_genes = sorted({gene for genes in per_gene.values() for gene in genes})
    by_n = Counter(
        sum(1 for dataset in per_gene if gene in per_gene[dataset])
        for gene in all_genes
    )
    layers: Counter[str] = Counter()
    for gene in all_genes:
        present = {LAYER[dataset] for dataset in per_gene if gene in per_gene[dataset]}
        layers["both" if len(present) == 2 else next(iter(present))] += 1

    names_by_dataset: dict[str, list[str]] = meta["label_names"]
    return (
        QueryCensus(
            experiment=EXPERIMENT,
            query=f"experiments/{EXPERIMENT}/queries/{QUERY_NAME}",
            kg_version=KG_VERSION,
            kg_release=KG_RELEASE,
            neo4j_uri=meta["uri"],
            host=socket.gethostname(),
            ran_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            query_seconds=round(meta["seconds"], 1),
            records_returned=meta["records"],
            bytes_streamed=meta["bytes"],
            datasets=blocks,
            genes_total=len(all_genes),
            genes_by_n_label_sets={str(k): n for k, n in sorted(by_n.items())},
            genes_by_layer=dict(layers.most_common()),
            iml1515_genes=len(gem_genes),
            iml1515_gpr_ids_not_loci=sorted(ECOLI_GEM_IDS_NOT_IN_GENOME),
            iml1515_covered=len(set(all_genes) & gem_genes),
            gene_tokens=len(tokens),
            gene_tokens_covered=len(set(all_genes) & tokens),
            target_features_present={
                feature: feature in names_by_dataset["MetabolomeRapp2026Dataset"]
                for feature in TARGET_FEATURES
            },
            label_names_by_dataset={
                dataset: len(names)
                for dataset, names in sorted(names_by_dataset.items())
            },
        ),
        per_gene,
        all_genes,
    )


def write_tables(per_gene: dict[str, Counter[str]], genes: list[str]) -> None:
    """The per-gene census and the 9 x 9 overlap matrix."""
    codes = [CODES[dataset] for dataset, _, _, _ in BLOCKS]
    path = osp.join(RESULTS, "cell_census_052.csv")
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["b_number", "n_label_sets", "layers", *codes])
        for gene in genes:
            counts = [per_gene[dataset].get(gene, 0) for dataset, _, _, _ in BLOCKS]
            present = {
                LAYER[dataset] for dataset in per_gene if gene in per_gene[dataset]
            }
            writer.writerow(
                [
                    gene,
                    sum(1 for c in counts if c > 0),
                    "both" if len(present) == 2 else next(iter(present)),
                    *counts,
                ]
            )
    print(f"wrote {osp.abspath(path)}")

    sets = {dataset: set(per_gene[dataset]) for dataset, _, _, _ in BLOCKS}
    path = osp.join(RESULTS, "label_set_overlap_052.csv")
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["label_set", *codes])
        for dataset, _, _, _ in BLOCKS:
            writer.writerow(
                [
                    CODES[dataset],
                    *[len(sets[dataset] & sets[other]) for other, _, _, _ in BLOCKS],
                ]
            )
    print(f"wrote {osp.abspath(path)}")


def main() -> None:
    """Run the query (or read the cache) and write every result file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-cache",
        action="store_true",
        help="rebuild the result files from the cached digests, without the graph",
    )
    args = parser.parse_args()
    cache_path = osp.join(
        os.environ["DATA_ROOT"],
        "data/torchcell/experiments",
        EXPERIMENT,
        "query_pull_052.jsonl",
    )
    meta_path = osp.join(osp.dirname(cache_path), "query_pull_052_meta.json")
    if args.from_cache:
        meta = json.load(open(meta_path))
    else:
        meta = stream(cache_path)
        with open(meta_path, "w") as handle:
            json.dump(meta, handle, indent=1)
        print(
            f"streamed {meta['records']} records, {meta['bytes'] / 1e9:.2f} GB, "
            f"{meta['seconds']:.1f} s -> {cache_path}"
        )
    result, per_gene, genes = census(cache_path, meta)
    os.makedirs(RESULTS, exist_ok=True)
    path = osp.join(RESULTS, "query_census_052.json")
    with open(path, "w") as handle:
        handle.write(result.model_dump_json(indent=1))
    print(f"wrote {osp.abspath(path)}")
    write_tables(per_gene, genes)
    for block in result.datasets:
        print(
            f"{block.short_name:<24} served {block.served:>6} returned "
            f"{block.returned:>6} wild type {block.wild_type_records:>4} genes "
            f"{block.distinct_genes_resolved:>5} unresolved {len(block.unresolved):>4}"
        )
    print(
        f"{result.genes_total} genes, {result.gene_tokens_covered}/"
        f"{result.gene_tokens} tokens, {result.iml1515_covered}/"
        f"{result.iml1515_genes} iML1515"
    )


if __name__ == "__main__":
    main()
