# experiments/051-ecoli-cgt-metabolic-module/scripts/ecoli_cgt_data.py
# [[experiments.051-ecoli-cgt-metabolic-module.scripts.ecoli_cgt_data]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/051-ecoli-cgt-metabolic-module/scripts/ecoli_cgt_data
"""Assemble the E. coli cell graph and the benchmark-task tensors for the CGT.

Everything is written in the MG1655 namespace (``b####``), because the STRING slice
(taxon 511145) and the genome-scale model (iML1515) both use it:

* **Gene tokens** are the protein-coding loci of ``ecoli_K12_MG1655_ASM584v2`` that
  carry a sequence embedding (4,290). The 216 loci without a protein have no CaLM or
  ProtT5 vector and are not tokens.
* **Gene features** are the mean-pooled CaLM (768) and ProtT5 (1,024) vectors that
  ``experiments/050-ecoli-benchmark/scripts/embed_genes.py`` wrote, concatenated in
  the order ``--embeddings`` names them.
* **Gene graphs** are the six STRING v12.5 evidence channels from
  ``torchcell.graph.ecoli_graph.EColiGraph``.
* **Metabolism** is the iML1515 reaction-metabolite bipartite graph from
  ``torchcell.metabolism.ecoli_gem.load_ecoli_gem``.

Three of the four benchmark tasks are written against BW25113 (the Keio parent). Their
genes are renamed to MG1655 through the one-to-one ECK crosswalk, and a sample whose
gene has no such pair, or whose MG1655 gene is not a token, is set aside and counted in
:class:`TaskTensors.set_aside`. Row indices of the pinned splits are kept, so a split
part is the pinned part minus the rows set aside.
"""

from __future__ import annotations

import os
import os.path as osp
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from dotenv import load_dotenv
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from sortedcontainers import SortedDict
from torch_geometric.data import HeteroData

from torchcell.data.cell_data import to_cell_data
from torchcell.data.neo4j_cell import create_graph_from_gene_set
from torchcell.graph.ecoli_graph import MG1655_ASSEMBLY_SET, EColiGraph
from torchcell.graph.graph import GeneGraph, GeneMultiGraph
from torchcell.metabolism.bigg_gem import BiggGEM
from torchcell.metabolism.ecoli_gem import load_ecoli_gem
from torchcell.sequence import GeneSet
from torchcell.sequence.genome.ecoli import EcoliK12BW25113Genome
from torchcell.tasks import load_task

load_dotenv()

DATA_ROOT = os.environ["DATA_ROOT"]
EMBEDDING_DIR = osp.join(
    DATA_ROOT, "data/torchcell/experiments/050-ecoli-benchmark/embeddings"
)
EMBEDDING_NAMES = ("calm", "prot_t5")


class EmbeddingWidth:
    """The one thing the CGT reads from an embedding dataset: its feature width."""

    def __init__(self, width: int) -> None:
        """Remember the width of one embedding."""
        self.width = width

    def __getitem__(self, index: int) -> Any:
        """Return an item shaped like a ``BaseEmbeddingDataset`` entry."""
        return SimpleNamespace(embeddings={"x": torch.zeros(1, self.width)})


def load_embedding(
    name: str, assembly_set: str = MG1655_ASSEMBLY_SET
) -> dict[str, Any]:
    """Locus tags and the float32 matrix of one embedding written by experiment 050."""
    path = osp.join(EMBEDDING_DIR, name, f"{assembly_set}.npz")
    if not osp.exists(path):
        raise FileNotFoundError(
            f"{path} is missing; write it with "
            f"experiments/050-ecoli-benchmark/scripts/embed_genes.py --model {name}"
        )
    with np.load(path, allow_pickle=True) as store:
        return {"genes": [str(g) for g in store["genes"]], "x": store["x"]}


class CellGraphBundle:
    """The cell graph, its gene tokens and the objects the model is built from."""

    def __init__(
        self,
        cell_graph: HeteroData,
        gene_ids: list[str],
        node_embeddings: dict[str, EmbeddingWidth],
        gem: BiggGEM | None,
        graph: EColiGraph,
    ) -> None:
        """Hold the assembled pieces."""
        self.cell_graph = cell_graph
        self.gene_ids = gene_ids
        self.gene_index = {gene: i for i, gene in enumerate(gene_ids)}
        self.node_embeddings = node_embeddings
        self.gem = gem
        self.graph = graph


def build_cell_graph(
    embedding_names: tuple[str, ...] = EMBEDDING_NAMES,
    use_metabolism: bool = True,
    string_root: str | None = None,
    gem_root: str | None = None,
) -> CellGraphBundle:
    """Build the MG1655 cell graph: gene tokens, features, STRING, iML1515."""
    embeddings = {name: load_embedding(name) for name in embedding_names}
    token_lists = [tuple(e["genes"]) for e in embeddings.values()]
    if len(set(token_lists)) != 1:
        raise ValueError("the embeddings do not cover one common, ordered gene list")
    genes = sorted(token_lists[0])
    if list(token_lists[0]) != genes:
        raise ValueError("an embedding's gene list is not in sorted order")
    gene_set = GeneSet(genes)

    graph = EColiGraph(string_root=string_root)
    graphs: SortedDict[str, GeneGraph] = SortedDict()
    graphs["base"] = create_graph_from_gene_set(gene_set)
    members = set(genes)
    for name in graph.string_multigraph:
        channel = graph.string_multigraph[name].graph
        graphs[name] = GeneGraph(
            name=name,
            graph=channel.subgraph([n for n in channel.nodes if n in members]).copy(),
            max_gene_set=gene_set,
        )
    gem = load_ecoli_gem(gem_root=gem_root) if use_metabolism else None
    incidence = {"metabolism_bipartite": gem.bipartite_graph} if gem else None
    cell_graph = to_cell_data(GeneMultiGraph(graphs=graphs), incidence_graphs=incidence)
    if list(cell_graph["gene"].node_ids) != genes:
        raise ValueError("the cell graph's gene order is not the embedding order")
    cell_graph["gene"].x = torch.cat(
        [torch.from_numpy(embeddings[name]["x"]).float() for name in embedding_names],
        dim=1,
    )
    widths = {
        name: EmbeddingWidth(int(embeddings[name]["x"].shape[1]))
        for name in embedding_names
    }
    return CellGraphBundle(cell_graph, genes, widths, gem, graph)


class SetAside(BaseModel):
    """Benchmark samples that do not become model samples, by reason."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    no_one_to_one_eck_pair: int
    mg1655_gene_not_a_token: int


class TaskTensors:
    """One benchmark task in the cell graph's gene index."""

    def __init__(
        self,
        task: Any,
        rows: NDArray[Any],
        gene_index: NDArray[Any],
        y: NDArray[Any],
        set_aside: SetAside,
    ) -> None:
        """Hold the kept rows (indices into the task), their gene indices and labels."""
        self.task = task
        self.rows = rows
        self.gene_index = gene_index
        self.y = y
        self.set_aside = set_aside

    def part(self, pinned_rows: NDArray[Any]) -> NDArray[Any]:
        """Positions in this object's arrays of the pinned split rows that were kept."""
        position = {int(row): i for i, row in enumerate(self.rows)}
        return np.asarray(
            [position[int(r)] for r in pinned_rows if int(r) in position],
            dtype=np.int64,
        )


def task_tensors(name: str, bundle: CellGraphBundle) -> TaskTensors:
    """Load a pinned benchmark task and express its genes as cell-graph indices."""
    task = load_task(name)
    rename: dict[str, str] | None = None
    if isinstance(task.genome, EcoliK12BW25113Genome):
        rename = {
            pair.bw25113: pair.mg1655
            for pair in task.genome.mg1655_eck_crosswalk().pairs
        }
    elif task.spec.assembly_set != MG1655_ASSEMBLY_SET:
        raise ValueError(f"no route to MG1655 names from {task.spec.assembly_set}")

    rows: list[int] = []
    indices: list[list[int]] = []
    unpaired = 0
    not_token = 0
    for row, locus_tags in enumerate(task.genes):
        names = [str(tag) for tag in locus_tags]
        if rename is not None:
            if any(tag not in rename for tag in names):
                unpaired += 1
                continue
            names = [rename[tag] for tag in names]
        if any(tag not in bundle.gene_index for tag in names):
            not_token += 1
            continue
        rows.append(row)
        indices.append([bundle.gene_index[tag] for tag in names])
    kept = np.asarray(rows, dtype=np.int64)
    return TaskTensors(
        task=task,
        rows=kept,
        gene_index=np.asarray(indices, dtype=np.int64),
        y=np.asarray(task.y[kept], dtype=np.float32),
        set_aside=SetAside(
            no_one_to_one_eck_pair=unpaired, mg1655_gene_not_a_token=not_token
        ),
    )


def perturbation_batch(gene_index: NDArray[Any], device: torch.device) -> HeteroData:
    """The batch the CGT reads: perturbed gene indices and the sample each belongs to."""
    n_samples, n_genes = gene_index.shape
    batch = HeteroData()
    batch["gene"].perturbation_indices = torch.as_tensor(
        gene_index.reshape(-1), dtype=torch.long, device=device
    )
    batch["gene"].perturbation_indices_batch = torch.arange(
        n_samples, device=device
    ).repeat_interleave(n_genes)
    batch.num_graphs = n_samples
    return batch


def describe(bundle: CellGraphBundle) -> dict[str, Any]:
    """Counts of the assembled cell graph, for a build record."""
    cell_graph = bundle.cell_graph
    out: dict[str, Any] = {
        "assembly_set": MG1655_ASSEMBLY_SET,
        "gene_tokens": len(bundle.gene_ids),
        "gene_feature_width": int(cell_graph["gene"].x.shape[1]),
        "node_types": {t: int(cell_graph[t].num_nodes) for t in cell_graph.node_types},
        "edge_types": {
            "|".join(t): int(cell_graph[t].num_edges) for t in cell_graph.edge_types
        },
    }
    if bundle.gem is not None:
        gem_genes = set(bundle.gem.gene_set)
        out["gem"] = bundle.gem.summary()
        out["gem_genes_that_are_tokens"] = len(gem_genes & set(bundle.gene_ids))
        out["gem_gene_ids_not_tokens"] = sorted(gem_genes - set(bundle.gene_ids))
    return out


def main() -> None:
    """Build the cell graph and every task once and write the counts."""
    import json

    from torchcell.tasks import ECOLI_TASKS

    results = osp.join(
        os.environ["EXPERIMENT_ROOT"], "051-ecoli-cgt-metabolic-module", "results"
    )
    os.makedirs(results, exist_ok=True)
    bundle = build_cell_graph()
    report = {"cell_graph": describe(bundle), "tasks": {}}
    for name in ECOLI_TASKS:
        tensors = task_tensors(name, bundle)
        split = tensors.task.split(tensors.task.split_names[0])
        report["tasks"][name] = {
            "benchmark_samples": len(tensors.task),
            "model_samples": len(tensors.rows),
            "set_aside": tensors.set_aside.model_dump(),
            "targets": int(tensors.y.shape[1]),
            "genes_per_sample": int(tensors.gene_index.shape[1]),
            "first_split": split.name,
            "first_split_train_kept": int(len(tensors.part(split.train))),
            "first_split_train_pinned": int(len(split.train)),
            "first_split_val_kept": int(len(tensors.part(split.val))),
            "first_split_val_pinned": int(len(split.val)),
        }
    out = osp.join(results, "cell_graph_and_tasks.json")
    with open(out, "w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))
    print(f"report -> {out}")


if __name__ == "__main__":
    main()
