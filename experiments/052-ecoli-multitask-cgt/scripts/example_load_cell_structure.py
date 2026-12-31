# experiments/052-ecoli-multitask-cgt/scripts/example_load_cell_structure.py
# [[experiments.052-ecoli-multitask-cgt.scripts.example_load_cell_structure]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/052-ecoli-multitask-cgt/scripts/example_load_cell_structure
"""Load the E. coli cell structure and print the shape of every piece.

The whole handover in one screen: the gene index, one STRING channel as an
``edge_index``, the iML1515 stoichiometric matrix, and one embedding matrix in gene
index order. Run it from the repository root::

    PYTHONPATH=. python experiments/052-ecoli-multitask-cgt/scripts/example_load_cell_structure.py
"""

from __future__ import annotations

import sys

import torch
from cobra.util.array import create_stoichiometric_matrix

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from ecoli_cell_structure_052 import load_cell_structure  # noqa: E402


def main() -> None:
    """Print the shape of each piece of the cell structure."""
    structure = load_cell_structure(with_cell_graph=True)
    print(f"gene tokens: {len(structure.gene_ids)} ({structure.assembly_set})")
    print(f"first three tokens: {structure.gene_ids[:3]}")

    cell_graph = structure.cell_graph_bundle.cell_graph
    channel = ("gene", "string12_5_coexpression", "gene")
    print(f"gene features x: {tuple(cell_graph['gene'].x.shape)}")
    print(f"{channel[1]} edge_index: {tuple(cell_graph[channel].edge_index.shape)}")

    matrix = create_stoichiometric_matrix(structure.gem.model)
    print(f"iML1515 stoichiometric matrix S: {matrix.shape} (metabolites, reactions)")
    print(
        f"iML1515 bipartite graph: {structure.bipartite_graph.number_of_nodes()} nodes,"
        f" {structure.bipartite_graph.number_of_edges()} edges"
    )

    esm2 = torch.from_numpy(structure.embedding_matrix("esm2"))
    print(f"esm2 embedding tensor: {tuple(esm2.shape)} {esm2.dtype}")
    facts = structure.embedding_facts("esm2")
    print(f"esm2 coverage of the gene index: {facts.coverage}")


if __name__ == "__main__":
    main()
