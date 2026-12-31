# experiments/052-ecoli-multitask-cgt/scripts/ecoli_cell_structure_052.py
# [[experiments.052-ecoli-multitask-cgt.scripts.ecoli_cell_structure_052]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/052-ecoli-multitask-cgt/scripts/ecoli_cell_structure_052
"""The E. coli cell structure experiment 052 hands to a colleague, in one call.

:func:`load_cell_structure` returns everything the model side of the betaxanthin
program has for yeast, in the MG1655 namespace (``b####``), because the STRING slice
(taxon 511145) and the genome-scale model (iML1515) are both written in it:

* **Gene index**: the protein-coding loci of ``ecoli_K12_MG1655_ASM584v2``. The loci
  with no protein are not tokens, because no protein or CDS encoder can read them.
* **Graphs**: the six STRING v12.5 evidence channels from
  :class:`~torchcell.graph.ecoli_graph.EColiGraph`, restricted to the gene index, each
  edge carrying its channel score as the weight.
* **Metabolism**: iML1515 from :func:`~torchcell.metabolism.ecoli_gem.load_ecoli_gem`
  and its gene-reaction-metabolite bipartite graph from
  :mod:`torchcell.metabolism.bipartite`.
* **Node features**: any of the eight sequence embeddings experiment 050 computed,
  loaded by name with its dimension and its coverage of the gene index.

The cell graph itself (the ``HeteroData`` the CGT reads) is built by experiment 051's
``build_cell_graph``, which this module imports rather than copies, so there is one
assembly and not two.

Every number this file reports is measured here and written to
``results/cell_structure_052.json``; nothing is carried over from a note.

    PYTHONPATH=. python experiments/052-ecoli-multitask-cgt/scripts/ecoli_cell_structure_052.py
"""

from __future__ import annotations

import hashlib
import json
import os
import os.path as osp
import statistics
import sys
from datetime import UTC, datetime
from typing import Any

import networkx as nx
import numpy as np
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

from torchcell.graph.ecoli_graph import (
    ECOLI_K12_MG1655_TAXON,
    ECOLI_STRING_PINS,
    ECOLI_STRING_RELEASE,
    MG1655_ASSEMBLY_SET,
    EColiGraph,
)
from torchcell.metabolism.bigg_gem import BiggGEM
from torchcell.metabolism.ecoli_gem import (
    ECOLI_GEM_MODEL_ID,
    ECOLI_GEM_SHA256,
    load_ecoli_gem,
)
from torchcell.sequence.genome.standard import load_genome

load_dotenv()

EXPERIMENT_ROOT = os.environ["EXPERIMENT_ROOT"]
EXPERIMENT_DIR = osp.join(EXPERIMENT_ROOT, "052-ecoli-multitask-cgt")
RESULTS = osp.join(EXPERIMENT_DIR, "results")
REPORT_PATH = osp.join(RESULTS, "cell_structure_052.json")

#: Experiment 051 assembles the cell graph; its scripts directory is not an importable
#: package (the directory name is not a Python identifier), so it joins the path the
#: way the repo's experiment scripts already import their siblings.
STRUCTURE_051 = osp.join(EXPERIMENT_ROOT, "051-ecoli-cgt-metabolic-module", "scripts")
if STRUCTURE_051 not in sys.path:
    sys.path.insert(0, STRUCTURE_051)

from ecoli_cgt_data import (  # noqa: E402
    EMBEDDING_DIR,
    CellGraphBundle,
    build_cell_graph,
    load_embedding,
)

#: The Keio parent, whose records resolve into the MG1655 namespace through ECK.
BW25113_ASSEMBLY_SET = "ecoli_K12_BW25113_ASM75055v1"

#: The eight embeddings experiment 050 wrote, each with the checkpoint it ran and the
#: sequence it reads. The dimension and the coverage are measured, never listed here.
EMBEDDING_MODELS: dict[str, dict[str, str]] = {
    "calm": {
        "checkpoint": "CaLM (codon language model)",
        "sequence_read": "coding sequence as codons",
    },
    "prot_t5": {
        "checkpoint": "Rostlab/prot_t5_xl_uniref50",
        "sequence_read": "protein",
    },
    "esm2": {"checkpoint": "facebook/esm2_t33_650M_UR50D", "sequence_read": "protein"},
    "nt_v1_2500m": {
        "checkpoint": "InstaDeepAI/nucleotide-transformer-2.5b-multi-species",
        "sequence_read": "coding sequence as 6-mers",
    },
    "nt_v2_500m": {
        "checkpoint": "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species",
        "sequence_read": "coding sequence as 6-mers",
    },
    "genslm_250m": {
        "checkpoint": "genslm_250M_patric",
        "sequence_read": "coding sequence as codons",
    },
    "genslm_25m": {
        "checkpoint": "genslm_25M_patric",
        "sequence_read": "coding sequence as codons",
    },
    "codon_frequency": {
        "checkpoint": "none, counted here",
        "sequence_read": "coding sequence, relative codon frequencies",
    },
}

#: Pieces of a yeast-grade cell structure that E. coli does NOT have today. Stated so a
#: reader of the report knows an absence was measured rather than skipped.
ABSENT: dict[str, str] = {
    "evo2": (
        "no Evo 2 embedding: the evo2 package is not installed in the torchcell "
        "environment on GilaHyper, so no Evo 2 vector exists for either genome"
    ),
    "regulondb": (
        "no RegulonDB loader, mirror or graph anywhere in the repository; the only "
        "regulatory bytes on disk are STRING's mirrored regulatory files, which no "
        "code parses"
    ),
    "string_regulatory_channel": (
        "the four 511145 regulatory files are mirrored and hashed, and "
        "STRING_GRAPH_ASSETS reads only the three network files, so no regulatory "
        "graph is built"
    ),
    "ijo1366": (
        "iJO1366 is not deposited in the GEM mirror; iML1515 is the only E. coli "
        "genome-scale model served"
    ),
    "go_graph": (
        "no E. coli GO graph object: torchcell.graph holds the yeast SGD GO graph "
        "only. GO annotations per gene do exist on the genome"
    ),
    "thermodynamics": (
        "no reaction free-energy table is sourced for iML1515, so the flux layer's "
        "thermodynamic term cannot be switched on"
    ),
}


def _sha256_file(path: str) -> str:
    """The hex sha256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _distribution(values: list[int]) -> dict[str, float]:
    """Min, median, mean and max of a count distribution, for a build record."""
    return {
        "n": len(values),
        "min": min(values),
        "median": statistics.median(values),
        "mean": round(statistics.fmean(values), 4),
        "max": max(values),
    }


class GenomeFacts(BaseModel):
    """What the two K-12 annotations carry, and how they join."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    assembly_set: str
    loci: int = Field(description="Members of the genome's gene set.")
    protein_coding_tokens: int = Field(description="Loci with a protein; the index.")
    loci_without_protein: int
    counterpart_assembly_set: str
    counterpart_loci: int
    counterpart_protein_coding: int
    eck_crosswalk_pairs: int = Field(description="One-to-one ECK pairs.")
    eck_shared_synonyms: int
    eck_mg1655_only: int
    eck_bw25113_only: int


class StringChannelFacts(BaseModel):
    """One STRING evidence channel over the gene index."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    channel: str
    nodes: int = Field(description="Tokens carrying at least one edge.")
    edges: int
    mean_degree: float
    median_degree: float
    max_degree: int
    isolated_tokens: int = Field(description="Tokens with no edge in this channel.")
    min_score: int = Field(description="Smallest channel score kept.")
    max_score: int


class StringSourceFacts(BaseModel):
    """One mirrored STRING file, with the pin it was accepted at."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    asset: str
    file_name: str
    nbytes: int
    sha256_pin: str
    sha256_recorded: str
    pin_matches_mirror: bool


class StringFacts(BaseModel):
    """The STRING slice the cell structure reads, channel by channel."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    taxon: int
    release: str
    mirror_dir: str
    above_score_exclusive: int = Field(
        description="A channel score must be strictly above this to be an edge."
    )
    sources: list[StringSourceFacts]
    channels: list[StringChannelFacts]
    union_nodes: int
    union_edges: int
    union_mean_degree: float
    union_median_degree: float
    union_isolated_tokens: int
    union_components: int
    union_largest_component: int
    edge_jaccard: dict[str, dict[str, float]] = Field(
        description="Pairwise Jaccard of the channels' edge sets."
    )


class GemFacts(BaseModel):
    """iML1515 as the cell structure reads it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str
    model_path: str
    sha256: str
    sha256_pin: str
    pin_matches_file: bool
    source: str
    source_url: str
    reactions: int
    metabolites: int
    genes: int
    compartments: dict[str, str]
    exchange_reactions: int = Field(description="model.exchanges.")
    boundary_reactions: int = Field(description="Exchange, demand and sink.")
    reactions_with_gpr: int
    genes_that_are_tokens: int
    gene_ids_not_tokens: list[str]
    string_union_nodes_metabolic: int = Field(
        description="STRING-union nodes that catalyze an iML1515 reaction."
    )
    growth_reaction_ids: list[str]
    genes_per_reaction: dict[str, float] = Field(
        description="Over the reactions that have a GPR."
    )
    reactions_per_gene: dict[str, float]
    subsystems: int
    reactions_per_subsystem: dict[str, int]
    bipartite_reaction_nodes: int
    bipartite_metabolite_nodes: int
    bipartite_edges: int
    stoichiometric_matrix_shape: list[int]


class EmbeddingFacts(BaseModel):
    """One node embedding, measured against the gene index."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    checkpoint: str
    sequence_read: str
    dimension: int
    genes: int
    tokens_covered: int
    coverage: float = Field(description="Covered tokens over tokens.")
    dtype: str
    path: str
    nbytes: int


class CellStructureReport(BaseModel):
    """Every measured number of the E. coli cell structure, for the 052 report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    measured_at: str
    genome: GenomeFacts
    string: StringFacts
    gem: GemFacts
    embeddings: list[EmbeddingFacts]
    absent: dict[str, str]


class CellStructure(BaseModel):
    """The objects experiment 052 trains on, and their measured description.

    ``arbitrary_types_allowed`` because the members are a genome, networkx graphs and a
    cobra model; the description of them is pydantic all the way down.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    assembly_set: str
    gene_ids: list[str]
    genome: Any
    channel_graphs: dict[str, nx.Graph]
    union_graph: nx.Graph
    string_graph: EColiGraph
    gem: BiggGEM
    bipartite_graph: nx.DiGraph
    cell_graph_bundle: CellGraphBundle | None = None

    @property
    def gene_index(self) -> dict[str, int]:
        """Gene token to its row in the gene index."""
        return {gene: i for i, gene in enumerate(self.gene_ids)}

    def embedding(self, name: str) -> dict[str, Any]:
        """Locus tags and the float32 matrix of one of the eight 050 embeddings."""
        if name not in EMBEDDING_MODELS:
            raise KeyError(
                f"{name!r} is not one of the embeddings experiment 050 wrote: "
                f"{', '.join(EMBEDDING_MODELS)}"
            )
        return load_embedding(name, assembly_set=self.assembly_set)

    def embedding_facts(self, name: str) -> EmbeddingFacts:
        """Dimension and coverage of one embedding, measured against the gene index."""
        store = self.embedding(name)
        tokens = set(self.gene_ids)
        matrix = store["x"]
        path = osp.join(EMBEDDING_DIR, name, f"{self.assembly_set}.npz")
        return EmbeddingFacts(
            name=name,
            checkpoint=EMBEDDING_MODELS[name]["checkpoint"],
            sequence_read=EMBEDDING_MODELS[name]["sequence_read"],
            dimension=int(matrix.shape[1]),
            genes=int(matrix.shape[0]),
            tokens_covered=len(tokens & set(store["genes"])),
            coverage=round(len(tokens & set(store["genes"])) / len(tokens), 6),
            dtype=str(matrix.dtype),
            path=path,
            nbytes=osp.getsize(path),
        )

    def embedding_matrix(self, name: str) -> np.ndarray:
        """The embedding's rows in gene-index order; raises when a token is missing."""
        store = self.embedding(name)
        rows = {gene: i for i, gene in enumerate(store["genes"])}
        missing = [gene for gene in self.gene_ids if gene not in rows]
        if missing:
            raise KeyError(
                f"{name} covers {len(self.gene_ids) - len(missing)} of "
                f"{len(self.gene_ids)} gene tokens; {len(missing)} are missing "
                f"(for example {missing[:3]})"
            )
        return store["x"][[rows[gene] for gene in self.gene_ids]]


def gene_index(assembly_set: str = MG1655_ASSEMBLY_SET) -> tuple[Any, list[str]]:
    """The genome and its protein-coding loci, sorted; these are the gene tokens."""
    genome = load_genome(assembly_set)
    tokens = []
    for locus in sorted(genome.gene_set):
        protein = genome[locus].protein
        if protein is not None and len(protein.seq) > 0:
            tokens.append(locus)
    return genome, tokens


def load_cell_structure(
    string_root: str | None = None,
    gem_root: str | None = None,
    with_cell_graph: bool = False,
    cell_graph_embeddings: tuple[str, ...] = ("calm", "prot_t5"),
) -> CellStructure:
    """Genome, STRING channels, iML1515 and its bipartite graph, in one object.

    Args:
        string_root: STRING mirror root; ``None`` uses ``default_string_root()``.
        gem_root: GEM mirror root; ``None`` uses ``$DATA_ROOT/torchcell-gems``.
        with_cell_graph: Also build experiment 051's ``HeteroData`` cell graph, with
            the named embeddings concatenated onto ``cell_graph["gene"].x``.
        cell_graph_embeddings: The embeddings that build becomes the gene features.
    """
    genome, tokens = gene_index()
    members = set(tokens)
    graph = EColiGraph(genome=genome, string_root=string_root)
    channels: dict[str, nx.Graph] = {}
    for name in graph.string_multigraph:
        whole = graph.string_multigraph[name].graph
        channels[name] = whole.subgraph(
            [node for node in whole.nodes if node in members]
        ).copy()
    union = nx.Graph()
    union.add_nodes_from(sorted({node for g in channels.values() for node in g}))
    for channel in channels.values():
        union.add_edges_from(channel.edges())
    gem = load_ecoli_gem(gem_root=gem_root)
    bundle = None
    if with_cell_graph:
        bundle = build_cell_graph(
            embedding_names=cell_graph_embeddings,
            string_root=string_root,
            gem_root=gem_root,
        )
    return CellStructure(
        assembly_set=MG1655_ASSEMBLY_SET,
        gene_ids=tokens,
        genome=genome,
        channel_graphs=channels,
        union_graph=union,
        string_graph=graph,
        gem=gem,
        bipartite_graph=gem.bipartite_graph,
        cell_graph_bundle=bundle,
    )


def _genome_facts(structure: CellStructure) -> GenomeFacts:
    """Measure both annotations and the ECK join between them."""
    from torchcell.sequence.genome.ecoli import EcoliK12BW25113Genome

    bw25113 = load_genome(BW25113_ASSEMBLY_SET)
    if not isinstance(bw25113, EcoliK12BW25113Genome):
        raise TypeError(f"{BW25113_ASSEMBLY_SET} did not load as the BW25113 genome")
    counterpart_coding = sum(
        1
        for locus in bw25113.gene_set
        if bw25113[locus].protein is not None and len(bw25113[locus].protein.seq) > 0
    )
    crosswalk = bw25113.mg1655_eck_crosswalk()
    return GenomeFacts(
        assembly_set=structure.assembly_set,
        loci=len(structure.genome.gene_set),
        protein_coding_tokens=len(structure.gene_ids),
        loci_without_protein=len(structure.genome.gene_set) - len(structure.gene_ids),
        counterpart_assembly_set=BW25113_ASSEMBLY_SET,
        counterpart_loci=len(bw25113.gene_set),
        counterpart_protein_coding=counterpart_coding,
        eck_crosswalk_pairs=len(crosswalk.pairs),
        eck_shared_synonyms=len(crosswalk.shared),
        eck_mg1655_only=len(crosswalk.mg1655_only),
        eck_bw25113_only=len(crosswalk.bw25113_only),
    )


def _string_facts(structure: CellStructure) -> StringFacts:
    """Measure every channel, the union, and the pins the mirror was accepted at."""
    mirror = structure.string_graph.string_mirror
    recorded = {record.path: record.sha256 for record in mirror.manifest().files}
    sources = []
    for asset, pin in ECOLI_STRING_PINS.items():
        file_name = osp.basename(mirror.path(asset))
        sources.append(
            StringSourceFacts(
                asset=asset.value if hasattr(asset, "value") else str(asset),
                file_name=file_name,
                nbytes=pin.nbytes,
                sha256_pin=pin.sha256,
                sha256_recorded=recorded[file_name],
                pin_matches_mirror=recorded[file_name] == pin.sha256,
            )
        )
    mismatched = [
        source.file_name for source in sources if not source.pin_matches_mirror
    ]
    if mismatched:
        raise ValueError(
            f"the STRING mirror no longer matches the pins for {', '.join(mismatched)}"
        )

    tokens = len(structure.gene_ids)
    channels = []
    edge_sets: dict[str, set[tuple[str, str]]] = {}
    for name in sorted(structure.channel_graphs):
        graph = structure.channel_graphs[name]
        degrees = [int(d) for _, d in graph.degree()]
        weights = [int(d["weight"]) for _, _, d in graph.edges(data=True)]
        channels.append(
            StringChannelFacts(
                name=name,
                channel=name.split("_")[-1],
                nodes=graph.number_of_nodes(),
                edges=graph.number_of_edges(),
                mean_degree=round(statistics.fmean(degrees), 4),
                median_degree=statistics.median(degrees),
                max_degree=max(degrees),
                isolated_tokens=tokens - graph.number_of_nodes(),
                min_score=min(weights),
                max_score=max(weights),
            )
        )
        edge_sets[name] = {(u, v) if u <= v else (v, u) for u, v in graph.edges()}

    jaccard: dict[str, dict[str, float]] = {}
    for left in edge_sets:
        jaccard[left] = {}
        for right in edge_sets:
            union_size = len(edge_sets[left] | edge_sets[right])
            shared = len(edge_sets[left] & edge_sets[right])
            jaccard[left][right] = round(shared / union_size, 6)

    union = structure.union_graph
    union_degrees = [int(d) for _, d in union.degree()]
    components = sorted(nx.connected_components(union), key=len, reverse=True)
    return StringFacts(
        taxon=ECOLI_K12_MG1655_TAXON,
        release=ECOLI_STRING_RELEASE,
        mirror_dir=mirror.dir,
        above_score_exclusive=0,
        sources=sources,
        channels=channels,
        union_nodes=union.number_of_nodes(),
        union_edges=union.number_of_edges(),
        union_mean_degree=round(statistics.fmean(union_degrees), 4),
        union_median_degree=statistics.median(union_degrees),
        union_isolated_tokens=tokens - union.number_of_nodes(),
        union_components=len(components),
        union_largest_component=len(components[0]),
        edge_jaccard=jaccard,
    )


def _gem_facts(structure: CellStructure) -> GemFacts:
    """Measure iML1515, its GPR structure and its bipartite graph."""
    from cobra.util.array import create_stoichiometric_matrix

    gem = structure.gem
    model = gem.model
    tokens = set(structure.gene_ids)
    gem_genes = {gene.id for gene in model.genes}
    manifest = gem.manifest()

    genes_per_reaction = []
    reactions_per_gene: dict[str, int] = {}
    with_gpr = 0
    subsystems: dict[str, int] = {}
    for reaction in model.reactions:
        subsystems[reaction.subsystem or "(none)"] = (
            subsystems.get(reaction.subsystem or "(none)", 0) + 1
        )
        genes = {gene.id for gene in reaction.genes}
        if genes:
            with_gpr += 1
            genes_per_reaction.append(len(genes))
            for gene in genes:
                reactions_per_gene[gene] = reactions_per_gene.get(gene, 0) + 1

    bipartite = structure.bipartite_graph
    node_types = [data["node_type"] for _, data in bipartite.nodes(data=True)]
    matrix = create_stoichiometric_matrix(model)
    sha256 = _sha256_file(gem.model_path)
    return GemFacts(
        model_id=ECOLI_GEM_MODEL_ID,
        model_path=gem.model_path,
        sha256=sha256,
        sha256_pin=ECOLI_GEM_SHA256,
        pin_matches_file=sha256 == ECOLI_GEM_SHA256,
        source=manifest.source,
        source_url=manifest.source_url,
        reactions=len(model.reactions),
        metabolites=len(model.metabolites),
        genes=len(model.genes),
        compartments=dict(model.compartments),
        exchange_reactions=len(model.exchanges),
        boundary_reactions=len(model.boundary),
        reactions_with_gpr=with_gpr,
        genes_that_are_tokens=len(gem_genes & tokens),
        gene_ids_not_tokens=sorted(gem_genes - tokens),
        string_union_nodes_metabolic=len(set(structure.union_graph.nodes) & gem_genes),
        growth_reaction_ids=list(gem.growth_reaction_ids),
        genes_per_reaction=_distribution(genes_per_reaction),
        reactions_per_gene=_distribution(list(reactions_per_gene.values())),
        subsystems=len(subsystems),
        reactions_per_subsystem=dict(
            sorted(subsystems.items(), key=lambda kv: (-kv[1], kv[0]))
        ),
        bipartite_reaction_nodes=sum(1 for t in node_types if t == "reaction"),
        bipartite_metabolite_nodes=sum(1 for t in node_types if t == "metabolite"),
        bipartite_edges=bipartite.number_of_edges(),
        stoichiometric_matrix_shape=[int(matrix.shape[0]), int(matrix.shape[1])],
    )


def measure(structure: CellStructure) -> CellStructureReport:
    """Every measured number of the cell structure, in one pydantic record."""
    return CellStructureReport(
        measured_at=datetime.now(UTC).replace(microsecond=0).isoformat(),
        genome=_genome_facts(structure),
        string=_string_facts(structure),
        gem=_gem_facts(structure),
        embeddings=[structure.embedding_facts(name) for name in EMBEDDING_MODELS],
        absent=ABSENT,
    )


def main() -> None:
    """Build the cell structure once, print a summary and write the build record."""
    os.makedirs(RESULTS, exist_ok=True)
    structure = load_cell_structure()
    report = measure(structure)

    print(
        f"gene index: {report.genome.protein_coding_tokens} protein-coding tokens "
        f"of {report.genome.loci} loci in {report.genome.assembly_set}"
    )
    print(
        f"ECK crosswalk to {report.genome.counterpart_assembly_set}: "
        f"{report.genome.eck_crosswalk_pairs} one-to-one pairs"
    )
    print(
        f"\nSTRING v{report.string.release}, taxon {report.string.taxon}, "
        f"score strictly above {report.string.above_score_exclusive}"
    )
    for channel in report.string.channels:
        print(
            f"  {channel.channel:<13} {channel.nodes:>5} nodes  "
            f"{channel.edges:>7} edges  mean degree {channel.mean_degree:>7.2f}  "
            f"{channel.isolated_tokens:>5} isolated tokens"
        )
    print(
        f"  {'union':<13} {report.string.union_nodes:>5} nodes  "
        f"{report.string.union_edges:>7} edges  "
        f"mean degree {report.string.union_mean_degree:>7.2f}  "
        f"{report.string.union_isolated_tokens:>5} isolated tokens"
    )
    print(
        f"\n{report.gem.model_id}: {report.gem.reactions} reactions, "
        f"{report.gem.metabolites} metabolites, {report.gem.genes} GPR genes, "
        f"{report.gem.reactions_with_gpr} reactions with a GPR, "
        f"{report.gem.genes_that_are_tokens} genes that are tokens"
    )
    print(
        f"  bipartite graph: {report.gem.bipartite_reaction_nodes} reaction nodes, "
        f"{report.gem.bipartite_metabolite_nodes} metabolite nodes, "
        f"{report.gem.bipartite_edges} edges"
    )
    print("\nembeddings of the gene index")
    for embedding in report.embeddings:
        print(
            f"  {embedding.name:<16} dim {embedding.dimension:>5}  "
            f"coverage {embedding.coverage:.4f} "
            f"({embedding.tokens_covered} of {len(structure.gene_ids)})"
        )
    print("\nabsent, stated rather than substituted")
    for key, why in report.absent.items():
        print(f"  {key}: {why}")

    with open(REPORT_PATH, "w") as handle:
        json.dump(report.model_dump(), handle, indent=2)
    print(f"\nreport -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
