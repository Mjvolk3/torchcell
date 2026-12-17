# torchcell/graph/ecoli_graph
# [[torchcell.graph.ecoli_graph]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/graph/ecoli_graph
# Test file: tests/torchcell/graph/test_ecoli_graph.py
"""STRING gene graphs for *E. coli* K-12, loaded from the organism.

``EColiGraph`` is the bacterial counterpart of ``SCerevisiaeGraph`` for the STRING
channels: construct it and read ``string_multigraph``, or one channel as
``G_string12_5_<channel>``. Nothing is seeded by hand. The three files a graph build
reads are fetched from STRING on first use and accepted only when their size and
sha256 equal the pins in :data:`ECOLI_STRING_PINS`.

STRING taxon 511145 is *Escherichia coli* str. K-12 substr. MG1655 and its protein ids
are the ``b####`` locus tags of the ``ecoli_K12_MG1655_ASM584v2`` genome. The Keio
collection is BW25113, whose pinned genome writes ``BW25113_####``, so for that genome
the graphs are built on the MG1655 names and then renamed through the ECK crosswalk
(``EcoliK12BW25113Genome.mg1655_eck_crosswalk``). Only a one-to-one ECK pair renames a
node; an MG1655 gene with no such pair has no BW25113 name and leaves the graph, and
:attr:`EColiGraph.crosswalk_report` counts what left.

STRING publishes no checksums, so each pin is the first observation (2026-12-09), and
it is what a later fetch is compared against. A copy of these files in the data lake
is not served yet: when STRING's bytes differ from the pin or the URL fails, the fetch
raises and names the file, and never accepts different bytes.
"""

from __future__ import annotations

import logging
import os
import os.path as osp
from pathlib import Path
from typing import Any, Final

import networkx as nx
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict
from sortedcontainers import SortedDict

from torchcell.graph.graph import GeneGraph, GeneMultiGraph
from torchcell.graph.string_db import (
    STRING_GRAPH_ASSETS,
    STRING_SCORE_CHANNELS,
    MirrorDriftError,
    StringAsset,
    StringTaxonMirror,
    string_channel_graphs,
    string_graph_name,
)
from torchcell.provenance.pinned_fetch import fetch_pinned
from torchcell.sequence.genome.ecoli import EcoliK12BW25113Genome, EcoliK12MG1655Genome
from torchcell.sequence.genome.standard import load_genome

load_dotenv()

log = logging.getLogger(__name__)

ECOLI_K12_MG1655_TAXON: Final = 511145
ECOLI_STRING_RELEASE: Final = "12.5"
MG1655_ASSEMBLY_SET: Final = "ecoli_K12_MG1655_ASM584v2"

#: Environment variable naming the STRING mirror root on this machine.
STRING_ROOT_VAR: Final = "TORCHCELL_STRING_ROOT"


class StringPin(BaseModel):
    """The size and sha256 one mirrored STRING file must have."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    nbytes: int
    sha256: str


#: First-observation pins (2026-12-09) of the v12.5 files for taxon 511145 that a
#: graph build reads.
ECOLI_STRING_PINS: Final[dict[StringAsset, StringPin]] = {
    StringAsset.LINKS_DETAILED: StringPin(
        nbytes=8040313,
        sha256="522bf1c0044b7417187e16c81e0f5c5956d06411808ca9c92a765994c86e185a",
    ),
    StringAsset.INFO: StringPin(
        nbytes=300532,
        sha256="f86c3ec473f9e27f08cb8341063e8173206cd0d0970b5764623a7fe73c3b1076",
    ),
    StringAsset.ALIASES: StringPin(
        nbytes=887275,
        sha256="9379c356abd3c21a004edf19e5ef89a69dde9fb6dbc6e5f1f0c9275c1e323228",
    ),
}


def default_string_root() -> str:
    """``$TORCHCELL_STRING_ROOT`` when set, else ``$DATA_ROOT/torchcell-string``."""
    named = os.environ.get(STRING_ROOT_VAR)
    if named:
        return named
    return osp.join(os.environ.get("DATA_ROOT", ""), "torchcell-string")


def _no_data_lake_copy(dest: Path) -> None:
    """Stand in for the data-lake mirror, which does not serve STRING files yet."""
    raise RuntimeError(
        f"{dest.name}: STRING did not return the pinned bytes and no data-lake copy "
        f"of the STRING tier is served yet, so the file cannot be fetched here. Copy "
        f"the pinned file from a machine that holds it into {dest.parent}."
    )


def ensure_string_slice(
    mirror: StringTaxonMirror,
    pins: dict[StringAsset, StringPin],
    organism: str,
    http: Any | None = None,
) -> StringTaxonMirror:
    """Leave every pinned asset in ``mirror``, recorded in its manifest and verified.

    A missing file is fetched from STRING and accepted only at the pinned size and
    sha256. A file already present is held to the same pin through the manifest
    record, so a mirror made by an earlier fetch cannot serve other bytes.
    """
    for asset, pin in pins.items():
        dest = Path(mirror.path(asset))
        if dest.exists():
            continue
        fetch_pinned(
            dest,
            sha256=pin.sha256,
            nbytes=pin.nbytes,
            source_url=mirror.url(asset),
            mirror=_no_data_lake_copy,
            label=dest.name,
            http=http,
        )
    recorded: dict[str, str] = {}
    if osp.exists(mirror.manifest_path):
        recorded = {record.path: record.sha256 for record in mirror.manifest().files}
    names = {asset: osp.basename(mirror.path(asset)) for asset in pins}
    if any(name not in recorded for name in names.values()):
        manifest = mirror.fetch(assets=tuple(pins), organism=organism)
        recorded = {record.path: record.sha256 for record in manifest.files}
    for asset, pin in pins.items():
        if recorded[names[asset]] != pin.sha256:
            raise MirrorDriftError(
                f"{mirror.path(asset)} is recorded with sha256 "
                f"{recorded[names[asset]]}, and the source pins {pin.sha256}"
            )
        mirror.ensure_verified(asset)
    return mirror


class CrosswalkReport(BaseModel):
    """What renaming MG1655 graph nodes to BW25113 names kept and dropped."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    one_to_one_pairs: int
    nodes_renamed: dict[str, int]
    nodes_without_pair: dict[str, int]
    edges_kept: dict[str, int]
    edges_dropped: dict[str, int]


class EColiGraph:
    """The STRING v12.5 evidence-channel graphs of *E. coli* K-12, keyed to a genome.

    Args:
        genome: ``EcoliK12MG1655Genome`` or ``EcoliK12BW25113Genome``. ``None`` loads
            the pinned MG1655 genome.
        string_root: The STRING mirror root. ``None`` uses
            :func:`default_string_root`.
        above_score: A channel edge is kept when its score is strictly above this
            (STRING scores are integers from 0 to 1000). The default keeps every
            nonzero score and carries it as the edge weight.
    """

    def __init__(
        self,
        genome: EcoliK12MG1655Genome | EcoliK12BW25113Genome | None = None,
        string_root: str | None = None,
        above_score: int = 0,
    ) -> None:
        """Bind to a genome and a mirror root; nothing is fetched until first read."""
        if genome is None:
            genome = load_genome(MG1655_ASSEMBLY_SET)
        if not isinstance(genome, EcoliK12MG1655Genome | EcoliK12BW25113Genome):
            raise TypeError(
                f"EColiGraph is keyed to the MG1655 or BW25113 genome, and was given "
                f"{type(genome).__name__}"
            )
        self.genome = genome
        self.string_root = string_root or default_string_root()
        self.above_score = above_score
        self._mirror: StringTaxonMirror | None = None
        self._multigraph: GeneMultiGraph | None = None
        self._crosswalk_report: CrosswalkReport | None = None

    def __repr__(self) -> str:
        """Show the genome, the release and the mirror root."""
        return (
            f"EColiGraph(genome={type(self.genome).__name__}, "
            f"release={ECOLI_STRING_RELEASE!r}, string_root={self.string_root!r})"
        )

    @property
    def string_mirror(self) -> StringTaxonMirror:
        """The taxon 511145 mirror, fetched and verified against the pins."""
        if self._mirror is None:
            self._mirror = ensure_string_slice(
                StringTaxonMirror(
                    root=self.string_root,
                    taxon=ECOLI_K12_MG1655_TAXON,
                    release=ECOLI_STRING_RELEASE,
                ),
                ECOLI_STRING_PINS,
                organism="Escherichia coli str. K-12 substr. MG1655",
            )
        return self._mirror

    @property
    def string_multigraph(self) -> GeneMultiGraph:
        """One :class:`GeneGraph` per evidence channel, in the genome's names."""
        if self._multigraph is None:
            self._multigraph = self._build()
        return self._multigraph

    @property
    def crosswalk_report(self) -> CrosswalkReport | None:
        """Counts from the BW25113 rename; ``None`` for the MG1655 genome."""
        _ = self.string_multigraph
        return self._crosswalk_report

    def _build(self) -> GeneMultiGraph:
        if isinstance(self.genome, EcoliK12MG1655Genome):
            mg1655_gene_set = self.genome.gene_set
        else:
            mg1655_gene_set = load_genome(MG1655_ASSEMBLY_SET).gene_set
        channel_graphs = string_channel_graphs(
            self.string_mirror, mg1655_gene_set, above_score=self.above_score
        )
        if isinstance(self.genome, EcoliK12BW25113Genome):
            channel_graphs = self._to_bw25113(channel_graphs)
        graphs: SortedDict[str, GeneGraph] = SortedDict()
        for channel, graph in channel_graphs.items():
            name = string_graph_name(ECOLI_STRING_RELEASE, channel)
            graphs[name] = GeneGraph(
                name=name, graph=graph, max_gene_set=self.genome.gene_set
            )
        return GeneMultiGraph(graphs=graphs)

    def _to_bw25113(self, channel_graphs: dict[str, nx.Graph]) -> dict[str, nx.Graph]:
        assert isinstance(self.genome, EcoliK12BW25113Genome)
        members = set(self.genome.gene_set)
        rename = {
            pair.mg1655: pair.bw25113
            for pair in self.genome.mg1655_eck_crosswalk().pairs
            if pair.bw25113 in members
        }
        renamed: dict[str, nx.Graph] = {}
        kept_nodes: dict[str, int] = {}
        lost_nodes: dict[str, int] = {}
        kept_edges: dict[str, int] = {}
        lost_edges: dict[str, int] = {}
        for channel, graph in channel_graphs.items():
            paired = [node for node in graph.nodes if node in rename]
            sub = nx.relabel_nodes(graph.subgraph(paired), rename, copy=True)
            sub.remove_nodes_from([n for n in list(sub.nodes) if sub.degree(n) == 0])
            renamed[channel] = sub
            kept_nodes[channel] = sub.number_of_nodes()
            lost_nodes[channel] = graph.number_of_nodes() - len(paired)
            kept_edges[channel] = sub.number_of_edges()
            lost_edges[channel] = graph.number_of_edges() - sub.number_of_edges()
        self._crosswalk_report = CrosswalkReport(
            one_to_one_pairs=len(rename),
            nodes_renamed=kept_nodes,
            nodes_without_pair=lost_nodes,
            edges_kept=kept_edges,
            edges_dropped=lost_edges,
        )
        return renamed

    def _channel(self, channel: str) -> GeneGraph:
        return self.string_multigraph[string_graph_name(ECOLI_STRING_RELEASE, channel)]

    @property
    def G_string12_5_neighborhood(self) -> GeneGraph:  # noqa: N802
        """Conserved genomic neighborhood."""
        return self._channel("neighborhood")

    @property
    def G_string12_5_fusion(self) -> GeneGraph:  # noqa: N802
        """Gene fusion events."""
        return self._channel("fusion")

    @property
    def G_string12_5_cooccurence(self) -> GeneGraph:  # noqa: N802
        """Phylogenetic co-occurrence (STRING's spelling)."""
        return self._channel("cooccurence")

    @property
    def G_string12_5_coexpression(self) -> GeneGraph:  # noqa: N802
        """Co-expression."""
        return self._channel("coexpression")

    @property
    def G_string12_5_experimental(self) -> GeneGraph:  # noqa: N802
        """Experimentally determined interaction."""
        return self._channel("experimental")

    @property
    def G_string12_5_database(self) -> GeneGraph:  # noqa: N802
        """Curated pathway and complex databases."""
        return self._channel("database")


__all__ = [
    "ECOLI_K12_MG1655_TAXON",
    "ECOLI_STRING_PINS",
    "ECOLI_STRING_RELEASE",
    "STRING_GRAPH_ASSETS",
    "STRING_SCORE_CHANNELS",
    "CrosswalkReport",
    "EColiGraph",
    "StringPin",
    "default_string_root",
    "ensure_string_slice",
]
