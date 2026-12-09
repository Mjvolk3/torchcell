# tests/torchcell/graph/test_ecoli_graph
# [[tests.torchcell.graph.test_ecoli_graph]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/graph/test_ecoli_graph
"""The pinned STRING slice fetch, and the MG1655 to BW25113 rename of the graphs."""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import networkx as nx
import pytest

from torchcell.graph import ecoli_graph as ecoli
from torchcell.graph.ecoli_graph import (
    ECOLI_STRING_PINS,
    EColiGraph,
    StringPin,
    default_string_root,
    ensure_string_slice,
)
from torchcell.graph.string_db import MirrorDriftError, StringAsset, StringTaxonMirror
from torchcell.sequence import GeneSet
from torchcell.sequence.genome.ecoli import EcoliK12BW25113Genome

TAXON = 9999
PAYLOADS = {
    StringAsset.LINKS_DETAILED: gzip.compress(b"links", mtime=0),
    StringAsset.INFO: gzip.compress(b"info", mtime=0),
    StringAsset.ALIASES: gzip.compress(b"aliases", mtime=0),
}
PINS = {
    asset: StringPin(nbytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    for asset, data in PAYLOADS.items()
}


def _client(mirror: StringTaxonMirror, calls: list[str]) -> httpx.Client:
    by_url = {mirror.url(asset): data for asset, data in PAYLOADS.items()}

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, content=by_url[str(request.url)])

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_an_empty_mirror_is_fetched_recorded_and_verified(tmp_path: Path) -> None:
    """Each pinned file is requested once, written, and recorded with its sha256."""
    mirror = StringTaxonMirror(str(tmp_path), TAXON, "12.5")
    calls: list[str] = []
    ensure_string_slice(mirror, PINS, "toy", http=_client(mirror, calls))
    assert sorted(calls) == sorted(mirror.url(asset) for asset in PINS)
    recorded = {record.path: record.sha256 for record in mirror.manifest().files}
    for asset, pin in PINS.items():
        assert recorded[Path(mirror.path(asset)).name] == pin.sha256
    assert all(mirror.verify().values())


def test_a_present_mirror_makes_no_request(tmp_path: Path) -> None:
    """A second call reads the mirror and sends nothing."""
    mirror = StringTaxonMirror(str(tmp_path), TAXON, "12.5")
    ensure_string_slice(mirror, PINS, "toy", http=_client(mirror, []))
    calls: list[str] = []
    again = StringTaxonMirror(str(tmp_path), TAXON, "12.5")
    ensure_string_slice(again, PINS, "toy", http=_client(again, calls))
    assert calls == []


def test_a_mirror_recorded_under_another_hash_is_refused(tmp_path: Path) -> None:
    """A manifest whose sha256 is not the pin raises instead of serving the file."""
    mirror = StringTaxonMirror(str(tmp_path), TAXON, "12.5")
    ensure_string_slice(mirror, PINS, "toy", http=_client(mirror, []))
    other = dict(PINS)
    other[StringAsset.INFO] = StringPin(nbytes=1, sha256="0" * 64)
    with pytest.raises(MirrorDriftError, match="the source pins"):
        ensure_string_slice(mirror, other, "toy")


def test_source_bytes_that_differ_from_the_pin_are_refused(tmp_path: Path) -> None:
    """Bytes other than the pinned ones are not kept."""
    mirror = StringTaxonMirror(str(tmp_path), TAXON, "12.5")
    other = dict(PINS)
    other[StringAsset.LINKS_DETAILED] = StringPin(nbytes=1, sha256="0" * 64)
    with pytest.raises(RuntimeError, match="no data-lake copy"):
        ensure_string_slice(mirror, other, "toy", http=_client(mirror, []))
    assert not Path(mirror.path(StringAsset.LINKS_DETAILED)).exists()


def test_default_root_reads_the_variable_then_data_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``TORCHCELL_STRING_ROOT`` wins; otherwise the root is under ``DATA_ROOT``."""
    monkeypatch.setenv("DATA_ROOT", "/data")
    monkeypatch.delenv("TORCHCELL_STRING_ROOT", raising=False)
    assert default_string_root() == "/data/torchcell-string"
    monkeypatch.setenv("TORCHCELL_STRING_ROOT", "/bulk/string")
    assert default_string_root() == "/bulk/string"


def test_the_shipped_pins_cover_the_three_graph_files() -> None:
    """The E. coli pins name the links, info and aliases files with sha256 digests."""
    assert set(ECOLI_STRING_PINS) == {
        StringAsset.LINKS_DETAILED,
        StringAsset.INFO,
        StringAsset.ALIASES,
    }
    assert all(len(pin.sha256) == 64 for pin in ECOLI_STRING_PINS.values())


def test_a_genome_of_another_organism_is_refused() -> None:
    """Only the MG1655 and BW25113 genomes key this graph."""
    with pytest.raises(TypeError, match="MG1655 or BW25113"):
        EColiGraph(genome=object())  # type: ignore[arg-type]


def test_bw25113_rename_keeps_only_one_to_one_pairs() -> None:
    """A node with an ECK pair is renamed; one without leaves with its edges."""
    pairs = (
        SimpleNamespace(mg1655="b0001", bw25113="BW25113_0001"),
        SimpleNamespace(mg1655="b0002", bw25113="BW25113_0002"),
        SimpleNamespace(mg1655="b0009", bw25113="BW25113_9999"),
    )

    class StubGenome(EcoliK12BW25113Genome):
        def __init__(self) -> None:
            pass

        @property  # type: ignore[misc]  # a fixed set stands in for the read-write one
        def gene_set(self) -> GeneSet:
            return GeneSet({"BW25113_0001", "BW25113_0002"})

        def mg1655_eck_crosswalk(self) -> Any:
            return SimpleNamespace(pairs=pairs)

    graph = object.__new__(EColiGraph)
    graph.genome = StubGenome()
    channel = nx.Graph()
    channel.add_edge("b0001", "b0002", weight=700)
    channel.add_edge("b0002", "b0003", weight=300)
    channel.add_edge("b0001", "b0009", weight=200)
    renamed = EColiGraph._to_bw25113(graph, {"experimental": channel})
    kept = renamed["experimental"]
    assert sorted(kept.nodes) == ["BW25113_0001", "BW25113_0002"]
    assert kept["BW25113_0001"]["BW25113_0002"]["weight"] == 700
    report = graph._crosswalk_report
    assert report is not None
    assert report.one_to_one_pairs == 2
    assert report.nodes_without_pair == {"experimental": 2}
    assert report.edges_kept == {"experimental": 1}
    assert report.edges_dropped == {"experimental": 2}
    assert ecoli.ECOLI_K12_MG1655_TAXON == 511145
