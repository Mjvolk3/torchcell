# tests/torchcell/adapters/test_dong2021_adapter.py
# [[tests.torchcell.adapters.test_dong2021_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_dong2021_adapter.py
"""``torchcell/adapters/dong2021_adapter.py``: the conf it loads, the gate's view of it,
the CRISPRa construct nodes of the three integrated cassettes, and (``--data``) the graph
it emits from its dev-tree LMDB.

Dong 2021 RNA-seq (Supplementary Data File 1): 12 libraries, the round's accumulated
CRISPRa cassettes as ``perturbation`` nodes each with a ``crispr construct``; no
environment perturbation.
"""

from __future__ import annotations

import pytest

import torchcell.adapters.dong2021_adapter as adapter_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from tests.torchcell.adapters._bacterial_adapter_cases import (
    Bacterial,
    assert_conf_registered_and_declared,
    assert_dev_store_graph,
    assert_gate_resolves_own_files,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.dong2021_adapter import RnaseqDong2021Adapter
from torchcell.datasets.scerevisiae.dong2021 import (
    RnaseqDong2021Dataset,
    activation_construct,
    activation_perturbation,
)

# The shared conf / gate / dev-store checks take the harness case plus the adapter's
# module stem; nothing in them is host-specific, so the yeast case is built here rather
# than added to the bacterial case list.
CASE = Bacterial(
    AdapterCase(
        RnaseqDong2021Adapter,
        "rnaseq_dong2021_adapter.yaml",
        Shape("rnaseq expression phenotype", crispr=True),
        RnaseqDong2021Dataset,
    ),
    "dong2021_adapter",
)


def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """16 node and 14 edge methods: perturbation and CRISPR construct lanes, no
    environment-perturbation lane, memory_reduction_factor 1.0 on every chunked method.
    """
    assert_construction(CASE.case, monkeypatch, capsys)


def test_init_refuses_a_missing_conf_before_wandb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert_missing_conf(CASE.case, adapter_module, monkeypatch)


def test_conf_methods_are_registered_and_their_classes_declared() -> None:
    assert_conf_registered_and_declared(CASE)


def test_kg_manifest_resolves_the_dataset_to_its_own_module_and_conf() -> None:
    assert_gate_resolves_own_files(CASE)


def test_the_three_cassettes_give_three_distinct_activation_construct_nodes() -> None:
    """Each integrated cassette is its own construct node, under the released name.

    RFC4 and RPS18B carry the one Activation spacer Table S2 lists for them; SNZ3 has
    seven and the paper does not say which was integrated, so its node has no spacer.
    """
    targets = ("SNZ3", "RFC4", "RPS18B")
    constructs = [activation_construct(t) for t in targets]
    assert [activation_perturbation(t).crispr for t in targets] == constructs
    nodes = [CellAdapter._crispr_construct_node_from(c) for c in constructs]
    assert len({node.get_id() for node in nodes}) == 3
    assert len({node.get_properties()["effector"] for node in nodes}) == 1
    guides = [c.guide_sequence for c in constructs]
    assert guides[0] is None
    assert all(isinstance(g, str) and g for g in guides[1:])
    assert all("serialized_data" not in node.get_properties() for node in nodes)


@pytest.mark.data
def test_dev_store_emits_a_closed_declared_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert_dev_store_graph(CASE, monkeypatch)
