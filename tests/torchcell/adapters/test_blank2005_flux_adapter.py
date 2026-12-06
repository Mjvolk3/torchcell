# tests/torchcell/adapters/test_blank2005_flux_adapter.py
# [[tests.torchcell.adapters.test_blank2005_flux_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_blank2005_flux_adapter.py
"""``torchcell/adapters/blank2005_flux_adapter.py``: the conf it loads, the pairing in
``dataset_adapter_map``, and the graph it emits from a hermetic build of the loader.

Blank 2005 (Additional data file 3): 37 released net-flux maps, one kanMX4 deletion per
record served as ``perturbation``, the ``HO`` sheet's map as the reference, and no
temperature node because the labeling culture states none.
"""

from __future__ import annotations

import gc
import json
import os.path as osp
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import xlrd

import torchcell.adapters.blank2005_flux_adapter as adapter_module
import torchcell.datasets.scerevisiae.blank2005 as m
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
    install_recorder,
)
from tests.torchcell.adapters.test_vanacloig2022_adapter import (
    adapter_method_names,
    conf_methods,
)
from tests.torchcell.datasets.scerevisiae.test_blank2005 import (
    ADH3_GLC,
    GLC_KEY,
    HO_GLC,
    _book,
)
from torchcell.adapters.blank2005_flux_adapter import FluxBlank2005Adapter
from torchcell.datasets.scerevisiae.blank2005 import FluxBlank2005Dataset
from torchcell.knowledge_graphs.dataset_adapter_map import dataset_adapter_map

CONF = osp.join(
    osp.dirname(osp.abspath(adapter_module.__file__)),
    "conf",
    "flux_blank2005_adapter.yaml",
)
CASE = AdapterCase(
    FluxBlank2005Adapter,
    "flux_blank2005_adapter.yaml",
    Shape("flux phenotype"),
    FluxBlank2005Dataset,
)


def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert_construction(CASE, monkeypatch, capsys)


def test_init_refuses_a_missing_conf_before_wandb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert_missing_conf(CASE, adapter_module, monkeypatch)


def test_every_configured_method_exists_in_the_adapter_tables() -> None:
    node_names, edge_names = adapter_method_names()
    conf_nodes, conf_edges = conf_methods(CONF)
    assert set(conf_nodes) <= node_names, set(conf_nodes) - node_names
    assert set(conf_edges) <= edge_names, set(conf_edges) - edge_names
    assert "flux phenotype (chunked)" in conf_nodes
    assert "flux phenotype reference" in conf_nodes
    assert "perturbation (chunked)" in conf_nodes
    assert "environment perturbation (chunked)" not in conf_nodes


def test_the_dataset_is_paired_with_this_adapter_and_is_a_yeast_dataset() -> None:
    assert dataset_adapter_map[FluxBlank2005Dataset] is FluxBlank2005Adapter
    assert FluxBlank2005Dataset.organism.value == "scerevisiae"


def test_adapter_emits_one_closed_graph_from_the_37_sheets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """37 experiments on one reference and one CEN.PK113-7D genome node; each genotype
    one kanMX deletion; the released flux of reaction 1 reaches the phenotype node; the
    ``HO`` record's phenotype is the reference's (one content id for both); no
    temperature node; no edge points at a node the adapter did not emit.
    """
    monkeypatch.delenv("TC_DATA_URL", raising=False)
    install_recorder(monkeypatch)
    book = _book()
    monkeypatch.setattr(xlrd, "open_workbook", lambda path: book)
    monkeypatch.setattr(m, "verify_raw_files", lambda raw_dir, pins: None)
    root = tmp_path / "flux_blank2005"
    (root / "raw").mkdir(parents=True)
    (root / "raw" / m.WORKBOOK_NAME).write_bytes(b"placeholder: the reader is stubbed")
    dataset = FluxBlank2005Dataset(root=str(root))
    assert len(dataset) == 37
    adapter = FluxBlank2005Adapter(
        dataset=dataset,
        process_workers=1,
        io_workers=1,
        chunk_size=37,
        loader_batch_size=37,
    )
    try:
        nodes = list(adapter.get_nodes())
        edges = list(adapter.get_edges())
    finally:
        gc.unfreeze()
        dataset.close_lmdb()
    by_label: dict[str, list[Any]] = {}
    for node in nodes:
        by_label.setdefault(node.get_label(), []).append(node)
    assert {label: len(found) for label, found in by_label.items()} == {
        "experiment reference": 1,
        "genome": 1,
        "experiment": 37,
        "interned constant": 37,
        "genotype": 37,
        "perturbation": 37,
        "environment": 38,
        "media": 38,
        "flux phenotype": 38,
        "dataset": 1,
        "publication": 37,
    }
    genome = by_label["genome"][0].get_properties()
    assert (genome["strain"], genome["assembly_set"]) == (
        "CEN.PK113-7D",
        "scerevisiae_CENPK113-7D_ASM257140v2",
    )
    perturbations = [n.get_properties() for n in by_label["perturbation"]]
    assert {p["perturbation_type"] for p in perturbations} == {"kanmx_deletion"}
    assert [p["perturbed_gene_name"] for p in perturbations] == [
        spec.sheet for spec in m.STRAINS
    ]
    assert {p["perturbed_gene_name"]: p["systematic_gene_name"] for p in perturbations}[
        "SOL2"
    ] == "YCR073W-A"

    phenotypes = [n.get_properties() for n in by_label["flux phenotype"]]
    assert {p["measurement_type"] for p in phenotypes} == {m.MEASUREMENT_TYPE}
    assert {p["confidence_level"] for p in phenotypes} == {None}
    glucose = Counter(json.loads(p["net_flux"])[GLC_KEY] for p in phenotypes)
    assert glucose[ADH3_GLC[0]] == 1
    # The HO sheet is stored as a record AND as the reference: two nodes, one id.
    assert glucose[HO_GLC[0]] == 2
    assert len({n.get_id() for n in by_label["flux phenotype"]}) == 37
    adh3 = next(
        p for p in phenotypes if json.loads(p["net_flux"])[GLC_KEY] == ADH3_GLC[0]
    )
    assert json.loads(adh3["net_flux_lower"])[GLC_KEY] == ADH3_GLC[0] - ADH3_GLC[1]
    assert json.loads(adh3["net_flux_upper"])[GLC_KEY] == ADH3_GLC[0] + ADH3_GLC[1]
    assert all(len(json.loads(p["net_flux"])) == 34 for p in phenotypes)

    assert Counter(e.get_label() for e in edges) == {
        "experiment reference member of": 1,
        "experiment member of": 37,
        "experiment reference of": 37,
        "genotype member of": 37,
        "perturbation member of": 37,
        "environment member of": 38,
        "phenotype member of": 38,
        "media member of": 37,
        "genome member of": 1,
        "mentions": 37,
    }
    node_ids = {n.get_id() for n in nodes}
    assert [
        e.get_label()
        for e in edges
        if e.get_source_id() not in node_ids or e.get_target_id() not in node_ids
    ] == []
