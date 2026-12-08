# tests/torchcell/adapters/test_kochanowski2017_promoter_activity_adapter.py
# [[tests.torchcell.adapters.test_kochanowski2017_promoter_activity_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_kochanowski2017_promoter_activity_adapter.py
"""``torchcell/adapters/kochanowski2017_promoter_activity_adapter.py``: the conf it loads, the gate's view of it, and
(``--data``) the graph it emits from its dev-tree LMDB.

Kochanowski 2017 Tables EV3 and EV5: 5,612 ``PromoterActivityExperiment`` records. Every genotype
carries the promoter-GFP reporter plasmid and 72 add the crp deletion, so the
perturbation pair is enabled. Every environment
carries a perturbation, so the environment-perturbation pair is enabled.
"""

from __future__ import annotations

import pytest
import yaml

from tests.torchcell.adapters._adapter_init_harness import (
    assert_construction,
    assert_missing_conf,
)
from tests.torchcell.adapters._bacterial_adapter_cases import (
    REPO_ROOT,
    adapter_module,
    assert_conf_registered_and_declared,
    assert_dev_store_graph,
    assert_gate_resolves_own_files,
    case_for,
)
from torchcell.datasets.ecoli.kochanowski2017 import (
    PromoterActivityKochanowski2017Dataset,
)

CASE = case_for(PromoterActivityKochanowski2017Dataset)


def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert_construction(CASE.case, monkeypatch, capsys)


def test_init_refuses_a_missing_conf_before_wandb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert_missing_conf(CASE.case, adapter_module(CASE), monkeypatch)


def test_conf_methods_are_registered_and_their_classes_declared() -> None:
    assert_conf_registered_and_declared(CASE)


def test_kg_manifest_resolves_the_dataset_to_its_own_module_and_conf() -> None:
    assert_gate_resolves_own_files(CASE)


def test_conf_serves_its_phenotype_and_the_axes_its_records_carry() -> None:
    """One phenotype family; the genotype pair only where a genotype is edited."""
    assert CASE.module == "kochanowski2017_promoter_activity_adapter"
    assert CASE.case.conf_name == "promoter_activity_kochanowski2017_adapter.yaml"
    conf = yaml.safe_load(
        (REPO_ROOT / "torchcell/adapters/conf" / CASE.case.conf_name).read_text(
            encoding="utf-8"
        )
    )
    names = [
        m["method_name"]
        for m in conf["cell_adapter"]["node_methods"]
        + conf["cell_adapter"]["edge_methods"]
    ]
    assert [n for n in names if n.endswith("phenotype (chunked)")] == [
        "promoter activity phenotype (chunked)"
    ]
    assert [n for n in names if n.endswith("phenotype reference")] == [
        "promoter activity phenotype reference"
    ]
    assert [n for n in names if n.startswith("perturbation")] == [
        "perturbation (chunked)",
        "perturbation to genotype (chunked)",
    ]
    assert [n for n in names if n.startswith("environment perturbation")] == [
        "environment perturbation (chunked)",
        "environment perturbation reference",
        "environment perturbation to environment (chunked)",
        "environment perturbation to environment reference",
    ]
    assert [n for n in names if "crispr" in n] == []
    assert CASE.case.shape.perturbation is True
    assert CASE.case.shape.env_perturbation is True


@pytest.mark.data
def test_dev_store_emits_a_closed_declared_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert_dev_store_graph(CASE, monkeypatch)
