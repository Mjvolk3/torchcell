# tests/torchcell/adapters/test_sun2013_adapter.py
# [[tests.torchcell.adapters.test_sun2013_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_sun2013_adapter.py
"""``torchcell.adapters.sun2013_adapter`` and the ``mrna turnover phenotype`` node class.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``: an
mRNA turnover phenotype, perturbation nodes for the 46 kanMX deletions and the
environment-perturbation pair for the four drug time points.

The node class is new with this dataset, so its three ``CellAdapter`` methods are
tested here on schema-valid phenotypes: every dict is one JSON string, a contrast block
and the global fold summary are the JSON of their ``model_dump``, a field a reference
does not carry is ``None``, and equal reference phenotypes give one node.
"""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from typing import Any, cast

import pytest

import torchcell.adapters.sun2013_adapter as _init_module
import torchcell.datamodels.schema as s
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.sun2013_adapter import MrnaTurnoverSun2013Adapter
from torchcell.datasets.scerevisiae.sun2013 import (
    CONFIDENCE_LEVEL_GAP,
    INTERVAL_METHOD_GAP,
    P_VALUE_ADJUSTMENT_GAP,
    RATE_UNIT_GAP,
    REFERENCE_CONTRAST_GAPS,
    TEST_NAME_GAP,
    MrnaTurnoverSun2013Dataset,
)

_INIT_CASES = [
    AdapterCase(
        MrnaTurnoverSun2013Adapter,
        "mrna_turnover_sun2013_adapter.yaml",
        Shape("mrna turnover phenotype", perturbation=True, env_perturbation=True),
        MrnaTurnoverSun2013Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    ``MrnaTurnoverSun2013Adapter`` loads ``conf/mrna_turnover_sun2013_adapter.yaml``:
    the mRNA turnover phenotype and its reference, perturbation nodes, the
    environment-perturbation pair and ``memory_reduction_factor`` 1.0 on every chunked
    method, checked against the dataset ``dataset_adapter_map`` pairs it with.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)


# --------------------------------------------------------------------------- #
# the `mrna turnover phenotype` node class
# --------------------------------------------------------------------------- #
def _phenotype(*, reference: bool, rate: float = 0.0625) -> s.MRNATurnoverPhenotype:
    """A two-gene phenotype shaped like a stored Sun 2013 side.

    ``YAL002W`` has levels and no rate, the ragged key the leaf allows. Both sides
    have one shape: the contrast statistics live on the contrast leaf, not here.
    """
    return s.MRNATurnoverPhenotype(
        mrna_degradation_rate={"YAL001C": rate},
        mrna_degradation_rate_lower={"YAL001C": 0.03125},
        mrna_degradation_rate_upper={"YAL001C": 0.125},
        total_level={"YAL001C": 8.0, "YAL002W": 2.0},
        total_level_lower={"YAL001C": 4.0},
        total_level_upper={"YAL001C": 16.0},
        labeled_level={"YAL001C": 1.0, "YAL002W": 0.5},
        labeled_level_lower={"YAL001C": 0.5},
        labeled_level_upper={"YAL001C": 2.0},
        measurement_type="cdta_4su_labeling_microarray_median_over_replicates",
        rate_time_unit=None,
        labeling_time_minutes=6.0,
        n_replicates=2,
        provenance_gaps=[RATE_UNIT_GAP, CONFIDENCE_LEVEL_GAP, INTERVAL_METHOD_GAP],
    )


def _sha(model: Any) -> str:
    return hashlib.sha256(json.dumps(model.model_dump()).encode("utf-8")).hexdigest()


def _adapter(index: list[Any] | None = None) -> CellAdapter:
    adapter = CellAdapter.__new__(CellAdapter)
    if index is not None:
        adapter.dataset = cast(Any, SimpleNamespace(experiment_reference_index=index))
    return adapter


def _chunked_node(phenotype: s.MRNATurnoverPhenotype) -> Any:
    handler = cast(Any, CellAdapter._mrna_turnover_phenotype_node).__wrapped__
    record = {"experiment": SimpleNamespace(phenotype=phenotype)}
    return handler(_adapter(), record, "mrna turnover phenotype (chunked)")


def _properties(node: Any) -> dict[str, Any]:
    """The projected fields: BioCypher adds the node id and preferred id to them."""
    properties = dict(node.get_properties())
    assert properties.pop("id") == node.get_id()
    assert properties.pop("preferred_id") == node.get_preferred_id()
    return properties


_SHARED: dict[str, Any] = {
    "graph_level": "node",
    "label_name": "mrna_degradation_rate",
    "label_statistic_name": None,
    "mrna_degradation_rate": '{"YAL001C": 0.0625}',
    "mrna_degradation_rate_lower": '{"YAL001C": 0.03125}',
    "mrna_degradation_rate_upper": '{"YAL001C": 0.125}',
    "total_level": '{"YAL001C": 8.0, "YAL002W": 2.0}',
    "total_level_lower": '{"YAL001C": 4.0}',
    "total_level_upper": '{"YAL001C": 16.0}',
    "labeled_level": '{"YAL001C": 1.0, "YAL002W": 0.5}',
    "labeled_level_lower": '{"YAL001C": 0.5}',
    "labeled_level_upper": '{"YAL001C": 2.0}',
    "confidence_level": None,
    "interval_method": None,
    "measurement_type": "cdta_4su_labeling_microarray_median_over_replicates",
    "rate_time_unit": None,
    "labeling_time_minutes": 6.0,
    "n_replicates": 2,
    "replicate_id": None,
}


def test_mrna_turnover_phenotype_node_projects_every_field_but_the_gaps() -> None:
    """The sample side: dicts as JSON strings, scalars as they are."""
    phenotype = _phenotype(reference=False)
    node = _chunked_node(phenotype)
    pid = _sha(phenotype)
    assert (node.get_id(), node.get_label(), node.get_preferred_id()) == (
        pid,
        "mrna turnover phenotype",
        f"phenotype_{pid}",
    )
    properties = _properties(node)
    assert properties == _SHARED
    assert not [name for name in properties if "contrast" in name or "fold" in name]
    assert set(properties) == set(s.MRNATurnoverPhenotype.model_fields) - {
        "provenance_gaps"
    }


def test_mrna_turnover_phenotype_node_leaves_absent_fields_null() -> None:
    """A rate-only phenotype: every optional vector and interval is ``None``."""
    phenotype = s.MRNATurnoverPhenotype(
        mrna_degradation_rate={"YAL001C": 0.0625},
        measurement_type="m",
        rate_time_unit="per_minute",
        labeling_time_minutes=6.0,
        n_replicates=3,
        replicate_id="r1",
    )
    properties = _properties(_chunked_node(phenotype))
    assert properties == {
        "graph_level": "node",
        "label_name": "mrna_degradation_rate",
        "label_statistic_name": None,
        "mrna_degradation_rate": '{"YAL001C": 0.0625}',
        "mrna_degradation_rate_lower": None,
        "mrna_degradation_rate_upper": None,
        "total_level": None,
        "total_level_lower": None,
        "total_level_upper": None,
        "labeled_level": None,
        "labeled_level_lower": None,
        "labeled_level_upper": None,
        "confidence_level": None,
        "interval_method": None,
        "measurement_type": "m",
        "rate_time_unit": "per_minute",
        "labeling_time_minutes": 6.0,
        "n_replicates": 3,
        "replicate_id": "r1",
    }


def test_mrna_turnover_reference_nodes_are_one_per_distinct_phenotype() -> None:
    """Three index entries, two distinct reference phenotypes: two nodes, in order."""
    first = _phenotype(reference=True)
    second = _phenotype(reference=True, rate=0.09375)
    index = [
        SimpleNamespace(reference=SimpleNamespace(phenotype_reference=phenotype))
        for phenotype in (first, second, _phenotype(reference=True))
    ]
    nodes = _adapter(index)._get_mrna_turnover_phenotype_reference_nodes()
    assert [node.get_id() for node in nodes] == [_sha(first), _sha(second)]
    assert {(node.get_label(), node.get_preferred_id()) for node in nodes} == {
        ("mrna turnover phenotype", "mrna turnover phenotype")
    }
    assert _properties(nodes[0]) == _SHARED
    assert _properties(nodes[1])["mrna_degradation_rate"] == '{"YAL001C": 0.09375}'


# --------------------------------------------------------------------------- #
# the `mrna turnover contrast phenotype` node class
# --------------------------------------------------------------------------- #
_BLOCKS = (
    "mrna_degradation_rate_contrast",
    "total_level_contrast",
    "labeled_level_contrast",
)
_CONTRAST_JSON = (
    '{"fold_change": {"YAL001C": 2.0}, "fold_change_normalized": {"YAL001C": 1.5}, '
    '"log_fold_change": {"YAL001C": 0.585}, "t_statistic": {"YAL001C": 3.25}, '
    '"p_value": {"YAL001C": 0.01}, "p_value_adjusted": {"YAL001C": 0.04}, '
    '"log_odds": {"YAL001C": -1.5}, "call": {"YAL001C": "not"}}'
)


def _contrast() -> s.MRNAContrastStatistics:
    return s.MRNAContrastStatistics(
        fold_change={"YAL001C": 2.0},
        fold_change_normalized={"YAL001C": 1.5},
        log_fold_change={"YAL001C": 0.585},
        t_statistic={"YAL001C": 3.25},
        p_value={"YAL001C": 0.01},
        p_value_adjusted={"YAL001C": 0.04},
        log_odds={"YAL001C": -1.5},
        call={"YAL001C": s.MRNAContrastCall.not_significant},
    )


def _summary() -> s.MRNAGlobalFoldSummary:
    return s.MRNAGlobalFoldSummary(
        condition="ccr4",
        reference="WT",
        theoretical_total_level_fold=1.25,
        total_level_fold=1.5,
        total_level_fold_sd=0.25,
        labeled_level_fold=0.5,
        labeled_level_fold_sd=0.125,
        labeled_to_total_ratio_fold=0.375,
        labeled_to_total_ratio_fold_sd=0.0625,
        degradation_rate_fold=0.25,
        degradation_rate_fold_sd=0.03125,
        half_life_fold=4.0,
        half_life_fold_sd=0.5,
        synthesis_rate_fold=0.75,
        synthesis_rate_fold_sd=0.125,
    )


def _contrast_phenotype(
    *, reference: bool, label: str = "ccr4 vs WT"
) -> s.MRNATurnoverContrastPhenotype:
    """A stored Sun 2013 contrast side: blocks on the sample, gaps on the reference."""
    if reference:
        return s.MRNATurnoverContrastPhenotype(
            measurement_type="toy_contrast",
            contrast_label=label,
            mrna_degradation_rate_contrast=None,
            total_level_contrast=None,
            labeled_level_contrast=None,
            n_replicates_condition=2,
            n_replicates_reference=2,
            provenance_gaps=list(REFERENCE_CONTRAST_GAPS),
        )
    return s.MRNATurnoverContrastPhenotype(
        measurement_type="toy_contrast",
        contrast_label=label,
        mrna_degradation_rate_contrast=_contrast(),
        total_level_contrast=_contrast(),
        labeled_level_contrast=_contrast(),
        global_fold_summary=_summary(),
        n_replicates_condition=2,
        n_replicates_reference=2,
        provenance_gaps=[TEST_NAME_GAP, P_VALUE_ADJUSTMENT_GAP],
    )


_CONTRAST_SHARED: dict[str, Any] = {
    "graph_level": "node",
    "label_name": "mrna_degradation_rate_contrast",
    "label_statistic_name": None,
    "measurement_type": "toy_contrast",
    "contrast_label": "ccr4 vs WT",
    "test_name": None,
    "p_value_adjustment_method": None,
    "n_replicates_condition": 2,
    "n_replicates_reference": 2,
}


def test_contrast_phenotype_node_projects_every_field_but_the_gaps() -> None:
    """The sample side: each block and the summary row as one JSON string."""
    phenotype = _contrast_phenotype(reference=False)
    handler = cast(Any, CellAdapter._mrna_turnover_contrast_phenotype_node).__wrapped__
    record = {"experiment": SimpleNamespace(phenotype=phenotype)}
    node = handler(_adapter(), record, "mrna turnover contrast phenotype (chunked)")
    pid = _sha(phenotype)
    assert (node.get_id(), node.get_label(), node.get_preferred_id()) == (
        pid,
        "mrna turnover contrast phenotype",
        f"phenotype_{pid}",
    )
    properties = _properties(node)
    assert properties == {
        **_CONTRAST_SHARED,
        **dict.fromkeys(_BLOCKS, _CONTRAST_JSON),
        "global_fold_summary": json.dumps(_summary().model_dump(mode="json")),
    }
    assert json.loads(properties["global_fold_summary"])["half_life_fold"] == 4.0
    assert set(properties) == set(s.MRNATurnoverContrastPhenotype.model_fields) - {
        "provenance_gaps"
    }


def test_contrast_reference_nodes_carry_no_block_and_are_one_per_phenotype() -> None:
    """Three index entries, two distinct reference phenotypes: two nodes, in order."""
    first = _contrast_phenotype(reference=True)
    second = _contrast_phenotype(reference=True, label="air1 vs WT")
    index = [
        SimpleNamespace(reference=SimpleNamespace(phenotype_reference=phenotype))
        for phenotype in (first, second, _contrast_phenotype(reference=True))
    ]
    nodes = _adapter(index)._get_mrna_turnover_contrast_phenotype_reference_nodes()
    assert [node.get_id() for node in nodes] == [_sha(first), _sha(second)]
    assert {(node.get_label(), node.get_preferred_id()) for node in nodes} == {
        ("mrna turnover contrast phenotype", "mrna turnover contrast phenotype")
    }
    assert _properties(nodes[0]) == {
        **_CONTRAST_SHARED,
        **dict.fromkeys(_BLOCKS),
        "global_fold_summary": None,
    }
    assert _properties(nodes[1])["contrast_label"] == "air1 vs WT"
