# tests/torchcell/trainers/test_048_train_isoprenol_cgt.py
# [[tests.torchcell.trainers.test_048_train_isoprenol_cgt]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/trainers/test_048_train_isoprenol_cgt.py
"""Label selection in the 048 isoprenol trainer's target decode.

``experiments/048-pputida-isoprenol-cgt/scripts/train_isoprenol_cgt.py`` is a script,
not a package module, so it is loaded by path with ``dotenv.load_dotenv`` stubbed and
the two environment variables its import reads supplied by the test.

``titer_targets`` used to average EVERY value of a sample through
``phenotype_values_batch`` without reading ``phenotype_type_indices``. On the
titer-only store that is the titer, because a sample holds one value. On the proteome
co-head store a sample holds one titer and over a thousand protein percentages, so the
same code returns their mean and trains and scores the model against a number that is
neither. The tests below pin the fix: a two-label batch decodes the SAME titer as the
one-label batch of the same cultures, and the mean over both labels, which is what the
old code returned, is a different number.

The proteome target is not decoded from the COO at all: a dict-valued label flattens
key-sorted with its keys discarded and the key set differs per culture, so the
alignment is written by the graph processor into ``gene.proteome_values`` /
``gene.proteome_mask``. ``proteome_targets`` reads those back as ``[B, F]``, which is
pinned here too.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch
from torch_geometric.data import HeteroData

SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "experiments"
    / "048-pputida-isoprenol-cgt"
    / "scripts"
    / "train_isoprenol_cgt.py"
)

#: The three cultures' titers, in ug/mL. A zero is a legitimate titer here.
TITERS = [100.0, 250.0, 0.0]


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ModuleType:
    """The 048 trainer loaded by path, with ``load_dotenv`` a no-op."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("EXPERIMENT_ROOT", str(tmp_path / "experiments"))
    spec = importlib.util.spec_from_file_location("train_isoprenol_cgt_048", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "train_isoprenol_cgt_048", module)
    spec.loader.exec_module(module)
    return module


def _titer_only() -> HeteroData:
    """Three cultures on the titer-only store: one value each."""
    batch = HeteroData()
    gene = batch["gene"]
    gene.phenotype_values = torch.tensor(TITERS)
    gene.phenotype_type_indices = torch.tensor([0, 0, 0])
    gene.phenotype_values_batch = torch.tensor([0, 1, 2])
    gene.phenotype_types = [["titer"], ["titer"], ["titer"]]
    batch.num_graphs = 3  # a collated PyG Batch carries it
    return batch


def _titer_and_proteome() -> HeteroData:
    """The same three cultures on the paired store.

    Culture 0 carries two protein percentages, culture 1 one, culture 2 none, which
    is the real shape: 1,407 of the 1,416 campaign cultures pair and the counts vary
    per culture. The protein values are deliberately far from the titers, so a decode
    that mixes the labels cannot accidentally agree.
    """
    batch = HeteroData()
    gene = batch["gene"]
    gene.phenotype_values = torch.tensor(
        [TITERS[0], 0.5, 1.5, TITERS[1], 2.0, TITERS[2]]
    )
    gene.phenotype_type_indices = torch.tensor([0, 1, 1, 0, 1, 0])
    gene.phenotype_values_batch = torch.tensor([0, 0, 0, 1, 1, 2])
    gene.phenotype_types = [
        ["titer", "protein_abundance"],
        ["titer", "protein_abundance"],
        ["titer", "protein_abundance"],
    ]
    batch.num_graphs = 3
    return batch


def test_two_label_batch_decodes_the_one_label_titer(script: ModuleType) -> None:
    """The titer target is the same with and without a proteome label in the batch."""
    one, one_mask = script.titer_targets(_titer_only())
    two, two_mask = script.titer_targets(_titer_and_proteome())
    assert one.tolist() == [[t] for t in TITERS]
    assert two.tolist() == one.tolist()
    assert one_mask.tolist() == [[True], [True], [True]]
    assert two_mask.tolist() == one_mask.tolist()


def test_the_unselected_decode_would_have_returned_a_different_number(
    script: ModuleType,
) -> None:
    """The mean over every value of a sample, the old decode, is not the titer.

    Pins what the fix is worth: on culture 0 the old code returned (100 + 0.5 + 1.5)/3
    = 34.0 and on culture 1 (250 + 2)/2 = 126.0, both of which would have been trained
    on and scored as titers with no error anywhere.
    """
    batch = _titer_and_proteome()
    gene = batch["gene"]
    values = gene.phenotype_values.float()
    rows = gene.phenotype_values_batch.long()
    totals = torch.zeros(3).index_add_(0, rows, values)
    counts = torch.zeros(3).index_add_(0, rows, torch.ones_like(values))
    unselected = (totals / counts).tolist()
    assert unselected == [34.0, 126.0, 0.0]
    selected, _ = script.titer_targets(batch)
    assert selected.view(-1).tolist() != unselected


def test_label_columns_are_read_per_graph(script: ModuleType) -> None:
    """A value's label is ``phenotype_types[b][type_index]``, per graph.

    Collation leaves the type indices LOCAL to each graph, so a graph that lists its
    phenotypes in the other order has the titer at another column and the decode has
    to follow it rather than assume a constant.
    """
    batch = _titer_and_proteome()
    gene = batch["gene"]
    gene.phenotype_types = [
        ["protein_abundance", "titer"],
        ["titer", "protein_abundance"],
        ["titer", "protein_abundance"],
    ]
    gene.phenotype_type_indices = torch.tensor([1, 0, 0, 0, 1, 0])
    assert script.label_columns(gene, "titer", 3).tolist() == [1, 0, 0]
    target, mask = script.titer_targets(batch)
    assert target.tolist() == [[t] for t in TITERS]
    assert mask.tolist() == [[True], [True], [True]]


def test_a_batch_whose_graph_lists_no_titer_raises(script: ModuleType) -> None:
    """A missing label is an error, not a zero row."""
    batch = _titer_only()
    batch["gene"].phenotype_types = [["titer"], ["protein_abundance"], ["titer"]]
    with pytest.raises(ValueError, match="phenotypes"):
        script.titer_targets(batch)


def test_proteome_targets_read_the_aligned_rows_and_the_mask(
    script: ModuleType,
) -> None:
    """``[B, F]`` log1p-standardized target and its observed mask.

    Culture 2 carries no proteome, so its mask row is all False and its target row is
    whatever standardizing log1p(0) gives: meaningless, and masked out. That is why
    the mask is carried per sample rather than assumed.
    """
    batch = HeteroData()
    gene = batch["gene"]
    gene.proteome_values = torch.tensor([1.0, 3.0, 0.5, 0.0, 0.0, 0.0])
    gene.proteome_mask = torch.tensor([True, True, True, True, False, False])
    batch.num_graphs = 2
    mean = torch.zeros(3)
    std = torch.ones(3)
    target, mask = script.proteome_targets(batch, mean, std)
    assert target.shape == (2, 3)
    assert mask.tolist() == [[True, True, True], [True, False, False]]
    assert torch.allclose(target[0], torch.log1p(torch.tensor([1.0, 3.0, 0.5])))


def test_masked_mse_sums_over_observed_entries_only(script: ModuleType) -> None:
    """Returns ``(sum of squared error, count)``, so an epoch means over entries."""
    prediction = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    target = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
    mask = torch.tensor([[True, False], [True, True]])
    error, count = script.masked_mse(prediction, target, mask)
    assert float(error) == 1.0 + 9.0 + 16.0
    assert int(count) == 3


def test_masked_mse_of_an_unobserved_batch_contributes_nothing(
    script: ModuleType,
) -> None:
    """No observed entry gives 0 and 0, which the loss divides to exactly 0."""
    prediction = torch.tensor([[5.0, 5.0]])
    target = torch.tensor([[0.0, 0.0]])
    mask = torch.tensor([[False, False]])
    error, count = script.masked_mse(prediction, target, mask)
    assert float(error) == 0.0
    assert int(count) == 0
    assert float(error / count.clamp(min=1)) == 0.0
