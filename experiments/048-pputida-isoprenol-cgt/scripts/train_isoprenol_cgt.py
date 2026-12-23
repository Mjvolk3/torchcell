# experiments/048-pputida-isoprenol-cgt/scripts/train_isoprenol_cgt.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.train_isoprenol_cgt]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/train_isoprenol_cgt
"""Train the P. putida isoprenol CGT with the metabolic module.

The entry point for experiment 048. The data objects it consumes are assembled by
``pputida_cgt_data.py`` beside this file; this file is the model, the loss, the
splits it trains on and the table it reports. Run it with ``--print-data`` to see
the cell graph, one record and one batch before any training starts, which is the
quickest way to check what the model is actually being handed.

``--task-split <name>`` is the regime to use from 2026-12-18 on: one of the 43
PINNED splits of the benchmark task, read from
``torchcell/tasks/data/pputida-isoprenol-titer-carruthers2025.splits.csv.gz`` and
joined to this build on each culture's ``<replicate_id>@<cycle>`` key. With it,
``--refit`` runs the task's own forward protocol, which is the protocol a result
on a ``dbtl_r<k>`` split is reported under:

1. train on ``train`` and choose the stopping epoch on ``val``,
2. reinitialize at the same seed and train on ``refit``, which is train and
   validation together, for exactly that many epochs,
3. score ``test`` once with the refit model.

The phase-1 model's test score is reported beside it, labeled as the no-refit
variant, so the refit's effect is measured rather than assumed. Both phases log
train and validation loss on one axis to W&B at every epoch.

The two older regimes below predate the task and are kept because every number in
[[experiments.048-pputida-isoprenol-cgt.low-data-feasibility-goal]] was measured
under them. They split the 1,416 per-culture records of the KG 5.0 build, not the
465 per-design records the trial ran on, so their numbers are NOT comparable with
that note's.

``--split design``
    Random 0.8/0.1/0.1 over CRISPRi **designs**, never over records. A design
    measured in two DBTL cycles is two records, so a record-level split would
    put the same guide array in train and test.

``--split cycle``
    Train on cycles 0 to 4, select on cycle 5, test on cycle 6. This is the
    "predict the next cycle from the previous ones" arm. Cycle 6 is the
    campaign's last and widest cycle, so cycle 5's score is reported beside it
    rather than instead of it.

``--proteome-cohead`` adds a SECOND head: the Carruthers campaign proteome, 1,016
proteins quantified in every one of the 1,407 paired cultures, predicted by the
backbone's inherited ``per_gene`` readout while the titer head is predicted from the
same trunk. The step loss becomes ``titer_mse + w * proteome_mse + graph_reg``
(``--proteome-weight``), both terms masked and standardized, and the checkpoint is
still chosen on the TITER objective. The arm is an ablation, so the titer metrics
stay the comparison axis and the report carries ``arm`` so the with and without rows
of one split and seed can be grouped. The flag also selects the paired store, which
is a different query, root, aggregator and graph processor; with it off, every one of
those is the titer-only arm's.

``--fidelity-tier`` restricts training to cycles 3 to 6, the post-repair tier.
Carruthers reports 40% failure in DBTL2 from low dCas9 expression, a vector
repair that removed a redundant linker, a 25% fidelity improvement, and that
their own models after DBTL3 were trained only on post-repair data. Whether that
restriction helps us is a measurement, not an assumption, so it is an arm.

``--loss crps`` trains the titer head as a PREDICTIVE DISTRIBUTION instead of a
point: the head emits ``--quantile-atoms`` (default 32) equally weighted atoms per
record and the objective is their continuous ranked probability score against the
standardized label, which is the mean pinball loss over the midpoint levels
``q_k = (k - 1/2) / K`` applied to the sorted atoms. CRPS is a proper scoring
rule, so the central 80 percent interval is read straight off the atoms with no
post-hoc calibration step, and the point prediction is the MEDIAN of the atoms,
which keeps design-mean R-squared and Spearman comparable with every MSE run in
``results/task_splits/``. The empirical coverage of that interval is reported on
train and validation at every epoch and on test in the saved report, because an
interval whose coverage is unmeasured is an interval of unknown width: the 030
campaign's intervals had gone to 0.68 and 0.48 coverage against a nominal 0.80 by
epoch 200. ``--loss mse`` is the default and leaves the point head and every
number it produces exactly as they were.

Every run reports the lower-order nulls on the same table as the model: the
train-mean constant and ORDINARY LEAST SQUARES on the multi-hot guide vector.
OLS is the standard baseline across this program's experiments because it has no
hyperparameter: ridge's alpha and a tree ensemble's depth and iteration count are
choices somebody makes, so a model that beats them invites the question of
whether the baseline was tuned as hard as the model. OLS removes the question.
On a 465-record campaign with 401 designs, a transformer that does not beat a
linear fit on the guide identity has not earned its parameters, and that has
happened before on this stack.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import os.path as osp
import random
import sys
import time
from itertools import chain
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from dotenv import load_dotenv
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

from pputida_cgt_data import (  # noqa: E402
    PROTEOME_LABEL,
    TITER_LABEL,
    build_datamodule,
    build_dataset,
    campaign_table,
    cycle_splits,
    design_splits,
    task_splits,
)

from torchcell.metabolism.bigg_gem import BiggGEM  # noqa: E402
from torchcell.metabolism.constraints import build_gem_tensors  # noqa: E402
from torchcell.metabolism.flux_layer import FluxLayer, FluxLayerConfig  # noqa: E402
from torchcell.models.cell_graph_transformer_metabolism import (  # noqa: E402
    CellGraphTransformerMetabolism,
)

load_dotenv()

log = logging.getLogger(__name__)

EXPERIMENT_ROOT = os.environ["EXPERIMENT_ROOT"]
RESULTS = osp.join(EXPERIMENT_ROOT, "048-pputida-isoprenol-cgt", "results")

HEAD_NAME = "titer"

#: The co-head. ``per_gene`` is the INHERITED per-gene readout of the backbone
#: (``PerGeneHead``), which emits one value per gene NODE, so it needs no new model
#: code: its [B, 5729] output is gathered to the measured proteome columns.
PROTEOME_HEAD = "per_gene"

#: The isoprenol route's own metabolites, in the pinned isoprenol-augmented
#: iJN1463. These are the ``precursor_indices`` the mechanistic head reads: the
#: mevalonate/IPP-bypass intermediates from acetyl-CoA to secreted isoprenol.
#:
#:   2 accoa_c -> aacoa_c -> hmgcoa_c -> mva_c -> 5pmva_c -> 3mbut3e1yp_c
#:   -> ip_c -> ip_p -> ip_e
#:
#: Acetyl-CoA is kept because redirecting central carbon into it is what the
#: campaign's CRISPRi targets are for. The energy and redox currency of those
#: same reactions (atp, adp, coa, h, h2o, pi, nadp, nadph, co2) is left out: it
#: is shared with the whole network, so its turnover says nothing specific about
#: this route.
ISOPRENOL_ROUTE_METABOLITES: tuple[str, ...] = (
    "accoa_c",
    "aacoa_c",
    "hmgcoa_c",
    "mva_c",
    "5pmva_c",
    "3mbut3e1yp_c",
    "ip_c",
    "ip_p",
    "ip_e",
)

#: The isoprenol secretion reaction. Its flux is the GEM's own statement of
#: product formation, and the dense term of the mechanistic head can read it.
ISOPRENOL_EXCHANGE = "EX_ip_e"

#: The central mass of the reported predictive interval. 0.80 is the nominal
#: coverage every CRPS number in this experiment is reported against, so the
#: interval's empirical share is read as calibrated or not rather than quoted on
#: its own.
NOMINAL_COVERAGE = 0.80


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch, and make cudnn deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def label_columns(gene: Any, label: str, size: int) -> torch.Tensor:
    """Per-graph position of ``label`` in that graph's ``phenotype_types``.

    ``phenotype_type_indices`` is positional and LOCAL to each graph, and collation
    leaves ``phenotype_types`` as a per-graph list of lists (a single-graph batch
    collates to a flat list of strings instead). A value's label is therefore
    ``phenotype_types[b][type_index]`` and nothing else, so selecting one label
    means comparing against a per-graph column rather than a constant.
    """
    types = gene["phenotype_types"]
    per_graph = (
        [list(types)]
        if len(types) > 0 and isinstance(types[0], str)
        else [list(names) for names in types]
    )
    if len(per_graph) != size:
        raise ValueError(
            f"the batch carries {len(per_graph)} phenotype_types lists for "
            f"{size} graphs; the label of a value could not be read"
        )
    columns = []
    for names in per_graph:
        if label not in names:
            raise ValueError(
                f"a graph of this batch lists phenotypes {names} and not {label!r}"
            )
        columns.append(names.index(label))
    return torch.tensor(columns, dtype=torch.long)


def titer_targets(batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Each sample's titer as ``[B, 1]``, with a mask of which rows carry one.

    **The titer is selected by its label, not taken as every value in the sample.**
    ``phenotype_values`` is the concatenation over every phenotype of every record
    the sample aggregates, so on the proteome co-head store a sample's values are
    one titer and ~1,443 protein percentages. Averaging the lot, which is what
    reading ``phenotype_values`` without ``phenotype_type_indices`` does, returns a
    number that is neither the titer nor the proteome and would have trained and
    scored the model against it with no error anywhere. The selection is correct on
    the titer-only store too, where it keeps every value and is therefore the same
    computation that store always did.

    The values of the selected label are averaged per sample through
    ``phenotype_values_batch``, not assigned. The difference is not cosmetic: a
    sample that aggregated two records of one label would otherwise keep whichever
    came last while the null baselines are fit on the group mean, so the model and
    its baselines would be scored against different numbers.

    The mask exists because a zero is a legitimate titer here: the record table's
    minimum is 0.00 ug/mL, so a zero-filled row cannot be read as missing.
    """
    gene = batch["gene"]
    size = int(batch.num_graphs)
    all_values = gene.phenotype_values.float()
    all_rows = gene.phenotype_values_batch.long()
    columns = label_columns(gene, TITER_LABEL, size).to(all_values.device)
    keep = gene.phenotype_type_indices.long() == columns[all_rows]
    values = all_values[keep]
    rows = all_rows[keep]
    totals = torch.zeros(size, device=values.device)
    counts = torch.zeros(size, device=values.device)
    totals.index_add_(0, rows, values)
    counts.index_add_(0, rows, torch.ones_like(values))
    mask = counts > 0
    out = torch.zeros(size, device=values.device)
    out[mask] = totals[mask] / counts[mask]
    return out.unsqueeze(1), mask.unsqueeze(1)


def proteome_targets(
    batch: Any, mean: torch.Tensor, std: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The proteome target as ``[B, F]`` and its observed mask as ``[B, F]``.

    The rows come from ``gene.proteome_values`` / ``gene.proteome_mask``, which
    ``ProteomeAlignedPerturbation`` wrote in the pinned column order while the
    protein keys still existed. They cannot be decoded from the COO: a dict-valued
    label flattens key-sorted with the keys discarded, and a culture quantifies 1,147
    to 1,626 proteins, so position j is a different protein per culture.

    ``log1p`` then per-protein standardization is a MODELING CHOICE, not a store
    fact. The stored values are percent of proteome spanning 1e-05 to 8.94, five
    orders of magnitude, so a plain MSE on them is a fit to the dozen most abundant
    proteins; log1p is near-linear at the top of that range and expands the bottom.
    ``mean`` and ``std`` are per-protein and computed on the TRAIN SPLIT ONLY
    (:func:`proteome_statistics`), so the target of a validation or test culture is
    standardized by statistics its own split never saw.

    An unobserved column's stored value is 0, whose log1p is 0, so its standardized
    target is meaningless; the mask is what keeps it out of the loss, and it is
    carried per sample rather than assumed because the 9 unpaired campaign cultures
    carry no proteome at all.
    """
    gene = batch["gene"]
    size = int(batch.num_graphs)
    values = gene.proteome_values.float().view(size, -1)
    mask = gene.proteome_mask.view(size, -1)
    return (torch.log1p(values) - mean) / std, mask


def masked_mse(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(sum of squared error over observed entries, count of them)``.

    Returned as a pair rather than a mean so an epoch's loss is the mean over every
    observed entry of the epoch rather than a mean of per-batch means, which would
    weight a batch with few observed entries like a full one. A batch in which no
    sample carries a proteome contributes 0 to both, which is what a masked term
    means and is why no conditional is needed to keep it out of the loss.
    """
    error = ((prediction - target) ** 2) * mask
    return error.sum(), mask.sum()


def masked_crps(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""``(sum of CRPS over observed entries, count of them)`` for a per-gene head.

    The same scoring rule :func:`crps_loss` applies to the titer, applied entry by
    entry to a per-gene distributional head whose output is ``[B, F, K]``: K equally
    weighted atoms for each of the F measured protein columns. Returned as a sum and
    a count, like :func:`masked_mse`, so an epoch's number is the mean over every
    observed entry of the epoch rather than a mean of per-batch means.

    Training BOTH labels under a proper scoring rule is what makes the proteome
    co-head's own predictions quotable with an interval. Under the squared error the
    second head emits a point and the arm can only be read as a regularizer on the
    trunk.
    """
    atoms = prediction
    n_atoms = atoms.shape[-1]
    ordered, _ = torch.sort(atoms, dim=-1)
    observed = target.unsqueeze(-1)
    levels = quantile_levels(n_atoms, atoms.device, atoms.dtype).view(1, 1, -1)
    pinball = levels * (observed - ordered).clamp(min=0.0) + (1.0 - levels) * (
        ordered - observed
    ).clamp(min=0.0)
    per_entry = (2.0 / n_atoms) * pinball.sum(dim=-1)
    return (per_entry * mask).sum(), mask.sum()


def proteome_point(prediction: torch.Tensor) -> torch.Tensor:
    """The per-gene head's point output, the median when it is distributional.

    A point head emits ``[B, F]`` and is returned untouched; a K-atom head emits
    ``[B, F, K]`` and its point value is the median of the atoms, the same rule
    :func:`head_point` applies to the titer.
    """
    if prediction.dim() == 2:
        return prediction
    ordered, _ = torch.sort(prediction, dim=-1)
    n_atoms = ordered.shape[-1]
    half = n_atoms // 2
    if n_atoms % 2 == 1:
        return ordered[..., half]
    return 0.5 * (ordered[..., half - 1] + ordered[..., half])


def observed_proteome_inputs(
    batch: Any, cohead: dict[str, Any], n_genes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The strain's measured proteome as a per-gene INPUT, ``([B, N], [B, N])``.

    The 1,016 measured columns are scattered onto their gene nodes and every other
    gene is left unobserved, which is what the backbone's observed-label encoder
    expects: a value and a flag per gene token, the value zeroed where the flag is 0.
    The values are the same ``log1p`` then train-split standardization the co-head's
    TARGET uses, so the two arms differ in where the proteome enters and not in how
    it is scaled.

    **This arm is not a design-time predictor.** It reads a measurement taken on the
    very culture whose titer is being predicted, so its score answers "does the
    proteome carry titer information the genotype does not" and never "what will this
    design produce". Pairing it with the proteome co-head would feed the second head
    its own target, so the two flags are mutually exclusive in :func:`main`.
    """
    gene = batch["gene"]
    size = int(batch.num_graphs)
    values = gene.proteome_values.float().view(size, -1)
    mask = gene.proteome_mask.view(size, -1).float()
    standardized = (torch.log1p(values) - cohead["mean"]) / cohead["std"]
    out = values.new_zeros(size, n_genes)
    flags = values.new_zeros(size, n_genes)
    out[:, cohead["col_idx"]] = standardized * mask
    flags[:, cohead["col_idx"]] = mask
    return out, flags


def run_model(
    model: nn.Module, cell_graph: Any, batch: Any, cohead: dict[str, Any] | None
) -> tuple[torch.Tensor, dict[str, Any]]:
    """One forward pass, with the observed proteome supplied when the arm asks for it.

    Every call site goes through here so that an arm which conditions on a measured
    label cannot be evaluated without that conditioning by a path that forgot to pass
    it, which would silently score a different model than the one trained.
    """
    if cohead is not None and cohead["as_input"]:
        values, flags = observed_proteome_inputs(batch, cohead, cohead["n_genes"])
        return model(cell_graph, batch, observed_values=values, observed_mask=flags)
    return model(cell_graph, batch)


def proteome_statistics(
    module: Any, device: torch.device, n_columns: int
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Per-protein mean and sd of ``log1p(percent)`` over the TRAIN SPLIT ONLY.

    One pass over the training loader, accumulated in float64 because a float32 sum
    of squares over 1,016 columns loses the variance of a column whose values are
    close together. Validation and test cultures are standardized by these numbers
    and never contribute to them, which is the whole point of computing them here
    rather than over the dataset.

    A column with no training observation, or with zero variance across the training
    cultures, RAISES rather than being filled in: it would divide by zero, and the
    honest answer is that the column set does not suit the split, not a clamped
    denominator.
    """
    total = torch.zeros(n_columns, dtype=torch.float64, device=device)
    square = torch.zeros(n_columns, dtype=torch.float64, device=device)
    counts = torch.zeros(n_columns, dtype=torch.float64, device=device)
    rows = 0
    for batch in module.train_dataloader():
        batch = batch.to(device)
        gene = batch["gene"]
        size = int(batch.num_graphs)
        values = gene.proteome_values.double().view(size, -1)
        mask = gene.proteome_mask.view(size, -1).double()
        logged = torch.log1p(values) * mask
        total += logged.sum(dim=0)
        square += (logged**2).sum(dim=0)
        counts += mask.sum(dim=0)
        rows += size
    if int(counts.min()) < 2:
        raise ValueError(
            f"{int((counts < 2).sum())} of {n_columns} proteome columns have fewer "
            "than two training observations, so no per-protein sd exists for them"
        )
    mean = total / counts
    variance = square / counts - mean**2
    sd = variance.clamp_min(0.0).sqrt()
    if float(sd.min()) <= 0.0:
        raise ValueError(
            f"{int((sd <= 0).sum())} proteome columns are constant across the "
            "training cultures, so standardizing them divides by zero"
        )
    info = {
        "train_rows": rows,
        "observed_fraction": float((counts / max(rows, 1)).mean()),
        "mean_of_means": float(mean.mean()),
        "mean_of_sds": float(sd.mean()),
        "min_sd": float(sd.min()),
    }
    return mean.float(), sd.float(), info


def guide_indicator(dataset: Any, indices: list[int]) -> np.ndarray:
    """A multi-hot matrix over genes: 1 where a sample's guide targets that gene.

    This is the feature the lower-order nulls get. It is exactly the information
    the CGT receives about the genotype, minus the graph and the sequence, which
    is what makes the comparison a fair accounting of what the structure buys.
    """
    n_genes = int(dataset.cell_graph["gene"].num_nodes)
    matrix = np.zeros((len(indices), n_genes), dtype=np.float32)
    for row, index in enumerate(indices):
        sample = dataset[index]
        matrix[row, sample["gene"].perturbation_indices.numpy()] = 1.0
    return matrix


def lower_order_nulls(
    dataset: Any, splits: dict[str, list[int]], targets: dict[str, np.ndarray]
) -> dict[str, dict[str, float]]:
    """Score the train-mean constant and ORDINARY LEAST SQUARES on the indicator.

    **The baseline is OLS and nothing else, on purpose.** Ridge and
    gradient-boosted trees used to be here, and both carry settings somebody
    chose: ridge's ``alpha`` and the trees' ``max_iter`` and depth. Every model
    comparison then invites the question of whether the baseline was tuned as
    hard as the model, and on a 465-record campaign that question has no cheap
    answer. OLS has no hyperparameter at all, so the comparison is the same
    comparison in every experiment and nobody has to defend a baseline's
    configuration.

    **The indicator is restricted to the columns that vary in training.** It is
    built over all 5,729 genes, of which only the campaign's ~121 CRISPRi
    targets are ever nonzero, so the full matrix has 5,729 columns against 347
    training rows and OLS is underdetermined: ``lstsq`` would return a
    minimum-norm solution, which is a regularizer by the back door and exactly
    the thing OLS was chosen to avoid. A column that is constant across the
    training rows carries no information about the fit, so dropping it changes
    no prediction and makes the problem well posed. The surviving count is
    reported so a reader can see the design matrix's shape.

    Every null is scored with the same :func:`regression_metrics` the model is, so
    the trial's objective (Spearman) is comparable across the whole table and not
    only the MSE column. The constant predictor has no rank information at all, so
    its Spearman and Pearson are undefined rather than zero: a zero would read as
    "uncorrelated", and the truth is that the statistic does not exist for a
    sequence with no variance. They come back as NaN.

    The flat ``val``/``test``/``val_pearson``/``test_pearson`` keys are kept beside
    the nested metric dicts because ``summarize_arms.py`` reads them, and the three
    arm groups already measured wrote that shape.
    """
    from sklearn.linear_model import LinearRegression

    features = {name: guide_indicator(dataset, idx) for name, idx in splits.items()}
    informative = features["train"].std(axis=0) > 0.0
    features = {name: matrix[:, informative] for name, matrix in features.items()}
    train_mean = float(targets["train"].mean())
    train_sd = float(targets["train"].std())
    out: dict[str, dict[str, Any]] = {}

    def record(name: str, predictions: dict[str, np.ndarray]) -> None:
        scores: dict[str, Any] = {}
        for split, prediction in predictions.items():
            if float(np.std(prediction)) == 0.0:
                metrics = regression_metrics(
                    targets[split], prediction, train_mean, train_sd
                )
                metrics["spearman"] = float("nan")
                metrics["pearson"] = float("nan")
            else:
                metrics = regression_metrics(
                    targets[split], prediction, train_mean, train_sd
                )
            scores[f"{split}_metrics"] = metrics
            scores[split] = metrics["mse_raw"]
            scores[f"{split}_pearson"] = metrics["pearson"]
            scores[f"{split}_spearman"] = metrics["spearman"]
            if split == "test":
                scores["test_predictions"] = [float(x) for x in prediction]
        out[name] = scores

    record(
        "train_mean",
        {split: np.full_like(targets[split], train_mean) for split in ("val", "test")},
    )
    model = LinearRegression()
    model.fit(features["train"], targets["train"])
    record("ols", {split: model.predict(features[split]) for split in ("val", "test")})
    out["ols"]["n_features"] = int(informative.sum())
    out["ols"]["n_train"] = int(len(targets["train"]))
    return out


def quantile_levels(
    n_atoms: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """The midpoint levels ``q_k = (k - 1/2) / K`` for ``k = 1 .. K``.

    Midpoints rather than ``k / (K + 1)`` or ``(k - 1) / (K - 1)`` because the
    midpoint grid is what makes the pinball sum below EXACTLY the CRPS of the
    equal-weight K-atom distribution rather than a quadrature approximation of it;
    that identity is checked against the energy form in
    ``crps_reference_check.py`` beside this file.
    """
    return (torch.arange(n_atoms, device=device, dtype=dtype) + 0.5) / n_atoms


def crps_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    r"""Mean CRPS of a K-atom predictive distribution against a scalar label.

    The head emits ``[B, 1, K]``: K equally weighted atoms per record, which is a
    predictive distribution and not K separate predictions. Its continuous ranked
    probability score against the observed scalar ``y`` is the mean pinball loss
    over the midpoint levels, applied to the SORTED atoms:

    .. math::
        \mathrm{CRPS} = \frac{2}{K} \sum_k \big[ q_k (y - x_{(k)})_+
        + (1 - q_k)(x_{(k)} - y)_+ \big], \qquad q_k = \frac{k - 1/2}{K}.

    Sorting is what makes the levels mean anything: ``x_(k)`` is the k-th order
    statistic, so the atom scored at level ``q_k`` is whichever output happens to
    be k-th smallest, and the head is never asked to emit its atoms in order. The
    gradient still reaches every atom, because sorting is a permutation.

    CRPS is a PROPER scoring rule, which is the whole reason for the objective: a
    model cannot lower it by shrinking its spread the way a squared error on a
    point prediction rewards. It is computed on the STANDARDIZED target, the same
    scale the MSE path trains on, so the two objectives are on one axis.
    """
    atoms = prediction.view(prediction.shape[0], -1)
    n_atoms = atoms.shape[1]
    ordered, _ = torch.sort(atoms, dim=1)
    observed = target.view(-1, 1)
    levels = quantile_levels(n_atoms, atoms.device, atoms.dtype).unsqueeze(0)
    pinball = levels * (observed - ordered).clamp(min=0.0) + (1.0 - levels) * (
        ordered - observed
    ).clamp(min=0.0)
    return (2.0 / n_atoms) * pinball.sum(dim=1).mean()


def atom_quantile(ordered: torch.Tensor, level: float) -> torch.Tensor:
    """Interpolate the predictive quantile at ``level`` off sorted atoms ``[B, K]``.

    Atom ``i`` (zero-based) sits at level ``(i + 1/2) / K``, so the level asked for
    lands at index ``level * K - 1/2``, between two atoms in general. The value is
    linearly interpolated between them. Outside the grid, which happens when K is
    small enough that the requested level is below the first atom's level or above
    the last one's, the index clamps to the end, so the bound becomes the extreme
    atom; with K = 32 and the central 80 percent the clamp never engages.
    """
    n_atoms = ordered.shape[1]
    position = float(level) * n_atoms - 0.5
    position = min(max(position, 0.0), float(n_atoms - 1))
    low = int(position)
    high = min(low + 1, n_atoms - 1)
    weight = position - low
    return ordered[:, low] * (1.0 - weight) + ordered[:, high] * weight


def distribution_metrics(
    atoms: torch.Tensor, standardized_observed: torch.Tensor, std: float
) -> dict[str, float]:
    """CRPS, interval coverage and atom spread over one split.

    ``coverage`` is the share of labels inside the central
    :data:`NOMINAL_COVERAGE` of the atoms, read off the predictive distribution
    with no post-hoc rescaling, because CRPS is proper and the interval is
    therefore the model's own. It is reported beside every CRPS number and never
    omitted: the 030 campaign measured intervals that had gone too narrow by
    epoch 200 (0.68 of validation labels inside a nominal 0.80), so an interval
    quoted without its coverage is an interval of unknown width.

    ``spread`` is the sample standard deviation of the K atoms, averaged over
    records, in standardized units; ``spread_raw`` is the same number in ug/mL,
    and ``interval_width_raw`` is the width of the central interval in ug/mL.
    Computed in float64 because a coverage share and a mean of K-atom sds over a
    few hundred records are cheap and the atoms differ in their last digits.
    """
    ordered, _ = torch.sort(atoms.double(), dim=1)
    observed = standardized_observed.double().view(-1)
    n_atoms = ordered.shape[1]
    levels = quantile_levels(n_atoms, ordered.device, ordered.dtype).unsqueeze(0)
    column = observed.view(-1, 1)
    pinball = levels * (column - ordered).clamp(min=0.0) + (1.0 - levels) * (
        ordered - column
    ).clamp(min=0.0)
    crps = (2.0 / n_atoms) * pinball.sum(dim=1)
    low = atom_quantile(ordered, 0.5 - NOMINAL_COVERAGE / 2.0)
    high = atom_quantile(ordered, 0.5 + NOMINAL_COVERAGE / 2.0)
    inside = ((observed >= low) & (observed <= high)).double()
    spread = ordered.std(dim=1)
    return {
        "crps": float(crps.mean()),
        "coverage": float(inside.mean()),
        "spread": float(spread.mean()),
        "spread_raw": float(spread.mean()) * std,
        "interval_width_raw": float((high - low).mean()) * std,
    }


def head_point(prediction: torch.Tensor) -> torch.Tensor:
    """The single number every metric reads off a titer head output.

    A point head emits ``[B, 1]`` and is returned untouched. A distributional head
    emits ``[B, 1, K]`` and its point prediction is the MEDIAN of the atoms, the
    mean of the two central order statistics when K is even. The median rather
    than the mean so that the number flowing into Spearman, Pearson and the
    design-mean R-squared is a quantile of the same predictive distribution the
    interval is read off, and so every one of those metrics stays comparable with
    the MSE runs already in ``results/task_splits/``.

    The two shapes are the head's own documented contract
    (``ProductScalarHead.forward`` returns ``[B, 1]`` at ``param_dim`` 1 and
    ``[B, 1, param_dim]`` above it), so the rank is the selector and no flag has
    to be threaded through the evaluation path.
    """
    if prediction.dim() == 2:
        return prediction
    atoms = prediction.view(prediction.shape[0], -1)
    ordered, _ = torch.sort(atoms, dim=1)
    n_atoms = ordered.shape[1]
    half = n_atoms // 2
    if n_atoms % 2 == 1:
        return ordered[:, half].unsqueeze(1)
    return (0.5 * (ordered[:, half - 1] + ordered[:, half])).unsqueeze(1)


def build_flux_layer(
    dataset: Any,
    hidden: int,
    model_id: str,
    device: torch.device,
    reaction_embed: int = 16,
) -> tuple[FluxLayer, list[int], dict[str, Any]]:
    """Build the flux layer from the pinned isoprenol GEM.

    This is where the metabolism stops being decoration. Without a flux layer the
    cell graph still CARRIES the reaction and metabolite stores, but on this
    branch nothing in the forward pass reads them, so the metabolic module would
    contribute nothing to a prediction. With one, the gene representation sets a
    per-gene availability, availability becomes a per-reaction capacity through
    the GPR, and a feasible flux vector comes out, which the head then reads.

    ``with_thermo=False`` because the thermodynamic tables are yeast-GEM files:
    the loader reads ``model_metDeltaG.csv`` and ``model_rxnDeltaG.csv`` from a
    yeast-GEM checkout, and no such table ships with a BiGG model. Supplying
    P. putida deltaG values is a sourcing job, not a default to invent, so the
    thermodynamic term is off and said to be off.

    ``model_gene_ids`` is the cell graph's node id list, in token order, because
    the layer maps its own GEM genes onto transformer tokens by position.
    """
    gem_source = BiggGEM(model_id)
    gem = build_gem_tensors(gem_source.model, with_thermo=False)
    gene_ids = list(dataset.cell_graph["gene"].node_ids)
    # ``hidden`` is the TRANSFORMER's width, and it is not a choice here: the layer
    # reads gene representations of that width at its availability gate, so a flux
    # layer built at any other width raises on the first batch. The metabolic
    # module's own capacity axis is the per-reaction embedding.
    layer = FluxLayer(
        gem=gem,
        model_gene_ids=gene_ids,
        config=FluxLayerConfig(hidden_dim=hidden, reaction_embed_dim=reaction_embed),
    ).to(device)

    met_index = {name: i for i, name in enumerate(gem.met_ids)}
    missing = [m for m in ISOPRENOL_ROUTE_METABOLITES if m not in met_index]
    if missing:
        raise ValueError(
            f"{model_id} does not carry the isoprenol route metabolites {missing}; "
            f"the mechanistic head cannot name a precursor the model lacks"
        )
    precursors = [met_index[m] for m in ISOPRENOL_ROUTE_METABOLITES]
    info = {
        "model_id": model_id,
        "hidden_dim": hidden,
        "reaction_embed_dim": reaction_embed,
        "n_reactions": gem.n_reactions,
        "n_metabolites": gem.n_metabolites,
        "biomass_reaction": gem.rxn_ids[gem.biomass_index],
        "n_exchanges": 0 if gem.exchange_indices is None else len(gem.exchange_indices),
        "n_catalytic_units": gem.catalytic_units.n_units,
        "n_multigene_units": gem.catalytic_units.n_multigene_units,
        "n_reactions_with_gpr": gem.catalytic_units.n_reactions_with_gpr,
        "gem_genes": len(gem.catalytic_units.gene_ids),
        "isoprenol_exchange_index": gem.rxn_ids.index(ISOPRENOL_EXCHANGE),
        "precursor_metabolites": list(ISOPRENOL_ROUTE_METABOLITES),
        "thermo": False,
    }
    return layer, precursors, info


def graph_regularization(
    dataset: Any, layer: int, lam: float, n_layers: int, n_heads: int
) -> dict[str, Any]:
    """One STRING channel per attention head, regularized on one block.

    The KL term pulls head *k*'s gene-gene attention row toward the row-normalized
    adjacency of channel *k*, so the six STRING channels and the six attention
    heads line up one to one. That alignment is why ``--heads`` is pinned to the
    channel count whenever this is on: a seventh channel would have no head and
    would be silently dropped by the backbone, which skips a channel it cannot
    place.

    ``layer`` is 0-based and must not be 0. The regularizer can only shape
    attention a later block still reads, and on a two-block stack block 0's
    attention is what block 1 consumes, so regularizing block 0 constrains the
    representation the model is still free to overwrite. Measured on the 031
    campaign: every one-block cell reported ``graph_reg_loss`` exactly 0.0 at
    every epoch, because the config named block 1 and the stack had only block 0.
    This function refuses that configuration instead of reproducing it.
    """
    channels = [
        rel
        for src, rel, dst in dataset.cell_graph.edge_types
        if src == "gene" and dst == "gene"
    ]
    if layer <= 0 or layer >= n_layers:
        raise ValueError(
            f"graph regularization asks for block {layer} of a {n_layers}-block "
            f"stack; it needs a block index in 1..{n_layers - 1} so a later "
            f"block reads the attention it shapes. Raise --layers or lower "
            f"--graph-reg-layer."
        )
    if n_heads != len(channels):
        raise ValueError(
            f"graph regularization maps one STRING channel to one attention "
            f"head, but this cell graph has {len(channels)} gene-gene channels "
            f"and the model has {n_heads} heads. Set --heads {len(channels)}."
        )
    return {
        "regularized_heads": {
            channel: {"layer": [layer], "head": index, "lambda": lam}
            for index, channel in enumerate(channels)
        },
        "row_sampling_rate": 1.0,
    }


def build_model(
    dataset: Any,
    hidden: int,
    layers: int,
    heads: int,
    dropout: float,
    device: torch.device,
    flux_layer: FluxLayer | None = None,
    precursor_indices: list[int] | None = None,
    graph_reg_config: dict[str, Any] | None = None,
    graph_reg_lambda: float = 0.0,
    with_proteome_head: bool = False,
    param_dim: int = 1,
    proteome_param_dim: int = 1,
    with_observed_proteome: bool = False,
    learnable_embedding: int = 0,
) -> CellGraphTransformerMetabolism:
    """Build the CGT with one scalar titer head.

    ``param_dim`` is the number of distributional parameters the titer head emits
    per record: 1 is the point head the MSE objective trains, and K above 1 makes
    it the K-atom predictive distribution the CRPS objective trains. The head
    class already supports both (``output_dim`` stays 1 either way, and the output
    becomes ``[B, 1, K]``), so this is a width, not a second head.

    ``with_proteome_head`` adds the inherited ``per_gene`` readout beside it, which
    is the whole model change the co-head arm needs: ``PerGeneHead`` maps the
    equivariant perturbed gene embeddings to one value per gene NODE, and the
    trainer gathers those 5,729 outputs to the 1,016 measured proteome columns. Note
    that adding it shifts the RNG stream the titer head's parameters are drawn from,
    because the parent builds its own heads before the metabolism heads, so the two
    arms are not initialized identically. That is the arm, not a defect; the flag OFF
    path is byte-identical to the titer-only runs.

    ``use_gene_pool`` and ``use_pert_pool`` are both left on, and that is not
    cosmetic. ``ProductScalarHead`` broadcasts the CLS token across the batch, so
    the CLS contributes the same vector to every strain in a batch; with both
    pools off the head is a constant predictor by construction. The strain enters
    through the mean over the perturbed gene representation and through the pool
    over the guide-targeted genes.

    ``attention_mask_config`` is left ``None``. The yeast backbone names nine
    relations and gives one attention head to each; this cell graph has six
    STRING channels and no physical, regulatory or TFLink layer, because no
    bacterial counterpart of those exists in the tier yet. Naming a relation the
    graph does not carry raises, so the mask stays off until the channel set is
    settled.
    """
    if flux_layer is not None:
        if precursor_indices is None:
            raise ValueError(
                "a flux_layer was supplied without precursor_indices; the "
                "mechanistic head has to be told which metabolites it reads"
            )
        head_spec: dict[str, Any] = {
            "kind": "flux_scalar",
            "output_dim": 1,
            "param_dim": param_dim,
            "precursor_indices": precursor_indices,
            "use_dense_flux": True,
        }
    else:
        head_spec = {
            "kind": "scalar",
            "output_dim": 1,
            "param_dim": param_dim,
            "use_gene_pool": True,
            "use_pert_pool": True,
            "dropout": dropout,
        }
    # NOT named `heads`: that is this function's attention-head count.
    heads_config: dict[str, Any] = {HEAD_NAME: head_spec}
    if with_proteome_head:
        heads_config[PROTEOME_HEAD] = {
            "output_dim": 1,
            "dropout": dropout,
            "param_dim": proteome_param_dim,
        }
    # The observed-proteome arm. The encoder adds an encoding of (value, observed
    # flag) to every gene token BEFORE the readout pools them, so the measured
    # proteome reaches the titer head through the pooled gene representation with no
    # cross-gene mixing needed. ``gate_mode`` is left forced on, because a learned
    # gate starting at zero is exactly the configuration that reports a conditioning
    # pathway no gradient ever pushed through.
    observed_label_config = (
        {"enabled": True, "dropout": dropout, "gate_mode": "on"}
        if with_observed_proteome
        else None
    )
    model = CellGraphTransformerMetabolism(
        gene_num=int(dataset.cell_graph["gene"].num_nodes),
        hidden_channels=hidden,
        num_transformer_layers=layers,
        num_attention_heads=heads,
        cell_graph=dataset.cell_graph,
        dropout=dropout,
        node_embeddings=dataset.node_embedding_datasets,
        # A FREE row per gene, concatenated to the precomputed features. It is the
        # arm that separates "a sequence encoder is worse than identity" from "this
        # model needs identity at all": a small learned row carries identity at a
        # fraction of one-hot's width, so an encoder plus that row says whether the
        # sequence adds anything once identity is available.
        learnable_embedding_config=(
            {"enabled": True, "size": learnable_embedding}
            if learnable_embedding > 0
            else {"enabled": False}
        ),
        perturbation_head_config={"enabled": False},
        heads_config=heads_config,
        flux_layer=flux_layer,
        graph_regularization_config=graph_reg_config,
        graph_reg_lambda=graph_reg_lambda,
        observed_label_config=observed_label_config,
    ).to(device)
    if model.adjacency_matrices is not None:
        # The backbone keeps the adjacencies in a plain dict, not as registered
        # buffers, so they stay on the CPU and the loss copies every one of them
        # to the GPU on every step. At 5,729 genes a single channel is a dense
        # 5,729 x 5,729 float32, 131 MB, so six channels move 787 MB per step
        # over PCIe for no reason. Moving them once, in place so the layers'
        # shared reference follows, is the whole fix. In place also matters for
        # correctness of the backbone's own edge normalizer, which reads the same
        # dict.
        for channel, matrix in model.adjacency_matrices.items():
            model.adjacency_matrices[channel] = matrix.to(device)
    return model


def regression_metrics(
    observed_raw: np.ndarray, predicted_raw: np.ndarray, mean: float, std: float
) -> dict[str, float]:
    """The full metric set, in raw ug/mL plus the standardized MSE.

    Spearman is the objective of this trial, so it is first, but a rank
    correlation alone cannot say whether the predictions are on the right scale:
    an affine transform of the predictions leaves Spearman and Pearson untouched
    and moves RMSE, MAE and NMSE. Both families are therefore reported together
    on every split and every epoch.

    ``mse`` stays in standardized units because that is the quantity the loss
    minimizes and the one the lower-order nulls are reported in, so it is the
    only metric here that is comparable to the printed null table. Everything
    else is in ug/mL, the unit the campaign reports titer in.

    ``nmse`` divides by the variance of the OBSERVED values of that split, so 1.0
    is the score of predicting that split's own mean. It is not the same as
    ``mse``, whose standardization uses the TRAIN mean and sd: a split whose
    titers are more spread out than the train split's can have nmse below 1 and
    standardized mse above it. ``r2`` is ``1 - nmse`` by construction and is kept
    because it is what a reader expects to see; it is not a second measurement.
    """
    residual = observed_raw - predicted_raw
    variance = float(np.var(observed_raw))
    mse_raw = float(np.mean(residual**2))
    standardized_observed = (observed_raw - mean) / std
    standardized_predicted = (predicted_raw - mean) / std
    return {
        "spearman": float(spearmanr(observed_raw, predicted_raw).statistic),
        "pearson": float(pearsonr(observed_raw, predicted_raw).statistic),
        "mse": float(np.mean((standardized_observed - standardized_predicted) ** 2)),
        "mse_raw": mse_raw,
        "rmse": float(np.sqrt(mse_raw)),
        "mae": float(np.mean(np.abs(residual))),
        "nmse": mse_raw / variance,
        "r2": 1.0 - mse_raw / variance,
        "observed_sd": float(np.sqrt(variance)),
        "predicted_sd": float(np.std(predicted_raw)),
        "n": len(observed_raw),
    }


def predict(
    model: nn.Module,
    cell_graph: Any,
    loader: Any,
    device: torch.device,
    mean: float,
    std: float,
    cohead: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(observed, predicted)`` in ug/mL, in loader order.

    Saved alongside the metrics so a comparison against the nulls can be
    bootstrapped on the records both models actually scored. Without the
    predictions the only uncertainty available on a fixed split is the spread
    over initializations, which says nothing about the test set being 59
    records, and a seed standard deviation quietly standing in for a sampling
    error is how a 0.11 gap gets called significant.

    On a distributional head the saved prediction is the median of the atoms, the
    same number every metric reads.
    """
    model.eval()
    predictions: list[float] = []
    observed: list[float] = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            target, mask = titer_targets(batch)
            if not bool(mask.all()):
                raise ValueError(
                    "a batch carried a sample with no titer; every record of "
                    "this build has one, so this is a collation change"
                )
            _, reps = run_model(model, cell_graph, batch, cohead)
            prediction = head_point(reps["head_outputs"][HEAD_NAME])
            predictions.extend(prediction.view(-1).cpu().tolist())
            observed.extend(target.view(-1).cpu().tolist())
    return np.asarray(observed), np.asarray(predictions) * std + mean


def evaluate(
    model: nn.Module,
    cell_graph: Any,
    loader: Any,
    device: torch.device,
    mean: float,
    std: float,
    cohead: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Run the model over a loader and score it with every metric.

    On a distributional head the returned dict carries ``crps``, ``coverage``,
    ``spread``, ``spread_raw`` and ``interval_width_raw`` beside the point
    metrics, all read off the same atoms the median came from. Those keys are
    what the W&B logging loop and the history then pick up automatically, so the
    train and validation coverage sit on the same axis as train and validation
    loss rather than in a separate report.
    """
    model.eval()
    predictions: list[float] = []
    observed: list[float] = []
    atom_rows: list[torch.Tensor] = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            target, mask = titer_targets(batch)
            if not bool(mask.all()):
                raise ValueError(
                    "a batch carried a sample with no titer; every record of "
                    "this build has one, so this is a collation change"
                )
            _, reps = run_model(model, cell_graph, batch, cohead)
            head_output = reps["head_outputs"][HEAD_NAME]
            prediction = head_point(head_output)
            predictions.extend(prediction.view(-1).cpu().tolist())
            observed.extend(target.view(-1).cpu().tolist())
            if head_output.dim() == 3:
                atom_rows.append(
                    head_output.view(head_output.shape[0], -1).detach().cpu()
                )
    predicted_raw = np.asarray(predictions) * std + mean
    metrics = regression_metrics(np.asarray(observed), predicted_raw, mean, std)
    if len(atom_rows) > 0:
        standardized_observed = (torch.tensor(observed) - mean) / std
        metrics.update(
            distribution_metrics(
                torch.cat(atom_rows, dim=0), standardized_observed, std
            )
        )
    return metrics


def proteome_loss_over(
    model: nn.Module,
    cell_graph: Any,
    loader: Any,
    device: torch.device,
    cohead: dict[str, Any],
) -> float:
    """The masked proteome MSE over one loader, in standardized units.

    The same quantity the training term minimizes, so ``train/proteome_loss`` and
    ``val/proteome_loss`` are one objective on one axis. ``nan`` when the loader
    holds no observed proteome entry at all, which is a statement that the split
    carries no proteome rather than a loss of zero.
    """
    model.eval()
    total = 0.0
    seen = 0.0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            _, reps = run_model(model, cell_graph, batch, cohead)
            target, mask = proteome_targets(batch, cohead["mean"], cohead["std"])
            prediction = reps["head_outputs"][PROTEOME_HEAD].index_select(
                1, cohead["col_idx"]
            )
            score = masked_crps if cohead["loss"] == "crps" else masked_mse
            error, count = score(prediction, target, mask)
            total += float(error)
            seen += float(count)
    return total / seen if seen > 0 else float("nan")


def design_mean_metrics(
    table: Any,
    indices: list[int],
    observed: np.ndarray,
    predicted: np.ndarray,
    mean: float,
    std: float,
) -> dict[str, float]:
    """Score the test set over DESIGN MEANS, which is the task's headline.

    Three cultures of one construct in one cycle are three readings of one
    quantity, so scoring cultures weights a design by how many times it was
    plated and lets replicate noise into the rank correlation. The per-culture
    score is reported beside this one, never instead of it.
    """
    frame = pd.DataFrame(
        {
            "design": [
                f"{table.loc[table['index'] == i, 'construct'].iloc[0]}@"
                f"{int(table.loc[table['index'] == i, 'cycle'].iloc[0])}"
                for i in indices
            ],
            "observed": observed,
            "predicted": predicted,
        }
    )
    grouped = frame.groupby("design").mean().sort_index()
    return regression_metrics(
        grouped["observed"].to_numpy(), grouped["predicted"].to_numpy(), mean, std
    )


def train_loop(
    model: nn.Module,
    cell_graph: Any,
    module: Any,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    mean: float,
    std: float,
    epochs: int,
    patience: int | None,
    select_key: str,
    select_sign: float,
    run: Any,
    prefix: str,
    step_offset: int,
    train_on_val: bool = False,
    cohead: dict[str, Any] | None = None,
    loss_name: str = "mse",
) -> tuple[dict[str, Any] | None, dict[str, float], list[dict[str, float]], float]:
    """Train for up to ``epochs``, returning the selected state and the history.

    ``loss_name`` picks the titer objective: ``mse`` on the point head, or
    ``crps`` on the K-atom distributional head. Both are computed on the
    standardized target, and both are logged as ``train/loss`` and ``val/loss``,
    so the name of the curve does not change with the objective.

    ``cohead`` turns the proteome co-head on. It carries the gather index, the
    per-protein train-split mean and sd, and the weight, and the step loss becomes
    ``titer_mse + weight * proteome_mse + graph_reg``. The checkpoint is still
    selected on the TITER objective, because the titer is the comparison axis of the
    ablation and a model chosen on the proteome would not be the model the arm is
    about.

    ``patience`` ``None`` runs the full budget with no early stopping, and
    ``train_on_val`` takes gradient steps on the validation pass too. The two
    together are the refit phase: the epoch count was already chosen on the
    validation part, which is now inside the training set, so stopping on it
    again would be stopping on training data. The refit therefore has NO held-out
    curve, and the pass over those records is logged as ``train_recent`` rather
    than as a validation loss, because that is what it has become.

    ``prefix`` namespaces the W&B keys, so the two phases of one run are two
    curve families on one axis rather than one curve that jumps.

    The logged names are the ones the ``prepare-experiment`` gate requires:
    ``train/loss`` and ``val/loss`` are the SAME objective over the two passes, on
    one axis, plus ``train/lr`` and ``train/grad_norm``. The low-data trial's runs
    logged ``loss/train`` instead, so a W&B view over both series reads two names
    for one curve.
    """
    loss_fn = nn.MSELoss()
    # The key the epoch objective is reported under, in the history and in the
    # periodic log line. ``mse`` reproduces the pre-CRPS names exactly.
    objective_key = "crps" if loss_name == "crps" else "mse"
    best = {"score": float("inf"), "epoch": -1}
    best_state: dict[str, Any] | None = None
    history: list[dict[str, float]] = []
    graph_reg_seen = 0.0
    for epoch in range(epochs):
        model.train()
        total = 0.0
        reg_total = 0.0
        grad_total = 0.0
        proteome_total = 0.0
        proteome_seen = 0.0
        steps = 0
        seen = 0
        passes = [module.train_dataloader()]
        if train_on_val:
            passes.append(module.val_dataloader())
        for batch in chain(*passes):
            batch = batch.to(device)
            raw, mask = titer_targets(batch)
            if not bool(mask.all()):
                raise ValueError(
                    "a training batch carried a sample with no titer; every "
                    "record of this build has one"
                )
            target = (raw - mean) / std
            _, reps = run_model(model, cell_graph, batch, cohead)
            prediction = reps["head_outputs"][HEAD_NAME]
            objective = (
                crps_loss(prediction, target)
                if loss_name == "crps"
                else loss_fn(prediction, target)
            )
            reg = reps["graph_reg_loss"]
            loss = objective + reg
            if cohead is not None and cohead["as_target"]:
                proteome_target, proteome_mask = proteome_targets(
                    batch, cohead["mean"], cohead["std"]
                )
                proteome_prediction = reps["head_outputs"][PROTEOME_HEAD].index_select(
                    1, cohead["col_idx"]
                )
                score = masked_crps if cohead["loss"] == "crps" else masked_mse
                error, count = score(
                    proteome_prediction, proteome_target, proteome_mask
                )
                # count 0 makes the term exactly 0 rather than nan: the numerator is
                # 0 too, because no entry was observed.
                loss = loss + cohead["weight"] * error / count.clamp(min=1)
                proteome_total += float(error.detach())
                proteome_seen += float(count)
            optimizer.zero_grad()
            loss.backward()
            grad_total += float(
                torch.sqrt(
                    sum(
                        (p.grad.detach() ** 2).sum()
                        for p in model.parameters()
                        if p.grad is not None
                    )
                )
            )
            steps += 1
            optimizer.step()
            total += float(objective.detach()) * int(batch.num_graphs)
            reg_total += float(reg.detach()) * int(batch.num_graphs)
            seen += int(batch.num_graphs)

        train_objective = total / max(seen, 1)
        train_reg = reg_total / max(seen, 1)
        grad_norm = grad_total / max(steps, 1)
        graph_reg_seen = max(graph_reg_seen, abs(train_reg))
        train = evaluate(
            model, cell_graph, module.train_dataloader(), device, mean, std, cohead
        )
        val = evaluate(
            model, cell_graph, module.val_dataloader(), device, mean, std, cohead
        )
        val_role = "train_recent" if train_on_val else "val"
        proteome_losses: dict[str, float] = {}
        if cohead is not None and cohead["as_target"]:
            proteome_losses = {
                "train_proteome_loss": (
                    proteome_total / proteome_seen
                    if proteome_seen > 0
                    else float("nan")
                ),
                f"{val_role}_proteome_loss": proteome_loss_over(
                    model, cell_graph, module.val_dataloader(), device, cohead
                ),
            }
        history.append(
            {
                "epoch": epoch,
                f"train_{objective_key}": train_objective,
                "graph_reg_loss": train_reg,
                **proteome_losses,
                **{f"train_{k}": v for k, v in train.items()},
                **{f"{val_role}_{k}": v for k, v in val.items()},
            }
        )
        if run is not None:
            # train and val on one axis for every metric, which is the only way
            # a small fit shows its overfitting as it happens.
            logged = {
                "epoch": epoch,
                f"{prefix}train/loss": train_objective,
                f"{prefix}{val_role}/loss": val[objective_key],
                f"{prefix}train/graph_reg_loss": train_reg,
                f"{prefix}train/grad_norm": grad_norm,
                f"{prefix}train/lr": float(optimizer.param_groups[0]["lr"]),
            }
            if cohead is not None and cohead["as_target"]:
                # The second objective on the SAME axis as the first, under the same
                # train/ and val/ prefixes, so one W&B view shows both heads' train
                # and validation curves together.
                logged[f"{prefix}train/proteome_loss"] = proteome_losses[
                    "train_proteome_loss"
                ]
                logged[f"{prefix}{val_role}/proteome_loss"] = proteome_losses[
                    f"{val_role}_proteome_loss"
                ]
            for split_name, scores in (("train", train), (val_role, val)):
                for metric, value in scores.items():
                    if metric != "n":
                        logged[f"{prefix}{split_name}/{metric}"] = value
            run.log(logged, step=step_offset + epoch)
        score = select_sign * val[select_key]
        if score < best["score"]:
            best = {"score": score, "epoch": epoch, **val}
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if patience is not None and epoch - best["epoch"] >= patience:
            log.info(f"stopping at epoch {epoch}, no val improvement for {patience}")
            break
        if epoch % 10 == 0:
            extra = (
                ""
                if cohead is None or not cohead["as_target"]
                else (
                    f"  train_prot {proteome_losses['train_proteome_loss']:.4f}  "
                    f"val_prot {proteome_losses[f'{val_role}_proteome_loss']:.4f}"
                )
            )
            interval = (
                ""
                if "coverage" not in val
                else (
                    f"  val_cov {val['coverage']:.3f}  val_spread {val['spread']:.3f}"
                )
            )
            log.info(
                f"{prefix}epoch {epoch:>3}  train_{objective_key} "
                f"{train_objective:.4f}  "
                f"val_{objective_key} {val[objective_key]:.4f}  "
                f"val_rho {val['spearman']:+.3f}  "
                f"val_r {val['pearson']:+.3f}  reg {train_reg:.4f}"
                f"{interval}{extra}"
            )
    return best_state, best, history, graph_reg_seen


def main() -> None:
    """Build the data, train, and write the result table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("design", "cycle"), default="design")
    parser.add_argument(
        "--task-split",
        default=None,
        help=(
            "a pinned split of the benchmark task, for example dbtl_r4_temporal "
            "or design_random_s0; overrides --split and is what a result on the "
            "task is reported under"
        ),
    )
    parser.add_argument(
        "--refit",
        action="store_true",
        help=(
            "run the task's forward protocol: after the stopping epoch is chosen "
            "on the validation part, reinitialize at the same seed, train on "
            "train plus validation for exactly that many epochs, and score the "
            "test part once with THAT model. Needs --task-split"
        ),
    )
    parser.add_argument(
        "--proteome-cohead",
        action="store_true",
        help=(
            "train the Carruthers campaign proteome as a SECOND head beside the "
            "titer, on the paired store (the sibling query that admits "
            "CampaignProteomeCarruthers2025Dataset). The titer metrics stay the "
            "comparison axis; with the flag off the run is the titer-only arm"
        ),
    )
    parser.add_argument(
        "--proteome-weight",
        type=float,
        default=1.0,
        help=(
            "weight on the masked proteome MSE in the step loss. Both terms are "
            "means over standardized entries, so 1.0 weights one protein column "
            "like the titer; the arms measure whether the shared trunk is helped "
            "or crowded out"
        ),
    )
    parser.add_argument(
        "--proteome-input",
        action="store_true",
        help=(
            "condition the model on the strain's MEASURED proteome instead of "
            "predicting it: the 1,016 measured columns enter as per-gene inputs "
            "through the backbone's observed-label encoder. This arm reads a "
            "measurement taken on the culture whose titer it predicts, so it is "
            "NOT a design-time predictor and its score answers what the proteome "
            "carries, not what a design will produce. It cannot be combined with "
            "--proteome-cohead, which would feed the second head its own target"
        ),
    )
    parser.add_argument(
        "--proteome-loss",
        choices=("mse", "crps"),
        default=None,
        help=(
            "the proteome co-head's objective. Defaults to the titer's --loss, so "
            "a CRPS run trains BOTH labels under a proper scoring rule and the "
            "proteome predictions carry their own interval"
        ),
    )
    parser.add_argument("--fidelity-tier", action="store_true")
    parser.add_argument("--holdout-cycle", type=int, default=6)
    parser.add_argument("--val-cycle", type=int, default=5)
    parser.add_argument("--embeddings", default="one_hot")
    parser.add_argument("--no-metabolism", action="store_true")
    parser.add_argument("--flux", action="store_true")
    parser.add_argument("--gem-model", default="pputida_isoprenol")
    parser.add_argument(
        "--flux-reaction-embed",
        type=int,
        default=16,
        help=(
            "width of the flux layer's per-reaction embedding, which is the ONE "
            "capacity axis the metabolic module has of its own. The layer's hidden "
            "width is not free: it reads the transformer's gene representations, so "
            "it is --hidden by construction (measured 2026-12-22, a flux layer built "
            "at 128 against a 96-wide trunk raises `mat1 and mat2 shapes cannot be "
            "multiplied (23584x96 and 128x1)` at the availability gate). Scaling the "
            "metabolic side and the transformer together therefore means moving "
            "--hidden, which scales both, and this flag beside it"
        ),
    )
    parser.add_argument(
        "--learnable-embedding",
        type=int,
        default=0,
        help=(
            "width of a free learned row per gene, concatenated to the encoder's "
            "features; 0 leaves the model with the encoder alone. One-hot is an "
            "identity encoding and cannot transfer to a gene it never saw "
            "perturbed, so the pairing of a general encoder with a small learned "
            "identity is what the ladder needs in order to separate the two"
        ),
    )
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--print-data", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--tag", default="mvp")
    parser.add_argument(
        "--graph-reg-lambda",
        type=float,
        default=0.0,
        help=(
            "weight on the KL term that pulls each head's attention toward one "
            "STRING channel's adjacency; 0 turns the regularizer off. The "
            "backbone applies it once per channel and divides by that channel's "
            "own edge density, so the value means the same thing whatever the "
            "channel count"
        ),
    )
    parser.add_argument("--graph-reg-layer", type=int, default=1)
    parser.add_argument(
        "--no-decay-bias",
        action="store_true",
        help=(
            "exclude bias and normalization parameters from weight decay. Off "
            "by default so the arms measured before 2026-11-24 stay comparable, "
            "but suspected to matter here: the flux head reads the raw flux "
            "vector over 2,958 reactions, whose magnitudes are large and "
            "unnormalized, so it needs a large bias to center its output. "
            "Measured on the design grid, the share of test MSE that is a "
            "constant offset is 0 to 14 percent for every pooled cell and 12 to "
            "86 percent for every flux cell, and the two flux cells at weight "
            "decay 1e-2 are offset by 224 and 235 ug/mL against 37 to 125 for "
            "the four at 1e-4. Decaying the bias toward zero is the mechanism "
            "this flag tests"
        ),
    )
    parser.add_argument(
        "--loss",
        choices=("mse", "crps"),
        default="mse",
        help=(
            "the titer objective. mse trains the point head. crps builds the head "
            "with --quantile-atoms atoms per record and trains the continuous "
            "ranked probability score of that predictive distribution, which is a "
            "proper scoring rule, so the central interval it reports is the "
            "model's own and needs no post-hoc calibration step. The point "
            "prediction is then the median of the atoms, so every point metric "
            "stays comparable with the mse runs"
        ),
    )
    parser.add_argument(
        "--quantile-atoms",
        type=int,
        default=32,
        help=(
            "K, the number of equally weighted atoms the distributional head "
            "emits per record under --loss crps. Ignored under --loss mse, where "
            "the head stays one value wide"
        ),
    )
    parser.add_argument(
        "--select-on",
        choices=("val_mse", "val_spearman", "val_crps"),
        default="val_mse",
        help=(
            "the checkpoint selection rule; the trial's objective is Spearman. "
            "Under --loss crps the default resolves to val_crps, because "
            "selecting a distributional model on the squared error of its median "
            "would choose for the point and ignore the interval"
        ),
    )
    parser.add_argument(
        "--project",
        default="torchcell_048-pputida-isoprenol-cgt",
        help="wandb project; the low-data trial logs to its own project",
    )
    parser.add_argument("--group", default=None, help="wandb group for this sweep")
    parser.add_argument(
        "--results-subdir",
        default=None,
        help="write the report under results/<subdir>/ instead of results/",
    )
    args = parser.parse_args()
    # The objective's width, and the rule that follows from it. --loss mse leaves
    # param_dim 1, which is the head every run before 2026-12-22 was built with.
    if args.loss == "crps" and args.quantile_atoms < 2:
        raise SystemExit(
            f"--loss crps needs at least 2 atoms to be a distribution, got "
            f"{args.quantile_atoms}; at K = 1 the CRPS is the absolute error of a "
            "point prediction and the interval has width 0"
        )
    if args.loss == "mse" and args.select_on == "val_crps":
        raise SystemExit(
            "--select-on val_crps needs --loss crps: the point head emits one "
            "value per record, so no predictive distribution exists to score"
        )
    if args.proteome_input and args.proteome_cohead:
        raise SystemExit(
            "--proteome-input and --proteome-cohead together would give the "
            "per-gene head its own target as an input; run them as two arms"
        )
    proteome_loss = args.proteome_loss or args.loss
    param_dim = args.quantile_atoms if args.loss == "crps" else 1
    proteome_param_dim = args.quantile_atoms if proteome_loss == "crps" else 1
    select_on = args.select_on
    if args.loss == "crps" and select_on == "val_mse":
        select_on = "val_crps"
    results_dir = (
        RESULTS
        if args.results_subdir is None
        else osp.join(RESULTS, args.results_subdir)
    )

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    os.makedirs(results_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    embedding_names = tuple(n for n in args.embeddings.split(",") if n)
    dataset = build_dataset(
        embedding_names=embedding_names,
        use_metabolism=not args.no_metabolism,
        with_proteome=args.proteome_cohead or args.proteome_input,
    )
    table = campaign_table(dataset)

    if args.task_split is not None:
        splits = task_splits(table, args.task_split)
        split_label = args.task_split
    elif args.split == "design":
        splits = design_splits(table, seed=args.seed)
        split_label = "design"
    else:
        splits = cycle_splits(
            table, holdout_cycle=args.holdout_cycle, val_cycle=args.val_cycle
        )
        split_label = "cycle"
    if args.refit and args.task_split is None:
        raise SystemExit(
            "--refit runs the benchmark task's forward protocol, so it needs "
            "--task-split to name the split whose refit set it fits on"
        )
    refit_indices = splits.pop("refit", None)

    if args.fidelity_tier:
        tier = set(table.loc[table.cycle >= 3, "index"])
        splits["train"] = [i for i in splits["train"] if i in tier]

    module = build_datamodule(
        dataset,
        splits,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        cache_tag=f"{split_label}_{args.tag}",
    )

    cell_graph = dataset.cell_graph.to(device)
    flux_layer = None
    precursors = None
    flux_info: dict[str, Any] | None = None
    if args.flux:
        if args.no_metabolism:
            raise SystemExit(
                "--flux needs the metabolic stores in the cell graph; drop "
                "--no-metabolism"
            )
        flux_layer, precursors, flux_info = build_flux_layer(
            dataset,
            args.hidden,
            args.gem_model,
            device,
            reaction_embed=args.flux_reaction_embed,
        )
        log.info(f"flux layer: {flux_info}")
    graph_reg_config = None
    if args.graph_reg_lambda > 0.0:
        graph_reg_config = graph_regularization(
            dataset,
            layer=args.graph_reg_layer,
            lam=args.graph_reg_lambda,
            n_layers=args.layers,
            n_heads=args.heads,
        )
        log.info(
            "graph regularization: block %d, lambda %g, channels %s",
            args.graph_reg_layer,
            args.graph_reg_lambda,
            ", ".join(graph_reg_config["regularized_heads"]),
        )
    model = build_model(
        dataset,
        args.hidden,
        args.layers,
        args.heads,
        args.dropout,
        device,
        flux_layer=flux_layer,
        precursor_indices=precursors,
        graph_reg_config=graph_reg_config,
        graph_reg_lambda=args.graph_reg_lambda,
        with_proteome_head=args.proteome_cohead,
        param_dim=param_dim,
        proteome_param_dim=proteome_param_dim,
        with_observed_proteome=args.proteome_input,
        learnable_embedding=args.learnable_embedding,
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # Where the parameters are, not just how many. The input projection over 5,729
    # genes dominates the one-hot arm, so a total alone cannot say whether a bigger
    # score came from a bigger model or from a wider encoder.
    param_breakdown = {
        name: int(sum(p.numel() for p in module_.parameters()))
        for name, module_ in model.named_children()
    }

    # Named for what the model IS, because the alternative is a table that says
    # "CGT + met" for a model with no metabolism in it. Measured: with no flux
    # layer, deleting every reaction and metabolite store from the cell graph
    # moves the head output by 5.2e-08, which is exactly the same-input
    # nondeterminism floor. The metabolic stores are carried but unread, because
    # the blocks that would read them are not on this branch, so the only way
    # metabolism enters a prediction here is through the flux layer.
    model_label = "CGT + flux met" if args.flux else "CGT, pooled head"
    if args.proteome_cohead:
        model_label = "CGT flux + proteome" if args.flux else "CGT pooled + proteome"
    if args.proteome_input:
        model_label = (
            "CGT flux, proteome input" if args.flux else "CGT pooled, proteome input"
        )
    metabolism_role = (
        "flux_layer reads the GEM; the cell graph's rmr and gpr stores are "
        "carried but not read by the forward pass"
        if args.flux
        else "carried in the cell graph and NOT read by the forward pass"
    )

    if args.print_data:
        print("\n=== cell graph ===")
        print(dataset.cell_graph)
        print("\n=== dataset[0] ===")
        print(dataset[0])
        print("\n=== one training batch ===")
        print(next(iter(module.train_dataloader())))
        print(f"\ntrainable parameters {n_params:,}")

    targets_by_split = {
        name: np.asarray(
            [float(table.loc[table["index"] == i, "titer"].iloc[0]) for i in idx]
        )
        for name, idx in splits.items()
    }
    mean = float(targets_by_split["train"].mean())
    std = float(targets_by_split["train"].std())

    nulls = lower_order_nulls(dataset, splits, targets_by_split)

    cohead: dict[str, Any] | None = None
    proteome_info: dict[str, Any] | None = None
    if args.proteome_cohead or args.proteome_input:
        columns = list(dataset.proteome_columns)
        node_position = {
            node: i for i, node in enumerate(dataset.cell_graph["gene"].node_ids)
        }
        missing = [locus for locus in columns if locus not in node_position]
        if missing:
            raise ValueError(
                f"{len(missing)} pinned proteome columns are not gene nodes of this "
                f"cell graph ({missing[:5]}); the per-gene head cannot emit them"
            )
        col_idx = torch.tensor(
            [node_position[locus] for locus in columns], dtype=torch.long, device=device
        )
        proteome_mean, proteome_std, statistics = proteome_statistics(
            module, device, len(columns)
        )
        cohead = {
            "col_idx": col_idx,
            "mean": proteome_mean,
            "std": proteome_std,
            "weight": args.proteome_weight,
            # Where the proteome enters. as_target is the co-head arm, as_input the
            # conditioning arm, and they are mutually exclusive above.
            "as_target": bool(args.proteome_cohead),
            "as_input": bool(args.proteome_input),
            "loss": proteome_loss,
            "n_genes": int(dataset.cell_graph["gene"].num_nodes),
        }
        paired = {
            name: int(table.loc[table["index"].isin(idx), "has_proteome"].sum())
            for name, idx in splits.items()
        }
        proteome_info = {
            "label": PROTEOME_LABEL,
            "role": "input" if args.proteome_input else "co-head target",
            "loss": proteome_loss if args.proteome_cohead else None,
            "head": PROTEOME_HEAD if args.proteome_cohead else None,
            "n_columns": len(columns),
            "weight": args.proteome_weight,
            "target_transform": (
                "log1p of percent-of-proteome, then per-protein standardization on "
                "the train split; a modeling choice, not a store fact"
            ),
            "paired_records_per_split": paired,
            "train_statistics": statistics,
        }
        log.info(
            "proteome %s: %d columns, weight %g, paired records %s",
            "input" if args.proteome_input else f"co-head ({proteome_loss})",
            len(columns),
            args.proteome_weight,
            paired,
        )

    run = None
    if args.wandb:
        import wandb

        run = wandb.init(
            project=args.project,
            group=args.group,
            name=f"{split_label}-{args.tag}-seed{args.seed}",
            config=vars(args)
            | {"n_params": n_params, "splits": {k: len(v) for k, v in splits.items()}},
        )

    if args.no_decay_bias:
        # A parameter is exempt when it is one-dimensional, which covers every
        # bias, every LayerNorm weight and the flux layer's scalar parameters,
        # and keeps every weight MATRIX decayed. Shape is the right test rather
        # than the name: the heads are built by the model, not here, so a name
        # filter would silently miss a head added later.
        decayed = [p for p in model.parameters() if p.requires_grad and p.dim() > 1]
        exempt = [p for p in model.parameters() if p.requires_grad and p.dim() <= 1]
        groups: list[dict[str, Any]] = [
            {"params": decayed, "weight_decay": args.weight_decay},
            {"params": exempt, "weight_decay": 0.0},
        ]
        log.info(
            "weight decay on %d parameter tensors, exempt on %d",
            len(decayed),
            len(exempt),
        )
        optimizer = torch.optim.AdamW(groups, lr=args.lr)
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )

    # The selection rule, as a sign and a key, so the loop reads the same for
    # both. Spearman is maximized and MSE is minimized, and the trial's stated
    # objective is Spearman, so running it on MSE has to be an explicit choice.
    # val_crps is the third rule: CRPS is minimized like the MSE, and it scores the
    # whole predictive distribution rather than the median alone.
    select_key = {"val_mse": "mse", "val_spearman": "spearman", "val_crps": "crps"}[
        select_on
    ]
    select_sign = -1.0 if select_on == "val_spearman" else 1.0
    started = time.time()

    best_state, best, history, graph_reg_seen = train_loop(
        model,
        cell_graph,
        module,
        device,
        optimizer,
        mean,
        std,
        args.epochs,
        args.patience,
        select_key,
        select_sign,
        run,
        prefix="",
        step_offset=0,
        cohead=cohead,
        loss_name=args.loss,
    )

    if args.graph_reg_lambda > 0.0 and graph_reg_seen == 0.0:
        raise ValueError(
            "graph regularization was switched on and graph_reg_loss was 0.0 at "
            "every epoch, so no channel was ever regularized and the run would "
            "have been reported as a graph-regularized result. This is exactly "
            "how the 031 campaign recorded 378 unregularized cells as "
            "regularized ones. Check that --graph-reg-layer names a block the "
            "stack has."
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    selected_test = evaluate(
        model, cell_graph, module.test_dataloader(), device, mean, std, cohead
    )
    val = evaluate(
        model, cell_graph, module.val_dataloader(), device, mean, std, cohead
    )
    test = selected_test
    test_observed, test_predicted = predict(
        model, cell_graph, module.test_dataloader(), device, mean, std, cohead
    )
    # The nulls are fit on the same splits in the same order, so one observed
    # vector serves the model and every null and the bootstrap can resample
    # record positions once and index all of them with it.
    if len(test_observed) != len(targets_by_split["test"]):
        raise ValueError(
            f"the test loader yielded {len(test_observed)} records and the "
            f"split holds {len(targets_by_split['test'])}; the saved "
            f"predictions would not line up with the nulls' and a paired "
            f"bootstrap over them would be comparing different records"
        )

    # The model whose test score is reported: phase 1's selected checkpoint, or the
    # refit model when the forward protocol runs. Anything scored on the test split
    # has to be scored on the same one.
    scored_model: nn.Module = model
    refit: dict[str, Any] | None = None
    if args.refit:
        # Phase 2 of the task's forward protocol. The epoch count is the one
        # phase 1 chose on the validation part; it is not re-chosen here, because
        # the validation part is inside this phase's training set and stopping on
        # it again would be stopping on training data. The model is rebuilt from
        # scratch at the same seed rather than fine-tuned from phase 1, so the
        # scored model saw each of its training records the same number of times.
        refit_epochs = best["epoch"] + 1
        log.info(
            "refit: %d records, %d epochs, the epoch chosen on validation",
            len(refit_indices or []),
            refit_epochs,
        )
        if set(refit_indices or []) != set(splits["train"]) | set(splits["val"]):
            raise ValueError(
                "the refit set is not train plus validation, so the second phase "
                "would not fit on everything measured before the test cycle. A "
                "flag that shrinks train, --fidelity-tier for one, cannot be "
                "combined with --refit"
            )
        if args.no_decay_bias:
            raise ValueError(
                "--no-decay-bias and --refit together would score a refit built "
                "with a different optimizer than phase 1's; give the refit its "
                "own parameter groups before combining them"
            )
        set_seed(args.seed)
        # The SAME data module as phase 1, not a second one with train = refit:
        # CellDataModule refuses a record pinned to two splits, and the refit set
        # is train plus validation by construction. train_on_val makes the pass
        # over the validation records a training pass instead.
        refit_module = module
        # A FRESH flux layer, not phase 1's. ``build_model`` takes an
        # already-built FluxLayer and keeps the object, so passing the one phase 1
        # trained would hand the refit a partly trained metabolic layer inside an
        # otherwise reinitialized model, and "reinitialize at the same seed" would
        # be false for exactly the arm the flux runs are for.
        refit_flux_layer = None
        refit_precursors = None
        if args.flux:
            refit_flux_layer, refit_precursors, _ = build_flux_layer(
                dataset,
                args.hidden,
                args.gem_model,
                device,
                reaction_embed=args.flux_reaction_embed,
            )
        refit_model = build_model(
            dataset,
            args.hidden,
            args.layers,
            args.heads,
            args.dropout,
            device,
            flux_layer=refit_flux_layer,
            precursor_indices=refit_precursors,
            graph_reg_config=graph_reg_config,
            graph_reg_lambda=args.graph_reg_lambda,
            with_proteome_head=args.proteome_cohead,
            param_dim=param_dim,
            proteome_param_dim=proteome_param_dim,
            with_observed_proteome=args.proteome_input,
            learnable_embedding=args.learnable_embedding,
        )
        refit_optimizer = torch.optim.AdamW(
            refit_model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        _, _, refit_history, _ = train_loop(
            refit_model,
            cell_graph,
            refit_module,
            device,
            refit_optimizer,
            mean,
            std,
            refit_epochs,
            None,
            select_key,
            select_sign,
            run,
            prefix="refit/",
            step_offset=len(history),
            train_on_val=True,
            cohead=cohead,
            loss_name=args.loss,
        )
        test = evaluate(
            refit_model,
            cell_graph,
            refit_module.test_dataloader(),
            device,
            mean,
            std,
            cohead,
        )
        test_observed, test_predicted = predict(
            refit_model,
            cell_graph,
            refit_module.test_dataloader(),
            device,
            mean,
            std,
            cohead,
        )
        scored_model = refit_model
        refit = {
            "epochs": refit_epochs,
            "refit_records": len(refit_indices or []),
            "test": test,
            "history": refit_history,
        }

    design_test = design_mean_metrics(
        table, list(splits["test"]), test_observed, test_predicted, mean, std
    )
    # The CULTURE KEY of every saved prediction, in the order the predictions are
    # saved. ``test_indices`` alone is a position in THIS build's query order, which
    # is not the benchmark task's ``record_index``, so a run's predictions could be
    # scored here and nowhere else: the board exporter could post the baselines and
    # not the model. The released replicate id and the recovered cycle together name
    # one culture, which is the unit the task's own record table keys on.
    test_keys = [
        f"{table.loc[table['index'] == i, 'replicate_id'].iloc[0]}@"
        f"{table.loc[table['index'] == i, 'cycle'].iloc[0]}"
        for i in splits["test"]
    ]
    passing = np.array(
        [
            bool(table.loc[table["index"] == i, "passed_crispri_filter"].iloc[0])
            for i in splits["test"]
        ]
    )
    passing_test = (
        regression_metrics(test_observed[passing], test_predicted[passing], mean, std)
        if int(passing.sum()) >= 3
        else None
    )

    if cohead is not None and cohead["as_target"] and proteome_info is not None:
        proteome_info["test_loss"] = proteome_loss_over(
            scored_model, cell_graph, module.test_dataloader(), device, cohead
        )
    report = {
        "args": vars(args),
        "device": str(device),
        "n_params": n_params,
        "param_breakdown": param_breakdown,
        "model_label": model_label,
        # The arm label, so a roll-up can group the with-co-head rows against the
        # without-co-head ones on the same split and seed.
        "arm": (
            "proteome_cohead"
            if args.proteome_cohead
            else ("proteome_input" if args.proteome_input else "titer_only")
        ),
        "proteome": proteome_info,
        "metabolism_role": metabolism_role,
        # The objective and, when it is distributional, the test-split interval
        # read off the SCORED model: its CRPS, its empirical coverage of the
        # nominal central 80 percent, and the mean spread of its atoms. These are
        # the numbers an interval may be quoted with, and the coverage is what
        # says whether it may be quoted at all.
        "objective": args.loss,
        # The three calibration numbers of the SCORED model, at the top level under
        # the names the figure and table scripts read. They are null on an MSE run,
        # which is a statement that the point head has no predictive distribution
        # to calibrate rather than a coverage of zero.
        "test_coverage_80": test.get("coverage"),
        "test_atom_spread": test.get("spread"),
        "test_crps": test.get("crps"),
        "distribution": (
            None
            if args.loss != "crps"
            else {
                "quantile_atoms": args.quantile_atoms,
                "nominal_coverage": NOMINAL_COVERAGE,
                "test_crps": test["crps"],
                "test_coverage": test["coverage"],
                "test_spread": test["spread"],
                "test_spread_raw": test["spread_raw"],
                "test_interval_width_raw": test["interval_width_raw"],
                "val_crps": val["crps"],
                "val_coverage": val["coverage"],
                "val_spread": val["spread"],
                "point_prediction": "median of the K atoms",
                "spread_units": (
                    "sample sd of the K atoms, standardized; _raw in ug/mL"
                ),
            }
        ),
        "selection_rule": select_on,
        "split_label": split_label,
        "protocol": (
            "select on val, refit on train plus val, score test once"
            if args.refit
            else "select on val, score test with the selected checkpoint"
        ),
        "graph_reg": (
            None
            if graph_reg_config is None
            else {
                "lambda": args.graph_reg_lambda,
                "layer": args.graph_reg_layer,
                "channels": list(graph_reg_config["regularized_heads"]),
                "max_epoch_loss": graph_reg_seen,
            }
        ),
        "val_is_selection_set": True,
        "mse_units": "standardized by the train split mean and sd",
        "flux": flux_info,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "train_titer_mean": mean,
        "train_titer_std": std,
        "best_epoch": best["epoch"],
        "epochs_run": len(history),
        "seconds": time.time() - started,
        "cgt": {"val": val, "test": test},
        "cgt_test_no_refit": selected_test,
        "cgt_test_design_means": design_test,
        "cgt_test_passing_filter": passing_test,
        "refit": refit,
        "test_keys": test_keys,
        "test_indices": [int(i) for i in splits["test"]],
        "test_observed": [float(x) for x in test_observed],
        "test_predicted": [float(x) for x in test_predicted],
        "lower_order_nulls": nulls,
        "history": history,
    }
    out = osp.join(results_dir, f"train_{split_label}_{args.tag}_seed{args.seed}.json")
    with open(out, "w") as handle:
        json.dump(report, handle, indent=2)

    print("\n=== result table ===")
    print(
        f"split {split_label}. selection: {select_on}. MSE standardized; rho "
        f"is Spearman, r is Pearson, RMSE and MAE in ug/mL. val is the SELECTION "
        f"set, not held out."
    )
    header = (
        f"{'model':<22}{'val rho':>9}{'val r':>8}{'val MSE':>9}"
        f"{'test rho':>10}{'test r':>8}{'test MSE':>10}{'test RMSE':>10}"
        f"{'test MAE':>9}{'test NMSE':>10}"
    )
    print(header)

    def table_row(label: str, v: dict[str, float], t: dict[str, float]) -> None:
        print(
            f"{label:<22}{v['spearman']:>+9.3f}{v['pearson']:>+8.3f}"
            f"{v['mse']:>9.4f}{t['spearman']:>+10.3f}{t['pearson']:>+8.3f}"
            f"{t['mse']:>10.4f}{t['rmse']:>10.1f}{t['mae']:>9.1f}"
            f"{t['nmse']:>10.3f}"
        )

    table_row(model_label, val, test)
    for name, scores in nulls.items():
        table_row(name, scores["val_metrics"], scores["test_metrics"])
    print(
        f"\ntest on DESIGN MEANS, the task headline: rho "
        f"{design_test['spearman']:+.3f}, r {design_test['pearson']:+.3f}, R2 "
        f"{design_test['r2']:+.3f} over {int(design_test['n'])} designs"
    )
    if args.loss == "crps":
        print(
            f"\n{args.quantile_atoms}-atom predictive distribution, trained on CRPS. "
            f"test CRPS {test['crps']:.4f}, val CRPS {val['crps']:.4f} "
            f"(standardized). Central {NOMINAL_COVERAGE:.0%} interval: coverage "
            f"{test['coverage']:.3f} on test and {val['coverage']:.3f} on val "
            f"against a nominal {NOMINAL_COVERAGE:.2f}; mean atom spread "
            f"{test['spread_raw']:.1f} ug/mL, mean interval width "
            f"{test['interval_width_raw']:.1f} ug/mL on test."
        )
    if args.refit:
        print(
            f"refit {refit_epochs} epochs on {len(refit_indices or [])} records: "
            f"test rho {test['spearman']:+.3f} against "
            f"{selected_test['spearman']:+.3f} without the refit"
        )
    print(f"\nbest epoch {best['epoch']} of {len(history)} run")
    if run is not None:
        for split_name, scores in (("val", val), ("test", test)):
            for metric, value in scores.items():
                run.summary[f"{split_name}/{metric}"] = value
        for metric, value in design_test.items():
            run.summary[f"test_design/{metric}"] = value
        run.summary["best_epoch"] = best["epoch"]
        run.summary["arm"] = report["arm"]
        # The input arm carries no proteome loss: its second head does not exist,
        # because the proteome is what the model READS there rather than predicts.
        if proteome_info is not None and "test_loss" in proteome_info:
            run.summary["test/proteome_loss"] = proteome_info["test_loss"]
        run.finish()
    print(f"report -> {out}")


if __name__ == "__main__":
    main()
