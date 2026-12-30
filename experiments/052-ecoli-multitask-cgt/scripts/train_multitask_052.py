# experiments/052-ecoli-multitask-cgt/scripts/train_multitask_052.py
# [[experiments.052-ecoli-multitask-cgt.scripts.train_multitask_052]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/052-ecoli-multitask-cgt/scripts/train_multitask_052
"""Train the multitask Cell Graph Transformer of experiment 052 on one arm and one fold.

ONE FORWARD PASS PER BATCH OF GENES, one head per active label block. The cell is the
4,290 MG1655 protein-coding tokens of ``ecoli_cgt_data.build_cell_graph`` (CaLM plus
ProtT5 features, the six STRING v12.5 channels, iML1515); a sample is one gene token,
knocked down or deleted; the label blocks are the nine matrices of
``multitask_store_052.py`` on that gene axis.

**Arms** (``--arm``). Each is one change from the arm above it:

``A2``  the three target columns of the Rapp 2026 metabolome only, read from the pooled
        gene representations by one three-output head.
``A3``  A2 with the metabolic module on the forward path (``--flux`` is implied): the
        target is read by THREE ``flux_scalar`` heads, one per target metabolite, whose
        ``precursor_indices`` is that metabolite's own iML1515 index. The model supports
        several such heads beside pooled heads: the flux layer runs once per batch and
        every flux head reads the same flux vector and its turnover.
``A4``  A3 plus the four fitness blocks. The Rapp 2026 growth AUC head is a
        ``flux_scalar`` head on the biomass reaction's substrates, as experiment 051 runs
        growth; the Wang, Campos and Baba fitness heads are pooled, because the flux head
        emits one value and those blocks have several condition columns.
``A5``  A4 plus the three metabolome blocks.
``A6``  A5 plus morphology and essentiality, which is all nine blocks.

**Loss.** A block's loss is the mean over its kept columns of the mean squared error over
that column's measured entries, on labels standardized by the TRAIN part's per-column mean
and standard deviation; a column that is all-NaN or constant over the train part is
dropped and counted. Essentiality is binary and uses BCE with logits on the raw label, not
a standardized MSE. The total is the mean over the blocks that carry a measured entry,
plus the graph-regularization term when ``--graph-reg-lambda`` is positive. ``train/loss``
is the epoch mean of that objective over the optimizer's batches; ``val/loss`` is the same
formula over the whole validation part.

**Selection is on the TARGET head, in every arm.** The arms differ in which blocks are in
``val/loss``, so that total is not comparable across arms; ``val/target/loss``, the
standardized MSE over the three target columns, exists in every arm and is both the
early-stopping signal and the checkpoint rule. The run record ALSO carries the registered
window, the mean of every validation key over the last 20 percent of the epochs actually
run, with the epochs it covers, so a result can be read without the selected epoch.

**The test part stays locked.** It is scored once, at the kept epoch, only when
``--unlock-test REASON`` is given, and the reason goes on the record.

Run from this script's directory (the 051 helpers are imported by path):
    python train_multitask_052.py --arm A6 --fold 0 --seed 0 --max-train 64 --epochs 2
"""

from __future__ import annotations

import argparse
import json
import math
import os
import os.path as osp
import sys
import time
from typing import Any

import numpy as np
import torch
from dotenv import load_dotenv
from numpy.typing import NDArray
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

load_dotenv()

HERE = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(
    0,
    osp.join(
        osp.dirname(osp.dirname(HERE)), "051-ecoli-cgt-metabolic-module", "scripts"
    ),
)

from torchcell.metabolism.flux_layer import FluxLayer  # noqa: E402
from torchcell.models.cell_graph_transformer_metabolism import (  # noqa: E402
    CellGraphTransformerMetabolism,
)

from ecoli_cgt_data import (  # noqa: E402  isort:skip
    EMBEDDING_NAMES,
    CellGraphBundle,
    build_cell_graph,
    describe,
    perturbation_batch,
)
from folds_052 import parts, read_folds  # noqa: E402
from multitask_store_052 import (  # noqa: E402
    BINARY_BLOCKS,
    RESULTS,
    TARGET_FEATURES,
    TARGET_SLUG,
    MultitaskStore,
    load_store,
    slug_of,
)
from train_ecoli_cgt import (  # noqa: E402
    build_flux_layer,
    graph_regularization,
    set_seed,
)

from generate_052_cql import BLOCKS  # noqa: E402  isort:skip

WANDB_PROJECT = "torchcell_052-ecoli-multitask-cgt"
#: Every block slug, in the query's block order.
ALL_BLOCKS: tuple[str, ...] = tuple(slug_of(d) for d, _, _, _ in BLOCKS)
#: The label blocks each arm trains, beside the target, which every arm trains.
ARM_BLOCKS: dict[str, tuple[str, ...]] = {
    "A2": (),
    "A3": (),
    "A4": ("rapp_auc", "wang_fit", "camp_gr", "baba_yield"),
    "A5": (
        "rapp_auc",
        "wang_fit",
        "camp_gr",
        "baba_yield",
        "rapp_met",
        "rapp_tgt",
        "fuhr_met",
    ),
    "A6": ALL_BLOCKS,
}
#: Arms that put the metabolic module on the forward path.
FLUX_ARMS: tuple[str, ...] = ("A3", "A4", "A5", "A6")
#: The block whose head reads the flux layer's biomass substrates in a flux arm.
BIOMASS_BLOCK = "rapp_auc"
#: Share of the epochs actually run that the registered window covers.
WINDOW_SHARE = 0.2


def masked_pearson(
    truth: NDArray[np.float64], prediction: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Per-column Pearson r over the entries both arrays measure."""
    mask = np.isfinite(truth) & np.isfinite(prediction)
    y = np.where(mask, truth, np.nan)
    p = np.where(mask, prediction, np.nan)
    n = mask.sum(axis=0)
    safe = np.maximum(n, 1)
    y_mean = np.nan_to_num(y).sum(axis=0) / safe
    p_mean = np.nan_to_num(p).sum(axis=0) / safe
    y_centered = np.where(mask, y - y_mean, 0.0)
    p_centered = np.where(mask, p - p_mean, 0.0)
    numerator = (y_centered * p_centered).sum(axis=0)
    denominator = np.sqrt((y_centered**2).sum(axis=0) * (p_centered**2).sum(axis=0))
    out = np.full(truth.shape[1], np.nan)
    ok = (n >= 3) & (denominator > 0)
    out[ok] = numerator[ok] / denominator[ok]
    return out


def masked_spearman(
    truth: NDArray[np.float64], prediction: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Per-column Spearman rho: Pearson of the per-column ranks of the measured entries."""
    mask = np.isfinite(truth) & np.isfinite(prediction)
    y = np.where(mask, truth, np.nan)
    p = np.where(mask, prediction, np.nan)
    return masked_pearson(
        rankdata(y, axis=0, nan_policy="omit"), rankdata(p, axis=0, nan_policy="omit")
    )


def column_mse(
    truth: NDArray[np.float64], prediction: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Per-column mean squared error over the entries both arrays measure."""
    mask = np.isfinite(truth) & np.isfinite(prediction)
    error = np.where(mask, (truth - np.nan_to_num(prediction)) ** 2, 0.0)
    counts = mask.sum(axis=0)
    out = np.full(truth.shape[1], np.nan)
    scored = counts > 0
    out[scored] = error.sum(axis=0)[scored] / counts[scored]
    return out


def block_loss(
    prediction: torch.Tensor, target: torch.Tensor, binary: bool
) -> torch.Tensor | None:
    """One block's loss over a batch, or None when the batch measures nothing of it.

    The mean over the block's columns of each column's own masked mean, so a column that
    is measured on few genes still weighs as one column. For a binary block the per-column
    statistic is BCE with logits on the raw 0/1 label instead of a squared error.
    """
    measured = ~torch.isnan(target)
    counts = measured.sum(dim=0)
    scored = counts > 0
    if not bool(scored.any()):
        return None
    filled = torch.nan_to_num(target)
    if binary:
        per_entry = nn.functional.binary_cross_entropy_with_logits(
            prediction, filled, reduction="none"
        )
    else:
        per_entry = (prediction - filled) ** 2
    per_column = (per_entry * measured).sum(dim=0)[scored] / counts[scored]
    return per_column.mean()


class Labels:
    """One block's standardized labels, its kept columns and its head specification."""

    def __init__(
        self,
        slug: str,
        store: MultitaskStore,
        train: NDArray[np.int64],
        columns: list[int] | None = None,
    ) -> None:
        """Standardize by the train part, or keep the raw label for a binary block."""
        raw = np.asarray(store.y[slug], dtype=np.float64)
        names = list(store.columns[slug])
        if columns is not None:
            raw = raw[:, columns]
            names = [names[i] for i in columns]
        self.slug = slug
        self.binary = slug in BINARY_BLOCKS
        measured = ~np.isnan(raw[train])
        counts = measured.sum(axis=0)
        if self.binary:
            keep = counts > 0
            self.mean = np.zeros(raw.shape[1])
            self.std = np.ones(raw.shape[1])
        else:
            mean = np.full(raw.shape[1], np.nan)
            std = np.full(raw.shape[1], np.nan)
            for column in np.flatnonzero(counts >= 2):
                values = raw[train, column][measured[:, column]]
                mean[column] = values.mean()
                std[column] = values.std()
            keep = (counts >= 2) & (std > 0)
            self.mean = mean
            self.std = std
        self.kept = np.flatnonzero(keep)
        self.dropped = [names[i] for i in np.flatnonzero(~keep)]
        self.columns = [names[i] for i in self.kept]
        kept_raw = raw[:, self.kept]
        self.raw = kept_raw
        self.z = (
            kept_raw
            if self.binary
            else (kept_raw - self.mean[self.kept]) / self.std[self.kept]
        )
        self.tensor = torch.from_numpy(self.z).float()

    @property
    def width(self) -> int:
        """Columns the head emits."""
        return len(self.kept)


def head_specs(
    arm: str,
    labels: dict[str, Labels],
    target_indices: dict[str, int],
    substrates: list[int],
    dropout: float,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    """``heads_config`` for the arm, and which head carries which block's columns."""
    heads: dict[str, dict[str, Any]] = {}
    owners: dict[str, list[str]] = {}
    if arm in FLUX_ARMS:
        for name, _, _ in TARGET_FEATURES:
            heads[f"target_{name}"] = {
                "kind": "flux_scalar",
                "output_dim": 1,
                "param_dim": 1,
                "precursor_indices": [target_indices[name]],
                "use_dense_flux": True,
            }
        owners[TARGET_SLUG] = [f"target_{name}" for name, _, _ in TARGET_FEATURES]
    else:
        heads[TARGET_SLUG] = {
            "kind": "vector",
            "output_dim": labels[TARGET_SLUG].width,
            "param_dim": 1,
            "use_gene_pool": True,
            "use_pert_pool": True,
            "dropout": dropout,
        }
        owners[TARGET_SLUG] = [TARGET_SLUG]
    for slug in ARM_BLOCKS[arm]:
        width = labels[slug].width
        if slug == BIOMASS_BLOCK and arm in FLUX_ARMS:
            if width != 1:
                raise ValueError(
                    f"{slug} has {width} columns and a flux_scalar head emits one value"
                )
            heads[slug] = {
                "kind": "flux_scalar",
                "output_dim": 1,
                "param_dim": 1,
                "precursor_indices": substrates,
                "use_dense_flux": True,
            }
        elif width == 1:
            heads[slug] = {
                "kind": "scalar",
                "output_dim": 1,
                "param_dim": 1,
                "use_gene_pool": True,
                "use_pert_pool": True,
                "dropout": dropout,
            }
        else:
            heads[slug] = {
                "kind": "vector",
                "output_dim": width,
                "param_dim": 1,
                "use_gene_pool": True,
                "use_pert_pool": True,
                "dropout": dropout,
            }
        owners[slug] = [slug]
    return heads, owners


def build_model(
    bundle: CellGraphBundle,
    heads: dict[str, dict[str, Any]],
    args: argparse.Namespace,
    device: torch.device,
    flux_layer: FluxLayer | None,
) -> CellGraphTransformerMetabolism:
    """The CGT with one head per active label block."""
    reg = None
    if args.graph_reg_lambda > 0:
        reg = graph_regularization(
            bundle, args.graph_reg_layer, args.graph_reg_lambda, args.layers, args.heads
        )
    model = CellGraphTransformerMetabolism(
        gene_num=len(bundle.gene_ids),
        hidden_channels=args.hidden,
        num_transformer_layers=args.layers,
        num_attention_heads=args.heads,
        cell_graph=bundle.cell_graph,
        dropout=args.dropout,
        node_embeddings=bundle.node_embeddings,
        learnable_embedding_config={"enabled": False},
        perturbation_head_config={"enabled": False},
        heads_config=heads,
        flux_layer=flux_layer,
        graph_regularization_config=reg,
        graph_reg_lambda=args.graph_reg_lambda,
    ).to(device)
    if model.adjacency_matrices is not None:
        for channel, matrix in model.adjacency_matrices.items():
            model.adjacency_matrices[channel] = matrix.to(device)
    return model


def gather(
    outputs: dict[str, torch.Tensor], names: list[str], rows: int
) -> torch.Tensor:
    """One block's prediction, concatenating the heads that carry its columns."""
    pieces = [outputs[name].reshape(rows, -1) for name in names]
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)


@torch.no_grad()
def predict(
    model: nn.Module,
    cell_graph: Any,
    gene_index: NDArray[np.int64],
    owners: dict[str, list[str]],
    batch_size: int,
    device: torch.device,
) -> dict[str, NDArray[np.float64]]:
    """Every active block's prediction for every row of ``gene_index``, in order."""
    model.eval()
    collected: dict[str, list[NDArray[np.float64]]] = {slug: [] for slug in owners}
    for start in range(0, len(gene_index), batch_size):
        rows = gene_index[start : start + batch_size]
        batch = perturbation_batch(rows, device)
        _, reps = model(cell_graph, batch)
        for slug, names in owners.items():
            collected[slug].append(
                gather(reps["head_outputs"], names, len(rows))
                .float()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
    return {slug: np.concatenate(pieces) for slug, pieces in collected.items()}


def evaluate(
    predictions: dict[str, NDArray[np.float64]],
    labels: dict[str, Labels],
    rows: NDArray[np.int64],
) -> tuple[dict[str, float], float]:
    """Per-block validation losses and scores, and the total over the active blocks."""
    out: dict[str, float] = {}
    losses: list[float] = []
    for slug, prediction in predictions.items():
        label = labels[slug]
        truth = label.z[rows]
        if label.binary:
            probability = 1.0 / (1.0 + np.exp(-prediction))
            mask = np.isfinite(truth)
            counts = mask.sum(axis=0)
            scored = counts > 0
            per_entry = -(
                np.nan_to_num(truth) * np.log(np.clip(probability, 1e-7, 1.0))
                + (1.0 - np.nan_to_num(truth))
                * np.log(np.clip(1.0 - probability, 1e-7, 1.0))
            )
            per_column = (per_entry * mask).sum(axis=0)[scored] / counts[scored]
            loss = float(per_column.mean())
            scored_prediction = probability
            binary = np.isin(truth[:, 0], (0.0, 1.0))
            if binary.any() and len(np.unique(truth[binary, 0])) == 2:
                out[f"val/{slug}/auroc"] = float(
                    roc_auc_score(truth[binary, 0], probability[binary, 0])
                )
                out[f"val/{slug}/average_precision"] = float(
                    average_precision_score(truth[binary, 0], probability[binary, 0])
                )
        else:
            loss = float(np.nanmean(column_mse(truth, prediction)))
            scored_prediction = prediction
        out[f"val/{slug}/loss"] = loss
        out[f"val/{slug}/pearson"] = float(
            np.nanmean(masked_pearson(truth, scored_prediction))
        )
        out[f"val/{slug}/spearman"] = float(
            np.nanmean(masked_spearman(truth, scored_prediction))
        )
        losses.append(loss)
    return out, float(np.mean(losses))


def target_scores(
    prediction: NDArray[np.float64], labels: Labels, rows: NDArray[np.int64]
) -> dict[str, float]:
    """The per-metabolite target scores, logged in every arm."""
    truth = labels.z[rows]
    mse = column_mse(truth, prediction)
    pearson = masked_pearson(truth, prediction)
    spearman = masked_spearman(truth, prediction)
    out: dict[str, float] = {}
    for position, name in enumerate(labels.columns):
        short = name.split("[", 1)[0].split("|", 1)[0]
        key = {"pntoR": "pnto", "succ": "succ", "tyrL": "tyr"}.get(short, short)
        out[f"val/target/{key}/mse"] = float(mse[position])
        out[f"val/target/{key}/pearson"] = float(pearson[position])
        out[f"val/target/{key}/spearman"] = float(spearman[position])
    out["val/target/pearson"] = float(np.nanmean(pearson))
    out["val/target/spearman"] = float(np.nanmean(spearman))
    return out


def dead_share(
    prediction: NDArray[np.float64],
    store: MultitaskStore,
    rows: NDArray[np.int64],
    threshold: float,
    top: int = 50,
) -> dict[str, float]:
    """Objective 2's readout: how sick the top nominations are, against the base rate.

    The nominations are the validation genes with the highest PREDICTED pantothenate,
    ranked among the validation genes that carry a Rapp 2026 growth AUC label, so every
    nomination has a measured growth. The AUC label is a fitness relative to the
    non-targeting control, whose reference value the store records as 1.0, and
    ``threshold`` is half of it.
    """
    auc = store.y["rapp_auc"][rows, 0].astype(np.float64)
    pnto = prediction[:, 0]
    usable = np.isfinite(auc) & np.isfinite(pnto)
    if not usable.any():
        return {
            "val/dead/share_top50": float("nan"),
            "val/dead/base_rate": float("nan"),
            "val/dead/n_ranked": 0.0,
        }
    measured_auc = auc[usable]
    order = np.argsort(-pnto[usable])[:top]
    return {
        "val/dead/share_top50": float((measured_auc[order] < threshold).mean()),
        "val/dead/base_rate": float((measured_auc < threshold).mean()),
        "val/dead/n_ranked": float(len(order)),
    }


def arm_parts(
    arm: str,
    store: MultitaskStore,
    fold: NDArray[np.int64],
    k: int,
    active: tuple[str, ...],
) -> tuple[dict[str, NDArray[np.int64]], dict[str, int]]:
    """The arm's train, validation and test rows, and the counts behind them.

    Every arm trains on the same target-labelled genes of the fold's train folds, so an
    arm's extra blocks add genes rather than replacing them; the arms are therefore
    matched on the target genes they see per epoch, and ``--max-steps`` matches the rest.
    """
    split = parts(fold, k)
    has_target = ~np.isnan(store.y[TARGET_SLUG]).all(axis=1)
    has_any = has_target.copy()
    for slug in active:
        has_any |= store.measured(slug)
    counts: dict[str, int] = {}
    out: dict[str, NDArray[np.int64]] = {}
    for name, rows in split.items():
        target_rows = rows[has_target[rows]]
        extra_rows = rows[has_any[rows] & ~has_target[rows]] if active else rows[:0]
        counts[f"{name}_target"] = int(len(target_rows))
        counts[f"{name}_extra"] = int(len(extra_rows))
        out[name] = np.sort(np.concatenate([target_rows, extra_rows]))
    return out, counts


def window_means(
    history: list[dict[str, float]], share: float = WINDOW_SHARE
) -> dict[str, Any]:
    """The mean of every validation key over the last ``share`` of the epochs run.

    A key that is NaN on every epoch of the window stays NaN rather than becoming a
    number: that is a metric no column of the block could be scored on, and hiding it
    behind a zero would read as a measurement.
    """
    if not history:
        return {"epochs": [], "means": {}}
    size = max(1, int(math.ceil(len(history) * share)))
    window = history[-size:]
    keys = sorted({k for row in window for k in row if k.startswith("val/")})
    means: dict[str, float] = {}
    for key in keys:
        values = [row[key] for row in window if key in row]
        finite = [v for v in values if np.isfinite(v)]
        means[key] = float(np.mean(finite)) if finite else float("nan")
    return {
        "share": share,
        "epochs": [int(row["epoch"]) for row in window],
        "means": means,
    }


def main() -> None:
    """Train one arm on one fold, keep the best target epoch, write the run record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=tuple(ARM_BLOCKS))
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--embeddings", nargs="+", default=list(EMBEDDING_NAMES))
    parser.add_argument("--flux", action="store_true")
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--graph-reg-lambda", type=float, default=0.0)
    parser.add_argument("--graph-reg-layer", type=int, default=1)
    parser.add_argument("--max-train", type=int, default=None, help="smoke runs only")
    parser.add_argument("--max-val", type=int, default=None, help="smoke runs only")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="stop at this optimizer step count, for a step-matched control",
    )
    parser.add_argument("--tag", default="r01")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--group", default=None)
    parser.add_argument(
        "--unlock-test",
        default=None,
        metavar="REASON",
        help="score the locked test part once, with this reason on record",
    )
    args = parser.parse_args()

    flux = args.arm in FLUX_ARMS
    if args.flux and not flux:
        raise ValueError(
            f"--flux puts the metabolic module on the forward path, which is arm A3; "
            f"arm {args.arm} is the pooled baseline, so run --arm A3 instead"
        )
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    store = load_store()
    fold = read_folds(store)
    active = ARM_BLOCKS[args.arm]
    split, counts = arm_parts(args.arm, store, fold, args.fold, active)
    train, val, test = split["train"], split["val"], split["test"]
    if args.max_train is not None:
        train = train[: args.max_train]
    if args.max_val is not None:
        val = val[: args.max_val]

    labels: dict[str, Labels] = {
        TARGET_SLUG: Labels(TARGET_SLUG, store, train),
        **{slug: Labels(slug, store, train) for slug in active},
    }
    empty = [slug for slug, label in labels.items() if label.width == 0]
    if empty:
        raise ValueError(
            f"{empty} have no column the train part can standardize, so their head "
            "would emit nothing; drop the block from the arm or widen the train part"
        )
    bundle = build_cell_graph(embedding_names=tuple(args.embeddings))
    gene_index = store.token_index.reshape(-1, 1)

    flux_layer: FluxLayer | None = None
    substrates: list[int] = []
    flux_info: dict[str, Any] | None = None
    target_indices: dict[str, int] = {}
    if flux:
        flux_layer, substrates, flux_info = build_flux_layer(
            bundle, args.hidden, device
        )
        met_index = {m.id: i for i, m in enumerate(bundle.gem.model.metabolites)}
        target_indices = {
            name: met_index[metabolite] for name, _, metabolite in TARGET_FEATURES
        }
        recorded = store.record["target"]["iml1515_metabolite_indices"]
        if target_indices != recorded:
            raise ValueError(
                f"the target metabolite indices of this model {target_indices} are not "
                f"the ones the store recorded {recorded}"
            )
    heads, owners = head_specs(
        args.arm, labels, target_indices, substrates, args.dropout
    )
    model = build_model(bundle, heads, args, device, flux_layer)
    cell_graph = bundle.cell_graph.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    group = args.group or f"{args.tag}_{args.arm}"
    name = f"{args.tag}_{args.arm}_f{args.fold}_s{args.seed}"
    run = None
    if args.wandb:
        import wandb

        run = wandb.init(
            project=WANDB_PROJECT,
            group=group,
            name=name,
            config={**vars(args), "round": args.tag, "arm_label": group},
        )

    checkpoint = osp.join(RESULTS, "checkpoints", f"{name}.pt")
    os.makedirs(osp.dirname(checkpoint), exist_ok=True)
    os.makedirs(osp.join(RESULTS, "runs"), exist_ok=True)
    tensors = {slug: label.tensor for slug, label in labels.items()}
    steps_per_epoch = int(math.ceil(len(train) / args.batch_size))
    history: list[dict[str, float]] = []
    best = {"epoch": -1, "val/target/loss": float("inf")}
    rng = np.random.default_rng(args.seed)
    step = 0
    threshold = float(store.record["dead_threshold"])

    for epoch in range(args.epochs):
        started = time.time()
        model.train()
        order = rng.permutation(train)
        totals: dict[str, float] = {slug: 0.0 for slug in labels}
        seen: dict[str, int] = {slug: 0 for slug in labels}
        total_loss, total_reg, total_norm, batches = 0.0, 0.0, 0.0, 0
        for start in range(0, len(order), args.batch_size):
            rows = order[start : start + args.batch_size]
            batch = perturbation_batch(gene_index[rows], device)
            _, reps = model(cell_graph, batch)
            parts_of_loss: list[torch.Tensor] = []
            for slug, names in owners.items():
                prediction = gather(reps["head_outputs"], names, len(rows))
                loss = block_loss(
                    prediction, tensors[slug][rows].to(device), labels[slug].binary
                )
                if loss is None:
                    continue
                parts_of_loss.append(loss)
                totals[slug] += float(loss.detach()) * len(rows)
                seen[slug] += len(rows)
            if not parts_of_loss:
                continue
            objective = torch.stack(parts_of_loss).mean()
            reg = reps["graph_reg_loss"]
            optimizer.zero_grad()
            (objective + reg).backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            total_loss += float(objective.detach())
            total_reg += float(reg.detach())
            total_norm += float(norm)
            batches += 1
            if args.max_steps is not None and step >= args.max_steps:
                break

        trained = time.time()
        predictions = predict(
            model, cell_graph, gene_index[val], owners, args.batch_size, device
        )
        scores, val_loss = evaluate(predictions, labels, val)
        row: dict[str, float] = {
            "epoch": float(epoch),
            "step": float(step),
            "train/loss": total_loss / max(batches, 1),
            "val/loss": val_loss,
            "train/lr": float(optimizer.param_groups[0]["lr"]),
            "train/grad_norm": total_norm / max(batches, 1),
            "train/graph_reg_loss": total_reg / max(batches, 1),
            "seconds": time.time() - started,
            "seconds/train": trained - started,
            "seconds/val": time.time() - trained,
            "seconds_per_step": (trained - started) / max(batches, 1),
            **{
                f"train/{slug}/loss": totals[slug] / seen[slug]
                for slug in labels
                if seen[slug]
            },
            **scores,
            **target_scores(predictions[TARGET_SLUG], labels[TARGET_SLUG], val),
            **dead_share(predictions[TARGET_SLUG], store, val, threshold),
            "val/dead/threshold": threshold,
        }
        history.append(row)
        if run is not None:
            run.log(row)
        print(json.dumps({k: round(v, 6) for k, v in row.items()}), flush=True)
        if row["val/target/loss"] < best["val/target/loss"]:
            best = {"epoch": epoch, "val/target/loss": row["val/target/loss"]}
            torch.save(model.state_dict(), checkpoint)
        elif epoch - best["epoch"] >= args.patience:
            break
        if args.max_steps is not None and step >= args.max_steps:
            break

    model.load_state_dict(torch.load(checkpoint, map_location=device))
    predictions = predict(
        model, cell_graph, gene_index[val], owners, args.batch_size, device
    )
    scores, val_loss = evaluate(predictions, labels, val)
    record: dict[str, Any] = {
        "args": vars(args),
        "arm_blocks": list(owners),
        "heads": {
            key: {k: v for k, v in spec.items() if k != "precursor_indices"}
            | (
                {"n_precursor_indices": len(spec["precursor_indices"])}
                if "precursor_indices" in spec
                else {}
            )
            for key, spec in heads.items()
        },
        "store": store.digest,
        "fold_counts": counts,
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "n_test": int(len(test)),
        "steps_per_epoch": steps_per_epoch,
        "steps_run": step,
        "columns_kept": {slug: label.width for slug, label in labels.items()},
        "columns_dropped": {
            slug: label.dropped for slug, label in labels.items() if label.dropped
        },
        "cell_graph": describe(bundle),
        "flux": flux_info,
        "target_metabolite_indices": target_indices,
        "parameters": model.num_parameters,
        "best_epoch": best["epoch"],
        "epochs_run": len(history),
        "selection_rule": (
            "the checkpoint is the epoch with the lowest val/target/loss, the "
            "standardized MSE over the three target columns, which exists in every arm; "
            "early stopping is on the same key with --patience epochs"
        ),
        "window_rule": (
            "the registered window is the last 20 percent of the epochs actually run; "
            "its means are reported beside the selected epoch, never instead of it"
        ),
        "loss_rule": (
            "a block's loss is the mean over its kept columns of the masked mean squared "
            "error on train-standardized labels (BCE with logits for a binary block); "
            "the objective is the mean over the blocks a batch measures, plus the graph "
            "regularization term; train/loss is its epoch mean over batches and val/loss "
            "is the same formula over the whole validation part"
        ),
        "val": scores,
        "window": window_means(history),
        "history": history,
    }
    if args.unlock_test is not None:
        test_predictions = predict(
            model, cell_graph, gene_index[test], owners, args.batch_size, device
        )
        test_scores, test_loss = evaluate(test_predictions, labels, test)
        record["test_unlock_reason"] = args.unlock_test
        record["test"] = {
            k.replace("val/", "test/"): v for k, v in test_scores.items()
        } | {"test/loss": test_loss}
    out = osp.join(RESULTS, "runs", f"{name}.json")
    with open(out, "w") as handle:
        json.dump(record, handle, indent=1)
    if run is not None:
        run.summary.update(
            {f"best/{k}": v for k, v in scores.items()} | {"best/epoch": best["epoch"]}
        )
        run.finish()
    print(f"best epoch {best['epoch']}: val/target/loss {best['val/target/loss']}")
    print(f"record -> {out}")


if __name__ == "__main__":
    main()
