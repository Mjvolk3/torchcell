# experiments/051-ecoli-cgt-metabolic-module/scripts/train_ecoli_cgt.py
# [[experiments.051-ecoli-cgt-metabolic-module.scripts.train_ecoli_cgt]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/051-ecoli-cgt-metabolic-module/scripts/train_ecoli_cgt
"""Train the Cell Graph Transformer on one E. coli benchmark task and one pinned split.

The model is ``CellGraphTransformerMetabolism`` over the cell graph of
``ecoli_cgt_data.build_cell_graph``: CaLM and ProtT5 gene features, the six STRING
v12.5 channels, and iML1515.

**Where the metabolic module enters the prediction.** With ``--flux`` a ``FluxLayer``
built from iML1515 turns the gene representations into a flux vector and the head reads
that vector (``flux_scalar``), with the turnover of the biomass reaction's substrates
as its named metabolites. That head emits one value, so ``--flux`` is available for the
two single-target tasks (growth rate, gene interaction). Without ``--flux`` the head
reads the pooled gene representations and the reaction and metabolite stores are in the
cell graph but not on the forward path, so a run without ``--flux`` says nothing about
metabolism. The thermodynamic term is off: no reaction free-energy table is sourced
for iML1515.

Targets are standardized with the training part's per-target mean and standard
deviation, and the loss is the mean squared error over measured entries plus the graph
regularization term when ``--graph-reg-lambda`` is positive. The epoch with the lowest
validation loss is kept. Scores come from ``task.score``, the function the benchmark
leaderboard uses, on the validation part. The test part stays locked unless
``--unlock-test`` gives a reason, which scores it once with the kept epoch.
"""

from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import random
import time
from typing import Any

import numpy as np
import torch
from dotenv import load_dotenv
from numpy.typing import NDArray
from torch import nn

from torchcell.metabolism.constraints import build_gem_tensors
from torchcell.metabolism.flux_layer import FluxLayer, FluxLayerConfig
from torchcell.models.cell_graph_transformer_metabolism import (
    CellGraphTransformerMetabolism,
)
from torchcell.tasks import ECOLI_TASKS

from ecoli_cgt_data import (  # isort: skip
    EMBEDDING_NAMES,
    CellGraphBundle,
    TaskTensors,
    build_cell_graph,
    describe,
    perturbation_batch,
    task_tensors,
)

load_dotenv()

RESULTS = osp.join(
    os.environ["EXPERIMENT_ROOT"], "051-ecoli-cgt-metabolic-module", "results"
)
HEAD_NAME = "task"
WANDB_PROJECT = "torchcell_051-ecoli-cgt-metabolic-module"


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_flux_layer(
    bundle: CellGraphBundle, hidden: int, device: torch.device
) -> tuple[FluxLayer, list[int], dict[str, Any]]:
    """The iML1515 flux layer and the biomass reaction's substrate metabolites."""
    if bundle.gem is None:
        raise ValueError("--flux needs the metabolic model; drop --no-metabolism")
    model = bundle.gem.model
    gem = build_gem_tensors(model, with_thermo=False)
    layer = FluxLayer(
        gem=gem,
        model_gene_ids=bundle.gene_ids,
        config=FluxLayerConfig(hidden_dim=hidden),
    ).to(device)
    if gem.biomass_index is None:
        raise ValueError("the model declares no biomass reaction in its objective")
    biomass = model.reactions.get_by_id(gem.rxn_ids[gem.biomass_index])
    met_index = {name: i for i, name in enumerate(gem.met_ids)}
    substrates = sorted(
        met_index[m.id]
        for m, coefficient in biomass.metabolites.items()
        if coefficient < 0
    )
    info = {
        "model_id": bundle.gem.model_id,
        "n_reactions": gem.n_reactions,
        "n_metabolites": gem.n_metabolites,
        "biomass_reaction": biomass.id,
        "biomass_substrates_read_by_the_head": len(substrates),
        "thermo": False,
    }
    return layer, substrates, info


def graph_regularization(
    bundle: CellGraphBundle, layer: int, lam: float, n_layers: int, n_heads: int
) -> dict[str, Any]:
    """One STRING channel per attention head, regularized on one block after the first."""
    channels = [
        relation
        for source, relation, target in bundle.cell_graph.edge_types
        if source == "gene" and target == "gene"
    ]
    if layer <= 0 or layer >= n_layers:
        raise ValueError(
            f"graph regularization on block {layer} of {n_layers}: it needs a block "
            f"in 1..{n_layers - 1}, so that a later block reads the shaped attention"
        )
    if n_heads != len(channels):
        raise ValueError(
            f"{len(channels)} gene-gene channels and {n_heads} heads; "
            f"set --heads {len(channels)}"
        )
    return {
        "regularized_heads": {
            channel: {"layer": [layer], "head": index, "lambda": lam}
            for index, channel in enumerate(channels)
        },
        "row_sampling_rate": 1.0,
    }


def build_model(
    bundle: CellGraphBundle,
    n_targets: int,
    args: argparse.Namespace,
    device: torch.device,
    flux_layer: FluxLayer | None,
    substrates: list[int] | None,
) -> CellGraphTransformerMetabolism:
    """The CGT with one head for the task."""
    head: dict[str, Any]
    if flux_layer is not None:
        if n_targets != 1:
            raise ValueError(
                f"--flux reads one value from the flux vector and this task has "
                f"{n_targets} targets; run it without --flux"
            )
        head = {
            "kind": "flux_scalar",
            "output_dim": 1,
            "param_dim": 1,
            "precursor_indices": substrates,
            "use_dense_flux": True,
        }
    elif n_targets == 1:
        head = {"kind": "scalar", "output_dim": 1, "param_dim": 1}
    else:
        head = {"kind": "vector", "output_dim": n_targets, "param_dim": 1}
    if flux_layer is None:
        head.update(use_gene_pool=True, use_pert_pool=True, dropout=args.dropout)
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
        heads_config={HEAD_NAME: head},
        flux_layer=flux_layer,
        graph_regularization_config=reg,
        graph_reg_lambda=args.graph_reg_lambda,
    ).to(device)
    if model.adjacency_matrices is not None:
        for channel, matrix in model.adjacency_matrices.items():
            model.adjacency_matrices[channel] = matrix.to(device)
    return model


def masked_mse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error over the entries of ``target`` that were measured."""
    measured = ~torch.isnan(target)
    difference = (prediction - torch.nan_to_num(target))[measured]
    return (difference**2).mean()


@torch.no_grad()
def predict(
    model: nn.Module,
    cell_graph: Any,
    gene_index: NDArray[Any],
    batch_size: int,
    device: torch.device,
) -> NDArray[Any]:
    """Standardized predictions for every row of ``gene_index``, in order."""
    model.eval()
    out: list[NDArray[Any]] = []
    for start in range(0, len(gene_index), batch_size):
        batch = perturbation_batch(gene_index[start : start + batch_size], device)
        _, reps = model(cell_graph, batch)
        prediction = reps["head_outputs"][HEAD_NAME]
        out.append(prediction.reshape(prediction.shape[0], -1).float().cpu().numpy())
    return np.concatenate(out)


def mean_scores(scores: dict[str, Any]) -> dict[str, float]:
    """Each metric of ``task.score`` as one float (the mean over targets)."""
    return {
        name: float(np.nanmean(np.asarray(value))) for name, value in scores.items()
    }


def main() -> None:
    """Train on one task and split, keep the best validation epoch, write the record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=tuple(ECOLI_TASKS))
    parser.add_argument("--split", default="random_s0")
    parser.add_argument("--embeddings", nargs="+", default=list(EMBEDDING_NAMES))
    parser.add_argument("--no-metabolism", action="store_true")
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
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="r00")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--group", default=None)
    parser.add_argument(
        "--unlock-test",
        default=None,
        metavar="REASON",
        help="score the locked test part once, with this reason on record",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = build_cell_graph(
        embedding_names=tuple(args.embeddings), use_metabolism=not args.no_metabolism
    )
    tensors: TaskTensors = task_tensors(args.task, bundle)
    task = tensors.task
    split = task.split(args.split)
    train = tensors.part(split.train)
    val = tensors.part(split.val)
    if args.max_train is not None:
        train = train[: args.max_train]

    mean = np.nanmean(tensors.y[train], axis=0)
    std = np.nanstd(tensors.y[train], axis=0)
    if bool((std == 0).any()):
        raise ValueError("a target is constant over the training part")
    z = (tensors.y - mean) / std

    flux_layer: FluxLayer | None = None
    substrates: list[int] | None = None
    flux_info: dict[str, Any] | None = None
    if args.flux:
        flux_layer, substrates, flux_info = build_flux_layer(
            bundle, args.hidden, device
        )
    model = build_model(
        bundle, tensors.y.shape[1], args, device, flux_layer, substrates
    )
    cell_graph = bundle.cell_graph.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    run = None
    if args.wandb:
        import wandb

        run = wandb.init(
            project=WANDB_PROJECT,
            group=args.group or f"{args.tag}_{args.task}",
            name=f"{args.tag}_{args.task}_{args.split}_s{args.seed}"
            + ("_flux" if args.flux else ""),
            config=vars(args),
        )

    name = f"train_{args.tag}_{args.task}_{args.split}" + ("_flux" if args.flux else "")
    name += f"_seed{args.seed}"
    checkpoint = osp.join(RESULTS, "checkpoints", f"{name}.pt")
    os.makedirs(osp.dirname(checkpoint), exist_ok=True)
    z_tensor = torch.from_numpy(z)
    history: list[dict[str, float]] = []
    best = {"epoch": -1, "val_loss": float("inf")}
    rng = np.random.default_rng(args.seed)
    for epoch in range(args.epochs):
        started = time.time()
        model.train()
        order = rng.permutation(train)
        total, total_reg, seen = 0.0, 0.0, 0
        for start in range(0, len(order), args.batch_size):
            rows = order[start : start + args.batch_size]
            batch = perturbation_batch(tensors.gene_index[rows], device)
            _, reps = model(cell_graph, batch)
            prediction = reps["head_outputs"][HEAD_NAME]
            prediction = prediction.reshape(len(rows), -1)
            mse = masked_mse(prediction, z_tensor[rows].to(device))
            reg = reps["graph_reg_loss"]
            loss = mse + reg
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += mse.item() * len(rows)
            total_reg += float(reg.detach()) * len(rows)
            seen += len(rows)
        val_prediction = predict(
            model, cell_graph, tensors.gene_index[val], args.batch_size, device
        )
        val_loss = float(np.nanmean((val_prediction - z[val]) ** 2))
        val_scores = mean_scores(
            task.score(tensors.y[val], val_prediction * std + mean)
        )
        row = {
            "epoch": epoch,
            "train/loss": total / seen,
            "train/graph_reg_loss": total_reg / seen,
            "val/loss": val_loss,
            "seconds": time.time() - started,
            **{f"val/{k}": v for k, v in val_scores.items()},
        }
        history.append(row)
        if run is not None:
            run.log(row)
        print(json.dumps(row))
        if val_loss < best["val_loss"]:
            best = {"epoch": epoch, "val_loss": val_loss}
            torch.save(model.state_dict(), checkpoint)
        elif epoch - best["epoch"] >= args.patience:
            break

    model.load_state_dict(torch.load(checkpoint, map_location=device))
    val_prediction = predict(
        model, cell_graph, tensors.gene_index[val], args.batch_size, device
    )
    record: dict[str, Any] = {
        "args": vars(args),
        "cell_graph": describe(bundle),
        "flux": flux_info,
        "set_aside": tensors.set_aside.model_dump(),
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "parameters": model.num_parameters,
        "best_epoch": best["epoch"],
        "epochs_run": len(history),
        "scoring_rule": "epoch with the lowest validation loss; task.score, "
        "mean over targets",
        "val": mean_scores(task.score(tensors.y[val], val_prediction * std + mean)),
        "history": history,
    }
    if args.unlock_test is not None:
        test = tensors.part(split.unlock_test(reason=args.unlock_test))
        test_prediction = predict(
            model, cell_graph, tensors.gene_index[test], args.batch_size, device
        )
        record["n_test"] = int(len(test))
        record["test_unlock_reason"] = args.unlock_test
        record["test"] = mean_scores(
            task.score(tensors.y[test], test_prediction * std + mean)
        )
    out = osp.join(RESULTS, f"{name}.json")
    with open(out, "w") as handle:
        json.dump(record, handle, indent=2)
    if run is not None:
        run.summary.update({f"best/val_{k}": v for k, v in record["val"].items()})
        run.finish()
    print(f"best epoch {best['epoch']}: val {record['val']}")
    print(f"record -> {out}")


if __name__ == "__main__":
    main()
