# experiments/048-pputida-isoprenol-cgt/scripts/queue_encoder_ladder.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.queue_encoder_ladder]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/queue_encoder_ladder
"""Queue the sequence-encoder ladder, at the capacity the sweep chose.

The ladder crosses ENCODER with the GRAPH PRIOR on one or two splits, at one
configuration of width and depth. That configuration is not invented here: it is
read from the capacity sweep's validation ranking (``results/hparam_sweep/
sweep.csv``), because choosing it by hand would make the ladder a comparison of
encoders at a width that happens to suit one of them.

**The capacity is held FIXED across the ladder.** An encoder changes the input
width of the projection into the trunk and nothing else about the model, so
letting width or depth move with the encoder would confound "this encoder is
better" with "this encoder was given a bigger model". The one quantity that
still differs is the parameter count, which the ladder figure plots against the
score for exactly that reason.

Graph regularization pins the attention-head count to the six STRING channels
and needs at least two blocks, so the regularized and unregularized arms of a
configuration can differ in head count. That is a property of the method, and it
is why the head count is set per arm here rather than once.

    python experiments/048-pputida-isoprenol-cgt/scripts/queue_encoder_ladder.py plan
    python experiments/048-pputida-isoprenol-cgt/scripts/queue_encoder_ladder.py submit --lanes 4
"""

from __future__ import annotations

import argparse
import os
import os.path as osp
import subprocess

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

EXPERIMENT = osp.join(os.environ["EXPERIMENT_ROOT"], "048-pputida-isoprenol-cgt")
SUBDIR = "encoder_ladder"
RESULTS = osp.join(EXPERIMENT, "results", SUBDIR)
SWEEP = osp.join(EXPERIMENT, "results", "hparam_sweep", "sweep.csv")
LAUNCHER = "experiments/048-pputida-isoprenol-cgt/scripts/gh_task_split_048.slurm"
REPO = osp.dirname(osp.dirname(EXPERIMENT.rstrip("/")))

#: The ladder, in reading order: the two identity floors first, then the
#: sequence encoders. These are the names ``build_node_embeddings`` accepts.
ENCODERS = [
    "one_hot",
    "random_768",
    "codon_frequency",
    "nt_v2",
    "esm2",
    "prot_t5",
    "genslm",
]

#: The splits the ladder is scored on. The forward round is the task the
#: campaign actually poses; the random-design split is the in-distribution
#: ceiling, and an encoder that helps nowhere else should still show there.
SPLITS = ["dbtl_r6_temporal", "design_random_s0"]

#: The graph-prior arms. ``0`` is the prior off.
GRAPH_REG = ["0", "1e-05"]

#: Graph regularization maps one STRING channel to one attention head.
GRAPH_REG_HEADS = 6
GRAPH_REG_MIN_LAYERS = 2

#: The first seed of the ladder. Further seeds are appended, never
#: interleaved, so that a run cut short still holds a COMPLETE ladder at the
#: seeds it finished rather than a partial one at every seed.
SEED = 42
SEEDS = [42, 43, 44]
LOSS = "crps"
QUANTILE_ATOMS = 32


def capacity() -> dict[str, int]:
    """Width and depth from the sweep's VALIDATION ranking, never from test."""
    if not osp.exists(SWEEP):
        raise SystemExit(
            f"{SWEEP} is missing; run hparam_sweep.py summarize first, so the "
            "ladder runs at a capacity chosen on validation rather than by hand"
        )
    table = pd.read_csv(SWEEP).sort_values("val_mse")
    if table.empty:
        raise SystemExit(f"{SWEEP} holds no rows")
    best = table.iloc[0]
    return {
        "hidden": int(best["hidden"]),
        "layers": int(best["layers"]),
        "dropout": float(best["dropout"]),
        "batch_size": int(best["batch"]),
        "lr": str(best["lr"]),
        "weight_decay": str(best["weight_decay"]),
        "val_mse": float(best["val_mse"]),
        "tag": str(best["tag"]),
    }


def arms(
    shape: dict[str, int],
    splits: list[str],
    encoders: list[str],
    flux: bool,
    seeds: list[int],
) -> list[dict[str, object]]:
    """Every (seed, split, encoder, graph prior) cell of the ladder.

    Seed is the OUTERMOST loop on purpose. The lanes are dealt in this order,
    so the whole encoder ladder finishes at the first seed before the second
    seed starts. A deadline that cuts the queue then leaves a complete ladder
    at one seed, which is readable, instead of a scatter of arms at three
    seeds none of which covers every encoder.
    """
    out: list[dict[str, object]] = []
    for seed in seeds:
        for split in splits:
            for encoder in encoders:
                for reg in GRAPH_REG:
                    regularized = float(reg) > 0.0
                    layers = int(shape["layers"])
                    heads = GRAPH_REG_HEADS
                    if regularized:
                        layers = max(layers, GRAPH_REG_MIN_LAYERS)
                    elif int(shape["hidden"]) % heads != 0:
                        heads = 4 if int(shape["hidden"]) % 4 == 0 else 8
                    if int(shape["hidden"]) % heads != 0:
                        raise SystemExit(
                            f"width {shape['hidden']} is not divisible by {heads} "
                            "attention heads; the sweep should not have produced it"
                        )
                    out.append(
                        {
                            "seed": seed,
                            "split": split,
                            "encoder": encoder,
                            "graph_reg": reg,
                            "layers": layers,
                            "heads": heads,
                            "flux": flux,
                        }
                    )
    return out


def tag_of(cell: dict[str, object]) -> str:
    """The run tag, which names the arm in W&B and in the report filename.

    The flux state is IN THE TAG. Without the flux layer the reaction and
    metabolite stores are carried by the cell graph and read by no part of the
    forward pass, so a run without it is a plain cell graph transformer. Two
    runs that differ only in that must not land on the same filename, and a
    reader of the results directory should be able to tell them apart without
    opening the JSON.
    """
    prior = "greg" if float(str(cell["graph_reg"])) > 0 else "nogreg"
    name = f"{cell['encoder']}-{prior}"
    if cell.get("flux"):
        name += "-flux"
    return name


def report_path(cell: dict[str, object]) -> str:
    return osp.join(
        RESULTS, f"train_{cell['split']}_{tag_of(cell)}_seed{cell['seed']}.json"
    )


def export_list(cell: dict[str, object], shape: dict[str, int]) -> str:
    items = [
        "ALL",
        f"TASK_SPLIT={cell['split']}",
        f"SEED={cell['seed']}",
        f"TAG={tag_of(cell)}",
        f"RESULTS_SUBDIR={SUBDIR}",
        f"EMBEDDINGS={cell['encoder']}",
        f"GRAPH_REG={cell['graph_reg']}",
        f"LAYERS={cell['layers']}",
        f"HEADS={cell['heads']}",
        f"HIDDEN={shape['hidden']}",
        f"DROPOUT={shape['dropout']}",
        f"BATCH_SIZE={shape['batch_size']}",
        f"LR={shape['lr']}",
        f"WEIGHT_DECAY={shape['weight_decay']}",
        # Each as its own variable: --export is comma separated, so a value with
        # a space inside it (an EXTRA="--loss crps --quantile-atoms 32") breaks
        # the export list rather than reaching the trainer.
        f"LOSS={LOSS}",
        f"QUANTILE_ATOMS={QUANTILE_ATOMS}",
        # The metabolic module is only READ when the flux layer is built, so the
        # arm is this flag and nothing else.
        "FLUX=" + ("--flux" if cell.get("flux") else ""),
    ]
    return ",".join(items)


def deal(cells: list[dict[str, object]], shape: dict[str, int], lanes: int) -> None:
    """Submit the ladder as ``lanes`` independent serial chains."""
    tails: list[str | None] = [None] * lanes
    index = 0
    for cell in cells:
        if osp.exists(report_path(cell)):
            print(f"  skip {cell['split']} {tag_of(cell)}, its report exists")
            continue
        lane = index % lanes
        command = ["sbatch", "--parsable"]
        if tails[lane] is not None:
            # afterany, not afterok: one arm that fails must not stall its lane.
            command.append(f"--dependency=afterany:{tails[lane]}")
        command += ["--export=" + export_list(cell, shape), LAUNCHER]
        job = subprocess.run(
            command, cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
        tails[lane] = job
        print(f"  {job}  lane {lane}  {cell['split']:<20} {tag_of(cell)}")
        index += 1
    print(f"submitted {index} jobs; lane tails: {tails}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "submit"])
    parser.add_argument("--lanes", type=int, default=4)
    parser.add_argument(
        "--splits",
        default=SPLITS[0],
        help="comma-separated pinned splits; the ladder runs on each",
    )
    parser.add_argument(
        "--encoders",
        default=",".join(ENCODERS),
        help="comma-separated encoder names, in the ladder's reading order",
    )
    parser.add_argument(
        "--seeds",
        default=",".join(str(x) for x in SEEDS),
        help="comma-separated seeds, dealt seed-major so the ladder completes "
        "at one seed before the next begins",
    )
    parser.add_argument(
        "--flux",
        action="store_true",
        help="build the flux layer, which is the ONLY way the metabolic module "
        "is read by the forward pass",
    )
    args = parser.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    shape = capacity()
    splits = [s for s in args.splits.split(",") if s]
    encoders = [e for e in args.encoders.split(",") if e]
    seeds = [int(x) for x in args.seeds.split(",") if x]
    cells = arms(shape, splits, encoders, args.flux, seeds)
    print(
        f"capacity from the sweep's validation ranking: {shape['tag']}, "
        f"width {shape['hidden']}, depth {shape['layers']}, "
        f"dropout {shape['dropout']}, batch {shape['batch_size']}, "
        f"lr {shape['lr']}, weight decay {shape['weight_decay']} "
        f"(val MSE {shape['val_mse']:.4f})"
    )
    table = pd.DataFrame(cells)
    table["tag"] = [tag_of(c) for c in cells]
    print(table.to_string(index=False))
    print(
        f"\n{len(cells)} ladder cells over {len(encoders)} encoders "
        f"and {len(seeds)} seeds {seeds}"
    )
    if args.action == "submit":
        deal(cells, shape, args.lanes)


if __name__ == "__main__":
    main()
