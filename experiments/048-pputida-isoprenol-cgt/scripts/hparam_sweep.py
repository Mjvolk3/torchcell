# experiments/048-pputida-isoprenol-cgt/scripts/hparam_sweep.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.hparam_sweep]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/hparam_sweep
"""The hyperparameter search of the isoprenol CGT, sampled and then submitted.

The configuration every run of this campaign has used so far was carried over
from the KG 4.0 low-data trial and has never been tuned on the per-culture store.
On ``dbtl_r6_temporal`` the headline cell reaches train R-squared 0.818 against
validation 0.422 at its selected epoch, so capacity and regularization are the
axes with something to give.

**RANKING IS ON VALIDATION, NEVER ON TEST.** A sweep scored on test would choose
the configuration that best fits the 59 test designs and report that fit as a
result, which is the most expensive mistake available here. ``summarize`` ranks
on the validation MSE of the selected epoch, the same statistic the trainer
selects the epoch with, and prints the test column only for the configurations
that were already chosen, marked as a confirmation and not as the ranking.

Two stages, because 36 configurations on every split does not fit a night:

``plan``    print the sampled configurations as a table, change nothing.
``submit``  stage 1, every configuration on ONE forward round at one seed.
``confirm`` stage 2, the top configurations by validation on the other splits.

    python experiments/048-pputida-isoprenol-cgt/scripts/hparam_sweep.py plan
    python experiments/048-pputida-isoprenol-cgt/scripts/hparam_sweep.py submit --lanes 4
    python experiments/048-pputida-isoprenol-cgt/scripts/hparam_sweep.py summarize
    python experiments/048-pputida-isoprenol-cgt/scripts/hparam_sweep.py confirm --top 5

The sample is a fixed-seed Latin-style random draw rather than a full factorial:
the eight axes below have 20,736 combinations, and a random draw over a budget of
36 covers each axis far better than a factorial over a crippled subset of axes.
``SAMPLE_SEED`` makes the draw reproducible, so ``plan`` and ``submit`` always
name the same configurations and a re-run skips what already has a report.
"""

from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import random
import subprocess
from glob import glob

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

EXPERIMENT = osp.join(os.environ["EXPERIMENT_ROOT"], "048-pputida-isoprenol-cgt")
SUBDIR = "hparam_sweep"
RESULTS = osp.join(EXPERIMENT, "results", SUBDIR)
LAUNCHER = "experiments/048-pputida-isoprenol-cgt/scripts/gh_task_split_048.slurm"
REPO = osp.dirname(osp.dirname(EXPERIMENT.rstrip("/")))

#: Stage 1 scores every configuration on this split: a forward round, which is the
#: task the campaign actually poses, with the largest test set of the six.
STAGE1_SPLIT = "dbtl_r6_temporal"
#: Stage 2 confirms the survivors here: the other forward rounds and the
#: in-distribution ceiling.
STAGE2_SPLITS = [
    "dbtl_r5_temporal",
    "dbtl_r4_temporal",
    "dbtl_r3_temporal",
    "dbtl_r2_temporal",
    "dbtl_r1_temporal",
    "design_random_s0",
]
SAMPLE_SEED = 20261222
N_CONFIGS = 36
SEED = 42

#: The axes. The current configuration is the first value of each, so it is in the
#: draw by construction and the sweep always has its own baseline. HEADS is drawn
#: from the divisors of the width, because the attention splits the width evenly.
AXES = {
    "HIDDEN": [96, 64, 128, 192, 256],
    "LAYERS": [2, 1, 3, 4, 6],
    "HEADS": [6, 4, 8],
    "DROPOUT": [0.1, 0.0, 0.2, 0.3],
    "BATCH_SIZE": [16, 8, 32],
    "LR": ["1e-3", "3e-4", "3e-3"],
    "WEIGHT_DECAY": ["1e-4", "1e-5", "1e-3", "1e-2"],
    "GRAPH_REG": ["1e-05", "0", "1e-04", "1e-03"],
}

#: The gene-gene channel count of this cell graph, which is the STRING score
#: channel count. Graph regularization maps ONE channel to ONE attention head, so
#: with it on the head count is not a free axis: it is pinned here.
GRAPH_REG_HEADS = 6
#: Graph regularization is applied to block 1 and can only shape attention that a
#: LATER block still reads, so a regularized stack needs at least two blocks.
GRAPH_REG_MIN_LAYERS = 2


def configurations() -> list[dict[str, object]]:
    """The fixed-seed draw, with the carried configuration as number 0.

    Two axes are CONSTRAINED rather than free, and both constraints come from the
    trainer refusing the configuration outright rather than from taste:

    * ``graph_regularization`` in the trainer raises unless the head count equals
      the gene-gene channel count, because it pairs one STRING channel with one
      attention head. So a configuration that regularizes is drawn at
      :data:`GRAPH_REG_HEADS` heads, and the head count is a free axis only when
      the regularizer is off.
    * It also raises unless the regularized block index is below the stack depth,
      and the launcher regularizes block 1, so a regularizing configuration needs
      at least :data:`GRAPH_REG_MIN_LAYERS` blocks.

    Drawing without these constraints is what the first version of this sweep did,
    and 28 of its 36 configurations would have died at model construction, which
    spends the queue rather than the search. The constraint is applied BEFORE the
    duplicate check, so the draw still returns :data:`N_CONFIGS` distinct
    configurations.
    """
    rng = random.Random(SAMPLE_SEED)
    base = {name: values[0] for name, values in AXES.items()}
    drawn = [base]
    seen = {tuple(base.values())}
    while len(drawn) < N_CONFIGS:
        candidate = {name: rng.choice(values) for name, values in AXES.items()}
        regularized = float(str(candidate["GRAPH_REG"])) > 0.0
        if regularized:
            candidate["HEADS"] = GRAPH_REG_HEADS
            if int(candidate["LAYERS"]) < GRAPH_REG_MIN_LAYERS:
                candidate["LAYERS"] = GRAPH_REG_MIN_LAYERS
        else:
            # The attention heads must divide the hidden width, so the head count
            # is redrawn from the divisors of the width this configuration drew
            # rather than letting the job fail at model construction.
            divisors = [h for h in AXES["HEADS"] if int(candidate["HIDDEN"]) % h == 0]
            candidate["HEADS"] = rng.choice(divisors)
        if int(candidate["HIDDEN"]) % int(candidate["HEADS"]) != 0:
            continue
        key = tuple(candidate.values())
        if key in seen:
            continue
        seen.add(key)
        drawn.append(candidate)
    return drawn


def tag(index: int) -> str:
    return f"hp{index:02d}"


def report_path(split: str, index: int) -> str:
    return osp.join(RESULTS, f"train_{split}_{tag(index)}_seed{SEED}.json")


def export_list(split: str, index: int, config: dict[str, object]) -> str:
    items = [
        "ALL",
        f"TASK_SPLIT={split}",
        f"SEED={SEED}",
        f"TAG={tag(index)}",
        f"RESULTS_SUBDIR={SUBDIR}",
    ]
    items += [f"{name}={value}" for name, value in config.items()]
    return ",".join(items)


def deal(work: list[tuple[str, int, dict[str, object]]], lanes: int) -> None:
    """Submit the work as ``lanes`` independent serial chains."""
    tails: list[str | None] = [None] * lanes
    index = 0
    for split, number, config in work:
        if osp.exists(report_path(split, number)):
            print(f"  skip {split} {tag(number)}, its report exists")
            continue
        lane = index % lanes
        command = ["sbatch", "--parsable"]
        if tails[lane] is not None:
            command.append(f"--dependency=afterany:{tails[lane]}")
        command += ["--export=" + export_list(split, number, config), LAUNCHER]
        job = subprocess.run(
            command, cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
        tails[lane] = job
        print(f"  {job}  lane {lane}  {split:<20} {tag(number)}")
        index += 1
    print(f"submitted {index} jobs; lane tails: {tails}")


def selected_row(report: dict) -> dict:
    """The history row of the epoch the trainer selected, by its own rule."""
    history = pd.DataFrame(report["history"])
    return history[history.epoch == report["best_epoch"]].iloc[0].to_dict()


def collect() -> pd.DataFrame:
    rows = []
    for path in sorted(glob(osp.join(RESULTS, "train_*.json"))):
        with open(path) as handle:
            report = json.load(handle)
        args = report["args"]
        chosen = selected_row(report)
        rows.append(
            {
                "split": args["task_split"],
                "tag": osp.basename(path).split("_seed")[0].split("_")[-1],
                "hidden": args["hidden"],
                "layers": args["layers"],
                "heads": args["heads"],
                "dropout": args["dropout"],
                "batch": args["batch_size"],
                "lr": args["lr"],
                "weight_decay": args["weight_decay"],
                "graph_reg": args.get("graph_reg_lambda"),
                "params": report["n_params"],
                "best_epoch": report["best_epoch"],
                "epochs_run": report["epochs_run"],
                "val_mse": chosen["val_mse"],
                "val_r2": chosen["val_r2"],
                "val_spearman": chosen["val_spearman"],
                "train_r2": chosen["train_r2"],
                "overfit_gap": chosen["train_r2"] - chosen["val_r2"],
                "test_design_r2": report["cgt_test_design_means"]["r2"],
                "test_design_spearman": report["cgt_test_design_means"]["spearman"],
                "seconds": report["seconds"],
            }
        )
    return pd.DataFrame(rows)


def summarize() -> pd.DataFrame:
    table = collect()
    if table.empty:
        print(f"no reports yet under {RESULTS}")
        return table
    table = table.sort_values(["split", "val_mse"]).reset_index(drop=True)
    table.to_csv(osp.join(RESULTS, "sweep.csv"), index=False)
    for split, group in table.groupby("split"):
        print(f"\n{split}: {len(group)} configurations, ranked by VALIDATION MSE")
        print(
            group[
                [
                    "tag",
                    "hidden",
                    "layers",
                    "heads",
                    "dropout",
                    "batch",
                    "lr",
                    "weight_decay",
                    "graph_reg",
                    "val_mse",
                    "val_r2",
                    "val_spearman",
                    "overfit_gap",
                    "best_epoch",
                    "test_design_r2",
                    "test_design_spearman",
                ]
            ]
            .head(12)
            .to_string(index=False)
        )
    print(
        "\nThe test columns are a confirmation of configurations already chosen on "
        "validation, never the ranking."
    )
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "submit", "summarize", "confirm"])
    parser.add_argument("--lanes", type=int, default=4)
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()
    configs = configurations()
    os.makedirs(RESULTS, exist_ok=True)

    if args.action == "plan":
        table = pd.DataFrame(configs)
        table.insert(0, "tag", [tag(i) for i in range(len(configs))])
        print(table.to_string(index=False))
        print(f"\n{len(configs)} configurations, stage 1 split {STAGE1_SPLIT}")
        return
    if args.action == "submit":
        deal([(STAGE1_SPLIT, i, c) for i, c in enumerate(configs)], args.lanes)
        return
    if args.action == "summarize":
        summarize()
        return

    table = summarize()
    stage1 = table[table.split == STAGE1_SPLIT].sort_values("val_mse")
    if len(stage1) < args.top:
        raise SystemExit(
            f"only {len(stage1)} stage-1 reports; wait for the sweep to finish"
        )
    winners = [int(t.removeprefix("hp")) for t in stage1.head(args.top).tag]
    print(f"\nconfirming {[tag(i) for i in winners]} on {len(STAGE2_SPLITS)} splits")
    deal(
        [(split, i, configs[i]) for i in winners for split in STAGE2_SPLITS], args.lanes
    )


if __name__ == "__main__":
    main()
