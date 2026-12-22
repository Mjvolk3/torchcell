# experiments/048-pputida-isoprenol-cgt/scripts/paired_arm_comparison.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.paired_arm_comparison]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/paired_arm_comparison
"""Pair every arm run with the ``pooled`` run of the SAME split and seed.

Reads ``results/task_splits/summary.csv`` (written by ``summarize_task_splits.py``)
and ``scatter.json``, and writes one row per (arm, split, seed) pair with the
difference arm minus pooled on design-mean R-squared and Spearman, each flagged
against the initialization scatter of its own metric measured on this store. A
second table gives, per arm and split, the mean difference over the paired seeds
and how many seeds were paired, so a one-seed pattern is never read as a result.

    python experiments/048-pputida-isoprenol-cgt/scripts/paired_arm_comparison.py
"""

from __future__ import annotations

import json
import os
import os.path as osp

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

RUNS = osp.join(
    os.environ["EXPERIMENT_ROOT"], "048-pputida-isoprenol-cgt", "results", "task_splits"
)
METRICS = {"r2": "cgt_design_r2", "spearman": "cgt_design_spearman"}
BASE = "pooled"
SKIP = {BASE, "smoke"}


def main() -> None:
    runs = pd.read_csv(osp.join(RUNS, "summary.csv"))
    with open(osp.join(RUNS, "scatter.json")) as handle:
        scatter = json.load(handle)
    band = {
        "r2": scatter["measured_seed_scatter_cgt_design_r2_sd"],
        "spearman": scatter["measured_seed_scatter_cgt_design_spearman_sd"],
    }
    keep = ["split", "seed", *METRICS.values(), "best_epoch", "epochs_run"]
    base = runs[runs.tag == BASE][keep]
    arms = runs[~runs.tag.isin(SKIP)][["tag", *keep]]
    pairs = arms.merge(base, on=["split", "seed"], suffixes=("", "_pooled"))
    for name, column in METRICS.items():
        pairs[f"d_{name}"] = pairs[column] - pairs[f"{column}_pooled"]
        pairs[f"d_{name}_outside_scatter"] = pairs[f"d_{name}"].abs() > band[name]
    pairs = pairs.sort_values(["tag", "split", "seed"]).reset_index(drop=True)
    pairs.to_csv(osp.join(RUNS, "paired_arms.csv"), index=False)

    by_split = (
        pairs.groupby(["tag", "split"])
        .agg(
            seeds=("seed", "nunique"),
            d_r2_mean=("d_r2", "mean"),
            d_r2_min=("d_r2", "min"),
            d_r2_max=("d_r2", "max"),
            d_spearman_mean=("d_spearman", "mean"),
            d_spearman_min=("d_spearman", "min"),
            d_spearman_max=("d_spearman", "max"),
        )
        .reset_index()
    )
    by_split.to_csv(osp.join(RUNS, "paired_arms_by_split.csv"), index=False)

    lines = [
        f"Arm minus `{BASE}`, same split and seed, design means. Initialization "
        f"scatter measured on this store: R-squared {band['r2']:.3f}, Spearman "
        f"{band['spearman']:.3f}.",
        "",
        "| arm | split | seeds | dR2 mean | dR2 min | dR2 max | drho mean | drho min | drho max |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in by_split.itertuples():
        lines.append(
            f"| {row.tag} | `{row.split}` | {row.seeds} | {row.d_r2_mean:+.3f} | "
            f"{row.d_r2_min:+.3f} | {row.d_r2_max:+.3f} | {row.d_spearman_mean:+.3f} | "
            f"{row.d_spearman_min:+.3f} | {row.d_spearman_max:+.3f} |"
        )
    lines.append("")
    for tag, group in pairs.groupby("tag"):
        lines.append(
            f"`{tag}`: {len(group)} pairs. R-squared up beyond scatter "
            f"{int((group.d_r2 > band['r2']).sum())}, down "
            f"{int((group.d_r2 < -band['r2']).sum())}, median {group.d_r2.median():+.3f}. "
            f"Spearman up beyond scatter {int((group.d_spearman > band['spearman']).sum())}, "
            f"down {int((group.d_spearman < -band['spearman']).sum())}, "
            f"median {group.d_spearman.median():+.3f}."
        )
    text = "\n".join(lines) + "\n"
    with open(osp.join(RUNS, "paired_arms.md"), "w") as handle:
        handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
