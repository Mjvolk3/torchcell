# experiments/048-pputida-isoprenol-cgt/scripts/summarize_task_splits.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.summarize_task_splits]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/summarize_task_splits
"""Collect every CGT run over the task's pinned splits into one table.

Reads the per-run reports under ``results/task_splits/`` and writes one row per
run beside the OLS floor of the same split, so a model number is never read
without the floor it has to clear. The headline column is the DESIGN-MEAN
Spearman, which is the task's own metric; the per-culture score and the no-refit
score are carried beside it.

A run whose report holds no refit is marked so rather than silently compared with
one that refit: the two are different protocols and their test scores are not
interchangeable.

Writes ``results/task_splits/summary.csv`` and prints it.

    python experiments/048-pputida-isoprenol-cgt/scripts/summarize_task_splits.py
"""

from __future__ import annotations

import json
import os
import os.path as osp
from glob import glob

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

RESULTS = osp.join(
    os.environ["EXPERIMENT_ROOT"], "048-pputida-isoprenol-cgt", "results"
)
RUNS = osp.join(RESULTS, "task_splits")


def main() -> None:
    """Write the summary over every committed run report."""
    ols = pd.read_csv(osp.join(RESULTS, "task_ols_baseline.csv")).set_index("split")
    rows = []
    for path in sorted(glob(osp.join(RUNS, "train_*.json"))):
        with open(path, encoding="utf-8") as handle:
            report = json.load(handle)
        args = report["args"]
        split = args["task_split"] or report["split_label"]
        design = report["cgt_test_design_means"]
        passing = report["cgt_test_passing_filter"]
        row = {
            "split": split,
            "seed": args["seed"],
            "tag": args["tag"],
            "refit": bool(args["refit"]),
            "flux": bool(args["flux"]),
            "graph_reg_lambda": args["graph_reg_lambda"],
            "select_on": args["select_on"],
            "best_epoch": report["best_epoch"],
            "epochs_run": report["epochs_run"],
            "seconds": round(float(report["seconds"]), 1),
            "design_spearman": design["spearman"],
            "design_pearson": design["pearson"],
            "design_r2": design["r2"],
            "design_n": int(design["n"]),
            "culture_spearman": report["cgt"]["test"]["spearman"],
            "culture_r2": report["cgt"]["test"]["r2"],
            "culture_rmse": report["cgt"]["test"]["rmse"],
            "no_refit_culture_spearman": report["cgt_test_no_refit"]["spearman"],
            "passing_culture_spearman": (
                None if passing is None else passing["spearman"]
            ),
            "ols_design_spearman": (
                float(ols.loc[split, "design_spearman"]) if split in ols.index else None
            ),
            "ols_design_r2": (
                float(ols.loc[split, "design_r2"]) if split in ols.index else None
            ),
            "report": osp.basename(path),
        }
        row["gap_over_ols"] = (
            None
            if row["ols_design_spearman"] is None
            else row["design_spearman"] - row["ols_design_spearman"]
        )
        rows.append(row)
    if not rows:
        raise SystemExit(f"no run reports under {RUNS}")
    table = pd.DataFrame(rows).sort_values(["split", "seed"])
    table.to_csv(osp.join(RUNS, "summary.csv"), index=False)
    columns = [
        "split",
        "seed",
        "refit",
        "best_epoch",
        "design_spearman",
        "ols_design_spearman",
        "gap_over_ols",
        "design_r2",
    ]
    print(table[columns].to_string(index=False))
    print(f"summary -> {osp.join(RUNS, 'summary.csv')}")


if __name__ == "__main__":
    main()
