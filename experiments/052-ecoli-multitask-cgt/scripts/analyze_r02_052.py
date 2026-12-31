# experiments/052-ecoli-multitask-cgt/scripts/analyze_r02_052.py
# [[experiments.052-ecoli-multitask-cgt.scripts.analyze_r02_052]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/052-ecoli-multitask-cgt/scripts/analyze_r02_052
"""Round r02 of experiment 052: STRING regularization strength at a fixed step budget.

Reads every ``results/runs/r02-l<lambda>_<arm>_f<fold>_s<seed>.json`` written by
``train_multitask_052.py`` and ``results/ridge_baselines_052.csv``. Every run trains
9,300 optimizer steps. A run is first averaged over its seeds within a fold, and a cell
of the grid, one arm at one lambda, is then the mean over the five folds with the
standard error over folds. The paired difference from lambda 0 of the same arm is taken
fold by fold. The registered readout is the mean over the last 20% of epochs run; the
epoch with the lowest ``val/target/loss`` is kept beside it.

Writes ``results/r02_summary_052.csv``, ``results/r02_blocks_052.csv``,
``results/r02_summary_052.json``, the two LaTeX tables of the report, and one figure.
"""

from __future__ import annotations

import glob
import json
import os.path as osp
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze_r01_052 import (
    BLOCK_LABELS,
    BLOCKS,
    RESULTS,
    TABLES,
    box,
    mean_se,
    pm,
    ridge_rows,
    save,
)

from torchcell.utils import PLOT_PALETTE, mm_to_in

ARMS = ("A2", "A6")
LAMBDAS = ("0", "1e-5", "1e-4", "1e-3")
LAMBDA_TEX = {"0": "0", "1e-5": "$10^{-5}$", "1e-4": "$10^{-4}$", "1e-3": "$10^{-3}$"}
WINDOW_TRAIN_KEYS = ("train/target/loss", "train/graph_reg_loss", "train/loss")


def read_runs() -> tuple[pd.DataFrame, dict[tuple[str, str], list[pd.DataFrame]]]:
    """One row per run and readout, and every run's history per grid cell."""
    rows = []
    histories: dict[tuple[str, str], list[pd.DataFrame]] = {}
    pattern = re.compile(r"r02-l([0-9e\-]+)_(A\d)_f(\d)_s(\d)\.json")
    for path in sorted(glob.glob(osp.join(RESULTS, "runs", "r02-l*_A*_f*_s*.json"))):
        match = pattern.fullmatch(osp.basename(path))
        if match is None:
            raise ValueError(f"unexpected run record name {path}")
        with open(path) as handle:
            record = json.load(handle)
        lam, arm = match.group(1), match.group(2)
        if float(lam) != record["args"]["graph_reg_lambda"]:
            raise ValueError(f"{path}: tag and graph_reg_lambda disagree")
        history = pd.DataFrame(record["history"])
        histories.setdefault((arm, lam), []).append(history)
        base = {
            "arm": arm,
            "lambda": lam,
            "fold": int(match.group(3)),
            "seed": int(match.group(4)),
            "best_epoch": record["best_epoch"],
            "epochs_run": record["epochs_run"],
            "steps_run": record["steps_run"],
            "total_seconds": float(history["seconds"].sum()),
        }
        best_row = record["history"][record["best_epoch"]]
        if int(best_row["epoch"]) != record["best_epoch"]:
            raise ValueError(f"{path}: history is not indexed by epoch")
        rows.append({**base, "readout": "best", **best_row})
        window = history[history["epoch"].isin(record["window"]["epochs"])]
        if len(window) != len(record["window"]["epochs"]):
            raise ValueError(f"{path}: window epochs are missing from the history")
        train = {key: float(window[key].mean()) for key in WINDOW_TRAIN_KEYS}
        rows.append({**base, "readout": "window", **record["window"]["means"], **train})
    return pd.DataFrame(rows), histories


def grid_table(runs: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Mean and SE over folds per arm, lambda and readout, with paired differences."""
    per_fold = (
        runs.groupby(["readout", "arm", "lambda", "fold"])[keys].mean().reset_index()
    )
    counts = runs.groupby(["readout", "arm", "lambda"])["seed"].count()
    out = []
    for (readout, arm, lam), frame in per_fold.groupby(["readout", "arm", "lambda"]):
        row: dict[str, object] = {
            "readout": readout,
            "arm": arm,
            "lambda": lam,
            "folds": len(frame),
            "runs": int(counts[(readout, arm, lam)]),
        }
        same = per_fold[per_fold["readout"] == readout]
        zero = same[(same["arm"] == arm) & (same["lambda"] == "0")].set_index("fold")
        a2 = same[(same["arm"] == "A2") & (same["lambda"] == lam)].set_index("fold")
        cell = frame.set_index("fold")
        for key in keys:
            row[key], row[f"{key}|se"] = mean_se(cell[key].to_numpy())
            diff = (cell[key] - zero[key].reindex(cell.index)).to_numpy()
            row[f"{key}|minus_l0"], row[f"{key}|minus_l0_se"] = mean_se(diff)
            diff = (cell[key] - a2[key].reindex(cell.index)).to_numpy()
            row[f"{key}|minus_A2"], row[f"{key}|minus_A2_se"] = mean_se(diff)
        out.append(row)
    return pd.DataFrame(out)


def bold(cell: str) -> str:
    """Wrap the content of a ``$...$`` cell in bold math."""
    return cell.replace("$", "$\\mathbf{", 1)[:-1] + "}$"


def write_grid_latex(grid: pd.DataFrame, ridge: pd.DataFrame) -> None:
    """The lambda table of the report: both arms, both readouts."""
    target = ridge[(ridge["block"] == "target") & (ridge["scope"] == "block")]
    lines = [
        "%% notes-tex/multimodal/052-ecoli-multitask-cgt/tables/r02_lambda_table.tex",
        "%% SOURCE: experiments/052-ecoli-multitask-cgt/scripts/analyze_r02_052.py",
        "%% from results/runs/r02-l*_*.json and results/ridge_baselines_052.csv",
        "\\begin{tabular}{@{}llrrrrrr@{}}",
        "\\toprule",
        "Row & $\\lambda$ & Runs & Window target loss $\\downarrow$ & "
        "Window loss minus $\\lambda=0$ & Lowest-epoch target loss $\\downarrow$ & "
        "Window train target loss & Window pantothenate $\\rho$ $\\uparrow$ \\\\",
        "\\midrule",
    ]
    for model, label in (("constant", "Train mean"), ("ridge", "Ridge, target")):
        t = target[target["model"] == model].iloc[0]
        cell = pm(t["mse"], t["mse|se"])
        lines.append(f"{label} & -- & 5 & {cell} & -- & {cell} & -- & -- \\\\")
    window = grid[grid["readout"] == "window"].set_index(["arm", "lambda"])
    best = grid[grid["readout"] == "best"].set_index(["arm", "lambda"])
    key = "val/target/loss"
    low_window, low_best = window[key].min(), best[key].min()
    for arm in ARMS:
        lines.append("\\addlinespace")
        for lam in LAMBDAS:
            w, b = window.loc[(arm, lam)], best.loc[(arm, lam)]
            w_cell, b_cell = pm(w[key], w[f"{key}|se"]), pm(b[key], b[f"{key}|se"])
            if w[key] == low_window:
                w_cell = bold(w_cell)
            if b[key] == low_best:
                b_cell = bold(b_cell)
            diff = (
                "--"
                if lam == "0"
                else pm(w[f"{key}|minus_l0"], w[f"{key}|minus_l0_se"])
            )
            rho = "val/target/pnto/spearman"
            lines.append(
                f"{arm} & {LAMBDA_TEX[lam]} & {int(w['runs'])} & {w_cell} & {diff} & "
                f"{b_cell} & {pm(w['train/target/loss'], w['train/target/loss|se'])} & "
                f"{pm(w[rho], w[f'{rho}|se'])} \\\\"
            )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    with open(osp.join(TABLES, "r02_lambda_table.tex"), "w") as handle:
        handle.write("\n".join(lines))


def block_table(grid: pd.DataFrame, ridge: pd.DataFrame) -> pd.DataFrame:
    """Per co-label block: the linear row and arm A6 at each lambda, window means."""
    window = grid[(grid["readout"] == "window") & (grid["arm"] == "A6")]
    window = window.set_index("lambda")
    rows = []
    for block in BLOCKS:
        scope = ridge[(ridge["block"] == block) & (ridge["scope"] == "block")]
        linear = scope[scope["model"] != "constant"].iloc[0]
        metric = "auroc" if block == "baba_ess" else "pearson"
        row: dict[str, object] = {
            "block": block,
            "metric": metric,
            "linear": linear[metric],
            "linear|se": linear[f"{metric}|se"],
        }
        for lam in LAMBDAS:
            key = f"val/{block}/{metric}"
            row[lam] = window.loc[lam][key]
            row[f"{lam}|se"] = window.loc[lam][f"{key}|se"]
            row[f"{lam}|minus_l0"] = window.loc[lam][f"{key}|minus_l0"]
            row[f"{lam}|minus_l0_se"] = window.loc[lam][f"{key}|minus_l0_se"]
        rows.append(row)
    return pd.DataFrame(rows)


def write_block_latex(blocks: pd.DataFrame) -> None:
    """The co-label table of the report for round r02."""
    lines = [
        "%% notes-tex/multimodal/052-ecoli-multitask-cgt/tables/r02_blocks_table.tex",
        "%% SOURCE: experiments/052-ecoli-multitask-cgt/scripts/analyze_r02_052.py",
        "%% from results/runs/r02-l*_A6_*.json and results/ridge_baselines_052.csv",
        "\\begin{tabular}{@{}ll" + "r" * (1 + len(LAMBDAS)) + "@{}}",
        "\\toprule",
        "Label block & Metric $\\uparrow$ & Linear & "
        + " & ".join(f"A6, $\\lambda=$ {LAMBDA_TEX[lam]}" for lam in LAMBDAS)
        + " \\\\",
        "\\midrule",
    ]
    for _, row in blocks.iterrows():
        values = [row["linear"]] + [row[lam] for lam in LAMBDAS]
        top = max(values)
        cells = [pm(row["linear"], row["linear|se"])]
        cells += [pm(row[lam], row[f"{lam}|se"]) for lam in LAMBDAS]
        cells = [bold(c) if v == top else c for c, v in zip(cells, values)]
        metric = "AUROC" if row["metric"] == "auroc" else "Pearson $r$"
        lines.append(
            f"{BLOCK_LABELS[row['block']]} & {metric} & " + " & ".join(cells) + " \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    with open(osp.join(TABLES, "r02_blocks_table.tex"), "w") as handle:
        handle.write("\n".join(lines))


def figure_lambda(
    grid: pd.DataFrame,
    ridge: pd.DataFrame,
    histories: dict[tuple[str, str], list[pd.DataFrame]],
) -> None:
    """Target loss by lambda at both readouts, and the mean curves of each arm."""
    target = ridge[(ridge["block"] == "target") & (ridge["scope"] == "block")]
    fig, axes = plt.subplots(1, 4, figsize=(mm_to_in(179), mm_to_in(52)))
    positions = np.arange(len(LAMBDAS))
    for index, readout in enumerate(("window", "best")):
        ax = axes[index]
        cells = grid[grid["readout"] == readout].set_index(["arm", "lambda"])
        for offset, arm in zip((-0.08, 0.08), ARMS):
            color = PLOT_PALETTE[0] if arm == "A2" else PLOT_PALETTE[2]
            ax.errorbar(
                positions + offset,
                [cells.loc[(arm, lam)]["val/target/loss"] for lam in LAMBDAS],
                yerr=[cells.loc[(arm, lam)]["val/target/loss|se"] for lam in LAMBDAS],
                color=color,
                marker="o",
                markersize=2.5,
                linewidth=0.7,
                elinewidth=0.5,
                capsize=1.5,
                capthick=0.5,
                label=arm,
            )
        for model, style in (("constant", ":"), ("ridge", "--")):
            ax.axhline(
                target[target["model"] == model].iloc[0]["mse"],
                color="black",
                linewidth=0.5,
                linestyle=style,
                label="train mean" if model == "constant" else "ridge",
            )
        ax.set_xticks(positions)
        ax.set_xticklabels([LAMBDA_TEX[lam] for lam in LAMBDAS])
        ax.set_xlabel("STRING regularization $\\lambda$")
        ax.set_ylabel(
            "Validation target loss, last 20% of epochs"
            if readout == "window"
            else "Validation target loss, lowest epoch"
        )
        ax.set_ylim(0.85, 1.8)
        if index == 0:
            ax.legend(frameon=False, loc="upper right", handlelength=1.5, ncol=2)
    for index, arm in enumerate(ARMS, start=2):
        ax = axes[index]
        for position, lam in enumerate(LAMBDAS):
            runs = histories[(arm, lam)]
            steps = runs[0]["step"].to_numpy()
            for key, style in (("train/target/loss", ":"), ("val/target/loss", "-")):
                curve = np.mean([run[key].to_numpy() for run in runs], axis=0)
                ax.plot(
                    steps,
                    curve,
                    color=PLOT_PALETTE[position],
                    linewidth=0.6,
                    linestyle=style,
                    label=f"$\\lambda=$ {LAMBDA_TEX[lam]}" if style == "-" else None,
                )
        ax.set_yscale("log")
        ax.set_xlabel("Optimizer step")
        ax.set_ylabel(f"{arm} target loss, mean of 15 runs")
        if index == 2:
            ax.plot([], [], color="black", linewidth=0.6, linestyle=":", label="train")
            ax.legend(frameon=False, loc="center right", handlelength=1.5)
    for index, ax in enumerate(axes):
        ax.set_title("abcd"[index], loc="left", fontweight="bold", fontsize=8, pad=3)
        box(ax)
    fig.subplots_adjust(left=0.06, right=0.995, top=0.9, bottom=0.17, wspace=0.42)
    save(fig, "r02_lambda")


def main() -> None:
    """Aggregate round r02 and write its tables and figure."""
    runs, histories = read_runs()
    expected = len(ARMS) * len(LAMBDAS) * 15
    if len(runs) != 2 * expected:
        raise ValueError(f"expected {expected} runs, read {len(runs) // 2}")
    keys = (
        ["val/target/loss", "val/dead/share_top50", "best_epoch", "total_seconds"]
        + [f"val/target/{t}/spearman" for t in ("pnto", "succ", "tyr")]
        + [f"val/{b}/pearson" for b in BLOCKS]
        + ["val/baba_ess/auroc"]
    )
    keys = [key for key in keys if key in runs.columns]
    grid = grid_table(runs, keys)
    train = grid_table(runs[runs["readout"] == "window"], list(WINDOW_TRAIN_KEYS))
    grid = grid.merge(
        train[
            ["readout", "arm", "lambda"]
            + [c for c in train.columns if c.startswith("train/")]
        ],
        on=["readout", "arm", "lambda"],
        how="left",
    )
    ridge = ridge_rows()
    blocks = block_table(grid, ridge)
    grid.to_csv(osp.join(RESULTS, "r02_summary_052.csv"), index=False)
    blocks.to_csv(osp.join(RESULTS, "r02_blocks_052.csv"), index=False)
    counts = (
        runs[runs["readout"] == "best"]
        .groupby(["arm", "lambda"])
        .agg(
            runs=("seed", "count"),
            best_epoch_median=("best_epoch", "median"),
            epochs_run_median=("epochs_run", "median"),
            steps_run_min=("steps_run", "min"),
            steps_run_max=("steps_run", "max"),
            minutes_median=("total_seconds", lambda s: float(np.median(s) / 60)),
        )
        .reset_index()
    )
    with open(osp.join(RESULTS, "r02_summary_052.json"), "w") as handle:
        json.dump(
            {
                "runs": expected,
                "aggregation": "seeds averaged within a fold, then mean and standard "
                "error over folds; paired differences from lambda 0 of the same arm "
                "and from A2 at the same lambda are per fold",
                "per_cell": json.loads(counts.to_json(orient="records")),
            },
            handle,
            indent=2,
        )
    write_grid_latex(grid, ridge)
    write_block_latex(blocks)
    figure_lambda(grid, ridge, histories)
    show = [
        "readout",
        "arm",
        "lambda",
        "runs",
        "val/target/loss",
        "val/target/loss|se",
        "val/target/loss|minus_l0",
        "val/target/loss|minus_l0_se",
        "val/target/loss|minus_A2",
        "val/target/loss|minus_A2_se",
        "val/target/pnto/spearman",
        "val/dead/share_top50",
        "train/target/loss",
        "train/graph_reg_loss",
    ]
    print(grid[show].to_string(index=False))
    print(counts.to_string(index=False))
    print(blocks.to_string(index=False))


if __name__ == "__main__":
    main()
