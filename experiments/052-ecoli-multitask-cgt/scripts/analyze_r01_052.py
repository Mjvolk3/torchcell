# experiments/052-ecoli-multitask-cgt/scripts/analyze_r01_052.py
# [[experiments.052-ecoli-multitask-cgt.scripts.analyze_r01_052]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/052-ecoli-multitask-cgt/scripts/analyze_r01_052
"""Round r01 of experiment 052: arms against the ridge and constant rows, on validation.

Reads every ``results/runs/r01_<arm>_f<fold>_s<seed>.json`` written by
``train_multitask_052.py`` and ``results/ridge_baselines_052.csv`` written by
``ridge_baselines_052.py``. A run is first averaged over its seeds within a fold, and an
arm is then the mean over the five folds with the standard error over folds. The paired
difference from arm A2 is taken fold by fold. Two readouts are kept for each run: the
epoch with the lowest ``val/target/loss`` and the mean over the last 20% of epochs run.

Writes ``results/r01_summary_052.csv``, ``results/r01_blocks_052.csv``,
``results/r01_summary_052.json``, the two LaTeX tables of the report, and two figures.
"""

from __future__ import annotations

import glob
import json
import os
import os.path as osp
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from matplotlib.ticker import MultipleLocator

from torchcell.utils import PLOT_PALETTE, mm_to_in, savefig_true_size_svg

load_dotenv()

EXPERIMENT = osp.join(os.environ["EXPERIMENT_ROOT"], "052-ecoli-multitask-cgt")
RESULTS = osp.join(EXPERIMENT, "results")
REPO = osp.dirname(os.environ["EXPERIMENT_ROOT"].rstrip("/"))
TABLES = osp.join(REPO, "notes-tex", "multimodal", "052-ecoli-multitask-cgt", "tables")
IMAGES = osp.join(os.environ["ASSET_IMAGES_DIR"], "052-ecoli-multitask-cgt")
TAG = "r01"
ARMS = ("A2", "A3", "A4", "A5", "A6")
ARM_LABELS = {
    "A2": "Target only",
    "A3": "A2 with the flux layer",
    "A4": "A3 with fitness blocks",
    "A5": "A4 with metabolome blocks",
    "A6": "A5 with morphology and essentiality",
}
TARGETS = ("pnto", "succ", "tyr")
BLOCKS = (
    "rapp_met",
    "rapp_auc",
    "rapp_tgt",
    "wang_fit",
    "fuhr_met",
    "camp_gr",
    "camp_morph",
    "baba_yield",
    "baba_ess",
)
BLOCK_LABELS = {
    "rapp_met": "Rapp 2026 metabolome",
    "rapp_auc": "Rapp 2026 growth AUC",
    "rapp_tgt": "Rapp 2026 targeted",
    "wang_fit": "Wang 2018 fitness",
    "fuhr_met": "Fuhrer 2017 metabolome",
    "camp_gr": "Campos 2018 growth",
    "camp_morph": "Campos 2018 morphology",
    "baba_yield": "Baba 2006 yield",
    "baba_ess": "Baba 2006 essentiality",
}
plt.rcParams.update(
    {"font.family": "Arial", "font.size": 6, "svg.fonttype": "none", "pdf.fonttype": 42}
)


def mean_se(values: np.ndarray) -> tuple[float, float]:
    """Mean and standard error of the mean over the entries of ``values``."""
    return float(np.mean(values)), float(np.std(values, ddof=1) / np.sqrt(len(values)))


def read_runs() -> pd.DataFrame:
    """One row per run and readout, with every validation key the record holds."""
    rows = []
    for path in sorted(glob.glob(osp.join(RESULTS, "runs", f"{TAG}_A*_f*_s*.json"))):
        match = re.fullmatch(rf"{TAG}_(A\d)_f(\d)_s(\d)\.json", osp.basename(path))
        if match is None:
            raise ValueError(f"unexpected run record name {path}")
        with open(path) as handle:
            record = json.load(handle)
        base = {
            "arm": match.group(1),
            "fold": int(match.group(2)),
            "seed": int(match.group(3)),
            "best_epoch": record["best_epoch"],
            "epochs_run": record["epochs_run"],
            "steps_run": record["steps_run"],
            "parameters": record["parameters"]["total"],
        }
        best_row = record["history"][record["best_epoch"]]
        if int(best_row["epoch"]) != record["best_epoch"]:
            raise ValueError(f"{path}: history is not indexed by epoch")
        rows.append({**base, "readout": "best", **best_row})
        rows.append({**base, "readout": "window", **record["window"]["means"]})
    return pd.DataFrame(rows)


def arm_table(runs: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Mean and standard error over folds of each key, per arm and readout."""
    per_fold = runs.groupby(["readout", "arm", "fold"])[keys].mean().reset_index()
    seeds = runs.groupby(["readout", "arm"])["seed"].count()
    out = []
    for (readout, arm), frame in per_fold.groupby(["readout", "arm"]):
        row: dict[str, object] = {
            "readout": readout,
            "arm": arm,
            "folds": len(frame),
            "runs": int(seeds[(readout, arm)]),
        }
        reference = per_fold[
            (per_fold["readout"] == readout) & (per_fold["arm"] == "A2")
        ].set_index("fold")
        for key in keys:
            row[key], row[f"{key}|se"] = mean_se(frame[key].to_numpy())
            paired = (
                frame.set_index("fold")[key] - reference[key].reindex(frame["fold"])
            ).to_numpy()
            row[f"{key}|minus_A2"], row[f"{key}|minus_A2_se"] = mean_se(paired)
        out.append(row)
    return pd.DataFrame(out)


def ridge_rows() -> pd.DataFrame:
    """The ridge and constant rows of the baseline table, mean and SE over folds."""
    ridge = pd.read_csv(osp.join(RESULTS, "ridge_baselines_052.csv"))
    out = []
    for (block, scope, model), frame in ridge.groupby(["block", "scope", "model"]):
        row: dict[str, object] = {"block": block, "scope": scope, "model": model}
        for key in ("mse", "pearson", "spearman", "auroc", "average_precision"):
            values = frame[key].dropna().to_numpy()
            if len(values) == len(frame):
                row[key], row[f"{key}|se"] = mean_se(values)
        out.append(row)
    return pd.DataFrame(out)


def pm(mean: float, se: float, digits: int = 3) -> str:
    """A mean and its standard error as LaTeX."""
    return f"${mean:.{digits}f} \\pm {se:.{digits}f}$"


def write_arm_latex(arms: pd.DataFrame, ridge: pd.DataFrame) -> None:
    """The target table of the report: arms, ridge and constant, both readouts."""
    target = ridge[(ridge["block"] == "target") & (ridge["scope"] == "block")]
    pnto = ridge[ridge["scope"].str.startswith("pntoR")]
    lines = [
        "%% notes-tex/multimodal/052-ecoli-multitask-cgt/tables/r01_arms_table.tex",
        "%% SOURCE: experiments/052-ecoli-multitask-cgt/scripts/analyze_r01_052.py",
        "%% from results/runs/r01_*.json and results/ridge_baselines_052.csv",
        "\\begin{tabular}{@{}llrrrrr@{}}",
        "\\toprule",
        "Row & Labels trained & Runs & Target loss $\\downarrow$ & "
        "Loss minus A2 & Pantothenate $\\rho$ $\\uparrow$ & Sick share \\\\",
        "\\midrule",
    ]
    for model, label in (("constant", "Train mean"), ("ridge", "Ridge, target")):
        t = target[target["model"] == model].iloc[0]
        p = pnto[pnto["model"] == model].iloc[0]
        rho = pm(p["spearman"], p["spearman|se"]) if model == "ridge" else "--"
        lines.append(
            f"{label} & -- & 5 & {pm(t['mse'], t['mse|se'])} & -- & {rho} & -- \\\\"
        )
    best = arms[arms["readout"] == "best"].set_index("arm")
    low = best["val/target/loss"].min()
    for arm in ARMS:
        if arm not in best.index:
            continue
        r = best.loc[arm]
        loss = pm(r["val/target/loss"], r["val/target/loss|se"])
        if r["val/target/loss"] == low:
            loss = loss.replace("$", "$\\mathbf{", 1)[:-1] + "}$"
        diff = (
            "--"
            if arm == "A2"
            else pm(r["val/target/loss|minus_A2"], r["val/target/loss|minus_A2_se"])
        )
        lines.append(
            f"{arm} & {ARM_LABELS[arm]} & {int(r['runs'])} & {loss} & {diff} & "
            f"{pm(r['val/target/pnto/spearman'], r['val/target/pnto/spearman|se'])} & "
            f"{pm(r['val/dead/share_top50'], r['val/dead/share_top50|se'])} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    with open(osp.join(TABLES, "r01_arms_table.tex"), "w") as handle:
        handle.write("\n".join(lines))


def block_table(arms: pd.DataFrame, ridge: pd.DataFrame) -> pd.DataFrame:
    """Per block: constant, ridge and each arm that trains it, at the kept epoch."""
    best = arms[arms["readout"] == "best"].set_index("arm")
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
        for arm in ARMS:
            key = f"val/{block}/{metric}"
            if arm in best.index and not np.isnan(best.loc[arm].get(key, np.nan)):
                row[arm] = best.loc[arm][key]
                row[f"{arm}|se"] = best.loc[arm][f"{key}|se"]
        rows.append(row)
    return pd.DataFrame(rows)


def write_block_latex(blocks: pd.DataFrame) -> None:
    """The co-label table of the report."""
    arms = [arm for arm in ARMS if arm in blocks.columns]
    lines = [
        "%% notes-tex/multimodal/052-ecoli-multitask-cgt/tables/r01_blocks_table.tex",
        "%% SOURCE: experiments/052-ecoli-multitask-cgt/scripts/analyze_r01_052.py",
        "%% from results/runs/r01_*.json and results/ridge_baselines_052.csv",
        "\\begin{tabular}{@{}ll" + "r" * (1 + len(arms)) + "@{}}",
        "\\toprule",
        "Label block & Metric $\\uparrow$ & Linear & " + " & ".join(arms) + " \\\\",
        "\\midrule",
    ]
    for _, row in blocks.iterrows():
        cells = [pm(row["linear"], row["linear|se"])]
        values = [row["linear"]] + [row.get(a, np.nan) for a in arms]
        top = np.nanmax(np.asarray(values, dtype=float))
        if row["linear"] == top:
            cells[0] = cells[0].replace("$", "$\\mathbf{", 1)[:-1] + "}$"
        for arm in arms:
            if arm not in row or pd.isna(row[arm]):
                cells.append("--")
                continue
            cell = pm(row[arm], row[f"{arm}|se"])
            if row[arm] == top:
                cell = cell.replace("$", "$\\mathbf{", 1)[:-1] + "}$"
            cells.append(cell)
        metric = "AUROC" if row["metric"] == "auroc" else "Pearson $r$"
        lines.append(
            f"{BLOCK_LABELS[row['block']]} & {metric} & " + " & ".join(cells) + " \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    with open(osp.join(TABLES, "r01_blocks_table.tex"), "w") as handle:
        handle.write("\n".join(lines))


def box(ax: plt.Axes) -> None:
    """Full black border at 0.5 pt."""
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.5)
        spine.set_color("black")
    ax.tick_params(width=0.5, length=2)


def save(fig: plt.Figure, name: str) -> None:
    """Write the figure as .png and true-size .svg."""
    os.makedirs(IMAGES, exist_ok=True)
    fig.savefig(osp.join(IMAGES, f"{name}.png"), dpi=600)
    savefig_true_size_svg(fig, osp.join(IMAGES, f"{name}.svg"))
    plt.close(fig)


def figure_arms(runs: pd.DataFrame, arms: pd.DataFrame, ridge: pd.DataFrame) -> None:
    """Target loss, pantothenate rank correlation and sick share, per arm."""
    best_runs = runs[runs["readout"] == "best"]
    per_fold = best_runs.groupby(["arm", "fold"]).mean(numeric_only=True).reset_index()
    best = arms[arms["readout"] == "best"].set_index("arm")
    present = [arm for arm in ARMS if arm in best.index]
    panels = (
        ("val/target/loss", "Validation target loss (standardized MSE)"),
        ("val/target/pnto/spearman", "Pantothenate Spearman $\\rho$, validation"),
        ("val/dead/share_top50", "Sick share of the top 50 nominations"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(mm_to_in(179), mm_to_in(58)))
    target = ridge[(ridge["block"] == "target") & (ridge["scope"] == "block")]
    pnto = ridge[ridge["scope"].str.startswith("pntoR")]
    for index, (ax, (key, label)) in enumerate(zip(axes, panels)):
        for position, arm in enumerate(present):
            color = PLOT_PALETTE[position]
            ax.bar(
                position,
                best.loc[arm][key],
                yerr=best.loc[arm][f"{key}|se"],
                color=color,
                edgecolor="black",
                linewidth=0.5,
                width=0.7,
                error_kw={"elinewidth": 0.5, "capsize": 1.5, "capthick": 0.5},
            )
            points = per_fold[per_fold["arm"] == arm][key].to_numpy()
            ax.scatter(
                np.full(len(points), position) + np.linspace(-0.2, 0.2, len(points)),
                points,
                s=4,
                color="white",
                edgecolor="black",
                linewidth=0.4,
                zorder=3,
            )
        if index == 0:
            for model, style in (("constant", ":"), ("ridge", "--")):
                value = target[target["model"] == model].iloc[0]["mse"]
                ax.axhline(value, color="black", linewidth=0.5, linestyle=style)
            ax.plot(
                [], [], color="black", linewidth=0.5, linestyle=":", label="train mean"
            )
            ax.plot([], [], color="black", linewidth=0.5, linestyle="--", label="ridge")
            ax.legend(frameon=False, loc="upper right", handlelength=1.5)
            low = min(per_fold[key].min(), target["mse"].min())
            ax.set_ylim(low * 0.9, per_fold[key].max() * 1.16)
        if index == 1:
            ax.axhline(
                pnto[pnto["model"] == "ridge"].iloc[0]["spearman"],
                color="black",
                linewidth=0.5,
                linestyle="--",
            )
            ax.axhline(0.0, color="black", linewidth=0.5)
        if index == 2:
            ax.axhline(
                best_runs["val/dead/base_rate"].mean(),
                color="black",
                linewidth=0.5,
                linestyle=":",
            )
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_locator(MultipleLocator(0.2))
            ax.yaxis.set_minor_locator(MultipleLocator(0.1))
            ax.grid(axis="y", which="both", linewidth=0.3, color="0.85")
            ax.tick_params(which="minor", length=0)
            ax.set_axisbelow(True)
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels(present)
        ax.set_ylabel(label)
        ax.set_title("abc"[index], loc="left", fontweight="bold", fontsize=8, pad=3)
        box(ax)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.9, bottom=0.1, wspace=0.34)
    save(fig, "r01_arms")


def figure_curves() -> None:
    """Train and validation target loss by epoch, every run, one panel per arm."""
    histories: dict[str, list[pd.DataFrame]] = {arm: [] for arm in ARMS}
    for path in sorted(glob.glob(osp.join(RESULTS, "runs", f"{TAG}_A*_f*_s*.json"))):
        with open(path) as handle:
            record = json.load(handle)
        histories[record["args"]["arm"]].append(pd.DataFrame(record["history"]))
    fig, axes = plt.subplots(
        1, len(ARMS), figsize=(mm_to_in(179), mm_to_in(46)), sharey=True
    )
    for index, (ax, arm) in enumerate(zip(axes, ARMS)):
        for history in histories[arm]:
            ax.plot(
                history["epoch"],
                history["train/target/loss"],
                color=PLOT_PALETTE[4],
                linewidth=0.3,
                alpha=0.6,
            )
            ax.plot(
                history["epoch"],
                history["val/target/loss"],
                color=PLOT_PALETTE[1],
                linewidth=0.3,
                alpha=0.6,
            )
        ax.set_title(arm, loc="center", pad=3)
        ax.set_xlabel("Epoch")
        ax.set_yscale("log")
        box(ax)
    axes[0].set_ylabel("Target loss (standardized MSE)")
    axes[-1].plot([], [], color=PLOT_PALETTE[4], linewidth=0.8, label="train")
    axes[-1].plot([], [], color=PLOT_PALETTE[1], linewidth=0.8, label="validation")
    axes[-1].legend(frameon=False, loc="upper right", handlelength=1.5)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.9, bottom=0.2, wspace=0.08)
    save(fig, "r01_target_loss_curves")


def main() -> None:
    """Aggregate round r01 and write its tables and figures."""
    runs = read_runs()
    keys = (
        ["val/target/loss", "val/dead/share_top50", "val/dead/base_rate", "best_epoch"]
        + [
            f"val/target/{t}/{m}"
            for t in TARGETS
            for m in ("mse", "pearson", "spearman")
        ]
        + [f"val/{b}/{m}" for b in BLOCKS for m in ("loss", "pearson", "spearman")]
        + ["val/baba_ess/auroc", "val/baba_ess/average_precision"]
    )
    keys = [key for key in keys if key in runs.columns]
    arms = arm_table(runs, keys)
    ridge = ridge_rows()
    blocks = block_table(arms, ridge)
    arms.to_csv(osp.join(RESULTS, "r01_summary_052.csv"), index=False)
    blocks.to_csv(osp.join(RESULTS, "r01_blocks_052.csv"), index=False)
    counts = (
        runs[runs["readout"] == "best"]
        .groupby("arm")
        .agg(
            runs=("seed", "count"),
            best_epoch_median=("best_epoch", "median"),
            epochs_run_median=("epochs_run", "median"),
            steps_run_median=("steps_run", "median"),
        )
    )
    with open(osp.join(RESULTS, "r01_summary_052.json"), "w") as handle:
        json.dump(
            {
                "runs": int(len(runs) // 2),
                "aggregation": "seeds averaged within a fold, then mean and standard "
                "error over folds; paired differences from A2 are per fold",
                "per_arm": json.loads(counts.to_json(orient="index")),
            },
            handle,
            indent=2,
        )
    write_arm_latex(arms, ridge)
    write_block_latex(blocks)
    figure_arms(runs, arms, ridge)
    figure_curves()
    best = arms[arms["readout"] == "best"]
    print(
        best[
            [
                "arm",
                "runs",
                "val/target/loss",
                "val/target/loss|se",
                "val/target/loss|minus_A2",
                "val/target/loss|minus_A2_se",
                "val/target/pnto/spearman",
                "val/target/pnto/spearman|se",
                "val/dead/share_top50",
            ]
        ].to_string(index=False)
    )
    print(counts.to_string())
    print(blocks.to_string(index=False))


if __name__ == "__main__":
    main()
