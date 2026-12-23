# experiments/048-pputida-isoprenol-cgt/scripts/figure_dbtl_rounds.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.figure_dbtl_rounds]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/figure_dbtl_rounds
"""Performance against the DBTL round, one point per forward split.

The x axis is the campaign: round k trains on cycles 0 to k-1 and predicts the
designs of cycle k (``dbtl_r<k>_temporal``). Three equal panels across 179 mm:
design-mean R-squared, design-mean Spearman and design-mean absolute error in
mg/L, each with the ridge floor fit under the same protocol in black. Each point
is the seed mean and its bar spans the seeds of that round. The test
designs and seed counts per round are in the table, not on the axis. The
per-round numbers are written to
``results/task_splits/dbtl_rounds_table.csv``.

Reads ``results/task_splits/summary.csv`` (written by
``summarize_task_splits.py``) and nothing else.

    python experiments/048-pputida-isoprenol-cgt/scripts/figure_dbtl_rounds.py
"""

from __future__ import annotations

import argparse
import os
import os.path as osp

import matplotlib.pyplot as plt
import pandas as pd
from dotenv import load_dotenv
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from torchcell.utils import (
    PANEL_WIDTHS_MM,
    PLOT_PALETTE,
    mm_to_in,
    savefig_true_size_svg,
)

load_dotenv()

EXPERIMENT = osp.join(os.environ["EXPERIMENT_ROOT"], "048-pputida-isoprenol-cgt")
SUMMARY = osp.join(EXPERIMENT, "results", "task_splits", "summary.csv")
IMAGES = osp.join(os.environ["ASSET_IMAGES_DIR"], "048-pputida-isoprenol-cgt")

#: tag in summary.csv, legend label, palette slot, marker.
#:
#: ONE SERIES HOLDS ONE OBJECTIVE. The first rounds were trained on squared error
#: and selected on validation MSE; every cell of the 2026-12-22 grid is trained on
#: CRPS and selected on validation CRPS. Those are different models, so their tags
#: are never merged into one line: ``--arms`` picks the set, and the caption says
#: which set it drew. The grid set carries three seeds per point and pairs the
#: pooled and flux readouts on the same round and seed, which the first rounds
#: cannot do.
ARM_SETS = {
    "published": [
        ("pooled", "CGT, titer only", 0, "o"),
        ("cohead", "CGT + proteome co-head", 1, "s"),
        ("flux", "CGT + flux readout", 2, "D"),
    ],
    "grid": [
        ("label_titer", "CGT, titer only", 0, "o"),
        ("label_cohead", "CGT + proteome co-head", 1, "s"),
        ("label_protinput", "CGT + observed proteome", 3, "^"),
        ("readout_flux_s", "CGT + flux readout", 2, "D"),
    ],
}
ARMS = ARM_SETS["published"]
ROUNDS = [1, 2, 3, 4, 5, 6]
BODY = 6.0
LETTER = 8.0
#: R-squared below this is clipped and printed, so one floor fit does not set the scale.
R2_FLOOR = -1.0


def parse_args() -> argparse.Namespace:
    """Which summary to draw and which set of arms to draw from it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        default=SUMMARY,
        help=(
            "summary.csv to read. results/dbtl_grid/summary.csv is the grid, "
            "written by summarize_task_splits.py --runs task_splits dbtl_grid."
        ),
    )
    parser.add_argument(
        "--arms",
        choices=sorted(ARM_SETS),
        default="published",
        help="which tag set to plot; a set is one training objective.",
    )
    return parser.parse_args()


def load(path: str) -> pd.DataFrame:
    """The forward-round rows of the summary, with the round as an integer."""
    table = pd.read_csv(path)
    table = table[table.split.str.fullmatch(r"dbtl_r\d_temporal")].copy()
    table["round"] = table.split.str.extract(r"dbtl_r(\d)_temporal").astype(int)
    return table


def style(axis: plt.Axes, letter: str, ylabel: str, dx: float) -> None:
    """The house axis: boxed, gridded, a bold letter outside the top-left."""
    axis.grid(True, which="both", lw=0.25, color="0.88")
    axis.set_axisbelow(True)
    axis.tick_params(which="minor", length=0)
    axis.tick_params(width=0.5, length=2, pad=1.5, labelsize=BODY)
    axis.set_xlabel("DBTL round", labelpad=2, fontsize=BODY)
    axis.set_ylabel(ylabel, labelpad=2, fontsize=BODY)
    axis.set_xticks(ROUNDS)
    axis.set_xlim(0.6, 6.4)
    for spine in axis.spines.values():
        spine.set_linewidth(0.5)
    axis.text(
        dx,
        1.02,
        letter,
        transform=axis.transAxes,
        fontsize=LETTER,
        fontweight="bold",
        va="bottom",
    )


def panel(
    axis: plt.Axes, table: pd.DataFrame, metric: str, floor: float | None
) -> None:
    """One metric against the round: ridge in heavy black, one colored line per arm.

    A ridge fit below the axis floor is clipped to it and prints its value beside
    its marker.
    """
    ridge = table.groupby("round")[f"ridge_design_{metric}"].first()
    drawn = ridge.clip(lower=floor) if floor is not None else ridge
    axis.plot(
        drawn.index, drawn.values, color="black", lw=1.0, marker="s", ms=3, zorder=4
    )
    if floor is not None:
        for round_, value in ridge.items():
            if value < floor:
                axis.annotate(
                    f"{value:.2f}".replace("-", "\u2212"),
                    (round_, floor),
                    xytext=(4, 3),
                    textcoords="offset points",
                    ha="left",
                    fontsize=BODY,
                )
    for tag, _, slot, marker in ARMS:
        arm = table[table.tag == tag]
        if arm.empty:
            continue
        color = PLOT_PALETTE[slot]
        # The seed mean with a bar spanning the seeds, rather than one open
        # marker per seed: the per-seed markers appeared only where an arm had
        # more than one seed, so the figure looked uneven from round to round.
        # A round run at one seed draws a bar of zero length, which the caption
        # names.
        group = arm.groupby("round")[f"cgt_design_{metric}"]
        mean = group.mean()
        axis.errorbar(
            mean.index,
            mean.values,
            yerr=[(mean - group.min()).to_numpy(), (group.max() - mean).to_numpy()],
            color=color,
            lw=1.0,
            marker=marker,
            ms=3,
            mec="black",
            mew=0.3,
            elinewidth=0.7,
            capsize=1.6,
            capthick=0.7,
            zorder=6,
        )


def round_table(table: pd.DataFrame) -> pd.DataFrame:
    """Per round: the ridge floor and each arm's seed mean, the numbers the prose quotes."""
    rows = []
    for round_, block in table.groupby("round"):
        row: dict[str, float] = {
            "round": int(round_),
            "test_designs": int(block.test_designs.iloc[0]),
            "ridge_design_r2": float(block.ridge_design_r2.iloc[0]),
            "ridge_design_spearman": float(block.ridge_design_spearman.iloc[0]),
        }
        for tag, _, _, _ in ARMS:
            arm = block[block.tag == tag]
            row[f"{tag}_seeds"] = int(arm.seed.nunique())
            row[f"{tag}_design_r2"] = float(arm.cgt_design_r2.mean())
            row[f"{tag}_design_spearman"] = float(arm.cgt_design_spearman.mean())
        # The titer-only arm is the first of the set, whatever that set calls it,
        # so the gap column survives a switch from the published tags to the
        # grid's without naming either here.
        titer_only = ARMS[0][0]
        row["titer_only_minus_ridge_r2"] = (
            row[f"{titer_only}_design_r2"] - row["ridge_design_r2"]
        )
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    plt.rcParams.update(
        {"font.family": "Arial", "font.size": BODY, "svg.fonttype": "none"}
    )
    global ARMS
    args = parse_args()
    ARMS = ARM_SETS[args.arms]
    table = load(args.summary)
    plt.rcParams.update(
        {
            "axes.linewidth": 0.5,
            "pdf.fonttype": 42,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
        }
    )
    figure, axes = plt.subplots(
        1, 3, figsize=(mm_to_in(PANEL_WIDTHS_MM["full"]), mm_to_in(48))
    )

    panel(axes[0], table, "r2", R2_FLOOR)
    style(axes[0], "a", r"Design-mean $R^2$", -0.2)
    axes[0].axhline(0, color="black", lw=0.5, ls=":")
    axes[0].set_ylim(R2_FLOOR, 0.6)
    axes[0].yaxis.set_major_locator(MultipleLocator(0.2))
    axes[0].yaxis.set_minor_locator(MultipleLocator(0.1))

    panel(axes[1], table, "spearman", None)
    style(axes[1], "b", "Design-mean Spearman", -0.2)
    axes[1].axhline(0, color="black", lw=0.5, ls=":")
    axes[1].set_ylim(-0.2, 0.8)
    axes[1].yaxis.set_major_locator(MultipleLocator(0.2))
    axes[1].yaxis.set_minor_locator(MultipleLocator(0.1))

    panel(axes[2], table, "mae", None)
    style(axes[2], "c", "Design-mean absolute error (mg/L)", -0.2)
    axes[2].set_ylim(0, 180)
    axes[2].yaxis.set_major_locator(MultipleLocator(40))
    axes[2].yaxis.set_minor_locator(MultipleLocator(20))

    handles = [
        Line2D([], [], color="black", lw=1.0, marker="s", ms=3, label="Ridge")
    ] + [
        Line2D(
            [],
            [],
            color=PLOT_PALETTE[slot],
            lw=1.0,
            marker=marker,
            ms=3,
            mec="black",
            mew=0.3,
            label=label,
        )
        for tag, label, slot, marker in ARMS
        if (table.tag == tag).any()
    ]
    # The lower right of the Spearman panel is empty from round 3 on.
    axes[1].legend(
        handles=handles,
        loc="lower right",
        frameon=False,
        fontsize=BODY,
        handlelength=2.0,
        borderaxespad=0.6,
        labelspacing=0.3,
    )
    figure.subplots_adjust(left=0.062, right=0.995, top=0.93, bottom=0.15, wspace=0.3)
    os.makedirs(IMAGES, exist_ok=True)
    # A grid draw writes its OWN files. The published figure and its table are
    # built from the task_splits rows, and overwriting them from a grid still
    # missing most of its rounds would silently empty the report's Figure 3.
    name = "dbtl_rounds" if args.arms == "published" else f"dbtl_rounds_{args.arms}"
    stem = osp.join(IMAGES, name)
    figure.savefig(stem + ".png", dpi=400)
    figure.savefig(stem + ".pdf")
    savefig_true_size_svg(figure, stem + ".svg")
    out = osp.join(EXPERIMENT, "results", "task_splits", f"{name}_table.csv")
    numbers = round_table(table)
    numbers.to_csv(out, index=False)
    print(numbers.round(3).to_string(index=False))
    print(stem + ".png")
    print(out)


if __name__ == "__main__":
    main()
