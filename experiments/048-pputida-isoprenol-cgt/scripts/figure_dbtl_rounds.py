# experiments/048-pputida-isoprenol-cgt/scripts/figure_dbtl_rounds.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.figure_dbtl_rounds]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/figure_dbtl_rounds
"""Performance against the DBTL round, one point per forward split.

The x axis is the campaign: round k trains on cycles 0 to k-1 and predicts the
designs of cycle k (``dbtl_r<k>_temporal``). Three panels at 179 mm. Design-mean
R-squared leads at twice the width of the other two, with the ridge floor fit
under the same protocol as the heavy black line and the gap to the titer-only
CGT filled; design-mean Spearman and design-mean absolute error in mg/L follow.
Small open markers are single seeds and each line runs through the seed mean.
Under each round of the lead panel are the test designs and the seeds per arm,
titer only then co-head. The per-round numbers are written to
``results/task_splits/dbtl_rounds_table.csv``.

Reads ``results/task_splits/summary.csv`` (written by
``summarize_task_splits.py``) and nothing else.

    python experiments/048-pputida-isoprenol-cgt/scripts/figure_dbtl_rounds.py
"""

from __future__ import annotations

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
    PLOT_PALETTE_FILL,
    mm_to_in,
    savefig_true_size_svg,
)

load_dotenv()

EXPERIMENT = osp.join(os.environ["EXPERIMENT_ROOT"], "048-pputida-isoprenol-cgt")
SUMMARY = osp.join(EXPERIMENT, "results", "task_splits", "summary.csv")
IMAGES = osp.join(os.environ["ASSET_IMAGES_DIR"], "048-pputida-isoprenol-cgt")

#: tag in summary.csv, legend label, palette slot, marker.
ARMS = [
    ("pooled", "CGT, titer only", 0, "o"),
    ("cohead", "CGT + proteome co-head", 1, "s"),
    ("flux", "CGT + flux readout", 2, "D"),
]
ROUNDS = [1, 2, 3, 4, 5, 6]
BODY = 6.0
LETTER = 8.0
#: R-squared below this is clipped and printed, so one floor fit does not set the scale.
R2_FLOOR = -1.0


def load() -> pd.DataFrame:
    """The forward-round rows of the summary, with the round as an integer."""
    table = pd.read_csv(SUMMARY)
    table = table[table.split.str.fullmatch(r"dbtl_r\d_temporal")].copy()
    table["round"] = table.split.str.extract(r"dbtl_r(\d)_temporal").astype(int)
    return table


def style(axis: plt.Axes, letter: str, ylabel: str, dx: float) -> None:
    """The house axis: boxed, gridded, a bold letter outside the top-left."""
    axis.grid(True, which="both", lw=0.3, color="0.85")
    axis.set_axisbelow(True)
    axis.tick_params(which="minor", length=0)
    axis.tick_params(width=0.5, length=2, pad=1.5, labelsize=BODY)
    axis.set_xlabel("DBTL round (test cycle)", labelpad=2, fontsize=BODY)
    axis.set_ylabel(ylabel, labelpad=2, fontsize=BODY)
    axis.set_xticks(ROUNDS)
    axis.set_xlim(0.6, 6.4)
    for spine in axis.spines.values():
        spine.set_linewidth(0.5)
    axis.text(
        dx,
        1.03,
        letter,
        transform=axis.transAxes,
        fontsize=LETTER,
        fontweight="bold",
        va="bottom",
    )


def panel(
    axis: plt.Axes,
    table: pd.DataFrame,
    metric: str,
    floor: float | None,
    lead: bool = False,
) -> None:
    """One metric against the round: ridge in heavy black, one colored line per arm.

    ``lead`` is the R-squared panel: the gap between the ridge floor and the
    titer-only CGT is filled, so the round-by-round comparison is the first thing
    read, and a ridge fit below the axis floor prints its value beside its marker.
    """
    ridge = table.groupby("round")[f"ridge_design_{metric}"].first()
    drawn = ridge.clip(lower=floor) if floor is not None else ridge
    if lead:
        base = table[table.tag == ARMS[0][0]]
        mean = base.groupby("round")[f"cgt_design_{metric}"].mean()
        axis.fill_between(
            mean.index,
            drawn.reindex(mean.index).to_numpy(),
            mean.to_numpy(),
            color=PLOT_PALETTE_FILL[ARMS[0][2]],
            linewidth=0,
            zorder=2,
        )
    axis.plot(
        drawn.index,
        drawn.values,
        color="black",
        lw=1.6 if lead else 1.1,
        marker="s",
        ms=3.6 if lead else 2.8,
        zorder=4,
    )
    if floor is not None:
        for round_, value in ridge.items():
            if value < floor:
                axis.annotate(
                    f"ridge {value:+.2f}",
                    (round_, floor),
                    xytext=(5, 4),
                    textcoords="offset points",
                    ha="left",
                    fontsize=BODY,
                )
    for tag, _, slot, marker in ARMS:
        arm = table[table.tag == tag]
        if arm.empty:
            continue
        color = PLOT_PALETTE[slot]
        axis.scatter(
            arm["round"],
            arm[f"cgt_design_{metric}"],
            s=5,
            marker=marker,
            facecolor="white",
            edgecolor=color,
            linewidth=0.5,
            zorder=5,
        )
        mean = arm.groupby("round")[f"cgt_design_{metric}"].mean()
        axis.plot(
            mean.index,
            mean.values,
            color=color,
            lw=1.0,
            marker=marker,
            ms=3,
            mec="black",
            mew=0.3,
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
        row["titer_only_minus_ridge_r2"] = (
            row["pooled_design_r2"] - row["ridge_design_r2"]
        )
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    plt.rcParams.update(
        {"font.family": "Arial", "font.size": BODY, "svg.fonttype": "none"}
    )
    table = load()
    figure = plt.figure(figsize=(mm_to_in(PANEL_WIDTHS_MM["full"]), mm_to_in(62)))
    grid = figure.add_gridspec(1, 3, width_ratios=[2.1, 1.0, 1.0])
    axes = [figure.add_subplot(grid[0, i]) for i in range(3)]

    panel(axes[0], table, "r2", R2_FLOOR, lead=True)
    style(axes[0], "a", r"design-mean $R^2$ $\uparrow$", -0.09)
    axes[0].axhline(0, color="black", lw=0.5, ls=":")
    axes[0].set_ylim(R2_FLOOR, 0.7)
    axes[0].yaxis.set_major_locator(MultipleLocator(0.2))
    axes[0].yaxis.set_minor_locator(MultipleLocator(0.1))

    panel(axes[1], table, "spearman", None)
    style(axes[1], "b", r"design-mean Spearman $\uparrow$", -0.24)
    axes[1].axhline(0, color="black", lw=0.5, ls=":")
    axes[1].set_ylim(-0.2, 0.9)
    axes[1].yaxis.set_major_locator(MultipleLocator(0.2))
    axes[1].yaxis.set_minor_locator(MultipleLocator(0.1))

    panel(axes[2], table, "mae", None)
    style(axes[2], "c", r"design-mean absolute error (mg/L) $\downarrow$", -0.24)
    axes[2].set_ylim(0, None)

    # Under each round of the lead panel: test designs, then seeds per arm.
    sizes = table.groupby("round").agg(designs=("test_designs", "first"))
    seeds = (
        table[table.tag.isin([a[0] for a in ARMS[:2]])]
        .groupby(["round", "tag"])
        .seed.nunique()
        .unstack()
        .fillna(0)
        .astype(int)
    )
    axes[0].set_xticklabels(
        [
            f"{r}\n{int(sizes.designs[r])} designs\n"
            f"seeds {seeds.pooled[r]} | {seeds.cohead[r]}"
            for r in ROUNDS
        ]
    )
    handles = [
        Line2D([], [], color="black", lw=1.6, marker="s", ms=3.6, label="ridge floor")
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
    figure.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        frameon=False,
        fontsize=BODY,
        bbox_to_anchor=(0.5, 1.0),
        handlelength=2.4,
    )
    figure.subplots_adjust(left=0.06, right=0.995, top=0.87, bottom=0.25, wspace=0.34)
    os.makedirs(IMAGES, exist_ok=True)
    stem = osp.join(IMAGES, "dbtl_rounds")
    figure.savefig(stem + ".png", dpi=400)
    figure.savefig(stem + ".pdf")
    savefig_true_size_svg(figure, stem + ".svg")
    out = osp.join(EXPERIMENT, "results", "task_splits", "dbtl_rounds_table.csv")
    numbers = round_table(table)
    numbers.to_csv(out, index=False)
    print(numbers.round(3).to_string(index=False))
    print(stem + ".png")
    print(out)


if __name__ == "__main__":
    main()
