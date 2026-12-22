# experiments/048-pputida-isoprenol-cgt/scripts/figure_task_results.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.figure_task_results]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/figure_task_results
"""The results figure of the P. putida isoprenol task, over the pinned splits.

One 179 mm sheet in five panels, in the house style of the 030 review figures:
gridded axes, Arial 6 pt, a heading per row over a hairline rule, panel letters 8 pt
bold at the outer top-left, framed legends on white that cross nothing.

Reads ``results/task_splits/summary.csv`` and ``results/task_splits/scatter.json``,
both written by ``summarize_task_splits.py``, and nothing else.

**a**, **b** Design-mean R-squared and Spearman per split, one bar per arm, with
the ridge floor of each split as the black tick its bars are read against.
R-squared leads because it is the number the collaborators read, it is taken
against the test part's own mean, and zero is therefore the test-mean predictor: a
bar below the axis does worse than that constant. Bars below the axis floor are
clipped and print their value, so one badly calibrated fit cannot flatten the
panel. An arm with three or more seeds on a split carries the seed range as an
error bar; a bar without one is a single fit.

**c** Each arm run against the titer-only run of the SAME split and seed, on both
metrics at once, with the initialization scatter measured on this store drawn as
the box inside which a difference is indistinguishable from re-seeding.

**d**, **e** The model against its ridge floor, run by run, on R-squared and on
Spearman; a point above the diagonal is a split where the CGT beats the linear
floor fit under the same protocol.

    python experiments/048-pputida-isoprenol-cgt/scripts/figure_task_results.py
"""

from __future__ import annotations

import json
import os
import os.path as osp

import matplotlib.pyplot as plt
import pandas as pd
from dotenv import load_dotenv
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator

from torchcell.utils import (
    PANEL_WIDTHS_MM,
    PLOT_PALETTE,
    mm_to_in,
    savefig_true_size_svg,
)

load_dotenv()

EXPERIMENT = osp.join(os.environ["EXPERIMENT_ROOT"], "048-pputida-isoprenol-cgt")
RUNS = osp.join(EXPERIMENT, "results", "task_splits")
IMAGES = osp.join(os.environ["ASSET_IMAGES_DIR"], "048-pputida-isoprenol-cgt")

#: The arms drawn, in bar order, with the palette slot each takes. Slots are the
#: ordered primaries of ``PLOT_PALETTE``: orange, red, purple, yellow.
ARMS = [
    ("pooled", "titer only", 0),
    ("cohead", "+ proteome co-head", 1),
    ("cohead_w01", "+ co-head, weight 0.1", 2),
    ("flux", "+ flux readout", 3),
]
BASE = "pooled"
#: Runs that are not results and never enter a figure.
SKIP_TAGS = {"smoke"}
#: The y floor of the R-squared panel. A fit far below the test-mean predictor is
#: clipped to this and labeled, rather than setting the scale for everything.
R2_FLOOR = -1.0
BODY = 6.0
LETTER = 8.0
MIN_SEEDS_FOR_RANGE = 3
LEGEND = dict(
    frameon=True,
    fancybox=True,
    framealpha=1,
    edgecolor="0.55",
    fontsize=BODY,
    title_fontsize=BODY,
    alignment="left",
    borderaxespad=0,
    labelspacing=0.3,
    borderpad=0.6,
    handlelength=1.4,
)


def split_order(table: pd.DataFrame) -> list[str]:
    """Splits grouped by family, forward rounds in campaign order."""
    names = sorted(table.split.unique())
    families = [
        [s for s in names if s.startswith("design_random")],
        [s for s in names if s.startswith("dbtl_") and s.endswith("_temporal")],
        [s for s in names if s.startswith("dbtl_") and s.endswith("_grouped")],
        [s for s in names if s.startswith("screen_")],
        [s for s in names if s.startswith("combo_lgo")],
    ]
    return [name for family in families for name in family]


def tick_label(split: str) -> str:
    """The split's name as a figure label, with its family prefix dropped."""
    return (
        split.replace("design_random_s", "design s")
        .replace("dbtl_r", "round ")
        .replace("_temporal", " t")
        .replace("_grouped", " g")
        .replace("screen_gene_similarity_s", "similarity s")
        .replace("combo_lgo_", "")
    )


def style(axis: plt.Axes, letter: str, xlabel: str, ylabel: str, dx: float) -> None:
    """The house axis: gridded, hairline spines, a bold letter outside the panel."""
    axis.grid(True, which="major", lw=0.3, color="0.85")
    axis.set_axisbelow(True)
    axis.tick_params(which="minor", length=0)
    axis.tick_params(width=0.5, length=2, pad=1.5, labelsize=BODY)
    axis.set_xlabel(xlabel, labelpad=2, fontsize=BODY)
    axis.set_ylabel(ylabel, labelpad=2, fontsize=BODY)
    for spine in axis.spines.values():
        spine.set_linewidth(0.5)
    axis.text(
        dx,
        1.04,
        letter,
        transform=axis.transAxes,
        fontsize=LETTER,
        fontweight="bold",
        va="bottom",
    )


def bars(
    axis: plt.Axes,
    table: pd.DataFrame,
    splits: list[str],
    metric: str,
    floor_column: str,
    y_floor: float | None,
) -> None:
    """One metric, one bar per arm per split, the ridge floor as a tick."""
    width = 0.8 / len(ARMS)
    for position, (tag, _, slot) in enumerate(ARMS):
        arm = table[table.tag == tag]
        centers, heights, lows, highs, clipped = [], [], [], [], []
        for index, split in enumerate(splits):
            rows = arm[arm.split == split][metric].dropna()
            if rows.empty:
                continue
            value = float(rows.mean())
            drawn = value if y_floor is None else max(value, y_floor)
            centers.append(index + (position - (len(ARMS) - 1) / 2) * width)
            heights.append(drawn)
            if drawn != value:
                clipped.append((centers[-1], value))
            spread = len(rows) >= MIN_SEEDS_FOR_RANGE
            lows.append(value - float(rows.min()) if spread else 0.0)
            highs.append(float(rows.max()) - value if spread else 0.0)
        if not centers:
            continue
        axis.bar(
            centers,
            heights,
            width=width,
            color=PLOT_PALETTE[slot],
            edgecolor="black",
            linewidth=0.4,
            zorder=3,
        )
        if any(lows) or any(highs):
            axis.errorbar(
                centers,
                heights,
                yerr=[lows, highs],
                fmt="none",
                ecolor="black",
                elinewidth=0.4,
                capsize=1.0,
                zorder=4,
            )
        for center, value in clipped:
            axis.text(
                center,
                y_floor + 0.05,
                f"{value:+.2f}",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=BODY - 1.0,
                zorder=5,
            )
    for index, split in enumerate(splits):
        floors = table[table.split == split][floor_column].dropna()
        if floors.empty:
            continue
        value = float(floors.iloc[0])
        if y_floor is not None and value < y_floor:
            continue
        axis.plot(
            [index - 0.44, index + 0.44],
            [value, value],
            color="black",
            linewidth=0.9,
            solid_capstyle="butt",
            zorder=6,
        )
    axis.axhline(0.0, color="black", linewidth=0.4, zorder=2)
    axis.set_xticks(range(len(splits)))
    axis.set_xticklabels([tick_label(s) for s in splits], rotation=90, fontsize=BODY)
    axis.set_xlim(-0.6, len(splits) - 0.4)
    axis.set_ylim(y_floor if y_floor is not None else -0.6, 1.0)
    axis.yaxis.set_major_locator(MultipleLocator(0.2))
    axis.yaxis.set_minor_locator(MultipleLocator(0.1))


def paired(axis: plt.Axes, table: pd.DataFrame, band: dict[str, float]) -> None:
    """Every arm run minus the titer-only run of its own split and seed."""
    keep = ["split", "seed", "cgt_design_r2", "cgt_design_spearman"]
    base = table[table.tag == BASE][keep]
    axis.add_patch(
        Rectangle(
            (-band["r2"], -band["spearman"]),
            2 * band["r2"],
            2 * band["spearman"],
            facecolor="0.88",
            edgecolor="0.55",
            linewidth=0.4,
            zorder=1,
        )
    )
    for tag, _, slot in ARMS:
        if tag == BASE:
            continue
        arm = table[table.tag == tag][["tag", *keep]]
        pairs = arm.merge(base, on=["split", "seed"], suffixes=("", "_base"))
        if pairs.empty:
            continue
        axis.scatter(
            pairs.cgt_design_r2 - pairs.cgt_design_r2_base,
            pairs.cgt_design_spearman - pairs.cgt_design_spearman_base,
            s=7,
            facecolor=PLOT_PALETTE[slot],
            edgecolor="black",
            linewidth=0.3,
            zorder=3,
        )
    axis.axhline(0.0, color="black", linewidth=0.4, zorder=2)
    axis.axvline(0.0, color="black", linewidth=0.4, zorder=2)


def against_floor(axis: plt.Axes, table: pd.DataFrame, metric: str, floor: str) -> None:
    """The model against its ridge floor, run by run, on one metric."""
    axis.plot([-1, 1], [-1, 1], color="0.35", linewidth=0.5, ls=":", zorder=2)
    for tag, _, slot in ARMS:
        arm = table[table.tag == tag].dropna(subset=[metric, floor])
        if arm.empty:
            continue
        axis.scatter(
            arm[floor],
            arm[metric],
            s=7,
            facecolor=PLOT_PALETTE[slot],
            edgecolor="black",
            linewidth=0.3,
            zorder=3,
        )


def main() -> None:
    table = pd.read_csv(osp.join(RUNS, "summary.csv"))
    table = table[~table.tag.isin(SKIP_TAGS)]
    with open(osp.join(RUNS, "scatter.json")) as handle:
        scatter = json.load(handle)
    band = {
        "r2": scatter["measured_seed_scatter_cgt_design_r2_sd"],
        "spearman": scatter["measured_seed_scatter_cgt_design_spearman_sd"],
    }
    splits = split_order(table)
    os.makedirs(IMAGES, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": BODY,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.linewidth": 0.5,
            "patch.linewidth": 0.4,
        }
    )
    figure = plt.figure(figsize=(mm_to_in(PANEL_WIDTHS_MM["full"]), mm_to_in(139.0)))
    grid = figure.add_gridspec(
        3,
        3,
        height_ratios=[1.0, 1.0, 0.82],
        left=0.085,
        right=0.982,
        top=0.918,
        bottom=0.196,
        hspace=0.80,
        wspace=0.30,
    )
    ax_r2 = figure.add_subplot(grid[0, :])
    ax_rho = figure.add_subplot(grid[1, :])
    ax_pair = figure.add_subplot(grid[2, 0])
    ax_fr2 = figure.add_subplot(grid[2, 1])
    ax_frho = figure.add_subplot(grid[2, 2])

    bars(ax_r2, table, splits, "cgt_design_r2", "ridge_design_r2", R2_FLOOR)
    style(ax_r2, "a", "", "design-mean $R^2$", -0.070)
    bars(ax_rho, table, splits, "cgt_design_spearman", "ridge_design_spearman", None)
    style(ax_rho, "b", "", "design-mean Spearman", -0.070)

    paired(ax_pair, table, band)
    style(ax_pair, "c", "$\\Delta R^2$ against titer only", "$\\Delta$ Spearman", -0.24)
    against_floor(ax_fr2, table, "cgt_design_r2", "ridge_design_r2")
    style(ax_fr2, "d", "ridge $R^2$", "CGT $R^2$", -0.24)
    ax_fr2.set_xlim(R2_FLOOR, 1.0)
    ax_fr2.set_ylim(R2_FLOOR, 1.0)
    against_floor(ax_frho, table, "cgt_design_spearman", "ridge_design_spearman")
    style(ax_frho, "e", "ridge Spearman", "CGT Spearman", -0.24)
    ax_frho.set_xlim(-0.2, 1.0)
    ax_frho.set_ylim(-0.6, 1.0)

    headings = [
        (
            ax_r2,
            "Level: design-mean $R^2$ over the pinned splits, against the ridge floor",
        ),
        (ax_rho, "Rank: design-mean Spearman, the same runs and the same floors"),
        (
            ax_pair,
            "Paired against the titer-only arm, and against the floor run by run",
        ),
    ]
    left = ax_r2.get_position().x0 - 0.072
    for axis, title in headings:
        y = axis.get_position().y1 + 0.026
        figure.text(left, y, title, fontsize=7.0, ha="left", va="bottom")
        figure.add_artist(
            Line2D([left, 0.982], [y - 0.004, y - 0.004], color="0.6", lw=0.25)
        )

    figure.legend(
        handles=[
            Line2D(
                [],
                [],
                color=PLOT_PALETTE[slot],
                lw=0,
                marker="s",
                ms=2.6,
                mec="black",
                mew=0.3,
                label=name,
            )
            for _, name, slot in ARMS
        ],
        title="Model (all panels)",
        loc="upper left",
        bbox_to_anchor=(0.085, 0.152),
        ncol=2,
        columnspacing=0.9,
        **LEGEND,
    )
    figure.legend(
        handles=[
            Line2D([], [], color="black", lw=0.9, label="ridge floor of that split"),
            Line2D([], [], color="black", lw=0.4, marker="|", ms=3, label="seed range"),
            Line2D([], [], color="0.88", lw=5, label="re-seeding alone (c)"),
            Line2D(
                [], [], color="0.35", lw=0.5, ls=":", label="model equals floor (d, e)"
            ),
        ],
        title="Reference marks",
        loc="upper left",
        bbox_to_anchor=(0.47, 0.152),
        ncol=2,
        columnspacing=0.9,
        **LEGEND,
    )

    stem = osp.join(IMAGES, "task_split_results")
    figure.savefig(f"{stem}.png", dpi=300)
    savefig_true_size_svg(figure, f"{stem}.svg")
    figure.savefig(f"{stem}.pdf")
    plt.close(figure)

    seeded = table.groupby(["split", "tag"]).seed.nunique().reset_index(name="seeds")
    multi = seeded[seeded.seeds >= MIN_SEEDS_FOR_RANGE]
    print(f"splits drawn: {len(splits)}, runs drawn: {len(table)}")
    print(
        "seed ranges drawn: "
        + (
            ", ".join(
                f"{r.split}/{r.tag} ({r.seeds} seeds)" for r in multi.itertuples()
            )
            or "none"
        )
    )
    print(
        "initialization scatter on this store: "
        f"R-squared {band['r2']:.3f}, Spearman {band['spearman']:.3f}"
    )
    print(f"{stem}.png\n{stem}.svg\n{stem}.pdf")


if __name__ == "__main__":
    main()
