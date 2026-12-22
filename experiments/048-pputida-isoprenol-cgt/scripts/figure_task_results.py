# experiments/048-pputida-isoprenol-cgt/scripts/figure_task_results.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.figure_task_results]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/figure_task_results
"""The results figure of the P. putida isoprenol task, over the pinned splits.

Reads ``results/task_splits/summary.csv`` and ``results/task_splits/scatter.json``,
both written by ``summarize_task_splits.py``, and nothing else. Two panels, full
Nature width:

**a** Design-mean R-squared per split, one bar per arm, with the ridge floor of
each split drawn as a black tick across its group. R-squared leads because that is
the number the collaborators read, it is against the test part's own mean, and the
zero line is therefore the test-mean predictor: a bar below the axis does worse
than that constant. Bars are clipped at the axis floor and the true value is
printed under a clipped bar, so one badly calibrated fit cannot flatten the panel.

**b** The same runs on design-mean Spearman, same order, same floors.

A split with three or more seeds of one arm is drawn as the seed mean with the
seed range as a black error bar; a one-seed arm is drawn as the bar alone, and the
caption says which is which rather than letting a single fit look like a measured
mean.

    python experiments/048-pputida-isoprenol-cgt/scripts/figure_task_results.py
"""

from __future__ import annotations

import json
import os
import os.path as osp

import matplotlib.pyplot as plt
import pandas as pd
from dotenv import load_dotenv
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
    ("pooled", "CGT, titer only", 0),
    ("cohead", "CGT + proteome co-head", 1),
    ("cohead_w01", "CGT + co-head, weight 0.1", 2),
    ("flux", "CGT + flux readout", 3),
]
#: Runs that are not results and never enter a figure.
SKIP_TAGS = {"smoke"}
#: The y floor of panel a. A fit far below the test-mean predictor is clipped to
#: this and labeled with its value, rather than setting the scale for everything.
R2_FLOOR = -1.0
BODY = 6.0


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


def panel(
    axis: plt.Axes,
    table: pd.DataFrame,
    splits: list[str],
    metric: str,
    floor_column: str,
    label: str,
    y_floor: float | None,
) -> None:
    """One metric, one bar per arm per split, the ridge floor as a tick."""
    width = 0.8 / len(ARMS)
    for position, (tag, name, slot) in enumerate(ARMS):
        arm = table[table.tag == tag]
        centers, heights, lows, highs, clipped = [], [], [], [], []
        for index, split in enumerate(splits):
            rows = arm[arm.split == split][metric].dropna()
            if rows.empty:
                continue
            center = index + (position - (len(ARMS) - 1) / 2) * width
            value = float(rows.mean())
            centers.append(center)
            drawn = value if y_floor is None else max(value, y_floor)
            heights.append(drawn)
            if drawn != value:
                clipped.append((center, value))
            if len(rows) >= 3:
                lows.append(value - float(rows.min()))
                highs.append(float(rows.max()) - value)
            else:
                lows.append(0.0)
                highs.append(0.0)
        if not centers:
            continue
        axis.bar(
            centers,
            heights,
            width=width,
            color=PLOT_PALETTE[slot],
            edgecolor="black",
            linewidth=0.4,
            label=name,
        )
        if any(low or high for low, high in zip(lows, highs)):
            axis.errorbar(
                centers,
                [max(h, y_floor) if y_floor is not None else h for h in heights],
                yerr=[lows, highs],
                fmt="none",
                ecolor="black",
                elinewidth=0.4,
                capsize=1.0,
            )
        for center, value in clipped:
            axis.text(
                center,
                y_floor + 0.04,
                f"{value:+.2f}",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=BODY - 1.0,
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
            zorder=5,
        )
    axis.axhline(0.0, color="black", linewidth=0.4)
    axis.set_xticks(range(len(splits)))
    axis.set_xticklabels([tick_label(s) for s in splits], rotation=90, fontsize=BODY)
    axis.set_ylabel(label, fontsize=BODY)
    axis.set_xlim(-0.6, len(splits) - 0.4)
    if y_floor is not None:
        axis.set_ylim(y_floor, 1.0)
    else:
        axis.set_ylim(-0.6, 1.0)
    axis.yaxis.set_major_locator(MultipleLocator(0.2))
    axis.yaxis.set_minor_locator(MultipleLocator(0.1))
    axis.tick_params(axis="y", which="minor", length=0)
    axis.tick_params(labelsize=BODY, length=2, width=0.5)
    for spine in axis.spines.values():
        spine.set_linewidth(0.5)
        spine.set_visible(True)


def main() -> None:
    table = pd.read_csv(osp.join(RUNS, "summary.csv"))
    table = table[~table.tag.isin(SKIP_TAGS)]
    with open(osp.join(RUNS, "scatter.json")) as handle:
        scatter = json.load(handle)
    splits = split_order(table)
    os.makedirs(IMAGES, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": BODY,
            "svg.fonttype": "none",
            "axes.linewidth": 0.5,
        }
    )
    figure, axes = plt.subplots(
        2, 1, figsize=(mm_to_in(PANEL_WIDTHS_MM["full"]), mm_to_in(110.0)), sharex=True
    )
    panel(
        axes[0],
        table,
        splits,
        "cgt_design_r2",
        "ridge_design_r2",
        "Design-mean $R^2$",
        R2_FLOOR,
    )
    panel(
        axes[1],
        table,
        splits,
        "cgt_design_spearman",
        "ridge_design_spearman",
        "Design-mean Spearman",
        None,
    )
    axes[0].legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.22),
        ncol=len(ARMS) + 1,
        frameon=False,
        fontsize=BODY,
        handlelength=1.2,
    )
    for axis, letter in zip(axes, "ab"):
        axis.text(
            -0.055,
            1.0,
            letter,
            transform=axis.transAxes,
            fontsize=8.0,
            fontweight="bold",
            va="bottom",
        )
    figure.subplots_adjust(hspace=0.08, top=0.9, bottom=0.18, left=0.07, right=0.995)

    stem = osp.join(IMAGES, "task_split_results")
    figure.savefig(f"{stem}.png", dpi=600)
    savefig_true_size_svg(figure, f"{stem}.svg")
    plt.close(figure)

    seeded = table.groupby(["split", "tag"]).seed.nunique().reset_index(name="seeds")
    multi = seeded[seeded.seeds >= 3]
    print(f"splits drawn: {len(splits)}, runs drawn: {len(table)}")
    print(
        "arms with a seed range drawn: "
        + (
            ", ".join(
                f"{r.split}/{r.tag} ({r.seeds} seeds)" for r in multi.itertuples()
            )
            or "none"
        )
    )
    print(
        "initialization scatter on this store: "
        f"R-squared {scatter['measured_seed_scatter_cgt_design_r2_sd']:.3f}, "
        f"Spearman {scatter['measured_seed_scatter_cgt_design_spearman_sd']:.3f}"
    )
    print(f"figure -> {stem}.svg")


if __name__ == "__main__":
    main()
