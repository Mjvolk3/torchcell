# experiments/052-ecoli-multitask-cgt/scripts/plot_query_census_052.py
# [[experiments.052-ecoli-multitask-cgt.scripts.plot_query_census_052]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/052-ecoli-multitask-cgt/scripts/plot_query_census_052
"""Figures of the experiment 052 query census, from the result files and nothing else.

Reads ``results/query_census_052.json`` and ``results/label_set_overlap_052.csv``, both
written by ``query_census_052.py``, and writes three panels at Nature print size:

(a) ``query_records_per_dataset``  records returned per block, single-gene against wild
                                  type, colored by perturbation layer, with the distinct
                                  genes of each block annotated. Full width.
(b) ``label_set_overlap``          the 9 x 9 gene-overlap matrix, counts in the cells.
(c) ``genes_by_label_sets``        genes by how many of the nine label sets hold them,
                                  stacked by layer.

Each panel is written as ``.png`` and as a true-size ``.svg`` into
``$ASSET_IMAGES_DIR/052-ecoli-multitask-cgt/``, and as a vector ``.pdf`` into
``notes-tex/multimodal/052-ecoli-multitask-cgt/figures/``. No timestamps: the names are
stable so a regenerated figure overwrites the one the document holds.

    python experiments/052-ecoli-multitask-cgt/scripts/plot_query_census_052.py
"""

from __future__ import annotations

import csv
import json
import os
import os.path as osp

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

load_dotenv()

from torchcell.utils import (  # noqa: E402
    PANEL_WIDTHS_MM,
    PLOT_PALETTE,
    PLOT_PALETTE_FILL,
    mm_to_in,
    savefig_true_size_svg,
)

EXPERIMENT = "052-ecoli-multitask-cgt"
HERE = osp.dirname(osp.abspath(__file__))
RESULTS = osp.join(HERE, "..", "results")
REPO = osp.dirname(osp.dirname(osp.dirname(osp.abspath(HERE))))
IMAGES = osp.join(os.environ["ASSET_IMAGES_DIR"], EXPERIMENT)
PDFS = osp.join(REPO, "notes-tex", "multimodal", EXPERIMENT, "figures")

#: The two perturbation layers, each taking the next palette slot: amber for the CRISPRi
#: layer, brick for the Keio deletion layer. The wild-type share of a bar is the layer's
#: light fill, which is the two-level form the repo standard reserves for a second level
#: within one series.
LAYER_LINE = {"crispri": PLOT_PALETTE[0], "keio": PLOT_PALETTE[1]}
LAYER_FILL = {"crispri": PLOT_PALETTE_FILL[0], "keio": PLOT_PALETTE_FILL[1]}
LAYER_LABEL = {"crispri": "CRISPRi, MG1655", "keio": "Keio deletion, BW25113"}


def style() -> None:
    """The repo-wide figure standard: Arial 6 pt, editable SVG text, Type 42 PDF."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 6,
            "axes.titlesize": 6,
            "axes.labelsize": 6,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.0,
            "ytick.major.size": 2.0,
            "svg.fonttype": "none",
            # Tectonic segfaults on matplotlib Type 3 figure PDFs, so every PDF this
            # script writes embeds TrueType.
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def box(axis: plt.Axes) -> None:
    """All four spines visible at 0.5 pt."""
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.5)


def save(figure: plt.Figure, name: str) -> list[str]:
    """Write the panel as png, true-size svg and vector pdf; return the paths."""
    os.makedirs(IMAGES, exist_ok=True)
    os.makedirs(PDFS, exist_ok=True)
    png = osp.join(IMAGES, f"{name}.png")
    svg = osp.join(IMAGES, f"{name}.svg")
    pdf = osp.join(PDFS, f"{name}.pdf")
    figure.savefig(png, dpi=600)
    savefig_true_size_svg(figure, svg)
    figure.savefig(pdf)
    plt.close(figure)
    return [png, svg, pdf]


def records_per_dataset(census: dict) -> plt.Figure:
    """Panel (a): records returned per block, single-gene against wild type."""
    blocks = census["datasets"]
    figure, axis = plt.subplots(
        figsize=(mm_to_in(PANEL_WIDTHS_MM["full"]), mm_to_in(66.0))
    )
    positions = range(len(blocks))
    for position, block in zip(positions, blocks):
        layer = block["layer"]
        axis.bar(
            position,
            block["single_gene_records"],
            color=LAYER_LINE[layer],
            edgecolor="black",
            linewidth=0.5,
            width=0.68,
        )
        if block["wild_type_records"]:
            axis.bar(
                position,
                block["wild_type_records"],
                bottom=block["single_gene_records"],
                color=LAYER_FILL[layer],
                edgecolor="black",
                linewidth=0.5,
                width=0.68,
            )
    top = max(block["returned"] for block in blocks)
    for position, block in zip(positions, blocks):
        # The wild-type share of a bar is 240 records of 4,024 at most, a sliver three
        # tenths of a millimeter tall, so the count is printed as well as drawn.
        lines = [
            f"{block['returned']:,}",
            f"{block['distinct_genes_resolved']:,} genes",
        ]
        if block["wild_type_records"]:
            lines.append(f"{block['wild_type_records']} wild type")
        axis.annotate(
            "\n".join(lines),
            (position, block["returned"] + top * 0.02),
            ha="center",
            va="bottom",
            fontsize=6,
            linespacing=1.3,
        )
    axis.set_xticks(list(positions))
    axis.set_xticklabels(
        [block["short_name"].replace(" ", "\n", 1) for block in blocks], fontsize=6
    )
    axis.set_ylabel("records returned")
    axis.set_ylim(0, top * 1.34)
    axis.set_xlim(-0.6, len(blocks) - 0.4)
    handles = [
        Patch(
            facecolor=LAYER_LINE[layer],
            edgecolor="black",
            linewidth=0.5,
            label=f"{LAYER_LABEL[layer]}, single gene",
        )
        for layer in ("crispri", "keio")
    ] + [
        Patch(
            facecolor=LAYER_FILL[layer],
            edgecolor="black",
            linewidth=0.5,
            label=f"{LAYER_LABEL[layer]}, wild type",
        )
        for layer in ("crispri", "keio")
    ]
    # Upper right, where the two tallest bars (Wang at index 3, Baba yield at 7) leave
    # the most room; upper left collided with the Wang annotation.
    axis.legend(handles=handles, loc="upper right", frameon=False, ncol=1)
    box(axis)
    figure.subplots_adjust(left=0.075, right=0.995, top=0.985, bottom=0.15)
    return figure


def overlap_matrix(path: str, census: dict) -> plt.Figure:
    """Panel (b): the 9 x 9 gene-overlap matrix with counts printed in the cells."""
    with open(path) as handle:
        rows = list(csv.reader(handle))
    codes = rows[0][1:]
    counts = [[int(value) for value in row[1:]] for row in rows[1:]]
    layers = [block["layer"] for block in census["datasets"]]
    figure, axis = plt.subplots(
        figsize=(mm_to_in(PANEL_WIDTHS_MM["half"]), mm_to_in(86.0))
    )
    biggest = max(max(row) for row in counts)
    # ``aspect="auto"`` lets the nine cells fill the axes box: with ``equal`` the square
    # image is fitted inside the box and the leftover becomes a blank band under the
    # rotated tick labels. The figure height below makes the cells square anyway.
    image = axis.imshow(counts, cmap="Oranges", vmin=0, vmax=biggest, aspect="auto")
    image.set_rasterized(False)
    for i, row in enumerate(counts):
        for j, value in enumerate(row):
            axis.text(
                j,
                i,
                f"{value:,}",
                ha="center",
                va="center",
                fontsize=6,
                color="black" if value < biggest * 0.6 else "white",
            )
    axis.set_xticks(range(len(codes)))
    axis.set_yticks(range(len(codes)))
    axis.set_xticklabels(codes, rotation=90, fontsize=6)
    axis.set_yticklabels(codes, fontsize=6)
    for tick, layer in zip(axis.get_xticklabels(), layers):
        tick.set_color(LAYER_LINE[layer])
    for tick, layer in zip(axis.get_yticklabels(), layers):
        tick.set_color(LAYER_LINE[layer])
    axis.set_xticks([x - 0.5 for x in range(1, len(codes))], minor=True)
    axis.set_yticks([y - 0.5 for y in range(1, len(codes))], minor=True)
    axis.grid(which="minor", color="white", linewidth=0.5)
    axis.tick_params(which="minor", length=0)
    box(axis)
    figure.subplots_adjust(left=0.215, right=0.995, top=0.995, bottom=0.200)
    return figure


def genes_by_label_sets(path: str) -> plt.Figure:
    """Panel (c): genes by number of label sets held, stacked by layer."""
    with open(path) as handle:
        rows = list(csv.DictReader(handle))
    stacks: dict[int, dict[str, int]] = {}
    for row in rows:
        held = int(row["n_label_sets"])
        stacks.setdefault(held, {"crispri": 0, "keio": 0, "both": 0})
        stacks[held][row["layers"]] += 1
    held_values = sorted(stacks)
    figure, axis = plt.subplots(
        figsize=(mm_to_in(PANEL_WIDTHS_MM["half"]), mm_to_in(55.0))
    )
    order = [
        ("crispri", LAYER_LINE["crispri"], "", "CRISPRi layer only"),
        ("keio", LAYER_LINE["keio"], "", "Keio layer only"),
        ("both", PLOT_PALETTE[2], "///", "both layers"),
    ]
    bottoms = [0] * len(held_values)
    for key, color, hatch, label in order:
        values = [stacks[held][key] for held in held_values]
        axis.bar(
            held_values,
            values,
            bottom=bottoms,
            color=color,
            edgecolor="black",
            linewidth=0.5,
            hatch=hatch,
            width=0.68,
            label=label,
        )
        bottoms = [b + v for b, v in zip(bottoms, values)]
    for held, total in zip(held_values, bottoms):
        axis.annotate(
            f"{total:,}",
            (held, total + max(bottoms) * 0.02),
            ha="center",
            va="bottom",
            fontsize=6,
        )
    axis.set_xlabel("label sets the gene is measured in, n")
    axis.set_ylabel("genes, n")
    axis.set_xticks(held_values)
    axis.set_ylim(0, max(bottoms) * 1.14)
    axis.yaxis.set_major_locator(MultipleLocator(500))
    axis.legend(loc="upper left", frameon=False)
    box(axis)
    figure.subplots_adjust(left=0.135, right=0.995, top=0.985, bottom=0.17)
    return figure


def main() -> None:
    """Write every panel."""
    style()
    census = json.load(open(osp.join(RESULTS, "query_census_052.json")))
    written: list[str] = []
    written += save(records_per_dataset(census), "query_records_per_dataset")
    written += save(
        overlap_matrix(osp.join(RESULTS, "label_set_overlap_052.csv"), census),
        "label_set_overlap",
    )
    written += save(
        genes_by_label_sets(osp.join(RESULTS, "cell_census_052.csv")),
        "genes_by_label_sets",
    )
    for path in written:
        print(f"wrote {osp.abspath(path)}")


if __name__ == "__main__":
    main()
