# experiments/052-ecoli-multitask-cgt/scripts/plot_cell_structure_052.py
# [[experiments.052-ecoli-multitask-cgt.scripts.plot_cell_structure_052]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/052-ecoli-multitask-cgt/scripts/plot_cell_structure_052
"""Figures of the E. coli cell structure experiment 052 hands over.

Four figures, each at Nature full width unless stated, written as PNG, as true-size
SVG beside it, and as a vector PDF in the report's ``figures/`` directory:

``string_channels``     what the six STRING channels contain: edges, covered tokens,
                        the degree distribution of each, and how much their edge sets
                        overlap.
``string_networks``     the six channels drawn over the same fixed gene layout, so a
                        channel's reach is visible rather than tabulated.
``gem_structure``       iML1515: reactions by subsystem, the two GPR distributions,
                        and how much of the gene index metabolism covers.
``embeddings_coverage`` the eight sequence embeddings, by width and by coverage.

Every headline number is read from ``results/cell_structure_052.json``; the graphs
themselves are rebuilt here because a degree distribution and a drawn network are not
summary statistics. Run the measurement first::

    PYTHONPATH=. python experiments/052-ecoli-multitask-cgt/scripts/ecoli_cell_structure_052.py
    PYTHONPATH=. python experiments/052-ecoli-multitask-cgt/scripts/plot_cell_structure_052.py
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import os.path as osp
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from dotenv import load_dotenv
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from torchcell.utils import (
    PANEL_WIDTHS_MM,
    PLOT_PALETTE,
    apply_paper_style,
    mm_to_in,
    panel_label,
    savefig_true_size_svg,
)

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

from ecoli_cell_structure_052 import (  # noqa: E402
    EMBEDDING_MODELS,
    REPORT_PATH,
    load_cell_structure,
)

load_dotenv()

ASSET_IMAGES_DIR = os.environ["ASSET_IMAGES_DIR"]
EXPERIMENT_ROOT = os.environ["EXPERIMENT_ROOT"]
IMAGE_DIR = osp.join(ASSET_IMAGES_DIR, "052-ecoli-multitask-cgt")
REPO = osp.dirname(EXPERIMENT_ROOT.rstrip("/"))
FIGURE_DIR = osp.join(
    REPO, "notes-tex", "multimodal", "052-ecoli-multitask-cgt", "figures"
)

#: Channel titles. "cooccurence" is STRING's own spelling of the column; the display
#: name is the English one.
CHANNEL_TITLES = {
    "coexpression": "Co-expression",
    "cooccurence": "Co-occurrence",
    "database": "Database",
    "experimental": "Experimental",
    "fusion": "Fusion",
    "neighborhood": "Neighborhood",
}
CHANNEL_SHORT = {
    "coexpression": "co-expr.",
    "cooccurence": "co-occ.",
    "database": "database",
    "experimental": "exper.",
    "fusion": "fusion",
    "neighborhood": "neighb.",
}

#: How many edges of each channel the network figure draws: its highest-scoring ones,
#: ties broken by locus tag. The measured graphs keep every nonzero score, and a panel
#: of 186,838 chords over 4,290 nodes is a solid disc rather than a network, so the ink
#: is capped. The cap is the same in every panel, which is what makes the six
#: comparable: equal ink, and the difference is where the chords go. A score floor
#: cannot do that job here: at a floor of 700 the panels hold 1,021 to 10,387 edges,
#: and at 900 three of the six channels have no edge at all.
DRAWN_EDGES = 1500

#: Subsystems the GEM panel names. Forty subsystems do not fit a panel; the top of the
#: ranking plus the stated remainder does.
TOP_SUBSYSTEMS = 20

FS_TITLE = 6.0
FS_SMALL = 5.0


def style() -> None:
    """Repo figure standard, plus Type 42 fonts so Tectonic can embed the PDF."""
    apply_paper_style()
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})


def box(ax: plt.Axes) -> None:
    """All four spines visible at 0.5 pt."""
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.5)


def unit_axis(ax: plt.Axes) -> None:
    """A 0 to 1 axis with a gridline every 0.1, labelled every 0.2."""
    ax.set_ylim(0.0, 1.0)
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_minor_locator(MultipleLocator(0.1))
    ax.tick_params(axis="y", which="minor", length=0.0)
    ax.grid(axis="y", which="both", linewidth=0.3, color="#CCCCCC", zorder=0)
    ax.set_axisbelow(True)


def save(fig: plt.Figure, stem: str) -> list[str]:
    """Write the PNG, the true-size SVG and the report's vector PDF."""
    os.makedirs(IMAGE_DIR, exist_ok=True)
    os.makedirs(FIGURE_DIR, exist_ok=True)
    png = osp.join(IMAGE_DIR, f"{stem}.png")
    svg = osp.join(IMAGE_DIR, f"{stem}.svg")
    pdf = osp.join(FIGURE_DIR, f"{stem}.pdf")
    fig.savefig(png, dpi=400)
    savefig_true_size_svg(fig, svg)
    fig.savefig(pdf)
    plt.close(fig)
    return [png, svg, pdf]


def ccdf(degrees: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Degrees and the fraction of nodes whose degree is at least each value."""
    values = np.sort(np.asarray(degrees))
    unique = np.unique(values)
    tail = np.asarray(
        [float((values >= value).sum()) / len(values) for value in unique]
    )
    return unique, tail


def string_channels(report: dict, structure) -> list[str]:
    """Figure a: what each STRING channel contains, and how much the six overlap."""
    channels = report["string"]["channels"]
    names = [channel["name"] for channel in channels]
    keys = [channel["channel"] for channel in channels]
    tokens = report["genome"]["protein_coding_tokens"]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(mm_to_in(PANEL_WIDTHS_MM["full"]), mm_to_in(112.0)),
        constrained_layout=True,
    )
    positions = np.arange(len(channels))
    labels = [CHANNEL_TITLES[key] for key in keys]
    colors = [PLOT_PALETTE[index] for index in range(len(channels))]

    ax = axes[0][0]
    edges = [channel["edges"] for channel in channels]
    ax.bar(positions, edges, color=colors, edgecolor="black", linewidth=0.5, zorder=3)
    for position, value in zip(positions, edges, strict=True):
        ax.text(
            position,
            value * 1.07,
            f"{value:,}",
            ha="center",
            va="bottom",
            fontsize=FS_SMALL,
            rotation=90,
        )
    ax.set_yscale("log")
    ax.set_ylim(1e3, 1.1e6)
    ax.set_ylabel("Edges, n")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_title(
        f"Edges per channel, every nonzero score "
        f"(union {report['string']['union_edges']:,})",
        fontsize=FS_TITLE,
        pad=2.0,
    )
    ax.grid(axis="y", which="major", linewidth=0.3, color="#CCCCCC", zorder=0)
    ax.set_axisbelow(True)
    box(ax)
    panel_label(ax, "a")

    ax = axes[0][1]
    covered = [channel["nodes"] / tokens for channel in channels]
    ax.bar(positions, covered, color=colors, edgecolor="black", linewidth=0.5, zorder=3)
    for position, channel in zip(positions, channels, strict=True):
        ax.text(
            position,
            channel["nodes"] / tokens - 0.025,
            f"{channel['nodes']:,}",
            ha="center",
            va="top",
            fontsize=FS_SMALL,
            rotation=90,
            color="white",
        )
    ax.axhline(
        report["string"]["union_nodes"] / tokens,
        color="black",
        linewidth=0.5,
        linestyle=(0, (3, 2)),
        zorder=4,
    )
    ax.text(
        2.5,
        report["string"]["union_nodes"] / tokens - 0.018,
        f"union of the six, {report['string']['union_nodes']:,}",
        ha="center",
        va="top",
        fontsize=FS_SMALL,
    )
    ax.set_ylabel(f"Covered share of the {tokens:,} gene tokens")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_title("Gene tokens carrying at least one edge", fontsize=FS_TITLE, pad=2.0)
    unit_axis(ax)
    box(ax)
    panel_label(ax, "b")

    ax = axes[1][0]
    for index, name in enumerate(names):
        degrees = [int(d) for _, d in structure.channel_graphs[name].degree()]
        x, y = ccdf(degrees)
        ax.plot(
            x,
            y,
            color=PLOT_PALETTE[index],
            linewidth=0.7,
            label=CHANNEL_TITLES[keys[index]],
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Degree $k$, over the tokens the channel connects")
    ax.set_ylabel("$P(K \\geq k)$")
    ax.set_title("Degree distribution per channel", fontsize=FS_TITLE, pad=2.0)
    ax.legend(loc="lower left", ncol=2, handlelength=1.4, borderpad=0.4)
    ax.grid(which="major", linewidth=0.3, color="#DDDDDD")
    ax.set_axisbelow(True)
    box(ax)
    panel_label(ax, "c")

    ax = axes[1][1]
    jaccard = report["string"]["edge_jaccard"]
    matrix = np.asarray([[jaccard[row][column] for column in names] for row in names])
    cmap = LinearSegmentedColormap.from_list(
        "tc_blue", ["#FFFFFF", PLOT_PALETTE[4], PLOT_PALETTE[10]]
    )
    image = ax.imshow(matrix, cmap=cmap, vmin=0.0, vmax=0.6)
    for row in range(len(names)):
        for column in range(len(names)):
            value = matrix[row][column]
            ax.text(
                column,
                row,
                "1" if row == column else f"{value:.2f}".lstrip("0"),
                ha="center",
                va="center",
                fontsize=FS_SMALL,
                color="white" if value > 0.35 else "black",
            )
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels([CHANNEL_SHORT[key] for key in keys], rotation=30, ha="right")
    ax.set_yticklabels([CHANNEL_SHORT[key] for key in keys])
    ax.set_title("Jaccard of the channels' edge sets", fontsize=FS_TITLE, pad=2.0)
    bar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.02)
    bar.outline.set_linewidth(0.5)
    bar.ax.tick_params(width=0.5, length=2.0)
    box(ax)
    panel_label(ax, "d")

    return save(fig, "string_channels")


def string_networks(report: dict, structure) -> list[str]:
    """Figure b: the six channels over one fixed layout of the gene tokens."""
    genes = structure.gene_ids
    positions = {
        gene: (
            math.cos(math.pi / 2.0 - 2.0 * math.pi * index / len(genes)),
            math.sin(math.pi / 2.0 - 2.0 * math.pi * index / len(genes)),
        )
        for index, gene in enumerate(genes)
    }
    metabolic = {gene.id for gene in structure.gem.model.genes} & set(genes)
    node_colors = [
        PLOT_PALETTE[4] if gene in metabolic else "#FFFFFF" for gene in genes
    ]
    channels = report["string"]["channels"]

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(mm_to_in(PANEL_WIDTHS_MM["full"]), mm_to_in(132.0)),
        constrained_layout=True,
    )
    for index, channel in enumerate(channels):
        ax = axes.flat[index]
        whole = structure.channel_graphs[channel["name"]]
        # Ties at the cutting score are broken by the hash of the pair, not by locus
        # tag. STRING scores are coarse integers and the neighborhood channel has
        # thousands of edges at one score, so a locus-tag tiebreak draws every tie from
        # the b0001 end of the chromosome and prints a star of chords at twelve
        # o'clock that is an artifact of the sort. The hash is deterministic, so the
        # panel still reproduces exactly.
        ranked = sorted(
            whole.edges(data=True),
            key=lambda edge: (
                -int(edge[2]["weight"]),
                hashlib.md5(
                    f"{min(edge[0], edge[1])}|{max(edge[0], edge[1])}".encode()
                ).hexdigest(),
            ),
        )[:DRAWN_EDGES]
        drawn = nx.Graph(ranked)
        floor = int(ranked[-1][2]["weight"])
        color = PLOT_PALETTE[index]
        span = max(1000 - floor, 1)
        alphas = [
            0.22 + 0.5 * min((float(data["weight"]) - floor) / span, 1.0)
            for _, _, data in drawn.edges(data=True)
        ]
        edges = nx.draw_networkx_edges(
            drawn,
            positions,
            ax=ax,
            edge_color=[to_rgba(color, alpha) for alpha in alphas],
            width=0.2,
        )
        # The chords are the heavy part of the vector file; the text is not. Only the
        # edges are rasterized, so a 10,000-chord panel stays a small PDF with live
        # type.
        if isinstance(edges, list):
            for artist in edges:
                artist.set_rasterized(True)
        elif edges is not None:
            edges.set_rasterized(True)
        ax.scatter(
            [positions[gene][0] for gene in genes],
            [positions[gene][1] for gene in genes],
            s=0.55,
            c=node_colors,
            edgecolors="#333333",
            linewidths=0.08,
            zorder=3,
            rasterized=True,
        )
        # How many drawn chords join genes that sit within five loci of each other.
        # On this layout such a chord has no visible length, so the neighborhood
        # channel reads as an empty disc with a dark rim, and the number is what says
        # the panel is full rather than empty.
        order = {gene: position for position, gene in enumerate(genes)}
        spans = [
            min(abs(order[u] - order[v]), len(genes) - abs(order[u] - order[v]))
            for u, v, _ in ranked
        ]
        near = sum(1 for span in spans if span <= 5) / len(spans)
        ax.set_title(
            f"{CHANNEL_TITLES[channel['channel']]}\ntop {DRAWN_EDGES:,} of "
            f"{channel['edges']:,}, score $\\geq$ {floor}, {near:.0%} within 5 loci",
            fontsize=FS_TITLE,
            pad=2.0,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(-1.15, 1.15)
        ax.set_ylim(-1.15, 1.15)
        ax.set_aspect("equal")
        box(ax)
        panel_label(ax, "abcdef"[index], x=0.0)

    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=2.4,
            markerfacecolor=PLOT_PALETTE[4],
            markeredgecolor="#333333",
            markeredgewidth=0.2,
            label=(
                f"catalyzes an iML1515 reaction "
                f"({len(metabolic):,} of {len(genes):,} tokens)"
            ),
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=2.4,
            markerfacecolor="#FFFFFF",
            markeredgecolor="#333333",
            markeredgewidth=0.2,
            label="no reaction in iML1515",
        ),
        Line2D(
            [],
            [],
            color="#555555",
            linewidth=0.5,
            label=(
                f"one of the {DRAWN_EDGES:,} highest-scoring edges of the channel; "
                f"tokens sit on the circle in locus-tag order"
            ),
        ),
    ]
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=3,
        frameon=True,
        fontsize=FS_SMALL,
        handletextpad=0.5,
    )
    return save(fig, "string_networks")


def gem_structure(report: dict, structure) -> list[str]:
    """Figure c: iML1515 by subsystem, by GPR, and against the gene index."""
    gem = report["gem"]
    tokens = report["genome"]["protein_coding_tokens"]
    fig = plt.figure(
        figsize=(mm_to_in(PANEL_WIDTHS_MM["full"]), mm_to_in(118.0)),
        constrained_layout=True,
    )
    grid = fig.add_gridspec(2, 3, width_ratios=[1.35, 1.0, 1.0])

    ax = fig.add_subplot(grid[:, 0])
    ranked = list(gem["reactions_per_subsystem"].items())[:TOP_SUBSYSTEMS]
    rest = sum(
        count
        for _, count in list(gem["reactions_per_subsystem"].items())[TOP_SUBSYSTEMS:]
    )
    rows = np.arange(len(ranked))
    ax.barh(
        rows,
        [count for _, count in ranked],
        color=PLOT_PALETTE[0],
        edgecolor="black",
        linewidth=0.5,
        zorder=3,
    )
    for row, (_, count) in enumerate(ranked):
        ax.text(count + 4, row, f"{count}", va="center", fontsize=FS_SMALL)
    ax.set_yticks(rows)
    ax.set_yticklabels([name for name, _ in ranked])
    ax.invert_yaxis()
    ax.set_xlabel("Reactions, n")
    ax.set_xlim(0, max(count for _, count in ranked) * 1.16)
    ax.text(
        max(count for _, count in ranked) * 1.1,
        len(ranked) - 2.0,
        f"{rest:,} reactions in the\nother {gem['subsystems'] - TOP_SUBSYSTEMS} subsystems",
        ha="right",
        va="center",
        fontsize=FS_SMALL,
    )
    ax.set_title(
        f"Reactions by subsystem, top {TOP_SUBSYSTEMS} of {gem['subsystems']}",
        fontsize=FS_TITLE,
        pad=2.0,
    )
    ax.grid(axis="x", linewidth=0.3, color="#CCCCCC", zorder=0)
    ax.set_axisbelow(True)
    box(ax)
    panel_label(ax, "a")

    genes_per_reaction = [
        len({gene.id for gene in reaction.genes})
        for reaction in structure.gem.model.reactions
        if reaction.genes
    ]
    reactions_per_gene: dict[str, int] = {}
    for reaction in structure.gem.model.reactions:
        for gene in reaction.genes:
            reactions_per_gene[gene.id] = reactions_per_gene.get(gene.id, 0) + 1

    ax = fig.add_subplot(grid[0, 1])
    ax.hist(
        genes_per_reaction,
        bins=np.arange(0.5, max(genes_per_reaction) + 1.5, 1.0),
        color=PLOT_PALETTE[1],
        edgecolor="black",
        linewidth=0.4,
        zorder=3,
    )
    ax.set_yscale("log")
    ax.set_ylabel("Reactions, n")
    ax.set_title(
        f"{gem['reactions_with_gpr']:,} reactions with a GPR, median "
        f"{gem['genes_per_reaction']['median']:.0f}",
        fontsize=FS_TITLE,
        pad=2.0,
    )
    ax.set_xlabel(f"Genes in the GPR (max {gem['genes_per_reaction']['max']:.0f})")
    ax.grid(axis="y", linewidth=0.3, color="#CCCCCC", zorder=0)
    ax.set_axisbelow(True)
    box(ax)
    panel_label(ax, "b")

    ax = fig.add_subplot(grid[1, 1])
    values = list(reactions_per_gene.values())
    ax.hist(
        values,
        bins=np.logspace(0, math.log10(max(values)) + 0.05, 24),
        color=PLOT_PALETTE[2],
        edgecolor="black",
        linewidth=0.4,
        zorder=3,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(f"Reactions per gene (max {gem['reactions_per_gene']['max']:.0f})")
    ax.set_ylabel("Genes, n")
    ax.set_title(
        f"{gem['genes']:,} GPR genes, median {gem['reactions_per_gene']['median']:.0f}",
        fontsize=FS_TITLE,
        pad=2.0,
    )
    ax.grid(which="major", linewidth=0.3, color="#CCCCCC", zorder=0)
    ax.set_axisbelow(True)
    box(ax)
    panel_label(ax, "c")

    ax = fig.add_subplot(grid[:, 2])
    shares = [
        (
            "iML1515 GPR genes\nthat are gene tokens",
            gem["genes_that_are_tokens"] / gem["genes"],
            f"{gem['genes_that_are_tokens']:,}/{gem['genes']:,}",
        ),
        (
            "Gene tokens with\na GPR in iML1515",
            gem["genes_that_are_tokens"] / tokens,
            f"{gem['genes_that_are_tokens']:,}/{tokens:,}",
        ),
        (
            "STRING-union nodes\nthat are metabolic",
            gem["string_union_nodes_metabolic"] / report["string"]["union_nodes"],
            f"{gem['string_union_nodes_metabolic']:,}/"
            f"{report['string']['union_nodes']:,}",
        ),
        (
            "iML1515 reactions\nwith a GPR",
            gem["reactions_with_gpr"] / gem["reactions"],
            f"{gem['reactions_with_gpr']:,}/{gem['reactions']:,}",
        ),
    ]
    rows = np.arange(len(shares))
    ax.barh(
        rows,
        [share for _, share, _ in shares],
        color=[PLOT_PALETTE[index] for index in range(len(shares))],
        edgecolor="black",
        linewidth=0.5,
        zorder=3,
    )
    for row, (_, share, note) in enumerate(shares):
        inside = share >= 0.55
        ax.text(
            share - 0.015 if inside else share + 0.015,
            row,
            f"{share:.3f} ({note})",
            va="center",
            ha="right" if inside else "left",
            fontsize=FS_SMALL,
            color="white" if inside else "black",
        )
    ax.set_yticks(rows)
    ax.set_yticklabels([label for label, _, _ in shares])
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.0)
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.xaxis.set_minor_locator(MultipleLocator(0.1))
    ax.tick_params(axis="x", which="minor", length=0.0)
    ax.grid(axis="x", which="both", linewidth=0.3, color="#CCCCCC", zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("Share")
    ax.set_title("How far metabolism reaches", fontsize=FS_TITLE, pad=2.0)
    box(ax)
    panel_label(ax, "d")

    return save(fig, "gem_structure")


def embeddings_coverage(report: dict) -> list[str]:
    """Figure d: the eight embeddings, by width and by coverage of the gene index."""
    embeddings = sorted(report["embeddings"], key=lambda e: -e["dimension"])
    tokens = report["genome"]["protein_coding_tokens"]
    names = [e["name"] for e in embeddings]
    positions = np.arange(len(embeddings))
    colors = [PLOT_PALETTE[index] for index in range(len(embeddings))]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(mm_to_in(PANEL_WIDTHS_MM["full"]), mm_to_in(56.0)),
        constrained_layout=True,
    )
    ax = axes[0]
    widths = [e["dimension"] for e in embeddings]
    ax.bar(positions, widths, color=colors, edgecolor="black", linewidth=0.5, zorder=3)
    for position, width in zip(positions, widths, strict=True):
        ax.text(
            position,
            width * 1.05,
            f"{width:,}",
            ha="center",
            va="bottom",
            fontsize=FS_SMALL,
        )
    ax.set_yscale("log")
    ax.set_ylim(32, 8000)
    ax.set_ylabel("Feature width")
    ax.set_xticks(positions)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_title(
        "Width of each embedding written by experiment 050", fontsize=FS_TITLE, pad=2.0
    )
    ax.grid(axis="y", linewidth=0.3, color="#CCCCCC", zorder=0)
    ax.set_axisbelow(True)
    box(ax)
    panel_label(ax, "a")

    ax = axes[1]
    coverage = [e["coverage"] for e in embeddings]
    ax.bar(
        positions, coverage, color=colors, edgecolor="black", linewidth=0.5, zorder=3
    )
    for position, embedding in zip(positions, embeddings, strict=True):
        ax.text(
            position,
            embedding["coverage"] - 0.04,
            f"{embedding['tokens_covered']:,}",
            ha="center",
            va="top",
            fontsize=FS_SMALL,
            rotation=90,
            color="white",
        )
    ax.set_ylabel(f"Covered share of the {tokens:,} gene tokens")
    ax.set_xticks(positions)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_title(
        "Coverage of the gene index, measured per file", fontsize=FS_TITLE, pad=2.0
    )
    unit_axis(ax)
    box(ax)
    panel_label(ax, "b")

    return save(fig, "embeddings_coverage")


def main() -> None:
    """Build every figure from the measured record and the rebuilt graphs."""
    with open(REPORT_PATH) as handle:
        report = json.load(handle)
    missing = [
        name
        for name in EMBEDDING_MODELS
        if name not in {embedding["name"] for embedding in report["embeddings"]}
    ]
    if missing:
        raise ValueError(f"{REPORT_PATH} does not measure {', '.join(missing)}")
    style()
    structure = load_cell_structure()
    written = []
    written += string_channels(report, structure)
    written += string_networks(report, structure)
    written += gem_structure(report, structure)
    written += embeddings_coverage(report)
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
