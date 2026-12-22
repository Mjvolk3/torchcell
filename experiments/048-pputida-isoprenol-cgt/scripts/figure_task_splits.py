# experiments/048-pputida-isoprenol-cgt/scripts/figure_task_splits.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.figure_task_splits]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/figure_task_splits
"""Generate the split-design figure of the P. putida isoprenol task as draw.io XML.

Writes ``notes/assets/drawio/pputida-isoprenol-task-splits.drawio``. EVERY NUMBER
IN THE FIGURE IS READ from the committed artifacts, never typed in:

- ``results/campaign_cycle_audit.json`` for the campaign totals,
- ``results/campaign_per_cycle.csv`` for the cultures, designs, new designs,
  target counts, gene counts and no-guide control titer of each DBTL cycle,
- ``results/titer_by_cycle.csv`` for the titer distribution of each cycle,
- ``results/low_data_trial/cycle_confound_audit_design.csv`` for how well the
  cycle number alone ranks the design split,
- ``results/splits_summary.csv`` for the part sizes of every split,
- ``results/clusters/clusters.json`` and ``results/clusters/*.seqid30.tsv`` plus
  ``results/isoprenol_cgt_record_table.csv`` for the protein clusters the screen
  genes fall into,
- ``results/combination_design_counts.csv`` for the genes that carry a
  leave-gene-out fold.

THE CYCLE COLUMN IS THE FIGURE'S SPINE. Panels a and b share one column grid
whose column WIDTHS are proportional to that cycle's released cultures, so a
row's colored run is the size of that part rather than a number at the end of
the row, and cycle 0 is visibly twice any later cycle. Panel a puts the titer
distribution of each cycle directly under its column: the titer rises across the
campaign, which is why ranking designs by cycle number alone already scores the
Spearman the panel prints, and why a forward round is the honest question.

Full width at Nature print size: 100 draw.io units is one inch, so 179.4 mm is
706.7 units and the content is laid out to 702, because draw.io adds a one-unit
border per side on export. Arial throughout, body text at 8.3 units (5.98 pt),
dense tick and value labels at 7.0 (5.04 pt) and panel letters at 11.1 (7.99 pt),
which is the repo's font ladder. Colors are slots 1 to 6 of ``PLOT_PALETTE``
only: blue for train, yellow for validation, red for test, gray for the cycles a
round did not have, orange for the single-guide screen and purple for the
combination cycles.

    python experiments/048-pputida-isoprenol-cgt/scripts/figure_task_splits.py
"""

from __future__ import annotations

import collections
import json
import os
import os.path as osp
from xml.sax.saxutils import escape

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

EXPERIMENT = osp.join(os.environ["EXPERIMENT_ROOT"], "048-pputida-isoprenol-cgt")
RESULTS = osp.join(EXPERIMENT, "results")
OUT = osp.join(
    osp.dirname(os.environ["ASSET_IMAGES_DIR"]),
    "drawio",
    "pputida-isoprenol-task-splits.drawio",
)

#: The assembly whose proteins were clustered, as ``build_splits.py`` names it.
ASSEMBLY_SET = "pputida_KT2440_ASM756v2"
SEQID_THRESHOLD = 30

WIDTH = 702.0
PAD = 16.0
#: Left edge of the shared cycle grid; the gutter left of it carries the row
#: labels of panel a's table, panel a's titer axis and panel b's split names.
GRID_X = 112.0
#: The strip right of the grid that carries panel b's per-row culture counts.
NUM_W = 106.0
GRID_W = WIDTH - GRID_X - NUM_W - 6.0
COL_GAP = 4.0

# stroke, fill
BLUE = ("#6C8EBF", "#DAE8FC")
YELLOW = ("#D6B656", "#FFF2CC")
RED = ("#B85450", "#F8CECC")
GRAY = ("#666666", "#F5F5F5")
ORANGE = ("#D79B00", "#FFE6CC")
PURPLE = ("#9673A6", "#E1D5E7")

BODY = 8.3
SMALL = 7.0
LETTER = 11.1

RULE = "#CCCCCC"


def label(raw: str) -> str:
    """One label, XML-escaped, with ``[b]`` and ``[br]`` turned into HTML markup.

    ``value`` is an XML attribute that draw.io then parses as HTML, so markup has
    to survive one unescape: the file holds ``&lt;b&gt;`` and draw.io sees
    ``<b>``. Authoring the markup as ``[b]`` keeps the escaping in one place, and
    a literal angle bracket meant as TEXT is written ``&lt;gene&gt;`` in the raw
    string, which escapes to ``&amp;lt;gene&amp;gt;`` and renders as ``<gene>``.
    """
    out = escape(raw, {'"': "&quot;"})
    for placeholder, markup in (
        ("[b]", "&lt;b&gt;"),
        ("[/b]", "&lt;/b&gt;"),
        ("[br]", "&lt;br&gt;"),
    ):
        out = out.replace(placeholder, markup)
    return out


def cell(
    ident: str,
    value: str,
    x: float,
    y: float,
    w: float,
    h: float,
    color: tuple[str, str],
    *,
    font: float = BODY,
    bold: bool = False,
    extra: str = "",
) -> str:
    """One rectangle with a wrapped label."""
    style = (
        f"rounded=0;whiteSpace=wrap;html=1;fillColor={color[1]};"
        f"strokeColor={color[0]};fontFamily=Arial;fontSize={font};"
        f"fontStyle={1 if bold else 0};verticalAlign=middle;align=center;"
        f"strokeWidth=1;{extra}"
    )
    return (
        f'        <mxCell id="{ident}" value="{label(value)}" style="{style}" '
        f'vertex="1" parent="1">\n'
        f'          <mxGeometry x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" '
        f'height="{h:.2f}" as="geometry" />\n        </mxCell>\n'
    )


def band(ident: str, x: float, y: float, w: float, h: float, fill: str) -> str:
    """A fill with no stroke, used for table zebra stripes and plot panels.

    No stroke means no line for a glyph to sit on, which is what keeps the table
    rows readable under the text-clearance rule.
    """
    style = (
        f"rounded=0;html=1;fillColor={fill};strokeColor=none;pointerEvents=0;movable=0;"
    )
    return (
        f'        <mxCell id="{ident}" value="" style="{style}" vertex="1" '
        f'parent="1">\n'
        f'          <mxGeometry x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" '
        f'height="{h:.2f}" as="geometry" />\n        </mxCell>\n'
    )


def text(
    ident: str,
    value: str,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    font: float = BODY,
    bold: bool = False,
    align: str = "left",
    rotate: bool = False,
    plate: bool = False,
) -> str:
    """One label with no box. ``whiteSpace=wrap`` on every one of them.

    Without it a label does not wrap and its RENDERED width, not its geometry,
    sets the export bounds, which is how a 702-unit figure silently becomes 752.
    ``plate`` puts the label on an opaque white rectangle, which is what a label
    inside the titer axes needs so it crosses nothing.

    ``rotate`` turns the label a quarter turn for an axis title. It has to be
    ``rotation=-90`` on the vertex, NOT ``horizontal=0``: the latter only swaps
    which dimension the text wraps against, so the glyphs stay upright and a
    one-line axis title silently becomes three stacked lines. The geometry is
    given unrotated and draw.io turns it about its center.
    """
    style = (
        f"text;html=1;whiteSpace=wrap;fontFamily=Arial;fontSize={font};"
        f"fontStyle={1 if bold else 0};align={align};verticalAlign=middle;"
        f"strokeColor=none;fillColor={'#FFFFFF' if plate else 'none'};"
        f"{'rotation=-90;' if rotate else ''}"
    )
    return (
        f'        <mxCell id="{ident}" value="{label(value)}" style="{style}" '
        f'vertex="1" parent="1">\n'
        f'          <mxGeometry x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" '
        f'height="{h:.2f}" as="geometry" />\n        </mxCell>\n'
    )


def line(
    ident: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: str = "#666666",
    width: float = 0.8,
    dashed: bool = False,
    arrowhead: bool = False,
) -> str:
    """A straight segment between two points."""
    style = (
        f"endArrow={'classic' if arrowhead else 'none'};html=1;"
        f"strokeWidth={width};strokeColor={color};endSize=4;"
        f"{'dashed=1;dashPattern=3 2;' if dashed else ''}"
        "rounded=0;exitX=0;exitY=0;"
    )
    return (
        f'        <mxCell id="{ident}" value="" style="{style}" edge="1" '
        f'parent="1">\n'
        '          <mxGeometry relative="1" as="geometry">\n'
        f'            <mxPoint x="{x1:.2f}" y="{y1:.2f}" as="sourcePoint" />\n'
        f'            <mxPoint x="{x2:.2f}" y="{y2:.2f}" as="targetPoint" />\n'
        "          </mxGeometry>\n        </mxCell>\n"
    )


def part_color(part: str) -> tuple[str, str]:
    """The color of a split part."""
    return {"train": BLUE, "val": YELLOW, "test": RED, "unused": GRAY}[part]


def round_parts(round_k: int, variant: str) -> list[str]:
    """The part of each cycle 0 to 6 under one forward round.

    The grouped variant takes its validation designs from every earlier cycle, so
    those cycles are drawn as train with a validation band rather than as one
    part; the temporal variant validates on cycle k - 1 alone.

    ROUND 1 IS THE EXCEPTION AND THE FIGURE HAS TO SHOW IT: it has no earlier
    cycle to validate on, so both variants hold out a fifth of the cycle-0
    designs, and cycle 0 is part train and part validation rather than one or the
    other. It is drawn ``mixed``, like the grouped row.
    """
    parts = []
    for cycle in range(7):
        if cycle > round_k:
            parts.append("unused")
        elif cycle == round_k:
            parts.append("test")
        elif variant == "grouped" or round_k == 1:
            parts.append("mixed")
        elif cycle == round_k - 1:
            parts.append("val")
        else:
            parts.append("train")
    return parts


def screen_cluster_sizes() -> tuple[int, int, dict[int, int]]:
    """How many protein clusters the cycle-0 screen genes fall into.

    ``build_splits.py`` reads the locus tag of each cycle-0 sample from the
    served store and groups by the cluster of that tag. The committed record
    table carries the CONSTRUCT, which for a cycle-0 culture is the locus tag,
    with the non-targeting variants suffixed ``_NT1`` / ``_NT2``; stripping that
    suffix reproduces the store's locus tag, and the cluster count it gives is
    the one the splits were built with.
    """
    records = pd.read_csv(osp.join(RESULTS, "isoprenol_cgt_record_table.csv"))
    screen = records[records["is_campaign"] & (records["cycle"] == 0)]
    tags = sorted({str(c).split("_NT")[0] for c in screen["construct"].dropna()})
    table = pd.read_csv(
        osp.join(RESULTS, "clusters", f"{ASSEMBLY_SET}.seqid{SEQID_THRESHOLD}.tsv"),
        sep="\t",
        dtype=str,
    )
    cluster_of = dict(zip(table["locus_tag"], table["cluster"]))
    missing = [t for t in tags if t not in cluster_of]
    if missing:
        raise SystemExit(f"no protein cluster for {missing[:5]}")
    members = collections.Counter(cluster_of[t] for t in tags)
    sizes = collections.Counter(members.values())
    return len(tags), len(members), dict(sorted(sizes.items()))


def main() -> None:
    """Write the draw.io XML from the committed artifacts."""
    cycles = pd.read_csv(osp.join(RESULTS, "campaign_per_cycle.csv"))
    titers = pd.read_csv(osp.join(RESULTS, "titer_by_cycle.csv")).set_index("cycle")
    summary = pd.read_csv(osp.join(RESULTS, "splits_summary.csv")).set_index("split")
    counts = pd.read_csv(
        osp.join(RESULTS, "combination_design_counts.csv"), index_col=0
    )
    confound = pd.read_csv(
        osp.join(RESULTS, "low_data_trial", "cycle_confound_audit_design.csv")
    ).set_index("ranker")
    with open(
        osp.join(RESULTS, "campaign_cycle_audit.json"), encoding="utf-8"
    ) as handle:
        audit = json.load(handle)
    with open(
        osp.join(RESULTS, "clusters", "clusters.json"), encoding="utf-8"
    ) as handle:
        clusters = json.load(handle)

    n_genome_clusters = int(
        clusters["clusters"][f"{ASSEMBLY_SET}.seqid{SEQID_THRESHOLD}"]["clusters"]
    )
    n_screen_genes, n_screen_clusters, cluster_sizes = screen_cluster_sizes()
    cycle_spearman = float(confound.loc["cycle number", "test_spearman"])
    n_cultures = int(audit["campaign_cultures"])
    n_constructs = int(audit["distinct_constructs"])
    combo_genes = sorted(
        counts.index[counts["designs"] >= 10],
        key=lambda g: -int(summary.loc[f"combo_lgo_{g}", "test_cultures"]),
    )

    # The column grid both panels sit on: width proportional to the cultures.
    culture_counts = [int(v) for v in cycles["cultures"]]
    usable = GRID_W - 6 * COL_GAP
    per_culture = usable / sum(culture_counts)
    col_w = [count * per_culture for count in culture_counts]
    col_x = []
    cursor = GRID_X
    for width in col_w:
        col_x.append(cursor)
        cursor += width + COL_GAP

    body = ""

    # ---------------- panel a: the cycles, and the titer that rises ----------
    body += text("la", "a", 0, 0, 14, 13, font=LETTER, bold=True)
    body += text(
        "ta",
        f"Seven DBTL cycles of multiplexed CRISPRi: {n_cultures:,} cultures, "
        f"{n_constructs} constructs",
        PAD,
        0,
        WIDTH - PAD,
        13,
        bold=True,
    )
    bar_y = 18.0
    bar_h = 13.0
    for index, row in cycles.iterrows():
        color = ORANGE if int(row["cycle"]) == 0 else PURPLE
        body += cell(
            f"cy{index}",
            f"[b]cycle {int(row['cycle'])}[/b]",
            col_x[index],
            bar_y,
            col_w[index],
            bar_h,
            color,
        )
    body += text(
        "ta_screen",
        "single-guide screen",
        col_x[0],
        bar_y + bar_h + 1,
        col_w[0],
        11,
        align="center",
    )
    body += text(
        "ta_combo",
        "combinations of the genes the screen tested one at a time",
        col_x[1],
        bar_y + bar_h + 1,
        GRID_X + GRID_W - col_x[1],
        11,
        align="center",
    )

    table_y = bar_y + bar_h + 14.0
    row_h = 9.5
    rows = [
        ("cultures", [f"{int(v)}" for v in cycles["cultures"]]),
        ("designs", [f"{int(v)}" for v in cycles["designs"]]),
        (
            "genes per design",
            [
                "1" if lo == hi else f"{int(lo)} to {int(hi)}"
                for lo, hi in zip(cycles["min_targets"], cycles["max_targets"])
            ],
        ),
    ]
    for order, (name, values) in enumerate(rows):
        y = table_y + order * row_h
        if order % 2 == 0:
            body += band(f"az{order}", PAD, y, GRID_X + GRID_W - PAD, row_h, "#F2F2F2")
        body += text(
            f"arl{order}",
            name,
            PAD,
            y,
            GRID_X - PAD - 6,
            row_h,
            align="right",
            font=SMALL,
        )
        for index, value in enumerate(values):
            body += text(
                f"arv{order}_{index}",
                value,
                col_x[index],
                y,
                col_w[index],
                row_h,
                align="center",
                font=SMALL,
            )
    table_bottom = table_y + len(rows) * row_h

    # The one cycle whose designs are not new: cycle 3 re-measures cycle 2.
    repeated = int(summary.loc["dbtl_r3_temporal", "test_constructs_repeated"])
    repeated_of = int(summary.loc["dbtl_r3_temporal", "test_constructs"])
    body += line(
        "a_rep",
        col_x[2] + col_w[2] / 2,
        table_bottom + 7,
        col_x[3] + col_w[3] / 2,
        table_bottom + 7,
        color=RED[0],
        width=1.0,
        arrowhead=True,
    )
    # The arrow shows WHICH cycles the repeat joins; one word names it and the
    # count goes in the caption, so no sentence runs across the panel.
    body += text(
        "ta_rep", "re-measured", col_x[4], table_bottom + 2, 64, 10, font=SMALL
    )

    plot_top = table_bottom + 13.0
    plot_h = 66.0
    base_y = plot_top + plot_h
    titer_top = 900.0
    tick_step = 200.0

    def titer_y(value: float) -> float:
        return base_y - plot_h * value / titer_top

    axis_x = GRID_X - 6.0
    # All four spines, the repo's house style for a plot panel. Drawn with no
    # fill so the boxes and whiskers that follow sit on top of it.
    body += cell(
        "a_frame",
        "",
        axis_x,
        plot_top,
        GRID_X + GRID_W - axis_x,
        plot_h,
        ("#000000", "none"),
        extra="strokeWidth=0.8;",
    )
    tick = 0.0
    index = 0
    while tick <= titer_top:
        y = titer_y(tick)
        body += line(
            f"a_tk{index}", axis_x - 4, y, axis_x, y, color="#000000", width=0.8
        )
        body += text(
            f"a_tl{index}",
            f"{int(tick)}",
            axis_x - 32,
            y - 5,
            26,
            10,
            align="right",
            font=SMALL,
        )
        tick += tick_step
        index += 1
    body += text(
        "a_ylab",
        "Isoprenol titer (mg/L)",
        axis_x - 94,
        (plot_top + base_y) / 2 - 6,
        96,
        12,
        align="center",
        rotate=True,
    )

    for index, row in cycles.iterrows():
        cycle = int(row["cycle"])
        stats = titers.loc[cycle]
        color = ORANGE if cycle == 0 else PURPLE
        center = col_x[index] + col_w[index] / 2
        box_w = min(col_w[index] * 0.52, 26.0)
        q1, q3 = float(stats["25%"]), float(stats["75%"])
        body += line(
            f"a_wh{index}",
            center,
            titer_y(float(stats["min"])),
            center,
            titer_y(float(stats["max"])),
            color=color[0],
            width=0.8,
        )
        for end, tag in ((float(stats["min"]), "lo"), (float(stats["max"]), "hi")):
            body += line(
                f"a_cap{tag}{index}",
                center - box_w / 4,
                titer_y(end),
                center + box_w / 4,
                titer_y(end),
                color=color[0],
                width=0.8,
            )
        body += cell(
            f"a_box{index}",
            "",
            center - box_w / 2,
            titer_y(q3),
            box_w,
            titer_y(q1) - titer_y(q3),
            color,
        )
        body += line(
            f"a_med{index}",
            center - box_w / 2,
            titer_y(float(stats["50%"])),
            center + box_w / 2,
            titer_y(float(stats["50%"])),
            color=color[0],
            width=1.8,
        )
        body += line(
            f"a_ctl{index}",
            center - box_w / 2 - 3,
            titer_y(float(row["control_titer"])),
            center + box_w / 2 + 3,
            titer_y(float(row["control_titer"])),
            color="#333333",
            width=1.0,
            dashed=True,
        )
    for index in range(6):
        body += line(
            f"a_trend{index}",
            col_x[index] + col_w[index] / 2,
            titer_y(float(titers.loc[index, "50%"])),
            col_x[index + 1] + col_w[index + 1] / 2,
            titer_y(float(titers.loc[index + 1, "50%"])),
            color="#666666",
            width=0.6,
            dashed=True,
        )
    body += text(
        "a_conf",
        f"[b]confound:[/b] cycle number alone scores Spearman {cycle_spearman:.2f}",
        GRID_X + 4,
        plot_top + 4,
        GRID_W - 8,
        11,
        plate=True,
    )
    a_bottom = base_y + 10.0

    # ---------------- panel b: the forward rounds ----------------
    b_top = a_bottom + 12.0
    body += text("lb", "b", 0, b_top, 14, 13, font=LETTER, bold=True)
    body += text(
        "tb", "One split per forward round", PAD, b_top, WIDTH - PAD, 13, bold=True
    )
    head_y = b_top + 16.0
    for index in range(7):
        body += text(
            f"hb{index}",
            f"cycle {index}",
            col_x[index],
            head_y,
            col_w[index],
            11,
            align="center",
        )
    tile_h = 19.0
    row_pitch = 17.0
    rows_top = head_y + 12.0

    def draw_round(ident: str, name: str, parts: list[str], y: float) -> str:
        """One split's row of tiles, its name and its culture counts."""
        sizes = summary.loc[name]
        pool = int(sizes["train_cultures"]) + int(sizes["val_cultures"])
        val_fraction = int(sizes["val_cultures"]) / pool
        out = text(f"rb{ident}", name, PAD, y, GRID_X - PAD - 6, tile_h, align="right")
        for cycle, part in enumerate(parts):
            if part == "mixed":
                # One tile, its top band validation. The band is filled with no
                # stroke and the tile's own outline is redrawn over it, so it
                # reads as a divided tile rather than a second bar resting on
                # top of the first.
                out += cell(
                    f"t{ident}_{cycle}", "", col_x[cycle], y, col_w[cycle], tile_h, BLUE
                )
                out += band(
                    f"v{ident}_{cycle}",
                    col_x[cycle],
                    y,
                    col_w[cycle],
                    tile_h * val_fraction,
                    YELLOW[1],
                )
                out += line(
                    f"vd{ident}_{cycle}",
                    col_x[cycle],
                    y + tile_h * val_fraction,
                    col_x[cycle] + col_w[cycle],
                    y + tile_h * val_fraction,
                    color=YELLOW[0],
                    width=1.0,
                )
                out += cell(
                    f"o{ident}_{cycle}",
                    "",
                    col_x[cycle],
                    y,
                    col_w[cycle],
                    tile_h,
                    (BLUE[0], "none"),
                )
            else:
                out += cell(
                    f"t{ident}_{cycle}",
                    "",
                    col_x[cycle],
                    y,
                    col_w[cycle],
                    tile_h,
                    part_color(part),
                )
        out += text(
            f"nb{ident}",
            f"{int(sizes['refit_cultures']):,} refit, "
            f"{int(sizes['test_cultures'])} test",
            GRID_X + GRID_W + 6,
            y,
            NUM_W,
            tile_h,
        )
        return out

    for order, round_k in enumerate(range(1, 7)):
        body += draw_round(
            f"{round_k}t",
            f"dbtl_r{round_k}_temporal",
            round_parts(round_k, "temporal"),
            rows_top + order * row_pitch,
        )
    y_grouped = rows_top + 6 * row_pitch + 6.0
    body += draw_round("6g", "dbtl_r6_grouped", round_parts(6, "grouped"), y_grouped)
    grouped = summary.loc["dbtl_r6_grouped"]
    grouped_pct = round(
        100
        * int(grouped["val_cultures"])
        / (int(grouped["train_cultures"]) + int(grouped["val_cultures"]))
    )
    # The _grouped variant's definition is a sentence; it belongs in the
    # caption. The row itself, and its yellow band, carry the shape.
    scale_y = y_grouped + tile_h + 16.0
    scale_cultures = 200
    scale_w = scale_cultures * per_culture
    body += line(
        "b_scale",
        GRID_X,
        scale_y + 5,
        GRID_X + scale_w,
        scale_y + 5,
        color="#000000",
        width=1.2,
    )
    for tag, x in (("s0", GRID_X), ("s1", GRID_X + scale_w)):
        body += line(f"b_scale_{tag}", x, scale_y + 2, x, scale_y + 8, color="#000000")
    body += text(
        "b_scale_l", f"{scale_cultures} cultures", GRID_X + scale_w + 6, scale_y, 90, 11
    )
    b_bottom = scale_y + 12.0

    # ---------------- panel c: the two gene-generalization families ----------
    c_top = b_bottom + 14.0
    body += text("lc", "c", 0, c_top, 14, 13, font=LETTER, bold=True)
    body += text("tc", "Gene generalization", PAD, c_top, WIDTH - PAD, 13, bold=True)
    c_sub_y = c_top + 15.0
    left_w = 396.0
    right_x = PAD + left_w + 20.0
    right_w = WIDTH - right_x
    body += text(
        "tc_left",
        f"[b]combo_lgo[/b]: {len(combo_genes)} leave-gene-out folds",
        PAD,
        c_sub_y,
        left_w,
        20,
        font=SMALL,
    )
    body += text(
        "tc_right",
        "[b]screen_gene_similarity[/b]: cycle 0, held out by protein cluster",
        right_x,
        c_sub_y,
        right_w,
        20,
        font=SMALL,
    )
    c_body_y = c_sub_y + 22.0

    # Row pitch shared by the cluster histogram on the right.
    fold_pitch = 11.5
    # c left: the sixteen folds as ONE range strip. Sixteen named bars spent a
    # quarter of the sheet's height to say what three numbers say: the folds
    # differ in size, and by how much. The per-gene sizes belong in a table.
    fold_sizes = sorted(
        int(summary.loc[f"combo_lgo_{g}", "test_cultures"]) for g in combo_genes
    )
    lo, hi = fold_sizes[0], fold_sizes[-1]
    mid = fold_sizes[len(fold_sizes) // 2]
    strip_w = left_w - 10.0
    strip_h = 9.0
    body += cell("cl_bar", "", PAD, c_body_y, strip_w, strip_h, RED)
    for ident, value in (("lo", lo), ("mid", mid), ("hi", hi)):
        frac = (value - lo) / (hi - lo) if hi > lo else 0.0
        body += line(
            f"cl_t{ident}",
            PAD + frac * strip_w,
            c_body_y,
            PAD + frac * strip_w,
            c_body_y + strip_h,
            width=1.0,
        )
    body += text("cl_lo", f"{lo}", PAD, c_body_y + strip_h + 1, 40, 11, font=SMALL)
    body += text(
        "cl_mid",
        f"median {mid}",
        PAD + strip_w / 2 - 30,
        c_body_y + strip_h + 1,
        60,
        11,
        font=SMALL,
    )
    body += text(
        "cl_hi",
        f"{hi}",
        PAD + strip_w - 40,
        c_body_y + strip_h + 1,
        40,
        11,
        align="right",
        font=SMALL,
    )
    c_left_bottom = c_body_y + strip_h + 14
    body += text(
        "cx", "test cultures per fold", PAD, c_left_bottom, left_w, 11, font=SMALL
    )

    # c right: the screen split as one bar, and the clusters the genes fall in.
    screen = summary.loc["screen_gene_similarity_s0"]
    screen_total = (
        int(screen["train_cultures"])
        + int(screen["val_cultures"])
        + int(screen["test_cultures"])
    )
    stack_h = 13.0
    screen_y = c_left_bottom + 14.0
    x = PAD
    for tag, part in (("train", "train"), ("val", "val"), ("test", "test")):
        size = int(screen[f"{tag}_cultures"])
        width = left_w * size / screen_total
        body += cell(
            f"cs_{tag}",
            f"{size}",
            x,
            screen_y,
            width,
            stack_h,
            part_color(part),
            font=SMALL,
        )
        x += width
    body += text(
        "cs_note",
        f"seed 0 of five; the {int(screen['unused_cultures']):,} cultures of "
        "cycles 1 to 6 are outside",
        PAD,
        screen_y + stack_h + 2,
        left_w,
        11,
        font=SMALL,
    )
    c_left_bottom2 = screen_y + stack_h + 15.0
    clust_y = c_body_y
    body += text(
        "cc_t",
        f"[b]{n_screen_clusters}[/b] of the genome's {n_genome_clusters:,} "
        f"protein clusters hold the {n_screen_genes} screen genes",
        right_x,
        clust_y,
        right_w,
        10,
        font=SMALL,
    )
    clust_rows = clust_y + 12.0
    clust_name_w = 42.0
    clust_value_w = 20.0
    clust_bar_max = right_w - clust_name_w - clust_value_w - 10.0
    widest_size = max(cluster_sizes.values())
    for order, (size, n_clusters) in enumerate(cluster_sizes.items()):
        y = clust_rows + order * fold_pitch
        body += text(
            f"ck{order}",
            f"{size} gene" if size == 1 else f"{size} genes",
            right_x,
            y,
            clust_name_w,
            bar_h + 2,
            align="right",
            font=SMALL,
        )
        body += cell(
            f"ckb{order}",
            "",
            right_x + clust_name_w + 5,
            y + 1,
            max(clust_bar_max * n_clusters / widest_size, 1.5),
            bar_h,
            ORANGE,
        )
        body += text(
            f"ckv{order}",
            f"{n_clusters}",
            right_x + clust_name_w + 10 + clust_bar_max * n_clusters / widest_size,
            y,
            clust_value_w,
            bar_h + 2,
            font=SMALL,
        )
    body += text(
        "ck_x",
        "clusters holding that many screen genes",
        right_x + clust_name_w + 5,
        clust_rows + len(cluster_sizes) * fold_pitch + 3,
        right_w - clust_name_w - 5,
        11,
        font=SMALL,
    )
    c_bottom = (
        max(c_left_bottom2, clust_rows + len(cluster_sizes) * fold_pitch + 14) + 2
    )

    # ---------------- the legend ----------------
    # The protocol chain that used to stand here as panel d is one sentence of
    # the caption now: four boxes carrying four words each cost more sheet
    # height than they carried information.
    strip_y = c_bottom + 12.0
    legend_y = strip_y + 6.0
    body += text("leg_t", "[b]Parts of a split:[/b]", PAD, legend_y, 76, 12)
    legend = (
        ("train", "train", "box"),
        ("val", "validation", "box"),
        ("test", "test, read once", "box"),
        ("unused", "not yet measured", "box"),
    )
    x = PAD + 80.0
    for index, (part, legend_label, _kind) in enumerate(legend):
        body += cell(f"leg{index}", "", x, legend_y + 1, 13, 10, part_color(part))
        body += text(f"legl{index}", legend_label, x + 17, legend_y, 84, 12, font=SMALL)
        x += 105
    body += line(
        "leg_ctl",
        x + 1,
        legend_y + 6,
        x + 14,
        legend_y + 6,
        color="#333333",
        width=1.0,
        dashed=True,
    )
    body += text(
        "leg_ctl_l", "no-guide control titer", x + 17, legend_y, 100, 12, font=SMALL
    )
    height = legend_y + 20
    xml = (
        '<mxfile host="app.diagrams.net" agent="claude-code">\n'
        '  <diagram name="pputida-task-splits" id="pputida-task-splits">\n'
        f'    <mxGraphModel dx="1400" dy="1000" grid="0" page="1" '
        f'pageWidth="{WIDTH:.0f}" pageHeight="{height:.0f}" math="0" shadow="0">\n'
        "      <root>\n"
        '        <mxCell id="0" />\n'
        '        <mxCell id="1" parent="0" />\n'
        f"{body}"
        "      </root>\n"
        "    </mxGraphModel>\n"
        "  </diagram>\n"
        "</mxfile>\n"
    )
    os.makedirs(osp.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as handle:
        handle.write(xml)
    print(f"drawio -> {OUT}")
    print(
        f"laid out to {WIDTH:.0f} x {height:.0f} units "
        f"({WIDTH * 0.254:.1f} x {height * 0.254:.1f} mm)"
    )
    # Facts the caption states, printed so the caption quotes the script and
    # never a number typed by hand.
    print(
        "for the caption: "
        f"cycle 3 re-measures {repeated} of cycle 2's {repeated_of} designs; "
        f"the _grouped variant validates on {grouped_pct}% of the designs of "
        "each earlier cycle"
    )


if __name__ == "__main__":
    main()
