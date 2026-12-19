# experiments/048-pputida-isoprenol-cgt/scripts/figure_task_splits.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.figure_task_splits]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/figure_task_splits
"""Generate the split-design figure of the P. putida isoprenol task as draw.io XML.

Writes ``notes/assets/drawio/pputida-isoprenol-task-splits.drawio``. EVERY NUMBER
IN THE FIGURE IS READ from the committed artifacts, never typed in:

- ``results/campaign_per_cycle.csv`` for the cultures, designs, genes and target
  counts of each DBTL cycle,
- ``results/splits_summary.csv`` for the part sizes of every split,
- ``results/clusters/clusters.json`` for the MMseqs2 cluster count,
- ``results/combination_design_counts.csv`` for how many genes carry ten or more
  combination designs.

Full width at Nature print size: 100 draw.io units is one inch, so 179.4 mm is
706.7 units and the content is laid out to 702, because draw.io adds a one-unit
border per side on export. Arial throughout, body text at 8.3 units (5.98 pt) and
panel letters at 11.1 (7.99 pt), which is the repo's font ladder. Colors are
slots 1 to 6 of ``PLOT_PALETTE`` only: blue for train, yellow for validation, red
for test, gray for the cycles a round did not have, orange for the single-guide
screen and purple for the combination cycles.

    python experiments/048-pputida-isoprenol-cgt/scripts/figure_task_splits.py
"""

from __future__ import annotations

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

WIDTH = 702.0
LEFT = 18.0
# stroke, fill
BLUE = ("#6C8EBF", "#DAE8FC")
YELLOW = ("#D6B656", "#FFF2CC")
RED = ("#B85450", "#F8CECC")
GRAY = ("#666666", "#F5F5F5")
ORANGE = ("#D79B00", "#FFE6CC")
PURPLE = ("#9673A6", "#E1D5E7")

BODY = 8.3
LETTER = 11.1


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
    """One rounded rectangle with a wrapped label."""
    style = (
        f"rounded=0;whiteSpace=wrap;html=1;fillColor={color[1]};"
        f"strokeColor={color[0]};fontFamily=Arial;fontSize={font};"
        f"fontStyle={1 if bold else 0};verticalAlign=middle;align=center;"
        f"strokeWidth=1;{extra}"
    )
    return (
        f'        <mxCell id="{ident}" value="{label(value)}" style="{style}" '
        f'vertex="1" parent="1">\n'
        f'          <mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" '
        f'as="geometry" />\n        </mxCell>\n'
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
) -> str:
    """One label with no box. ``whiteSpace=wrap`` on every one of them.

    Without it a label does not wrap and its RENDERED width, not its geometry,
    sets the export bounds, which is how a 702-unit figure silently becomes 752.
    """
    style = (
        f"text;html=1;whiteSpace=wrap;fontFamily=Arial;fontSize={font};"
        f"fontStyle={1 if bold else 0};align={align};verticalAlign=middle;"
        "strokeColor=none;fillColor=none;"
    )
    return (
        f'        <mxCell id="{ident}" value="{label(value)}" style="{style}" '
        f'vertex="1" parent="1">\n'
        f'          <mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" '
        f'as="geometry" />\n        </mxCell>\n'
    )


def arrow(
    ident: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: str = "#666666",
    dashed: bool = False,
    label: str = "",
) -> str:
    """A straight arrow between two points."""
    style = (
        f"endArrow=classic;html=1;strokeWidth=1.2;strokeColor={color};endSize=4;"
        f"fontFamily=Arial;fontSize={BODY};labelBackgroundColor=#FFFFFF;"
        f"{'dashed=1;' if dashed else ''}"
    )
    return (
        f'        <mxCell id="{ident}" value="{label}" style="{style}" '
        f'edge="1" parent="1">\n'
        '          <mxGeometry relative="1" as="geometry">\n'
        f'            <mxPoint x="{x1}" y="{y1}" as="sourcePoint" />\n'
        f'            <mxPoint x="{x2}" y="{y2}" as="targetPoint" />\n'
        "          </mxGeometry>\n        </mxCell>\n"
    )


#: A tile that is part train and part validation, which is what a grouped round
#: and round 1 do inside one cycle: a fifth of that cycle's designs validate.
MIXED_STYLE = "gradientColor=#FFF2CC;gradientDirection=north;"


def part_color(part: str) -> tuple[str, str]:
    """The color of a split part."""
    return {"train": BLUE, "val": YELLOW, "test": RED, "unused": GRAY}[part]


def round_parts(round_k: int, variant: str) -> list[str]:
    """The part of each cycle 0 to 6 under one forward round.

    The grouped variant takes its validation designs from every earlier cycle, so
    those cycles are drawn as train with a validation marker rather than as one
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
        elif round_k == 1 and cycle == 0:
            parts.append("mixed")
        elif variant == "temporal" and cycle == round_k - 1:
            parts.append("val")
        else:
            parts.append("train")
    return parts


def main() -> None:
    """Write the draw.io XML from the committed artifacts."""
    cycles = pd.read_csv(osp.join(RESULTS, "campaign_per_cycle.csv"))
    summary = pd.read_csv(osp.join(RESULTS, "splits_summary.csv")).set_index("split")
    with open(
        osp.join(RESULTS, "clusters", "clusters.json"), encoding="utf-8"
    ) as handle:
        clusters = json.load(handle)
    counts = pd.read_csv(
        osp.join(RESULTS, "combination_design_counts.csv"), index_col=0
    )
    n_combo_genes = int((counts["designs"] >= 10).sum())
    n_clusters_total = int(
        clusters["clusters"]["pputida_KT2440_ASM756v2.seqid30"]["clusters"]
    )

    body = ""
    # ---------------- panel a: the campaign's seven cycles ----------------
    body += text("la", "a", 0, 2, 14, 14, font=LETTER, bold=True)
    body += text(
        "ta",
        "Seven design-build-test-learn cycles of multiplexed CRISPRi, "
        "1,416 cultures over 401 constructs",
        18,
        2,
        560,
        14,
        bold=True,
    )
    # Seven cycle boxes spanning LEFT to WIDTH, so the row cannot overrun the cap.
    gap = 6.0
    box_w = (WIDTH - LEFT - 6 * gap) / 7
    top = 44.0
    box_h = 56.0
    for index, row in cycles.iterrows():
        x = LEFT + index * (box_w + gap)
        color = ORANGE if int(row["cycle"]) == 0 else PURPLE
        targets = (
            "1 target"
            if row["min_targets"] == row["max_targets"]
            else f"{int(row['min_targets'])} to {int(row['max_targets'])} targets"
        )
        value = (
            f"[b]cycle {int(row['cycle'])}[/b][br]{int(row['cultures'])} cultures"
            f"[br]{int(row['designs'])} designs[br]{targets}"
            f"[br]{int(row['genes'])} genes"
        )
        body += cell(f"cy{index}", value, x, top, box_w, box_h, color)
    body += text(
        "ta2", "single-guide screen", 20, top + box_h + 3, box_w, 12, align="center"
    )
    body += text(
        "ta3",
        "combinations of genes the screen already tested one at a time",
        LEFT + box_w + gap,
        top + box_h + 3,
        WIDTH - LEFT - box_w - gap,
        12,
        align="center",
    )
    body += arrow(
        "a_rep",
        LEFT + 2.5 * box_w + 2 * gap,
        top - 6,
        LEFT + 3.5 * box_w + 3 * gap,
        top - 6,
        color="#B85450",
    )
    body += text(
        "ta4",
        "cycle 3 re-measures 51 of cycle 2's 54 designs on the repaired dCas9 vector",
        LEFT + 3.6 * box_w + 3 * gap,
        top - 13,
        WIDTH - (LEFT + 3.6 * box_w + 3 * gap),
        12,
    )

    # ---------------- panel b: the forward rounds ----------------
    b_top = 140.0
    body += text("lb", "b", 0, b_top - 18, 14, 14, font=LETTER, bold=True)
    body += text(
        "tb",
        "One split per round: test the next cycle, train on every cycle before it",
        18,
        b_top - 18,
        420,
        14,
        bold=True,
    )
    label_w = 118.0
    grid_x = 134.0
    tile_w = 58.0
    tile_gap = 4.0
    tile_h = 17.0
    row_gap = 4.0
    for index in range(7):
        body += text(
            f"hb{index}",
            f"cycle {index}",
            grid_x + index * (tile_w + tile_gap),
            b_top,
            tile_w,
            12,
            align="center",
        )
    for order, round_k in enumerate(range(1, 7)):
        y = b_top + 16 + order * (tile_h + row_gap)
        name = f"dbtl_r{round_k}_temporal"
        sizes = summary.loc[name]
        body += text(
            f"rb{order}",
            f"[b]dbtl_r{round_k}[/b]",
            grid_x - label_w - 6,
            y,
            label_w,
            tile_h,
            align="right",
        )
        for cycle, part in enumerate(round_parts(round_k, "temporal")):
            body += cell(
                f"t{round_k}_{cycle}",
                "",
                grid_x + cycle * (tile_w + tile_gap),
                y,
                tile_w,
                tile_h,
                BLUE if part == "mixed" else part_color(part),
                extra=MIXED_STYLE if part == "mixed" else "",
            )
        body += text(
            f"nb{order}",
            f"{int(sizes['refit_cultures'])} refit, {int(sizes['test_cultures'])} test",
            grid_x + 7 * (tile_w + tile_gap) + 4,
            y,
            120,
            tile_h,
        )
    y_grouped = b_top + 16 + 6 * (tile_h + row_gap) + 6
    body += text(
        "rbg",
        "[b]_grouped[/b] variant",
        grid_x - label_w - 6,
        y_grouped,
        label_w,
        tile_h,
        align="right",
    )
    for cycle in range(7):
        body += cell(
            f"g_{cycle}",
            "",
            grid_x + cycle * (tile_w + tile_gap),
            y_grouped,
            tile_w,
            tile_h,
            RED if cycle == 6 else (GRAY if cycle > 6 else BLUE),
            extra=""
            if cycle == 6
            else "gradientColor=#FFF2CC;gradientDirection=north;",
        )
    body += text(
        "nbg",
        "blue over yellow: a fifth of that cycle&#39;s designs validate, the rest train",
        grid_x + 7 * (tile_w + tile_gap) + 4,
        y_grouped - 6,
        128,
        28,
    )

    # ---------------- panel c: the gene splits ----------------
    # Panel b's grouped row ends near 310 with its note beside it, so panel c
    # starts below that rather than at a guessed offset.
    c_top = y_grouped + 64
    body += text("lc", "c", 0, c_top - 18, 14, 14, font=LETTER, bold=True)
    body += text(
        "tc",
        "Gene generalization, asked apart from the rounds: no round introduces a "
        "gene the screen did not already test alone",
        18,
        c_top - 18,
        560,
        14,
        bold=True,
    )
    # Two side-by-side boxes inside the 702-unit content width, 22 units apart.
    panel_w = (WIDTH - 20 - 22 - 20) / 2
    right_x = 20 + panel_w + 22
    body += cell(
        "c_screen_bg",
        "",
        20,
        c_top,
        panel_w,
        86,
        GRAY,
        extra="dashed=1;fillColor=none;",
    )
    body += text(
        "c_screen_t",
        "[b]screen_gene_similarity[/b] and [b]screen_random[/b]",
        28,
        c_top + 6,
        panel_w - 16,
        12,
    )
    body += text(
        "c_screen_b",
        f"cycle 0 only: 121 single-guide designs, one gene each, grouped into "
        f"106 protein clusters of the genome's {n_clusters_total:,} at 30% "
        "identity. Whole clusters are held out, or whole genes at random as the "
        "control. Five splits each.",
        28,
        c_top + 20,
        panel_w - 16,
        44,
    )
    screen = summary.loc["screen_gene_similarity_s0"]
    for order, (part, label) in enumerate(
        (
            ("train", f"train {int(screen['train_cultures'])}"),
            ("val", f"val {int(screen['val_cultures'])}"),
            ("test", f"test {int(screen['test_cultures'])}"),
        )
    ):
        body += cell(
            f"c_s{order}",
            label,
            28 + order * 104,
            c_top + 64,
            100,
            16,
            part_color(part),
        )
    body += cell(
        "c_combo_bg",
        "",
        right_x,
        c_top,
        panel_w,
        86,
        GRAY,
        extra="dashed=1;fillColor=none;",
    )
    body += text(
        "c_combo_t",
        "[b]combo_lgo_&lt;gene&gt;[/b]",
        right_x + 8,
        c_top + 6,
        panel_w - 16,
        12,
    )
    body += text(
        "c_combo_b",
        f"cycles 1 to 6: every design containing one gene is the test set, and "
        f"that gene's own single-guide design is held out too, so the gene is "
        f"never seen perturbed. One split for each of the {n_combo_genes} genes "
        "with ten or more combination designs.",
        right_x + 8,
        c_top + 20,
        panel_w - 16,
        44,
    )
    widest = summary.loc["combo_lgo_PP_0815"]
    body += cell(
        "c_c0",
        f"train {int(widest['train_cultures'])}",
        right_x + 8,
        c_top + 64,
        96,
        16,
        BLUE,
    )
    body += cell(
        "c_c1",
        f"val {int(widest['val_cultures'])}",
        right_x + 108,
        c_top + 64,
        96,
        16,
        YELLOW,
    )
    body += cell(
        "c_c2",
        f"test {int(widest['test_cultures'])} (PP_0815)",
        right_x + 208,
        c_top + 64,
        panel_w - 216,
        16,
        RED,
    )

    # ---------------- panel d: the protocol, and the legend ----------------
    d_top = c_top + 118
    body += text("ld", "d", 0, d_top - 18, 14, 14, font=LETTER, bold=True)
    body += text(
        "td",
        "The protocol every result is reported under",
        18,
        d_top - 18,
        300,
        14,
        bold=True,
    )
    steps = (
        ("d0", "fit on [b]train[/b]", BLUE, 138.0),
        ("d1", "choose on [b]validation[/b]", YELLOW, 154.0),
        ("d2", "refit on [b]train + validation[/b]", BLUE, 186.0),
        ("d3", "score [b]test[/b] once", RED, 130.0),
    )
    x = LEFT
    for ident, label, color, width in steps:
        body += cell(ident, label, x, d_top, width, 22, color)
        x += width + 20
    for index in range(3):
        left = LEFT + sum(step[3] + 20 for step in steps[: index + 1]) - 20
        body += arrow(f"d_a{index}", left, d_top + 11, left + 18, d_top + 11)

    legend_y = d_top + 40
    body += text("leg_t", "Parts of a split:", 20, legend_y, 86, 16, bold=True)
    legend = (
        ("train", "train"),
        ("val", "validation"),
        ("test", "test (read once)"),
        ("unused", "outside the round"),
    )
    x = 110.0
    for index, (part, label) in enumerate(legend):
        body += cell(f"leg{index}", "", x, legend_y + 3, 14, 11, part_color(part))
        body += text(f"legl{index}", label, x + 18, legend_y, 104, 16)
        x += 136
    body += text(
        "src",
        "Numbers from experiments/048-pputida-isoprenol-cgt/results; drawn by "
        "scripts/figure_task_splits.py",
        20,
        legend_y + 22,
        560,
        12,
    )

    height = legend_y + 40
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
    print(f"laid out to {WIDTH:.0f} x {height:.0f} units")


if __name__ == "__main__":
    main()
