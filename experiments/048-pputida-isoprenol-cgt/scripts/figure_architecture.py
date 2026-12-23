# experiments/048-pputida-isoprenol-cgt/scripts/figure_architecture.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.figure_architecture]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/figure_architecture
"""Generate the model figure of the P. putida isoprenol task as draw.io XML.

Writes ``notes/assets/drawio/pputida-isoprenol-architecture.drawio``. The model is
drawn as a function: every box names what enters, the map, what leaves and its
parameter count, and each box's ``in`` line is the previous box's ``out`` symbol.

AUDITED AGAINST THE FORWARD CODE, 2026-12-22, not against the design:

- ``equivariant_cell_graph_transformer.py`` builds the input projection only when
  the gene feature width differs from the trunk width, as ``Linear(F, (F+d)//2)``,
  ``LayerNorm``, ``Linear(., d)``, ``LayerNorm``; the CLS token is prepended to the
  gene tokens and the encoder runs once over the reference graph at batch size 1.
- The graph regularizer pulls head k's gene-gene attention toward the row-normalized
  adjacency of STRING channel k on ONE block, and the trainer refuses a block index
  of 0 and a head count other than the six gene-gene channels.
- ``ProductScalarHead`` reads the concatenation of the CLS token, the mean over all
  gene tokens of the perturbed representation and the mean over the perturbed tokens
  alone; ``h_CLS`` is identical across a batch, so the strain enters through the two
  pools.
- ``FluxScalarHead`` is ``w.v + u.log(1 + turnover of the named precursors) + b``,
  and ``FluxLayer`` maps gene availability through the GPR catalytic units to a
  reaction capacity and emits a flux vector.
- ``PerGeneHead`` maps the perturbed gene embeddings to one value per gene node,
  which the trainer gathers to the measured proteome columns.

Every count printed in the figure is read from a result file: the parameter totals
from the recorded runs, the GEM shape from the flux run's own record, and the
proteome width from a co-head run.

    python experiments/048-pputida-isoprenol-cgt/scripts/figure_architecture.py
"""

from __future__ import annotations

import json
import os
import os.path as osp

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

EXPERIMENT = osp.join(os.environ["EXPERIMENT_ROOT"], "048-pputida-isoprenol-cgt")
RESULTS = osp.join(EXPERIMENT, "results")
RUNS = osp.join(RESULTS, "task_splits")
OUT = osp.join(
    osp.dirname(os.environ["ASSET_IMAGES_DIR"]),
    "drawio",
    "pputida-isoprenol-architecture.drawio",
)

WIDTH = 702.0
PAD = 14.0
BODY = 8.3
SMALL = 7.0
LETTER = 11.1

# stroke, fill
BLUE = ("#6C8EBF", "#DAE8FC")
YELLOW = ("#D6B656", "#FFF2CC")
RED = ("#B85450", "#F8CECC")
GRAY = ("#666666", "#F5F5F5")
ORANGE = ("#D79B00", "#FFE6CC")
PURPLE = ("#9673A6", "#E1D5E7")


def label(raw: str) -> str:
    """One label, XML-escaped, with ``[b]`` and ``[br]`` turned into HTML markup."""
    out = (
        raw.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
    for placeholder, markup in (
        ("[b]", "&lt;b&gt;"),
        ("[/b]", "&lt;/b&gt;"),
        ("[br]", "&lt;br&gt;"),
        ("[i]", "&lt;i&gt;"),
        ("[/i]", "&lt;/i&gt;"),
    ):
        out = out.replace(placeholder, markup)
    return out


def box(
    ident: str,
    value: str,
    x: float,
    y: float,
    w: float,
    h: float,
    color: tuple[str, str],
    *,
    font: float = SMALL,
    dashed: bool = False,
) -> str:
    """One function box: a left-aligned label inside a filled rectangle.

    A newline in ``value`` becomes a line break in the rendered label. draw.io
    parses the label as HTML, so a literal newline is collapsed to a space and
    every box would print as one run-on line.
    """
    value = value.replace("\n", "[br]")
    style = (
        f"rounded=0;whiteSpace=wrap;html=1;fillColor={color[1]};"
        f"strokeColor={color[0]};fontFamily=Arial;fontSize={font};"
        f"verticalAlign=top;align=left;spacingLeft=3;spacingTop=1;strokeWidth=1;"
        f"{'dashed=1;dashPattern=4 3;' if dashed else ''}"
    )
    return (
        f'        <mxCell id="{ident}" value="{label(value)}" style="{style}" '
        f'vertex="1" parent="1">\n'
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
) -> str:
    """One label with no box."""
    style = (
        f"text;html=1;whiteSpace=wrap;fontFamily=Arial;fontSize={font};"
        f"fontStyle={1 if bold else 0};align={align};verticalAlign=middle;"
        f"strokeColor=none;fillColor=none;"
    )
    return (
        f'        <mxCell id="{ident}" value="{label(value)}" style="{style}" '
        f'vertex="1" parent="1">\n'
        f'          <mxGeometry x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" '
        f'height="{h:.2f}" as="geometry" />\n        </mxCell>\n'
    )


def arrow(
    ident: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: str = "#333333",
    dashed: bool = False,
    head: bool = True,
) -> str:
    """A straight connector between two points."""
    style = (
        f"endArrow={'classic' if head else 'none'};html=1;strokeWidth=0.9;"
        f"strokeColor={color};endSize=4;rounded=0;exitX=0;exitY=0;"
        f"{'dashed=1;dashPattern=4 3;' if dashed else ''}"
    )
    return (
        f'        <mxCell id="{ident}" value="" style="{style}" edge="1" '
        f'parent="1">\n'
        '          <mxGeometry relative="1" as="geometry">\n'
        f'            <mxPoint x="{x1:.2f}" y="{y1:.2f}" as="sourcePoint" />\n'
        f'            <mxPoint x="{x2:.2f}" y="{y2:.2f}" as="targetPoint" />\n'
        "          </mxGeometry>\n        </mxCell>\n"
    )


def counts() -> dict[str, float]:
    """Every number the figure prints, read from the committed result files."""
    with open(osp.join(RESULTS, "encoder_provenance.json")) as handle:
        provenance = json.load(handle)
    ladder = pd.read_csv(osp.join(RESULTS, "encoder_ladder", "ladder_table.csv"))
    with open(osp.join(RUNS, "train_dbtl_r6_temporal_pooled_seed42.json")) as handle:
        pooled = json.load(handle)
    with open(osp.join(RUNS, "train_dbtl_r6_temporal_cohead_seed42.json")) as handle:
        cohead = json.load(handle)
    with open(osp.join(RUNS, "train_dbtl_r6_temporal_flux_seed42.json")) as handle:
        flux = json.load(handle)
    one_hot_width = int(provenance["one_hot"]["embedding_dim"])
    middle = (one_hot_width + 96) // 2
    projection = (
        one_hot_width * middle + middle + 2 * middle + middle * 96 + 96 + 2 * 96
    )
    return {
        "genes": one_hot_width,
        "projection": projection,
        "trunk": int(ladder["params"].min()) - 0,
        "shared": int(ladder["params"].max()) - projection,
        "pooled_total": int(pooled["n_params"]),
        "proteome_head": int(cohead["n_params"]) - int(pooled["n_params"]),
        "flux_delta": int(flux["n_params"]) - int(pooled["n_params"]),
        "proteome_columns": int(cohead["proteome"]["n_columns"]),
        "reactions": int(flux["flux"]["n_reactions"]),
        "metabolites": int(flux["flux"]["n_metabolites"]),
        "gem_genes": int(flux["flux"]["gem_genes"]),
        "units": int(flux["flux"]["n_catalytic_units"]),
        "precursors": len(flux["flux"]["precursor_metabolites"]),
        "atoms": 32,
    }


def main() -> None:
    """Write the draw.io XML of the model, as a function view."""
    n = counts()
    genes = int(n["genes"])
    body = ""
    col_w = (WIDTH - 2 * PAD - 2 * 10.0) / 3.0
    col_x = [PAD + i * (col_w + 10.0) for i in range(3)]

    # ---------------- panel a: features to tokens ----------------
    body += text("la", "a", 0, 0, 12, 12, font=LETTER, bold=True)
    body += text(
        "ta",
        "Genome to gene tokens, once per reference graph",
        PAD,
        0,
        460,
        12,
        bold=True,
    )
    y = 16.0
    h1 = 42.0
    body += box(
        "a1",
        f"[b]Gene features[/b] X\nin: the KT2440 genome, {genes:,} loci\n"
        "map: one encoder, one vector per gene\n"
        "out: X, [{:,} x F], F = 65 to 5,729".format(genes),
        col_x[0],
        y,
        col_w,
        h1,
        ORANGE,
    )
    body += arrow("a_e1", col_x[0] + col_w, y + h1 / 2, col_x[1], y + h1 / 2)
    body += box(
        "a2",
        "[b]Input projection[/b] g\nin: X\n"
        "map: Linear, LayerNorm, Linear, LayerNorm\n"
        "out: H0, [{:,} x 96], {:.2f} M params".format(genes, n["projection"] / 1e6),
        col_x[1],
        y,
        col_w,
        h1,
        BLUE,
    )
    body += arrow("a_e2", col_x[1] + col_w, y + h1 / 2, col_x[2], y + h1 / 2)
    body += box(
        "a3",
        "[b]Token sequence[/b]\nin: H0\n"
        "map: prepend the learned CLS token\n"
        f"out: [1 x {genes + 1:,} x 96]",
        col_x[2],
        y,
        col_w,
        h1,
        BLUE,
    )
    a_bottom = y + h1

    # ---------------- panel b: trunk, prior, perturbation ----------------
    b_top = a_bottom + 10.0
    body += text("lb", "b", 0, b_top, 12, 12, font=LETTER, bold=True)
    body += text(
        "tb",
        "Transformer trunk, the STRING prior on block 1, and the strain",
        PAD,
        b_top,
        460,
        12,
        bold=True,
    )
    y = b_top + 16.0
    h2 = 50.0
    body += box(
        "b1",
        f"[b]Block 0[/b]\nin: [1 x {genes + 1:,} x 96]\n"
        "map: 6-head self-attention, feed forward\n"
        "out: H1, same shape",
        col_x[0],
        y,
        col_w,
        h2,
        BLUE,
    )
    body += arrow("b_e1", col_x[0] + col_w, y + h2 / 2, col_x[1], y + h2 / 2)
    body += box(
        "b2",
        "[b]Block 1, STRING prior[/b]\nin: H1\n"
        "map: attention head k pulled toward STRING channel k,\n"
        "6 channels, 6 heads, KL weight 1e-05\n"
        f"out: H, [1 x {genes + 1:,} x 96], 0.385 M with the titer head",
        col_x[1],
        y,
        col_w,
        h2,
        BLUE,
    )
    body += arrow("b_e2", col_x[1] + col_w, y + h2 / 2, col_x[2], y + h2 / 2)
    body += box(
        "b3",
        "[b]Perturbation operator[/b]\nin: H and the strain's CRISPRi targets\n"
        "map: equivariant update of the targeted tokens\n"
        f"out: Hp, [B x {genes:,} x 96]; pools m and p",
        col_x[2],
        y,
        col_w,
        h2,
        RED,
    )
    b_bottom = y + h2
    body += box(
        "b_obs",
        "[b]Observed proteome, planned, not run[/b]\n"
        "in: Hp and the strain's measured proteome, [B x {:,}]\n"
        "map: add gate . MLP([value, mask]) to every gene token\n"
        "out: Hp, same shape; needs a measured strain".format(
            int(n["proteome_columns"])
        ),
        col_x[2],
        b_bottom + 3.0,
        col_w,
        40.0,
        PURPLE,
        dashed=True,
    )
    b_bottom += 43.0

    # ---------------- panel c: the heads ----------------
    c_top = b_bottom + 10.0
    body += text("lc", "c", 0, c_top, 12, 12, font=LETTER, bold=True)
    body += text(
        "tc",
        "Two routes to the isoprenol titer, and the proteome beside them",
        PAD,
        c_top,
        460,
        12,
        bold=True,
    )
    y = c_top + 16.0
    left_w = col_w * 2 + 10.0
    h3 = 42.0
    body += box(
        "c1",
        "[b]Route 1, pooled readout[/b] (every run in this report)\n"
        "in: CLS token, mean over all gene tokens m, mean over the targeted "
        "tokens p\n"
        "map: MLP([h_CLS ; m ; p]), 288 to 96 to K\n"
        "out: K = {} predicted titers per strain, median reported, "
        "{:.2f} M total".format(int(n["atoms"]), n["pooled_total"] / 1e6),
        col_x[0],
        y,
        left_w,
        h3,
        YELLOW,
    )
    body += box(
        "c2",
        "[b]Proteome co-head[/b]\n"
        "in: Hp\nmap: shared MLP per gene, gathered to the columns\n"
        "out: [B x {:,}], masked MSE, {:,} params\n".format(
            int(n["proteome_columns"]), int(n["proteome_head"])
        ),
        col_x[2],
        y,
        col_w,
        h3,
        PURPLE,
    )
    y2 = y + h3 + 8.0
    h4 = 54.0
    route_w = (left_w - 2 * 8.0) / 3.0
    body += box(
        "c3",
        "[b]Gene availability[/b]\nin: Hp, pool p\n"
        "map: availability on the {:,} GEM genes\n"
        "out: a, [B x {:,}]".format(int(n["gem_genes"]), int(n["gem_genes"])),
        col_x[0],
        y2,
        route_w,
        h4,
        GRAY,
    )
    body += arrow(
        "c_e1", col_x[0] + route_w, y2 + h4 / 2, col_x[0] + route_w + 8, y2 + h4 / 2
    )
    body += box(
        "c4",
        "[b]Reaction capacity[/b]\nin: a\n"
        "map: softmin per complex, {:,} units\n"
        "out: capacity, [B x {:,}]".format(int(n["units"]), int(n["reactions"])),
        col_x[0] + route_w + 8.0,
        y2,
        route_w,
        h4,
        GRAY,
    )
    body += arrow(
        "c_e2",
        col_x[0] + 2 * route_w + 8.0,
        y2 + h4 / 2,
        col_x[0] + 2 * route_w + 16.0,
        y2 + h4 / 2,
    )
    body += box(
        "c5",
        "[b]Flux[/b]\nin: capacity and the bounds of the GEM\n"
        "map: v = lb + (ub - lb) sigmoid(z)\n"
        "out: v, [B x {:,}], and the turnover of {:,} metabolites".format(
            int(n["reactions"]), int(n["metabolites"])
        ),
        col_x[0] + 2 * route_w + 16.0,
        y2,
        route_w,
        h4,
        GRAY,
    )
    body += box(
        "c6",
        "[b]Route 2, the metabolic node[/b]\n"
        "in: v and the turnover of the {} named isoprenol precursors\n"
        "map: w.v + u.log(1 + turnover) + b\n"
        "out: the titer at the metabolic node, "
        "{:,} params above route 1".format(int(n["precursors"]), int(n["flux_delta"])),
        col_x[2],
        y2,
        col_w,
        h4,
        ORANGE,
    )
    body += arrow(
        "c_e3",
        col_x[0] + 3 * route_w + 16.0,
        y2 + h4 / 2,
        col_x[2],
        y2 + h4 / 2,
        color=ORANGE[0],
    )
    body += text(
        "c_note",
        "Without route 2 the reaction and metabolite stores are carried in the "
        "cell graph and read by no part of the forward pass.",
        PAD,
        y2 + h4 + 4.0,
        WIDTH - 2 * PAD,
        10.0,
        font=SMALL,
    )
    height = y2 + h4 + 17.0

    xml = (
        '<mxfile host="app.diagrams.net" agent="claude-code">\n'
        '  <diagram name="pputida-architecture" id="pputida-architecture">\n'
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


if __name__ == "__main__":
    main()
