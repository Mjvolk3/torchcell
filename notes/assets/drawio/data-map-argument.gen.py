# notes/assets/drawio/data-map-argument.gen.py
# [[experiments.044-organism-similarity]]
# https://github.com/Mjvolk3/torchcell/tree/main/notes/assets/drawio/data-map-argument.gen.py
"""Emit notes/assets/drawio/data-map-argument.drawio.

A thin full-width strip that charts the argument of the 044 data-map document in five
panels: the goal (genotype to phenotype), the limit case (every strain, environment and
phenotype measured), where the data is (strains, reads, assemblies, annotations,
phenotypes), where transfer can work (divergence from an anchor), and what it costs to
rebuild the genome record. The panels carry no numbers; the tables do.

Column grid: five columns of 130 units at x = 0, 143, 286, 429, 572 (right edge 702).

Run from the repo root:
    python notes/assets/drawio/data-map-argument.gen.py \
        notes/assets/drawio/data-map-argument.drawio
"""

import sys

OR, ORF = "#D79B00", "#FFE6CC"
RD, RDF = "#B85450", "#F8CECC"
PU, PUF = "#9673A6", "#E1D5E7"
YE, YEF = "#D6B656", "#FFF2CC"
GY, GYF = "#666666", "#F5F5F5"
FS = 8.3
COLS = [0, 143, 286, 429, 572]
W = 130

C: list[str] = []


def cell(i: str, v: str, st: str, x: float, y: float, w: float, h: float) -> None:
    """Append one vertex cell."""
    C.append(
        f'<mxCell id="{i}" value="{v}" style="{st}" vertex="1" parent="1">'
        f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>'
    )


def box(i: str, v: str, x: float, y: float, w: float, h: float, s: str, f: str) -> None:
    """Append a filled, stroked box."""
    cell(
        i,
        v,
        f"rounded=0;whiteSpace=wrap;html=1;fillColor={f};strokeColor={s};"
        f"fontFamily=Arial;fontSize={FS};spacing=0;",
        x,
        y,
        w,
        h,
    )


def txt(
    i: str,
    v: str,
    x: float,
    y: float,
    w: float,
    h: float,
    al: str = "center",
    fs: float = FS,
    bold: bool = False,
    va: str = "middle",
) -> None:
    """Append a text label with no stroke or fill."""
    cell(
        i,
        v,
        f"text;html=1;whiteSpace=wrap;align={al};verticalAlign={va};spacing=0;"
        f"fontFamily=Arial;fontSize={fs};fontColor=#000000;fontStyle={1 if bold else 0};",
        x,
        y,
        w,
        h,
    )


def arrow(
    i: str, x1: float, y1: float, x2: float, y2: float, width: float = 1.0
) -> None:
    """Append a straight arrow between two points."""
    C.append(
        f'<mxCell id="{i}" style="endArrow=classic;html=1;strokeWidth={width};'
        f'strokeColor=#000000;endSize=3;" edge="1" parent="1">'
        f'<mxGeometry relative="1" as="geometry"><mxPoint x="{x1}" y="{y1}" '
        f'as="sourcePoint"/><mxPoint x="{x2}" y="{y2}" as="targetPoint"/>'
        f"</mxGeometry></mxCell>"
    )


TITLES = [
    "The goal",
    "The limit case",
    "Where the data is",
    "Where transfer can work",
    "What it costs",
]
for k, (x, title) in enumerate(zip(COLS, TITLES, strict=True)):
    txt(f"l{k}", "abcde"[k], x, 0, 10, 14, al="left", fs=11.1, bold=True)
    txt(f"t{k}", title, x + 12, 0, W - 12, 14, al="left")
    if k:
        arrow(f"flow{k}", x - 11, 78, x - 2, 78, width=1.5)

# a: the goal
x = COLS[0]
box("a_g", "Genotype", x, 22, 54, 16, OR, ORF)
box("a_e", "Environment", x, 42, 54, 16, YE, YEF)
box("a_p", "Phenotype", x + 76, 32, 54, 16, RD, RDF)
arrow("a_ar", x + 56, 40, x + 74, 40)
box(
    "a_pe",
    "DNA&lt;br&gt;RNA&lt;br&gt;protein&lt;br&gt;small molecules",
    x,
    90,
    60,
    48,
    PU,
    PUF,
)
box(
    "a_co",
    "fitness&lt;br&gt;expression&lt;br&gt;morphology&lt;br&gt;metabolism",
    x + 70,
    90,
    60,
    48,
    RD,
    RDF,
)
txt("a_pel", "persistent entities (SSL)", x, 64, 60, 24)
txt("a_col", "contingent observations (SL)", x + 66, 64, 64, 24)
arrow("a_ar2", x + 61, 114, x + 69, 114)

# b: the limit case
x = COLS[1]
FILLED = {(0, 0), (0, 1), (1, 0), (2, 3), (4, 1), (0, 4), (1, 2)}
for g, gx in enumerate((x + 4, x + 72)):
    for r in range(5):
        for c in range(5):
            full = g == 0 or (r, c) in FILLED
            box(
                f"b{g}_{r}_{c}",
                "",
                gx + c * 11,
                34 + r * 11,
                11,
                11,
                GY,
                ORF if full else "#FFFFFF",
            )
txt("b_l0", "all measured", x, 20, 63, 12)
txt("b_l1", "measured today", x + 66, 20, 64, 12)
txt(
    "b_ax", "every strain &#215; every environment &#215; every phenotype", x, 98, W, 36
)

# c: where the data is
x = COLS[2]
ROWS = [
    ("strains that exist", 130, GY, GYF, True),
    ("sequenced (reads)", 104, YE, YEF, True),
    ("assembled (FASTA)", 82, OR, ORF, True),
    ("annotated (GFF)", 44, PU, PUF, False),
    ("with phenotypes", 18, RD, RDF, False),
]
for r, (label, w, s, f, inside) in enumerate(ROWS):
    y = 22 + r * 22
    box(f"c_b{r}", label if inside else "", x, y, w, 16, s, f)
    if not inside:
        txt(f"c_t{r}", label, x + w + 4, y, W - w - 4, 16, al="left")

# d: where transfer can work
x = COLS[3]
STEPS = [
    ("isolates", ORF, OR),
    ("species", YEF, YE),
    ("genera", PUF, PU),
    ("beyond", GYF, GY),
]
box("d_anchor", "anchor", x, 22, 40, 16, RD, RDF)
txt("d_anchor_t", "strain with data", x + 44, 22, 86, 16, al="left")
for k, (label, f, s) in enumerate(STEPS):
    box(f"d_s{k}", label, x + k * 32.5, 56, 32.5, 20, s, f)
arrow("d_ax", x, 86, x + W, 86)
txt("d_axl", "divergence from the anchor", x, 88, W, 14)
txt("d_lo", "transfer expected", x, 106, 62, 26, al="left")
txt("d_hi", "experiments needed", x + 68, 106, 62, 26, al="right")

# e: what it costs
x = COLS[4]
box("e_n", "genomes to capture", x, 22, 58, 28, OR, ORF)
txt("e_x", "&#215;", x + 58, 22, 14, 28, fs=9.7)
box("e_p", "price per genome", x + 72, 22, 58, 28, YE, YEF)
arrow("e_ar", x + 65, 54, x + 65, 68)
box("e_c", "cost to rebuild the genome record", x, 70, W, 20, RD, RDF)
arrow("e_ar2", x + 65, 94, x + 65, 110)
box(
    "e_m", "budget for a machine that builds or evolves strains", x, 112, W, 26, PU, PUF
)

xml = (
    '<mxfile host="app.diagrams.net" agent="claude-code"><diagram name="data-map-argument" '
    'id="data-map-argument"><mxGraphModel dx="1400" dy="1000" grid="0" page="1" '
    'pageWidth="703" pageHeight="140" math="0" shadow="0"><root><mxCell id="0"/>'
    '<mxCell id="1" parent="0"/>'
    + "".join(C)
    + "</root></mxGraphModel></diagram></mxfile>\n"
)
with open(sys.argv[1], "w") as fh:
    fh.write(xml)
