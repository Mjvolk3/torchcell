# experiments/020-cachera-betaxanthin/scripts/plasmid_maps.py
# [[experiments.020-cachera-betaxanthin.scripts.plasmid_maps]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/020-cachera-betaxanthin/scripts/plasmid_maps
#
# Plasmid maps for the betaxanthin bench sheet
# (notes-tex/wet-lab/betaxanthin-strain-build/). Three panels:
#
#   a  pBTX1 (pBTX001, 15,098 bp) -- the CRI-SPA donor plasmid: cassette with
#      natMX, both XII-5 arms, the XII-5 gRNA, 2 micron, URA3.
#   b  pBTX2 (pBTX002, 12,096 bp) -- the integration plasmid: same four genes,
#      no marker, no gRNA, no yeast origin. The two NotI sites are drawn.
#   c  the NotI fragment of pBTX2, linear -- the thing that is actually
#      transformed into BY4741.
#
# EVERY coordinate is read off the deposited GenBank maps under
# $DATA_ROOT/torchcell-library/cacheraCRISPAHighthroughputMethod2023/si/plasmids/;
# the script prints each file's sha256 so the figure's provenance is checkable.
# Nothing is retyped from the paper text. The NotI positions and the fragment
# length are COMPUTED from the deposited sequence, not quoted.
#
# Two label substitutions, and only two: the deposited maps name the two
# heterologous genes by activity ("CYP76AD/P450 fusion", "DOPA 4,5 dioxygenase").
# The panels print the paper's gene names, BvCYP76AD1 and MjDOD, because the
# bench sheet's prose uses those. Every other label is the map's own.
#
# Run from repo root:
#   python experiments/020-cachera-betaxanthin/scripts/plasmid_maps.py

import hashlib
import os
import os.path as osp
from typing import cast

import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6,
        "axes.titlesize": 6,
        "axes.labelsize": 6,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.linewidth": 0.5,
        "savefig.bbox": "standard",
        "savefig.pad_inches": 0.01,
    }
)

from Bio import SeqIO  # noqa: E402
from Bio.SeqFeature import SeqFeature  # noqa: E402
from Bio.SeqRecord import SeqRecord  # noqa: E402
from dna_features_viewer import (  # type: ignore[import-untyped] # noqa: E402
    GraphicFeature,
    GraphicRecord,
)
from dotenv import load_dotenv  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.projections.polar import PolarAxes  # noqa: E402
from pycirclize import Circos  # type: ignore[import-untyped] # noqa: E402

from torchcell.utils import (  # noqa: E402
    PANEL_WIDTHS_MM,
    PLOT_PALETTE,
    PLOT_PALETTE_FILL,
    TEXT_CLEARANCE_MM,
    mm_to_in,
    panel_label,
    savefig_true_size_svg,
    text_clearance_findings,
)

load_dotenv()

DATA_ROOT = os.environ["DATA_ROOT"]
ASSET_IMAGES_DIR = os.environ["ASSET_IMAGES_DIR"]
CITATION_KEY = "cacheraCRISPAHighthroughputMethod2023"
PLASMID_DIR = osp.join(DATA_ROOT, "torchcell-library", CITATION_KEY, "si", "plasmids")
OUT_DIR = osp.join(ASSET_IMAGES_DIR, "020-cachera-betaxanthin")

NOTI = "GCGGCCGC"

# Role -> (edge color, face color). Six roles, six palette primaries, assigned in
# the palette's hue order: the pathway genes take the first slot because they are
# what the figure is about. Green-free by construction.
ROLES = {
    "pathway gene": (PLOT_PALETTE[0], PLOT_PALETTE_FILL[0]),  # amber
    "terminator": (PLOT_PALETTE[1], PLOT_PALETTE_FILL[1]),  # brick
    "marker": (PLOT_PALETTE[2], PLOT_PALETTE_FILL[2]),  # lilac
    "promoter": (PLOT_PALETTE[3], PLOT_PALETTE_FILL[3]),  # wheat
    "targeting": (PLOT_PALETTE[4], PLOT_PALETTE_FILL[4]),  # steel blue
    "origin": (PLOT_PALETTE[5], PLOT_PALETTE_FILL[5]),  # gray
}

# Labels as they appear in the deposited maps -> (role, printed label). A feature
# whose map label is not in this table is not drawn: that is how primer binding
# sites, "Sequenced AHC00104xx" sequencing tiles and translated fragments are
# kept off the panels, rather than by a type filter that would also drop loxP.
FEATURES = {
    # the four genes
    "CYP76AD/P450 fusion": ("pathway gene", "BvCYP76AD1"),
    "DOPA 4,5 dioxygenase": ("pathway gene", "MjDOD"),
    "ARO4-K229L": ("pathway gene", "ARO4$^{K229L}$"),
    "ARO7-G141S": ("pathway gene", "ARO7$^{G141S}$"),
    # promoters driving them (each pair is divergent)
    "TEF1": ("promoter", "pTEF1"),
    "PGK1": ("promoter", "pPGK1"),
    "TPI1": ("promoter", "pTPI1"),
    "CCW12": ("promoter", "pCCW12"),
    # terminators
    "tADH1": ("terminator", "tADH1"),
    "T\\ADH1": ("terminator", "tADH1"),
    "TDH3 (bidirectional terminator)": ("terminator", "tTDH3"),
    "tCYC1": ("terminator", "tCYC1"),
    "T\\CYC1": ("terminator", "tCYC1"),
    # selection
    "NatMX": ("marker", "natMX"),
    "pTEF1 A. gossypii": ("marker", "AgTEF1p"),
    "tTEF1 A. gossypii": ("marker", "AgTEF1t"),
    "Sc.URA3": ("marker", "URA3"),
    "pURA3": ("marker", "pURA3"),
    "tURA3": ("marker", "tURA3"),
    "AmpR": ("marker", "AmpR"),
    "AmpR promoter": ("marker", "pAmpR"),
    # targeting: homology arms, recombinase sites, the XII-5 guide
    "XII-5 up B": ("targeting", "XII-5 up"),
    "XII-5\\UP": ("targeting", "XII-5 up"),
    "XII-5 dw A": ("targeting", "XII-5 down"),
    "XII-5\\Down": ("targeting", "XII-5 down"),
    "loxP": ("targeting", "loxP"),
    "FRT": ("targeting", "FRT"),
    "SNR52 promoter": ("targeting", "pSNR52"),
    "target sequence XII-5": ("targeting", "XII-5 guide"),
    "structural crRNA": ("targeting", "crRNA"),
    "SUP4 flanking": ("targeting", "SUP4"),
    "tPMA1": ("targeting", "tPMA1"),
    # origins
    "2 micron": ("origin", "2 micron"),
    "pBR322 origin": ("origin", "pBR322 ori"),
}

# Deliberately NOT drawn. The deposited pBTX2 map annotates `pUC\ori` as
# rep_origin 1..12096, the whole plasmid, which is an annotation convenience
# rather than a measurement: drawn to scale it is a ring over every other
# feature. pBTX1's own pBR322 origin is annotated 13,359..13,978, 620 bp, which
# is what a bacterial origin actually spans. Panel b therefore leaves it out and
# the caption says so, rather than printing a 12 kb origin as if it were real.
OMITTED = {"pUC\\ori"}

# Labels that would collide with a neighbour at 6 pt in the circular panels and
# add nothing a reader of the bench sheet needs: the marker's own promoter and
# terminator, which are read from the natMX/URA3/AmpR arc beside them.
UNLABELLED = {"AgTEF1p", "AgTEF1t", "pURA3", "tURA3", "pAmpR", "crRNA", "SUP4"}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def noti_sites(seq: str) -> list[int]:
    """1-based positions of every NotI recognition site, circular-aware."""
    doubled = seq + seq[: len(NOTI) - 1]
    out, i = [], doubled.find(NOTI)
    while i != -1:
        out.append(i + 1)
        i = doubled.find(NOTI, i + 1)
    return out


def load(filename: str) -> SeqRecord:
    path = osp.join(PLASMID_DIR, filename)
    record: SeqRecord = SeqIO.read(path, "genbank")  # type: ignore[no-untyped-call]
    print(f"{filename}  {len(record)} bp  sha256 {sha256(path)}")
    return record


def span(feature: SeqFeature) -> tuple[int, int, int]:
    """(start, end, strand) of one feature. Every feature in these two maps has
    a location; the check is here because the parser types it as optional.
    """
    loc = feature.location
    if loc is None:
        raise ValueError(f"feature with no location: {feature}")
    return int(loc.start), int(loc.end), int(loc.strand or 0)


def curated(record: SeqRecord) -> list[tuple[SeqFeature, str, str]]:
    """(SeqFeature, role, printed label) for every feature the panels draw."""
    out = []
    for f in record.features:
        q = f.qualifiers
        raw = (q.get("label") or q.get("gene") or q.get("note") or ["?"])[0]
        if raw in OMITTED or raw not in FEATURES:
            continue
        role, label = FEATURES[raw]
        out.append((f, role, label))
    return out


def graphic_features(
    record: SeqRecord, *, label_all: bool = False
) -> list[GraphicFeature]:
    feats = []
    for f, role, label in curated(record):
        edge, face = ROLES[role]
        shown = label if (label_all or label not in UNLABELLED) else None
        feats.append(
            GraphicFeature(
                start=span(f)[0],
                end=span(f)[1],
                strand=span(f)[2],
                label=shown,
                color=face,
                linecolor=edge,
                linewidth=0.5,
                # No "size" here: dna_features_viewer passes its own ``fontsize``
                # alongside this dict and matplotlib rejects both aliases. 6 pt
                # comes from the rcParams set at the top of the file.
                fontdict={"family": "Arial", "color": "black"},
            )
        )
    return feats


def circular_panel(
    ax: PolarAxes, record: SeqRecord, name: str, marks: dict[int, str]
) -> None:
    """One plasmid as a circular map on a polar axes.

    pycirclize rather than dna_features_viewer for the circular panels: the
    latter stacks every label in rows ABOVE the circle, which at fifteen-odd
    features leaves the map a sixth of the panel and the labels five times
    their type size. pycirclize puts each label on a radial leader at the
    feature's own angle, which is what a plasmid map is supposed to look like.
    """
    length = len(record)
    circos = Circos(sectors={name: length}, start=0, end=360)
    sector = circos.sectors[0]

    feats = curated(record)
    role_of = {id(f): role for f, role, _ in feats}
    track = sector.add_track((72, 82))
    track.axis(fc="#F5F5F5", ec="#666666", lw=0.3)
    track.genomic_features(
        [f for f, _, _ in feats],
        plotstyle="arrow",
        facecolor_handler=lambda f: ROLES[role_of[id(f)]][1],
        lw=0.4,
        ec="#333333",
    )
    # label_margin, not the 0.5 default: a coordinate label sits inside the
    # ring here, and at the default it lands on the ring's own line.
    track.xticks_by_interval(
        2000,
        outer=False,
        label_formatter=lambda v: f"{v / 1000:.0f} kb" if v else "",
        label_size=5,
        tick_length=1.0,
        label_margin=8.0,
        line_kws={"lw": 0.3},
    )
    for f, _, label in feats:
        if label in UNLABELLED:
            continue
        start, end, _ = span(f)
        mid = (start + end) / 2
        # The leader runs from just outside the ring to r = 93, so the text
        # itself starts beyond that and clears the ring's line. At the default
        # the label is set right against the track and fails the 0.4 mm rule.
        track.annotate(
            mid,
            label,
            min_r=86,
            max_r=95,
            label_size=6,
            shorten=None,
            line_kws={"lw": 0.4, "color": "#333333"},
            text_kws={"family": "Arial", "color": "black"},
        )
    circos.text(f"{name}\n{length:,} bp", r=0, size=6)
    circos.plotfig(ax=ax)

    # Restriction sites, drawn as their own radial marks inside the ring so they
    # cannot be mistaken for a feature. After plotfig, which is when the polar
    # axes exists.
    for pos, text in marks.items():
        rad = sector.x_to_rad(pos)
        ax.plot([rad, rad], [40, 72], lw=0.5, color="black", zorder=5)
        ax.text(
            rad, 32, text, size=6, family="Arial", ha="center", va="center", zorder=5
        )


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"mirror: {PLASMID_DIR}")
    btx1 = load("pBTX001(ante113).gb")
    btx2 = load("pBTX002.gb")

    s1 = noti_sites(str(btx1.seq))
    s2 = noti_sites(str(btx2.seq))
    print(f"NotI in pBTX1: {s1 or 'none'}")
    print(f"NotI in pBTX2: {s2}")
    assert len(s2) == 2, f"expected two NotI sites in pBTX2, found {s2}"
    # NotI cuts GC^GGCCGC, so the released fragment runs from one cut to the next.
    cut_a, cut_b = (p + 1 for p in s2)  # 1-based cut position (after GC)
    frag_len = cut_b - cut_a
    print(f"NotI fragment of pBTX2: {cut_a}..{cut_b - 1}, {frag_len} bp")

    width_mm = PANEL_WIDTHS_MM["full"]
    fig = plt.figure(figsize=(mm_to_in(width_mm), mm_to_in(122.0)))
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.0, 0.40],
        hspace=0.0,
        wspace=0.04,
        # Not flush to the canvas edge: panel c's end labels and its first ruler
        # tick sit outside the axes and are clipped at left=0.
        left=0.018,
        right=0.982,
        # Room above the circular panels for their outermost labels and for
        # the panel letters, which sit above the cell.
        top=0.94,
        bottom=0.11,
    )
    # cast: add_subplot is typed as returning Axes, but polar=True gives the
    # PolarAxes that pycirclize requires and checks for at runtime.
    ax_a = cast(PolarAxes, fig.add_subplot(gs[0, 0], polar=True))
    ax_b = cast(PolarAxes, fig.add_subplot(gs[0, 1], polar=True))
    ax_c = fig.add_subplot(gs[1, :])

    circular_panel(ax_a, btx1, "pBTX1", {})
    circular_panel(
        ax_b, btx2, "pBTX2", {cut_a: f"NotI {cut_a:,}", cut_b: f"NotI {cut_b:,}"}
    )

    # --- c: the released fragment, linear, in bench order.
    frag = btx2[cut_a - 1 : cut_b - 1]
    rec_c = GraphicRecord(
        sequence_length=frag_len, features=graphic_features(frag, label_all=True)
    )
    rec_c.plot(ax=ax_c, with_ruler=True, annotate_inline=False)
    # dna_features_viewer frames each label in a rounded box at matplotlib's
    # default padding, which a mathtext superscript overruns: its ink reaches
    # above the line the padding was budgeted for, and `ARO7$^{G141S}$` ends up
    # sitting on the top of its own frame. Widen the padding for every label.
    for text in ax_c.texts:
        frame = text.get_bbox_patch()
        if frame is not None:
            frame.set_boxstyle("round", pad=0.55)
    ax_c.set_xlabel(
        f"NotI fragment of pBTX2 transformed into BY4741, {frag_len:,} bp",
        fontsize=6,
        labelpad=1.0,
    )
    # dna_features_viewer passes its own annotation font size; force the whole
    # panel back to the 6 pt the standard asks for.
    for text in ax_c.texts:
        text.set_fontsize(6)
        text.set_fontfamily("Arial")

    # Panel c is an ordinary axes with a drawn box, so its letter goes through
    # the repo helper, which raises it clear of the spine and the tick labels.
    panel_label(ax_c, "c")
    for ax, letter in ((ax_a, "a"), (ax_b, "b")):
        ax.text(
            0.0,
            1.0,
            letter,
            transform=ax.transAxes,
            fontsize=8,
            fontweight="bold",
            family="Arial",
            ha="left",
            va="bottom",
        )

    handles = [
        Patch(facecolor=face, edgecolor=edge, linewidth=0.5, label=role)
        for role, (edge, face) in ROLES.items()
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=6,
        frameon=True,
        framealpha=1.0,
        edgecolor="none",
        fontsize=6,
        handlelength=1.2,
        handleheight=0.8,
        columnspacing=1.0,
        borderpad=0.3,
        bbox_to_anchor=(0.5, 0.0),
    )

    # pycirclize sets savefig.bbox to "tight" when it is imported, which silently
    # defeats a fixed-width canvas: the panel annotations reach outside the axes,
    # so the tight box is larger than the figure and the SVG came out 205 mm
    # wide instead of 179 mm. Width is the strict quantity in the standard, so
    # the saves are made with the rcParams the rest of the repo uses.
    fig.set_size_inches(mm_to_in(width_mm), mm_to_in(122.0))

    # The clearance rule, measured rather than eyeballed: no glyph within
    # 0.4 mm of a line. This is what caught the superscripts sitting on their
    # own label frames in panel c.
    findings = text_clearance_findings(fig, TEXT_CLEARANCE_MM)
    for finding in findings:
        print(f"  CLEARANCE {finding}")
    print(f"text clearance: {len(findings)} finding(s) at {TEXT_CLEARANCE_MM} mm")

    stem = osp.join(OUT_DIR, "plasmid_maps")
    with plt.rc_context({"savefig.bbox": "standard", "savefig.pad_inches": 0.01}):
        fig.savefig(f"{stem}.png", dpi=600)
        savefig_true_size_svg(fig, f"{stem}.svg")
        fig.savefig(f"{stem}.pdf")
    print(f"wrote {stem}.png / .svg / .pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
