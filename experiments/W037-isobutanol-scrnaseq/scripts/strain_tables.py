#!/usr/bin/env python
# experiments/W037-isobutanol-scrnaseq/scripts/strain_tables.py
# [[experiments.W037-isobutanol-scrnaseq.scripts.strain_tables]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/W037-isobutanol-scrnaseq/scripts/strain_tables
"""Strain records for the twelve JC strains on hand, and the tables they emit.

Every value here is read from the primary paper or its Supplementary Information
(Zhang et al. 2022, Nat Commun 13:270, doi 10.1038/s41467-021-27852-x) and
carries the locator it was read from plus a verbatim quote. Two kinds of titer
are distinguished and the distinction is load bearing:

* ``stated`` -- the number appears in the paper as a number.
* ``derived`` -- the paper gives only a fold change against another strain, so
  the absolute was obtained by dividing. The absolute lives only in a figure bar
  and the Source Data file, which is not held locally. A derived value is
  approximate and is printed with a leading tilde.

The source PDFs are the canonical Zotero copies, pinned by sha256 in
``SOURCE_ARTIFACTS``. ``--verify`` recomputes those hashes from the local files.
``--verify-mirror`` additionally asks tc-lit what it holds under the citation
key and compares, which closes the provenance loop: the bytes read here are the
bytes the literature mirror holds, not merely a copy that happens to sit on this
machine. Both checks passed when this document was written.

Usage:
    python experiments/W037-isobutanol-scrnaseq/scripts/strain_tables.py
    python experiments/W037-isobutanol-scrnaseq/scripts/strain_tables.py --verify
    python experiments/W037-isobutanol-scrnaseq/scripts/strain_tables.py --verify-mirror
"""

from __future__ import annotations

import argparse
import hashlib
import os
import os.path as osp
from enum import Enum

from pydantic import BaseModel, Field

# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #

ZOTERO_ROOT = "/Users/michaelvolk/Zotero/storage"

SOURCE_ARTIFACTS: dict[str, dict[str, str]] = {
    "paper": {
        "path": osp.join(
            ZOTERO_ROOT,
            "RW8U8ERB",
            "Zhang et al. - 2022 - Biosensor for branched-chain amino acid "
            "metabolism in yeast and applications in isobutanol and isope.pdf",
        ),
        "sha256": "551ba08ec3bf584ef49b72186050d4bb3230df59edfa664a8a6af3460a2a8bec",
        "role": "primary article",
        "mirror_path": "paper.pdf",
    },
    "si": {
        "path": osp.join(ZOTERO_ROOT, "669BLB7N", "41467_2021_27852_MOESM1_ESM.pdf"),
        "sha256": "74de9b6cff654c5d9b6988a0a0c08672eb7defad4f002ecce6b9e6b9fa48824f",
        "role": "Supplementary Information (Tables 1-9, Notes 1-5)",
        # Not si/si1.pdf. The mirror numbers its SI files in its own order,
        # which is not the publisher's MOESM order: si1 is MOESM3, the Peer
        # Review File, and si3 is MOESM1, the Supplementary Information that
        # holds the strain and plasmid tables. Pulling si/si1.md expecting the
        # SI returns reviewer comments, and --verify-mirror is what caught it.
        "mirror_path": "si/si3.pdf",
    },
}

CITATION_KEY = "zhangBiosensorBranchedchainAmino2022"
DOI = "10.1038/s41467-021-27852-x"

HOST = "CEN.PK2-1C"
HOST_GENOTYPE = r"MATa ura3-52 trp1-289 leu2-3,112 his3-1 MAL2-8c SUC2"
HOST_QUOTE = (
    "CEN.PK2-1C Wild-type Saccharomyces cerevisiae MATa ura3-52 trp1-289 "
    "leu2-3,112 his3-1 MAL2-8c SUC2"
)


class Product(str, Enum):
    ISOBUTANOL = "isobutanol"
    ISOPENTANOL = "isopentanol"


class Compartment(str, Enum):
    NONE = "none"
    MITOCHONDRIAL = "mitochondrial"
    CYTOSOLIC = "cytosolic"


class Evidence(str, Enum):
    STATED = "stated"
    DERIVED = "derived"
    NOT_REPORTED = "not reported"


class Provenance(BaseModel):
    """Where one value was read from, and the words it was read from."""

    artifact: str = Field(description="key into SOURCE_ARTIFACTS")
    locator: str = Field(description="table row, figure panel, or text location")
    quote: str = Field(default="", description="verbatim source text")


class Titer(BaseModel):
    value_mg_l: float | None = None
    sd_mg_l: float | None = None
    carbon: str = ""
    evidence: Evidence = Evidence.NOT_REPORTED
    derivation: str = ""
    #: Set when the paper gives a fold change but no absolute for either strain,
    #: so there is nothing to divide into. Rendering the fold keeps the only
    #: quantitative statement the paper makes about this strain in the table.
    fold: float | None = None
    fold_vs: str = ""
    #: Set where the paper reports no number for this strain on this carbon
    #: source but does say something quantitative about it in words. Rendered
    #: with a double dagger and keyed in the legend, so a value that exists only
    #: as a sentence can never be read as a measurement. ``derivation`` carries
    #: the reasoning, which for the one row that uses this is an inference from
    #: the parent strains rather than a statement about the strain itself.
    qualitative: str = ""
    provenance: Provenance | None = None

    def render(self) -> str:
        """LaTeX cell. A derived value is marked so it cannot be mistaken."""
        if self.value_mg_l is None:
            if self.fold is not None:
                return rf"{self.fold:g}$\times$ {self.fold_vs}"
            if self.qualitative:
                return rf"{self.qualitative}\,$^{{\ddagger}}$"
            return "not reported"
        if self.evidence is Evidence.DERIVED:
            return rf"$\sim${self.value_mg_l:.0f}\,$^{{\dagger}}$"
        if self.sd_mg_l is not None:
            return rf"\textbf{{{self.value_mg_l:.0f} $\pm$ {self.sd_mg_l:.0f}}}"
        return f"{self.value_mg_l:.0f}"


def tex_escape_underscore(text: str) -> str:
    """Escape an underscore that is not already escaped.

    Gene names here are bacterial (``Ll_ilvD``, ``Bs_alsS``), so a bare
    underscore reaches LaTeX as a subscript operator in text mode and aborts the
    build. Escaping at the render boundary means a record can hold the gene name
    as it is written in the paper.
    """
    out, prev = [], ""
    for ch in text:
        out.append(r"\_" if ch == "_" and prev != "\\" else ch)
        prev = ch
    return "".join(out)


class Plasmid(BaseModel):
    name: str = ""
    backbone: str = ""
    cargo: str = ""

    @property
    def is_present(self) -> bool:
        return bool(self.name)

    def render(self) -> str:
        return tex_escape_underscore(self.cargo) if self.cargo else "none"


class Strain(BaseModel):
    jc_id: str
    paper_name: str
    parent: str = ""
    deletions: list[str] = Field(default_factory=list)
    leu2_restored: bool = False
    biosensor: str = Field(default="", description="cassette at its integration locus")
    pathway_cassettes: list[str] = Field(default_factory=list)
    compartment: Compartment = Compartment.NONE
    delta_integrated: bool = False
    plasmid: Plasmid = Field(default_factory=Plasmid)
    markers: list[str] = Field(default_factory=list)
    product: Product = Product.ISOBUTANOL
    titer: Titer = Field(default_factory=Titer)
    #: The titer under the carbon source the run uses, where the strain's
    #: headline reported value is on a different one. JC0049's stated
    #: 310 mg/L is a galactose number and the run is on glucose, so the two
    #: cannot be the same cell: Table 1 shows the headline value with its carbon
    #: source beside it, Table 2 the value that belongs to the run.
    run_titer: Titer | None = None
    selected: bool = False
    axis: str = ""
    role: str = ""
    #: What has to happen at the bench before this strain can join the run.
    #: Empty for a strain that is ready as held.
    prerequisite: str = ""
    #: For a selected strain, what makes it genotypically different from the
    #: other two, in one cell of Table 2. Written from the Supplementary
    #: Table 1 and Table 2 rows of that strain; Table 5 is the same content
    #: split across axes.
    selected_desc: str = ""
    #: The biosensor's median fluorescence intensity in arbitrary units, as the
    #: paper plots it, for the strains that appear as control bars in an MFI
    #: panel. This is the per-cell proxy for production, and for a strain whose
    #: titer the paper never states it is the second independent read on how
    #: much that strain makes. Like a derived titer it is a bar read, so it is
    #: written with a tilde and carries its figure. MFI is comparable only
    #: within one background and one medium.
    mfi: str = ""
    #: The medium this strain was actually grown in before being fixed, empty
    #: for a strain that was never cultured for this run. This is the one class
    #: of fact in this file that does NOT come from the source paper: it is
    #: reported by the colleagues who did the work (2026-12-02), so every place
    #: it reaches the page carries an \external flag. It is also the only fact
    #: here that cannot be re-derived, because the cells are already fixed.
    fixed_medium: str = ""
    defer_reason: str = ""
    genotype: str = ""
    provenance: Provenance

    @property
    def n_added_cassettes(self) -> int:
        """Cassettes added, excluding selection markers.

        The reporter counts, because it is transcribed and will appear in a
        single-cell library like any other transgene.
        """
        n = len(self.pathway_cassettes) + len(self.biosensor.split("+"))
        return n + (1 if self.plasmid.is_present else 0)

    @property
    def media(self) -> str:
        return "SC-ura" if self.plasmid.is_present else "SC + uracil"


# --------------------------------------------------------------------------- #
# Records. Locators name Supplementary Table 1 unless stated otherwise.
# --------------------------------------------------------------------------- #

BIOSENSOR_ISOBUTANOL = "yEGFP-PEST + LEU4(1-410)"
BIOSENSOR_ISOPENTANOL_BARE = "yEGFP"
BIOSENSOR_ISOPENTANOL_FULL = "yEGFP + LEU4dS547"

MITO_PATHWAY = [
    "ILV2",
    "ILV3",
    "ILV5",
    "mito-ARO10",
    "mito-Ll_adhA(RE1)",
]
CYTO_PATHWAY = [
    "AFT1",
    "Bs_alsS",
    "Ec_ilvC(P2D1-A1)",
    "Ec_ilvC(P2D1-A1) x2 (delta)",
    "P_GAL10-Ll_ilvD",
]
OPTO_CASSETTES = [
    "EL222",
    "GAL80-ODCmut x2",
    "GAL4",
    "light-PDC1",
    "Ec_ilvC(P2D1-A1)",
    "Ll_ilvD(I433V)",
    "Bs_alsS",
]

STRAINS: list[Strain] = [
    Strain(
        jc_id="JC0052",
        selected_desc=(
            r"""Plasmid-free parent of \strain{JC0043}, so it needed uracil and was grown in CSM. Its $\sim$190 against $\sim$100 is what shows the \gene{ILV6} plasmid to be a brake."""
        ),
        fixed_medium="CSM",
        paper_name="YZy91",
        parent=HOST,
        deletions=["bat1", "bat2", "ilv6"],
        biosensor=BIOSENSOR_ISOBUTANOL,
        markers=["hphMX", "kanMX", "natMX", "HIS3"],
        product=Product.ISOBUTANOL,
        titer=Titer(
            carbon="15\\% glucose",
            evidence=Evidence.NOT_REPORTED,
            qualitative="$\\sim$190",
            derivation=(
                "shown rather than stated: the blue control bar of "
                "Supplementary Fig. 6b, with its empty-vector form beside it "
                "at the same height and individual replicate points spanning "
                "roughly 170 to 215. The absolute is in the Source Data file."
            ),
            provenance=Provenance(
                artifact="si",
                locator="Supplementary Fig. 6b, YZy91 control bars",
                quote=(
                    "Isobutanol titers after 48 h fermentations with the same "
                    "48 sorted strains (orange) and controls (red, blue, "
                    "purple, and green)"
                ),
            ),
        ),
        mfi=r"$\sim$118, Supplementary Fig.~6a",
        selected=True,
        axis="1",
        role="ilv6 deletion state",
        defer_reason=(
            r"fixed, but grown in CSM rather than SC-ura, because it carries "
            r"no plasmid and the parent is \gene{ura3-52}. Uracil in the "
            r"medium is not inert for a transcriptome, so medium is "
            r"confounded with genotype in this sample and the confound is "
            r"already fixed into the cells"
        ),
        genotype=(
            r"\textit{his3}::HIS3-P\psub{LEU1}-yEGFP-PEST-T\psub{ADH1}-"
            r"P\psub{TPI1}-LEU4\gsup{1-410}-T\psub{PGK1}, "
            r"\textit{bat1}$\Delta$::hphMX, \textit{bat2}$\Delta$::lox71-kanMX-lox66, "
            r"\textit{ilv6}$\Delta$::lox71-natMX-lox66"
        ),
        provenance=Provenance(
            artifact="si",
            locator="Supplementary Table 1, YZy91",
            quote=(
                "bat1D, bat2D, ilv6D, isobutanol-configured biosensor (cassette "
                "from pYZ16)"
            ),
        ),
    ),
    Strain(
        jc_id="JC0043",
        selected_desc=(
            r"""No engineered pathway: the native route, with \textit{bat1}$\Delta$ \textit{bat2}$\Delta$ \textit{ilv6}$\Delta$. The plasmid returns \gene{ILV6} and restores valine inhibition, so it lowers production."""
        ),
        mfi=r"$\sim$75, Supplementary Fig.~6a",
        fixed_medium="SC-ura",
        paper_name="YZy311",
        parent="YZy91",
        deletions=["bat1", "bat2", "ilv6"],
        biosensor=BIOSENSOR_ISOBUTANOL,
        plasmid=Plasmid(name="pYZ127", backbone="CEN/URA3", cargo="ILV6 WT"),
        markers=["hphMX", "kanMX", "natMX", "HIS3", "URA3"],
        product=Product.ISOBUTANOL,
        titer=Titer(
            value_mg_l=118.0,
            carbon="15\\% glucose",
            evidence=Evidence.DERIVED,
            derivation="378 mg/L stated as 3.2-fold over wild-type ILV6",
            provenance=Provenance(
                artifact="paper",
                locator="main text, ILV6 variants; Fig. 3b green bar",
                quote=(
                    "produces the most isobutanol (378 mg/L +/- 10 mg/L), which "
                    "is a 3.2-fold increase over the wild-type ILV6"
                ),
            ),
        ),
        selected=True,
        axis="1",
        role="native metabolism, ILV6 overexpressed",
        genotype=r"YZy91, CEN URA3 plasmid (P\psub{TDH3}-ILV6-T\psub{ADH1})",
        provenance=Provenance(
            artifact="si",
            locator="Supplementary Table 1, YZy311",
            quote="YZy311 YZy91, pYZ127 YZy91, CEN URA3 plasmid (PTDH3-ILV6-TADH1)",
        ),
    ),
    Strain(
        jc_id="JC0044",
        selected_desc=(
            r"""\textit{bat1}$\Delta$ only, pathway $\delta$-integrated and CoxIV-targeted to the mitochondrion. Plasmid \gene{ILV6} over an intact chromosomal copy."""
        ),
        fixed_medium="SC-ura",
        paper_name="YZy313",
        parent="YZy363",
        deletions=["bat1"],
        biosensor=BIOSENSOR_ISOBUTANOL,
        pathway_cassettes=MITO_PATHWAY,
        compartment=Compartment.MITOCHONDRIAL,
        delta_integrated=True,
        plasmid=Plasmid(name="pYZ127", backbone="CEN/URA3", cargo="ILV6 WT"),
        markers=["hphMX", "HIS3", "ShBle", "URA3"],
        product=Product.ISOBUTANOL,
        titer=Titer(
            carbon="15\\% glucose",
            evidence=Evidence.NOT_REPORTED,
            provenance=Provenance(
                artifact="paper",
                locator="Fig. 3c, Strain C",
                quote=(
                    "a strain overexpressing the mitochondrial isobutanol pathway "
                    "(YZy363) transformed with CEN plasmids containing ILV6WT "
                    "(Strain C)"
                ),
            ),
        ),
        axis="2",
        role="mitochondrial pathway, ILV6 WT",
        defer_reason=(
            r"no absolute titer is reported for it or for \strain{JC0045}, "
            r"only the ratio between them, so neither can be placed on a "
            r"titer ladder from the artifacts held"
        ),
        genotype=(
            r"YZy363 ($\delta$-integrated P\psub{TDH3}-ILV2, P\psub{PGK1}-ILV3, "
            r"P\psub{TEF1}-CoxIVMLS-Ll\_adhA\gsup{RE1}, "
            r"P\psub{TDH3}-CoxIVMLS-ARO10, P\psub{TEF1}-ILV5), "
            r"CEN URA3 plasmid (P\psub{TDH3}-ILV6-T\psub{ADH1})"
        ),
        provenance=Provenance(
            artifact="si",
            locator="Supplementary Table 1, YZy313 and YZy363",
            quote="YZy313 YZy363, pYZ127 YZy363, CEN URA3 plasmid (PTDH3-ILV6-TADH1)",
        ),
    ),
    Strain(
        jc_id="JC0045",
        selected_desc=(
            r"""As \strain{JC0044}, differing by one plasmid cargo, \gene{ILV6}\gsup{V110E}. Reported as 1.6 times \strain{JC0044}, no absolute for either."""
        ),
        fixed_medium="SC-ura",
        paper_name="YZy314",
        parent="YZy363",
        deletions=["bat1"],
        biosensor=BIOSENSOR_ISOBUTANOL,
        pathway_cassettes=MITO_PATHWAY,
        compartment=Compartment.MITOCHONDRIAL,
        delta_integrated=True,
        plasmid=Plasmid(name="pYZ228", backbone="CEN/URA3", cargo="ILV6 V110E"),
        markers=["hphMX", "HIS3", "ShBle", "URA3"],
        product=Product.ISOBUTANOL,
        titer=Titer(
            carbon="15\\% glucose",
            evidence=Evidence.DERIVED,
            derivation="1.6-fold over JC0044; no absolute given for either",
            fold=1.6,
            fold_vs="JC0044",
            provenance=Provenance(
                artifact="paper",
                locator="main text, ILV6 V110E in pathway strain; Fig. 3c Strain D",
                quote=(
                    "the production is 1.6 times higher than the equivalent strain "
                    "overexpressing the wild-type ILV6"
                ),
            ),
        ),
        axis="2",
        role="mitochondrial pathway, ILV6 V110E",
        defer_reason=(
            r"the 1.6-fold over \strain{JC0044} is the only quantity reported "
            r"for it, and both strains overexpress \gene{ILV6} on top of an "
            r"intact chromosomal copy"
        ),
        genotype=(
            r"YZy363, CEN URA3 plasmid "
            r"(P\psub{TDH3}-ILV6\gsup{V110E}-T\psub{ADH1})"
        ),
        provenance=Provenance(
            artifact="si",
            locator="Supplementary Table 1, YZy314",
            quote=(
                "YZy314 YZy363, pYZ228 YZy363, CEN URA3 plasmid "
                "(PTDH3-ILV6V110E-TADH1)"
            ),
        ),
    ),
    Strain(
        jc_id="JC0050",
        selected_desc=(
            r"""Cytosolic route, rebuilt after \textit{ilv3}$\Delta$ \textit{tma29}$\Delta$. The chromosomal \gene{Ll\_ilvD} is glucose-repressed, so the plasmid carries the only dehydratase, wild type here."""
        ),
        mfi=r"$\sim$230, Supplementary Fig.~13b",
        fixed_medium="SC-ura",
        paper_name="YZy454",
        parent="YZy452",
        deletions=["ilv3", "tma29"],
        biosensor=BIOSENSOR_ISOBUTANOL,
        pathway_cassettes=CYTO_PATHWAY,
        compartment=Compartment.CYTOSOLIC,
        delta_integrated=True,
        plasmid=Plasmid(name="pYZ126", backbone="CEN/URA3", cargo="Ll_ilvD WT"),
        markers=["hphMX", "kanMX", "HIS3", "ShBle", "URA3"],
        product=Product.ISOBUTANOL,
        titer=Titer(
            value_mg_l=73.0,
            carbon="15\\% glucose",
            evidence=Evidence.DERIVED,
            derivation="227 mg/L stated as 3.1-fold over wild-type Ll_ilvD",
            provenance=Provenance(
                artifact="paper",
                locator="main text, Ll_ilvD variants; Fig. 5c",
                quote=(
                    "produces 227 +/- 13 mg/L of isobutanol from 15% glucose, "
                    "which is 3.1-fold higher than the strain harboring the "
                    "wild-type Ll_ilvD (YZy454)"
                ),
            ),
        ),
        selected=True,
        axis="3",
        role="DHAD wild type",
        genotype=(
            r"YZy452, CEN URA3 plasmid (P\psub{TDH3}-Ll\_ilvD-T\psub{ADH1})"
        ),
        provenance=Provenance(
            artifact="si",
            locator="Supplementary Table 1, YZy454",
            quote=(
                "YZy454 YZy452, pYZ126 YZy452, CEN URA3 plasmid "
                "(PTDH3-Ll_ilvD-TADH1)"
            ),
        ),
    ),
    Strain(
        jc_id="JC0051",
        selected_desc=(
            r"""Chromosomally identical to \strain{JC0050}. Its plasmid differs by one codon, \gsup{I433V}, on the step the route waits on. Worth 3.1-fold."""
        ),
        fixed_medium="SC-ura",
        paper_name="YZy469",
        parent="YZy452",
        deletions=["ilv3", "tma29"],
        biosensor=BIOSENSOR_ISOBUTANOL,
        pathway_cassettes=CYTO_PATHWAY,
        compartment=Compartment.CYTOSOLIC,
        delta_integrated=True,
        plasmid=Plasmid(name="pYZ353", backbone="CEN/URA3", cargo="Ll_ilvD I433V"),
        markers=["hphMX", "kanMX", "HIS3", "ShBle", "URA3"],
        product=Product.ISOBUTANOL,
        titer=Titer(
            value_mg_l=227.0,
            sd_mg_l=13.0,
            carbon="15\\% glucose",
            evidence=Evidence.STATED,
            provenance=Provenance(
                artifact="paper",
                locator="main text, Ll_ilvD variants; Fig. 5c",
                quote=(
                    "The strain retransformed with the most active variant "
                    "Ll_ilvDI433V (YZy469) produces 227 +/- 13 mg/L of isobutanol "
                    "from 15% glucose"
                ),
            ),
        ),
        selected=True,
        axis="3",
        role="DHAD I433V",
        genotype=(
            r"YZy452, CEN URA3 plasmid "
            r"(P\psub{TDH3}-Ll\_ilvD\gsup{I433V}-T\psub{ADH1})"
        ),
        provenance=Provenance(
            artifact="si",
            locator="Supplementary Table 1, YZy469",
            quote=(
                "YZy469 YZy452, pYZ353 YZy452, CEN URA3 plasmid "
                "(PTDH3-Ll_ilvDI433V-TADH1)"
            ),
        ),
    ),
    # ------------------------------------------------------------------ #
    # The baseline of the selected series, and the strains held back.
    # ------------------------------------------------------------------ #
    Strain(
        jc_id="JC0049",
        mfi=r"$\sim$172, Supplementary Fig.~13b",
        paper_name="YZy452",
        parent="YZy449",
        deletions=["ilv3", "tma29"],
        biosensor=BIOSENSOR_ISOBUTANOL,
        pathway_cassettes=CYTO_PATHWAY,
        compartment=Compartment.CYTOSOLIC,
        delta_integrated=True,
        markers=["hphMX", "kanMX", "HIS3", "ShBle"],
        product=Product.ISOBUTANOL,
        titer=Titer(
            value_mg_l=310.0,
            sd_mg_l=15.0,
            carbon="15\\% galactose",
            evidence=Evidence.STATED,
            provenance=Provenance(
                artifact="paper",
                locator="main text, delta-integrated Ec_ilvC",
                quote=(
                    "the highest producing strain (YZy452) achieving 310 +/- 15 "
                    "mg/L isobutanol"
                ),
            ),
        ),
        run_titer=Titer(
            carbon="15\\% glucose",
            evidence=Evidence.NOT_REPORTED,
            qualitative=r"$\approx$0",
            derivation=(
                "shown rather than stated: Supplementary Fig. 13a plots this "
                "strain, and this strain carrying empty pYZ125 (YZy453), as "
                "zero-height bars on 15% glucose, and Supplementary Fig. 16 "
                "plots its parents YZy447 and YZy449 at zero on glucose "
                "against ~170 mg/L on galactose, with replicate points. No "
                "number is printed for any of them; the absolutes are in the "
                "Source Data file, which is not held"
            ),
            provenance=Provenance(
                artifact="si",
                locator=(
                    "Supplementary Fig. 13a, YZy452 and YZy453 control bars; "
                    "Supplementary Fig. 16, YZy447 and YZy449 on glucose"
                ),
                quote=(
                    "Titers obtained with the basal strain YZy452 (containing "
                    "the cytosolic isobutanol pathway with extra copies of "
                    "Ec_ilvCP2D1-A1 and galactose-inducible Ll_ilvD) with "
                    "(red) or without (blue) an empty vector"
                ),
            ),
        ),
        axis="3",
        role="baseline, no DHAD plasmid",
        prerequisite=(
            r"transform with empty \texttt{pYZ125}, which is the paper's own "
            r"YZy453"
        ),
        defer_reason=(
            r"not cultured for this run. It is the off state on glucose, "
            r"where Supplementary \mbox{Fig.~13a} plots it and its "
            r"empty-vector form at zero, and transforming it with empty "
            r"\texttt{pYZ125} would put that off state on SC-ura inside the "
            r"background two of the selected three already share"
        ),
        genotype=(
            r"\textit{ilv3}$\Delta$, \textit{tma29}$\Delta$, isobutanol biosensor, "
            r"\textit{ura3}::P\psub{TDH3}-AFT1-[P\psub{TEF1}-Bs\_alsS-"
            r"P\psub{TDH3}-Ec\_ilvC\gsup{P2D1-A1}]-P\psub{GAL10}-Ll\_ilvD, "
            r"$\delta$::Ec\_ilvC\gsup{P2D1-A1} $\times$ 2"
        ),
        provenance=Provenance(
            artifact="si",
            locator="Supplementary Table 1, YZy452",
            quote=(
                "YZy452 YZy449, (cassette from pYZ206) YZy449, delta-integration-"
                "PTDH3-Ec_ilvCP2D1-A1-TADH1-[PTEF1- Ec_ilvCP2D1-A1-TACT1]"
            ),
        ),
    ),
    Strain(
        jc_id="JC0053",
        paper_name="YZy502",
        parent="YZy487",
        deletions=["pdc1", "pdc5", "pdc6", "gal80"],
        biosensor=BIOSENSOR_ISOBUTANOL,
        pathway_cassettes=OPTO_CASSETTES,
        compartment=Compartment.CYTOSOLIC,
        delta_integrated=True,
        markers=["natMX", "HIS3", "ShBle"],
        product=Product.ISOBUTANOL,
        titer=Titer(
            carbon="2\\% glucose, dark",
            evidence=Evidence.NOT_REPORTED,
            derivation=(
                "its derivative YZy505, carrying 2mu pYZ350, is reported at "
                "681 +/- 29 mg/L"
            ),
            provenance=Provenance(
                artifact="paper",
                locator="Methods, applying the biosensor in optogenetic strains",
                quote=(
                    "The colony with the highest GFP fluorescence intensity, "
                    "corresponding to the highest isobutanol titer, was chosen as "
                    "the host strain (YZy502)"
                ),
            ),
        ),
        axis="",
        role="plasmid-free parent of the paper's best isobutanol strain",
        defer_reason=(
            "not cultured for this run. Triple \\textit{pdc}$\\Delta$ with "
            "\\gene{PDC1} restored only under a "
            "blue-light promoter, so growth and production are separate light "
            "phases and a light-shift response would sit on top of the production "
            "response"
        ),
        genotype=(
            r"\textit{pdc1}$\Delta$ \textit{pdc5}$\Delta$ \textit{pdc6}$\Delta$, "
            r"\textit{gal80}::biosensor, \textit{his3}::OptoINVRT7 "
            r"(EL222, P\psub{C120}-GAL80-ODCmut $\times$ 2, GAL4), "
            r"$\delta$::P\psub{C120}-PDC1, Ec\_ilvC\gsup{P2D1-A1}, "
            r"Ll\_ilvD\gsup{I433V}, Bs\_alsS"
        ),
        provenance=Provenance(
            artifact="si",
            locator="Supplementary Table 1, YZy502",
            quote=(
                "YZy502 YZy487, OptoEXP PDC1 and OptoINVRT7 cytosolic isobutanol "
                "pathway"
            ),
        ),
    ),
    Strain(
        jc_id="JC0046",
        paper_name="YZy148",
        parent=HOST,
        deletions=["bat1", "leu4", "leu9"],
        leu2_restored=True,
        biosensor=BIOSENSOR_ISOPENTANOL_BARE,
        product=Product.ISOPENTANOL,
        titer=Titer(
            carbon="15\\% glucose",
            evidence=Evidence.NOT_REPORTED,
            provenance=Provenance(
                artifact="paper",
                locator="Fig. 4c, basal strain",
                quote="Titers obtained from the basal strain YZy148",
            ),
        ),
        role="isopentanol host for the LEU4 library",
        defer_reason="not cultured for this run, and makes isopentanol",
        genotype=(
            r"\textit{his3}::HIS3-P\psub{LEU1}-yEGFP-T\psub{ADH1}, "
            r"\textit{bat1}$\Delta$, \textit{leu4}$\Delta$, \textit{leu9}$\Delta$, "
            r"\textit{leu2}::LEU2"
        ),
        provenance=Provenance(
            artifact="si",
            locator="Supplementary Table 1, YZy148",
            quote=(
                "bat1D, leu4D, leu9D, LEU2 restored, modified isopentanol-"
                "configured biosensor (cassette from pYZ24)"
            ),
        ),
    ),
    Strain(
        jc_id="JC0047",
        paper_name="YZy148 + LEU4 WT",
        parent="YZy148",
        deletions=["bat1", "leu4", "leu9"],
        leu2_restored=True,
        biosensor=BIOSENSOR_ISOPENTANOL_BARE,
        plasmid=Plasmid(name="pYZ149", backbone="CEN/URA3", cargo="LEU4 WT"),
        product=Product.ISOPENTANOL,
        titer=Titer(
            value_mg_l=201.0,
            carbon="15\\% glucose",
            evidence=Evidence.DERIVED,
            derivation="963 mg/L stated as 4.8 times the wild-type LEU4 titer",
            provenance=Provenance(
                artifact="paper",
                locator="main text, LEU4 variants; Fig. 4c",
                quote=(
                    "achieves the highest isopentanol titer (963 mg/L +/- 32 "
                    "mg/L), which is 4.8-times higher than the titer achieved by "
                    "overexpressing the wild-type LEU4"
                ),
            ),
        ),
        role="isopentanol reference arm",
        defer_reason="not cultured for this run, and makes isopentanol",
        genotype=r"YZy148, CEN URA3 plasmid (P\psub{TDH3}-LEU4-T\psub{ADH1})",
        provenance=Provenance(
            artifact="si",
            locator="Supplementary Table 2, pYZ149",
            quote="pYZ149 AmpR, CEN, URA3, PTDH3-LEU4-TADH1",
        ),
    ),
    Strain(
        jc_id="JC0048",
        paper_name="YZy148 + LEU4dS547",
        parent="YZy148",
        deletions=["bat1", "leu4", "leu9"],
        leu2_restored=True,
        biosensor=BIOSENSOR_ISOPENTANOL_BARE,
        plasmid=Plasmid(name="pYZ154", backbone="CEN/URA3", cargo="LEU4dS547"),
        product=Product.ISOPENTANOL,
        titer=Titer(
            value_mg_l=842.0,
            sd_mg_l=23.0,
            carbon="15\\% glucose",
            evidence=Evidence.STATED,
            provenance=Provenance(
                artifact="paper",
                locator="main text, LEU4 variants; Fig. 4c",
                quote=(
                    "significantly higher than the titer obtained with the "
                    "LEU4dS547 mutant previously described (842 mg/L +/- 23 mg/L; "
                    "P-value = 0.0021)"
                ),
            ),
        ),
        role="highest reported titer among the twelve",
        defer_reason="not cultured for this run, and makes isopentanol",
        genotype=(
            r"YZy148, CEN URA3 plasmid "
            r"(P\psub{TDH3}-LEU4$\Delta$S547-T\psub{ADH1})"
        ),
        provenance=Provenance(
            artifact="si",
            locator="Supplementary Table 2, pYZ154",
            quote="pYZ154 AmpR, CEN, URA3, PTDH3-LEU4dS547-TADH1",
        ),
    ),
    Strain(
        jc_id="JC0054",
        paper_name="SHy134",
        parent=HOST,
        deletions=["bat1", "leu4", "leu9"],
        leu2_restored=True,
        biosensor=BIOSENSOR_ISOPENTANOL_FULL,
        product=Product.ISOPENTANOL,
        titer=Titer(
            carbon="15\\% glucose",
            evidence=Evidence.NOT_REPORTED,
            provenance=Provenance(
                artifact="paper",
                locator="Fig. 1d, via SHy158 (SHy134 with empty vector)",
                quote="Strains used (from left to right): SHy187, SHy188, SHy192",
            ),
        ),
        role="isopentanol biosensor with LEU4dS547 integrated",
        defer_reason="not cultured for this run, and makes isopentanol",
        genotype=(
            r"\textit{his3}::HIS3-P\psub{LEU1}-yEGFP-T\psub{ADH1}-"
            r"P\psub{TPI1}-LEU4$\Delta$S547-T\psub{PGK1}, "
            r"\textit{bat1}$\Delta$, \textit{leu4}$\Delta$, \textit{leu9}$\Delta$, "
            r"\textit{leu2}::LEU2"
        ),
        provenance=Provenance(
            artifact="si",
            locator="Supplementary Table 1, SHy134",
            quote=(
                "bat1D, leu4D, leu9D, LEU2 restored, isopentanol-configured "
                "biosensor (cassette from pYZ25)"
            ),
        ),
    ),
]

JC_ORDER = [f"JC{n:04d}" for n in range(43, 55)]
SRC_LINE = (
    "%% SOURCE: experiments/W037-isobutanol-scrnaseq/scripts/strain_tables.py"
)
HEADER = "%% GENERATED FILE -- do not hand-edit.\n" + SRC_LINE + "\n"


def titer_legend(body: str, ncols: int, width: float = 0.98) -> str:
    """A legend row for the titer symbols a table actually uses.

    The symbols sit in the body, so their key belongs in the same box rather than
    in a caption the reader has to find, or worse in another table's caption. The
    row is emitted only for the symbols present, so a table with no derived value
    carries no dagger key.
    """
    parts = []
    if r"\textbf{" in body:
        parts.append(r"\textbf{bold} stated in the paper as a number")
    if r"\dagger}" in body:
        parts.append(
            r"$\dagger$ derived by dividing a stated fold change, so approximate "
            r"and without uncertainty"
        )
    if r"\ddagger" in body:
        parts.append(
            r"$\ddagger$ not a reported value: stated of the parent strains and "
            r"inferred here, with the reasoning in the prose beside the table"
        )
    if not parts:
        return ""
    note = r";\quad ".join(parts)
    # A paragraph column rather than ``l``, so a legend with three keys wraps
    # inside the table instead of running off the page. An ``l`` cell cannot
    # break, and nothing in the build warns loudly enough to catch it.
    return (
        f"\\multicolumn{{{ncols}}}{{@{{}}p{{{width}\\textwidth}}@{{}}}}"
        f"{{\\scriptsize {note}}} \\\\\n"
    )


def by_id() -> dict[str, Strain]:
    return {s.jc_id: s for s in STRAINS}


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #


def table_inventory() -> str:
    """Every strain on hand, in JC order, with what it makes and how much."""
    rows = []
    idx = by_id()
    for jc in JC_ORDER:
        s = idx[jc]
        mark = r"\checkmark" if s.selected else ""
        rows.append(
            " & ".join(
                [
                    s.jc_id,
                    s.paper_name,
                    s.product.value,
                    s.titer.render(),
                    s.titer.carbon or "--",
                    s.fixed_medium or "--",
                    mark,
                ]
            )
            + r" \\"
        )
    body = "\n".join(rows)
    return f"""{HEADER}\\begin{{table}}[H]\\centering
\\footnotesize
\\caption[Strains on hand]{{The twelve strains on hand, all of them
\\org{{Saccharomyces cerevisiae}} {HOST} derivatives. \\emph{{Titer}} is the
48\\,h high-cell-density value for the product named beside it, and the key
below the table says how each value is known.
Carbon source differs across the set and is not comparable between rows: the
three figures these numbers come from use 15\\% glucose, 15\\% galactose, and
2\\% glucose respectively. \\strain{{JC0049}} is the row where that matters
most: its 310\\,mg/L is a galactose value, and on glucose, which is what the
run uses, the same strain makes essentially nothing.
\\emph{{fixed in}} is the medium a strain was grown in before being fixed for
this run, and a dash means it was not cultured; six of the twelve exist as
fixed cells, which is the set the first run can draw on. The last column marks
the three selected.}}\\label{{tab:inventory}}
\\begin{{tabular}}{{lllllll}}
\\toprule
id & strain & product & titer (mg/L) & carbon & fixed in & first run \\\\
\\midrule
{body}
\\bottomrule
{titer_legend(body, 7)}\\end{{tabular}}
\\end{{table}}
"""


RUN_ORDER = ["JC0050", "JC0051", "JC0052", "JC0043"]


def table_selected() -> str:
    """Table 2: every fixed sample, with what it is.

    Ordered so the isogenic pair leads and the backgrounds stay together:
    YZy452 twice, then YZy91 twice, then YZy363 twice. The three recommended
    for the first run are bold, and the table carries all six so the choice
    can be made from it rather than from the recommendation.
    """
    idx = by_id()
    rows = []
    for jc in RUN_ORDER:
        st = idx[jc]
        assert st.fixed_medium, f"{jc} is not a fixed sample"
        plasmid = (
            rf"\texttt{{{st.plasmid.name}}}" if st.plasmid.is_present else "none"
        )
        cargo = st.plasmid.render() if st.plasmid.is_present else "--"
        titer = (st.run_titer or st.titer).render()
        rows.append(
            " & ".join(
                [
                    jc,
                    st.paper_name,
                    st.parent,
                    rf"{plasmid}\newline {cargo}" if st.plasmid.is_present else "none",
                    st.fixed_medium,
                    titer,
                    rf"{{\scriptsize {st.selected_desc}}}",
                ]
            )
            + r" \\[0.3em]"
        )
    body = "\n".join(rows)
    return f"""{HEADER}%% A longtable rather than a table[H] so it breaks rather than running past
%% the bottom margin if a description grows. Keep the descriptions to two or
%% three lines: this table is read across its rows, and a tall row defeats
%% that.
{{\\footnotesize
\\setlength{{\\tabcolsep}}{{3.5pt}}
\\begin{{longtable}}{{@{{}}>{{\\raggedright\\arraybackslash}}p{{0.055\\textwidth}}
  >{{\\raggedright\\arraybackslash}}p{{0.055\\textwidth}}
  >{{\\raggedright\\arraybackslash}}p{{0.09\\textwidth}}
  >{{\\raggedright\\arraybackslash}}p{{0.135\\textwidth}}
  >{{\\raggedright\\arraybackslash}}p{{0.05\\textwidth}}
  >{{\\raggedright\\arraybackslash}}p{{0.085\\textwidth}}
  >{{\\raggedright\\arraybackslash}}p{{0.40\\textwidth}}@{{}}}}
\\caption[The four to sequence]{{The four to sequence, as two isogenic pairs.
Within each pair the first row is the reference and the second is the same
strain carrying a different plasmid, so each pair has one candidate cause.
\\strain{{JC0050}} to \\strain{{JC0051}} is one codon of \\gene{{Ll\\_ilvD}} and
runs 3.1-fold up; \\strain{{JC0052}} to \\strain{{JC0043}} is the arrival of
\\gene{{ILV6}} and runs roughly 1.9-fold down. The two pairs are not equally
clean: \\strain{{JC0052}} carries no plasmid, so it needed uracil and was grown
in CSM, which puts a medium difference inside the second pair and none inside
the first. The five SC-ura samples kept plasmid selection through the
fermentation. Titers are 48\\,h values in 15\\% glucose, and the key below says
how each is known. Table~\\ref{{tab:contrasts}} expands these four into one row
per axis.}}\\label{{tab:selected}}\\\\
\\toprule
id & strain & back- ground & plasmid & med- ium & titer (mg/L) & description \\\\
\\midrule
\\endfirsthead
\\toprule
id & strain & back- ground & plasmid & med- ium & titer (mg/L) & description \\\\
\\midrule
\\endhead
{body}
\\bottomrule
{titer_legend(body, 7, 0.94)}\\end{{longtable}}}}
"""


def table_genotypes() -> str:
    """Full genotype of each selected strain, for the bench."""
    rows = []
    idx = by_id()
    for s in [idx[jc] for jc in JC_ORDER if idx[jc].selected]:
        rows.append(
            rf"\textbf{{{s.jc_id}}} & {s.paper_name} \\" + "\n"
            rf" & {{\scriptsize {s.genotype}}} \\" + "\n"
            rf" & {{\scriptsize markers: {', '.join(s.markers)}"
            rf" \quad medium: {s.media}}} \\"
        )
    body = "\n\\addlinespace\n".join(rows)
    return f"""{HEADER}\\begin{{table}}[H]\\centering
\\footnotesize
\\caption[Genotypes]{{Genotypes of the three, as Supplementary Table 1 of the
source paper gives them, with the selection markers and the growth medium each
one needs. Each row names its background first and then the plasmid, which is
all that separates \\strain{{JC0050}} from \\strain{{JC0051}}.
\\emph{{medium}} follows from the plasmid, and every one of the three carries a
URA3 plasmid, so every row reads SC-ura and the run needs one medium.
Section~\\ref{{sec:before}} carries what is still open, none of which stands
between these strains and a fermentation.}}\\label{{tab:genotypes}}
\\begin{{tabular}}{{@{{}}l >{{\\raggedright\\arraybackslash}}p{{0.86\\textwidth}}@{{}}}}
\\toprule
id & strain and genotype \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def table_deferred() -> str:
    """What is on hand but held back, and why. In JC order, not reason order.

    Nine rows is long enough that a reader looks a strain up rather than reading
    the column, and a numeric id is what they look it up by.
    """
    rows = []
    idx = by_id()
    for s in [
        idx[jc] for jc in JC_ORDER if not idx[jc].selected
    ]:
        rows.append(
            " & ".join(
                [
                    s.jc_id,
                    s.paper_name,
                    s.product.value,
                    s.titer.render(),
                    s.fixed_medium or "--",
                    f"{{\\scriptsize {s.defer_reason}}}",
                ]
            )
            + r" \\"
        )
    body = "\n\\addlinespace\n".join(rows)
    return f"""{HEADER}\\begin{{table}}[H]\\centering
\\footnotesize
\\caption[Held back]{{The eight held back. Six were never cultured, so they are
not available to this run at all: four make isopentanol rather than isobutanol
and \\strain{{JC0053}} needs a light schedule, which leaves \\strain{{JC0049}}
as the only one worth culturing next. The other two,
\\strain{{JC0044}} and \\strain{{JC0045}}, exist as fixed SC-ura cells and are
held back only because neither has an absolute titer in anything held, just
the ratio between them; they are the cheapest addition available if the Source
Data file is obtained. Section~\\ref{{sec:before}} says what each one waits on.
The key below the table says how each titer is
known.}}\\label{{tab:deferred}}
\\begin{{tabular}}{{lllllp{{0.36\\textwidth}}}}
\\toprule
id & strain & product & titer (mg/L) & fixed in & reason \\\\
\\midrule
{body}
\\bottomrule
{titer_legend(body, 6)}\\end{{tabular}}
\\end{{table}}
"""


class ContrastAxis(BaseModel):
    """One axis on which the three selected strains differ, or deliberately do not.

    Table 5 is this list transposed: one row per axis, one column per selected
    strain. Every cell is read from Supplementary Table 1 (strain genotypes) or
    Supplementary Table 2 (plasmid contents) of the source paper unless the
    ``locator`` says otherwise, so the table is a reading of the paper's own
    genotype records rather than a summary of them.
    """

    #: The row label.
    axis: str
    #: The cell for each selected strain, keyed by JC id.
    cells: dict[str, str]
    #: Where in the source paper the row was read from.
    locator: str
    #: True when the three agree on this axis, which is as informative as a
    #: difference: it is what the run holds constant.
    shared: bool = False


CONTRAST_AXES: list[ContrastAxis] = [
    ContrastAxis(
        axis="background",
        cells={
            "JC0050": "YZy452",
            "JC0043": "YZy91",
            "JC0051": "YZy452",
            "JC0052": "CEN.PK2-1C",
        },
        locator="Supplementary Table 1",
    ),
    ContrastAxis(
        axis="deletions",
        cells={
            "JC0050": r"\textit{ilv3}$\Delta$ \textit{tma29}$\Delta$",
            "JC0043": (
                r"\textit{bat1}$\Delta$ \textit{bat2}$\Delta$ "
                r"\textit{ilv6}$\Delta$"
            ),
            "JC0051": r"\textit{ilv3}$\Delta$ \textit{tma29}$\Delta$",
            "JC0052": r"\textit{bat1}$\Delta$ \textit{bat2}$\Delta$ \textit{ilv6}$\Delta$",
        },
        locator="Supplementary Table 1, YZy418/YZy443 and YZy91 rows",
    ),
    ContrastAxis(
        axis="where KIV is made",
        cells={
            "JC0050": "cytosol, engineered",
            "JC0043": "mitochondrion, native",
            "JC0051": "cytosol, engineered",
            "JC0052": "mitochondrion, native",
        },
        locator=(
            "Supplementary Table 1; the pYZ196 cassette is cytosolic and "
            "carries no mitochondrial targeting sequence, while YZy91 has no "
            "engineered pathway at all"
        ),
    ),
    ContrastAxis(
        axis="heterologous genes in the genome",
        cells={
            "JC0050": (
                r"\gene{Bs\_alsS}, \gene{Ec\_ilvC}\gsup{P2D1-A1} at "
                r"\gene{ura3} plus extra $\delta$-integrated copies, "
                r"P\psub{GAL10}-\gene{Ll\_ilvD}"
            ),
            "JC0043": "none",
            "JC0051": (
                r"\gene{Bs\_alsS}, \gene{Ec\_ilvC}\gsup{P2D1-A1} at "
                r"\gene{ura3} plus extra $\delta$-integrated copies, "
                r"P\psub{GAL10}-\gene{Ll\_ilvD}"
            ),
            "JC0052": "none",
        },
        locator="Supplementary Table 1, YZy447 and YZy452 rows",
    ),
    ContrastAxis(
        axis="other integrated change",
        cells={
            "JC0050": r"P\psub{TDH3}-\gene{AFT1}",
            "JC0043": "none",
            "JC0051": r"P\psub{TDH3}-\gene{AFT1}",
            "JC0052": "none",
        },
        locator="Supplementary Table 1, YZy447 row",
    ),
    ContrastAxis(
        axis="plasmid cargo",
        cells={
            "JC0050": r"\gene{Ll\_ilvD} wild type",
            "JC0043": r"\gene{ILV6} wild type",
            "JC0051": r"\gene{Ll\_ilvD}\gsup{I433V}",
            "JC0052": "none, plasmid free",
        },
        locator="Supplementary Table 2, pYZ126, pYZ127 and pYZ353 rows",
    ),
    ContrastAxis(
        axis="what the cargo does",
        cells={
            "JC0050": "supplies the missing dehydratase",
            "JC0043": "restores valine feedback inhibition",
            "JC0051": "supplies a better dehydratase",
            "JC0052": "--",
        },
        locator=(
            "the enzyme each gene encodes, with the effect on titer read from "
            "Fig. 5c and Supplementary Fig. 6b"
        ),
    ),
    ContrastAxis(
        axis="direction of that effect",
        cells={
            "JC0050": "reference",
            "JC0043": r"down, $\sim$0.55$\times$ its parent",
            "JC0051": r"up, 3.1$\times$ \strain{JC0050}",
            "JC0052": r"reference for \strain{JC0043}",
        },
        locator="Fig. 5c for the 3.1-fold; Supplementary Fig. 6b bars for YZy91",
    ),
    ContrastAxis(
        axis="inducible elements",
        cells={
            "JC0050": r"P\psub{GAL10}, off on glucose",
            "JC0043": "none",
            "JC0051": r"P\psub{GAL10}, off on glucose",
            "JC0052": "none",
        },
        locator="Supplementary Table 1, YZy447 row",
    ),
    ContrastAxis(
        axis="light-responsive elements",
        cells={"JC0050": "none", "JC0043": "none", "JC0051": "none", "JC0052": "none"},
        locator="Supplementary Table 1; the optogenetic parts are in YZy502",
        shared=True,
    ),
    ContrastAxis(
        axis="biosensor",
        cells={
            "JC0050": r"isobutanol-configured, at \gene{HIS3}",
            "JC0043": r"isobutanol-configured, at \gene{HIS3}",
            "JC0051": r"isobutanol-configured, at \gene{HIS3}",
            "JC0052": r"isobutanol-configured, at \gene{HIS3}",
        },
        locator="Supplementary Table 1, cassette from pYZ16",
        shared=True,
    ),
    ContrastAxis(
        axis="plasmid backbone",
        cells={
            "JC0050": "CEN, URA3",
            "JC0043": "CEN, URA3",
            "JC0051": "CEN, URA3",
            "JC0052": "none",
        },
        locator="Supplementary Table 2",
    ),
    ContrastAxis(
        axis="medium it was grown in",
        cells={
            "JC0050": "SC-ura",
            "JC0043": "SC-ura",
            "JC0051": "SC-ura",
            "JC0052": "CSM",
        },
        locator="reported by colleagues, 2026-12-02; not from the paper",
    ),
]


def table_contrasts() -> str:
    """Table 5: what separates the three, axis by axis."""
    order = RUN_ORDER
    by_id = {s.jc_id: s for s in STRAINS}
    head = " & ".join(
        [""] + [rf"\strain{{{j}}}, {by_id[j].paper_name}" for j in order]
    )
    rows = []
    for ax in CONTRAST_AXES:
        label = rf"\textit{{{ax.axis}}}" if ax.shared else ax.axis
        cells = [f"{{\\scriptsize {ax.cells[j]}}}" for j in order]
        rows.append("  " + " & ".join([label] + cells) + r" \\")
    body = "\n".join(rows)
    return rf"""%% GENERATED by experiments/W037-isobutanol-scrnaseq/scripts/strain_tables.py
%% SOURCE: the CONTRAST_AXES records in that script; each axis carries the
%% locator it was read from. Do not hand-edit.
\begin{{table}}[H]
\centering\footnotesize
\caption[What separates the three]{{What separates the three, axis by axis.
Rows in \textit{{italic}} are the axes on which all four agree, which is what
the run holds constant: one host, one biosensor configuration at one locus,
and no light-responsive element anywhere. Every other row is a difference.
Read the table as two pairs. \strain{{JC0050}} and \strain{{JC0051}} differ on
one row only, the plasmid cargo, and there by a single amino acid;
\strain{{JC0052}} and \strain{{JC0043}} differ on the plasmid rows and, because
the one without a plasmid needed uracil, on the medium row as well. Across the
two pairs almost every row differs. KIV is
$\alpha$-ketoisovalerate, the branch point both routes converge
on.}}\label{{tab:contrasts}}
\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{tabular}}{{@{{}}>{{\raggedright\arraybackslash}}p{{0.145\textwidth}}
  >{{\raggedright\arraybackslash}}p{{0.205\textwidth}}
  >{{\raggedright\arraybackslash}}p{{0.205\textwidth}}
  >{{\raggedright\arraybackslash}}p{{0.185\textwidth}}
  >{{\raggedright\arraybackslash}}p{{0.195\textwidth}}@{{}}}}
\toprule
{head} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


TABLES = {
    "t1-inventory.tex": table_inventory,
    "t2-selected.tex": table_selected,
    "t3-genotypes.tex": table_genotypes,
    "t4-deferred.tex": table_deferred,
    "t5-contrasts.tex": table_contrasts,
}

DOC_DIR = "notes-tex/wet-lab/w037-isobutanol-scrnaseq"


def verify() -> int:
    """Recompute the sha256 of each source PDF and compare to the pin."""
    bad = 0
    for key, rec in SOURCE_ARTIFACTS.items():
        path = rec["path"]
        if not osp.exists(path):
            print(f"MISSING  {key}: {path}")
            bad += 1
            continue
        with open(path, "rb") as fh:
            got = hashlib.sha256(fh.read()).hexdigest()
        ok = got == rec["sha256"]
        print(f"{'OK      ' if ok else 'MISMATCH'} {key}  {got}")
        bad += 0 if ok else 1
    return bad


def verify_mirror() -> int:
    """Compare the pinned hashes against what tc-lit holds for this key.

    ``verify`` only proves the local file still matches what was read. This
    proves the artifact read here is the one the literature mirror holds, which
    is the claim the document actually makes. A mirror that cannot be reached is
    a failure rather than a skip, because a silent skip would let the claim go
    unchecked exactly when it stops being true.
    """
    import json
    import urllib.request

    from dotenv import load_dotenv

    load_dotenv()
    url = os.environ.get("TC_LIT_URL", "").rstrip("/")
    api_key = os.environ.get("TC_LIT_API_KEY", "")
    if not url or not api_key:
        print("TC_LIT_URL / TC_LIT_API_KEY not set; cannot reach the mirror")
        return 1

    req = urllib.request.Request(
        f"{url}/keys/{CITATION_KEY}/files", headers={"X-API-Key": api_key}
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.load(resp)
    rows = payload if isinstance(payload, list) else payload.get("files", [])
    by_path = {r["path"]: r.get("sha256", "") for r in rows}

    bad = 0
    for key, rec in SOURCE_ARTIFACTS.items():
        want_path = rec["mirror_path"]
        mirrored = by_path.get(want_path)
        if mirrored is None:
            print(f"ABSENT   {key}: {want_path} not served under {CITATION_KEY}")
            bad += 1
            continue
        ok = mirrored == rec["sha256"]
        print(f"{'MATCH   ' if ok else 'DIVERGED'} {key}  {want_path}  {mirrored}")
        bad += 0 if ok else 1
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--verify",
        action="store_true",
        help="recompute source PDF hashes and exit",
    )
    ap.add_argument(
        "--verify-mirror",
        action="store_true",
        help="compare the pinned hashes against what tc-lit serves, and exit",
    )
    ap.add_argument("--doc-dir", default=DOC_DIR)
    args = ap.parse_args()

    if args.verify:
        raise SystemExit(verify())
    if args.verify_mirror:
        raise SystemExit(verify_mirror())

    out_dir = osp.join(args.doc_dir, "tables")
    for name, fn in TABLES.items():
        path = osp.join(out_dir, name)
        with open(path, "w") as fh:
            fh.write(fn())
        print(f"wrote {path}")

    n_sel = sum(1 for s in STRAINS if s.selected)
    print(f"{len(STRAINS)} strains, {n_sel} selected, host {HOST}")


if __name__ == "__main__":
    main()
