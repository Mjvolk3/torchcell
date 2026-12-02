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
        paper_name="YZy91",
        parent=HOST,
        deletions=["bat1", "bat2", "ilv6"],
        biosensor=BIOSENSOR_ISOBUTANOL,
        markers=["hphMX", "kanMX", "natMX", "HIS3"],
        product=Product.ISOBUTANOL,
        titer=Titer(
            carbon="15\\% glucose",
            evidence=Evidence.NOT_REPORTED,
            provenance=Provenance(
                artifact="paper",
                locator="Fig. 3b, control bars",
                quote=(
                    "Titers obtained from YZy91 with (red) or without (blue) an "
                    "empty vector"
                ),
            ),
        ),
        axis="1",
        role="ilv6 deletion state",
        defer_reason=(
            r"a background of its own: no engineered pathway, and the only "
            r"strain on hand that shares its deletions is \strain{JC0043}, "
            r"whose \gene{ILV6} is an add-back rather than a wild type. Its "
            r"own glucose titer is a \mbox{Fig.~3b} control bar"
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
        axis="1",
        role="ILV6 add-back",
        defer_reason=(
            r"its pair with \strain{JC0052} varies feedback control, not "
            r"pathway capacity, and compares \textit{ilv6}$\Delta$ against "
            r"\gene{ILV6} driven by P\psub{TDH3} rather than against a "
            r"wild-type level"
        ),
        genotype=r"YZy91, CEN URA3 plasmid (P\psub{TDH3}-ILV6-T\psub{ADH1})",
        provenance=Provenance(
            artifact="si",
            locator="Supplementary Table 1, YZy311",
            quote="YZy311 YZy91, pYZ127 YZy91, CEN URA3 plasmid (PTDH3-ILV6-TADH1)",
        ),
    ),
    Strain(
        jc_id="JC0044",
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
                "inferred, not stated for this strain: the paper states it of "
                "the parents YZy447 and YZy449, and YZy452 keeps the same "
                "P_GAL10-Ll_ilvD as its only chromosomal DHAD, so glucose "
                "represses the one enzyme the route needs. Its own glucose "
                "value appears only as the Fig. 5b and 5c control bar"
            ),
            provenance=Provenance(
                artifact="paper",
                locator=(
                    "Methods, strains with cytosolic isobutanol pathway; "
                    "Fig. 5b and 5c control bars"
                ),
                quote=(
                    "Both YZy447 and YZy449 make ~170 mg/L of isobutanol in "
                    "fermentations using galactose as carbon source but are "
                    "unable to make isobutanol from glucose"
                ),
            ),
        ),
        selected=True,
        axis="3",
        role="baseline, no DHAD plasmid",
        prerequisite=(
            r"transform with empty \texttt{pYZ125}, which is the paper's own "
            r"YZy453"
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
            "triple \\textit{pdc}$\\Delta$ with \\gene{PDC1} restored only under a "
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
        defer_reason="makes isopentanol, not isobutanol",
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
        defer_reason="makes isopentanol, not isobutanol",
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
        defer_reason="makes isopentanol, not isobutanol",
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
        defer_reason="makes isopentanol, not isobutanol",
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


def titer_legend(body: str, ncols: int) -> str:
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
        f"\\multicolumn{{{ncols}}}{{@{{}}p{{0.98\\textwidth}}@{{}}}}"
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
most, because its 310\\,mg/L is a galactose value and the run is on glucose,
where it is the baseline of Table~\\ref{{tab:selected}} rather than the highest
producer on hand. The last column marks the three selected for the first
run.}}\\label{{tab:inventory}}
\\begin{{tabular}}{{llllll}}
\\toprule
id & strain & product & titer (mg/L) & carbon & first run \\\\
\\midrule
{body}
\\bottomrule
{titer_legend(body, 6)}\\end{{tabular}}
\\end{{table}}
"""


def table_selected() -> str:
    """The three, as one background carrying three states of one plasmid.

    Ordered by JC id, which is also the order of the titer ladder, so the table
    reads from the baseline upward. The plasmid cell names the plasmid and its
    cargo together, because the backbone is the same in every row and the cargo
    is the only thing that differs.
    """
    idx = by_id()
    rows = []
    for jc in JC_ORDER:
        s = idx[jc]
        if not s.selected:
            continue
        plasmid = (
            rf"\texttt{{{s.plasmid.name}}}, {s.plasmid.render()}"
            if s.plasmid.is_present
            else "none"
        )
        titer = (s.run_titer or s.titer).render()
        rows.append(
            " & ".join(
                [
                    s.jc_id,
                    s.paper_name,
                    plasmid,
                    s.media,
                    f"{{\\scriptsize {s.prerequisite or '--'}}}",
                    titer,
                ]
            )
            + r" \\"
        )
    body = "\n\\addlinespace\n".join(rows)
    return f"""{HEADER}\\begin{{table}}[H]\\centering
\\footnotesize
\\caption[The three selected]{{The three selected: one background carrying
three states of one plasmid. All three are YZy452, which is
\\textit{{ilv3}}$\\Delta$ \\textit{{tma29}}$\\Delta$ with the cytosolic
isobutanol pathway and the isobutanol-configured biosensor at \\gene{{HIS3}},
so the plasmid is the only thing that differs between rows and a measured
difference is attributable to it. Every plasmid is the same CEN \\gene{{URA3}}
backbone and differs only in cargo, which is why the three share one medium
once \\strain{{JC0049}} carries the empty vector; \\emph{{medium}} is what each
strain needs as held, and \\emph{{before the run}} is what closes the gap.
Titers are 48\\,h high-cell-density values in 15\\% glucose, the carbon source
of the run, which for \\strain{{JC0049}} is not the carbon source of its
headline value in Table~\\ref{{tab:inventory}}.
The key below the table says how each titer is known.}}\\label{{tab:selected}}
\\begin{{tabular}}{{llllp{{0.26\\textwidth}}r}}
\\toprule
id & strain & plasmid & medium & before the run & titer (mg/L) \\\\
\\midrule
{body}
\\bottomrule
{titer_legend(body, 6)}\\end{{tabular}}
\\end{{table}}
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
one needs. The first row is the background the other two are built on, so what
follows it in those rows is the plasmid and nothing else.
\\emph{{medium}} follows from the plasmid: a strain carrying a
URA3 plasmid is held on SC-ura, and \\strain{{JC0049}}, which carries none,
needs uracil instead. Section~\\ref{{sec:before}} treats that mismatch, which is the one
thing in this list that has to be fixed before the strains are
grown.}}\\label{{tab:genotypes}}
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
    for s in [idx[jc] for jc in JC_ORDER if not idx[jc].selected]:
        rows.append(
            " & ".join(
                [
                    s.jc_id,
                    s.paper_name,
                    s.product.value,
                    s.titer.render(),
                    f"{{\\scriptsize {s.defer_reason}}}",
                ]
            )
            + r" \\"
        )
    body = "\n\\addlinespace\n".join(rows)
    return f"""{HEADER}\\begin{{table}}[H]\\centering
\\footnotesize
\\caption[Held back]{{The nine held back from the first run, with the reason in
each case. Four make isopentanol rather than isobutanol and
\\strain{{JC0053}} needs a light schedule, which are reasons of protocol. The
other four are isobutanol strains that ferment the same 15\\% glucose as the
selected three: they are held back because of what can be concluded from them,
not because they cannot be grown. Two of them have no absolute titer in the
artifacts held, and the other two form a pair that varies feedback control in a
background with no engineered pathway. Section~\\ref{{sec:selection}} argues
that choice.
The key below the table says how each titer is known.}}\\label{{tab:deferred}}
\\begin{{tabular}}{{llllp{{0.42\\textwidth}}}}
\\toprule
id & strain & product & titer (mg/L) & reason \\\\
\\midrule
{body}
\\bottomrule
{titer_legend(body, 5)}\\end{{tabular}}
\\end{{table}}
"""


TABLES = {
    "t1-inventory.tex": table_inventory,
    "t2-selected.tex": table_selected,
    "t3-genotypes.tex": table_genotypes,
    "t4-deferred.tex": table_deferred,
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
