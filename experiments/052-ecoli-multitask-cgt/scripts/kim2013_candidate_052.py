# experiments/052-ecoli-multitask-cgt/scripts/kim2013_candidate_052.py
# [[experiments.052-ecoli-multitask-cgt.scripts.kim2013_candidate_052]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/052-ecoli-multitask-cgt/scripts/kim2013_candidate_052
"""Assess Kim et al. 2013 as a proposed addition to the experiment-052 dataset set.

**This is a candidate assessment for a proposal, not a dataset loader.** Nothing here
writes a torchcell store, emits a record, or touches the schema. It reads the released
supplementary spreadsheet from a local cache, measures what the release actually
contains, and reports whether the dataset would do for 052 what the proposal claims.
Admitting it is a separate act that goes through the dataset-addition process.

Kim, Kim, Jeong, Shin, Shin, Yang, Kweon, Jung, Kim, Yoon and Kim 2013, "Genome-wide
analysis of redox reactions reveals metabolic engineering targets for D-lactate
overproduction in Escherichia coli", *Metabolic Engineering* 18:44-52,
doi:10.1016/j.ymben.2013.03.004. Supplementary Table 1 releases, per strain, the
fermentation profile of 472 anaerobically cultured Keio single-gene deletions plus the
BW25113 parent: OD600, residual glucose, and acetate, ethanol, formate, lactate and
succinate in mM.

The measurements, all from those bytes unless marked otherwise:

* strains and products, and the range and log2 standard deviation of each product;
* carbon recovery per strain, as
  ``(2*acetate + 2*ethanol + 1*formate + 3*lactate + 4*succinate) / (6 * 50 mM)``. The
  50 mM is the paper's own: "D-glucose = 9 g (final 50 mM)". Full consumption is an
  ASSUMPTION, supported by the release's residual-glucose column, which this script
  counts. Yeast extract at 5 g/L is a second carbon source the denominator ignores, so
  a recovery slightly above 1 is expected;
* the correlation of each product with OD600, which is what says whether the target is
  a growth proxy;
* the overlap of its genes with each of the nine datasets of experiment 052 and with
  the genes of iML1515, joined on b-numbers, JW ids or BW25113 locus tags as each store
  names its genes;
* the iML1515 exchange reaction of each product.

Cache and provenance. The four ``mmc`` files live under
``$DATA_ROOT/data/torchcell/experiments/052-ecoli-multitask-cgt/kim2013_candidate/``
with a ``retrieval.json`` recording the source URL, the sha256 and the retrieval date.
Every read verifies the sha256 against the pin below and raises on a mismatch; a file
that is absent is fetched once from the recorded URL and accepted only at that hash.

Writes ``experiments/052-ecoli-multitask-cgt/results/kim2013_candidate_052.json``, the
figure ``kim2013_candidate``, and the table ``dataset_additions_table.tex``.

    PYTHONPATH=$PWD python experiments/052-ecoli-multitask-cgt/scripts/kim2013_candidate_052.py
"""

from __future__ import annotations

import hashlib
import json
import os
import os.path as osp
import re
import subprocess
import tempfile
import urllib.request
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict
from scipy import stats

from torchcell.graph.ecoli_graph import MG1655_ASSEMBLY_SET
from torchcell.metabolism.ecoli_gem import load_ecoli_gem
from torchcell.sequence.genome.ecoli import EcoliK12BW25113Genome
from torchcell.sequence.genome.registry import ECOLI_K12_BW25113 as BW25113_ASSEMBLY_SET
from torchcell.sequence.genome.standard import load_genome
from torchcell.utils import (
    PANEL_WIDTHS_MM,
    PLOT_PALETTE,
    apply_paper_style,
    mm_to_in,
    panel_label,
    savefig_true_size_svg,
)

load_dotenv()

DATA_ROOT = os.environ["DATA_ROOT"]
EXPERIMENT_ROOT = os.environ["EXPERIMENT_ROOT"]
ASSET_IMAGES_DIR = os.environ["ASSET_IMAGES_DIR"]
EXPERIMENT = osp.join(EXPERIMENT_ROOT, "052-ecoli-multitask-cgt")
RESULTS = osp.join(EXPERIMENT, "results")
REPO = osp.dirname(EXPERIMENT_ROOT.rstrip("/"))
DOC = osp.join(REPO, "notes-tex", "multimodal", "052-ecoli-multitask-cgt")
IMAGES = osp.join(ASSET_IMAGES_DIR, "052-ecoli-multitask-cgt")
STORES = osp.join(DATA_ROOT, "data", "torchcell")
CACHE = osp.join(STORES, "experiments", "052-ecoli-multitask-cgt", "kim2013_candidate")
MIRROR = osp.join(DATA_ROOT, "torchcell-library")

CITATION_KEY = "kimGenomewideAnalysisRedox2013"
DOI = "10.1016/j.ymben.2013.03.004"
#: Elsevier's article identifier, from CrossRef's alternative-id for the DOI. The four
#: supplements are served at this path on the publisher's open content CDN.
ELSEVIER_PII = "S1096717613000359"
URL_TEMPLATE = "https://ars.els-cdn.com/content/image/1-s2.0-{pii}-{name}"
RETRIEVED = "2026-12-29"
#: file name -> (sha256, bytes, what the file holds). First observed 2026-12-28 and
#: re-fetched from the URL above on 2026-12-29 with identical bytes.
SUPPLEMENTS: dict[str, tuple[str, int, str]] = {
    "mmc1.xlsx": (
        "c942294663dd0b9d6dfdac894a1b17aea4a1ac2327124041061c67fbb5b28677",
        313129,
        "Supplementary Table 1: fermentation profiles of the 472 single-gene knockout "
        "strains and the BW25113 parent",
    ),
    "mmc2.xls": (
        "48f170ed48937b7f83880a542f00a86af69956707c3086b38025695855f9e6a4",
        193024,
        "Supplementary Table 2: the wet-lab screen against iJO1366 in-silico predictions",
    ),
    "mmc3.xlsx": (
        "a895d409b1da06c14ff1baf4f01f88f1a47d4d4bb73c6f25b8c2f8547ca58c76",
        259589,
        "Supplementary Table 3: enantiomeric purity of the released lactate",
    ),
    "mmc4.xlsx": (
        "61ebc05b2342145985889b81ee4062a46782e06cbf3928de9f85c60dbf4ffab2",
        13879,
        "Supplementary Table 4: the six selected single mutants in triplicate",
    ),
}

#: Columns of Supplementary Table 1, in the order the sheet writes them.
COLUMNS = [
    "strain",
    "locus",
    "gene",
    "function",
    "od600",
    "glucose",
    "acetate",
    "ethanol",
    "formate",
    "lactate",
    "succinate",
]
PRODUCTS = ("lactate", "succinate", "acetate", "formate", "ethanol")
#: Carbons per molecule, for the carbon balance.
CARBONS = {"acetate": 2, "ethanol": 2, "formate": 1, "lactate": 3, "succinate": 4}
#: The paper's own glucose charge, quoted in the module docstring.
GLUCOSE_MM = 50.0
GLUCOSE_CARBONS = 6
#: Product -> the iML1515 metabolite the release's name refers to. D-lactate because
#: Supplementary Table 3 confirms the enantiomer.
PRODUCT_METABOLITE = {
    "lactate": "lac__D",
    "succinate": "succ",
    "acetate": "ac",
    "formate": "for",
    "ethanol": "etoh",
}

#: Dataset -> (dev store, the namespace its gene_set.json is written in).
STORE_NAMESPACE: dict[str, tuple[str, str]] = {
    "MetabolomeRapp2026Dataset": ("metabolome_rapp2026", "b_number"),
    "GrowthAucRapp2026Dataset": ("growth_auc_rapp2026", "b_number"),
    "TargetedMetabolomeRapp2026Dataset": ("targeted_metabolome_rapp2026", "b_number"),
    "CrispriGeneFitnessWang2018Dataset": ("crispri_gene_fitness_wang2018", "b_number"),
    "MetabolomeFuhrer2017Dataset": ("metabolome_fuhrer2017", "jw_id"),
    "GrowthRateCampos2018Dataset": ("ecoli_growth_rate_campos2018", "bw25113_locus"),
    "MorphologyCampos2018Dataset": ("ecoli_morphology_campos2018", "bw25113_locus"),
    "GrowthYieldBaba2006Dataset": ("growth_yield_baba2006", "b_number"),
    "GeneEssentialityBaba2006Dataset": ("gene_essentiality_baba2006", "jw_id"),
}

#: Quotes this script re-locates in files it can point at, so a table row that is "read
#: from the paper" names the bytes it was read from. path -> the verbatim string.
QUOTES: dict[str, str] = {
    osp.join(
        MIRROR,
        "anglada-girottoCombiningCRISPRiMetabolomics2022",
        "ocr/mineru-4.2.3-standard/paper.md",
    ): "a reference map of metabolic changes from CRISPR interference (CRISPRi) with "
    "352 genes in all major essential biological processes",
    osp.join(
        MIRROR,
        "mateusFunctionalProteomeLandscape2020",
        "ocr/mineru-4.2.3-standard/paper.md",
    ): "2,420 samples (121 mutants × 2 replicates × 10 temperatures)",
    osp.join(
        REPO, "torchcell/datasets/ecoli/rapp2026_platforms.py"
    ): "Table S2 releases 4,545 strain",
}

#: Fuhrer 2017's released growth rates, in the raw mirror, counted rather than quoted.
FUHRER_EV1A = osp.join(
    DATA_ROOT, "torchcell-raw", "fuhrerGenomewideLandscapeGene2017", "data", "si2.xlsx"
)


class ProductStats(BaseModel):
    """What one released fermentation product looks like over the 472 strains."""

    model_config = ConfigDict(extra="forbid")

    product: str
    n_strains: int
    wild_type_mm: float
    minimum_mm: float
    median_mm: float
    maximum_mm: float
    fold_range: float
    sd_log2: float
    pearson_with_od600: float
    pearson_log2_with_od600: float
    spearman_with_od600: float
    bigg_metabolite: str
    iml1515_exchange: str | None


def sha256_of(path: str) -> str:
    """The sha256 of a file on disk."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_cache() -> dict[str, Any]:
    """Fill the cache from the recorded URLs if need be, verify it, write retrieval.json."""
    os.makedirs(CACHE, exist_ok=True)
    records = []
    for name, (expected, nbytes, holds) in SUPPLEMENTS.items():
        path = osp.join(CACHE, name)
        url = URL_TEMPLATE.format(pii=ELSEVIER_PII, name=name)
        if not osp.exists(path):
            request = urllib.request.Request(
                url, headers={"User-Agent": "python-urllib"}
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = response.read()
            with open(path, "wb") as handle:
                handle.write(payload)
        observed = sha256_of(path)
        if observed != expected:
            raise ValueError(
                f"{path}: sha256 {observed} is not the pinned {expected}. The cached "
                f"bytes are not the released bytes this assessment was measured on."
            )
        if osp.getsize(path) != nbytes:
            raise ValueError(f"{path}: {osp.getsize(path)} bytes, pinned {nbytes}")
        records.append(
            {
                "file": name,
                "source_url": url,
                "retrieval_method": "direct_url",
                "retrieval_command": f"curl -o {name} {url}",
                "sha256": expected,
                "nbytes": nbytes,
                "retrieved_at": RETRIEVED,
                "holds": holds,
            }
        )
    payload = {
        "citation_key": CITATION_KEY,
        "doi": DOI,
        "elsevier_pii": ELSEVIER_PII,
        "note": "A candidate assessment's cache, not a raw-data mirror. If this "
        "dataset is admitted, these files are deposited in "
        "$DATA_ROOT/torchcell-raw/<citation_key>/ with a manifest, and the loader "
        "reads them from there.",
        "files": records,
    }
    with open(osp.join(CACHE, "retrieval.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1)
    return payload


def read_table_one() -> tuple[pd.DataFrame, pd.Series]:
    """The 472 mutant rows and the BW25113 parent row of Supplementary Table 1."""
    frame = pd.read_excel(
        osp.join(CACHE, "mmc1.xlsx"),
        sheet_name="Supplementary Table 1",
        header=None,
        skiprows=3,
    )
    frame.columns = COLUMNS
    frame = frame.dropna(subset=["strain"])
    frame["strain"] = frame["strain"].astype(str).str.strip()
    wild_type = frame[frame["strain"] == "BW25113"]
    if len(wild_type) != 1:
        raise ValueError(f"expected one BW25113 row, found {len(wild_type)}")
    mutants = frame[frame["strain"].str.match(r"^JW\d+$")].copy()
    for column in ("od600", *PRODUCTS):
        mutants[column] = pd.to_numeric(mutants[column], errors="coerce")
    mutants["locus"] = mutants["locus"].astype(str).str.strip()
    return mutants, wild_type.iloc[0]


def product_stats(
    mutants: pd.DataFrame, wild_type: pd.Series, exchanges: set[str]
) -> list[ProductStats]:
    """Range, spread and growth correlation of each released product."""
    out: list[ProductStats] = []
    od600 = mutants["od600"].to_numpy(dtype=float)
    for product in PRODUCTS:
        values = mutants[product].to_numpy(dtype=float)
        keep = np.isfinite(values) & np.isfinite(od600) & (values > 0)
        metabolite = PRODUCT_METABOLITE[product]
        exchange = f"EX_{metabolite}_e"
        out.append(
            ProductStats(
                product=product,
                n_strains=int(np.isfinite(values).sum()),
                wild_type_mm=float(wild_type[product]),
                minimum_mm=float(np.nanmin(values)),
                median_mm=float(np.nanmedian(values)),
                maximum_mm=float(np.nanmax(values)),
                fold_range=float(np.nanmax(values) / np.nanmin(values[values > 0])),
                sd_log2=float(np.std(np.log2(values[values > 0]), ddof=1)),
                pearson_with_od600=float(
                    stats.pearsonr(values[keep], od600[keep]).statistic
                ),
                pearson_log2_with_od600=float(
                    stats.pearsonr(np.log2(values[keep]), od600[keep]).statistic
                ),
                spearman_with_od600=float(
                    stats.spearmanr(values[keep], od600[keep]).statistic
                ),
                bigg_metabolite=metabolite,
                iml1515_exchange=exchange if exchange in exchanges else None,
            )
        )
    return out


def carbon_recovery(mutants: pd.DataFrame) -> dict[str, Any]:
    """The carbon balance of each strain, and how tightly it closes."""
    carbon = sum(
        CARBONS[product] * mutants[product].to_numpy(dtype=float)
        for product in PRODUCTS
    )
    recovery = carbon / (GLUCOSE_CARBONS * GLUCOSE_MM)
    finite = recovery[np.isfinite(recovery)]
    residual = mutants["glucose"].astype(str).str.strip().str.upper()
    return {
        "formula": "(2*acetate + 2*ethanol + 1*formate + 3*lactate + 4*succinate) / "
        f"({GLUCOSE_CARBONS} * {GLUCOSE_MM} mM)",
        "glucose_quote": "D-glucose = 9 g (final 50 mM)",
        "assumption": "the glucose charge is fully consumed; yeast extract at 5 g/L is "
        "a second carbon source the denominator ignores, so a recovery slightly above "
        "1 is expected",
        "n_strains": int(finite.size),
        "mean": float(finite.mean()),
        "sd": float(finite.std(ddof=1)),
        "median": float(np.median(finite)),
        "q1": float(np.percentile(finite, 25)),
        "q3": float(np.percentile(finite, 75)),
        "n_between_0_90_and_1_20": int(((finite >= 0.90) & (finite <= 1.20)).sum()),
        "n_strains_with_residual_glucose_not_detected": int((residual == "ND").sum()),
        "n_strains_with_a_numeric_residual_glucose": int(
            pd.to_numeric(mutants["glucose"], errors="coerce").notna().sum()
        ),
    }


def gene_overlap(mutants: pd.DataFrame) -> dict[str, Any]:
    """How many of Kim's strains each 052 dataset and iML1515 also carry."""
    b_numbers = set(mutants["locus"])
    jw_ids = set(mutants["strain"])
    bw25113 = load_genome(BW25113_ASSEMBLY_SET)
    if not isinstance(bw25113, EcoliK12BW25113Genome):
        raise TypeError(f"{BW25113_ASSEMBLY_SET} did not load the BW25113 genome")
    crosswalk = {
        pair.mg1655: pair.bw25113 for pair in bw25113.mg1655_eck_crosswalk().pairs
    }
    bw_loci = {crosswalk[b] for b in b_numbers if b in crosswalk}
    out: dict[str, Any] = {
        "n_kim_strains": len(jw_ids),
        "n_kim_b_numbers": len(b_numbers),
        "n_kim_b_numbers_with_a_bw25113_locus": len(bw_loci),
        "datasets": {},
    }
    for dataset, (store, namespace) in STORE_NAMESPACE.items():
        with open(
            osp.join(STORES, store, "preprocess", "gene_set.json"), encoding="utf-8"
        ) as handle:
            payload = json.load(handle)
        genes = set(payload if isinstance(payload, list) else payload["gene_set"])
        if namespace == "b_number":
            shared = b_numbers & genes
            asked = len(b_numbers)
        elif namespace == "jw_id":
            shared = jw_ids & genes
            asked = len(jw_ids)
        else:
            shared = bw_loci & genes
            asked = len(bw_loci)
        out["datasets"][dataset] = {
            "store": store,
            "namespace": namespace,
            "n_genes_in_store": len(genes),
            "n_shared_with_kim": len(shared),
            "of_kim_genes_joinable": asked,
        }
    genome = load_genome(MG1655_ASSEMBLY_SET)
    out["mg1655_genome"] = {
        "n_genes": len(genome.gene_set),
        "n_kim_b_numbers_in_genome": len(b_numbers & set(genome.gene_set)),
    }
    return out


def verify_quotes() -> list[dict[str, str]]:
    """Re-locate each quoted claim in the file it came from, and hash that file."""
    out: list[dict[str, str]] = []
    for path, quote in QUOTES.items():
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        if quote not in text:
            raise ValueError(f"{path}: the quote is no longer in the file: {quote!r}")
        out.append({"path": path, "quote": quote, "sha256": sha256_of(path)})
    return out


def fuhrer_growth_rates() -> dict[str, Any]:
    """Count the growth rates Fuhrer 2017 released and the loader does not read."""
    frame = pd.read_excel(FUHRER_EV1A, sheet_name="Table EV1A", header=2).dropna(
        how="all"
    )
    frame.columns = [
        "sample",
        "jw",
        "blattner",
        "gene",
        "annotation",
        "status",
        "mean",
        "sd",
    ]
    frame = frame[frame["jw"].astype(str).str.startswith("JW")]
    return {
        "file": FUHRER_EV1A,
        "sha256": sha256_of(FUHRER_EV1A),
        "sheet": "Table EV1A",
        "n_rows_with_a_jw_id": int(len(frame)),
        "n_with_a_growth_rate_mean": int(
            pd.to_numeric(frame["mean"], errors="coerce").notna().sum()
        ),
        "n_with_a_growth_rate_sd": int(
            pd.to_numeric(frame["sd"], errors="coerce").notna().sum()
        ),
    }


def write_figure(fig: plt.Figure, name: str) -> None:
    """Write the panel as .png, true-size .svg, and a vector .pdf for the document."""
    os.makedirs(IMAGES, exist_ok=True)
    os.makedirs(osp.join(DOC, "figures"), exist_ok=True)
    fig.savefig(osp.join(IMAGES, f"{name}.png"), dpi=600)
    svg = osp.join(IMAGES, f"{name}.svg")
    savefig_true_size_svg(fig, svg)
    # librsvg reads the unitless width savefig_true_size_svg writes in its own unit, and
    # which unit that is has changed between releases, so measure it on a 100-unit square
    # and zoom by 72/that, exactly as notes-tex/common/Makefile.common does.
    with tempfile.TemporaryDirectory() as tmp:
        probe_svg = osp.join(tmp, "probe.svg")
        probe_pdf = osp.join(tmp, "probe.pdf")
        with open(probe_svg, "w", encoding="utf-8") as handle:
            handle.write(
                '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" '
                'viewBox="0 0 100 100"><rect width="100" height="100"/></svg>'
            )
        subprocess.run(
            ["rsvg-convert", "-f", "pdf", "-o", probe_pdf, probe_svg], check=True
        )
        with open(probe_pdf, "rb") as handle:
            box = re.search(rb"/MediaBox \[([^\]]*)\]", handle.read())
        if box is None:
            raise RuntimeError("rsvg-convert wrote a PDF with no MediaBox to measure")
        points = float(box.group(1).split()[2])
        subprocess.run(
            [
                "rsvg-convert",
                "-z",
                f"{72.0 / points:.6f}",
                "-f",
                "pdf",
                "-o",
                osp.join(DOC, "figures", f"{name}.pdf"),
                svg,
            ],
            check=True,
        )
    plt.close(fig)


def figure(mutants: pd.DataFrame, wild_type: pd.Series) -> None:
    """The five product distributions, and lactate against growth."""
    apply_paper_style()
    fig = plt.figure(figsize=(mm_to_in(PANEL_WIDTHS_MM["full"]), mm_to_in(88.0)))
    grid = fig.add_gridspec(
        2, 3, left=0.075, right=0.99, top=0.91, bottom=0.13, hspace=0.72, wspace=0.28
    )
    for index, product in enumerate(PRODUCTS):
        axis = fig.add_subplot(grid[index // 3, index % 3])
        values = mutants[product].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        axis.hist(
            values, bins=40, color=PLOT_PALETTE[index], edgecolor="black", linewidth=0.3
        )
        axis.axvline(
            float(wild_type[product]), color="black", linewidth=0.8, linestyle="--"
        )
        # The label goes on whichever side of the wild-type line has room, so it never
        # runs off the panel.
        span = float(np.nanmax(values)) - float(np.nanmin(values))
        on_the_right = float(wild_type[product]) > float(np.nanmin(values)) + 0.7 * span
        axis.annotate(
            f"BW25113 {float(wild_type[product]):.1f}",
            (float(wild_type[product]), 0.96),
            xycoords=("data", "axes fraction"),
            textcoords="offset points",
            xytext=(-3.0 if on_the_right else 3.0, -2.0),
            fontsize=5.0,
            va="top",
            ha="right" if on_the_right else "left",
        )
        axis.set_title(
            f"{product}, {np.nanmin(values):.2f} to {np.nanmax(values):.1f} mM",
            fontsize=6.0,
            pad=2.0,
        )
        axis.set_xlabel(f"{product} (mM)")
        if index % 3 == 0:
            axis.set_ylabel("Strains (n)")
        panel_label(axis, "abcde"[index])
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.5)

    axis = fig.add_subplot(grid[1, 2])
    lactate = mutants["lactate"].to_numpy(dtype=float)
    od600 = mutants["od600"].to_numpy(dtype=float)
    keep = np.isfinite(lactate) & np.isfinite(od600)
    axis.scatter(od600[keep], lactate[keep], s=2.0, c=PLOT_PALETTE[0], linewidths=0.0)
    axis.scatter(
        [float(wild_type["od600"])],
        [float(wild_type["lactate"])],
        s=14.0,
        facecolors="none",
        edgecolors="black",
        linewidths=0.6,
    )
    axis.annotate(
        "BW25113",
        (float(wild_type["od600"]), float(wild_type["lactate"])),
        textcoords="offset points",
        xytext=(4.0, 2.0),
        fontsize=5.0,
    )
    r = stats.pearsonr(lactate[keep], od600[keep]).statistic
    axis.set_title(f"lactate against growth, r = {r:.3f}", fontsize=6.0, pad=2.0)
    axis.set_xlabel("OD600 at 24 h")
    axis.set_ylabel("lactate (mM)")
    panel_label(axis, "f")
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.5)
    write_figure(fig, "kim2013_candidate")


def additions_table(payload: dict[str, Any]) -> None:
    """The proposed additions and modifications, with the state of the evidence."""
    overlap = payload["gene_overlap"]
    fuhrer = payload["fuhrer2017_released_growth_rates"]
    kim_shared = overlap["datasets"]["MetabolomeFuhrer2017Dataset"]["n_shared_with_kim"]
    rapp_shared = overlap["datasets"]["GrowthAucRapp2026Dataset"]["n_shared_with_kim"]
    rows = [
        (
            "Kim 2013 fermentation screen, doi:10.1016/j.ymben.2013.03.004",
            "a secreted product per strain, five of them, on the Keio deletion library "
            "the Fuhrer and Baba datasets already cover; the target becomes a titer "
            "whose exchange reaction iML1515 carries",
            f"{overlap['n_kim_strains']} strains, "
            f"{len(payload['products'])} products, 1 measurement each",
            "measured here",
            "a raw-data mirror with a manifest, a compound-identity decision for the "
            "five products, and a loader emitting one record per (strain, product)",
        ),
        (
            "Fuhrer 2017 Table EV1A growth rates",
            "a per-strain growth co-target with a released standard deviation on the "
            "exact Keio roster, from bytes the raw mirror already holds",
            f"{fuhrer['n_with_a_growth_rate_mean']:,} strains with a mean, "
            f"{fuhrer['n_with_a_growth_rate_sd']:,} with an SD",
            "measured here",
            "one loader that reads a sheet the current loader opens for the "
            "JW-to-Blattner crosswalk only",
        ),
        (
            "Rapp 2026 Table S2 per-culture growth AUC",
            "turns the fitness co-head from one ratio per strain into replicate-level "
            "records",
            "4,545 strain cultures and 48 control cultures",
            "read from the loader docstring",
            "blocked on one schema decision: no MeasurementType names an area under a "
            "growth curve, so the absolute AUC has nowhere to go",
        ),
        (
            "Anglada-Girotto 2022, doi:10.1038/s41589-022-00970-3",
            "a CRISPRi metabolome of ESSENTIAL genes in BW25113, the one gene class "
            "neither Keio nor the Rapp library covers",
            "352 genes",
            "read from the paper in the mirror",
            "no supplementary files are mirrored; an SI retrieval comes first",
        ),
        (
            "Mateus 2020 functional proteome landscape",
            "the only knockout-resolved proteome in E. coli, on Keio mutants",
            "121 mutants, 2 replicates, 10 temperatures",
            "read from the paper in the mirror",
            "no manifest and no supplementary files are mirrored",
        ),
        (
            "Kadoya 2017, PMID 28209498",
            "a second Keio production screen, polyester titer, on the same library as "
            "Kim 2013",
            "252 Keio deletions",
            "unverified",
            "confirm that the per-strain table is released at all; the abstract names "
            "eight hits",
        ),
        (
            "Dokwal 2026, doi:10.64898/2026.04.10.717724",
            "paired product yield and biomass per perturbation, which no loaded E. "
            "coli dataset has",
            "180 CRISPRi genes",
            "unverified",
            "the full text could not be opened; the strain background, the assay and "
            "whether per-gene data is released are all unknown",
        ),
    ]
    lines = [
        "%% GENERATED by experiments/052-ecoli-multitask-cgt/scripts/"
        "kim2013_candidate_052.py",
        "%% SOURCE: experiments/052-ecoli-multitask-cgt/results/"
        "kim2013_candidate_052.json. Do not edit by hand.",
        r"\begin{table}[htbp]\footnotesize\centering",
        r"\caption{\textbf{Datasets and dataset changes proposed for experiment 052, "
        r"with the state of the evidence for each.} \label{tab:dataset-additions} "
        r"\emph{State} separates three different things: \emph{measured here} means the "
        r"count in the row was computed from the released bytes by "
        r"\protect\file{experiments/052-ecoli-multitask-cgt/scripts/kim2013_candidate_052.py}; "
        r"\emph{read from} means it is a verbatim claim in a file this report can point "
        r"at, re-located in those bytes by the same script; \emph{unverified} means "
        r"nobody has opened the release, and the count is the paper's abstract. Nothing "
        r"here is admitted: each row is a proposal that goes through the "
        r"dataset-addition process on its own. Kim 2013 joins "
        + str(kim_shared)
        + r" of its strains to the Fuhrer 2017 metabolome and "
        + str(rapp_shared)
        + r" of its genes to the Rapp 2026 knockdown library, both measured here.}",
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{30mm}"
        r">{\raggedright\arraybackslash}p{46mm}"
        r">{\raggedright\arraybackslash}p{26mm}"
        r">{\raggedright\arraybackslash}p{20mm}"
        r">{\raggedright\arraybackslash}p{46mm}}",
        r"\toprule",
        r"Addition & What it adds to 052 & Records or strains & State & Work needed \\",
        r"\midrule",
    ]
    for addition, adds, count, state, work in rows:
        # A doi is one unbreakable word to TeX and overflows a narrow column; the
        # slashes and dots are where it may break.
        cells = [
            re.sub(r"(?<=[./])(?=\S)", r"\\allowbreak{}", cell.replace("_", r"\_"))
            for cell in (addition, adds, count, state, work)
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    with open(
        osp.join(DOC, "tables", "dataset_additions_table.tex"), "w", encoding="utf-8"
    ) as handle:
        handle.write("\n".join(lines))


def main() -> None:
    """Measure the release, write the assessment, the figure and the table."""
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(osp.join(DOC, "tables"), exist_ok=True)
    retrieval = ensure_cache()
    mutants, wild_type = read_table_one()
    gem = load_ecoli_gem()
    exchanges = {reaction.id for reaction in gem.model.exchanges}
    gem_genes = {gene.id for gene in gem.model.genes}
    products = product_stats(mutants, wild_type, exchanges)
    payload: dict[str, Any] = {
        "generated_by": "experiments/052-ecoli-multitask-cgt/scripts/"
        "kim2013_candidate_052.py",
        "what_this_is": "a candidate assessment for a proposal, not a loader and not "
        "an admission; no store is written and no schema is touched",
        "citation_key": CITATION_KEY,
        "doi": DOI,
        "retrieval": retrieval,
        "cache": CACHE,
        "n_strains": int(len(mutants)),
        "n_unique_jw_ids": int(mutants["strain"].nunique()),
        "n_unique_b_numbers": int(mutants["locus"].nunique()),
        "wild_type": {
            column: (
                float(wild_type[column])
                if column != "glucose"
                else str(wild_type[column])
            )
            for column in ("od600", "glucose", *PRODUCTS)
        },
        "replicates": {
            "n_per_strain": 1,
            "quote": "All of the constructed mutant cells were grown in triplicate for "
            "metabolite analyses and other assays, with the exceptions of the primary "
            "fermentations of the 472 mutant strains.",
            "source": osp.join(
                MIRROR, CITATION_KEY, "ocr/mineru-4.2.3-standard/paper.md"
            ),
        },
        "products": [product.model_dump() for product in products],
        "carbon_recovery": carbon_recovery(mutants),
        "gene_overlap": gene_overlap(mutants),
        "iml1515": {
            "sha256": gem.manifest().files[0].sha256,
            "n_kim_b_numbers_in_gpr_genes": len(set(mutants["locus"]) & gem_genes),
            "product_exchanges": {
                product.product: product.iml1515_exchange for product in products
            },
        },
        "fuhrer2017_released_growth_rates": fuhrer_growth_rates(),
        "verified_quotes": verify_quotes(),
    }
    with open(
        osp.join(RESULTS, "kim2013_candidate_052.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(payload, handle, indent=1)
    figure(mutants, wild_type)
    additions_table(payload)
    print(f"strains {payload['n_strains']}, b-numbers {payload['n_unique_b_numbers']}")
    for product in products:
        print(
            f"  {product.product:10s} {product.minimum_mm:7.2f} to "
            f"{product.maximum_mm:7.2f} mM  fold {product.fold_range:7.1f}  "
            f"sd_log2 {product.sd_log2:.3f}  r_OD {product.pearson_with_od600:+.3f}  "
            f"{product.iml1515_exchange}"
        )
    recovery = payload["carbon_recovery"]
    print(
        f"carbon recovery mean {recovery['mean']:.3f} sd {recovery['sd']:.3f}, "
        f"{recovery['n_between_0_90_and_1_20']} of {recovery['n_strains']} in 0.90-1.20"
    )
    for dataset, block in payload["gene_overlap"]["datasets"].items():
        print(
            f"  {dataset:36s} {block['n_shared_with_kim']:4d} of "
            f"{block['of_kim_genes_joinable']} ({block['namespace']})"
        )


if __name__ == "__main__":
    main()
