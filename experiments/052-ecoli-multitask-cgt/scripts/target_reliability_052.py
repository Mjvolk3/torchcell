# experiments/052-ecoli-multitask-cgt/scripts/target_reliability_052.py
# [[experiments.052-ecoli-multitask-cgt.scripts.target_reliability_052]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/052-ecoli-multitask-cgt/scripts/target_reliability_052
"""Measure every Rapp 2026 FI-MS feature as a candidate target for experiment 052.

The design's working choice is succinate with tyrosine and pantothenate as siblings.
This script does not assume that choice: it computes, for all 1,321 features the dev
store serves, what a target has to be good at, and ranks them.

Per feature, from the built dev stores under ``$DATA_ROOT/data/torchcell/``:

* **Replicate agreement.** Rapp released two biological replicate extracts per strain.
  The script counts the strains with both, then correlates replicate 1 against
  replicate 2 on log2 values (Pearson and Spearman). That correlation IS the
  reliability of one measurement, so the reliability of the two-replicate mean the
  model trains on is the Spearman-Brown value ``2r / (1 + r)`` and the highest Pearson
  any model can reach against that mean is its square root.
* **Dynamic range**, the standard deviation of the strain means in log2. A perfectly
  reliable feature with no spread carries no signal to learn.
* **Identity**, the BiGG metabolite id the release itself gives (``target_metabolite_ids``
  on the stored phenotype). A merged isobaric feature carries a typed ``ProvenanceGap``
  instead and is excluded from the candidate ranking.
* **The GEM**, whether iML1515 holds that metabolite and an exchange reaction for it.
  An exchange is what an FBA module predicts natively.
* **Growth**, the correlation of the strain-mean feature with the growth AUC fitness of
  ``GrowthAucRapp2026Dataset`` on the same strains. A target that tracks growth is a
  fitness proxy wearing a metabolite's name.
* **Platform agreement**, the correlation with the targeted LC-MS/MS platform
  (``TargetedMetabolomeRapp2026Dataset``) on the (strain, feature) pairs both measure.

For the top candidates it also runs a graph-homophily check on the six STRING v12.5
channels of ``EColiGraph``: the Spearman correlation between a gene's label and the mean
label of its STRING neighbors, against a LABEL-PERMUTATION null (the labels are shuffled
over the same labeled gene set, graph fixed, 200 permutations). The null is permutation
of labels rather than degree-preserving rewiring because the quantity at risk is whether
the label is arranged on the graph, not whether the graph is dense.

Writes to ``experiments/052-ecoli-multitask-cgt/results/``:
  ``target_reliability_052.json``  every statistic, plus the homophily block.
  ``target_reliability_052.csv``   one row per feature.
Figure (``$ASSET_IMAGES_DIR/052-ecoli-multitask-cgt/`` as .png and true-size .svg, and a
vector .pdf in ``notes-tex/multimodal/052-ecoli-multitask-cgt/figures/``):
  ``target_candidates``           reliability against dynamic range, plus the replicate
                                  scatter of the three named candidates.
Table: ``notes-tex/multimodal/052-ecoli-multitask-cgt/tables/target_table.tex``.

    PYTHONPATH=$PWD python experiments/052-ecoli-multitask-cgt/scripts/target_reliability_052.py
"""

from __future__ import annotations

import json
import os
import os.path as osp
import re
import subprocess
import tempfile
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from matplotlib.ticker import MultipleLocator
from pydantic import BaseModel, ConfigDict
from scipy import sparse, stats

from torchcell.datasets.ecoli.rapp2026 import MetabolomeRapp2026Dataset
from torchcell.datasets.ecoli.rapp2026_platforms import (
    GrowthAucRapp2026Dataset,
    TargetedMetabolomeRapp2026Dataset,
)
from torchcell.graph.ecoli_graph import EColiGraph
from torchcell.metabolism.ecoli_gem import load_ecoli_gem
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

#: The three features the design names, in the store's own feature keys (the release's
#: abbreviation plus the adduct; the BiGG id is a separate column). Reported whatever the
#: ranking says.
NAMED_CANDIDATES = ("succ[M-H]-", "tyrL[M+H]+", "pntoR[M+H]+")
#: Rows the LaTeX table prints.
TABLE_ROWS = 12
#: Strains a feature needs in both replicates before a correlation is reported.
MIN_PAIRS = 100
#: The targeted LC-MS/MS store holds only the strains whose accumulation that platform
#: reported, so a feature shares far fewer strains with it than with the FI-MS store. A
#: cross-platform correlation is reported from this many shared strains, and the count is
#: carried beside every value so a small one is visible.
MIN_TARGETED_PAIRS = 20
#: Label permutations of the homophily null.
N_PERMUTATIONS = 200
#: Features the homophily check runs on: the top of the ranking plus the named three.
HOMOPHILY_TOP = 8
RNG_SEED = 0


class FeatureStats(BaseModel):
    """Every statistic measured for one FI-MS feature."""

    model_config = ConfigDict(extra="forbid")

    feature: str
    metabolite: str | None
    bigg_id: str | None
    is_single_metabolite: bool
    n_strains: int
    n_strains_two_replicates: int
    replicate_pearson_log2: float | None
    replicate_spearman_log2: float | None
    reliability_two_replicate_mean: float | None
    pearson_ceiling_two_replicate_mean: float | None
    dynamic_range_sd_log2: float | None
    gem_has_metabolite: bool
    gem_exchange_reaction: str | None
    growth_pearson_log2: float | None
    growth_spearman_log2: float | None
    n_growth_pairs: int
    targeted_pearson_log2: float | None
    targeted_spearman_log2: float | None
    n_targeted_pairs: int


def _replicate_index(replicate_id: str) -> int:
    """The biological replicate number encoded in a Rapp sample id."""
    match = re.search(r"_R(\d+)_", replicate_id)
    if match is None:
        raise ValueError(f"{replicate_id}: no _R<n>_ replicate field")
    return int(match.group(1))


def _single_gene(experiment: dict[str, Any]) -> str | None:
    """The b-number of a single-gene record; ``None`` for a non-targeting control."""
    perturbations = experiment["genotype"]["perturbations"]
    if not perturbations:
        return None
    if len(perturbations) != 1:
        raise ValueError(f"expected one perturbation, got {len(perturbations)}")
    return str(perturbations[0]["systematic_gene_name"])


def read_metabolome() -> tuple[
    list[str],
    dict[str, dict[int, dict[str, float]]],
    dict[str, str],
    dict[str, str],
    int,
]:
    """Read the FI-MS store into gene -> replicate -> feature -> linear fold change.

    A record with no perturbation is a non-targeting control extract; those are counted
    and left out of the per-gene statistics.
    """
    dataset = MetabolomeRapp2026Dataset(root=osp.join(STORES, "metabolome_rapp2026"))
    per_gene: dict[str, dict[int, dict[str, float]]] = {}
    bigg: dict[str, str] = {}
    names: dict[str, str] = {}
    features: list[str] = []
    n_controls = 0
    for index in range(len(dataset)):
        experiment = dataset[index]["experiment"]
        phenotype = experiment["phenotype"]
        gene = _single_gene(experiment)
        replicate = _replicate_index(str(phenotype["replicate_id"]))
        levels = phenotype["metabolite_level"]
        if not features:
            features = sorted(levels)
        for key, value in (phenotype["target_metabolite_ids"] or {}).items():
            bigg[key] = str(value)
        if gene is None:
            n_controls += 1
            continue
        per_gene.setdefault(gene, {})[replicate] = levels
    metabolites = pd.read_csv(
        osp.join(STORES, "metabolome_rapp2026", "preprocess", "metabolites.csv")
    )
    for _, row in metabolites.iterrows():
        names[str(row["key"])] = str(row["names"])
    return features, per_gene, bigg, names, n_controls


def read_growth() -> dict[str, float]:
    """Gene -> growth AUC fitness, one record per gene."""
    dataset = GrowthAucRapp2026Dataset(root=osp.join(STORES, "growth_auc_rapp2026"))
    out: dict[str, float] = {}
    for index in range(len(dataset)):
        experiment = dataset[index]["experiment"]
        gene = _single_gene(experiment)
        if gene is None:
            continue
        out[gene] = float(experiment["phenotype"]["fitness"])
    return out


def read_targeted() -> dict[tuple[str, str], float]:
    """(gene, feature) -> mean LC-MS/MS fold change over that strain's extracts."""
    dataset = TargetedMetabolomeRapp2026Dataset(
        root=osp.join(STORES, "targeted_metabolome_rapp2026")
    )
    collected: dict[tuple[str, str], list[float]] = {}
    for index in range(len(dataset)):
        experiment = dataset[index]["experiment"]
        gene = _single_gene(experiment)
        if gene is None:
            continue
        for feature, value in experiment["phenotype"]["metabolite_level"].items():
            collected.setdefault((gene, str(feature)), []).append(float(value))
    return {key: float(np.mean(values)) for key, values in collected.items()}


def _corr(
    x: np.ndarray, y: np.ndarray, minimum: int = MIN_PAIRS
) -> tuple[float | None, float | None]:
    """Pearson and Spearman, or None when fewer than ``minimum`` finite pairs."""
    keep = np.isfinite(x) & np.isfinite(y)
    if int(keep.sum()) < minimum:
        return None, None
    return (
        float(stats.pearsonr(x[keep], y[keep]).statistic),
        float(stats.spearmanr(x[keep], y[keep]).statistic),
    )


def feature_table(
    features: list[str],
    per_gene: dict[str, dict[int, dict[str, float]]],
    bigg: dict[str, str],
    names: dict[str, str],
    growth: dict[str, float],
    targeted: dict[tuple[str, str], float],
    gem_metabolites: set[str],
    gem_exchanges: set[str],
) -> tuple[list[FeatureStats], dict[str, dict[str, float]]]:
    """One FeatureStats per feature, plus the strain-mean log2 matrix it is built on."""
    genes = sorted(per_gene)
    strain_mean: dict[str, dict[str, float]] = {}
    rows: list[FeatureStats] = []
    for feature in features:
        rep1: list[float] = []
        rep2: list[float] = []
        paired_genes: list[str] = []
        means: dict[str, float] = {}
        n_present = 0
        for gene in genes:
            replicates = per_gene[gene]
            values = [
                np.log2(replicates[r][feature])
                for r in sorted(replicates)
                if feature in replicates[r] and replicates[r][feature] > 0
            ]
            if values:
                n_present += 1
                means[gene] = float(np.mean(values))
            if 1 in replicates and 2 in replicates:
                first = replicates[1].get(feature)
                second = replicates[2].get(feature)
                if (
                    first is not None
                    and second is not None
                    and first > 0
                    and second > 0
                ):
                    rep1.append(float(np.log2(first)))
                    rep2.append(float(np.log2(second)))
                    paired_genes.append(gene)
        strain_mean[feature] = means
        pearson, spearman = _corr(np.asarray(rep1), np.asarray(rep2))
        reliability = None if pearson is None else 2 * pearson / (1 + pearson)
        ceiling = (
            None
            if reliability is None or reliability <= 0
            else float(np.sqrt(reliability))
        )
        shared_growth = [g for g in means if g in growth]
        growth_pearson, growth_spearman = _corr(
            np.asarray([means[g] for g in shared_growth]),
            np.asarray([growth[g] for g in shared_growth]),
        )
        targeted_pairs = [
            (means[gene], value)
            for (gene, key), value in targeted.items()
            if key == feature and gene in means and value > 0
        ]
        targeted_pearson, targeted_spearman = _corr(
            np.asarray([p[0] for p in targeted_pairs]),
            np.asarray([float(np.log2(p[1])) for p in targeted_pairs]),
            minimum=MIN_TARGETED_PAIRS,
        )
        identifier = bigg.get(feature)
        rows.append(
            FeatureStats(
                feature=feature,
                metabolite=names.get(feature),
                bigg_id=identifier,
                is_single_metabolite=identifier is not None,
                n_strains=n_present,
                n_strains_two_replicates=len(paired_genes),
                replicate_pearson_log2=pearson,
                replicate_spearman_log2=spearman,
                reliability_two_replicate_mean=reliability,
                pearson_ceiling_two_replicate_mean=ceiling,
                dynamic_range_sd_log2=(
                    float(np.std(list(means.values()), ddof=1))
                    if len(means) > 2
                    else None
                ),
                gem_has_metabolite=(
                    identifier is not None and f"{identifier}_c" in gem_metabolites
                ),
                gem_exchange_reaction=(
                    f"EX_{identifier}_e"
                    if identifier is not None and f"EX_{identifier}_e" in gem_exchanges
                    else None
                ),
                growth_pearson_log2=growth_pearson,
                growth_spearman_log2=growth_spearman,
                n_growth_pairs=len(shared_growth),
                targeted_pearson_log2=targeted_pearson,
                targeted_spearman_log2=targeted_spearman,
                n_targeted_pairs=len(targeted_pairs),
            )
        )
    return rows, strain_mean


def homophily(
    labels: dict[str, float], graph_name: str, graph: Any, rng: np.random.Generator
) -> dict[str, float | int | str]:
    """Spearman of a gene's label against its neighbors' mean, with a permutation null.

    The adjacency is restricted to the labeled genes of this channel, so the null
    permutes exactly the labels that enter the statistic. Neighbor means are an
    adjacency product, which is what makes 200 permutations cheap.
    """
    nodes = sorted(n for n in graph.nodes if n in labels)
    index = {node: i for i, node in enumerate(nodes)}
    sources: list[int] = []
    targets: list[int] = []
    for node in nodes:
        for other in graph.neighbors(node):
            if other in index and other != node:
                sources.append(index[node])
                targets.append(index[other])
    if not sources:
        return {
            "channel": graph_name,
            "n_labeled_genes": len(nodes),
            "n_scored_genes": 0,
        }
    adjacency = sparse.csr_matrix(
        (np.ones(len(sources)), (np.asarray(sources), np.asarray(targets))),
        shape=(len(nodes), len(nodes)),
    )
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    scored = degree > 0
    if int(scored.sum()) < MIN_PAIRS:
        return {
            "channel": graph_name,
            "n_labeled_genes": len(nodes),
            "n_scored_genes": int(scored.sum()),
        }
    values = np.asarray([labels[node] for node in nodes])

    def statistic(vector: np.ndarray) -> float:
        means = (adjacency @ vector)[scored] / degree[scored]
        return float(stats.spearmanr(vector[scored], means).statistic)

    observed = statistic(values)
    null = np.asarray(
        [statistic(rng.permutation(values)) for _ in range(N_PERMUTATIONS)]
    )
    return {
        "channel": graph_name,
        "n_labeled_genes": len(nodes),
        "n_scored_genes": int(scored.sum()),
        "median_degree": float(np.median(degree[scored])),
        "spearman_observed": observed,
        "null_mean": float(null.mean()),
        "null_sd": float(null.std(ddof=1)),
        "null_p_two_sided": float((np.abs(null) >= abs(observed)).mean()),
        "z_against_null": float((observed - null.mean()) / null.std(ddof=1)),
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


def figure(
    rows: list[FeatureStats],
    per_gene: dict[str, dict[int, dict[str, float]]],
    ranked: list[FeatureStats],
) -> None:
    """Reliability against dynamic range, plus the three named replicate scatters."""
    apply_paper_style()
    width = mm_to_in(PANEL_WIDTHS_MM["full"])
    fig = plt.figure(figsize=(width, mm_to_in(104.0)))
    grid = fig.add_gridspec(
        2,
        3,
        height_ratios=[1.25, 1.0],
        left=0.080,
        right=0.995,
        top=0.885,
        bottom=0.105,
        hspace=0.60,
        wspace=0.30,
    )
    top = fig.add_subplot(grid[0, :])
    single = [
        r
        for r in rows
        if r.is_single_metabolite
        and r.reliability_two_replicate_mean is not None
        and r.dynamic_range_sd_log2 is not None
    ]
    merged = [
        r
        for r in rows
        if not r.is_single_metabolite
        and r.reliability_two_replicate_mean is not None
        and r.dynamic_range_sd_log2 is not None
    ]
    top.scatter(
        [r.dynamic_range_sd_log2 for r in merged],
        [r.reliability_two_replicate_mean for r in merged],
        s=2.0,
        c="#BBBBBB",
        linewidths=0.0,
        label=f"merged isobaric feature, no BiGG id (n = {len(merged)})",
    )
    top.scatter(
        [r.dynamic_range_sd_log2 for r in single],
        [r.reliability_two_replicate_mean for r in single],
        s=2.5,
        c=PLOT_PALETTE[4],
        linewidths=0.0,
        label=f"single-metabolite feature (n = {len(single)})",
    )
    exchange = [r for r in single if r.gem_exchange_reaction is not None]
    top.scatter(
        [r.dynamic_range_sd_log2 for r in exchange],
        [r.reliability_two_replicate_mean for r in exchange],
        s=4.0,
        c=PLOT_PALETTE[0],
        linewidths=0.0,
        label=f"and iML1515 has an exchange reaction (n = {len(exchange)})",
    )
    labeled = set(NAMED_CANDIDATES) | {r.feature for r in ranked[:5]}
    # Alternating offsets in order of x so neighboring labels never share a slot, and
    # downward only near the top of the axes so no label leaves the box.
    high_slots = [(4.0, -8.0), (4.0, -16.0)]
    low_slots = [(4.0, 3.0), (4.0, -9.0), (4.0, 11.0)]
    in_order = sorted(
        (
            r
            for r in rows
            if r.feature in labeled and r.dynamic_range_sd_log2 is not None
        ),
        key=lambda r: float(r.dynamic_range_sd_log2 or 0.0),
    )
    offsets: dict[str, tuple[float, float]] = {}
    high = 0
    low = 0
    for row in in_order:
        if float(row.reliability_two_replicate_mean or 0.0) > 0.85:
            offsets[row.feature] = high_slots[high % len(high_slots)]
            high += 1
        else:
            offsets[row.feature] = low_slots[low % len(low_slots)]
            low += 1
    for row in rows:
        if (
            row.feature not in labeled
            or row.reliability_two_replicate_mean is None
            or row.dynamic_range_sd_log2 is None
        ):
            continue
        top.annotate(
            row.feature,
            (row.dynamic_range_sd_log2, row.reliability_two_replicate_mean),
            textcoords="offset points",
            xytext=offsets[row.feature],
            fontsize=5.0,
            color="black",
        )
        top.scatter(
            [row.dynamic_range_sd_log2],
            [row.reliability_two_replicate_mean],
            s=10.0,
            facecolors="none",
            edgecolors="black",
            linewidths=0.5,
        )
    top.set_xlabel("Dynamic range, SD of strain means (log2 fold change)")
    top.set_ylabel("Reliability of the\ntwo-replicate mean")
    top.set_ylim(0.0, 1.0)
    top.yaxis.set_major_locator(MultipleLocator(0.2))
    top.yaxis.set_minor_locator(MultipleLocator(0.1))
    top.grid(which="both", axis="y", color="#DDDDDD", linewidth=0.3)
    top.tick_params(which="minor", length=0.0)
    top.set_axisbelow(True)
    top.legend(loc="lower right", handletextpad=0.4, borderpad=0.4)
    for spine in top.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.5)
    panel_label(top, "a")

    by_feature = {r.feature: r for r in rows}
    for column, feature in enumerate(NAMED_CANDIDATES):
        axis = fig.add_subplot(grid[1, column])
        first: list[float] = []
        second: list[float] = []
        for replicates in per_gene.values():
            if 1 in replicates and 2 in replicates:
                a = replicates[1].get(feature)
                b = replicates[2].get(feature)
                if a is not None and b is not None and a > 0 and b > 0:
                    first.append(float(np.log2(a)))
                    second.append(float(np.log2(b)))
        axis.scatter(first, second, s=1.5, c=PLOT_PALETTE[column], linewidths=0.0)
        low = float(min(min(first), min(second)))
        high = float(max(max(first), max(second)))
        axis.plot([low, high], [low, high], color="black", linewidth=0.5, zorder=0)
        row = by_feature[feature]
        axis.set_title(
            f"{feature}\nr = {row.replicate_pearson_log2:.3f}, "
            f"n = {row.n_strains_two_replicates}",
            fontsize=6.0,
            pad=2.0,
        )
        axis.set_xlabel("Replicate 1, log2 fold change")
        if column == 0:
            axis.set_ylabel("Replicate 2, log2 fold change")
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.5)
        panel_label(axis, "bcd"[column])
    write_figure(fig, "target_candidates")


def shorten(text: str, limit: int) -> str:
    """Cut at the last hyphen or space that fits, so no name ends mid-syllable."""
    if len(text) <= limit:
        return text
    head = re.sub(r"[^- ]*$", "", text[:limit]).rstrip("- ")
    return f"{head} ..." if head else f"{text[:limit]} ..."


def breakable(text: str) -> str:
    """An identifier a narrow column can break, escaped for LaTeX.

    A feature key or an exchange reaction id is one unbreakable word to TeX, so a
    column narrow enough to tile across 182 mm overflows it silently. Break points go
    after each underscore and before each bracket.
    """
    escaped = text.replace("_", r"\_\allowbreak{}")
    # Before the adduct, never inside or after it: a break around the charge leaves a
    # lone "+" on its own line.
    escaped = escaped.replace("[", r"\allowbreak{}[")
    return escaped.replace("-", r"-\allowbreak{}")


def latex_table(ranked: list[FeatureStats]) -> None:
    """The top candidates, one row each, into the document's tables directory."""
    os.makedirs(osp.join(DOC, "tables"), exist_ok=True)
    lines = [
        "%% GENERATED by experiments/052-ecoli-multitask-cgt/scripts/"
        "target_reliability_052.py",
        "%% SOURCE: experiments/052-ecoli-multitask-cgt/results/"
        "target_reliability_052.json. Do not edit by hand.",
        r"\begin{table}[htbp]\footnotesize\centering\setlength{\tabcolsep}{3.5pt}",
        r"\caption{\textbf{The twelve best-conditioned single-metabolite targets of the "
        r"Rapp 2026 CRISPRi metabolome, ranked by the reliability of the value a model "
        r"would train on.} \label{tab:target-candidates} Each row is one FI-MS feature "
        r"with a BiGG identifier released in Table S9; merged isobaric features carry a "
        r"typed provenance gap instead of an identifier and are not candidates. Every "
        r"feature carries both biological replicates in all 1{,}497 strains, so the "
        r"columns are comparable row by row. "
        r"\emph{Replicate r} is the Pearson correlation of biological replicate 1 "
        r"against replicate 2 on log2 fold changes over the strains with both, and is "
        r"the reliability of a single extract; \emph{reliability} is its Spearman-Brown "
        r"value for the mean of two, $2r/(1+r)$; the highest Pearson a model can reach "
        r"against that mean is its square root, which the results file carries per "
        r"feature. \emph{Range} is the standard deviation "
        r"of the strain means in log2. \emph{Exchange} is the iML1515 exchange reaction "
        r"for the metabolite, which is what a flux-balance module predicts natively. "
        r"\emph{Growth r} is the correlation of the strain-mean feature with the growth "
        r"AUC fitness of the same strains: a target near zero is not a fitness proxy. "
        r"\emph{LC-MS/MS r} is the agreement with the targeted platform on the "
        r"(strain, feature) pairs both measure, with that count beside it; a dash means "
        r"fewer than 20 such pairs, which is every feature here, because that platform "
        r"reports only the strains whose accumulation it called. The last block repeats "
        r"the three features the design names, with their rank in this ordering. "
        r"Measured by "
        r"\protect\file{experiments/052-ecoli-multitask-cgt/scripts/target_reliability_052.py}.}",
        r"\begin{tabular}{r>{\raggedright\arraybackslash}p{23mm}"
        r">{\raggedright\arraybackslash}p{34mm}rrr"
        r">{\raggedright\arraybackslash}p{20mm}rr}",
        r"\toprule",
        r"Rank & Feature & Metabolite & Replicate r & Reliability & "
        r"Range & Exchange & Growth r & LC-MS/MS r (n) \\",
        r"\midrule",
    ]
    position = {row.feature: index + 1 for index, row in enumerate(ranked)}

    def body(row: FeatureStats) -> str:
        metabolite = breakable(
            shorten((row.metabolite or row.bigg_id or "").split(";")[0], 30)
        )
        exchange = (
            breakable(row.gem_exchange_reaction)
            if row.gem_exchange_reaction
            else "none"
        )
        targeted = (
            f"-- ({row.n_targeted_pairs})"
            if row.targeted_pearson_log2 is None
            else f"{row.targeted_pearson_log2:.2f} ({row.n_targeted_pairs})"
        )
        return (
            f"{position[row.feature]} & {breakable(row.feature)} & "
            f"{metabolite} & "
            f"{row.replicate_pearson_log2:.3f} & "
            f"{row.reliability_two_replicate_mean:.3f} & "
            f"{row.dynamic_range_sd_log2:.3f} & {exchange} & "
            f"{row.growth_pearson_log2:.2f} & {targeted} \\\\"
        )

    for row in ranked[:TABLE_ROWS]:
        lines.append(body(row))
    named = [r for r in ranked if r.feature in NAMED_CANDIDATES][:]
    remaining = [r for r in named if r not in ranked[:TABLE_ROWS]]
    if remaining:
        lines.append(r"\midrule")
        lines.append(
            r"\multicolumn{9}{l}{\emph{Named in the design, for comparison}} \\"
        )
        for row in remaining:
            lines.append(body(row))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    with open(osp.join(DOC, "tables", "target_table.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def main() -> None:
    """Measure every feature, rank the candidates, and write the artifacts."""
    os.makedirs(RESULTS, exist_ok=True)
    gem = load_ecoli_gem()
    model = gem.model
    gem_metabolites = {m.id for m in model.metabolites}
    gem_exchanges = {r.id for r in model.exchanges}
    features, per_gene, bigg, names, n_controls = read_metabolome()
    growth = read_growth()
    targeted = read_targeted()
    rows, strain_mean = feature_table(
        features,
        per_gene,
        bigg,
        names,
        growth,
        targeted,
        gem_metabolites,
        gem_exchanges,
    )
    ranked = sorted(
        [
            r
            for r in rows
            if r.is_single_metabolite
            and r.reliability_two_replicate_mean is not None
            and r.n_strains_two_replicates >= MIN_PAIRS
        ],
        key=lambda r: -float(r.reliability_two_replicate_mean or 0.0),
    )
    with_exchange = [r for r in ranked if r.gem_exchange_reaction is not None]
    frame = pd.DataFrame([r.model_dump() for r in rows])
    frame.insert(
        0,
        "rank_among_single_metabolite_features",
        frame["feature"].map({r.feature: i + 1 for i, r in enumerate(ranked)}),
    )
    frame.insert(
        1,
        "rank_among_features_with_an_exchange_reaction",
        frame["feature"].map({r.feature: i + 1 for i, r in enumerate(with_exchange)}),
    )
    frame.sort_values(["rank_among_single_metabolite_features", "feature"]).to_csv(
        osp.join(RESULTS, "target_reliability_052.csv"), index=False
    )

    rng = np.random.default_rng(RNG_SEED)
    graph = EColiGraph()
    multigraph = graph.string_multigraph
    checked = list(
        dict.fromkeys(
            [r.feature for r in ranked[:HOMOPHILY_TOP]] + list(NAMED_CANDIDATES)
        )
    )
    homophily_block: dict[str, list[dict[str, float | int]]] = {}
    for feature in checked:
        labels = strain_mean[feature]
        homophily_block[feature] = [
            homophily(labels, name, item.graph, rng)
            for name, item in multigraph.items()
        ]

    payload = {
        "generated_by": "experiments/052-ecoli-multitask-cgt/scripts/"
        "target_reliability_052.py",
        "stores": {
            "metabolome_rapp2026": osp.join(STORES, "metabolome_rapp2026"),
            "growth_auc_rapp2026": osp.join(STORES, "growth_auc_rapp2026"),
            "targeted_metabolome_rapp2026": osp.join(
                STORES, "targeted_metabolome_rapp2026"
            ),
        },
        "gem": {
            "model_id": "iML1515",
            "sha256": gem.manifest().files[0].sha256,
            "n_exchanges": len(gem_exchanges),
        },
        "counts": {
            "n_features_in_store": len(features),
            "n_single_metabolite_features": int(
                sum(1 for r in rows if r.is_single_metabolite)
            ),
            "n_genes_with_metabolome": len(per_gene),
            "n_control_extracts": n_controls,
            "n_genes_with_growth_auc": len(growth),
            "n_targeted_pairs": len(targeted),
        },
        "method": {
            "replicate_correlation": "Pearson and Spearman of replicate 1 against "
            "replicate 2 on log2 linear fold changes, over the strains with both",
            "reliability": "Spearman-Brown 2r/(1+r) on the replicate Pearson, the "
            "reliability of the two-replicate mean a model trains on",
            "ceiling": "sqrt(reliability), the highest Pearson against that mean",
            "dynamic_range": "SD of the per-strain mean log2 fold change",
            "homophily_null": f"label permutation over the same labeled gene set, "
            f"graph fixed, {N_PERMUTATIONS} permutations, seed {RNG_SEED}",
            "min_pairs": MIN_PAIRS,
        },
        "ranking_rule": "single-metabolite features with at least "
        f"{MIN_PAIRS} two-replicate strains, ordered by the reliability of the "
        "two-replicate mean, descending",
        "ranked_candidates": [r.model_dump() for r in ranked[:25]],
        "ranked_candidates_with_an_exchange_reaction": [
            r.model_dump() for r in with_exchange[:25]
        ],
        "n_candidates_ranked": len(ranked),
        "n_candidates_with_an_exchange_reaction": len(with_exchange),
        "named_candidates": {
            feature: next(r.model_dump() for r in rows if r.feature == feature)
            for feature in NAMED_CANDIDATES
        },
        "rank_of_named_candidates": {
            feature: {
                "among_single_metabolite_features": next(
                    (i + 1 for i, r in enumerate(ranked) if r.feature == feature), None
                ),
                "among_features_with_an_exchange_reaction": next(
                    (
                        i + 1
                        for i, r in enumerate(with_exchange)
                        if r.feature == feature
                    ),
                    None,
                ),
            }
            for feature in NAMED_CANDIDATES
        },
        "homophily": homophily_block,
    }
    with open(
        osp.join(RESULTS, "target_reliability_052.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(payload, handle, indent=1)

    figure(rows, per_gene, ranked)
    latex_table(ranked)
    print(
        f"features {len(features)}, single-metabolite {payload['counts']['n_single_metabolite_features']}"
    )
    for row in ranked[:TABLE_ROWS]:
        print(
            f"{row.feature:28s} r={row.replicate_pearson_log2:.3f} "
            f"rel={row.reliability_two_replicate_mean:.3f} "
            f"range={row.dynamic_range_sd_log2:.3f} "
            f"growth_r={row.growth_pearson_log2:.3f} "
            f"ex={row.gem_exchange_reaction}"
        )


if __name__ == "__main__":
    main()
