# experiments/050-ecoli-benchmark/scripts/website_pages.py
# [[experiments.050-ecoli-benchmark.scripts.website_pages]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/050-ecoli-benchmark/scripts/website_pages
"""Write the E. coli pages of the benchmark website from the committed results.

Reads every ``results/probes/<task>.<feature>.csv`` (``linear_probes.py``),
``results/splits_summary.csv`` (``build_splits.py``), the example scripts in
``examples/benchmark`` and the output ``run_examples.py`` recorded, and writes

- ``results/linear_probes.csv``: every probe run in one table.
- ``experiments/050-ecoli-benchmark/website/benchmark/datasets/ecoli/``: the overview
  page ``index.mdx``, one page per task, and one figure per task (PNG and SVG) at Nature Biotechnology print size, which the
  page shows at most that large (180 mm wide, 170 mm tall) at any window width.

The website branch copies that directory into ``website/docs/benchmark/datasets/ecoli/``.
``notebook_page.py`` writes ``processing.mdx`` into the same directory.

The statistic in every table cell and bar is the test Pearson correlation, averaged
over the targets of the task, from an ordinary least squares fit; a cell is the
mean and sample standard deviation over the seeds of a split family.

    python experiments/050-ecoli-benchmark/scripts/website_pages.py
"""

from __future__ import annotations

import glob
import json
import os.path as osp
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from torchcell.tasks.ecoli import ECOLI_TASKS  # noqa: E402
from torchcell.utils import (  # noqa: E402
    MAX_HEIGHT_MM,
    PANEL_WIDTHS_MM,
    PLOT_PALETTE,
    mm_to_in,
)

RESULTS = "experiments/050-ecoli-benchmark/results"
OUT = Path("experiments/050-ecoli-benchmark/website/benchmark/datasets/ecoli")
EXAMPLES = Path("examples/benchmark")
GITHUB = "https://github.com/Mjvolk3/torchcell/blob/main"

# Representation: label, what the model reads, the model, numbers per gene.
REPRESENTATIONS: dict[str, tuple[str, str, str, str]] = {
    "random": (
        "Random",
        "nothing",
        "1,280 standard-normal numbers per gene, fixed seed",
        "1,280",
    ),
    "one_hot": (
        "One-hot",
        "gene identity",
        "one indicator per gene of the task",
        "genes in task",
    ),
    "codon_frequency": (
        "Codon frequency",
        "coding sequence",
        "relative frequency of the 64 codons",
        "64",
    ),
    "calm": (
        "CaLM",
        "coding sequence, codons",
        "CaLM (Outeiral and Deane 2024), last layer, mean over codons",
        "768",
    ),
    "genslm_25m": (
        "GenSLM 25M",
        "coding sequence, codons",
        "GenSLM 25M foundation model (Zvyagin 2023), last layer, mean over codons",
        "512",
    ),
    "genslm_250m": (
        "GenSLM 250M",
        "coding sequence, codons",
        "GenSLM 250M foundation model (Zvyagin 2023), last layer, mean over codons",
        "1,024",
    ),
    "nt_v1_2500m": (
        "NT v1 2.5B",
        "coding sequence, 6-mers",
        "Nucleotide Transformer v1, 2.5B multi-species (`InstaDeepAI/nucleotide-transformer-2.5b-multi-species`), last layer, mean over tokens",
        "2,560",
    ),
    "nt_v2_500m": (
        "NT v2 500M",
        "coding sequence, 6-mers",
        "Nucleotide Transformer v2, 500M multi-species (`InstaDeepAI/nucleotide-transformer-v2-500m-multi-species`), last layer, mean over tokens",
        "1,024",
    ),
    "esm2": (
        "ESM-2 650M",
        "protein sequence",
        "ESM-2 650M (`facebook/esm2_t33_650M_UR50D`), last layer, mean over residues",
        "1,280",
    ),
    "prot_t5": (
        "ProtT5-XL",
        "protein sequence",
        "ProtT5-XL-UniRef50 encoder (`Rostlab/prot_t5_xl_uniref50`), last layer, mean over residues",
        "1,024",
    ),
}
FAMILIES = {
    "random": "Random",
    "seqid30": "Sequence identity 30%",
    "seqid50": "Sequence identity 50%",
    "position": "Chromosome position",
    "gene_holdout": "Gene holdout, random",
    "seqid30_gene_holdout": "Gene holdout, identity 30%",
    "seqid50_gene_holdout": "Gene holdout, identity 50%",
    "position_gene_holdout": "Gene holdout, position",
}
# Task: page file, page title, sidebar label, example script (None for a task that has
# none of its own; its page points at the overview's), what was measured.
PAGES: dict[str, tuple[str, str, str, str | None, str]] = {
    "ecoli-growth-rate-campos2018": (
        "growth-rate-campos2018",
        "Growth rate of single-gene deletions (Campos 2018)",
        "Growth rate (Campos 2018)",
        "ecoli_growth_rate_campos2018",
        "Campos and colleagues grew each strain of the Keio collection of *Escherichia coli* K-12 BW25113 single-gene deletions in M9 medium and fit its growth curve. The label is the maximal growth rate of the deletion strain divided by that of the parent strain, one number per strain. A model receives the deleted gene and predicts that number.",
    ),
    "ecoli-morphology-campos2018": (
        "morphology-campos2018",
        "Cell shape and cell cycle of single-gene deletions (Campos 2018)",
        "Cell shape and cell cycle (Campos 2018)",
        "ecoli_morphology_campos2018",
        "Campos and colleagues also imaged the Keio strains in phase contrast and, for most strains, with a DAPI nucleoid stain, and measured the shape and the cell-cycle state of the cells of each strain (the paper reports 291 ± 116 cells per strain). The label is 15 numbers per strain: population means of features such as cell length, width and area and, for strains imaged with the nucleoid stain, nucleoid and cell-cycle features. Those six features are missing for strains imaged without the stain. A model receives the deleted gene and predicts all 15 features, and each feature is scored on the strains that measured it.",
    ),
    "ecoli-gene-interaction-babu2014": (
        "gene-interaction-babu2014",
        "Genetic interaction score of double mutants (Babu 2014)",
        "Genetic interactions (Babu 2014)",
        "ecoli_gene_interaction_babu2014",
        "Babu and colleagues crossed *Escherichia coli* K-12 single-gene deletion strains pairwise by conjugation (eSGA) and scored the colony size of each double mutant against the expectation from its two single mutants. The label is the S-score of the pair: negative when the double mutant grows worse than expected, positive when it grows better. The released set holds the pairs that passed the paper's significance cut. A model receives the two deleted genes and predicts the S-score.",
    ),
    "ecoli-metabolome-fuhrer2017": (
        "metabolome-fuhrer2017",
        "Metabolome of single-gene deletions (Fuhrer 2017)",
        "Metabolome (Fuhrer 2017)",
        "ecoli_metabolome_fuhrer2017",
        "Fuhrer and colleagues profiled the metabolome of each Keio deletion strain by flow-injection time-of-flight mass spectrometry. The label is 7,534 numbers per strain: the modified z-score of each detected ion (a mass feature of the negative or the positive instrument mode) relative to the other strains. A model receives the deleted gene and predicts all 7,534 z-scores.",
    ),
    "ecoli-metabolome-rapp2026": (
        "metabolome-rapp2026",
        "Metabolome of CRISPRi knockdowns (Rapp 2026)",
        "CRISPRi metabolome (Rapp 2026)",
        None,
        "Rapp and colleagues built a CRISPRi library of *Escherichia coli* K-12 MG1655 covering every gene of the iML1515 metabolic reconstruction, one sgRNA per gene, and profiled each knockdown strain by flow-injection mass spectrometry. The label is 1,321 numbers per strain: the fold change of each mass feature against the median of its measurement batch. Each gene was measured in two strains, which are two samples with the same deleted gene, and a split keeps both on one side. A model receives the knocked-down gene and predicts all 1,321 fold changes.",
    ),
    "ecoli-growth-auc-rapp2026": (
        "growth-auc-rapp2026",
        "Growth of CRISPRi knockdowns (Rapp 2026)",
        "CRISPRi growth (Rapp 2026)",
        None,
        "Rapp and colleagues also grew each strain of the same CRISPRi library in M9 glucose and integrated its growth curve. The label is one number per strain: the area under the growth curve relative to the median of the library. A model receives the knocked-down gene and predicts that number.",
    ),
    "ecoli-targeted-metabolome-rapp2026": (
        "targeted-metabolome-rapp2026",
        "Targeted metabolome of CRISPRi knockdowns (Rapp 2026)",
        "CRISPRi targeted metabolome (Rapp 2026)",
        None,
        "Rapp and colleagues re-measured a subset of the CRISPRi strains on a targeted LC-MS/MS platform, each strain for the metabolites of the gene it knocked down. The label is 339 numbers per strain of which 1 to 5 are measured and the rest are nan, so the targets are very sparse: a target was measured in 2 strains at the median and in 65 at the most. A model receives the knocked-down gene and predicts the fold change of each metabolite, and each target is scored on the strains that measured it.",
    ),
    "ecoli-crispri-fitness-wang2018-essentiality": (
        "crispri-fitness-wang2018-essentiality",
        "CRISPRi gene fitness, essentiality screen (Wang 2018)",
        "CRISPRi fitness, essentiality (Wang 2018)",
        None,
        "Wang and colleagues built a pooled CRISPRi library of *Escherichia coli* K-12 MG1655 with many sgRNAs per gene and read the abundance of each sgRNA before and after a selection. The label is one number per gene: the median fitness of the gene's selected sgRNAs, a log2 ratio of selective to control reads, negative when the knockdown is depleted. This task is the essentiality screen, which grew the library in LB for about nine generations. The same library was selected in four other conditions, each its own task, because a representation of a gene cannot tell the conditions apart. A model receives the knocked-down gene and predicts that number.",
    ),
    "ecoli-crispri-fitness-wang2018-auxotrophy": (
        "crispri-fitness-wang2018-auxotrophy",
        "CRISPRi gene fitness, auxotrophy screen (Wang 2018)",
        "CRISPRi fitness, auxotrophy (Wang 2018)",
        None,
        "The auxotrophy screen of the Wang 2018 pooled CRISPRi library: the library was grown in MOPS minimal medium, so a knockdown that breaks a biosynthetic pathway is depleted. The label is one number per gene, the median fitness of its selected sgRNAs as a log2 ratio of selective to control reads.",
    ),
    "ecoli-crispri-fitness-wang2018-trp-biosynthesis": (
        "crispri-fitness-wang2018-trp-biosynthesis",
        "CRISPRi gene fitness, tryptophan biosynthesis screen (Wang 2018)",
        "CRISPRi fitness, Trp biosynthesis (Wang 2018)",
        None,
        "The tryptophan biosynthesis screen of the Wang 2018 pooled CRISPRi library: the library was grown in MOPS minimal medium with casamino acids, which supplies every amino acid but tryptophan, so the selection reads the tryptophan pathway in particular. The label is one number per gene, the median fitness of its selected sgRNAs as a log2 ratio of selective to control reads.",
    ),
    "ecoli-crispri-fitness-wang2018-furfural-tolerance": (
        "crispri-fitness-wang2018-furfural-tolerance",
        "CRISPRi gene fitness, furfural tolerance screen (Wang 2018)",
        "CRISPRi fitness, furfural (Wang 2018)",
        None,
        "The furfural tolerance screen of the Wang 2018 pooled CRISPRi library: the library was grown in MOPS minimal medium with furfural, an inhibitor of lignocellulosic hydrolysates. The label is one number per gene, the median fitness of its selected sgRNAs as a log2 ratio of selective to control reads; a positive number is a knockdown that tolerates furfural better than the library.",
    ),
    "ecoli-crispri-fitness-wang2018-isobutanol-tolerance": (
        "crispri-fitness-wang2018-isobutanol-tolerance",
        "CRISPRi gene fitness, isobutanol tolerance screen (Wang 2018)",
        "CRISPRi fitness, isobutanol (Wang 2018)",
        None,
        "The isobutanol tolerance screen of the Wang 2018 pooled CRISPRi library: the library was grown in MOPS minimal medium with isobutanol, a solvent a producing strain has to survive. The label is one number per gene, the median fitness of its selected sgRNAs as a log2 ratio of selective to control reads.",
    ),
    "ecoli-growth-yield-baba2006-lb-22h": (
        "growth-yield-baba2006-lb-22h",
        "Growth yield of Keio deletions in LB after 22 hours (Baba 2006)",
        "Keio growth yield, LB 22 h (Baba 2006)",
        None,
        "Baba and colleagues grew every strain of the Keio single-gene deletion collection in a 96-well plate and read the optical density of each culture. The label is one number per strain: the OD600 of a 200-ul culture in LB after 22 hours. The same strains were read in two further medium and time points, each its own task. The collection names its strains by their MG1655 b-number, so the deleted genes resolve against MG1655 although the strains derive from BW25113. A model receives the deleted gene and predicts the OD600.",
    ),
    "ecoli-growth-yield-baba2006-mops-24h": (
        "growth-yield-baba2006-mops-24h",
        "Growth yield of Keio deletions in MOPS glucose after 24 hours (Baba 2006)",
        "Keio growth yield, MOPS 24 h (Baba 2006)",
        None,
        "The second reading of the Baba 2006 Keio growth assay: the OD600 of a 200-ul culture in 0.4% glucose MOPS minimal medium with 2 mM phosphate after 24 hours, one number per strain. A minimal medium separates the auxotrophs, so the yields are lower and more spread than in LB.",
    ),
    "ecoli-growth-yield-baba2006-mops-48h": (
        "growth-yield-baba2006-mops-48h",
        "Growth yield of Keio deletions in MOPS glucose after 48 hours (Baba 2006)",
        "Keio growth yield, MOPS 48 h (Baba 2006)",
        None,
        "The third reading of the Baba 2006 Keio growth assay: the OD600 of the same MOPS glucose cultures after 48 hours, one number per strain. A strain that grows slowly rather than not at all has caught up by then, so this reading and the 24-hour one are different phenotypes of the same cultures.",
    ),
    "ecoli-gene-essentiality-baba2006": (
        "gene-essentiality-baba2006",
        "Essentiality of single genes (Baba 2006)",
        "Gene essentiality (Baba 2006)",
        None,
        "Baba and colleagues attempted a single-gene deletion of every gene of *Escherichia coli* K-12 BW25113 and recorded which attempts yielded no viable deletion strain after two trials. The label is one binary number per gene: 1 when no deletion strain could be constructed, so the gene is called essential, and 0 when one could. 296 of the 4,010 samples of this task are essential genes. The collection names its strains by Keio JW id, which resolves to a BW25113 locus tag. A model receives the gene and scores how likely it is to be essential; because the label is binary this task is reported by AUROC rather than by a correlation.",
    ),
}
#: A board is written by ``export_boards.py`` from a task's pinned splits and the
#: published ``tc-data`` archive of its dataset. A task listed here has none, with the
#: reason; its results were scored offline against the same splits.
BOARD_EXPORT_NOT_RUN = (
    "This task has no board yet: `export_boards.py` has not been run for it, so the "
    "service holds no board to submit to. The results above were scored offline with "
    "the same splits, which ship in the package."
)
BOARDLESS = {
    "ecoli-metabolome-fuhrer2017": "This task has no board yet. A submission to a board is one row per record and target, and with 7,534 targets one upload is about 5.4 million rows, well over the service's 16 MB upload limit. The results above were scored offline with the same splits.",
    "ecoli-metabolome-rapp2026": "This task has no board yet: with 1,321 targets one upload is about 790,000 rows, over the service's 16 MB upload limit. The results above were scored offline with the same splits.",
    "ecoli-targeted-metabolome-rapp2026": "This task has no board yet: it has 339 targets, over the 100 a board accepts in one upload. The results above were scored offline with the same splits.",
    "ecoli-gene-essentiality-baba2006": "This task has no board yet. The service grades a regression board by the five regression metrics, and this task's label is binary, so it is graded by AUROC, average precision and the Brier score instead. The results above were scored offline with the same splits.",
    "ecoli-growth-auc-rapp2026": BOARD_EXPORT_NOT_RUN,
    "ecoli-crispri-fitness-wang2018-essentiality": BOARD_EXPORT_NOT_RUN,
    "ecoli-crispri-fitness-wang2018-auxotrophy": BOARD_EXPORT_NOT_RUN,
    "ecoli-crispri-fitness-wang2018-trp-biosynthesis": BOARD_EXPORT_NOT_RUN,
    "ecoli-crispri-fitness-wang2018-furfural-tolerance": BOARD_EXPORT_NOT_RUN,
    "ecoli-crispri-fitness-wang2018-isobutanol-tolerance": BOARD_EXPORT_NOT_RUN,
    "ecoli-growth-yield-baba2006-lb-22h": BOARD_EXPORT_NOT_RUN,
    "ecoli-growth-yield-baba2006-mops-24h": BOARD_EXPORT_NOT_RUN,
    "ecoli-growth-yield-baba2006-mops-48h": BOARD_EXPORT_NOT_RUN,
}
# The standard metrics of a regression task, in the order every page shows them. They
# are the five the benchmark service grades a regression board with, so a task page and
# its board report the same quantities for any dataset. Each entry: name in prose, axis
# label, what it is, whether higher is better, whether the page draws a figure for it.
METRICS: dict[str, tuple[str, str, str, bool, bool]] = {
    "pearson": (
        "Pearson correlation",
        "Test Pearson r",
        "the linear correlation between predicted and measured values",
        True,
        True,
    ),
    "spearman": (
        "Spearman correlation",
        "Test Spearman rho",
        "the correlation between the ranks of predicted and measured values, which "
        "does not depend on the scale of the predictions and is not moved by a few "
        "extreme strains",
        True,
        True,
    ),
    "r2": (
        "R2",
        "Test R2",
        "one minus the squared error divided by the variance of the measured values; "
        "0 is the score of predicting the test mean and it is negative for a worse model",
        True,
        False,
    ),
    "mse": (
        "MSE",
        "Test MSE",
        "mean squared error, the mean of the squared errors in squared label units",
        False,
        False,
    ),
    "mae": (
        "MAE",
        "Test MAE",
        "mean absolute error, the mean of the absolute errors in label units",
        False,
        False,
    ),
}
# The metrics of a task whose label is binary, in the same form as METRICS. A board
# does not grade these yet, so they are the offline report of the one such task.
CLASSIFICATION_METRICS: dict[str, tuple[str, str, str, bool, bool]] = {
    "auroc": (
        "AUROC",
        "Test AUROC",
        "the area under the receiver operating characteristic curve, which is the "
        "chance that a positive gene is scored above a negative one; 0.5 is the score "
        "of a model whose order carries nothing",
        True,
        True,
    ),
    "average_precision": (
        "average precision",
        "Test average precision",
        "the precision at each distinct score weighted by the recall it adds, which "
        "unlike AUROC falls when the positives are rare and scattered; the score of a "
        "model whose order carries nothing is the share of positive genes",
        True,
        True,
    ),
    "brier": (
        "Brier score",
        "Test Brier score",
        "the mean squared error against the 0/1 label; the prediction of a linear "
        "probe is not clipped to a probability, so it can exceed 1",
        False,
        False,
    ),
}


#: Counts that are written as words rather than digits, as the style guide asks.
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
#: Tasks whose perturbation is a CRISPRi knockdown rather than a deletion. A page says
#: what was done to the gene, because the two are different perturbations and a reader
#: of the essential genes of a knockdown library needs to know which.
KNOCKDOWN_DATASETS = frozenset(
    {
        "MetabolomeRapp2026Dataset",
        "GrowthAucRapp2026Dataset",
        "TargetedMetabolomeRapp2026Dataset",
        "CrispriGeneFitnessWang2018Dataset",
    }
)


def perturbed(task: str) -> str:
    """``deleted`` or ``knocked-down``, as this task's library perturbed its genes."""
    if ECOLI_TASKS[task].dataset_class in KNOCKDOWN_DATASETS:
        return "knocked-down"
    return "deleted"


def metrics_for(task: str) -> dict[str, tuple[str, str, str, bool, bool]]:
    """The metric table of a task: regression, or classification for a binary label."""
    if ECOLI_TASKS[task].headline_metric == "auroc":
        return CLASSIFICATION_METRICS
    return METRICS


def sentence(text: str) -> str:
    """``text`` with its first letter capitalized, for a heading."""
    return text[0].upper() + text[1:]


def listed(names: list[str]) -> str:
    """``a``, ``a and b``, ``a, b and c``."""
    if len(names) < 3:
        return " and ".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


PAIR_RANDOM_NOTE = (
    "Pairs assigned at random; both orders and repeats of a pair stay together."
)
SPLIT_NOTES = {
    "random": "Genes assigned at random.",
    "seqid30": "Whole protein clusters at 30% sequence identity.",
    "seqid50": "Whole protein clusters at 50% sequence identity.",
    "position": "Whole chromosome blocks (40 contiguous blocks).",
    "gene_holdout": "Genes split at random; a pair follows its genes.",
    "seqid30_gene_holdout": "Genes split by 30% identity cluster; a pair follows its genes.",
    "seqid50_gene_holdout": "Genes split by 50% identity cluster; a pair follows its genes.",
    "position_gene_holdout": "Genes split by chromosome block; a pair follows its genes.",
}


def board_url(task: str, family: str) -> str:
    """Site path of the leaderboard with one board of a task selected."""
    return f"/benchmark/leaderboard/?dataset={task}-{family.replace('_', '-')}-s0"


def aligned(lines: list[tuple[str, str]], limit: int = 88) -> list[str]:
    """Code lines with their comments on the same line, aligned in one column.

    A comment goes after its code, two spaces past the longest commented line of the
    block. A line that would then pass ``limit`` characters raises, so a block is
    never published with a comment that wraps.
    """
    column = max(len(code) for code, comment in lines if comment) + 2
    out = []
    for code, comment in lines:
        line = f"{code.ljust(column)}# {comment}" if comment else code
        if len(line) > limit:
            raise ValueError(f"{len(line)} characters, over {limit}: {line}")
        out.append(line)
    return out


def front_matter(title: str, label: str, description: str) -> list[str]:
    """Docusaurus front matter."""
    return [
        "---",
        f"title: {json.dumps(title)}",
        f"sidebar_label: {json.dumps(label)}",
        f"description: {json.dumps(description)}",
        "---",
        "",
    ]


def table(head: list[str], rows: list[list[str]], left: int = 1) -> list[str]:
    """A markdown table; the first ``left`` columns are left-aligned, the rest right."""
    align = [":--" if i < left else "--:" for i in range(len(head))]
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join(align) + " |"]
    return lines + ["| " + " | ".join(row) + " |" for row in rows] + [""]


def lighter(color: str, amount: float = 0.55) -> tuple[float, float, float]:
    """A color mixed toward white: the lighter member of a two-level bar."""
    r, g, b = to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def seed_stats(values: pd.Series) -> tuple[float, float, int]:
    """Mean, sample standard deviation and count of the defined values."""
    finite = values.dropna()
    if len(finite) == 0:
        return float("nan"), float("nan"), 0
    return (
        float(finite.mean()),
        float(finite.std(ddof=1)) if len(finite) > 1 else 0.0,
        len(finite),
    )


def result_table(
    runs: pd.DataFrame,
    features: list[str],
    column: str,
    rows: list[tuple[str, pd.DataFrame]],
    higher_is_better: bool = True,
) -> list[str]:
    """One row per split family, one column per representation, the best mean in bold.

    The best mean is the highest, or the lowest when ``higher_is_better`` is false.
    """
    body = []
    for label, part in rows:
        stats = [seed_stats(part.loc[part["feature"] == f, column]) for f in features]
        means = [m for m, _, n in stats if n]
        best = (
            (max(means) if higher_is_better else min(means)) if means else float("nan")
        )
        cells = []
        for mean, std, n in stats:
            if n == 0:
                cells.append("undefined")
                continue
            text = f"{mean:.3f} ± {std:.3f}"
            cells.append(f"**{text}**" if mean == best else text)
        body.append([label, *cells])
    return table(["Split family", *[REPRESENTATIONS[f][0] for f in features]], body)


def best_table(
    runs: pd.DataFrame, features: list[str], first: str, second: str
) -> list[str]:
    """Best representation per task and split family, by two metrics.

    One row per task and split family of every task whose metric table holds both
    ``first`` and ``second``, so the regression tasks and the binary one are two
    tables and every column header names its statistic.
    """
    rows = []
    for task, (stem, _, label, _, _) in PAGES.items():
        if first not in metrics_for(task):
            continue
        group = runs[
            (runs["task"] == task) & (runs["combine"].isin(["single", "concat"]))
        ]
        for family in group["family"].drop_duplicates():
            part = group[group["family"] == family]
            names: list[str] = []
            values: list[str] = []
            random_cell = ""
            for metric in (first, second):
                stats = {
                    f: seed_stats(part.loc[part["feature"] == f, f"test_{metric}"])
                    for f in features
                }
                defined = {f: v for f, v in stats.items() if v[2]}
                best = max(defined, key=lambda f, d=defined: d[f][0])
                names.append(REPRESENTATIONS[best][0])
                values.append(f"{defined[best][0]:.3f} ± {defined[best][1]:.3f}")
                if metric == first:
                    random_cell = f"{stats['random'][0]:.3f} ± {stats['random'][1]:.3f}"
            rows.append(
                [
                    f"[{label}](./{stem}.mdx)",
                    FAMILIES[family],
                    *names,
                    *values,
                    random_cell,
                ]
            )
    first_name = next(
        table_of_metrics[first][0]
        for task in PAGES
        if first in (table_of_metrics := metrics_for(task))
    )
    second_name = next(
        table_of_metrics[second][0]
        for task in PAGES
        if second in (table_of_metrics := metrics_for(task))
    )
    return table(
        [
            "Task",
            "Split family",
            f"Best by {first_name}",
            f"Best by {second_name}",
            f"Its {first_name}",
            f"Its {second_name}",
            f"Random features, {first_name}",
        ],
        rows,
        left=4,
    )


def figure(task: str, runs: pd.DataFrame, features: list[str], metric: str) -> str:
    """One panel per split family, one horizontal bar (or two) per representation.

    Drawn at Nature Biotechnology print size: the full page width (179 mm), at most
    170 mm tall, 7 pt labels and 6 pt tick labels. The page shows it no larger than that.
    """
    families = list(runs["family"].drop_duplicates())
    combines = list(runs["combine"].drop_duplicates())
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "svg.fonttype": "none",
        }
    )
    ncols = min(len(families), 4) if len(families) <= 4 else 3
    nrows = -(-len(families) // ncols)
    row_mm = 4.2 * len(features) * (1.5 if len(combines) > 1 else 1.0) + 17
    height_mm = min(nrows * row_mm, MAX_HEIGHT_MM)
    fig, grid = plt.subplots(
        nrows,
        ncols,
        figsize=(mm_to_in(PANEL_WIDTHS_MM["full"]), mm_to_in(height_mm)),
        sharey=True,
        sharex=True,
        squeeze=False,
    )
    axes = list(grid.ravel())
    span = 0.8 / len(combines)
    for axis, family in zip(axes, families):
        part = runs[runs["family"] == family]
        for i, feature in enumerate(features):
            for j, combine in enumerate(combines):
                mean, std, n = seed_stats(
                    part.loc[
                        (part["feature"] == feature) & (part["combine"] == combine),
                        f"test_{metric}",
                    ]
                )
                if n == 0:
                    continue
                color = PLOT_PALETTE[i]
                axis.barh(
                    i + (j + 0.5) * span - 0.4,
                    mean,
                    span,
                    xerr=std,
                    color=color if j == 0 else lighter(color),
                    edgecolor="black",
                    linewidth=0.4,
                    error_kw={"elinewidth": 0.5, "capsize": 1.2, "capthick": 0.5},
                )
        axis.axvline(0, color="black", linewidth=0.5)
        axis.set_title(FAMILIES[family], pad=3)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.xaxis.grid(True, linewidth=0.3, color="#cccccc")
        axis.set_axisbelow(True)
        axis.tick_params(width=0.5, length=2, labelbottom=True)
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.5)
            spine.set_color("black")
    for axis in axes[len(families) :]:
        axis.axis("off")
    for row in range(nrows):
        left = grid[row, 0]
        left.set_yticks(range(len(features)))
        left.set_yticklabels([REPRESENTATIONS[f][0] for f in features])
    grid[0, 0].invert_yaxis()
    for axis in axes[: len(families)]:
        axis.set_xlabel(metrics_for(task)[metric][1])
    if len(combines) > 1:
        handles = [
            Patch(
                facecolor="#666666",
                edgecolor="black",
                linewidth=0.4,
                label="Two genes concatenated",
            ),
            Patch(
                facecolor=lighter("#666666"),
                edgecolor="black",
                linewidth=0.4,
                label="Two genes summed",
            ),
        ]
        spare = axes[len(families) :]
        if spare:
            spare[0].legend(handles=handles, loc="center", frameon=False)
        else:
            fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(pad=0.6, w_pad=1.0, h_pad=1.2)
    name = f"linear_probes_{metric}_{PAGES[task][0]}"
    fig.savefig(OUT / f"{name}.png", dpi=300)
    fig.savefig(OUT / f"{name}.svg")
    plt.close(fig)
    return f"{name}.png"


def task_page(
    task: str, runs: pd.DataFrame, sizes: pd.DataFrame, features: list[str]
) -> None:
    """Write one task's page: the task, how to load it, its splits, example, baselines."""
    spec = ECOLI_TASKS[task]
    stem, title, label, example, measured = PAGES[task]
    mine = sizes[sizes["task"] == task]
    group = runs[runs["task"] == task]
    n_samples = int(mine["samples"].iloc[0])
    n_excluded = int(mine["excluded_records"].iloc[0])
    pair = spec.kind == "gene_pair"
    verb = perturbed(task)
    first_split = "gene_holdout_s0" if pair else "seqid30_s0"
    page = front_matter(title, label, spec.n_targets_note)
    page += [measured, ""]
    page += table(
        ["Property", "Value"],
        [
            ["Task name", f"`{task}`"],
            ["Dataset class", f"`{spec.dataset_module}.{spec.dataset_class}`"],
            ["Genome", f"`{spec.assembly_set}`"],
            [
                "One sample is",
                "a pair of deleted genes" if pair else f"one {verb} gene",
            ],
            ["Label", spec.n_targets_note],
            ["Benchmark samples", f"{n_samples:,}"],
            [
                "Records of the dataset set aside",
                f"{n_excluded:,} (listed with a reason in `task.excluded`)",
            ],
            ["Pinned splits", str(len(mine))],
        ],
        left=2,
    )
    if task not in BOARDLESS:
        links = ", ".join(
            f"[{FAMILIES[f].lower()}]({board_url(task, f)})"
            for f in mine["split"]
            .str.replace(r"_s\d+$", "", regex=True)
            .drop_duplicates()
        )
        page += [f"**Leaderboards for this task:** {links}.", ""]
    page += [
        "## Loading the task",
        "",
        "```python",
        "import os",
        "",
        "from torchcell.endpoint_http import DEFAULT_URL",
        "from torchcell.tasks import load_task",
        "",
        *aligned(
            [
                (
                    'os.environ.setdefault("TC_DATA_URL", DEFAULT_URL)',
                    "download the built store",
                ),
                (
                    'os.environ.setdefault("DATA_ROOT", ".")',
                    "files go under this folder",
                ),
            ]
        ),
        "",
        f'task = load_task("{task}")',
        f'split = task.split("{first_split}")',
        "",
        *aligned(
            [
                (
                    "task.genes[split.train]",
                    f"locus tags of the {verb} genes, shape (n, {2 if pair else 1})",
                ),
                ("task.y[split.train]", "labels, one column per target"),
                ("task.genome", "sequence, protein and annotation of each gene"),
                ("split.val", "row indices for model selection"),
            ]
        ),
        *aligned(
            [
                (
                    'split.unlock_test(reason="final evaluation")',
                    "test indices, with a warning",
                )
            ]
        ),
        "```",
        "",
        f"A sample is a benchmark sample when every {verb} gene resolves to one protein-coding gene of the genome. See the [overview](./index.mdx) for what a task object holds and how the test part is locked.",
        "",
        "## Splits",
        "",
        "Each family has several seeds. The name of a split is the family, `_s` and the seed.",
        "",
    ]
    rows = []
    mine = mine.assign(family=mine["split"].str.replace(r"_s\d+$", "", regex=True))
    for family, part in mine.groupby("family", sort=False):

        def span(column: str) -> str:
            low, high = int(part[column].min()), int(part[column].max())
            return f"{low:,}" if low == high else f"{low:,} to {high:,}"

        rows.append(
            [
                FAMILIES[family],
                f"`{family}_s0` to `{family}_s{len(part) - 1}`",
                PAIR_RANDOM_NOTE
                if pair and family == "random"
                else SPLIT_NOTES[family],
                span("train"),
                span("val"),
                span("test"),
            ]
        )
    page += table(
        ["Family", "Split names", "What is kept whole", "Train", "Validation", "Test"],
        rows,
        left=3,
    )
    if example is None:
        page += [
            "## Example script",
            "",
            f"This task has no example script of its own. [`load_ecoli_tasks.py`]({GITHUB}/{EXAMPLES.as_posix()}/load_ecoli_tasks.py) loads a task and prints what it holds, and the four example scripts linked from the [overview](./index.mdx) are complete runs that fit a model and score the test part once; swap the task name for `{task}` and the rest is the same.",
            "",
        ]
    else:
        page += [
            "## Example script",
            "",
            f"[`{example}.py`]({GITHUB}/{EXAMPLES.as_posix()}/{example}.py) is a complete run in one file: it loads this task, builds 21 features from the protein of each deleted gene, fits ordinary least squares, reports the validation score and scores the test part once. Replace `protein_features` and `fit_predict_least_squares` with your model and keep the rest.",
            "",
            "```bash",
            'pip install "torchcell>=1.8.8"',
            f"python {example}.py",
            "```",
            "",
            "```python",
            (EXAMPLES / f"{example}.py").read_text(encoding="utf-8").rstrip("\n"),
            "```",
            "",
            "Output of one run:",
            "",
            "```text",
            Path(RESULTS, "examples", f"{example}.out")
            .read_text(encoding="utf-8")
            .rstrip("\n"),
            "```",
            "",
        ]
    page += [
        "## Linear-probe baselines",
        "",
        f"A frozen representation of each {verb} gene with ordinary least squares on top, for every split of this task. The representations and the fitting procedure are described in the [overview](./index.mdx#linear-probe-baselines).",
        "",
    ]
    seeds = "five seeds for random splits and three for every other family"
    table_of_metrics = metrics_for(task)
    binary = spec.headline_metric == "auroc"
    per_target = (
        ", separately for each target, and then averaged over the targets. "
        if not spec.n_targets_note.startswith("1 ")
        else ". "
    )
    for metric, (
        metric_name,
        _,
        metric_meaning,
        higher,
        drawn,
    ) in table_of_metrics.items():
        if not drawn:
            continue
        image = figure(task, group, features, metric)
        caption = (
            f"**Test {metric_name} of each linear probe on {label}.** The {metric_name} is {metric_meaning}. "
            + (
                "Each panel is one split family and each pair of bars is one gene representation. "
                if pair
                else "Each panel is one split family and each bar is one gene representation. "
            )
            + ""
            f"A bar is the mean over the seeds of that family ({seeds}) and its whisker is the sample standard deviation over those seeds. "
            + (
                f"The {metric_name} is computed on the test part from one least-squares fit of the 0/1 label on the training part, whose prediction is the score a gene is ranked by"
                if binary
                else "The correlation is computed on the test part from one least-squares fit on the training part"
            )
            + per_target
            + "Random features carry no biology and mark the level a representation must exceed. "
            + (
                "Dark bars concatenate the representations of the two genes and light bars sum them. "
                if pair
                else "A representation with no bar has an undefined value: one-hot features predict the training mean for a gene that was not in training, which is one number for every test gene. "
            )
            + (
                "The gene-holdout panels split the genes first: at random, by protein cluster (30% identity is the stricter cut) or by chromosome block."
                if pair
                else "The other panels hold out whole protein clusters (30% identity is the stricter cut) or whole chromosome blocks."
            )
        )
        page += [
            f"### {sentence(metric_name)}",
            "",
            f'<img src={{require("./{image}").default}} alt="Linear-probe test {metric_name} for {label}" style={{{{display: "block", width: "100%", maxWidth: "180mm", maxHeight: "170mm", height: "auto", objectFit: "contain"}}}} />',
            "",
            caption,
            "",
            f"The table gives the same numbers: mean ± sample standard deviation of the test {metric_name} over the seeds of each split family. The "
            + ("highest" if higher else "lowest")
            + " mean of each row is in bold. `undefined` marks a value no seed of that family defines.",
            "",
        ]
        for combine, sub in group.groupby("combine", sort=False):
            if combine != "single":
                page += [
                    f"Pair representation: the two genes {'concatenated' if combine == 'concat' else 'summed'} (`{combine}`).",
                    "",
                ]
            page += result_table(
                sub,
                features,
                f"test_{metric}",
                [
                    (FAMILIES[f], sub[sub["family"] == f])
                    for f in sub["family"].drop_duplicates()
                ],
                higher_is_better=higher,
            )
    undrawn = [name for name, entry in table_of_metrics.items() if not entry[4]]
    page += [
        "### " + sentence(listed([table_of_metrics[m][0] for m in undrawn])),
        "",
        "The other "
        + ("metric" if len(undrawn) == 1 else f"{WORDS[len(undrawn)]} metrics")
        + " of this task, as "
        + ("a table" if len(undrawn) == 1 else "tables")
        + ". Each cell is the mean ± sample standard deviation over the seeds of the split family, and the best mean of each row is in bold: the highest where a higher value is better and the lowest where a lower one is.",
        "",
    ]
    for metric, (
        metric_name,
        _,
        metric_meaning,
        higher,
        drawn,
    ) in table_of_metrics.items():
        if drawn:
            continue
        page += [
            "<details>",
            f"<summary>{sentence(metric_name)}: {metric_meaning}</summary>",
            "",
        ]
        for combine, sub in group.groupby("combine", sort=False):
            if combine != "single":
                page += [
                    f"Pair representation: the two genes {'concatenated' if combine == 'concat' else 'summed'} (`{combine}`).",
                    "",
                ]
            page += result_table(
                sub,
                features,
                f"test_{metric}",
                [
                    (FAMILIES[f], sub[sub["family"] == f])
                    for f in sub["family"].drop_duplicates()
                ],
                higher_is_better=higher,
            )
        page += ["</details>", ""]
    if pair:
        page += [
            "### Test pairs by how many genes are new",
            "",
            "Under gene holdout a test pair has either one gene that was in no training pair or two. The tables score the two kinds separately, by Pearson correlation.",
            "",
        ]
        holdout = group[group["family"].str.contains("gene_holdout")]
        for combine, sub in holdout.groupby("combine", sort=False):
            page += [f"Pair representation: `{combine}`.", ""]
            for column, kind in (
                ("test_pearson_one_new", "one gene new"),
                ("test_pearson_both_new", "both genes new"),
            ):
                page += [f"Test pairs with {kind}:", ""]
                page += result_table(
                    sub,
                    features,
                    column,
                    [
                        (FAMILIES[f], sub[sub["family"] == f])
                        for f in sub["family"].drop_duplicates()
                    ],
                )
    rank_short = int((group["rank"] < group["n_features"]).sum())
    page += [
        "### Reading these numbers",
        "",
        f"- This task has {len(group):,} probe runs, one per split"
        + (", representation and pair combination" if pair else " and representation")
        + ". Each is one ordinary least squares fit, which has no hyperparameter and no random step, so a rerun gives the same numbers.",
        f"- In {rank_short:,} of them the features do not determine a unique fit (at least as many features as training samples, or collinear features), and the minimum-norm solution is used.",
        "- Least squares is not restrained when a representation is wide relative to the number of training samples, so a wide representation can score below a narrow one, or below random features, for that reason alone.",
        "- Differences smaller than the standard deviations shown are not resolved by three to five seeds.",
        "- These are frozen, mean-pooled representations with a linear readout. They are a floor for models that are fine-tuned, nonlinear or use the cell graph, and they say nothing about what such models reach.",
        "",
        f"Every run, with validation scores and all {WORDS[len(table_of_metrics)]} metrics, is in [`linear_probes.csv`]({GITHUB}/{RESULTS}/linear_probes.csv).",
        "",
    ]
    page += ["## Boards", ""]
    if task in BOARDLESS:
        page += [BOARDLESS[task], ""]
    else:
        families = list(mine["family"].drop_duplicates())
        page += [
            "The [leaderboard](../../leaderboard.mdx) has one board per split family of this task, on the seed-0 split. The linear probes above are its baseline rows. The other seeds are in the package for your own experiments and have no board.",
            "",
        ]
        page += table(
            ["Open the board", "Board name", "Split"],
            [
                [
                    f"[{FAMILIES[f]}]({board_url(task, f)})",
                    f"`{task}-{f.replace('_', '-')}-s0`",
                    f"`{f}_s0`",
                ]
                for f in families
            ],
            left=3,
        )
        if not spec.n_targets_note.startswith("1 target"):
            page += [
                "The board names a target with letters, digits and `_.:|+-` only, so a feature written `<L>` in the dataset is `mean_L` on the board, `<SA/V>` is `mean_SA_per_V` and `%2N` is `pct_2N`.",
                "",
            ]
    (OUT / f"{stem}.mdx").write_text("\n".join(page), encoding="utf-8")


def overview(runs: pd.DataFrame, sizes: pd.DataFrame, features: list[str]) -> None:
    """Write the overview page: tasks, loading, the test lock, splits, the baselines."""
    page = front_matter(
        "E. coli tasks",
        "Overview",
        f"{len(PAGES)} E. coli benchmark tasks, how to load them, their splits and the baseline method.",
    )
    page += [
        f"{len(PAGES)} benchmark tasks built from {len({spec.dataset_slug for spec in ECOLI_TASKS.values()})} *Escherichia coli* K-12 datasets. Each asks a model to predict a measured phenotype of a strain from the genes that were deleted or knocked down. Where one dataset measured every gene in several conditions, each condition is its own task, because a representation of a gene cannot tell the conditions apart. Every task has its own page with its splits and baseline results.",
        "",
    ]
    for task, (stem, title, _, _, _) in PAGES.items():
        mine = sizes[sizes["task"] == task]
        spec = ECOLI_TASKS[task]
        page.append(
            f"- [{title}](./{stem}.mdx): {int(mine['samples'].iloc[0]):,} samples, {spec.n_targets_note.split(':')[0]}, {len(mine)} splits."
        )
    page += [
        "- [Processing notebook](./processing.mdx): how a dataset becomes a task, step by step.",
        "",
        "## Terms",
        "",
        "- **Locus tag.** The identifier a genome annotation gives a gene, for example `b0002` in MG1655 or `BW25113_0002` in BW25113.",
        "- **Keio collection.** The set of *E. coli* K-12 BW25113 strains that each have one non-essential gene deleted (Baba 2006).",
        "- **eSGA.** *E. coli* synthetic genetic array: double mutants are made by conjugation between an arrayed set of single mutants and a donor mutant, and scored by colony size.",
        "- **S-score.** The interaction score of a gene pair from eSGA: negative when the double mutant grows worse than expected from its single mutants, positive when it grows better.",
        "- **Modified z-score.** The level of an ion in one strain standardized across strains.",
        "- **CRISPRi.** CRISPR interference: a catalytically dead Cas9 is guided to a gene by an sgRNA and blocks its transcription, so the gene is knocked down rather than deleted. It reaches essential genes, which a deletion collection cannot.",
        "- **sgRNA fitness.** In a pooled CRISPRi screen, the log2 ratio of a guide's reads after a selection to its reads in the control, so a negative number is a guide whose knockdown was depleted.",
        "- **Condition.** The medium, time point or selection a measurement was made under. Each condition of a dataset is its own task.",
        "- **Target.** One number a model predicts for a sample. A task has 1, 15, 339, 1,321 or 7,534 targets.",
        "- **Seed.** One random assignment of units to train, validation and test. A split family has three or five seeds.",
        "- **Representation.** A fixed vector of numbers that stands for a gene, for example a protein language model's output averaged over the positions of the sequence.",
        "- **Ordinary least squares (OLS).** The linear model that minimizes the squared error on the training samples. It has no hyperparameter. When the features do not determine a unique fit, the minimum-norm solution is taken.",
        "",
        "## Loading a task",
        "",
        'Install with `pip install "torchcell>=1.8.8"`. One function returns a processed task; its argument is the task name.',
        "",
        "```python",
        "import os",
        "",
        "from torchcell.endpoint_http import DEFAULT_URL",
        "from torchcell.tasks import load_task",
        "",
        *aligned(
            [
                (
                    'os.environ.setdefault("TC_DATA_URL", DEFAULT_URL)',
                    "download the built stores",
                ),
                (
                    'os.environ.setdefault("DATA_ROOT", ".")',
                    "files go under this folder",
                ),
            ]
        ),
        "",
        'growth = load_task("ecoli-growth-rate-campos2018")',
        'morphology = load_task("ecoli-morphology-campos2018")',
        'interactions = load_task("ecoli-gene-interaction-babu2014")',
        'metabolome = load_task("ecoli-metabolome-fuhrer2017")',
        "",
        "from torchcell.tasks import TASKS" + "  # every task name",
        "```",
        "",
        "`TC_DATA_URL` names the server the built dataset stores are downloaded from, and `DEFAULT_URL` is the public one; without it a store is built from the publisher's files, which is slow. `load_task` downloads the store, fetches the genome whose namespace the stored gene identifiers are in when it is absent, matches each record to genes of that genome, reads the labels and attaches the pinned splits. Every task object has the same parts:",
        "",
        "```python",
        "task = growth",
        *aligned(
            [
                (
                    "task.samples",
                    "one row per sample: record index, identifiers, locus tags",
                ),
                (
                    "task.genes",
                    "locus tags of the perturbed genes, shape (n, 1) or (n, 2)",
                ),
                (
                    "task.y",
                    "labels, (n, n_targets); nan where a target was not measured",
                ),
                ("task.targets", "name of each label column"),
                (
                    "task.genome",
                    "the genome; task.genome[locus_tag].protein.seq is a protein",
                ),
                ("task.excluded", "records that are not samples, each with its reason"),
                ("task.split_names", "names of the pinned splits"),
            ]
        ),
        "",
        'split = task.split("seqid30_s0")',
        *aligned(
            [
                ("split.train, split.val", "row indices into task.genes and task.y"),
                (
                    "task.score(task.y[split.val], prediction)",
                    "Pearson, Spearman, R2, MSE, MAE",
                ),
            ]
        ),
        "```",
        "",
        f"[`load_ecoli_tasks.py`]({GITHUB}/{EXAMPLES.as_posix()}/load_ecoli_tasks.py) is this as one runnable file: it loads all four tasks and prints their samples, labels, splits and one gene's DNA, coding sequence and protein, with no model.",
        "",
        "The split files ship inside the package and are checked against a sha256 recorded in the code. The samples built on your machine must equal the samples the split file was written for, row for row, or `load_task` raises.",
        "",
        "Because every script reaches the processed task through `load_task`, a submitted script can be checked: one that never calls `load_task` built its own samples or splits, and one that calls `unlock_test` read the test part.",
        "",
        "## The test part is locked",
        "",
        "`split.train` and `split.val` are plain index arrays. `split.test` raises `TestSplitLocked`. The test indices come from",
        "",
        "```python",
        'test = split.unlock_test(reason="final evaluation of the model selected on validation")',
        "```",
        "",
        "which requires a reason and emits a `TestSplitWarning` on every call. Fit on train, choose the model and every hyperparameter on validation, and unlock the test part once for the final number.",
        "",
        "## Split families",
        "",
        "Train, validation and test hold about 80%, 10% and 10% of the unit that is split, and a unit is never divided. Each task page lists its own splits and their sizes.",
        "",
        "- **Random.** Genes at random. For pairs, pairs at random, with the two orders of a pair and repeated measurements of it kept together.",
        "- **Sequence identity 30% and 50%.** Whole protein clusters. A cluster is a connected component of an all-against-all MMseqs2 search at that identity over 80% of both sequences, so a test protein has no reported hit to a training protein at or above the threshold.",
        "- **Chromosome position.** Whole chromosome blocks (40 contiguous blocks of equal gene count), so the genes of an operon stay on one side.",
        "- **Gene holdout** (pair task). The genes are split first, at random, by cluster or by block. A pair is test when either gene is a test gene, validation when neither is test and either is validation, and train when both are training genes.",
        "",
        "## Linear-probe baselines",
        "",
        "The first baselines are linear probes: a frozen representation of each perturbed gene and ordinary least squares on top. They measure how much of a label a linear readout of a gene representation recovers under each kind of split.",
        "",
    ]
    single = runs[runs["combine"] == "single"]
    widths = {
        f: "one per gene of the task"
        if f == "one_hot"
        else f"{int(single.loc[single['feature'] == f, 'n_features'].iloc[0]):,}"
        for f in features
    }
    page += table(
        ["Representation", "Reads", "Model and pooling", "Numbers per gene"],
        [
            [
                REPRESENTATIONS[f][0],
                REPRESENTATIONS[f][1],
                REPRESENTATIONS[f][2],
                widths[f],
            ]
            for f in features
        ],
        left=3,
    )
    page += [
        "A single-gene sample is its gene's representation. A gene-pair sample is the two representations concatenated in stored order, or summed. Features are standardized with the training mean and standard deviation, and one ordinary least squares model with an intercept is fit per task, split and representation, on all targets at once. There is no hyperparameter and no random step, so validation is reported but nothing is chosen on it, and the test part is unlocked once per split. When a representation has at least as many numbers as there are training samples, or collinear numbers, the minimum-norm solution is taken. A sequence longer than a model's window is truncated from its end.",
        "",
        "### Metrics",
        "",
        "Every regression task reports the same five metrics, the ones a regression board is graded with: "
        + "; ".join(
            f"**{name}**, {meaning}" for name, _, meaning, _, _ in METRICS.values()
        )
        + ". A task whose label is binary reports three instead: "
        + "; ".join(
            f"**{name}**, {meaning}"
            for name, _, meaning, _, _ in CLASSIFICATION_METRICS.values()
        )
        + ". Each is computed on the test part for every target and averaged over the targets. A task page draws its first two and gives the rest as tables.",
        "",
        "### Best representation per task and split family",
        "",
        "The representation with the highest mean test Pearson correlation and the one with the highest mean test Spearman correlation in each split family, with the Pearson correlation of random features beside them. Means and sample standard deviations are over the seeds of the family. For the pair task the two genes are concatenated. The one task with a binary label is in the table below this one, because it is scored by AUROC rather than by a correlation.",
        "",
    ]
    page += best_table(runs, features, "pearson", "spearman")
    page += [
        "### Best representation on the binary task",
        "",
        "The same table for the task whose label is binary, by test AUROC and test average precision. 0.5 is the AUROC of a model whose order carries nothing.",
        "",
    ]
    page += best_table(runs, features, "auroc", "average_precision")
    (OUT / "index.mdx").write_text("\n".join(page), encoding="utf-8")


def main() -> None:
    """Write the combined run table, the overview page, the task pages and the figures."""
    OUT.mkdir(parents=True, exist_ok=True)
    runs = pd.concat(
        [
            pd.read_csv(p)
            for p in sorted(glob.glob(osp.join(RESULTS, "probes", "*.csv")))
        ],
        ignore_index=True,
    )
    runs.to_csv(osp.join(RESULTS, "linear_probes.csv"), index=False)
    features = [f for f in REPRESENTATIONS if f in set(runs["feature"])]
    sizes = pd.read_csv(osp.join(RESULTS, "splits_summary.csv"))
    overview(runs, sizes, features)
    for task in PAGES:
        task_page(task, runs, sizes, features)
    print(f"{len(runs)} runs, {len(features)} representations; wrote {OUT}")


if __name__ == "__main__":
    main()
