# experiments/048-pputida-isoprenol-cgt/scripts/task_card.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.task_card]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/task_card
"""Write the task card of the P. putida isoprenol titer task.

The page a reader of the benchmark site lands on: how to get the data and load
the task, what each split family asks, the protocol a result is reported under,
the scoring rules, the linear floors over every split, and the caveats a result
has to carry. Every number in it is read from the committed artifacts
(``splits_summary.csv``, ``task_linear_baselines.csv``,
``task_board_metrics.csv``, ``campaign_cycle_audit.json``) rather than typed in,
so the card cannot drift from the splits it describes.

NOTHING ON THE PAGE CREDITS THE SCRIPT THAT MADE IT. Where a maintainer needs to
know which script produced a figure or a table, the sentence is written as an
HTML comment, which MDX does not render, so a reader never reads the repository
back to itself.

The page is written under ``experiments/048-pputida-isoprenol-cgt/website/`` in
the layout of ``experiments/050-ecoli-benchmark/website/``. **It is not
published**: deploying it to the benchmark site is a separate, owner-driven step.

    python experiments/048-pputida-isoprenol-cgt/scripts/task_card.py
"""

from __future__ import annotations

import json
import os
import os.path as osp
import shutil
from collections.abc import Callable
from typing import Any

import pandas as pd
from dotenv import load_dotenv

from torchcell.tasks.pputida import PPUTIDA_TASKS, TASK_NAME

load_dotenv()

EXPERIMENT = osp.join(os.environ["EXPERIMENT_ROOT"], "048-pputida-isoprenol-cgt")
RESULTS = osp.join(EXPERIMENT, "results")
PAGE = osp.join(
    EXPERIMENT,
    "website",
    "benchmark",
    "datasets",
    "pputida",
    "isoprenol-titer-carruthers2025.mdx",
)

#: Where the runnable example the card links to lives, on the default branch.
EXAMPLES = "examples/benchmark"
GITHUB = "https://github.com/Mjvolk3/torchcell/blob/main"

#: What each family of splits asks, in the order the card lists them.
FAMILIES: tuple[tuple[str, str, str], ...] = (
    (
        "Forward DBTL rounds",
        "dbtl_r",
        "Test is every culture of DBTL cycle *k*; train and validation are "
        "everything measured before it, and the later cycles are `unused`. "
        "`_temporal` validates on cycle *k - 1*, so selection faces the same "
        "one-cycle extrapolation the test does; `_grouped` validates on a fifth "
        "of the designs of every earlier cycle.",
    ),
    (
        "Gene similarity, cycle-0 screen",
        "screen_gene_similarity_s",
        "The 121 single-target knockdowns of cycle 0, split by whole MMseqs2 "
        "cluster at 30% sequence identity. Asks whether a model places a gene it "
        "has never seen perturbed.",
    ),
    (
        "Random genes, cycle-0 screen",
        "screen_random_s",
        "The same genes split at random, the matched control for the similarity split.",
    ),
    (
        "Leave one gene out of its combinations",
        "combo_lgo_",
        "Test is every combination design containing that gene; train and "
        "validation are the other combination designs plus the cycle-0 singles "
        "with that gene's own single knockdown held out. One fold per gene that "
        "carries ten or more combination designs.",
    ),
    (
        "Random designs",
        "design_random_s",
        "All campaign cultures, 80/10/10 by construct, every cycle in every "
        "part. The in-distribution ceiling the other families are read against.",
    ),
)


def span(values: list[int]) -> str:
    """A set of counts as ``low to high``, or as one number when they agree."""
    low, high = int(min(values)), int(max(values))
    return f"{low:,}" if low == high else f"{low:,} to {high:,}"


def family_rows(summary: pd.DataFrame) -> list[str]:
    """One table row per split family, with its sizes as ranges."""
    rows = []
    for title, prefix, asks in FAMILIES:
        inside = summary[summary["split"].str.startswith(prefix)]
        names = inside["split"].tolist()
        shown = (
            f"`{names[0]}` to `{names[-1]}`"
            if len(names) > 2
            else ", ".join(f"`{n}`" for n in names)
        )
        sizes = [
            span(inside[column].tolist())
            for column in (
                "train_cultures",
                "val_cultures",
                "refit_cultures",
                "test_cultures",
            )
        ]
        rows.append(
            f"| {title} | {shown} | {len(names)} | "
            + " | ".join(sizes)
            + f" | {asks} |"
        )
    return rows


def number(value: float, fmt: str = "%+.3f") -> str:
    """A metric as text, ``n/a`` when it is undefined."""
    return "n/a" if value != value else fmt % value


def round_rows(summary: pd.DataFrame, floors: pd.DataFrame) -> list[str]:
    """One row per forward round: sizes, test-design novelty, and both floors."""
    by_key = {
        (str(row["split"]), str(row["fit"])): {str(k): v for k, v in row.items()}
        for row in floors.to_dict("records")
    }
    sizes = {
        str(row["split"]): {str(k): v for k, v in row.items()}
        for row in summary.to_dict("records")
    }
    rows = []
    for round_k in range(1, 7):
        for variant in ("temporal", "grouped"):
            name = f"dbtl_r{round_k}_{variant}"
            s = sizes[name]
            ridge = by_key[(name, "ridge")]
            ols = by_key[(name, "ols")]
            rows.append(
                f"| `{name}` | {int(s['train_cultures']):,} | "
                f"{int(s['val_cultures']):,} | {int(s['refit_cultures']):,} | "
                f"{int(s['test_cultures']):,} | {int(s['test_constructs'])} | "
                f"{int(s['test_constructs_novel'])} | "
                f"{int(s['test_constructs_repeated'])} | "
                f"{number(float(ridge['design_r2']))} | "
                f"{number(float(ridge['design_spearman']))} | "
                f"{number(float(ols['design_r2']))} | "
                f"{number(float(ols['design_spearman']))} |"
            )
    return rows


#: The three linear floors, in the order the baseline tables put them: the
#: ``method_id`` of ``task_board_metrics.csv`` and the column heading.
FLOORS: tuple[tuple[str, str], ...] = (
    ("ridge", "Ridge"),
    ("ridge_lambda0", "Minimum-norm LS"),
    ("ols", "OLS"),
)

#: The groups the baseline tables average over, in order: the heading, and the
#: test a split name has to pass to be in the group. The forward rounds are two
#: groups and not one because a result on this task names its validation variant,
#: so averaging a temporal round with a grouped one mixes two protocols.
GROUPS: tuple[tuple[str, Callable[[str], bool]], ...] = (
    (
        "Forward DBTL rounds, temporal validation",
        lambda s: s.startswith("dbtl_r") and s.endswith("_temporal"),
    ),
    (
        "Forward DBTL rounds, grouped validation",
        lambda s: s.startswith("dbtl_r") and s.endswith("_grouped"),
    ),
    (
        "Gene similarity, cycle-0 screen",
        lambda s: s.startswith("screen_gene_similarity_s"),
    ),
    ("Random genes, cycle-0 screen", lambda s: s.startswith("screen_random_s")),
    ("Leave one gene out of its combinations", lambda s: s.startswith("combo_lgo_")),
    ("Random designs", lambda s: s.startswith("design_random_s")),
)

#: Each metric of a baseline table: the column of ``task_board_metrics.csv``
#: after its level prefix, the heading, whether the best value is the highest,
#: how many decimals it is shown to, and what it means.
METRICS: tuple[tuple[str, str, bool, int, str], ...] = (
    (
        "spearman",
        "Spearman",
        True,
        3,
        "the correlation between the ranks of the predicted and the measured "
        "titers, which does not depend on the scale of the predictions",
    ),
    (
        "pearson",
        "Pearson",
        True,
        3,
        "the linear correlation between the predicted and the measured titers",
    ),
    (
        "r2",
        "R2",
        True,
        3,
        "one minus the squared error divided by the variance of the measured "
        "titers; 0 is the score of predicting the test part's own mean and a "
        "negative value does worse than that constant",
    ),
    ("mae", "MAE", False, 1, "mean absolute error, in ug/mL"),
    ("rmse", "RMSE", False, 1, "root mean squared error, in ug/mL"),
    ("mse", "MSE", False, 0, "mean squared error, in squared ug/mL"),
)


def summarize(values: list[float], digits: int) -> tuple[float, str]:
    """Mean and spread of a group's splits as text, and the mean for comparing.

    ``undefined`` when no split of the group has a defined value, which is what
    an indicator baseline gives on a gene-holdout split: every test gene is
    unseen in training, so the fit predicts one constant and has no rank
    correlation. A group with one split shows the value alone.
    """
    defined = [v for v in values if v == v]
    if not defined:
        return float("nan"), "undefined"
    mean = sum(defined) / len(defined)
    if len(defined) == 1:
        return mean, f"{mean:.{digits}f}"
    spread = (sum((v - mean) ** 2 for v in defined) / (len(defined) - 1)) ** 0.5
    return mean, f"{mean:.{digits}f} ± {spread:.{digits}f}"


def floor_table(
    metrics: pd.DataFrame, level: str, metric: str, higher_is_better: bool, digits: int
) -> list[str]:
    """One metric of the three floors at one level, averaged over each group.

    A row is a group of splits, a column is a floor, a cell is the mean and the
    sample spread over that group's splits, and the best mean of a row is bold.
    Best is decided on the mean AS SHOWN, so two floors whose cells read the same
    are both bold: minimum-norm least squares and OLS differ in the last bits of
    the arithmetic on most splits, and bolding one of two identical cells would
    claim a difference a reader cannot see.
    """
    rows = [
        "| Split group | Splits | " + " | ".join(name for _, name in FLOORS) + " |",
        "| :-- | --: | " + " | ".join("--:" for _ in FLOORS) + " |",
    ]
    for title, belongs in GROUPS:
        inside = metrics[metrics["split"].map(belongs)]
        cells: list[tuple[float, str]] = []
        for fit, _ in FLOORS:
            values = inside[inside["method_id"] == fit][f"{level}_{metric}"]
            cells.append(summarize([float(v) for v in values], digits))
        best = [round(value, digits) for value, _ in cells if value == value]
        target = (max(best) if higher_is_better else min(best)) if best else None
        shown = [
            f"**{text}**"
            if target is not None and round(value, digits) == target
            else text
            for value, text in cells
        ]
        splits = inside["split"].nunique()
        rows.append(f"| {title} | {splits} | " + " | ".join(shown) + " |")
    return rows


def per_split_rows(metrics: pd.DataFrame) -> list[str]:
    """Every split and floor, with the six design-mean metrics of each."""
    rows = [
        "| Split | Fit | Test designs | Spearman | Pearson | R2 | MAE | RMSE | MSE |",
        "| :-- | :-- | --: | --: | --: | --: | --: | --: | --: |",
    ]
    by_key = {
        (str(row["split"]), str(row["method_id"])): row
        for row in metrics.to_dict("records")
    }
    for split in metrics["split"].unique():
        for fit, name in FLOORS:
            row = by_key[(str(split), fit)]
            rows.append(
                f"| `{split}` | {name} | {int(row['design_n'])} | "
                f"{number(float(row['design_spearman']))} | "
                f"{number(float(row['design_pearson']))} | "
                f"{number(float(row['design_r2']))} | "
                f"{number(float(row['design_mae']), '%.1f')} | "
                f"{number(float(row['design_rmse']), '%.1f')} | "
                f"{number(float(row['design_mse']), '%.0f')} |"
            )
    return rows


def download_lines(spec: Any, archives: dict[str, Any]) -> list[str]:
    """The download section, which says only what the archive state measured.

    An archive for this task's store is on the public endpoint, or it is not, and
    the page says which. Claiming a download that nobody can run would send a
    colleague to an endpoint that answers nothing.
    """
    served = next(
        row for row in archives["stores"] if row["dataset_class"] == spec.dataset_class
    )
    table = [
        "| dataset | loader | store slug |",
        "| :-- | :-- | :-- |",
        f"| Isoprenol titer | `{spec.dataset_module}.{spec.dataset_class}` | "
        f"`{spec.dataset_slug}` |",
        "",
    ]
    held = (
        "The store also ships the per-culture campaign table "
        "(`preprocess/pass_filter.csv`) the task joins the DBTL cycle from, so a "
        "store unpacked without its `preprocess/` directory cannot be made into "
        "this task."
    )
    if not served["served_archives"]:
        return [
            "The dataset this task reads is served by the knowledge graph and is "
            "**not on the `tc-data` download endpoint yet**, so `load_task` "
            "builds its store from the publisher's files, which takes longer "
            "than a download but needs nothing else. The store is built under "
            "the current folder, or under `DATA_ROOT` when that is set. Leave "
            "`TC_DATA_URL` unset.",
            "",
            *table,
            f"The store holds {served['records']:,} records, which is the number "
            f"the release the graph serves records for it "
            f"({archives['release']}). " + held,
            "",
            "{/* Packaging is blocked; results/task_dataset_archive_state.json "
            "holds the measurement and the campaign note the steps. When an "
            "archive is served, this section turns into the download recipe by "
            "itself. */}",
        ]
    return [
        "The built store is packaged as an archive for the `tc-data` download "
        "endpoint, which is public and needs no key. `load_task` downloads it "
        "when `TC_DATA_URL` is set and builds the store from the publisher's "
        "files when it is not, which is slow. " + held,
        "",
        *table,
        "```python",
        "from pathlib import Path",
        "",
        "from torchcell.datasets.client import DatasetClient, unpack_artifact",
        "",
        "client = DatasetClient.from_env()  # TC_DATA_URL if set, else the public endpoint",
        f'artifact = client.select("{spec.dataset_slug}")  # newest supported row on this major.minor',
        "if artifact is None:",
        '    raise SystemExit("nothing compatible with the installed torchcell")',
        "archive = client.download(artifact, dest=Path(artifact.archive))  # verifies sha256",
        f'unpack_artifact(archive, Path("data/torchcell") / "{spec.dataset_slug}")',
        "```",
    ]


def loading_env_lines(archives: dict[str, Any], spec: Any) -> list[str]:
    """The environment a reader sets before ``load_task``, as the archive allows.

    ``TC_DATA_URL`` is what makes the loader download the built store instead of
    building it, so it belongs in the snippet only once the archive is served.
    """
    served = next(
        row for row in archives["stores"] if row["dataset_class"] == spec.dataset_class
    )
    if not served["served_archives"]:
        return []
    return [
        'os.environ.setdefault("TC_DATA_URL", DEFAULT_URL)  # download the built store'
    ]


def loading_lines(archives: dict[str, Any], spec: Any) -> list[str]:
    """The imports of the loading snippet, and the environment when one is needed.

    ``load_task`` defaults ``DATA_ROOT`` to the current folder, so a snippet with
    no served archive is the one import and nothing else.
    """
    environment = loading_env_lines(archives, spec)
    if not environment:
        return ["from torchcell.tasks import load_task", ""]
    return [
        "import os",
        "",
        "from torchcell.endpoint_http import DEFAULT_URL",
        "from torchcell.tasks import load_task",
        "",
        *environment,
        "",
    ]


FIGURE_STEM = "pputida-isoprenol-task-splits"


def copy_figure() -> str:
    """Put the split figure beside the card and return its file name.

    The card references the SVG, which is the same file the campaign note embeds
    and the same one draw.io exported, so the page and the note cannot show two
    different figures.
    """
    source = osp.join(
        osp.dirname(os.environ["ASSET_IMAGES_DIR"]),
        "drawio",
        f"{FIGURE_STEM}.drawio.svg",
    )
    if not osp.exists(source):
        raise SystemExit(
            f"{source} is missing; run figure_task_splits.py and export it first"
        )
    shutil.copy(source, osp.join(osp.dirname(PAGE), f"{FIGURE_STEM}.svg"))
    return f"{FIGURE_STEM}.svg"


def main() -> None:
    """Write the card from the committed artifacts."""
    summary = pd.read_csv(osp.join(RESULTS, "splits_summary.csv"))
    floors = pd.read_csv(osp.join(RESULTS, "task_linear_baselines.csv"))
    board_metrics = pd.read_csv(osp.join(RESULTS, "task_board_metrics.csv"))
    metrics = board_metrics[board_metrics["method_kind"] == "baseline"]
    with open(osp.join(RESULTS, "campaign_cycle_audit.json"), encoding="utf-8") as f:
        audit = json.load(f)
    with open(osp.join(RESULTS, "task_boards_index.json"), encoding="utf-8") as f:
        index = json.load(f)
    with open(
        osp.join(RESULTS, "task_dataset_archive_state.json"), encoding="utf-8"
    ) as f:
        archives = json.load(f)
    spec = PPUTIDA_TASKS[TASK_NAME]
    per_cycle = audit["per_cycle"]
    cultures = sum(int(row["cultures"]) for row in per_cycle)
    os.makedirs(osp.dirname(PAGE), exist_ok=True)
    figure = copy_figure()

    lines = [
        "---",
        f'title: "{spec.title}"',
        'sidebar_label: "Isoprenol titer (Carruthers 2025)"',
        f'description: "{spec.n_targets_note}"',
        "---",
        "",
        "Carruthers and colleagues ran six automated design-build-test-learn "
        "cycles of multiplexed CRISPRi over an isoprenol-producing *Pseudomonas "
        "putida* KT2440 chassis, each cycle choosing its guide arrays from the "
        "previous cycles' results. The label is the isoprenol titer of one "
        "culture in ug/mL. A model receives the genes a strain's guides target "
        "and predicts that number.",
        "",
        "| Property | Value |",
        "| :-- | :-- |",
        f"| Task name | `{spec.name}` |",
        f"| Dataset class | `{spec.dataset_module}.{spec.dataset_class}` |",
        f"| Genome | `{spec.assembly_set}` |",
        "| One sample is | one released culture |",
        f"| Label | {spec.n_targets_note} |",
        f"| Benchmark samples | {cultures:,} campaign cultures |",
        f"| Designs | {audit['distinct_constructs']} constructs over "
        f"{audit['strain_cycles']} (construct, cycle) strain-cycles |",
        f"| Records of the dataset set aside | "
        f"{audit['panel_and_induced_cultures']} Source Data panel and induced "
        "cultures (listed with a reason in `task.excluded`) |",
        f"| Pinned splits | {len(summary)} |",
        "",
        f"![The splits of the task](./{figure})",
        "",
        "**The splits of the task.** **a**, The campaign's seven cycles: cycle 0 "
        "is a single-guide screen of 121 genes, cycles 1 to 6 combine two to four "
        "of those same genes, and cycle 3 re-measures most of cycle 2 on the "
        "repaired vector. **b**, One split per forward round, test on cycle *k*, "
        "train on everything before it, the later cycles in no part. **c**, The "
        "gene splits, asked apart from the rounds. **d**, The protocol.",
        "",
        "{/* The figure is drawn by "
        "experiments/048-pputida-isoprenol-cgt/scripts/figure_task_splits.py from "
        "the committed split summary, and this page by "
        "experiments/048-pputida-isoprenol-cgt/scripts/task_card.py from "
        "results/splits_summary.csv, results/task_linear_baselines.csv, "
        "results/task_board_metrics.csv and results/campaign_cycle_audit.json. "
        "Keep that out of the rendered page. */}",
        "",
        "## Getting the data",
        "",
        *download_lines(spec, archives),
        "",
        "## Loading the task",
        "",
        "```python",
        *loading_lines(archives, spec),
        f'task = load_task("{spec.name}")',
        "task.samples      # one row per culture: record index, key, construct, cycle, filter flag",
        "task.genes        # the CRISPRi target locus tags, padded to 4 columns",
        "task.y            # titers in ug/mL, one column",
        "task.genome       # sequence, protein and annotation of each KT2440 gene",
        "task.excluded     # the records that are not samples, each with its reason",
        "task.split_names  # the names of the pinned splits",
        "```",
        "",
        f"[`load_pputida_task.py`]({GITHUB}/{EXAMPLES}/load_pputida_task.py) is "
        "this as one runnable file: it loads the task and prints its samples, "
        "titers, cycles, splits, the design-mean averaging and one gene's DNA "
        "and protein, with no model.",
        "",
        "The split file ships inside the package and is checked against a sha256 "
        "recorded in the code. The samples built on your machine must equal the "
        "samples the split file was written for, row for row, or `load_task` "
        "raises rather than scoring a different set of cultures.",
        "",
        "## The protocol, and why it fits twice",
        "",
        "A forward round asks what the campaign itself asked: given every "
        "culture measured up to round *k*, how well is round *k* predicted? The "
        "parts are the usual `train`, `val` and `test`; what the round adds is a "
        "second fit, not a fourth part.",
        "",
        "1. The SELECTION FIT, on `split.train`, choosing the hyperparameters "
        "and the stopping rule on `split.val`.",
        "2. The FINAL FIT, the model whose score is reported, on "
        "`split.train_and_val`: those two parts together, which is everything "
        "measured before the test cycle.",
        "3. One prediction of `split.unlock_test(...)`.",
        "",
        "Reporting the selection fit instead scores a model that was denied the "
        "most recent cycle, which no lab would do. The cycles AFTER the test "
        "cycle are in no part at all: `split.unused` names them, because they "
        "are data the lab did not have. (`split.refit` is the earlier name of "
        "`split.train_and_val` and returns the same rows.)",
        "",
        "```python",
        "from torchcell.tasks import load_task",
        "",
        f'task = load_task("{spec.name}")',
        'split = task.split("dbtl_r4_temporal")',
        "",
        "task.genes[split.train_and_val]   # the CRISPRi targets, padded to 4 columns",
        "task.y[split.train_and_val]       # titers in ug/mL, one column",
        "split.val                 # choose hyperparameters here",
        "split.train_and_val       # the final fit, the model that is scored",
        'split.unlock_test(reason="final evaluation")  # read once',
        "```",
        "",
        "## Scoring",
        "",
        "The headline is **Spearman over design means within the test set**: "
        "three cultures of one construct in one cycle are three readings of one "
        "quantity, so scoring cultures weights a design by how many times it was "
        "plated and lets replicate noise into the rank correlation. "
        "`torchcell.tasks.pputida.design_means` does that averaging.",
        "",
        "A result reports the six standard metrics of the benchmark, Spearman, "
        "Pearson, R2, MAE, RMSE and MSE, at each of three levels: over design "
        "means, which is the headline, over all test cultures, and over the test "
        "cultures that passed the authors' CRISPRi filter. R2 is against the test "
        "part's own mean, so 0 is the score of predicting that constant and a "
        "negative value does worse than it. A test set with fewer than ten "
        "designs gets no rank correlation, and neither does a prediction that is "
        "constant.",
        "",
        "`passed_crispri_filter`, the authors' own QC flag, is a column on every "
        "sample and no culture is dropped for it: the paper is explicit that the "
        "filter shaped only its own model training. Report every metric on all "
        "test cultures and on the passing ones.",
        "",
        "The leaderboard orders a board by Pearson over cultures, which is the "
        f"service's primary metric for every regression task (`{spec.headline_metric}` "
        "in `TaskSpec`). That is not this task's headline, and the two are not "
        "interchangeable: a board position and a reported result are read off "
        "different numbers, both of which are given below.",
        "",
        "## Splits",
        "",
        "The unit that never straddles a split is the DESIGN WITHIN A CYCLE: "
        "every culture of one construct in one cycle is in one part.",
        "",
        "| Family | Split names | Splits | Train | Validation | Final fit | Test | "
        "What it asks |",
        "| :-- | :-- | --: | --: | --: | --: | --: | :-- |",
        *family_rows(summary),
        "",
        "### The forward rounds in detail",
        "",
        "Cultures per part, then the test cycle's constructs: how many were "
        "never measured before (`novel`) and how many are an earlier design "
        "re-measured (`repeated`). The last four columns are the two linear "
        "floors on the multi-hot target indicator, both fit under the protocol "
        "above: **ridge** over the standard penalty grid of the *E. coli* "
        "benchmark, the penalty chosen on validation, and **OLS**, which drops "
        "the columns that do not vary and has no hyperparameter at all. "
        "R-squared is against the test part's own mean, so a negative value does "
        "worse than predicting that constant.",
        "",
        "| Split | Train | Val | Final fit | Test | Test designs | Novel | Repeated | "
        "ridge R2 | ridge rho | OLS R2 | OLS rho |",
        "| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |",
        *round_rows(summary, floors),
        "",
        "## Baseline scores",
        "",
        "Three linear floors on the multi-hot CRISPRi target indicator, over all "
        f"{len(summary)} splits, each fit under the protocol above. **Ridge** "
        "takes the standard penalty grid of the *E. coli* benchmark with the "
        "penalty chosen by validation Pearson; **minimum-norm LS** is the "
        "penalty-0 row of that grid, which is the benchmark's reference row for "
        "an unpenalized linear fit; **OLS** drops the indicator columns that do "
        "not vary across the fitted rows, which changes no prediction, and fits "
        "the rest with no penalty. They are a floor for any model that reads the "
        "cell graph or the genes' sequences, and they say nothing about what such "
        "a model reaches.",
        "",
        "Each cell is the mean and the sample standard deviation over the splits "
        "of that group, and the best mean of a row is in bold. The forward rounds "
        "are two groups because a result names its validation variant.",
        "",
        "### Headline: Spearman over design means",
        "",
        *floor_table(metrics, "design", "spearman", True, 3),
        "",
        "`undefined` is not a low score, it is a question the baseline cannot "
        "answer: every test gene of a gene-holdout split is unseen in training, "
        "so an indicator fit predicts one constant for the whole test part and "
        "has no rank correlation at all. Anything above zero on those two groups "
        "is something no indicator baseline can do in principle.",
        "",
        "### Board ordering: Pearson over cultures",
        "",
        *floor_table(metrics, "culture", "pearson", True, 3),
        "",
        "### The other metrics",
        "",
        *[
            line
            for key, heading, higher, digits, meaning in METRICS
            if key not in ("spearman",)
            for line in (
                "<details>",
                f"<summary>{heading} over design means: {meaning}</summary>",
                "",
                *floor_table(metrics, "design", key, higher, digits),
                "",
                "</details>",
                "",
            )
        ],
        "### Every split",
        "",
        "<details>",
        f"<summary>All {len(summary)} splits and all three floors, over design "
        "means</summary>",
        "",
        *per_split_rows(metrics),
        "",
        "</details>",
        "",
        "The same numbers per culture and on the passing cultures, and the score "
        "at every penalty of the ridge grid, are in "
        "[`task_board_metrics.csv`](https://github.com/Mjvolk3/torchcell/blob/main"
        "/experiments/048-pputida-isoprenol-cgt/results/task_board_metrics.csv) "
        "and [`task_ridge_path.csv`](https://github.com/Mjvolk3/torchcell/blob"
        "/main/experiments/048-pputida-isoprenol-cgt/results/task_ridge_path.csv).",
        "",
        "## Caveats a result has to carry",
        "",
        "- **The vector was repaired mid-campaign.** The authors report 40% DBTL2 "
        "failure from low dCas9 expression, a repair that removed a redundant "
        "linker and raised fidelity 25%, and that DBTL3 repeated DBTL2's sgRNA "
        "arrays. Cycles 0 to 2 are pre-repair measurements of the same kind of "
        "edit.",
        "- **Round 3 is a reproducibility round, not a design round.** 51 of its "
        "54 designs are cycle-2 designs on the repaired vector, so only 3 of its "
        "test constructs are novel. Its headline measures agreement across a "
        "vector change.",
        "- **The combination space is 16 genes wide.** Cycle 0 screens "
        f"{audit['gene_usage']['genes']} genes one at a time and rounds 1 to 6 "
        "introduce no further gene: every later design is a new combination of "
        "genes already screened alone, and only "
        f"{len(audit['gene_usage']['genes_with_ten_or_more_combination_designs'])}"
        " genes carry ten or more combination designs. A model that places those "
        "genes well has not been shown to place the other loci of KT2440.",
        "- **The gene-generalization splits are not paired with the rounds**, for "
        "that same reason: a round's test genes are all in its own training set, "
        "so a round cannot ask the question. It is asked over the cycle-0 screen "
        "and the leave-gene-out folds instead.",
        "- **An indicator baseline cannot score the screen splits at all.** Every "
        "test gene of a gene-holdout split is unseen in training, so OLS on the "
        "target indicator returns a constant and has no rank correlation. "
        "Anything above zero there is something the baseline cannot do in "
        "principle.",
        "",
        "## Known limitation: the dCas9 vector version is not a field yet",
        "",
        "The campaign repaired the dCas9 vector between DBTL2 and DBTL3, and no "
        "served record says which version a culture carried, so **a model cannot "
        "see it**. The splits treat the vector as a property of the cycle, which "
        "is why round 3 is read as a reproducibility round, and that is a "
        "workaround for a missing field rather than a substitute for it.",
        "",
        "The source does release it: Supplementary Table 4 carries a `Vector` "
        "column per array, `pIY989` for cycles 1 to 2 and `DBTL3-6_Vector` for "
        "cycles 3 to 6, with JBEI accessions in Supplementary Table 3. Storing it "
        "is in progress. When it lands:",
        "",
        "- the splits are unchanged, because they key on the released "
        "`replicate_id` and cycle, so the pinned file's sha256 still holds;",
        "- the dataset store is rebuilt, and a task loaded against a store whose "
        "samples no longer match the pinned file raises rather than drifting;",
        "- a result measured before the rebuild stays comparable, because the "
        "models of this round deliberately do not condition on the vector. An arm "
        "that does is a later decision.",
        "",
        "## Boards",
        "",
        f"A board grades a submission's predictions on one split. All "
        f"{len(index['boards'])} splits have a graded payload prepared, one "
        "board each, with the three linear floors above as its baseline rows; "
        "which of them are stood up as public boards is a separate decision. "
        "A submission is a predictions table of `record_id`, `split`, `target` "
        "and `prediction` over the validation and test cultures of that split, "
        'where `record_id` is `task.samples["record_index"]` and `target` is '
        "`titer`.",
        "",
        "| Split group | Boards prepared | Scored cultures |",
        "| :-- | --: | --: |",
        *[
            f"| {title} | {len(inside)} | {scored} |"
            for title, belongs in GROUPS
            if (inside := [b for b in index["boards"] if belongs(b["split"])])
            and (scored := span([b["scored_cultures"] for b in inside]))
        ],
        "",
    ]
    with open(PAGE, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(f"card -> {PAGE}")


if __name__ == "__main__":
    main()
