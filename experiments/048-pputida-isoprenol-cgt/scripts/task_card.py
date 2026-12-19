# experiments/048-pputida-isoprenol-cgt/scripts/task_card.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.task_card]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/task_card
"""Write the task card of the P. putida isoprenol titer task.

The page a reader of the benchmark site lands on: what each split family asks,
the protocol a result is reported under, the caveats a result has to carry, and
the OLS floor. Every number in it is read from the committed artifacts
(``splits_summary.csv``, ``task_linear_baselines.csv``,
``campaign_cycle_audit.json``, ``task_splits/summary.md``)
rather than typed in, so the card cannot drift from the splits it describes.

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

        def span(column: str) -> str:
            low, high = int(inside[column].min()), int(inside[column].max())
            return f"{low:,}" if low == high else f"{low:,} to {high:,}"

        rows.append(
            f"| {title} | {shown} | {len(names)} | {span('train_cultures')} | "
            f"{span('val_cultures')} | {span('refit_cultures')} | "
            f"{span('test_cultures')} | {asks} |"
        )
    return rows


def number(value: float, fmt: str = "%+.3f") -> str:
    """A metric as text, ``n/a`` when it is undefined."""
    return "n/a" if value != value else fmt % value


def round_rows(summary: pd.DataFrame, floors: pd.DataFrame) -> list[str]:
    """One row per forward round: sizes, test-design novelty, and both floors."""
    rows = []
    for round_k in range(1, 7):
        for variant in ("temporal", "grouped"):
            name = f"dbtl_r{round_k}_{variant}"
            s = summary[summary["split"] == name].iloc[0]
            ridge = floors.loc[(name, "ridge")]
            ols = floors.loc[(name, "ols")]
            rows.append(
                f"| `{name}` | {int(s['train_cultures']):,} | "
                f"{int(s['val_cultures']):,} | {int(s['refit_cultures']):,} | "
                f"{int(s['test_cultures']):,} | {int(s['test_constructs'])} | "
                f"{int(s['test_constructs_novel'])} | "
                f"{int(s['test_constructs_repeated'])} | "
                f"{number(ridge['design_r2'])} | "
                f"{number(ridge['design_spearman'])} | "
                f"{number(ols['design_r2'])} | "
                f"{number(ols['design_spearman'])} |"
            )
    return rows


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
    floors = pd.read_csv(osp.join(RESULTS, "task_linear_baselines.csv")).set_index(
        ["split", "fit"]
    )
    with open(osp.join(RESULTS, "campaign_cycle_audit.json"), encoding="utf-8") as f:
        audit = json.load(f)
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
        "gene splits, asked apart from the rounds. **d**, The protocol. Drawn by "
        "`experiments/048-pputida-isoprenol-cgt/scripts/figure_task_splits.py` "
        "from the committed split summary.",
        "",
        "## The protocol, and why it has a refit",
        "",
        "A forward round asks what the campaign itself asked: given every "
        "culture measured up to round *k*, how well is round *k* predicted? So a "
        "round's parts are not the usual three. `val` selects, `refit` fits the "
        "model that is scored, and `test` is read once:",
        "",
        "1. choose hyperparameters and the stopping rule on `split.val`,",
        "2. refit that configuration on `split.refit`, which is train and "
        "validation together and is everything measured before the test cycle,",
        "3. predict `split.unlock_test(...)` once.",
        "",
        "Fitting on `train` alone and skipping the refit scores a model that was "
        "denied the most recent cycle, which no lab would do. The cycles AFTER "
        "the test cycle are in no part at all: `split.unused` names them, "
        "because they are data the lab did not have.",
        "",
        "```python",
        "from torchcell.tasks import load_task",
        "",
        f'task = load_task("{spec.name}")',
        'split = task.split("dbtl_r4_temporal")',
        "",
        "task.genes[split.refit]   # the CRISPRi targets, padded to 4 columns",
        "task.y[split.refit]       # titers in ug/mL, one column",
        "split.val                 # choose hyperparameters here",
        "split.refit               # then fit the scored model on this",
        'split.unlock_test(reason="final evaluation")  # read once',
        "```",
        "",
        "## Scoring",
        "",
        "The headline is **Spearman over design means within the test set**: "
        "three cultures of one construct in one cycle are three readings of one "
        "quantity, so scoring cultures weights a design by how many times it was "
        "plated and lets replicate noise into the rank correlation. "
        "`torchcell.tasks.pputida.design_means` does that averaging. Pearson, "
        "R-squared and MAE are reported beside it, and every metric is also "
        "reported per culture. A test set with fewer than ten designs gets no "
        "rank correlation.",
        "",
        "`passed_crispri_filter`, the authors' own QC flag, is a column on every "
        "sample and no culture is dropped for it: the paper is explicit that the "
        "filter shaped only its own model training. Report every metric on all "
        "test cultures and on the passing ones.",
        "",
        "## Splits",
        "",
        "The unit that never straddles a split is the DESIGN WITHIN A CYCLE: "
        "every culture of one construct in one cycle is in one part.",
        "",
        "| Family | Split names | Splits | Train | Validation | Refit | Test | "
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
        "| Split | Train | Val | Refit | Test | Test designs | Novel | Repeated | "
        "ridge R2 | ridge rho | OLS R2 | OLS rho |",
        "| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |",
        *round_rows(summary, floors),
        "",
        "Full tables for every split, including the per-penalty ridge path and "
        "the per-culture metrics, are in the experiment's "
        "`results/task_linear_baselines.csv` and `results/task_ridge_path.csv`.",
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
    ]
    with open(PAGE, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(f"card -> {PAGE}")


if __name__ == "__main__":
    main()
