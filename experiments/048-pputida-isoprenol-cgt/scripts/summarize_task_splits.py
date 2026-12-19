# experiments/048-pputida-isoprenol-cgt/scripts/summarize_task_splits.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.summarize_task_splits]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/summarize_task_splits
"""Collect every CGT run over the task's pinned splits, beside its linear floors.

One row per run, with the ridge and the ordinary-least-squares floors of the SAME
split on it, so a model number is never read without the floors it has to clear.
Both floors come from ``task_linear_baselines.py`` and are fit under the task's
own protocol, the one the CGT runs under: fit on train, choose the penalty on
validation, refit on train plus validation, read test once.

**R-SQUARED LEADS EVERY TABLE**, because that is the number the collaborators
read, with Spearman beside it as the highlighted second metric and Pearson and
MAE after. R-squared is ``1 - SSE / SST`` against the TEST part's own mean, so
ZERO IS THE TEST-MEAN PREDICTOR and a negative value means the fit does worse
than predicting that constant. It is printed with its sign and never clipped: on
a forward round a model fit on earlier cycles can order the next cycle well and
still sit below its level, which is the single most common shape in this
campaign.

Every metric is reported twice: over DESIGN MEANS, which is the task's headline
because three cultures of one construct in one cycle are three readings of one
quantity, and per culture. A test set with fewer than ten designs gets no rank
statistic and prints ``n/a``, and so does a prediction with no variance, which is
what an indicator baseline returns for a gene it never saw.

A run whose report holds no refit is marked so rather than silently compared with
one that refit: the two are different protocols and their test scores are not
interchangeable.

**TWO DIFFERENT SCATTERS, AND THEY ARE NOT INTERCHANGEABLE.** The verdict column
compares the CGT-minus-ridge gap with :data:`CARRIED_SEED_SCATTER`, the
INITIALIZATION scatter carried over from the KG 4.0 low-data trial, where two
groups of identical settings at identical seeds differed by 0.040 in mean test
Spearman and per-configuration seed standard deviations ran 0.056 to 0.107. That
number is NOT measured on this per-culture store. What IS measured here is the
spread across the five ``design_random`` splits, which is a different quantity: a
different random partition of the designs, not a different initialization of one
fit. Both are printed, each named for what it is.

Writes ``results/task_splits/summary.csv``, the markdown tables the campaign note
and the task card embed (``summary.md``), and prints them.

    python experiments/048-pputida-isoprenol-cgt/scripts/summarize_task_splits.py
"""

from __future__ import annotations

import json
import os
import os.path as osp
from glob import glob

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

RESULTS = osp.join(
    os.environ["EXPERIMENT_ROOT"], "048-pputida-isoprenol-cgt", "results"
)
RUNS = osp.join(RESULTS, "task_splits")

#: The INITIALIZATION scatter carried over from the KG 4.0 low-data trial: the
#: seed standard deviation of its headline configuration on the cycle split. A
#: gap over a floor smaller than this is inside the noise of one run. Carried,
#: not measured on the per-culture store.
CARRIED_SEED_SCATTER = 0.062

#: How a fit is named in the floors table, and what each one is.
FITS = ("ridge", "ols", "ridge_lambda0")


def floors() -> pd.DataFrame:
    """The linear floors of every split, indexed by (split, fit)."""
    path = osp.join(RESULTS, "task_linear_baselines.csv")
    if not osp.exists(path):
        raise SystemExit(
            f"{path} is missing; run task_linear_baselines.py first, so every "
            "model number is read beside the floors of its own split"
        )
    return pd.read_csv(path).set_index(["split", "fit"])


def number(value: float | None, fmt: str = "%+.3f") -> str:
    """A metric as text, ``n/a`` when it is undefined."""
    if value is None or value != value:
        return "n/a"
    return fmt % value


def run_rows(table: pd.DataFrame) -> list[dict[str, object]]:
    """One row per run report, with the floors of its split joined on."""
    floor = floors()
    rows = []
    for path in sorted(glob(osp.join(RUNS, "train_*.json"))):
        with open(path, encoding="utf-8") as handle:
            report = json.load(handle)
        args = report["args"]
        split = args["task_split"] or report["split_label"]
        design = report["cgt_test_design_means"]
        culture = report["cgt"]["test"]
        passing = report["cgt_test_passing_filter"]
        row: dict[str, object] = {
            "split": split,
            "seed": args["seed"],
            "tag": args["tag"],
            "refit": bool(args["refit"]),
            "flux": bool(args["flux"]),
            "graph_reg_lambda": args["graph_reg_lambda"],
            "select_on": args["select_on"],
            "best_epoch": report["best_epoch"],
            "epochs_run": report["epochs_run"],
            "seconds": round(float(report["seconds"]), 1),
            "test_designs": int(design["n"]),
            "test_cultures": int(culture["n"]),
            "cgt_design_r2": design["r2"],
            "cgt_design_spearman": design["spearman"],
            "cgt_design_pearson": design["pearson"],
            "cgt_design_mae": design["mae"],
            "cgt_culture_r2": culture["r2"],
            "cgt_culture_spearman": culture["spearman"],
            "cgt_culture_pearson": culture["pearson"],
            "cgt_culture_mae": culture["mae"],
            "cgt_culture_passing_spearman": (
                None if passing is None else passing["spearman"]
            ),
            "cgt_no_refit_culture_spearman": report["cgt_test_no_refit"]["spearman"],
        }
        for fit in FITS:
            if (split, fit) not in floor.index:
                continue
            source = floor.loc[(split, fit)]
            for scope in ("design", "culture"):
                for metric in ("r2", "spearman", "pearson", "mae"):
                    row[f"{fit}_{scope}_{metric}"] = float(source[f"{scope}_{metric}"])
            if fit == "ridge":
                row["ridge_lambda"] = float(source["ridge_lambda"])
        for scope in ("design", "culture"):
            for metric in ("r2", "spearman"):
                model = row.get(f"cgt_{scope}_{metric}")
                base = row.get(f"ridge_{scope}_{metric}")
                row[f"gap_vs_ridge_{scope}_{metric}"] = (
                    None
                    if model is None or base is None or base != base or model != model
                    else float(model) - float(base)
                )
        gap = row.get("gap_vs_ridge_design_spearman")
        row["spearman_gap_inside_carried_scatter"] = (
            None if gap is None else bool(abs(float(gap)) < CARRIED_SEED_SCATTER)
        )
        row["report"] = osp.basename(path)
        rows.append(row)
    return rows


def split_scatter(table: pd.DataFrame) -> dict[str, float]:
    """The spread across the five ``design_random`` splits, where it is available.

    A different random partition of the designs, NOT a different initialization:
    these five rows are five splits at one seed, so their spread measures how much
    the answer depends on which designs were held out.
    """
    inside = table[table["split"].str.startswith("design_random_s")]
    inside = inside[inside["tag"] == "pooled"]
    out: dict[str, float] = {"n_splits": float(len(inside))}
    if len(inside) < 2:
        return out
    for column in ("cgt_design_r2", "cgt_design_spearman", "ridge_design_r2"):
        out[f"{column}_sd"] = float(np.std(inside[column], ddof=1))
        out[f"{column}_mean"] = float(np.mean(inside[column]))
    return out


def markdown(table: pd.DataFrame, scatter: dict[str, float]) -> str:
    """The R-squared-first tables, design means then per culture."""
    lines = [
        "**R-squared first, Spearman beside it.** R-squared is against the test "
        "part's own mean, so 0.000 is the test-mean predictor and a negative "
        "number does worse than that constant. `n/a` is a rank statistic that "
        "does not exist: fewer than ten test designs, or a prediction with no "
        "variance, which is what a gene indicator returns for a gene it never "
        "saw.",
        "",
        "**Design means, the task headline.**",
        "",
        "| split | tag | designs | cultures | CGT R2 | ridge R2 | OLS R2 | "
        "CGT rho | ridge rho | OLS rho | rho gap vs ridge | verdict |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in table.itertuples():
        gap = getattr(row, "gap_vs_ridge_design_spearman", None)
        verdict = (
            "no floor"
            if gap is None or gap != gap
            else (
                "inside carried scatter"
                if row.spearman_gap_inside_carried_scatter
                else ("over ridge" if gap > 0 else "under ridge")
            )
        )
        lines.append(
            f"| `{row.split}` | {row.tag} | {row.test_designs} | "
            f"{row.test_cultures} | {number(row.cgt_design_r2)} | "
            f"{number(row.ridge_design_r2)} | {number(row.ols_design_r2)} | "
            f"{number(row.cgt_design_spearman)} | "
            f"{number(row.ridge_design_spearman)} | "
            f"{number(row.ols_design_spearman)} | {number(gap)} | {verdict} |"
        )
    lines += [
        "",
        "**Per culture, the same runs.**",
        "",
        "| split | tag | CGT R2 | ridge R2 | OLS R2 | CGT rho | ridge rho | "
        "OLS rho | CGT MAE | ridge MAE | best epoch | epochs run |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in table.itertuples():
        lines.append(
            f"| `{row.split}` | {row.tag} | {number(row.cgt_culture_r2)} | "
            f"{number(row.ridge_culture_r2)} | {number(row.ols_culture_r2)} | "
            f"{number(row.cgt_culture_spearman)} | "
            f"{number(row.ridge_culture_spearman)} | "
            f"{number(row.ols_culture_spearman)} | "
            f"{number(row.cgt_culture_mae, '%.1f')} | "
            f"{number(row.ridge_culture_mae, '%.1f')} | {row.best_epoch} | "
            f"{row.epochs_run} |"
        )
    if scatter.get("n_splits", 0) >= 2:
        lines += [
            "",
            f"**The two scatters.** Across the "
            f"{int(scatter['n_splits'])} `design_random` splits, measured HERE on "
            "this store: CGT design R-squared "
            f"{scatter['cgt_design_r2_mean']:+.3f} with standard deviation "
            f"{scatter['cgt_design_r2_sd']:.3f}, CGT design Spearman "
            f"{scatter['cgt_design_spearman_mean']:+.3f} with standard deviation "
            f"{scatter['cgt_design_spearman_sd']:.3f}, ridge design R-squared "
            f"{scatter['ridge_design_r2_mean']:+.3f} with standard deviation "
            f"{scatter['ridge_design_r2_sd']:.3f}. That is split-to-split spread, "
            "a different random partition of the designs each time, NOT the "
            "initialization scatter of one fit. The verdict column uses "
            f"{CARRIED_SEED_SCATTER:.3f}, the initialization scatter CARRIED OVER "
            "from the KG 4.0 trial and not measured on this store; the runs that "
            "would measure it are the same split at seeds 43 and 44.",
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Write the summary over every committed run report."""
    rows = run_rows(pd.DataFrame())
    if not rows:
        raise SystemExit(f"no run reports under {RUNS}")
    table = pd.DataFrame(rows).sort_values(["split", "tag", "seed"])
    table.to_csv(osp.join(RUNS, "summary.csv"), index=False)
    scatter = split_scatter(table)
    with open(osp.join(RUNS, "scatter.json"), "w", encoding="utf-8") as handle:
        json.dump(scatter, handle, indent=2)
        handle.write("\n")
    text = markdown(table, scatter)
    with open(osp.join(RUNS, "summary.md"), "w", encoding="utf-8") as handle:
        handle.write(text)
    print(text)
    print(f"summary -> {osp.join(RUNS, 'summary.csv')}")


if __name__ == "__main__":
    main()
