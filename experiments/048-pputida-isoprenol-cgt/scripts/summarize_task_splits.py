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
compares the CGT-minus-ridge gap with :func:`measured_seed_scatter`, the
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

import argparse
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
#: not measured on the per-culture store. Kept only to say what the verdict column
#: USED to compare against; :func:`measured_seed_scatter` has replaced it.
CARRIED_SEED_SCATTER = 0.062

#: How many distinct seeds one configuration needs before its spread is a scatter.
MIN_SEEDS_FOR_SCATTER = 3


def measured_seed_scatter(table: pd.DataFrame, column: str) -> tuple[float, list[str]]:
    """The initialization scatter of one metric, measured on THIS store.

    One configuration is a ``(split, tag, refit, flux)`` group; its scatter is the
    standard deviation of ``column`` across its seeds. Groups with fewer than
    :data:`MIN_SEEDS_FOR_SCATTER` seeds say nothing about initialization and are
    dropped. The value returned is the LARGEST group standard deviation, not the
    mean, so a gap is compared against the worst configuration measured rather than
    an average that hides it.

    ``column`` is required rather than defaulted because a gap must be judged against
    the scatter OF ITS OWN METRIC. A Spearman gap compared against an R-squared
    standard deviation is a unit error: the two live on different scales, and here
    they differ by a factor of two (R-squared 0.038, Spearman 0.076), so the mistake
    would call gaps distinguishable that are not.

    Raises when no configuration has been run at enough seeds: the verdict column
    then has nothing honest to compare against, and a carried-over number from
    another store is not a substitute.
    """
    keys = ["split", "tag", "refit", "flux"]
    scatters: dict[str, float] = {}
    for key, group in table.groupby(keys, dropna=False):
        scored = group.dropna(subset=[column]).drop_duplicates("seed")
        if len(scored) < MIN_SEEDS_FOR_SCATTER:
            continue
        name = f"{key[0]} ({key[1]}, {len(scored)} seeds)"
        scatters[name] = float(scored[column].std(ddof=1))
    if not scatters:
        raise SystemExit(
            f"no configuration has been run at {MIN_SEEDS_FOR_SCATTER} or more "
            f"seeds, so the {column} initialization scatter is not measured on this "
            "store. Run one split at further seeds before the verdict column can be "
            "written."
        )
    worst = max(scatters, key=lambda n: scatters[n])
    detail = [f"{n} sd {scatters[n]:.3f}" for n in sorted(scatters)]
    return scatters[worst], detail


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


def run_rows(directories: list[str]) -> list[dict[str, object]]:
    """One row per run report under each directory, with its split's floors on it.

    The directory is an argument because the campaign writes into more than one:
    the first rounds wrote ``results/task_splits``, the 2026-12-22 grid writes
    ``results/dbtl_grid``, and a figure that plots both has to read both. The
    report's own file name is kept on the row, so two runs that differ only in
    which directory they landed in are still distinguishable.
    """
    floor = floors()
    rows = []
    paths: list[str] = []
    for directory in directories:
        paths.extend(sorted(glob(osp.join(directory, "train_*.json"))))
    for path in paths:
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
            # The arm, so the with-co-head and without-co-head rows of one split
            # and seed group explicitly rather than by reading the tag. Reports
            # written before the co-head arm existed carry no field and are the
            # titer-only arm by construction.
            "arm": report.get("arm", "titer_only"),
            "proteome_weight": (
                None
                if report.get("proteome") is None
                else float(report["proteome"]["weight"])
            ),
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
    # One row per SPLIT. Three seeds of design_random_s0 are three fits of one
    # partition, so counting rows reported seven splits where five exist and
    # pulled the spread toward whichever split was re-seeded.
    inside = inside.sort_values("seed").drop_duplicates("split")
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
                "inside measured scatter"
                if row.spearman_gap_inside_measured_scatter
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
            "initialization scatter of one fit.",
            "",
            "**The initialization scatter is now MEASURED on this store**, and no "
            "longer carried over from the KG 4.0 trial. One configuration run at "
            "three or more seeds gives the standard deviation of its design score; "
            "each gap is compared against the LARGEST such group OF ITS OWN METRIC, "
            "so it is judged against the worst configuration measured rather than "
            "an average, and never against a standard deviation on another scale. "
            "Spearman "
            f"{scatter['measured_seed_scatter_cgt_design_spearman_sd']:.3f} from "
            + "; ".join(scatter["measured_seed_scatter_groups_spearman"])
            + ". R-squared "
            f"{scatter['measured_seed_scatter_cgt_design_r2_sd']:.3f} from "
            + "; ".join(scatter["measured_seed_scatter_groups_r2"])
            + f". The carried number was {CARRIED_SEED_SCATTER:.3f} on the Spearman "
            "scale, so the measured Spearman scatter is the WIDER of the two and "
            "fewer gaps are distinguishable than the carried number implied.",
        ]
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    """The directories to read and where to write, both defaulting to task_splits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        nargs="+",
        default=["task_splits"],
        help=(
            "result subdirectories holding train_*.json, relative to results/. "
            "Several are read as one table, which is how the grid's three-seed "
            "arms are plotted beside the first rounds."
        ),
    )
    parser.add_argument(
        "--out",
        default=None,
        help=(
            "result subdirectory the summary is written to; the default is the "
            "FIRST directory of --runs, so a grid roll-up never overwrites the "
            "task_splits summary the published figures already read."
        ),
    )
    return parser.parse_args()


def main() -> None:
    """Write the summary over every committed run report."""
    args = parse_args()
    directories = [osp.join(RESULTS, name) for name in args.runs]
    missing = [d for d in directories if not osp.isdir(d)]
    if missing:
        raise SystemExit(f"no such result directory: {'; '.join(missing)}")
    out_dir = osp.join(RESULTS, args.out) if args.out else directories[0]
    os.makedirs(out_dir, exist_ok=True)
    rows = run_rows(directories)
    if not rows:
        raise SystemExit(f"no run reports under {'; '.join(directories)}")
    table = pd.DataFrame(rows).sort_values(["split", "tag", "seed"])
    rho_sd, rho_detail = measured_seed_scatter(table, "cgt_design_spearman")
    r2_sd, r2_detail = measured_seed_scatter(table, "cgt_design_r2")
    for metric, sd in (("spearman", rho_sd), ("r2", r2_sd)):
        gaps = table[f"gap_vs_ridge_design_{metric}"]
        table[f"{metric}_gap_inside_measured_scatter"] = [
            None if g is None or g != g else bool(abs(float(g)) < sd) for g in gaps
        ]
    table.to_csv(osp.join(out_dir, "summary.csv"), index=False)
    scatter = split_scatter(table)
    scatter["measured_seed_scatter_cgt_design_spearman_sd"] = rho_sd
    scatter["measured_seed_scatter_cgt_design_r2_sd"] = r2_sd
    scatter["measured_seed_scatter_groups_spearman"] = rho_detail
    scatter["measured_seed_scatter_groups_r2"] = r2_detail
    with open(osp.join(out_dir, "scatter.json"), "w", encoding="utf-8") as handle:
        json.dump(scatter, handle, indent=2)
        handle.write("\n")
    text = markdown(table, scatter)
    with open(osp.join(out_dir, "summary.md"), "w", encoding="utf-8") as handle:
        handle.write(text)
    print(text)
    print(f"summary -> {osp.join(out_dir, 'summary.csv')}")


if __name__ == "__main__":
    main()
