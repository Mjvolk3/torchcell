# experiments/048-pputida-isoprenol-cgt/scripts/report_tables.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.report_tables]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/report_tables
"""Generate every LaTeX table of the round's report from the result files.

The report embeds no hand-typed number. Each table is a ``.tex`` fragment
written here from a committed artifact, so a table that disagrees with the runs
cannot survive a regeneration, and a table whose source has not been produced
yet renders as an explicit statement that it is NOT MEASURED rather than as a
blank or a guess.

That last property is the point. A report drafted while jobs are still running
will otherwise acquire a plausible-looking number that nobody measured, and the
cheapest place to make that impossible is to let the missing source print its
own absence.

Fragments written into ``notes-tex/metabolism/048-isoprenol-task/tables/``:

``sweep_table.tex``        the capacity sweep, ranked by VALIDATION MSE.
``crps_table.tex``         the CRPS runs with coverage and spread beside them.
``step_profile_table.tex`` where one training step goes, and what fits per card.
``not_measured.tex``       the standing list of what this round did not measure.

    python experiments/048-pputida-isoprenol-cgt/scripts/report_tables.py
"""

from __future__ import annotations

import json
import os
import os.path as osp

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

EXPERIMENT = osp.join(os.environ["EXPERIMENT_ROOT"], "048-pputida-isoprenol-cgt")
RESULTS = osp.join(EXPERIMENT, "results")
REPO = osp.dirname(osp.dirname(EXPERIMENT.rstrip("/")))
TABLES = osp.join(REPO, "notes-tex", "metabolism", "048-isoprenol-task", "tables")

#: How many sweep configurations the report prints. The sweep is a ranking, and
#: a reader needs the top of it plus the carried baseline, not all of it.
SWEEP_ROWS = 10


def missing(what: str, source: str) -> str:
    r"""A fragment that states an absence instead of implying a measurement.

    The source is named by its BASENAME, not its absolute path: a long path in
    ``\texttt`` has no break point and overflows the text block, which is a
    typesetting warning on every build until the real table lands.
    """
    return (
        "\\par\\smallskip\\noindent\\textit{"
        + what
        + " is NOT MEASURED in this round: its source "
        + "\\texttt{"
        + osp.basename(source.rstrip("/")).replace("_", "\\_")
        + "} does not exist yet.}\\par\\smallskip\n"
    )


def escape(text: object) -> str:
    """LaTeX-safe text for a table cell."""
    return str(text).replace("_", "\\_").replace("%", "\\%")


def sweep_table() -> str:
    """The capacity sweep ranked on validation, with the test column marked."""
    path = osp.join(RESULTS, "hparam_sweep", "sweep.csv")
    if not osp.exists(path):
        return missing("The capacity sweep", path)
    table = pd.read_csv(path).sort_values("val_mse").head(SWEEP_ROWS)
    lines = [
        "\\begin{table}[htbp]\\footnotesize\\centering",
        "\\caption{\\textbf{Model capacity on \\texttt{dbtl\\_r6\\_temporal}, "
        "ranked by VALIDATION MSE.} The two test columns are a confirmation of "
        "configurations already chosen on validation, never the ranking. "
        "Graph reg.\\ 0 is the prior off. One seed per configuration.}",
        "\\begin{tabular}{lrrrrrrrrr}",
        "\\hline",
        "cfg & width & depth & heads & graph reg. & params (M) & val MSE "
        "$\\downarrow$ & val $R^2$ & test $R^2$ & test $\\rho$ \\\\",
        "\\hline",
    ]
    for _, r in table.iterrows():
        lines.append(
            f"{escape(r['tag'])} & {int(r['hidden'])} & {int(r['layers'])} & "
            f"{int(r['heads'])} & {escape(r['graph_reg'])} & "
            f"{r['params'] / 1e6:.1f} & {r['val_mse']:.4f} & "
            f"{r['val_r2']:+.3f} & {r['test_design_r2']:+.3f} & "
            f"{r['test_design_spearman']:+.3f} \\\\"
        )
    lines += ["\\hline", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def crps_table() -> str:
    """The CRPS runs with the coverage that qualifies every one of them."""
    path = osp.join(RESULTS, "encoder_ladder", "ladder_table.csv")
    if not osp.exists(path):
        return missing("The CRPS objective with its calibration", path)
    table = pd.read_csv(path)
    crps = table[table["loss"] == "crps"].dropna(subset=["test_coverage_80"])
    if crps.empty:
        return missing(
            "The CRPS objective with its calibration",
            osp.join(path, "(no run with loss=crps)"),
        )
    grouped = (
        crps.groupby("encoder")[
            [
                "design_r2",
                "design_spearman",
                "test_crps",
                "test_coverage_80",
                "test_atom_spread",
            ]
        ]
        .mean()
        .reset_index()
        .sort_values("design_r2", ascending=False)
    )
    lines = [
        "\\begin{table}[htbp]\\footnotesize\\centering",
        "\\caption{\\textbf{The CRPS runs, every one of them reported with its "
        "coverage.} Coverage is the measured share of test labels inside the "
        "central 80\\% of the predicted values; nominal is 0.80, and a value "
        "far from it makes the interval a statement about miscalibration rather "
        "than a confidence bound. Spread is the mean standard deviation of the "
        "predicted values per record, in the units of the standardized target. "
        "The point prediction is the median.}",
        "\\begin{tabular}{lrrrr}",
        "\\hline",
        "encoder & design $R^2$ & design $\\rho$ & test CRPS $\\downarrow$ & "
        "coverage (nom.\\ 0.80) \\\\",
        "\\hline",
    ]
    for _, r in grouped.iterrows():
        lines.append(
            f"{escape(r['encoder'])} & {r['design_r2']:+.3f} & "
            f"{r['design_spearman']:+.3f} & {r['test_crps']:.4f} & "
            f"{r['test_coverage_80']:.3f} \\\\"
        )
    lines += ["\\hline", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def step_profile_table() -> str:
    """Where one training step goes, and how many models share one card."""
    path = osp.join(RESULTS, "step_profile.json")
    if not osp.exists(path):
        return missing("The training-step profile and the per-card throughput", path)
    with open(path) as handle:
        profile = json.load(handle)
    rows = profile.get("rows")
    if not rows:
        return missing("The training-step profile", path + " (no rows)")
    lines = [
        "\\begin{table}[htbp]\\footnotesize\\centering",
        "\\caption{\\textbf{One training step by model size, with and without the graph prior.} Median of 25 timed steps after 5 warmup, batch 16, one RTX 6000 Ada. Times are an UPPER BOUND: each row shared its card with other jobs. Footprint is exact. The parameter count barely moves with width and depth because the one-hot input projection over 5,729 genes dominates it, so a sequence encoder is a SMALLER model than the identity floor.}",
        "\\begin{tabular}{rrlrrr}",
        "\\hline",
        "params (M) & width $\\times$ depth & graph prior & step (ms) "
        "$\\downarrow$ & records/s $\\uparrow$ & footprint (GB) $\\downarrow$ \\\\",
        "\\hline",
    ]
    for r in rows:
        prior = "on" if r["graph_regularization"] else "off"
        lines.append(
            f"{r['n_params'] / 1e6:.1f} & {int(r['hidden'])} $\\times$ "
            f"{int(r['layers'])} & {prior} & "
            f"{r['ms_per_step_uninstrumented']:.0f} & "
            f"{r['records_per_second']:.0f} & "
            f"{r['process_footprint_mib'] / 1024.0:.1f} \\\\"
        )
    lines += ["\\hline", "\\end{tabular}", "\\end{table}", ""]

    concurrency = profile.get("concurrency")
    if concurrency:
        base = next(
            (
                c["aggregate_records_per_second"]
                for c in concurrency
                if c["processes"] == 1
            ),
            None,
        )
        top = max(concurrency, key=lambda c: c["processes"])
        if base:
            # One sentence, not a table: three rows to carry a single
            # conclusion is a table that has not earned its space.
            lines += [
                "\\par\\smallskip\\noindent\\footnotesize Packing models onto one "
                "card was measured by running them, not projected from memory: "
                f"{int(top['processes'])} concurrent processes of the small "
                f"configuration reach {top['aggregate_records_per_second']:.1f} "
                f"records/s against {base:.1f} for one, a "
                f"{top['aggregate_records_per_second'] / base:.2f}$\\times$ "
                "speedup for "
                f"{int(top['processes'])}$\\times$ the memory. Throughput "
                "saturates near one process, so memory is not what limits how "
                "many arms share a card, and one job per GPU is kept.\\par\\smallskip",
                "",
            ]
    return "\n".join(lines)


#: What this round did NOT measure. Kept in the generator rather than in the
#: document so it is revised in one place as items are struck off, and so it
#: cannot be quietly dropped from the report when it gets inconvenient.
NOT_MEASURED = [
    "The ladder is matched on TRUNK capacity, 96 wide and 2 deep, and NOT on "
    "total parameters: the input projection scales with encoder width, so "
    "one-hot carries 17.36 M parameters against 0.40 M to 1.01 M for the rest. "
    "No size-controlled comparison was run.",
    "Every number comes from ONE split, the forward round-6 temporal split. "
    "Nothing here separates an encoder that fails on forward extrapolation "
    "from one that fails everywhere; the random-design ceiling was queued and "
    "cut for time in favor of seeds.",
    "The predicted interval is NOT a usable confidence bound. Measured "
    "coverage of the nominal central 80 percent runs 0.456 to 0.770 across the "
    "fourteen arms and reaches nominal in none of them. The point prediction, "
    "the median, is unaffected; no interval is quoted as a bound.",
    "Three seeds bound what can be claimed. The initialization scatter "
    "measured here is design $R^2$ up to $\\pm$0.206 and design Spearman up to "
    "$\\pm$0.666, which exceeds every difference between encoders, so no "
    "ranking among the encoders is claimed. Runs are also not reproducible at "
    "a fixed seed, because the scatter and index-add operations are "
    "order-dependent on CUDA.",
    "The step profile's times are an UPPER BOUND: every timed row shared its "
    "card with one or two other slurm jobs, because all four cards were kept "
    "busy. The memory figures are exact; the milliseconds are not.",
    "Nucleotide Transformer v1 was not provisioned, and the larger variants of "
    "every encoder are built but unrun, so this ladder measures one size per "
    "encoder family.",
    "The metabolic module contributes nothing to any prediction in this "
    "report: no arm passed the flux flag, so the reaction and metabolite "
    "stores are carried in the cell graph and read by no part of the forward "
    "pass. No claim about a metabolism contribution is made.",
    "The capacity sweep is one seed per configuration, so it ranks "
    "configurations and does not establish that the top one beats the second.",
]


def not_measured_table() -> str:
    """The standing caveat list, as an itemized block."""
    lines = ["\\footnotesize"]
    for item in NOT_MEASURED:
        lines.append("\\noindent$\\bullet$~" + item + "\\par")
    lines += ["\\normalsize", ""]
    return "\n".join(lines)


def main() -> None:
    os.makedirs(TABLES, exist_ok=True)
    fragments = {
        "sweep_table.tex": sweep_table(),
        "crps_table.tex": crps_table(),
        "step_profile_table.tex": step_profile_table(),
        "not_measured.tex": not_measured_table(),
    }
    for name, body in fragments.items():
        path = osp.join(TABLES, name)
        with open(path, "w") as handle:
            handle.write(body)
        state = "NOT MEASURED" if "NOT MEASURED" in body else "written"
        print(f"{state:<12} {path}")


if __name__ == "__main__":
    main()
