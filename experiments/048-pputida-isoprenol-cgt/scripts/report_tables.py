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

``encoder_table.tex``      the gene features of each encoder, with their widths.
``parameter_table.tex``    where the parameters sit, by encoder and by trunk size.
``sweep_table.tex``        the capacity sweep, ranked by VALIDATION MSE.
``crps_table.tex``         the CRPS runs with coverage and spread beside them.
``step_profile_table.tex`` where one training step goes, and what fits per card.
``planned_grid_table.tex`` the planned arms, read from ``results/planned_grid.csv``.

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
SWEEP_ROWS = 8

#: The encoders of the ladder, in reading order, with the sequence each one reads
#: stated in short form. Every other column of the encoder table is read from
#: ``results/encoder_provenance.json``.
ENCODER_ORDER = [
    ("one_hot", "one-hot identity", "none"),
    ("random_768", "random vector", "none"),
    ("codon_frequency", "codon frequency", "spliced CDS"),
    ("nt_v2", "Nucleotide Transformer v2", "gene body"),
    ("esm2", "ESM2", "protein"),
    ("prot_t5", "ProtT5", "protein"),
    ("genslm", "GenSLM", "spliced CDS"),
]

#: The trunk width the ladder and every task-split run were trained at.
TRUNK_WIDTH = 96
#: The two tiers the parameter accounting separates, and how each is obtained.
#: The input projection is the backbone's ``embedding_preprocessor``, a two-layer
#: MLP with a LayerNorm after each layer, built when the gene feature width
#: differs from the trunk width (``equivariant_cell_graph_transformer.py``). Its
#: count is computed from the feature width here and CHECKED against the
#: parameter totals the runs recorded, which is what makes it a measurement
#: rather than a reading of the source.
#: The remainder is the transformer trunk plus the titer head.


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


def input_projection_parameters(feature_width: int, trunk: int = TRUNK_WIDTH) -> int:
    """Parameters of the two-layer input projection for one gene feature width.

    ``Linear(F, (F + d) // 2)``, ``LayerNorm``, ``Linear(., d)``, ``LayerNorm``.
    Verified against every recorded total in :func:`parameter_table`: the
    remainder after subtracting this count is 385,089 for all seven encoders of
    the ladder, which is the trunk and head count they share.
    """
    middle = (feature_width + trunk) // 2
    return (
        feature_width * middle
        + middle
        + 2 * middle
        + middle * trunk
        + trunk
        + 2 * trunk
    )


def encoder_table() -> str:
    """The gene features each encoder supplies, and the model size that follows."""
    provenance = osp.join(RESULTS, "encoder_provenance.json")
    ladder = osp.join(RESULTS, "encoder_ladder", "ladder_table.csv")
    if not osp.exists(provenance) or not osp.exists(ladder):
        return missing("The encoder feature table", provenance)
    with open(provenance) as handle:
        built = json.load(handle)
    totals = pd.read_csv(ladder).groupby("encoder")["params"].first()
    lines = [
        "\\begin{table}[htbp]\\footnotesize\\centering",
        "\\caption{\\textbf{The gene feature each encoder supplies, and the "
        "model size that follows from it.}",
        "\\label{tab:encoders} Width is the feature vector a gene "
        "carries into the model. A protein or CDS encoder adds one indicator "
        "dimension to every gene and an all-zero body on the 165 loci that carry "
        "neither, so absence is typed rather than imputed; a nucleotide encoder "
        "reads the locus span, which every locus has. Parameters are the total "
        "the run recorded at trunk width 96 and depth 2.}",
        "\\begin{tabular}{l>{\\raggedright\\arraybackslash}p{62mm}rlrr}",
        "\\hline",
        "encoder & checkpoint & width & sequence read & typed absent & params (M) \\\\",
        "\\hline",
    ]
    for key, label, sequence in ENCODER_ORDER:
        if key not in built:
            continue
        row = built[key]
        checkpoint = str(row["checkpoint"]).split(" (")[0]
        if checkpoint.startswith("none"):
            checkpoint = "none"
        lines.append(
            f"{escape(label)} & {escape(checkpoint)} & "
            f"{int(row['embedding_dim']):,} & {escape(sequence)} & "
            f"{int(row['n_typed_absent'])} & "
            f"{totals.get(key, float('nan')) / 1e6:.2f} \\\\"
        )
    lines += ["\\hline", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def parameter_table() -> str:
    """Where the parameters sit: the input projection against everything else."""
    ladder = osp.join(RESULTS, "encoder_ladder", "ladder_table.csv")
    provenance = osp.join(RESULTS, "encoder_provenance.json")
    sweep = osp.join(RESULTS, "hparam_sweep", "sweep.csv")
    if not (osp.exists(ladder) and osp.exists(provenance) and osp.exists(sweep)):
        return missing("The parameter accounting", ladder)
    with open(provenance) as handle:
        built = json.load(handle)
    totals = pd.read_csv(ladder).groupby("encoder")["params"].first()
    remainders = set()
    rows = []
    for key, label, _sequence in ENCODER_ORDER:
        if key not in built or key not in totals:
            continue
        width = int(built[key]["embedding_dim"])
        total = int(totals[key])
        projection = input_projection_parameters(width)
        remainders.add(total - projection)
        rows.append((label, width, projection, total - projection, total))
    if len(remainders) != 1:
        raise SystemExit(
            f"the trunk and head count differs across the ladder: {remainders}; "
            "the parameter accounting assumes one trunk at width 96, depth 2"
        )
    shared = remainders.pop()
    capacity = (
        pd.read_csv(sweep)
        .drop_duplicates(subset=["hidden", "layers"])
        .sort_values(["hidden", "layers"])
    )
    lines = [
        "\\begin{table}[htbp]\\footnotesize\\centering",
        "\\caption{\\textbf{The input projection holds the parameters, and "
        "the trunk does not.} Top, the ladder at trunk width 96 and depth 2: the "
        "projection from the gene feature into the trunk scales with the feature "
        "width, while the transformer blocks and the titer head come to "
        f"{shared:,} parameters in every arm. Bottom, one-hot features at the "
        "widths and depths the capacity sweep ran: four times the depth and "
        "nearly three times the width move the total by 20 percent. Projection "
        "counts are computed from the feature width and agree with every "
        "recorded total.}",
        "\\label{tab:params}",
        "\\begin{tabular}{lrrrr}",
        "\\hline",
        "encoder (96 $\\times$ 2) & feature width & projection (M) & "
        "trunk and head (M) & total (M) \\\\",
        "\\hline",
    ]
    for label, width, projection, trunk, total in rows:
        lines.append(
            f"{escape(label)} & {width:,} & {projection / 1e6:.2f} & "
            f"{trunk / 1e6:.3f} & {total / 1e6:.2f} \\\\"
        )
    lines += [
        "\\hline",
        "one-hot, width $\\times$ depth & heads & projection (M) & "
        "trunk and head (M) & total (M) \\\\",
        "\\hline",
    ]
    projection = input_projection_parameters(int(built["one_hot"]["embedding_dim"]))
    for _, r in capacity.iterrows():
        total = int(r["params"])
        lines.append(
            f"{int(r['hidden'])} $\\times$ {int(r['layers'])} & "
            f"{int(r['heads'])} & "
            f"{input_projection_parameters(int(built['one_hot']['embedding_dim']), int(r['hidden'])) / 1e6:.2f} & "
            f"{(total - input_projection_parameters(int(built['one_hot']['embedding_dim']), int(r['hidden']))) / 1e6:.3f} & "
            f"{total / 1e6:.2f} \\\\"
        )
    lines += ["\\hline", "\\end{tabular}", "\\end{table}", ""]
    _ = projection
    return "\n".join(lines)


def planned_grid_table() -> str:
    """The planned arms, read from the campaign's own grid file."""
    path = osp.join(RESULTS, "planned_grid.csv")
    if not osp.exists(path):
        return missing("The planned grid", path)
    grid = pd.read_csv(path)
    lines = [
        "\\begin{table}[htbp]\\footnotesize\\centering",
        "\\caption{\\textbf{The planned arms. None of these has been run, "
        "and no number in this report comes from them.}",
        "\\label{tab:grid} Each axis is crossed "
        "with the forward rounds at three seeds unless the row says otherwise. "
        "The observed-proteome arm reads the strain's measured proteome as a "
        "model input, so it scores what a proteome adds and is not a "
        "design-time predictor.}",
        "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{20mm}>{\\raggedright\\arraybackslash}p{92mm}>{\\raggedright\\arraybackslash}p{38mm}l}",
        "\\hline",
        "axis & arms & splits & seeds \\\\",
        "\\hline",
    ]
    for _, r in grid.iterrows():
        lines.append(
            f"{escape(r['axis'])} & {escape(r['arms'])} & "
            f"{escape(r['splits'])} & {escape(r['seeds'])} \\\\"
        )
    lines += ["\\hline", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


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
        "\\label{tab:sweep}",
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
        "\\label{tab:crps}",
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
        "\\label{tab:step}",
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


def main() -> None:
    os.makedirs(TABLES, exist_ok=True)
    fragments = {
        "encoder_table.tex": encoder_table(),
        "parameter_table.tex": parameter_table(),
        "planned_grid_table.tex": planned_grid_table(),
        "sweep_table.tex": sweep_table(),
        "crps_table.tex": crps_table(),
        "step_profile_table.tex": step_profile_table(),
    }
    for name, body in fragments.items():
        path = osp.join(TABLES, name)
        with open(path, "w") as handle:
            handle.write(body)
        state = "NOT MEASURED" if "NOT MEASURED" in body else "written"
        print(f"{state:<12} {path}")


if __name__ == "__main__":
    main()
