# experiments/048-pputida-isoprenol-cgt/scripts/figure_encoder_ladder.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.figure_encoder_ladder]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/figure_encoder_ladder
"""The sequence-encoder ladder of the isoprenol task, against the linear floor.

One bar per encoder, paired on whether the graph prior is on, read against the
ridge floor of the same split fit under the same protocol. The question the
figure exists to answer is narrow and worth stating: **does telling the model
what the genes ARE, as sequence, buy anything over telling it only which gene is
which?** The one-hot and random encoders are that second condition, and they are
the floor the ladder has to clear, not decoration.

**R-SQUARED LEADS**, over DESIGN MEANS, with Spearman beside it, which is the
convention of every table in this campaign. Zero on the R-squared axis is the
test-mean predictor, so a bar below the axis does worse than that constant; this
happens on the forward rounds, where a fit made on earlier cycles predicts the
next cycle's titer too low because the campaign's titer was still climbing.

Panels:

a  Design-mean R-squared, one group per encoder, one bar per graph-prior state,
   the ridge floor of the split as a black tick.
b  Design-mean Spearman, the same runs and the same floors.
c  Parameters against design-mean R-squared, which asks whether the ladder is
   buying anything beyond the width the encoder forces on the input projection.
   A one-hot encoder over 5,729 genes is a very wide input and the LARGEST model
   in the ladder, so "bigger encoder, better score" and "bigger model, better
   score" have to be separated before either is claimed.
d  Calibration of the CRPS runs: the measured share of labels inside the nominal
   central 80 percent of the predicted atoms. Drawn only when a CRPS run exists;
   with none it is left out and said to be left out rather than faked.

Every number is READ from the run reports under ``results/<subdir>/``; nothing
is typed in. Colors come from ``torchcell.utils.PLOT_PALETTE``, which is
green-free and ordered, and the panel is laid out at a standard Nature width
from ``PANEL_WIDTHS_MM``.

    python experiments/048-pputida-isoprenol-cgt/scripts/figure_encoder_ladder.py
    python experiments/048-pputida-isoprenol-cgt/scripts/figure_encoder_ladder.py \
        --subdir encoder_ladder --split dbtl_r6_temporal
"""

from __future__ import annotations

import argparse
import json
import os
import os.path as osp
from glob import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from matplotlib.ticker import MultipleLocator

from torchcell.utils import (
    PANEL_WIDTHS_MM,
    PLOT_PALETTE,
    mm_to_in,
    savefig_true_size_svg,
)

load_dotenv()

EXPERIMENT = osp.join(os.environ["EXPERIMENT_ROOT"], "048-pputida-isoprenol-cgt")
RESULTS = osp.join(EXPERIMENT, "results")
IMAGES = osp.join(os.environ["ASSET_IMAGES_DIR"], "048-pputida-isoprenol-cgt")

#: How an encoder is named on the axis, and the order the ladder is read in:
#: the two floors first, then the sequence encoders, so a reader sweeps left to
#: right from "identity only" to "sequence".
ENCODER_ORDER = [
    "one_hot",
    "random_768",
    "codon_frequency",
    "nt_v1",
    "nt_v2",
    "esm2",
    "prot_t5",
    "genslm",
]

#: Plot labels for the encoders. A label is only used when the run is present.
ENCODER_LABEL = {
    "one_hot": "one-hot",
    "random_768": "random",
    "codon_frequency": "codon freq.",
    "nt_v1": "NT v1",
    "nt_v2": "NT v2",
    "esm2": "ESM2",
    "prot_t5": "ProtT5",
    "genslm": "GenSLM",
}

#: The nominal central mass of the interval whose coverage panel d reads.
NOMINAL_COVERAGE = 0.80


def encoder_key(name: str) -> str:
    """The ladder key of an ``--embeddings`` value, which may name several sets.

    The trainer takes a comma-separated list, so a run can carry more than one
    feature set. The ladder is defined over SINGLE encoders, and a run with
    several is kept under its joined name so it is visible as its own thing
    rather than silently folded into one of its parts.
    """
    parts = [p.strip() for p in name.split(",") if p.strip()]
    if len(parts) == 1:
        return parts[0]
    return "+".join(parts)


def collect(subdir: str, split: str) -> pd.DataFrame:
    """One row per run report of ``split`` under ``results/<subdir>/``."""
    pattern = osp.join(RESULTS, subdir, "train_*.json")
    rows: list[dict[str, object]] = []
    for path in sorted(glob(pattern)):
        with open(path) as handle:
            report = json.load(handle)
        args = report["args"]
        if args["task_split"] != split:
            continue
        # The ladder compares ENCODERS at one readout. A flux run in the same
        # directory carries a different trunk and a different parameter count, so
        # including it would put two readouts in one bar group and break the
        # parameter accounting that reads this table.
        if args.get("flux"):
            continue
        design = report["cgt_test_design_means"]
        row: dict[str, object] = {
            "encoder": encoder_key(args["embeddings"]),
            "graph_reg": float(args.get("graph_reg_lambda") or 0.0),
            "loss": args.get("loss", "mse"),
            "seed": args["seed"],
            "hidden": args["hidden"],
            "layers": args["layers"],
            "params": report["n_params"],
            "design_r2": design["r2"],
            "design_spearman": design["spearman"],
            "seconds": report["seconds"],
            "report": osp.basename(path),
        }
        # The calibration columns exist only for a distributional run. Their
        # ABSENCE is recorded as absence, never as a zero, because a coverage of
        # 0.0 and "this run predicted a point" are different statements.
        for key in ("test_coverage_80", "test_atom_spread", "test_crps"):
            row[key] = report.get(key, float("nan"))
        rows.append(row)
    if not rows:
        raise SystemExit(
            f"no run reports for split {split!r} under {osp.join(RESULTS, subdir)}; "
            "the ladder has nothing to draw"
        )
    return pd.DataFrame(rows)


def floor_of(split: str) -> dict[str, float]:
    """The ridge floor of one split, fit under the task's own protocol."""
    path = osp.join(RESULTS, "task_linear_baselines.csv")
    if not osp.exists(path):
        raise SystemExit(
            f"{path} is missing; run task_linear_baselines.py first, so the "
            "ladder is read against the floor of its own split"
        )
    table = pd.read_csv(path).set_index(["split", "fit"])
    row = table.loc[(split, "ridge")]
    return {"r2": float(row["design_r2"]), "spearman": float(row["design_spearman"])}


def aggregate(table: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Mean and seed range of one metric per (encoder, graph prior)."""
    grouped = table.groupby(["encoder", "graph_reg"])[metric]
    out = grouped.agg(["mean", "min", "max", "count"]).reset_index()
    out["on"] = out["graph_reg"] > 0.0
    return out


def ladder_order(table: pd.DataFrame) -> list[str]:
    """The encoders present, in the ladder's reading order."""
    present = set(table["encoder"])
    ordered = [e for e in ENCODER_ORDER if e in present]
    extra = sorted(present - set(ordered))
    return ordered + extra


def bar_panel(
    ax: plt.Axes,
    table: pd.DataFrame,
    metric: str,
    encoders: list[str],
    floor: float,
    ylabel: str,
) -> None:
    """One grouped bar panel: encoders across, graph prior paired within."""
    stats = aggregate(table, metric)
    width = 0.38
    positions = np.arange(len(encoders), dtype=float)
    for offset, on, color in (
        (-width / 2, False, PLOT_PALETTE[0]),
        (+width / 2, True, PLOT_PALETTE[4]),
    ):
        heights, lows, highs, xs = [], [], [], []
        for i, encoder in enumerate(encoders):
            row = stats[(stats.encoder == encoder) & (stats.on == on)]
            if row.empty:
                continue
            row = row.iloc[0]
            xs.append(positions[i] + offset)
            heights.append(float(row["mean"]))
            lows.append(float(row["mean"]) - float(row["min"]))
            highs.append(float(row["max"]) - float(row["mean"]))
        if not xs:
            continue
        error = np.vstack([lows, highs]) if any(h > 0 for h in highs) else None
        ax.bar(
            xs,
            heights,
            width=width,
            color=color,
            edgecolor="black",
            linewidth=0.4,
            yerr=error,
            error_kw={"elinewidth": 0.5, "capsize": 1.2},
            label="graph prior on" if on else "graph prior off",
        )
    ax.axhline(floor, color="black", linewidth=0.7, zorder=5)
    ax.axhline(0.0, color="black", linewidth=0.4, linestyle=":", zorder=4)
    ax.set_xticks(positions)
    ax.set_xticklabels(
        [ENCODER_LABEL.get(e, e) for e in encoders], rotation=45, ha="right"
    )
    ax.set_ylabel(ylabel)
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_minor_locator(MultipleLocator(0.1))
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
        spine.set_visible(True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subdir", default="encoder_ladder")
    parser.add_argument("--split", default="dbtl_r6_temporal")
    parser.add_argument("--name", default="encoder_ladder")
    args = parser.parse_args()

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 6,
            "axes.labelsize": 6,
            "axes.titlesize": 6,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "svg.fonttype": "none",
            # Type 42 (TrueType), never Type 3. Tectonic segfaults on the Type 3
            # fonts matplotlib emits by default, which is how a figure PDF takes
            # the whole document build down with it.
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    table = collect(args.subdir, args.split)
    floor = floor_of(args.split)
    encoders = ladder_order(table)
    crps = table[table["loss"] == "crps"].dropna(subset=["test_coverage_80"])

    width_mm = PANEL_WIDTHS_MM["full"]
    fig, axes = plt.subplots(
        2, 2, figsize=(mm_to_in(width_mm), mm_to_in(96.0)), constrained_layout=True
    )

    bar_panel(
        axes[0][0], table, "design_r2", encoders, floor["r2"], "design-mean $R^2$"
    )
    bar_panel(
        axes[0][1],
        table,
        "design_spearman",
        encoders,
        floor["spearman"],
        "design-mean Spearman",
    )
    axes[0][0].legend(frameon=False, loc="best")

    size = axes[1][0]
    for encoder in encoders:
        rows = table[table.encoder == encoder]
        size.scatter(
            rows["params"] / 1e6,
            rows["design_r2"],
            s=8,
            color=PLOT_PALETTE[encoders.index(encoder) % len(PLOT_PALETTE)],
            edgecolor="black",
            linewidth=0.3,
            label=ENCODER_LABEL.get(encoder, encoder),
        )
    size.axhline(floor["r2"], color="black", linewidth=0.7)
    size.set_xlabel("parameters (M)")
    size.set_ylabel("design-mean $R^2$")
    size.legend(frameon=False, ncol=2, fontsize=5)
    for spine in size.spines.values():
        spine.set_linewidth(0.5)

    cal = axes[1][1]
    if crps.empty:
        cal.axis("off")
        cal.text(
            0.5,
            0.5,
            "no CRPS run on this split yet,\nso calibration is not measured",
            ha="center",
            va="center",
            fontsize=6,
        )
    else:
        order = [e for e in encoders if e in set(crps["encoder"])]
        means = [crps[crps.encoder == e]["test_coverage_80"].mean() for e in order]
        cal.bar(
            np.arange(len(order)),
            means,
            color=PLOT_PALETTE[2],
            edgecolor="black",
            linewidth=0.4,
        )
        cal.axhline(
            NOMINAL_COVERAGE, color="black", linewidth=0.7, linestyle="--", zorder=5
        )
        cal.set_xticks(np.arange(len(order)))
        cal.set_xticklabels(
            [ENCODER_LABEL.get(e, e) for e in order], rotation=45, ha="right"
        )
        cal.set_ylabel("labels inside central 80%")
        cal.set_ylim(0.0, 1.0)
        cal.yaxis.set_major_locator(MultipleLocator(0.2))
        cal.yaxis.set_minor_locator(MultipleLocator(0.1))
        cal.tick_params(which="minor", length=0)
        for spine in cal.spines.values():
            spine.set_linewidth(0.5)

    # EVERY panel of this figure is one split. Naming it once in a corner of the
    # sheet stops a reader from carrying a number here over to the forward-round
    # figure, which scores six different splits.
    fig.suptitle(
        f"All four panels: the {args.split} split, trained on cycles 0 to 5 and "
        "scored on cycle 6 once",
        fontsize=6,
        fontweight="bold",
        y=1.005,
    )

    for letter, ax in zip("abcd", [axes[0][0], axes[0][1], axes[1][0], axes[1][1]]):
        ax.text(
            -0.08,
            1.04,
            letter,
            transform=ax.transAxes,
            fontsize=8,
            fontweight="bold",
            va="bottom",
        )

    os.makedirs(IMAGES, exist_ok=True)
    png = osp.join(IMAGES, f"{args.name}.png")
    svg = osp.join(IMAGES, f"{args.name}.svg")
    fig.savefig(png, dpi=300)
    savefig_true_size_svg(fig, svg)
    # The report includes the PDF, so it is written straight into the document's
    # own figures directory rather than copied by hand afterwards.
    report_figures = osp.join(
        osp.dirname(osp.dirname(EXPERIMENT.rstrip("/"))),
        "notes-tex",
        "metabolism",
        "048-isoprenol-task",
        "figures",
    )
    os.makedirs(report_figures, exist_ok=True)
    pdf = osp.join(report_figures, f"{args.name}.pdf")
    fig.savefig(pdf)
    plt.close(fig)

    out = osp.join(RESULTS, args.subdir, "ladder_table.csv")
    table.sort_values(["encoder", "graph_reg", "seed"]).to_csv(out, index=False)
    print(f"{len(table)} runs over {len(encoders)} encoders on {args.split}")
    print(
        table.groupby(["encoder", "graph_reg"])[["design_r2", "design_spearman"]]
        .mean()
        .to_string()
    )
    print(f"ridge floor: R2 {floor['r2']:+.3f}  Spearman {floor['spearman']:+.3f}")
    print(f"wrote {png}\nwrote {svg}\nwrote {pdf}\nwrote {out}")


if __name__ == "__main__":
    main()
