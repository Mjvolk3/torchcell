# experiments/048-pputida-isoprenol-cgt/scripts/replicate_spread.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.replicate_spread]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/replicate_spread
"""The noise floor measured between two runs of ONE configuration at ONE seed.

The 2026-12-22 grid deals its blocks independently, and three of them ask for the
same cell: block A's one-hot arm with the graph prior, block B's titer-only label
arm, and block C's pooled readout are the same configuration under three tags. A
run report records every argument, so those collisions are found rather than
assumed: two reports are replicates when every argument but the tag and the W&B
group agrees, the seed included.

**THIS IS A STRICTLY TIGHTER NOISE FLOOR THAN SEED SCATTER.** Re-seeding changes
the initialization and the shuffling, so its spread mixes those with everything
else. A replicate pair changes NOTHING a caller can set. Whatever separates the
two scores is therefore the floor under every comparison in the campaign, and a
per-round gap smaller than it is not a result no matter how many seeds it carries.

Measured here, the pairs agree to three decimals on the rounds that stop in their
first epoch and separate by as much as 0.19 in design R-squared on the rounds that
train. Hypothesis, untested: the nondeterministic reductions in the scattered graph
attention accumulate once training proceeds, which is the usual cause and would be
settled by rerunning one pair under deterministic kernels.

Writes ``results/replicate_spread.csv`` and ``results/replicate_spread.json``.

    python experiments/048-pputida-isoprenol-cgt/scripts/replicate_spread.py \
        --runs dbtl_grid
"""

from __future__ import annotations

import argparse
import json
import os
import os.path as osp
from glob import glob
from itertools import combinations
from typing import Any

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

RESULTS = osp.join(
    os.environ["EXPERIMENT_ROOT"], "048-pputida-isoprenol-cgt", "results"
)

#: Arguments a replicate is allowed to differ in. The tag names the block that
#: dealt the cell and the group is the W&B bucket; neither reaches the model.
FREE = ("tag", "group", "results_subdir")

#: The design-mean statistics the spread is reported over.
METRICS = ("r2", "spearman", "pearson", "mae")


def parse_args() -> argparse.Namespace:
    """Which result directories to search for replicate pairs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        nargs="+",
        default=["dbtl_grid"],
        help="result subdirectories holding train_*.json, relative to results/.",
    )
    return parser.parse_args()


def signature(args: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    """Every argument that reaches the model, as a hashable key."""
    return tuple(sorted((k, str(v)) for k, v in args.items() if k not in FREE))


def reports(directories: list[str]) -> list[dict[str, Any]]:
    """Every run report under the directories, with its signature attached."""
    found = []
    for directory in directories:
        for path in sorted(glob(osp.join(directory, "train_*.json"))):
            with open(path, encoding="utf-8") as handle:
                report = json.load(handle)
            found.append(
                {
                    "path": osp.basename(path),
                    "signature": signature(report["args"]),
                    "tag": report["args"]["tag"],
                    "split": report["args"]["task_split"] or report["split_label"],
                    "seed": report["args"]["seed"],
                    "best_epoch": report["best_epoch"],
                    "design": report["cgt_test_design_means"],
                }
            )
    return found


def pairs(found: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per unordered pair of replicates, with the gap in each metric."""
    groups: dict[tuple[tuple[str, str], ...], list[dict[str, Any]]] = {}
    for report in found:
        groups.setdefault(report["signature"], []).append(report)
    rows = []
    for members in groups.values():
        if len(members) < 2:
            continue
        for left, right in combinations(sorted(members, key=lambda m: m["tag"]), 2):
            row = {
                "split": left["split"],
                "seed": left["seed"],
                "tags": f"{left['tag']} vs {right['tag']}",
                "best_epochs": f"{left['best_epoch']} vs {right['best_epoch']}",
            }
            for metric in METRICS:
                a, b = left["design"][metric], right["design"][metric]
                row[f"{metric}_a"] = a
                row[f"{metric}_b"] = b
                row[f"{metric}_gap"] = abs(float(a) - float(b))
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["split", "seed", "tags"])


def main() -> None:
    """Write the replicate table and the one-line floor it implies."""
    args = parse_args()
    directories = [osp.join(RESULTS, name) for name in args.runs]
    table = pairs(reports(directories))
    if table.empty:
        raise SystemExit(
            f"no two reports under {'; '.join(directories)} share a configuration, "
            "so the replicate floor is not measured on this store"
        )
    out = osp.join(RESULTS, "replicate_spread.csv")
    table.to_csv(out, index=False)
    floor = {
        "pairs": int(len(table)),
        "configurations": int(table.groupby(["split", "seed"]).ngroups),
        "identical_pairs": int((table["r2_gap"] == 0.0).sum()),
    }
    for metric in METRICS:
        gaps = table[f"{metric}_gap"]
        floor[f"{metric}_gap_mean"] = float(gaps.mean())
        floor[f"{metric}_gap_max"] = float(gaps.max())
    with open(osp.join(RESULTS, "replicate_spread.json"), "w") as handle:
        json.dump(floor, handle, indent=2)
        handle.write("\n")
    print(table.round(3).to_string(index=False))
    print(
        f"\n{floor['pairs']} replicate pairs over "
        f"{floor['configurations']} configurations, "
        f"{floor['identical_pairs']} of them identical. Design R-squared gap: "
        f"mean {floor['r2_gap_mean']:.3f}, max {floor['r2_gap_max']:.3f}. "
        f"Spearman gap: mean {floor['spearman_gap_mean']:.3f}, "
        f"max {floor['spearman_gap_max']:.3f}."
    )
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
