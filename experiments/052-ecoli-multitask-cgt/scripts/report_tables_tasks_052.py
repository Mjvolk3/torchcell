# experiments/052-ecoli-multitask-cgt/scripts/report_tables_tasks_052.py
# [[experiments.052-ecoli-multitask-cgt.scripts.report_tables_tasks_052]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/052-ecoli-multitask-cgt/scripts/report_tables_tasks_052
"""Per-dataset table of experiment 052: query file, benchmark task, linear probe.

One row per benchmark task that a label block of the 052 store maps to. The block facts
come from ``results/multitask_store_052.json``; the probe scores come from the experiment
050 linear-probe table (``experiments/050-ecoli-benchmark/results/linear_probes.csv``),
which carries the twelve tasks of pull request 1695 once that branch lands. Until then
pass the table of that branch with ``--probes``.

The probe score of a task is the mean validation headline metric over the seeds of the
random split family, for single (not concatenated) features. The best feature is the one
with the highest such mean, and the random-feature row is reported beside it.

    python experiments/052-ecoli-multitask-cgt/scripts/report_tables_tasks_052.py \
        --probes <path to linear_probes.csv>
"""

from __future__ import annotations

import argparse
import json
import os
import os.path as osp

import pandas as pd
from dotenv import load_dotenv

load_dotenv()
EXPERIMENT_ROOT = os.environ["EXPERIMENT_ROOT"]
RESULTS = osp.join(EXPERIMENT_ROOT, "052-ecoli-multitask-cgt", "results")
REPO = osp.dirname(EXPERIMENT_ROOT)
TABLES = osp.join(REPO, "notes-tex", "multimodal", "052-ecoli-multitask-cgt", "tables")

TASK_BLOCK = {
    "ecoli-metabolome-rapp2026": "rapp_met",
    "ecoli-growth-auc-rapp2026": "rapp_auc",
    "ecoli-targeted-metabolome-rapp2026": "rapp_tgt",
    "ecoli-crispri-fitness-wang2018-essentiality": "wang_fit",
    "ecoli-crispri-fitness-wang2018-auxotrophy": "wang_fit",
    "ecoli-crispri-fitness-wang2018-trp-biosynthesis": "wang_fit",
    "ecoli-crispri-fitness-wang2018-furfural-tolerance": "wang_fit",
    "ecoli-crispri-fitness-wang2018-isobutanol-tolerance": "wang_fit",
    "ecoli-metabolome-fuhrer2017": "fuhr_met",
    "ecoli-growth-rate-campos2018": "camp_gr",
    "ecoli-morphology-campos2018": "camp_morph",
    "ecoli-growth-yield-baba2006-lb-22h": "baba_yield",
    "ecoli-growth-yield-baba2006-mops-24h": "baba_yield",
    "ecoli-growth-yield-baba2006-mops-48h": "baba_yield",
    "ecoli-gene-essentiality-baba2006": "baba_ess",
}
FEATURE_NAME = {
    "calm": "CaLM",
    "codon_frequency": "Codon frequency",
    "esm2": "ESM-2",
    "genslm_250m": "GenSLM 250M",
    "genslm_25m": "GenSLM 25M",
    "nt_v1_2500m": "NT v1 2.5B",
    "nt_v2_500m": "NT v2 500M",
    "one_hot": "One-hot",
    "prot_t5": "ProtT5",
    "random": "Random",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--probes",
        default=osp.join(
            EXPERIMENT_ROOT, "050-ecoli-benchmark", "results", "linear_probes.csv"
        ),
    )
    args = parser.parse_args()

    with open(osp.join(RESULTS, "multitask_store_052.json")) as handle:
        blocks = {block["slug"]: block for block in json.load(handle)["blocks"]}
    probes = pd.read_csv(args.probes)
    probes = probes[(probes["family"] == "random") & (probes["combine"] == "single")]

    rows = []
    for task, slug in TASK_BLOCK.items():
        frame = probes[probes["task"] == task]
        assert len(frame) > 0, f"no probe rows for {task} in {args.probes}"
        binary = frame["val_auroc"].notna().all()
        column = "val_auroc" if binary else "val_pearson"
        by_feature = frame.groupby("feature")[column].mean()
        best = by_feature.drop("random").idxmax()
        samples = int((frame["n_train"] + frame["n_val"] + frame["n_test"]).iloc[0])
        rows.append(
            {
                "block": slug,
                "block_name": blocks[slug]["short_name"],
                "query": f"queries/datasets/{slug}.cql",
                "task": task,
                "samples": samples,
                "metric": "auroc" if binary else "pearson",
                "seeds": int(frame.groupby("feature")["seed"].nunique().min()),
                "best_feature": best,
                "best": by_feature[best],
                "random": by_feature["random"],
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(osp.join(RESULTS, "dataset_tasks_052.csv"), index=False)
    print(table.to_string(index=False))

    lines = [
        "%% notes-tex/multimodal/052-ecoli-multitask-cgt/tables/dataset_tasks_table.tex",
        "%% SOURCE: experiments/052-ecoli-multitask-cgt/scripts/report_tables_tasks_052.py",
        "%% from results/multitask_store_052.json and the experiment 050 linear_probes.csv",
        "\\begin{tabular}{@{}llrlrr@{}}",
        "\\toprule",
        "Query file & Benchmark task & Samples & Best feature & "
        "Validation score $\\uparrow$ & Random features \\\\",
        "\\midrule",
    ]
    for row in rows:
        unit = "AUROC" if row["metric"] == "auroc" else "$r$"
        lines.append(
            f"\\file{{{row['block']}.cql}} & "
            f"\\texttt{{{row['task']}}} & {row['samples']:,}".replace(",", "{,}")
            + f" & {FEATURE_NAME[row['best_feature']]} & "
            f"{unit} {row['best'] + 0.0:.3f} & {abs(row['random']) if abs(row['random']) < 5e-4 else row['random']:.3f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    with open(osp.join(TABLES, "dataset_tasks_table.tex"), "w") as handle:
        handle.write("\n".join(lines))


if __name__ == "__main__":
    main()
