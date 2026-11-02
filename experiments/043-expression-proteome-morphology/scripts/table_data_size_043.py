# experiments/043-expression-proteome-morphology/scripts/table_data_size_043.py
# [[experiments.043-expression-proteome-morphology.scripts.table_data_size_043]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/043-expression-proteome-morphology/scripts/table_data_size_043
r"""The size of the expression and protein abundance data behind the 043 cell model, as one table.

One row per expression or protein abundance dataset of the 043 store, in the columns of the
chemogenomic table beside it (``040-inhibitor-synergy-wetlab/scripts/table_data_size.py``):
a description (the genotype class, with the median genes or proteins one record carries),
the distinct genotypes, the environments, and the records. A genotype is one strain,
segregant, or promoter variant, as the store's genotype object counts it, and a record is
one genotype in one environment with its labels (author, 2026-11-02: "we want tables 6.2 and
6.1 to be of a similar shape ... records ..., genotypes, environment"; "don't include
specific hash info right now ... this is main text"). The genotypes and environments are
``genotype_census_043.py`` on the same store (``results/genotype_census_043.json``). The store's
morphology and protein turnover datasets are left out of the table (author, 2026-11-02:
"we don't want to show morphology here just expression or proteome abund"), and the
census check accounts for them by name in ``EXCLUDED``. The record counts
are the served store's own census (``build_043_store.py`` writes
``results/build_043_store_census_v2.json`` when it builds the store, 173,805 records on
KG release 2026.10.17-4295f7ca); the per-record label counts are the medians of the full
data pass (``data_shapes_043.py``, ``results/data_shapes_043.json``). Written for the
future-directions section of the dissertation (chapter 6, the file
``ch08-scaling-strain-engineering.tex``), where the point is how many strain records with a
molecular readout one host already yields. The table's totals, which the chapter's prose
quotes, are written beside it to ``results/tab-ch08-omics-data-size.json``.

    python experiments/043-expression-proteome-morphology/scripts/table_data_size_043.py \\
        [--thesis-tables-dir <thesis>/thesis/tables]
"""

from __future__ import annotations

import argparse
import json
import os.path as osp
import shutil

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
RESULTS = osp.join(ROOT, "results")
CENSUS = osp.join(RESULTS, "build_043_store_census_v2.json")
SHAPES = osp.join(RESULTS, "data_shapes_043.json")
GENOTYPES = osp.join(RESULTS, "genotype_census_043.json")
OUT = osp.join(RESULTS, "tab-ch08-omics-data-size.tex")
MD_OUT = osp.join(RESULTS, "tab-ch08-omics-data-size.md")
SUMMARY_OUT = osp.join(RESULTS, "tab-ch08-omics-data-size.json")

#: Census datasets the table leaves out, with the reason. They stay in the store.
EXCLUDED = {
    "ProteinTurnoverMuenzner2024Dataset": "protein turnover, not abundance",
    "ScmdOhya2005Dataset": "morphology",
}

#: (dataset class in the store, display name, measurement, genotype, unit of the
#: per-record count, dissertation bibliography key or "" when references.bib has none)
ROWS = {
    "Expression": [
        (
            "MicroarrayKemmeren2014Dataset",
            "Kemmeren 2014",
            "microarray, log2 ratio to wild type",
            "single deletion",
            "genes",
            "kemmerenLargeScaleGeneticPerturbationsReveal2014",
        ),
        (
            "SmMicroarraySameith2015Dataset",
            "Sameith 2015, singles",
            "microarray, log2 ratio",
            "single deletion",
            "genes",
            "sameithHighResolutionGeneExpressionAtlas2015",
        ),
        (
            "DmMicroarraySameith2015Dataset",
            "Sameith 2015, doubles",
            "microarray, log2 ratio",
            "double deletion",
            "genes",
            "sameithHighResolutionGeneExpressionAtlas2015",
        ),
        (
            "MicroarrayScoreHu2007Dataset",
            "Hu 2007",
            "microarray, error-model score",
            "single deletion",
            "genes",
            "",
        ),
        (
            "TfDeletionPseudobulkJackson2020Dataset",
            "Jackson 2020",
            "single-cell RNA-seq, pseudobulk UMI",
            "single deletion",
            "genes",
            "jacksonGeneRegulatoryNetworkReconstructionUsing2020",
        ),
        (
            "NadalRibellesPerturbSeq2025Dataset",
            "Nadal-Ribelles 2025",
            "Perturb-seq, pseudobulk log2 fold change",
            "single deletion",
            "genes",
            "nadalribellesSingleCellResolvedGenotypePhenotype2025",
        ),
        (
            "CaudalPanTranscriptome2024Dataset",
            "Caudal 2024",
            "RNA-seq, TPM",
            "natural isolate",
            "genes",
            "caudalPanTranscriptomeRevealsLargeAccessory2024",
        ),
        (
            "Boocock2025Dataset",
            "Boocock 2025",
            "single-cell RNA-seq, UMI per cell",
            "segregant",
            "genes",
            "boocockSinglecellEQTLMapping2025",
        ),
        (
            "Nguessan2025Dataset",
            "N'Guessan 2025",
            "single-cell RNA-seq, UMI per cell",
            "segregant",
            "genes",
            "",
        ),
        (
            "PooledPromoterExpressionVaishnav2022Dataset",
            "Vaishnav 2022",
            "sort-seq promoter reporter",
            "80-mer promoter variant",
            "reporter",
            "vaishnavEvolutionEvolvabilityEngineeringGeneRegulatory2022",
        ),
    ],
    "Protein abundance": [
        (
            "ProteomeMessner2023Dataset",
            "Messner 2023",
            "MaxLFQ protein abundance",
            "single deletion",
            "proteins",
            "messnerProteomicLandscapeGenomeWideGenetic2023",
        ),
        (
            "ProteomeMuenzner2024Dataset",
            "Muenzner 2024",
            "MaxLFQ protein abundance",
            "natural isolate",
            "proteins",
            "muenznerNaturalProteomeDiversityLinksAneuploidy2024",
        ),
        (
            "ProteomeZelezniak2018Dataset",
            "Zelezniak 2018",
            "protein abundance, log signal",
            "single deletion",
            "proteins",
            "zelezniakMachineLearningPredictsYeastMetabolome2018",
        ),
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--thesis-tables-dir", default="", help="copy the table there as well"
    )
    args = ap.parse_args()

    with open(CENSUS) as f:
        census = json.load(f)
    with open(SHAPES) as f:
        shapes = json.load(f)["datasets"]
    with open(GENOTYPES) as f:
        gcensus = json.load(f)
    assert gcensus["store"] == census["dataset_root"], (
        "genotype census read another store"
    )
    n_by_dataset = census["n_records_by_dataset_raw"]
    assert sum(n_by_dataset.values()) == census["n_served"], (
        "census rows do not sum to the served count"
    )
    listed = {cls for rows in ROWS.values() for cls, *_ in rows}
    assert listed.isdisjoint(EXCLUDED), f"listed and excluded: {listed & set(EXCLUDED)}"
    assert listed | set(EXCLUDED) == set(n_by_dataset), (
        "table rows plus exclusions and census datasets differ: "
        f"{(listed | set(EXCLUDED)) ^ set(n_by_dataset)}"
    )

    caption = (
        "\\textbf{Expression and proteome datasets joined in the TorchCell database.} One row per "
        "dataset, with its genotypes (strains, segregants, or promoter variants), environments, and "
        "records, a record being one genotype in one environment with its labels. The description "
        "gives the genotype class and, in parentheses, the median number of genes or proteins one "
        "record carries. A genotype or environment that several datasets share counts once in the "
        "total, and the Sameith single deletions are the Kemmeren arrays."
    )
    header = [
        "%% SOURCE: torchcell experiments/043-expression-proteome-morphology/scripts/table_data_size_043.py "
        "(reads results/build_043_store_census_v2.json, results/genotype_census_043.json and results/data_shapes_043.json)",
        "%% AUTO-GENERATED -- do not hand-edit; edits are lost on the next run.",
        "%% Regenerate: ~/miniconda3/envs/torchcell/bin/python experiments/043-expression-proteome-morphology/scripts/table_data_size_043.py "
        "--thesis-tables-dir <thesis>/thesis/tables",
        f"%% Records: the served store census (KG release {census['served_release']}, store {census['store_version']}, "
        f"GilaHyper job {census['slurm_job_id']}). Genotypes and environments: genotype_census_043.py on the same store. "
        "Per-record counts: medians over the full data pass of data_shapes_043.py.",
        "%% Hu 2007 and N'Guessan 2025 carry no \\cite because references.bib has no key for them (checked 2026-11-02).",
    ]
    lines = header + [
        "\\begin{table}[!ht]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{5pt}",
        f"\\caption{{{caption}}}",
        "\\label{tab:ch08-omics-data-size}",
        "\\begin{tabular}{@{}l l r r r@{}}",
        "\\toprule",
        "Source & Description & Genotypes & Environments & Records \\\\",
        "\\midrule",
    ]
    md = [
        "| Source | Description | Genotypes | Environments | Records |",
        "|---|---|---:|---:|---:|",
    ]
    total = 0
    by_genotype: dict[str, int] = {}
    for i, (section, rows) in enumerate(ROWS.items()):
        if i:
            lines.append("\\addlinespace")
        lines.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\textbf{{{section}}}}} \\\\")
        md.append(f"| **{section}** | | | | |")
        for cls, name, _readout, genotype, unit, key in rows:
            n = n_by_dataset[cls]
            total += n
            by_genotype[genotype] = by_genotype.get(genotype, 0) + n
            per = int(round(shapes[cls]["label_keys_per_record"]["median"]))
            g = gcensus["datasets"][cls]
            assert g["records"] == n, (cls, g["records"], n)
            desc = f"{genotype}s ({per:,} {unit})"
            src = f"{name} \\cite{{{key}}}" if key else name
            lines.append(
                f"{src} & {desc} & {g['genotypes']:,} & {g['environments']:,} & {n:,} \\\\"
            )
            md.append(
                f"| {name} | {desc} | {g['genotypes']:,} | {g['environments']:,} | {n:,} |"
            )
    lines += [
        "\\midrule",
        f"All & & {gcensus['all']['genotypes']:,} & {gcensus['all']['environments']:,} & {total:,} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    assert gcensus["all"]["records"] == total, (gcensus["all"]["records"], total)
    md.append(
        f"| **All** | | **{gcensus['all']['genotypes']:,}** | **{gcensus['all']['environments']:,}** | **{total:,}** |"
    )
    campaign = ("single deletion", "double deletion", "natural isolate")
    summary = {
        "release": census["served_release"],
        "n_records_table": total,
        "n_genotypes_table": gcensus["all"]["genotypes"],
        "n_environments_table": gcensus["all"]["environments"],
        "n_records_by_genotype": by_genotype,
        "n_records_deletion_and_isolate": sum(by_genotype.get(g, 0) for g in campaign),
        "excluded": {
            cls: {"reason": why, "n_records": n_by_dataset[cls]}
            for cls, why in EXCLUDED.items()
        },
    }
    with open(SUMMARY_OUT, "w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    with open(OUT, "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(MD_OUT, "w") as f:
        f.write("\n".join(md) + "\n")
    print(OUT)
    print(MD_OUT)
    print(SUMMARY_OUT)
    if args.thesis_tables_dir:
        dst = osp.join(args.thesis_tables_dir, "tab-ch08-omics-data-size.tex")
        shutil.copy(OUT, dst)
        print(dst)


if __name__ == "__main__":
    main()
