# experiments/database/scripts/grossbach2022_release_inventory.py
"""Count what the Grossbach 2022 release holds (gate G3 inventory).

Reads the raw mirror's Dataset EV trait file (s003), metadata (s007) and genotype file
(s008) and writes experiments/database/results/grossbach2022_release_inventory.json.
Usage: python grossbach2022_release_inventory.py <raw_mirror_dir>
"""

import json
import sys
from pathlib import Path

import openpyxl

OUT = Path(__file__).resolve().parents[1] / "results" / "grossbach2022_release_inventory.json"
TRAIT_SHEETS = [
    "transcriptome",
    "protein residuals",
    "proteome",
    "phosphoresiduals",
    "phosphopeptides",
]


def main(raw: Path) -> None:
    d = raw / "data" / "MSB-18-e10712-"
    traits = openpyxl.load_workbook(f"{d}s003.xlsx", read_only=True)
    out: dict = {"trait_sheets": {}}
    sample_sets = []
    for name in TRAIT_SHEETS:
        rows = traits[name].iter_rows(values_only=True)
        header = next(rows)
        samples = [h for h in header if str(h).startswith("LG")]
        n_rows = n_cells = n_na = 0
        for r in rows:
            n_rows += 1
            vals = [r[i] for i, h in enumerate(header) if str(h).startswith("LG")]
            n_cells += len(vals)
            n_na += sum(v is None or v == "NA" for v in vals)
        out["trait_sheets"][name] = {
            "id_columns": [h for h in header if not str(h).startswith("LG")],
            "traits": n_rows,
            "samples": len(samples),
            "cells": n_cells,
            "na_cells": n_na,
            "measured_cells": n_cells - n_na,
        }
        sample_sets.append(set(samples))
    meta = openpyxl.load_workbook(f"{d}s007.xlsx", read_only=True)["metadata"]
    mrows = list(meta.iter_rows(values_only=True))
    mhead = mrows[0]
    cultures = [r[0] for r in mrows[1:]]
    strains = [r[1] for r in mrows[1:]]
    union = set().union(*sample_sets)
    out["metadata"] = {
        "cultures": len(cultures),
        "distinct_strains": len(set(strains)),
        "columns": list(mhead),
        "trait_samples_in_metadata": len(union & set(cultures)),
        "trait_samples_not_in_metadata": sorted(union - set(cultures)),
        "trait_sample_union": len(union),
    }
    geno = openpyxl.load_workbook(f"{d}s008.xlsx", read_only=True)
    gh = next(geno["mappingGenotype"].iter_rows(values_only=True))
    gstrains = list(gh[3:])
    out["genotype"] = {
        "mapping_strain_columns": len(gstrains),
        "metadata_strains_without_genotype": sorted(set(strains) - set(gstrains)),
        "genotype_strains_without_metadata": sorted(set(gstrains) - set(strains)),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1)[:3500])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
