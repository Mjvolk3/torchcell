# experiments/database/scripts/nguyenba2022_inventory.py
"""G3 inventory of the Nguyen Ba 2022 Dryad deposit, read through its Zenodo copy.

Counts the rows of the 18 phenotype files, segregant_info.txt and SNP_list.txt in the
raw mirror (fetched by ``torchcell.literature.dryad``, Zenodo record 6565864), checks
each file's sha256 against the retrieval record in the fetch log, and writes JSON.
Usage: python nguyenba2022_inventory.py <raw dryad dir> <fetch.log> <out.json>
"""

import gzip
import hashlib
import json
import re
import sys
from pathlib import Path


def main(raw: Path, log: Path, out: Path) -> None:
    text = log.read_text()
    records = {}
    for blob in re.findall(r"^\{\n.*?^\}", text, flags=re.S | re.M):
        rec = json.loads(blob)
        records[rec["path"]] = rec
    files, issues = {}, []
    for path in sorted(raw.iterdir()):
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        rec = records[path.name]
        if sha != rec["sha256"] or not rec["dryad_digest_checked"]:
            issues.append(path.name)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as fh:
            lines = fh.read().splitlines()
        body = [] if path.name == "README.txt" else lines[1:]
        # phenotype files end with a trailer line "Individuals with phenotypes: N"
        trailer = [r for r in body if not r.split("\t")[0].isdigit()]
        rows = [r for r in body if r.split("\t")[0].isdigit()]
        entry = {"bytes": len(data), "sha256": sha, "data_rows": len(rows), "trailer": trailer}
        if path.name.startswith("pheno_data_"):
            nan = sum(1 for r in rows if r.split("\t")[1] == "nan")
            entry.update(header=lines[0], nan_fitness_rows=nan, fitness_values=len(rows) - nan)
        files[path.name] = entry
    pheno = [v for k, v in files.items() if k.startswith("pheno_data_")]
    summary = {
        "zenodo_record": 6565864,
        "dryad_doi": "10.5061/dryad.1rn8pk0vd",
        "n_files": len(files),
        "n_phenotype_files": len(pheno),
        "phenotype_rows_released": sum(v["data_rows"] for v in pheno),
        "phenotype_values_non_nan": sum(v["fitness_values"] for v in pheno),
        "phenotype_nan_rows": sum(v["nan_fitness_rows"] for v in pheno),
        "digest_issues": issues,
        "files": files,
    }
    out.write_text(json.dumps(summary, indent=1))
    print({k: v for k, v in summary.items() if k != "files"})


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
