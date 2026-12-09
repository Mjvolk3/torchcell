# experiments/051-ecoli-cgt-metabolic-module/scripts/provision_ecoli_string.py
# [[experiments.051-ecoli-cgt-metabolic-module.scripts.provision_ecoli_string]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/051-ecoli-cgt-metabolic-module/scripts/provision_ecoli_string
"""Mirror the complete STRING v12.5 slice for E. coli K-12 MG1655, pinned by sha256.

STRING taxon 511145 is *Escherichia coli* str. K-12 substr. MG1655, and its protein
ids are the ``b####`` locus tags of the pinned ``ecoli_K12_MG1655_ASM584v2`` genome,
so no alias table stands between the network and the genome.

``torchcell.graph.ecoli_graph.EColiGraph`` fetches the three files a graph build reads on
its own. This script mirrors every file STRING publishes for the organism in one
pass, because a second visit to a source is a second chance for it to have changed,
and writes a report of what landed to ``results/``.

The mirror root defaults to ``/bulk/torchcell-string`` on GilaHyper, beside the
P. putida slice of experiment 048.
"""

from __future__ import annotations

import argparse
import json
import os
import os.path as osp

from dotenv import load_dotenv

from torchcell.graph.string_db import StringAsset, StringTaxonMirror

load_dotenv()

EXPERIMENT_ROOT = os.environ["EXPERIMENT_ROOT"]
RESULTS = osp.join(EXPERIMENT_ROOT, "051-ecoli-cgt-metabolic-module", "results")

ECOLI_K12_MG1655_TAXON = 511145
DEFAULT_STRING_ROOT = "/bulk/torchcell-string"


def main() -> None:
    """Mirror the taxon slice and report what landed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=DEFAULT_STRING_ROOT)
    parser.add_argument("--release", default="12.5")
    args = parser.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    mirror = StringTaxonMirror(
        root=args.root, taxon=ECOLI_K12_MG1655_TAXON, release=args.release
    )
    manifest = mirror.fetch(
        assets=tuple(StringAsset), organism="Escherichia coli str. K-12 substr. MG1655"
    )
    verification = mirror.verify()
    bad = [name for name, ok in verification.items() if not ok]
    total = sum(record.bytes for record in manifest.files)
    report = {
        "taxon": manifest.taxon,
        "release": manifest.release,
        "dir": mirror.dir,
        "n_files": len(manifest.files),
        "total_bytes": total,
        "verified": len(verification) - len(bad),
        "mismatched": bad,
        "files": [
            {
                "path": record.path,
                "asset": record.asset,
                "role": record.role,
                "bytes": record.bytes,
                "sha256": record.sha256,
            }
            for record in manifest.files
        ],
    }
    out = osp.join(RESULTS, f"string_mirror_{manifest.taxon}_v{manifest.release}.json")
    with open(out, "w") as handle:
        json.dump(report, handle, indent=2)
    print(f"mirrored {len(manifest.files)} files, {total / 1e6:.1f} MB -> {mirror.dir}")
    for record in manifest.files:
        print(f"  {record.bytes:>10,}  {record.sha256[:12]}  {record.path}")
    if bad:
        raise SystemExit(f"sha256 mismatch after write: {bad}")
    print(f"all {len(verification)} files verified against the manifest")
    print(f"report -> {out}")


if __name__ == "__main__":
    main()
