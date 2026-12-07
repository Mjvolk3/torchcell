# experiments/database/scripts/goldstein2025_normalization_check.py
# [[experiments.database.scripts.goldstein2025_normalization_check]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/goldstein2025_normalization_check.py
"""Measure the release constants the Goldstein 2025 verifier pins.

Reads Supplemental Information 10 and 11 from the raw mirror and prints, as JSON: the
control gRNAs (``gene_orf`` NA) per table and in both; the controls retained by the
rule of ``2_R_BAR_flasknorm_V20.R`` (mean raw fitness not negative in either table); the
released offset ``raw_fitness - fitness`` per table, its spread, and the offset
recomputed from the retained controls and the R_CON mean; the backgrounds that carry a
gene-targeting row; and how many served guides carry the ORF that Hale 2024 Supplemental
Data 3 gives them. The verifier constants ``GOLDSTEIN_CONTROL_GUIDES_RELEASED``,
``GOLDSTEIN_CONTROL_GUIDES_RETAINED`` and ``GOLDSTEIN_N_BACKGROUNDS`` in
``torchcell/verification/segregant_perturbation.py`` are this script's output.

Usage::

    python experiments/database/scripts/goldstein2025_normalization_check.py \
        --raw-root $DATA_ROOT/torchcell-raw
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from torchcell.datasets.scerevisiae import goldstein2025 as g
from torchcell.datasets.scerevisiae import hale2024 as h
from torchcell.verification.segregant_perturbation import (
    normalization_offsets,
    read_released_tables,
)


def main() -> None:
    """Print the measured constants as one JSON object."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    args = parser.parse_args()
    data = args.raw_root / g.CITATION_KEY / "data"
    assays, raw = read_released_tables(data, list(g.ASSAYS))
    controls = {
        k: set(d.loc[d["gene_orf"].isna(), "guide_seq"]) for k, d in raw.items()
    }
    released, recomputed, n_kept = normalization_offsets(raw, "R_CON")
    spread = {
        k: float((d["raw_fitness"] - d["fitness"] - released[k]).abs().max())
        for k, d in raw.items()
    }
    served: dict[str, str] = {}
    for assay in assays.values():
        served.update(zip(assay.guide, assay.orf, strict=True))
    sd3 = pd.read_csv(
        args.raw_root / h.CITATION_KEY / h.raw_relpath(h.SD3), dtype={"ORF": str}
    )
    orf_of = sd3.drop_duplicates("guide").set_index("guide")["ORF"]
    print(
        json.dumps(
            {
                "control_guides_per_table": {k: len(v) for k, v in controls.items()},
                "control_guides_in_both": len(set.intersection(*controls.values())),
                "control_guides_retained": n_kept,
                "released_offset": released,
                "recomputed_offset": recomputed,
                "offset_spread": spread,
                "r_con_fitness_mean": float(raw["R_CON"]["fitness"].mean()),
                "backgrounds_per_table": {
                    k: len(set(a.genotype)) for k, a in assays.items()
                },
                "backgrounds": len(
                    set().union(*(set(a.genotype) for a in assays.values()))
                ),
                "served_guides": len(served),
                "served_guides_with_hale_sd3_orf": sum(
                    g_ in orf_of.index and str(orf_of[g_]) == orf
                    for g_, orf in served.items()
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
