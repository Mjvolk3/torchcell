#!/usr/bin/env python
# experiments/database/scripts/reyes2011_release_checks.py
# [[experiments.database.scripts.reyes2011_release_checks]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/reyes2011_release_checks.py
r"""Measurements on the Reyes 2011 GEO release that the loader's note and PR cite.

Reads, read-only, ``GSE26223_family.soft.gz`` in the raw mirror
(``$DATA_ROOT/torchcell-raw/reyesGenomicLibraryScreens2011/geo/``) through the loader's
own parser (``reyes2011.read_soft``), and reports:

1. the counts: released cells, empty cells per array, numeric cells (the records the
   loader stores), and the probes with no value on any of the 16 arrays (they are why
   the store's gene set is two short of the 4,062 probes);
2. the released identifier forms of the ORF column (b-numbers and the CFT073, EDL933,
   Sakai and ABE accessions the catalog array carries);
3. the step order: Pearson r between the replicate-averaged arrays of every pair of
   enrichment steps, so the chain Step 1 - Step 2 - Step 3 - Step 4 the GEO titles name
   can be read off the adjacent-step correlations;
4. the paper-figure cross-check: the mean released log2 ratio, per GEO step, of the 84
   depleted genes of Figure 2A and the 96 enriched genes of the first two columns of
   Figure 1A (symbols read from the figure on PDF pages 3 and 6), beside the averaged
   profiles Figures 1C and 2C plot (read from the plots by eye, to about 0.05).

Run from the repo root (a worktree: ``PYTHONPATH=<worktree>``)::

    python experiments/database/scripts/reyes2011_release_checks.py

Writes ``experiments/database/results/reyes2011_release_checks.json``.
"""

from __future__ import annotations

import json
import os
import statistics
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from torchcell.data.experiment_dataset import file_sha256
from torchcell.datasets.ecoli import reyes2011 as r

RESULTS = Path("experiments/database/results")

#: Figure 2A, "Heat map of all genes depleted", both columns, top to bottom.
FIGURE_2A_DEPLETED = (
    "ligT proA ykgI yahB yahC yaiI aroL glxR ybcL ybcO rusA fepC rihA dacC deoR ybjG "
    "ssuA csgD hlyE umuD pspC ycjV ompG ydaC ydcY ydcZ yncA yddJ asr ydgD mdtI ydiF "
    "ihfA chbA yoaF fadD yoaA yebZ yebB nudB yedE yedF yedK intG cobU yeeV wza yegQ "
    "rcnA yeiL yfbT narQ yfgO yfhR ygaP stpA emrB luxS gshA ygcN visC cpdA ygiH tdcB "
    "yhbW yrdB yhiN yhiS yhjA rfaQ rph yicC yidQ yieF yieG bglG ilvM tatA yihN fieF "
    "yjdM yjeO yjhG symE"
).split()

#: Figure 1A, "Heat map of all genes enriched", first two of four columns.
FIGURE_1A_ENRICHED = (
    "yaaY ileS pdxA araA leuB leuA ftsA aceF yacC hpt dapD yaeB rcsF metQ yafE dnaQ "
    "fadE crl yagK prpE iraP yajI cyoA clpX acrB ybaM priC allB ylbA purE arrD ompT "
    "envY ybcH nfsB entC ybeM ybeF ybeB ybeQ ybeY kdpB ybfO bioF bioC ybhR ompX ybiU "
    "gsiB trxB focA ycbC ycbG hyaC hyaF msyB flgE thiK ariR ychE ycjP abgR ydaL ydcI "
    "ydfB ydhO pykF ydiA ydiV btuD ynjH yebW pphA ftnA yodD yeeX mdtB yejG yejK inaA "
    "glpT menD yfdG yfeO ypeC gltX ptsH ptsI cysA eutL eutQ intZ yffM eutH maeB xseA"
).split()

#: The averaged profiles as Figures 1C and 2C plot them, columns C1-C4 then B1-B4.
FIGURE_PROFILES = {
    "figure_1c_enriched": [-0.05, -0.05, -0.1, 0.05, 0.25, 0.1, 0.38, 0.67],
    "figure_2c_depleted": [0.25, 0.25, 0.22, 0.15, -0.15, -0.05, -0.8, -0.9],
}
STEP_ORDER = [f"Control_Step_{k}" for k in range(1, 5)] + [
    f"Butanol_Challenge_Step_{k}" for k in range(1, 5)
]


def step_means(release: r.Release) -> dict[str, dict[str, float]]:
    """Per enrichment step, the mean of its arrays' numeric values, by platform id."""
    by_step: dict[str, list[dict[str, float]]] = {}
    for sample in release.samples:
        values = {pid: float(text) for pid, text in sample.cells if text != ""}
        by_step.setdefault(sample.screen, []).append(values)
    return {
        step: {
            pid: statistics.mean(a[pid] for a in arrays if pid in a)
            for pid in set().union(*arrays)
        }
        for step, arrays in by_step.items()
    }


def pearson(x: dict[str, float], y: dict[str, float]) -> float:
    """Pearson r over the probes both steps carry."""
    shared = sorted(set(x) & set(y))
    return statistics.correlation([x[p] for p in shared], [y[p] for p in shared])


def profile(
    release: r.Release, means: dict[str, dict[str, float]], symbols: list[str]
) -> dict[str, Any]:
    """Mean step value over the probes whose GENE_SYMBOL is one of ``symbols``."""
    wanted = set(symbols)
    pids = [pid for pid, p in release.probes.items() if p.gene_symbol in wanted]
    found = {release.probes[pid].gene_symbol for pid in pids}
    return {
        "symbols": len(wanted),
        "symbols_found": len(found),
        "missing": sorted(wanted - found),
        "mean_by_step": {
            step: round(
                statistics.mean(means[step][p] for p in pids if p in means[step]), 3
            )
            for step in STEP_ORDER
        },
    }


def main() -> None:
    """Measure the release and write the results JSON."""
    load_dotenv()
    soft = r.raw_mirror_dir(os.environ["DATA_ROOT"]) / r.SOFT_RELPATH
    release = r.read_soft(soft)
    cells = [text for s in release.samples for _, text in s.cells]
    filled = {pid for s in release.samples for pid, text in s.cells if text != ""}
    means = step_means(release)
    prefixes = Counter(
        next(f for f in ("b", "c_", "Z", "ECs", "ABE-") if p.orf.startswith(f))
        for p in release.probes.values()
    )
    result = {
        "generated_at": datetime.now(UTC).isoformat(),
        "soft_sha256": file_sha256(soft),
        "samples": len(release.samples),
        "probes": len(release.probes),
        "released_cells": len(cells),
        "empty_cells": sum(text == "" for text in cells),
        "numeric_cells": sum(text != "" for text in cells),
        "empty_by_array": {
            s.title: sum(text == "" for _, text in s.cells) for s in release.samples
        },
        "probes_never_filled": {
            pid: release.probes[pid].orf
            for pid in sorted(set(release.probes) - filled, key=int)
        },
        "orf_prefixes": dict(prefixes),
        "step_correlation": {
            a: {b: round(pearson(means[a], means[b]), 2) for b in STEP_ORDER}
            for a in STEP_ORDER
        },
        "figure_2a_depleted": profile(release, means, FIGURE_2A_DEPLETED),
        "figure_1a_enriched_first_two_columns": profile(
            release, means, FIGURE_1A_ENRICHED
        ),
        "figure_profiles_read_by_eye": {
            name: dict(zip(STEP_ORDER, values, strict=True))
            for name, values in FIGURE_PROFILES.items()
        },
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "reyes2011_release_checks.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
