# scripts/onboarding_data_card.py
# [[scripts.onboarding_data_card]]
# https://github.com/Mjvolk3/torchcell/tree/main/scripts/onboarding_data_card.py
"""Print a measured data card for a built dataset store, as markdown.

Every number is read from the store, so a pull request's "what the data looks
like" section is evidence and not prose. Run it with the dataset's own checkout
on ``PYTHONPATH`` (the class may exist only on that branch):

    PYTHONPATH=<worktree> python scripts/onboarding_data_card.py <DatasetClass> \
        [--organism scerevisiae] [--sample 5000]

The store is opened at ``$DATA_ROOT/<the class's default root>``, the dev tree a
slurm build writes; it is never built here. Per store the card gives: record and
reference counts, the experiment, genotype, environment and phenotype shapes,
perturbation types, a numeric summary of each phenotype value, the typed
provenance gaps, and one abridged record.
"""

import argparse
import importlib
import inspect
import json
import os
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

MAX_ITEMS = 3
MAX_TEXT = 160


def abridge(value: Any, depth: int = 0) -> Any:
    """A copy of ``value`` small enough to print: long containers and strings cut."""
    if isinstance(value, dict):
        items = list(value.items())
        out = {k: abridge(v, depth + 1) for k, v in items[: MAX_ITEMS + 5 - depth]}
        if len(items) > len(out):
            out["..."] = f"{len(items) - len(out)} more keys"
        return out
    if isinstance(value, list):
        out_list = [abridge(v, depth + 1) for v in value[:MAX_ITEMS]]
        if len(value) > MAX_ITEMS:
            out_list.append(f"... {len(value) - MAX_ITEMS} more items")
        return out_list
    if isinstance(value, str) and len(value) > MAX_TEXT:
        return value[:MAX_TEXT] + "..."
    return value


def shape(value: Any) -> str:
    """One word for what a field holds."""
    if isinstance(value, dict):
        return f"dict[{len(value)}]"
    if isinstance(value, list):
        return f"list[{len(value)}]"
    return type(value).__name__


def numeric(values: list[float]) -> str:
    """``n, min, median, max`` of a list of numbers."""
    return (
        f"n={len(values)}, min={min(values):.4g}, "
        f"median={statistics.median(values):.4g}, max={max(values):.4g}"
    )


def card(name: str, organism: str, sample: int) -> str:
    """The markdown card of one dataset class."""
    cls = getattr(importlib.import_module(f"torchcell.datasets.{organism}"), name)
    root = inspect.signature(cls.__init__).parameters["root"].default
    store = Path(os.environ["DATA_ROOT"]) / root
    if not (store / "processed").is_dir():
        raise FileNotFoundError(f"no built store at {store}; build it under slurm")
    ds = cls(root=str(store))
    n = len(ds)
    step = max(1, n // sample)
    picked = range(0, n, step)
    perturbation_types: Counter[str] = Counter()
    per_record: Counter[int] = Counter()
    scalars: dict[str, list[float]] = {}
    vectors: dict[str, list[int]] = {}
    labels: dict[str, Counter[str]] = {}
    gaps: Counter[str] = Counter()
    environments: Counter[str] = Counter()
    for i in picked:
        experiment = ds[i]["experiment"]
        perturbations = experiment["genotype"].get("perturbations") or []
        per_record[len(perturbations)] += 1
        perturbation_types.update(
            p.get("perturbation_type", "?") for p in perturbations
        )
        environment = experiment["environment"]
        media = (environment.get("media") or {}).get("name", "?")
        environments[
            f"{media} @ {(environment.get('temperature') or {}).get('value')}"
        ] += 1
        for part in (experiment["genotype"], environment, experiment["phenotype"]):
            gaps.update(g["field"] for g in part.get("provenance_gaps") or [])
        for key, value in experiment["phenotype"].items():
            if isinstance(value, bool) or key == "provenance_gaps":
                continue
            if isinstance(value, (int, float)):
                scalars.setdefault(key, []).append(float(value))
            elif isinstance(value, (dict, list)) and value:
                vectors.setdefault(key, []).append(len(value))
            elif isinstance(value, str):
                labels.setdefault(key, Counter())[value] += 1
    first = ds[0]["experiment"]
    lines = [
        f"### `{name}`",
        "",
        f"- **Records:** {n:,} (card read {len(picked):,}, every {step})",
        f"- **References:** {len(ds.experiment_reference_index):,}",
        f"- **Experiment / reference class:** `{ds.experiment_class.__name__}` / "
        f"`{ds.reference_class.__name__}`",
        f"- **Gene set:** {len(ds.gene_set):,} names",
        "- **Record fields:** "
        + ", ".join(f"`{k}`: {shape(v)}" for k, v in first.items()),
        "- **Phenotype fields:** "
        + ", ".join(
            f"`{k}`: {shape(v)}" for k, v in first["phenotype"].items() if v is not None
        ),
        "",
        "| Perturbation type | count in card |",
        "|---|---|",
        *(f"| {k} | {v:,} |" for k, v in perturbation_types.most_common(8)),
        "",
        "Perturbations per record: "
        + ", ".join(f"{k}: {v:,}" for k, v in sorted(per_record.items())[:8]),
        "",
        "| Phenotype value | summary |",
        "|---|---|",
        *(f"| `{k}` | {numeric(v)} |" for k, v in scalars.items()),
        *(
            f"| `{k}` (entries per record) | {numeric([float(x) for x in v])} |"
            for k, v in vectors.items()
        ),
        *(
            f"| `{k}` | "
            + ", ".join(f"{label[:80]}: {c:,}" for label, c in v.most_common(4))
            + " |"
            for k, v in labels.items()
            if len(v) <= 12
        ),
        "",
        "Environments (media @ temperature): "
        + "; ".join(f"{k}: {v:,}" for k, v in environments.most_common(6)),
        "",
        "Typed provenance gaps: "
        + (", ".join(f"`{k}` x{v:,}" for k, v in gaps.most_common(10)) or "none"),
        "",
        "<details><summary>One record, abridged</summary>",
        "",
        "```json",
        json.dumps(abridge(dict(first)), indent=1, default=str),
        "```",
        "",
        "</details>",
    ]
    ds.close_lmdb()
    return "\n".join(lines)


def main() -> None:
    """Print one card per class."""
    parser = argparse.ArgumentParser()
    parser.add_argument("classes", nargs="+")
    parser.add_argument("--organism", default="scerevisiae")
    parser.add_argument("--sample", type=int, default=5000)
    args = parser.parse_args()
    print("\n\n".join(card(c, args.organism, args.sample) for c in args.classes))


if __name__ == "__main__":
    main()
