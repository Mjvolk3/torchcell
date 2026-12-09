# experiments/database/scripts/estimated_data_after_onboarding.py
# [[experiments.database.scripts.estimated_data_after_onboarding]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/estimated_data_after_onboarding.py
r"""Estimate what the database holds after the onboarding work in flight completes.

One table, by organism, of datasets and experiment records at five cumulative stages:

1. served now: the newest committed KG release snapshot (``database/releases``);
2. on main and not served: classes in the build's dataset map that the release lacks,
   counted from the dev-store census (``strain_identity_census.json``) or, for a store
   built after the census, from the onboarding pipeline's stored count;
3. finished, pull request open: pipeline runs that passed every stage and have not landed;
4. carried by the pipeline: runs still moving with no manual item;
5. held by a manual action: runs or bacterial rows the manual to-do list holds up.

A record count is MEASURED for stages 1 to 3 (a stored count). For stages 4 and 5 it is
the stored count where a store exists and otherwise the RELEASED count the pipeline
recorded, which is what the source offers and can exceed what a loader stores (Brettner
2024 released 4,928,695 barcodes and stores 963,434 cells). A dataset with no count is
listed in ``n_without_count`` and adds nothing to the record total. Stages 1 and 2 count
dataset classes; stages 3 to 5 count pipeline rows, one per paper, and a paper can yield
several classes. SPELL and LASER are excluded by name.

Run from the repo root::

    python experiments/database/scripts/estimated_data_after_onboarding.py
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Final

from dotenv import load_dotenv
from pydantic import BaseModel

REPO: Final = Path(__file__).resolve().parents[3]
load_dotenv(REPO / ".env")

from torchcell.data.experiment_dataset import ALL_ORGANISMS  # noqa: E402
from torchcell.knowledge_graphs.dataset_adapter_map import (  # noqa: E402
    build_adapter_map,
)
from torchcell.onboarding.state import all_runs  # noqa: E402

RESULTS: Final = REPO / "experiments" / "database" / "results"
CENSUS: Final = RESULTS / "strain_identity_census.json"
TODO_REF: Final = (
    "origin/docs/onboarding-manual-todos:"
    "experiments/database/results/onboarding_manual_todos.json"
)
ORGANISMS: Final = ("scerevisiae", "ecoli", "pputida")
MANUAL_KINDS: Final = frozenset(
    {"download", "file_paper", "strain_ruling", "genome", "decision"}
)
STAGES: Final = (
    "served_now",
    "on_main_not_served",
    "finished_pr_open",
    "carried_by_pipeline",
    "held_by_manual_action",
)


def excluded(name: str) -> bool:
    """SPELL and LASER are left out of the estimate."""
    low = name.lower()
    return "spell" in low or "laser" in low


class Cell(BaseModel):
    """Datasets and records of one organism at one stage."""

    n_datasets: int = 0
    n_records: int = 0
    n_without_count: int = 0
    datasets_without_count: list[str] = []

    def add(self, name: str, records: int | None) -> None:
        """Count one dataset; a missing record count is named, never guessed."""
        self.n_datasets += 1
        if records is None:
            self.n_without_count += 1
            self.datasets_without_count.append(name)
        else:
            self.n_records += records


def newest_release() -> tuple[str, dict[str, dict[str, object]]]:
    """The newest committed release snapshot's name and datasets."""
    paths = sorted(
        p
        for p in (REPO / "database" / "releases").glob("*.json")
        if not p.name.endswith(".closures.json")
    )
    snap = json.loads(paths[-1].read_text())
    return str(snap["release"]), snap["datasets"]


def census_counts() -> dict[str, int]:
    """Experiment records per dataset class in the dev-store census."""
    counts: dict[str, int] = {}
    for store in json.loads(CENSUS.read_text())["stores"]:
        if not store["readable"] or store["slug"].startswith("_"):
            continue
        names = {row["dataset_name"] for row in store["rows"]}
        if len(names) == 1:
            name = names.pop()
            counts[name] = max(counts.get(name, 0), int(store["n_records"]))
    return counts


def pr_states() -> dict[str, str]:
    """Newest pull-request state per head branch."""
    out = subprocess.run(
        [
            "gh",
            "pr",
            "list",
            "--state",
            "all",
            "--limit",
            "2000",
            "--json",
            "number,headRefName,state",
        ],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    states: dict[str, tuple[int, str]] = {}
    for pr in json.loads(out):
        cur = states.get(pr["headRefName"])
        if cur is None or pr["number"] > cur[0]:
            states[pr["headRefName"]] = (pr["number"], pr["state"])
    return {branch: state for branch, (_, state) in states.items()}


def manual_and_dead() -> tuple[set[str], set[str], dict[str, str]]:
    """Slugs the to-do list holds for a person, slugs nothing can load, and organisms."""
    text = subprocess.run(
        ["git", "show", TODO_REF], cwd=REPO, check=True, capture_output=True, text=True
    ).stdout
    todo = json.loads(text)
    landing_only = {g["id"] for g in todo["groups"] if g.get("blocks") == "landing"}
    manual: set[str] = set()
    dead: set[str] = set()
    organism: dict[str, str] = {}
    for e in todo["entries"]:
        organism[e["slug"]] = e["organism"]
        if e["kind"] in MANUAL_KINDS and e.get("group") not in landing_only:
            manual.add(e["slug"])
        if e["kind"] == "nothing_to_do" and not e.get("carried", False):
            dead.add(e["slug"])
    return manual, dead, organism


def main() -> int:
    """Build the table and write it as JSON and Markdown."""
    release, served = newest_release()
    table: dict[str, dict[str, Cell]] = {
        s: {o: Cell() for o in ORGANISMS} for s in STAGES
    }
    for name, d in served.items():
        if not excluded(name):
            table["served_now"][str(d["organism"])].add(name, int(d["n_experiments"]))  # type: ignore[call-overload]

    runs = [r for r in all_runs() if not excluded(r.candidate.row_name)]
    stored_by_class: dict[str, int] = {}
    for r in runs:
        _, stored = r.record_counts()
        classes = r.dataset_classes()
        if stored is not None and len(classes) == 1:
            stored_by_class[classes[0]] = stored

    census = census_counts()
    on_main_classes: set[str] = set()
    for cls in build_adapter_map(include_private=True, organisms=ALL_ORGANISMS):
        name = cls.__name__
        on_main_classes.add(name)
        if name in served or excluded(name):
            continue
        records = census.get(name, stored_by_class.get(name))
        table["on_main_not_served"][cls.organism.value].add(name, records)

    states = pr_states()
    manual, dead, todo_org = manual_and_dead()
    pipeline_slugs: set[str] = set()
    excluded_dead: list[str] = []
    for r in runs:
        slug = r.candidate.slug
        pipeline_slugs.add(slug)
        classes = set(r.dataset_classes())
        if classes and classes <= on_main_classes:
            continue  # already counted as served or on main
        if states.get(r.candidate.branch) == "MERGED":
            continue  # landed; its classes are in the map under other names
        released, stored = r.record_counts()
        org = r.candidate.organism
        if slug in dead:
            excluded_dead.append(slug)
        elif r.next_stage() is None:
            table["finished_pr_open"][org].add(slug, stored)
        elif slug in manual:
            table["held_by_manual_action"][org].add(slug, released)
        else:
            table["carried_by_pipeline"][org].add(slug, stored or released)
    for slug in sorted(manual - pipeline_slugs):
        table["held_by_manual_action"][todo_org[slug]].add(slug, None)

    lines = [
        "| Stage | S. cerevisiae | E. coli | P. putida | Total datasets | "
        "Total records | Datasets with no count |",
        "|---|---|---|---|---|---|---|",
    ]
    cum_d = cum_r = 0
    summary = []
    for s in STAGES:
        cells = table[s]
        d = sum(c.n_datasets for c in cells.values())
        rec = sum(c.n_records for c in cells.values())
        missing = sum(c.n_without_count for c in cells.values())
        cum_d += d
        cum_r += rec
        per = " | ".join(
            f"{cells[o].n_datasets} / {cells[o].n_records:,}" for o in ORGANISMS
        )
        lines.append(f"| {s} | {per} | {d} | {rec:,} | {missing} |")
        summary.append(
            {"stage": s, "cumulative_datasets": cum_d, "cumulative_records": cum_r}
        )
    out = {
        "release": release,
        "excluded": "names containing spell or laser",
        "unit": "datasets / experiment records",
        "table": {
            s: {o: c.model_dump() for o, c in t.items()} for s, t in table.items()
        },
        "cumulative": summary,
        "not_loadable_excluded": sorted(excluded_dead),
        "n_dataset_classes_in_build_map": len(on_main_classes),
    }
    (RESULTS / "estimated_data_after_onboarding.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    md = (
        "\n".join(lines)
        + "\n\n"
        + "\n".join(
            f"- after {x['stage']}: {x['cumulative_datasets']} datasets, "
            f"{x['cumulative_records']:,} records"
            for x in summary
        )
        + "\n"
    )
    (RESULTS / "estimated_data_after_onboarding.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
