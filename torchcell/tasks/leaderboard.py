# torchcell/tasks/leaderboard.py
# [[torchcell.tasks.leaderboard]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/tasks/leaderboard.py
# Test file: tests/torchcell/tasks/test_leaderboard.py

"""Read the public benchmark leaderboard for a task, as a table.

Reading needs no account and does not count against the submission quota, so the
scores already on a board can be compared against during local model development::

    from torchcell.tasks import leaderboard

    board = leaderboard("ecoli-growth-rate-campos2018", split="random_s0")
    board[["rank", "method", "val_spearman", "test_spearman"]].head()

    every_split = leaderboard("ecoli-growth-rate-campos2018")  # one block per split

A board is one task on one split. The service is asked which boards a task has, so a
split that has no board is refused with the list of those that do. The service address
is ``TC_BENCH_URL`` when that variable is set and :data:`DEFAULT_URL` otherwise.
"""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Any

import pandas as pd

DEFAULT_URL = "https://torchcell-database.ncsa.illinois.edu/staging/api/v1"
URL_VAR = "TC_BENCH_URL"
MACRO = "macro"
TIMEOUT_SECONDS = 60.0
PAGE_SIZE = 100

Fetch = Callable[[str], Any]

_FIELDS = {
    "method": "method_name",
    "user": "display_name",
    "affiliation": "affiliation",
    "encoding": "encoding",
    "model_family": "model_family",
    "data_scope": "data_scope",
    "status": "status",
    "is_baseline": "is_baseline",
    "flags": "flags",
    "submitted_at": "submitted_at",
    "code_url": "code_url",
    "submission_id": "submission_id",
}


def _fetch_json(url: str) -> Any:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        return json.load(response)


def _base(url: str | None) -> str:
    return (url or os.environ.get(URL_VAR) or DEFAULT_URL).rstrip("/")


def leaderboard_tasks(
    url: str | None = None, *, fetch: Fetch = _fetch_json
) -> pd.DataFrame:
    """Every board the service holds: one row per task and split.

    Columns: ``task``, ``title``, ``organism``, ``split`` (``None`` for a task with a
    single unnamed split) and ``slug``, the board's name on the service.
    """
    base = _base(url)
    rows: list[dict[str, Any]] = []
    offset = 0
    while True:
        page = fetch(f"{base}/tasks/search?limit={PAGE_SIZE}&offset={offset}")
        for task in page["results"]:
            rows.extend(
                {
                    "task": task["key"],
                    "title": task["title"],
                    "organism": task["organism"],
                    "split": board["split_name"],
                    "slug": board["slug"],
                }
                for board in task["boards"]
            )
        offset += len(page["results"])
        if not page["results"] or offset >= page["total"]:
            break
    return pd.DataFrame(rows, columns=["task", "title", "organism", "split", "slug"])


def _rows(board: list[dict[str, Any]], target: str) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for position, row in enumerate(board, start=1):
        record: dict[str, Any] = {"rank": position}
        record.update({name: row[field] for name, field in _FIELDS.items()})
        for part in ("val", "test"):
            scores = row[part]
            metrics = (
                scores["macro"] if target == MACRO else scores["per_target"][target]
            )
            record[f"n_{part}"] = scores["n_records"]
            record.update({f"{part}_{name}": value for name, value in metrics.items()})
        records.append(record)
    return pd.DataFrame(records)


def leaderboard(
    task: str,
    split: str | None = None,
    *,
    target: str = MACRO,
    verified_only: bool = False,
    url: str | None = None,
    fetch: Fetch = _fetch_json,
) -> pd.DataFrame:
    """The scored submissions on a task's boards, best first, one row per submission.

    ``split`` names one board (``"random_s0"``); ``None`` returns every board of the
    task, one block per split. ``rank`` is the service's order within a board: best
    test score on the board's primary metric first. Each metric is a ``val_<metric>``
    and a ``test_<metric>`` column, the macro average over targets unless ``target``
    names one target. ``verified_only`` keeps reproduced submissions only.
    """
    boards = leaderboard_tasks(url, fetch=fetch)
    mine = boards[boards["task"] == task]
    if mine.empty:
        known = ", ".join(sorted(boards["task"].unique()))
        raise KeyError(f"no leaderboard for task {task!r}; the service has: {known}")
    if split is not None:
        chosen = mine[mine["split"] == split]
        if chosen.empty:
            known = ", ".join(str(s) for s in mine["split"])
            raise KeyError(
                f"task {task!r} has no board for split {split!r}; it has: {known}"
            )
        mine = chosen
    base = _base(url)
    query = urllib.parse.urlencode({"verified_only": str(verified_only).lower()})
    blocks: list[pd.DataFrame] = []
    names: list[Any] = mine["split"].tolist()
    slugs: list[Any] = mine["slug"].tolist()
    for name, raw in zip(names, slugs, strict=True):
        slug = urllib.parse.quote(str(raw), safe="")
        block = _rows(fetch(f"{base}/leaderboard/{slug}?{query}"), target)
        block.insert(0, "split", name)
        block.insert(0, "task", task)
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)
