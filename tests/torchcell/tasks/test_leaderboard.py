# tests/torchcell/tasks/test_leaderboard.py
# [[tests.torchcell.tasks.test_leaderboard]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/tasks/test_leaderboard.py
"""``torchcell.tasks.leaderboard`` against a hand-built service answer, no network."""

from __future__ import annotations

from typing import Any

import pytest

from torchcell.tasks import leaderboard, leaderboard_tasks
from torchcell.tasks.leaderboard import DEFAULT_URL, URL_VAR

BASE = "https://bench.example/api/v1"
TASKS = [
    {
        "key": "toy-growth",
        "title": "Toy growth",
        "organism": "Escherichia coli",
        "boards": [
            {"slug": "toy-growth-random-s0", "split_name": "random_s0"},
            {"slug": "toy-growth-seqid30-s0", "split_name": "seqid30_s0"},
        ],
    },
    {
        "key": "toy-single",
        "title": "Toy single",
        "organism": "Saccharomyces cerevisiae",
        "boards": [{"slug": "toy-single", "split_name": None}],
    },
]


def _scores(n: int, a: float, b: float) -> dict[str, Any]:
    return {
        "n_records": n,
        "macro": {"spearman": (a + b) / 2, "rmse": 1.0},
        "per_target": {
            "length": {"spearman": a, "rmse": 0.5},
            "width": {"spearman": b, "rmse": 1.5},
        },
    }


def _row(method: str, val: dict[str, Any], test: dict[str, Any]) -> dict[str, Any]:
    return {
        "submission_id": f"id-{method}",
        "user_id": "u1",
        "display_name": "Alice",
        "affiliation": None,
        "method_name": method,
        "model_family": "ridge",
        "encoding": "one-hot",
        "code_url": None,
        "data_scope": "split_only",
        "status": "provisional",
        "submitted_at": "2026-12-01T00:00:00Z",
        "is_baseline": method == "baseline",
        "val": val,
        "test": test,
        "flags": [],
    }


BOARDS = {
    "toy-growth-random-s0": [
        _row("best", _scores(10, 0.6, 0.4), _scores(12, 0.5, 0.3)),
        _row("baseline", _scores(10, 0.2, 0.0), _scores(12, 0.1, 0.1)),
    ],
    "toy-growth-seqid30-s0": [
        _row("baseline", _scores(8, 0.1, 0.1), _scores(9, 0.0, 0.2))
    ],
}


class Service:
    """Answers the two public routes from the tables above and records every URL."""

    def __init__(self, page_size: int = 100) -> None:
        """``page_size`` is how many tasks one search page returns."""
        self.urls: list[str] = []
        self.page_size = page_size

    def __call__(self, url: str) -> Any:
        """The JSON the service would return for ``url``."""
        self.urls.append(url)
        path, _, query = url.removeprefix(BASE).partition("?")
        if path == "/tasks/search":
            offset = int(query.split("offset=")[1])
            page = TASKS[offset : offset + self.page_size]
            return {"total": len(TASKS), "results": page}
        return BOARDS[path.removeprefix("/leaderboard/")]


def test_leaderboard_tasks_lists_one_row_per_board_across_pages() -> None:
    service = Service(page_size=1)
    boards = leaderboard_tasks(BASE, fetch=service)
    assert boards.to_dict("records") == [
        {
            "task": "toy-growth",
            "title": "Toy growth",
            "organism": "Escherichia coli",
            "split": "random_s0",
            "slug": "toy-growth-random-s0",
        },
        {
            "task": "toy-growth",
            "title": "Toy growth",
            "organism": "Escherichia coli",
            "split": "seqid30_s0",
            "slug": "toy-growth-seqid30-s0",
        },
        {
            "task": "toy-single",
            "title": "Toy single",
            "organism": "Saccharomyces cerevisiae",
            "split": None,
            "slug": "toy-single",
        },
    ]
    assert service.urls == [
        f"{BASE}/tasks/search?limit=100&offset=0",
        f"{BASE}/tasks/search?limit=100&offset=1",
    ]


def test_one_split_gives_macro_scores_in_service_order() -> None:
    service = Service()
    board = leaderboard("toy-growth", "random_s0", url=BASE + "/", fetch=service)
    assert service.urls[-1] == (
        f"{BASE}/leaderboard/toy-growth-random-s0?verified_only=false"
    )
    assert board["rank"].tolist() == [1, 2]
    assert board["method"].tolist() == ["best", "baseline"]
    assert board["is_baseline"].tolist() == [False, True]
    assert board["task"].tolist() == ["toy-growth", "toy-growth"]
    assert board["split"].tolist() == ["random_s0", "random_s0"]
    assert board["n_val"].tolist() == [10, 10]
    assert board["n_test"].tolist() == [12, 12]
    assert board["val_spearman"].tolist() == [0.5, 0.1]
    assert board["test_spearman"].tolist() == [0.4, 0.1]
    assert board["test_rmse"].tolist() == [1.0, 1.0]


def test_one_target_and_verified_only() -> None:
    service = Service()
    board = leaderboard(
        "toy-growth",
        "random_s0",
        target="width",
        verified_only=True,
        url=BASE,
        fetch=service,
    )
    assert service.urls[-1].endswith("?verified_only=true")
    assert board["val_spearman"].tolist() == [0.4, 0.0]
    assert board["test_spearman"].tolist() == [0.3, 0.1]
    assert board["test_rmse"].tolist() == [1.5, 1.5]


def test_no_split_returns_every_board_of_the_task() -> None:
    board = leaderboard("toy-growth", url=BASE, fetch=Service())
    assert board["split"].tolist() == ["random_s0", "random_s0", "seqid30_s0"]
    assert board["rank"].tolist() == [1, 2, 1]
    assert board["n_test"].tolist() == [12, 12, 9]


def test_unknown_task_and_split_name_what_exists() -> None:
    with pytest.raises(KeyError, match="the service has: toy-growth, toy-single"):
        leaderboard("nope", url=BASE, fetch=Service())
    with pytest.raises(KeyError, match="it has: random_s0, seqid30_s0"):
        leaderboard("toy-growth", "position_s0", url=BASE, fetch=Service())


def test_service_address_comes_from_the_environment_then_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []

    def fetch(url: str) -> Any:
        seen.append(url)
        return {"total": 0, "results": []}

    monkeypatch.setenv(URL_VAR, "https://other.example/api/v1/")
    from_env = leaderboard_tasks(fetch=fetch)
    monkeypatch.delenv(URL_VAR)
    from_default = leaderboard_tasks(fetch=fetch)
    assert from_env.empty and from_default.empty
    assert list(from_env.columns) == ["task", "title", "organism", "split", "slug"]
    assert seen == [
        "https://other.example/api/v1/tasks/search?limit=100&offset=0",
        f"{DEFAULT_URL}/tasks/search?limit=100&offset=0",
    ]
