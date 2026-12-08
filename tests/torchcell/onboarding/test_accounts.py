# tests/torchcell/onboarding/test_accounts.py
# [[tests.torchcell.onboarding.test_accounts]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/onboarding/test_accounts.py
"""Account rotation: spend in order, stop at each cap, re-poll after a reset."""

from pathlib import Path
from typing import Any

import pytest

from torchcell.onboarding.accounts import AccountBudget, AccountPool, usage_of
from torchcell.onboarding.config import PipelineConfig
from torchcell.onboarding.state import StageName

NOW = 1000.0


def info(
    used: float, resets: float = 2000.0, status: str = "allowed"
) -> dict[str, Any]:
    return {
        "status": status,
        "resetsAt": resets,
        "rateLimitType": "seven_day",
        "unifiedWindows": {
            "seven_day": {"utilization": used, "resetsAt": resets, "status": status}
        },
    }


class Polls:
    """A poll that answers from a table and records who was asked."""

    def __init__(self, used: dict[str, float]):
        """Start with each account's usage."""
        self.used = used
        self.calls: list[str] = []

    def __call__(self, name: str) -> dict[str, Any]:
        """Answer for one account."""
        self.calls.append(name)
        return info(self.used[name])


def pool(tmp_path: Path, polls: Polls, clock: list[float]) -> AccountPool:
    """Three accounts; the last capped at half."""
    budgets = [
        AccountBudget(name="A"),
        AccountBudget(name="B"),
        AccountBudget(name="C", max_utilization=0.5),
    ]
    return AccountPool(
        budgets, polls, clock=lambda: clock[0], path=tmp_path / "accounts.json"
    )


def test_the_first_account_below_its_cap_is_picked(tmp_path: Path) -> None:
    polls = Polls({"A": 0.96, "B": 0.10, "C": 0.0})
    assert pool(tmp_path, polls, [NOW]).pick() == "B"
    assert polls.calls == ["A", "B"]


def test_the_last_account_stops_at_its_lower_cap(tmp_path: Path) -> None:
    polls = Polls({"A": 0.95, "B": 0.99, "C": 0.5})
    assert pool(tmp_path, polls, [NOW]).pick() is None


def test_a_session_report_replaces_the_poll(tmp_path: Path) -> None:
    polls = Polls({"A": 0.10, "B": 0.0, "C": 0.0})
    accounts = pool(tmp_path, polls, [NOW])
    assert accounts.pick() == "A"
    accounts.observe("A", info(0.97))
    assert accounts.pick() == "B"
    assert polls.calls == ["A", "B"]
    assert '"A": {"utilization":0.97' in (tmp_path / "accounts.json").read_text()


def test_an_account_is_polled_again_once_its_window_resets(tmp_path: Path) -> None:
    polls = Polls({"A": 0.99, "B": 0.99, "C": 0.99})
    clock = [NOW]
    accounts = pool(tmp_path, polls, clock)
    assert accounts.pick() is None
    assert accounts.pick() is None
    assert polls.calls == ["A", "B", "C"]
    polls.used["A"] = 0.0
    clock[0] = 2001.0
    assert accounts.pick() == "A"


def test_concurrent_sessions_spread_over_the_accounts_under_their_cap(
    tmp_path: Path,
) -> None:
    """One batch fills A, B and C one each before any account takes a second."""
    polls = Polls({"A": 0.10, "B": 0.20, "C": 0.0})
    accounts = pool(tmp_path, polls, [NOW])
    assert [accounts.pick() for _ in range(5)] == ["A", "B", "C", "A", "B"]
    assert accounts.in_flight == {"A": 2, "B": 2, "C": 1}
    accounts.release("B")
    accounts.release("B")
    assert accounts.pick() == "B"
    assert polls.calls == ["A", "B", "C"]


def test_an_account_at_its_cap_takes_no_session_however_idle(tmp_path: Path) -> None:
    polls = Polls({"A": 0.10, "B": 0.99, "C": 0.5})
    accounts = pool(tmp_path, polls, [NOW])
    assert [accounts.pick() for _ in range(3)] == ["A", "A", "A"]
    assert accounts.in_flight == {"A": 3, "B": 0, "C": 0}
    accounts.observe("A", info(0.95))
    assert accounts.pick() is None
    assert accounts.in_flight == {"A": 3, "B": 0, "C": 0}


def test_releasing_an_account_with_nothing_in_flight_is_an_error(
    tmp_path: Path,
) -> None:
    accounts = pool(tmp_path, Polls({"A": 0.0, "B": 0.0, "C": 0.0}), [NOW])
    with pytest.raises(ValueError, match="account A has no session in flight"):
        accounts.release("A")


def test_a_refused_window_counts_as_full() -> None:
    assert usage_of(info(0.2, status="rejected"), NOW).utilization == 1.0


def test_the_fullest_open_window_binds() -> None:
    both = {
        "unifiedWindows": {
            "five_hour": {"utilization": 0.8, "resetsAt": 1500.0, "status": "allowed"},
            "seven_day": {"utilization": 0.3, "resetsAt": 9000.0, "status": "allowed"},
        }
    }
    usage = usage_of(both, NOW)
    assert (usage.utilization, usage.resets_at) == (0.8, 1500.0)
    assert usage_of(both, 1600.0).utilization == 0.3


def test_rotation_needs_the_subscription_credential() -> None:
    with pytest.raises(ValueError, match="needs credential 'subscription'"):
        PipelineConfig(accounts=[AccountBudget(name="A")])


def test_lean_stages_run_only_on_an_api_key() -> None:
    assert PipelineConfig().lean(StageName.loader) is True
    assert PipelineConfig(credential="subscription").lean(StageName.loader) is False
    assert PipelineConfig().lean(StageName.gate) is False
