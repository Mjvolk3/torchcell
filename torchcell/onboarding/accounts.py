# torchcell/onboarding/accounts.py
# [[torchcell.onboarding.accounts]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/onboarding/accounts.py
# Test file: tests/torchcell/onboarding/test_accounts.py
"""Rotate stage sessions over several subscription accounts, each to its budget.

Each account has a cap on how much of its plan the pipeline may use. A session
goes to the first account, in config order, whose last observed usage is below
its cap, so the early accounts are spent before a later one is touched and the
last can be held at, say, half. Usage is the fraction every subscription
session reports about its own plan (``rate_limit_info``); an account that has
not been observed, or whose window has reset since, is polled once with a
one-turn session. When every account is at its cap no session is launched.

Usage is only observed when a session ends, so a long session can carry an
account past its cap; the cap bounds when a session may start, not where it
stops.
"""

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from torchcell.onboarding.state import now, state_root

ACCOUNTS_FILENAME = "accounts.json"


class AccountBudget(BaseModel):
    """One subscription account and the share of its plan the pipeline may use."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Suffix of its CLAUDE_CODE_OAUTH_TOKEN_<NAME>.")
    max_utilization: float = Field(
        default=0.95,
        gt=0,
        le=1,
        description="No session starts on the account at or above this usage.",
    )


class AccountUsage(BaseModel):
    """The last usage an account reported, and when it stops being current."""

    utilization: float
    resets_at: float
    observed_at: str


def usage_of(info: dict[str, Any], at: float) -> AccountUsage:
    """Reduce a session's ``rate_limit_info`` to the binding window.

    The binding window is the fullest one still open at ``at``; a window the
    plan has refused counts as full whatever fraction it reports.
    """
    windows: dict[str, dict[str, Any]] = info.get("unifiedWindows") or {
        info["rateLimitType"]: info
    }
    live = [w for w in windows.values() if float(w["resetsAt"]) > at]
    if not live:
        return AccountUsage(utilization=0.0, resets_at=at, observed_at=now())
    used = [
        1.0 if w["status"] == "rejected" else float(w.get("utilization", 0.0))
        for w in live
    ]
    fullest = max(range(len(live)), key=lambda i: used[i])
    return AccountUsage(
        utilization=used[fullest],
        resets_at=float(live[fullest]["resetsAt"]),
        observed_at=now(),
    )


class AccountPool:
    """Pick the account for the next session and record what sessions report."""

    def __init__(
        self,
        budgets: list[AccountBudget],
        poll: Callable[[str], dict[str, Any]],
        *,
        clock: Callable[[], float] = time.time,
        path: Path | None = None,
    ):
        """``poll`` returns one account's ``rate_limit_info`` from a tiny session."""
        self.budgets = budgets
        self.poll = poll
        self.clock = clock
        self.path = path or state_root() / ACCOUNTS_FILENAME
        self.usage: dict[str, AccountUsage] = {}
        self._lock = threading.Lock()

    def observe(self, name: str, info: dict[str, Any]) -> AccountUsage:
        """Record the usage a session on ``name`` reported; write the snapshot."""
        usage = usage_of(info, self.clock())
        with self._lock:
            self.usage[name] = usage
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                "{\n"
                + ",\n".join(
                    f'  "{n}": {u.model_dump_json()}' for n, u in self.usage.items()
                )
                + "\n}\n"
            )
        return usage

    def current(self, name: str) -> AccountUsage:
        """The account's usage, polled when unseen or when its window has reset."""
        known = self.usage.get(name)
        if known is not None and known.resets_at > self.clock():
            return known
        return self.observe(name, self.poll(name))

    def pick(self) -> str | None:
        """The first account below its cap, or None when all are at their caps."""
        for budget in self.budgets:
            if self.current(budget.name).utilization < budget.max_utilization:
                return budget.name
        return None

    def lines(self) -> list[str]:
        """One printable line per account: usage against its cap."""
        out = []
        for budget in self.budgets:
            usage = self.current(budget.name)
            state = (
                "available"
                if usage.utilization < budget.max_utilization
                else "at budget"
            )
            out.append(
                f"{budget.name:<18} used {usage.utilization:6.1%} of cap "
                f"{budget.max_utilization:4.0%}  {state}"
            )
        return out
