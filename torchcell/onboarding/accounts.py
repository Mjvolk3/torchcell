# torchcell/onboarding/accounts.py
# [[torchcell.onboarding.accounts]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/onboarding/accounts.py
# Test file: tests/torchcell/onboarding/test_accounts.py
"""Rotate stage sessions over several subscription accounts, each to its budget.

Each account has a cap on how much of its plan the pipeline may use. A session
goes to an account whose last observed usage is below its cap: among those, the
one with the fewest of this pool's sessions in flight, and on a tie the first in
config order. One batch therefore spreads its concurrent sessions over every
account with room, and an account that reaches its cap (the last can be held at,
say, half) takes no new session. Usage is the fraction every subscription session
reports about its own plan (``rate_limit_info``); an account that has not been
observed, or whose window has reset since, is polled once with a one-turn
session. When every account is at its cap no session is launched.

:meth:`AccountPool.pick` counts the session it hands out as in flight until
:meth:`AccountPool.release` is called for it, so the caller releases the account
when the session ends, whatever way it ends.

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
        self.in_flight: dict[str, int] = {b.name: 0 for b in budgets}
        self._lock = threading.Lock()
        # Held across a whole pick, so two workers never both see an account idle.
        self._pick_lock = threading.Lock()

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
        """The account for the next session, counted in flight; None when all are capped.

        Accounts are tried by fewest sessions in flight, then config order, and the
        first below its cap is taken; an account is polled only when it is tried.
        """
        with self._pick_lock:
            order = sorted(
                range(len(self.budgets)),
                key=lambda i: (self.in_flight[self.budgets[i].name], i),
            )
            for i in order:
                budget = self.budgets[i]
                if self.current(budget.name).utilization < budget.max_utilization:
                    self.in_flight[budget.name] += 1
                    return budget.name
            return None

    def release(self, name: str) -> None:
        """A session :meth:`pick` handed out on ``name`` has ended."""
        with self._pick_lock:
            if self.in_flight[name] == 0:
                raise ValueError(f"account {name} has no session in flight to release")
            self.in_flight[name] -= 1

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
