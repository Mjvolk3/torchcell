# torchcell/onboarding/schema_digest.py
# [[torchcell.onboarding.schema_digest]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/onboarding/schema_digest.py
# Test file: tests/torchcell/onboarding/test_schema_digest.py
"""The schema changes that open dataset pull requests already make.

Each pipeline session works in its own worktree cut from ``origin/main`` and sees
no other branch, so two sessions solved the same schema problem twice: Xiao 2014
asked the owner for ``ReleasedKind.rnai_knockdown`` while Crook 2016's open pull
request (#1309) was adding it (investigation of 2026-12-07). This module reads the
schema-change records (``database/schema_changes/*.json``) of every open dataset
pull request once per batch, and :func:`digest` renders them as one short line per
symbol for the loader prompt.
"""

import json
import re
from typing import get_args

from pydantic import BaseModel, ConfigDict

from torchcell.onboarding.issues import Gh, gh
from torchcell.onboarding.state import Candidate

SCHEMA_PATH = "torchcell/datamodels/schema.py"
RECORD_PATH = re.compile(r"^database/schema_changes/\d{4}-\d{2}-\d{2}-[^/]+\.json$")
#: Names a reason quotes after "added", e.g. "added member/const 'rnai_knockdown'".
ADDED_NAME = re.compile(r"^added [^']*'([^']+)'")
DATASET_BRANCH = re.compile(
    r"^feat/(?:"
    + "|".join(get_args(Candidate.model_fields["organism"].annotation))
    + r")-"
)


class OpenSymbol(BaseModel):
    """One symbol a record changes: its name, the record's kinds, the names it adds."""

    model_config = ConfigDict(extra="ignore")

    symbol: str
    status: str
    kinds: list[str]
    reasons: list[str]

    def added_names(self) -> list[str]:
        """Members, fields or constants the reasons say were added."""
        found = (ADDED_NAME.match(r) for r in self.reasons)
        return [m.group(1) for m in found if m]


class OpenRecord(BaseModel):
    """The part of a schema-change record the digest needs, read from an open PR.

    Only these fields are read: an open branch can carry a record written under an
    older ``SchemaChangeRecord``, which the current model would refuse.
    """

    model_config = ConfigDict(extra="ignore")

    pr: int
    branch: str
    slug: str
    symbols: list[OpenSymbol]


class OpenSchema(BaseModel):
    """``schema.py`` at the head of one open dataset pull request that changes it."""

    pr: int
    branch: str
    text: str


def open_schema_texts(run_gh: Gh = gh) -> list[OpenSchema]:
    """``schema.py`` of every open dataset pull request that changes it, by PR number.

    The definitions behind the digest: the schema grounding comparison
    (:mod:`torchcell.onboarding.schema_grounding`) parses each text and ranks what it
    adds to main beside main's own symbols. A pull request is read whether or not it
    carries a schema-change record, since a new symbol no served closure holds needs
    none.
    """
    prs = json.loads(
        run_gh(
            [
                "pr", "list", "--state", "open", "--base", "main", "--limit", "500",
                "--json", "number,headRefName",
            ]
        )
    )  # fmt: skip
    found = []
    for pr in sorted(prs, key=lambda p: int(p["number"])):
        branch = str(pr["headRefName"])
        if not DATASET_BRANCH.match(branch):
            continue
        names = run_gh(["pr", "diff", str(pr["number"]), "--name-only"]).split()
        if SCHEMA_PATH not in names:
            continue
        text = run_gh(
            [
                "api", "-H", "Accept: application/vnd.github.raw+json",
                f"repos/{{owner}}/{{repo}}/contents/{SCHEMA_PATH}?ref={branch}",
            ]
        )  # fmt: skip
        found.append(OpenSchema(pr=int(pr["number"]), branch=branch, text=text))
    return found


def open_schema_records(run_gh: Gh = gh) -> list[OpenRecord]:
    """Schema-change records added by every open dataset pull request, by PR number."""
    prs = json.loads(
        run_gh(
            [
                "pr", "list", "--state", "open", "--base", "main", "--limit", "500",
                "--json", "number,headRefName",
            ]
        )
    )  # fmt: skip
    records = []
    for pr in sorted(prs, key=lambda p: int(p["number"])):
        branch = str(pr["headRefName"])
        if not DATASET_BRANCH.match(branch):
            continue
        names = run_gh(["pr", "diff", str(pr["number"]), "--name-only"]).split()
        for path in sorted(n for n in names if RECORD_PATH.match(n)):
            text = run_gh(
                [
                    "api", "-H", "Accept: application/vnd.github.raw+json",
                    f"repos/{{owner}}/{{repo}}/contents/{path}?ref={branch}",
                ]
            )  # fmt: skip
            data = json.loads(text)
            records.append(
                OpenRecord(
                    pr=int(pr["number"]),
                    branch=branch,
                    slug=str(data["slug"]),
                    symbols=data["symbols"],
                )
            )
    return records


def digest(records: list[OpenRecord], *, exclude_branch: str) -> str:
    """One line per symbol: the symbol with what it adds, its kinds, its PR.

    The candidate's own branch is left out. Empty when no other open pull request
    changes the schema.
    """
    lines = []
    for record in records:
        if record.branch == exclude_branch:
            continue
        for s in record.symbols:
            added = s.added_names()
            what = f"{s.symbol} +{', +'.join(added)}" if added else s.symbol
            lines.append(f"- {what} ({', '.join(s.kinds)}): #{record.pr}")
    return "\n".join(lines)
