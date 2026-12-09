#!/usr/bin/env python
# scripts/zotero_resolve_duplicate.py
# [[scripts.zotero_resolve_duplicate]]
# https://github.com/Mjvolk3/torchcell/tree/main/scripts/zotero_resolve_duplicate.py

r"""Delete one group-library item, and only when it duplicates a surviving one.

Command-line wrapper for :mod:`torchcell.literature.zotero_dedupe`, which holds the
policy, the guardrail and the deletion record. This is the ONE case in which an agent
may delete from Zotero (owner, 2026-12-08): disambiguation work, where two items hold
the same paper and the pipeline needs a single citation key. It refuses anything else,
and every refusal names the fact that failed.

Dry by default: it prints the proof and writes nothing until ``--yes`` is passed.

Usage, from the repo root::

    # prove it, change nothing
    python scripts/zotero_resolve_duplicate.py --delete PV2VKRNG --keep 5BE43M35 \
        --requested-by "owner, 2026-12-08"

    # carry it out
    python scripts/zotero_resolve_duplicate.py --delete PV2VKRNG --keep 5BE43M35 \
        --requested-by "owner, 2026-12-08" --yes

Exit 0 deleted (or would delete), 2 refused.
"""

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")

from torchcell.literature.zotero import ZoteroLibrary  # noqa: E402
from torchcell.literature.zotero_dedupe import (  # noqa: E402
    RefusedError,
    delete_duplicate,
    plan_deletion,
)


def main() -> int:
    """Prove the duplicate, print it, and delete only with ``--yes``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delete", required=True, help="the item key to delete")
    parser.add_argument("--keep", required=True, help="the item key that survives")
    parser.add_argument(
        "--requested-by",
        required=True,
        help="who asked for it and when, recorded in the deletion record",
    )
    parser.add_argument(
        "--yes", action="store_true", help="carry out the deletion (default: dry)"
    )
    args = parser.parse_args()

    lib = ZoteroLibrary.from_env()
    try:
        plan = plan_deletion(lib, args.delete, args.keep)
    except RefusedError as refusal:
        print(f"refused: {refusal}")
        return 2

    print(f"delete  {plan.delete.key}  {plan.delete.title}")
    print(f"        DOI {plan.delete.doi}")
    print(f"        PDFs {plan.delete.pdf_names or ['none']}")
    print(f"        collections {plan.delete.collections or ['none']}")
    print(f"keep    {plan.keep.key}  {plan.keep.title}")
    print(f"        DOI {plan.keep.doi}")
    print(f"        PDFs {plan.keep.pdf_names or ['none']}")
    print(f"        collections {plan.keep.collections or ['none']}")
    print(f"reason  {plan.reason}")

    if not args.yes:
        print("\ndry: nothing deleted; pass --yes to carry it out")
        return 0

    record = delete_duplicate(lib, plan, args.requested_by)
    print(f"\ndeleted {plan.delete.key}; record written to {record}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
