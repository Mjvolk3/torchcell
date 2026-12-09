# experiments/database/scripts/strain_identity_loader_backgrounds.py
# [[experiments.database.scripts.strain_identity_loader_backgrounds]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/strain_identity_loader_backgrounds
r"""Strain identities of the backgrounds the loaders declare in code, with no store read.

The prototype of the cross-loader collision test. Every module under
``torchcell.datasets`` is imported, and every module-level function annotated to return
a ``StrainBackground`` that takes no required argument is called and hashed with
``torchcell.datamodels.strain_identity.strain_identity``. Functions that need an
argument (a per-screen or per-row background) are listed, not called. The output names
the collisions (one name, several hashes), the alias groups (one fully described hash,
several names), the indistinguishable groups (one hash carrying an unknown, several
names) and the no-edit backgrounds whose name is not their reference strain.

Reads no store and no file under ``$DATA_ROOT``; runs in seconds::

    python experiments/database/scripts/strain_identity_loader_backgrounds.py \\
        --out experiments/database/results/strain_identity_loader_backgrounds.json
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import pkgutil
from collections import defaultdict
from typing import Any

import torchcell.datasets
from torchcell.datamodels.schema import StrainBackground
from torchcell.datamodels.strain_identity import strain_identity


def declared_backgrounds() -> tuple[list[dict[str, Any]], list[str]]:
    """Every zero-argument loader background with its identity, and the ones skipped."""
    found: list[dict[str, Any]] = []
    need_arguments: list[str] = []
    for info in pkgutil.walk_packages(
        torchcell.datasets.__path__, "torchcell.datasets."
    ):
        module = importlib.import_module(info.name)
        for name, function in sorted(vars(module).items()):
            if not inspect.isfunction(function) or function.__module__ != info.name:
                continue
            signature = inspect.signature(function)
            if "StrainBackground" not in str(signature.return_annotation):
                continue
            if any(
                p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
                for p in signature.parameters.values()
            ):
                need_arguments.append(f"{info.name}.{name}")
                continue
            background = function()
            if not isinstance(background, StrainBackground):
                need_arguments.append(f"{info.name}.{name}")
                continue
            identity = strain_identity(background)
            found.append(
                {
                    "function": f"{info.name}.{name}",
                    "name": background.name,
                    "reference_strain": background.reference_strain,
                    "assembly_set": background.assembly_set,
                    "alleles": [a.allele_name for a in background.alleles],
                    "genotype_statement": background.genotype_statement,
                    "sha256": identity.sha256,
                    "site_sha256": identity.site_sha256,
                    "n_edits": identity.n_edits,
                    "unknowns": identity.unknowns,
                }
            )
    return found, need_arguments


def _several(groups: dict[str, set[str]]) -> dict[str, list[str]]:
    return {k: sorted(v) for k, v in sorted(groups.items()) if len(v) > 1}


def main() -> None:
    """Hash the declared backgrounds and write the collision accounting."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    found, need_arguments = declared_backgrounds()
    hashes_of_name: dict[str, set[str]] = defaultdict(set)
    described: dict[str, set[str]] = defaultdict(set)
    with_unknowns: dict[str, set[str]] = defaultdict(set)
    for row in found:
        hashes_of_name[row["name"]].add(row["sha256"])
        (with_unknowns if row["unknowns"] else described)[row["sha256"]].add(
            row["name"]
        )
    no_edit_named_otherwise = sorted(
        row["function"]
        for row in found
        if row["n_edits"] == 0
        and not row["unknowns"]
        and row["name"] != row["reference_strain"]
    )
    result = {
        "summary": {
            "n_backgrounds_hashed": len(found),
            "n_functions_needing_arguments": len(need_arguments),
            "n_distinct_names": len(hashes_of_name),
            "n_distinct_identities": len({row["sha256"] for row in found}),
            "n_fully_described": sum(not row["unknowns"] for row in found),
            "n_collisions": len(_several(hashes_of_name)),
            "n_alias_groups": len(_several(described)),
            "n_indistinguishable_groups": len(_several(with_unknowns)),
            "n_no_edit_named_otherwise": len(no_edit_named_otherwise),
        },
        "collisions": _several(hashes_of_name),
        "alias_groups": _several(described),
        "indistinguishable_groups": _several(with_unknowns),
        "no_edit_named_otherwise": no_edit_named_otherwise,
        "functions_needing_arguments": sorted(need_arguments),
        "backgrounds": sorted(found, key=lambda row: (row["name"], row["function"])),
    }
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=1, ensure_ascii=False)
    print(json.dumps(result["summary"], indent=1))


if __name__ == "__main__":
    main()
