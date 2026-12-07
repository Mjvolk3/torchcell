---
id: vzl3ghg50kgw2verjlrpdr3
title: Registrar
desc: ''
updated: 1796670817299
created: 1796670817299
---

## 2026.12.07 - Bacterial registries

The registrar now writes E. coli and P. putida registrations, not only yeast. Measured
first: Borchert 2023 contrasts (#913, `01ba7c722`), Guzman 2018 (#964), Banerjee 2024,
Potel 2018 (#921) and Hawkins 2020 each edited the same files by hand
(`git show --stat`): the organism's dataset `__init__`, `torchcell/adapters/__init__.py`,
`dataset_adapter_map.py`, the projection test, `tests/torchcell/adapters/_bacterial_adapter_cases.py`,
`tests/torchcell/adapters/test_bacterial_adapters.py`, `kg_bacteria.yaml`, and
`runners.py` with its test when a verification entry was added. Each edit is an
insertion into a container, so the yeast rule (canonical place in a container's sorted
tail; existing elements never move) applies unchanged.

The shapes differ from yeast and are located separately:

- dataset package `__init__`: imports only (no per-slug lists, no `__all__` chain).
- adapters `__init__`: one shared list per organism (`items:ecoli_adapters`,
  `items:pputida_adapters`) instead of a per-slug list and an `__all__` addend.
- adapter map: `map:ecoli` and `map:pputida`, the contiguous runs of the section after
  `# Bacteria`, told apart by the import of each class; `front=False` so nothing is
  placed above the section comment. Delta strips these runs before the imports.
- projection test: `bacterial_served` (`BACTERIAL_DATASETS`) beside `count`.
- bacterial adapter test: the three count chains, one `+ N  # slug` each.
- bacterial adapter cases: adapter and dataset imports (code), `BACTERIAL` `_case`
  entries (model-written, moved to their place).
- `kg_bacteria.yaml`: the `datasets:` list, located from its lines (`Target.python`
  False); never parsed as Python or formatted.

`registry_files(organism)` names the file set; `resolve` reads every organism's files
during a stopped rebase. Tests (`test_registrar.py`) prove for the bacterial files what
the yeast ones prove: every served file is a fixed point, registration only adds lines
and keeps every served entry in order, two registrations commute, a rebased branch
resolves to the registration on main (also through a real conflicted `git rebase`),
model-written cases move and are kept, a served class cannot be registered again, and
the written imports pass isort. Not covered: a new phenotype label constant in the
cases file is not a container, so a rebase that conflicts on one is left unresolved.
