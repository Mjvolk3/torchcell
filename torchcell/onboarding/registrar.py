# torchcell/onboarding/registrar.py
# [[torchcell.onboarding.registrar]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/onboarding/registrar.py
# Test file: tests/torchcell/onboarding/test_registrar.py
"""Write and merge the shared registry files a new dataset touches, in code.

Every dataset pull request appends to the same registry files (the package
``__init__`` exports, the adapter map, the verification families, the pin tests), so
two open pull requests conflict whenever one lands. The edits are mechanical: an
entry is added to a dict, a list, an import block or a ``+`` chain. This module
treats each such collection as a keyed container and gives it one canonical
insertion rule, so the result does not depend on the order datasets are registered
in and can be regenerated after a rebase instead of resolved by hand.

The rule: a container's elements keep their order; a new element goes into the
container's sorted tail (the elements after its last descent) at its sorted
position. Elements already present never move, so a served registration is never
rewritten, and two registrations commute because neither moves the tail's start.

Entry points:

- ``registered``: the registry files for a candidate, given the files at its merge
  base and in its worktree. Containers the code owns (exports, adapter map, the
  projection pins) are written from the dataset classes; entries a model wrote in the
  other containers (a verification family entry, a raw pin) are moved to their
  canonical place; the per-family counts in the runner test are re-derived.
- ``resolve``: during a rebase, a conflicted registry file whose change is only
  container insertions (``delta`` decides) is rewritten as the upstream file plus
  those insertions; a file with any other change is left for a person or a model.

A yeast and a bacterial registration write different files (``registry_files``): a
bacterial dataset is exported by import alone, listed in its organism's adapter list
and the map's bacterial section, counted in the three bacterial adapter tests, and
named in ``kg_bacteria.yaml``, the one YAML file, located by its lines.

Every written Python file passes through the repository's formatter (``ruff_format``),
which also joins a short literal the registrar laid out one element per line.

Everything here reads source text with ``ast``; nothing imports the candidate's
code, so the pipeline checkout and a candidate branch cannot disagree about it.
"""

import ast
import re
import subprocess
import sys
import textwrap
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

DATASETS_INIT = "torchcell/datasets/scerevisiae/__init__.py"
ECOLI_INIT = "torchcell/datasets/ecoli/__init__.py"
PPUTIDA_INIT = "torchcell/datasets/pputida/__init__.py"
ADAPTERS_INIT = "torchcell/adapters/__init__.py"
ADAPTER_MAP = "torchcell/knowledge_graphs/dataset_adapter_map.py"
RUNNERS = "torchcell/verification/runners.py"
TEST_RUNNERS = "tests/torchcell/verification/test_runners.py"
TEST_PROJECTION = "tests/torchcell/knowledge_graphs/test_build_time_projection.py"
TEST_RAW_PINS = "tests/torchcell/datasets/scerevisiae/test_raw_pins.py"
TEST_BACTERIAL_ADAPTERS = "tests/torchcell/adapters/test_bacterial_adapters.py"
TEST_BACTERIAL_CASES = "tests/torchcell/adapters/_bacterial_adapter_cases.py"
KG_BACTERIA = "torchcell/knowledge_graphs/conf/kg_bacteria.yaml"

Organism = Literal["scerevisiae", "ecoli", "pputida"]
BACTERIA: tuple[Organism, ...] = ("ecoli", "pputida")

#: Processing order: the runner test's derived counts read the runners file.
REGISTRY_FILES = (
    DATASETS_INIT,
    ADAPTERS_INIT,
    ADAPTER_MAP,
    RUNNERS,
    TEST_RUNNERS,
    TEST_PROJECTION,
    TEST_RAW_PINS,
)
#: The adapter map's yeast entries end where its bacterial section begins.
BACTERIA_SECTION = "# Bacteria"
FAMILY_COMMENT = re.compile(r"#\s*([A-Z0-9_]+_DATASETS)\b")
#: The three tests of ``test_bacterial_adapters.py`` that pin the bacterial class count.
BACTERIAL_COUNT_TESTS = (
    "test_every_registered_bacterial_dataset_is_mapped_to_its_adapter",
    "test_each_adapter_has_its_own_module",
    "test_kg_bacteria_names_exactly_the_registered_bacterial_datasets",
)
YAML_ITEM = re.compile(r"^\s+- (\S+)\s*$")


def package_init(organism: Organism) -> str:
    """The organism's dataset package ``__init__``, which exports every class."""
    return f"torchcell/datasets/{organism}/__init__.py"


def dataset_package(organism: str) -> str:
    """The import path of the organism's dataset package."""
    return f"torchcell.datasets.{organism}"


def registry_files(organism: Organism) -> tuple[str, ...]:
    """The registry files a registration of this organism writes, in processing order.

    A bacterial dataset has no per-slug export lists, no ``__all__`` addend and no
    shared raw-pin test (each bacterial loader pins its raw files in its own tests);
    it is listed in the organism's adapter list, the map's bacterial section, the
    projection test's ``BACTERIAL_DATASETS``, the three bacterial count tests, the
    bacterial adapter cases and the bacterial rehearsal config.
    """
    if organism == "scerevisiae":
        return REGISTRY_FILES
    return (
        package_init(organism),
        ADAPTERS_INIT,
        ADAPTER_MAP,
        RUNNERS,
        TEST_RUNNERS,
        TEST_PROJECTION,
        TEST_BACTERIAL_ADAPTERS,
        TEST_BACTERIAL_CASES,
        KG_BACTERIA,
    )


#: Every registry file of every organism: what ``resolve`` reads in a stopped rebase.
ALL_REGISTRY_FILES: tuple[str, ...] = tuple(
    dict.fromkeys([*REGISTRY_FILES, *(f for o in BACTERIA for f in registry_files(o))])
)


class Element(BaseModel):
    """One entry of a container: its key, its line span and its dedented source."""

    key: str
    start: int
    end: int
    text: str


class Found(BaseModel):
    """A located container: its elements and where a first element would go."""

    elements: list[Element]
    floor: int
    front: bool
    blank: int
    unique: bool = True


class Explode(Exception):
    """A single-line literal must be laid out one element per line first."""

    def __init__(self, node: ast.expr) -> None:
        """Carry the literal to rewrite."""
        super().__init__(ast.dump(node)[:80])
        self.node = node


Locate = Callable[[ast.Module, list[str]], dict[str, Found]]


class Target(BaseModel):
    """A registry file and the containers in it.

    ``python`` is False for a YAML file: its containers are found from its lines alone,
    and it is neither parsed nor formatted.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    file: str
    locate: Locate
    owner: dict[str, Literal["code", "model"]]
    python: bool = True

    def owned(self, container: str) -> Literal["code", "model"]:
        """Who writes a container: ``code`` for generated ones, else ``model``."""
        return self.owner.get(container.split(":")[0], "model")


class Insertion(BaseModel):
    """An element to place: the container it goes into and its dedented source."""

    container: str
    key: str
    text: str


class DatasetEntry(BaseModel):
    """One dataset class with its loader module and its adapter."""

    dataset_class: str
    dataset_module: str
    adapter_class: str
    adapter_module: str


class Registration(BaseModel):
    """What a candidate registers: its slug and its dataset classes, resolved."""

    slug: str
    organism: Organism = "scerevisiae"
    datasets: list[DatasetEntry]


def canonical_index(keys: list[tuple[str, str]], key: tuple[str, str]) -> int:
    """Where a new key goes: its sorted position in the container's sorted tail.

    Keys are ``(key, text)`` pairs, so two elements with one sort key (two bare
    ``+ 1`` addends) still have one order. The tail starts after the last descent
    (``keys[i - 1] > keys[i]``). A key placed at the tail's front is smaller than the
    tail's first key and so smaller than the element before it, which keeps the
    descent where it was: inserting never moves the tail's start, which is why
    insertions commute.
    """
    tail = 0
    for i in range(1, len(keys)):
        if keys[i - 1] > keys[i]:
            tail = i
    return tail + bisect_right(keys[tail:], key)


def _lines_of(node: ast.expr | ast.stmt | ast.alias) -> tuple[int, int]:
    """0-based first and last line of a node."""
    end = node.end_lineno
    assert end is not None
    return node.lineno - 1, end - 1


def _start(lines: list[str], first: int, floor: int) -> int:
    """The element's first line, counting comment lines directly above its code."""
    start = first
    while start - 1 > floor and lines[start - 1].strip().startswith("#"):
        start -= 1
    return start


def _element(lines: list[str], key: str, first: int, last: int, floor: int) -> Element:
    start = _start(lines, first, floor)
    text = textwrap.dedent("\n".join(lines[start : last + 1]))
    return Element(key=key, start=start, end=last, text=text)


def isort_key(name: str) -> str:
    """The order ruff's isort gives import members: case-insensitive."""
    return name.lower()


def _literal_key(node: ast.expr) -> str:
    """A key's sort text: a string constant's value, otherwise its source."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return ast.unparse(node)


def _comment(line: str) -> str:
    """The trailing comment of a line, without its ``#``."""
    return line.split("#", 1)[1].strip() if "#" in line else ""


def bracketed(node: ast.expr, lines: list[str]) -> Found:
    """The elements of a dict, list, set or tuple literal laid out one per line."""
    if isinstance(node, ast.Dict):
        pairs = [
            (_literal_key(k) if k else f"**{ast.unparse(v)}", k or v, v)
            for k, v in zip(node.keys, node.values, strict=True)
        ]
    elif isinstance(node, ast.List | ast.Set | ast.Tuple):
        pairs = [(_literal_key(e), e, e) for e in node.elts]
    else:
        raise TypeError(f"not a literal collection: {type(node).__name__}")
    open_line, close_line = _lines_of(node)
    if open_line == close_line:
        raise Explode(node)
    floor = open_line
    elements = []
    firsts = [_lines_of(first_node)[0] for _, first_node, _ in pairs] + [close_line]
    for i, (key, _, last_node) in enumerate(pairs):
        first, last = firsts[i], _lines_of(last_node)[1]
        if first <= floor or last >= close_line:
            raise ValueError(f"line {first + 1}: elements must sit on their own lines")
        # A parenthesized value closes on a later line than its node: ``),``.
        while (
            last + 1 < firsts[i + 1]
            and lines[last + 1].strip()
            and not lines[last + 1].strip().startswith("#")
        ):
            last += 1
        elements.append(_element(lines, key, first, last, floor))
        floor = last
    return Found(elements=elements, floor=open_line, front=True, blank=0)


def chain(node: ast.expr, lines: list[str], by: Literal["value", "comment"]) -> Found:
    """The operands of an ``a + b + c`` chain, one per line, keyed by name or comment."""
    operands: list[ast.expr] = []
    while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        operands.insert(0, node.right)
        node = node.left
    operands.insert(0, node)
    elements, floor = [], _lines_of(operands[0])[0] - 1
    for operand in operands:
        first, last = _lines_of(operand)
        if first <= floor:
            raise ValueError(f"line {first + 1}: operands must sit on their own lines")
        key = ast.unparse(operand) if by == "value" else _comment(lines[last])
        elements.append(_element(lines, key, first, last, floor))
        floor = last
    return Found(
        elements=elements,
        floor=elements[0].start - 1,
        front=False,
        blank=0,
        unique=by == "value",
    )


def statements(
    module: ast.Module,
    lines: list[str],
    keep: Callable[[ast.stmt], str | None],
    blank: int,
) -> Found:
    """Top-level statements ``keep`` names a key for, as one container."""
    elements, previous_end = [], -1
    for stmt in module.body:
        first, last = _lines_of(stmt)
        key = keep(stmt)
        if key is not None:
            elements.append(_element(lines, key, first, last, previous_end))
        previous_end = last
    floor = elements[0].start - 1 if elements else len(lines) - 1
    return Found(elements=elements, floor=floor, front=True, blank=blank)


def import_names(node: ast.ImportFrom, lines: list[str]) -> Found:
    """The names of a parenthesized ``from x import (a, b)``, one per line."""
    open_line, close_line = _lines_of(node)
    if open_line == close_line:
        raise ValueError(f"line {open_line + 1}: the import must be parenthesized")
    elements, floor = [], open_line
    for alias in node.names:
        first, last = _lines_of(alias)
        elements.append(_element(lines, isort_key(alias.name), first, last, floor))
        floor = last
    return Found(elements=elements, floor=open_line, front=True, blank=0)


def _assigned(stmt: ast.stmt) -> tuple[str, ast.expr] | None:
    """A simple top-level or function-level assignment's name and value."""
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
        target, value = stmt.targets[0], stmt.value
    elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
        target, value = stmt.target, stmt.value
    else:
        return None
    return (target.id, value) if isinstance(target, ast.Name) else None


def _top(module: ast.Module, name: str) -> ast.expr:
    for stmt in module.body:
        found = _assigned(stmt)
        if found and found[0] == name:
            return found[1]
    raise KeyError(f"no top-level assignment to {name}")


def _function(module: ast.Module, name: str) -> ast.FunctionDef:
    for stmt in module.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == name:
            return stmt
    raise KeyError(f"no function {name}")


def _asserted(func: ast.FunctionDef) -> list[ast.Compare]:
    """Every ``assert a == b`` comparison directly in a function's body."""
    return [
        s.test
        for s in func.body
        if isinstance(s, ast.Assert)
        and isinstance(s.test, ast.Compare)
        and len(s.test.ops) == 1
        and isinstance(s.test.ops[0], ast.Eq)
    ]


def _relative_import(stmt: ast.stmt) -> str | None:
    if isinstance(stmt, ast.ImportFrom) and stmt.level == 1 and stmt.module:
        return isort_key(f"{stmt.module} {stmt.names[0].name}")
    return None


def _named_list(suffix: str) -> Callable[[ast.stmt], str | None]:
    def keep(stmt: ast.stmt) -> str | None:
        found = _assigned(stmt)
        if found and found[0].endswith(suffix) and found[0] != "__all__":
            return found[0]
        return None

    return keep


def _until(found: Found, key: str | None) -> Found:
    """The container cut before the element with ``key`` (a section boundary)."""
    keys = [e.key for e in found.elements]
    if key is None or key not in keys:
        return found
    return found.model_copy(update={"elements": found.elements[: keys.index(key)]})


def _package_init(suffix: str, stop: str | None = None) -> Locate:
    """Exports: the import lines, each named list and its items, the ``__all__`` sum.

    The items of an existing list come first: ``delta`` strips containers in order,
    and an item added to a list must be gone before the list statement is compared.
    ``stop`` names the first list of a section new lists stay above (the bacterial
    adapters).
    """
    keep = _named_list(suffix)

    def locate(module: ast.Module, lines: list[str]) -> dict[str, Found]:
        items = {}
        for stmt in module.body:
            name = keep(stmt)
            found = _assigned(stmt)
            if name and found and isinstance(found[1], ast.List):
                items[f"items:{name}"] = bracketed(found[1], lines)
        return {
            **items,
            "imports": statements(module, lines, _relative_import, blank=0),
            "lists": _until(statements(module, lines, keep, blank=1), stop),
            "__all__": _until(chain(_top(module, "__all__"), lines, "value"), stop),
        }

    return locate


def _dataset_import(organism: str) -> Callable[[ast.stmt], str | None]:
    """Keep ``from torchcell.datasets.<organism>.<module> import ...``, keyed by module."""
    prefix = dataset_package(organism) + "."

    def keep(stmt: ast.stmt) -> str | None:
        if (
            isinstance(stmt, ast.ImportFrom)
            and stmt.level == 0
            and (stmt.module or "").startswith(prefix)
        ):
            return stmt.module
        return None

    return keep


def _imported_classes(module: ast.Module, organism: str) -> set[str]:
    """Names imported from the organism's dataset modules."""
    keep = _dataset_import(organism)
    return {
        alias.asname or alias.name
        for stmt in module.body
        if isinstance(stmt, ast.ImportFrom) and keep(stmt)
        for alias in stmt.names
    }


def _adapter_import(module: ast.Module) -> ast.ImportFrom:
    return next(
        s
        for s in module.body
        if isinstance(s, ast.ImportFrom) and s.module == "torchcell.adapters"
    )


def _organism_run(
    found: Found, section: list[Element], classes: set[str], organism: str
) -> Found:
    """The organism's entries of the map's bacterial section, which must be contiguous.

    The section holds E. coli, then P. putida. A first element is never placed in
    front of a run (``front=False``): the first E. coli entry carries the section's
    comment, and an entry above it would read as a yeast one.
    """
    at = [i for i, e in enumerate(section) if e.key in classes]
    if at and at != list(range(at[0], at[-1] + 1)):
        raise ValueError(
            f"the {organism} entries of the map's bacterial section are not contiguous"
        )
    run = [section[i] for i in at]
    last = section[-1].end if section else found.elements[-1].end
    floor = run[0].start - 1 if run else last
    return Found(elements=run, floor=floor, front=False, blank=0)


def _locate_map(module: ast.Module, lines: list[str]) -> dict[str, Found]:
    found = bracketed(_top(module, "dataset_adapter_map"), lines)
    yeast = []
    for element in found.elements:
        if any(
            lines[i].strip().startswith(BACTERIA_SECTION)
            for i in range(element.start, element.end + 1)
        ):
            break
        yeast.append(element)
    section = found.elements[len(yeast) :]
    out = {
        "adapter_names": import_names(_adapter_import(module), lines),
        "dataset_imports": statements(
            module, lines, _dataset_import("scerevisiae"), blank=0
        ),
        "map": found.model_copy(update={"elements": yeast}),
    }
    # A bacterial map entry is placed by the import of its class, so ``delta`` must
    # strip the entries before the imports: the runs come first.
    for organism in BACTERIA:
        out[f"map:{organism}"] = _organism_run(
            found, section, _imported_classes(module, organism), organism
        )
    for organism in BACTERIA:
        out[f"dataset_imports:{organism}"] = statements(
            module, lines, _dataset_import(organism), blank=0
        )
    return out


def _locate_bacterial_package(module: ast.Module, lines: list[str]) -> dict[str, Found]:
    """A bacterial dataset package exports by import alone: no lists, no ``__all__``."""
    return {"imports": statements(module, lines, _relative_import, blank=0)}


def _count_chain(func: ast.FunctionDef) -> ast.expr:
    """The ``+`` chain that ends the function's one ``a == b [== ...] == chain``."""
    chains = [
        s.test.comparators[-1]
        for s in func.body
        if isinstance(s, ast.Assert)
        and isinstance(s.test, ast.Compare)
        and all(isinstance(op, ast.Eq) for op in s.test.ops)
        and isinstance(s.test.comparators[-1], ast.BinOp)
        and isinstance(s.test.comparators[-1].op, ast.Add)
    ]
    if len(chains) != 1:
        raise KeyError(f"{func.name}: {len(chains)} count chains, not one")
    return chains[0]


def _locate_bacterial_counts(module: ast.Module, lines: list[str]) -> dict[str, Found]:
    return {
        f"count:{name}": chain(_count_chain(_function(module, name)), lines, "comment")
        for name in BACTERIAL_COUNT_TESTS
    }


def _locate_bacterial_cases(module: ast.Module, lines: list[str]) -> dict[str, Found]:
    out = {"adapter_names": import_names(_adapter_import(module), lines)}
    for organism in BACTERIA:
        out[f"dataset_imports:{organism}"] = statements(
            module, lines, _dataset_import(organism), blank=0
        )
    out["cases"] = bracketed(_top(module, "BACTERIAL"), lines)
    return out


def _locate_kg_datasets(module: ast.Module, lines: list[str]) -> dict[str, Found]:
    """The ``datasets:`` list of a YAML config, one ``  - Name`` item per line."""
    head = lines.index("datasets:")
    elements = []
    row = head + 1
    while row < len(lines) and (item := YAML_ITEM.match(lines[row])):
        elements.append(
            Element(key=item.group(1), start=row, end=row, text=lines[row].strip())
        )
        row += 1
    return {"datasets": Found(elements=elements, floor=head, front=True, blank=0)}


def _locate_runners(module: ast.Module, lines: list[str]) -> dict[str, Found]:
    out = {}
    for stmt in module.body:
        found = _assigned(stmt)
        if found and found[0].endswith("_DATASETS") and isinstance(found[1], ast.Dict):
            out[f"family:{found[0]}"] = bracketed(found[1], lines)
    return out


def _oracle_family(compare: ast.Compare) -> str | None:
    """``X`` for ``_oracles(runners.X) == {...}``."""
    left = compare.left
    if (
        isinstance(left, ast.Call)
        and isinstance(left.func, ast.Name)
        and left.func.id == "_oracles"
        and isinstance(left.args[0], ast.Attribute)
        and isinstance(compare.comparators[0], ast.Dict)
    ):
        return left.args[0].attr
    return None


def _roots_chain(module: ast.Module) -> ast.expr:
    func = _function(
        module, "test_every_registry_root_is_the_dev_tree_path_of_its_own_name"
    )
    for compare in _asserted(func):
        if ast.unparse(compare.left) == "len(roots)":
            return compare.comparators[0]
    raise KeyError("no len(roots) assertion")


def _locate_test_runners(module: ast.Module, lines: list[str]) -> dict[str, Found]:
    func = _function(module, "test_registry_count_oracles_and_flags_are_pinned")
    out = {}
    for compare in _asserted(func):
        family = _oracle_family(compare)
        pinned = compare.comparators[0]
        if family:
            out[f"oracles:{family}"] = bracketed(pinned, lines)
        elif isinstance(pinned, ast.Dict | ast.Set):
            out[f"pin:{ast.unparse(compare.left)}"] = bracketed(pinned, lines)
    out["roots"] = chain(_roots_chain(module), lines, "comment")
    return out


def history(lines: list[str], above: int) -> Found:
    """The ``# + N (...)`` notes in the comment block directly above a line.

    Each note starts at a ``# +`` line and runs over the comment lines that follow
    it until the next note; the block's lines before the first note are its head.
    """
    top = above
    while top - 1 >= 0 and lines[top - 1].strip().startswith("#"):
        top -= 1
    starts = [i for i in range(top, above) if lines[i].strip().startswith("# +")]
    elements = []
    for i, start in enumerate(starts):
        end = (starts[i + 1] if i + 1 < len(starts) else above) - 1
        text = textwrap.dedent("\n".join(lines[start : end + 1]))
        elements.append(Element(key=text, start=start, end=end, text=text))
    floor = (starts[0] if starts else above) - 1
    return Found(elements=elements, floor=floor, front=True, blank=0)


def _locate_projection(module: ast.Module, lines: list[str]) -> dict[str, Found]:
    func = _function(
        module, "test_adapter_to_dataset_is_the_inverse_of_the_served_adapter_map"
    )
    out = {}
    for stmt in func.body:
        if not isinstance(stmt, ast.Assert) or not isinstance(stmt.test, ast.Compare):
            continue
        compare = stmt.test
        right = compare.comparators[0]
        if ast.unparse(compare.left) == "len(dataset_adapter_map)":
            out["history"] = history(lines, stmt.lineno - 1)
            out["count"] = chain(right, lines, "comment")
        if isinstance(right, ast.BinOp) and isinstance(right.right, ast.Set):
            out["served"] = bracketed(right.right, lines)
    out["bacterial_served"] = bracketed(_top(module, "BACTERIAL_DATASETS"), lines)
    return out


def _locate_raw_pins(module: ast.Module, lines: list[str]) -> dict[str, Found]:
    func = _function(module, "_pins_from_constants")
    by_class = next(
        found[1]
        for stmt in func.body
        if (found := _assigned(stmt)) and found[0] == "by_class"
    )
    return {
        "by_class": bracketed(by_class, lines),
        "manifest_checked": bracketed(
            _top(module, "MANIFEST_CHECKED_DOWNLOADS"), lines
        ),
    }


TARGETS: dict[str, Target] = {
    t.file: t
    for t in (
        Target(
            file=DATASETS_INIT,
            locate=_package_init("_datasets"),
            owner={
                "items": "code",
                "imports": "code",
                "lists": "code",
                "__all__": "code",
            },
        ),
        Target(
            file=ADAPTERS_INIT,
            locate=_package_init("_adapters", stop="ecoli_adapters"),
            owner={
                "items": "code",
                "imports": "code",
                "lists": "code",
                "__all__": "code",
            },
        ),
        Target(
            file=ADAPTER_MAP,
            locate=_locate_map,
            owner={"adapter_names": "code", "dataset_imports": "code", "map": "code"},
        ),
        Target(file=RUNNERS, locate=_locate_runners, owner={}),
        Target(file=TEST_RUNNERS, locate=_locate_test_runners, owner={}),
        Target(
            file=TEST_PROJECTION,
            locate=_locate_projection,
            owner={"served": "code", "count": "code", "bacterial_served": "code"},
        ),
        Target(file=TEST_RAW_PINS, locate=_locate_raw_pins, owner={}),
        *(
            Target(
                file=package_init(organism),
                locate=_locate_bacterial_package,
                owner={"imports": "code"},
            )
            for organism in BACTERIA
        ),
        Target(
            file=TEST_BACTERIAL_ADAPTERS,
            locate=_locate_bacterial_counts,
            owner={"count": "code"},
        ),
        Target(
            file=TEST_BACTERIAL_CASES,
            locate=_locate_bacterial_cases,
            owner={"adapter_names": "code", "dataset_imports": "code"},
        ),
        Target(
            file=KG_BACTERIA,
            locate=_locate_kg_datasets,
            owner={"datasets": "code"},
            python=False,
        ),
    )
}


def _explode(text: str, node: ast.expr) -> str:
    """Rewrite a single-line literal one element per line (the formatter may rejoin)."""
    lines = text.split("\n")
    row = node.lineno - 1
    line = lines[row]
    indent = re.match(r"\s*", line)
    assert indent is not None
    seg = line.encode()
    head = seg[: node.col_offset].decode()
    rest = seg[node.end_col_offset :].decode()
    if isinstance(node, ast.Dict):
        items = [
            f"{ast.get_source_segment(text, k)}: {ast.get_source_segment(text, v)}"
            if k
            else f"**{ast.get_source_segment(text, v)}"
            for k, v in zip(node.keys, node.values, strict=True)
        ]
        brackets = "{}"
    elif isinstance(node, ast.List | ast.Set | ast.Tuple):
        items = [str(ast.get_source_segment(text, e)) for e in node.elts]
        brackets = "{}" if isinstance(node, ast.Set) else "[]"
        brackets = "()" if isinstance(node, ast.Tuple) else brackets
    else:
        raise TypeError(type(node).__name__)
    inner = indent.group(0) + "    "
    exploded = (
        [head + brackets[0]]
        + [f"{inner}{item}," for item in items]
        + [indent.group(0) + brackets[1] + rest]
    )
    return "\n".join(lines[:row] + exploded + lines[row + 1 :])


def _module(target: Target, text: str) -> ast.Module:
    """The file's syntax tree; an empty module for a YAML file, located by its lines."""
    return ast.parse(text) if target.python else ast.Module(body=[], type_ignores=[])


def explode_all(target: Target, text: str) -> str:
    """The file with every single-line container laid out one element per line."""
    while True:
        try:
            target.locate(_module(target, text), text.split("\n"))
            return text
        except Explode as single:
            text = _explode(text, single.node)


def locate(target: Target, text: str) -> dict[str, Found]:
    """Every container of a registry file, located in ``explode_all(text)``."""
    text = explode_all(target, text)
    return target.locate(_module(target, text), text.split("\n"))


def _indent(lines: list[str], element: Element) -> str:
    """The indentation of an element's first code line (of a comment-only one's first)."""
    span = lines[element.start : element.end + 1]
    code = next((line for line in span if not line.strip().startswith("#")), span[0])
    match = re.match(r"\s*", code)
    assert match is not None
    return match.group(0)


def insert(target: Target, text: str, insertion: Insertion) -> str:
    """Place one element in its container; an identical element already there is kept.

    A key already present with different source is refused: the registrar adds
    entries and never rewrites one that is there.
    """
    text = explode_all(target, text)
    found = locate(target, text)[insertion.container]
    keys = [e.key for e in found.elements]
    if found.unique and insertion.key in keys:
        present = found.elements[keys.index(insertion.key)]
        if present.text == insertion.text:
            return text
        raise ValueError(
            f"{target.file} {insertion.container}: {insertion.key!r} is already "
            "registered with different source"
        )
    lines = text.split("\n")
    at = canonical_index(
        [(e.key, e.text) for e in found.elements], (insertion.key, insertion.text)
    )
    if at == 0 and not found.front:
        raise ValueError(
            f"{insertion.container}: cannot insert before the first operand"
        )
    if found.elements:
        ref = found.elements[at - 1] if at else found.elements[0]
        indent = _indent(lines, ref)
    else:
        indent = ""
    block = [indent + line if line else line for line in insertion.text.split("\n")]
    gap = [""] * found.blank
    if at:
        row, block = found.elements[at - 1].end + 1, gap + block
    elif found.elements:
        row, block = found.elements[0].start, block + gap
    else:
        row = found.floor + 1
    return "\n".join(lines[:row] + block + lines[row:])


class Delta(BaseModel):
    """What a file's change adds to its containers, and the file without it."""

    insertions: list[Insertion]
    rest: str
    clean: bool


def _drop(text: str, found: Found, elements: list[Element]) -> str:
    """The text without the given elements of one container.

    In a blank-line separated container, removing an element that sat between two
    blank lines also removes one of them.
    """
    lines = text.split("\n")
    drop: set[int] = set()
    for element in elements:
        drop.update(range(element.start, element.end + 1))
        before, after = element.start - 1, element.end + 1
        if (
            found.blank
            and before >= 0
            and after < len(lines)
            and not lines[before].strip()
            and not lines[after].strip()
        ):
            drop.add(after)
    return "\n".join(line for i, line in enumerate(lines) if i not in drop)


def delta(target: Target, base: str, head: str) -> Delta:
    """Elements ``head`` adds to the containers ``base`` has.

    Containers are compared in ``locate`` order, each against ``head`` with the
    earlier containers' additions already removed, so an item added to an existing
    list is not also read as a changed list statement. Repeated elements are matched
    to ``base`` first, so the later copies are the added ones. ``clean`` is True
    when removing every added element gives ``base`` back: the whole change is
    container insertions. A container only ``head`` has is new code, so its
    elements are not insertions and the file is not clean.
    """
    base_found = locate(target, base)
    text = explode_all(target, head)
    out: list[Insertion] = []
    for name in list(locate(target, text)):
        found = locate(target, text).get(name)
        if name not in base_found or found is None:
            continue
        before = Counter((e.key, e.text) for e in base_found[name].elements)
        new = []
        for element in found.elements:
            if before[(element.key, element.text)]:
                before[(element.key, element.text)] -= 1
            else:
                new.append(element)
        text = _drop(text, found, new)
        out += [Insertion(container=name, key=e.key, text=e.text) for e in new]
    return Delta(insertions=out, rest=text, clean=text == explode_all(target, base))


def family_sizes(runners_text: str) -> dict[str, int]:
    """Entries per verification family dict in ``runners.py``."""
    sizes = {}
    for stmt in ast.parse(runners_text).body:
        found = _assigned(stmt)
        if found and found[0].endswith("_DATASETS") and isinstance(found[1], ast.Dict):
            sizes[found[0]] = len(found[1].keys)
    return sizes


def rederive(test_runners: str, sizes: dict[str, int] | None) -> str:
    """Set each ``N  # FAMILY_DATASETS`` addend of the root count to that family's size.

    ``sizes=None`` writes 0 everywhere, which is how two versions are compared
    without their counts.
    """
    lines = test_runners.split("\n")
    found = chain(_roots_chain(ast.parse(test_runners)), lines, "comment")
    for element in found.elements:
        match = FAMILY_COMMENT.search(lines[element.end])
        if not match:
            continue
        if sizes is not None and match.group(1) not in sizes:
            continue
        value = 0 if sizes is None else sizes[match.group(1)]
        lines[element.end] = re.sub(
            r"^(\s*(?:\+\s*)?)\d+", rf"\g<1>{value}", lines[element.end]
        )
    return "\n".join(lines)


def ruff_format(text: str, path: str, root: Path) -> str:
    """The repository formatter's output for a Python file's text; other files as is."""
    if not path.endswith(".py"):
        return text
    proc = subprocess.run(
        [
            sys.executable, "-m", "ruff", "format", "--config",
            str(root / "pyproject.toml"), "--stdin-filename", path, "-",
        ],
        input=text, capture_output=True, text=True, cwd=root, check=True,
    )  # fmt: skip
    return proc.stdout


def _dataset_package_imports(entries: list[DatasetEntry]) -> list[Insertion]:
    """``from .<module> import <Dataset> as <Dataset>`` in the dataset package."""
    return [
        Insertion(
            container="imports",
            key=isort_key(f"{e.dataset_module} {e.dataset_class}"),
            text=f"from .{e.dataset_module} import {e.dataset_class} as {e.dataset_class}",
        )
        for e in entries
    ]


def _adapter_imports(entries: list[DatasetEntry]) -> list[Insertion]:
    """``from .<module> import <Adapter> as <Adapter>`` in the adapter package."""
    return [
        Insertion(
            container="imports",
            key=isort_key(f"{e.adapter_module} {e.adapter_class}"),
            text=f"from .{e.adapter_module} import {e.adapter_class} as {e.adapter_class}",
        )
        for e in entries
    ]


def _dataset_imports(
    entries: list[DatasetEntry], organism: str, container: str
) -> list[Insertion]:
    """One absolute import per loader module, its classes in isort order."""
    by_module: dict[str, list[str]] = {}
    for e in entries:
        by_module.setdefault(e.dataset_module, []).append(e.dataset_class)
    package = dataset_package(organism)
    return [
        Insertion(
            container=container,
            key=f"{package}.{module}",
            text=f"from {package}.{module} import "
            + ", ".join(sorted(names, key=isort_key)),
        )
        for module, names in by_module.items()
    ]


def _adapter_names(entries: list[DatasetEntry]) -> list[Insertion]:
    """``<Adapter>,`` in a parenthesized ``from torchcell.adapters import (...)``."""
    return [
        Insertion(
            container="adapter_names",
            key=isort_key(e.adapter_class),
            text=f"{e.adapter_class},",
        )
        for e in entries
    ]


def _generated_bacterial(registration: Registration) -> dict[str, list[Insertion]]:
    """The code-owned elements of an E. coli or P. putida registration, per file."""
    slug, entries, organism = (
        registration.slug,
        registration.datasets,
        registration.organism,
    )
    n = len(entries)
    return {
        package_init(organism): _dataset_package_imports(entries),
        ADAPTERS_INIT: [
            *_adapter_imports(entries),
            *(
                Insertion(
                    container=f"items:{organism}_adapters",
                    key=e.adapter_class,
                    text=f'"{e.adapter_class}",',
                )
                for e in entries
            ),
        ],
        ADAPTER_MAP: [
            *_adapter_names(entries),
            *_dataset_imports(entries, organism, f"dataset_imports:{organism}"),
            *(
                Insertion(
                    container=f"map:{organism}",
                    key=e.dataset_class,
                    text=f"{e.dataset_class}: {e.adapter_class},",
                )
                for e in entries
            ),
        ],
        TEST_PROJECTION: [
            *(
                Insertion(
                    container="bacterial_served",
                    key=e.dataset_class,
                    text=f'"{e.dataset_class}",',
                )
                for e in entries
            ),
            Insertion(container="count", key=slug, text=f"+ {n}  # {slug}"),
        ],
        TEST_BACTERIAL_ADAPTERS: [
            Insertion(container=f"count:{name}", key=slug, text=f"+ {n}  # {slug}")
            for name in BACTERIAL_COUNT_TESTS
        ],
        TEST_BACTERIAL_CASES: [
            *_adapter_names(entries),
            *_dataset_imports(entries, organism, f"dataset_imports:{organism}"),
        ],
        KG_BACTERIA: [
            Insertion(
                container="datasets", key=e.dataset_class, text=f"- {e.dataset_class}"
            )
            for e in entries
        ],
    }


def generated(registration: Registration) -> dict[str, list[Insertion]]:
    """The code-owned elements a registration writes, per file."""
    if registration.organism != "scerevisiae":
        return _generated_bacterial(registration)
    slug, entries = registration.slug, registration.datasets
    classes = [e.dataset_class for e in entries]
    adapters = [e.adapter_class for e in entries]

    def listed(name: str, items: list[str]) -> str:
        # One item per line, the layout ``explode_all`` gives; the formatter joins it.
        return "\n".join([f"{name} = ["] + [f'    "{i}",' for i in items] + ["]"])

    return {
        DATASETS_INIT: [
            *_dataset_package_imports(entries),
            Insertion(
                container="lists",
                key=f"{slug}_datasets",
                text=listed(f"{slug}_datasets", classes),
            ),
            Insertion(
                container="__all__", key=f"{slug}_datasets", text=f"+ {slug}_datasets"
            ),
        ],
        ADAPTERS_INIT: [
            *_adapter_imports(entries),
            Insertion(
                container="lists",
                key=f"{slug}_adapters",
                text=listed(f"{slug}_adapters", adapters),
            ),
            Insertion(
                container="__all__", key=f"{slug}_adapters", text=f"+ {slug}_adapters"
            ),
        ],
        ADAPTER_MAP: [
            *_adapter_names(entries),
            *_dataset_imports(entries, "scerevisiae", "dataset_imports"),
            *(
                Insertion(
                    container="map",
                    key=e.dataset_class,
                    text=f"{e.dataset_class}: {e.adapter_class},",
                )
                for e in entries
            ),
        ],
        TEST_PROJECTION: [
            *(Insertion(container="served", key=c, text=f'"{c}",') for c in classes),
            Insertion(container="count", key=slug, text=f"+ {len(entries)}  # {slug}"),
        ],
    }


def oracle_insertions(
    runner_entries: list[Insertion], test_runners: str
) -> list[Insertion]:
    """``"name": N,`` for each new runner entry with a literal ``expected_count``.

    Only families the test pins with an ``_oracles`` dict get one, and only when the
    entry's name is not already pinned there.
    """
    found = locate(TARGETS[TEST_RUNNERS], test_runners)
    out = []
    for entry in runner_entries:
        family = entry.container.split(":", 1)[1]
        oracle = found.get(f"oracles:{family}")
        if oracle is None or entry.key in {e.key for e in oracle.elements}:
            continue
        value = ast.parse("{" + entry.text + "}", mode="eval").body
        assert isinstance(value, ast.Dict)
        spec = value.values[0]
        if not isinstance(spec, ast.Dict):
            continue
        counts = [
            v.value
            for k, v in zip(spec.keys, spec.values, strict=True)
            if isinstance(k, ast.Constant)
            and k.value == "expected_count"
            and isinstance(v, ast.Constant)
            and isinstance(v.value, int)
        ]
        if counts:
            out.append(
                Insertion(
                    container=f"oracles:{family}",
                    key=entry.key,
                    text=f'"{entry.key}": {counts[0]},',
                )
            )
    return out


def apply(target: Target, text: str, insertions: list[Insertion]) -> str:
    """Insert every element, each at its canonical place."""
    for insertion in insertions:
        text = insert(target, text, insertion)
    return text


def registered(
    registration: Registration, base: dict[str, str], head: dict[str, str], root: Path
) -> dict[str, str]:
    """Every registry file as the registrar writes it for a candidate.

    ``base`` holds the files at the candidate's merge base, ``head`` the files in
    its worktree, each keyed by path for every file of
    ``registry_files(registration.organism)``. Code-owned containers get exactly the generated elements; the
    elements a model added to the other containers are kept and moved to their
    canonical place; anything else the worktree changed in the file stays as it is.
    """
    gen = generated(registration)
    out: dict[str, str] = {}
    runner_entries: list[Insertion] = []
    for path in registry_files(registration.organism):
        target = TARGETS[path]
        base_text, head_text = base[path], head[path]
        if path == TEST_RUNNERS:
            base_text, head_text = rederive(base_text, None), rederive(head_text, None)
        change = delta(target, base_text, head_text)
        kept = [i for i in change.insertions if target.owned(i.container) == "model"]
        text = change.rest
        insertions = gen.get(path, []) + kept
        if path == RUNNERS:
            runner_entries = kept
        if path == TEST_RUNNERS:
            insertions += oracle_insertions(runner_entries, apply(target, text, kept))
        text = apply(target, text, insertions)
        if path == TEST_RUNNERS:
            text = rederive(text, family_sizes(out[RUNNERS]))
        out[path] = ruff_format(text, path, root)
    return out


def resolve_file(
    path: str, base: str, upstream: str, head: str, runners: str, root: Path
) -> str | None:
    """A conflicted registry file as upstream plus the replayed commit's insertions.

    Returns None when the commit changed more than container insertions in that
    file: that part is real per-dataset logic and needs a person or a model.
    """
    target = TARGETS[path]
    if path == TEST_RUNNERS:
        base, upstream, head = (rederive(t, None) for t in (base, upstream, head))
    change = delta(target, base, head)
    if not change.clean:
        return None
    text = apply(target, upstream, change.insertions)
    if path == TEST_RUNNERS:
        text = rederive(text, family_sizes(runners))
    return ruff_format(text, path, root)


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)


def merge_base_texts(
    root: Path, files: tuple[str, ...] = REGISTRY_FILES
) -> dict[str, str]:
    """The registry files at the worktree's merge base with ``origin/main``."""
    base = _git(root, "merge-base", "origin/main", "HEAD")
    sha = base.stdout.strip()
    return {path: _git(root, "show", f"{sha}:{path}").stdout for path in files}


def worktree_texts(
    root: Path, files: tuple[str, ...] = REGISTRY_FILES
) -> dict[str, str]:
    """The registry files as they are in the worktree."""
    return {path: (root / path).read_text() for path in files}


def _defining_module(directory: Path, cls: str) -> str:
    pattern = re.compile(rf"^class {re.escape(cls)}\b", re.MULTILINE)
    hits = [
        p.stem
        for p in sorted(directory.glob("*.py"))
        if pattern.search(p.read_text())
        and any(
            isinstance(n, ast.ClassDef) and n.name == cls
            for n in ast.parse(p.read_text()).body
        )
    ]
    if len(hits) != 1:
        raise ValueError(f"{cls} is defined in {len(hits)} modules of {directory}")
    return hits[0]


def discover(
    root: Path, slug: str, organism: str, dataset_classes: list[str]
) -> Registration:
    """A registration from class names: each loader module and adapter, by scanning.

    The adapter of ``XDataset`` is ``XAdapter``, defined in one module under
    ``torchcell/adapters/``; both are found by reading source, not by importing.
    """
    if organism not in ("scerevisiae", *BACTERIA):
        raise ValueError(f"the registrar writes no registries for {organism}")
    entries = []
    for cls in dataset_classes:
        if not cls.endswith("Dataset"):
            raise ValueError(f"{cls} does not end in Dataset")
        adapter = cls.removesuffix("Dataset") + "Adapter"
        entries.append(
            DatasetEntry(
                dataset_class=cls,
                dataset_module=_defining_module(
                    root / "torchcell/datasets" / organism, cls
                ),
                adapter_class=adapter,
                adapter_module=_defining_module(root / "torchcell/adapters", adapter),
            )
        )
    return Registration.model_validate(
        {"slug": slug, "organism": organism, "datasets": entries}
    )


def register(
    root: Path, registration: Registration, *, write: bool = True
) -> list[str]:
    """Write the registrar's registry files into a worktree; return those that changed."""
    paths = registry_files(registration.organism)
    current = worktree_texts(root, paths)
    files = registered(registration, merge_base_texts(root, paths), current, root)
    changed = [p for p in paths if files[p] != current[p]]
    if write:
        for path in changed:
            (root / path).write_text(files[path])
    return changed


def conflicted(root: Path) -> list[str]:
    """Paths with unresolved conflicts in a worktree."""
    return _git(root, "diff", "--name-only", "--diff-filter=U").stdout.split()


def resolve(root: Path) -> tuple[list[str], list[str]]:
    """Resolve the conflicted registry files of a rebase in progress.

    Stage 1 is the replayed commit's parent, stage 2 the upstream side, stage 3 the
    replayed commit. Each resolved file is written and staged. The runner test's
    counts are re-derived even when it did not conflict, because two branches that
    each raise one family's count from 5 to 6 merge silently to 6. Returns the
    resolved and the unresolved registry paths.
    """
    paths = [p for p in ALL_REGISTRY_FILES if p in set(conflicted(root))]
    done: list[str] = []
    left: list[str] = []
    for path in paths:
        stages = [_git(root, "show", f":{n}:{path}") for n in (1, 2, 3)]
        if any(s.returncode for s in stages) or (
            path == TEST_RUNNERS and RUNNERS in left
        ):
            left.append(path)
            continue
        runners = (root / RUNNERS).read_text()
        base, upstream, head = (s.stdout for s in stages)
        text = resolve_file(path, base, upstream, head, runners, root)
        if text is None:
            left.append(path)
            continue
        (root / path).write_text(text)
        _git(root, "add", path)
        done.append(path)
    if TEST_RUNNERS not in left and RUNNERS not in left:
        current = (root / TEST_RUNNERS).read_text()
        sizes = family_sizes((root / RUNNERS).read_text())
        fresh = ruff_format(rederive(current, sizes), TEST_RUNNERS, root)
        if fresh != current:
            (root / TEST_RUNNERS).write_text(fresh)
            _git(root, "add", TEST_RUNNERS)
            done.append(TEST_RUNNERS)
    return done, left
