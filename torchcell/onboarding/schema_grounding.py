# torchcell/onboarding/schema_grounding.py
# [[torchcell.onboarding.schema_grounding]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/onboarding/schema_grounding.py
# Test file: tests/torchcell/onboarding/test_schema_grounding.py
"""Ground every schema addition against the whole schema before it is accepted.

Owner, 2026-12-07: "Served class changes can go through, but you need to build up more
grounding for them. We need to basically go back over the entire schema to make sure
we're not duplicating efforts. And if it looks like we're duplicating, we then need to
drill down to be able to compute differences."

Three parts, each a step of the ``schema`` stage:

1. **The comparison is code** (:func:`compare`). Both versions of ``schema.py`` are
   parsed with ``ast`` (branch code is never imported). Every symbol the branch adds
   (a class, a vocabulary, a field on an existing class, a member of an existing
   vocabulary, a module constant) is ranked against every symbol of the main schema and
   against the symbols other open pull requests add, by a measured similarity, and for
   each kept neighbor a difference table is computed. Every row has an id.
2. **The decision is a review session's** (``prompts/schema.md``, on
   :data:`torchcell.onboarding.config.SCHEMA_GROUNDING_MODEL`). It returns one
   :class:`~torchcell.onboarding.state.SymbolDecision` per added symbol.
3. **The artifact is written and checked by code** (:class:`GroundingRecord`,
   ``database/schema_grounding/<name>.json``; :func:`decision_problems`). It holds the
   tables and the decisions, so a ``new_justified`` can be held to the rows it cites.

The artifact sits in its own directory, not beside the schema-change records: the
record tooling refuses any other JSON file in ``database/schema_changes/``, and a
branch cut before this step existed runs that tooling as it was. A schema-change record
that predates this step needs no grounding record.
"""

import ast
import hashlib
import json
import math
import re
import subprocess
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from torchcell.knowledge_graphs.kg_manifest import surface_at_ref
from torchcell.onboarding.state import SymbolDecision
from torchcell.provenance.schema_change import (
    RebuildScope,
    affected_loaders,
    rebuild_scope_of,
    served_release,
)
from torchcell.provenance.schema_impact import diff_surfaces

SCHEMA_RELPATH = "torchcell/datamodels/schema.py"
GROUNDING_RELPATH = "database/schema_grounding"
RECORDS_RELPATH = "database/schema_changes"

#: Bases that say how a class is built, not what it is: they found no family.
GENERIC_BASES = frozenset(
    {"ModelStrict", "ModelStrictArbitrary", "BaseModel", "StrEnum", "Enum", "IntEnum"}
)
ENUM_BASES = frozenset({"StrEnum", "Enum", "IntEnum"})
#: Name tokens every member of a family shares; they carry no similarity.
STOP_NAME_TOKENS = frozenset(
    {"phenotype", "experiment", "reference", "perturbation", "type", "kind"}
)
STOP_DOC_TOKENS = frozenset(
    """the and for that this with not are its from one each when which never only
    than same stored release released source value values field fields none per has
    have can may see e.g i.e was were been into over under also then""".split()
)
#: Share of the score each measured part carries.
WEIGHTS: dict[str, float] = {"fields": 0.35, "names": 0.25, "bases": 0.15, "doc": 0.25}
TOP_IN_FAMILY = 5
TOP_OPEN_PRS = 3
TOP_OUTSIDE_FAMILY = 2
TOP_SIBLING_MEMBERS = 2
MIN_SCORE = 0.02

SymbolKind = Literal["class", "enum", "field", "enum_member", "binding"]
RowCategory = Literal[
    "only_new", "only_neighbor", "same", "different", "bases", "validators", "member"
]
#: Row categories a ``new_justified`` decision can rest on: the ones that state a
#: difference. ``same`` rows and existing ``member`` rows state what is shared.
DIFFERENCE_CATEGORIES: frozenset[str] = frozenset(
    {"only_new", "only_neighbor", "different", "bases", "validators"}
)


# --------------------------------------------------------------------------- #
# Reading a schema text
# --------------------------------------------------------------------------- #
class FieldDef(BaseModel):
    """One annotated class attribute: a pydantic field as the source states it."""

    name: str
    annotation: str
    required: bool
    default: str = ""
    description: str = ""
    declared_by: str = ""

    def cell(self) -> str:
        """``annotation`` with its default, for a difference-table cell."""
        return self.annotation + (f" = {self.default}" if self.default else "")


class MemberDef(BaseModel):
    """One member of a vocabulary: an enum member or a ``Literal`` value."""

    name: str
    value: str
    doc: str = ""


class SymbolDef(BaseModel):
    """One top-level symbol of ``schema.py``: a class, a vocabulary or a binding."""

    name: str
    kind: Literal["class", "enum", "binding"]
    bases: list[str] = Field(default_factory=list)
    doc: str = ""
    fields: list[FieldDef] = Field(default_factory=list)
    members: list[MemberDef] = Field(default_factory=list)
    validators: list[str] = Field(default_factory=list)
    source: str = Field(default="", description="A binding's value, unparsed.")
    lineno: int = 0


class SchemaIndex(BaseModel):
    """Every top-level symbol of one ``schema.py`` text, by name."""

    symbols: dict[str, SymbolDef]

    def ancestors(self, name: str) -> list[str]:
        """Non-generic ancestors defined in this schema, nearest first."""
        found: list[str] = []
        queue = list(self.symbols[name].bases) if name in self.symbols else []
        while queue:
            base = queue.pop(0)
            if base in GENERIC_BASES or base in found or base not in self.symbols:
                continue
            found.append(base)
            queue.extend(self.symbols[base].bases)
        return found

    def roots(self, name: str) -> frozenset[str]:
        """The family: topmost non-mixin ancestors, or the class itself."""
        lineage = [a for a in self.ancestors(name) if not a.endswith("Mixin")]
        if not lineage:
            return frozenset({name})
        return frozenset(
            a
            for a in lineage
            if not [b for b in self.ancestors(a) if not b.endswith("Mixin")]
        )

    def resolved_fields(self, name: str) -> list[FieldDef]:
        """A class's fields with inherited ones, a subclass's declaration winning."""
        merged: dict[str, FieldDef] = {}
        for owner in [*reversed(self.ancestors(name)), name]:
            for f in self.symbols[owner].fields:
                merged[f.name] = f.model_copy(update={"declared_by": owner})
        return list(merged.values())


def _text(node: ast.expr | None) -> str:
    return "" if node is None else ast.unparse(node)


def _constant_str(node: ast.expr | None) -> str:
    """A string constant, including implicitly concatenated and added literals."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _constant_str(node.left) + _constant_str(node.right)
    return ""


def _field(stmt: ast.AnnAssign) -> FieldDef:
    value = stmt.value
    is_field_call = (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id == "Field"
    )
    default, description, required = _text(value), "", value is None
    if isinstance(value, ast.Call) and is_field_call:
        keywords = {k.arg: k.value for k in value.keywords if k.arg}
        description = _constant_str(keywords.get("description"))
        given = value.args[0] if value.args else keywords.get("default")
        factory = keywords.get("default_factory")
        ellipsis = isinstance(given, ast.Constant) and given.value is Ellipsis
        required = (given is None or ellipsis) and factory is None
        default = (
            ""
            if required
            else (_text(given) if given is not None else f"{_text(factory)}()")
        )
    return FieldDef(
        name=_text(stmt.target),
        annotation=_text(stmt.annotation),
        required=required,
        default=default,
        description=" ".join(description.split()),
    )


_MEMBER_DOC = re.compile(r"^\s*-\s+``(?P<name>\w+)``\s*:?\s*(?P<text>.*)$")


def _member_docs(doc: str) -> dict[str, str]:
    """The ``- ``name``: ...`` bullets of a vocabulary's docstring, by member."""
    found: dict[str, list[str]] = {}
    current: str | None = None
    for line in doc.splitlines():
        match = _MEMBER_DOC.match(line)
        if match:
            current = match["name"]
            found[current] = [match["text"]]
        elif current and line.strip():
            found[current].append(line.strip())
        else:
            current = None
    return {name: " ".join(parts) for name, parts in found.items()}


def _class(node: ast.ClassDef) -> SymbolDef:
    bases = [_text(b) for b in node.bases]
    doc = ast.get_docstring(node) or ""
    is_enum = bool(set(bases) & ENUM_BASES)
    docs = _member_docs(doc) if is_enum else {}
    fields, members, validators = [], [], []
    for stmt in node.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            fields.append(_field(stmt))
        elif isinstance(stmt, ast.Assign) and is_enum:
            for target in stmt.targets:
                name = _text(target)
                members.append(
                    MemberDef(
                        name=name, value=_text(stmt.value), doc=docs.get(name, "")
                    )
                )
        elif isinstance(stmt, ast.FunctionDef) and any(
            "validator" in _text(d) for d in stmt.decorator_list
        ):
            validators.append(stmt.name)
    return SymbolDef(
        name=node.name,
        kind="enum" if is_enum else "class",
        bases=bases,
        doc=doc,
        fields=fields,
        members=members,
        validators=validators,
        lineno=node.lineno,
    )


def _binding(name: str, value: ast.expr, lineno: int) -> SymbolDef:
    """A module-level binding; a ``Literal[...]`` alias is a vocabulary."""
    is_literal = (
        isinstance(value, ast.Subscript)
        and isinstance(value.value, ast.Name)
        and value.value.id == "Literal"
    )
    if isinstance(value, ast.Subscript) and is_literal:
        inner = value.slice
        items = inner.elts if isinstance(inner, ast.Tuple) else [inner]
        members = [
            MemberDef(name=str(ast.literal_eval(i)), value=_text(i)) for i in items
        ]
        return SymbolDef(name=name, kind="enum", members=members, lineno=lineno)
    return SymbolDef(name=name, kind="binding", source=_text(value), lineno=lineno)


def parse_schema(text: str) -> SchemaIndex:
    """Every top-level class, vocabulary and binding of a ``schema.py`` text."""
    symbols: dict[str, SymbolDef] = {}
    for node in ast.parse(text).body:
        if isinstance(node, ast.ClassDef):
            symbols[node.name] = _class(node)
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            symbols[node.targets[0].id] = _binding(
                node.targets[0].id, node.value, node.lineno
            )
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.value is not None
        ):
            symbols[node.target.id] = _binding(node.target.id, node.value, node.lineno)
    return SchemaIndex(symbols=symbols)


# --------------------------------------------------------------------------- #
# What a branch adds
# --------------------------------------------------------------------------- #
class AddedSymbol(BaseModel):
    """One symbol a branch adds; ``definition_sha256`` moves when its definition does."""

    symbol: str = Field(description="Name, or Owner.name for a field or a member.")
    kind: SymbolKind
    owner: str | None = None
    definition_sha256: str


def _sha(payload: object) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _definition(symbol: SymbolDef) -> dict[str, object]:
    return symbol.model_dump(exclude={"lineno", "doc"})


def added_symbols(base: SchemaIndex, head: SchemaIndex) -> list[AddedSymbol]:
    """Classes, vocabularies, fields, members and bindings in ``head`` and not ``base``.

    A field or a member is listed on its own only when its owner already exists; the
    fields of a new class are part of that class.
    """
    added: list[AddedSymbol] = []
    for name, symbol in head.symbols.items():
        if name not in base.symbols:
            added.append(
                AddedSymbol(
                    symbol=name,
                    kind=symbol.kind,
                    definition_sha256=_sha(_definition(symbol)),
                )
            )
            continue
        old = base.symbols[name]
        for f in symbol.fields:
            if f.name not in {o.name for o in old.fields}:
                added.append(
                    AddedSymbol(
                        symbol=f"{name}.{f.name}",
                        kind="field",
                        owner=name,
                        definition_sha256=_sha(f.model_dump()),
                    )
                )
        for m in symbol.members:
            if m.name not in {o.name for o in old.members}:
                added.append(
                    AddedSymbol(
                        symbol=f"{name}.{m.name}",
                        kind="enum_member",
                        owner=name,
                        definition_sha256=_sha(m.model_dump(exclude={"doc"})),
                    )
                )
    return added


def other_changes(base: SchemaIndex, head: SchemaIndex) -> list[str]:
    """Changes that are not additions of a symbol, one line each.

    Removals and changed annotations, bases or member values are the non-additive
    changes the schema-change policy sends to the owner. A changed binding (a union or
    a registry map that gains the new class) follows from an addition.
    """
    lines: list[str] = []
    for name, old in base.symbols.items():
        new = head.symbols.get(name)
        if new is None:
            lines.append(f"NON-ADDITIVE: {name} removed")
            continue
        if old.bases != new.bases:
            lines.append(
                f"NON-ADDITIVE: {name} bases changed: {old.bases} -> {new.bases}"
            )
        new_fields = {f.name: f for f in new.fields}
        for f in old.fields:
            if f.name not in new_fields:
                lines.append(f"NON-ADDITIVE: field {name}.{f.name} removed")
            elif new_fields[f.name].annotation != f.annotation:
                lines.append(
                    f"NON-ADDITIVE: field {name}.{f.name} annotation changed: "
                    f"{f.annotation} -> {new_fields[f.name].annotation}"
                )
        new_members = {m.name: m for m in new.members}
        for m in old.members:
            if m.name not in new_members:
                lines.append(f"NON-ADDITIVE: member {name}.{m.name} removed")
            elif new_members[m.name].value != m.value:
                lines.append(f"NON-ADDITIVE: member {name}.{m.name} value changed")
        if sorted(old.validators) != sorted(new.validators):
            lines.append(
                f"validators of {name} changed: {old.validators} -> {new.validators}"
            )
        if old.kind == "binding" and old.source != new.source:
            gained = sorted(_names(new.source) - _names(old.source))
            lost = sorted(_names(old.source) - _names(new.source))
            lines.append(
                f"binding {name} changed"
                + (f"; gains {', '.join(gained)}" if gained else "")
                + (f"; NON-ADDITIVE: loses {', '.join(lost)}" if lost else "")
            )
    return lines


def _names(source: str) -> set[str]:
    return set(re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", source))


# --------------------------------------------------------------------------- #
# Similarity
# --------------------------------------------------------------------------- #
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def name_tokens(name: str) -> frozenset[str]:
    """Lower-cased words of a CamelCase or snake_case name, family words dropped."""
    words = {
        w.lower() for part in re.split(r"[_.\W]+", name) for w in _CAMEL.findall(part)
    }
    return frozenset(words - STOP_NAME_TOKENS)


def doc_tokens(text: str) -> frozenset[str]:
    """Lower-cased words of three or more letters, common words dropped."""
    words = set(re.findall(r"[a-z][a-z0-9]{2,}", text.lower()))
    return frozenset(words - STOP_DOC_TOKENS)


class Rarity:
    """Inverse document frequency over a pool: a token every symbol has weighs little."""

    def __init__(self, documents: Iterable[frozenset[str]]):
        """Count in how many documents each token appears."""
        docs = list(documents)
        self.n = len(docs)
        self.df = Counter(token for doc in docs for token in doc)

    def weight(self, token: str) -> float:
        """``log((N + 1) / (df + 1)) + 0.1``; an unseen token is the rarest."""
        return math.log((self.n + 1) / (self.df[token] + 1)) + 0.1

    def jaccard(self, a: frozenset[str], b: frozenset[str]) -> float:
        """Weighted overlap of two token sets, 0 when either is empty."""
        union = sum(self.weight(t) for t in a | b)
        return sum(self.weight(t) for t in a & b) / union if union else 0.0


class Entry(BaseModel):
    """One comparable thing of the pool or of the branch, with its measured features."""

    model_config = ConfigDict(frozen=True)

    label: str = Field(description="Name; Owner.name for a field or a member.")
    origin: str = Field(description="'main', or '#<pr>' for an open pull request.")
    kind: SymbolKind
    roots: frozenset[str]
    lineage: frozenset[str] = Field(description="Itself and its non-generic ancestors.")
    direct_bases: frozenset[str]
    names: frozenset[str]
    features: frozenset[str] = Field(
        description="Own field names and name:annotation pairs; member names and "
        "values; a field's or binding's own annotation."
    )
    feature_words: frozenset[str]
    doc: frozenset[str]

    @property
    def ref(self) -> str:
        """``label`` for a main symbol, ``label@#pr`` for an open pull request's."""
        return self.label if self.origin == "main" else f"{self.label}@{self.origin}"


def entries(
    index: SchemaIndex, origin: str, only: set[str] | None = None
) -> list[Entry]:
    """Every class, vocabulary, binding, field and member of ``index`` as an entry.

    ``only`` keeps the symbols (and ``Owner.name`` parts) it names.
    """
    out: list[Entry] = []

    def keep(label: str) -> bool:
        return only is None or label in only

    for name, s in index.symbols.items():
        roots = index.roots(name)
        lineage = frozenset(
            a for a in [name, *index.ancestors(name)] if not a.endswith("Mixin")
        )
        bases = frozenset(b for b in s.bases if b not in GENERIC_BASES)
        if keep(name):
            parts = [f.name for f in s.fields] + [m.name for m in s.members]
            pairs = [f"{f.name}:{f.annotation}" for f in s.fields]
            pairs += [f"={m.value}" for m in s.members]
            text = " ".join([s.doc, *(f.description for f in s.fields), s.source])
            out.append(
                Entry(
                    label=name,
                    origin=origin,
                    kind=s.kind,
                    roots=roots,
                    lineage=lineage,
                    direct_bases=bases,
                    names=name_tokens(name),
                    features=frozenset(parts + pairs),
                    feature_words=frozenset(w for p in parts for w in name_tokens(p)),
                    doc=doc_tokens(text),
                )
            )
        for f in s.fields:
            if keep(f"{name}.{f.name}"):
                out.append(
                    Entry(
                        label=f"{name}.{f.name}",
                        origin=origin,
                        kind="field",
                        roots=roots,
                        lineage=lineage,
                        direct_bases=frozenset({name}),
                        names=name_tokens(f.name),
                        features=frozenset({f"name:{f.name}", f":{f.annotation}"}),
                        feature_words=name_tokens(f.annotation),
                        doc=doc_tokens(f.description),
                    )
                )
        for m in s.members:
            if keep(f"{name}.{m.name}"):
                out.append(
                    Entry(
                        label=f"{name}.{m.name}",
                        origin=origin,
                        kind="enum_member",
                        roots=frozenset({name}),
                        lineage=frozenset({name}),
                        direct_bases=frozenset({name}),
                        names=name_tokens(m.name),
                        features=frozenset({f"name:{m.name}", f"={m.value}"}),
                        feature_words=name_tokens(m.name),
                        doc=doc_tokens(m.doc),
                    )
                )
    return out


class Score(BaseModel):
    """The measured similarity of one added symbol and one neighbor, by part."""

    total: float
    fields: float
    names: float
    bases: float
    doc: float


def comparable(new: Entry, other: Entry) -> bool:
    """Whether ``other`` can be a neighbor of ``new``.

    A class, a vocabulary or a binding is compared with its own kind. A field is
    compared with fields. A member is compared with members and with classes, because a
    vocabulary member and a class can state the same fact (``crispr_interference`` and
    ``CrisprInterferencePerturbation``).
    """
    if other.label in new.lineage and other.label != new.label:
        return False  # its own parent is where it sits, not a candidate duplicate
    if new.kind == "enum_member":
        return other.kind in ("enum_member", "class")
    return new.kind == other.kind


def score(new: Entry, other: Entry, rarity: dict[str, Rarity]) -> Score:
    """Similarity in [0, 1]: :data:`WEIGHTS` over the four measured parts."""
    fields = (
        rarity["features"].jaccard(new.features, other.features)
        + rarity["feature_words"].jaccard(new.feature_words, other.feature_words)
    ) / 2
    names = rarity["names"].jaccard(new.names, other.names)
    if new.direct_bases & other.direct_bases:
        bases = 1.0
    else:
        own = {new.label, other.label}
        union = (new.lineage | other.lineage) - own
        bases = len((new.lineage & other.lineage) - own) / len(union) if union else 0.0
    doc = rarity["doc"].jaccard(new.doc, other.doc)
    parts = {"fields": fields, "names": names, "bases": bases, "doc": doc}
    if new.kind != other.kind:
        # A member against a class: only the name and the description can agree.
        total = (names + doc) / 2
    else:
        total = sum(WEIGHTS[k] * v for k, v in parts.items())
    return Score(total=round(total, 4), **{k: round(v, 4) for k, v in parts.items()})


# --------------------------------------------------------------------------- #
# Difference tables
# --------------------------------------------------------------------------- #
class DifferenceRow(BaseModel):
    """One row of a difference table; ``id`` is what a decision cites."""

    id: str
    category: RowCategory
    name: str
    new: str = ""
    neighbor: str = ""
    note: str = ""


class NeighborComparison(BaseModel):
    """One neighbor of an added symbol: where it is, how similar, how it differs."""

    neighbor: str
    origin: str
    kind: SymbolKind
    same_family: bool
    score: Score
    rows: list[DifferenceRow]

    def counts(self) -> dict[str, int]:
        """Rows per category."""
        return dict(Counter(row.category for row in self.rows))


class SymbolComparison(BaseModel):
    """One added symbol, its family and its ranked neighbors."""

    added: AddedSymbol
    family: list[str]
    definition: str = Field(description="The symbol as the branch defines it.")
    neighbors: list[NeighborComparison]

    def row_ids(self, *, differences_only: bool = False) -> set[str]:
        """Ids of this symbol's rows."""
        return {
            row.id
            for n in self.neighbors
            for row in n.rows
            if not differences_only or row.category in DIFFERENCE_CATEGORIES
        }


def _short(text: str, limit: int = 140) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def class_rows(
    prefix: str,
    new: SymbolDef,
    new_fields: list[FieldDef],
    other: SymbolDef,
    other_fields: list[FieldDef],
) -> list[DifferenceRow]:
    """Field, base and validator differences of two classes."""
    rows: list[DifferenceRow] = []
    theirs = {f.name: f for f in other_fields}
    mine = {f.name: f for f in new_fields}
    for f in new_fields:
        if f.name not in theirs:
            rows.append(
                DifferenceRow(
                    id=f"{prefix}|only_new|{f.name}",
                    category="only_new",
                    name=f.name,
                    new=f.cell(),
                    note=_short(f.description),
                )
            )
            continue
        o = theirs[f.name]
        category: RowCategory = "same" if o.annotation == f.annotation else "different"
        rows.append(
            DifferenceRow(
                id=f"{prefix}|{category}|{f.name}",
                category=category,
                name=f.name,
                new=f.cell(),
                neighbor=o.cell(),
                note="" if category == "same" else _short(o.description),
            )
        )
    for o in other_fields:
        if o.name not in mine:
            rows.append(
                DifferenceRow(
                    id=f"{prefix}|only_neighbor|{o.name}",
                    category="only_neighbor",
                    name=o.name,
                    neighbor=o.cell(),
                    note=_short(o.description),
                )
            )
    if new.bases != other.bases:
        rows.append(
            DifferenceRow(
                id=f"{prefix}|bases|bases",
                category="bases",
                name="bases",
                new=", ".join(new.bases),
                neighbor=", ".join(other.bases),
            )
        )
    if sorted(new.validators) != sorted(other.validators):
        rows.append(
            DifferenceRow(
                id=f"{prefix}|validators|validators",
                category="validators",
                name="validators",
                new=", ".join(new.validators),
                neighbor=", ".join(other.validators),
            )
        )
    return rows


def member_rows(
    prefix: str, new: list[MemberDef], other: list[MemberDef]
) -> list[DifferenceRow]:
    """Members only in the new vocabulary, only in the neighbor, and in both."""
    rows: list[DifferenceRow] = []
    theirs = {m.name: m for m in other}
    mine = {m.name for m in new}
    for m in new:
        o = theirs.get(m.name)
        category: RowCategory = (
            "only_new" if o is None else "same" if o.value == m.value else "different"
        )
        rows.append(
            DifferenceRow(
                id=f"{prefix}|{category}|{m.name}",
                category=category,
                name=m.name,
                new=m.value,
                neighbor=o.value if o else "",
            )
        )
    rows += [
        DifferenceRow(
            id=f"{prefix}|only_neighbor|{o.name}",
            category="only_neighbor",
            name=o.name,
            neighbor=o.value,
        )
        for o in other
        if o.name not in mine
    ]
    return rows


def part_rows(
    prefix: str, new: Entry, other: Entry, new_text: str, other_text: str
) -> list[DifferenceRow]:
    """A field, a member or a binding against one neighbor: name and definition."""
    same_name = new.label.rsplit(".", 1)[-1] == other.label.rsplit(".", 1)[-1]
    same_text = new_text == other_text
    return [
        DifferenceRow(
            id=f"{prefix}|{'same' if same_name else 'different'}|name",
            category="same" if same_name else "different",
            name="name",
            new=new.label,
            neighbor=other.label,
        ),
        DifferenceRow(
            id=f"{prefix}|{'same' if same_text else 'different'}|definition",
            category="same" if same_text else "different",
            name="definition",
            new=_short(new_text, 200),
            neighbor=_short(other_text, 200),
        ),
    ]


def describe(index: SchemaIndex, label: str) -> str:
    """One symbol, field or member as its schema defines it, in a few lines."""
    owner, _, part = label.partition(".")
    s = index.symbols[owner]
    if part:
        for f in s.fields:
            if f.name == part:
                gloss = f" -- {f.description}" if f.description else ""
                return f"{f.name}: {f.cell()}{gloss}"
        m = next(m for m in s.members if m.name == part)
        return f"{m.name} = {m.value}" + (f" -- {m.doc}" if m.doc else "")
    if s.kind == "binding":
        return _short(f"{s.name} = {s.source}", 400)
    if s.kind == "enum":
        return f"{s.name}: " + ", ".join(m.name for m in s.members)
    lines = [f"class {s.name}({', '.join(s.bases)})"]
    lines += [f"  {f.name}: {f.cell()}" for f in s.fields]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# The comparison
# --------------------------------------------------------------------------- #
class ServedImpact(BaseModel):
    """What the branch's schema change moves, from the schema-change impact machinery."""

    served_release: str
    rebuild_scope: RebuildScope
    served_datasets: list[str]
    affected_loaders: list[str]

    @property
    def served_closure_changes(self) -> bool:
        """True when a served dataset's closure holds a changed symbol."""
        return self.rebuild_scope == RebuildScope.full_kg_rebuild


class Comparison(BaseModel):
    """Everything code computes about one branch's schema additions."""

    branch: str
    base_commit: str
    main_commit: str
    schema_changed: bool
    symbols: list[SymbolComparison]
    other_changes: list[str]
    open_prs: list[str] = Field(
        default_factory=list, description="Open pull requests whose schema was read."
    )
    served: ServedImpact | None = None

    def symbol(self, name: str) -> SymbolComparison | None:
        """The comparison of one added symbol."""
        return next((s for s in self.symbols if s.added.symbol == name), None)


def compare_texts(
    base_text: str,
    head_text: str,
    main_text: str,
    open_texts: dict[str, str] | None = None,
    *,
    top_in_family: int = TOP_IN_FAMILY,
    top_open_prs: int = TOP_OPEN_PRS,
    top_outside: int = TOP_OUTSIDE_FAMILY,
) -> tuple[list[SymbolComparison], list[str]]:
    """Neighbors and difference tables for what ``head_text`` adds to ``base_text``.

    The pool is every symbol of ``main_text`` (the whole main schema as it stands now)
    and every symbol each text of ``open_texts`` (``'#<pr>' -> schema.py``) adds to it.
    A symbol the branch itself adds is never its own neighbor, but the same name on
    main or on another pull request is kept: that is the duplicate being looked for.

    Kept per added symbol, each ranked by score: the nearest ``top_in_family`` of its
    family on main, the nearest ``top_open_prs`` of its family among the open pull
    requests' additions (their own quota, so they never push a main class out), and
    the nearest ``top_outside`` from outside the family.
    """
    base, head, main = (parse_schema(t) for t in (base_text, head_text, main_text))
    added = added_symbols(base, head)
    indexes: dict[str, SchemaIndex] = {"main": main}
    pool = entries(main, "main")
    for origin, text in sorted((open_texts or {}).items()):
        index = parse_schema(text)
        theirs = {a.symbol for a in added_symbols(main, index)}
        indexes[origin] = index
        pool += entries(index, origin, only=theirs)
    mine = {e.label: e for e in entries(head, "branch", only={a.symbol for a in added})}
    everything = [*pool, *mine.values()]
    rarity = {
        "features": Rarity(e.features for e in everything),
        "feature_words": Rarity(e.feature_words for e in everything),
        "names": Rarity(e.names for e in everything),
        "doc": Rarity(e.doc for e in everything),
    }
    out: list[SymbolComparison] = []
    for a in added:
        new = mine[a.symbol]
        scored = [
            (score(new, other, rarity), other)
            for other in pool
            if comparable(new, other)
        ]
        scored = [p for p in scored if p[0].total >= MIN_SCORE]
        scored.sort(key=lambda p: (-p[0].total, p[1].ref))
        # A symbol that founds its own family (a helper model, a vocabulary, a
        # constant) has no family to rank in: its neighbors are the nearest overall.
        founds = new.roots == {a.symbol} or a.kind in ("enum", "binding")
        # A new member's siblings are all listed in its vocabulary's own table, so
        # fewer of them are ranked and more of what lies outside the vocabulary.
        member = a.kind == "enum_member"
        family = [p for p in scored if p[1].roots & new.roots]
        inside = [p for p in family if p[1].origin == "main"][
            : TOP_SIBLING_MEMBERS if member else top_in_family
        ] + [p for p in family if p[1].origin != "main"][:top_open_prs]
        inside.sort(key=lambda p: (-p[0].total, p[1].ref))
        outside = [p for p in scored if not p[1].roots & new.roots][
            : top_outside + (top_in_family if founds or member else 0)
        ]
        neighbors = [
            NeighborComparison(
                neighbor=other.label,
                origin=other.origin,
                kind=other.kind,
                same_family=bool(other.roots & new.roots),
                score=s,
                rows=_rows(a, new, other, head, indexes[other.origin]),
            )
            for s, other in [*inside, *outside]
        ]
        if a.kind == "enum_member" and a.owner:
            neighbors.insert(0, _siblings(a, head))
        out.append(
            SymbolComparison(
                added=a,
                family=sorted(new.roots),
                definition=describe(head, a.symbol),
                neighbors=neighbors,
            )
        )
    return out, other_changes(base, head)


def _rows(
    a: AddedSymbol, new: Entry, other: Entry, head: SchemaIndex, theirs: SchemaIndex
) -> list[DifferenceRow]:
    prefix = f"{a.symbol}|{other.ref}"
    if a.kind == "class":
        return class_rows(
            prefix,
            head.symbols[a.symbol],
            head.resolved_fields(a.symbol),
            theirs.symbols[other.label],
            theirs.resolved_fields(other.label),
        )
    if a.kind == "enum":
        return member_rows(
            prefix, head.symbols[a.symbol].members, theirs.symbols[other.label].members
        )
    return part_rows(
        prefix, new, other, describe(head, a.symbol), describe(theirs, other.label)
    )


def _siblings(a: AddedSymbol, head: SchemaIndex) -> NeighborComparison:
    """The full member list of the vocabulary a new member joins, the new one marked."""
    owner = str(a.owner)
    new_name = a.symbol.split(".", 1)[1]
    rows = [
        DifferenceRow(
            id=f"{a.symbol}|{owner}|{'only_new' if m.name == new_name else 'member'}|{m.name}",
            category="only_new" if m.name == new_name else "member",
            name=m.name,
            new=m.value if m.name == new_name else "",
            neighbor="" if m.name == new_name else m.value,
            note=_short(m.doc),
        )
        for m in head.symbols[owner].members
    ]
    return NeighborComparison(
        neighbor=owner,
        origin="main",
        kind="enum",
        same_family=True,
        score=Score(total=1.0, fields=1.0, names=1.0, bases=1.0, doc=1.0),
        rows=rows,
    )


# --------------------------------------------------------------------------- #
# A worktree
# --------------------------------------------------------------------------- #
def git(worktree: Path, *args: str) -> str:
    """``git`` in ``worktree``; a failing command raises."""
    return subprocess.run(
        ["git", "-C", str(worktree), *args], capture_output=True, text=True, check=True
    ).stdout


def schema_diff(worktree: Path, base: str = "origin/main") -> str:
    """The branch's diff of ``schema.py`` against its merge base with ``base``."""
    return git(worktree, "diff", f"{base}...HEAD", "--", SCHEMA_RELPATH)


def served_impact(worktree: Path, base_commit: str) -> ServedImpact:
    """Loaders and served datasets whose closure holds a symbol the branch changed."""
    old, new = surface_at_ref(worktree, base_commit), surface_at_ref(worktree, "HEAD")
    release, served = served_release(worktree)
    loaders = affected_loaders(diff_surfaces(old, new), old, new, worktree, served)
    return ServedImpact(
        served_release=release,
        rebuild_scope=rebuild_scope_of(loaders),
        served_datasets=sorted({c for ld in loaders for c in ld.served_classes}),
        affected_loaders=[ld.loader for ld in loaders],
    )


def compare_worktree(
    worktree: Path,
    open_texts: dict[str, str] | None = None,
    *,
    base: str = "origin/main",
    impact: bool = True,
) -> Comparison:
    """The comparison for the commit checked out in ``worktree``.

    What the branch adds is read against its merge base with ``base``; the neighbors
    come from ``base`` as it stands now.
    """
    branch = git(worktree, "rev-parse", "--abbrev-ref", "HEAD").strip()
    base_commit = git(worktree, "merge-base", base, "HEAD").strip()
    main_commit = git(worktree, "rev-parse", base).strip()
    changed = bool(
        git(
            worktree,
            "diff",
            "--name-only",
            f"{base_commit}..HEAD",
            "--",
            SCHEMA_RELPATH,
        )
    )
    if not changed:
        return Comparison(
            branch=branch,
            base_commit=base_commit,
            main_commit=main_commit,
            schema_changed=False,
            symbols=[],
            other_changes=[],
        )
    symbols, others = compare_texts(
        git(worktree, "show", f"{base_commit}:{SCHEMA_RELPATH}"),
        git(worktree, "show", f"HEAD:{SCHEMA_RELPATH}"),
        git(worktree, "show", f"{main_commit}:{SCHEMA_RELPATH}"),
        open_texts,
    )
    return Comparison(
        branch=branch,
        base_commit=base_commit,
        main_commit=main_commit,
        schema_changed=True,
        symbols=symbols,
        other_changes=others,
        open_prs=sorted(open_texts or {}),
        served=served_impact(worktree, base_commit) if impact else None,
    )


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_tables(comparison: Comparison) -> str:
    """The neighbor and difference tables as markdown, for a prompt or a terminal."""
    c = comparison
    lines = [
        f"Branch `{c.branch}`, merge base `{c.base_commit[:12]}`, compared with "
        f"main at `{c.main_commit[:12]}`"
        + (f" and open pull requests {', '.join(c.open_prs)}." if c.open_prs else ".")
    ]
    if not c.schema_changed:
        return lines[0] + "\n\nThe branch does not change `schema.py`.\n"
    if c.served:
        lines.append(
            f"Served impact (release {c.served.served_release}): rebuild scope "
            f"`{c.served.rebuild_scope}`; served datasets that rebuild: "
            f"{', '.join(c.served.served_datasets) or 'none'}."
        )
    lines.append(f"Added symbols: {len(c.symbols)}.")
    if c.other_changes:
        lines += ["", "Other changes to existing symbols:"]
        lines += [f"- {line}" for line in c.other_changes]
    for s in c.symbols:
        lines += [
            "",
            f"### `{s.added.symbol}` ({s.added.kind}; family: {', '.join(s.family)})",
            "",
            "```",
            s.definition,
            "```",
            "",
            "| # | Neighbor | Where | Same family | Score | fields | names | bases | doc |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for i, n in enumerate(s.neighbors, 1):
            sc = n.score
            lines.append(
                f"| {i} | `{n.neighbor}` ({n.kind}) | {n.origin} | "
                f"{'yes' if n.same_family else 'no'} | {sc.total:.3f} | "
                f"{sc.fields:.2f} | {sc.names:.2f} | {sc.bases:.2f} | {sc.doc:.2f} |"
            )
        if not s.neighbors:
            lines.append("| - | no neighbor above the score floor | | | | | | | |")
        for n in s.neighbors:
            where = "" if n.origin == "main" else f" ({n.origin})"
            lines += [
                "",
                f"Differences, `{s.added.symbol}` against `{n.neighbor}`{where}:",
                "",
            ]
            shown = [r for r in n.rows if r.category not in ("same", "member")]
            if shown:
                lines += [
                    "| Row id | Category | Name | New | Neighbor | Note |",
                    "|---|---|---|---|---|---|",
                ]
                lines += [
                    f"| `{_cell(r.id)}` | {r.category} | {r.name} | {_cell(r.new)} | "
                    f"{_cell(r.neighbor)} | {_cell(r.note)} |"
                    for r in shown
                ]
            same = [r.name for r in n.rows if r.category == "same"]
            if same:
                lines.append(f"Same name and annotation in both: {', '.join(same)}.")
            members = [r.name for r in n.rows if r.category == "member"]
            if members:
                lines.append(f"Existing members: {', '.join(members)}.")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# The recorded decision
# --------------------------------------------------------------------------- #
class GroundedSymbol(BaseModel):
    """One added symbol with its tables and the decision taken on it."""

    symbol: str
    kind: SymbolKind
    definition_sha256: str
    present: bool = Field(
        description="Whether the branch still carried the symbol when this was written."
    )
    family: list[str]
    neighbors: list[NeighborComparison]
    decision: SymbolDecision | None = None
    decided_by: Literal["review", "owner"] = "review"

    def difference_ids(self) -> set[str]:
        """Ids of the rows that state a difference."""
        return {
            r.id
            for n in self.neighbors
            for r in n.rows
            if r.category in DIFFERENCE_CATEGORIES
        }


class GroundingRecord(BaseModel):
    """The grounding of one branch's schema additions (``database/schema_grounding/``).

    Written by code from the comparison and the review session's structured output.
    A symbol the branch no longer carries stays listed with ``present`` false, so a
    ``reuse_existing`` that was carried out remains on record.
    """

    model_config = ConfigDict(extra="forbid")

    record_version: Literal[1] = 1
    branch: str
    schema_change_records: list[str]
    base_commit: str
    main_commit: str
    review_model: str
    review_sessions: list[str]
    written_at: str
    served_release: str
    rebuild_scope: RebuildScope
    served_datasets: list[str]
    other_changes: list[str]
    symbols: list[GroundedSymbol]

    def entry(self, symbol: str) -> GroundedSymbol | None:
        """The entry for one symbol."""
        return next((s for s in self.symbols if s.symbol == symbol), None)


def build_record(
    comparison: Comparison,
    decisions: list[SymbolDecision],
    *,
    previous: GroundingRecord | None,
    schema_change_records: list[str],
    review_model: str,
    session_id: str,
    written_at: str,
) -> GroundingRecord:
    """The record after one review round.

    A decision given this round replaces the symbol's earlier one. A symbol with no
    decision this round keeps its earlier decision only while its definition is
    unchanged. Earlier symbols the branch dropped are kept, marked absent.
    """
    if comparison.served is None:
        raise ValueError("a grounding record needs the served impact")
    given = {d.symbol: d for d in decisions}
    symbols: list[GroundedSymbol] = []
    for s in comparison.symbols:
        before = previous.entry(s.added.symbol) if previous else None
        kept = (
            before
            if before and before.definition_sha256 == s.added.definition_sha256
            else None
        )
        decision = given.get(s.added.symbol) or (kept.decision if kept else None)
        symbols.append(
            GroundedSymbol(
                symbol=s.added.symbol,
                kind=s.added.kind,
                definition_sha256=s.added.definition_sha256,
                present=True,
                family=s.family,
                neighbors=s.neighbors,
                decision=decision,
                decided_by=(
                    kept.decided_by
                    if kept and s.added.symbol not in given
                    else "review"
                ),
            )
        )
    current = {s.symbol for s in symbols}
    for old in previous.symbols if previous else []:
        if old.symbol not in current:
            symbols.append(old.model_copy(update={"present": False}))
    sessions = [*(previous.review_sessions if previous else [])]
    if session_id and session_id not in sessions:
        sessions.append(session_id)
    return GroundingRecord(
        branch=comparison.branch,
        schema_change_records=schema_change_records,
        base_commit=comparison.base_commit,
        main_commit=comparison.main_commit,
        review_model=review_model,
        review_sessions=sessions,
        written_at=written_at,
        served_release=comparison.served.served_release,
        rebuild_scope=comparison.served.rebuild_scope,
        served_datasets=comparison.served.served_datasets,
        other_changes=comparison.other_changes,
        symbols=symbols,
    )


def known_names(index: SchemaIndex) -> set[str]:
    """Every name a ``reuse_existing`` or ``expand_existing`` can point at."""
    names = set(index.symbols)
    for name, s in index.symbols.items():
        names |= {f"{name}.{f.name}" for f in s.fields}
        names |= {f"{name}.{m.name}" for m in s.members}
    return names


def decision_problems(
    record: GroundingRecord, added: list[AddedSymbol], known: set[str]
) -> list[str]:
    """Why ``record`` does not ground what the branch adds now; empty when it does.

    ``added`` is what the branch adds at this commit; ``known`` the names of the main
    schema and of the open pull requests' additions. The failure modes: an added symbol
    with no entry, an entry made for another definition of it, no decision, a
    ``new_justified`` with no justification, one that cites no difference row or a row
    that does not exist, a ``reuse_existing`` or ``expand_existing`` that names no
    existing symbol (or, for an expansion, no change), either of them while the branch
    still carries the symbol, and a ``needs_owner`` not yet answered.
    """
    problems: list[str] = []
    for a in added:
        entry = record.entry(a.symbol)
        if entry is None:
            problems.append(f"{a.symbol}: no grounding entry")
            continue
        if entry.definition_sha256 != a.definition_sha256:
            problems.append(
                f"{a.symbol}: its definition changed since it was grounded; it needs "
                "a new decision"
            )
            continue
        d = entry.decision
        if d is None:
            problems.append(f"{a.symbol}: no decision")
            continue
        if d.decision == "new_justified":
            rows = entry.difference_ids()
            if not d.justification.strip():
                problems.append(f"{a.symbol}: new_justified states no difference")
            if rows and not d.difference_rows:
                problems.append(
                    f"{a.symbol}: new_justified cites no difference-table row"
                )
            missing = [r for r in d.difference_rows if r not in rows]
            if missing:
                problems.append(
                    f"{a.symbol}: new_justified cites rows that are not difference "
                    f"rows of its tables: {', '.join(missing)}"
                )
        elif d.decision == "needs_owner":
            problems.append(
                f"{a.symbol}: awaits the owner: "
                f"{d.justification.strip() or 'no question stated'}"
            )
        else:
            if not d.target or d.target not in known:
                problems.append(
                    f"{a.symbol}: {d.decision} names no existing symbol "
                    f"(target {d.target!r})"
                )
            if d.decision == "expand_existing" and not (d.change or "").strip():
                problems.append(
                    f"{a.symbol}: expand_existing states no additive change"
                )
            problems.append(
                f"{a.symbol}: decided {d.decision} ({d.target}) and the branch still "
                "carries it"
            )
    return problems


def owner_questions(record: GroundingRecord) -> list[str]:
    """One blocker line per present symbol whose decision is ``needs_owner``."""
    return [
        f"{s.symbol}: {s.decision.justification.strip()}"
        for s in record.symbols
        if s.present and s.decision and s.decision.decision == "needs_owner"
    ]


def replacements(record: GroundingRecord) -> list[GroundedSymbol]:
    """Present symbols decided ``reuse_existing`` or ``expand_existing``."""
    return [
        s
        for s in record.symbols
        if s.present
        and s.decision
        and s.decision.decision in ("reuse_existing", "expand_existing")
    ]


def loader_instruction(record: GroundingRecord, path: str) -> str:
    """What the loader session is told when the review replaces a symbol."""
    lines = [
        "The schema grounding review compared this branch's schema additions with the "
        f"whole schema and the open pull requests (`{path}`) and decided that these "
        "are not to be added:",
        "",
    ]
    for s in replacements(record):
        d = s.decision
        assert d is not None
        if d.decision == "reuse_existing":
            lines.append(
                f"- `{s.symbol}` duplicates `{d.target}`: remove it and use "
                f"`{d.target}`. {d.justification.strip()}"
            )
        else:
            lines.append(
                f"- `{s.symbol}` is replaced by an additive change to `{d.target}`: "
                f"{(d.change or '').strip()} Remove `{s.symbol}`. "
                f"{d.justification.strip()}"
            )
    lines += [
        "",
        "Make exactly these changes in `torchcell/datamodels/schema.py`, the loader "
        "and its tests, rewrite the schema-change record "
        "(`python -m torchcell.provenance.schema_change new --refresh`, or remove the "
        "record when no schema change remains), rerun the tests, commit, and return "
        "the stage result again. The changed schema is grounded again.",
    ]
    return "\n".join(lines)


def render_summary(record: GroundingRecord, path: str) -> str:
    """The decision per symbol with a difference-table summary, for the PR body."""
    lines = [
        f"Schema grounding (`{path}`, review model `{record.review_model}`): rebuild "
        f"scope `{record.rebuild_scope}`; served datasets that rebuild: "
        f"{', '.join(record.served_datasets) or 'none'}.",
        "",
        "| Added symbol | Decision | Target or difference | Nearest existing (score) "
        "| Rows against it: only new / only existing / different / same |",
        "|---|---|---|---|---|",
    ]
    for s in record.symbols:
        d = s.decision
        ranked = [
            n for n in s.neighbors if not (s.kind == "enum_member" and n.kind == "enum")
        ]
        nearest = ranked[0] if ranked else (s.neighbors[0] if s.neighbors else None)
        counts = nearest.counts() if nearest else {}
        what = "not decided"
        if d is not None:
            head = f"`{d.target}`: " if d.target else ""
            what = _cell(head + (d.change or d.justification).strip())
        state: str = d.decision if d else "none"
        if not s.present:
            state += " (carried out; no longer on the branch)"
        lines.append(
            f"| `{s.symbol}` | {state} | {what} | "
            + (
                f"`{nearest.neighbor}`"
                + ("" if nearest.origin == "main" else f" {nearest.origin}")
                + f" ({nearest.score.total:.2f})"
                if nearest
                else "none"
            )
            + f" | {counts.get('only_new', 0)} / {counts.get('only_neighbor', 0)} / "
            f"{counts.get('different', 0)} / {counts.get('same', 0)} |"
        )
    if record.other_changes:
        lines += ["", "Other changes to existing symbols:"]
        lines += [f"- {line}" for line in record.other_changes]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Storage
# --------------------------------------------------------------------------- #
def added_record_names(worktree: Path, base: str = "origin/main") -> list[str]:
    """File names of the schema-change records the branch adds."""
    names = git(
        worktree, "diff", "--name-only", "--diff-filter=A", f"{base}...HEAD", "--",
        RECORDS_RELPATH,
    ).split()  # fmt: skip
    return sorted(
        Path(n).name
        for n in names
        if n.endswith(".json") and Path(n).parent.as_posix() == RECORDS_RELPATH
    )


def grounding_relpath(branch: str, record_names: list[str]) -> str:
    """Where a branch's grounding record lives, relative to the checkout.

    Named for the branch's schema-change record when it adds exactly one, so the two
    files pair by name; otherwise for the branch.
    """
    if len(record_names) == 1:
        stem = record_names[0].removesuffix(".json")
    else:
        stem = "branch-" + re.sub(r"[^a-z0-9]+", "-", branch.lower()).strip("-")
    return f"{GROUNDING_RELPATH}/{stem}.json"


def existing_grounding(worktree: Path, base: str = "origin/main") -> str | None:
    """The grounding record the branch already carries, relative to the checkout."""
    names = git(
        worktree, "diff", "--name-only", "--diff-filter=AM", f"{base}...HEAD", "--",
        GROUNDING_RELPATH,
    ).split()  # fmt: skip
    if len(names) > 1:
        raise ValueError(f"the branch carries {len(names)} grounding records: {names}")
    return names[0] if names else None


def load_record(path: Path) -> GroundingRecord:
    """Read one grounding record."""
    return GroundingRecord.model_validate_json(path.read_text(encoding="utf-8"))


def write_record(record: GroundingRecord, path: Path) -> Path:
    """Write one grounding record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(record.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8"
    )
    return path
