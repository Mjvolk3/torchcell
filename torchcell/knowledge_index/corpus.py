# torchcell/knowledge_index/corpus.py
# [[torchcell.knowledge_index.corpus]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/knowledge_index/corpus.py
# Test file: tests/torchcell/knowledge_index/test_corpus.py
"""Turn torchcell's dataset know-how into chunked, metadata-tagged documents.

Six kinds of source, each split into logical units and then packed into chunks of
at most ``MAX_CHARS`` characters (a unit longer than that becomes numbered parts that
share its section name):

- ``loader``: every module under ``torchcell/datasets/``. The module docstring, the
  provenance constants (``SourcedValue``, quotes, sha256 pins, URLs, citation keys)
  and the retrieval functions form one ``overview`` unit, so the story of where the
  data came from stays together; each top-level class is its own unit; the remaining
  functions and statements are ``helpers``.
- ``note``: each ``notes/torchcell.datasets.*.md``, one unit per heading.
- ``verdict``: each candidate verdict ``database/candidates/*.json``.
- ``raw_manifest``: each ``$DATA_ROOT/torchcell-raw/<key>/manifest.json``, rendered
  as one line block per file (role, retrieval method, source URL, exact command).
- ``retrieval_script``: the literature retrievers and the scripts under
  ``experiments/database/scripts/`` that touch the network.
- ``policy``: the add-dataset and db-constitution skills and the constitution note.

Every chunk carries the metadata a search filters and cites on: kind, organism,
citation keys, source repository types, phenotype class names, path, line ranges
and the git commit of the indexed tree. Only the standard library and pydantic are
used, so this module runs in any torchcell interpreter.
"""

import ast
import json
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

Kind = Literal[
    "loader", "note", "verdict", "raw_manifest", "retrieval_script", "policy"
]
KINDS: tuple[Kind, ...] = (
    "loader",
    "note",
    "verdict",
    "raw_manifest",
    "retrieval_script",
    "policy",
)
ORGANISMS = ("scerevisiae", "ecoli", "pputida")
MAX_CHARS = 2400

# Source repository types, detected from URLs, accessions and retrieval-method names
# in a chunk's text. "other" is a chunk that names a URL matching none of these.
SOURCE_PATTERNS: dict[str, re.Pattern[str]] = {
    "geo": re.compile(r"(?i:ncbi\.nlm\.nih\.gov/geo)|\bGSE\d{3,}\b|\bGPL\d{2,}\b"),
    "pmc": re.compile(
        r"pmc-oa-opendata|(?i:ncbi\.nlm\.nih\.gov/pmc)|db=pmc|\bPMC\d{5,}\b"
        r"|(?i:europepmc)|pmc_oa_api|pmc_cloud"
    ),
    "zenodo": re.compile(r"(?i:zenodo)"),
    "springer_esm": re.compile(r"static-content\.springer\.com|springer_esm"),
    "elsevier": re.compile(r"els-cdn\.com|(?i:sciencedirect)|(?i:elsevier)"),
    "elife": re.compile(r"(?i:elifesciences)|\beLife\b"),
    "github": re.compile(r"github\.com|githubusercontent\.com|git_repository|gitlab\."),
    "pride": re.compile(r"pride\.ebi\.ac\.uk|\bPXD\d{6}\b|\bPRIDE\b"),
}
SOURCE_TYPES: tuple[str, ...] = (*SOURCE_PATTERNS, "other")
URL = re.compile(r"https?://")

CITATION_KEY_ASSIGN = re.compile(
    r"^\w*CITATION_KEY\b[^=\n]*=\s*[\"']([A-Za-z][A-Za-z0-9]+)[\"']", re.M
)
PHENOTYPE_CLASS = re.compile(r"^class (\w+Phenotype)\(", re.M)
HEADING = re.compile(r"^(#{1,6})\s+(.*\S)")

# Top-level functions whose name says they fetch, pin or verify raw data belong to
# the overview unit; so do module-level statements that carry provenance.
RETRIEVAL_NAME = re.compile(
    r"download|fetch|retriev|deposit|mirror|raw|manifest|url|verify|sha256|pin", re.I
)
PROVENANCE_TEXT = re.compile(
    r"SourcedValue|ProvenanceGap|quote=|sha256|https?://|CITATION_KEY|_URL\b|RAW_"
)
# A script under experiments/database/scripts/ is a retrieval script when it is a
# per-dataset release check (how a release was fetched and inspected) or makes a
# network call.
RELEASE_SCRIPT_NAME = re.compile(
    r"_(release_checks|release_inventory|candidate_verdict|crosscheck)\.py$"
)
NETWORK_TEXT = re.compile(
    r"urllib|requests\.(get|post|head|Session)|\bcurl\b|\bwget\b|literature\.retrieve"
    r"|def (retrieve|download|fetch)|(retrieve|download|fetch)_\w+\("
)

LOADER_GLOB = "torchcell/datasets/**/*.py"
NOTE_GLOB = "notes/torchcell.datasets.*.md"
VERDICT_GLOB = "database/candidates/*.json"
MANIFEST_GLOB = "*/manifest.json"
LITERATURE_RETRIEVAL_GLOBS = (
    "torchcell/literature/retrieve*.py",
    "torchcell/literature/capture*.py",
    "torchcell/literature/manual_deposit.py",
)
DATABASE_SCRIPT_GLOB = "experiments/database/scripts/*.py"
POLICY_PATHS = (
    ".claude/skills/add-dataset/SKILL.md",
    ".claude/skills/db-constitution/SKILL.md",
    "notes/database.constitution.md",
)
# Raw-manifest roles listed as a count, not one block per file (page images of OCR).
COLLAPSED_ROLES = frozenset({"ocr_image", "ocr_layout"})

Line = tuple[int, str]
Unit = tuple[str, list[Line]]


class KnowledgeDocument(BaseModel):
    """One chunk of the corpus with the metadata a search filters and cites on."""

    model_config = ConfigDict(frozen=True)

    id: str
    kind: Kind
    path: str
    section: str
    lines: str
    text: str
    organism: list[str]
    citation_keys: list[str]
    sources: list[str]
    phenotypes: list[str]
    commit: str

    def index_row(self) -> dict[str, str]:
        """The row stored in the index; list fields are space-padded for LIKE."""
        return {
            "text": self.text,
            "kind": self.kind,
            "path": self.path,
            "section": self.section,
            "lines": self.lines,
            "organism": padded(self.organism),
            "citation_keys": padded(self.citation_keys),
            "sources": padded(self.sources),
            "phenotypes": padded(self.phenotypes),
            "commit": self.commit,
        }


def padded(values: Sequence[str]) -> str:
    """``['a', 'b']`` -> ``' a b '`` so ``col like '% a %'`` matches one value."""
    return f" {' '.join(values)} " if values else ""


def pack(lines: Sequence[Line], max_chars: int = MAX_CHARS) -> list[list[Line]]:
    """Pack numbered lines into chunks of at most ``max_chars`` characters.

    A line longer than ``max_chars`` is cut into pieces that keep its line number.
    Chunks holding only whitespace are dropped.
    """
    chunks: list[list[Line]] = []
    current: list[Line] = []
    size = 0
    for number, line in lines:
        for start in range(0, max(len(line), 1), max_chars):
            piece = line[start : start + max_chars]
            if current and size + len(piece) + 1 > max_chars:
                chunks.append(current)
                current, size = [], 0
            current.append((number, piece))
            size += len(piece) + 1
    if current:
        chunks.append(current)
    return [c for c in chunks if any(text.strip() for _, text in c)]


def line_ranges(numbers: Iterable[int]) -> str:
    """``[1, 2, 3, 7, 8]`` -> ``'1-3,7-8'``; a single line is ``'5'``."""
    ordered = sorted(set(numbers))
    spans: list[str] = []
    start = prev = ordered[0]
    for n in ordered[1:]:
        if n != prev + 1:
            spans.append(f"{start}-{prev}" if prev != start else str(start))
            start = n
        prev = n
    spans.append(f"{start}-{prev}" if prev != start else str(start))
    return ",".join(spans)


def numbered(text: str) -> list[Line]:
    """The lines of ``text`` with 1-based line numbers."""
    return [(i, line) for i, line in enumerate(text.splitlines(), start=1)]


def python_units(source: str) -> list[Unit]:
    """Split a module into its overview, one unit per class, and its helpers."""
    lines = source.splitlines()
    tree = ast.parse(source)
    overview: list[int] = []
    classes: list[tuple[str, list[int]]] = []
    helpers: list[int] = []
    for position, node in enumerate(tree.body):
        decorators = getattr(node, "decorator_list", [])
        start = min([node.lineno] + [d.lineno for d in decorators])
        end = node.end_lineno if node.end_lineno is not None else node.lineno
        span = list(range(start, end + 1))
        text = "\n".join(lines[start - 1 : end])
        if (
            position == 0
            and isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            overview.extend(range(1, end + 1))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        elif isinstance(node, ast.ClassDef):
            classes.append((f"class {node.name}", span))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            (overview if RETRIEVAL_NAME.search(node.name) else helpers).extend(span)
        elif PROVENANCE_TEXT.search(text):
            overview.extend(span)
        else:
            helpers.extend(span)
    units: list[tuple[str, list[int]]] = [("overview", overview), *classes]
    units.append(("helpers", helpers))
    return [
        (section, [(n, lines[n - 1]) for n in sorted(set(numbers))])
        for section, numbers in units
        if numbers
    ]


def markdown_units(text: str) -> list[Unit]:
    """One unit per heading (frontmatter skipped, fenced code never a heading)."""
    lines = numbered(text)
    if lines and lines[0][1].strip() == "---":
        close = next(
            i for i, (_, line) in enumerate(lines[1:], start=1) if line.strip() == "---"
        )
        lines = lines[close + 1 :]
    units: list[Unit] = []
    stack: list[tuple[int, str]] = []
    section = "top"
    current: list[Line] = []
    in_fence = False
    for number, line in lines:
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        match = None if in_fence else HEADING.match(line)
        if match:
            if current:
                units.append((section, current))
            level = len(match.group(1))
            stack = [(lvl, title) for lvl, title in stack if lvl < level]
            stack.append((level, match.group(2)))
            section = " > ".join(title for _, title in stack)
            current = []
        current.append((number, line))
    if current:
        units.append((section, current))
    return units


def compact(value: Any) -> str:
    """A JSON value on one line."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def render_raw_manifest(manifest: dict[str, Any]) -> list[Line]:
    """A raw-mirror manifest as readable lines: header, then one block per file."""
    out = [
        f"citation_key: {manifest['citation_key']}",
        f"doi: {manifest.get('doi')}",
        f"title: {manifest.get('title')}",
    ]
    if manifest.get("note"):
        out.append(f"note: {manifest['note']}")
    if manifest.get("si_data_sources"):
        out.append(f"si_data_sources: {compact(manifest['si_data_sources'])}")
    files = manifest["files"]
    collapsed: dict[str, int] = {}
    out.append(f"files: {len(files)}")
    for record in files:
        if record["role"] in COLLAPSED_ROLES:
            collapsed[record["role"]] = collapsed.get(record["role"], 0) + 1
            continue
        retrieval = record.get("retrieval") or {}
        out.append(
            f"- {record['path']} | role {record['role']} | method "
            f"{retrieval.get('method')} | retriever {retrieval.get('retriever')} | "
            f"{record.get('bytes')} bytes"
        )
        out.append(f"  source: {record.get('source')}")
        for key, value in (retrieval.get("params") or {}).items():
            out.append(
                f"  {key}: {value if isinstance(value, str) else compact(value)}"
            )
        if record.get("original_filename"):
            out.append(f"  original_filename: {record['original_filename']}")
        if record.get("processing"):
            out.append(f"  processing: {compact(record['processing'])}")
    for role, count in sorted(collapsed.items()):
        out.append(f"{role} files: {count} (not listed)")
    return list(enumerate(out, start=1))


def render_verdict(verdict: dict[str, Any]) -> list[Line]:
    """A candidate verdict as lines: identity, each gate's outcome, then details."""
    out = [
        f"{key}: {verdict.get(key)}"
        for key in (
            "citation_key",
            "row_name",
            "table",
            "source_kind",
            "aggregation",
            "derived_from_compendium",
            "zotero_item",
            "decided_at",
            "torchcell_commit",
        )
        if key in verdict
    ]
    out.append("gates:")
    for gate in verdict["gates"]:
        line = f"- {gate['gate']} {gate['outcome']}: {gate['reason']}"
        for key in ("blocked_kind", "issue"):
            if gate.get(key):
                line += f" [{key} {gate[key]}]"
        if gate.get("evidence"):
            line += f" evidence {compact(gate['evidence'])}"
        out.append(line)
    for key in ("g2", "g3", "g4_key", "g4_value", "g5"):
        if verdict.get(key) is not None:
            out.append(f"{key}: {compact(verdict[key])}")
    return list(enumerate(out, start=1))


def detect_sources(text: str) -> list[str]:
    """Source repository types the text names, in ``SOURCE_TYPES`` order."""
    found = [name for name, pattern in SOURCE_PATTERNS.items() if pattern.search(text)]
    if not found and URL.search(text):
        found.append("other")
    return found


def phenotype_names(schema_path: Path) -> list[str]:
    """Every ``class <Name>Phenotype(`` defined at top level of the schema module."""
    return sorted(set(PHENOTYPE_CLASS.findall(schema_path.read_text())))


def citation_keys_in(source: str) -> list[str]:
    """Citation keys a module declares in ``*CITATION_KEY = "..."`` assignments."""
    return list(dict.fromkeys(CITATION_KEY_ASSIGN.findall(source)))


def path_organisms(path: str) -> list[str]:
    """Organisms named by a path segment (``/ecoli/``) or a dotted note name."""
    return [org for org in ORGANISMS if f"/{org}/" in path or f".{org}." in path]


def word_regex(words: Iterable[str]) -> re.Pattern[str] | None:
    """One whole-word alternation over ``words``, or None when there are none."""
    ordered = sorted(set(words), key=len, reverse=True)
    if not ordered:
        return None
    return re.compile(r"\b(" + "|".join(map(re.escape, ordered)) + r")\b")


class CorpusContext(BaseModel):
    """What every chunk is tagged against: the vocabulary and the key maps."""

    commit: str
    phenotypes: list[str]
    known_keys: list[str]
    key_organisms: dict[str, list[str]]


def build_documents(
    kind: Kind,
    path: str,
    units: Sequence[Unit],
    context: CorpusContext,
    *,
    keys: Sequence[str] = (),
    organisms: Sequence[str] = (),
    with_lines: bool = True,
) -> list[KnowledgeDocument]:
    """Chunk the units of one file into documents tagged with their metadata.

    ``keys`` and ``organisms`` are the file's own (every chunk carries them); keys
    the chunk text names and their organisms are added per chunk.
    """
    phenotype_re = word_regex(context.phenotypes)
    key_re = word_regex(context.known_keys)
    docs: list[KnowledgeDocument] = []
    for section, unit_lines in units:
        chunks = pack(unit_lines)
        for part, chunk in enumerate(chunks, start=1):
            body = "\n".join(text for _, text in chunk)
            chunk_keys = list(
                dict.fromkeys([*keys, *(key_re.findall(body) if key_re else [])])
            )
            chunk_orgs = list(organisms) or [
                org
                for org in ORGANISMS
                if any(org in context.key_organisms.get(k, []) for k in chunk_keys)
            ]
            label = section if len(chunks) == 1 else f"{section} ({part}/{len(chunks)})"
            header = f"{kind} {path} | {label}"
            if chunk_keys:
                header += f" | {' '.join(chunk_keys[:3])}"
            text = f"{header}\n{body}"
            docs.append(
                KnowledgeDocument(
                    id=f"{kind}:{path}#{len(docs)}",
                    kind=kind,
                    path=path,
                    section=label,
                    lines=line_ranges(n for n, _ in chunk) if with_lines else "",
                    text=text,
                    organism=chunk_orgs,
                    citation_keys=chunk_keys,
                    sources=detect_sources(body),
                    phenotypes=sorted(set(phenotype_re.findall(body)))
                    if phenotype_re
                    else [],
                    commit=context.commit,
                )
            )
    return docs


def retrieval_script_paths(repo: Path) -> list[Path]:
    """Literature retrievers, plus database release checks and network scripts."""
    paths = [p for pattern in LITERATURE_RETRIEVAL_GLOBS for p in repo.glob(pattern)]
    paths += [
        p
        for p in repo.glob(DATABASE_SCRIPT_GLOB)
        if RELEASE_SCRIPT_NAME.search(p.name) or NETWORK_TEXT.search(p.read_text())
    ]
    return sorted(set(paths))


def loader_paths(repo: Path) -> list[Path]:
    """Every module under ``torchcell/datasets/`` except package ``__init__`` files."""
    return sorted(p for p in repo.glob(LOADER_GLOB) if p.name != "__init__.py")


def corpus_context(repo: Path, raw_root: Path, commit: str) -> CorpusContext:
    """Collect the phenotype vocabulary, the known citation keys and their organisms."""
    key_organisms: dict[str, list[str]] = {}
    for path in loader_paths(repo):
        for key in citation_keys_in(path.read_text()):
            orgs = key_organisms.setdefault(key, [])
            orgs.extend(o for o in path_organisms(path.as_posix()) if o not in orgs)
    known = set(key_organisms)
    known |= {p.stem for p in repo.glob(VERDICT_GLOB)}
    known |= {p.parent.name for p in raw_root.glob(MANIFEST_GLOB)}
    return CorpusContext(
        commit=commit,
        phenotypes=phenotype_names(repo / "torchcell/datamodels/schema.py"),
        known_keys=sorted(known),
        key_organisms=key_organisms,
    )


def note_keys(note_name: str, module_keys: dict[str, list[str]]) -> list[str]:
    """Citation keys of the loader whose dotted module name prefixes the note name."""
    matches = [
        dotted
        for dotted in module_keys
        if note_name == dotted or note_name.startswith(dotted + ".")
    ]
    return module_keys[max(matches, key=len)] if matches else []


def collect_corpus(repo: Path, raw_root: Path, commit: str) -> list[KnowledgeDocument]:
    """Every document of the corpus, in kind order then path order."""
    context = corpus_context(repo, raw_root, commit)
    docs: list[KnowledgeDocument] = []
    module_keys: dict[str, list[str]] = {}
    for path in loader_paths(repo):
        rel = path.relative_to(repo).as_posix()
        source = path.read_text()
        keys = citation_keys_in(source)
        module_keys[rel.removesuffix(".py").replace("/", ".")] = keys
        docs += build_documents(
            "loader",
            rel,
            python_units(source),
            context,
            keys=keys,
            organisms=path_organisms(rel),
        )
    for path in sorted(repo.glob(NOTE_GLOB)):
        rel = path.relative_to(repo).as_posix()
        docs += build_documents(
            "note",
            rel,
            markdown_units(path.read_text()),
            context,
            keys=note_keys(path.stem, module_keys),
            organisms=path_organisms(path.stem + "."),
        )
    for path in sorted(repo.glob(VERDICT_GLOB)):
        verdict = json.loads(path.read_text())
        docs += build_documents(
            "verdict",
            path.relative_to(repo).as_posix(),
            [("verdict", render_verdict(verdict))],
            context,
            keys=[verdict["citation_key"]],
            with_lines=False,
        )
    for path in sorted(raw_root.glob(MANIFEST_GLOB)):
        manifest = json.loads(path.read_text())
        docs += build_documents(
            "raw_manifest",
            path.as_posix(),
            [("manifest", render_raw_manifest(manifest))],
            context,
            keys=[manifest["citation_key"]],
            with_lines=False,
        )
    for path in retrieval_script_paths(repo):
        rel = path.relative_to(repo).as_posix()
        docs += build_documents(
            "retrieval_script", rel, python_units(path.read_text()), context
        )
    for rel in POLICY_PATHS:
        docs += build_documents(
            "policy", rel, markdown_units((repo / rel).read_text()), context
        )
    return docs
