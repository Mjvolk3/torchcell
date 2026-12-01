# torchcell/knowledge_index/search_index.py
# [[torchcell.knowledge_index.search_index]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/knowledge_index/search_index.py
# Test file: tests/torchcell/knowledge_index/test_search_index.py
"""Build and search the hybrid txtai index over the knowledge corpus.

The index is dense (``BAAI/bge-base-en-v1.5``) plus BM25, with SQLite content so
every metadata filter is SQL. BGE is an asymmetric retriever: documents are embedded
bare and queries behind ``QUERY_INSTRUCTION``, which txtai applies to the dense side
only. Each build lands in its own directory under ``<root>/builds/`` beside a
pydantic :class:`IndexManifest`, and the ``<root>/current`` symlink is swapped onto it
in one rename, so a reader never sees a half-written index and nothing is deleted.

txtai is imported inside the two functions that need it; the rest of the module
(SQL, collapsing, excerpts, formatting, the manifest) runs without it.
"""

import importlib.metadata
import os
import re
import subprocess
import time
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from torchcell.knowledge_index.corpus import KINDS, Kind, KnowledgeDocument

INDEX_DIRNAME = "torchcell-knowledge-index"
DEFAULT_MODEL = "BAAI/bge-base-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
# Hits the dense and BM25 stages return before the SQL metadata filters apply; the
# corpus is about 10k chunks, so this keeps a narrow filter from starving.
CANDIDATES = 1000
COLUMNS = (
    "id",
    "text",
    "score",
    "kind",
    "path",
    "section",
    "lines",
    "organism",
    "citation_keys",
    "sources",
    "phenotypes",
)
LIKE_FILTERS = ("sources", "organism", "citation_keys", "phenotypes")
STOPWORDS = frozenset(
    "the and for with how was were what did from into which that this are per".split()
)
EXCERPT_CHARS = 220


class IndexManifest(BaseModel):
    """What a build embedded, with what, from which tree, and how long it took."""

    model_config = ConfigDict(frozen=True)

    model: str
    query_instruction: str
    hybrid: bool
    documents: int
    files_per_kind: dict[str, int]
    chunks_per_kind: dict[str, int]
    built_at: datetime
    build_seconds: float
    git_commit: str
    git_dirty: bool
    repo: str
    raw_root: str
    txtai_version: str


class SearchFilters(BaseModel):
    """Equality filter on kind; whole-value filters on the list-valued columns."""

    kind: Kind | None = None
    sources: str | None = None
    organism: str | None = None
    citation_keys: str | None = None
    phenotypes: str | None = None


class SearchHit(BaseModel):
    """One result row, projected from the index."""

    score: float
    kind: str
    path: str
    section: str
    lines: str
    organism: list[str]
    citation_keys: list[str]
    sources: list[str]
    text: str


def git_state(repo: Path) -> tuple[str, bool]:
    """HEAD of ``repo`` and whether its tree has uncommitted or untracked changes."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    return git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))


def corpus_counts(
    docs: Iterable[KnowledgeDocument],
) -> tuple[dict[str, int], dict[str, int]]:
    """Files and chunks per kind, every kind present (zero when empty)."""
    files: dict[str, set[str]] = {kind: set() for kind in KINDS}
    chunks: dict[str, int] = dict.fromkeys(KINDS, 0)
    for doc in docs:
        files[doc.kind].add(doc.path)
        chunks[doc.kind] += 1
    return {kind: len(paths) for kind, paths in files.items()}, chunks


def search_sql(filters: SearchFilters, limit: int) -> tuple[str, dict[str, str]]:
    """The txtai SQL and its bound parameters for one filtered similarity query."""
    clauses = [f"similar(:query, {CANDIDATES})"]
    params: dict[str, str] = {}
    if filters.kind is not None:
        clauses.append("kind = :kind")
        params["kind"] = filters.kind
    for column in LIKE_FILTERS:
        value = getattr(filters, column)
        if value is not None:
            clauses.append(f"{column} like :{column}")
            params[column] = f"% {value} %"
    where = " and ".join(clauses)
    return f"select {', '.join(COLUMNS)} from txtai where {where} limit {limit}", params


def to_hit(row: dict[str, Any]) -> SearchHit:
    """Project a raw txtai row (space-padded list columns) into a :class:`SearchHit`."""
    return SearchHit(
        score=float(row["score"]),
        kind=row["kind"],
        path=row["path"],
        section=row["section"],
        lines=row["lines"],
        organism=(row["organism"] or "").split(),
        citation_keys=(row["citation_keys"] or "").split(),
        sources=(row["sources"] or "").split(),
        text=row["text"],
    )


def collapse(hits: Iterable[SearchHit], k: int, all_chunks: bool) -> list[SearchHit]:
    """The first ``k`` hits, keeping only the best chunk per path unless ``all_chunks``."""
    kept: list[SearchHit] = []
    seen: set[str] = set()
    for hit in hits:
        if not all_chunks and hit.path in seen:
            continue
        seen.add(hit.path)
        kept.append(hit)
        if len(kept) == k:
            break
    return kept


def excerpt(text: str, query: str, width: int = EXCERPT_CHARS) -> str:
    """The body line sharing the most query words, stripped and cut to ``width``.

    The first line of a chunk is its header and is never the excerpt. With no shared
    word the first non-blank body line is returned.
    """
    words = set(re.findall(r"[a-z0-9_]{3,}", query.lower())) - STOPWORDS
    body = [line.strip() for line in text.splitlines()[1:] if line.strip()]
    if not body:
        return ""
    best = max(body, key=lambda line: sum(w in line.lower() for w in words))
    return best[:width]


def format_hits(hits: list[SearchHit], query: str) -> str:
    """Plain-text result list: rank, kind, score, path:lines, section, tags, excerpt."""
    if not hits:
        return "no hits"
    out: list[str] = []
    for rank, hit in enumerate(hits, start=1):
        where = f"{hit.path}:{hit.lines}" if hit.lines else hit.path
        out.append(f"{rank}. {hit.kind}  {hit.score:.3f}  {where}  [{hit.section}]")
        tags = [
            " ".join(hit.citation_keys[:2]),
            " ".join(hit.organism),
            " ".join(hit.sources),
        ]
        if any(tags):
            out.append("   " + " | ".join(t if t else "-" for t in tags))
        out.append(f"   > {excerpt(hit.text, query)}")
    return "\n".join(out)


def point_current(root: Path, build_dir: Path) -> None:
    """Swap ``<root>/current`` onto ``build_dir`` in one rename."""
    tmp = root / ".current.tmp"
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(build_dir.relative_to(root))
    os.replace(tmp, root / "current")


def read_manifest(root: Path) -> IndexManifest:
    """The manifest of the build ``<root>/current`` points at."""
    return IndexManifest.model_validate_json(
        (root / "current" / "manifest.json").read_text()
    )


def build_index(
    docs: list[KnowledgeDocument], root: Path, *, model: str, repo: Path, raw_root: Path
) -> Path:
    """Embed ``docs`` into a new build under ``<root>/builds/`` and make it current."""
    from txtai import Embeddings

    started = time.monotonic()
    commit, dirty = git_state(repo)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    build_dir = root / "builds" / f"{stamp}-{commit[:10]}"
    build_dir.mkdir(parents=True)
    embeddings = Embeddings(
        path=model,
        content=True,
        hybrid=True,
        instructions={"query": QUERY_INSTRUCTION, "data": ""},
    )
    embeddings.index((doc.id, doc.index_row(), None) for doc in docs)
    embeddings.save(str(build_dir / "index"))
    files, chunks = corpus_counts(docs)
    manifest = IndexManifest(
        model=model,
        query_instruction=QUERY_INSTRUCTION,
        hybrid=True,
        documents=len(docs),
        files_per_kind=files,
        chunks_per_kind=chunks,
        built_at=datetime.now(UTC),
        build_seconds=round(time.monotonic() - started, 1),
        git_commit=commit,
        git_dirty=dirty,
        repo=str(repo),
        raw_root=str(raw_root),
        txtai_version=importlib.metadata.version("txtai"),
    )
    (build_dir / "manifest.json").write_text(manifest.model_dump_json(indent=1) + "\n")
    point_current(root, build_dir)
    return build_dir


def search(
    root: Path, query: str, *, k: int, filters: SearchFilters, all_chunks: bool = False
) -> list[SearchHit]:
    """The top ``k`` hits for ``query`` in the current build, filtered and collapsed."""
    from txtai import Embeddings

    embeddings = Embeddings()
    embeddings.load(str(root / "current" / "index"))
    sql, params = search_sql(filters, limit=k * 10)
    rows = embeddings.search(sql, parameters={"query": query, **params})
    return collapse((to_hit(row) for row in rows), k, all_chunks)
