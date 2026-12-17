# tests/torchcell/knowledge_index/test_search_index.py
# [[tests.torchcell.knowledge_index.test_search_index]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/knowledge_index/test_search_index.py
"""SQL, projection, collapsing, excerpts, the manifest and the current-build swap.

The last test builds and searches a real txtai index over the toy corpus with the
cached ``all-MiniLM-L6-v2`` model; it runs only where txtai is importable (the thesis
env via ``scripts/knowledge_index.sh``), since txtai is not a torchcell dependency.
"""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from tests.torchcell.knowledge_index._toy_corpus import KEY, build_toy
from torchcell.knowledge_index.corpus import collect_corpus
from torchcell.knowledge_index.search_index import (
    CANDIDATES,
    IndexManifest,
    SearchFilters,
    SearchHit,
    collapse,
    corpus_counts,
    excerpt,
    format_hits,
    git_state,
    point_current,
    read_manifest,
    search_sql,
    to_hit,
)

SELECT = (
    "select id, text, score, kind, path, section, lines, organism, citation_keys,"
    " sources, phenotypes from txtai where "
)


def hit(path: str, score: float = 0.5, **kw: Any) -> SearchHit:
    fields = {
        "score": score,
        "kind": "loader",
        "path": path,
        "section": "overview",
        "lines": "1-4",
        "organism": ["scerevisiae"],
        "citation_keys": [KEY],
        "sources": ["geo"],
        "text": "header\nfirst line\nGEO tar pinned by sha256",
    }
    fields.update(kw)
    return SearchHit.model_validate(fields)


def test_search_sql_without_filters() -> None:
    sql, params = search_sql(SearchFilters(), limit=50)
    assert sql == SELECT + f"similar(:query, {CANDIDATES}) limit 50"
    assert params == {}


def test_search_sql_with_every_filter() -> None:
    filters = SearchFilters(
        kind="loader",
        sources="geo",
        organism="ecoli",
        citation_keys=KEY,
        phenotypes="FitnessPhenotype",
    )
    sql, params = search_sql(filters, limit=10)
    assert sql == SELECT + (
        f"similar(:query, {CANDIDATES}) and kind = :kind and sources like :sources"
        " and organism like :organism and citation_keys like :citation_keys"
        " and phenotypes like :phenotypes limit 10"
    )
    assert params == {
        "kind": "loader",
        "sources": "% geo %",
        "organism": "% ecoli %",
        "citation_keys": f"% {KEY} %",
        "phenotypes": "% FitnessPhenotype %",
    }


def test_to_hit_splits_padded_columns_and_reads_null_as_empty() -> None:
    row = {
        "score": "0.25",
        "kind": "note",
        "path": "notes/a.md",
        "section": "A",
        "lines": "3-9",
        "organism": None,
        "citation_keys": " k1 k2 ",
        "sources": "",
        "text": "t",
    }
    assert to_hit(row) == SearchHit(
        score=0.25,
        kind="note",
        path="notes/a.md",
        section="A",
        lines="3-9",
        organism=[],
        citation_keys=["k1", "k2"],
        sources=[],
        text="t",
    )


def test_collapse_keeps_best_chunk_per_path() -> None:
    hits = [hit("a", 0.9), hit("a", 0.8), hit("b", 0.7), hit("c", 0.6)]
    assert [(h.path, h.score) for h in collapse(hits, 2, all_chunks=False)] == [
        ("a", 0.9),
        ("b", 0.7),
    ]
    assert [(h.path, h.score) for h in collapse(hits, 3, all_chunks=True)] == [
        ("a", 0.9),
        ("a", 0.8),
        ("b", 0.7),
    ]


def test_excerpt_picks_the_line_with_most_query_words() -> None:
    text = "loader x | overview\nimport json\nthe GEO tar is pinned by sha256\nGEO only"
    assert (
        excerpt(text, "how was the GEO tar pinned") == "the GEO tar is pinned by sha256"
    )
    assert excerpt(text, "zzz") == "import json"
    assert excerpt(text, "GEO", width=5) == "the G"
    assert excerpt("header only", "GEO") == ""


def test_format_hits() -> None:
    hits = [
        hit("torchcell/a.py", 0.71234),
        hit("raw/manifest.json", lines="", organism=[], citation_keys=[], sources=[]),
    ]
    assert format_hits(hits, "GEO tar sha256") == "\n".join(
        [
            "1. loader  0.712  torchcell/a.py:1-4  [overview]",
            f"   {KEY} | scerevisiae | geo",
            "   > GEO tar pinned by sha256",
            "2. loader  0.500  raw/manifest.json  [overview]",
            "   > GEO tar pinned by sha256",
        ]
    )
    assert format_hits([], "q") == "no hits"


def test_corpus_counts_and_git_state(tmp_path: Path) -> None:
    repo, raw = build_toy(tmp_path)
    commit, dirty = git_state(repo)
    assert len(commit) == 40
    assert dirty is False
    (repo / "untracked.txt").write_text("x")
    assert git_state(repo) == (commit, True)
    files, chunks = corpus_counts(collect_corpus(repo, raw, commit))
    assert files == {
        "loader": 1,
        "note": 1,
        "verdict": 1,
        "raw_manifest": 1,
        "retrieval_script": 3,
        "policy": 3,
    }
    assert chunks == {
        "loader": 3,
        "note": 3,
        "verdict": 1,
        "raw_manifest": 1,
        "retrieval_script": 4,
        "policy": 6,
    }


def manifest(commit: str) -> IndexManifest:
    return IndexManifest(
        model="m",
        query_instruction="q: ",
        hybrid=True,
        documents=2,
        files_per_kind={"loader": 1},
        chunks_per_kind={"loader": 2},
        built_at=datetime(2026, 1, 1, tzinfo=UTC),
        build_seconds=1.5,
        git_commit=commit,
        git_dirty=False,
        repo="/r",
        raw_root="/raw",
        txtai_version="9",
    )


def test_point_current_swaps_between_builds(tmp_path: Path) -> None:
    for name in ("one", "two"):
        build = tmp_path / "builds" / name
        build.mkdir(parents=True)
        (build / "manifest.json").write_text(manifest(name).model_dump_json())
        point_current(tmp_path, build)
        assert (tmp_path / "current").readlink() == Path("builds") / name
        assert read_manifest(tmp_path) == manifest(name)
    assert not (tmp_path / ".current.tmp").exists()
    assert sorted(p.name for p in (tmp_path / "builds").iterdir()) == ["one", "two"]


def test_build_and_search_toy_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("txtai")
    from torchcell.knowledge_index.search_index import build_index, search

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    repo, raw = build_toy(tmp_path)
    commit, _ = git_state(repo)
    docs = collect_corpus(repo, raw, commit)
    root = tmp_path / "index"
    model = "sentence-transformers/all-MiniLM-L6-v2"
    build_dir = build_index(docs, root, model=model, repo=repo, raw_root=raw)
    assert build_dir.parent == root / "builds"
    built = read_manifest(root)
    assert (built.model, built.documents, built.git_commit) == (model, 18, commit)
    assert built.chunks_per_kind["retrieval_script"] == 4

    hits = search(
        root, "GEO series supplementary tar", k=3, filters=SearchFilters(kind="loader")
    )
    assert [h.path for h in hits] == ["torchcell/datasets/scerevisiae/toy2020.py"]
    assert hits[0].section == "overview"

    zenodo = search(
        root,
        "zenodo record",
        k=10,
        filters=SearchFilters(sources="zenodo"),
        all_chunks=True,
    )
    assert sorted((h.kind, h.section) for h in zenodo) == [
        ("note", "Toy 2020 > 2026.01.01 - Retrieval"),
        ("raw_manifest", "manifest"),
        ("retrieval_script", "overview"),
    ]
    blocked = search(
        root, "supplement behind nature.com 403", k=1, filters=SearchFilters()
    )
    assert [h.kind for h in blocked] == ["verdict"]
