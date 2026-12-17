# tests/torchcell/knowledge_index/test_knowledge_index_main.py
# [[tests.torchcell.knowledge_index.test_knowledge_index_main]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/knowledge_index/test_knowledge_index_main.py
"""``python -m torchcell.knowledge_index`` wiring: arguments reach the right call.

The embedding and search functions are replaced by recorders here (txtai is not a
torchcell dependency); ``test_search_index.py`` exercises them for real where txtai
is installed.
"""

import shlex
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import torchcell.knowledge_index.__main__ as cli
from tests.torchcell.knowledge_index._toy_corpus import KEY, build_toy
from torchcell.knowledge_index import AGENT_BRIEF
from torchcell.knowledge_index.search_index import (
    IndexManifest,
    SearchFilters,
    SearchHit,
)

COUNTS = [
    "loader: 1 files, 3 chunks",
    "note: 1 files, 3 chunks",
    "verdict: 1 files, 1 chunks",
    "raw_manifest: 1 files, 1 chunks",
    "retrieval_script: 3 files, 4 chunks",
    "policy: 3 files, 6 chunks",
]


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))
    return tmp_path / "data"


def test_build_dry_run_prints_counts(
    tmp_path: Path, data_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, raw = build_toy(tmp_path)
    args = ["build", "--repo", str(repo), "--raw-root", str(raw), "--dry-run"]
    assert cli.main(args) == 0
    assert capsys.readouterr().out.splitlines() == COUNTS
    assert not (data_root / "torchcell-knowledge-index").exists()


def test_build_embeds_under_data_root(
    tmp_path: Path,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo, _ = build_toy(tmp_path)
    (data_root / "torchcell-raw").mkdir(parents=True)
    calls: list[dict[str, Any]] = []

    def fake_build(docs: list[Any], root: Path, **kw: Any) -> Path:
        calls.append({"n": len(docs), "root": root, **kw})
        return root / "builds" / "b"

    monkeypatch.setattr(cli, "build_index", fake_build)
    assert cli.main(["build", "--repo", str(repo), "--model", "m"]) == 0
    root = data_root / "torchcell-knowledge-index"
    assert calls == [
        {
            "n": 17,
            "root": root,
            "model": "m",
            "repo": repo.resolve(),
            "raw_root": data_root / "torchcell-raw",
        }
    ]
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == f"built 17 chunks -> {root / 'builds' / 'b'}"


def test_search_passes_filters(
    tmp_path: Path,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[tuple[Path, str, dict[str, Any]]] = []
    found = SearchHit(
        score=0.5,
        kind="loader",
        path="p.py",
        section="overview",
        lines="1",
        organism=[],
        citation_keys=[],
        sources=[],
        text="h\nGEO tar",
    )

    def fake_search(root: Path, query: str, **kw: Any) -> list[SearchHit]:
        calls.append((root, query, kw))
        return [found]

    monkeypatch.setattr(cli, "search", fake_search)
    argv = [
        "--root",
        str(tmp_path / "idx"),
        "search",
        "GEO tar",
        "-k",
        "3",
        "--kind",
        "loader",
        "--source",
        "geo",
        "--organism",
        "ecoli",
        "--key",
        KEY,
        "--phenotype",
        "FitnessPhenotype",
        "--all-chunks",
    ]
    assert cli.main(argv) == 0
    assert calls == [
        (
            tmp_path / "idx",
            "GEO tar",
            {
                "k": 3,
                "filters": SearchFilters(
                    kind="loader",
                    sources="geo",
                    organism="ecoli",
                    citation_keys=KEY,
                    phenotypes="FitnessPhenotype",
                ),
                "all_chunks": True,
            },
        )
    ]
    assert capsys.readouterr().out.splitlines() == [
        "1. loader  0.500  p.py:1  [overview]",
        "   > GEO tar",
    ]


def test_info_prints_the_current_manifest(
    data_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    build = data_root / "torchcell-knowledge-index" / "builds" / "b"
    build.mkdir(parents=True)
    manifest = IndexManifest(
        model="m",
        query_instruction="q: ",
        hybrid=True,
        documents=1,
        files_per_kind={"loader": 1},
        chunks_per_kind={"loader": 1},
        built_at=datetime(2026, 1, 1, tzinfo=UTC),
        build_seconds=2.0,
        git_commit="abc",
        git_dirty=True,
        repo="/r",
        raw_root="/raw",
        txtai_version="9",
    )
    (build / "manifest.json").write_text(manifest.model_dump_json())
    (data_root / "torchcell-knowledge-index" / "current").symlink_to(
        Path("builds") / "b"
    )
    assert cli.main(["info"]) == 0
    assert IndexManifest.model_validate_json(capsys.readouterr().out) == manifest


def test_agent_brief_examples_parse_with_the_cli() -> None:
    text = AGENT_BRIEF.read_text()
    prefix = "bash scripts/knowledge_index.sh "
    examples = [
        shlex.split(line.strip().removeprefix(prefix))
        for line in text.splitlines()
        if line.strip().startswith(prefix)
    ]
    assert len(examples) == 3
    parsed = [cli.parser().parse_args(argv) for argv in examples]
    assert [(a.command, a.kind, a.source) for a in parsed] == [
        ("search", "raw_manifest", None),
        ("search", "loader", None),
        ("search", None, "other"),
    ]
    assert "A hit is a pointer, not a source." in text
