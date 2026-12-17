# tests/torchcell/knowledge_index/test_corpus.py
# [[tests.torchcell.knowledge_index.test_corpus]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/knowledge_index/test_corpus.py
"""The corpus builder on a toy repo holding one file of every kind."""

from collections import Counter
from pathlib import Path

import pytest

from tests.torchcell.knowledge_index._toy_corpus import (
    KEY,
    LOADER,
    MANIFEST,
    VERDICT,
    build_toy,
)
from torchcell.knowledge_index.corpus import (
    KnowledgeDocument,
    collect_corpus,
    detect_sources,
    line_ranges,
    markdown_units,
    note_keys,
    pack,
    padded,
    python_units,
    render_raw_manifest,
    render_verdict,
    word_regex,
)

LOADER_PATH = "torchcell/datasets/scerevisiae/toy2020.py"


@pytest.fixture
def corpus(tmp_path: Path) -> list[KnowledgeDocument]:
    repo, raw = build_toy(tmp_path)
    return collect_corpus(repo, raw, "c0ffee")


def test_pack_splits_on_budget_and_cuts_long_lines() -> None:
    lines = [(1, "a" * 4), (2, "b" * 4), (3, "  "), (4, "c" * 12)]
    assert pack(lines, max_chars=10) == [
        [(1, "aaaa"), (2, "bbbb")],
        [(4, "cccccccccc")],
        [(4, "cc")],
    ]


def test_pack_keeps_an_empty_line_inside_a_chunk() -> None:
    assert pack([(1, "x"), (2, ""), (3, "y")], max_chars=10) == [
        [(1, "x"), (2, ""), (3, "y")]
    ]


def test_line_ranges() -> None:
    assert line_ranges([8, 1, 2, 3, 7, 3]) == "1-3,7-8"
    assert line_ranges([5]) == "5"
    assert line_ranges([1, 3]) == "1,3"


def test_padded() -> None:
    assert padded(["geo", "pmc"]) == " geo pmc "
    assert padded([]) == ""


def test_word_regex_is_whole_word_and_none_when_empty() -> None:
    pattern = word_regex(["abc", "abcd"])
    assert pattern is not None
    assert pattern.findall("abcd abc xabc") == ["abcd", "abc"]
    assert word_regex([]) is None


def test_python_units_group_overview_classes_and_helpers() -> None:
    units = python_units(LOADER)
    assert [(section, [n for n, _ in lines]) for section, lines in units] == [
        ("overview", [1, 2, 3, 4, 8, 9, 13, 14]),
        ("class ToyDataset", [17, 18, 19, 20]),
        ("helpers", [10, 23, 24]),
    ]


def test_python_units_attach_decorators_and_skip_empty_units() -> None:
    source = "import os\n\n\n@decorate\ndef work():\n    return 1\n"
    assert python_units(source) == [
        ("helpers", [(4, "@decorate"), (5, "def work():"), (6, "    return 1")])
    ]


def test_markdown_units_skip_frontmatter_and_fenced_hashes() -> None:
    text = "---\nid: x\n---\n# A\nbody\n```\n# code\n```\n## B\nmore\n# C\n"
    assert [(s, [n for n, _ in lines]) for s, lines in markdown_units(text)] == [
        ("A", [4, 5, 6, 7, 8]),
        ("A > B", [9, 10]),
        ("C", [11]),
    ]


def test_render_raw_manifest_lists_files_and_collapses_ocr_images() -> None:
    assert [line for _, line in render_raw_manifest(MANIFEST)] == [
        f"citation_key: {KEY}",
        "doi: 10.1/toy",
        "title: Toy paper",
        "note: Deposited by hand.",
        "files: 3",
        "- data/table.xlsx | role raw_data | method zenodo | retriever curl | 10 bytes",
        "  source: https://zenodo.org/records/1/files/table.xlsx",
        "  command: curl -L -o data/table.xlsx URL",
        "  ids: [1,2]",
        "  original_filename: Table S1.xlsx",
        "ocr_image files: 2 (not listed)",
    ]


def test_render_raw_manifest_si_sources_and_processing() -> None:
    manifest = {
        "citation_key": "k",
        "si_data_sources": [{"file": "s1"}],
        "files": [
            {
                "path": "p",
                "role": "si_data",
                "source": None,
                "retrieval": None,
                "processing": {"tool": "pypdf"},
            }
        ],
    }
    assert [line for _, line in render_raw_manifest(manifest)] == [
        "citation_key: k",
        "doi: None",
        "title: None",
        'si_data_sources: [{"file":"s1"}]',
        "files: 1",
        "- p | role si_data | method None | retriever None | None bytes",
        "  source: None",
        '  processing: {"tool":"pypdf"}',
    ]


def test_render_verdict() -> None:
    assert [line for _, line in render_verdict(VERDICT)] == [
        f"citation_key: {KEY}",
        "row_name: Toy 2020",
        "table: yeast",
        "source_kind: primary",
        "aggregation: None",
        "decided_at: 2026-01-01",
        "gates:",
        "- G1 pass: primary",
        "- G3 blocked: supplement behind nature.com 403 [blocked_kind manual_deposit]"
        ' [issue 12] evidence ["si.xlsx"]',
        'g2: {"branch":"assembly_set"}',
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("see GSE4654 and GPL3588", ["geo"]),
        ("https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi", ["geo"]),
        ("PMC3404734 via pmc-oa-opendata", ["pmc"]),
        ("https://zenodo.org/records/1 and github.com/x", ["zenodo", "github"]),
        ("https://static-content.springer.com/esm/a.xlsx", ["springer_esm"]),
        ("https://ars.els-cdn.com/x.xlsx", ["elsevier"]),
        ("https://cdn.elifesciences.org/x", ["elife"]),
        ("PXD012345", ["pride"]),
        ("https://www.science.org/doi/10.1126/x", ["other"]),
        ("no url, gse lowercase", []),
    ],
)
def test_detect_sources(text: str, expected: list[str]) -> None:
    assert detect_sources(text) == expected


def test_note_keys_take_the_longest_module_prefix() -> None:
    modules = {"a.b": ["k1"], "a.b.c": ["k2"]}
    assert note_keys("a.b.c.extra", modules) == ["k2"]
    assert note_keys("a.b", modules) == ["k1"]
    assert note_keys("a.bc", modules) == []


def test_corpus_counts_per_kind(corpus: list[KnowledgeDocument]) -> None:
    assert Counter(d.kind for d in corpus) == {
        "loader": 3,
        "note": 3,
        "verdict": 1,
        "raw_manifest": 1,
        "retrieval_script": 4,
        "policy": 6,
    }
    assert len({d.id for d in corpus}) == 18
    assert {d.commit for d in corpus} == {"c0ffee"}


def test_loader_documents(corpus: list[KnowledgeDocument]) -> None:
    loader = [d for d in corpus if d.kind == "loader"]
    assert [(d.id, d.section, d.lines) for d in loader] == [
        (f"loader:{LOADER_PATH}#0", "overview", "1-4,8-9,13-14"),
        (f"loader:{LOADER_PATH}#1", "class ToyDataset", "17-20"),
        (f"loader:{LOADER_PATH}#2", "helpers", "10,23-24"),
    ]
    assert {tuple(d.citation_keys) for d in loader} == {(KEY,)}
    assert {tuple(d.organism) for d in loader} == {("scerevisiae",)}
    assert [d.sources for d in loader] == [["geo"], [], []]
    assert [d.phenotypes for d in loader] == [[], ["FitnessPhenotype"], []]
    assert loader[0].text.splitlines()[0] == f"loader {LOADER_PATH} | overview | {KEY}"


def test_note_documents(corpus: list[KnowledgeDocument]) -> None:
    notes = [d for d in corpus if d.kind == "note"]
    assert [(d.section, d.lines, d.sources, d.phenotypes) for d in notes] == [
        ("Toy 2020", "6-9", [], []),
        ("Toy 2020 > 2026.01.01 - Retrieval", "10-16", ["zenodo"], []),
        (
            "Toy 2020 > 2026.01.01 - Retrieval > Pinning",
            "17-19",
            [],
            ["GeneInteractionPhenotype"],
        ),
    ]
    # The note names otherGammaDelta2019, which has no manifest, verdict or loader.
    assert {tuple(d.citation_keys) for d in notes} == {(KEY,)}
    assert {tuple(d.organism) for d in notes} == {("scerevisiae",)}


def test_verdict_and_manifest_documents(
    corpus: list[KnowledgeDocument], tmp_path: Path
) -> None:
    (verdict,) = [d for d in corpus if d.kind == "verdict"]
    assert verdict.path == f"database/candidates/{KEY}.json"
    assert (verdict.lines, verdict.organism, verdict.sources) == (
        "",
        ["scerevisiae"],
        [],
    )
    (manifest,) = [d for d in corpus if d.kind == "raw_manifest"]
    assert manifest.path == (tmp_path / "raw" / KEY / "manifest.json").as_posix()
    assert manifest.sources == ["zenodo"]
    assert manifest.section == "manifest"


def test_retrieval_scripts_and_policy(corpus: list[KnowledgeDocument]) -> None:
    scripts = [
        (d.path, d.section, d.lines, d.sources)
        for d in corpus
        if d.kind == "retrieval_script"
    ]
    assert scripts == [
        ("experiments/database/scripts/fetch_table.py", "overview", "3", ["other"]),
        ("experiments/database/scripts/toy2020_release_checks.py", "overview", "1", []),
        ("experiments/database/scripts/toy2020_release_checks.py", "helpers", "3", []),
        ("torchcell/literature/retrieve.py", "overview", "1,4-5", ["zenodo"]),
    ]
    policy = [(d.path, d.section) for d in corpus if d.kind == "policy"]
    assert policy[:2] == [
        (".claude/skills/add-dataset/SKILL.md", "Policy"),
        (".claude/skills/add-dataset/SKILL.md", "Policy > The data is the data"),
    ]
    assert {p for p, _ in policy} == {
        ".claude/skills/add-dataset/SKILL.md",
        ".claude/skills/db-constitution/SKILL.md",
        "notes/database.constitution.md",
    }


def test_long_unit_becomes_numbered_parts(tmp_path: Path) -> None:
    repo, raw = build_toy(tmp_path)
    body = "\n".join(f"x{i} = {i}" for i in range(400))
    (repo / "torchcell/datasets/scerevisiae/big.py").write_text(body + "\n")
    docs = [d for d in collect_corpus(repo, raw, "c") if d.path.endswith("big.py")]
    assert [d.section for d in docs] == ["helpers (1/2)", "helpers (2/2)"]
    assert docs[0].lines == "1-238"
    assert docs[1].lines == "239-400"
    assert docs[0].citation_keys == []
    assert docs[0].organism == ["scerevisiae"]


def test_index_row_pads_list_columns(corpus: list[KnowledgeDocument]) -> None:
    row = corpus[0].index_row()
    assert row["citation_keys"] == f" {KEY} "
    assert row["sources"] == " geo "
    assert row["phenotypes"] == ""
    assert row["kind"] == "loader"
    assert row["commit"] == "c0ffee"
    assert set(row) == {
        "text",
        "kind",
        "path",
        "section",
        "lines",
        "organism",
        "citation_keys",
        "sources",
        "phenotypes",
        "commit",
    }
