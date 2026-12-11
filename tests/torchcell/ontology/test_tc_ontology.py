# tests/torchcell/ontology/test_tc_ontology.py
# [[tests.torchcell.ontology.test_tc_ontology]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/ontology/test_tc_ontology.py
"""``print_schema_mappings`` on a two-node, one-edge schema written to ``tmp_path``.

The module header claims it is untested; it is the tooling behind ``make tc-onto``. The
schema-mapping printer reads only the YAML (no Biolink download), so its output is
checked line by line: one explicit Biolink group, one auto-mapped node (``gene`` matches
a Biolink class by name), one unmapped node, and the summary arithmetic
``1/3 explicit + 1 auto-mapped = 2/3 total``. The module is imported inside the tests
because importing biocypher writes a log directory into the working directory.

2026.09.30 (Phase 15): the committed ``biocypher/config/torchcell_schema_config.yaml``
is read as the real table: 27 nodes, of which 23 sit under five Biolink parents
(environmental exposure 4, genotype 2, information content entity 3, nucleic acid
entity 1, phenotypic feature 13) and 4 are auto-mapped by name (dataset, genome,
genotype, publication); 13 edges under five relations (coexists with 1, genetically
associated with 1, mentions 1, part of 6, participates in 4); 10 concepts in all. The
compact headers count the schema (27 and 13 here, 3 and 2 for the small schema), and a
list-valued edge endpoint prints its types joined by `` | `` (issue #532). A fully mapped
three-node schema exercises the no-warning branches of both formats; ``BioCypher`` is
replaced by a recorder for the two delegating printers, so nothing is fetched.
"""

import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

SCHEMA = {
    "dataset": {"represented_as": "node", "is_a": "information content entity"},
    "gene": {"represented_as": "node"},
    "widget": {"represented_as": "node"},
    "gene to dataset": {
        "represented_as": "edge",
        "is_a": "association",
        "source": "gene",
        "target": "dataset",
    },
    "free edge": {"represented_as": "edge", "source": "widget", "target": "gene"},
    "not an entity": "a stray string the parser must skip",
}


@pytest.fixture
def schema_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write the schema and run from tmp_path so biocypher's log lands there."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "schema.yaml"
    path.write_text(yaml.safe_dump(SCHEMA))
    return path


def test_compact_mapping_groups_nodes_and_edges_by_biolink_parent(
    schema_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Explicit, auto-mapped and unmapped nodes each get a row; the summary counts them."""
    from torchcell.ontology.tc_ontology import print_schema_mappings

    print_schema_mappings(str(schema_path), compact=True)
    out = capsys.readouterr().out
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    assert "information content entity → dataset" in lines
    # the row label is padded to 25 characters; the warning sign is two code points
    assert f"{'✓ auto-mapped':25} → gene" in lines
    assert f"{'⚠️  unmapped':25} → widget" in lines
    assert f"{'association':25} → gene to dataset" in lines
    assert f"{'⚠️  unmapped':25} → free edge" in lines
    assert "Nodes:    1/3 explicit + 1 auto-mapped = 2/3 total" in lines
    assert "Edges:    1/2 mapped to 1 Biolink concepts" in lines
    assert "Total:    2 unique Biolink concepts used" in lines
    assert "⚠️  Warning: 1 unmapped nodes, 1 unmapped edges" in lines
    assert lines[-4:] == [
        "Biolink concepts (2):",
        "• association",
        "• information content entity",
        "═" * 80,
    ]


def test_expanded_mapping_lists_edge_endpoints(
    schema_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The tree format names source -> target for every edge."""
    from torchcell.ontology.tc_ontology import print_schema_mappings

    print_schema_mappings(str(schema_path), compact=False)
    out = capsys.readouterr().out
    assert "└─ gene to dataset: gene → dataset" in out
    assert "└─ free edge: widget → gene" in out
    assert "is_a: information content entity" in out
    assert "Nodes:    1/3 explicit + 1 auto-mapped = 2/3 total" in out


def test_missing_schema_file_prints_an_error_and_returns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A wrong path is reported, not raised."""
    monkeypatch.chdir(tmp_path)
    from torchcell.ontology.tc_ontology import print_schema_mappings

    print_schema_mappings(str(tmp_path / "nope.yaml"))
    assert (
        capsys.readouterr().out.strip()
        == f"Error: Schema config not found at {tmp_path / 'nope.yaml'}"
    )


# --- 2026.09.30 (Phase 15): the real schema, the no-warning branches, the CLI ------- #
REAL_SCHEMA = (
    Path(__file__).resolve().parents[3]
    / "biocypher"
    / "config"
    / "torchcell_schema_config.yaml"
)

FULLY_MAPPED = {
    "experiment": {"represented_as": "node", "is_a": "information content entity"},
    "dataset": {"represented_as": "node", "is_a": "information content entity"},
    "genome": {"represented_as": "node"},
    "experiment member of": {
        "represented_as": "edge",
        "is_a": "part of",
        "source": "experiment",
        "target": "dataset",
    },
    "genome member of": {
        "represented_as": "edge",
        "is_a": "part of",
        "source": "genome",
        "target": "dataset",
    },
    "gene symbol": {"represented_as": "node property", "is_a": "string"},
}


def _lines(out: str) -> list[str]:
    return [line.strip() for line in out.splitlines() if line.strip()]


def test_real_schema_compact_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The committed ``torchcell_schema_config.yaml``: 70 nodes (66 under six Biolink
    parents and one torchcell parent, 4 auto-mapped by name), 15 edges under six
    relations, 13 concepts in all. The ontology unification (G, 2026-10-15) retired
    ``bacterial perturbation`` and ``bacterial sequence variant perturbation``, put
    ``sequence variant perturbation`` under ``perturbation`` and added the
    ``perturbation of genome`` edge under ``is sequence variant of``.
    Hale 2024 added ``perturbed segregant genotype`` under genotype and the ``segregant
    background of`` edge under part of. Sadhu 2016 added ``diploid mosaic genotype``
    under genotype.
    ``interned constant`` (tcdb-002) is a third ``information content entity`` beside
    experiment and experiment reference; ``bacterial perturbation`` joins genotype and
    the product titer, protein turnover and flux phenotypes join phenotypic feature,
    and #770's protein fold change phenotype, #854's mrna number fraction phenotype,
    #857's protein synthesis rate phenotype, Boocock 2025's single cell expression
    phenotype (Jackson 2020's leaf merged into it, #1016), De Chiara 2022's life cycle
    phenotype, Puddu 2019's genome architecture phenotype, #1022's microarray
    expression score phenotype, Hackett 2020's induction timecourse expression
    phenotype, #991's pooled sort seq expression phenotype, #990's biosensor
    fluorescence phenotype, #921's phosphosite intensity phenotype, #989's
    microarray expression ratio phenotype, #909's graded gene essentiality phenotype,
    #913's fitness contrast phenotype, #1294's full length single cell expression
    phenotype (Gasch 2017), #1323's mrna turnover phenotype and mrna turnover
    contrast phenotype (Sun 2013), #1457's protein fragment complementation
    phenotype (Faure 2022), #1516's protein fluorescence phenotype (Valenti 2025)
    and Brogaard 2012's nucleosome position phenotype join it too, as do #1519's
    ribosome footprint phenotype and rnaseq rpkm expression phenotype (Weinberg 2016),
    and Urbonaite 2021's dropseq expression phenotype, the sibling of the 10x
    single-cell leaf, and #1427's pooled barcode mpra phenotype,
    and #1292's single cell normalized expression phenotype (Nadal-Ribelles 2019),
    and Brettner 2024's splitseq expression phenotype, the split-pool sibling of the
    two droplet leaves, and #1608's single channel microarray expression phenotype
    (Causton 2001), and Nagalakshmi 2008's rnaseq log expression phenotype and
    transcript boundary phenotype, and Kaplan 2009's mnase nucleosome occupancy
    phenotype and mnase mapped fragment phenotype.
    ``phage perturbation`` adds the SIXTH parent, ``biotic exposure``: Biolink defines
    ``environmental exposure`` as abiotic, and the two are siblings under
    ``exposure event``, so a phage node carries neither the other's label.
    Changing the schema changes this table, which is the point: the ``tc-onto`` view is
    what the knowledge graph's classes map to.
    """
    monkeypatch.chdir(tmp_path)
    from torchcell.ontology.tc_ontology import print_schema_mappings

    print_schema_mappings(str(REAL_SCHEMA), compact=True)
    lines = _lines(capsys.readouterr().out)
    rows = [line for line in lines if "→" in line and not line.startswith("TORCH")]
    assert rows == [
        f"{'biotic exposure':25} → phage perturbation",
        f"{'environmental exposure':25} → environment, environment perturbation, "
        "media, temperature",
        f"{'genotype':25} → diploid mosaic genotype, perturbation, perturbed "
        "segregant genotype, segregant genotype",
        "information content entity → experiment, experiment reference, interned "
        "constant",
        f"{'nucleic acid entity':25} → crispr construct",
        # the one torchcell class that is a parent: the called-variant child sits under
        # `perturbation` (ontology unification G, 2026-10-15)
        f"{'perturbation':25} → sequence variant perturbation",
        f"{'phenotypic feature':25} → bacterial morphology phenotype, biosensor "
        "fluorescence phenotype, calmorph "
        "phenotype, dropseq expression phenotype, environment response "
        "phenotype, fitness contrast phenotype, fitness phenotype, flux phenotype, "
        "full length single cell expression phenotype, "
        "gene essentiality phenotype, "
        "gene interaction phenotype, genome architecture phenotype, graded gene "
        "essentiality phenotype, induction "
        "timecourse expression phenotype, life cycle "
        "phenotype, metabolite phenotype, microarray expression "
        "phenotype, microarray expression ratio phenotype, microarray expression "
        "score phenotype, microarray genomic dna ratio phenotype, mnase mapped fragment "
        "phenotype, mnase nucleosome occupancy phenotype, mrna number fraction "
        "phenotype, mrna turnover contrast phenotype, mrna turnover phenotype, "
        "nucleosome position phenotype, phosphosite intensity phenotype, pooled barcode mpra phenotype, pooled sort "
        "seq expression "
        "phenotype, product titer phenotype, "
        "promoter activity phenotype, protein "
        "abundance phenotype, protein fluorescence phenotype, protein fold change "
        "phenotype, protein fragment complementation phenotype, protein synthesis rate "
        "phenotype, protein turnover phenotype, pseudobulk expression phenotype, "
        "ribosome footprint phenotype, rnaseq expression "
        "phenotype, rnaseq log expression phenotype, rnaseq rpkm expression phenotype, single cell expression phenotype, single cell normalized expression phenotype, single channel microarray expression phenotype, specific productivity phenotype, splitseq expression phenotype, subcellular localization phenotype, synthetic lethality phenotype, "
        "synthetic rescue phenotype, transcript boundary phenotype, "
        "visual score phenotype",
        f"{'✓ auto-mapped':25} → dataset, genome, genotype, publication",
        f"{'coexists with':25} → experiment reference of",
        "genetically associated with → perturbation member of",
        f"{'is sequence variant of':25} → perturbation of genome",
        f"{'mentions':25} → publication mentions experiment",
        f"{'part of':25} → crispr construct member of, environment perturbation "
        "member of, experiment member of, experiment reference member of, media "
        "member of, segregant background of, temperature member of",
        f"{'participates in':25} → environment member of, genome member of, "
        "genotype member of, phenotype member of",
    ]
    assert "Nodes:    66/70 explicit + 4 auto-mapped = 70/70 total" in lines
    assert "Edges:    15/15 mapped to 6 Biolink concepts" in lines
    assert "Total:    13 unique Biolink concepts used" in lines
    assert "✓ 4 nodes auto-mapped by name matching" in lines
    assert not any("Warning" in line for line in lines)


def test_compact_headers_count_the_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The compact headers print ``len(nodes)`` and ``len(edges)`` (issue #532; they were
    the literals 16 and 11): the committed schema has 70 nodes (``interned constant``
    joined in tcdb-002, then the four bacterial-program classes, ``phage
    perturbation``, ``promoter activity phenotype``, ``bacterial sequence
    variant perturbation``, ``bacterial morphology phenotype``, for #770
    ``protein fold change phenotype``, for #854 ``mrna number fraction phenotype``
    for #857 ``protein synthesis rate phenotype``, for Boocock 2025 ``single cell
    expression phenotype`` (Jackson 2020's leaf merged into it, #1016), for De Chiara
    2022 ``life cycle phenotype``, for Puddu 2019 ``genome architecture
    phenotype``, then Hale 2024's ``perturbed segregant genotype``, for #1022
    ``microarray expression score phenotype``, for Hackett 2020 ``induction
    timecourse expression phenotype``, as siblings of the promoter-activity class,
    ``pooled sort seq expression phenotype`` (#991) and ``biosensor fluorescence
    phenotype`` (#990), for #921 ``phosphosite intensity phenotype``, for #989
    ``microarray expression ratio phenotype`` and, for #909, ``graded gene
    essentiality phenotype``, then ``sequence variant perturbation`` in place of the two
    retired bacterial classes, then for #1294 ``full length single cell expression
    phenotype``, then for #1323 ``mrna turnover phenotype`` and ``mrna turnover
    contrast phenotype``, then for #1457 ``protein fragment complementation
    phenotype``, then for #1516 ``protein fluorescence phenotype``, then #1519's
    ``ribosome footprint phenotype`` and ``rnaseq rpkm expression phenotype``, then Urbonaite 2021's ``dropseq
    expression phenotype``, then #1427's ``pooled barcode mpra phenotype``, then #1292's ``single cell normalized
    expression phenotype``, then Brettner 2024's ``splitseq expression phenotype``, then #1608's
    ``single channel microarray expression phenotype``, then Nagalakshmi 2008's ``rnaseq
    log expression phenotype`` and ``transcript boundary phenotype``, then Sadhu 2016's
    ``diploid mosaic genotype``) and 15
    edges (the last ``perturbation of genome``), the
    small test schema 3 nodes and 2 edges (its stray string entry is neither).
    """
    monkeypatch.chdir(tmp_path)
    from torchcell.ontology.tc_ontology import print_schema_mappings

    small = tmp_path / "schema.yaml"
    small.write_text(yaml.safe_dump(SCHEMA))
    for path, n_nodes, n_edges in ((REAL_SCHEMA, 70, 15), (small, 3, 2)):
        print_schema_mappings(str(path), compact=True)
        lines = _lines(capsys.readouterr().out)
        assert f"📦 NODES ({n_nodes} total)" in lines
        assert f"🔗 EDGES ({n_edges} total)" in lines


def test_real_schema_expanded_joins_list_endpoints_with_a_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An edge whose ``source`` or ``target`` is a list in the YAML prints its types
    joined by `` | `` in YAML order (issue #532; it printed the Python list repr), and a
    single endpoint prints bare.
    """
    monkeypatch.chdir(tmp_path)
    from torchcell.ontology.tc_ontology import print_schema_mappings

    print_schema_mappings(str(REAL_SCHEMA), compact=False)
    lines = _lines(capsys.readouterr().out)
    assert (
        "└─ genotype member of: genotype | segregant genotype | perturbed segregant "
        "genotype | diploid mosaic genotype → experiment" in lines
    )
    assert (
        "└─ environment member of: environment → experiment | experiment reference"
        in lines
    )
    assert "└─ publication mentions experiment: publication → experiment" in lines
    assert not any("['" in line for line in lines)
    assert "✓ 4 nodes auto-mapped by name matching" in lines


@pytest.mark.parametrize("compact", [True, False])
def test_fully_mapped_schema_prints_no_warning_and_skips_properties(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    compact: bool,
) -> None:
    """Two explicit nodes under one parent (sorted ``dataset, experiment``), one
    auto-mapped node (``genome``), two edges under ``part of``, no unmapped entity: the
    summary reads ``2/3 explicit + 1 auto-mapped = 3/3 total`` and ``2/2 mapped to 1``,
    ends with the auto-mapped line instead of a warning, and the ``node property`` entry
    is in neither count.
    """
    monkeypatch.chdir(tmp_path)
    from torchcell.ontology.tc_ontology import print_schema_mappings

    path = tmp_path / "full.yaml"
    path.write_text(yaml.safe_dump(FULLY_MAPPED))
    print_schema_mappings(str(path), compact=compact)
    lines = _lines(capsys.readouterr().out)
    assert "Nodes:    2/3 explicit + 1 auto-mapped = 3/3 total" in lines
    assert "Edges:    2/2 mapped to 1 Biolink concepts" in lines
    assert "Total:    2 unique Biolink concepts used" in lines
    assert "✓ 1 nodes auto-mapped by name matching" in lines
    assert not any("unmapped" in line or "No Biolink" in line for line in lines)
    assert not any("gene symbol" in line for line in lines)
    if compact:
        assert "information content entity → dataset, experiment" in lines
        assert f"{'part of':25} → experiment member of, genome member of" in lines
    else:
        assert lines[lines.index("🔗 is_a: information content entity") + 1 :][:2] == [
            "└─ dataset",
            "└─ experiment",
        ]
        assert "└─ genome member of: genome → dataset" in lines


@pytest.mark.parametrize("compact", [True, False])
def test_schema_with_neither_auto_mapped_nor_unmapped_prints_neither_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    compact: bool,
) -> None:
    """Every node explicit, in both formats: no auto-mapped row or section, no warning
    and no auto-mapped summary line.
    """
    monkeypatch.chdir(tmp_path)
    from torchcell.ontology.tc_ontology import print_schema_mappings

    path = tmp_path / "explicit.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "experiment": {
                    "represented_as": "node",
                    "is_a": "information content entity",
                }
            }
        )
    )
    print_schema_mappings(str(path), compact=compact)
    lines = _lines(capsys.readouterr().out)
    assert "Nodes:    1/1 explicit + 0 auto-mapped = 1/1 total" in lines
    assert "Edges:    0/0 mapped to 0 Biolink concepts" in lines
    assert not any("auto-mapped by name" in line or "Warning" in line for line in lines)
    assert not any(line.startswith("✓ Auto-mapped") for line in lines)
    assert not any(line.startswith("✓ auto-mapped") for line in lines)


class _FakeBioCypher:
    """Records the constructor arguments and the delegated calls."""

    calls: list[tuple[str, dict[str, Any]]] = []

    def __init__(self, **kwargs: Any) -> None:
        _FakeBioCypher.calls.append(("init", kwargs))

    def show_ontology_structure(self, **kwargs: Any) -> None:
        _FakeBioCypher.calls.append(("show_ontology_structure", kwargs))

    def summary(self) -> None:
        _FakeBioCypher.calls.append(("summary", {}))


def test_structure_and_summary_delegate_to_an_offline_biocypher(  # test-quality: allow both printers return None; asserted through the recorded BioCypher calls
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both printers build ``BioCypher(offline=True, schema_config_path=...)`` (offline so
    no database is contacted) and forward ``full`` and ``to_disk`` unchanged.
    """
    monkeypatch.chdir(tmp_path)
    from torchcell.ontology import tc_ontology

    monkeypatch.setattr(tc_ontology, "BioCypher", _FakeBioCypher)
    _FakeBioCypher.calls = []
    tc_ontology.print_ontology_structure("s.yaml", full=True, to_disk="out")
    tc_ontology.print_ontology_summary("t.yaml")
    assert _FakeBioCypher.calls == [
        ("init", {"offline": True, "schema_config_path": "s.yaml"}),
        ("show_ontology_structure", {"full": True, "to_disk": "out"}),
        ("init", {"offline": True, "schema_config_path": "t.yaml"}),
        ("summary", {}),
    ]


def test_main_passes_the_config_and_expand_flag(  # test-quality: allow main() returns None; asserted through the recorded print_schema_mappings calls
    schema_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``tc-onto -c PATH`` prints compact; ``--expand`` turns ``compact`` off; with no
    ``-c`` the repo-relative default config path is used.
    """
    from torchcell.ontology import tc_ontology

    seen: list[tuple[str, bool]] = []
    monkeypatch.setattr(
        tc_ontology,
        "print_schema_mappings",
        lambda schema_config_path, compact: seen.append((schema_config_path, compact)),
    )
    for argv in (
        ["tc-onto", "-c", str(schema_path)],
        ["tc-onto", "--expand", "--config", str(schema_path)],
        ["tc-onto", "-e"],
    ):
        monkeypatch.setattr(sys, "argv", argv)
        tc_ontology.main()
    assert seen == [
        (str(schema_path), True),
        (str(schema_path), False),
        ("biocypher/config/torchcell_schema_config.yaml", False),
    ]
