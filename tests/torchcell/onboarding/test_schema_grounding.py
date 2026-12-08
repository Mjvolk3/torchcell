# tests/torchcell/onboarding/test_schema_grounding.py
# [[tests.torchcell.onboarding.test_schema_grounding]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/onboarding/test_schema_grounding.py
"""Schema grounding: extraction, neighbors, difference tables, decisions, the stage.

No network and no model session: schema texts are written here, git runs in a
temporary repository, and the review session is a fake runner.
"""

import re
import subprocess
from pathlib import Path
from typing import Any

import pytest

from torchcell.onboarding import orchestrator, stages
from torchcell.onboarding import schema_grounding as g
from torchcell.onboarding.claude import ClaudeResult
from torchcell.onboarding.config import (
    DEFAULT_MODELS,
    SCHEMA_GROUNDING_MODEL,
    PipelineConfig,
    load_config,
)
from torchcell.onboarding.schema_digest import OpenSchema
from torchcell.onboarding.stages import CheckResult, Stage
from torchcell.onboarding.state import (
    Candidate,
    CandidateRun,
    StageName,
    StageStatus,
    StatusTag,
    SymbolDecision,
)
from torchcell.provenance.schema_change import RebuildScope

REPO = Path(__file__).parents[3]

MAIN = '''
from enum import StrEnum
from typing import Literal

Host = Literal["S288C", "MG1655"]
LIMIT = 3


class Scale(StrEnum):
    """The scale a value is on.

    - ``linear``: the plain ratio.
    - ``log2``: its base-2 logarithm.
    """

    linear = "linear"
    log2 = "log2"


class Kind(StrEnum):
    """How a strain was made."""

    deletion = "deletion"
    crispr_interference = "crispr_interference"


class Phenotype(ProvenanceGapMixin):
    """Base phenotype."""

    graph_level: str = "node"
    label_name: str


class ProteinAbundancePhenotype(Phenotype, ModelStrict):
    """Abundance of each protein in the population, by mass spectrometry."""

    protein_abundance: dict[str, float] = Field(
        description="protein id -> abundance " "of the population"
    )
    protein_abundance_se: dict[str, float] | None = Field(
        default=None, description="protein id -> standard error"
    )
    n_replicates: dict[str, int]
    measurement_type: str = Field(description="what the number is")

    @model_validator(mode="after")
    def validate_abundance(self):
        return self


class FitnessPhenotype(Phenotype, ModelStrict):
    """Growth of a strain relative to wild type."""

    fitness: float
    fitness_std: float | None = None


class CrisprInterferencePerturbation(GenePerturbation, ModelStrict):
    """A dead-Cas repressor guided to a gene knocks its expression down."""

    guide: str


class Helper(ModelStrict):
    """A span of sequence."""

    start: int
    end: int


PhenotypeType = Phenotype | ProteinAbundancePhenotype | FitnessPhenotype
'''

BRANCH = (
    MAIN.replace(
        '    crispr_interference = "crispr_interference"\n',
        '    crispr_interference = "crispr_interference"\n'
        '    rnai_knockdown = "rnai_knockdown"\n',
    )
    .replace('Literal["S288C", "MG1655"]', 'Literal["S288C", "MG1655", "KT2440"]')
    .replace(
        "    fitness_std: float | None = None\n",
        "    fitness_std: float | None = None\n"
        '    fitness_n: int | None = Field(default=None, description="colonies")\n',
    )
    .replace(
        "PhenotypeType = Phenotype | ProteinAbundancePhenotype | FitnessPhenotype",
        '''class CvScale(StrEnum):
    """Whether a coefficient of variation is a fraction or a percentage."""

    fraction = "fraction"
    percent = "percent"


class ProteinNoisePhenotype(Phenotype, ModelStrict):
    """Cell-to-cell variation of each protein in the population, by flow cytometry."""

    protein_noise_cv: dict[str, float] = Field(description="protein id -> CV")
    cv_scale: CvScale
    n_replicates: dict[str, int]
    measurement_type: int


NEW_LIMIT = 4

PhenotypeType = (
    Phenotype | ProteinAbundancePhenotype | FitnessPhenotype | ProteinNoisePhenotype
)''',
    )
)

OTHER_PR = (
    MAIN
    + '''

class ProteinSpreadPhenotype(Phenotype, ModelStrict):
    """Cell-to-cell variation of a protein, by flow cytometry."""

    protein_noise_cv: dict[str, float]
    n_replicates: dict[str, int]
'''
)

IMPACT = g.ServedImpact(
    served_release="2026.10.17-test",
    rebuild_scope=RebuildScope.none,
    served_datasets=[],
    affected_loaders=[],
)


# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #
def test_parse_reads_classes_fields_vocabularies_and_bindings() -> None:
    index = g.parse_schema(MAIN)
    abundance = index.symbols["ProteinAbundancePhenotype"]
    assert abundance.kind == "class"
    assert abundance.bases == ["Phenotype", "ModelStrict"]
    assert abundance.doc.startswith("Abundance of each protein")
    assert abundance.validators == ["validate_abundance"]
    fields = {f.name: f for f in abundance.fields}
    assert list(fields) == [
        "protein_abundance",
        "protein_abundance_se",
        "n_replicates",
        "measurement_type",
    ]
    assert fields["protein_abundance"].annotation == "dict[str, float]"
    assert fields["protein_abundance"].required is True
    assert (
        fields["protein_abundance"].description
        == "protein id -> abundance of the population"
    )
    assert fields["protein_abundance_se"].required is False
    assert fields["protein_abundance_se"].default == "None"
    assert fields["protein_abundance_se"].cell() == "dict[str, float] | None = None"
    assert fields["n_replicates"].required is True
    plain = {f.name: f for f in index.symbols["Phenotype"].fields}
    assert (plain["graph_level"].default, plain["graph_level"].required) == (
        "'node'",
        False,
    )
    scale = index.symbols["Scale"]
    assert scale.kind == "enum"
    assert [(m.name, m.value, m.doc) for m in scale.members] == [
        ("linear", "'linear'", "the plain ratio."),
        ("log2", "'log2'", "its base-2 logarithm."),
    ]
    host = index.symbols["Host"]
    assert host.kind == "enum"
    assert [m.name for m in host.members] == ["S288C", "MG1655"]
    assert index.symbols["LIMIT"].kind == "binding"
    assert index.symbols["LIMIT"].source == "3"


def test_family_is_the_topmost_ancestor_and_fields_are_inherited() -> None:
    index = g.parse_schema(MAIN)
    assert index.roots("ProteinAbundancePhenotype") == {"Phenotype"}
    assert index.roots("Phenotype") == {"Phenotype"}  # a mixin founds no family
    assert index.roots("Helper") == {"Helper"}
    assert index.roots("Scale") == {"Scale"}
    resolved = index.resolved_fields("ProteinAbundancePhenotype")
    assert [(f.name, f.declared_by) for f in resolved][:3] == [
        ("graph_level", "Phenotype"),
        ("label_name", "Phenotype"),
        ("protein_abundance", "ProteinAbundancePhenotype"),
    ]


def test_added_symbols_are_classes_vocabularies_fields_members_and_bindings() -> None:
    added = g.added_symbols(g.parse_schema(MAIN), g.parse_schema(BRANCH))
    assert [(a.symbol, a.kind, a.owner) for a in added] == [
        ("Host.KT2440", "enum_member", "Host"),
        ("Kind.rnai_knockdown", "enum_member", "Kind"),
        ("FitnessPhenotype.fitness_n", "field", "FitnessPhenotype"),
        ("CvScale", "enum", None),
        ("ProteinNoisePhenotype", "class", None),
        ("NEW_LIMIT", "binding", None),
    ]
    assert all(re.fullmatch(r"[0-9a-f]{64}", a.definition_sha256) for a in added)


def test_a_definition_hash_moves_with_the_definition_and_not_with_the_docstring() -> (
    None
):
    def sha(text: str) -> str:
        added = g.added_symbols(g.parse_schema(MAIN), g.parse_schema(text))
        return next(
            a.definition_sha256 for a in added if a.symbol == "ProteinNoisePhenotype"
        )

    assert sha(BRANCH) == sha(BRANCH.replace("by flow cytometry", "by microscopy"))
    assert sha(BRANCH) != sha(BRANCH.replace("cv_scale: CvScale", "cv_scale: str"))


def test_other_changes_name_what_is_not_an_addition() -> None:
    edited = BRANCH.replace("    fitness: float\n", "").replace(
        "measurement_type: str = Field", "measurement_type: int = Field"
    )
    lines = g.other_changes(g.parse_schema(MAIN), g.parse_schema(edited))
    assert "NON-ADDITIVE: field FitnessPhenotype.fitness removed" in lines
    assert (
        "NON-ADDITIVE: field ProteinAbundancePhenotype.measurement_type annotation "
        "changed: str -> int" in lines
    )
    assert "binding PhenotypeType changed; gains ProteinNoisePhenotype" in lines
    assert g.other_changes(g.parse_schema(MAIN), g.parse_schema(MAIN)) == []


# --------------------------------------------------------------------------- #
# Neighbors and difference tables
# --------------------------------------------------------------------------- #
def compared(open_texts: dict[str, str] | None = None) -> dict[str, g.SymbolComparison]:
    symbols, _ = g.compare_texts(MAIN, BRANCH, MAIN, open_texts)
    return {s.added.symbol: s for s in symbols}


def test_the_nearest_class_of_the_family_ranks_first_and_the_parent_is_left_out() -> (
    None
):
    noise = compared()["ProteinNoisePhenotype"]
    assert noise.family == ["Phenotype"]
    names = [n.neighbor for n in noise.neighbors]
    assert names[0] == "ProteinAbundancePhenotype"
    assert "Phenotype" not in names  # its own parent is not a candidate duplicate
    assert "ProteinNoisePhenotype" not in names
    first, second = noise.neighbors[0], noise.neighbors[1]
    assert second.neighbor == "FitnessPhenotype"
    assert first.same_family and first.origin == "main"
    assert first.score.total > second.score.total
    assert first.score.bases == 1.0
    assert first.score.names > 0 and second.score.names == 0
    assert first.score.fields > second.score.fields
    assert 0 < first.score.total <= 1
    outside = [n for n in noise.neighbors if not n.same_family]
    assert len(outside) <= g.TOP_OUTSIDE_FAMILY


def test_the_difference_table_of_two_classes() -> None:
    noise = compared()["ProteinNoisePhenotype"]
    rows = {r.id: r for r in noise.neighbors[0].rows}
    prefix = "ProteinNoisePhenotype|ProteinAbundancePhenotype"
    assert set(rows) == {
        f"{prefix}|same|graph_level",
        f"{prefix}|same|label_name",
        f"{prefix}|only_new|protein_noise_cv",
        f"{prefix}|only_new|cv_scale",
        f"{prefix}|same|n_replicates",
        f"{prefix}|different|measurement_type",
        f"{prefix}|only_neighbor|protein_abundance",
        f"{prefix}|only_neighbor|protein_abundance_se",
        f"{prefix}|validators|validators",
    }
    different = rows[f"{prefix}|different|measurement_type"]
    assert (different.new, different.neighbor) == ("int", "str")
    assert different.note == "what the number is"
    only = rows[f"{prefix}|only_neighbor|protein_abundance_se"]
    assert only.neighbor == "dict[str, float] | None = None"
    assert rows[f"{prefix}|validators|validators"].neighbor == "validate_abundance"
    assert noise.neighbors[0].counts() == {
        "same": 3,
        "only_new": 2,
        "different": 1,
        "only_neighbor": 2,
        "validators": 1,
    }
    assert f"{prefix}|same|n_replicates" not in noise.row_ids(differences_only=True)
    assert f"{prefix}|only_new|cv_scale" in noise.row_ids(differences_only=True)


def test_a_base_difference_is_a_row() -> None:
    head = g.parse_schema(BRANCH)
    rows = g.class_rows(
        "ProteinNoisePhenotype|Helper",
        head.symbols["ProteinNoisePhenotype"],
        head.resolved_fields("ProteinNoisePhenotype"),
        head.symbols["Helper"],
        head.resolved_fields("Helper"),
    )
    row = next(r for r in rows if r.category == "bases")
    assert row.id == "ProteinNoisePhenotype|Helper|bases|bases"
    assert (row.new, row.neighbor) == ("Phenotype, ModelStrict", "ModelStrict")
    assert {r.category for r in rows} == {"only_new", "only_neighbor", "bases"}
    outside = [
        n for n in compared()["ProteinNoisePhenotype"].neighbors if not n.same_family
    ]
    assert all(any(r.category == "bases" for r in n.rows) for n in outside)


def test_an_open_pull_request_symbol_is_a_neighbor_with_its_own_quota() -> None:
    noise = compared({"#12": OTHER_PR})["ProteinNoisePhenotype"]
    spread = next(n for n in noise.neighbors if n.origin == "#12")
    assert spread.neighbor == "ProteinSpreadPhenotype"
    assert spread.same_family is True
    assert noise.neighbors[0].neighbor == "ProteinSpreadPhenotype"  # nearer than main's
    assert {r.id for r in spread.rows if r.category == "only_new"} == {
        "ProteinNoisePhenotype|ProteinSpreadPhenotype@#12|only_new|cv_scale",
        "ProteinNoisePhenotype|ProteinSpreadPhenotype@#12|only_new|measurement_type",
    }
    main_names = [n.neighbor for n in noise.neighbors if n.origin == "main"]
    assert main_names[:2] == ["ProteinAbundancePhenotype", "FitnessPhenotype"]


def test_the_same_name_on_another_pull_request_is_kept_as_the_nearest() -> None:
    noise = compared({"#7": BRANCH})["ProteinNoisePhenotype"]
    twin = noise.neighbors[0]
    assert (twin.neighbor, twin.origin) == ("ProteinNoisePhenotype", "#7")
    assert twin.score.total == pytest.approx(1.0)
    assert {r.category for r in twin.rows} == {"same"}


def test_a_new_member_lists_its_whole_vocabulary_with_itself_marked() -> None:
    member = compared()["Kind.rnai_knockdown"]
    siblings = member.neighbors[0]
    assert (siblings.neighbor, siblings.kind) == ("Kind", "enum")
    assert [(r.name, r.category) for r in siblings.rows] == [
        ("deletion", "member"),
        ("crispr_interference", "member"),
        ("rnai_knockdown", "only_new"),
    ]
    assert siblings.rows[2].id == "Kind.rnai_knockdown|Kind|only_new|rnai_knockdown"
    assert member.row_ids(differences_only=True) >= {siblings.rows[2].id}


def test_a_member_is_compared_with_classes_that_can_state_the_same_fact() -> None:
    index = g.parse_schema(MAIN)
    new = next(
        e
        for e in g.entries(
            g.parse_schema(BRANCH), "branch", only={"Kind.rnai_knockdown"}
        )
    )
    pool = {e.label: e for e in g.entries(index, "main")}
    assert g.comparable(new, pool["CrisprInterferencePerturbation"])
    assert g.comparable(new, pool["Kind.deletion"])
    assert not g.comparable(new, pool["Scale"])
    assert not g.comparable(new, pool["Kind"])  # its own vocabulary: the siblings table


def test_a_new_vocabulary_is_ranked_by_its_members() -> None:
    twin = BRANCH.replace(
        "class Helper(ModelStrict):",
        'class Basis(StrEnum):\n    fraction = "fraction"\n    percent = "percent"\n\n\n'
        "class Helper(ModelStrict):",
    )
    symbols, _ = g.compare_texts(MAIN, twin, twin.replace("class CvScale", "class X"))
    scale = next(s for s in symbols if s.added.symbol == "CvScale")
    names = [n.neighbor for n in scale.neighbors]
    assert names[0] in ("Basis", "X")  # the two vocabularies with the same members
    assert {r.category for r in scale.neighbors[0].rows} == {"same"}
    against_scale = next(n for n in scale.neighbors if n.neighbor == "Scale")
    assert {r.id for r in against_scale.rows} == {
        "CvScale|Scale|only_new|fraction",
        "CvScale|Scale|only_new|percent",
        "CvScale|Scale|only_neighbor|linear",
        "CvScale|Scale|only_neighbor|log2",
    }


def test_a_new_field_is_compared_with_fields() -> None:
    field = compared()["FitnessPhenotype.fitness_n"]
    assert field.definition == "fitness_n: int | None = None -- colonies"
    assert all(n.kind == "field" for n in field.neighbors)
    nearest = field.neighbors[0]
    assert nearest.neighbor == "FitnessPhenotype.fitness_std"
    assert [(r.name, r.category) for r in nearest.rows] == [
        ("name", "different"),
        ("definition", "different"),
    ]


def test_render_tables_names_every_symbol_and_row() -> None:
    symbols, others = g.compare_texts(MAIN, BRANCH, MAIN)
    comparison = g.Comparison(
        branch="feat/x",
        base_commit="a" * 40,
        main_commit="b" * 40,
        schema_changed=True,
        symbols=symbols,
        other_changes=others,
        served=IMPACT,
    )
    text = g.render_tables(comparison)
    for s in symbols:
        assert f"### `{s.added.symbol}`" in text
    assert "rebuild scope `none`; served datasets that rebuild: none." in text
    assert (
        "`ProteinNoisePhenotype\\|ProteinAbundancePhenotype\\|different\\|"
        "measurement_type`" in text
    )
    assert "Same name and annotation in both: graph_level, label_name" in text
    assert "Existing members: deletion, crispr_interference." in text
    assert "binding PhenotypeType changed; gains ProteinNoisePhenotype" in text
    untouched = comparison.model_copy(update={"schema_changed": False, "symbols": []})
    assert "does not change `schema.py`" in g.render_tables(untouched)


# --------------------------------------------------------------------------- #
# The decision check
# --------------------------------------------------------------------------- #
ROW = "ProteinNoisePhenotype|ProteinAbundancePhenotype|only_new|cv_scale"


def comparison_of(text: str = BRANCH) -> g.Comparison:
    symbols, others = g.compare_texts(MAIN, text, MAIN)
    return g.Comparison(
        branch="feat/scerevisiae-albert2018",
        base_commit="a" * 40,
        main_commit="b" * 40,
        schema_changed=True,
        symbols=symbols,
        other_changes=others,
        served=IMPACT,
    )


def justified(symbol: str, rows: list[str]) -> SymbolDecision:
    return SymbolDecision(
        symbol=symbol,
        decision="new_justified",
        justification="a different physical measurement",
        difference_rows=rows,
    )


def all_justified(comparison: g.Comparison) -> list[SymbolDecision]:
    return [
        justified(s.added.symbol, sorted(s.row_ids(differences_only=True))[:1])
        for s in comparison.symbols
    ]


def record_of(
    decisions: list[SymbolDecision],
    comparison: g.Comparison | None = None,
    previous: g.GroundingRecord | None = None,
) -> g.GroundingRecord:
    return g.build_record(
        comparison or comparison_of(),
        decisions,
        previous=previous,
        schema_change_records=["2026-12-07-protein-noise.json"],
        review_model=SCHEMA_GROUNDING_MODEL,
        session_id="s1",
        written_at="2026-12-07T00:00:00+00:00",
    )


def problems_of(record: g.GroundingRecord, text: str = BRANCH) -> list[str]:
    added = g.added_symbols(g.parse_schema(MAIN), g.parse_schema(text))
    return g.decision_problems(record, added, g.known_names(g.parse_schema(MAIN)))


def test_a_record_with_a_justified_decision_per_symbol_holds() -> None:
    record = record_of(all_justified(comparison_of()))
    assert problems_of(record) == []
    assert record.review_model == "claude-fable-5-2"
    assert record.rebuild_scope is RebuildScope.none
    assert g.GroundingRecord.model_validate_json(record.model_dump_json()) == record


def without(decisions: list[SymbolDecision], symbol: str) -> list[SymbolDecision]:
    return [d for d in decisions if d.symbol != symbol]


def test_each_way_a_record_fails_the_check() -> None:
    base = all_justified(comparison_of())
    rest = without(base, "ProteinNoisePhenotype")

    def one(decision: SymbolDecision) -> list[str]:
        return problems_of(record_of([*rest, decision]))

    assert problems_of(record_of(rest)) == ["ProteinNoisePhenotype: no decision"]
    assert one(justified("ProteinNoisePhenotype", [])) == [
        "ProteinNoisePhenotype: new_justified cites no difference-table row"
    ]
    missing = one(justified("ProteinNoisePhenotype", [ROW, "made|up|row"]))
    assert missing == [
        "ProteinNoisePhenotype: new_justified cites rows that are not difference "
        "rows of its tables: made|up|row"
    ]
    same = "ProteinNoisePhenotype|ProteinAbundancePhenotype|same|n_replicates"
    assert "not difference rows" in one(justified("ProteinNoisePhenotype", [same]))[0]
    blank = justified("ProteinNoisePhenotype", [ROW]).model_copy(
        update={"justification": " "}
    )
    assert one(blank) == ["ProteinNoisePhenotype: new_justified states no difference"]
    reuse = SymbolDecision(
        symbol="ProteinNoisePhenotype",
        decision="reuse_existing",
        target="ProteinAbundancePhenotype",
    )
    assert one(reuse) == [
        "ProteinNoisePhenotype: decided reuse_existing (ProteinAbundancePhenotype) "
        "and the branch still carries it"
    ]
    nowhere = reuse.model_copy(update={"target": "NoSuchClass"})
    assert one(nowhere)[0] == (
        "ProteinNoisePhenotype: reuse_existing names no existing symbol "
        "(target 'NoSuchClass')"
    )
    expand = SymbolDecision(
        symbol="ProteinNoisePhenotype",
        decision="expand_existing",
        target="ProteinAbundancePhenotype",
    )
    assert one(expand) == [
        "ProteinNoisePhenotype: expand_existing states no additive change",
        "ProteinNoisePhenotype: decided expand_existing (ProteinAbundancePhenotype) "
        "and the branch still carries it",
    ]
    owner = SymbolDecision(
        symbol="ProteinNoisePhenotype",
        decision="needs_owner",
        justification="Is noise a field of abundance?",
    )
    assert one(owner) == [
        "ProteinNoisePhenotype: awaits the owner: Is noise a field of abundance?"
    ]


def test_an_added_symbol_the_record_does_not_know_or_knew_differently_fails() -> None:
    record = record_of(all_justified(comparison_of()))
    grown = BRANCH.replace("NEW_LIMIT = 4", "NEW_LIMIT = 4\nOTHER_LIMIT = 5")
    assert problems_of(record, grown) == ["OTHER_LIMIT: no grounding entry"]
    edited = BRANCH.replace("cv_scale: CvScale", "cv_scale: CvScale | None = None")
    assert problems_of(record, edited) == [
        "ProteinNoisePhenotype: its definition changed since it was grounded; it "
        "needs a new decision"
    ]


def test_a_reuse_holds_once_the_branch_no_longer_carries_the_symbol() -> None:
    decisions = without(all_justified(comparison_of()), "CvScale")
    reuse = SymbolDecision(symbol="CvScale", decision="reuse_existing", target="Scale")
    record = record_of([*decisions, reuse])
    assert [s.symbol for s in g.replacements(record)] == ["CvScale"]
    removed = BRANCH.replace("cv_scale: CvScale", "cv_scale: Scale")
    removed = (
        removed[: removed.index("class CvScale")]
        + removed[removed.index("class ProteinNoisePhenotype") :]
    )
    second = comparison_of(removed)
    again = record_of(all_justified(second), second, previous=record)
    assert problems_of(again, removed) == []
    kept = again.entry("CvScale")
    assert kept is not None and kept.present is False
    assert kept.decision == reuse
    assert again.review_sessions == ["s1"]


def test_a_later_round_keeps_a_decision_only_while_the_definition_stands() -> None:
    first = record_of(all_justified(comparison_of()))
    same = record_of([], previous=first)
    assert problems_of(same) == []
    edited = BRANCH.replace("cv_scale: CvScale", "cv_scale: CvScale | None = None")
    second = comparison_of(edited)
    moved = record_of([], second, previous=first)
    entry = moved.entry("ProteinNoisePhenotype")
    assert entry is not None and entry.decision is None
    assert problems_of(moved, edited) == ["ProteinNoisePhenotype: no decision"]


def test_an_owner_decision_survives_a_round_that_does_not_revisit_it() -> None:
    first = record_of(all_justified(comparison_of()))
    symbols = [
        s.model_copy(update={"decided_by": "owner"}) if s.symbol == "CvScale" else s
        for s in first.symbols
    ]
    signed = first.model_copy(update={"symbols": symbols})
    again = record_of(
        without(all_justified(comparison_of()), "CvScale"), previous=signed
    )
    entry = again.entry("CvScale")
    assert entry is not None and entry.decided_by == "owner"


def test_the_loader_instruction_and_the_summary_state_the_decisions() -> None:
    decisions = without(all_justified(comparison_of()), "CvScale")
    decisions = without(decisions, "NEW_LIMIT")
    reuse = SymbolDecision(
        symbol="CvScale",
        decision="reuse_existing",
        target="Scale",
        justification="Both state the scale of a value.",
    )
    expand = SymbolDecision(
        symbol="NEW_LIMIT",
        decision="expand_existing",
        target="LIMIT",
        change="Raise nothing; add `LIMITS: tuple[int, int] = (3, 4)`.",
    )
    record = record_of([*decisions, reuse, expand])
    path = "database/schema_grounding/2026-12-07-protein-noise.json"
    text = g.loader_instruction(record, path)
    assert f"(`{path}`)" in text
    assert "- `CvScale` duplicates `Scale`: remove it and use `Scale`." in text
    assert (
        "- `NEW_LIMIT` is replaced by an additive change to `LIMIT`: Raise nothing; "
        "add `LIMITS: tuple[int, int] = (3, 4)`. Remove `NEW_LIMIT`." in text
    )
    assert "ProteinNoisePhenotype" not in text
    summary = g.render_summary(record, path)
    assert "review model `claude-fable-5-2`" in summary
    assert (
        "| `ProteinNoisePhenotype` | new_justified | a different physical "
        "measurement | `ProteinAbundancePhenotype` (" in summary
    )
    assert "| 2 / 2 / 1 / 3 |" in summary
    assert "| `CvScale` | reuse_existing | `Scale`: Both state the scale" in summary
    assert g.owner_questions(record) == []


def test_the_record_is_named_for_the_schema_change_record_or_the_branch() -> None:
    assert (
        g.grounding_relpath("feat/x", ["2026-12-07-protein-noise.json"])
        == "database/schema_grounding/2026-12-07-protein-noise.json"
    )
    assert (
        g.grounding_relpath("feat/scerevisiae-newman2006", [])
        == "database/schema_grounding/branch-feat-scerevisiae-newman2006.json"
    )
    assert g.grounding_relpath("feat/x", ["a.json", "b.json"]) == (
        "database/schema_grounding/branch-feat-x.json"
    )


def test_committed_grounding_records_validate() -> None:
    """Every committed record parses and grounds at least one symbol."""
    paths = sorted((REPO / g.GROUNDING_RELPATH).glob("*.json"))
    records = [g.load_record(path) for path in paths]
    assert all(record.symbols for record in records)
    assert all(s.decision is not None for record in records for s in record.symbols)


def test_the_prompt_quotes_the_constitution_verbatim() -> None:
    prompt = (stages.PROMPTS / "schema.md").read_text()
    note = (REPO / "notes" / "database.constitution.md").read_text()
    quoted = [line[2:] for line in prompt.splitlines() if line.startswith("> ")]
    assert [q.split(".")[0] for q in quoted] == ["1", "5", "8", "9"]
    for quote in quoted:
        assert quote in note.splitlines()
    assert "we should use the best model for such a task" in prompt


# --------------------------------------------------------------------------- #
# The model pin
# --------------------------------------------------------------------------- #
def test_the_schema_stage_model_is_pinned_to_the_best_model(tmp_path: Path) -> None:
    assert SCHEMA_GROUNDING_MODEL == "claude-fable-5-2"
    assert DEFAULT_MODELS[StageName.schema] == SCHEMA_GROUNDING_MODEL
    assert PipelineConfig().model_for(StageName.schema) == "claude-fable-5-2"
    with pytest.raises(ValueError, match="models.schema is pinned"):
        PipelineConfig.model_validate({"models": {"schema": "claude-sonnet-5-5"}})
    path = tmp_path / "c.json"
    path.write_text('{"models": {"schema": "claude-haiku-5-5"}}')
    with pytest.raises(ValueError, match="models.schema is pinned"):
        load_config(path)
    path.write_text('{"models": {"loader": "m"}}')
    config = load_config(path)
    assert config.model_for(StageName.loader) == "m"
    assert config.model_for(StageName.schema) == "claude-fable-5-2"
    partial = PipelineConfig.model_validate({"models": {"gate": "x"}})
    assert partial.model_for(StageName.schema) == "claude-fable-5-2"


# --------------------------------------------------------------------------- #
# The stage, in a temporary repository with a fake review session
# --------------------------------------------------------------------------- #
def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "core.hooksPath=/dev/null", *args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def commit(repo: Path, path: str, text: str, message: str) -> None:
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(text)
    git(repo, "add", path)
    git(repo, "commit", "-q", "-m", message)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository whose ``origin/main`` holds MAIN, on the candidate's branch."""
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setattr(g, "served_impact", lambda worktree, base: IMPACT)
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.email", "t@t")
    git(root, "config", "user.name", "t")
    git(root, "config", "core.hooksPath", "/dev/null")
    commit(root, g.SCHEMA_RELPATH, MAIN, "schema")
    git(root, "update-ref", "refs/remotes/origin/main", "HEAD")
    git(root, "checkout", "-q", "-b", "feat/scerevisiae-albert2018")
    return root


def make_run(repo: Path) -> CandidateRun:
    candidate = Candidate(slug="albert2018", row_name="Albert 2018 (eQTL)", doi="d")
    run = CandidateRun(candidate=candidate, worktree=str(repo), citation_key="k")
    for name in (StageName.mirror, StageName.gate, StageName.raw):
        run.stages[name].status = StageStatus.passed
    return run


def result(structured: dict[str, Any] | None, session: str) -> ClaudeResult:
    return ClaudeResult(
        returncode=0,
        subtype="success" if structured else "error_max_turns",
        is_error=structured is None,
        session_id=session,
        num_turns=2,
        cost_usd=1.0,
        result_text="",
        structured=structured,
    )


class Session:
    """A fake ``run_claude``: each queued step may act on the repository first."""

    def __init__(self, steps: list[tuple[str, dict[str, Any], Any]]) -> None:
        """Queue ``(session id, structured result, action or None)`` per call."""
        self.steps = steps
        self.calls: list[dict[str, Any]] = []

    def __call__(self, prompt: str, **kwargs: Any) -> ClaudeResult:
        """Record the call, run the step's action, return its result."""
        session, structured, action = self.steps[len(self.calls)]
        self.calls.append({"prompt": prompt, **kwargs})
        if action is not None:
            action()
        return result(structured, session)


LOADER_DONE = {"status": "done", "summary": "loader", "dataset_classes": ["C"]}


def review(decisions: list[SymbolDecision]) -> dict[str, Any]:
    return {
        "status": "done",
        "summary": "grounded",
        "schema_decisions": [d.model_dump() for d in decisions],
    }


def use_stages(monkeypatch: pytest.MonkeyPatch) -> None:
    """The loader with a check that always passes, then the real schema stage."""
    loader = Stage(
        name=StageName.loader,
        kind="model",
        max_turns=5,
        check=lambda run: CheckResult(ok=True, message="loader check"),
    )
    schema = next(s for s in stages.STAGES if s.name is StageName.schema)
    monkeypatch.setattr(stages, "STAGES", (loader, schema))


def context(
    runner: Session, *, open_schemas: list[OpenSchema] | None = None, **limits: int
) -> orchestrator.Context:
    config = PipelineConfig.model_validate(
        {"limits": {"launch_interval_s": 0, **limits}}
    )
    return orchestrator.Context(
        config,
        runner=runner,
        sleep=lambda s: None,
        pipeline=("abc123def", False),
        free_gb=lambda: 100.0,
        root_free_gb=lambda: 100.0,
        worktree_free_gb=lambda: 100.0,
        schema_records=lambda: [],
        schema_texts=lambda: open_schemas or [],
    )


def test_the_stage_is_skipped_by_code_when_schema_is_untouched(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_stages(monkeypatch)
    commit(repo, "torchcell/datasets/scerevisiae/albert2018.py", "x = 1\n", "loader")
    runner = Session([("L1", LOADER_DONE, None)])
    run = orchestrator.advance(make_run(repo), context(runner))
    schema = run.stages[StageName.schema]
    assert schema.status is StageStatus.passed
    assert schema.check_message == "schema.py untouched; nothing to ground"
    assert (schema.attempts, schema.session_id) == (0, None)
    assert len(runner.calls) == 1  # the loader's only
    assert not (repo / g.GROUNDING_RELPATH).exists()


def test_a_change_that_adds_no_symbol_needs_no_grounding(repo: Path) -> None:
    commit(repo, g.SCHEMA_RELPATH, MAIN.replace("Base phenotype.", "Base."), "doc")
    found = stages.check_schema(make_run(repo))
    assert found.ok
    assert found.message == "schema.py changed but adds no symbol; nothing to ground"


def test_justified_additions_pass_on_the_pinned_model_with_a_committed_record(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_stages(monkeypatch)
    commit(repo, g.SCHEMA_RELPATH, BRANCH, "schema additions")
    decisions = all_justified(comparison_of())
    runner = Session([("L1", LOADER_DONE, None), ("G1", review(decisions), None)])
    run = orchestrator.advance(
        make_run(repo),
        context(
            runner,
            open_schemas=[
                OpenSchema(pr=12, branch="feat/scerevisiae-other", text=OTHER_PR)
            ],
        ),
    )
    schema = run.stages[StageName.schema]
    assert schema.status is StageStatus.passed
    call = runner.calls[1]
    assert call["model"] == "claude-fable-5-2"
    assert call["resume"] is None
    prompt = call["prompt"]
    assert "# Stage: schema" in prompt
    assert "## The comparison computed by code" in prompt
    assert "### `ProteinNoisePhenotype` (class; family: Phenotype)" in prompt
    assert "`ProteinSpreadPhenotype` (class) | #12 |" in prompt
    assert "+class ProteinNoisePhenotype(Phenotype, ModelStrict):" in prompt
    assert "9. **Place by the physical measurement, using the DAG.**" in prompt
    assert "6 added schema symbols have no grounding decision" in prompt
    relpath = "database/schema_grounding/branch-feat-scerevisiae-albert2018.json"
    assert git(repo, "status", "--short") == ""
    assert relpath in git(repo, "show", "--name-only", "--format=", "HEAD")
    record = g.load_record(repo / relpath)
    assert [s.symbol for s in record.symbols] == [d.symbol for d in decisions]
    assert all(s.decision and s.present for s in record.symbols)
    assert record.review_model == "claude-fable-5-2"
    assert record.review_sessions == ["G1"]
    assert schema.check_message.startswith(
        f"schema grounding {relpath}: 6 added symbols grounded"
    )
    # A second pass over a grounded branch spends no session.
    again = stages.check_schema(run)
    assert again.ok


def test_a_record_that_does_not_hold_goes_back_into_the_review_session(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_stages(monkeypatch)
    commit(repo, g.SCHEMA_RELPATH, BRANCH, "schema additions")
    decisions = all_justified(comparison_of())
    partial = without(decisions, "CvScale")
    runner = Session(
        [
            ("L1", LOADER_DONE, None),
            ("G1", review(partial), None),
            ("G1", review(decisions), None),
        ]
    )
    run = orchestrator.advance(make_run(repo), context(runner))
    schema = run.stages[StageName.schema]
    assert schema.status is StageStatus.passed and schema.attempts == 2
    assert runner.calls[2]["resume"] == "G1"
    assert "- CvScale: no decision" in runner.calls[2]["prompt"]
    assert runner.calls[2]["model"] == "claude-fable-5-2"


def drop_cv_scale(repo: Path) -> None:
    text = BRANCH.replace("cv_scale: CvScale", "cv_scale: Scale")
    text = (
        text[: text.index("class CvScale")]
        + text[text.index("class ProteinNoisePhenotype") :]
    )
    commit(repo, g.SCHEMA_RELPATH, text, "use Scale")


def test_a_reuse_decision_sends_the_candidate_back_to_its_loader_session(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_stages(monkeypatch)
    commit(repo, g.SCHEMA_RELPATH, BRANCH, "schema additions")
    first = comparison_of()
    reuse = SymbolDecision(
        symbol="CvScale",
        decision="reuse_existing",
        target="Scale",
        justification="Both state the scale of a released value.",
    )
    round_one = [*without(all_justified(first), "CvScale"), reuse]
    # After the loader removes CvScale, ProteinNoisePhenotype's definition moved
    # (cv_scale is typed Scale), so the second review decides it again.
    removed = BRANCH.replace("cv_scale: CvScale", "cv_scale: Scale")
    removed = (
        removed[: removed.index("class CvScale")]
        + removed[removed.index("class ProteinNoisePhenotype") :]
    )
    round_two = [
        d
        for d in all_justified(comparison_of(removed))
        if d.symbol == "ProteinNoisePhenotype"
    ]
    runner = Session(
        [
            ("L1", LOADER_DONE, None),
            ("G1", review(round_one), None),
            ("L1", LOADER_DONE, lambda: drop_cv_scale(repo)),
            ("G2", review(round_two), None),
        ]
    )
    run = orchestrator.advance(make_run(repo), context(runner))
    loader, schema = run.stages[StageName.loader], run.stages[StageName.schema]
    assert loader.status is StageStatus.passed
    assert schema.status is StageStatus.passed
    assert schema.send_backs == 1
    back = runner.calls[2]
    assert back["resume"] == "L1"  # the loader's own session, not a fresh one
    assert (
        "- `CvScale` duplicates `Scale`: remove it and use `Scale`." in back["prompt"]
    )
    assert "The changed schema is grounded again." in back["prompt"]
    assert loader.instruction == ""  # cleared once the loader passed again
    fresh = runner.calls[3]
    assert fresh["resume"] is None and fresh["model"] == "claude-fable-5-2"
    assert "### `CvScale`" not in fresh["prompt"]
    record = g.load_record(
        repo / "database/schema_grounding/branch-feat-scerevisiae-albert2018.json"
    )
    gone = record.entry("CvScale")
    assert gone is not None and gone.present is False
    assert gone.decision is not None and gone.decision.decision == "reuse_existing"
    assert record.review_sessions == ["G1", "G2"]
    assert git(repo, "status", "--short") == ""


def test_a_carried_out_replacement_that_leaves_nothing_added_passes_without_a_session(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_stages(monkeypatch)
    only = MAIN.replace(
        "PhenotypeType =",
        'class CvScale(StrEnum):\n    fraction = "fraction"\n\n\nPhenotypeType =',
    )
    commit(repo, g.SCHEMA_RELPATH, only, "one vocabulary")
    reuse = SymbolDecision(symbol="CvScale", decision="reuse_existing", target="Scale")
    runner = Session(
        [
            ("L1", LOADER_DONE, None),
            ("G1", review([reuse]), None),
            ("L1", LOADER_DONE, lambda: commit(repo, g.SCHEMA_RELPATH, MAIN, "drop")),
        ]
    )
    run = orchestrator.advance(make_run(repo), context(runner))
    schema = run.stages[StageName.schema]
    assert schema.status is StageStatus.passed
    assert len(runner.calls) == 3  # no second review session
    assert schema.check_message.endswith("no longer on the branch: CvScale")
    record = g.load_record(
        repo / "database/schema_grounding/branch-feat-scerevisiae-albert2018.json"
    )
    entry = record.entry("CvScale")
    assert entry is not None and entry.present is False
    assert git(repo, "status", "--short") == ""


def test_send_backs_are_bounded_then_the_candidate_blocks(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_stages(monkeypatch)
    commit(repo, g.SCHEMA_RELPATH, BRANCH, "schema additions")
    expand = SymbolDecision(
        symbol="CvScale",
        decision="expand_existing",
        target="Scale",
        change="Add members `fraction` and `percent` to `Scale`.",
    )
    decisions = [*without(all_justified(comparison_of()), "CvScale"), expand]
    runner = Session(
        [
            ("L1", LOADER_DONE, None),
            ("G1", review(decisions), None),
            ("L1", LOADER_DONE, None),  # the loader changes nothing
            ("G2", review(decisions), None),
        ]
    )
    run = orchestrator.advance(make_run(repo), context(runner))
    schema = run.stages[StageName.schema]
    assert len(runner.calls) == 4
    assert schema.status is StageStatus.blocked
    assert schema.send_backs == 1
    assert schema.outcome is not None
    assert schema.outcome.blocker_tags == [StatusTag.needs_schema_change]
    assert schema.outcome.blockers == [
        "CvScale: the grounding review decided expand_existing (Scale) and the "
        "loader did not carry it out"
    ]
    assert run.stages[StageName.loader].status is StageStatus.passed


def test_no_send_back_is_made_when_the_bound_is_zero(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_stages(monkeypatch)
    commit(repo, g.SCHEMA_RELPATH, BRANCH, "schema additions")
    reuse = SymbolDecision(symbol="CvScale", decision="reuse_existing", target="Scale")
    decisions = [*without(all_justified(comparison_of()), "CvScale"), reuse]
    runner = Session([("L1", LOADER_DONE, None), ("G1", review(decisions), None)])
    run = orchestrator.advance(make_run(repo), context(runner, max_send_backs=0))
    assert run.stages[StageName.schema].status is StageStatus.blocked
    assert run.stages[StageName.schema].send_backs == 0
    assert len(runner.calls) == 2


def test_a_needs_owner_decision_blocks_with_the_question(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_stages(monkeypatch)
    commit(repo, g.SCHEMA_RELPATH, BRANCH, "schema additions")
    owner = SymbolDecision(
        symbol="ProteinNoisePhenotype",
        decision="needs_owner",
        justification="Is cell-to-cell noise a field of the abundance leaf?",
    )
    decisions = [
        *without(all_justified(comparison_of()), "ProteinNoisePhenotype"),
        owner,
    ]
    runner = Session([("L1", LOADER_DONE, None), ("G1", review(decisions), None)])
    run = orchestrator.advance(make_run(repo), context(runner))
    schema = run.stages[StageName.schema]
    assert schema.status is StageStatus.blocked
    assert schema.outcome is not None
    assert schema.outcome.blocker_tags == [StatusTag.needs_schema_change]
    assert schema.outcome.blockers == [
        "ProteinNoisePhenotype: Is cell-to-cell noise a field of the abundance leaf?"
    ]
    assert len(runner.calls) == 2
    relpath = "database/schema_grounding/branch-feat-scerevisiae-albert2018.json"
    record = g.load_record(repo / relpath)  # the question is on record, committed
    assert g.owner_questions(record) == schema.outcome.blockers
    assert git(repo, "status", "--short") == ""
    waiting = stages.check_schema(run)
    assert not waiting.ok and "awaits the owner" in waiting.message


def test_a_failed_comparison_fails_the_stage_without_a_session(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_stages(monkeypatch)
    commit(repo, g.SCHEMA_RELPATH, BRANCH, "schema additions")

    def broken(worktree: Path, base: str) -> g.ServedImpact:
        raise RuntimeError("no release snapshot")

    monkeypatch.setattr(g, "served_impact", broken)
    runner = Session([("L1", LOADER_DONE, None)])
    run = orchestrator.advance(make_run(repo), context(runner))
    schema = run.stages[StageName.schema]
    assert schema.status is StageStatus.failed
    assert (
        "prepare step raised RuntimeError: no release snapshot" in schema.check_message
    )
    assert len(runner.calls) == 1


def test_a_record_written_before_the_stage_does_not_rerun_it() -> None:
    old = CandidateRun(
        candidate=Candidate(slug="a", row_name="A", doi="d"), worktree="/wt"
    ).model_dump(mode="json")
    del old["stages"]["schema"]
    old["stages"]["register"]["status"] = "passed"
    done = CandidateRun.model_validate(old)
    assert done.stages[StageName.schema].status is StageStatus.passed
    assert list(done.stages) == list(StageName)
    old["stages"]["register"]["status"] = "pending"
    old["stages"]["loader"]["status"] = "passed"
    midway = CandidateRun.model_validate(old)
    assert midway.stages[StageName.schema].status is StageStatus.pending


def test_a_candidate_that_predates_the_stage_is_still_grounded_before_its_pr(
    repo: Path,
) -> None:
    """Duveau 2021 passed register before the stage existed, reworked its schema at
    review and opened a pull request with no grounding decision.
    """
    commit(repo, g.SCHEMA_RELPATH, BRANCH, "schema additions")
    run = make_run(repo)
    run.stages[StageName.schema].status = StageStatus.passed
    assert run.stages[StageName.schema].started_at is None
    held = stages.grounding_current(run, PipelineConfig())
    assert not held.ok and held.send_back is StageName.schema
    assert held.blockers[0].startswith(
        "the branch's schema additions have no current grounding decision: "
    )


def test_the_pr_stage_blocks_when_the_schema_moved_after_grounding(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_stages(monkeypatch)
    commit(repo, g.SCHEMA_RELPATH, BRANCH, "schema additions")
    decisions = all_justified(comparison_of())
    runner = Session([("L1", LOADER_DONE, None), ("G1", review(decisions), None)])
    run = orchestrator.advance(make_run(repo), context(runner))
    assert stages.grounding_current(run, PipelineConfig()).ok
    note = stages.pr_grounding_note(run)
    assert "paste the following, unedited" in note
    assert "| `ProteinNoisePhenotype` | new_justified |" in note
    assert "database/schema_grounding/branch-feat-scerevisiae-albert2018.json" in note
    commit(
        repo,
        g.SCHEMA_RELPATH,
        BRANCH.replace("NEW_LIMIT = 4", "NEW_LIMIT = 4\nLATE = 1"),
        "a later stage adds a constant",
    )
    held = stages.grounding_current(run, PipelineConfig())
    assert not held.ok and held.tags == [StatusTag.needs_schema_change]
    assert "LATE: no grounding entry" in held.message
    assert held.send_back is StageName.schema


def test_the_pr_prompt_says_so_when_there_is_no_grounding_record(repo: Path) -> None:
    note = stages.pr_grounding_note(make_run(repo))
    assert "the branch carries no grounding record" in note
    assert stages.grounding_text(StageName.loader, make_run(repo)) == ""


# --------------------------------------------------------------------------- #
# The standalone command
# --------------------------------------------------------------------------- #
def test_compare_only_prints_the_tables_and_runs_no_session(
    repo: Path, tmp_path: Path
) -> None:
    commit(repo, g.SCHEMA_RELPATH, BRANCH, "schema additions")
    runner = Session([])
    out = tmp_path / "out" / "comparison.json"
    text, status = orchestrator.ground_worktree(
        repo,
        PipelineConfig(),
        compare_only=True,
        runner=runner,
        schema_texts=lambda: [
            OpenSchema(pr=12, branch="feat/scerevisiae-other", text=OTHER_PR),
            OpenSchema(pr=13, branch="feat/scerevisiae-albert2018", text=BRANCH),
        ],
        schema_records=lambda: [],
        comparison_json=out,
    )
    assert status == 0 and runner.calls == []
    assert "### `ProteinNoisePhenotype` (class; family: Phenotype)" in text
    assert "open pull requests #12." in text  # its own pull request is left out
    saved = g.Comparison.model_validate_json(out.read_text())
    assert [s.added.symbol for s in saved.symbols][-2:] == [
        "ProteinNoisePhenotype",
        "NEW_LIMIT",
    ]
    assert git(repo, "status", "--short") == ""


def test_the_standalone_review_writes_the_record_on_the_pinned_model(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(orchestrator, "git_head", lambda cwd: ("abc123def", False))
    commit(repo, g.SCHEMA_RELPATH, BRANCH, "schema additions")
    decisions = all_justified(comparison_of())
    runner = Session([("G1", review(without(decisions, "CvScale")), None)])
    text, status = orchestrator.ground_worktree(
        repo,
        PipelineConfig(),
        compare_only=False,
        runner=runner,
        schema_texts=lambda: [],
        schema_records=lambda: [],
    )
    assert runner.calls[0]["model"] == "claude-fable-5-2"
    assert runner.calls[0]["cwd"] == repo
    assert "# Stage: schema" in runner.calls[0]["prompt"]
    assert status == 1 and "problem: CvScale: no decision" in text
    relpath = "database/schema_grounding/branch-feat-scerevisiae-albert2018.json"
    assert g.load_record(repo / relpath).review_sessions == ["G1"]
    assert git(repo, "status", "--short") == f"?? {relpath.split('/')[0]}/"


def test_a_branch_that_does_not_touch_schema_compares_to_nothing(repo: Path) -> None:
    commit(repo, "notes.md", "x\n", "notes")
    comparison = g.compare_worktree(repo)
    assert comparison.schema_changed is False and comparison.symbols == []
    assert comparison.branch == "feat/scerevisiae-albert2018"
    assert g.existing_grounding(repo) is None
    assert g.added_record_names(repo) == []
