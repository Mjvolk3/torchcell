# tests/torchcell/onboarding/test_registrar.py
# [[tests.torchcell.onboarding.test_registrar]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/onboarding/test_registrar.py
"""The registrar: canonical insertion, order independence, and the rebase resolver.

The registry files are the checkout's own, so these tests also pin that the
registrar leaves every registration already served exactly as it is.
"""

import ast
import difflib
import itertools
import os
import shutil
import subprocess
import sys
from bisect import bisect_right
from pathlib import Path

import pytest

from torchcell.onboarding import registrar as r

ROOT = Path(r.__file__).parents[2]


def _registration(slug: str, classes: list[str]) -> r.Registration:
    return r.Registration(
        slug=slug,
        datasets=[
            r.DatasetEntry(
                dataset_class=c,
                dataset_module=slug,
                adapter_class=c.removesuffix("Dataset") + "Adapter",
                adapter_module=f"{slug}_adapter",
            )
            for c in classes
        ],
    )


A = _registration(
    "fakea2099", ["ProteomeFakea2099Dataset", "AminoAcidFakea2099Dataset"]
)
B = _registration("airfake2001", ["MicroarrayAirfake2001Dataset"])
# A registration whose keys sort directly after A's in every container, so the two
# always insert at the same place and a rebase of one over the other conflicts. B's
# keys sort far from A's, so whether B collides with A depends on which served
# datasets happen to sort between them (Duveau 2021 now does).
B_NEXT = _registration("fakeb2099", ["MicroarrayFakeb2099Dataset"])


@pytest.fixture(scope="module")
def main() -> dict[str, str]:
    return r.worktree_texts(ROOT)


@pytest.fixture(scope="module")
def after_a(main: dict[str, str]) -> dict[str, str]:
    return r.registered(A, main, main, ROOT)


@pytest.fixture(scope="module")
def after_b(main: dict[str, str]) -> dict[str, str]:
    return r.registered(B, main, main, ROOT)


@pytest.fixture(scope="module")
def after_ab(after_a: dict[str, str]) -> dict[str, str]:
    return r.registered(B, after_a, after_a, ROOT)


def test_canonical_index_places_a_key_in_the_sorted_tail() -> None:
    keys = [(k, k) for k in ["m", "c", "x", "b", "d"]]
    # The last descent is x > b, so the tail is [b, d].
    assert r.canonical_index(keys, ("a", "a")) == 3
    assert r.canonical_index(keys, ("c", "c")) == 4
    assert r.canonical_index(keys, ("z", "z")) == 5
    assert r.canonical_index([], ("a", "a")) == 0


def _inserted(base: list[str], order: tuple[str, ...]) -> tuple[str, ...]:
    """``base`` with each key of ``order`` inserted at its canonical index in turn."""
    keys = [(k, k) for k in base]
    for key in order:
        keys.insert(r.canonical_index(keys, (key, key)), (key, key))
    return tuple(k for k, _ in keys)


def test_canonical_insertion_commutes_for_every_order() -> None:
    base = ["m", "c", "x", "b", "d", "e"]
    orders = itertools.permutations(["a", "c0", "dd", "z", "b"])
    assert {_inserted(base, order) for order in orders} == {
        ("m", "c", "x", "a", "b", "b", "c0", "d", "dd", "e", "z")
    }


def test_the_served_registry_files_are_fixed_points(main: dict[str, str]) -> None:
    sizes = r.family_sizes(main[r.RUNNERS])
    assert (
        r.rederive(r.rederive(main[r.TEST_RUNNERS], None), sizes)
        == main[r.TEST_RUNNERS]
    )
    for path, text in main.items():
        assert r.ruff_format(text, path, ROOT) == text, path
        change = r.delta(r.TARGETS[path], text, text)
        assert change.insertions == []
        assert change.clean


def test_import_containers_follow_isort_order(main: dict[str, str]) -> None:
    for path, name in [
        (r.DATASETS_INIT, "imports"),
        (r.ADAPTERS_INIT, "imports"),
        (r.ADAPTER_MAP, "adapter_names"),
        (r.ADAPTER_MAP, "dataset_imports"),
    ]:
        keys = [e.key for e in r.locate(r.TARGETS[path], main[path])[name].elements]
        assert keys == sorted(keys), (path, name)


def test_registration_is_independent_of_order(
    main: dict[str, str], after_b: dict[str, str], after_ab: dict[str, str]
) -> None:
    after_ba = r.registered(A, after_b, after_b, ROOT)
    assert after_ab == after_ba


def test_registration_only_adds_lines_and_keeps_every_served_entry(
    main: dict[str, str], after_ab: dict[str, str]
) -> None:
    for path in r.REGISTRY_FILES:
        old, new = main[path].split("\n"), after_ab[path].split("\n")
        ops = difflib.SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes()
        assert [op for op in ops if op[0] in ("delete", "replace")] == [], path
        target = r.TARGETS[path]
        before, after = r.locate(target, main[path]), r.locate(target, after_ab[path])
        for name, found in before.items():
            kept = [(e.key, e.text) for e in after[name].elements]
            old_elements = [(e.key, e.text) for e in found.elements]
            assert [e for e in kept if e in old_elements] == old_elements, name


def test_registration_writes_the_code_owned_entries(
    main: dict[str, str], after_a: dict[str, str]
) -> None:
    added = {
        path: [
            line[1:]
            for line in difflib.unified_diff(
                main[path].split("\n"), after_a[path].split("\n"), lineterm="", n=0
            )
            if line.startswith("+") and not line.startswith("+++")
        ]
        for path in r.REGISTRY_FILES
    }
    assert added[r.DATASETS_INIT] == [
        "from .fakea2099 import AminoAcidFakea2099Dataset as AminoAcidFakea2099Dataset",
        "from .fakea2099 import ProteomeFakea2099Dataset as ProteomeFakea2099Dataset",
        "",
        "fakea2099_datasets = "
        '["ProteomeFakea2099Dataset", "AminoAcidFakea2099Dataset"]',
        "    + fakea2099_datasets",
    ]
    assert (
        "    AminoAcidFakea2099Dataset: AminoAcidFakea2099Adapter,"
        in (added[r.ADAPTER_MAP])
    )
    assert added[r.TEST_PROJECTION] == [
        "        + 2  # fakea2099",
        '        "AminoAcidFakea2099Dataset",',
        '        "ProteomeFakea2099Dataset",',
    ]
    assert added[r.RUNNERS] == added[r.TEST_RUNNERS] == added[r.TEST_RAW_PINS] == []


def test_a_rebased_branch_resolves_to_the_registration_on_main(
    main: dict[str, str],
    after_a: dict[str, str],
    after_b: dict[str, str],
    after_ab: dict[str, str],
) -> None:
    for path in r.REGISTRY_FILES:
        resolved = r.resolve_file(
            path, main[path], after_a[path], after_b[path], after_ab[r.RUNNERS], ROOT
        )
        assert resolved == after_ab[path], path


def _family_keys(runners: str, family: str) -> list[str]:
    value = r._top(ast.parse(runners), family)
    assert isinstance(value, ast.Dict)
    return [r._literal_key(k) for k in value.keys if k is not None]


RUNNER_ENTRY = """    "proteome_fakea2099": {
        "root": "data/torchcell/proteome_fakea2099",
        "expected_count": 42,
        "provenance": PROV,
    },
"""


def _append_to_dict(text: str, node: ast.expr, entry: str) -> str:
    lines = text.split("\n")
    end = node.end_lineno
    assert end is not None
    return "\n".join(
        lines[: end - 1] + entry.rstrip("\n").split("\n") + lines[end - 1 :]
    )


def test_model_entries_move_to_their_place_and_are_pinned(main: dict[str, str]) -> None:
    head = dict(main)
    family = r._top(ast.parse(main[r.RUNNERS]), "PROTEIN_DATASETS")
    head[r.RUNNERS] = _append_to_dict(main[r.RUNNERS], family, RUNNER_ENTRY)
    out = r.registered(A, main, head, ROOT)
    keys = _family_keys(out[r.RUNNERS], "PROTEIN_DATASETS")
    served = _family_keys(main[r.RUNNERS], "PROTEIN_DATASETS")
    # The new key sorts inside the tail after the last descent, before its last served
    # key, so it moves up from the end where it was written. The position is recomputed
    # from the served keys, so a dataset added to the tail does not move it; the check
    # names the sorted neighbors rather than one served key (Martin-Perez 2017's
    # proteome_martinperez2017 now sorts between the new key and proteome_messner2021).
    tail = max(i for i in range(1, len(served)) if served[i - 1] > served[i])
    at = tail + bisect_right(served[tail:], "proteome_fakea2099")
    assert at < len(served) and "proteome_fakea2099" < served[at]
    assert at == tail or served[at - 1] < "proteome_fakea2099"
    assert keys == served[:at] + ["proteome_fakea2099"] + served[at:]
    oracles = r.locate(r.TARGETS[r.TEST_RUNNERS], out[r.TEST_RUNNERS])
    assert ('"proteome_fakea2099": 42,') in [
        e.text for e in oracles["oracles:PROTEIN_DATASETS"].elements
    ]
    sizes = r.family_sizes(out[r.RUNNERS])
    assert sizes["PROTEIN_DATASETS"] == len(served) + 1
    assert f"        + {len(served) + 1}  # PROTEIN_DATASETS" in out[r.TEST_RUNNERS]
    # Running it again changes nothing.
    assert r.registered(A, main, out, ROOT) == out


def test_a_served_class_cannot_be_registered_again(main: dict[str, str]) -> None:
    served = _registration("messner2021", ["ProteomeMessner2021Dataset"])
    with pytest.raises(ValueError, match="already registered with different source"):
        r.registered(served, main, main, ROOT)


def test_a_change_beyond_insertions_is_left_unresolved(
    main: dict[str, str], after_a: dict[str, str]
) -> None:
    head = main[r.RUNNERS] + "\n\ndef run_new_family(data_root: str) -> bool:\n"
    head += "    return True\n"
    resolved = r.resolve_file(
        r.RUNNERS, main[r.RUNNERS], after_a[r.RUNNERS], head, after_a[r.RUNNERS], ROOT
    )
    assert resolved is None


def test_written_imports_pass_isort(after_ab: dict[str, str]) -> None:
    for path in (r.DATASETS_INIT, r.ADAPTERS_INIT, r.ADAPTER_MAP):
        proc = subprocess.run(
            [
                sys.executable, "-m", "ruff", "check", "--select", "I",
                "--config", str(ROOT / "pyproject.toml"),
                "--stdin-filename", path, "-",
            ],
            input=after_ab[path], capture_output=True, text=True, cwd=ROOT,
        )  # fmt: skip
        assert proc.returncode == 0, proc.stdout


def _fake_modules(root: Path) -> None:
    for name, body in [
        (
            "torchcell/datasets/scerevisiae/fakea2099.py",
            "class ProteomeFakea2099Dataset:\n    pass\n\n\n"
            "class AminoAcidFakea2099Dataset:\n    pass\n",
        ),
        (
            "torchcell/adapters/fakea2099_adapter.py",
            "class ProteomeFakea2099Adapter:\n    pass\n\n\n"
            "class AminoAcidFakea2099Adapter:\n    pass\n",
        ),
        (
            "torchcell/datasets/scerevisiae/airfake2001.py",
            "class MicroarrayAirfake2001Dataset:\n    pass\n",
        ),
        (
            "torchcell/adapters/airfake2001_adapter.py",
            "class MicroarrayAirfake2001Adapter:\n    pass\n",
        ),
        (
            "torchcell/datasets/scerevisiae/fakeb2099.py",
            "class MicroarrayFakeb2099Dataset:\n    pass\n",
        ),
        (
            "torchcell/adapters/fakeb2099_adapter.py",
            "class MicroarrayFakeb2099Adapter:\n    pass\n",
        ),
    ]:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(body)


def test_discover_reads_modules_from_source(tmp_path: Path) -> None:
    _fake_modules(tmp_path)
    classes = ["ProteomeFakea2099Dataset", "AminoAcidFakea2099Dataset"]
    found = r.discover(tmp_path, "fakea2099", "scerevisiae", classes)
    assert found == A
    with pytest.raises(ValueError, match="defined in 0 modules"):
        r.discover(tmp_path, "x", "scerevisiae", ["MissingDataset"])
    with pytest.raises(ValueError, match="defined in 0 modules of .*ecoli"):
        r.discover(tmp_path, "x", "ecoli", ["ProteomeFakea2099Dataset"])
    with pytest.raises(ValueError, match="no registries for scerevisiae2"):
        r.discover(tmp_path, "x", "scerevisiae2", ["ProteomeFakea2099Dataset"])


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "GIT_EDITOR": "true"}
    return subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=t",
         "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *args],
        cwd=root, capture_output=True, text=True, env=env,
    )  # fmt: skip


def test_a_conflicted_rebase_is_resolved_by_the_registrar(
    tmp_path: Path, after_a: dict[str, str]
) -> None:
    after_a_next = r.registered(B_NEXT, after_a, after_a, ROOT)
    for path in [*r.REGISTRY_FILES, "pyproject.toml"]:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / path, tmp_path / path)
    _fake_modules(tmp_path)
    for name, body in [
        (
            "torchcell/datasets/scerevisiae/fakea2098.py",
            "class ProteomeFakea2098Dataset:\n    pass\n",
        ),
        (
            "torchcell/adapters/fakea2098_adapter.py",
            "class ProteomeFakea2098Adapter:\n    pass\n",
        ),
    ]:
        (tmp_path / name).write_text(body)
    assert _git(tmp_path, "init", "-q", "-b", "main").returncode == 0
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "main")
    _git(tmp_path, "update-ref", "refs/remotes/origin/main", "HEAD")
    for branch, registration in (("a", A), ("b", B_NEXT)):
        _git(tmp_path, "checkout", "-qb", branch, "main")
        assert r.register(tmp_path, registration)
        _git(tmp_path, "commit", "-qam", branch)
    _git(tmp_path, "checkout", "-q", "main")
    _git(tmp_path, "merge", "-q", "--ff-only", "a")
    _git(tmp_path, "update-ref", "refs/remotes/origin/main", "main")
    _git(tmp_path, "checkout", "-q", "b")
    assert _git(tmp_path, "rebase", "main").returncode != 0
    assert r.conflicted(tmp_path)
    done, left = r.resolve(tmp_path)
    assert left == [] and done
    assert _git(tmp_path, "rebase", "--continue").returncode == 0
    assert r.worktree_texts(tmp_path) == after_a_next
    assert r.register(tmp_path, B_NEXT, write=False) == []


# --------------------------------------------------------------------------- #
# Bacteria: the same guarantees over the E. coli and P. putida registry files
# --------------------------------------------------------------------------- #
BACTERIAL_FILES = tuple(f for f in r.ALL_REGISTRY_FILES if f not in r.REGISTRY_FILES)


def _bacterial(slug: str, organism: r.Organism, classes: list[str]) -> r.Registration:
    return _registration(slug, classes).model_copy(update={"organism": organism})


C = _bacterial(
    "fakec2099", "ecoli", ["RnaseqFakec2099Dataset", "GrowthFakec2099Dataset"]
)
D = _bacterial("faked2001", "pputida", ["TiterFaked2001Dataset"])


def _after(registration: r.Registration, texts: dict[str, str]) -> dict[str, str]:
    """Every registry file after one registration on ``texts``."""
    return {**texts, **r.registered(registration, texts, texts, ROOT)}


@pytest.fixture(scope="module")
def every() -> dict[str, str]:
    return r.worktree_texts(ROOT, r.ALL_REGISTRY_FILES)


@pytest.fixture(scope="module")
def after_c(every: dict[str, str]) -> dict[str, str]:
    return _after(C, every)


@pytest.fixture(scope="module")
def after_d(every: dict[str, str]) -> dict[str, str]:
    return _after(D, every)


@pytest.fixture(scope="module")
def after_cd(after_c: dict[str, str]) -> dict[str, str]:
    return _after(D, after_c)


def test_bacterial_registry_files_are_the_measured_set() -> None:
    # The files Borchert 2023 (#913) and Banerjee 2024 edited by hand, measured with
    # git show --stat; runners.py and its test only when a verification entry is added.
    assert r.registry_files("ecoli") == (
        "torchcell/datasets/ecoli/__init__.py",
        r.ADAPTERS_INIT,
        r.ADAPTER_MAP,
        r.RUNNERS,
        r.TEST_RUNNERS,
        r.TEST_PROJECTION,
        "tests/torchcell/adapters/test_bacterial_adapters.py",
        "tests/torchcell/adapters/_bacterial_adapter_cases.py",
        "torchcell/knowledge_graphs/conf/kg_bacteria.yaml",
    )
    assert r.registry_files("pputida")[0] == "torchcell/datasets/pputida/__init__.py"
    assert r.registry_files("scerevisiae") == r.REGISTRY_FILES


def test_the_served_bacterial_registry_files_are_fixed_points(
    every: dict[str, str],
) -> None:
    for path in BACTERIAL_FILES:
        text = every[path]
        assert r.ruff_format(text, path, ROOT) == text, path
        change = r.delta(r.TARGETS[path], text, text)
        assert change.insertions == [] and change.clean, path


def test_the_bacterial_containers_hold_every_served_bacterial_entry(
    every: dict[str, str],
) -> None:
    kg = r.locate(r.TARGETS[r.KG_BACTERIA], every[r.KG_BACTERIA])["datasets"]
    served = r.locate(r.TARGETS[r.TEST_PROJECTION], every[r.TEST_PROJECTION])
    in_map = r.locate(r.TARGETS[r.ADAPTER_MAP], every[r.ADAPTER_MAP])
    mapped = {e.key for o in r.BACTERIA for e in in_map[f"map:{o}"].elements}
    assert {e.key for e in kg.elements} == {
        e.key for e in served["bacterial_served"].elements
    }
    assert mapped == {e.key for e in kg.elements}
    assert not mapped & {e.key for e in in_map["map"].elements}
    counts = r.locate(
        r.TARGETS[r.TEST_BACTERIAL_ADAPTERS], every[r.TEST_BACTERIAL_ADAPTERS]
    )
    assert sorted(counts) == sorted(f"count:{n}" for n in r.BACTERIAL_COUNT_TESTS)


def test_bacterial_import_containers_follow_isort_order(every: dict[str, str]) -> None:
    for path, name in [
        (r.ECOLI_INIT, "imports"),
        (r.PPUTIDA_INIT, "imports"),
        (r.ADAPTER_MAP, "dataset_imports:ecoli"),
        (r.ADAPTER_MAP, "dataset_imports:pputida"),
        (r.TEST_BACTERIAL_CASES, "adapter_names"),
        (r.TEST_BACTERIAL_CASES, "dataset_imports:ecoli"),
        (r.TEST_BACTERIAL_CASES, "dataset_imports:pputida"),
    ]:
        keys = [e.key for e in r.locate(r.TARGETS[path], every[path])[name].elements]
        assert keys == sorted(keys), (path, name)


def test_bacterial_registration_is_independent_of_order(
    after_d: dict[str, str], after_cd: dict[str, str]
) -> None:
    assert _after(C, after_d) == after_cd


def test_bacterial_registration_only_adds_lines_and_keeps_every_served_entry(
    every: dict[str, str], after_cd: dict[str, str]
) -> None:
    for path in BACTERIAL_FILES + (r.ADAPTERS_INIT, r.ADAPTER_MAP, r.TEST_PROJECTION):
        old, new = every[path].split("\n"), after_cd[path].split("\n")
        ops = difflib.SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes()
        assert [op for op in ops if op[0] in ("delete", "replace")] == [], path
        target = r.TARGETS[path]
        before, after = r.locate(target, every[path]), r.locate(target, after_cd[path])
        for name, found in before.items():
            kept = [(e.key, e.text) for e in after[name].elements]
            old_elements = [(e.key, e.text) for e in found.elements]
            assert [e for e in kept if e in old_elements] == old_elements, name


def _added(before: dict[str, str], after: dict[str, str], path: str) -> list[str]:
    return [
        line[1:]
        for line in difflib.unified_diff(
            before[path].split("\n"), after[path].split("\n"), lineterm="", n=0
        )
        if line.startswith("+") and not line.startswith("+++")
    ]


def test_bacterial_registration_writes_the_code_owned_entries(
    every: dict[str, str], after_c: dict[str, str]
) -> None:
    assert _added(every, after_c, r.ECOLI_INIT) == [
        "from .fakec2099 import GrowthFakec2099Dataset as GrowthFakec2099Dataset",
        "from .fakec2099 import RnaseqFakec2099Dataset as RnaseqFakec2099Dataset",
    ]
    assert _added(every, after_c, r.PPUTIDA_INIT) == []
    adapters = _added(every, after_c, r.ADAPTERS_INIT)
    assert '    "RnaseqFakec2099Adapter",' in adapters
    assert '    "GrowthFakec2099Adapter",' in adapters
    ecoli = r.locate(r.TARGETS[r.ADAPTERS_INIT], after_c[r.ADAPTERS_INIT])
    assert "RnaseqFakec2099Adapter" in {
        e.key for e in ecoli["items:ecoli_adapters"].elements
    }
    in_map = r.locate(r.TARGETS[r.ADAPTER_MAP], after_c[r.ADAPTER_MAP])
    assert {"RnaseqFakec2099Dataset", "GrowthFakec2099Dataset"} <= {
        e.key for e in in_map["map:ecoli"].elements
    }
    assert "from torchcell.datasets.ecoli.fakec2099 import (" in _added(
        every, after_c, r.ADAPTER_MAP
    ) or (
        "from torchcell.datasets.ecoli.fakec2099 import GrowthFakec2099Dataset, "
        "RnaseqFakec2099Dataset"
    ) in _added(every, after_c, r.ADAPTER_MAP)
    assert (
        _added(every, after_c, r.TEST_BACTERIAL_ADAPTERS)
        == ["        + 2  # fakec2099"] * 3
    )
    assert _added(every, after_c, r.KG_BACTERIA) == [
        "  - GrowthFakec2099Dataset",
        "  - RnaseqFakec2099Dataset",
    ]
    assert "        + 2  # fakec2099" in _added(every, after_c, r.TEST_PROJECTION)
    assert '    "RnaseqFakec2099Dataset",' in _added(every, after_c, r.TEST_PROJECTION)
    cases = _added(every, after_c, r.TEST_BACTERIAL_CASES)
    assert "    RnaseqFakec2099Adapter," in cases
    assert r.registered(C, every, after_c, ROOT) == {
        p: after_c[p] for p in r.registry_files("ecoli")
    }


def test_a_pputida_entry_stays_in_the_pputida_run_of_the_map(
    after_cd: dict[str, str],
) -> None:
    in_map = r.locate(r.TARGETS[r.ADAPTER_MAP], after_cd[r.ADAPTER_MAP])
    ecoli, pputida = in_map["map:ecoli"].elements, in_map["map:pputida"].elements
    assert "TiterFaked2001Dataset" in {e.key for e in pputida}
    assert ecoli[-1].end < pputida[0].start


CASE_ENTRY = """    _case(
        RnaseqFakec2099Adapter,
        "fakec2099",
        "rnaseq_fakec2099",
        RnaseqFakec2099Dataset,
        RNASEQ,
    ),
"""


def test_a_model_written_case_moves_to_its_place_and_is_kept(
    every: dict[str, str],
) -> None:
    head = dict(every)
    cases = r._top(ast.parse(every[r.TEST_BACTERIAL_CASES]), "BACTERIAL")
    head[r.TEST_BACTERIAL_CASES] = _append_to_dict(
        every[r.TEST_BACTERIAL_CASES], cases, CASE_ENTRY
    )
    out = {**every, **r.registered(C, every, head, ROOT)}
    found = r.locate(r.TARGETS[r.TEST_BACTERIAL_CASES], out[r.TEST_BACTERIAL_CASES])
    texts = [e.text for e in found["cases"].elements]
    assert texts.count(CASE_ENTRY.rstrip("\n").replace("\n    ", "\n")[4:]) == 1
    assert {**every, **r.registered(C, every, out, ROOT)} == out


def test_a_rebased_bacterial_branch_resolves_to_the_registration_on_main(
    every: dict[str, str],
    after_c: dict[str, str],
    after_d: dict[str, str],
    after_cd: dict[str, str],
) -> None:
    for path in BACTERIAL_FILES + (r.ADAPTERS_INIT, r.ADAPTER_MAP, r.TEST_PROJECTION):
        resolved = r.resolve_file(
            path, every[path], after_c[path], after_d[path], after_cd[r.RUNNERS], ROOT
        )
        assert resolved == after_cd[path], path


def test_a_conflicted_bacterial_rebase_is_resolved_by_the_registrar(
    tmp_path: Path, after_cd: dict[str, str]
) -> None:
    for path in [*r.ALL_REGISTRY_FILES, "pyproject.toml"]:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / path, tmp_path / path)
    assert _git(tmp_path, "init", "-q", "-b", "main").returncode == 0
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "main")
    _git(tmp_path, "update-ref", "refs/remotes/origin/main", "HEAD")
    for branch, registration in (("c", C), ("d", D)):
        _git(tmp_path, "checkout", "-qb", branch, "main")
        assert r.register(tmp_path, registration)
        _git(tmp_path, "commit", "-qam", branch)
    _git(tmp_path, "checkout", "-q", "main")
    _git(tmp_path, "merge", "-q", "--ff-only", "c")
    _git(tmp_path, "update-ref", "refs/remotes/origin/main", "main")
    _git(tmp_path, "checkout", "-q", "d")
    assert _git(tmp_path, "rebase", "main").returncode != 0
    assert r.conflicted(tmp_path)
    done, left = r.resolve(tmp_path)
    assert left == [] and done
    assert _git(tmp_path, "rebase", "--continue").returncode == 0
    assert r.worktree_texts(tmp_path, r.registry_files("pputida")) == {
        p: after_cd[p] for p in r.registry_files("pputida")
    }
    assert r.register(tmp_path, D, write=False) == []


def test_discover_reads_bacterial_modules_from_source(tmp_path: Path) -> None:
    for name, body in [
        ("torchcell/datasets/pputida/faked2001.py", "class TiterFaked2001Dataset:\n"),
        ("torchcell/adapters/faked2001_adapter.py", "class TiterFaked2001Adapter:\n"),
    ]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(body + "    pass\n")
    found = r.discover(tmp_path, "faked2001", "pputida", ["TiterFaked2001Dataset"])
    assert found == D


def test_a_served_bacterial_class_cannot_be_registered_again(
    every: dict[str, str],
) -> None:
    served = _bacterial(
        "borchert2023_contrast", "pputida", ["FitnessContrastBorchert2023Dataset"]
    )
    with pytest.raises(ValueError, match="already registered with different source"):
        r.registered(served, every, every, ROOT)


def test_written_bacterial_imports_pass_isort(after_cd: dict[str, str]) -> None:
    for path in (
        r.ECOLI_INIT,
        r.PPUTIDA_INIT,
        r.ADAPTERS_INIT,
        r.ADAPTER_MAP,
        r.TEST_BACTERIAL_CASES,
    ):
        proc = subprocess.run(
            [
                sys.executable, "-m", "ruff", "check", "--select", "I",
                "--config", str(ROOT / "pyproject.toml"),
                "--stdin-filename", path, "-",
            ],
            input=after_cd[path], capture_output=True, text=True, cwd=ROOT,
        )  # fmt: skip
        assert proc.returncode == 0, (path, proc.stdout)
