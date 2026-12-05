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
    # The tail after the last descent is [proteome_messner2021]; the new key sorts
    # before it, so it moves up from the end where it was written.
    assert keys == served[:-1] + ["proteome_fakea2099", served[-1]]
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
    with pytest.raises(ValueError, match="not ecoli"):
        r.discover(tmp_path, "x", "ecoli", ["ProteomeFakea2099Dataset"])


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
    # The second registration sorts directly before ``A`` in every container (slug,
    # module and class keys alike), so the two insertions touch and git conflicts
    # whatever real datasets the tree registers. ``B`` stopped conflicting with ``A``
    # once a real slug sorted between ``airfake2001`` and ``fakea2099``.
    near = _registration("fakea2098", ["ProteomeFakea2098Dataset"])
    after_both = r.registered(near, after_a, after_a, ROOT)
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
    for branch, registration in (("a", A), ("b", near)):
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
    assert r.worktree_texts(tmp_path) == after_both
    assert r.register(tmp_path, near, write=False) == []
