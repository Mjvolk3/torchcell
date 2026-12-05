# tests/torchcell/verification/test_segregant_growth_replicates
# [[tests.torchcell.verification.test_segregant_growth_replicates]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_segregant_growth_replicates
"""The store-independent parts of the per-replicate segregant growth verifier.

The rules that read a built store run on the synthetic Bloom 2013 release in
``tests/torchcell/datasets/scerevisiae/test_bloom2013.py``, which owns that release.
"""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

from torchcell.datasets.scerevisiae import bloom2013
from torchcell.verification.report import Level, Provenance
from torchcell.verification.segregant_growth_replicates import (
    _audit_archive_quote,
    trait_signatures,
)
from torchcell.verification.sourced import SourcedValue

_QUOTE = "R.e.YPD = Results.exp[!grepl('YNB|ynb', R.e.a$condition)]"


def test_the_46_traits_are_46_distinct_environment_signatures() -> None:
    """A record's trait is read off its environment, so no two traits may share one."""
    signatures = trait_signatures()
    assert list(signatures) == list(bloom2013.build_traits())
    assert len(set(signatures.values())) == 46
    assert signatures["YPD"] == ((), 30.0, "YPD agar plate (Bloom 2013)", 48.0)
    assert signatures["YNB"] == ((), 30.0, "YNB agar plate (Bloom 2013)", 48.0)
    assert signatures["YPD:37C"] == ((), 37.0, "YPD agar plate (Bloom 2013)", 48.0)
    perturbations, temperature, medium, hours = signatures["Copper"]
    assert (temperature, medium, hours) == (30.0, "YPD agar plate (Bloom 2013)", 48.0)
    assert len(perturbations) == 1
    assert perturbations[0][1:5] == ("copper", "", "6.0", "mM")


def _archive(raw_root: Path, r_source: str) -> tuple[Path, str]:
    path = raw_root / bloom2013.CITATION_KEY / bloom2013.CODE_ZIP_REL
    path.parent.mkdir(parents=True)
    with zipfile.ZipFile(path, "w") as handle:
        handle.writestr("README.txt", _QUOTE)
        handle.writestr("plate_growth/plateGrowth.R", r_source)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def _sourced(sha256: str, quote: str = _QUOTE) -> SourcedValue:
    return SourcedValue(
        value="YPD for every non-YNB plate",
        provenance=Provenance(
            source_uri=bloom2013.CODE_ZIP_REL,
            citation_key=bloom2013.CITATION_KEY,
            sha256=sha256,
        ),
        quote=quote,
    )


def test_archive_quote_is_found_in_an_r_member_of_the_pinned_zip(
    tmp_path: Path,
) -> None:
    _, sha = _archive(tmp_path, f"x = 1\n{_QUOTE}\n")
    audit = _audit_archive_quote(_sourced(sha), tmp_path)
    assert (audit.level, audit.name, audit.passed) == (
        Level.L3,
        "provenance_audit",
        True,
    )
    assert audit.message == "quote found in an .R member of R_code.zip"
    assert audit.details == {
        "source": "code/R_code.zip",
        "sha256_ok": True,
        "quote_present": True,
    }


def test_archive_quote_only_in_a_non_r_member_or_at_another_digest_fails(
    tmp_path: Path,
) -> None:
    # the quote is in README.txt only: a text file is not the authors' code
    _, sha = _archive(tmp_path, "x = 1\n")
    absent = _audit_archive_quote(_sourced(sha), tmp_path)
    assert (absent.passed, absent.message) == (
        False,
        "quote NOT found in an .R member of R_code.zip",
    )
    assert absent.details["sha256_ok"] is True
    drifted = _audit_archive_quote(_sourced("0" * 64), tmp_path)
    assert (drifted.passed, drifted.message) == (False, "sha256 drift on R_code.zip")
    assert drifted.details["quote_present"] is False
