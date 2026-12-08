# tests/torchcell/datasets/scerevisiae/_nguyenba2022_release.py
"""The synthetic Nguyen Ba 2022 release the loader tests build.

Every file is written in the released format the loader reads, so nothing is patched
but the release-size constants.

``segregant_info.txt``: strains ``Number`` 0, 1, 2, 3. ``SNP_list.txt`` is the
N'Guessan fixture's (the same Dryad file): four SNPs out of order (snp1 chromosome
1:300, snp2 1:100, snp3 3:150, snp4 1:200), sorted order [1, 3, 0, 2]. The five geno
files hold P(RM) by geno column 0..3:

    geno_data_1: 0: .20 .99 .98 .97 -> 4 blocks      1: .50 .01 .99 .02 -> 3 blocks
    geno_data_2: 2: 0 0 1 0         -> 2 blocks
    geno_data_3: 3: 1 1 1 1         -> 2 blocks (all RM, one run per chromosome)
    geno_data_4, geno_data_5: no rows

Phenotypes: 18 files. In the file of condition j (Table 1 order, from 0) strain i has
fitness ``-(j + 1) / 100 - i / 1000`` and standard error ``(i + 1) / 1000``, printed
with ``repr``. Three rows print ``nan nan``: strain 0 in ``30C``, strain 2 in ``li``,
strain 3 in ``mol``. So 4 x 18 = 72 released rows and 69 records, 17 for strains 0, 2
and 3 and 18 for strain 1. Records are written strain by strain in geno order, each
strain's conditions in Table 1 order.

Gene set (the N'Guessan stub genome): YAL001C (chrI 120-180) and YCL001W (chrIII
140-160) lie in the marker span; YAL002W and YFL026W do not.
"""

from __future__ import annotations

import gzip
import pickle
from pathlib import Path
from typing import Any

import lmdb
import pytest

from tests.torchcell.datasets.scerevisiae import _nguessan2025_release as panel
from tests.torchcell.datasets.scerevisiae._boocock2025_release import (
    _write_genomes_tier,
)
from torchcell.datasets.scerevisiae import nguyenba2022 as m
from torchcell.literature.manifest import ROLE_RAW_DATA, ArtifactRecord, Manifest

NUMBERS = [0, 1, 2, 3]
GENO: dict[str, dict[int, list[float]]] = {
    "geno_data_1.txt.gz": {0: [0.20, 0.99, 0.98, 0.97], 1: [0.50, 0.01, 0.99, 0.02]},
    "geno_data_2.txt.gz": {2: [0.0, 0.0, 1.0, 0.0]},
    "geno_data_3.txt.gz": {3: [1.0, 1.0, 1.0, 1.0]},
    "geno_data_4.txt.gz": {},
    "geno_data_5.txt.gz": {},
}
#: (strain, condition) rows the release prints as ``nan``.
MISSING = {(0, "30C"), (2, "li"), (3, "mol")}
EXPECTED_STORED = {
    name: len(NUMBERS) - sum(1 for _, c in MISSING if c == name)
    for name in m.CONDITION_NAMES
}
N_RECORDS = 69


def fitness(strain: int, condition: str) -> float:
    """The synthetic fitness of one strain in one condition."""
    return -(m.CONDITION_NAMES.index(condition) + 1) / 100 - strain / 1000


def std_error(strain: int) -> float:
    """The synthetic standard error of one strain (the same in every condition)."""
    return (strain + 1) / 1000


def segregant_info(numbers: list[int] = NUMBERS) -> str:
    """``segregant_info.txt`` with the deposited header."""
    lines = ["\t".join(m.SEGREGANT_INFO_COLUMNS)]
    lines += [f"{n}\t{n + 1}\t1\t1\t1\tA{n + 1}\tACGT\tTGCA" for n in numbers]
    return "\n".join(lines) + "\n"


def pheno_text(condition: str, numbers: list[int] = NUMBERS) -> str:
    """One phenotype file's text: header, one row per strain, the closing count."""
    lines = ["\t".join(m.PHENO_HEADER)]
    measured = 0
    for n in numbers:
        if (n, condition) in MISSING:
            lines.append(f"{n}\tnan\tnan")
        else:
            lines.append(f"{n}\t{fitness(n, condition)!r}\t{std_error(n)!r}")
            measured += 1
    lines.append(f"{m.PHENO_TRAILER} \t{measured}")
    return "\n".join(lines) + "\n"


def write_gz(path: Path, text: str) -> None:
    """Write ``text`` gzipped."""
    with gzip.open(path, "wt") as handle:
        handle.write(text)


def write_release(raw: Path) -> None:
    """Every file the loader reads, under ``raw/`` with its released name."""
    raw.mkdir(parents=True, exist_ok=True)
    (raw / m.README_NAME).write_text("Dryad README placeholder\n")
    (raw / m.SNP_LIST_NAME).write_text(panel.snp_list())
    (raw / m.SEGREGANT_INFO_NAME).write_text(segregant_info())
    for name, rows in GENO.items():
        panel.geno_gz(raw / name, rows)
    for condition in m.CONDITION_NAMES:
        write_gz(raw / m.pheno_name(condition), pheno_text(condition))


def write_mirror(data_root: Path, raw: Path) -> dict[str, str]:
    """Copy ``raw/`` into a raw mirror with its manifest; return ``{name: sha256}``."""
    mirror = data_root / "torchcell-raw" / m.CITATION_KEY
    (mirror / m.DRYAD_DIR).mkdir(parents=True, exist_ok=True)
    pins: dict[str, str] = {}
    records: list[ArtifactRecord] = []
    for name in m.RAW_SHA256:
        data = (raw / name).read_bytes()
        (mirror / m.raw_relpath(name)).write_bytes(data)
        pins[name] = panel.sha256(raw / name)
        records.append(
            ArtifactRecord(
                path=m.raw_relpath(name),
                role=ROLE_RAW_DATA,
                bytes=len(data),
                sha256=pins[name],
            )
        )
    manifest = Manifest(
        citation_key=m.CITATION_KEY, files=records, provenance_complete=True
    )
    (mirror / "manifest.json").write_text(manifest.model_dump_json(indent=2))
    return pins


def patch_sizes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the release-size constants at the synthetic release."""
    monkeypatch.setattr(m, "N_SEGREGANTS", len(NUMBERS))
    monkeypatch.setattr(m, "N_MARKERS", 4)
    monkeypatch.setattr(m, "EXPECTED_STORED", dict(EXPECTED_STORED))
    monkeypatch.setattr(m, "EXPECTED_RECORDS", N_RECORDS)


def stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write the release and the genomes tier and patch the sizes; return the root."""
    patch_sizes(monkeypatch)
    data_root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    root = tmp_path / "nguyenba2022"
    write_release(root / "raw")
    _write_genomes_tier(data_root)
    return root


def build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> m.SegregantFitnessNguyenBa2022Dataset:
    """Build the store from the synthetic release."""
    root = stage(tmp_path, monkeypatch)
    return m.SegregantFitnessNguyenBa2022Dataset(root=str(root), genome=panel.genome())


def raw_records(root: str | Path) -> list[dict[str, Any]]:
    """Every stored record, unpickled and unresolved, in key order."""
    env = lmdb.open(str(Path(root) / "processed" / "lmdb"), readonly=True, lock=False)
    with env.begin() as txn:
        records = [pickle.loads(v) for _, v in txn.cursor()]
    env.close()
    return records
