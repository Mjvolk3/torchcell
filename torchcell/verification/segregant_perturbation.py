# torchcell/verification/segregant_perturbation
# [[torchcell.verification.segregant_perturbation]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/segregant_perturbation
# Test file: tests/torchcell/verification/test_segregant_perturbation.py
"""L0-L4 verifier for perturbation-on-segregant datasets (Hale 2024, Goldstein 2025).

A ``SegregantPerturbationExperiment`` carries a ``PerturbedSegregantGenotype``: an
inferred haplotype mosaic (the background) plus designed gene-keyed perturbations. The
segregant growth verifier reads ``segregant_id``/``blocks`` at the genotype's top level
and the environment-response verifier reads only ``perturbations``, so neither sees both
halves. This module is one streaming pass over the records plus a pass over the released
files that re-derives what the records claim:

- L0 ``structural`` -- every experiment validates as ``SegregantPerturbationExperiment``,
  the class its ``experiment_type`` names (each distinct interned background and
  environment is validated once and reused).
- L1 ``count``; ``lineage_uniqueness`` (one record per (assay, double barcode));
  ``screen_partition`` (per-assay record counts equal the release's gene-targeting rows);
  ``ledger_balance`` (served + ledgered rows = released rows, per assay); plus the shared
  rules (gap census, canonical gene names, uncertainty sanity, compound identity, media
  membership).
- L2 ``value_fidelity`` (every stored fitness, error, background, guide and ORF equals
  its released cell); ``normalization_reproduced`` (each assay's released ``fitness`` is
  its ``raw_fitness`` minus ONE constant, and that constant is recomputed from the 77
  retained control gRNAs and the CON mean); ``mosaic_round_trip`` (every background
  re-expands to its released column at that column's called markers, and the parent role
  is held only by the BY column).
- L3 ``reference_zero``; ``environment_documented`` (ATC1/ATC2 carry anhydrotetracycline
  at the sourced dose, CON nothing; 21 C, SC-Ura, 10 generations); ``measurement_typed``;
  ``sourced_values`` (every quote still in its sha256-pinned source).
- L4 ``matrix_subset_agreement`` (Supplemental Data 2 is a subset of 12 and agrees at
  every called cell); ``variant_reference`` (every SNV and deletion of the 3S variant
  table carries the S288C R64-4-1 base as its reference); ``guide_targets`` (each served
  guide's released ORF equals Supplemental Data 3's); ``parents_pinned`` (both parent
  refs resolve to bytes with the pinned sha256); gene containment in SGD (shared rule).

What differs between the two releases of the pool is a ``Release``: the assays and their
files, the marker matrix, the control-gRNA counts, the quotes to audit and the two
cross-file L4 rules. ``hale_release`` is the description above. ``goldstein_release``
(Goldstein 2025, the same pool in glycerol plus ethanol) has two assays (R_ATC, R_CON),
releases only the 5,717-marker matrix, and carries no guide table of its own, so its L4
rules are ``matrix_shared_with_hale2024`` (the deposit's matrix hashes to Hale 2024
Supplemental Data 2's pinned sha256) and ``guide_targets`` against Hale 2024's
Supplemental Data 3 read from that paper's raw mirror.
"""

from __future__ import annotations

import math
import os.path as osp
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from torchcell.datasets.scerevisiae import goldstein2025 as g
from torchcell.datasets.scerevisiae import hale2024 as h
from torchcell.verification.common import SharedRecordRules
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
    sha256_file,
)
from torchcell.verification.sourced import SourcedValue, audit_sourced_value

Record = dict[str, Any]


def _result(
    level: Level, name: str, passed: bool, message: str, **details: Any
) -> LevelResult:
    return LevelResult(
        level=level, name=name, passed=passed, message=message, details=details
    )


#: Goldstein 2025 control gRNAs, measured on Supplemental Information 10 and 11 by
#: ``experiments/database/scripts/goldstein2025_normalization_check.py``: 85 guides
#: carry ``gene_orf`` NA in each table (the paper's text says 83), and 78 remain after
#: ``2_R_BAR_flasknorm_V20.R`` drops the 7 whose mean raw fitness is negative in either.
GOLDSTEIN_CONTROL_GUIDES_RELEASED = 85
GOLDSTEIN_CONTROL_GUIDES_RETAINED = 78
#: Backgrounds with at least one Goldstein 2025 record (same script): 171 segregant
#: columns plus the BY parent; ``BYa_1C_D8`` has records only in R_CON.
GOLDSTEIN_N_BACKGROUNDS = 172


class Release(BaseModel):
    """What one release of the CRISPRi x segregant pool looks like to the verifier."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    #: the loader's assay specs (``screen_id``, ``released_file``, ``zip_member``,
    #: ``induced``)
    assays: list[Any]
    #: the uninduced assay whose mean the normalization sets to zero
    control_screen: str
    #: the marker matrix the backgrounds were encoded from, in ``raw/``
    matrix_file: str
    n_backgrounds: int
    atc_dose_ug_per_ml: float
    #: control gRNAs the ledger must list, and those the normalization retains
    n_control_guides: int
    n_control_guides_retained: int
    library_sourced: list[SourcedValue]
    raw_sourced: list[SourcedValue]
    #: a sparser matrix in ``raw/`` that must be a subset of ``matrix_file`` (Hale 2024)
    subset_matrix_file: str | None = None
    #: the sha256 ``matrix_file`` must share with another release's pinned matrix
    shared_matrix_sha256: str | None = None
    #: the guide table's pinned sha256 when it is read from another paper's mirror
    guide_library_sha256: str | None = None


def hale_release() -> Release:
    """Hale 2024: ATC1, ATC2, CON; Supplemental Data 12 matrix, 2 its subset."""
    return Release(
        assays=list(h.ASSAYS),
        control_screen="CON",
        matrix_file=h.SD12,
        n_backgrounds=h.N_BACKGROUNDS,
        atc_dose_ug_per_ml=h.ATC_DOSE_UG_PER_ML.value,
        n_control_guides=h.CONTROL_GUIDES.value,
        n_control_guides_retained=h.CONTROL_GUIDES.value
        - h.CONTROL_GUIDES_REMOVED.value,
        library_sourced=list(h.SOURCED_VALUES),
        raw_sourced=list(h.CODE_SOURCED_VALUES),
        subset_matrix_file=h.SD2,
    )


def goldstein_release() -> Release:
    """Goldstein 2025: R_ATC, R_CON; the deposit's matrix is Hale 2024's Data 2."""
    code = [sv for sv in g.DEFERRED_TO_HALE if sv in h.CODE_SOURCED_VALUES]
    paper = [sv for sv in g.DEFERRED_TO_HALE if sv not in h.CODE_SOURCED_VALUES]
    return Release(
        assays=list(g.ASSAYS),
        control_screen="R_CON",
        matrix_file=g.MATRIX,
        n_backgrounds=GOLDSTEIN_N_BACKGROUNDS,
        atc_dose_ug_per_ml=g.ATC_DOSE_UG_PER_ML.value,
        n_control_guides=GOLDSTEIN_CONTROL_GUIDES_RELEASED,
        n_control_guides_retained=GOLDSTEIN_CONTROL_GUIDES_RETAINED,
        library_sourced=[*g.SOURCED_VALUES, *paper],
        raw_sourced=[*g.RAW_SOURCED_VALUES, *code],
        shared_matrix_sha256=h.RELEASED_FILES[h.SD2].sha256,
        guide_library_sha256=h.RELEASED_FILES[h.SD3].sha256,
    )


class ReleasedAssay:
    """One assay's released gene-targeting rows, indexed by double barcode."""

    def __init__(self, spec: Any, frame: pd.DataFrame) -> None:
        """Index ``frame`` (the full released table) by ``<geno_bc>_<guide_bc>``."""
        self.spec = spec
        self.n_released = len(frame)
        gene = frame[frame["gene_orf"].notna()]
        self.n_gene_rows = len(gene)
        ids = (
            gene["geno_bc"].astype(str) + "_" + gene["guide_bc"].astype(str)
        ).tolist()
        self.row_of = {rid: i for i, rid in enumerate(ids)}
        self.fitness = gene["fitness"].to_numpy(dtype=float)
        self.error = gene["error"].to_numpy(dtype=float)
        self.genotype = gene["genotype"].astype(str).tolist()
        self.guide = gene["guide_seq"].astype(str).tolist()
        self.orf = gene["gene_orf"].astype(str).tolist()
        self.seen = np.zeros(len(gene), dtype=bool)


def normalization_offsets(
    raw: dict[str, pd.DataFrame], control_screen: str = "CON"
) -> tuple[dict[str, float], dict[str, float], int]:
    """(released offset per assay, recomputed offset per assay, retained control count).

    Recomputed as ``analysis_code.R`` (Hale 2024) and ``2_R_BAR_flasknorm_V20.R``
    (Goldstein 2025) do: the per-guide mean ``raw_fitness`` in each assay; control gRNAs
    (``gene_orf`` NA in every assay) whose mean is negative in ANY assay are dropped;
    each assay is shifted by the median of the remaining control means; then every assay
    by the mean of the shifted ``control_screen`` values. The released offset is the
    constant ``raw_fitness - fitness`` (its spread is returned by the caller's check).
    """
    means = {k: d.groupby("guide_seq")["raw_fitness"].mean() for k, d in raw.items()}
    controls = set.intersection(
        *(set(d.loc[d["gene_orf"].isna(), "guide_seq"]) for d in raw.values())
    )
    low = {g for g in controls for m in means.values() if m[g] < 0}
    kept = sorted(controls - low)
    medians = {k: float(np.median(m[kept])) for k, m in means.items()}
    con_mean = float(
        (raw[control_screen]["raw_fitness"] - medians[control_screen]).mean()
    )
    recomputed = {k: medians[k] + con_mean for k in raw}
    released = {
        k: float((d["raw_fitness"] - d["fitness"]).mean()) for k, d in raw.items()
    }
    return released, recomputed, len(kept)


def read_released_tables(
    raw_dir: str | Path, specs: list[Any] | None = None
) -> tuple[dict[str, ReleasedAssay], dict[str, pd.DataFrame]]:
    """Every assay's lineage table: the indexed gene rows, and the raw normalization view."""
    import zipfile

    assays: dict[str, ReleasedAssay] = {}
    raw: dict[str, pd.DataFrame] = {}
    for spec in h.ASSAYS if specs is None else specs:
        path = osp.join(raw_dir, spec.released_file)
        with zipfile.ZipFile(path) as archive, archive.open(spec.zip_member) as handle:
            frame = pd.read_csv(
                handle,
                usecols=[*h.LINEAGE_COLUMNS, "raw_fitness"],
                dtype={"gene_orf": str, "genotype": str, "guide_seq": str},
                float_precision="round_trip",
            )
        assays[spec.screen_id] = ReleasedAssay(spec, frame)
        raw[spec.screen_id] = frame[["guide_seq", "gene_orf", "raw_fitness", "fitness"]]
    return assays, raw


def verify_segregant_perturbation_streaming(
    records: Iterable[Record],
    *,
    dataset_name: str,
    provenance: Provenance,
    expected_count: int,
    raw_dir: str | Path,
    preprocess_dir: str | Path,
    s288c_fasta: str | Path,
    variant_table: str | Path,
    parent_files: dict[str, str | Path],
    library_root: str | Path | None,
    raw_root: str | Path | None,
    resolve_gene_name: Any,
    sgd_genes: set[str],
    release: Release | None = None,
    guide_library: str | Path | None = None,
) -> VerificationReport:
    """Single-pass L0-L4 gate (see the module docstring).

    ``raw_dir`` holds the seven released files (the store's ``raw/``), ``s288c_fasta``
    the SGD R64-4-1 sequence and ``variant_table`` the 3S table (both resolved from the
    genomes tier by the caller), ``parent_files`` maps each parent's pinned tier path to
    its file on disk. ``resolve_gene_name`` is the genome's resolver (the shared
    canonical-name rule). The stored target ORF is compared with the released
    ``gene_orf`` cell byte for byte: the loader stores it as released and resolves
    nothing. ``library_root`` / ``raw_root`` are the roots the paper and code quotes
    audit against; ``None`` skips the L3 provenance audit (a synthetic release has no
    mirror to audit). ``release`` describes the release being verified (Hale 2024 when
    omitted) and ``guide_library`` is the Supplemental Data 3 guide table (the one in
    ``raw_dir`` when omitted).
    """
    release = release or hale_release()
    guide_library = guide_library or osp.join(raw_dir, h.SD3)
    from torchcell.datamodels.schema import (
        EXPERIMENT_TYPE_MAP,
        Environment,
        SegregantGenotype,
        SegregantPerturbationExperiment,
    )

    # L0 validates each record as the class its experiment_type names (how the dataset
    # rebuilds it); the bare ExperimentType union tries every experiment class in turn
    # and measured 10.3 ms per record here, 25 h over the store. The constant
    # sub-objects (each distinct background and environment) are validated once and
    # their instances reused, as the dataset's own read path does.
    experiment_class = EXPERIMENT_TYPE_MAP["segregant_perturbation"]
    if experiment_class is not SegregantPerturbationExperiment:
        raise TypeError("segregant_perturbation does not name its experiment class")
    validated_environments: dict[int, Environment] = {}
    assays, raw = read_released_tables(raw_dir, release.assays)
    matrix = h.read_genotype_matrix(osp.join(raw_dir, release.matrix_file))

    # ---- record pass -----------------------------------------------------------
    n_records = 0
    l0_failures: list[dict[str, Any]] = []
    validated_backgrounds: dict[int, SegregantGenotype] = {}
    per_screen: Counter[str] = Counter()
    n_duplicate = 0
    n_unknown_lineage = 0
    mismatches: list[dict[str, Any]] = []
    n_mismatch = 0
    nonfinite = 0
    backgrounds: dict[str, dict[str, Any]] = {}
    roles: dict[str, set[str]] = {}
    env_by_screen: dict[str, set[str]] = {}
    references: dict[str, float] = {}
    typed_failures: Counter[str] = Counter()
    shared = SharedRecordRules(resolve_gene_name=resolve_gene_name, sgd_genes=sgd_genes)

    for rec in records:
        exp = rec["experiment"]
        n_records += 1
        shared.add(rec)
        genotype = exp["genotype"]
        background = genotype["background"]
        key = id(background)
        try:
            if exp["experiment_type"] != "segregant_perturbation":
                raise TypeError(f"experiment_type {exp['experiment_type']!r}")
            if key not in validated_backgrounds:
                validated_backgrounds[key] = SegregantGenotype.model_validate(
                    background
                )
            env_key = id(exp["environment"])
            if env_key not in validated_environments:
                validated_environments[env_key] = Environment.model_validate(
                    exp["environment"]
                )
            SegregantPerturbationExperiment.model_validate(
                {
                    **exp,
                    "genotype": {**genotype, "background": validated_backgrounds[key]},
                    "environment": validated_environments[env_key],
                }
            )
        except (ValueError, TypeError) as err:
            l0_failures.append({"record": n_records, "error": str(err)[:300]})
        phenotype = exp["phenotype"]
        screen = str(phenotype["screen_id"])
        rid = str(phenotype["replicate_id"])
        per_screen[screen] += 1
        seg_id = str(background["segregant_id"])
        backgrounds.setdefault(seg_id, background)
        roles.setdefault(seg_id, set()).add(str(genotype["background_role"]))
        perts = exp["environment"]["perturbations"]
        env_by_screen.setdefault(screen, set()).add(
            ";".join(
                f"{p['compound']['name']}@{p['concentration']['value']}"
                f"{p['concentration']['unit']}"
                for p in perts
            )
        )
        ref_pheno = rec["reference"]["phenotype_reference"]
        references[str(ref_pheno["screen_id"])] = float(
            ref_pheno["environment_response"]
        )
        if (
            phenotype["measurement_type"] != "relative_fitness"
            or phenotype["assay_type"] != "pooled_competitive_growth_barcode"
            or phenotype["environment_response_uncertainty_type"] != "standard_error"
            or phenotype["n_samples"] != 1
        ):
            typed_failures[screen] += 1
        released = assays.get(screen)
        row = None if released is None else released.row_of.get(rid)
        if released is None or row is None:
            n_unknown_lineage += 1
            continue
        if released.seen[row]:
            n_duplicate += 1
            continue
        released.seen[row] = True
        value = float(phenotype["environment_response"])
        error = float(phenotype["environment_response_uncertainty"])
        if not (math.isfinite(value) and math.isfinite(error)):
            nonfinite += 1
        pert = genotype["perturbations"]
        stored = (
            value,
            error,
            seg_id,
            pert[0]["crispr"]["guide_sequence"] if len(pert) == 1 else None,
            pert[0]["systematic_gene_name"] if len(pert) == 1 else None,
        )
        expected = (
            float(released.fitness[row]),
            float(released.error[row]),
            released.genotype[row],
            released.guide[row],
            released.orf[row],
        )
        if stored != expected:
            n_mismatch += 1
            if len(mismatches) < 20:
                mismatches.append(
                    {
                        "screen": screen,
                        "lineage": rid,
                        "stored": stored,
                        "released": expected,
                    }
                )

    report = VerificationReport(dataset_name=dataset_name, provenance=provenance)
    report.add(
        _result(
            Level.L0,
            "structural",
            not l0_failures,
            f"{n_records - len(l0_failures)}/{n_records} records validate as "
            "SegregantPerturbationExperiment",
            failures=l0_failures[:20],
            n_distinct_backgrounds=len(validated_backgrounds),
        )
    )
    report.add(
        _result(
            Level.L1,
            "count",
            n_records == expected_count,
            f"{n_records} records (expected {expected_count})",
            n_records=n_records,
        )
    )
    unseen = {k: int((~a.seen).sum()) for k, a in assays.items()}
    report.add(
        _result(
            Level.L1,
            "lineage_uniqueness",
            n_duplicate == 0 and n_unknown_lineage == 0 and not any(unseen.values()),
            f"{n_duplicate} duplicate and {n_unknown_lineage} unreleased lineages; "
            f"released gene rows never served: {unseen}",
            n_duplicate=n_duplicate,
            n_unknown=n_unknown_lineage,
            unseen=unseen,
        )
    )
    expected_screens = {k: a.n_gene_rows for k, a in assays.items()}
    report.add(
        _result(
            Level.L1,
            "screen_partition",
            dict(per_screen) == expected_screens,
            f"records per assay {dict(per_screen)} vs released gene rows {expected_screens}",
            per_screen=dict(per_screen),
        )
    )
    report.add(_l1_ledger_balance(preprocess_dir, assays, release))
    for result in shared.results():
        report.add(result)
    report.add(
        _result(
            Level.L2,
            "value_fidelity",
            n_mismatch == 0 and nonfinite == 0,
            f"{n_records - n_mismatch} records equal their released cell "
            f"(fitness, error, background, guide, ORF); {nonfinite} non-finite",
            n_mismatch=n_mismatch,
            examples=mismatches,
        )
    )
    report.add(_l2_normalization(raw, release))
    report.add(_l2_mosaics(backgrounds, roles, matrix, release))
    report.add(
        _result(
            Level.L3,
            "reference_zero",
            set(references) == set(expected_screens)
            and all(v == 0.0 for v in references.values()),
            f"reference response per assay {references}",
            references=references,
        )
    )
    dose = f"anhydrotetracycline@{release.atc_dose_ug_per_ml}ug/mL"
    expected_env = {a.screen_id: {dose if a.induced else ""} for a in release.assays}
    env_seen = {k: sorted(v) for k, v in env_by_screen.items()}
    report.add(
        _result(
            Level.L3,
            "environment_documented",
            {k: set(v) for k, v in env_seen.items()} == expected_env,
            f"environment perturbations per assay {env_seen}",
            per_screen=env_seen,
        )
    )
    report.add(
        _result(
            Level.L3,
            "measurement_typed",
            not typed_failures,
            "every phenotype is relative_fitness / pooled barcode / standard_error / "
            f"n=1; off-type per assay: {dict(typed_failures)}",
            failures=dict(typed_failures),
        )
    )
    if library_root is not None and raw_root is not None:
        report.add(_l3_sourced_values(library_root, raw_root, release))
    if release.subset_matrix_file is not None:
        report.add(_l4_matrix_subset(raw_dir, matrix, release.subset_matrix_file))
    if release.shared_matrix_sha256 is not None:
        report.add(
            _l4_matrix_shared(
                osp.join(raw_dir, release.matrix_file), release.shared_matrix_sha256
            )
        )
    report.add(_l4_variant_reference(variant_table, s288c_fasta))
    report.add(_l4_guide_targets(guide_library, assays, release.guide_library_sha256))
    report.add(_l4_parents_pinned(backgrounds, parent_files))
    return report


def _l1_ledger_balance(
    preprocess_dir: str | Path,
    assays: dict[str, ReleasedAssay],
    release: Release | None = None,
) -> LevelResult:
    """Served + every ledgered rule's per-assay count = released rows, per assay."""
    import json

    release = release or hale_release()

    path = osp.join(preprocess_dir, "dropped_records.json")
    with open(path) as fh:
        rules = json.load(fh)
    ledgered: Counter[str] = Counter()
    for rule in rules:
        for screen, n in rule["per_assay"].items():
            ledgered[screen] += int(n)
    balance = {k: a.n_gene_rows + ledgered[k] - a.n_released for k, a in assays.items()}
    controls = [r for r in rules if r["rule"] == "control_guide_targets_no_gene"]
    n_control_guides = len(controls[0]["items"]) if controls else 0
    return _result(
        Level.L1,
        "ledger_balance",
        all(v == 0 for v in balance.values())
        and n_control_guides == release.n_control_guides,
        f"served + ledgered - released per assay {balance}; "
        f"{n_control_guides} control gRNAs ledgered (expected "
        f"{release.n_control_guides})",
        balance=balance,
        ledger=rules,
    )


def _l2_normalization(
    raw: dict[str, pd.DataFrame], release: Release | None = None
) -> LevelResult:
    """The released fitness is raw_fitness minus one recomputable constant per assay."""
    release = release or hale_release()
    released, recomputed, n_kept = normalization_offsets(raw, release.control_screen)
    spread = {
        k: float((d["raw_fitness"] - d["fitness"] - released[k]).abs().max())
        for k, d in raw.items()
    }
    diff = {k: abs(released[k] - recomputed[k]) for k in raw}
    passed = (
        all(v < 1e-12 for v in spread.values())
        and all(v < 1e-12 for v in diff.values())
        and n_kept == release.n_control_guides_retained
    )
    return _result(
        Level.L2,
        "normalization_reproduced",
        passed,
        f"offsets {released}; recomputed from {n_kept} control gRNAs within "
        f"{max(diff.values()):.2g}; within-assay spread {max(spread.values()):.2g}",
        released=released,
        recomputed=recomputed,
        n_controls_kept=n_kept,
        spread=spread,
    )


def _l2_mosaics(
    backgrounds: dict[str, dict[str, Any]],
    roles: dict[str, set[str]],
    matrix: pd.DataFrame,
    release: Release | None = None,
) -> LevelResult:
    """Every served background re-expands to its released column; one role each."""
    from torchcell.datamodels.schema import HaplotypeBlock

    release = release or hale_release()

    failures: list[str] = []
    for seg_id, background in sorted(backgrounds.items()):
        markers = h.called_markers(matrix, seg_id)
        blocks = [HaplotypeBlock.model_validate(b) for b in background["blocks"]]
        try:
            if h.expand_blocks(blocks, markers) != markers.calls:
                failures.append(f"{seg_id}: calls differ")
        except ValueError as err:
            failures.append(f"{seg_id}: {err}")
        expected_role = {h.background_role(seg_id)}
        if roles[seg_id] != expected_role:
            failures.append(
                f"{seg_id}: roles {sorted(roles[seg_id])} != {expected_role}"
            )
    return _result(
        Level.L2,
        "mosaic_round_trip",
        not failures and len(backgrounds) == release.n_backgrounds,
        f"{len(backgrounds) - len(failures)}/{len(backgrounds)} backgrounds re-expand to "
        f"their released column (expected {release.n_backgrounds})",
        failures=failures[:20],
        n_blocks={k: len(v["blocks"]) for k, v in sorted(backgrounds.items())},
    )


def _l3_sourced_values(
    library_root: str | Path, raw_root: str | Path, release: Release | None = None
) -> LevelResult:
    """Every quote is still in its sha256-pinned source (paper, SI, Matsui, code)."""
    release = release or hale_release()
    failures: list[dict[str, Any]] = []
    audited: list[tuple[SourcedValue, str | Path]] = [
        *((sv, library_root) for sv in release.library_sourced),
        *((sv, raw_root) for sv in release.raw_sourced),
    ]
    for sv, root in audited:
        result = audit_sourced_value(sv, root)
        if not result.passed:
            failures.append({"quote": sv.quote[:80], "message": result.message})
    return _result(
        Level.L3,
        "sourced_values",
        not failures,
        f"{len(audited) - len(failures)}/{len(audited)} quotes present in their "
        "pinned sources",
        failures=failures,
    )


def _l4_matrix_shared(matrix_path: str | Path, pinned_sha256: str) -> LevelResult:
    """The deposit's marker matrix is byte for byte the other release's pinned matrix."""
    found = sha256_file(matrix_path)
    return _result(
        Level.L4,
        "matrix_shared_with_hale2024",
        found == pinned_sha256,
        f"{osp.basename(matrix_path)} sha256 {found[:12]} vs Hale 2024 Supplemental "
        f"Data 2 {pinned_sha256[:12]}",
        sha256=found,
        pinned=pinned_sha256,
    )


def _l4_matrix_subset(
    raw_dir: str | Path, sd12: pd.DataFrame, subset_file: str = h.SD2
) -> LevelResult:
    """Supplemental Data 2 is a marker and column subset of 12 with no disagreement."""
    sd2 = h.read_genotype_matrix(osp.join(raw_dir, subset_file))
    merged = sd2.merge(sd12, on=["c", "p"], suffixes=("_2", "_12"))
    columns = [c for c in sd2.columns[3:] if c in sd12.columns]
    disagree = 0
    compared = 0
    for col in columns:
        a = merged[f"{col}_2"].to_numpy(dtype=float)
        b = merged[f"{col}_12"].to_numpy(dtype=float)
        both = ~np.isnan(a) & ~np.isnan(b)
        compared += int(both.sum())
        disagree += int((a[both] != b[both]).sum())
    passed = (
        len(merged) == len(sd2)
        and len(columns) == len(sd2.columns) - 3
        and disagree == 0
    )
    return _result(
        Level.L4,
        "matrix_subset_agreement",
        passed,
        f"{len(merged)}/{len(sd2)} SD2 markers and {len(columns)}/{len(sd2.columns) - 3} "
        f"columns are in SD12; {disagree} of {compared} called cells disagree",
        n_markers_sd2=len(sd2),
        n_markers_sd12=len(sd12),
        compared=compared,
        disagree=disagree,
    )


def read_fasta_by_chromosome(path: str | Path) -> dict[int, str]:
    """SGD R64 FASTA keyed by Supplemental Data chromosome code (17 = mitochondrion)."""
    roman = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII",
             "XIII", "XIV", "XV", "XVI"]  # fmt: skip
    seqs: dict[int, list[str]] = {}
    current: int | None = None
    with open(path) as handle:
        for line in handle:
            if line.startswith(">"):
                if "[location=mitochondrion]" in line:
                    current = 17
                else:
                    current = (
                        roman.index(line.split("[chromosome=")[1].split("]")[0]) + 1
                    )
                seqs[current] = []
            elif current is not None:
                seqs[current].append(line.strip())
    return {k: "".join(v) for k, v in seqs.items()}


def _l4_variant_reference(
    variant_table: str | Path, s288c_fasta: str | Path
) -> LevelResult:
    """Every SNV and deletion of the 3S table carries the R64-4-1 base as reference."""
    table = pd.read_csv(
        variant_table, sep="\t", header=None, names=["chr", "pos", "ref", "alt"]
    )
    seqs = read_fasta_by_chromosome(s288c_fasta)
    codes = table["chr"].str.replace("_S288C", "", regex=False).astype(int)
    anchored = table["ref"] != "-"
    matches = sum(
        seqs[c][p - 1].upper() == r.upper()
        for c, p, r in zip(
            codes[anchored], table["pos"][anchored], table["ref"][anchored], strict=True
        )
    )
    n_anchored = int(anchored.sum())
    kinds = {
        "snv": int(((table["ref"] != "-") & (table["alt"] != "-")).sum()),
        "deletion": int((table["alt"] == "-").sum()),
        "insertion": int((table["ref"] == "-").sum()),
    }
    return _result(
        Level.L4,
        "variant_reference",
        matches == n_anchored and n_anchored > 0,
        f"{matches}/{n_anchored} SNV and deletion rows carry the S288C R64-4-1 base "
        f"(rows by kind {kinds})",
        kinds=kinds,
        n_match=matches,
    )


def _l4_guide_targets(
    guide_library: str | Path,
    assays: dict[str, ReleasedAssay],
    pinned_sha256: str | None = None,
) -> LevelResult:
    """Each served guide's released ORF equals its Supplemental Data 3 ORF.

    ``pinned_sha256`` is set when the table is another paper's mirror copy: the bytes
    read must be the ones that paper's loader pins.
    """
    pinned = pinned_sha256 is None or sha256_file(guide_library) == pinned_sha256
    sd3 = pd.read_csv(guide_library, dtype={"ORF": str})
    orf_of = sd3.drop_duplicates("guide").set_index("guide")["ORF"]
    served: dict[str, str] = {}
    for released in assays.values():
        served.update(zip(released.guide, released.orf, strict=True))
    missing = sorted(g for g in served if g not in orf_of.index)
    differ = sorted(
        g for g in served if g in orf_of.index and str(orf_of[g]) != served[g]
    )
    return _result(
        Level.L4,
        "guide_targets",
        not missing and not differ and pinned,
        f"{len(served) - len(missing) - len(differ)}/{len(served)} served guides carry "
        f"their Supplemental Data 3 ORF (guide table at its pinned sha256: {pinned})",
        missing=missing[:20],
        differ=differ[:20],
    )


def _l4_parents_pinned(
    backgrounds: dict[str, dict[str, Any]], parent_files: dict[str, str | Path]
) -> LevelResult:
    """Both parents' refs name a tier file whose bytes hash to the pinned sha256."""
    failures: list[str] = []
    refs: dict[str, dict[str, Any]] = {}
    for background in backgrounds.values():
        for key in ("parent_1", "parent_2"):
            parent = background[key]
            refs[parent["name"]] = parent["assembly_ref"]
    for name, ref in sorted(refs.items()):
        path = parent_files.get(ref["path"])
        if path is None:
            failures.append(f"{name}: no file for {ref['key']}/{ref['path']}")
        elif sha256_file(path) != ref["sha256"]:
            failures.append(f"{name}: {ref['path']} does not hash to the pinned sha256")
    return _result(
        Level.L4,
        "parents_pinned",
        not failures and set(refs) == {h.BY_NAME, h.THREE_S_NAME},
        f"parents {sorted(refs)} pinned to {[r['key'] for _, r in sorted(refs.items())]}",
        failures=failures,
    )
