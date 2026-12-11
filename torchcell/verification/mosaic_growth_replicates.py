# torchcell/verification/mosaic_growth_replicates
# [[torchcell.verification.mosaic_growth_replicates]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/mosaic_growth_replicates
# Test file: tests/torchcell/verification/test_mosaic_growth_replicates.py
"""L0-L4 verifier for the Sadhu 2016 colony-radius stores, released per replicate.

Sadhu 2016 releases, per phenotype list, a trait -> strain -> replicate-vector structure
of colony radii, and a marker matrix per panel: three-state calls (0 = BY/BY, 1 = BY/RM,
2 = RM/RM) for the two diploid loss-of-heterozygosity panels and two-state calls for
the haploid segregant panel phenotyped beside them. The Bloom 2013 replicate verifier
(:mod:`torchcell.verification.segregant_growth_replicates`) reads that paper's own
files and a released mean table, and knows no diploid mosaic, so it does not describe
this release. One streaming pass over the stored records re-reads the release from
``raw/`` and compares:

- L0 ``structural``: every experiment validates as the class its dataset declares
  (``DiploidMosaicGrowthExperiment`` or ``SegregantGrowthExperiment``).
- L1 ``count`` (with the release accounting: slots, values, and the values of strains
  the release gives no genotype, which are held out); ``pair_uniqueness`` on (strain,
  trait, replicate id); ``trait_counts`` (each trait holds one record per finite slot
  of a genotyped strain); ``strain_coverage`` (the stored strains are exactly the
  genotyped strains with at least one released value); the shared rules of
  :mod:`torchcell.verification.common`.
- L2 ``value_fidelity`` (every stored radius is finite and equals the released slot its
  ``replicate_id`` names, exactly); ``mosaic_round_trip`` (every strain's blocks
  re-expand to its released marker row); ``mosaic_invariants`` (one mosaic per strain,
  pinned to the released matrix, and for a diploid line the designed cut of its group
  in ``cut_sites.csv``, or none where the release states none).
- L3 ``conditions_documented`` (every environment is one of the released traits and
  all are seen); ``phenotype_statement`` (measurement type, assay, sample count, units
  and the typed gap are the loader's sourced constants on every record);
  ``reference_zero``; ``sourced_values`` (paper quotes in the literature mirror,
  release quotes in the raw mirror).
- L4 ``parents_pinned``; ``marker_reference`` (sampled markers' reference allele is the
  S288C base at the released position); ``gene_containment_sgd``. These compare the
  release with the genome reference, so they are findings and never gate the store.
"""

from __future__ import annotations

import math
import os.path as osp
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel

from torchcell.datamodels.schema import DiploidMosaicBlock, HaplotypeBlock
from torchcell.datasets.scerevisiae import sadhu2016 as m
from torchcell.datasets.scerevisiae.bloom2019 import expand_blocks
from torchcell.verification.common import SharedRecordRules, declared_member_validator
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
)
from torchcell.verification.segregant_expression_reference_panel import _l3_sourced
from torchcell.verification.sourced import SourcedValue

Record = dict[str, Any]


def _result(
    level: Level, name: str, passed: bool, message: str, **details: Any
) -> LevelResult:
    return LevelResult(
        level=level, name=name, passed=passed, message=message, details=details
    )


class Release(BaseModel):
    """One panel of the release, re-read from ``raw/`` for comparison."""

    model_config = {"arbitrary_types_allowed": True}

    #: trait -> strain -> released replicate vector
    phenos: dict[str, dict[str, list[float]]]
    #: markers in matrix order (``chromosome``, ``position``, ``ref``)
    markers: list[Any]
    #: stored strain id -> its released marker row
    calls: dict[str, np.ndarray[Any, Any]]
    #: stored line id -> the designed break dump of its group (diploid panels only)
    cuts: dict[str, dict[str, Any] | None]
    #: the genotype field that names the strain
    id_field: str
    matrix_sha256: str
    diploid: bool


def read_release(
    dataset_cls: type[m._Sadhu2016Dataset], raw_dir: str | Path
) -> Release:
    """Re-read the panel ``dataset_cls`` stores, with the loader's own readers."""
    if issubclass(dataset_cls, m._DiploidMosaicSadhu2016Dataset):
        phenos = m.read_phenos(
            osp.join(raw_dir, dataset_cls.PHENO_FILE), dataset_cls.PHENO_SUBLIST
        )
        markers, line_ids, states = m.read_diploid_genotypes(
            osp.join(raw_dir, dataset_cls.GENO_FILE)
        )
        calls = {
            (line.upper() if dataset_cls.UPPERCASE_IDS else line): states[j]
            for j, line in enumerate(line_ids)
        }
        cut_sites = (
            m.read_cut_sites(osp.join(raw_dir, dataset_cls.CUT_FILE))
            if dataset_cls.CUT_FILE is not None
            else {}
        )
        cuts: dict[str, dict[str, Any] | None] = {}
        for line in calls:
            cut = cut_sites.get(line.upper().rsplit("-", 1)[0])
            cuts[line] = None if cut is None else cut.model_dump()
        return Release(
            phenos=phenos,
            markers=list(markers),
            calls=calls,
            cuts=cuts,
            id_field="line_id",
            matrix_sha256=dataset_cls.GENO_SHA256,
            diploid=True,
        )
    phenos = m.read_phenos(osp.join(raw_dir, m.PANEL_PHENO_NAME), "Spheno")
    seg_markers, seg_ids, seg_calls = m.read_segregant_genotypes(
        osp.join(raw_dir, m.SEGREGANT_GENO_NAME)
    )
    return Release(
        phenos=phenos,
        markers=list(seg_markers),
        calls={seg: seg_calls[j] for j, seg in enumerate(seg_ids)},
        cuts={},
        id_field="segregant_id",
        matrix_sha256=m.SEGREGANT_GENO_SHA256,
        diploid=False,
    )


def expand(release: Release, blocks: list[dict[str, Any]]) -> np.ndarray[Any, Any]:
    """The stored blocks re-expanded to one call per released marker."""
    if release.diploid:
        return m.expand_diploid_blocks(
            [DiploidMosaicBlock.model_validate(b) for b in blocks], release.markers
        )
    return expand_blocks(
        [HaplotypeBlock.model_validate(b) for b in blocks], release.markers
    )


def marker_reference(
    markers: list[Any], genome: Any, marker_sample: int, min_ratio: float
) -> LevelResult:
    """Share of sampled markers whose released reference allele is the S288C base.

    The release names chromosomes ``chrI`` .. ``chrXVI`` and ``chrM``; the genome keys
    its sequences 1 .. 16 and 0 for the mitochondrion.
    """
    rng = np.random.default_rng(0)
    checked = matched = 0
    for idx in rng.choice(
        len(markers), min(marker_sample, len(markers)), replace=False
    ):
        marker = markers[idx]
        order = m._CHROM_ORDER[marker.chromosome]
        key = genome.chr_to_nc[0 if marker.chromosome == "chrM" else order + 1]
        start = marker.position - 1
        seq = str(genome.fasta_dna[key].seq[start : start + len(marker.ref)])
        checked += 1
        matched += seq.upper() == marker.ref.upper()
    ratio = matched / checked if checked else 0.0
    return _result(
        Level.L4,
        "marker_reference",
        ratio >= min_ratio,
        f"{ratio:.4f} of {checked} sampled markers carry the S288C base as their "
        f"released reference allele (>= {min_ratio})",
        n_checked=checked,
        n_match=matched,
        ratio=ratio,
    )


def verify_mosaic_growth_replicates_streaming(
    records: Iterable[Record],
    *,
    dataset_name: str,
    dataset_cls: type[m._Sadhu2016Dataset],
    provenance: Provenance,
    expected_count: int,
    raw_dir: str | Path,
    library_root: str | Path,
    raw_root: str | Path,
    expected_parents: list[dict[str, Any]],
    genome: Any,
    sgd_genes: set[str],
    gene_set: set[str],
    sourced: list[SourcedValue],
    release_sourced: list[SourcedValue],
    marker_sample: int = 2000,
    min_marker_reference: float = 0.95,
) -> VerificationReport:
    """Single-pass L0-L4 gate for one Sadhu 2016 store (see the module docstring).

    ``raw_dir`` is the store's ``raw/``; ``library_root`` and ``raw_root`` are the
    literature and raw mirrors the quotes are audited against; ``expected_parents`` is
    the two ``SegregantParent`` dumps built from the genomes tier.
    """
    experiment_name = dataset_cls.experiment_class.fget(None).__name__  # type: ignore[attr-defined]
    validate: Callable[[Any], object] = declared_member_validator(experiment_name)
    release = read_release(dataset_cls, raw_dir)
    traits = m.build_traits()
    environment_of = {
        name: m._environment(traits[name]).model_dump() for name in release.phenos
    }
    statement = m._phenotype(0.0, "1").model_dump()
    value_fields = {"environment_response", "replicate_id"}

    # Release accounting, counted from the re-read files.
    slots = values = held_out_values = 0
    expected_by_trait: Counter[str] = Counter()
    expected_strains: set[str] = set()
    held_out_strains: set[str] = set()
    for trait, by_strain in release.phenos.items():
        for strain, vector in by_strain.items():
            finite = sum(1 for v in vector if math.isfinite(v))
            slots += len(vector)
            values += finite
            if strain in release.calls:
                expected_by_trait[trait] += finite
                if finite:
                    expected_strains.add(strain)
            else:
                held_out_strains.add(strain)
                held_out_values += finite

    n_records = 0
    l0_failures: list[dict[str, Any]] = []
    # Interned sub-objects reach every record as the SAME object, so each is checked
    # once and held (a held object's id cannot be reused by another).
    env_memo: dict[int, tuple[Any, str | None]] = {}
    genotype_of: dict[str, Any] = {}
    keys: set[tuple[str, str, str | None]] = set()
    n_dups = 0
    by_trait: Counter[str] = Counter()
    unknown_env = 0
    n_mismatch = 0
    mismatch_examples: list[dict[str, Any]] = []
    statement_failures = 0
    ref_worst = 0.0
    n_ref = 0
    invariant_failures: list[str] = []
    round_trip_failures: list[str] = []
    parents: list[dict[str, Any]] | None = None
    parent_drift = 0
    shared = SharedRecordRules()

    for i, rec in enumerate(records):
        exp = rec["experiment"]
        n_records += 1
        shared.add(rec)
        try:
            validate(exp)
        except (ValueError, TypeError) as err:
            l0_failures.append({"index": i, "error": str(err)[:500]})

        genotype = exp["genotype"]
        strain = str(genotype[release.id_field])
        held = genotype_of.get(strain)
        if held is not None and held is not genotype and held != genotype:
            invariant_failures.append(f"{strain}: two different genotypes")
        if held is None:
            genotype_of[strain] = genotype
            if genotype["marker_matrix_sha256"] != release.matrix_sha256:
                invariant_failures.append(f"{strain}: not the pinned marker matrix")
            if release.diploid and genotype["directed_break"] != release.cuts.get(
                strain
            ):
                invariant_failures.append(
                    f"{strain}: directed break is not its group's released cut site"
                )
            stored_parents = [genotype["parent_1"], genotype["parent_2"]]
            if parents is None:
                parents = stored_parents
            elif stored_parents != parents:
                parent_drift += 1
            released_row = release.calls.get(strain)
            if released_row is None:
                round_trip_failures.append(f"{strain}: no released marker row")
            else:
                try:
                    same = np.array_equal(
                        expand(release, genotype["blocks"]), released_row
                    )
                except ValueError as err:
                    round_trip_failures.append(f"{strain}: {err}")
                else:
                    if not same:
                        round_trip_failures.append(strain)

        environment = exp["environment"]
        known = env_memo.get(id(environment))
        if known is not None and known[0] is environment:
            condition = known[1]
        else:
            condition = next(
                (n for n, env in environment_of.items() if env == environment), None
            )
            if len(env_memo) < 4096:
                env_memo[id(environment)] = (environment, condition)
        if condition is None:
            unknown_env += 1
            continue
        by_trait[condition] += 1

        phenotype = exp["phenotype"]
        replicate_id = phenotype["replicate_id"]
        key = (strain, condition, replicate_id)
        if key in keys:
            n_dups += 1
        else:
            keys.add(key)
        value = phenotype["environment_response"]
        vector = release.phenos[condition].get(strain, [])
        slot = int(replicate_id) if str(replicate_id).isdigit() else 0
        released = vector[slot - 1] if 1 <= slot <= len(vector) else float("nan")
        if value is None or not math.isfinite(value) or float(value) != released:
            n_mismatch += 1
            if len(mismatch_examples) < 20:
                mismatch_examples.append(
                    {
                        "strain": strain,
                        "trait": condition,
                        "replicate_id": replicate_id,
                        "stored": value,
                        "released": repr(released),
                    }
                )
        if any(
            phenotype.get(field) != expected
            for field, expected in statement.items()
            if field not in value_fields
        ):
            statement_failures += 1
        ref_val = rec["reference"]["phenotype_reference"]["environment_response"]
        if ref_val is not None:
            n_ref += 1
            ref_worst = max(ref_worst, abs(float(ref_val)))

    report = VerificationReport(dataset_name=dataset_name, provenance=provenance)
    report.add(
        _result(
            Level.L0,
            "structural",
            n_records > 0 and not l0_failures,
            f"{n_records} records validated as {experiment_name}"
            if not l0_failures
            else f"{len(l0_failures)}/{n_records} records failed schema validation",
            n_records=n_records,
            n_failures=len(l0_failures),
            failures=l0_failures[:10],
        )
    )
    expected_total = sum(expected_by_trait.values())
    report.add(
        _result(
            Level.L1,
            "count",
            n_records == expected_count and expected_total == expected_count,
            f"observed {n_records}, expected {expected_count}; the release holds "
            f"{slots} replicate slots, {values} of them a value, of which "
            f"{held_out_values} belong to {len(held_out_strains)} strains with no "
            f"released genotype (held out) and {expected_total} to genotyped strains",
            observed=n_records,
            expected=expected_count,
            released_slots=slots,
            released_values=values,
            held_out_values=held_out_values,
            held_out_strains=sorted(held_out_strains),
        )
    )
    report.add(
        _result(
            Level.L1,
            "pair_uniqueness",
            n_dups == 0,
            f"{len(keys)} unique (strain, trait, replicate) records, one each"
            if n_dups == 0
            else f"{n_dups} records duplicate an existing (strain, trait, replicate)",
            n_keys=len(keys),
            n_duplicated=n_dups,
        )
    )
    off = {
        trait: {"stored": by_trait.get(trait, 0), "released": expected}
        for trait, expected in expected_by_trait.items()
        if by_trait.get(trait, 0) != expected
    }
    report.add(
        _result(
            Level.L1,
            "trait_counts",
            not off,
            f"each of the {len(release.phenos)} traits holds one record per finite "
            "replicate slot of a genotyped strain"
            if not off
            else f"{len(off)} traits do not hold their released values",
            records_by_trait=dict(sorted(by_trait.items())),
            off_traits=off,
        )
    )
    stored_strains = set(genotype_of)
    report.add(
        _result(
            Level.L1,
            "strain_coverage",
            bool(stored_strains) and stored_strains == expected_strains,
            f"{len(stored_strains)} stored strains are the {len(expected_strains)} "
            f"genotyped strains with a released value ({len(release.calls)} genotyped)"
            if stored_strains == expected_strains
            else f"{len(stored_strains ^ expected_strains)} strains differ between "
            "the store and the genotyped, phenotyped release",
            n_stored_strains=len(stored_strains),
            n_genotyped=len(release.calls),
            missing=sorted(expected_strains - stored_strains)[:20],
            unexpected=sorted(stored_strains - expected_strains)[:20],
        )
    )
    for result in shared.results():
        report.add(result)
    report.add(
        _result(
            Level.L2,
            "value_fidelity",
            n_mismatch == 0 and n_records > 0,
            f"every stored colony radius equals its released replicate slot "
            f"({n_records} records)"
            if n_mismatch == 0
            else f"{n_mismatch} records differ from the released slot",
            n_mismatch=n_mismatch,
            examples=mismatch_examples,
        )
    )
    report.add(
        _result(
            Level.L2,
            "mosaic_round_trip",
            bool(genotype_of) and not round_trip_failures,
            f"every one of {len(genotype_of)} mosaics re-expands to its released row "
            f"of {len(release.markers)} markers"
            if not round_trip_failures
            else f"{len(round_trip_failures)} mosaics fail the round trip",
            failures=round_trip_failures[:20],
            n_checked=len(genotype_of),
        )
    )
    report.add(
        _result(
            Level.L2,
            "mosaic_invariants",
            bool(genotype_of) and not invariant_failures,
            f"every one of {len(genotype_of)} strains carries one mosaic pinned to "
            "the released matrix"
            + (", with its group's released cut site" if release.diploid else "")
            if not invariant_failures
            else f"{len(invariant_failures)} mosaic invariant failures",
            failures=invariant_failures[:20],
            n_with_directed_break=sum(
                1 for g in genotype_of.values() if g.get("directed_break") is not None
            ),
        )
    )
    unseen = sorted(set(release.phenos) - set(by_trait))
    report.add(
        _result(
            Level.L3,
            "conditions_documented",
            unknown_env == 0 and not unseen,
            f"all {len(release.phenos)} released traits seen; {unknown_env} records "
            "carry an environment that is not one of them",
            n_unknown_environment=unknown_env,
            unseen=unseen,
        )
    )
    report.add(
        _result(
            Level.L3,
            "phenotype_statement",
            statement_failures == 0 and n_records > 0,
            f"{statement_failures} records differ from the sourced measurement "
            "statement (type, assay, n_samples, sample unit, units, typed gap)",
            n_failures=statement_failures,
        )
    )
    report.add(
        _result(
            Level.L3,
            "reference_zero",
            n_ref == n_records and ref_worst == 0.0,
            f"{n_ref}/{n_records} references carry the scale's physical zero; worst "
            f"|value| {ref_worst}",
            n_reference=n_ref,
            worst=ref_worst,
        )
    )
    report.add(_l3_sourced(sourced, library_root, release_sourced, raw_root))
    parents_ok = (
        parents is not None and parents == expected_parents and not parent_drift
    )
    report.add(
        _result(
            Level.L4,
            "parents_pinned",
            parents_ok,
            f"parents {[p['name'] for p in parents or []]} equal the genomes-tier "
            f"pins: {parents_ok}; {parent_drift} strains carry other parents",
            n_drift=parent_drift,
        )
    )
    report.add(
        marker_reference(release.markers, genome, marker_sample, min_marker_reference)
    )
    outside = sorted(gene_set - sgd_genes)
    report.add(
        _result(
            Level.L4,
            "gene_containment_sgd",
            bool(gene_set) and not outside,
            f"{len(gene_set) - len(outside)}/{len(gene_set)} genes under the marker "
            "span are S288C reference genes",
            n_gene_set=len(gene_set),
            outside_reference=outside[:50],
        )
    )
    return report


__all__ = [
    "Release",
    "expand",
    "marker_reference",
    "read_release",
    "verify_mosaic_growth_replicates_streaming",
]
