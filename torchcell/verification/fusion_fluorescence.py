# torchcell/verification/fusion_fluorescence
# [[torchcell.verification.fusion_fluorescence]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/fusion_fluorescence
# Test file: tests/torchcell/verification/test_fusion_fluorescence.py
"""L0-L4 record-level verifier for imaged fusion-library datasets (#1468).

For ``GfpFluorescenceAbundancePhenotype`` and ``ProteinLocalizationPhenotype``
datasets: a library of strains, each carrying one protein fused to a fluorophore at its
own locus, imaged per strain and per condition. One record is one strain in one
condition, and the two leaves are the two things the same images release (an intensity
and a localization call). The schema validators already reject a non-finite intensity,
an unlabeled uncertainty, an empty or repeated localization term and an empty
identifier at instantiation, so L0 subsumes those. What this verifier adds is about the
SET of records and the genotype beside each one:

1. L0 ``structural`` -- every stored experiment validates as its leaf's schema class.
2. L1 ``count`` -- the record count against the caller's oracle.
3. L1 ``strain_condition_uniqueness`` -- one record per (tagged protein, environment,
   replicate). Two records sharing all three would be one observation stored twice.
4. L2 ``value_fidelity`` (intensity leaf) -- every intensity finite and non-negative.
5. L2 ``released_values`` (caller supplies the release) -- the stored values equal the
   released cells exactly, and the stored key set equals the set of released cells that
   carry a value: nothing the release states is missing and nothing is stored that the
   release does not state.
6. L3 ``localization_vocabulary`` (localization leaf) -- every stored term is one of the
   terms the caller declares the release is written in.
7. L3 ``fusion_is_the_genotype`` -- each record's genotype carries exactly one
   perturbation, on the phenotype's ``tagged_protein``, whose ``tag`` is the phenotype's
   ``fluorophore``. This is what ties the observed protein to the edit that makes it
   visible.
8. L3 ``readout_declared`` -- every record names its readout, fluorophore and (on the
   intensity leaf) its units.
9. L3 ``uncertainty_is_typed_or_gapped`` (intensity leaf) -- a stored dispersion names
   its type, and an absent ``n_samples`` or standard error carries a typed
   ``ProvenanceGap`` on that field.
10. L3 ``reference_is_own_measurement`` -- the reference phenotype and environment equal
    the record's own, the declared reference of a library whose untagged control is not
    released.
11. The shared rules of ``torchcell.verification.common`` (typed gaps, uncertainty
    sanity, compound and media identity), and with a gene universe the L4 gene
    containment and name-currency rows, which are ``report``-class findings and never
    gate the store.

The verifier is STREAMING over a factory of records.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Mapping
from typing import Any

from torchcell.verification.common import (
    SharedRecordRules,
    declared_member_validator,
    key_digest,
)
from torchcell.verification.levels import l1_count, l2_value_fidelity
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
)

Record = dict[str, Any]

#: The schema class each leaf's records are, keyed by ``experiment_type``.
EXPERIMENT_CLASS: dict[str, str] = {
    "gfp_fluorescence_abundance": "GfpFluorescenceAbundanceExperiment",
    "protein_localization": "ProteinLocalizationExperiment",
}
INTENSITY = "gfp_fluorescence_abundance"
LOCALIZATION = "protein_localization"


def _plain(value: Any) -> Any:
    """An enum member's value, anything else unchanged (stored records keep enums)."""
    return getattr(value, "value", value)


def _canonical(node: Any) -> str:
    """A deterministic string of a stored sub-object, enums read as their values."""
    return json.dumps(node, sort_keys=True, default=_plain)


def strain_condition_key(record: Record) -> bytes:
    """The identity of one observation: tagged protein, environment and replicate."""
    experiment = record["experiment"]
    phenotype = experiment["phenotype"]
    return key_digest(
        (
            str(phenotype["tagged_protein"]),
            _canonical(experiment["environment"]),
            phenotype.get("replicate_id"),
        )
    )


def l1_strain_condition_uniqueness(records: Iterable[Record]) -> LevelResult:
    """L1: one record per (tagged protein, environment, replicate)."""
    seen: set[bytes] = set()
    duplicates: list[str] = []
    n = 0
    for record in records:
        n += 1
        key = strain_condition_key(record)
        if key in seen:
            if len(duplicates) < 20:
                duplicates.append(
                    str(record["experiment"]["phenotype"]["tagged_protein"])
                )
            continue
        seen.add(key)
    return LevelResult(
        level=Level.L1,
        name="strain_condition_uniqueness",
        passed=n == len(seen),
        message=(
            f"{n} records over {len(seen)} distinct (protein, environment, replicate)"
            if n == len(seen)
            else f"{n - len(seen)} of {n} records repeat a (protein, environment, "
            "replicate)"
        ),
        details={"n_records": n, "n_keys": len(seen), "duplicates": duplicates},
    )


def _same(stored: Any, released: Any) -> bool:
    """Exact equality of a stored value and a released one (NaN never equal)."""
    if isinstance(released, float) and isinstance(stored, int | float):
        return not math.isnan(released) and float(stored) == released
    return bool(stored == released)


def l2_released_values[K: Hashable](
    records: Iterable[Record],
    released: Mapping[K, Mapping[str, Any]],
    key_of: Callable[[Record], K],
) -> LevelResult:
    """L2: the store holds exactly the released cells, value for value.

    ``released`` maps the caller's key of one released cell group (a strain in a
    condition) to the phenotype fields that group states, by field name; ``key_of``
    reads the same key off a stored record. A record whose key the release does not
    carry fails, a released key with no record fails, and so does any field that
    differs: the loader transforms nothing, so equality is exact.
    """
    unreleased: list[str] = []
    drifted: list[dict[str, Any]] = []
    matched: set[K] = set()
    n = 0
    for record in records:
        n += 1
        key = key_of(record)
        if key not in released:
            if len(unreleased) < 20:
                unreleased.append(repr(key))
            continue
        matched.add(key)
        phenotype = record["experiment"]["phenotype"]
        for field, expected in released[key].items():
            if not _same(phenotype[field], expected) and len(drifted) < 20:
                drifted.append(
                    {
                        "key": repr(key),
                        "field": field,
                        "stored": phenotype[field],
                        "released": expected,
                    }
                )
    missing = [repr(key) for key in released if key not in matched]
    passed = not unreleased and not drifted and not missing and n == len(matched)
    return LevelResult(
        level=Level.L2,
        name="released_values",
        passed=passed,
        message=(
            f"all {n} records equal their released cells and all {len(released)} "
            "released cells are stored"
            if passed
            else f"{len(unreleased)} records are not in the release, {len(drifted)} "
            f"differ from it and {len(missing)} released cells have no record"
        ),
        details={
            "n_records": n,
            "n_released": len(released),
            "not_in_release": unreleased,
            "drifted": drifted,
            "released_without_record": missing[:20],
        },
    )


def l3_localization_vocabulary(
    records: Iterable[Record], vocabulary: frozenset[str]
) -> LevelResult:
    """L3: every stored localization term is one the release is written in."""
    terms: Counter[str] = Counter()
    n = 0
    for record in records:
        n += 1
        terms.update(record["experiment"]["phenotype"]["localization"])
    unknown = sorted(set(terms) - vocabulary)
    return LevelResult(
        level=Level.L3,
        name="localization_vocabulary",
        passed=n > 0 and not unknown,
        message=(
            f"{n} records use {len(terms)} of the {len(vocabulary)} declared terms"
            if not unknown
            else f"{len(unknown)} stored terms are outside the declared vocabulary"
        ),
        details={
            "n_records": n,
            "term_counts": dict(sorted(terms.items())),
            "unknown": unknown,
        },
    )


def l3_fusion_is_the_genotype(records: Iterable[Record]) -> LevelResult:
    """L3: the genotype is the one fusion that makes the tagged protein visible."""
    wrong: list[dict[str, Any]] = []
    n = 0
    n_wrong = 0
    for record in records:
        n += 1
        experiment = record["experiment"]
        phenotype = experiment["phenotype"]
        perturbations = (experiment["genotype"] or {}).get("perturbations") or []
        holds = (
            len(perturbations) == 1
            and perturbations[0].get("systematic_gene_name")
            == phenotype["tagged_protein"]
            and perturbations[0].get("tag") == phenotype["fluorophore"]
        )
        if not holds:
            n_wrong += 1
            if len(wrong) < 20:
                wrong.append(
                    {
                        "tagged_protein": phenotype["tagged_protein"],
                        "n_perturbations": len(perturbations),
                    }
                )
    return LevelResult(
        level=Level.L3,
        name="fusion_is_the_genotype",
        passed=n > 0 and n_wrong == 0,
        message=(
            f"all {n} genotypes are one fluorophore fusion on the tagged protein"
            if n_wrong == 0
            else f"{n_wrong} of {n} genotypes are not one fusion on the tagged protein"
        ),
        details={"n_records": n, "n_wrong": n_wrong, "examples": wrong},
    )


def l3_readout_declared(records: Iterable[Record]) -> LevelResult:
    """L3: every record names its readout and fluorophore, and units on an intensity."""
    readouts: Counter[str] = Counter()
    missing = 0
    n = 0
    for record in records:
        n += 1
        experiment = record["experiment"]
        phenotype = experiment["phenotype"]
        readout = str(_plain(phenotype.get("readout")) or "")
        readouts[readout] += 1
        named = bool(readout and str(phenotype.get("fluorophore") or "").strip())
        if experiment["experiment_type"] == INTENSITY:
            named = named and bool(str(phenotype.get("intensity_units") or "").strip())
        else:
            named = named and bool(
                str(phenotype.get("assignment_method") or "").strip()
            )
        if not named:
            missing += 1
    return LevelResult(
        level=Level.L3,
        name="readout_declared",
        passed=n > 0 and missing == 0,
        message=(
            f"all {n} records name their readout, fluorophore and units or method"
            if missing == 0
            else f"{missing} of {n} records leave one unset"
        ),
        details={"n_records": n, "n_missing": missing, "readouts": dict(readouts)},
    )


def l3_uncertainty_is_typed_or_gapped(records: Iterable[Record]) -> LevelResult:
    """L3: a stored spread names its type; an absent n or SE carries a typed gap."""
    untyped = 0
    silent: Counter[str] = Counter()
    n = 0
    n_with_spread = 0
    for record in records:
        n += 1
        phenotype = record["experiment"]["phenotype"]
        gapped = {gap["field"] for gap in phenotype.get("provenance_gaps") or []}
        if phenotype.get("fluorescence_intensity_uncertainty") is not None:
            n_with_spread += 1
            if phenotype.get("fluorescence_intensity_uncertainty_type") is None:
                untyped += 1
        for field in ("n_samples", "fluorescence_intensity_se"):
            if phenotype.get(field) is None and field not in gapped:
                silent[field] += 1
    passed = n > 0 and untyped == 0 and not silent
    return LevelResult(
        level=Level.L3,
        name="uncertainty_is_typed_or_gapped",
        passed=passed,
        message=(
            f"{n_with_spread} of {n} records store a typed spread and every absent "
            "n or SE is a typed gap"
            if passed
            else f"{untyped} spreads have no type and {sum(silent.values())} absent "
            "fields have no gap"
        ),
        details={
            "n_records": n,
            "n_with_spread": n_with_spread,
            "n_untyped": untyped,
            "silent_absences": dict(silent),
        },
    )


def l3_reference_is_own_measurement(records: Iterable[Record]) -> LevelResult:
    """L3: the reference states the record's own phenotype in its own environment."""
    differ = 0
    n = 0
    for record in records:
        n += 1
        experiment, reference = record["experiment"], record["reference"]
        if _canonical(reference["phenotype_reference"]) != _canonical(
            experiment["phenotype"]
        ) or _canonical(reference["environment_reference"]) != _canonical(
            experiment["environment"]
        ):
            differ += 1
    return LevelResult(
        level=Level.L3,
        name="reference_is_own_measurement",
        passed=n > 0 and differ == 0,
        message=(
            f"all {n} references are the record's own measurement and environment"
            if differ == 0
            else f"{differ} of {n} references differ from their record"
        ),
        details={"n_records": n, "n_differ": differ},
    )


def verify_fusion_fluorescence_dataset_streaming(
    records: Callable[[], Iterable[Record]],
    *,
    dataset_name: str,
    provenance: Provenance,
    expected_count: int,
    experiment_type: str,
    localization_vocabulary: frozenset[str] = frozenset(),
    sgd_genes: set[str] | None = None,
    gene_universe_label: str = "reference",
) -> VerificationReport:
    """Run the L0-L4 record-level gate for one imaged fusion-library store.

    ``records`` is a FACTORY, called once per pass. ``experiment_type`` names the leaf
    (a key of ``EXPERIMENT_CLASS``), which selects the leaf-specific rules. L2
    ``released_values`` is added by the caller, the only side that knows the released
    file. With ``sgd_genes`` the shared L4 gene rows are emitted; they compare released
    names with the genome reference and are findings, never gates.
    """
    from torchcell.verification.promoter_activity import l0_structural_streaming

    if experiment_type not in EXPERIMENT_CLASS:
        raise ValueError(f"{experiment_type!r} is not a fusion-library leaf")
    # The declared member, not the whole union: a record must validate as the class
    # its registry entry names, at a fraction of the union's cost per record.
    validate = declared_member_validator(EXPERIMENT_CLASS[experiment_type])

    report = VerificationReport(dataset_name=dataset_name, provenance=provenance)
    report.add(l0_structural_streaming(records(), validate))
    shared = SharedRecordRules(
        sgd_genes=sgd_genes, gene_universe_label=gene_universe_label
    )
    count = 0
    off_leaf = 0
    for record in records():
        count += 1
        off_leaf += record["experiment"]["experiment_type"] != experiment_type
        shared.add(record)
    report.add(l1_count(count, expected_count))
    report.add(
        LevelResult(
            level=Level.L1,
            name="single_leaf",
            passed=off_leaf == 0,
            message=(
                f"all {count} records are {experiment_type} experiments"
                if off_leaf == 0
                else f"{off_leaf} of {count} records are not {experiment_type}"
            ),
            details={"n_records": count, "n_off_leaf": off_leaf},
        )
    )
    if off_leaf:
        # The leaf's rules read fields a record of another leaf does not have, so a
        # mixed store stops at the rule that names it.
        return report
    report.add(l1_strain_condition_uniqueness(records()))
    if experiment_type == INTENSITY:
        report.add(
            l2_value_fidelity(
                (
                    float(record["experiment"]["phenotype"]["fluorescence_intensity"])
                    for record in records()
                ),
                allow_nan=False,
                minimum=0.0,
            )
        )
        report.add(l3_uncertainty_is_typed_or_gapped(records()))
    else:
        report.add(l3_localization_vocabulary(records(), localization_vocabulary))
    report.add(l3_fusion_is_the_genotype(records()))
    report.add(l3_readout_declared(records()))
    report.add(l3_reference_is_own_measurement(records()))
    for result in shared.results():
        report.add(result)
    return report
