# tests/torchcell/verification/test_environment_response.py
# [[tests.torchcell.verification.test_environment_response]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_environment_response.py
"""The environment-response verifier's own levels, eager and streaming, on a hand-built
release of schema records.

2026.09.30 (Phase 14). The release is three deletion strains (YAL001C, YBR085W,
YJR155W) under hydroquinone at IC30 on the library medium ``YP_GALACTOSE`` at 30 C,
log2 responses -1.2, 0.8 and -0.3 with SEs 0.1, 0.2 and 0.3, references at 0. The
shared rules of ``torchcell.verification.common`` are pinned in the sibling
``test_environment_response_verification.py`` and in ``test_common.py``; here each of
this module's eight own results (``structural``, ``count``, ``pair_uniqueness``,
``value_fidelity``, ``se_nonnegative``, ``measurement_type_consistent``,
``reference_zero``, ``environment_perturbed``) is pinned as an exact
``(level, name, passed, message)`` row, first on the passing release and then on one
table per failure mode, for both entry points; plus the report's ``summary()`` lines,
the strain and condition signatures on hand-written perturbation dicts, and the gene
set helper. The module has no ``main``.

2026.10.01 (issue #529): the two entry points are semantically identical, as the
streaming docstring promises, and ``test_eager_and_streaming_reports_are_equal`` holds
them to it field by field on a release that fails every own rule at once:

- ``pair_uniqueness`` counts REDUNDANT RECORDS (three copies of one record are 2) with
  one wording that names the study, so ``n_pairs + n_duplicated`` is the record count.
- ``value_fidelity`` and ``se_nonnegative`` index a bad value by its RECORD and carry a
  ``reason``.
- ``measurement_type_consistent`` prints the enum VALUE (``'log2_ratio'``), not the
  member's repr, although records hold ``model_dump()`` output.
"""

from __future__ import annotations

import copy
from typing import Any

from torchcell.datamodels.identity import (
    ENVIRONMENT_IDENTITY_FIELDS,
    ENVIRONMENT_OPTIONAL_IDENTITY_FIELDS,
)
from torchcell.datamodels.media import YP_GALACTOSE
from torchcell.datamodels.schema import (
    ABSOLUTE_MEASUREMENT_TYPES,
    RATIO_MEASUREMENT_TYPES,
    RATIO_REFERENCE_VALUE,
    Compound,
    Concentration,
    DoseBasis,
    Environment,
    EnvironmentPerturbationType,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    EnvironmentResponsePhenotype,
    Genotype,
    KanMxDeletionPerturbation,
    MeasurementType,
    Media,
    ReferenceGenome,
    ResponseCategory,
    SampleUnit,
    SmallMoleculePerturbation,
    Temperature,
    UncertaintyType,
)
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
)
from torchcell.verification.environment_response import (
    _condition_signature,
    _genotype_signature,
    _pair_key,
    environment_response_gene_set,
    verify_environment_response_dataset,
    verify_environment_response_dataset_streaming,
)
from torchcell.verification.report import Provenance, VerificationReport

PROV = Provenance(source_uri="test://synthetic", citation_key="synthetic2026")
GENES = ["YAL001C", "YBR085W", "YJR155W"]
HYDROQUINONE = "QIGBRXMKCJKVMJ-UHFFFAOYSA-N"
PUBLICATION = {"pubmed_id": "12345678", "doi": None}
OWN = {
    "structural",
    "count",
    "pair_uniqueness",
    "value_fidelity",
    "se_nonnegative",
    "interval_orientation",
    "measurement_type_consistent",
    "reference_zero",
    "environment_perturbed",
}
LOG2 = "'log2_ratio'"
EDIT_OK = (
    "all 3 experiments carry an environmental edit (perturbation, non-baseline "
    "temperature, or non-baseline media; baseline temp=30.0, media='YP + 2% galactose')"
)


def _environment(
    *,
    perturbed: bool = True,
    temperature: float = 30,
    media: Media = YP_GALACTOSE,
    aerobicity: str = "aerobic",
) -> Environment:
    perturbations: list[EnvironmentPerturbationType] = (
        [
            SmallMoleculePerturbation(
                compound=Compound(name="hydroquinone", inchikey=HYDROQUINONE),
                concentration=Concentration(basis=DoseBasis.IC30),
            )
        ]
        if perturbed
        else []
    )
    return Environment(
        media=media,
        temperature=Temperature(value=temperature),
        perturbations=perturbations,
        aerobicity=aerobicity,
    )


def _numeric(value: float, se: float | None = None) -> EnvironmentResponsePhenotype:
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.log2_ratio,
        environment_response=value,
        environment_response_se=se,
        units="log2(treatment/control)",
    )


def _categorical(call: str | None) -> EnvironmentResponsePhenotype:
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.categorical,
        category=ResponseCategory(call) if call is not None else None,
        units="spot-assay call",
    )


def _record(
    gene: str,
    phenotype: EnvironmentResponsePhenotype,
    reference: EnvironmentResponsePhenotype,
    environment: Environment | None = None,
) -> dict[str, Any]:
    env = environment if environment is not None else _environment()
    experiment = EnvironmentResponseExperiment(
        dataset_name="synthetic",
        genotype=Genotype(
            perturbations=[
                KanMxDeletionPerturbation(
                    systematic_gene_name=gene, perturbed_gene_name=gene
                )
            ]
        ),
        environment=env,
        phenotype=phenotype,
    )
    ref = EnvironmentResponseExperimentReference(
        dataset_name="synthetic",
        genome_reference=ReferenceGenome(
            species="Saccharomyces cerevisiae",
            strain="BY4741",
            assembly_set=SGD_S288C_R64,
            assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
        ),
        environment_reference=env.model_copy(),
        phenotype_reference=reference,
    )
    return {
        "experiment": experiment.model_dump(),
        "reference": ref.model_dump(),
        "publication": dict(PUBLICATION),
    }


def _release() -> list[dict[str, Any]]:
    values = [(-1.2, 0.1), (0.8, 0.2), (-0.3, 0.3)]
    return [
        _record(gene, _numeric(v, se), _numeric(0.0))
        for gene, (v, se) in zip(GENES, values, strict=True)
    ]


def _both(
    records: list[dict[str, Any]],
    expected_count: int = 3,
    expected_duplicated_pairs: int = 0,
) -> tuple[VerificationReport, VerificationReport]:
    eager = verify_environment_response_dataset(
        records,
        dataset_name="release",
        provenance=PROV,
        expected_count=expected_count,
        sgd_genes=set(GENES),
        expected_duplicated_pairs=expected_duplicated_pairs,
    )
    streaming = verify_environment_response_dataset_streaming(
        iter(records),
        dataset_name="release",
        provenance=PROV,
        expected_count=expected_count,
        sgd_genes=set(GENES),
        expected_duplicated_pairs=expected_duplicated_pairs,
    )
    return eager, streaming


def _rows(report: VerificationReport) -> list[tuple[str, str, bool, str]]:
    """This module's own results, in report order."""
    return [
        (r.level.name, r.name, r.passed, r.message)
        for r in report.results
        if r.name in OWN
    ]


def _row(report: VerificationReport, name: str) -> tuple[str, str, bool, str]:
    [row] = [row for row in _rows(report) if row[1] == name]
    return row


def _details(report: VerificationReport, name: str) -> dict[str, Any]:
    [result] = [r for r in report.results if r.name == name]
    return result.details


def test_passing_release_rows_and_result_order() -> None:
    """Every own row passes with its exact message; the 17 results come in the same
    order from both entry points (the nine own rows, then the eight shared ones),
    and the two reports are equal.
    """
    eager, streaming = _both(_release())
    expected = [
        ("L0", "structural", True, "3 records validated"),
        ("L1", "count", True, "observed 3, expected 3"),
        (
            "L1",
            "pair_uniqueness",
            True,
            "3 unique (study, strain, condition) records, one each",
        ),
        ("L2", "value_fidelity", True, "3 values checked"),
        ("L2", "se_nonnegative", True, "3 values checked"),
        (
            "L2",
            "interval_orientation",
            True,
            "0 of 0 stored intervals do not bracket their value, as declared",
        ),
        ("L3", "measurement_type_consistent", True, f"single measurement_type: {LOG2}"),
        (
            "L3",
            "reference_zero",
            True,
            "numeric rule: reference response == 0 for all 3 records",
        ),
        ("L3", "environment_perturbed", True, EDIT_OK),
    ]
    assert _rows(eager) == expected
    assert eager == streaming
    names = [
        "structural",
        "count",
        "pair_uniqueness",
        "value_fidelity",
        "se_nonnegative",
        "interval_orientation",
        "measurement_type_consistent",
        "reference_zero",
        "environment_perturbed",
        "provenance_gaps",
        "canonical_gene_names",
        "uncertainty_sanity",
        "compound_identity",
        "media_compound_identity",
        "media_membership",
        "gene_containment_sgd",
        "current_genome_genes",
    ]
    assert [r.name for r in eager.results] == names
    assert [r.name for r in streaming.results] == names
    assert eager.passed and streaming.passed
    assert _details(eager, "reference_zero") == {
        "rule": "numeric_zero",
        "n_values": 3,
        "worst_abs": 0.0,
    }


def test_summary_is_sorted_by_level_with_a_mark_per_row() -> None:
    """``summary()`` heads with the dataset and verdict, then one line per GATE result
    sorted by level (stable within a level), then the genome-reference findings under
    their own header. With the count oracle set to 4 the report fails and the count line
    carries ``XX``; the three gene rules are ``report``-class and sit under the header
    with ``[ok]``, since the reference agrees with every stored name.
    """
    eager, _ = _both(_release(), expected_count=4)
    lines = eager.summary().split("\n")
    assert lines[0] == "release: FAIL"
    assert lines[1:4] == [
        "  [ok] L0 structural: 3 records validated",
        "  [XX] L1 count: observed 3, expected 4",
        "  [ok] L1 pair_uniqueness: 3 unique (study, strain, condition) records, "
        "one each",
    ]
    assert len(lines) == 19
    assert [line.split("] ")[1].split(" ")[0] for line in lines[1:15]] == [
        "L0",
        "L1",
        "L1",
        "L1",
        "L2",
        "L2",
        "L2",
        "L2",
        "L3",
        "L3",
        "L3",
        "L3",
        "L3",
        "L3",
    ]
    assert lines[15] == "  genome-reference findings (reported, never gated):"
    assert [line.split(": ")[0] for line in lines[16:]] == [
        "  [ok] L1 canonical_gene_names",
        "  [ok] L4 gene_containment_sgd",
        "  [ok] L4 current_genome_genes",
    ]


def test_triplicate_record_counts_two_redundant_records() -> None:
    """YAL001C's record three times plus the other two: 3 unique triples and 2
    redundant records (every copy after the first), so ``n_pairs + n_duplicated`` is
    the 5 records the count row observed. Both entry points report exactly this.
    """
    records = _release()
    records += [copy.deepcopy(records[0]), copy.deepcopy(records[0])]
    eager, streaming = _both(records, expected_count=5)
    for report in (eager, streaming):
        assert _row(report, "pair_uniqueness") == (
            "L1",
            "pair_uniqueness",
            False,
            "2 records duplicate an earlier (study, strain, condition) triple; "
            "3 unique triples",
        )
        assert _details(report, "pair_uniqueness") == {
            "n_pairs": 3,
            "n_duplicated": 2,
            "expected_duplicated": 0,
        }


def test_a_declared_duplicate_count_passes_only_when_it_is_exact() -> None:
    """#1045: a loader that stores a source's repeated rows as released declares how
    many; the row passes on exactly that count and fails on any other.
    """
    records = _release()
    records += [copy.deepcopy(records[0]), copy.deepcopy(records[0])]
    eager, streaming = _both(records, expected_count=5, expected_duplicated_pairs=2)
    for report in (eager, streaming):
        assert _row(report, "pair_uniqueness") == (
            "L1",
            "pair_uniqueness",
            True,
            "2 records duplicate an earlier (study, strain, condition) triple (2 "
            "declared by the loader); 3 unique triples",
        )
    eager, streaming = _both(records, expected_count=5, expected_duplicated_pairs=1)
    for report in (eager, streaming):
        assert _row(report, "pair_uniqueness")[2] is False


def test_same_strain_and_condition_in_another_study_is_not_a_duplicate() -> None:
    """The study (``pubmed_id``, else ``doi``) joins the key: YAL001C's record copied
    under a different PubMed id is a fourth unique triple, and the same copy under a
    DOI-only publication is a fifth.
    """
    records = _release()
    other_pmid = copy.deepcopy(records[0])
    other_pmid["publication"] = {"pubmed_id": "87654321", "doi": None}
    doi_only = copy.deepcopy(records[0])
    doi_only["publication"] = {"pubmed_id": None, "doi": "10.1/x"}
    eager, streaming = _both([*records, other_pmid, doi_only], expected_count=5)
    for report in (eager, streaming):
        assert _row(report, "pair_uniqueness")[2:] == (
            True,
            "5 unique (study, strain, condition) records, one each",
        )


def test_schema_failure_is_an_l0_row_with_the_record_index() -> None:
    """Record 1's ``environment_response`` is overwritten with NaN after the dump; the
    schema validator rejects it, so both entry points report ``1/3 records failed
    schema validation`` at index 1. The error is validated against the whole
    ``ExperimentType`` union, so its text runs far past the 500-character cap and is
    stored cut to exactly 500.
    """
    records = _release()
    records[1]["experiment"]["phenotype"]["environment_response"] = float("nan")
    eager, streaming = _both(records)
    for report in (eager, streaming):
        assert _row(report, "structural") == (
            "L0",
            "structural",
            False,
            "1/3 records failed schema validation",
        )
        details = _details(report, "structural")
        assert (details["n_records"], details["n_failures"]) == (3, 1)
        assert details["failures"][0]["index"] == 1
        assert len(details["failures"][0]["error"]) == 500


def test_non_finite_responses_are_indexed_by_record() -> None:
    """Record 0's response is removed (None), record 1's is NaN and record 2's is
    +inf. Both entry points check 2 values, find both bad, and name them by RECORD
    index (1 and 2, not their positions 0 and 1 among the present values) with a
    reason.
    """
    records = _release()
    records[0]["experiment"]["phenotype"]["environment_response"] = None
    records[1]["experiment"]["phenotype"]["environment_response"] = float("nan")
    records[2]["experiment"]["phenotype"]["environment_response"] = float("inf")
    eager, streaming = _both(records)
    for report in (eager, streaming):
        assert _row(report, "value_fidelity") == (
            "L2",
            "value_fidelity",
            False,
            "2/2 values invalid",
        )
        assert _details(report, "value_fidelity")["bad"] == [
            {"index": 1, "value": "nan", "reason": "nan"},
            {"index": 2, "value": "inf", "reason": "inf"},
        ]


def test_negative_se_fails_and_nan_se_is_not_counted() -> None:
    """SEs become None, NaN and -0.5: the None and the NaN are skipped, so one value is
    checked and it is bad (``< 0.0``). Both entry points name record 2 with the
    reason.
    """
    records = _release()
    records[0]["experiment"]["phenotype"]["environment_response_se"] = None
    records[1]["experiment"]["phenotype"]["environment_response_se"] = float("nan")
    records[2]["experiment"]["phenotype"]["environment_response_se"] = -0.5
    eager, streaming = _both(records)
    for report in (eager, streaming):
        assert _row(report, "se_nonnegative") == (
            "L2",
            "se_nonnegative",
            False,
            "1/1 values invalid",
        )
        assert _details(report, "se_nonnegative")["bad"] == [
            {"index": 2, "value": -0.5, "reason": "< 0.0"}
        ]


def test_mixed_measurement_types_fail() -> None:
    """Record 2 is relabeled ``z_score``: two types, listed sorted, as enum values."""
    records = _release()
    records[2]["experiment"]["phenotype"]["measurement_type"] = MeasurementType.z_score
    eager, streaming = _both(records)
    for report in (eager, streaming):
        assert _row(report, "measurement_type_consistent") == (
            "L3",
            "measurement_type_consistent",
            False,
            "2 distinct measurement_types mixed: ['log2_ratio', 'z_score']",
        )
        assert _details(report, "measurement_type_consistent") == {
            "measurement_types": ["log2_ratio", "z_score"]
        }


def test_nonzero_reference_fails_the_numeric_rule() -> None:
    """References 0, -0.25 and 0.125: the worst absolute value is 0.25, printed with
    ``:.3g``.
    """
    records = _release()
    records[1]["reference"]["phenotype_reference"]["environment_response"] = -0.25
    records[2]["reference"]["phenotype_reference"]["environment_response"] = 0.125
    eager, streaming = _both(records)
    for report in (eager, streaming):
        assert _row(report, "reference_zero") == (
            "L3",
            "reference_zero",
            False,
            "numeric rule: reference response not identically 0: max|v|=0.25",
        )
        assert _details(report, "reference_zero") == {
            "rule": "numeric_zero",
            "n_values": 3,
            "worst_abs": 0.25,
        }


def _categorical_release(references: list[str | None]) -> list[dict[str, Any]]:
    calls = ["sensitive", "sensitive", "resistant"]
    records = [
        _record(gene, _categorical(call), _categorical("no_change"))
        for gene, call in zip(GENES, calls, strict=True)
    ]
    for record, reference in zip(records, references, strict=True):
        record["reference"]["phenotype_reference"]["category"] = (
            None if reference is None else ResponseCategory(reference)
        )
    return records


def test_categorical_rule_passes_on_one_shared_baseline() -> None:
    """All three references carry ``no_change`` and no experiment reports it."""
    eager, streaming = _both(_categorical_release(["no_change"] * 3))
    for report in (eager, streaming):
        assert _row(report, "reference_zero") == (
            "L3",
            "reference_zero",
            True,
            "categorical rule: all 3 references carry the baseline category "
            "'no_change', which no experiment record reports",
        )


def test_categorical_rule_fails_on_a_missing_and_a_second_baseline() -> None:
    """References ``no_change``, None and ``sensitive``: one reference has no category
    and two distinct categories remain; ``sensitive`` is also measured twice, which is
    reported in the message and details but is not what fails the rule.
    """
    eager, streaming = _both(_categorical_release(["no_change", None, "sensitive"]))
    for report in (eager, streaming):
        assert _row(report, "reference_zero") == (
            "L3",
            "reference_zero",
            False,
            "categorical rule: 1 references carry no category; 2 distinct reference "
            "categories ['no_change', 'sensitive']; baseline also used as a measured "
            "call in {'sensitive': 2}",
        )
        assert _details(report, "reference_zero") == {
            "rule": "categorical_baseline",
            "n_values": 2,
            "reference_categories": {"no_change": 1, "sensitive": 1},
            "n_reference_missing_category": 1,
            "baseline_used_as_measured_call": {"sensitive": 2},
        }


def test_unperturbed_record_at_baseline_is_flagged_and_shifts_are_edits() -> None:
    """Three perturbed records plus three with no perturbation: one at the baseline
    (30 C, YP + 2% galactose), one at 37 C (a temperature edit) and one on a medium
    named ``SC`` (a medium edit). Baselines are the modes (30.0 on 5 of 6 records;
    the galactose medium on 5 of 6), so exactly one record has no edit.
    """
    records = _release()
    sc = Media(name="SC", state="liquid", is_synthetic=True)
    records += [
        _record("YCR001W", _numeric(0.1), _numeric(0.0), _environment(perturbed=False)),
        _record(
            "YDR001C",
            _numeric(0.2),
            _numeric(0.0),
            _environment(perturbed=False, temperature=37),
        ),
        _record(
            "YER001W",
            _numeric(0.3),
            _numeric(0.0),
            _environment(perturbed=False, media=sc),
        ),
    ]
    eager, streaming = _both(records, expected_count=6)
    for report in (eager, streaming):
        assert _row(report, "environment_perturbed") == (
            "L3",
            "environment_perturbed",
            False,
            "1 experiments have no environmental edit (no perturbation, baseline "
            "temperature 30.0, baseline media); 0 declared",
        )
        assert _details(report, "environment_perturbed") == {
            "n_records": 6,
            "n_missing": 1,
            "expected_unperturbed": 0,
            "baseline_temperature": 30.0,
            "baseline_media": "YP + 2% galactose",
        }


def test_an_oxygen_regime_shift_on_the_baseline_medium_is_an_edit() -> None:
    """Nichols 2011's ANAEROBIC screen sits on the baseline LB agar at the baseline
    37 C with no perturbation object: its edit is the oxygen regime. Three perturbed
    records plus one anaerobic record at the baseline medium and temperature, and one
    genuinely unperturbed aerobic record: exactly one record has no edit.
    """
    records = _release()
    records += [
        _record(
            "YCR001W",
            _numeric(0.1),
            _numeric(0.0),
            _environment(perturbed=False, aerobicity="anaerobic"),
        ),
        _record("YDR001C", _numeric(0.2), _numeric(0.0), _environment(perturbed=False)),
    ]
    eager, streaming = _both(records, expected_count=5)
    for report in (eager, streaming):
        assert _details(report, "environment_perturbed")["n_missing"] == 1
        assert _row(report, "environment_perturbed")[2] is False


def _deletion(gene: str, name: str | None = None, **extra: Any) -> dict[str, Any]:
    return {
        "systematic_gene_name": gene,
        "perturbation_type": "kanmx_deletion",
        "perturbed_gene_name": name or gene,
        **extra,
    }


def test_genotype_signature_keys_on_allele_guide_pool_and_donor() -> None:
    """The identity is ``(systematic, type, perturbed name)`` plus, when present, the
    guide spacer, then the library pool, then the donor; the background gene is left
    out and the perturbations are sorted. An allelic series (``act1-101``, ``act1-3``)
    gives two signatures, as do one spacer in two pools and one spacer with two donors.
    """
    background = frozenset({"YRR001C"})

    def signature(*perturbations: dict[str, Any]) -> tuple[Any, ...]:
        experiment = {"genotype": {"perturbations": list(perturbations)}}
        return _genotype_signature(experiment, background)

    assert signature(_deletion("YRR001C"), _deletion("YFL039C", "act1-101")) == (
        ("YFL039C", "kanmx_deletion", "act1-101"),
    )
    assert signature(_deletion("YFL039C", "act1-3")) == (
        ("YFL039C", "kanmx_deletion", "act1-3"),
    )
    guide = {"guide_sequence": "ACGT", "library_pool": None}
    assert signature(_deletion("YAL001C", crispr=guide)) == (
        ("YAL001C", "kanmx_deletion", "YAL001C", "ACGT"),
    )
    pooled = {"guide_sequence": "ACGT", "library_pool": "pool-2"}
    assert signature(_deletion("YAL001C", crispr=pooled)) == (
        ("YAL001C", "kanmx_deletion", "YAL001C", "ACGT", "pool-2"),
    )
    assert signature(
        _deletion("YAL001C", crispr=guide, donor_sequence="TTTT"), _deletion("YAA001W")
    ) == (
        ("YAA001W", "kanmx_deletion", "YAA001W"),
        ("YAL001C", "kanmx_deletion", "YAL001C", "ACGT", "TTTT"),
    )


def test_genotype_signature_keys_on_the_variant_of_an_addition() -> None:
    """Two plasmid alleles of one gene that differ only in ``variant`` (a deep
    mutational scan: ``A2W``, ``A2Y``) are two strains; a perturbation whose
    ``variant`` is None keys exactly as one without the field.
    """

    def signature(variant: str | None) -> tuple[Any, ...]:
        addition = {
            "systematic_gene_name": "hsp82",
            "perturbation_type": "gene_addition",
            "perturbed_gene_name": "hsp82",
            "variant": variant,
        }
        experiment = {"genotype": {"perturbations": [addition]}}
        return _genotype_signature(experiment, frozenset())

    assert signature("A2W") == (("hsp82", "gene_addition", "hsp82", "A2W"),)
    assert signature("A2Y") == (("hsp82", "gene_addition", "hsp82", "A2Y"),)
    assert signature(None) == (("hsp82", "gene_addition", "hsp82"),)


def test_condition_signature_reads_compound_agent_dose_and_scalars() -> None:
    """A compound perturbation reads ``concentration``; a physical agent with no
    concentration reads ``magnitude``; ``None`` fields become ``""``, the perturbation
    tuples are sorted, and temperature, media name, both durations, the chemostat
    dilution rate (``None`` for a batch environment, #1057) and ``screen_id`` follow.
    """
    experiment = {
        "environment": {
            "perturbations": [
                {
                    "perturbation_type": "small_molecule",
                    "compound": {"name": "hydroquinone"},
                    "concentration": {"value": 1.5, "unit": "mM", "basis": None},
                },
                {
                    "perturbation_type": "physical",
                    "agent": {"name": "UV"},
                    "factor": "radiation",
                    "magnitude": {"value": 20, "unit": "J/m2"},
                },
            ],
            "temperature": {"value": 30.0},
            "media": {"name": "YPD"},
            "duration_hours": 48.0,
            "duration_generations": None,
        },
        "phenotype": {"screen_id": "s1"},
    }
    assert _condition_signature(experiment)[:7] == (
        (
            ("physical", "UV", "radiation", "20", "J/m2", ""),
            ("small_molecule", "hydroquinone", "", "1.5", "mM", ""),
        ),
        30.0,
        "YPD",
        48.0,
        None,
        None,
        "s1",
    )


def test_condition_signature_separates_an_anaerobic_record_from_an_aerobic_one() -> (
    None
):
    """One strain, one screen, one medium, two oxygen regimes: two conditions.

    The measured defect this rule had (lane W of the ontology unification): 9,671 of the
    14,508 pairs ``yeastphenome`` declared duplicate under this signature are an aerobic
    and an anaerobic record of one strain in one screen, because the signature read seven
    hand-picked environment fields and ``aerobicity`` was not one of them.
    """

    def experiment(aerobicity: str) -> dict[str, Any]:
        return {
            "environment": {
                "perturbations": [],
                "temperature": {"value": 30.0, "unit": "celsius"},
                "media": {"name": "SC", "state": "liquid", "components": []},
                "duration_hours": 24.0,
                "duration_generations": None,
                "aerobicity": aerobicity,
            },
            "phenotype": {"screen_id": "s1"},
        }

    assert _condition_signature(experiment("aerobic")) != _condition_signature(
        experiment("anaerobic")
    )


def test_condition_signature_separates_a_solid_medium_from_a_liquid_one() -> None:
    """Two media of one name and two states are two conditions.

    ``yeastphenome`` stores a liquid and a solid medium both named ``SC`` and both with
    an empty component list, so a signature keyed on the medium's NAME cannot tell them
    apart; ``state`` is part of the served medium identity (``MEDIA_IDENTITY_FIELDS``).
    """

    def experiment(state: str) -> dict[str, Any]:
        return {
            "environment": {
                "perturbations": [],
                "temperature": {"value": 30.0, "unit": "celsius"},
                "media": {"name": "SC", "state": state, "components": []},
            },
            "phenotype": {},
        }

    assert _condition_signature(experiment("liquid")) != _condition_signature(
        experiment("solid")
    )


def test_condition_signature_reads_every_served_identity_field() -> None:
    """Every field the SERVED environment identity reads separates two conditions.

    ``environment_identity`` decides whether two records share ONE environment node in
    the graph, so a field it reads and this signature does not is a field on which the
    verifier and the graph disagree about what a condition is. The rule is stated against
    the field tuples themselves, so a field added to ``identity.py`` fails here until the
    signature reads it, rather than being noticed on a store years later.
    """
    base: dict[str, Any] = {
        "perturbations": [
            {
                "perturbation_type": "small_molecule",
                "compound": {"name": "hydroquinone", "inchikey": HYDROQUINONE},
                "concentration": {"value": 1.5, "unit": "mM", "basis": None},
                "solvent": None,
            }
        ],
        "temperature": {"value": 30.0, "unit": "celsius"},
        "media": {
            "name": "SC",
            "state": "liquid",
            "is_synthetic": True,
            "base_medium": "SC",
            "components": [],
            "dropouts": [],
            "provenance_gaps": [],
        },
        "aerobicity": "aerobic",
        "duration_hours": 24.0,
        "duration_generations": None,
        "dilution_rate_per_hour": None,
        "culture_format": None,
        "pre_culture": None,
        "auxotroph_supplements": None,
        "growth_phase": None,
    }
    edits: dict[str, Any] = {
        "media": base["media"] | {"state": "solid"},
        "temperature": {"value": 30.0, "unit": "kelvin"},
        "perturbations": [base["perturbations"][0] | {"solvent": {"name": "DMSO"}}],
        "aerobicity": "anaerobic",
        "duration_hours": 48.0,
        "duration_generations": 5.0,
        "dilution_rate_per_hour": 0.12,
        "culture_format": {"vessel": "plate_384"},
        "pre_culture": {"source": "frozen_stock"},
        "auxotroph_supplements": ["uracil"],
        # --- begin lane X: the phase a culture is HELD in is the condition ---
        "growth_phase": "stationary",
        # --- end lane X ---
    }
    fields = ENVIRONMENT_IDENTITY_FIELDS + ENVIRONMENT_OPTIONAL_IDENTITY_FIELDS
    assert set(edits) == set(fields), "every identity field needs an edit to test with"
    unread = [
        field
        for field in fields
        if _condition_signature({"environment": base, "phenotype": {}})
        == _condition_signature(
            {"environment": base | {field: edits[field]}, "phenotype": {}}
        )
    ]
    assert unread == []


def test_condition_signature_splits_chemostat_arms_by_dilution_rate() -> None:
    """Two chemostat arms on one feed differ only in ``dilution_rate_per_hour`` (#1057)."""

    def arm(rate: float | None) -> dict[str, Any]:
        return {
            "environment": {
                "perturbations": [],
                "temperature": {"value": 37.0},
                "media": {"name": "M9"},
                "dilution_rate_per_hour": rate,
            },
            "phenotype": {},
        }

    signatures = {_condition_signature(arm(rate)) for rate in (0.12, 0.5, None)}
    assert sorted(str(sig[5]) for sig in signatures) == ["0.12", "0.5", "None"]


def test_pair_key_splits_wild_type_strains_by_the_reference_background() -> None:
    """Empty genotypes on one condition are told apart by the background name (#1057)."""

    def record(background: str | None) -> dict[str, Any]:
        return {
            "experiment": {
                "genotype": {"perturbations": []},
                "environment": {"perturbations": [], "media": {"name": "LB"}},
                "phenotype": {"units": "1/h"},
            },
            "reference": {
                "genome_reference": {
                    "strain": background or "BW25113",
                    "background": None if background is None else {"name": background},
                }
            },
            "publication": {"doi": "10.1038/nbt.3418"},
        }

    keys = [_pair_key(record(b), frozenset()) for b in (None, "MG1665", "NCM3722")]
    assert [key[2] for key in keys] == [None, "MG1665", "NCM3722"]
    assert len(set(keys)) == 3


def test_gene_set_leaves_out_the_background() -> None:
    """The union of screened deletions over the release, minus the background gene."""
    records = _release()
    assert environment_response_gene_set(records, frozenset({"YBR085W"})) == {
        "YAL001C",
        "YJR155W",
    }


def test_eager_and_streaming_reports_are_equal() -> None:
    """The streaming verifier's contract: semantically identical to the eager one.

    One release fails every own rule at once: YAL001C's record three times, record 1's
    response NaN, record 2's SE -0.5, record 3 relabeled ``z_score``, record 4's
    reference at 0.5, plus an unperturbed record at the baseline with no SE (so 5 SEs
    are checked). Both reports are compared result by result and field by field, then
    as whole models; the failing own rows are pinned to their exact values.
    """
    records = _release()
    records += [copy.deepcopy(records[0]), copy.deepcopy(records[0])]
    records[1]["experiment"]["phenotype"]["environment_response"] = float("nan")
    records[2]["experiment"]["phenotype"]["environment_response_se"] = -0.5
    records[3]["experiment"]["phenotype"]["measurement_type"] = MeasurementType.z_score
    records[4]["reference"]["phenotype_reference"]["environment_response"] = 0.5
    records.append(
        _record("YCR001W", _numeric(0.1), _numeric(0.0), _environment(perturbed=False))
    )
    eager, streaming = _both(records, expected_count=6)
    assert len(eager.results) == len(streaming.results) == 17
    for left, right in zip(eager.results, streaming.results, strict=True):
        assert (left.level, left.name, left.passed, left.message) == (
            right.level,
            right.name,
            right.passed,
            right.message,
        )
        assert left.details == right.details
    assert eager.model_dump() == streaming.model_dump()
    assert [row for row in _rows(eager) if not row[2]] == [
        ("L0", "structural", False, "1/6 records failed schema validation"),
        (
            "L1",
            "pair_uniqueness",
            False,
            "2 records duplicate an earlier (study, strain, condition) triple; "
            "4 unique triples",
        ),
        ("L2", "value_fidelity", False, "1/6 values invalid"),
        ("L2", "se_nonnegative", False, "1/5 values invalid"),
        (
            "L3",
            "measurement_type_consistent",
            False,
            "2 distinct measurement_types mixed: ['log2_ratio', 'z_score']",
        ),
        (
            "L3",
            "reference_zero",
            False,
            "numeric rule: reference response not identically 0: max|v|=0.5",
        ),
        (
            "L3",
            "environment_perturbed",
            False,
            "1 experiments have no environmental edit (no perturbation, baseline "
            "temperature 30.0, baseline media); 0 declared",
        ),
    ]
    assert _details(eager, "value_fidelity")["bad"] == [
        {"index": 1, "value": "nan", "reason": "nan"}
    ]
    assert _details(eager, "se_nonnegative")["bad"] == [
        {"index": 2, "value": -0.5, "reason": "< 0.0"}
    ]


# Phase 24: the chemogenomic strain discriminators in the genotype signature


def test_genotype_signature_appends_construction_collection_and_constructed_orf() -> (
    None
):
    """``construction`` adds its five fields in order (``strain_accession``, ``lab``,
    ``batch``, ``plate``, ``well``; a missing one is None), then ``collection``, then
    ``constructed_orf.source_systematic_name``. Two constructions of one ORF that differ
    only in ``batch`` give two signatures.
    """
    construction = {"strain_accession": "SA1", "lab": "L", "plate": "P3", "well": "A1"}
    first = _deletion(
        "YAL001C",
        construction={**construction, "batch": "b1"},
        collection="YKO",
        constructed_orf={"source_systematic_name": "YAL001W"},
    )
    second = _deletion("YAL001C", construction={**construction, "batch": "b2"})
    experiment = {"genotype": {"perturbations": [second, first]}}
    assert _genotype_signature(experiment, frozenset()) == (
        (
            "YAL001C",
            "kanmx_deletion",
            "YAL001C",
            "SA1",
            "L",
            "b1",
            "P3",
            "A1",
            "YKO",
            "YAL001W",
        ),
        ("YAL001C", "kanmx_deletion", "YAL001C", "SA1", "L", "b2", "P3", "A1"),
    )


def test_genotype_signature_construction_without_fields_adds_five_nones() -> None:
    experiment = {
        "genotype": {"perturbations": [_deletion("YAL001C", construction={})]}
    }
    assert _genotype_signature(experiment, frozenset()) == (
        ("YAL001C", "kanmx_deletion", "YAL001C", None, None, None, None, None),
    )


def test_genotype_signature_splits_added_gene_variants_of_one_gene() -> None:
    """Two expressed variants of one added gene are two strains, and the wild-type
    copy (``variant`` None) keeps the three-field key it had before the field joined.
    """

    def _addition(variant: str | None) -> dict[str, Any]:
        return {
            "systematic_gene_name": "HSX1",
            "perturbed_gene_name": "HSX1",
            "perturbation_type": "gene_addition",
            "variant": variant,
        }

    def _signature(variant: str | None) -> tuple[tuple[str | None, ...], ...]:
        experiment = {"genotype": {"perturbations": [_addition(variant)]}}
        return _genotype_signature(experiment, frozenset())

    assert _signature(None) == (("HSX1", "gene_addition", "HSX1"),)
    assert _signature("G1A") == (("HSX1", "gene_addition", "HSX1", "G1A"),)
    assert _signature("G1A,U2G") == (("HSX1", "gene_addition", "HSX1", "G1A,U2G"),)


def test_genotype_signature_splits_an_added_gene_by_its_released_variant() -> None:
    """Two substitutions of one plasmid-borne gene are two strains: ``variant`` joins
    the key last when the leaf states one, and a leaf without it keeps its key.
    """
    added = {
        "systematic_gene_name": "ubiquitin",
        "perturbation_type": "gene_addition",
        "perturbed_gene_name": "ubiquitin",
    }

    def signature(variant: str | None) -> tuple[tuple[str | None, ...], ...]:
        experiment = {"genotype": {"perturbations": [{**added, "variant": variant}]}}
        return _genotype_signature(experiment, frozenset())

    assert signature("G75E") == (("ubiquitin", "gene_addition", "ubiquitin", "G75E"),)
    assert signature("Q2STOP") == (
        ("ubiquitin", "gene_addition", "ubiquitin", "Q2STOP"),
    )
    assert signature(None) == (("ubiquitin", "gene_addition", "ubiquitin"),)


# #776: the ABSOLUTE-readout declarations. Each of the three is an oracle the caller
# states, so the tests pin both the satisfied count and the count that moved.


def _absolute(
    minutes: float,
    *,
    lower: float | None = None,
    upper: float | None = None,
    replicate_id: str | None = None,
) -> EnvironmentResponsePhenotype:
    """An absolute doubling time, optionally with its released two-sided interval."""
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.growth_rate,
        environment_response=minutes,
        environment_response_lower=lower,
        environment_response_upper=upper,
        confidence_level=None if lower is None and upper is None else 0.95,
        replicate_id=replicate_id,
        units="doubling time in minutes",
    )


def _absolute_release(replicate_ids: list[str | None]) -> list[dict[str, Any]]:
    """One record per replicate of ONE strain in ONE condition, reference at 53.68."""
    return [
        _record("YAL001C", _absolute(60.0 + i, replicate_id=rid), _absolute(53.679955))
        for i, rid in enumerate(replicate_ids)
    ]


def test_replicate_id_keeps_per_replicate_rows_distinct() -> None:
    """Three replicate curves of one (strain, condition) are three records, not two
    duplicates, once each carries the source's own replicate id. Dropping the id
    collapses them, which is what the field exists to prevent.
    """
    with_ids = _absolute_release(["1", "2", "3"])
    eager = verify_environment_response_dataset(
        with_ids,
        dataset_name="release",
        provenance=PROV,
        expected_count=3,
        sgd_genes=set(GENES),
        reference_centered=False,
    )
    assert _details(eager, "pair_uniqueness") == {
        "n_pairs": 3,
        "n_duplicated": 0,
        "expected_duplicated": 0,
    }

    without_ids = _absolute_release([None, None, None])
    eager = verify_environment_response_dataset(
        without_ids,
        dataset_name="release",
        provenance=PROV,
        expected_count=3,
        sgd_genes=set(GENES),
        reference_centered=False,
    )
    assert _details(eager, "pair_uniqueness") == {
        "n_pairs": 1,
        "n_duplicated": 2,
        "expected_duplicated": 0,
    }


def test_absolute_reference_branch_states_its_own_value_and_names_itself() -> None:
    """``reference_centered=False``: the reference carries the base condition's own
    finite doubling time on the record's own scale, and the row says which rule ran.
    """
    records = _absolute_release(["1", "2", "3"])
    eager = verify_environment_response_dataset(
        records,
        dataset_name="release",
        provenance=PROV,
        expected_count=3,
        sgd_genes=set(GENES),
        reference_centered=False,
    )
    streaming = verify_environment_response_dataset_streaming(
        iter(records),
        dataset_name="release",
        provenance=PROV,
        expected_count=3,
        sgd_genes=set(GENES),
        reference_centered=False,
    )
    for report in (eager, streaming):
        assert _row(report, "reference_zero") == (
            "L3",
            "reference_zero",
            True,
            "absolute rule: reference value finite and on the record's own scale for "
            "all 3 records (['growth_rate'])",
        )
        assert _details(report, "reference_zero") == {
            "rule": "absolute_reference",
            "n_values": 3,
            "n_bad_reference": 0,
            "n_relative_measurement_type": 0,
            "n_reference_type_mismatch": 0,
            "measurement_types": ["growth_rate"],
            "n_gapped_reference": 0,
            "expected_gapped_reference": 0,
        }


def test_gapped_absolute_reference_is_counted_against_its_declared_oracle() -> None:
    """#927: a reference whose reading the source does not release is a typed gap.

    It is not a bad reference, but the count is an oracle: declaring it passes,
    leaving it undeclared fails, and the row says how many were gapped.
    """
    from torchcell.verification.sourced import ProvenanceGap, ProvenanceGapReason

    gapped = EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.growth_rate,
        units="doubling time in minutes",
        provenance_gaps=[
            ProvenanceGap(
                field="environment_response",
                reason=ProvenanceGapReason.not_reported_by_primary,
            )
        ],
    )
    records = [
        _record("YAL001C", _absolute(60.0 + i, replicate_id=str(i)), gapped)
        for i in range(3)
    ]
    kwargs: dict[str, Any] = dict(
        dataset_name="release",
        provenance=PROV,
        expected_count=3,
        sgd_genes=set(GENES),
        reference_centered=False,
    )
    declared = verify_environment_response_dataset(
        records, expected_gapped_reference=3, **kwargs
    )
    streaming = verify_environment_response_dataset_streaming(
        iter(records), expected_gapped_reference=3, **kwargs
    )
    for report in (declared, streaming):
        row = _row(report, "reference_zero")
        assert row[2] is True
        assert "3 of them a typed gap as declared" in row[3]
        assert _details(report, "reference_zero")["n_gapped_reference"] == 3
        assert _details(report, "reference_zero")["n_bad_reference"] == 0
    undeclared = verify_environment_response_dataset(records, **kwargs)
    assert _row(undeclared, "reference_zero")[2] is False


def test_absolute_branch_refuses_a_relative_measurement_type() -> None:
    """The relief is gated: a log2-ratio dataset asking for it FAILS rather than
    skipping the zero check, because a log2 ratio is 0 at its control by construction.
    """
    eager = verify_environment_response_dataset(
        _release(),
        dataset_name="release",
        provenance=PROV,
        expected_count=3,
        sgd_genes=set(GENES),
        reference_centered=False,
    )
    assert _details(eager, "reference_zero") == {
        "rule": "absolute_reference",
        "n_values": 3,
        "n_bad_reference": 0,
        "n_relative_measurement_type": 3,
        "n_reference_type_mismatch": 0,
        "measurement_types": ["log2_ratio"],
        "n_gapped_reference": 0,
        "expected_gapped_reference": 0,
    }
    assert not _row(eager, "reference_zero")[2]


def test_declared_unperturbed_count_passes_and_a_moved_count_fails() -> None:
    """An absolute readout's base condition is a measured condition, so its records
    carry no environmental edit; the count is DECLARED and has to match exactly.
    """
    records = _absolute_release(["1", "2"])
    records.append(
        _record(
            "YBR085W",
            _absolute(53.7, replicate_id="1"),
            _absolute(53.679955),
            _environment(perturbed=False),
        )
    )
    for declared, passed in ((1, True), (0, False), (2, False)):
        eager = verify_environment_response_dataset(
            records,
            dataset_name="release",
            provenance=PROV,
            expected_count=3,
            sgd_genes=set(GENES),
            reference_centered=False,
            expected_unperturbed=declared,
        )
        row = _row(eager, "environment_perturbed")
        assert row[2] is passed
        assert _details(eager, "environment_perturbed")["expected_unperturbed"] == (
            declared
        )
        assert _details(eager, "environment_perturbed")["n_missing"] == 1


def test_interval_orientation_counts_a_non_bracketing_interval() -> None:
    """Caglar 2017's Glycerol replicate 1 in miniature: a released upper limit of
    -1027.769034 against a value of 80.95212424 is stored verbatim, counted, and
    passes only against the declared count.
    """
    records = [
        _record(
            "YAL001C",
            _absolute(
                80.95212424, lower=38.94241445, upper=-1027.769034, replicate_id="1"
            ),
            _absolute(53.679955),
        ),
        _record(
            "YBR085W",
            _absolute(
                60.42473355, lower=52.37822925, upper=71.39222644, replicate_id="1"
            ),
            _absolute(53.679955),
        ),
    ]
    eager, streaming = (
        verify_environment_response_dataset(
            records,
            dataset_name="release",
            provenance=PROV,
            expected_count=2,
            sgd_genes=set(GENES),
            reference_centered=False,
            expected_non_bracketing=1,
        ),
        verify_environment_response_dataset_streaming(
            iter(records),
            dataset_name="release",
            provenance=PROV,
            expected_count=2,
            sgd_genes=set(GENES),
            reference_centered=False,
            expected_non_bracketing=1,
        ),
    )
    for report in (eager, streaming):
        assert _row(report, "interval_orientation") == (
            "L2",
            "interval_orientation",
            True,
            "1 of 2 stored intervals do not bracket their value, as declared",
        )
        assert _details(report, "interval_orientation") == {
            "n_intervals": 2,
            "n_non_bracketing": 1,
            "expected_non_bracketing": 1,
            "examples": [
                {
                    "index": 0,
                    "value": 80.95212424,
                    "lower": 38.94241445,
                    "upper": -1027.769034,
                }
            ],
        }
    undeclared = verify_environment_response_dataset(
        records,
        dataset_name="release",
        provenance=PROV,
        expected_count=2,
        sgd_genes=set(GENES),
        reference_centered=False,
    )
    assert _row(undeclared, "interval_orientation") == (
        "L2",
        "interval_orientation",
        False,
        "1 of 2 stored intervals do not bracket their value; 0 declared",
    )


# --------------------------------------------------------------------------- #
# The RATIO baseline: a readout whose control is 1.0, not 0 (Hawkins 2020)
# --------------------------------------------------------------------------- #
def _ratio(value: float, sd: float | None = None) -> EnvironmentResponsePhenotype:
    """A relative growth rate: strain doublings / the same run's control doublings."""
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.relative_growth_rate,
        environment_response=value,
        environment_response_uncertainty=sd,
        environment_response_uncertainty_type=(
            None if sd is None else UncertaintyType.sample_sd
        ),
        n_samples=None if sd is None else 4,
        sample_unit=None if sd is None else SampleUnit.biological_replicate,
        units="strain doublings / wild-type doublings",
    )


def _ratio_release(reference: float = 1.0) -> list[dict[str, Any]]:
    """Three strains on a ratio scale whose reference is the unit control."""
    return [
        _record(gene, _ratio(value, 0.04), _ratio(reference))
        for gene, value in zip(GENES, (0.42, 0.91, -0.11), strict=True)
    ]


def test_ratio_reference_branch_requires_one_and_names_itself() -> None:
    """``reference_unit_scaled=True``: the control of a ratio readout is 1.0, so the
    reference states 1.0 and the row says which rule ran. The negative member is kept:
    a depleted clone's doubling ratio is below 0 and nothing clamps it.
    """
    records = _ratio_release()
    eager = verify_environment_response_dataset(
        records,
        dataset_name="release",
        provenance=PROV,
        expected_count=3,
        sgd_genes=set(GENES),
        reference_unit_scaled=True,
    )
    streaming = verify_environment_response_dataset_streaming(
        iter(records),
        dataset_name="release",
        provenance=PROV,
        expected_count=3,
        sgd_genes=set(GENES),
        reference_unit_scaled=True,
    )
    for report in (eager, streaming):
        assert _row(report, "reference_zero") == (
            "L3",
            "reference_zero",
            True,
            "ratio rule: reference response == 1 for all 3 records "
            "(['relative_growth_rate'])",
        )
        assert _details(report, "reference_zero") == {
            "rule": "ratio_reference",
            "n_values": 3,
            "n_bad_reference": 0,
            "n_non_ratio_measurement_type": 0,
            "n_reference_type_mismatch": 0,
            "worst_abs_deviation_from_one": 0.0,
            "measurement_types": ["relative_growth_rate"],
        }


def test_ratio_branch_fails_a_zero_centered_reference() -> None:
    """A stored 0 on this scale asserts a control that did not divide, so it fails."""
    for report in (
        verify_environment_response_dataset(
            _ratio_release(reference=0.0),
            dataset_name="release",
            provenance=PROV,
            expected_count=3,
            sgd_genes=set(GENES),
            reference_unit_scaled=True,
        ),
        verify_environment_response_dataset_streaming(
            iter(_ratio_release(reference=0.0)),
            dataset_name="release",
            provenance=PROV,
            expected_count=3,
            sgd_genes=set(GENES),
            reference_unit_scaled=True,
        ),
    ):
        assert not _row(report, "reference_zero")[2]
        assert _details(report, "reference_zero")["worst_abs_deviation_from_one"] == 1.0


def test_ratio_branch_refuses_a_difference_scaled_measurement_type() -> None:
    """The relief is gated the way the absolute one is: a log2-ratio dataset asking for
    it FAILS rather than having its zero check replaced by a one check.
    """
    eager = verify_environment_response_dataset(
        _release(),
        dataset_name="release",
        provenance=PROV,
        expected_count=3,
        sgd_genes=set(GENES),
        reference_unit_scaled=True,
    )
    assert _details(eager, "reference_zero") == {
        "rule": "ratio_reference",
        "n_values": 3,
        "n_bad_reference": 0,
        "n_non_ratio_measurement_type": 3,
        "n_reference_type_mismatch": 0,
        "worst_abs_deviation_from_one": 1.0,
        "measurement_types": ["log2_ratio"],
    }
    assert not _row(eager, "reference_zero")[2]


def test_the_ratio_set_holds_only_the_same_run_control_ratios() -> None:
    """``RATIO_MEASUREMENT_TYPES`` and ``ABSOLUTE_MEASUREMENT_TYPES`` are disjoint, and
    no difference-scaled type is in either: that is what keeps each relief narrow.
    The two ratios divide by the run's wild type (``relative_growth_rate``) or by the
    same strain on the control plate (``condition_growth_ratio``, Peter 2018).
    """
    assert RATIO_MEASUREMENT_TYPES == frozenset(
        {MeasurementType.relative_growth_rate, MeasurementType.condition_growth_ratio}
    )
    assert RATIO_REFERENCE_VALUE == 1.0
    assert not RATIO_MEASUREMENT_TYPES & ABSOLUTE_MEASUREMENT_TYPES
    for member in (
        MeasurementType.log2_ratio,
        MeasurementType.z_score,
        MeasurementType.differential_fitness,
        MeasurementType.control_regression_residual,
    ):
        assert member not in RATIO_MEASUREMENT_TYPES
        assert member not in ABSOLUTE_MEASUREMENT_TYPES


# --- begin lane X: a role-level medium omission, and the phase a culture is HELD in - #
def test_condition_signature_separates_a_nitrogen_free_medium_from_its_control() -> (
    None
):
    """Galardini 2019's starvation arm and its own control were ONE condition.

    Both columns are ``condition = standard`` in one screen, and the loader stored both
    media as the bare name ``SD`` with an empty component list, because it truncated the
    released token at '+' and the nitrogen-free statement rode in the discarded half.
    Those 4,837 record pairs were the whole residual ``expected_duplicated_pairs``
    allowance for ``yeastphenome``, so an instruction to "aggregate the declared
    duplicates" would have destroyed the starvation arm -- the aerobicity failure mode
    of lane W, one level down. ``Media.dropout_roles`` is the typed statement, and
    ``MEDIA_OPTIONAL_IDENTITY_FIELDS`` is what makes this signature read it.
    """

    def experiment(roles: list[str]) -> dict[str, Any]:
        return {
            "environment": {
                "perturbations": [],
                "temperature": None,
                "media": {
                    "name": "SD + His + Leu + Lys + Ura",
                    "state": "solid",
                    "is_synthetic": True,
                    "base_medium": "SD",
                    "components": [],
                    "dropouts": [],
                    "dropout_roles": roles,
                },
                "aerobicity": "aerobic",
            },
            "phenotype": {},
        }

    assert _condition_signature(experiment([])) != _condition_signature(
        experiment(["nitrogen_source"])
    )
    assert _condition_signature(experiment(["carbon_source"])) != _condition_signature(
        experiment(["nitrogen_source"])
    )
    assert _condition_signature(experiment([])) == _condition_signature(experiment([]))


def test_condition_signature_separates_a_held_growth_phase_from_its_control() -> None:
    """A culture HELD in stationary phase is not the condition its control is.

    ``Environment.growth_phase`` was in no identity projection at all, served or
    verifying (lane W's finding 2), so two records differing only in the phase they were
    held in projected to one environment identity and one condition signature.
    """

    def experiment(phase: str | None) -> dict[str, Any]:
        environment: dict[str, Any] = {
            "perturbations": [],
            "temperature": {"value": 37.0, "unit": "celsius"},
            "media": {"name": "M9", "state": "liquid", "components": []},
            "duration_hours": 24.0,
        }
        if phase is not None:
            environment["growth_phase"] = phase
        return {"environment": environment, "phenotype": {}}

    signatures = {
        _condition_signature(experiment(phase))
        for phase in (None, "exponential", "stationary")
    }
    assert len(signatures) == 3


# --- end lane X -------------------------------------------------------------------- #
