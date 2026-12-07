# torchcell/verification/segregant_multiomics
# [[torchcell.verification.segregant_multiomics]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/segregant_multiomics
# Test file: tests/torchcell/verification/test_segregant_multiomics.py
"""L0-L4 verifier for per-culture multi-omics trait matrices of segregants (Grossbach 2022).

One record is one culture of one trait sheet: a ``SegregantGenotype`` (the strain's
haplotype mosaic) and one of four leaves (normalized log2 RNA-seq, protein abundance,
phosphopeptide abundance, a molecular-trait residual). No other family reads a
segregant genotype beside a gene-keyed (or peptide-keyed) value map, so this module is
one streaming pass over the records plus an independent re-read of the released
workbooks with pandas (the loader reads them with openpyxl):

- L0 ``structural``: every record carries the experiment type the sheet's layer
  stores and validates as the class that type names (a record that does not validate
  raises; each strain's genotype is validated once and reused).
- L1 ``count`` (records equal the sheet's cultures minus the held-out ones);
  ``culture_uniqueness`` (one record per culture, none outside the sheet);
  ``held_out_partition`` (the cultures not stored are exactly those whose strain has no
  ``fullGenotype`` column); ``ledger_balance`` (the build's ``ledger.json`` equals the
  counts recomputed from the release); plus the shared rules of
  :mod:`torchcell.verification.common` (gap census, compound identity, media
  membership, uncertainty sanity).
- L2 ``value_fidelity``: every stored number equals its released cell exactly, every
  released ``NA`` is a per-key gap on the value field, and nothing else is stored;
  ``trait_identity``: the trait descriptors (phosphopeptide proteins, residual trait
  proteins) equal the release's id columns; ``mosaic_round_trip``: every strain's
  blocks re-expand to its released ``fullGenotype`` column at its called markers, and
  the record's strain is the metadata's strain for its culture.
- L3 ``reference_mean`` (the reference is the per-trait mean over the BY4716 cultures,
  with the protein leaf's replicate counts); ``measurement_typed`` (the loader's
  normalization chain, regression layers and procedure on every record);
  ``parent_orientation`` (BY4716 is parent 1 at every call, RM11-1a parent 2);
  ``sourced_values`` (every ``paper.md`` quote still in its pinned source, every
  ``Description`` quote still in its pinned workbook).
- L4 ``parents_pinned`` (both parents' refs equal the genomes-tier refs) and
  ``gene_containment_sgd`` (released gene or protein ids in the S288C R64 gene set);
  both are genome-reference findings that report and never gate.
"""

from __future__ import annotations

import json
import math
import os.path as osp
import statistics
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd

from torchcell.datasets.scerevisiae import grossbach2022 as g
from torchcell.datasets.scerevisiae.bloom2019 import PARENT_PETER_ID, ParentAssemblyRefs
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

#: The experiment type each sheet's records carry.
EXPERIMENT_TYPE: dict[g.SheetLayer, str] = {
    g.SheetLayer.transcript: "segregant_rnaseq_log_expression",
    g.SheetLayer.protein: "segregant_protein_abundance",
    g.SheetLayer.phosphopeptide: "segregant_phosphopeptide_abundance",
    g.SheetLayer.protein_residual: "segregant_molecular_trait_residual",
    g.SheetLayer.phospho_residual: "segregant_molecular_trait_residual",
}
#: The phenotype field holding the released numbers, per sheet.
VALUE_FIELD: dict[g.SheetLayer, str] = {
    g.SheetLayer.transcript: "expression_log2",
    g.SheetLayer.protein: "protein_abundance",
    g.SheetLayer.phosphopeptide: "phosphopeptide_abundance",
    g.SheetLayer.protein_residual: "residual",
    g.SheetLayer.phospho_residual: "residual",
}
#: Floor on the share of a sheet's released gene (or protein) ids that are S288C R64
#: systematic names. Measured 2026-11-30: 5,429/5,429 transcriptome, 1,857/1,857
#: protein residuals, 1,861/1,862 proteome (R0040C, a 2-micron plasmid ORF, is not in
#: the R64 ORF FASTA), 402/402 phosphoresidual and 988/988 phosphopeptide proteins.
MIN_SGD_CONTAINMENT = 0.999
#: Tolerance on a recomputed reference mean (the same values summed in the same order
#: reproduce it bit for bit; the tolerance only absorbs a different summation order).
REFERENCE_REL_TOL = 1e-12


def _result(
    level: Level, name: str, passed: bool, message: str, **details: Any
) -> LevelResult:
    return LevelResult(
        level=level, name=name, passed=passed, message=message, details=details
    )


class ReleasedSheet:
    """One trait sheet as pandas reads it: ids, proteins, and one column per culture.

    ``cells[culture][i]`` is trait ``i``'s released number, or NaN for a released
    ``NA``; ``proteins`` is the ``protein`` column of the peptide-keyed sheets and the
    trait ids themselves for the gene-keyed ones.
    """

    def __init__(self, path: str | Path, layer: g.SheetLayer) -> None:
        """Read the sheet; refuse a cell that is neither a number nor ``NA``."""
        spec = g.SHEETS[layer]
        frame = pd.read_excel(
            path, sheet_name=spec.sheet, keep_default_na=False, na_values=[g.NA_TOKEN]
        )
        n_id = len(spec.id_columns)
        if tuple(frame.columns[:n_id]) != spec.id_columns:
            raise ValueError(f"{spec.sheet}: id columns {list(frame.columns[:n_id])}")
        self.sheet = spec.sheet
        self.traits: list[str] = [str(t) for t in frame[spec.id_columns[0]]]
        self.proteins: list[str] = (
            [str(p) for p in frame["protein"]] if n_id == 2 else list(self.traits)
        )
        self.cultures: list[str] = [str(c) for c in frame.columns[n_id:]]
        self.cells: dict[str, list[float]] = {}
        for culture in self.cultures:
            column = frame[culture]
            if not pd.api.types.is_float_dtype(column) and not (
                pd.api.types.is_integer_dtype(column)
            ):
                raise ValueError(f"{spec.sheet}/{culture}: a cell is not a number")
            self.cells[culture] = [float(v) for v in column]

    def n_na(self, culture: str) -> int:
        """Released ``NA`` cells of one culture."""
        return sum(math.isnan(v) for v in self.cells[culture])


class ReleasedGenotypes:
    """``fullGenotype`` as pandas reads it: coordinates and each strain's calls."""

    def __init__(self, path: str | Path) -> None:
        """Read the sheet; a call is 0, 1 or ``NA``."""
        frame = pd.read_excel(
            path,
            sheet_name="fullGenotype",
            keep_default_na=False,
            na_values=[g.NA_TOKEN],
        )
        if tuple(frame.columns[:4]) != g.GENOTYPE_ID_COLUMNS:
            raise ValueError(f"fullGenotype header starts {list(frame.columns[:4])}")
        self.chromosomes: list[str] = [str(c) for c in frame["CHROM"]]
        self.positions: list[int] = [int(p) for p in frame["POS"]]
        self.strains: list[str] = [str(s) for s in frame.columns[4:]]
        self.calls: dict[str, list[float]] = {
            strain: [float(v) for v in frame[strain]] for strain in self.strains
        }

    def called(self, strain: str) -> tuple[list[str], list[int], list[int]]:
        """The strain's called markers in file order: chromosomes, positions, calls."""
        keep = [i for i, v in enumerate(self.calls[strain]) if not math.isnan(v)]
        return (
            [self.chromosomes[i] for i in keep],
            [self.positions[i] for i in keep],
            [int(self.calls[strain][i]) for i in keep],
        )


def read_culture_strains(path: str | Path) -> dict[str, str]:
    """The metadata's ``culture`` -> ``strain``, read with pandas."""
    frame = pd.read_excel(path, sheet_name="metadata", keep_default_na=False)
    return {
        str(c): str(s) for c, s in zip(frame["culture"], frame["strain"], strict=True)
    }


def blocks_reproduce(
    blocks: Sequence[dict[str, Any]],
    chromosomes: Sequence[str],
    positions: Sequence[int],
    calls: Sequence[int],
) -> bool:
    """True when the blocks re-expand to ``calls`` at exactly these called markers."""
    i = 0
    for block in blocks:
        end = i + int(block["n_markers"])
        if (
            end > len(calls)
            or chromosomes[i] != block["chromosome"]
            or chromosomes[end - 1] != block["chromosome"]
            or positions[i] != block["start"]
            or positions[end - 1] != block["end"]
            or any(c != int(block["parent"]) - 1 for c in calls[i:end])
        ):
            return False
        i = end
    return i == len(calls)


def _gap_keys(phenotype: dict[str, Any], field: str) -> set[str]:
    return {
        key
        for gap in phenotype["provenance_gaps"]
        if gap["field"] == field
        for key in (gap["keys"] or [])
    }


def verify_segregant_multiomics_streaming(
    records: Iterable[Record],
    *,
    layer: g.SheetLayer,
    dataset_name: str,
    provenance: Provenance,
    raw_dir: str | Path,
    preprocess_dir: str | Path,
    library_root: str | Path | None,
    raw_root: str | Path | None,
    parent_refs: ParentAssemblyRefs | None,
    sgd_genes: set[str] | None,
) -> VerificationReport:
    """Single-pass L0-L4 gate for one Grossbach 2022 sheet (see the module docstring).

    ``raw_dir`` is the store's ``raw/`` (the three workbooks), ``preprocess_dir`` its
    ``preprocess/`` (the ledger). ``library_root`` and ``raw_root`` are the roots the
    quotes are audited against, ``parent_refs`` the genomes-tier refs and ``sgd_genes``
    the S288C gene set; ``None`` skips the rule that needs it (a synthetic release has
    no mirror, tier or genome).
    """
    from torchcell.datamodels.schema import EXPERIMENT_TYPE_MAP, SegregantGenotype

    spec = g.SHEETS[layer]
    experiment_type = EXPERIMENT_TYPE[layer]
    experiment_class: type[Any] = EXPERIMENT_TYPE_MAP[experiment_type]
    field = VALUE_FIELD[layer]
    sheet = ReleasedSheet(osp.join(raw_dir, g.TRAITS_FILE), layer)
    culture_strain = read_culture_strains(osp.join(raw_dir, g.METADATA_FILE))
    genotypes = ReleasedGenotypes(osp.join(raw_dir, g.GENOTYPE_FILE))
    trait_index = {t: i for i, t in enumerate(sheet.traits)}

    n_records = 0
    l0_failures: list[dict[str, Any]] = []
    validated_genotypes: dict[str, SegregantGenotype] = {}
    culture_counts: Counter[str] = Counter()
    value_mismatch: list[dict[str, Any]] = []
    n_value_mismatch = 0
    n_values = 0
    n_gaps = 0
    identity_failures: list[str] = []
    mosaic_failures: list[str] = []
    strain_failures: list[str] = []
    typed_failures: Counter[str] = Counter()
    parent_blocks: dict[str, set[int]] = {}
    parent_refs_seen: dict[str, dict[str, Any]] = {}
    reference: dict[str, Any] | None = None
    shared = SharedRecordRules()

    for rec in records:
        n_records += 1
        shared.add(rec)
        exp = rec["experiment"]
        genotype = exp["genotype"]
        strain = str(genotype["segregant_id"])
        if exp["experiment_type"] != experiment_type:
            l0_failures.append(
                {"record": n_records, "error": f"type {exp['experiment_type']!r}"}
            )
        else:
            if strain not in validated_genotypes:
                validated_genotypes[strain] = SegregantGenotype.model_validate(genotype)
            experiment_class.model_validate(
                {**exp, "genotype": validated_genotypes[strain]}
            )
        phenotype = exp["phenotype"]
        culture = str(phenotype["replicate_id"])
        culture_counts[culture] += 1
        if reference is None:
            reference = rec["reference"]["phenotype_reference"]
        if culture_strain.get(culture) != strain:
            strain_failures.append(
                f"{culture}: {strain} vs {culture_strain.get(culture)}"
            )
        if culture not in sheet.cells:
            continue

        # ---- values -----------------------------------------------------------
        stored: dict[str, float] = phenotype[field]
        gapped = _gap_keys(phenotype, field)
        released = sheet.cells[culture]
        na_keys = {
            t for t, v in zip(sheet.traits, released, strict=True) if math.isnan(v)
        }
        unknown = sorted(set(stored) - set(trait_index))
        bad = [
            t
            for t, v in stored.items()
            if t in trait_index and float(v) != released[trait_index[t]]
        ]
        missing = sorted(set(sheet.traits) - set(stored) - na_keys)
        if unknown or bad or missing or gapped != na_keys:
            n_value_mismatch += 1
            if len(value_mismatch) < 20:
                value_mismatch.append(
                    {
                        "culture": culture,
                        "unknown": unknown[:5],
                        "differ": bad[:5],
                        "missing": missing[:5],
                        "gap_not_na": sorted(gapped - na_keys)[:5],
                        "na_not_gap": sorted(na_keys - gapped)[:5],
                    }
                )
        n_values += len(stored)
        n_gaps += len(gapped)

        # ---- trait descriptors and measurement type -----------------------------
        if layer is g.SheetLayer.phosphopeptide:
            described = {
                k: p["protein"] for k, p in phenotype["phosphopeptides"].items()
            }
            if described != dict(zip(sheet.traits, sheet.proteins, strict=True)):
                identity_failures.append(culture)
        if layer in (g.SheetLayer.protein_residual, g.SheetLayer.phospho_residual):
            if phenotype["trait_protein"] != dict(
                zip(sheet.traits, sheet.proteins, strict=True)
            ):
                identity_failures.append(culture)
            response, predictor = g.LAYERS[layer]
            if (
                phenotype["response_layer"] != response.value
                or phenotype["predictor_layer"] != predictor.value
                or phenotype["regression"] != g.REGRESSION
            ):
                typed_failures[culture] += 1
        elif phenotype["measurement_type"] != g.MEASUREMENT_TYPE[layer]:
            typed_failures[culture] += 1

        # ---- genotype -----------------------------------------------------------
        if strain in parent_blocks:
            continue
        parent_blocks[strain] = {int(b["parent"]) for b in genotype["blocks"]}
        for key in ("parent_1", "parent_2"):
            parent = genotype[key]
            parent_refs_seen.setdefault(parent["name"], parent["assembly_ref"])
        if strain not in genotypes.calls:
            mosaic_failures.append(f"{strain}: no released fullGenotype column")
        elif not blocks_reproduce(genotype["blocks"], *genotypes.called(strain)):
            mosaic_failures.append(f"{strain}: blocks do not re-expand to its column")

    report = VerificationReport(dataset_name=dataset_name, provenance=provenance)
    report.add(
        _result(
            Level.L0,
            "structural",
            not l0_failures,
            f"{n_records - len(l0_failures)}/{n_records} records validate as "
            f"{experiment_class.__name__}",
            failures=l0_failures[:20],
            n_distinct_genotypes=len(validated_genotypes),
        )
    )
    report.add(
        _result(
            Level.L1,
            "count",
            n_records == spec.n_records,
            f"{n_records} records (expected {spec.n_records}: {spec.n_cultures} "
            f"cultures minus {spec.n_held_out_cultures} held out)",
            n_records=n_records,
        )
    )
    repeated = sorted(c for c, n in culture_counts.items() if n > 1)
    unreleased = sorted(set(culture_counts) - set(sheet.cultures))
    report.add(
        _result(
            Level.L1,
            "culture_uniqueness",
            not repeated and not unreleased,
            f"{len(repeated)} repeated and {len(unreleased)} unreleased cultures",
            repeated=repeated[:20],
            unreleased=unreleased[:20],
        )
    )
    not_stored = [c for c in sheet.cultures if c not in culture_counts]
    expected_held = [
        c for c in sheet.cultures if culture_strain[c] not in genotypes.calls
    ]
    report.add(
        _result(
            Level.L1,
            "held_out_partition",
            not_stored == expected_held,
            f"{len(not_stored)} cultures not stored; {len(expected_held)} have a strain "
            "with no fullGenotype column",
            not_stored=[(c, culture_strain[c]) for c in not_stored],
        )
    )
    report.add(_l1_ledger_balance(preprocess_dir, sheet, not_stored, n_values, n_gaps))
    for result in shared.results():
        report.add(result)
    report.add(
        _result(
            Level.L2,
            "value_fidelity",
            n_value_mismatch == 0,
            f"{n_records - n_value_mismatch}/{n_records} records equal their released "
            f"column exactly ({n_values} numbers, {n_gaps} NA gaps)",
            n_mismatch=n_value_mismatch,
            n_values=n_values,
            n_gaps=n_gaps,
            examples=value_mismatch,
        )
    )
    report.add(
        _result(
            Level.L2,
            "trait_identity",
            not identity_failures,
            f"{len(identity_failures)} records whose trait descriptors differ from the "
            "release's id columns",
            failures=identity_failures[:20],
        )
    )
    report.add(
        _result(
            Level.L2,
            "mosaic_round_trip",
            not mosaic_failures and not strain_failures,
            f"{len(parent_blocks) - len(mosaic_failures)}/{len(parent_blocks)} strains "
            "re-expand to their released column; "
            f"{len(strain_failures)} records whose strain is not the metadata's",
            failures=mosaic_failures[:20],
            strain_failures=strain_failures[:20],
        )
    )
    report.add(_l3_reference_mean(layer, sheet, culture_strain, reference))
    report.add(
        _result(
            Level.L3,
            "measurement_typed",
            not typed_failures,
            f"{len(typed_failures)} records off the sheet's measurement type or "
            "regression",
            failures=dict(typed_failures),
        )
    )
    orientation = {
        g.BY_PARENT: parent_blocks.get(g.BY_PARENT),
        g.RM_PARENT: parent_blocks.get(g.RM_PARENT),
    }
    report.add(
        _result(
            Level.L3,
            "parent_orientation",
            orientation == {g.BY_PARENT: {1}, g.RM_PARENT: {2}},
            f"parent blocks per parent strain {orientation}",
        )
    )
    if library_root is not None and raw_root is not None:
        report.add(_l3_sourced_values(library_root, raw_root))
    if parent_refs is not None:
        report.add(_l4_parents_pinned(parent_refs_seen, parent_refs))
    if sgd_genes is not None:
        ids = set(sheet.proteins)
        contained = len(ids & sgd_genes)
        share = contained / len(ids)
        report.add(
            _result(
                Level.L4,
                "gene_containment_sgd",
                share >= MIN_SGD_CONTAINMENT,
                f"{contained}/{len(ids)} released gene or protein ids are S288C R64 "
                f"systematic names ({share:.4f}; floor {MIN_SGD_CONTAINMENT})",
                outside=sorted(ids - sgd_genes)[:20],
            )
        )
    return report


def _l1_ledger_balance(
    preprocess_dir: str | Path,
    sheet: ReleasedSheet,
    not_stored: list[str],
    n_values: int,
    n_gaps: int,
) -> LevelResult:
    """The build's ledger equals the counts recomputed from the release and records."""
    with open(osp.join(preprocess_dir, "ledger.json")) as handle:
        ledger = json.load(handle)
    cells = len(sheet.traits) * len(sheet.cultures)
    held_na = sum(sheet.n_na(c) for c in not_stored)
    held_measured = len(not_stored) * len(sheet.traits) - held_na
    expected = {
        "released_traits": len(sheet.traits),
        "released_cultures": len(sheet.cultures),
        "released_cells": cells,
        "stored_values": n_values,
        "stored_na_gaps": n_gaps,
        "held_out_measured_cells": held_measured,
        "held_out_na_cells": held_na,
    }
    observed = {key: ledger[key] for key in expected}
    balanced = n_values + n_gaps + held_measured + held_na == cells
    return _result(
        Level.L1,
        "ledger_balance",
        observed == expected and balanced,
        f"ledger {observed}; recomputed {expected}; stored + held out = released "
        f"cells: {balanced}",
    )


def _l3_reference_mean(
    layer: g.SheetLayer,
    sheet: ReleasedSheet,
    culture_strain: dict[str, str],
    reference: dict[str, Any] | None,
) -> LevelResult:
    """The reference is the per-trait mean over the BY4716 cultures of the sheet."""
    by_cultures = [c for c in sheet.cultures if culture_strain[c] == g.BY_PARENT]
    if reference is None or not by_cultures:
        return _result(
            Level.L3,
            "reference_mean",
            False,
            f"no reference read or no BY4716 culture ({len(by_cultures)})",
        )
    field = VALUE_FIELD[layer]
    stored: dict[str, float] = reference[field]
    gapped = _gap_keys(reference, field)
    failures: list[str] = []
    for i, trait in enumerate(sheet.traits):
        present = [
            sheet.cells[c][i] for c in by_cultures if not math.isnan(sheet.cells[c][i])
        ]
        if not present:
            if trait in stored or trait not in gapped:
                failures.append(f"{trait}: no BY4716 value, yet not a gap")
            continue
        mean = statistics.fmean(present)
        value = stored.get(trait)
        if value is None or not math.isclose(
            value, mean, rel_tol=REFERENCE_REL_TOL, abs_tol=REFERENCE_REL_TOL
        ):
            failures.append(f"{trait}: {value} vs mean {mean}")
        elif layer is g.SheetLayer.protein and reference["n_replicates"].get(
            trait
        ) != len(present):
            failures.append(f"{trait}: n {reference['n_replicates'].get(trait)}")
    if reference["replicate_id"] is not None:
        failures.append(f"reference replicate_id {reference['replicate_id']!r}")
    return _result(
        Level.L3,
        "reference_mean",
        not failures,
        f"{len(sheet.traits) - len(failures)}/{len(sheet.traits)} reference traits are "
        f"the mean over the {len(by_cultures)} BY4716 cultures",
        failures=failures[:20],
        by_cultures=by_cultures,
    )


def _description_text(path: Path) -> str:
    book = openpyxl.load_workbook(path, read_only=True)
    text = " ".join(
        str(c) for row in book["Description"].iter_rows(values_only=True) for c in row
    )
    book.close()
    return text


def _audit_release_quote(sv: SourcedValue, raw_root: str | Path) -> LevelResult:
    """A ``Description`` quote: the workbook hashes to its pin and holds the quote."""
    path = Path(raw_root) / g.CITATION_KEY / sv.provenance.source_uri
    integrity = path.exists() and sha256_file(path) == sv.provenance.sha256
    present = integrity and sv.quote in _description_text(path)
    return _result(
        Level.L3,
        "release_quote",
        present,
        f"{path.name}: sha256 {'ok' if integrity else 'drift or missing'}, quote "
        f"{'present' if present else 'absent'}",
    )


def _l3_sourced_values(library_root: str | Path, raw_root: str | Path) -> LevelResult:
    """Every paper and release quote the records rest on is still in its source."""
    failures: list[str] = []
    for sv in g.sourced_values():
        audit = audit_sourced_value(sv, library_root)
        if not audit.passed:
            failures.append(f"{sv.quote[:60]!r}: {audit.message}")
    for sv in g.release_sourced_values():
        audit = _audit_release_quote(sv, raw_root)
        if not audit.passed:
            failures.append(f"{sv.quote[:60]!r}: {audit.message}")
    n = len(g.sourced_values()) + len(g.release_sourced_values())
    return _result(
        Level.L3,
        "sourced_values",
        not failures,
        f"{n - len(failures)}/{n} quotes found verbatim in their pinned sources",
        failures=failures,
    )


def _l4_parents_pinned(
    seen: dict[str, dict[str, Any]], refs: ParentAssemblyRefs
) -> LevelResult:
    """Both parents' assembly refs are the genomes-tier refs (key, path, sha256)."""
    rm_member = refs.index.get(str(PARENT_PETER_ID["RMx"]))
    expected = {
        g.BY_PARENT: (refs.s288c.key, refs.s288c.path, None, refs.s288c.sha256),
        g.RM_PARENT: (
            refs.tarball.key,
            refs.tarball.path,
            rm_member,
            refs.tarball.sha256,
        ),
    }
    observed = {
        name: (ref["key"], ref["path"], ref.get("member"), ref["sha256"])
        for name, ref in seen.items()
    }
    return _result(
        Level.L4,
        "parents_pinned",
        observed == expected,
        f"parents {sorted(observed)} pinned to "
        f"{[observed[n][0] for n in sorted(observed)]}",
        observed={k: list(v) for k, v in observed.items()},
    )
