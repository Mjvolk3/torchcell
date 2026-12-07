# torchcell/datasets/scerevisiae/sharifpoor2012_suppression
# [[torchcell.datasets.scerevisiae.sharifpoor2012_suppression]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/sharifpoor2012_suppression
# Test file: tests/torchcell/datasets/scerevisiae/test_sharifpoor2012_suppression.py
"""Sharifpoor 2012 Table S9: suppression of cell wall stress sensitivity of bck1/slt2.

Table S9 of the supplementary workbook (``si/si3.xlsx``, the one raw file of
:mod:`torchcell.datasets.scerevisiae.sharifpoor2012`) tests ten genes from the
BCK1-SLT2 counteracting and balancing co-regulation motifs: each gene's deletion was
combined with a ``bck1Δ`` and with a ``slt2Δ`` deletion, and the double mutant was spotted
on YEPD with caffeine and with calcofluor white (CFW). Every cell of the 10 x 4 grid is
``Yes`` ("Gene delete suppresses the cell wall stress sensitivity of kinase mutant") or
``No`` ("no suppression observed"), so the table releases 40 calls and every call is a
record of ``SyntheticRescueExperiment``: the gene deletion rescues (or does not rescue)
the kinase deletion's sensitivity in that environment.

* Identity: the sheet prints the gene as ``Cho2``, ``Ymr074c`` and the kinase as
  ``Slt2``, ``Bck1``; both are stored verbatim as ``ReleasedIdentifierPerturbation``
  with ``released_kind=deletion``, nothing looked up. The paper's Methods state how the
  double mutants were built (NatR kinase deletion crossed to the KanR deletion
  collection strain, tetrads dissected), which gives each side its cassette and
  collection.
* Environment: the Methods' YEPD (its own recipe in the strain-construction paragraph;
  agar from the supplement's YEPD recipe) with 10 mM caffeine, or with "64μg calcofluor
  white", which the PDF page prints with no volume (checked on PDF page 25, printed page
  24): the CFW dose is a fixed basis with a typed gap. Four days, temperature unstated.
* Not records: the motif columns beside the grid (motif type, the three motif genes and
  the interaction rule, 11 rows, one of them on the kinase header row) list motif membership derived from Tables S3 and S7,
  and the summary block restates the grid's counts.
"""

from __future__ import annotations

import os
import os.path as osp
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from torchcell.data import Organism, post_process, verify_raw_files
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import YPD
from torchcell.datamodels.schema import (
    ComponentDefinition,
    Concentration,
    ConcentrationUnit,
    DoseBasis,
    Environment,
    Experiment,
    ExperimentReference,
    Genotype,
    Media,
    MediaComponent,
    MediaComponentRole,
    Publication,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SmallMoleculePerturbation,
    SyntheticRescueExperiment,
    SyntheticRescueExperimentReference,
    SyntheticRescuePhenotype,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.datasets.scerevisiae.sharifpoor2012 import (
    _PAPER,
    XLSX_NAME,
    XLSX_SHA256,
    ReleaseAccounting,
    _genome_reference,
    _publication,
    _Row,
    _Sharifpoor2012Base,
    _sheet,
    _si,
    _sv,
    _text,
    _xlsx,
)
from torchcell.verification.report import Level, LevelResult, Provenance
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

__all__ = [
    "CITATION_KEY",
    "XLSX_NAME",
    "XLSX_SHA256",
    "SuppressionCall",
    "SynthRescueSharifpoor2012Dataset",
    "read_suppression",
    "verify_build",
]

CITATION_KEY = "sharifpoorFunctionalWiringYeast2012"
SHEET_SUPPRESSION = "Table S9-CWI motifs"
#: The two header rows of the grid: stressor over kinase, as the sheet prints them.
SUPPRESSION_HEADER: tuple[Any, ...] = ("XXX  gene", "Caffiene", None, "CFW", None)
SUPPRESSION_KINASES: tuple[Any, ...] = (None, "Slt2", "Bck1", "Slt2", "Bck1")
#: The legend row that closes the grid, and its "No" companion.
YES_LEGEND = (
    "Yes: Gene delete suppresses the cell wall stress sensitivity of kinase mutant"
)
NO_LEGEND = "No: no suppression observed"
CALLS: dict[str, bool] = {"Yes": True, "No": False}
Stressor = Literal["Caffiene", "CFW"]

HELD_OUT_MOTIF_RULE = (
    "the motif columns beside the grid (Motif Type, the three motif genes and the "
    "interaction rule) list motif membership derived from Tables S3 and S7, not a "
    "measurement; the summary block below the grid restates the grid's counts"
)
DUPLICATE_RULE = "every released cell is stored once; nothing is collapsed"

SOURCED_VALUES: dict[str, SourcedValue] = {
    "construction": _sv(
        "NatR kinase deletion x KanR deletion collection strain, tetrads dissected",
        "Kinase-gene double deletion strains were constructed by crossing $NAT^{R}$ "
        "kinase deletion mutants (see above and Table S1,S2) to the kinase deletion "
        "strains from the yeast deletion collection (Giaever et al., 2002) $(KAN^{R}$ "
        "gene deletion strains) and dissecting tetrads.",
    ),
    "stressors": _sv(
        "10 mM caffeine or 64 ug calcofluor white in YEPD, 4 days",
        "To test strain sensitivity to cell wall stressors, we included 10mM caffeine "
        "or 64μg calcofluor white in YEPD plates and grew cells for 4 days.",
        note="the PDF page prints '64μg' with no volume, so the CFW dose is not a "
        "concentration",
    ),
    "yepd": _sv(
        "1% yeast extract, 2% peptone, 0.004% tryptophan, 0.004% adenine, 2% glucose",
        "YEPD media (1% Yeast Extract, 2% Bactopeptone, 0.004% Tryptophan, 0.004% "
        "Adenine, 2% Glucose)",
        note="the Methods' own YEPD definition; the supplement's YEPD recipe (120 mg "
        "adenine and 50 ml of 50% sugar stock per liter) differs in adenine and sugar",
    ),
    "yepd_agar": _si(
        "20 g/L bacto agar",
        "**1) YEPD media (for 1L, 25 plates):** 120mg adenine, 10g yeast extract, 20g "
        "peptone, 20g bacto agar, 950ml distilled water",
        note="the Methods' YEPD sentence states no agar; the plates carry the "
        "supplement's 20 g bacto agar",
    ),
    "calls": _xlsx(
        "Yes / No",
        YES_LEGEND,
        SHEET_SUPPRESSION,
        note=f"and {NO_LEGEND!r}; every grid cell is one of the two",
    ),
}

_KINASE_COLLECTION = "kinaseΔ::NAT^R query strains (Table S1, S2)"
_GENE_COLLECTION = "yeast deletion collection (Giaever et al., 2002)"

_TEMPERATURE_GAP = ProvenanceGap(
    field="temperature",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_PAPER,
    note="the cell wall stress plates are described with their 4 days of growth and no "
    "temperature; the 30 C of the preceding sentence is the galactose plates'",
)


class SuppressionCall(_Row):
    """One cell of the Table S9 grid: a gene deletion in a kinase deletion, one drug."""

    gene: str
    kinase: str
    stressor: Stressor
    call: str


def read_suppression(path: str | Path) -> list[SuppressionCall]:
    """Every grid cell of Table S9, row by row, in sheet column order.

    The grid runs from the row under the kinase header to the ``Yes:`` legend row; a
    row there whose gene cell is not text or whose four cells are not each ``Yes`` or
    ``No`` raises.
    """
    rows = _sheet(path, SHEET_SUPPRESSION)
    width = len(SUPPRESSION_HEADER)
    at = [i for i, row in enumerate(rows) if tuple(row[:width]) == SUPPRESSION_HEADER]
    if len(at) != 1:
        raise ValueError(
            f"expected one header row {SUPPRESSION_HEADER}, found {len(at)}"
        )
    if tuple(rows[at[0] + 1][:width]) != SUPPRESSION_KINASES:
        raise ValueError(f"row {at[0] + 2}: expected kinases {SUPPRESSION_KINASES}")
    end = [i for i, row in enumerate(rows) if row[0] == YES_LEGEND]
    if len(end) != 1 or end[0] <= at[0] + 1:
        raise ValueError(f"expected one legend row {YES_LEGEND!r} under the grid")
    stressors: tuple[Stressor, ...] = ("Caffiene", "Caffiene", "CFW", "CFW")
    out: list[SuppressionCall] = []
    for i in range(at[0] + 2, end[0]):
        row_index = i + 1
        if all(cell in (None, "") for cell in rows[i][:width]):
            continue
        gene = _text(rows[i][0], "XXX gene", row_index)
        for column in range(1, width):
            cell = rows[i][column]
            if cell not in CALLS:
                raise ValueError(f"row {row_index}: call is not Yes or No: {cell!r}")
            out.append(
                SuppressionCall(
                    row_index=row_index,
                    gene=gene,
                    kinase=SUPPRESSION_KINASES[column],
                    stressor=stressors[column - 1],
                    call=cell,
                )
            )
    return out


def read_motif_rows(path: str | Path) -> list[dict[str, Any]]:
    """The motif block beside the grid (columns F to J), as the sheet prints it."""
    rows = _sheet(path, SHEET_SUPPRESSION)
    width = len(SUPPRESSION_HEADER)
    at = next(
        i for i, row in enumerate(rows) if tuple(row[:width]) == SUPPRESSION_HEADER
    )
    end = next(i for i, row in enumerate(rows) if row[0] == YES_LEGEND)
    return [
        {"row_index": i + 1, "cells": list(rows[i][5:10])}
        for i in range(at + 1, end)
        if rows[i][5] not in (None, "")
    ]


def released_deletion(
    name: str, cassette: str, collection: str
) -> ReleasedIdentifierPerturbation:
    """A deletion of the gene the sheet names, stored by that name verbatim."""
    return ReleasedIdentifierPerturbation(
        systematic_gene_name=name,
        gene_namespace="scerevisiae_s288c_sgd_systematic",
        perturbed_gene_name=name,
        identifier_kind="gene name as Table S9 prints it",
        released_kind=ReleasedKind.deletion,
        cassette=cassette,
        collection=collection,
    )


def _component(
    name: str, role: MediaComponentRole, percent: float, sv: SourcedValue
) -> MediaComponent:
    return MediaComponent(
        compound=resolved_compound(name),
        role=role,
        concentration=Concentration(value=percent, unit=ConcentrationUnit.percent_w_v),
        definition=ComponentDefinition.defined,
        provenance=[sv],
    )


SUPPRESSION_MEDIA: Media = Media(
    name="YEPD (Sharifpoor 2012 Methods), solid",
    state="solid",
    is_synthetic=False,
    base_medium="YPD",
    components=[
        *YPD.components,
        _component(
            "L-tryptophan", MediaComponentRole.amino_acid, 0.004, SOURCED_VALUES["yepd"]
        ),
        _component(
            "adenine", MediaComponentRole.nucleobase, 0.004, SOURCED_VALUES["yepd"]
        ),
        _component(
            "agar", MediaComponentRole.gelling_agent, 2.0, SOURCED_VALUES["yepd_agar"]
        ),
    ],
    provenance=[SOURCED_VALUES["yepd"], SOURCED_VALUES["stressors"]],
)
"""The cell wall stress plates' base: the Methods' YEPD, on agar."""


def stressor(name: Stressor) -> SmallMoleculePerturbation:
    """The drug of a grid column: 10 mM caffeine, or CFW at a fixed, unstated dose.

    The Methods print "64μg calcofluor white in YEPD plates" with no volume (the PDF
    page prints the same), so CFW carries ``DoseBasis.fixed`` and no value, the
    schema's form for a dose that was set but is not released as a concentration
    (Lamoureux 2023 precedent); the verbatim sentence is ``SOURCED_VALUES["stressors"]``
    in ``preprocess/sourced_values.json``.
    """
    if name == "Caffiene":
        return SmallMoleculePerturbation(
            compound=resolved_compound("caffeine"),
            concentration=Concentration(value=10.0, unit=ConcentrationUnit.millimolar),
        )
    return SmallMoleculePerturbation(
        compound=resolved_compound("calcofluor white"),
        concentration=Concentration(basis=DoseBasis.fixed),
    )


def environment(name: Stressor) -> Environment:
    """YEPD plus the column's drug, four days, temperature a typed gap."""
    return Environment(
        media=SUPPRESSION_MEDIA.model_copy(),
        temperature=None,
        perturbations=[stressor(name)],
        duration_hours=96.0,
        provenance_gaps=[_TEMPERATURE_GAP],
    )


@register_dataset
class SynthRescueSharifpoor2012Dataset(_Sharifpoor2012Base):
    """Table S9: does a gene deletion rescue bck1Δ/slt2Δ on caffeine or CFW (40 calls)."""

    organism = Organism.scerevisiae

    def __init__(
        self, root: str = "data/torchcell/synth_rescue_sharifpoor2012", **kwargs: Any
    ) -> None:
        """Initialize the suppression store."""
        super().__init__(root, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return SyntheticRescueExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return SyntheticRescueExperimentReference

    def _rescue_record(
        self, call: SuppressionCall
    ) -> tuple[
        SyntheticRescueExperiment, SyntheticRescueExperimentReference, Publication
    ]:
        env = environment(call.stressor)
        experiment = SyntheticRescueExperiment(
            dataset_name=self.name,
            genotype=Genotype(
                perturbations=[
                    released_deletion(call.kinase, "NAT^R", _KINASE_COLLECTION),
                    released_deletion(call.gene, "KAN^R", _GENE_COLLECTION),
                ]
            ),
            environment=env,
            phenotype=SyntheticRescuePhenotype(
                is_synthetic_rescue=CALLS[call.call],
                synthetic_rescue_statistic_score=None,
            ),
        )
        reference = SyntheticRescueExperimentReference(
            dataset_name=self.name,
            genome_reference=_genome_reference(),
            environment_reference=env.model_copy(),
            phenotype_reference=SyntheticRescuePhenotype(
                is_synthetic_rescue=False, synthetic_rescue_statistic_score=None
            ),
        )
        return experiment, reference, _publication()

    @post_process
    def process(self) -> None:
        """Verify the workbook pin, then store every Table S9 grid cell as a record."""
        verify_raw_files(self.raw_dir, {XLSX_NAME: XLSX_SHA256})
        path = osp.join(self.raw_dir, XLSX_NAME)
        calls = read_suppression(path)
        motifs = read_motif_rows(path)
        records = [self._rescue_record(call) for call in calls]
        self._write_store(records)
        repeats = Counter((c.gene, c.kinase, c.stressor) for c in calls)
        self._write_ledgers(
            ReleaseAccounting(
                dataset_name=self.name,
                sheet=SHEET_SUPPRESSION,
                workbook_sha256=XLSX_SHA256,
                n_released_rows=len(calls),
                n_stored=len(records),
                n_held_out=0,
                held_out_rule=None,
                held_out_rows=[],
                n_pairs_on_more_than_one_row=sum(1 for n in repeats.values() if n > 1),
                n_rows_beyond_first_of_pair=sum(
                    n - 1 for n in repeats.values() if n > 1
                ),
                duplicate_rule=DUPLICATE_RULE,
                n_related_rows_not_stored=len(motifs),
                related_rows_rule=HELD_OUT_MOTIF_RULE,
                related_rows=motifs,
            ),
            ("row_index", "gene", "kinase", "stressor", "call"),
            [(c.row_index, c.gene, c.kinase, c.stressor, c.call) for c in calls],
            SOURCED_VALUES,
        )


def _result(
    name: str, level: Level, ok: bool, message: str, **details: Any
) -> LevelResult:
    return LevelResult(
        level=level, name=name, passed=ok, message=message, details=details
    )


def verify_records(
    records: Sequence[dict[str, Any]], calls: Sequence[SuppressionCall]
) -> list[LevelResult]:
    """L0-L3 rules of the suppression store against the released grid, in key order."""
    from pydantic import ValidationError

    l0_failures: list[int] = []
    for i, record in enumerate(records):
        try:
            SyntheticRescueExperiment.model_validate(record["experiment"])
            SyntheticRescueExperimentReference.model_validate(record["reference"])
        except ValidationError:
            l0_failures.append(i)
    stored = [
        (
            tuple(
                sorted(
                    p["systematic_gene_name"]
                    for p in r["experiment"]["genotype"]["perturbations"]
                )
            ),
            r["experiment"]["environment"]["perturbations"][0]["compound"]["name"],
            r["experiment"]["phenotype"]["is_synthetic_rescue"],
        )
        for r in records
    ]
    drug = {"Caffiene": "caffeine", "CFW": "calcofluor white"}
    released = [
        (tuple(sorted((c.kinase, c.gene))), drug[c.stressor], CALLS[c.call])
        for c in calls
    ]
    references = [
        r["reference"]["phenotype_reference"]["is_synthetic_rescue"] for r in records
    ]
    return [
        _result(
            "structural",
            Level.L0,
            not l0_failures,
            f"{len(records) - len(l0_failures)} of {len(records)} records validate",
            failures=l0_failures[:10],
        ),
        _result(
            "count",
            Level.L1,
            len(records) == len(calls),
            f"{len(records)} records, {len(calls)} released grid cells",
        ),
        _result(
            "released_cells",
            Level.L2,
            Counter(stored) == Counter(released),
            "the stored (kinase, gene, drug, call) multiset is the released grid's",
            n_stored_not_released=sum((Counter(stored) - Counter(released)).values()),
            n_released_not_stored=sum((Counter(released) - Counter(stored)).values()),
        ),
        _result(
            "reference_negative",
            Level.L3,
            not any(references),
            "every reference phenotype is no rescue",
            n_true=sum(references),
        ),
    ]


def verify_build(dataset_root: str, data_root: str | None = None) -> Any:
    """L0-L3 report for a built store, plus the audit of every text quote."""
    from dotenv import load_dotenv

    from torchcell.verification import runners
    from torchcell.verification.report import VerificationReport

    load_dotenv()
    root = data_root or os.environ["DATA_ROOT"]
    if osp.basename(osp.normpath(dataset_root)) != "synth_rescue_sharifpoor2012":
        raise ValueError(f"{dataset_root} is not the Table S9 store")
    records = runners.load_records(dataset_root)
    calls = read_suppression(osp.join(dataset_root, "raw", XLSX_NAME))
    report = VerificationReport(
        dataset_name="SynthRescueSharifpoor2012Dataset",
        provenance=Provenance(
            source_uri=f"si/{XLSX_NAME}",
            citation_key=_PAPER.citation_key,
            sha256=XLSX_SHA256,
        ),
    )
    for result in verify_records(records, calls):
        report.add(result)
    text_quotes = [
        sv
        for sv in SOURCED_VALUES.values()
        if not sv.provenance.source_uri.endswith("xlsx")
    ]
    for result in runners._audit_quotes(text_quotes, root):
        report.add(result)
    return report
