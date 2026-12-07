# torchcell/datasets/scerevisiae/duveau2021
# [[torchcell.datasets.scerevisiae.duveau2021]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/duveau2021
# Test file: tests/torchcell/datasets/scerevisiae/test_duveau2021.py
"""Duveau 2021 trans-regulatory mutations affecting a TDH3-promoter YFP reporter.

Duveau, Vande Zande, Metzger, Diaz, Walker, Tryban, Siddiq, Yang & Wittkopp 2021
(eLife 10:e67806, doi:10.7554/eLife.67806; PMC8456550) mapped the mutations that
change expression of a ``PTDH3-YFP`` reporter in ethyl-methanesulfonate (EMS)
mutants of two S288c-derived progenitors, then rebuilt single mutations in the
progenitor ``YPW1139`` and read each strain's YFP level by flow cytometry.

Three stores, one record per measured STRAIN, all ``PromoterActivityExperiment``:

- ``PromoterActivitySingleSiteDuveau2021Dataset``: the 41 single-site mutants of
  Supplementary File 6 (``si/si11.xls``). GENOTYPE = the reporter plus the one
  mutation the row states (chromosome, position, reference and alternate allele,
  gene), a ``LocusVariantCallPerturbation`` with ``provenance="engineered"``.
- ``PromoterActivityEmsDuveau2021Dataset``: the EMS mutants of Supplementary File 2
  (``si/si7.xls``), 1,844 mutation rows over 97 strains. GENOTYPE = the reporter
  plus EVERY mutation the file lists for the strain: a ``LocusVariantCallPerturbation``
  for a row that names a focal gene (EXONIC, INTRONIC, CHECK), a
  ``SiteVariantCallPerturbation`` for an INTERGENIC row (``site_kind`` intergenic, with
  the flanking genes the row names) and for the one MULTIGENIC row (``site_kind``
  multigenic: the row names no gene at all), and a
  ``ChromosomeCopyChangeCallPerturbation`` for each of the three ANEUPLOIDY rows (a
  ``DUPLICATION`` of a whole chromosome, one extra copy as the paper states). The 16 strains whose rows read ``SANGER`` in ``SEQ.RUN`` had candidate
  genes sequenced only, so their list is what was found there, not a whole genome.
- ``PromoterActivityEmsRetestDuveau2021Dataset``: the EMS mutants re-measured beside
  the single-site mutants, the ``EMS Mutants`` columns of Supplementary File 6
  (``si/si11.xls``; the Data availability statement deposits "the quantifications of
  fluorescence in single site mutants and in the corresponding EMS mutants (Figure
  2E–G)" as one flow experiment). 41 rows name 40 EMS strains (``YPW54`` heads two
  rows that carry one identical reading), so one record per strain. GENOTYPE = the
  reporter plus the strain's full Supplementary File 2 mutation list, as in the EMS
  store; the progenitor is read from the released ``Collection`` cell. 39 of the 40
  readings differ from File 2's; ``YPW54``'s equals it to every released digit, and is
  stored because the release carries it here as this experiment's reading.

NOTHING IS HELD OUT: every released strain of both workbooks is stored. Until this
review, four EMS strains (``YPW2109``, ``YPW2197``, ``YPW2223`` with one ANEUPLOIDY row
each, ``YPW2100`` with one MULTIGENIC row) were held out because no served leaf held
those rows; the additive ``ChromosomeCopyChangeCallPerturbation`` leaf and the
``VariantSiteKind.multigenic`` member now hold them (schema-change record
``database/schema_changes/2026-12-07-chromosome-copy-change-call-and-multigenic-site.json``).

PHENOTYPE (all): ``promoter_activity`` is the released ``Median Expr.`` /
``MEDIAN.EXPR.MEAN.EMS`` cell, the strain's median YFP expression averaged over its
replicate populations and expressed relative to the unmutagenized progenitor. The
released SD among replicate populations is stored as ``sample_sd`` with the released
replicate count. The workbooks' own legends define both columns: File 2's
``MEDIAN.EXPR.SD.EMS`` is "Standard deviation of the median expression of PTDH3-YFP
observed among replicate populations." and ``MEDIAN.EXPR.N.EMS`` is "Number of replicate
populations of the EMS mutant for which PTDH3-YFP expression was quantified by flow
cytometry."; File 6's ``SD Median Expr.`` is "Standard deviation of the median
expression of PTDH3-YFP observed among replicate populations of the single site mutant." The reference is the progenitor, 1 by the construction of the ratio.

ENVIRONMENT: liquid YPD at 30 C, as the flow-cytometry Methods state.

WHAT THE RELEASE CARRIES AND IS NOT STORED (no measured strain is among it):

- Supplementary File 16 (``si/si21.xls``): 504 RAP1 and 220 GCR1 mutants with
  expression, 62 of the GCR1 mutants with competitive fitness. 701 are random
  error-prone-PCR clones with no released sequence; the 23 directed RAP1 mutants name
  an amino-acid change with no genomic coordinate. Not loaded here.
- Supplementary File 6 also releases ``CV Expr.`` (expression noise) and ``Median FSC``
  per strain, the single-site mutant's editing ``Method`` (``CRISPR 1``, ``CRISPR 2``,
  ``Perfetto delitto``) and ``P-val WT``, the EMS strain's ``Selection``, the bulk
  mapping statistics of the mutation (``Freq. Alt``, ``Signed G-value``, ``P-value of
  G-test``, ``Linked Mut.``) and the single-site versus EMS comparison (``Absolute dif.
  SS vs EMS``, ``P-val SS vs EMS``, a function of two stored readings); no field of
  ``PromoterActivityPhenotype`` or ``LocusVariantCallPerturbation`` holds any of them.
  File 2 likewise releases its bulk read counts, G-tests, ``COLLECTION``, ``MUTATION``
  (causal or neutral) and ``LINKAGE`` columns, which describe the mapping, not the
  strain's genotype or phenotype.
- File 6's ``Codon`` legend reads "Distance in base pairs between the start codon and
  the mutation in the open reading frame", but all 41 values equal File 2's
  ``AA.POSITION`` ("Distance in codons ...") for the same strain and position, so the
  cell is stored as ``codon_number``, exactly as File 2's is in the EMS stores.
- Supplementary File 11 repeats the ``Median Expr.`` of the same 41 single-site
  strains and is not a second measurement.
- Source Data 1 Figure 1B-E are fluorescence levels of 2,970 EMS lines with no released
  genotype; Figure 2-figure supplement 4 is 51 per-replicate readings of four reporters.

PROGENITOR. File 2 does not name each strain's progenitor. The Methods say six mutants
came from the Gruber 2012 collection, made in ``YPW1`` (reporter on chromosome I),
and the rest from Metzger 2016, made in ``YPW1139`` (reporter at ``ho``). Exactly six
strains carry ``MUT.RUN == "EXP0"``, and Supplementary File 6 labels five of them
``Gruber et al. 2012`` (the sixth, ``YPW102``, is absent from that file), so
``EXP0`` is read as the Gruber collection. That is a reading of two released tables
against one sentence, flagged for review, not a released column.

FREQUENCIES. File 2's ``FREQ.REF.*`` columns are allele frequencies in the two
bulk-segregant pools, a mapping statistic, not the frequency of the mutation in the
mutant clone, so ``frequency_statement`` carries a typed gap rather than a pool value.
"""

from __future__ import annotations

import json
import logging
import os
import os.path as osp
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel
from tqdm import tqdm

from torchcell.data import (
    ExperimentDataset,
    Organism,
    check_manifest_pin,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.media import YPD_LIQUID
from torchcell.datamodels.schema import (
    SGD_S288C_NAMESPACE,
    ChromosomeCopyChange,
    ChromosomeCopyChangeCallPerturbation,
    Environment,
    Experiment,
    ExperimentReference,
    GeneAdditionPerturbation,
    GenomeVariantCall,
    Genotype,
    Localization,
    LocusVariantCallPerturbation,
    PromoterActivityExperiment,
    PromoterActivityExperimentReference,
    PromoterActivityPhenotype,
    Publication,
    ReferenceGenome,
    ReporterReadout,
    SampleUnit,
    SiteVariantCallPerturbation,
    Temperature,
    UncertaintyType,
    VariantCallMode,
    VariantSiteKind,
    VariantType,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
)
from torchcell.verification.report import Provenance
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

DOI = "10.7554/eLife.67806"
CITATION_KEY = "duveauMutationalSourcesTransregulatory2021"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"

PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "ac8a9b986db9972adc4b482b8e209aab477739fff80fd36e7c0629bafa8b6688"

#: Supplementary File 6, "Mutations tested in single-site mutants" (elife-67806-supp6.xls).
SINGLE_SITE_REL = "si/si11.xls"
SINGLE_SITE_FILENAME = "si11.xls"
SINGLE_SITE_SHA256 = "84aa1806572828a268bfb533d3b4afdd4e966a98eea4a40aea02a6f0e6182e44"
#: Supplementary File 2, "List of all mutations identified by BSA-Seq or Sanger
#: sequencing in this study" (elife-67806-supp2.xls).
EMS_REL = "si/si7.xls"
EMS_FILENAME = "si7.xls"
EMS_SHA256 = "322eebdb8e775ccbdb3b08ef8687b3afa4ada42595a0c4261fa9d7620cc96bfb"

DATA_SHEET = "Data"
#: 0-based row of the column header and of the first record in each ``Data`` sheet.
SINGLE_SITE_HEADER_ROW = 2
EMS_HEADER_ROW = 3

#: The released row counts, counted from the two pinned workbooks.
SINGLE_SITE_RELEASED_ROWS = 41
EMS_RELEASED_MUTATION_ROWS = 1844
EMS_RELEASED_STRAINS = 97

NA = "NA"

SINGLE_SITE_HEADER = (
    "Method",
    "Chrom.",
    "Position",
    "Ref",
    "Alt",
    "Freq. Alt Low Bulk",
    "Freq. Alt High Bulk",
    "Signed G-value",
    "P-value of G-test",
    "Linked Mut.",
    "Type",
    "Gene",
    "Gene short",
    "ORF Length",
    "Prot. Length",
    "Codon",
    "Ref Codon",
    "Alt Codon",
    "Ref AA",
    "Alt AA",
    "Strain",
    "Method",
    "Median FSC",
    "Median Expr.",
    "CV Expr.",
    "SD Median Expr.",
    "N rep",
    "P-val WT",
    "Strain",
    "Collection",
    "Selection",
    "Median Expr.",
    "CV Expr.",
    "SD Median Expr.",
    "N rep",
    "Absolute dif. SS vs EMS",
    "P-val SS vs EMS",
)
#: 0-based columns of Supplementary File 6's two strain blocks.
SS_CODON, SS_STRAIN, SS_MEDIAN, SS_SD, SS_N = 15, 20, 23, 25, 26
RETEST_STRAIN, RETEST_COLLECTION, RETEST_MEDIAN, RETEST_SD, RETEST_N = (
    28,
    29,
    31,
    33,
    34,
)
#: Supplementary File 6 rows and the distinct EMS strains they name.
RETEST_RELEASED_ROWS = 41
RETEST_RELEASED_STRAINS = 40

EMS_COLUMNS = (
    "STRAIN",
    "MUT.RUN",
    "SEQ.RUN",
    "CHROMOSOME",
    "POSITION",
    "MUTATION.ID",
    "REF",
    "ALT",
    "CLASS",
    "TYPE",
    "GENE.UPSTREAM",
    "GENE.DOWNSTREAM",
    "LOCATION.UPSTREAM",
    "LOCATION.DOWNSTREAM",
    "GENE.FOCAL",
    "GENE.SHORT",
    "AA.POSITION",
    "REF.CODON",
    "ALT.CODON",
    "REF.AA",
    "ALT.AA",
    "MEDIAN.EXPR.MEAN.EMS",
    "MEDIAN.EXPR.SD.EMS",
    "MEDIAN.EXPR.N.EMS",
)

#: ``CLASS`` values and the leaf each is stored on.
LOCUS_CLASSES = frozenset({"EXONIC", "INTRONIC", "CHECK"})
SITE_KINDS = {
    "INTERGENIC": VariantSiteKind.intergenic,
    "MULTIGENIC": VariantSiteKind.multigenic,
}
ANEUPLOIDY_CLASS = "ANEUPLOIDY"
#: The one ``TYPE`` an ANEUPLOIDY row carries in this release.
ANEUPLOIDY_TYPE = "DUPLICATION"

#: ``MUT.RUN`` of the six Gruber 2012 strains (see the module docstring, PROGENITOR).
GRUBER_MUT_RUN = "EXP0"


def _paper(value: Any, quote: str, page: str) -> SourcedValue:
    """Bind a value to a verbatim quote in the sha256-pinned paper OCR."""
    return SourcedValue(
        value=value,
        quote=quote,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
            page=page,
        ),
    )


_FLOW = "Materials and methods, 'Measuring YFP expression by flow cytometry'"
_STRAINS = "Materials and methods, 'Mutant strains selected for mapping'"

MEDIUM = _paper(
    "YPD",
    "0.5 ml of YPD medium (10 g yeast extract, 20 g peptone, 20 g D-glucose per liter)",
    _FLOW,
)
TEMPERATURE_C = _paper(30.0, "cultivated at 30˚C with 250 rpm shaking for 22 hr", _FLOW)
REPLICATE_UNIT = _paper(
    "replicate 96-well plate cultures",
    "inoculated using the pin tool in four replicate 96-well plates containing 0.5 ml "
    "of YPD per well",
    _FLOW,
)
READOUT = _paper(
    ReporterReadout.flow_cytometry_fluorescence.value,
    "samples were immediately analyzed on a BD Accuri C6 flow cytometer",
    _FLOW,
)
RELATIVE_BASIS = _paper(
    1.0,
    "a relative measure of expression was calculated by dividing the median "
    "expression of each sample by the mean of the median expression among replicates "
    "of the reference strain",
    _FLOW,
)
REPORTER = _paper(
    "YFP",
    "via ethyl methanesulfonate (EMS) mutagenesis of two progenitor strains "
    "expressing a YFP reporter gene (Yellow Fluorescent Protein) under control of the "
    "TDH3 promoter",
    _STRAINS,
)
BACKGROUND = _paper(
    "S288c", "Both progenitors were derived from S288c genetic background", _STRAINS
)
YPW1139_PROGENITOR = _paper(
    "YPW1139",
    "were obtained by mutagenesis of the progenitor strain YPW1139 (MAT",
    _STRAINS,
)
YPW1139_LOCUS = _paper(
    "ho", "inserted at the ho locus with a KanMX drug resistance marker", _STRAINS
)
YPW1_PROGENITOR = _paper(
    "YPW1", "the progenitor strain YPW1 (MATa ura3d0 lys2d0)", _STRAINS
)
YPW1_LOCUS = _paper(
    "position 199270 on chromosome I",
    "inserted at position 199270 on chromosome I near a pseudogene",
    _STRAINS,
)
SINGLE_SITE_HOST = _paper(
    "YPW1139",
    "were introduced individually in the genome of the progenitor strain YPW1139",
    "Materials and methods, 'Site-directed mutagenesis'",
)
METZGER_COLLECTION = _paper(
    "YPW1139",
    "Mutants from Metzger et al., 2016 were obtained by mutagenesis of the progenitor "
    "strain YPW1139",
    _STRAINS,
)
GRUBER_COLLECTION = _paper(
    "YPW1",
    "mutants from Gruber et al., 2012 were obtained by mutagenesis of the progenitor "
    "strain YPW1 (MATa ura3d0 lys2d0)",
    _STRAINS,
)
#: The copies an ANEUPLOIDY row's ``DUPLICATION`` adds to its chromosome.
EXTRA_CHROMOSOME_COPY = _paper(
    1,
    "two were found to have an extra copy of chromosome I and one was found to have an "
    "extra copy of chromosome V",
    "Results, 'Genetic mapping of trans-regulatory mutations'",
)
RETEST_EXPERIMENT = _paper(
    "FR-FCM-Z3JY",
    "FR-FCM-Z3JY for the quantifications of fluorescence in single site mutants and in "
    "the corresponding EMS mutants (Figure 2E–G)",
    "Materials and methods, 'Data archiving'",
)
#: Supplementary File 6 ``Collection`` cell -> the progenitor the Methods name for it.
COLLECTION_PROGENITOR: dict[str, SourcedValue] = {
    "Metzger et al. 2016": METZGER_COLLECTION,
    "Gruber et al. 2012": GRUBER_COLLECTION,
}

PROMOTER_NAME = "TDH3"
REPORTER_NAME = "PTDH3-YFP"
ACTIVITY_UNITS = (
    "median single-cell YFP fluorescence of the strain (flow cytometry; scaled by "
    "cell size, corrected for plate position and autofluorescence), divided by the "
    "mean over replicates of the unmutagenized progenitor strain, then averaged over "
    "the strain's replicate populations; dimensionless, progenitor = 1"
)

PROGENITORS: dict[str, tuple[SourcedValue, SourcedValue]] = {
    "YPW1139": (YPW1139_PROGENITOR, YPW1139_LOCUS),
    "YPW1": (YPW1_PROGENITOR, YPW1_LOCUS),
}


def _looked_in(page: str) -> Provenance:
    """Where an absence was looked for: the pinned paper OCR."""
    return Provenance(
        source_uri=PAPER_MD,
        citation_key=CITATION_KEY,
        sha256=PAPER_MD_SHA256,
        method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
        page=page,
    )


def reporter(progenitor: str) -> GeneAdditionPerturbation:
    """The ``PTDH3-YFP`` reporter the progenitor and every mutant of it carry."""
    _, locus = PROGENITORS[progenitor]
    return GeneAdditionPerturbation(
        systematic_gene_name=REPORTER_NAME,
        gene_namespace=SGD_S288C_NAMESPACE,
        perturbed_gene_name=REPORTER_NAME,
        source_organism=(
            "not stated by the source (YFP, 'Yellow Fluorescent Protein', driven by "
            "the S. cerevisiae TDH3 promoter)"
        ),
        is_heterologous=True,
        localization=Localization.chromosomal_integration,
        integration_locus=str(locus.value),
        placement=None,
        provenance_gaps=[
            ProvenanceGap(
                field="placement",
                reason=ProvenanceGapReason.not_released_by_primary,
                looked_in=_looked_in(_STRAINS),
                note=(
                    "the reporter construct's sequence is not deposited with this "
                    "paper, which defers the progenitors' construction to Metzger "
                    "2016 and Gruber 2012"
                ),
            )
        ],
    )


def _frequency_gap(note: str) -> ProvenanceGap:
    """The typed absence of a clone-level frequency for a released mutation."""
    return ProvenanceGap(
        field="frequency_statement",
        reason=ProvenanceGapReason.not_reported_by_primary,
        note=note,
    )


_SINGLE_SITE_FREQ_NOTE = (
    "a single-site mutant is a sequence-confirmed clone; the file's bulk frequencies "
    "describe the EMS mutant's segregant pools, not this strain"
)
_EMS_FREQ_NOTE = (
    "FREQ.REF.L / FREQ.REF.H are allele frequencies in the low and high fluorescence "
    "bulk-segregant pools, a mapping statistic; the release states no frequency of "
    "the mutation in the mutant clone"
)


def _text(value: Any) -> str:
    """A released cell as text: an integral number without its float tail."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _opt(value: Any) -> str | None:
    """A released cell, or None where the release writes ``NA``."""
    text = _text(value)
    return None if text in {NA, ""} else text


def variant_type(ref: str, alt: str) -> VariantType:
    """The kind of change the released REF and ALT alleles describe."""
    if len(ref) == 1 and len(alt) == 1:
        return VariantType.snv
    if len(alt) > len(ref):
        return VariantType.insertion
    if len(alt) < len(ref):
        return VariantType.deletion
    return VariantType.substitution


def build_call(
    *,
    chromosome: str,
    position: int,
    ref: str,
    alt: str,
    type_statement: str,
    ref_codon: str | None,
    alt_codon: str | None,
    ref_aa: str | None,
    alt_aa: str | None,
    codon_number: int | None,
    frequency_note: str,
) -> GenomeVariantCall:
    """One released mutation as a call on the chromosome the release names."""
    return GenomeVariantCall(
        variant_type=variant_type(ref, alt),
        type_statement=type_statement,
        reference_sequence=chromosome,
        position_start=position,
        position_end=position + len(ref) - 1,
        reference_allele=ref,
        alternate_allele=alt,
        codon_change=(
            f"{ref_codon} -> {alt_codon}" if ref_codon and alt_codon else None
        ),
        amino_acid_change=f"{ref_aa} -> {alt_aa}" if ref_aa and alt_aa else None,
        codon_number=codon_number,
        call_mode=VariantCallMode.clone,
        frequency_statement=None,
        provenance_gaps=[_frequency_gap(frequency_note)],
    )


def phenotype(
    value: float, sd: float | None, n: int | None, strain: str
) -> PromoterActivityPhenotype:
    """The released relative expression of one strain, with its released SD and n."""
    return PromoterActivityPhenotype(
        promoter_activity=value,
        promoter_activity_uncertainty=sd,
        promoter_activity_uncertainty_type=(
            None if sd is None else UncertaintyType.sample_sd
        ),
        n_samples=n,
        sample_unit=None if n is None else SampleUnit.biological_replicate,
        promoter_name=PROMOTER_NAME,
        promoter_gene=None,
        readout=ReporterReadout(READOUT.value),
        reporter_gene=str(REPORTER.value),
        activity_units=ACTIVITY_UNITS,
        well_id=strain,
    )


def reference_phenotype(progenitor: str) -> PromoterActivityPhenotype:
    """The progenitor's level: 1 by the construction of the released ratio."""
    note = (
        "the release divides every strain by the progenitor's mean, so the "
        "progenitor is 1 by construction; its replicate count and dispersion are "
        "not released per table"
    )
    result = phenotype(float(RELATIVE_BASIS.value), None, None, progenitor)
    return result.model_copy(
        update={
            "provenance_gaps": [
                ProvenanceGap(
                    field=field,
                    reason=ProvenanceGapReason.not_reported_by_primary,
                    looked_in=_looked_in(_FLOW),
                    note=note,
                )
                for field in (
                    "promoter_activity_uncertainty",
                    "promoter_activity_uncertainty_type",
                    "n_samples",
                    "sample_unit",
                )
            ]
        }
    )


def environment() -> Environment:
    """Liquid YPD at 30 C, the flow-cytometry culture the Methods state."""
    return Environment(
        media=YPD_LIQUID, temperature=Temperature(value=float(TEMPERATURE_C.value))
    )


def publication() -> Publication:
    """The eLife article, by DOI."""
    return Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")


def genome_reference(progenitor: str) -> ReferenceGenome:
    """The progenitor strain, whose coordinates are written against S288C."""
    return ReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=progenitor,
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


def read_data_sheet(path: str | Path) -> list[list[Any]]:
    """Every row of a workbook's ``Data`` sheet, cells as released (``NA`` kept)."""
    frame = pd.read_excel(
        path,
        sheet_name=DATA_SHEET,
        header=None,
        dtype=object,
        keep_default_na=False,
        na_filter=False,
    )
    rows: list[list[Any]] = frame.values.tolist()
    return rows


def single_site_rows(path: str | Path) -> list[list[Any]]:
    """Supplementary File 6's data rows, after checking its full released header."""
    rows = read_data_sheet(path)
    header = tuple(_text(cell) for cell in rows[SINGLE_SITE_HEADER_ROW])
    if header != SINGLE_SITE_HEADER:
        raise ValueError(f"unexpected Supplementary File 6 header: {header}")
    return [row for row in rows[SINGLE_SITE_HEADER_ROW + 1 :] if _text(row[SS_STRAIN])]


def ems_mutation_lists(path: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Supplementary File 2's mutation rows grouped by strain, in released order."""
    rows = read_data_sheet(path)
    header = [_text(cell) for cell in rows[EMS_HEADER_ROW]]
    missing = [name for name in EMS_COLUMNS if name not in header]
    if missing:
        raise ValueError(f"Supplementary File 2 lacks columns: {missing}")
    by_strain: dict[str, list[dict[str, Any]]] = {}
    for raw in rows[EMS_HEADER_ROW + 1 :]:
        row = dict(zip(header, raw, strict=True))
        if _text(row["STRAIN"]):
            by_strain.setdefault(_text(row["STRAIN"]), []).append(row)
    return by_strain


def ems_progenitor(mutations: list[dict[str, Any]]) -> str:
    """The progenitor of an EMS strain, read from its ``MUT.RUN`` (module docstring)."""
    runs = {_text(row["MUT.RUN"]) for row in mutations}
    return "YPW1" if runs == {GRUBER_MUT_RUN} else "YPW1139"


EmsVariant = (
    LocusVariantCallPerturbation
    | SiteVariantCallPerturbation
    | ChromosomeCopyChangeCallPerturbation
)


def aneuploidy(row: dict[str, Any]) -> ChromosomeCopyChangeCallPerturbation:
    """An ANEUPLOIDY row: one extra copy of the chromosome the row names."""
    if _text(row["TYPE"]) != ANEUPLOIDY_TYPE:
        raise ValueError(f"an ANEUPLOIDY row of type {_text(row['TYPE'])!r}")
    chromosome = _text(row["CHROMOSOME"])
    change = ChromosomeCopyChange(
        chromosome=int(chromosome.removeprefix("chr")),
        change=int(EXTRA_CHROMOSOME_COPY.value),
    )
    return ChromosomeCopyChangeCallPerturbation(
        systematic_gene_name=ChromosomeCopyChangeCallPerturbation.event_id(
            chromosome, change
        ),
        perturbed_gene_name=_text(row["MUTATION.ID"]),
        gene_namespace=SGD_S288C_NAMESPACE,
        reference_sequence=chromosome,
        copy_change=change,
        type_statement=f"{ANEUPLOIDY_CLASS}; {ANEUPLOIDY_TYPE}",
        released_designation=_text(row["MUTATION.ID"]),
    )


def ems_variant(row: dict[str, Any]) -> EmsVariant:
    """One Supplementary File 2 mutation row on the leaf its ``CLASS`` names."""
    klass = _text(row["CLASS"])
    if klass == ANEUPLOIDY_CLASS:
        return aneuploidy(row)
    codon = _opt(row["AA.POSITION"])
    call = build_call(
        chromosome=_text(row["CHROMOSOME"]),
        position=int(row["POSITION"]),
        ref=_text(row["REF"]),
        alt=_text(row["ALT"]),
        type_statement=f"{klass}; {_text(row['TYPE'])}",
        ref_codon=_opt(row["REF.CODON"]),
        alt_codon=_opt(row["ALT.CODON"]),
        ref_aa=_opt(row["REF.AA"]),
        alt_aa=_opt(row["ALT.AA"]),
        codon_number=None if codon is None else int(codon),
        frequency_note=_EMS_FREQ_NOTE,
    )
    if klass in LOCUS_CLASSES:
        return LocusVariantCallPerturbation(
            systematic_gene_name=_text(row["GENE.FOCAL"]),
            perturbed_gene_name=_text(row["GENE.SHORT"]),
            gene_namespace=SGD_S288C_NAMESPACE,
            call=call,
        )
    if klass not in SITE_KINDS:
        raise ValueError(f"no leaf for a {klass!r} mutation row")
    flanks = [
        (_text(row[f"GENE.{side}"]), _text(row[f"LOCATION.{side}"]))
        for side in ("UPSTREAM", "DOWNSTREAM")
    ]
    return SiteVariantCallPerturbation(
        systematic_gene_name=SiteVariantCallPerturbation.site_id(call),
        perturbed_gene_name=_text(row["MUTATION.ID"]),
        gene_namespace=SGD_S288C_NAMESPACE,
        call=call,
        site_kind=SITE_KINDS[klass],
        # The legend: GENE.UPSTREAM / GENE.DOWNSTREAM is "the systematic name of the
        # nearest" gene; every released name is kept, and only the release's NA is not.
        flanking_systematic_gene_names=tuple(gene for gene, _ in flanks if gene != NA),
        flanking_gene_statement="; ".join(
            f"{gene} ({location})" for gene, location in flanks
        ),
    )


class DropRule(BaseModel):
    """One retention rule and the released items it holds out."""

    rule: str
    description: str
    n_records: int
    items: list[str]


class DropLog(BaseModel):
    """A build's accounting of released rows against stored records."""

    dataset: str
    source_records: int
    kept_records: int
    dropped_records: int
    rules: list[DropRule]


class _Duveau2021Base(ExperimentDataset):
    """Shared retrieval, pinning and record writing of the two Duveau 2021 stores."""

    organism = Organism.scerevisiae
    #: The pinned supplementary workbooks this store reads, ``si/<name>`` in the mirror.
    raw_pins: dict[str, str]

    def __init__(
        self,
        root: str,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the store rooted at ``root``."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return PromoterActivityExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return PromoterActivityExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The pinned supplementary workbooks this store reads."""
        return list(self.raw_pins)

    def download(self) -> None:
        """Link each workbook from the raw mirror after verifying it against its pin."""
        mirror = Path(os.environ["DATA_ROOT"]) / RAW_DIR_REL
        manifest = json.loads((mirror / "manifest.json").read_text())
        recorded = {record["path"]: record["sha256"] for record in manifest["files"]}
        for name, sha256 in self.raw_pins.items():
            rel = f"si/{name}"
            check_manifest_pin(rel, recorded[rel], sha256)
        os.makedirs(self.raw_dir, exist_ok=True)
        for name, sha256 in self.raw_pins.items():
            link_verified(mirror / "si" / name, osp.join(self.raw_dir, name), sha256)
            log.info("Duveau 2021 %s linked into %s", name, self.raw_dir)

    def _experiment(
        self,
        progenitor: str,
        variants: list[EmsVariant],
        measured: PromoterActivityPhenotype,
    ) -> tuple[PromoterActivityExperiment, PromoterActivityExperimentReference]:
        """One strain's record and the progenitor reference it is relative to."""
        env = environment()
        experiment = PromoterActivityExperiment(
            dataset_name=self.name,
            genotype=Genotype(perturbations=[reporter(progenitor), *variants]),
            environment=env,
            phenotype=measured,
        )
        reference = PromoterActivityExperimentReference(
            dataset_name=self.name,
            genome_reference=genome_reference(progenitor),
            environment_reference=env.model_copy(),
            phenotype_reference=reference_phenotype(progenitor),
        )
        return experiment, reference

    def _write(
        self,
        records: list[
            tuple[PromoterActivityExperiment, PromoterActivityExperimentReference]
        ],
        drop_log: DropLog,
    ) -> None:
        """Write the records to LMDB and the accounting beside them."""
        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        pub = publication()
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for idx, (experiment, reference) in enumerate(
                tqdm(records, desc=self.name)
            ):
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, reference, pub, itxn),
                )
        env.close()
        interned_env.close()
        with open(osp.join(self.preprocess_dir, "dropped_records.json"), "w") as handle:
            handle.write(drop_log.model_dump_json(indent=2))
        log.info("Wrote %d %s records to LMDB", len(records), self.name)

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


@register_dataset
class PromoterActivitySingleSiteDuveau2021Dataset(_Duveau2021Base):
    """Duveau 2021 single-site mutants: PTDH3-YFP expression of 41 rebuilt mutations."""

    organism = Organism.scerevisiae
    raw_pins = {SINGLE_SITE_FILENAME: SINGLE_SITE_SHA256}

    def __init__(
        self,
        root: str = "data/torchcell/promoter_activity_single_site_duveau2021",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; one record per Supplementary File 6 row."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @staticmethod
    def _variant(row: list[Any]) -> LocusVariantCallPerturbation:
        """The one mutation a Supplementary File 6 row states, on its released gene."""
        call = build_call(
            chromosome=_text(row[1]),
            position=int(row[2]),
            ref=_text(row[3]),
            alt=_text(row[4]),
            type_statement=_text(row[10]),
            ref_codon=_opt(row[16]),
            alt_codon=_opt(row[17]),
            ref_aa=_opt(row[18]),
            alt_aa=_opt(row[19]),
            codon_number=int(row[SS_CODON]),
            frequency_note=_SINGLE_SITE_FREQ_NOTE,
        )
        return LocusVariantCallPerturbation(
            systematic_gene_name=_text(row[11]),
            perturbed_gene_name=_text(row[12]),
            gene_namespace=SGD_S288C_NAMESPACE,
            call=call,
            provenance="engineered",
        )

    @post_process
    def process(self) -> None:
        """Build one record per single-site mutant row; write LMDB."""
        verify_raw_files(self.raw_dir, self.raw_pins)
        data = single_site_rows(osp.join(self.raw_dir, SINGLE_SITE_FILENAME))
        progenitor = str(SINGLE_SITE_HOST.value)
        records = [
            self._experiment(
                progenitor,
                [self._variant(row)],
                phenotype(
                    float(row[SS_MEDIAN]),
                    float(row[SS_SD]),
                    int(row[SS_N]),
                    _text(row[SS_STRAIN]),
                ),
            )
            for row in data
        ]
        self._write(
            records,
            DropLog(
                dataset=self.name,
                source_records=len(data),
                kept_records=len(records),
                dropped_records=len(data) - len(records),
                rules=[],
            ),
        )


@register_dataset
class PromoterActivityEmsDuveau2021Dataset(_Duveau2021Base):
    """Duveau 2021 EMS mutants: PTDH3-YFP expression with each strain's mutation list."""

    organism = Organism.scerevisiae
    raw_pins = {EMS_FILENAME: EMS_SHA256}

    def __init__(
        self,
        root: str = "data/torchcell/promoter_activity_ems_duveau2021",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; one record per Supplementary File 2 strain."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @post_process
    def process(self) -> None:
        """Build one record per EMS strain from its mutation rows; write LMDB."""
        verify_raw_files(self.raw_dir, self.raw_pins)
        by_strain = ems_mutation_lists(osp.join(self.raw_dir, EMS_FILENAME))
        records = []
        for strain, mutations in by_strain.items():
            measured = {
                (
                    float(row["MEDIAN.EXPR.MEAN.EMS"]),
                    float(row["MEDIAN.EXPR.SD.EMS"]),
                    int(row["MEDIAN.EXPR.N.EMS"]),
                )
                for row in mutations
            }
            if len(measured) != 1:
                raise ValueError(f"{strain} carries more than one expression value")
            ((value, sd, n),) = measured
            records.append(
                self._experiment(
                    ems_progenitor(mutations),
                    [ems_variant(row) for row in mutations],
                    phenotype(value, sd, n, strain),
                )
            )
        self._write(
            records,
            DropLog(
                dataset=self.name,
                source_records=len(by_strain),
                kept_records=len(records),
                dropped_records=len(by_strain) - len(records),
                rules=[],
            ),
        )


@register_dataset
class PromoterActivityEmsRetestDuveau2021Dataset(_Duveau2021Base):
    """Duveau 2021 EMS mutants re-measured beside the single-site mutants (File 6)."""

    organism = Organism.scerevisiae
    raw_pins = {SINGLE_SITE_FILENAME: SINGLE_SITE_SHA256, EMS_FILENAME: EMS_SHA256}

    def __init__(
        self,
        root: str = "data/torchcell/promoter_activity_ems_retest_duveau2021",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; one record per EMS strain Supplementary File 6 names."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @post_process
    def process(self) -> None:
        """Build one record per File 6 EMS strain on its File 2 genotype; write LMDB."""
        verify_raw_files(self.raw_dir, self.raw_pins)
        data = single_site_rows(osp.join(self.raw_dir, SINGLE_SITE_FILENAME))
        lists = ems_mutation_lists(osp.join(self.raw_dir, EMS_FILENAME))
        readings: dict[str, set[tuple[str, float, float, int]]] = {}
        for row in data:
            readings.setdefault(_text(row[RETEST_STRAIN]), set()).add(
                (
                    _text(row[RETEST_COLLECTION]),
                    float(row[RETEST_MEDIAN]),
                    float(row[RETEST_SD]),
                    int(row[RETEST_N]),
                )
            )
        records = []
        for strain, cells in readings.items():
            if len(cells) != 1:
                raise ValueError(f"{strain} carries more than one File 6 reading")
            if strain not in lists:
                raise ValueError(f"{strain} has no Supplementary File 2 mutation list")
            mutations = lists[strain]
            ((collection, value, sd, n),) = cells
            records.append(
                self._experiment(
                    str(COLLECTION_PROGENITOR[collection].value),
                    [ems_variant(row) for row in mutations],
                    phenotype(value, sd, n, strain),
                )
            )
        self._write(
            records,
            DropLog(
                dataset=self.name,
                source_records=len(readings),
                kept_records=len(records),
                dropped_records=len(readings) - len(records),
                rules=[],
            ),
        )


def main() -> None:
    """Build/load the three stores for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    for cls, slug in (
        (
            PromoterActivitySingleSiteDuveau2021Dataset,
            "promoter_activity_single_site_duveau2021",
        ),
        (PromoterActivityEmsDuveau2021Dataset, "promoter_activity_ems_duveau2021"),
        (
            PromoterActivityEmsRetestDuveau2021Dataset,
            "promoter_activity_ems_retest_duveau2021",
        ),
    ):
        dataset = cls(root=osp.join(data_root, "data/torchcell", slug))
        print(f"{cls.__name__}: len = {len(dataset)}")
        print(json.dumps(dataset[0]["experiment"], indent=2, default=str)[:2000])


if __name__ == "__main__":
    main()
