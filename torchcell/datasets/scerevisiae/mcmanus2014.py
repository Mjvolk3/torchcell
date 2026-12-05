# torchcell/datasets/scerevisiae/mcmanus2014.py
# [[torchcell.datasets.scerevisiae.mcmanus2014]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/mcmanus2014.py
"""McManus 2014 allele-specific ribosome profiling: the S. cerevisiae parental profiles.

McManus CJ, May GE, Spealman P, Shteyman A. "Ribosome profiling reveals
post-transcriptional buffering of divergent gene expression in yeast." Genome Res
2014;24:422-430. doi:10.1101/gr.164996.113.

SOURCE. One workbook, Supplemental Table S5 (``TableS5.xlsx`` in the raw mirror, pinned
by sha256): one row per gene and 40 value columns. Sixteen of them are read counts:
ribosome-protected-fragment (RPF) and mRNA libraries, for the parental samples and the
F1 hybrid, split by species or allele (S. cerevisiae, S. paradoxus), two biological
replicates each. The other 24 are statistics derived from those counts (ratios between
species and between alleles, percent cis, adjusted p-values, tAI).

WHAT IS STORED. One ``RibosomeProfilingTranslationExperiment`` per biological replicate
of the S. cerevisiae parent (diploid GSY83, S288C): the replicate's RPF count and its
matched mRNA count for every gene row of the table. The parents were cultured
separately and their reads were concatenated in silico (``SOURCED["separate_parents"]``),
so the S. cerevisiae columns of the "Mixed Parental" block are the profile of an
S. cerevisiae culture. The genotype carries no perturbation: the strain is the
reference strain, made diploid.

WHAT IS HELD OUT, and why (``held_out`` in the build ledger carries the counts):

- the S. paradoxus parental columns (4 count columns): the host is S. paradoxus CBS432
  (GSY82), which has no assembly set in the genomes tier;
- the F1 hybrid columns (8 count columns, both alleles): the host GSY88 carries a whole
  S. paradoxus CBS432 genome beside the S288C one, so its genomic content cannot be
  stated against the tier either. The S. cerevisiae allele counts of the hybrid are
  measurements of that hybrid cell, not of an S288C strain;
- the 24 derived columns: every one of them compares the two species or the two
  alleles, or is a codon index computed from sequence (tAI); none is a measurement of
  one sample.

Nothing is filtered inside the stored columns: every gene row is a key under the
identifier the table prints, and a released count of 0 would be stored as 0.

COUNTS ARE NORMALIZED. Table S5's legend calls them "normalized readcounts": the
species or allele with more mapped reads was downsampled, and reads of the longer
ortholog were downsampled by the ortholog length ratio (``SOURCED["normalization"]``,
``SOURCED["ortholog_length"]``). ``MEASUREMENT_TYPE`` says so. The S. cerevisiae counts
therefore depend on the S. paradoxus library they were balanced against. The table
lists only genes that passed the paper's read-count gate (``SOURCED["gene_gate"]``),
not all 5,474 orthologs.

ENVIRONMENT. Liquid YEP+D at 30 C, sourced from the Supplemental Methods (a Word
binary; its text is 8-bit, so a quote is checked against the cp1252 decoding of the
pinned bytes). The oxygen regime is not stated: a typed gap, not a guessed "aerobic".
The 5 minute cycloheximide arrest before harvest is the profiling protocol's
translation stop, recorded in ``SOURCED["cycloheximide"]`` and not as an environment
perturbation. The harvest density (OD600 0.6 to 0.9) is in ``SOURCED["harvest"]``.

FOLLOW-UPS. GSY83's own marker genotype is deferred by the paper to Kao et al. 2010,
which is not mirrored; the record states the strain as the paper does ("GSY83; S288C").
GEO GSE52119 holds a second read-count table that the raw mirror does not carry.
"""

from __future__ import annotations

import json
import logging
import os
import os.path as osp
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import openpyxl
from pydantic import BaseModel, ConfigDict

from torchcell.data import (
    ExperimentDataset,
    Organism,
    check_manifest_pin,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.media import YPD_LIQUID, restated
from torchcell.datamodels.schema import (
    Environment,
    Experiment,
    ExperimentReference,
    Genotype,
    Media,
    Publication,
    ReferenceGenome,
    RibosomeProfilingTranslationExperiment,
    RibosomeProfilingTranslationExperimentReference,
    RibosomeProfilingTranslationPhenotype,
    Temperature,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import Manifest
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

log = logging.getLogger(__name__)

__all__ = [
    "CITATION_KEY",
    "COUNT_COLUMNS",
    "SOURCED",
    "BuildLedger",
    "CountColumn",
    "RibosomeProfilingMcManus2014Dataset",
    "TableRow",
    "load_manifest",
    "raw_mirror_dir",
    "read_table_s5",
]

# --------------------------------------------------------------------------- #
# Paper, mirror and raw-file pins
# --------------------------------------------------------------------------- #
DOI = "10.1101/gr.164996.113"
CITATION_KEY = "mcmanusRibosomeProfilingReveals2013"

#: The mirrored MinerU OCR of the paper every paper quote is anchored to.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "4c05dced0a5d017d2b62670f01d4ef7502ad798c9848a7049aeb524037fb978f"

#: Supplemental Table S5: the one workbook every record is built from.
TABLE_S5_NAME = "TableS5.xlsx"
TABLE_S5_SHA256 = "1024c86d42d60fc1374d926a29b5ccf0141fb6975669a8a486fa084a46070ed3"
TABLE_S5_SHEET = "Sheet1"
#: Supplemental Methods (Word binary): growth conditions and the read-count gate.
METHODS_NAME = "Supplemental_Methods.doc"
METHODS_SHA256 = "b3d42e60215c93731f1d81801f3730f0c768edca0b27ab63bf5b51ae29aeaf94"
#: The 8-bit encoding of the body text inside the Word binary.
METHODS_ENCODING = "cp1252"

MEASUREMENT_TYPE = "ribosome_profiling_allele_specific_downsampled_orf_read_count"

SPECIES = "Saccharomyces cerevisiae"
STRAIN = "GSY83"

Sample = Literal["parental", "f1_hybrid"]
Library = Literal["rpf", "mrna"]
Species = Literal["S. cerevisiae", "S. paradoxus"]
Replicate = Literal["A", "B"]


# --------------------------------------------------------------------------- #
# Table S5 layout (0-based columns; rows 5 to 7 of the sheet are the header)
# --------------------------------------------------------------------------- #
class CountColumn(BaseModel):
    """One read-count column of Table S5, named by its three header rows."""

    model_config = ConfigDict(frozen=True)

    index: int
    sample: Sample
    library: Library
    species: Species
    replicate: Replicate


def _count_columns() -> tuple[CountColumn, ...]:
    """The sixteen count columns in sheet order (columns B to Q)."""
    blocks: tuple[tuple[Sample, Library], ...] = (
        ("parental", "rpf"),
        ("parental", "mrna"),
        ("f1_hybrid", "rpf"),
        ("f1_hybrid", "mrna"),
    )
    species: tuple[Species, ...] = ("S. cerevisiae", "S. paradoxus")
    replicates: tuple[Replicate, ...] = ("A", "B")
    columns: list[CountColumn] = []
    for sample, library in blocks:
        for name in species:
            for replicate in replicates:
                columns.append(
                    CountColumn(
                        index=len(columns) + 1,
                        sample=sample,
                        library=library,
                        species=name,
                        replicate=replicate,
                    )
                )
    return tuple(columns)


COUNT_COLUMNS: tuple[CountColumn, ...] = _count_columns()
N_COLUMNS = 41
N_COUNT_COLUMNS = len(COUNT_COLUMNS)
#: Columns R to AO: ratios, percent cis, adjusted p-values and tAI.
N_DERIVED_COLUMNS = N_COLUMNS - 1 - N_COUNT_COLUMNS
#: 0-based sheet rows of the three header rows and of the first gene row.
HEADER_ROWS = (4, 5, 6)
FIRST_DATA_ROW = 7

TABLE_LEGEND = (
    "Table S5. Overview of normalized readcounts and results of statistical tests for "
    "divergent expression, and cis- and trans-regulatory divergence."
)


def _sparse(cells: dict[int, str]) -> tuple[str | None, ...]:
    """A header row as a full-width tuple, ``None`` where the sheet cell is empty."""
    return tuple(cells.get(index) for index in range(N_COLUMNS))


_REPS = ("Rep A", "Rep B")
_RATIOS = ("RPF", "mRNA", "Eff")
HEADER: tuple[tuple[str | None, ...], ...] = (
    _sparse(
        {
            1: "Mixed Parental RPF (ribosome occupancy) read counts",
            5: "Mixed Parental mRNA read counts",
            9: "F1 hybrid RPF (ribosome occupancy) read counts",
            13: "F1 hybrid mRNA read counts",
            17: "Ratios between Species",
            20: "Ratios between Alleles in F1 hybrid",
            23: "Percent cis",
            26: "Adjusted P-values for tests of divergent expression",
            31: "Adjusted P-values for cis-regulatory divergence in F1 Hybrids",
            36: "Adjusted P-values for tests of trans-regulatory divergence",
            39: "tAI",
        }
    ),
    _sparse(
        {
            **{1 + 4 * block: "S. cerevisiae" for block in range(4)},
            **{3 + 4 * block: "S. paradoxus" for block in range(4)},
            26: "mRNA",
            28: "RPF",
            30: "Eff",
            31: "mRNA",
            33: "RPF",
            35: "Eff",
            36: "Eff",
            37: "RPF",
            38: "mRNA",
        }
    ),
    (
        "Gene",
        *(_REPS * 8),
        *(_RATIOS * 3),
        *_REPS,
        *_REPS,
        "Combined",
        *_REPS,
        *_REPS,
        "Combined",
        "Trans_eff_padj",
        "RPF_trans_padj",
        "mRNA_trans_padj",
        "S. cer",
        "S. par",
    ),
)


# --------------------------------------------------------------------------- #
# Sourced values: each quote is a verbatim substring of its sha256-pinned file
# --------------------------------------------------------------------------- #
def _paper(
    value: Any, quote: str, *, page: str, note: str | None = None
) -> SourcedValue:
    """Bind a value to the mirrored MinerU OCR of the paper."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the paper PDF (literature mirror)",
            page=page,
        ),
    )


def _methods(
    value: Any, quote: str, *, page: str, note: str | None = None
) -> SourcedValue:
    """Bind a value to the Supplemental Methods Word binary in the raw mirror."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=METHODS_NAME,
            citation_key=CITATION_KEY,
            sha256=METHODS_SHA256,
            method="published Supplemental Methods (raw mirror); the body text is "
            f"8-bit {METHODS_ENCODING} inside the Word binary",
            page=page,
        ),
    )


def _table(value: Any, quote: str, *, cell: str) -> SourcedValue:
    """Bind a value to one verbatim cell of Table S5."""
    return SourcedValue(
        value=value,
        quote=quote,
        provenance=Provenance(
            source_uri=TABLE_S5_NAME,
            citation_key=CITATION_KEY,
            sha256=TABLE_S5_SHA256,
            method="published Supplemental Table S5 workbook (raw mirror)",
            page=f"sheet {TABLE_S5_SHEET}, cell {cell}",
        ),
    )


SOURCED: dict[str, SourcedValue] = {
    "strain": _paper(
        "GSY83 (S288C)",
        "Saccharomyces strains: S. cerevisiae (GSY83; S288C), S. paradoxus (GSY82; "
        "CBS432), and their F1 hybrid (GSY88) were kind gifts from Gavin Sherlock "
        "(Kao et al. 2010).",
        page="Methods, 'Yeast Strains'",
        note="the strain's marker genotype is deferred to Kao et al. 2010, which is "
        "not mirrored; the record names the strain as this sentence does",
    ),
    "ploidy": _paper(
        "diploid",
        "For this study, a diploid version of GSY83 was produced by galactose induced "
        "transient expression of the HO gene from plasmid YCP50-Gal::HO",
        page="Methods, 'Yeast Strains'",
    ),
    "medium": _methods(
        "YEP+D, liquid culture",
        "All strains were grown in 650 mL cultures to an OD600 of 0.6 to 0.9 in rich "
        "medium (YEP+D) at 30°C.",
        page="'Polysome extract preparation'",
        note="names the library YPD without a recipe; the composition is the library "
        "object's",
    ),
    "temperature_c": _methods(
        30.0, "in rich medium (YEP+D) at 30°C.", page="'Polysome extract preparation'"
    ),
    "harvest": _methods(
        "OD600 0.6 to 0.9",
        "grown in 650 mL cultures to an OD600 of 0.6 to 0.9",
        page="'Polysome extract preparation'",
    ),
    "cycloheximide": _methods(
        "100 ug/mL for 5 minutes before harvest",
        "Cultures were treated with cycloheximide (100 ug/mL final) for 5 minutes and "
        "collected rapidly by vacuum filtration.",
        page="'Polysome extract preparation'",
        note="the profiling protocol's translation arrest at harvest, not a growth "
        "condition; it is not an environment perturbation of the record",
    ),
    "matched_mrna": _paper(
        "mRNA library from the same lysate as the footprints",
        "RNA for matched RNA-seq was extracted from",
        page="Methods, 'Ribosome profiling library preparation.'",
    ),
    "separate_parents": _paper(
        "parents cultured and sequenced separately; reads concatenated in silico",
        "adapter trimmed reads from separate species were concatenated into single",
        page="Methods, 'Sequence data alignment'",
    ),
    "normalization": _paper(
        "downsampled to the species or allele with fewer mapped reads",
        "Allele-specific reads were mapped to ORFs and uORFs and normalized by "
        "downsampling all genes from the species or allele with more mapped reads "
        "(McManus et al. 2010).",
        page="Methods, 'Gene expression analyses'",
    ),
    "ortholog_length": _paper(
        "reads of the longer ortholog downsampled by the ortholog length ratio",
        "We also accounted for species differences in ORF length by downsampling "
        "reads from the longer ortholog in proportion to the ratio of ortholog lengths",
        page="Methods, 'Gene expression analyses'",
    ),
    "gene_gate": _methods(
        "genes with at least 20 mapped reads",
        "Genes with at least 20 mapped reads were analyzed for expression divergence.",
        page="'Gene expression analyses'",
    ),
    "replicates": _paper(
        "two biological replicates (Rep A, Rep B)",
        "Our biological replicates were well correlated for both mRNA and RPF libraries",
        page="Results, 'Interspecies differences in translation efficiency and mRNA "
        "abundance.'",
    ),
    "table_s5": _paper(
        "Table S5 holds every read count",
        "Table S5 contains all read-count data, tAI calculations, expression ratios "
        "and results of significance test for divergent expression.",
        page="Methods, 'Gene expression analyses'",
    ),
    "table_legend": _table("normalized read counts", TABLE_LEGEND, cell="A1"),
    "geo_deposit": _paper(
        "GSE52119 (not in the raw mirror; not consumed)",
        "A read-count table for mRNA and RPFs, genome-browser tracks (bedGraph) and "
        "gene annotations (bed) have been submitted to NCBI Gene expression omnibus",
        page="'Data access'",
    ),
}

AEROBICITY_GAP = ProvenanceGap(
    field="aerobicity",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=Provenance(
        source_uri=METHODS_NAME,
        citation_key=CITATION_KEY,
        sha256=METHODS_SHA256,
        method="published Supplemental Methods (raw mirror)",
        page="'Polysome extract preparation'",
    ),
    note="the paper and its Supplemental Methods give the culture volume, medium, "
    "temperature and harvest density, and no vessel, shaking or oxygen regime",
)

MCMANUS_YPD: Media = restated(YPD_LIQUID, SOURCED["medium"])
"""Liquid YEP+D of the profiling cultures: library ``YPD_LIQUID`` plus the paper's own
sentence. Same ``media_identity`` as ``YPD_LIQUID``."""

HELD_OUT_PARADOXUS_RULE = (
    "host is S. paradoxus CBS432 (GSY82): no assembly set in the genomes tier, so the "
    "record's host cannot be stated"
)
HELD_OUT_HYBRID_RULE = (
    "host is the S. cerevisiae x S. paradoxus F1 hybrid GSY88: half of its genome is "
    "S. paradoxus CBS432, which has no assembly set in the genomes tier; its "
    "S. cerevisiae allele counts are measurements of the hybrid cell"
)
HELD_OUT_DERIVED_RULE = (
    "ratios between species or alleles, percent cis, adjusted p-values and tAI: "
    "statistics over two hosts or a sequence-derived index, none a measurement of one "
    "sample"
)


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/<citation_key>/``: the canonical raw copy."""
    root = data_root if data_root is not None else os.environ["DATA_ROOT"]
    return Path(root) / "torchcell-raw" / CITATION_KEY


def load_manifest(data_root: str | None = None) -> Manifest:
    """Read the raw mirror's ``manifest.json``."""
    return Manifest.model_validate_json(
        (raw_mirror_dir(data_root) / "manifest.json").read_text()
    )


def manifest_sha256(manifest: Manifest, relpath: str) -> str:
    """The recorded sha256 of one mirror file."""
    for record in manifest.files:
        if record.path == relpath:
            return record.sha256
    raise KeyError(f"{relpath} is not in the raw-mirror manifest")


# --------------------------------------------------------------------------- #
# Reading Table S5
# --------------------------------------------------------------------------- #
class TableRow(BaseModel):
    """One gene row of Table S5: the released identifier and its sixteen counts."""

    model_config = ConfigDict(frozen=True)

    row_index: int
    gene: str
    counts: tuple[int, ...]
    n_derived_cells: int


def read_table_s5(path: str | Path) -> list[TableRow]:
    """Every gene row of Table S5, in sheet order, after checking the header exactly.

    A count cell that is not an integer and a gene cell that is not a string both
    raise: nothing is coerced and no row is skipped. A gene identifier printed on two
    rows also raises, because the phenotype is keyed by gene and a second row would
    silently replace the first; the released table has none. The header check fixes
    the sheet width, since a read-only sheet pads every row to it.
    """
    workbook = openpyxl.load_workbook(path, read_only=True)
    sheet = workbook[TABLE_S5_SHEET]
    cells = [tuple(row) for row in sheet.iter_rows(values_only=True)]
    workbook.close()
    for expected, row_index in zip(HEADER, HEADER_ROWS, strict=True):
        if cells[row_index] != expected:
            raise ValueError(
                f"Table S5 header row {row_index + 1} is not the pinned layout: "
                f"{cells[row_index]!r}"
            )
    rows: list[TableRow] = []
    first_row: dict[str, int] = {}
    for row_index, row in enumerate(cells[FIRST_DATA_ROW:], start=FIRST_DATA_ROW):
        gene = row[0]
        if not isinstance(gene, str):
            raise ValueError(f"Table S5 row {row_index + 1} has gene cell {gene!r}")
        if gene in first_row:
            raise ValueError(
                f"Table S5 row {row_index + 1} repeats gene {gene!r} of row "
                f"{first_row[gene]}; a gene-keyed phenotype cannot hold both rows"
            )
        first_row[gene] = row_index + 1
        counts = row[1 : 1 + N_COUNT_COLUMNS]
        for value in counts:
            if type(value) is not int:
                raise ValueError(
                    f"Table S5 row {row_index + 1} ({gene}) has a count cell "
                    f"{value!r} that is not an integer"
                )
        rows.append(
            TableRow(
                row_index=row_index + 1,
                gene=gene,
                counts=counts,
                n_derived_cells=sum(
                    cell is not None for cell in row[1 + N_COUNT_COLUMNS :]
                ),
            )
        )
    return rows


def column(sample: Sample, library: Library, species: Species, rep: Replicate) -> int:
    """Position in ``TableRow.counts`` of one count column."""
    for spec in COUNT_COLUMNS:
        if (spec.sample, spec.library, spec.species, spec.replicate) == (
            sample,
            library,
            species,
            rep,
        ):
            return spec.index - 1
    raise KeyError((sample, library, species, rep))


# --------------------------------------------------------------------------- #
# Build ledger: what was read, what was stored, what was held out
# --------------------------------------------------------------------------- #
class HeldOut(BaseModel):
    """One group of released columns the loader does not store, with its rule."""

    what: str
    n_columns: int
    n_cells: int
    n_sample_records: int
    rule: str


class BuildLedger(BaseModel):
    """Released rows and cells against stored records and cells."""

    dataset_name: str
    n_gene_rows: int
    n_duplicate_gene_rows: int
    n_count_columns: int
    n_count_cells_released: int
    n_derived_cells_released: int
    n_sample_records_released: int
    n_records_stored: int
    n_count_cells_stored: int
    held_out: list[HeldOut]

    def check(self) -> None:
        """Stored plus held-out equals released, for cells and for sample records."""
        held_count_cells = sum(
            item.n_cells for item in self.held_out if item.n_sample_records
        )
        if self.n_count_cells_stored + held_count_cells != self.n_count_cells_released:
            raise RuntimeError("count cells stored plus held out differ from released")
        held_records = sum(item.n_sample_records for item in self.held_out)
        if self.n_records_stored + held_records != self.n_sample_records_released:
            raise RuntimeError("records stored plus held out differ from released")


def build_ledger(rows: list[TableRow], dataset_name: str) -> BuildLedger:
    """The accounting of one read of Table S5."""
    n_rows = len(rows)
    replicates = 2
    ledger = BuildLedger(
        dataset_name=dataset_name,
        n_gene_rows=n_rows,
        n_duplicate_gene_rows=n_rows - len({row.gene for row in rows}),
        n_count_columns=N_COUNT_COLUMNS,
        n_count_cells_released=n_rows * N_COUNT_COLUMNS,
        n_derived_cells_released=sum(row.n_derived_cells for row in rows),
        # Six cultures: two parents and the hybrid, two biological replicates each.
        n_sample_records_released=3 * replicates,
        n_records_stored=replicates,
        n_count_cells_stored=n_rows * 2 * replicates,
        held_out=[
            HeldOut(
                what="S. paradoxus parental RPF and mRNA counts, Rep A and Rep B",
                n_columns=4,
                n_cells=n_rows * 4,
                n_sample_records=replicates,
                rule=HELD_OUT_PARADOXUS_RULE,
            ),
            HeldOut(
                what="F1 hybrid RPF and mRNA counts, both alleles, Rep A and Rep B",
                n_columns=8,
                n_cells=n_rows * 8,
                n_sample_records=replicates,
                rule=HELD_OUT_HYBRID_RULE,
            ),
            HeldOut(
                what="derived columns R to AO",
                n_columns=N_DERIVED_COLUMNS,
                n_cells=sum(row.n_derived_cells for row in rows),
                n_sample_records=0,
                rule=HELD_OUT_DERIVED_RULE,
            ),
        ],
    )
    ledger.check()
    return ledger


# --------------------------------------------------------------------------- #
# Record builders
# --------------------------------------------------------------------------- #
def environment() -> Environment:
    """Liquid YEP+D at 30 C; the oxygen regime is a typed gap."""
    return Environment(
        media=MCMANUS_YPD,
        temperature=Temperature(value=float(SOURCED["temperature_c"].value)),
        aerobicity=None,
        provenance_gaps=[AEROBICITY_GAP],
    )


def genome_reference() -> ReferenceGenome:
    """Diploid GSY83 (S288C), written against the SGD S288C R64 assembly set."""
    return ReferenceGenome(
        species=SPECIES,
        strain=STRAIN,
        ploidy="diploid",
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


def phenotype(
    rows: list[TableRow], replicate: Replicate
) -> RibosomeProfilingTranslationPhenotype:
    """The S. cerevisiae parental profile of one biological replicate."""
    rpf = column("parental", "rpf", "S. cerevisiae", replicate)
    mrna = column("parental", "mrna", "S. cerevisiae", replicate)
    return RibosomeProfilingTranslationPhenotype(
        ribosome_footprint_count={row.gene: row.counts[rpf] for row in rows},
        mrna_count={row.gene: row.counts[mrna] for row in rows},
        measurement_type=MEASUREMENT_TYPE,
        replicate_id=replicate,
    )


def publication() -> Publication:
    """This paper, by DOI."""
    return Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")


@register_dataset
class RibosomeProfilingMcManus2014Dataset(ExperimentDataset):
    """McManus 2014 ribosome profiling of diploid S288C: RPF and mRNA counts per gene."""

    organism = Organism.scerevisiae
    #: Every record is the unperturbed reference strain: the two differ by replicate.
    has_gene_perturbations = False

    def __init__(
        self,
        root: str = "data/torchcell/ribosome_profiling_mcmanus2014",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        genome: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset. ``genome`` is accepted for the registry's uniform
        constructor and never read: no identifier is resolved at load time.
        """
        self.genome = genome
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return RibosomeProfilingTranslationExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return RibosomeProfilingTranslationExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """Table S5, the one released workbook."""
        return [TABLE_S5_NAME]

    def download(self) -> None:
        """Link Table S5 from the raw mirror after verifying its pins."""
        check_manifest_pin(
            TABLE_S5_NAME,
            manifest_sha256(load_manifest(), TABLE_S5_NAME),
            TABLE_S5_SHA256,
        )
        os.makedirs(self.raw_dir, exist_ok=True)
        link_verified(
            raw_mirror_dir() / TABLE_S5_NAME,
            osp.join(self.raw_dir, TABLE_S5_NAME),
            TABLE_S5_SHA256,
        )

    def create_experiment(  # type: ignore[override]
        self, rows: list[TableRow], replicate: Replicate
    ) -> tuple[
        RibosomeProfilingTranslationExperiment,
        RibosomeProfilingTranslationExperimentReference,
        Publication,
    ]:
        """One replicate's record. The reference is the same culture's own profile:
        the strain is the reference strain, and the release states no aggregate over
        the two replicates to put in its place.
        """
        profile = phenotype(rows, replicate)
        experiment = RibosomeProfilingTranslationExperiment(
            dataset_name=self.name,
            genotype=Genotype(perturbations=[]),
            environment=environment(),
            phenotype=profile,
        )
        reference = RibosomeProfilingTranslationExperimentReference(
            dataset_name=self.name,
            genome_reference=genome_reference(),
            environment_reference=environment(),
            phenotype_reference=profile.model_copy(),
        )
        return experiment, reference, publication()

    @post_process
    def process(self) -> None:
        """Read Table S5, write one record per S. cerevisiae parental replicate.

        The workbook in ``raw/`` is verified against its sha256 pin before any row is
        read; a mismatch raises ``RawSha256MismatchError`` and no store is written.
        """
        verify_raw_files(self.raw_dir, {TABLE_S5_NAME: TABLE_S5_SHA256})
        rows = read_table_s5(osp.join(self.raw_dir, TABLE_S5_NAME))
        ledger = build_ledger(rows, self.name)

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        replicates: tuple[Replicate, ...] = ("A", "B")
        # LIFO exit: the interned txn commits before the records txn (crash safety).
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for idx, replicate in enumerate(replicates):
                experiment, reference, pub = self.create_experiment(rows, replicate)
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, reference, pub, itxn),
                )
        env.close()
        interned_env.close()
        log.info(
            "McManus2014: %d gene rows, %d of %d count cells stored in %d records; "
            "%d sample records held out",
            ledger.n_gene_rows,
            ledger.n_count_cells_stored,
            ledger.n_count_cells_released,
            ledger.n_records_stored,
            ledger.n_sample_records_released - ledger.n_records_stored,
        )
        with open(osp.join(self.preprocess_dir, "build_ledger.json"), "w") as handle:
            handle.write(ledger.model_dump_json(indent=2))
        with open(osp.join(self.preprocess_dir, "sourced_values.json"), "w") as handle:
            json.dump(
                {
                    key: value.model_dump(mode="json")
                    for key, value in sorted(SOURCED.items())
                },
                handle,
                indent=2,
                ensure_ascii=False,
            )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df


def verify_build(dataset_root: str, data_root: str | None = None) -> Any:
    """L0-L3 report for a built store (``build_dataset_lmdb --verify`` calls this)."""
    from torchcell.verification import runners

    return runners.verify_ribosome_profiling_dataset(
        "ribosome_profiling_mcmanus2014",
        data_root if data_root is not None else os.environ["DATA_ROOT"],
        abs_root=dataset_root,
    )
