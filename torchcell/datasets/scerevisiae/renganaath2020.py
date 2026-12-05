# torchcell/datasets/scerevisiae/renganaath2020
# [[torchcell.datasets.scerevisiae.renganaath2020]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/renganaath2020
# Test file: tests/torchcell/datasets/scerevisiae/test_renganaath2020.py
"""Renganaath 2020: barcode counts of natural promoter variants in a pooled MPRA.

Renganaath, Cheung, Day, Kosuri, Kruglyak and Albert, "Systematic identification of
cis-regulatory variants that cause gene expression differences in a yeast cross",
eLife 2020;9:e62669 (doi 10.7554/eLife.62669).

What is stored
==============

Two oligo libraries carry BY and RM alleles of promoter fragments in front of a yEGFP
reporter on a CEN/ARS plasmid, each construct tagged by random barcodes in the
reporter's transcript. Each pooled culture's reporter RNA and plasmid DNA were
sequenced over the barcode, and Supplementary file 2 (``si/si9.xls``) releases, per
oligo and per sample, the reads summed over the oligo's barcodes in DNA and in RNA.

One record is ONE oligo in ONE released sample: its RNA count, its DNA count, the
library (the sheet), the sample label (the column), and on the genotype the oligo's
released sequence from Supplementary file 1 (``si/si8.xlsx``).

==========  ======  =======  =========  ====================
sheet       oligos  samples  records    with an empty DNA cell
==========  ======  =======  =========  ====================
TSS          6,463       14     90,482  12,926 (2 samples)
Upstream     9,592        6     57,552  19,184 (2 samples)
total       16,055       20    148,034  32,110
==========  ======  =======  =========  ====================

Nothing is collapsed and nothing is filled. The paper sums technical replicates and
substitutes another sample's DNA counts where a DNA library failed ("We replaced these
DNA counts with those from one other sample from the same batch"); the release carries
neither step, so the four technical-replicate columns are four samples here and an
empty DNA cell is ``dna_count=None`` beside a typed gap. A count of 0 is stored as 0.

What the release carries that is not a record here
==================================================

- 1,038 oligos of the 17,093 in the design (Supplementary file 1) have no row in the
  count file (748 of the 7,211 ``firstTileUTR`` TSS oligos and 290 of the 9,882
  ``singleVariantTiles`` Upstream oligos), so the release holds no count for them.
  The paper accounts for most of them: "In the TSS library, these barcodes tagged 6565
  oligos, which was 91% of all designed TSS oligos. In the Upstream library, the
  barcodes tagged 9646 oligos, representing 98% of the design." The count file lists
  6,463 TSS and 9,592 Upstream oligos, so 102 TSS and 54 Upstream oligos that the
  annotation run tagged also have no row; the release does not say why, and nothing
  is inferred for them.
- The limma statistics computed FROM these counts (Figure 2 source data, 3,035 TSS and
  4,469 Upstream allele contrasts; Figure 6 source data, 342 epistasis tests;
  Supplementary file 3, 6,362 variant rows; Figure 3 source data, 5,832 variants) are
  a contrast between two oligos, not a measurement of one construct. They are not
  loaded: no served leaf holds an allelic contrast of two reporter constructs, and the
  counts they were fitted to are stored in full.

Identity
========

``sequence_id`` and ``promoter_variant_id`` are the released ``oligoID``, verbatim.
``promoter_sequence`` is the design table's ``sequence`` cell, verbatim: the string
the authors designed, including the cloning-site bases it starts with (``GGCGCGCC`` on
16,693 oligos, ``ACCGATTT`` on the 400 ``control`` oligos, measured on the 17,093
design rows). The release does not state where the promoter fragment sits inside that
string, so the variable-region span is left unset rather than inferred. No genome is
consulted: the design table's gene, coordinate and allele columns stay in the release.
"""

from __future__ import annotations

import logging
import os
import os.path as osp
import pickle
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import lmdb
import pandas as pd
from tqdm import tqdm

from torchcell.data import ExperimentDataset, Organism, post_process, verify_raw_files
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.schema import (
    ComponentDefinition,
    Compound,
    Concentration,
    ConcentrationUnit,
    Environment,
    Experiment,
    ExperimentReference,
    Genotype,
    Localization,
    Media,
    MediaComponent,
    MediaComponentRole,
    PooledBarcodeMpraExperiment,
    PooledBarcodeMpraExperimentReference,
    PooledBarcodeMpraPhenotype,
    Publication,
    ReferenceGenome,
    Temperature,
    VariablePromoterReporterPerturbation,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import sha256_file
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

CITATION_KEY = "renganaathSystematicIdentificationCisregulatory2020"
PAPER_DOI = "10.7554/eLife.62669"
PAPER_PMID = "33179598"
PAPER_TITLE = (
    "Systematic identification of cis-regulatory variants that cause gene expression "
    "differences in a yeast cross"
)
DATASET_ROOT_REL = "data/torchcell/pooled_barcode_mpra_renganaath2020"

#: Supplementary file 2, "Oligo counts per replicate" (elife-62669-supp2.xls).
COUNTS_NAME = "si9.xls"
COUNTS_REL = f"si/{COUNTS_NAME}"
COUNTS_SHA256 = "14204570070934b57cdc69812973ceb9b4e77e341652ab130fb3b63da4aa9e4e"
#: Supplementary file 1, "Oligo design" (elife-62669-supp1.xlsx).
DESIGN_NAME = "si8.xlsx"
DESIGN_REL = f"si/{DESIGN_NAME}"
DESIGN_SHA256 = "5474322dc063227fed45e62111da8d1cf34161aff800c8a70901fc948e0b65ff"
#: Supplementary file 7, the GenBank map of a finished library plasmid. Not read by the
#: build; named by the placement gap as the artifact that would close it.
PLASMID_MAP_REL = "si/si14.txt"
PLASMID_MAP_SHA256 = "3d58190b52191d9436a5337c0179bd134add8f8eb096fd14dc2429207c045af9"

#: The raw files the loader reads, with the sha256 each build verifies.
RAW_FILES: dict[str, str] = {COUNTS_NAME: COUNTS_SHA256, DESIGN_NAME: DESIGN_SHA256}
RAW_RELPATHS: dict[str, str] = {COUNTS_NAME: COUNTS_REL, DESIGN_NAME: DESIGN_REL}

#: The count workbook's sheets, in release order, with the released row and sample
#: counts of each. The sheet name is the library label a record carries.
LIBRARIES: dict[str, tuple[int, int]] = {"TSS": (6463, 14), "Upstream": (9592, 6)}
EXPECTED_DESIGN_ROWS = 17093
EXPECTED_RECORDS = 148034
EXPECTED_EMPTY_DNA_RECORDS = 32110

OLIGO_COLUMN = "oligoID"
SEQUENCE_COLUMN = "sequence"
DNA_PREFIX = "DNA_"
RNA_PREFIX = "RNA_"

REPORTER_GENE = "yEGFP"
#: The reporter's identity: a CURIE in the namespace of the plasmid the paper's Key
#: resources table names as the gene's source, since the added gene is heterologous
#: and has no yeast systematic name.
REPORTER_IDENTIFIER = "addgene8728:yEGFP"
REPORTER_SOURCE_ORGANISM = "Aequorea victoria"
LOCALIZATION = Localization.episomal_replicon
REPLICON_STATEMENT = "CEN/ARS"
#: The promoter context each library's oligo sits in, in the paper's words: the two
#: libraries are two constructs, so the same oligo string would be another promoter in
#: the other one.
SCAFFOLDS: dict[str, str] = {
    "TSS": "RCP83 TSS library: fragment immediately upstream of the yEGFP ORF",
    "Upstream": (
        "RCP83 Upstream library: fragment upstream of an invariant HIS3 minimal "
        "promoter and the yEGFP ORF"
    ),
}
CONSTRUCT_NAMES: dict[str, str] = {
    "TSS": "RCP83 yEGFP barcoded reporter plasmid, TSS library",
    "Upstream": "RCP83 yEGFP barcoded reporter plasmid, Upstream library",
}
STRAIN = "BY (YLK1879)"
TEMPERATURE_C = 30.0

COUNT_UNITS = (
    "sequencing reads of the sample's barcode library (RNA: reporter cDNA; DNA: "
    "plasmid DNA) that perfectly match a barcode assigned to this oligo in the "
    "annotation run, summed over all of the oligo's barcodes; raw counts, not "
    "normalized for library size"
)

_PAPER = Provenance(
    source_uri="paper.md",
    citation_key=CITATION_KEY,
    sha256="d58085183efce8411b59e85ea8eee528062d3b00bb90a4cb2e46f7370dc58bd7",
    method="MinerU OCR of the published PDF (mirror)",
)


def _sv(value: object, quote: str, note: str | None = None) -> SourcedValue:
    return SourcedValue(value=value, provenance=_PAPER, quote=quote, note=note)


_MEDIUM_QUOTE = (
    "YNB (MSG) + glucose + G418 medium was prepared as follows: dissolve 6.7 g YNB "
    "without amino acids and without** $NH_{4}SO_{4}$ **and 1 g monosodium glutamate "
    "in 900 mL** $H_{2}O$ **, autoclave, let cool to room temperature, add 100 mL "
    "sterile glucose (20%), add 1 mL G418 (1,000X)."
)

#: Every schema value this loader hardcodes, each with the verbatim quote behind it.
SOURCED_VALUES: dict[str, SourcedValue] = {
    "strain": _sv(
        STRAIN,
        "We used a prototrophic yeast laboratory strain BY (MAT**a**) without "
        "resistance cassettes (YLK1879) (Bloom et al., 2013).",
        note=(
            "the Key resources table lists the strain background as BY4741; the "
            "Methods sentence is the one that names the strain used, and it is "
            "stored as written. BY's identifiers are written against S288C"
        ),
    ),
    "replicon": _sv(
        REPLICON_STATEMENT,
        "Plasmids carried a CEN/ARS origin of replication and an ADH1 terminator "
        "downstream of the reporter constructs.",
    ),
    "reporter": _sv(
        REPORTER_GENE,
        "we placed the promoter fragment library upstream of a fluorescent yEGFP gene "
        "on a plasmid",
        note=(
            "the Key resources table gives the gene's source as pKT0127 (Addgene "
            "plasmid #8728), species Aequorea victoria"
        ),
    ),
    "scaffolds": _sv(
        SCAFFOLDS,
        "For the TSS library, the designed promoter fragments were inserted "
        "immediately upstream of the yEGFP ORF. For the Upstream library, an "
        "invariant HIS3 minimal promoter was inserted between the oligo sequences "
        "and the yEGFP ORF (Sharon et al., 2012).",
    ),
    "readout": _sv(
        "barcode reads in reporter RNA and plasmid DNA",
        "We included random 20 bp barcodes downstream of the yEGFP gene, such that "
        "the barcodes were transcribed as part of the yEGFP mRNA.",
        note=(
            "the reporter is read as mRNA, not as fluorescence: 'we measured reporter "
            "gene expression by quantifying yEGFP mRNA instead of fluorescence signal'"
        ),
    ),
    "count_units": _sv(
        COUNT_UNITS,
        "In each sample, we counted the number of reads that contained a unique "
        "barcode. Only barcodes that had been previously observed in the annotation "
        "runs were retained. Barcode reads that did not perfectly match the "
        "annotation were excluded.",
        note=(
            "the per-oligo sum is the paper's 'summed RNA counts of all barcodes "
            "assigned to a given oligo'; Supplementary file 2 is titled 'Oligo counts "
            "per replicate'"
        ),
    ),
    "missing_dna": _sv(
        "DNA counts absent for two TSS and two Upstream samples",
        "For two out of twelve TSS samples and two out of six Upstream samples, DNA "
        "counts were unavailable. We replaced these DNA counts with those from one "
        "other sample from the same batch (Table 1 – Source Data 1).",
        note=(
            "the count file leaves those four DNA columns empty rather than carrying "
            "the substituted counts, and the loader stores the empty cell as a gap"
        ),
    ),
    "media": _sv("YNB (MSG) + glucose + G418", _MEDIUM_QUOTE),
    "temperature": _sv(
        TEMPERATURE_C,
        "Resuspended cells were added to 100 mL medium per replicate and grown at** "
        "$30^{\\circ}\\mathrm{C}$ **to an** $\\mathrm{OD}_{600}$ **of 0.4–0.5.",
        note=(
            "stated for Protocol 1. Protocol 2 ('Aliquots of 500 million cells were "
            "inoculated in 650 mL of growth medium and grown to** "
            "$\\mathrm{OD}_{600} = 0.4$ **') does not restate a temperature, and "
            "the release does not say which growth protocol each sample followed "
            "beyond its PCR columns; 30 C is the only "
            "growth temperature the paper states for yeast and is used for every "
            "sample. Flagged for review as a documented representative"
        ),
    ),
}

_PCT = ConcentrationUnit.percent_w_v
_GL = ConcentrationUnit.g_per_l

YNB_MSG_GLUCOSE_G418 = Media(
    name="YNB (MSG) + glucose + G418",
    state="liquid",
    is_synthetic=True,
    base_medium=None,
    components=[
        MediaComponent(
            compound=Compound(
                name="yeast nitrogen base (w/o amino acids and ammonium sulfate)"
            ),
            role=MediaComponentRole.other,
            concentration=Concentration(value=6.7, unit=_GL),
            definition=ComponentDefinition.composition_deferred,
            provenance=[SOURCED_VALUES["media"]],
            note="6.7 g in a final volume of 1 L (900 mL water plus 100 mL glucose); "
            "the amount is stored as the paper writes it, although 6.7 g/L is the "
            "usual amount of YNB WITH ammonium sulfate",
        ),
        MediaComponent(
            compound=resolved_compound("monosodium L-glutamate"),
            role=MediaComponentRole.nitrogen_source,
            concentration=Concentration(value=1.0, unit=_GL),
            provenance=[SOURCED_VALUES["media"]],
        ),
        MediaComponent(
            compound=resolved_compound("D-glucose"),
            role=MediaComponentRole.carbon_source,
            concentration=Concentration(value=2.0, unit=_PCT),
            provenance=[SOURCED_VALUES["media"]],
            note="100 mL of 20% glucose in a final volume of 1 L",
        ),
        MediaComponent(
            compound=resolved_compound("G418 (geneticin)"),
            role=MediaComponentRole.selection_agent,
            concentration=None,
            provenance=[SOURCED_VALUES["media"]],
            note="'1 mL G418 (1,000X)': the paper states the dilution and not the "
            "stock or working concentration, so none is stored; selects the "
            "plasmid's kanMX cassette",
        ),
    ],
    provenance=[SOURCED_VALUES["media"]],
)
"""The defined liquid medium every MPRA culture grew in."""


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/<citation key>/``, the deposit this loader reads."""
    base = data_root or os.environ["DATA_ROOT"]
    return Path(base) / "torchcell-raw" / CITATION_KEY


def _released_count(cell: object, where: str) -> int | None:
    """One count cell: an integer as released, or ``None`` for an empty cell."""
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return None
    if isinstance(cell, bool) or not isinstance(cell, (int, float)):
        raise ValueError(f"{where}: count cell is not a number: {cell!r}")
    if cell != int(cell) or cell < 0:
        raise ValueError(f"{where}: count cell is not a non-negative integer: {cell!r}")
    return int(cell)


def read_design(design_path: Path) -> dict[str, str]:
    """``{oligoID: sequence}`` for every row of the design table, verbatim."""
    table = pd.read_excel(
        design_path, usecols=[OLIGO_COLUMN, SEQUENCE_COLUMN], dtype=str
    )
    if len(table) != EXPECTED_DESIGN_ROWS:
        raise ValueError(
            f"design table has {len(table)} rows, expected {EXPECTED_DESIGN_ROWS}"
        )
    if table[OLIGO_COLUMN].duplicated().any():
        raise ValueError("design table repeats an oligoID")
    return dict(zip(table[OLIGO_COLUMN], table[SEQUENCE_COLUMN], strict=True))


def read_counts(counts_path: Path) -> pd.DataFrame:
    """One row per (oligo, sample) cell pair of the count workbook, in release order.

    Columns: ``library_id`` (the sheet), ``sequence_id`` (``oligoID``),
    ``replicate_id`` (the column label with its ``RNA_`` / ``DNA_`` prefix removed),
    ``rna_count`` and ``dna_count`` (nullable integers; an empty cell is ``<NA>``).
    Every sheet must carry the same sample labels under both prefixes, and the sheet
    and row counts are checked against the release.
    """
    sheets = pd.read_excel(counts_path, sheet_name=None, dtype=object)
    if list(sheets) != list(LIBRARIES):
        raise ValueError(
            f"count workbook sheets are {list(sheets)}, expected {list(LIBRARIES)}"
        )
    rows: list[tuple[str, str, str, int | None, int | None]] = []
    for library, sheet in sheets.items():
        n_oligos, n_samples = LIBRARIES[library]
        columns = [str(c) for c in sheet.columns]
        if columns[0] != OLIGO_COLUMN:
            raise ValueError(f"{library}: first column is {columns[0]!r}")
        dna = [c[len(DNA_PREFIX) :] for c in columns[1:] if c.startswith(DNA_PREFIX)]
        rna = [c[len(RNA_PREFIX) :] for c in columns[1:] if c.startswith(RNA_PREFIX)]
        if len(dna) + len(rna) != len(columns) - 1:
            raise ValueError(f"{library}: a column is neither DNA_ nor RNA_")
        if sorted(dna) != sorted(rna) or len(set(rna)) != len(rna):
            raise ValueError(f"{library}: DNA and RNA sample labels differ")
        if len(sheet) != n_oligos or len(rna) != n_samples:
            raise ValueError(
                f"{library}: {len(sheet)} oligos x {len(rna)} samples, expected "
                f"{n_oligos} x {n_samples}"
            )
        if sheet[OLIGO_COLUMN].duplicated().any():
            raise ValueError(f"{library}: the sheet repeats an oligoID")
        for record in sheet.to_dict(orient="records"):
            oligo = str(record[OLIGO_COLUMN])
            for sample in rna:
                where = f"{library}/{oligo}/{sample}"
                rows.append(
                    (
                        library,
                        oligo,
                        sample,
                        _released_count(record[RNA_PREFIX + sample], where),
                        _released_count(record[DNA_PREFIX + sample], where),
                    )
                )
    frame = pd.DataFrame(
        rows,
        columns=["library_id", "sequence_id", "replicate_id", "rna_count", "dna_count"],
    )
    return frame.astype({"rna_count": "Int64", "dna_count": "Int64"})


def environment() -> Environment:
    """YNB (MSG) + glucose + G418 at 30 C, with no environmental edit."""
    return Environment(
        media=YNB_MSG_GLUCOSE_G418,
        temperature=Temperature(value=TEMPERATURE_C),
        aerobicity="aerobic",
    )


def placement_gap() -> ProvenanceGap:
    """The typed absence of per-construct plasmid bytes in the construct store.

    The release DOES carry a plasmid map: Supplementary file 7 is the GenBank record of
    one finished library plasmid, "In place of the library, the sequence contains an
    example promoter fragment". Turning it into a contig per oligo (swap the example
    fragment for the oligo's, per library) is artifact-tier work that has not been
    done, so the gap is recoverable and names the file that closes it.
    """
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.deferred_pending_source_review,
        looked_in=_PAPER,
        resolve_with=Provenance(
            source_uri=f"$DATA_ROOT/torchcell-raw/{CITATION_KEY}/{PLASMID_MAP_REL}",
            citation_key=CITATION_KEY,
            sha256=PLASMID_MAP_SHA256,
        ),
        note=(
            "Supplementary file 7 releases the map of one finished plasmid with an "
            "example promoter fragment; no per-oligo contig is deposited in the "
            "construct store yet. The oligo's released sequence is on the record"
        ),
    )


def genotype(library: str, oligo_id: str, sequence: str) -> Genotype:
    """The construct: the yEGFP reporter whose promoter carries this oligo."""
    return Genotype(
        perturbations=[
            VariablePromoterReporterPerturbation(
                systematic_gene_name=REPORTER_IDENTIFIER,
                gene_namespace="scerevisiae_s288c_sgd_systematic",
                perturbed_gene_name=REPORTER_GENE,
                source_organism=REPORTER_SOURCE_ORGANISM,
                is_heterologous=True,
                localization=LOCALIZATION,
                replicon_statement=REPLICON_STATEMENT,
                construct_name=CONSTRUCT_NAMES[library],
                placement=None,
                provenance_gaps=[placement_gap()],
                promoter_variant_id=oligo_id,
                promoter_sequence=sequence,
                scaffold_name=SCAFFOLDS[library],
            )
        ]
    )


def empty_count_gap(field: str, library: str, replicate_id: str) -> ProvenanceGap:
    """The typed gap of a count cell the release leaves empty."""
    prefix = DNA_PREFIX if field == "dna_count" else RNA_PREFIX
    return ProvenanceGap(
        field=field,
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=Provenance(
            source_uri=f"$DATA_ROOT/torchcell-raw/{CITATION_KEY}/{COUNTS_REL}",
            citation_key=CITATION_KEY,
            sha256=COUNTS_SHA256,
            page=f"sheet {library}, column {prefix}{replicate_id}",
        ),
        note=(
            "the release lists this oligo and leaves this sample's cell empty: the "
            "library was not counted ('For two out of twelve TSS samples and two out "
            "of six Upstream samples, DNA counts were unavailable'). The paper's "
            "analysis substituted another sample's counts; the release does not carry "
            "the substitute and none is stored"
        ),
    )


def phenotype(
    library: str,
    oligo_id: str,
    replicate_id: str,
    rna_count: int | None,
    dna_count: int | None,
) -> PooledBarcodeMpraPhenotype:
    """One oligo's released counts in one sample, an empty cell as a typed gap."""
    gaps = [
        empty_count_gap(field, library, replicate_id)
        for field, value in (("rna_count", rna_count), ("dna_count", dna_count))
        if value is None
    ]
    return PooledBarcodeMpraPhenotype(
        rna_count=rna_count,
        dna_count=dna_count,
        sequence_id=oligo_id,
        library_id=library,
        replicate_id=replicate_id,
        reporter_gene=REPORTER_GENE,
        count_units=COUNT_UNITS,
        provenance_gaps=gaps,
    )


@register_dataset
class PooledBarcodeMpraRenganaath2020Dataset(ExperimentDataset):
    """Renganaath 2020 MPRA: 148,034 oligo-by-sample RNA and DNA barcode counts."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = DATASET_ROOT_REL,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset; no genome is needed (the genotype is a construct)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return PooledBarcodeMpraExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return PooledBarcodeMpraExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The count workbook and the oligo design table."""
        return list(RAW_FILES)

    def download(self) -> None:
        """Copy the two raw-mirror files into ``raw_dir`` and verify each sha256."""
        os.makedirs(self.raw_dir, exist_ok=True)
        mirror = raw_mirror_dir()
        for name, relpath in RAW_RELPATHS.items():
            dest = Path(self.raw_dir) / name
            if dest.exists():
                continue
            src = mirror / relpath
            if not src.exists():
                raise RuntimeError(f"raw mirror file not found: {src}")
            if sha256_file(src) != RAW_FILES[name]:
                raise RuntimeError(f"{src} does not have the recorded sha256")
            shutil.copy2(src, dest)
            log.info("copied %s (sha256 %s)", dest, RAW_FILES[name])

    @post_process
    def process(self) -> None:
        """Build one record per released (oligo, sample) and write the LMDB."""
        verify_raw_files(self.raw_dir, RAW_FILES)
        sequences = read_design(Path(self.raw_dir) / DESIGN_NAME)
        counts = read_counts(Path(self.raw_dir) / COUNTS_NAME)
        if len(counts) != EXPECTED_RECORDS:
            raise ValueError(
                f"{len(counts)} (oligo, sample) cells, expected {EXPECTED_RECORDS}"
            )
        n_empty_dna = int(counts["dna_count"].isna().sum())
        if n_empty_dna != EXPECTED_EMPTY_DNA_RECORDS:
            raise ValueError(
                f"{n_empty_dna} empty DNA cells, expected {EXPECTED_EMPTY_DNA_RECORDS}"
            )
        env = environment()
        publication = Publication(
            pubmed_id=PAPER_PMID,
            pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{PAPER_PMID}/",
            doi=PAPER_DOI,
            doi_url=f"https://doi.org/{PAPER_DOI}",
        )
        genome_reference = ReferenceGenome(
            species="Saccharomyces cerevisiae",
            strain=STRAIN,
            assembly_set=SGD_S288C_R64,
            assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
        )
        pub_dump = publication.model_dump()
        genotypes: dict[tuple[str, str], Genotype] = {}

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        lmdb_env = lmdb.open(osp.join(self.processed_dir, "lmdb"), map_size=int(1e12))
        with lmdb_env.begin(write=True) as txn:
            for index, row in enumerate(
                tqdm(
                    counts.itertuples(index=False),
                    total=len(counts),
                    desc="renganaath2020",
                )
            ):
                library = str(row.library_id)
                oligo_id = str(row.sequence_id)
                key = (library, oligo_id)
                if key not in genotypes:
                    genotypes[key] = genotype(library, oligo_id, sequences[oligo_id])
                measured = phenotype(
                    library,
                    oligo_id,
                    str(row.replicate_id),
                    None if pd.isna(row.rna_count) else int(cast(int, row.rna_count)),
                    None if pd.isna(row.dna_count) else int(cast(int, row.dna_count)),
                )
                experiment = PooledBarcodeMpraExperiment(
                    dataset_name=self.name,
                    genotype=genotypes[key],
                    environment=env,
                    phenotype=measured,
                )
                reference = PooledBarcodeMpraExperimentReference(
                    dataset_name=self.name,
                    genome_reference=genome_reference,
                    environment_reference=env.model_copy(),
                    phenotype_reference=measured,
                )
                txn.put(
                    f"{index}".encode(),
                    pickle.dumps(
                        {
                            "experiment": experiment.model_dump(),
                            "reference": reference.model_dump(),
                            "publication": pub_dump,
                        }
                    ),
                )
        lmdb_env.close()
        counts.to_csv(osp.join(self.preprocess_dir, "data.csv"), index=False)
        log.info("Wrote %d Renganaath 2020 MPRA records to LMDB", len(counts))

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing happens inside ``process`` for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is inline in ``process`` for this dataset."""
        raise NotImplementedError


def run_verification(data_root: str | None = None) -> Any:
    """Run the pooled barcode-count MPRA verifier (L0-L4) on the built dev LMDB."""
    from torchcell.verification.runners import (
        _write_report,
        verify_pooled_barcode_mpra_dataset,
    )

    base = data_root or os.environ["DATA_ROOT"]
    root = osp.join(base, DATASET_ROOT_REL)
    report = verify_pooled_barcode_mpra_dataset(
        "pooled_barcode_mpra_renganaath2020", base, abs_root=root
    )
    _write_report(report, osp.join(root, "preprocess"))
    return report
