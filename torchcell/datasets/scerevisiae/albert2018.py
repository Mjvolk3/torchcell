# torchcell/datasets/scerevisiae/albert2018
# [[torchcell.datasets.scerevisiae.albert2018]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/albert2018
# Test file: tests/torchcell/datasets/scerevisiae/test_albert2018.py
"""Albert 2018 bulk RNA-seq of 1,012 BY x RM segregants (eLife 7:e35471,
doi:10.7554/eLife.35471; citation key ``albertGeneticsTransregulatoryVariation2018``).

One record per segregant: its released transcriptome (5,720 transcripts) and its
released whole-genome-sequencing genotype (42,052 markers). Three eLife source-data
files are read, each pinned by sha256:

- Source data 1 (``elife-35471-data1-v2.zip``, member ``SI_Data_01_expressionValues.txt``):
  1,012 rows x 5,720 transcripts of ``log2(TPM + 0.5)``.
- Source data 2 (``elife-35471-data2-v2.xlsx``): batch and growth covariate per segregant.
- Source data 3 (``elife-35471-data3-v2.zip``, member ``SI_Data_03_genotypes.txt``):
  1,012 rows x 42,052 markers, ``-1`` = BY, ``1`` = RM.

GENOTYPE (``SegregantGenotype``, a haplotype mosaic against two sha256-pinned parent
assemblies). Parent 1 is BY (released ``-1``), pinned to the SGD R64-4-1 reference
sequence; parent 2 is RM (released ``1``), pinned to the RM11-1a member (Peter 2018 id
``AAA``) of the 1011 assemblies tarball, exactly as Bloom 2019 and Boocock 2025 pin the
same two strains. The released hard calls are run-length encoded per chromosome with
posterior 1.0 and the encoding is re-expanded and compared to the released row before a
record is written. All 42,052 released markers are encoded, not the 11,530 the paper
collapses them to for mapping. ``cross`` is ``BYxRM``, the label the release's own
sample names carry (``A01_01-A01-A1-BYxRM_eQTL_10-H6``); ``segregant_id`` is the row
label of Source data 3 (``A01_01``), which is the first token of the Source data 1 and
Source data 2 row labels (asserted row by row).

PHENOTYPE (``RNASeqExpressionPhenotype``). The release prints ``log2(TPM + 0.5)``; the
leaf stores TPM, so ``expression_tpm = 2 ** released - 0.5`` (``tpm_from_released``),
tagged ``measurement_type = "rnaseq_tpm_from_released_log2_tpm_plus_half"``. The offset
is the Methods' and is confirmed by the file: its minimum is exactly ``-1.0`` =
``log2(0.5)`` (39,079 cells, a TPM of 0), and the inverted TPM of every segregant sums
to just under 1e6 (the 993 removed transcripts hold the rest). ``released_from_tpm`` is
the inverse; ``log2(tpm + 0.5)`` returns the released float within 2.3e-16 on every one
of the 5,788,640 cells (bit-identical on 99.14 percent), which the build asserts within
``ROUND_TRIP_TOLERANCE``. ``expression_count`` is None with a typed gap: the release
carries no read counts. Transcript names are stored as released.

REFERENCE. A segregant panel has no wild type and the release profiles neither parent,
so ``phenotype_reference`` is the panel mean TPM per transcript over the 1,012
segregants (the Caudal 2024 population-mean precedent), a value DERIVED from the
released rows. ``genome_reference`` is S288C (the coordinate system of the markers).

ENVIRONMENT. Liquid YNB with ammonium sulfate, without amino acids, 2 percent glucose
(the library ``SM`` object restated with the paper's recipe sentence), 30 C.

NOT STORED AS RECORDS. Source data 2's two covariates (experimental batch, and the
maximum minus minimum OD of the culture) are technical covariates of the sample, not a
phenotype class of the schema; they are checked against the other two files and written
with the released sample labels to ``preprocess/data.csv``. The paper's derived tables
(Source data 4 to 14: eQTLs, heritability, hotspots) are analyses, not measurements.

Schema: ``SegregantRNASeqExpressionExperiment`` pairs the existing RNA-seq leaf with
the existing ``SegregantGenotype``; see the schema-change record
``database/schema_changes/*segregant-rnaseq-expression-experiment*.json``.
"""

from __future__ import annotations

import logging
import math
import os
import os.path as osp
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from torchcell.data import (
    ExperimentDataset,
    Organism,
    check_manifest_pin,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.media import SM, restated
from torchcell.datamodels.pydant import ModelStrict
from torchcell.datamodels.schema import (
    ArtifactRef,
    Environment,
    Experiment,
    ExperimentReference,
    Media,
    Publication,
    ReferenceGenome,
    RNASeqExpressionPhenotype,
    SegregantGenotype,
    SegregantParent,
    SegregantRNASeqExpressionExperiment,
    SegregantRNASeqExpressionExperimentReference,
    Temperature,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.datasets.scerevisiae.bloom2019 import (
    PARENT_PETER_ID,
    Marker,
    ParentAssemblyRefs,
    encode_blocks,
    expand_blocks,
)
from torchcell.literature.manifest import Manifest
from torchcell.sequence import GeneSet
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
)
from torchcell.sequence.genome.scerevisiae import SCerevisiaeGenome
from torchcell.verification.report import Provenance
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #
CITATION_KEY = "albertGeneticsTransregulatoryVariation2018"
PAPER_DOI = "10.7554/eLife.35471"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
LIBRARY_DIR_REL = f"torchcell-library/{CITATION_KEY}"
#: sha256 of the MinerU ``paper.md`` in the library mirror; every quote below is a
#: verbatim substring of those bytes.
PAPER_MD_SHA256 = "de20adc5a14c7b5432c2f1b1adb38ada38abafc17ece6d1ed673bfa54e93de08"

#: Source data 1: expression values. The zip holds one tab-separated member.
EXPRESSION_FILENAME = "elife-35471-data1-v2.zip"
EXPRESSION_REL = f"data/{EXPRESSION_FILENAME}"
EXPRESSION_SHA256 = "dd1848e3c885a3c76ddcbf4aa251edcb8452bce7236bbbbfc04887667539cfe1"
EXPRESSION_URL = f"https://cdn.elifesciences.org/articles/35471/{EXPRESSION_FILENAME}"
EXPRESSION_MEMBER = "SI_Data_01_expressionValues.txt"

#: Source data 2: batch and growth covariates, one worksheet.
COVARIATES_FILENAME = "elife-35471-data2-v2.xlsx"
COVARIATES_REL = f"data/{COVARIATES_FILENAME}"
COVARIATES_SHA256 = "0cc213a298bf18305e67aa3f7918505ab364d893074c7718994882a14e11bcfa"
COVARIATES_URL = f"https://cdn.elifesciences.org/articles/35471/{COVARIATES_FILENAME}"
COVARIATES_SHEET = "SI_Data_02_covariates"
COVARIATES_HEADER = ("segregant", "batch", "OD_covariate")

#: Source data 3: genotypes. The zip holds one tab-separated member.
GENOTYPES_FILENAME = "elife-35471-data3-v2.zip"
GENOTYPES_REL = f"data/{GENOTYPES_FILENAME}"
GENOTYPES_SHA256 = "5638f44f5ae159469e7ce28471835ced6bedbf1d25d80c07b9fd79bc4c86edc7"
GENOTYPES_URL = f"https://cdn.elifesciences.org/articles/35471/{GENOTYPES_FILENAME}"
GENOTYPES_MEMBER = "SI_Data_03_genotypes.txt"

#: Released shape, counted in the files (not quoted from the abstract).
N_SEGREGANTS = 1012
N_TRANSCRIPTS = 5720
N_MARKERS = 42052
EXPECTED_RECORDS = N_SEGREGANTS

#: The cross label the release's own sample names carry
#: (``<segregant>-<plate>-<well>-BYxRM_eQTL_<batch>-<well>``).
CROSS = "BYxRM"
BATCH_LABEL_PREFIX = "BYxRM_eQTL_"
#: Released genotype code -> ``HaplotypeBlock.parent`` (``SOURCED["genotype_coding"]``).
RELEASED_CODE_TO_PARENT: dict[int, int] = {-1: 1, 1: 2}

MEASUREMENT_TYPE = "rnaseq_tpm_from_released_log2_tpm_plus_half"
#: Offset inside the released logarithm (``SOURCED["released_quantity"]``).
LOG_OFFSET = 0.5
#: Bound on ``|log2(stored TPM + 0.5) - released|``; the measured maximum over the
#: 5,788,640 released cells is 2.220446049250313e-16.
ROUND_TRIP_TOLERANCE = 1e-12
#: TPM of the released transcripts of one sample cannot exceed one million.
TPM_TOTAL = 1e6
GROWTH_TEMPERATURE_C = 30.0

CALL_METHOD = (
    "whole-genome-sequencing hard calls released as SI_Data_03_genotypes.txt (eLife "
    "Source data 3; -1 = BY, 1 = RM) at 42,052 markers, genotyped as described in "
    "Bloom et al. 2013 and Bloom et al. 2015; run-length encoded per chromosome with "
    "posterior 1.0 (parent 1 = BY, parent 2 = RM)"
)


def _paper_sv(value: object, quote: str, *, note: str | None = None) -> SourcedValue:
    """A SourcedValue anchored to the mirrored Albert 2018 ``paper.md``."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri="paper.md", citation_key=CITATION_KEY, sha256=PAPER_MD_SHA256
        ),
        quote=quote,
        note=note,
    )


#: The parents' genotypes as the paper prints them. The PDF text layer and the OCR both
#: render the mating-type alpha and the deletion delta of the RM genotype as ``a`` and
#: ``D`` (``MATa hoD::hphMX4 flo8D::natMX4``); the text is kept as printed, not repaired.
BY_BACKGROUND = "MATa; derived from a cross between BY4716 and BY4700"
RM_BACKGROUND = "MATa hoD::hphMX4 flo8D::natMX4 AMN1-BY; derived from RM11-1a"

# Quotes are verbatim substrings of the MinerU ``paper.md`` (LaTeX markup kept).
SOURCED: dict[str, SourcedValue] = {
    "cross": _paper_sv(
        "1012 haploid segregants of a cross between BY and RM, generated by Bloom "
        "et al. 2013",
        "We used 1012 meiotic segregants previously generated (Bloom et al., 2013) "
        "from a cross between the prototrophic yeast laboratory strain BY",
    ),
    "by_background": _paper_sv(
        BY_BACKGROUND,
        "the prototrophic yeast laboratory strain BY (MATa; derived from a cross "
        "between BY4716 and BY4700)",
    ),
    "rm_background": _paper_sv(
        RM_BACKGROUND,
        "the prototrophic vineyard strain RM (MATa hoD::hphMX4 flo8D::natMX4 AMN1-BY; "
        "derived from RM11-1a)",
        note="the printed text renders the mating-type alpha and the deletion delta "
        "as 'a' and 'D'; kept as printed. RM11-1a is Peter 2018 isolate AAA, the "
        "assembly the parent is pinned to",
    ),
    "medium": _paper_sv(
        "YNB with ammonium sulfate, without amino acids, 6.7 g/L, 2% glucose, liquid",
        "(recipe for $1 \\ 1 ; 6 . 7 \\ 9$ yeast nitrogen base with ammonium sulfate "
        "and without amino acids; "
        "$9 0 0 ~ \\mathrm { m l } ~ \\mathsf { H } _ { 2 } { \\mathsf { O } } ;$ "
        "autoclave; add $1 0 0 ~ \\mathsf { m L }$ of separately autoclaved "
        "$20 \\%$ glucose solution)",
        note="100 mL of 20% glucose in 1 L is 2% (20 g/L); the OCR prints the "
        "recipe's '1 l; 6.7 g' as '1 \\ 1 ; 6 . 7 \\ 9'",
    ),
    "temperature": _paper_sv(
        GROWTH_TEMPERATURE_C,
        "in a fresh deep well plate and continued growth at "
        "$3 0 ^ { \\circ } \\mathsf { C }$",
    ),
    "aeration": _paper_sv(
        "aerobic",
        "deep well plates sealed with Breathe-Easy membranes (Sigma Aldrich)",
        note="gas-permeable seals on shaken deep-well cultures",
    ),
    "harvest": _paper_sv(
        "cultures harvested when the plate's average OD reached 0.4",
        "Once average OD in the plate reached 0.4, we transferred the cultures to "
        "sterile Norgen nylon filter plates",
    ),
    "quantification": _paper_sv(
        "kallisto pseudoalignment to the 6713 ORF coding sequences of Ensembl R64-1-1",
        "Reads were pseudoaligned to the 6713 annotated yeast ORF coding sequences "
        "from Ensembl build R64-1-1 using kallisto v.43.0 (Bray et al., 2016).",
    ),
    "released_quantity": _paper_sv(
        "log2(TPM + 0.5)",
        "For each transcript, we computed transcripts per million reads (TPM) as a "
        "measure of expression and used "
        "$\\mathsf { l o g 2 ( T P M + 0 . 5 ) }$ for downstream analysis.",
        note="the offset the released file carries: its minimum is exactly -1.0 = "
        "log2(0.5), and 2**x - 0.5 sums to just under 1e6 per segregant",
    ),
    "released_file": _paper_sv(
        "Source data 1 holds the expression level of every transcript and segregant",
        "Source data 1. Expression values. This xlsx file contains expression levels "
        "in units of log2(TPM) for all genes and segregants.",
        note="the legend says xlsx; the released file is a zip of one tab-separated "
        "text file",
    ),
    "segregant_filter": _paper_sv(
        N_SEGREGANTS,
        "Segregants with fewer than one million reads were removed from downstream "
        "analysis, and 1012 segregants passed this filter.",
        note="an author filter applied before release; the removed segregants are "
        "not in any released file",
    ),
    "transcript_filter": _paper_sv(
        N_TRANSCRIPTS,
        "Our final dataset included 5720 transcripts, which were used for downstream "
        "analyses (Source data 1).",
        note="993 of the 6713 quantified transcripts were removed by the authors "
        "before release",
    ),
    "genotype_coding": _paper_sv(
        RELEASED_CODE_TO_PARENT,
        'BY (i.e. reference) alleles are denoted by $" - 1 "$ . RM alleles are '
        "denoted by ‘1’.",
    ),
    "markers": _paper_sv(
        N_MARKERS,
        "The 1012 segregants used for this study were genotyped at 42,052 highly "
        "reliable markers, which are a subset of the total 48,254 sequence "
        "differences between BY and RM.",
    ),
    "genotyping": _paper_sv(
        "genotyping method deferred to Bloom et al. 2013 and Bloom et al. 2015",
        "The segregant genotyping is described in (Bloom et al., 2013) and (Bloom "
        "et al., 2015).",
    ),
    "covariates": _paper_sv(
        "OD_covariate is the maximum minus the minimum OD of the culture",
        "The difference between the maximum and minimum OD was recorded for each "
        "culture and used as a covariate for downstream analysis (Source data 2).",
    ),
    "reads": _paper_sv(
        "SRP148919",
        "Sequencing reads have been deposited at SRA under accession codes SRP148919 "
        "and SRP149494.",
    ),
}

#: The release carries TPM (as a logarithm) and no read counts.
COUNT_GAP = ProvenanceGap(
    field="expression_count",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=Provenance(
        source_uri=EXPRESSION_REL, citation_key=CITATION_KEY, sha256=EXPRESSION_SHA256
    ),
    note="Source data 1 releases log2(TPM + 0.5) only; the kallisto estimated counts "
    "are in no released file (the reads are in SRA under SRP148919)",
)

MEDIUM: Media = restated(SM, SOURCED["medium"])
"""Liquid YNB of the paper: library ``SM`` (6.7 g/L YNB without amino acids + 2%
glucose) plus the paper's own recipe sentence. Same ``media_identity`` as ``SM``."""


# --------------------------------------------------------------------------- #
# The released quantity
# --------------------------------------------------------------------------- #
def tpm_from_released(value: float) -> float:
    """TPM of one released ``log2(TPM + 0.5)`` cell: ``2 ** value - 0.5``.

    A released value below ``-1`` (a negative TPM) or a non-finite one raises.
    """
    if not math.isfinite(value) or value < -1.0:
        raise ValueError(f"released log2(TPM + 0.5) value {value!r} is not a TPM")
    return float(2.0**value - LOG_OFFSET)


def released_from_tpm(tpm: float) -> float:
    """The released quantity of a stored TPM: ``log2(tpm + 0.5)``."""
    return math.log2(tpm + LOG_OFFSET)


# --------------------------------------------------------------------------- #
# Readers
# --------------------------------------------------------------------------- #
class ExpressionRelease(ModelStrict):
    """Source data 1: released sample labels, transcript names, ``log2(TPM + 0.5)``."""

    model_config = {"arbitrary_types_allowed": True, "frozen": True}

    samples: list[str]
    transcripts: list[str]
    values: Any  # float64 (samples, transcripts)


class GenotypeRelease(ModelStrict):
    """Source data 3: segregant ids, markers in file order, the released -1/1 calls."""

    model_config = {"arbitrary_types_allowed": True, "frozen": True}

    segregants: list[str]
    markers: list[Marker]
    calls: Any  # int8 (segregants, markers)


class Covariate(ModelStrict):
    """One Source data 2 row."""

    sample: str
    batch: int
    od_covariate: float


def _member_lines(path: str | Path, member: str) -> list[str]:
    """The lines of the one text member of a released zip."""
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if names != [member]:
            raise ValueError(f"{path}: members {names}, expected [{member!r}]")
        text = archive.read(member).decode("utf-8")
    return text.splitlines()


def _unique(names: list[str], what: str) -> None:
    if len(set(names)) != len(names):
        raise ValueError(f"{what}: repeated names in the release")


def read_expression(path: str | Path) -> ExpressionRelease:
    """Parse ``SI_Data_01_expressionValues.txt`` out of its zip.

    The header row holds the transcript names only (R ``write.table``: no label over
    the row-name column); every other row is a sample label and one value per
    transcript. Values are parsed with Python's correctly rounded ``float``.
    """
    lines = _member_lines(path, EXPRESSION_MEMBER)
    transcripts = lines[0].split("\t")
    _unique(transcripts, "expression transcripts")
    samples: list[str] = []
    values = np.empty((len(lines) - 1, len(transcripts)), dtype=np.float64)
    for row, line in enumerate(lines[1:]):
        fields = line.split("\t")
        if len(fields) != len(transcripts) + 1:
            raise ValueError(
                f"expression row {row}: {len(fields) - 1} values for "
                f"{len(transcripts)} transcripts"
            )
        samples.append(fields[0])
        values[row] = [float(field) for field in fields[1:]]
    _unique(samples, "expression samples")
    return ExpressionRelease(samples=samples, transcripts=transcripts, values=values)


_MARKER = re.compile(r"^(chr[IVX]+):(\d+)_([ACGT]+)/([ACGT,]+)$")
_CHROMOSOMES = [
    "chrI", "chrII", "chrIII", "chrIV", "chrV", "chrVI", "chrVII", "chrVIII", "chrIX",
    "chrX", "chrXI", "chrXII", "chrXIII", "chrXIV", "chrXV", "chrXVI",
]  # fmt: skip
_CHROM_ORDER = {name: i for i, name in enumerate(_CHROMOSOMES)}


def parse_marker(name: str, column: int) -> Marker:
    """Split a released marker name ``<chr>:<pos>_<ref>/<alt>``."""
    match = _MARKER.match(name)
    if match is None:
        raise ValueError(f"marker {name!r} is not chr:pos_ref/alt")
    chrom, pos, ref, alt = match.groups()
    return Marker(
        chromosome=chrom,
        position=int(pos),
        ref=ref,
        alt=alt,
        index=column,
        column=column,
    )


def read_genotypes(path: str | Path) -> GenotypeRelease:
    """Parse ``SI_Data_03_genotypes.txt`` out of its zip.

    Markers must already be in (chromosome, position) order with no repeated
    position, which is how the release prints them; a file that is not raises, so the
    stored blocks are in the release's own column order. Every call must be -1 or 1.
    """
    lines = _member_lines(path, GENOTYPES_MEMBER)
    names = lines[0].split("\t")
    markers = [parse_marker(name, column) for column, name in enumerate(names)]
    keys = [(_CHROM_ORDER[m.chromosome], m.position) for m in markers]
    if any(b <= a for a, b in zip(keys, keys[1:])):
        raise ValueError("genotype markers are not in strict chromosome/position order")
    segregants: list[str] = []
    calls = np.empty((len(lines) - 1, len(markers)), dtype=np.int8)
    for row, line in enumerate(lines[1:]):
        fields = line.split("\t")
        if len(fields) != len(markers) + 1:
            raise ValueError(
                f"genotype row {row}: {len(fields) - 1} calls for {len(markers)} markers"
            )
        segregants.append(fields[0])
        calls[row] = np.array(fields[1:], dtype=np.int64)
    if not np.isin(calls, tuple(RELEASED_CODE_TO_PARENT)).all():
        raise ValueError("genotype release holds a call outside {-1, 1}")
    _unique(segregants, "genotype segregants")
    return GenotypeRelease(segregants=segregants, markers=markers, calls=calls)


def read_covariates(path: str | Path) -> list[Covariate]:
    """The rows of the ``SI_Data_02_covariates`` worksheet, in file order."""
    frame = pd.read_excel(path, sheet_name=COVARIATES_SHEET, header=0)
    if tuple(str(c) for c in frame.columns) != COVARIATES_HEADER:
        raise ValueError(f"covariate columns {list(frame.columns)}")
    return [
        Covariate(sample=str(sample), batch=int(batch), od_covariate=float(od))
        for sample, batch, od in zip(
            frame["segregant"], frame["batch"], frame["OD_covariate"]
        )
    ]


def align_samples(
    expression: ExpressionRelease,
    genotypes: GenotypeRelease,
    covariates: list[Covariate],
) -> None:
    """The three files list the same segregants in the same order, or the build stops.

    A Source data 1 label is ``<segregant>-<plate>-<well>-BYxRM_eQTL_<batch>-<well>``
    and a Source data 2 label is ``<segregant>-BYxRM_eQTL_<batch>``; the segregant
    token must be the Source data 3 row label and the batch token must agree between
    the two labels and with the ``batch`` column.
    """
    if not len(expression.samples) == len(genotypes.segregants) == len(covariates):
        raise ValueError(
            f"{len(expression.samples)} expression rows, {len(genotypes.segregants)} "
            f"genotype rows, {len(covariates)} covariate rows"
        )
    for sample, segregant, covariate in zip(
        expression.samples, genotypes.segregants, covariates
    ):
        tokens = sample.split("-")
        cov_tokens = covariate.sample.split("-")
        if len(tokens) != 5 or len(cov_tokens) != 2:
            raise ValueError(f"unexpected sample label {sample!r}/{covariate.sample!r}")
        batch_label = tokens[3]
        if not (
            tokens[0] == segregant == cov_tokens[0]
            and batch_label == cov_tokens[1]
            and batch_label.startswith(BATCH_LABEL_PREFIX)
            and int(batch_label.removeprefix(BATCH_LABEL_PREFIX)) == covariate.batch
        ):
            raise ValueError(
                f"rows disagree: expression {sample!r}, genotype {segregant!r}, "
                f"covariate {covariate.sample!r} (batch {covariate.batch})"
            )


# --------------------------------------------------------------------------- #
# Mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/albertGeneticsTransregulatoryVariation2018``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def load_manifest(data_root: str | None = None) -> Manifest:
    """Read the raw mirror's ``manifest.json``."""
    path = raw_mirror_dir(data_root) / "manifest.json"
    return Manifest.model_validate_json(path.read_text())


def manifest_sha256(manifest: Manifest, relpath: str) -> str:
    """The recorded sha256 of one mirror file."""
    for record in manifest.files:
        if record.path == relpath:
            return record.sha256
    raise KeyError(f"{relpath} is not in the raw-mirror manifest")


# --------------------------------------------------------------------------- #
# Parents
# --------------------------------------------------------------------------- #
def build_parents(
    assemblies: ParentAssemblyRefs,
) -> tuple[SegregantParent, SegregantParent]:
    """(BY, RM): BY on the S288C reference sequence, RM on its 1011-assemblies member.

    The Peter id of RM11-1a is Bloom 2019's (``PARENT_PETER_ID["RMx"]``); an id absent
    from the member index raises.
    """
    peter = PARENT_PETER_ID["RMx"]
    if peter is None or peter not in assemblies.index:
        raise RuntimeError(f"RM: Peter id {peter} is not in the assembly member index")
    tarball = assemblies.tarball
    by = SegregantParent(
        name="BY",
        peter_strain_id=None,
        assembly_ref=assemblies.s288c,
        engineered_background=BY_BACKGROUND,
    )
    rm = SegregantParent(
        name="RM",
        peter_strain_id=peter,
        assembly_ref=ArtifactRef(
            tier=tarball.tier,
            key=tarball.key,
            path=tarball.path,
            member=assemblies.index[peter],
            sha256=tarball.sha256,
            bytes=tarball.bytes,
            media_type=tarball.media_type,
        ),
        engineered_background=RM_BACKGROUND,
    )
    return by, rm


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@register_dataset
class SegregantRNASeqAlbert2018Dataset(ExperimentDataset):
    """Albert 2018: one bulk RNA-seq record per BY x RM segregant, 1,012 records."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/segregant_rnaseq_albert2018",
        io_workers: int = 0,
        genome: SCerevisiaeGenome | None = None,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """A genome is REQUIRED (the gene set is the genes the markers span)."""
        self.genome = genome
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return SegregantRNASeqExpressionExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return SegregantRNASeqExpressionExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """Source data 1, 2 and 3 as eLife serves them."""
        return [EXPRESSION_FILENAME, COVARIATES_FILENAME, GENOTYPES_FILENAME]

    def download(self) -> None:
        """Link the mirror files into ``raw/`` after verifying each against its pin.

        The three ``*_SHA256`` constants are the pins; the manifest is the retrieval
        record and must carry the same digests, else ``ManifestPinMismatchError``.
        """
        data_root = _data_root()
        manifest = load_manifest(data_root)
        os.makedirs(self.raw_dir, exist_ok=True)
        for relpath, filename, expected in (
            (EXPRESSION_REL, EXPRESSION_FILENAME, EXPRESSION_SHA256),
            (COVARIATES_REL, COVARIATES_FILENAME, COVARIATES_SHA256),
            (GENOTYPES_REL, GENOTYPES_FILENAME, GENOTYPES_SHA256),
        ):
            check_manifest_pin(relpath, manifest_sha256(manifest, relpath), expected)
            src = raw_mirror_dir(data_root) / relpath
            if not src.exists():
                raise RuntimeError(f"required raw artifact missing from mirror: {src}")
            link_verified(src, osp.join(self.raw_dir, filename), expected)
        log.info(
            "Albert 2018 source data linked into %s (sha256 verified)", self.raw_dir
        )

    # ---- record parts ------------------------------------------------------------
    @staticmethod
    def environment() -> Environment:
        """Liquid YNB with 2 percent glucose at 30 C."""
        return Environment(
            media=MEDIUM,
            temperature=Temperature(value=GROWTH_TEMPERATURE_C),
            aerobicity=str(SOURCED["aeration"].value),
        )

    @staticmethod
    def phenotype(tpm: dict[str, float]) -> RNASeqExpressionPhenotype:
        """A TPM phenotype with the typed gap for the unreleased counts."""
        return RNASeqExpressionPhenotype(
            expression_tpm=tpm,
            expression_count=None,
            measurement_type=MEASUREMENT_TYPE,
            provenance_gaps=[COUNT_GAP],
        )

    def _reference(
        self, transcripts: list[str], tpm: np.ndarray[Any, Any]
    ) -> SegregantRNASeqExpressionExperimentReference:
        """The panel mean: per transcript, the mean TPM over every released segregant."""
        n = tpm.shape[0]
        mean = {
            transcript: math.fsum(tpm[:, j].tolist()) / n
            for j, transcript in enumerate(transcripts)
        }
        return SegregantRNASeqExpressionExperimentReference(
            dataset_name=self.name,
            genome_reference=ReferenceGenome(
                species="Saccharomyces cerevisiae",
                strain="S288C",
                ploidy="haploid",
                assembly_set=SGD_S288C_R64,
                assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
            ),
            environment_reference=self.environment(),
            phenotype_reference=self.phenotype(mean),
        )

    @staticmethod
    def tpm_matrix(expression: ExpressionRelease) -> np.ndarray[Any, Any]:
        """Invert every released cell to TPM and prove the inversion.

        Refuses a sample whose TPM over the released transcripts exceeds one million,
        and any cell whose ``log2(TPM + 0.5)`` is not the released value within
        ``ROUND_TRIP_TOLERANCE``.
        """
        tpm: np.ndarray[Any, Any] = np.empty(expression.values.shape, dtype=np.float64)
        for i, row in enumerate(expression.values.tolist()):
            converted = [tpm_from_released(value) for value in row]
            worst = max(
                abs(released_from_tpm(t) - value) for t, value in zip(converted, row)
            )
            if worst > ROUND_TRIP_TOLERANCE:
                raise ValueError(
                    f"{expression.samples[i]}: TPM round trip off by {worst}"
                )
            if math.fsum(converted) > TPM_TOTAL:
                raise ValueError(
                    f"{expression.samples[i]}: TPM sums to {math.fsum(converted)}, "
                    "over one million; the released values are not log2(TPM + 0.5)"
                )
            tpm[i] = converted
        return tpm

    @post_process
    def process(self) -> None:
        """Build one record per released segregant."""
        verify_raw_files(
            self.raw_dir,
            {
                EXPRESSION_FILENAME: EXPRESSION_SHA256,
                COVARIATES_FILENAME: COVARIATES_SHA256,
                GENOTYPES_FILENAME: GENOTYPES_SHA256,
            },
        )
        os.makedirs(self.preprocess_dir, exist_ok=True)
        expression = read_expression(osp.join(self.raw_dir, EXPRESSION_FILENAME))
        genotypes = read_genotypes(osp.join(self.raw_dir, GENOTYPES_FILENAME))
        covariates = read_covariates(osp.join(self.raw_dir, COVARIATES_FILENAME))
        align_samples(expression, genotypes, covariates)
        released = (
            len(expression.samples),
            len(expression.transcripts),
            len(genotypes.markers),
        )
        if released != (N_SEGREGANTS, N_TRANSCRIPTS, N_MARKERS):
            raise ValueError(
                f"release holds (segregants, transcripts, markers) = {released}, "
                f"expected {(N_SEGREGANTS, N_TRANSCRIPTS, N_MARKERS)}"
            )
        tpm = self.tpm_matrix(expression)
        parents = build_parents(ParentAssemblyRefs.from_tier(_data_root()))
        reference = self._reference(expression.transcripts, tpm)
        environment = self.environment()
        publication = Publication(doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}")
        coded = np.where(genotypes.calls > 0, 2, 1).astype(np.int8)

        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        index_rows: list[dict[str, Any]] = []
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for row, segregant in enumerate(
                tqdm(genotypes.segregants, desc="Albert 2018 segregants")
            ):
                blocks = encode_blocks(coded[row], genotypes.markers)
                if not np.array_equal(
                    expand_blocks(blocks, genotypes.markers), coded[row]
                ):
                    raise ValueError(f"{segregant}: block round trip failed")
                experiment = SegregantRNASeqExpressionExperiment(
                    dataset_name=self.name,
                    genotype=SegregantGenotype(
                        cross=CROSS,
                        segregant_id=segregant,
                        parent_1=parents[0],
                        parent_2=parents[1],
                        blocks=blocks,
                        call_method=CALL_METHOD,
                        marker_matrix_sha256=GENOTYPES_SHA256,
                    ),
                    environment=environment,
                    phenotype=self.phenotype(
                        dict(zip(expression.transcripts, tpm[row].tolist()))
                    ),
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, reference, publication, itxn),
                )
                index_rows.append(
                    {
                        "segregant_id": segregant,
                        "expression_sample": expression.samples[row],
                        "covariate_sample": covariates[row].sample,
                        "batch": covariates[row].batch,
                        "OD_covariate": covariates[row].od_covariate,
                        "n_blocks": len(blocks),
                    }
                )
                idx += 1
        env.close()
        interned_env.close()
        if idx != EXPECTED_RECORDS:
            raise ValueError(f"wrote {idx} records, expected {EXPECTED_RECORDS}")
        pd.DataFrame(index_rows).to_csv(
            osp.join(self.preprocess_dir, "data.csv"), index=False
        )
        log.info("Wrote %d Albert 2018 records", idx)

    # ---- gene set ----------------------------------------------------------------
    @staticmethod
    def extract_systematic_gene_names(genotype: dict[str, Any]) -> list[str]:
        """Not applicable: a mosaic genotype has no gene-keyed perturbations."""
        raise NotImplementedError(
            "a SegregantGenotype carries no gene perturbations; "
            "SegregantRNASeqAlbert2018Dataset.compute_gene_set returns the S288C genes "
            "its markers span"
        )

    def compute_gene_set(self) -> GeneSet:
        """S288C genes overlapping the released marker span of their chromosome."""
        if self.genome is None:
            raise RuntimeError(
                "SegregantRNASeqAlbert2018Dataset requires a genome for its gene set"
            )
        spans = self.marker_spans()
        gene_set = GeneSet()
        db = self.genome.db
        for gene_id in self.genome.gene_set:
            feature = db[gene_id]
            span = spans.get(str(feature.chrom))
            if span is not None and feature.start <= span[1] and feature.end >= span[0]:
                gene_set.add(gene_id)
        if not gene_set:
            raise ValueError("no S288C gene overlaps the marker span")
        return gene_set

    def marker_spans(self) -> dict[str, tuple[int, int]]:
        """Per chromosome, the (first, last) released marker position."""
        lines = _member_lines(
            osp.join(self.raw_dir, GENOTYPES_FILENAME), GENOTYPES_MEMBER
        )
        spans: dict[str, tuple[int, int]] = {}
        for column, name in enumerate(lines[0].split("\t")):
            marker = parse_marker(name, column)
            first, last = spans.get(
                marker.chromosome, (marker.position, marker.position)
            )
            spans[marker.chromosome] = (
                min(first, marker.position),
                max(last, marker.position),
            )
        return spans

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing happens inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Records are assembled inside process()."""
        raise NotImplementedError(
            "SegregantRNASeqAlbert2018Dataset builds its records in process()"
        )


def sourced_values() -> list[SourcedValue]:
    """Every quote this dataset's records rest on: the module's and its medium's."""
    return [
        *SOURCED.values(),
        *MEDIUM.provenance,
        *(sv for c in MEDIUM.components for sv in c.provenance),
    ]


def verify_build(dataset_root: str, data_root: str | None = None) -> Any:
    """L0-L4 report for a built store (``build_dataset_lmdb --verify`` calls this).

    The RNA-seq family rules of ``runners.verify_rnaseq_store`` with the segregant's
    released label as the strain of the (strain, condition) rule; the CLI writes the
    report to ``<dataset_root>/preprocess/verification_report.json``.
    """
    from torchcell.verification import runners

    return runners.verify_rnaseq_store(
        "segregant_rnaseq_albert2018", data_root or _data_root(), abs_root=dataset_root
    )


def main() -> None:
    """Build/load the dataset for interactive debugging."""
    data_root = _data_root()
    genome = SCerevisiaeGenome(
        genome_root=osp.join(data_root, "data/sgd/genome"),
        go_root=osp.join(data_root, "data/go"),
        overwrite=False,
    )
    dataset = SegregantRNASeqAlbert2018Dataset(
        root=osp.join(data_root, "data/torchcell/segregant_rnaseq_albert2018"),
        genome=genome,
    )
    print(f"len = {len(dataset)}")
    genotype = dataset[0]["experiment"]["genotype"]
    print("segregant", genotype["segregant_id"], "blocks", len(genotype["blocks"]))


if __name__ == "__main__":
    main()
