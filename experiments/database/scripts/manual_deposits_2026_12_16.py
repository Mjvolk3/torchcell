# experiments/database/scripts/manual_deposits_2026_12_16.py
# [[experiments.database.scripts.manual_deposits_2026_12_16]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/manual_deposits_2026_12_16.py
r"""Deposit, record and verify the owner's browser downloads of 2026-12-16, and MaveDB.

On 2026-12-16 the owner downloaded, in a browser, the supplementary files of four
dataset papers whose publishers refuse scripted requests (Science, ACS, Wiley) and left
them in one folder (12 files). This script copies each into the literature mirror
(``$DATA_ROOT/torchcell-library/<key>/si/si<N>.<ext>``, the naming
:mod:`torchcell.literature.capture_si` uses, so ``scripts/lit_capture_si.py <key>
--ocr-recorded`` OCRs the PDFs and the onboarding pipeline finds them) and records it
the way the 2026-12-08 deposits were recorded (:mod:`torchcell.literature.manual_deposit`,
``experiments/database/scripts/manual_deposits_2026_12_08.py``). The owner's folder is
only read.

Archives. Each downloaded archive is kept whole as ``si/si<N>.zip`` and its members are
unpacked beside it under ``si/si<N>/<member path>``, the way the 2026-12-08 script
unpacked the Chica 2026 Dryad archive: every member is read out of the deposited copy,
its sha256 checked, and :func:`verify_deposit` re-reads it from the archive. The member
lists are read from the sha256-pinned archive and pinned again here by count and by a
digest of the sorted ``<name> <sha256>`` lines. Two members of the Jervis 2019 code
archive are program code (``opt-mva-master/deep.py``, ``opt-mva-master/svr-rbs.r``);
they stay inside the archive and are never unpacked or run.

The one Word supplement (HamediRad 2018, ``si/si1.docx``) also gets a deterministic text
rendering, ``si/si1.md`` (role ``si_text``), so the pipeline's text scan and quote
checker can read it: the paragraphs of ``word/document.xml`` in document order, one
line per paragraph (a table cell is a paragraph), the text of every ``<w:t>`` run with
XML entities decoded, a run tab as a tab and a run break as a newline. Headers,
footers, footnotes, comments and images are not rendered. The ``.docx`` stays the
canonical artifact.

Melamed 2013. The RNA journal supplement page refuses the owner's login, and the owner
chose the MaveDB deposit of the same study instead (score set
``urn:mavedb:00000010-a-1``, experiment ``urn:mavedb:00000010-a``, CC0). Its metadata,
scores and counts CSVs are fetched through
:func:`torchcell.literature.retrieve.direct_url` into the raw mirror
(``$DATA_ROOT/torchcell-raw/melamedDeepMutationalScanning2013/data/``), each pinned by
sha256 and recorded with its retrieval.

Modes, each idempotent:

``--copy``     copy every declared file from ``--source`` (sha256 checked before and
               after; a target holding other bytes is refused, never overwritten),
               unpack the declared archive members and write the docx text rendering.
``--record``   write ``DEPOSIT.md`` and ``SHA256SUMS.txt`` beside the files and extend
               each key's ``manifest.json``.
``--melamed``  fetch, pin-check, store and record the four MaveDB files.
``--verify``   re-hash every deposited, unpacked, rendered and fetched file, and the
               owner's folder if it is still there.
``--measure``  count the MaveDB records and write
               ``experiments/database/results/manual_deposits_2026_12_16.json``.
``--table``    print the deposit table of the Dendron note.

Run from the repo root, with ``-I`` since the downloads are untrusted::

    python -I experiments/database/scripts/manual_deposits_2026_12_16.py --copy --record --verify
    python -I experiments/database/scripts/manual_deposits_2026_12_16.py --melamed --verify --measure
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import os
import platform
import re
import shutil
import tempfile
import zipfile
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Final, Literal

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict

from torchcell.literature.manifest import (
    ROLE_RAW_DATA,
    ROLE_SI_DATA,
    ROLE_SI_PDF,
    ROLE_SI_TEXT,
    ArtifactRecord,
    ProcessingRecord,
    RetrievalMethod,
    RetrievalRecord,
    sha256_file,
)
from torchcell.literature.manual_deposit import (
    DepositedFile,
    ManualDeposit,
    artifact_records,
    extend_manifest,
    verify_deposit,
    write_deposit_records,
)
from torchcell.literature.retrieve import direct_url

REPO: Final = Path(__file__).resolve().parents[3]
SCRIPT: Final = "experiments/database/scripts/manual_deposits_2026_12_16.py"
RESULTS: Final = REPO / "experiments/database/results/manual_deposits_2026_12_16.json"
DEFAULT_SOURCE: Final = "/tmp/screenshots/12_16_ 26_filling_gaps"
OWNER: Final = "the owner (mjvolk3), browser download"
DEPOSITED_AT: Final = "2026-12-17"
Mirror = Literal["torchcell-library", "torchcell-raw"]


class Member(BaseModel):
    """How one deposited archive is unpacked, and the pins on what it holds."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    container: str
    count: int
    digest: str
    left_inside: tuple[str, ...] = ()
    describe: dict[str, str] = {}
    default: str


class Placement(BaseModel):
    """One deposit, the archives it unpacks and what the key still lacks."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    slug: str
    mirror: Mirror
    deposit: ManualDeposit
    archives: tuple[Member, ...] = ()
    si_expected: tuple[str, ...]


def _files(
    rows: tuple[tuple[str, str, str, int, str, str, str], ...],
) -> tuple[DepositedFile, ...]:
    """``(arrived as, path, role, bytes, sha256, arrived hh:mm:ss, holds)`` rows."""
    return tuple(
        DepositedFile(
            path=path,
            role=role,
            sha256=sha,
            bytes=size,
            original_filename=name,
            arrived_at=f"2026-12-16T{clock}-06:00",
            description=holds,
        )
        for name, path, role, size, sha, clock, holds in rows
    )


def _recipe(url: str, what: str) -> str:
    return (
        f"open {url} in a browser, download {what}, and copy each file unchanged to si/ "
        "under the deposited name in the table below; unpack the archives' members "
        "into si/si<N>/ beside each archive; then verify every sha256"
    )


SCIENCE: Final = "https://www.science.org/doi/10.1126/science.1188308"
ACS: Final = "https://pubs.acs.org/doi/suppl/10.1021/"
WILEY: Final = "https://onlinelibrary.wiley.com/doi/full/10.1002/bit.26570"
CODE_LEFT_INSIDE: Final = ("opt-mva-master/deep.py", "opt-mva-master/svr-rbs.r")

# fmt: off
TANIGUCHI: Final = Placement(
    slug="taniguchi2010", mirror="torchcell-library",
    deposit=ManualDeposit(
        citation_key="taniguchiQuantifyingColiProteome2010",
        doi="10.1126/science.1188308",
        title="Quantifying E. coli Proteome and Transcriptome with Single-Molecule Sensitivity in Single Cells",
        source_url=SCIENCE,
        retrieval_command=_recipe(SCIENCE, "the Supporting Online Material PDF (taniguchi.som.pdf) and the zipped supplementary tables (1188308_supp_tables.zip)"),
        retrieved_by=OWNER, deposited_at=DEPOSITED_AT, issues=(1622,),
        note="the Science Supporting Online Material and the zip of Tables S1, S2, S3, S5 and S6 (five .xls workbooks, unpacked into si/si2/ with the zip kept). Table S4 is not in the zip; the article lists Tables S1 to S6 under the SOM",
        files=_files((
            ("taniguchi.som.pdf", "si/si1.pdf", ROLE_SI_PDF, 1443458, "635071216f0eec4a0365de45a444024d6e66042bd1597451421ba5c3575fb796", "22:59:02", "Supporting Online Material, 50 pages (PDF title 'Microsoft Word - Taniguchi.SOM.rev')"),
            ("1188308_supp_tables.zip", "si/si2.zip", ROLE_SI_DATA, 598324, "a0c5377c2592c0dd7d32a287009cfcaa5bc15b818a403ad8ddb958bda790327f", "22:59:03", "zip of TableS1.xls, TableS2.xls, TableS3.xls, TableS5.xls and TableS6.xls"),
        )),
    ),
    archives=(Member(
        container="si/si2.zip", count=5,
        digest="f69b46b2021e398a944f25f78b996b3ec7a64d25d13b77ebb9ca9e89539c821b",
        describe={
            "TableS1.xls": "Table S1: sheet 'Table S1', 4,432 rows by 6 columns: b number, NAME, PRODUCT-NAME, Class, Protein, RNA FISH",
            "TableS2.xls": "Table S2: sheet 'Table S2', 26 rows by 49 columns, pairwise r and Z score between the measured properties (Mean_Protein, Noise_Protein, ...)",
            "TableS3.xls": "Table S3: sheets 'Z score of rank mean', 'Median', 'Z score of rank deviation', 447 rows by 27 columns each, per gene class",
            "TableS5.xls": "Table S5: sheet 'Table S5', 741 rows by 5 columns: Gene 1, Gene 2, Absolute value (Z-score), Expression 1 and 2 (protein molecules/cell)",
            "TableS6.xls": "Table S6: sheet 'Table S6', 1,019 rows by 35 columns: Gene Name, B Number, Class, Description, Mean_Protein, Mean err_Protein, SD_Protein, Noise_Protein, A_Protein, B_Protein and their errors, and more",
        },
        default="member of the supplementary tables zip",
    ),),
    si_expected=(
        "Supporting Online Material PDF and the zipped Tables S1, S2, S3, S5 and S6: DEPOSITED 2026-12-17 from the owner's 2026-12-16 browser download (manual_browser, #1622) as si/si1.pdf and si/si2.zip, members unpacked into si/si2/",
        "Table S4: not in the zip because it is printed inside the SOM PDF, as a three-row table of burst frequency and size per library strain (si/si1.md line 787, 'Table S4. Burst frequency (a) and size (b) of library strains compared to the steady-state noise'). Tables S1, S2, S3, S5 and S6 are captioned there too (lines 781 to 797) and released as the workbooks in si/si2/",
    ),
)

OPGENORTH: Final = Placement(
    slug="opgenorth2019", mirror="torchcell-library",
    deposit=ManualDeposit(
        citation_key="opgenorthLessonsTwoDesign2019a",
        doi="10.1021/acssynbio.9b00020",
        title="Lessons from Two Design–Build–Test–Learn Cycles of Dodecanol Production in Escherichia coli Aided by Machine Learning",
        source_url=f"{ACS}acssynbio.9b00020",
        retrieval_command=_recipe(f"{ACS}acssynbio.9b00020", "sb9b00020_si_001.pdf and sb9b00020_si_002.xlsx to sb9b00020_si_005.xlsx"),
        retrieved_by=OWNER, deposited_at=DEPOSITED_AT, issues=(1620,),
        note="every file the article's Supporting Information paragraph lists: Figures S1 to S12 (PDF) and Tables S1, S2, S3 to S5 (one workbook) and S6",
        files=_files((
            ("sb9b00020_si_001.pdf", "si/si1.pdf", ROLE_SI_PDF, 5642581, "5a6cb87624a00242a649d2774c388c872f06ce30e8e35460a573c8fe4fb87eeb", "22:57:43", "Figures S1 to S12, 13 pages (PDF title 'Microsoft Word -  Supp Figures in Word_revised_3.docx')"),
            ("sb9b00020_si_002.xlsx", "si/si2.xlsx", ROLE_SI_DATA, 11508, "3a5c746d0a09b792d2703e722dccea60ecef7ceaad8a2a35974f5f2de2d72437", "22:57:43", "Table S1, summary of failed constructs: sheet 'failed constructs_summary', 16 rows by 8 columns"),
            ("sb9b00020_si_003.xlsx", "si/si3.xlsx", ROLE_SI_DATA, 52076, "76f42e7aa5493130a0a698d30a4495021ccaac41aa795649108cefb1c3a7206f", "22:57:43", "Table S2, Cycle 2 design strategies and model-predicted dodecanol titers: sheet 'Harry_Model_Prediction_Outputs.', 25 rows by 9 columns"),
            ("sb9b00020_si_004.xlsx", "si/si4.xlsx", ROLE_SI_DATA, 32569, "53b336ae712e8b55d59f5c3940ddc518b314a194055ac5268f9450e5221b6e2a", "22:57:43", "Tables S3 to S5 (Level 0, Level 1 constructs, plasmids and strains): one sheet 'Tables_Ajinomoto_033118.csv', 370 rows by 12 columns"),
            ("sb9b00020_si_005.xlsx", "si/si5.xlsx", ROLE_SI_DATA, 11868, "4ecc9d99cfc119db1244ff42b36cdccaabfe245b2c39b7ae2c8dff74399aabe8", "22:57:43", "Table S6, LC/MS data (acetyl-CoA, ATP, NADP, NAD MS areas and laurate in uM per line): sheet 'simple_template_file.csv', 66 rows by 12 columns"),
        )),
    ),
    si_expected=(
        "Figures S1 to S12 (PDF) and Tables S1 to S6 (four workbooks): DEPOSITED 2026-12-17 from the owner's 2026-12-16 browser download (manual_browser, #1620) as si/si1.pdf to si/si5.xlsx",
    ),
)

JERVIS: Final = Placement(
    slug="jervis2019", mirror="torchcell-library",
    deposit=ManualDeposit(
        citation_key="jervisMachineLearningDesigned2019a",
        doi="10.1021/acssynbio.8b00398",
        title="Machine Learning of Designed Translational Control Allows Predictive Pathway Optimization in Escherichia coli",
        source_url=f"{ACS}acssynbio.8b00398",
        retrieval_command=_recipe(f"{ACS}acssynbio.8b00398", "sb8b00398_si_001.pdf, sb8b00398_si_002.xlsx, sb8b00398_si_003.zip and sb8b00398_si_004.zip"),
        retrieved_by=OWNER, deposited_at=DEPOSITED_AT, issues=(1623,),
        note="every file the article's Supporting Information paragraph lists: Figures S1 to S13 and Tables S1, S3, S5, S6 (PDF), Tables S2 and S4 (workbook), the GitHub repository snapshot opt-mva-master (zip) and the plasmid sequences (zip of GenBank files). Both zips are kept whole and unpacked into si/si3/ and si/si4/, except the two program files deep.py and svr-rbs.r, which stay inside si/si3.zip and are never run",
        files=_files((
            ("sb8b00398_si_001.pdf", "si/si1.pdf", ROLE_SI_PDF, 1552207, "29b1b0b3ce3f66010c0cbe21876dbdc384202bcd576f4fb2713614c4e0434e79", "22:56:45", "Figures S1 to S13 and Tables S1, S3, S5, S6, 20 pages (PDF creator 'Microsoft Word 2016')"),
            ("sb8b00398_si_002.xlsx", "si/si2.xlsx", ROLE_SI_DATA, 23041, "9037bc026f74f0c5af3a7850dfd70bf96aa520e3c256c0b3c101d370d9c52b2e", "22:56:45", "Tables S2 and S4: sheet 'Table S2' (67 rows by 6 columns, headed 'Table 3. RBS sequences of selected clones from library pGLlib', RBS sequence, predicted TIR and limonene fold change per pGLlib clone) and sheet 'Table S4' (49 rows by 10 columns, the same per pMVAlib clone)"),
            ("sb8b00398_si_003.zip", "si/si3.zip", ROLE_SI_DATA, 96974, "52d956eecf48099f9e97d9b891ab51a87193c5c1d8ee46b0529b86ccde9aaf00", "22:56:45", "the GitHub repository snapshot opt-mva-master: LICENSE, README.md, nine data CSVs under data/, and the program files deep.py and svr-rbs.r"),
            ("sb8b00398_si_004.zip", "si/si4.zip", ROLE_SI_DATA, 714734, "018370e657e2a7e69e70d4a17e66a174f55dc2bf1f6c3b9c923f02cb785a2b06", "22:56:44", "plasmid sequences: 106 GenBank files under plasmids/ (88 distinct byte strings)"),
        )),
    ),
    archives=(
        Member(
            container="si/si3.zip", count=11,
            digest="ce814c2c97cd9cc4e327f4b169f7cb2ae9472a58b958ad73c5f619c89fd451fb",
            left_inside=CODE_LEFT_INSIDE,
            describe={
                "opt-mva-master/LICENSE": "the repository's license text",
                "opt-mva-master/README.md": "the repository's README, 8 lines",
                "opt-mva-master/data/rbs1/fullset.rbs1.v2.csv": "pGLlib full design space, one-hot encoded RBS sequences, no header, 144 lines",
                "opt-mva-master/data/rbs1/trainset.rbs1.v2.csv": "pGLlib training set: Construct, Barcode, one-hot RBS columns and the measured responses, 61 lines",
                "opt-mva-master/data/rbs2/newfullset.v2.csv": "pMVAlib full design space, one-hot encoded, no header, 5,184 lines",
                "opt-mva-master/data/rbs2/trainset.rbs2.update.csv": "pMVAlib round-2 training set, 40 lines",
                "opt-mva-master/data/rbs2.2/results_RBS_MVA2_ods.csv": "per-sample QTOF limonene and sec-butylbenzene areas by well, 167 lines",
                "opt-mva-master/data/rbs3/data.rbs3.ods.csv": "round-3 constructs: RBS sequences, TIRs, limonene mg/l and ODs, 23 lines",
                "opt-mva-master/data/rbs3.2/trainset.rbs3.csv": "round-3 training set (version 3.2), 42 lines",
                "opt-mva-master/data/rbs3.3/trainset.rbs3.csv": "round-3 training set (version 3.3), 60 lines",
                "opt-mva-master/data/rbs3.3b/trainset.rbs3.csv": "round-3 training set (version 3.3b), 57 lines",
            },
            default="member of the opt-mva-master archive",
        ),
        Member(
            container="si/si4.zip", count=106,
            digest="d3611de64cdcae0e2a733881e97be0652d46d8600096724fb8bf6e6195b1cdbb",
            default="GenBank plasmid record, member of the plasmid sequences zip",
        ),
    ),
    si_expected=(
        "Figures S1 to S13 and Tables S1, S3, S5, S6 (PDF), Tables S2 and S4 (workbook), the opt-mva-master repository snapshot and the plasmid GenBank files: DEPOSITED 2026-12-17 from the owner's 2026-12-16 browser download (manual_browser, #1623) as si/si1.pdf to si/si4.zip, the zips unpacked into si/si3/ and si/si4/",
        "opt-mva-master/deep.py and opt-mva-master/svr-rbs.r: inside si/si3.zip, not unpacked; program code, never run",
    ),
)

HAMEDIRAD: Final = Placement(
    slug="hamedirad2018", mirror="torchcell-library",
    deposit=ManualDeposit(
        citation_key="hamediradRNAiAssistedGenome2018",
        doi="10.1002/bit.26570",
        title="RNAi assisted genome evolution unveils yeast mutants with improved xylose utilization",
        source_url=WILEY,
        retrieval_command=_recipe(WILEY, "the Supporting Information file bit26570-sup-0001-suppdata-s1.docx"),
        retrieved_by=OWNER, deposited_at=DEPOSITED_AT, issues=(1417,),
        note="the one Wiley Supporting Information file. Its text is rendered to si/si1.md (role si_text, the paragraphs of word/document.xml one per line) by this script; the .docx stays canonical",
        files=_files((
            ("bit26570-sup-0001-suppdata-s1.docx", "si/si1.docx", ROLE_SI_DATA, 235853, "1a9342199c003be442e7a5c79f7e0ae465fe45739335b3fe5498c0c70b64cd4f", "22:52:30", "Supplementary Data: Figure S1 (five adaptation rounds), Table S1 (DNA sequences used) and Table S2 (t-test p-values of the second-round mutants against SR8); 155 paragraphs, one embedded image"),
        )),
    ),
    si_expected=(
        "Supplementary Data (Figure S1, Tables S1 and S2): DEPOSITED 2026-12-17 from the owner's 2026-12-16 browser download (manual_browser, #1417) as si/si1.docx, with its text rendering si/si1.md",
    ),
)
# fmt: on

PLACEMENTS: Final = (TANIGUCHI, OPGENORTH, JERVIS, HAMEDIRAD)

# --------------------------------------------------------------------------- #
# The docx text rendering (HamediRad 2018)
# --------------------------------------------------------------------------- #
DOCX_SOURCE: Final = "si/si1.docx"
DOCX_TEXT: Final = "si/si1.md"
DOCX_TEXT_SHA256: Final = (
    "6b220717b238e01fdfa2250585875203a109b7e304bbb1dacba70555c5938cfa"
)
DOCX_TEXT_METHOD: Final = "docx-document-xml-paragraph-lines"
_TOKEN: Final = re.compile(
    r"<w:t(?:\s[^>]*)?>([^<]*)</w:t>"  # a text run
    r"|<w:t\s*/>"  # an empty text run
    r"|(<w:tab\s*/>)"  # a run tab (a tab STOP has attributes and is not matched)
    r"|(<w:(?:br|cr)(?:\s[^>]*)?/>)"  # a run break
    r"|(</w:p>|<w:p\s*/>)"  # a paragraph ends
)


def docx_text(data: bytes) -> str:
    """The paragraph text of a .docx, one paragraph per line, entities decoded."""
    with zipfile.ZipFile(io.BytesIO(data)) as document:
        xml = document.read("word/document.xml").decode("utf-8")
    out: list[str] = []
    for m in _TOKEN.finditer(xml):
        text, tab, brk, end = m.groups()
        if text is not None:
            out.append(html.unescape(text))
        elif tab is not None:
            out.append("\t")
        elif brk is not None or end is not None:
            out.append("\n")
    return "".join(out)


def docx_record() -> ArtifactRecord:
    """The manifest record of the text rendering, with its processing."""
    source = HAMEDIRAD.deposit.files[0]
    return ArtifactRecord(
        path=DOCX_TEXT,
        role=ROLE_SI_TEXT,
        bytes=0,
        sha256=DOCX_TEXT_SHA256,
        source=DOCX_SOURCE,
        processing=ProcessingRecord(
            processor=f"{SCRIPT}:docx_text",
            tool=DOCX_TEXT_METHOD,
            version=f"python {platform.python_version()} re + html stdlib",
            params={
                "member": "word/document.xml",
                "unit": "one line per <w:p> paragraph (a table cell is a paragraph)",
                "runs": "<w:t> text with XML entities decoded; <w:tab/> as a tab; <w:br>, <w:cr> as a newline",
                "not_rendered": "headers, footers, footnotes, comments, images, field codes",
            },  # fmt: skip
            input_sha256=[source.sha256],
        ),
    )


# --------------------------------------------------------------------------- #
# Melamed 2013: the MaveDB deposit (#1444), scripted
# --------------------------------------------------------------------------- #
MELAMED_KEY: Final = "melamedDeepMutationalScanning2013"
MELAMED_DOI: Final = "10.1261/rna.040709.113"
MELAMED_TITLE: Final = "Deep mutational scanning of an RRM domain of the Saccharomyces cerevisiae poly(A)-binding protein"  # fmt: skip
MAVEDB_API: Final = "https://api.mavedb.org/api/v1"
SCORE_SET: Final = "urn:mavedb:00000010-a-1"
EXPERIMENT: Final = "urn:mavedb:00000010-a"
#: The paper's own count, Results: "This cutoff provided data for 110,745 protein variants"
PAPER_VARIANTS: Final = 110745


class Scripted(BaseModel):
    """One file fetched by :func:`torchcell.literature.retrieve.direct_url`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    url: str
    sha256: str
    bytes: int
    description: str

    @property
    def retrieval_command(self) -> str:
        """The call a rebuild runs."""
        return f"torchcell.literature.retrieve.direct_url(url={self.url!r})"


# fmt: off
MELAMED_FILES: Final = (
    Scripted(path="data/urn_mavedb_00000010-a-1.json", url=f"{MAVEDB_API}/score-sets/{SCORE_SET}", sha256="e3eb31e8bf9482fd5f72110c6bb369362c49457bcbf36eb8fecbf670a78c51b3", bytes=11349, description="MaveDB score-set metadata JSON of urn:mavedb:00000010-a-1 'Deep mutational scan of Pab1 RRM domain' (numVariants 40852, CC0, publication PubMed 24064791, doi 10.1261/rna.040709.113, target PAB1 UniProt P04147 offset 125)"),
    Scripted(path="data/urn_mavedb_00000010-a-1.scores.csv", url=f"{MAVEDB_API}/score-sets/{SCORE_SET}/scores", sha256="33c88e914557f0b4f95327c101dd13d1a022279f85aa2fe04e2c1215b786b1cb", bytes=2945766, description="MaveDB scores CSV: accession, hgvs_nt, hgvs_splice, hgvs_pro, score; one row per variant"),
    Scripted(path="data/urn_mavedb_00000010-a-1.counts.csv", url=f"{MAVEDB_API}/score-sets/{SCORE_SET}/counts", sha256="4da04434385d1fb7d8b3140fda18914fe3265fd032aa10b5cd705e2c5f460388", bytes=2376537, description="MaveDB counts CSV: accession, hgvs_nt, hgvs_splice, hgvs_pro; the score set declares no count columns, so no read counts are released here"),
    Scripted(path="data/urn_mavedb_00000010-a.experiment.json", url=f"{MAVEDB_API}/experiments/{EXPERIMENT}", sha256="55f05fb12395db5aa3d33083ef4fd8d31144bc2dcca71d87686aa3dc77452eba", bytes=3853, description="MaveDB experiment metadata JSON of urn:mavedb:00000010-a, the experiment the owner named"),
)
# fmt: on
MELAMED_SI_EXPECTED: Final = (
    f"MaveDB score set {SCORE_SET} (the study's MaveDB deposit, CC0): RETRIEVED 2026-12-17 by script into data/ (metadata JSON, scores CSV, counts CSV, experiment JSON); the owner accepts it as the release for this build (#1444)",
    f"Supplemental Tables 1 and 2 of the RNA journal: not retrieved (the supplement page answers 'You are not authorized to access this page' to the owner's login). The paper reports {PAPER_VARIANTS:,} protein variants passing its read-depth cutoff; the MaveDB deposit holds singles and doubles only, and the variants it lacks are counted as not released there",
)  # fmt: skip


# --------------------------------------------------------------------------- #
# Copying
# --------------------------------------------------------------------------- #
def mirror_root(data_root: str, mirror: Mirror) -> Path:
    """``$DATA_ROOT/torchcell-library`` or ``$DATA_ROOT/torchcell-raw``."""
    return Path(data_root) / mirror


def key_root(data_root: str, placement: Placement) -> Path:
    """The key directory a placement writes to."""
    return mirror_root(data_root, placement.mirror) / placement.deposit.citation_key


def unsafe_member(name: str) -> bool:
    """An archive member that must never be written: absolute, or climbing with ``..``."""
    path = PurePosixPath(name)
    return path.is_absolute() or ".." in path.parts or "\\" in name


def _land(dest: Path, sha256: str, write: Callable[[Path], object]) -> str:
    """Write through a ``.part`` file, check the sha256, then rename into place."""
    if dest.exists():
        got = sha256_file(dest)
        if got != sha256:
            raise RuntimeError(
                f"{dest} exists with sha256 {got}, not {sha256}; refusing"
            )
        return "already there, same sha256"
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    write(part)
    got = sha256_file(part)
    if got != sha256:
        part.unlink()
        raise RuntimeError(f"{dest}: written bytes hash to {got}, not {sha256}")
    os.replace(part, dest)
    return "written"


def member_digest(members: dict[str, str]) -> str:
    """sha256 of the sorted ``<name> <sha256>`` lines of an archive's members."""
    lines = "".join(f"{name} {sha}\n" for name, sha in sorted(members.items()))
    return hashlib.sha256(lines.encode()).hexdigest()


def archive_members(archive_path: Path, spec: Member) -> dict[str, tuple[str, int]]:
    """The members to unpack, ``name -> (sha256, bytes)``, checked against the pins."""
    with zipfile.ZipFile(archive_path) as archive:
        infos = [i for i in archive.infolist() if not i.is_dir()]
        bad = [i.filename for i in infos if unsafe_member(i.filename)]
        if bad:
            raise RuntimeError(f"{archive_path} has unsafe members {bad}; refusing")
        found = {
            i.filename: (hashlib.sha256(archive.read(i.filename)).hexdigest(), i.file_size)
            for i in infos
        }  # fmt: skip
    missing = set(spec.left_inside) - set(found)
    if missing:
        raise RuntimeError(f"{archive_path} lacks {sorted(missing)}")
    kept = {n: v for n, v in found.items() if n not in spec.left_inside}
    digest = member_digest({n: sha for n, (sha, _) in kept.items()})
    if len(kept) != spec.count or digest != spec.digest:
        raise RuntimeError(
            f"{archive_path}: {len(kept)} members, digest {digest}; pinned "
            f"{spec.count}, {spec.digest}"
        )
    return kept


def full_deposit(placement: Placement, archive_dir: Path) -> ManualDeposit:
    """The placement's deposit with every unpacked archive member added.

    The member lists are read from the archives in ``archive_dir`` (the key directory
    once copied, the owner's folder before), after the archive's own sha256 is checked.
    """
    deposit = placement.deposit
    by_path = {f.path: f for f in deposit.files}
    members: list[DepositedFile] = []
    for spec in placement.archives:
        container = by_path[spec.container]
        path = archive_dir / spec.container
        if not path.exists():
            path = archive_dir / container.original_filename
        if sha256_file(path) != container.sha256:
            raise RuntimeError(f"{path} is not the recorded {container.sha256}")
        stem = PurePosixPath(spec.container).with_suffix("")
        for name, (sha, size) in sorted(archive_members(path, spec).items()):
            members.append(
                DepositedFile(
                    path=str(stem / name),
                    role=ROLE_SI_DATA,
                    sha256=sha,
                    bytes=size,
                    original_filename=name,
                    arrived_at=container.arrived_at,
                    container=spec.container,
                    description=spec.describe.get(name, f"{spec.default} {name}"),
                )
            )
    return deposit.model_copy(update={"files": (*deposit.files, *members)})


def copy_placement(placement: Placement, source: Path, data_root: str) -> list[str]:
    """Copy one placement's files, then unpack its archives from the deposited copies."""
    root = key_root(data_root, placement)
    said = []
    for f in placement.deposit.files:
        dest = root / f.path
        origin = source / f.original_filename
        if not dest.exists() and sha256_file(origin) != f.sha256:
            raise RuntimeError(f"{origin} is not the recorded {f.sha256}")

        def copy(part: Path, origin: Path = origin) -> None:
            shutil.copyfile(origin, part)

        said.append(f"{dest}: {_land(dest, f.sha256, copy)}")
    for f in full_deposit(placement, root).files:
        if f.container is None:
            continue

        def unpack(
            part: Path, f: DepositedFile = f, container: str = f.container
        ) -> None:
            with zipfile.ZipFile(root / container) as archive:
                with archive.open(f.original_filename) as src, part.open("wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)

        said.append(f"{root / f.path}: {_land(root / f.path, f.sha256, unpack)}")
    if placement is HAMEDIRAD:
        text = docx_text((root / DOCX_SOURCE).read_bytes()).encode("utf-8")
        said.append(
            f"{root / DOCX_TEXT}: "
            f"{_land(root / DOCX_TEXT, DOCX_TEXT_SHA256, lambda p: p.write_bytes(text))}"
        )
    return said


def record_placement(placement: Placement, data_root: str) -> Path:
    """``DEPOSIT.md``, ``SHA256SUMS.txt`` and the manifest records of one placement."""
    root = key_root(data_root, placement)
    deposit = full_deposit(placement, root)
    write_deposit_records(deposit, root)
    records = artifact_records(deposit)
    if placement is HAMEDIRAD:
        size = (root / DOCX_TEXT).stat().st_size
        records.append(docx_record().model_copy(update={"bytes": size}))
    return extend_manifest(
        root,
        records,
        citation_key=deposit.citation_key,
        doi=deposit.doi,
        title=deposit.title,
        si_expected=list(placement.si_expected),
    )


def fetch_melamed(data_root: str) -> Path:
    """Fetch, pin-check, store and record the four MaveDB files."""
    root = mirror_root(data_root, "torchcell-raw") / MELAMED_KEY
    records = []
    for f in MELAMED_FILES:
        dest = root / f.path

        def fetch(part: Path, f: Scripted = f) -> None:
            landing = Path(tempfile.mkdtemp(prefix="melamed2013-"))  # new, empty
            (landing / "payload").write_bytes(direct_url(f.url))
            shutil.copyfile(landing / "payload", part)
            shutil.rmtree(landing)

        print(f"{dest}: {_land(dest, f.sha256, fetch)}")
        retrieved_at = datetime.fromtimestamp(dest.stat().st_mtime, UTC).isoformat()
        records.append(
            ArtifactRecord(
                path=f.path,
                role=ROLE_RAW_DATA,
                bytes=f.bytes,
                sha256=f.sha256,
                source=f.url,
                original_filename=PurePosixPath(f.path).name,
                retrieval=RetrievalRecord(
                    method=RetrievalMethod.direct_url,
                    source_url=f.url,
                    retriever="torchcell.literature.retrieve.direct_url",
                    params={"url": f.url},
                    sha256=f.sha256,
                    retrieved_at=retrieved_at,
                ),
            )
        )
    return extend_manifest(
        root,
        records,
        citation_key=MELAMED_KEY,
        doi=MELAMED_DOI,
        title=MELAMED_TITLE,
        si_expected=list(MELAMED_SI_EXPECTED),
    )


# --------------------------------------------------------------------------- #
# Verifying and measuring
# --------------------------------------------------------------------------- #
def verify_all(data_root: str, source: Path) -> dict[str, Any]:
    """Re-hash everything deposited, unpacked, rendered and fetched; and the folder."""
    deposited = unpacked = 0
    for placement in PLACEMENTS:
        root = key_root(data_root, placement)
        deposit = full_deposit(placement, root)
        verify_deposit(deposit, root)
        deposited += len(placement.deposit.files)
        unpacked += len(deposit.files) - len(placement.deposit.files)
    text = key_root(data_root, HAMEDIRAD) / DOCX_TEXT
    rendered = docx_text((key_root(data_root, HAMEDIRAD) / DOCX_SOURCE).read_bytes())
    if sha256_file(text) != DOCX_TEXT_SHA256 or text.read_bytes() != rendered.encode():
        raise RuntimeError(f"{text} is not the pinned rendering {DOCX_TEXT_SHA256}")
    fetched = 0
    for f in MELAMED_FILES:
        path = mirror_root(data_root, "torchcell-raw") / MELAMED_KEY / f.path
        if path.exists():
            if sha256_file(path) != f.sha256:
                raise RuntimeError(f"{path} is not {f.sha256}")
            fetched += 1
    downloads = {
        f.original_filename: f.sha256 for p in PLACEMENTS for f in p.deposit.files
    }
    source_checked = None
    if source.is_dir():
        on_disk = sorted(p.name for p in source.iterdir())
        if on_disk != sorted(downloads):
            raise RuntimeError(f"{source} holds {set(on_disk) ^ set(downloads)} unaccounted")  # fmt: skip
        for name, sha in downloads.items():
            if sha256_file(source / name) != sha:
                raise RuntimeError(f"{source / name} changed since it was recorded")
        source_checked = len(on_disk)
    return {
        "deposited_files_verified": deposited,
        "archive_members_verified_against_their_archive": unpacked,
        "docx_text_rendering_verified": 1,
        "melamed_mavedb_files_verified": fetched,
        "owner_folder_files_accounted_and_unchanged": source_checked,
    }


def measure_melamed(data_root: str) -> dict[str, Any]:
    """Count the MaveDB records by mutation order and compare with the paper."""
    root = mirror_root(data_root, "torchcell-raw") / MELAMED_KEY
    meta = json.loads((root / MELAMED_FILES[0].path).read_text())
    scores = list(csv.DictReader((root / MELAMED_FILES[1].path).open()))
    counts = list(csv.DictReader((root / MELAMED_FILES[2].path).open()))
    order = Counter(
        h.count(";") + 1 if h.startswith("p.[") else 1
        for h in (r["hgvs_pro"] for r in scores)
    )
    publication = meta["secondaryPublicationIdentifiers"][0]
    return {
        "score_set": meta["urn"],
        "title": meta["title"],
        "num_variants_declared": meta["numVariants"],
        "license": meta["license"]["shortName"],
        "publication_doi": publication["doi"],
        "publication_pubmed": publication["identifier"],
        "target": meta["targetGenes"][0]["name"],
        "score_columns": meta["datasetColumns"]["scoreColumns"],
        "count_columns": meta["datasetColumns"]["countColumns"],
        "scores_rows": len(scores),
        "scores_header": list(scores[0]),
        "scores_distinct_hgvs_pro": len({r["hgvs_pro"] for r in scores}),
        "scores_missing_score": sum(1 for r in scores if r["score"] in ("", "NA")),
        "scores_hgvs_nt_all_NA": all(r["hgvs_nt"] == "NA" for r in scores),
        "rows_by_amino_acid_substitutions": {str(k): v for k, v in sorted(order.items())},
        "counts_rows": len(counts),
        "counts_header": list(counts[0]),
        "counts_accessions_equal_scores": [r["accession"] for r in counts]
        == [r["accession"] for r in scores],
        "paper_variants_passing_cutoff": PAPER_VARIANTS,
        "paper_variants_not_in_mavedb": PAPER_VARIANTS - len(scores),
        "paper_quote": "This cutoff provided data for 110,745 protein variants, including 1246 single amino acid substitutions (∼83% of all possible ones in each library); 39,912 double amino acid substitutions (∼11% of all possible ones in each library); and many other variants with three or more mutations.",
        "paper_quote_file": f"torchcell-library/{MELAMED_KEY}/paper.md",
    }  # fmt: skip


def note_table(data_root: str) -> str:
    """The deposit table of the Dendron note, one row per top-level file."""
    lines = [
        "| row | deposited as | arrived as | bytes | sha256 (first 12) |",
        "|---|---|---|---|---|",
    ]
    for placement in PLACEMENTS:
        key = placement.deposit.citation_key
        for f in placement.deposit.files:
            lines.append(
                f"| {placement.slug} | `{key}/{f.path}` | `{f.original_filename}` | "
                f"{f.bytes} | `{f.sha256[:12]}` |"
            )
        for spec in placement.archives:
            stem = PurePosixPath(spec.container).with_suffix("")
            lines.append(
                f"| {placement.slug} | `{key}/{stem}/` ({spec.count} members) | "
                f"members of `{spec.container}` | | digest `{spec.digest[:12]}` |"
            )
    lines.append(
        f"| hamedirad2018 | `{HAMEDIRAD.deposit.citation_key}/{DOCX_TEXT}` | "
        f"text rendering of `{DOCX_SOURCE}` | "
        f"{(key_root(data_root, HAMEDIRAD) / DOCX_TEXT).stat().st_size} | "
        f"`{DOCX_TEXT_SHA256[:12]}` |"
    )
    for m in MELAMED_FILES:
        lines.append(
            f"| melamed2013 | `torchcell-raw/{MELAMED_KEY}/{m.path}` | "
            f"`{m.url}` (direct_url) | {m.bytes} | `{m.sha256[:12]}` |"
        )
    return "\n".join(lines)


def main() -> None:
    """Copy, record, fetch, verify and measure, as asked."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(DEFAULT_SOURCE))
    parser.add_argument("--copy", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--melamed", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--table", action="store_true", help="print the note table")
    args = parser.parse_args()
    data_root = os.environ.get("DATA_ROOT") or dotenv_values(REPO / ".env")["DATA_ROOT"]
    assert data_root is not None
    for placement in PLACEMENTS:
        if args.copy:
            print("\n".join(copy_placement(placement, args.source, data_root)))
        if args.record:
            print(
                f"recorded {placement.slug}: {record_placement(placement, data_root)}"
            )
    if args.melamed:
        print(f"recorded melamed2013: {fetch_melamed(data_root)}")
    if args.verify:
        print(json.dumps(verify_all(data_root, args.source), indent=2))
    if args.measure:
        out = {
            "script": SCRIPT,
            "source_folder": str(args.source),
            "deposited_at": DEPOSITED_AT,
            "verification": verify_all(data_root, args.source),
            "melamed2013_mavedb": measure_melamed(data_root),
        }
        RESULTS.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
        print(f"wrote {RESULTS}")
    if args.table:
        print(note_table(data_root))


if __name__ == "__main__":
    main()
