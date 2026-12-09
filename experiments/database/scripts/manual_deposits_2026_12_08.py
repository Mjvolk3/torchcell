# experiments/database/scripts/manual_deposits_2026_12_08.py
# [[experiments.database.scripts.manual_deposits_2026_12_08]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/manual_deposits_2026_12_08.py
r"""Deposit, record and verify the owner's browser downloads of 2026-12-08.

On 2026-12-08 the owner downloaded, in a browser, the supplementary files scripts could
not fetch for eleven yeast dataset papers and left them in one folder (43 files). This
script copies each file into the mirror its to-do entry names
(``experiments/database/results/onboarding_manual_todos.json``, ``kind == "download"``)
and records it the way the 2026-10-12 deposits were recorded
(:mod:`torchcell.literature.manual_deposit`). The owner's folder is only read.

Placement. A to-do whose ``target_dir`` is the literature mirror gets its files as
``<key>/si/si<N>.<ext>``, the naming :mod:`torchcell.literature.capture_si` uses, so
``scripts/lit_capture_si.py <key> --ocr-recorded`` OCRs the PDFs and the onboarding
pipeline finds them. A to-do whose ``target_dir`` is the raw mirror gets its data files
as ``<key>/data/<publisher's name>``; a supplementary PDF of such a row still goes to
the literature mirror, because that is where PDFs are OCR'd. The browser's `` (n)``
suffix is not part of a publisher name: the deposit record keeps the name as downloaded
(``original_filename``) and the description gives the publisher's name.

Modes, each idempotent:

``--copy``     copy every declared file from ``--source`` (sha256 checked before and
               after; a target holding other bytes is refused, never overwritten) and
               unpack the declared members of the Chica 2026 Dryad archive.
``--record``   write ``DEPOSIT.md`` and ``SHA256SUMS.txt`` beside the files and extend
               each key's ``manifest.json``.
``--causton``  fetch the two public copies of the Causton 2001 per-gene table through
               :mod:`torchcell.literature.retrieve`, each into its own new directory,
               check the pinned sha256, store them as ``si/si1.txt`` and ``si/si2.txt``
               and record the retrievals.
``--verify``   re-hash every deposited file, re-read archive members, and check the
               files the mirror already held.
``--measure``  measure the two Causton copies against each other and write
               ``experiments/database/results/manual_deposits_2026_12_08.json``.
``--table``    print the deposit table of the Dendron note.

Run from the repo root::

    python experiments/database/scripts/manual_deposits_2026_12_08.py --copy --record
    python experiments/database/scripts/manual_deposits_2026_12_08.py --causton
    python experiments/database/scripts/manual_deposits_2026_12_08.py --verify --measure
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Final, Literal

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict

from torchcell.literature.manifest import (
    ROLE_RAW_DATA,
    ROLE_SI_DATA,
    ROLE_SI_PDF,
    ArtifactRecord,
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

REPO: Final = Path(__file__).resolve().parents[3]
SCRIPT: Final = "experiments/database/scripts/manual_deposits_2026_12_08.py"
RESULTS: Final = REPO / "experiments/database/results/manual_deposits_2026_12_08.json"
DEFAULT_SOURCE: Final = "/tmp/screenshots/2026-11-08-blockers"
OWNER: Final = "the owner (mjvolk3), browser download"
DEPOSITED_AT: Final = "2026-12-08"
Mirror = Literal["torchcell-library", "torchcell-raw"]


class Placement(BaseModel):
    """One deposit, the mirror it goes to and what the key still lacks."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    slug: str
    mirror: Mirror
    deposit: ManualDeposit
    si_expected: tuple[str, ...]


class Held(BaseModel):
    """A downloaded file that was not copied, and why."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    slug: str
    as_downloaded: str
    sha256: str
    bytes: int
    reason: str
    held_at: str | None = None


def _files(
    rows: tuple[tuple[str, str, str, int, str, str, str], ...],
    container: str | None = None,
) -> tuple[DepositedFile, ...]:
    """``(arrived as, path, role, bytes, sha256, arrived hh:mm:ss, holds)`` rows."""
    return tuple(
        DepositedFile(
            path=path,
            role=role,
            sha256=sha,
            bytes=size,
            original_filename=name,
            arrived_at=f"2026-12-08T{clock}-06:00",
            container=container,
            description=holds,
        )
        for name, path, role, size, sha, clock, holds in rows
    )


def _recipe(url: str, what: str, where: str) -> str:
    return (
        f"open {url} in a browser, download {what}, and copy each file unchanged to "
        f"{where} under the deposited name in the table below; then verify every sha256"
    )


SCIENCE: Final = "https://www.science.org/doi/suppl/10.1126/science."

# fmt: off
NAGALAKSHMI: Final = Placement(
    slug="nagalakshmi2008", mirror="torchcell-library",
    deposit=ManualDeposit(
        citation_key="nagalakshmiTranscriptionalLandscapeYeast2008",
        doi="10.1126/science.1158441",
        title="The Transcriptional Landscape of the Yeast Genome Defined by RNA Sequencing",
        source_url=f"{SCIENCE}1158441",
        retrieval_command=_recipe(f"{SCIENCE}1158441", "the Supporting Online Material PDF and the zipped Tables S2 to S6", "si/"),
        retrieved_by=OWNER, deposited_at=DEPOSITED_AT, issues=(1512,),
        note="the Science Supporting Online Material. The PDF's first page lists Materials and Methods, Figs. S1 to S6, Table S1 and References; Tables S2 to S6 are five .xls workbooks inside the zip, which is kept whole",
        files=_files((
            ("1158441-nagalakshmi-som.pdf", "si/si1.pdf", ROLE_SI_PDF, 4343081, "4c5110c95f988f8548f437c390c38ecc0b5d26c68d993631b3387582b0f06da7", "23:23:30", "Supporting Online Material, 17 pages: Materials and Methods, Figs. S1 to S6, Table S1, References"),
            ("1158441_tables_s2_to_s6.zip", "si/si2.zip", ROLE_SI_DATA, 478137, "3f4fbe1db9fdf88997183a710e0d9023f47826c22dc4bb0811027ad131437260", "23:23:29", "zip of TableS2.xls, TableS3.xls, TableS4.xls, TableS5.xls and TableS6.xls"),
        )),
    ),
    si_expected=(
        "Supporting Online Material PDF (Methods, Figs. S1 to S6, Table S1) and the zipped Tables S2 to S6: DEPOSITED 2026-12-08 by the owner (manual_browser, #1512) as si/si1.pdf and si/si2.zip",
    ),
)

LEE: Final = Placement(
    slug="lee2014", mirror="torchcell-library",
    deposit=ManualDeposit(
        citation_key="leeMappingCellularResponse2014",
        doi="10.1126/science.1250217",
        title="Mapping the Cellular Response to Small Molecules Using Chemogenomic Fitness Signatures",
        source_url=f"{SCIENCE}1250217",
        retrieval_command=_recipe(f"{SCIENCE}1250217", "Tables S1 to S10 and the revised Table S8 (1250217s1.xlsx to 1250217s10.xlsx, 1250217tables8_revised.xlsx)", "si/"),
        retrieved_by=OWNER, deposited_at=DEPOSITED_AT, issues=(1368,),
        note="the eleven Science supplementary workbooks. None of them is a strain by screen fitness-defect matrix: Table S1 lists the screens, Table S2 the HIP hits and Table S9 the strains. The supplement's first page names a second location for the data, the HIPHOP site at chemogenomics.pharmacy.ubc.ca. The two supplementary PDFs of the same download were already in the key (see the results JSON)",
        files=_files((
            ("1250217s1.xlsx", "si/si3.xlsx", ROLE_SI_DATA, 6614968, "9b7164589921745a197380bf2235148eca437b7f633d66b6d005b5a6647c885c", "23:23:40", "1250217s1.xlsx, Table S1 compound library: sheet 'compound library', 3,357 rows by 22 columns"),
            ("1250217s2 (1).xlsx", "si/si4.xlsx", ROLE_SI_DATA, 10833646, "6a74854a3e7ef3802e7cc3ed355e98bc168882387f36bff4159b8ff8c262a0c7", "23:23:39", "1250217s2.xlsx, Table S2 HIP hits: sheets 'HIP hits', 'established cmpds', 'follow-up assay detail'"),
            ("1250217s3 (1).xlsx", "si/si5.xlsx", ROLE_SI_DATA, 44810, "ecd0bc9b3767836c13a7c4a9757266c04e2bd556dc30daf67cb6ec7e1a2c0b48", "23:23:37", "1250217s3.xlsx, Table S3 inhibitory concentrations of 152 compounds"),
            ("1250217s4 (1).xlsx", "si/si6.xlsx", ROLE_SI_DATA, 164129, "b766d8b638d952c502d941fca9e688b4af445d3f5a29801483c25a9dd1efa526", "23:23:37", "1250217s4.xlsx, Table S4 response signatures: sheets 'major', 'minor'"),
            ("1250217s5 (1).xlsx", "si/si7.xlsx", ROLE_SI_DATA, 379225, "f06631b6831ee5ca5cd0a9683518906118dd3dfda461b788655c45d832ecaa67", "23:23:37", "1250217s5.xlsx, Table S5 bioactivity enrichment"),
            ("1250217s6 (1).xlsx", "si/si8.xlsx", ROLE_SI_DATA, 21601, "3fda01a80b85f1c2625ca028917f379d60a64ff0c86161a4061e9c7bb47b0773", "23:23:37", "1250217s6.xlsx, Table S6 genetic interaction profile enrichment"),
            ("1250217s7 (1).xlsx", "si/si9.xlsx", ROLE_SI_DATA, 4605250, "0e134bcf8a8dd83fba1e397a1966974926f80a42a94a2ecfc392110056acebb9", "23:23:37", "1250217s7.xlsx, Table S7 process relationships"),
            ("1250217s8 (1).xlsx", "si/si10.xlsx", ROLE_SI_DATA, 20142, "ea2edac28253f1ddfdaf448749d815f579277bc32209dbf51e62a25423e47e5a", "23:23:36", "1250217s8.xlsx, Table S8 chemical moiety enrichment as first published"),
            ("1250217s9 (1).xlsx", "si/si11.xlsx", ROLE_SI_DATA, 5809149, "3e17eb703f5b4349ab8bfeb4e8b08661df5524e780229265854d801b0a960c90", "23:23:36", "1250217s9.xlsx, Table S9 strain list: sheet 'strain list', 5,906 rows by 10 columns. The download '1250217s9 (2).xlsx' is the same bytes"),
            ("1250217s10 (1).xlsx", "si/si12.xlsx", ROLE_SI_DATA, 372495, "b685ad54496b0a74f83692a4e3c4dc27fdefe162761929e165bae3c69f4449fe", "23:23:39", "1250217s10.xlsx, Table S10 robustness of the HIPHOP profile clusters"),
            ("1250217tables8_revised (1).xlsx", "si/si13.xlsx", ROLE_SI_DATA, 385161, "b0cc930b7fbc634af0bb4958327f4224c73392f2ee2de2a833b0e3617408dd07", "23:23:35", "1250217tables8_revised.xlsx, the revised Table S8 with the sheet 'fragment-compound mapping'. The download '1250217tables8_revised (2).xlsx' is the same bytes"),
        )),
    ),
    si_expected=(
        "Tables S1 to S10 and the revised Table S8: DEPOSITED 2026-12-08 by the owner (manual_browser, #1368) as si/si3.xlsx to si/si13.xlsx",
        "the strain by screen fitness-defect score matrix: NOT in Tables S1 to S10 (measured from the sheet names and dimensions). The supplement names http://chemogenomics.pharmacy.ubc.ca/HIPHOP/ as the download site; no copy is in the mirror",
        "paper.pdf of this key is the corrected Supplementary Materials PDF (lee.sm.v2.pdf, 87 pages), not the article; si/si1.pdf is the first Supplementary Materials PDF (lee.sm.pdf, 73 pages), and si/si2.pdf (5 pages) is the article. The Zotero item's main attachment and supplement are swapped",
    ),
)

PUCHTA: Final = Placement(
    slug="puchta2016", mirror="torchcell-library",
    deposit=ManualDeposit(
        citation_key="puchtaNetworkEpistaticInteractions2016",
        doi="10.1126/science.aaf0965",
        title="Network of epistatic interactions within a yeast snoRNA",
        source_url=f"{SCIENCE}aaf0965",
        retrieval_command=_recipe(f"{SCIENCE}aaf0965", "the Supplementary Materials PDF", "si/"),
        retrieved_by=OWNER, deposited_at=DEPOSITED_AT, issues=(1403,),
        note="the Science Supplementary Materials PDF; its first page lists Materials and Methods, Figs. S1 to S11, Tables 1 and 2 and References",
        files=_files((
            ("aaf0965_puchta_sm.pdf", "si/si1.pdf", ROLE_SI_PDF, 7852884, "7dfb1801251904035e1c196b4c62d6b6401dc6e6294d69a7687a9b4ded7a8c1f", "23:23:29", "Supplementary Materials, 36 pages: Materials and Methods, Figs. S1 to S11, Tables 1 and 2, References"),
        )),
    ),
    si_expected=(
        "Supplementary Materials PDF: DEPOSITED 2026-12-08 by the owner (manual_browser, #1403) as si/si1.pdf",
    ),
)

HACKETT_SM: Final = Placement(
    slug="hackett2016", mirror="torchcell-library",
    deposit=ManualDeposit(
        citation_key="hackettSystemslevelAnalysisMechanisms2016",
        doi="10.1126/science.aaf2786",
        title="Systems-level analysis of mechanisms regulating yeast metabolic flux",
        source_url="https://www.science.org/doi/10.1126/science.aaf2786",
        retrieval_command=_recipe("https://www.science.org/doi/10.1126/science.aaf2786", "the Supplementary Materials PDF", "si/"),
        retrieved_by=OWNER, deposited_at=DEPOSITED_AT, issues=(1367,),
        note="the Science Supplementary Materials PDF; its first page lists Figs. S1 to S15, Tables S1 to S6, captions for Tables S7 to S9 and References. Tables S7 to S9 are in the raw mirror (data/)",
        files=_files((
            ("aaf2786-hackett-sm.pdf", "si/si1.pdf", ROLE_SI_PDF, 3626989, "724d7a3040033fa696bfce772c5274a6d62db8115fa35827bd1f069ce2bc0e52", "23:23:40", "Supplementary Materials, 32 pages: Figs. S1 to S15, Tables S1 to S6, captions for Tables S7 to S9"),
        )),
    ),
    si_expected=(
        "Supplementary Materials PDF (Tables S1 to S6 inside): DEPOSITED 2026-12-08 by the owner (manual_browser, #1367) as si/si1.pdf; Tables S7 to S9 are in torchcell-raw/hackettSystemslevelAnalysisMechanisms2016/data/",
    ),
)

HACKETT_DATA: Final = Placement(
    slug="hackett2016", mirror="torchcell-raw",
    deposit=ManualDeposit(
        citation_key="hackettSystemslevelAnalysisMechanisms2016",
        doi="10.1126/science.aaf2786",
        title="Systems-level analysis of mechanisms regulating yeast metabolic flux",
        source_url="https://www.science.org/doi/10.1126/science.aaf2786",
        retrieval_command=_recipe("https://www.science.org/doi/10.1126/science.aaf2786", "Tables S7, S8 and S9", "data/"),
        retrieved_by=OWNER, deposited_at=DEPOSITED_AT, issues=(1367,),
        note="Science Tables S7 to S9. Table S9 is an OOXML workbook under an .xls name (its first bytes are 'PK'), so openpyxl reads it from bytes and xlrd does not",
        files=_files((
            ("aaf2786-hackett-sm-table-s7.xlsx", "data/aaf2786-hackett-sm-table-s7.xlsx", ROLE_RAW_DATA, 35348, "942276737f90f868271f410a7876c1ddb09df402e6cd3cb5b640673f0d80dd6e", "23:23:41", "Table S7: sheet 'S7-All_tested_regulators', 732 rows"),
            ("aaf2786-hackett-sm-table-s8.xlsx", "data/aaf2786-hackett-sm-table-s8.xlsx", ROLE_RAW_DATA, 16932, "25267f57288c5a58fa8ba1a9964411fba41abe9699fb57efeb075425d1e061d0", "23:23:41", "Table S8: sheet 'S8-MLsummary', 146 rows"),
            ("aaf2786-hackett-sm-table-s9.xls", "data/aaf2786-hackett-sm-table-s9.xls", ROLE_RAW_DATA, 836705, "9fc02fa1fb3089f0665dba25174563600134afd3a1be4de29a549c15018923ae", "23:23:41", "Table S9, the data: sheets 'Chemostat Information' (28 rows), 'Protein log2 RA' (1,188 rows by 26 columns), 'Metabolite log2 RA', 'FBA Fluxes', 'Media Exchange', 'Biomass Composition', 'Boundary Flux' and three more"),
        )),
    ),
    si_expected=(
        "Tables S7 to S9: DEPOSITED 2026-12-08 by the owner (manual_browser, #1367) under data/; Table S9 holds the per-record values. Tables S1 to S6 are inside the Supplementary Materials PDF, torchcell-library/hackettSystemslevelAnalysisMechanisms2016/si/si1.pdf",
    ),
)

BRABERG: Final = Placement(
    slug="braberg2020", mirror="torchcell-library",
    deposit=ManualDeposit(
        citation_key="brabergGeneticInteractionMapping2020",
        doi="10.1126/science.aaz4910",
        title="Genetic interaction mapping informs integrative structure determination of protein complexes",
        source_url=f"{SCIENCE}aaz4910",
        retrieval_command=_recipe(f"{SCIENCE}aaz4910", "the Supplementary Materials PDF, the MDAR checklist, Data S1 to S3 and Tables S1, S2 and S4 to S7", "si/"),
        retrieved_by=OWNER, deposited_at=DEPOSITED_AT, issues=(1436,),
        note="every file on the Science supplement page. Tables S3, S8 and S9 are inside the PDF (its first page says so). The three Data archives are kept whole; each also carries macOS '__MACOSX/' and '.DS_Store' members, which nothing reads",
        files=_files((
            ("aaz4910_braberg_sm.pdf", "si/si1.pdf", ROLE_SI_PDF, 18549340, "67a7382c3e590b702ae5deb1cb68f6a9754d39c679d5f5176535d4e8b75657b0", "23:48:15", "Supplementary Materials, 48 pages: Figs. S1 to S11, Tables S3, S8 and S9, captions, References"),
            ("aaz4910_mdar_reproducibility_checklist.pdf", "si/si2.pdf", ROLE_SI_PDF, 172487, "0d104964af7e06d27896a207917bb88795291a5a79475f9dc7eb2227e61eb0d5", "23:48:09", "MDAR reproducibility checklist, 4 pages"),
            ("aaz4910_data_s1.zip", "si/si3.zip", ROLE_SI_DATA, 5913899, "4fd5e8a7b7a74e6d295b3688ef9966d0f80fceca51fd47c31a2708152625f6d5", "23:48:12", "Data S1, the histone pE-MAP: 'Data S1/histone_pemap_pairwise.txt' (12,432,729 B, the pairwise S-scores), the clustered .cdt, .gtr, .atr, .jtv and About.txt"),
            ("aaz4910_data_s2.zip", "si/si4.zip", ROLE_SI_DATA, 234799, "9ba89c42335a5fcd96c490ef2f8a088d31627e711008d5161eb561013bc4f911", "23:48:11", "Data S2: 'Data S2/1id3_mod.pdb', the nucleosome structure model"),
            ("aaz4910_data_s3.zip", "si/si5.zip", ROLE_SI_DATA, 16873648, "55151da3ff6edc6d4a27e065e35bd4c4c7df64f6ae1a66352c102ca49ebd79ee", "23:48:11", "Data S3, the correlation map: 'Data S3/histone_correl_pairwise.txt' (40,154,831 B), the clustered .cdt, .gtr, .atr, .jtv and About.txt"),
            ("aaz4910_table_s1.xlsx", "si/si6.xlsx", ROLE_SI_DATA, 74208, "514f744e97edcd4fead466130b210485f23640cfea85c5b04b2f20f2ae94227c", "23:48:09", "Table S1: sheets 'Histone mutant strain list' (577 rows) and 'Library alleles' (1,533 rows, base strain BY4741)"),
            ("aaz4910_table_s2.xlsx", "si/si7.xlsx", ROLE_SI_DATA, 9983, "8a7a620087763294a2175606190ab08c57684d07040ff30ad74062f1ee92bf76", "23:48:09", "Table S2, strains used for RNA-seq"),
            ("aaz4910_table_s4.xlsx", "si/si8.xlsx", ROLE_SI_DATA, 9556, "ba87789c7ed7397ada7fa9c604427413ab4bff75ebdb9d4d7b9cbfd69c2dc316", "23:48:09", "Table S4, genetic interactions of modifier and residue pairs"),
            ("aaz4910_table_s5.xlsx", "si/si9.xlsx", ROLE_SI_DATA, 285200, "ef8bc973c78f9633c8d6226d11301def46f905148b1745c0b5219b7eaa8b7c07", "23:48:09", "Table S5, process annotations and GSEA outputs"),
            ("aaz4910_table_s6.xlsx", "si/si10.xlsx", ROLE_SI_DATA, 14928, "1a7721d0663a6d3b0fc6adf4788b19b97524e3aeb0b43b84c74fb586531a5d35", "23:48:08", "Table S6, mutation frequency and H3K56 acetylation levels"),
            ("aaz4910_table_s7.xlsx", "si/si11.xlsx", ROLE_SI_DATA, 17810, "8598bd817e2481ce8f16a5dd3309d61a397dc55b9937e464d50c1c5a9b947ffd", "23:48:08", "Table S7, qPCR fold changes of single and double mutants"),
        )),
    ),
    si_expected=(
        "Supplementary Materials PDF, MDAR checklist, Data S1 to S3 and Tables S1, S2 and S4 to S7: DEPOSITED 2026-12-08 by the owner (manual_browser, #1436) as si/si1.pdf to si/si11.xlsx; Tables S3, S8 and S9 are inside si/si1.pdf",
    ),
)

SADHU: Final = Placement(
    slug="sadhu2016", mirror="torchcell-library",
    deposit=ManualDeposit(
        citation_key="sadhuCRISPRdirectedMitoticRecombination2016a",
        doi="10.1126/science.aaf5124",
        title="CRISPR-directed mitotic recombination enables genetic mapping without crosses",
        source_url=f"{SCIENCE}aaf5124",
        retrieval_command=_recipe(f"{SCIENCE}aaf5124", "the Supplementary Materials PDF", "si/"),
        retrieved_by=OWNER, deposited_at=DEPOSITED_AT, issues=(1485,),
        note="the publisher's Supplementary Materials PDF (the to-do named the NIHMS793045 .docx of the author manuscript; this is the Science copy of the same supplement). Its first page lists Materials and Methods, Figs. S1 to S7, Tables S1 and S2 and References",
        files=_files((
            ("sadhu-sm.pdf", "si/si1.pdf", ROLE_SI_PDF, 2708144, "da4256c46dd114e96915cad5f198baa64549b1f0c7344b6b92bf40e6b7576ba7", "23:23:27", "Supplementary Materials, 27 pages: Materials and Methods, Figs. S1 to S7, Tables S1 and S2, References"),
        )),
    ),
    si_expected=(
        "Supplementary Materials PDF: DEPOSITED 2026-12-08 by the owner (manual_browser, #1485) as si/si1.pdf",
    ),
)

LI: Final = Placement(
    slug="li2016", mirror="torchcell-library",
    deposit=ManualDeposit(
        citation_key="liFitnessLandscapeTRNA2016",
        doi="10.1126/science.aae0568",
        title="The fitness landscape of a tRNA gene",
        source_url="https://www.science.org/doi/10.1126/science.aae0568",
        retrieval_command=_recipe("https://www.science.org/doi/10.1126/science.aae0568", "the Supplementary Materials PDF", "si/"),
        retrieved_by=OWNER, deposited_at=DEPOSITED_AT, issues=(1369,),
        note="the Science Supplementary Materials PDF, the only supplementary file of this article that was downloaded; its first page lists Materials and Methods, Figs. S1 to S11, Tables S1 to S4 and References, so Tables S1 to S4 are pages of this PDF, not separate data files. The to-do named the raw mirror; a PDF goes to the literature mirror to be OCR'd",
        files=_files((
            ("li.sm.pdf", "si/si1.pdf", ROLE_SI_PDF, 645548, "976fdef50afd2f5109aaf84d39330646031dcdc9e34368d745c7861e4bda7b53", "23:23:30", "Supplementary Materials, 26 pages: Materials and Methods, Figs. S1 to S11, Tables S1 to S4, References"),
        )),
    ),
    si_expected=(
        "Supplementary Materials PDF with Tables S1 to S4 inside: DEPOSITED 2026-12-08 by the owner (manual_browser, #1369) as si/si1.pdf",
    ),
)

CUBILLOS: Final = Placement(
    slug="cubillos2013", mirror="torchcell-library",
    deposit=ManualDeposit(
        citation_key="cubillosHighResolutionMappingComplex2013",
        doi="10.1534/genetics.113.155515",
        title="High-Resolution Mapping of Complex Traits with a Four-Parent Advanced Intercross Yeast Population",
        source_url="http://www.genetics.org/lookup/suppl/doi:10.1534/genetics.113.155515/-/DC1",
        retrieval_command=_recipe("http://www.genetics.org/lookup/suppl/doi:10.1534/genetics.113.155515/-/DC1", "Table S2 (TableS2.xlsx)", "si/"),
        retrieved_by=OWNER, deposited_at=DEPOSITED_AT, issues=(1514,),
        note="Table S2, the one supplementary file the archive index did not hold (the key's si/si1.pdf to si/si19.pdf came from Wayback captures). One sheet, 'Phenotype_results', headed 'Table S2', with a column 'F12 Segregant'; the workbook's creator is Francisco Cubillos. The segregant genotypes were not in the download",
        files=_files((
            ("tables2.xlsx", "si/si20.xlsx", ROLE_SI_DATA, 65470, "a3bd84047349d922912507a63fb23a88586a85e472ae034d2c4e915ce958d70e", "23:23:44", "Table S2, per-segregant phenotypes: sheet 'Phenotype_results', 203 rows by 28 columns (lag, rate, efficiency per condition and experiment)"),
        )),
    ),
    si_expected=(
        "Table S2 (per-segregant phenotypes): DEPOSITED 2026-12-08 by the owner (manual_browser, #1514) as si/si20.xlsx",
        "the segregant genotypes: not among the supplementary files and not downloaded; still missing",
    ),
)

BRETTNER: Final = Placement(
    slug="brettner2024", mirror="torchcell-library",
    deposit=ManualDeposit(
        citation_key="brettnerUltraHighthroughputMassively2024",
        doi="10.1002/yea.3927",
        title="An ultra high-throughput, massively multiplexable, single-cell RNA-seq platform in yeasts",
        source_url="https://onlinelibrary.wiley.com/doi/10.1002/yea.3927",
        retrieval_command=_recipe("https://onlinelibrary.wiley.com/doi/10.1002/yea.3927", "Supporting Information files yea3927-sup-0001 and yea3927-sup-0002", "si/"),
        retrieved_by=OWNER, deposited_at=DEPOSITED_AT, issues=(1341,),
        note="the two Wiley Supporting Information workbooks. Table 2 holds the sheet 'Round 1 RT Barcodes' with a WellPosition column (A1, A2, ...) beside each round-1 primer sequence, which is the barcode-to-well map",
        files=_files((
            ("yea3927-sup-0001-supplementary_table_1.xlsx", "si/si1.xlsx", ROLE_SI_DATA, 103596, "1f2af9e3d1a1429715695617794c2d8c18eeb9fde4d4615f1a176ca6e412cc72", "23:48:08", "Supplementary Table 1, marker genes per cluster: sheets 'cluster 0' to 'cluster 11'"),
            ("yea3927-sup-0002-supplementary_table_2.xlsx", "si/si2.xlsx", ROLE_SI_DATA, 26634, "ac7e2ddb712974a648e5028d2f836565b2e6277e9d9b57fc3c0e3656cbc578ff", "23:48:08", "Supplementary Table 2, oligonucleotides: sheets 'General Oligonucleotides', 'KGS Indexing Primers', 'Round 1 RT Barcodes' (99 rows, WellPosition), 'Round 2 Ligation Barcodes', 'Round 3 Ligation Barcodes'"),
        )),
    ),
    si_expected=(
        "Supporting Information Tables 1 and 2: DEPOSITED 2026-12-08 by the owner (manual_browser, #1341) as si/si1.xlsx and si/si2.xlsx; Table 2 sheet 'Round 1 RT Barcodes' gives the well of each round-1 barcode",
    ),
)

DRYAD_ZIP: Final = "data/doi_10_5061_dryad_cfxpnvxdh__v20251206.zip"
_CHICA_MEMBERS: Final = (
    ("Data_File_S1.xlsx", 1128102, "3b97c101ee4800597240260bb86f412450d34989687bc98ac39e3fdb66afea68"),
    ("Data_File_S2.xlsx", 52670822, "a016f8b36468dba0a737fcf7e485a63918338d4dad49a0ef2481419a37dfb240"),
    ("Data_File_S3.xlsx", 1249928, "0b18e3554a43004caf83849ab18a51a28580540b4bbeb3b81caca576489202d0"),
    ("Data_File_S4.xlsx", 4492658, "13617725600dc357fd6b1a2fbda409c6f336cc9f4b99fded027674fc7f433ade"),
    ("Data_File_S5.xlsx", 298213, "85dc2397de7dabefeee4b9c6a347180eadf025160bd1f204cf7983f64460c6b5"),
    ("Data_File_S6.xlsx", 4009978, "5b0435a2a2b7e555923a1568a142414540d4691f838bc0bd336db7c0d243ae50"),
    ("Data_File_S7.xlsx", 13419728, "7542b3bfe15edcb8e12c1e4c5d37dc29168595d67b4de97e9282e35cf6220026"),
    ("Data_File_S8.xlsx", 2139178, "f4a7f92804683684491226accd7984a375d4b051808e5e9615a6516fc4642613"),
    ("Data_File_S9.xlsx", 595878, "3cd6c9e99b3c149c53770089e0c06916b28cf0bb6ced66916a22c517b3c4b8e3"),
    ("Data_File_S10.xlsx", 1856727, "726c302225bd86812e1a57a92544a72c8026c3a7da3a5326f197159763054741"),
    ("Data_File_S11.xlsx", 1506440, "a838832fc4fe432eaba5c0368d5a0725eba5331317dc10d76a0b3d4e1c315ab5"),
    ("Data_File_S12.xlsx", 295062, "578f1f816741890f604db48e7748599a65075ee66780ab6fd31b37f4ffd75b0a"),
    ("Data_File_S13.xlsx", 175017, "9b0d5ce1cec2b62bc9f66f0e18d1e78f3875e3a58252c0dad7e2266c848a2df9"),
    ("Data_File_S14.xlsx", 5232451, "c65888771151983182e3ea5c89787aaa553460a8114518415b5529344ea6a71a"),
    ("Data_File_S18.xlsx", 64495448, "8ced2ddc6b38baead07404674bad5369f51326e787d52fb95f42f27f00c71441"),
    ("Chica_et_al_Data_description_Readme_20251105.rtf", 342559, "3804a7eadea013c6620455948dd4238768a8480c11a3b19c7b7f04bb62cfde35"),
    ("README.md", 22823, "86aa16755355077231b67eb0849206e25dca1d35b08692028763c1496a874b57"),
    ("R_code_Chica_et_al.zip", 168171, "ce47fd6d04b28d3e99a45b5a4edf58396607a938b824af65af1d34da1e8848b1"),
)
#: Members of the Dryad archive left inside it (the to-do: only if the loader needs them).
CHICA_NOT_UNPACKED: Final = {
    "Data_File_S15.zip": 931971854,
    "Data_File_S16.zip": 49175661,
    "Data_File_S17.zip": 8287570501,
}
CHICA: Final = Placement(
    slug="chica2026", mirror="torchcell-raw",
    deposit=ManualDeposit(
        citation_key="chicaTimeresolvedFunctionalGenomics2026",
        doi="10.1038/s41556-025-01837-0",
        title="Time-resolved functional genomics using deep learning reveals global hierarchical control of autophagy",
        source_url="https://datadryad.org/dataset/doi:10.5061/dryad.cfxpnvxdh",
        retrieval_command=(
            "open https://datadryad.org/dataset/doi:10.5061/dryad.cfxpnvxdh in a browser, choose 'Download full dataset' (version of 2025-12-06, one zip of 21 files), copy the zip unchanged to data/, then unpack the members in the table below beside it and verify every sha256"
        ),
        retrieved_by=OWNER, deposited_at=DEPOSITED_AT, issues=(1390,),
        note="the whole Dryad deposit doi:10.5061/dryad.cfxpnvxdh as one archive of 21 stored (uncompressed) members, kept as the container. Eighteen members are unpacked beside it; Data_File_S15.zip (931,971,854 B), Data_File_S16.zip (49,175,661 B) and Data_File_S17.zip (8,287,570,501 B) stay inside the archive until a loader needs them",
        files=(
            *_files(((
                "doi_10_5061_dryad_cfxpnvxdh__v20251206.zip", DRYAD_ZIP, ROLE_RAW_DATA, 9422820263, "a9e8826eb2943f81644f113720e4c2d332e5f94011d60f1f29e50194fc82ddaa", "23:48:08", "the Dryad deposit, 21 members: Data_File_S1 to S14 and S18 (.xlsx), Data_File_S15 to S17 (.zip), the Readme .rtf, README.md and R_code_Chica_et_al.zip",
            ),)),
            *_files(
                tuple(
                    (name, f"data/{name}", ROLE_RAW_DATA, size, sha, "23:48:08", f"member {name} of the Dryad archive")
                    for name, size, sha in _CHICA_MEMBERS
                ),
                container=DRYAD_ZIP,
            ),
        ),
    ),
    si_expected=(
        "Dryad doi:10.5061/dryad.cfxpnvxdh, full dataset archive: DEPOSITED 2026-12-08 by the owner (manual_browser, #1390) under data/, with Data_File_S1 to S14, S18, the Readme .rtf, README.md and R_code_Chica_et_al.zip unpacked beside it",
        "Data_File_S15.zip, Data_File_S16.zip and Data_File_S17.zip: inside the archive, not unpacked; unpack only if the loader reads them",
    ),
)
# fmt: on

PLACEMENTS: Final = (
    NAGALAKSHMI, LEE, PUCHTA, HACKETT_SM, HACKETT_DATA, BRABERG,
    SADHU, LI, CUBILLOS, BRETTNER, CHICA,
)  # fmt: skip

_LEE_KEY: Final = "torchcell-library/leeMappingCellularResponse2014"
_DEN_KEY: Final = "torchcell-library/denervaudChemostatArrayEnables2013"
_S9: Final = "3e17eb703f5b4349ab8bfeb4e8b08661df5524e780229265854d801b0a960c90"
_S8R: Final = "b0cc930b7fbc634af0bb4958327f4224c73392f2ee2de2a833b0e3617408dd07"
_PAP: Final = "1b4937cd8133c3f432e06fa74da5461aa8f55aedf06af57390a246b85b6c6c14"
#: Downloads that were not copied: the mirror already holds the bytes, the download
#: repeats another one, or the file is not a supplement.
HELD: Final = (
    Held(slug="lee2014", as_downloaded="lee.sm (2).pdf", bytes=3953019, sha256="3ebc5cd1c4c165ad17476c7ef8b7de2b621b1c734192ad9f46bc03069c90aca9", held_at=f"{_LEE_KEY}/si/si1.pdf", reason="already in the mirror with the same sha256 (a Zotero attachment, OCR'd as si/si1.md): the first Supplementary Materials PDF, 73 pages"),
    Held(slug="lee2014", as_downloaded="lee.sm.v2 (1).pdf", bytes=18572603, sha256="d0c1a4f7b2c594f3e931fd357e06bce583842bdd4db60822992dca31a73366ca", held_at=f"{_LEE_KEY}/paper.pdf", reason="already in the mirror with the same sha256, as paper.pdf: the key's paper.pdf is the corrected Supplementary Materials PDF (87 pages, 'Corrected 15 May 2014'), not the article"),
    Held(slug="lee2014", as_downloaded="1250217s9 (2).xlsx", bytes=5809149, sha256=_S9, held_at=f"{_LEE_KEY}/si/si11.xlsx", reason="byte-identical second download of '1250217s9 (1).xlsx'; deposited once"),
    Held(slug="lee2014", as_downloaded="1250217tables8_revised (2).xlsx", bytes=385161, sha256=_S8R, held_at=f"{_LEE_KEY}/si/si13.xlsx", reason="byte-identical second download of '1250217tables8_revised (1).xlsx'; deposited once"),
    Held(slug="denervaud2013", as_downloaded="pnas.201308265si.pdf", bytes=604886, sha256="66f778bbb1ee72d2fd49cac4cecf1a452995014d03efa02dee0d9cb8d1989c23", held_at=f"{_DEN_KEY}/si/si1.pdf", reason="already in the mirror with the same sha256 (Wayback capture 20220122153251, OCR'd as si/si1.md): 2 pages, the legends of Movies S1 to S4"),
    Held(slug="denervaud2013", as_downloaded="sapp.pdf", bytes=18879372, sha256="9d3a3de3e038063d2b14f6c73478eee3b3fb2214ae7dff761e4508aac1d62f12", held_at=f"{_DEN_KEY}/si/si2.pdf", reason="already in the mirror with the same sha256 (Wayback capture 20220122152751, OCR'd as si/si2.md): the SI Appendix, 83 pages"),
    Held(slug="puchta2016", as_downloaded="papv2.pdf", bytes=2002400, sha256=_PAP, reason="not a supplement: the Science First Release article PDF (8 pages, 'First release: 14 April 2016'). The key's paper.pdf is other bytes (sha256 e19200b5a026..., 3,296,560 B, 6 pages) and is not overwritten; not deposited"),
    Held(slug="puchta2016", as_downloaded="papv3.pdf", bytes=2002400, sha256=_PAP, reason="byte-identical to papv2.pdf; not deposited"),
)  # fmt: skip

# --------------------------------------------------------------------------- #
# Causton 2001: two public copies of the per-gene table (#1504), scripted
# --------------------------------------------------------------------------- #
CAUSTON_KEY: Final = "caustonRemodelingYeastGenome2001"
CAUSTON_DOI: Final = "10.1091/mbc.12.2.323"
CAUSTON_TITLE: Final = (
    "Remodeling of Yeast Genome Expression in Response to Environmental Changes"
)
YOUNG_URL: Final = "http://jura.wi.mit.edu:80/young_public/environment/data/environ.txt"
YOUNG_TIMESTAMP: Final = "20101210050841"
EXPRESSDB_URL: Final = "https://arep.med.harvard.edu/ExpressDB/EDS64/EDS64data.txt"


class Scripted(BaseModel):
    """One file fetched by a retriever of :mod:`torchcell.literature.retrieve`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    original_filename: str
    method: RetrievalMethod
    retriever: str
    params: dict[str, str]
    source_url: str
    sha256: str
    bytes: int

    @property
    def retrieval_command(self) -> str:
        """The call a rebuild runs."""
        args = ", ".join(f"{k}={v!r}" for k, v in self.params.items())
        return f"{self.retriever}({args})"


CAUSTON_FILES: Final = (
    Scripted(
        path="si/si1.txt",
        original_filename="environ.txt",
        method=RetrievalMethod.internet_archive,
        retriever="torchcell.literature.retrieve.internet_archive",
        params={"url": YOUNG_URL, "timestamp": YOUNG_TIMESTAMP},
        source_url=f"https://web.archive.org/web/{YOUNG_TIMESTAMP}id_/{YOUNG_URL}",
        sha256="45384dd50d0839ce38d7384dbde0cfb6916bea188d98db51b20b6af01864ed26",
        bytes=2125203,
    ),
    Scripted(
        path="si/si2.txt",
        original_filename="EDS64data.txt",
        method=RetrievalMethod.direct_url,
        retriever="torchcell.literature.retrieve.direct_url",
        params={"url": EXPRESSDB_URL},
        source_url=EXPRESSDB_URL,
        sha256="0540fdd41248f92d85cf0a3cfcfaafce988b188343c372433519e3b096228592",
        bytes=2125223,
    ),
)
CAUSTON_SI_EXPECTED: Final = (
    "the per-gene expression table (6,191 ORF rows, 45 samples, a value and a detection "
    "call per sample): RETRIEVED 2026-12-08 from two public copies, si/si1.txt (the "
    "Young-lab file environ.txt, Wayback capture 20101210050841) and si/si2.txt "
    "(ExpressDB EDS64data.txt); every value agrees between them (#1504)",
    "the MBC online supplement itself: not retrieved; the two files above are the "
    "Young-lab data file the Methods name and its ExpressDB copy",
)

# --------------------------------------------------------------------------- #
# What each to-do entry now has. Statements here are measured: by this script
# (--measure), or read from the deposited bytes and the MinerU text named in the entry.
# --------------------------------------------------------------------------- #
TODO_STATUS: Final[dict[str, dict[str, str]]] = {
    "nagalakshmi2008": {"status": "satisfied", "detail": "SOM PDF (Methods, Table S1) and the zip of Tables S2 to S6 deposited; si/si1.md line 39 names the strain, BY4741"},
    "lee2014": {"status": "partly satisfied", "detail": "Tables S1 to S10 and the revised Table S8 deposited; none is the strain by screen fitness-defect matrix the loader needs, which the supplement places on the HIPHOP site (chemogenomics.pharmacy.ubc.ca)"},
    "puchta2016": {"status": "satisfied", "detail": "Supplementary Materials PDF deposited"},
    "hackett2016": {"status": "satisfied", "detail": "Tables S1 to S6 are inside the Supplementary Materials PDF; Tables S7 to S9 deposited in the raw mirror"},
    "braberg2020": {"status": "satisfied", "detail": "all eleven files of the supplement page deposited; Tables S3, S8 and S9 are inside the PDF"},
    "chica2026": {"status": "satisfied", "detail": "whole Dryad archive deposited; S1 to S14, S18, both readmes and the R code unpacked; S15 to S17 left inside the archive"},
    "li2016": {"status": "partly satisfied", "detail": "the Supplementary Materials PDF is deposited and holds Tables S1 to S4, but they are not the per-genotype fitness table: si/si1.md captions them 'Table S1. Primers used' (line 213), 'Table S2. Illumina read numbers from each sample' (226), 'Table S3. Fitness of mutants carrying anticodon mutations' (230) and 'Table S4. Examples of pairwise epistasis whose sign depends on the genetic background' (261). The per-genotype fitness values are in no supplementary file; the article (paper.md line 153) gives NCBI PRJNA311172 for the sequencing data"},
    "denervaud2013": {"status": "still blocked", "detail": "both PDFs were already in the mirror and OCR'd; neither holds the per-strain, per-timepoint abundance and localization table: si/si1.md is the legends of Movies S1 to S4, and the SI Appendix (si/si2.md) has three tables, 'Table S1: Summary of the materials and processes used for the microfabrication of the molds' (line 669), 'Table S2: List of on chip experiments' (677) and 'Table S3: List of features' (679); the per-strain results appear only as figures"},
    "sadhu2016": {"status": "satisfied", "detail": "Supplementary Materials PDF deposited (the publisher's PDF of the supplement the to-do named as a .docx) and OCR'd; si/si1.md line 27 names the parent strains and Table S2 (lines 241 and 242) lists YLK2442 and YLK3218"},
    "cubillos2013": {"status": "partly satisfied", "detail": "Table S2 deposited; the segregant genotypes were not in the download and are still missing"},
    "brettner2024": {"status": "satisfied", "detail": "Supporting Information Tables 1 and 2 deposited; Table 2 sheet 'Round 1 RT Barcodes' gives a well position per round-1 barcode"},
    "causton2001": {"status": "satisfied", "detail": "the per-gene table retrieved by script from two public copies that agree in every value; the MBC supplement page itself was not retrieved"},
    "melamed2013": {"status": "still blocked", "detail": "not supplied; owner: 'You are not authorized to access this page'"},
    "skelly2013": {"status": "still blocked", "detail": "not supplied; owner: 'This url seems dead'"},
}  # fmt: skip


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


def junk_member(name: str) -> bool:
    """Archive debris macOS leaves behind."""
    return name.startswith("__MACOSX/") or PurePosixPath(name).name == ".DS_Store"


def _land(dest: Path, sha256: str, write: Any) -> str:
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
        raise RuntimeError(f"{dest}: copied bytes hash to {got}, not {sha256}")
    os.replace(part, dest)
    return "copied"


def copy_placement(placement: Placement, source: Path, data_root: str) -> list[str]:
    """Copy one placement's files; archive members are read out of the deposited copy."""
    root = key_root(data_root, placement)
    said = []
    for f in placement.deposit.files:
        dest = root / f.path
        if f.container is None:
            origin = source / f.original_filename
            if not dest.exists() and sha256_file(origin) != f.sha256:
                raise RuntimeError(f"{origin} is not the recorded {f.sha256}")
            said.append(f"{dest}: {_land(dest, f.sha256, lambda p, o=origin: shutil.copyfile(o, p))}")  # fmt: skip
            continue
        with zipfile.ZipFile(root / f.container) as archive:
            names = archive.namelist()
            bad = [n for n in names if unsafe_member(n)]
            if bad or unsafe_member(f.original_filename) or junk_member(f.original_filename):  # fmt: skip
                raise RuntimeError(f"{f.container} has unsafe members {bad}; refusing")

            def unpack(part: Path, member: str = f.original_filename) -> None:
                with archive.open(member) as src, part.open("wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)

            said.append(f"{dest}: {_land(dest, f.sha256, unpack)}")
    return said


def record_placement(placement: Placement, data_root: str) -> Path:
    """``DEPOSIT.md``, ``SHA256SUMS.txt`` and the manifest records of one placement."""
    root = key_root(data_root, placement)
    deposit = placement.deposit
    write_deposit_records(deposit, root)
    return extend_manifest(
        root,
        artifact_records(deposit),
        citation_key=deposit.citation_key,
        doi=deposit.doi,
        title=deposit.title,
        si_expected=list(placement.si_expected),
    )


def fetch_causton(data_root: str) -> Path:
    """Fetch, pin-check, store and record the two Causton 2001 copies."""
    root = mirror_root(data_root, "torchcell-library") / CAUSTON_KEY
    records = []
    for f in CAUSTON_FILES:
        dest = root / f.path

        def fetch(part: Path, f: Scripted = f) -> None:
            module, name = f.retriever.rsplit(".", 1)
            data: bytes = getattr(importlib.import_module(module), name)(**f.params)
            landing = Path(tempfile.mkdtemp(prefix="causton2001-"))  # new, empty
            (landing / f.original_filename).write_bytes(data)
            shutil.copyfile(landing / f.original_filename, part)
            shutil.rmtree(landing)

        print(f"{dest}: {_land(dest, f.sha256, fetch)}")
        retrieved_at = datetime.fromtimestamp(dest.stat().st_mtime, UTC).isoformat()
        records.append(
            ArtifactRecord(
                path=f.path,
                role=ROLE_SI_DATA,
                bytes=f.bytes,
                sha256=f.sha256,
                source=f.source_url,
                original_filename=f.original_filename,
                retrieval=RetrievalRecord(
                    method=f.method,
                    source_url=f.source_url,
                    retriever=f.retriever,
                    params=dict(f.params),
                    sha256=f.sha256,
                    retrieved_at=retrieved_at,
                ),
            )
        )
    return extend_manifest(
        root,
        records,
        citation_key=CAUSTON_KEY,
        doi=CAUSTON_DOI,
        title=CAUSTON_TITLE,
        si_expected=list(CAUSTON_SI_EXPECTED),
    )


# --------------------------------------------------------------------------- #
# Verifying and measuring
# --------------------------------------------------------------------------- #
def verify_all(data_root: str, source: Path) -> dict[str, Any]:
    """Re-hash everything deposited, held and fetched; and the owner's folder if there."""
    for placement in PLACEMENTS:
        verify_deposit(placement.deposit, key_root(data_root, placement))
    held_ok = 0
    for h in HELD:
        if h.held_at is not None:
            got = sha256_file(Path(data_root) / h.held_at)
            if got != h.sha256:
                raise RuntimeError(f"{h.held_at} is {got}, not {h.sha256}")
            held_ok += 1
    for f in CAUSTON_FILES:
        got = sha256_file(mirror_root(data_root, "torchcell-library") / CAUSTON_KEY / f.path)  # fmt: skip
        if got != f.sha256:
            raise RuntimeError(f"{CAUSTON_KEY}/{f.path} is {got}, not {f.sha256}")
    downloads = {
        f.original_filename: f.sha256
        for p in PLACEMENTS
        for f in p.deposit.files
        if f.container is None
    } | {h.as_downloaded: h.sha256 for h in HELD}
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
        "deposited_files_verified": sum(len(p.deposit.files) for p in PLACEMENTS),
        "already_held_files_verified": held_ok,
        "causton_files_verified": len(CAUSTON_FILES),
        "owner_folder_files_accounted_and_unchanged": source_checked,
    }


def _table(path: Path) -> list[list[str]]:
    """A tab-separated text file as rows of cells (latin-1, LF or CRLF)."""
    text = path.read_bytes().decode("latin-1").replace("\r\n", "\n")
    return [line.split("\t") for line in text.split("\n") if line != ""]


def _is_number(cell: str) -> bool:
    try:
        float(cell)
    except ValueError:
        return False
    return True


def measure_causton(data_root: str) -> dict[str, Any]:
    """Shape of each copy, and their cell-for-cell agreement."""
    root = mirror_root(data_root, "torchcell-library") / CAUSTON_KEY
    young, express = (_table(root / f.path) for f in CAUSTON_FILES)
    out: dict[str, Any] = {}
    for f, rows in zip(CAUSTON_FILES, (young, express), strict=True):
        header, body = rows[0], rows[1:]
        value_cols = range(2, len(header), 2)
        call_cols = range(3, len(header), 2)
        values = [r[j] for r in body for j in value_cols]
        calls = [r[j] for r in body for j in call_cols]
        out[f.path] = {
            "original_filename": f.original_filename,
            "source_url": f.source_url,
            "retrieval_method": f.method.value,
            "retrieval_command": f.retrieval_command,
            "sha256": f.sha256,
            "bytes": f.bytes,
            "rows_with_header": len(rows),
            "orf_rows": len(body),
            "distinct_orfs": len({r[0] for r in body}),
            "columns": sorted({len(r) for r in rows}),
            "samples": len(value_cols),
            "sample_names": [header[j] for j in value_cols],
            "value_cells": len(values),
            "numeric_value_cells": sum(map(_is_number, values)),
            "missing_value_cells": sum(1 for v in values if v.strip() == ""),
            "call_cells": len(calls),
            "call_vocabulary": {c: calls.count(c) for c in sorted(set(calls))},
        }
    body_y, body_e = young[1:], express[1:]
    value_cols = range(2, len(young[0]), 2)
    call_cols = range(3, len(young[0]), 2)
    call_map = {"1": "P", "0": "A"}
    symbol_diffs = [
        (a[1], b[1]) for a, b in zip(body_y, body_e, strict=True) if a[1] != b[1]
    ]
    out["agreement"] = {
        "same_row_count": len(body_y) == len(body_e),
        "orf_column_identical_in_order": [r[0] for r in body_y]
        == [r[0] for r in body_e],
        "gene_symbol_cells_differing": len(symbol_diffs),
        "gene_symbol_cells_differing_where_expressdb_has_1_for_a_P": sum(
            1
            for a, b in symbol_diffs
            if len(a) == len(b)
            and all(x == y or (x, y) == ("P", "1") for x, y in zip(a, b, strict=True))
        ),  # fmt: skip
        "gene_symbol_difference_examples": symbol_diffs[:5],
        "sample_names_identical_in_order": [young[0][j] for j in value_cols]
        == [express[0][j] for j in value_cols],
        "value_cells_compared": len(body_y) * len(value_cols),
        "value_cells_differing_as_text": sum(
            1
            for a, b in zip(body_y, body_e, strict=True)
            for j in value_cols
            if a[j] != b[j]
        ),  # fmt: skip
        "value_cells_numeric_in_both": sum(
            1
            for a, b in zip(body_y, body_e, strict=True)
            for j in value_cols
            if _is_number(a[j]) and _is_number(b[j])
        ),  # fmt: skip
        "value_cells_numeric_in_both_and_differing_as_numbers": sum(
            1
            for a, b in zip(body_y, body_e, strict=True)
            for j in value_cols
            if _is_number(a[j]) and _is_number(b[j]) and float(a[j]) != float(b[j])
        ),  # fmt: skip
        "value_cells_numeric_in_one_copy_only": sum(
            1
            for a, b in zip(body_y, body_e, strict=True)
            for j in value_cols
            if _is_number(a[j]) != _is_number(b[j])
        ),  # fmt: skip
        "non_numeric_value_cells_young": sorted(
            {a[j] for a in body_y for j in value_cols if not _is_number(a[j])}
        ),
        "non_numeric_value_cells_expressdb": sorted(
            {b[j] for b in body_e for j in value_cols if not _is_number(b[j])}
        ),
        "call_cells_compared": len(body_y) * len(call_cols),
        "call_cells_differing_after_1_to_P_and_0_to_A": sum(
            1
            for a, b in zip(body_y, body_e, strict=True)
            for j in call_cols
            if call_map.get(a[j].strip(), a[j]) != b[j].strip()
        ),  # fmt: skip
        "call_header_young": sorted({young[0][j] for j in call_cols}),
        "call_header_expressdb_first": express[0][3],
    }
    out["claim_checked"] = "third-party claim (unverified until this run): 6,191 ORFs by 45 samples, and the two copies agree"  # fmt: skip
    return out


def results(data_root: str, source: Path) -> dict[str, Any]:
    """The per-file table, the to-do status and the Causton measurement."""
    files = []
    for placement in PLACEMENTS:
        root = key_root(data_root, placement)
        for f in placement.deposit.files:
            files.append({
                "slug": placement.slug,
                "citation_key": placement.deposit.citation_key,
                "as_downloaded": f.original_filename if f.container is None else None,
                "member_of": f.container,
                "member": f.original_filename if f.container is not None else None,
                "deposited_path": str(root / f.path),
                "sha256": f.sha256,
                "bytes": f.bytes,
                "role": f.role,
                "holds": f.description,
            })  # fmt: skip
    return {
        "script": SCRIPT,
        "source_folder": str(source),
        "deposited_at": DEPOSITED_AT,
        "verification": verify_all(data_root, source),
        "files": files,
        "not_copied": [h.model_dump() for h in HELD],
        "chica2026_members_left_in_archive": CHICA_NOT_UNPACKED,
        "causton2001": measure_causton(data_root),
        "todo_status": TODO_STATUS,
    }


def note_table() -> str:
    """The deposit table of the Dendron note, one row per deposited or fetched file."""
    lines = [
        "| row | mirror | deposited as | arrived as | bytes | sha256 (first 12) |",
        "|---|---|---|---|---|---|",
    ]
    for placement in PLACEMENTS:
        key = placement.deposit.citation_key
        for f in placement.deposit.files:
            arrived = (
                f.original_filename
                if f.container is None
                else f"member of {PurePosixPath(f.container).name}"
            )
            lines.append(
                f"| {placement.slug} | {placement.mirror} | `{key}/{f.path}` | "
                f"`{arrived}` | {f.bytes} | `{f.sha256[:12]}` |"
            )
    for c in CAUSTON_FILES:
        lines.append(
            f"| causton2001 | torchcell-library | `{CAUSTON_KEY}/{c.path}` | "
            f"`{c.original_filename}` ({c.method.value}) | {c.bytes} | "
            f"`{c.sha256[:12]}` |"
        )
    return "\n".join(lines)


def main() -> None:
    """Copy, record, fetch, verify and measure, as asked."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(DEFAULT_SOURCE))
    parser.add_argument("--copy", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--causton", action="store_true")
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
    if args.causton:
        print(f"recorded causton2001: {fetch_causton(data_root)}")
    if args.verify:
        print(json.dumps(verify_all(data_root, args.source), indent=2))
    if args.measure:
        RESULTS.write_text(
            json.dumps(results(data_root, args.source), indent=2, ensure_ascii=False)
            + "\n"
        )
        print(f"wrote {RESULTS}")
    if args.table:
        print(note_table())


if __name__ == "__main__":
    main()
