# torchcell/candidates/findings.py
# [[torchcell.candidates.findings]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/candidates/findings.py
# Test file: tests/torchcell/candidates/test_findings.py
"""Recorded G1 judgments: the source kind of each settled aggregation row, with its quotes.

The deterministic G1 (:func:`torchcell.candidates.gates.evaluate_g1`) leaves a row that is
marked as an aggregation ``unmeasured``, because aggregation versus transcription is a
reading judgment. The rows below were already read: each finding is composed from the
``SourcedValue`` constants of the row's settled-row module (file + sha256 + verbatim
quote), so the evidence a verdict carries is the evidence the module's tests audit.

Owner decision 2026-10-10 (plan decision 15): an aggregation passes G1 when it carries an
:class:`~torchcell.candidates.verdict.AggregationRecord`; a transcription (LLM or review
tables) fails. Counts here are read off the modules' committed pins or the papers' quoted
statements; a count nobody measured is ``None``, never a guess.

Not every aggregation row has a finding yet: Borchert 2024, Lim 2022 and CeCaFDB are the
re-measured and copied precedents, D2Cell and MCF2Chem the two transcriptions. The rest
(Oyetunde 2019, and the yeast side's served SynthLethDB) are the backfill of piece 3 of
[[plan.dataset-admission-pipeline.2026.10.10]].

Price 2018 and PRECISE-1K (Lamoureux 2023) were added with plan decision 16 (owner,
2026-10-10): a served compendium is a processing reference, not the source of record, and
both are compendia whose samples other papers first reported. Their rows carry no
aggregation marker in the candidate table, so without a finding G1 would call them
primary. A finding's ``n_source_studies`` is what the module pins or the paper states (a
project count for Lim 2022 and PRECISE-1K); the per-source decomposition the experiment-036
audit measures replaces it in the stored verdict (``candidate-gate gate --decomposition``).
"""

from __future__ import annotations

from typing import Final

from torchcell.candidates.gates import SourceKindFinding
from torchcell.candidates.verdict import AggregationRecord
from torchcell.datasets.ecoli import (
    cai2023,
    goodall2018,
    lamoureux2023,
    lamoureux2023_public_k12,
    li2024,
    price2018,
    wetmore2015,
    zhang2015,
)
from torchcell.datasets.pputida import borchert2024, lim2022
from torchcell.verification.report import Provenance
from torchcell.verification.sourced import SourcedValue

_VALENCIA_PROVENANCE: Final = Provenance(
    source_uri="paper.md",
    citation_key="valenciaEngineeringPseudomonasPutida2022",
    sha256="b6c6a43f3dd75c4527dc4c454da9cc28b997468cab5be0d96bd416a19f18201e",
)

#: Valencia 2022's per-record values are the paper's own Supplementary Data 1
#: (si/si4.xlsx, sha256 88752082bc6064da193218da3215e2e9c80eddae206538864313ae51611d8a18).
VALENCIA2022_SOURCE_DATA: Final = SourcedValue(
    value={"source_data": "Supplementary Data 1 (si/si4.xlsx), 2613 data rows"},
    provenance=_VALENCIA_PROVENANCE,
    quote="Source data for Figs. 2–6 and Supplementary Fig. 3 is found in "
    "Supplementary Data 1.",
)

_BORCHERT_PROVENANCE: Final = Provenance(
    source_uri="paper.md",
    citation_key=borchert2024.CITATION_KEY,
    sha256=borchert2024.PAPER_MD_SHA256,
)

BORCHERT2024_FB_SHARE: Final = SourcedValue(
    value={"fitness_browser": 254, "samples": 332},
    provenance=_BORCHERT_PROVENANCE,
    quote=borchert2024.Q_FB_SHARE,
    note="Gene fitness was computed by the compendium from barcode counts; the release "
    "is one workbook keyed by sample.",
)

BORCHERT2024_COMPENDIUM: Final = SourcedValue(
    value={"samples": 332, "conditions": 183},
    provenance=_BORCHERT_PROVENANCE,
    quote=borchert2024.Q_COMPENDIUM,
)

_LAMOUREUX_PROVENANCE: Final = Provenance(
    source_uri="paper.md",
    citation_key=lamoureux2023.CITATION_KEY,
    sha256=lamoureux2023.PAPER_MD_SHA256,
)

PRECISE1K_PROJECTS: Final = SourcedValue(
    value={"projects": 45},
    provenance=_LAMOUREUX_PROVENANCE,
    quote="The samples come from 45 distinct projects.",
    note="a project count, not a study count: the release's DOI column names the "
    "paper that first reported each sample (aggregation_decomposition_audit.py)",
)

PRECISE1K_ONE_LAB: Final = SourcedValue(
    value={"generated": "2013-2021, one lab"},
    provenance=_LAMOUREUX_PROVENANCE,
    quote="These data were generated between 2013 and 2021 in our lab (Figure 1B).",
)

PRECISE1K_ACCESSIONS: Final = SourcedValue(
    value={"raw_reads": "GEO, per sample in metadata_qc.csv"},
    provenance=_LAMOUREUX_PROVENANCE,
    quote="Raw RNA-seq data have been deposited at GEO and are publicly available as of "
    "the date of publication. Accession numbers are listed in the metadata file",
)

#: Distinct source DOIs of the in-scope CeCaFDB workbooks, off the committed pins.
CECAFDB_SOURCE_DOIS: Final = tuple(sorted({w.doi for w in zhang2015.WORKBOOKS}))

_WERNER_PROVENANCE: Final = Provenance(
    source_uri="paper.md",
    citation_key="wernerLigninConversionVketoadipic2023",
    sha256="206a08453feb71ecf33af608e950d560daa431547f1f0d5aa8b2ba5add1af5a4",
)

WERNER2023_DATA_S1: Final = SourcedValue(
    value={"workbook": "si/si2.zip:adj0053_Data_S1.xlsx"},
    provenance=_WERNER_PROVENANCE,
    quote="Numerical values for all data displayed in the main text are provided in "
    "data S1.",
)

WERNER2023_OWN_STRAINS: Final = SourcedValue(
    value={"host": "KT2440"},
    provenance=_WERNER_PROVENANCE,
    quote="All strains are derivatives of P. putida KT2440 ATCC 47054 (P. putida).",
)

_OPGENORTH_PROVENANCE: Final = Provenance(
    source_uri="paper.md",
    citation_key="opgenorthLessonsTwoDesign2019a",
    sha256="44ca7edbcd56c2e51802e2606d2c3c52639cf3feed052ce2d8cf60cca72297e3",
)

OPGENORTH2019_EDD: Final = SourcedValue(
    value={
        "chemical_data": "public EDD study, https://public-edd.jbei.org/s/ajinomoto/"
    },
    provenance=_OPGENORTH_PROVENANCE,
    quote="Chemical and proteomic data, predicted RBS strength (TIR and EMOPEC values), "
    "and links to synthetic biology parts characterization data from this study are "
    "available on the public version of the Experiment Data Depot",
)

OPGENORTH2019_REPO: Final = SourcedValue(
    value={"analysis_repository": "https://github.com/JBEI/Ajinomoto"},
    provenance=_OPGENORTH_PROVENANCE,
    quote="All code used to perform the analysis is publicly available under a BSD "
    "license at",
)

OPGENORTH2019_OWN_STRAINS: Final = SourcedValue(
    value={"host": "MG1655"},
    provenance=_OPGENORTH_PROVENANCE,
    quote="Plasmids were transformed into the production strain, E. coli MG1655 "
    "ΔfadE, and colonies were picked",
)

_TANIGUCHI_PROVENANCE: Final = Provenance(
    source_uri="paper.md",
    citation_key="taniguchiQuantifyingColiProteome2010",
    sha256="f2a69dffa58b3dc98e807681e400af389a9daee71ad8626c8b0dabeae1fd10e3",
)

#: Taniguchi 2010's per-record values are the authors' own measurements on a YFP
#: library they built; the per-gene tables are the paper's Science supplement
#: (si/si2.zip, member TableS6.xls, 1,018 genes).
TANIGUCHI2010_OWN_LIBRARY: Final = SourcedValue(
    value={"strains_attempted": 1400, "strains_confirmed": 1018},
    provenance=_TANIGUCHI_PROVENANCE,
    quote="Out of the 1400 strains attempted, 1018 strains were confirmed by "
    "sequencing and showed no significant growth defects.",
)

TANIGUCHI2010_TABLE_S1: Final = SourcedValue(
    value={"table": "Table S1", "strains": 1018},
    provenance=_TANIGUCHI_PROVENANCE,
    quote="The list of strains is given in table S1 (18).",
)

_CZAJKA2022_PROVENANCE: Final = Provenance(
    source_uri="paper.md",
    citation_key="czajkaTuningHighPerforming2022",
    sha256="9ff7253927d0a1d62108f8e3056584192d30657d39d860b7db76bf9754dcf38e",
    method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
)

CZAJKA2022_DATA_AVAILABILITY: Final = SourcedValue(
    value={"release": "Supplementary Tables S1-S10, DataFiles 1-2, INCA .mat models"},
    provenance=_CZAJKA2022_PROVENANCE,
    quote="All other data is included in the manuscript and the supplementary files. "
    "The INCA network models have been provided as matlab files with the conditions "
    "used to simulate the flux network results.",
)

CZAJKA2022_RNASEQ_ORIGIN: Final = SourcedValue(
    value={"rnaseq": "collected in Banerjee 2020, re-released as SI DataFiles"},
    provenance=_CZAJKA2022_PROVENANCE,
    quote="Differential gene expression from the RNAseq transcriptomics dataset of the "
    "PSP strain from Banerjee and Eng et al was analyzed to understand how global gene "
    "expression changes impacted central metabolism",
    note="the 13C-MFA fluxes, metabolite pools and titers are first measured here; the "
    "RNA-seq SI files re-release the Banerjee 2020 libraries (loader stage: G4 by content)",
)

FINDINGS: Final[tuple[SourceKindFinding, ...]] = (
    # Opgenorth 2019: the candidate row's accession is unconfirmed, which leaves G1
    # unmeasured; the dodecanol titers are the authors' own BioLector measurements of
    # strains they built, per replicate line in the public JBEI/Ajinomoto repository
    # (EDD exports under data/), with the SI holding design and LC/MS tables only.
    SourceKindFinding(
        row_name="Opgenorth 2019",
        citation_key="opgenorthLessonsTwoDesign2019a",
        source_kind="primary",
        reason="per-replicate dodecanol titers (g/L) of the authors' own plasmid strains "
        "in MG1655 delta-fadE, exported from their EDD studies and committed in the "
        "public JBEI/Ajinomoto repository (data/EDD_Ajinomoto_Data.csv and "
        "Cycle2Batch3-5.csv); the article's EDD site is login-gated",
        evidence=(OPGENORTH2019_EDD, OPGENORTH2019_REPO, OPGENORTH2019_OWN_STRAINS),
        aggregation=None,
    ),
    # Taniguchi 2010: the row's accession is unconfirmed, which leaves G1 unmeasured;
    # the values are the paper's own Science supplement (Table S6, 1,018 genes).
    SourceKindFinding(
        row_name="Taniguchi 2010",
        citation_key="taniguchiQuantifyingColiProteome2010",
        source_kind="primary",
        reason="the per-gene protein copy numbers and noise are the authors' own "
        "single-molecule measurements on a YFP library they constructed, released as "
        "the paper's Science supplement (Table S6, 1,018 genes, si/si2.zip in the "
        "library mirror, sha256 recorded)",
        evidence=(TANIGUCHI2010_OWN_LIBRARY, TANIGUCHI2010_TABLE_S1),
        aggregation=None,
    ),
    # Werner 2023: no repository accession exists, which leaves G1 unmeasured; the
    # values are the paper's own Data S1 (publisher SI, in the mirror), measured by the
    # authors in strains they built.
    SourceKindFinding(
        row_name="Werner 2023 beta-ketoadipate",
        citation_key="wernerLigninConversionVketoadipic2023",
        source_kind="primary",
        reason="the per-sample titers are the authors' own measurements of strains they "
        "constructed, released as the paper's Data S1 (publisher SI, si/si2.zip in the "
        "library mirror); no repository deposit exists",
        evidence=(WERNER2023_DATA_S1, WERNER2023_OWN_STRAINS),
        aggregation=None,
    ),
    SourceKindFinding(
        row_name="Czajka 2022",
        citation_key="czajkaTuningHighPerforming2022",
        source_kind="primary",
        reason="the accession is unconfirmed; the per-record values are the paper's own "
        "publisher SI (INCA flux fits Tables S4-S6, metabolite and titer data, and two "
        "RNA-seq TSVs); the RNA-seq libraries were first reported by Banerjee 2020",
        evidence=(CZAJKA2022_DATA_AVAILABILITY, CZAJKA2022_RNASEQ_ORIGIN),
        aggregation=None,
    ),
    # #909: the row's candidate-table accession is unconfirmed, which leaves G1
    # unmeasured; the per-gene calls are the paper's own publisher SI tables, deposited
    # in the raw mirror, so the source kind is read off the module's quotes.
    SourceKindFinding(
        row_name="Goodall 2018",
        citation_key=goodall2018.CITATION_KEY,
        source_kind="primary",
        reason="the per-gene TraDIS calls are the paper's own Tables S1 and S4 (the "
        "publisher SI in the PMC Article Datasets bucket, deposited in the raw mirror); "
        "Table S1's counts are the Results' own",
        evidence=(
            goodall2018.SOURCED_VALUES["tl_counts"],
            goodall2018.SOURCED_VALUES["lb_table"],
        ),
        aggregation=None,
    ),
    SourceKindFinding(
        row_name="Valencia 2022 free fatty acids",
        citation_key="valenciaEngineeringPseudomonasPutida2022",
        source_kind="primary",
        reason="the per-replicate titers are the paper's own measurements, released as "
        "its Supplementary Data 1 workbook (publisher SI, mirrored under si/si4.xlsx); "
        "the data availability statement cites no accession, only the publisher SI",
        evidence=(VALENCIA2022_SOURCE_DATA,),
        aggregation=None,
    ),
    SourceKindFinding(
        row_name="D2Cell 2026",
        citation_key=li2024.CITATION_KEY,
        source_kind="transcription",
        reason="every database value is the output of an LLM relation-extraction step "
        "over abstracts and full texts; no row carries the sentence it was read from",
        evidence=(li2024.RE_MODEL, li2024.CORPUS, li2024.TEXT_ONLY),
        aggregation=None,
    ),
    SourceKindFinding(
        row_name="MCF2Chem 2023",
        citation_key=cai2023.CITATION_KEY,
        source_kind="transcription",
        reason="values were read from review tables, and the per-record citation was "
        "recovered from the review's reference column",
        evidence=(cai2023.EXTRACTION_FROM_REVIEWS, cai2023.PER_RECORD_REFERENCE_RULE),
        aggregation=None,
    ),
    SourceKindFinding(
        row_name="CeCaFDB flux compendium",
        citation_key=zhang2015.CITATION_KEY,
        source_kind="aggregation",
        reason="one released workbook per source reference, each attributed to its "
        "paper; the flux values are curator re-mapped onto KEGG reactions and "
        "renormalized to uptake = 100, so they are derived, not re-measured",
        evidence=(zhang2015.LUMPED_SPLIT, zhang2015.RELATIVE_FLUX),
        aggregation=AggregationRecord(
            n_source_studies=len(CECAFDB_SOURCE_DOIS),
            attribution_field="one workbook per source reference (WorkbookPin.doi, "
            "resolved through the Download page's PubMed link)",
            value_origin="derived_by_aggregator",
            n_sources_mirrored=None,
            net_new_vs_served=None,
            evidence=(zhang2015.REFERENCE_COUNT, zhang2015.ECOLI_TABLE_ROW),
        ),
    ),
    SourceKindFinding(
        row_name="Lim 2022 putidaPRECISE321",
        citation_key=lim2022.CITATION_KEY,
        source_kind="aggregation",
        reason="321 RNA-seq profiles re-quantified as log2(TPM + 1) from read counts "
        "across 21 projects; every record names its source study",
        evidence=(lim2022.COMPENDIUM_STRUCTURE, lim2022.COLLECTION),
        aggregation=AggregationRecord(
            n_source_studies=lim2022.COMPENDIUM_STRUCTURE.value["projects"],
            attribution_field="Publication (the sample sheet's DOI, else PMID, else "
            "Lim 2022); preprocess/sample_ledger.json per sample",
            value_origin="re_measured",
            n_sources_mirrored=None,
            net_new_vs_served=None,
            evidence=(lim2022.COMPENDIUM_STRUCTURE,),
        ),
    ),
    SourceKindFinding(
        row_name="Borchert 2024 fModules",
        citation_key=borchert2024.CITATION_KEY,
        source_kind="aggregation",
        reason="332 RB-TnSeq samples whose gene fitness the compendium computed from "
        "barcode counts; a sample is attributed to a source study only when that "
        "study's mirrored Methods name its condition",
        evidence=(BORCHERT2024_COMPENDIUM, BORCHERT2024_FB_SHARE),
        aggregation=AggregationRecord(
            n_source_studies=len(borchert2024.SOURCE_STUDIES),
            attribution_field="Publication via attribute_sample (source_study_quote, "
            "else compendium_release)",
            value_origin="re_measured",
            n_sources_mirrored=len(borchert2024.SOURCE_STUDIES),
            net_new_vs_served=None,
            evidence=(BORCHERT2024_FB_SHARE,),
        ),
    ),
    SourceKindFinding(
        row_name="Price 2018",
        citation_key=price2018.CITATION_KEY,
        source_kind="aggregation",
        reason="the E. coli Keio arm re-analyzes Wetmore 2015's samples (statistics "
        "version 1.0.3 against 1.0.0) beside samples first described here; every "
        "record names the paper that first reported its sample",
        evidence=(wetmore2015.SUPERSET_INCLUDES_THIS_PAPER, price2018.NEW_EXPERIMENTS),
        aggregation=AggregationRecord(
            n_source_studies=len(price2018.SampleSource),
            attribution_field="Publication per sample: Wetmore 2015 for "
            "wetmore2015.subsumption_record().carried, else Price 2018 "
            "(price2018.SampleSource)",
            value_origin="re_measured",
            n_sources_mirrored=None,
            net_new_vs_served=None,
            evidence=(wetmore2015.SUPERSET_INCLUDES_THIS_PAPER,),
        ),
    ),
    SourceKindFinding(
        row_name="PRECISE-1K",
        citation_key=lamoureux2023.CITATION_KEY,
        source_kind="aggregation",
        reason="one lab's RNA-seq libraries from 45 projects, re-processed through one "
        "pipeline, where the release's DOI column names an earlier paper for a "
        "sample that one first reported; the Public K-12 arm re-processes other labs' "
        "SRA runs",
        evidence=(
            PRECISE1K_PROJECTS,
            PRECISE1K_ONE_LAB,
            PRECISE1K_ACCESSIONS,
            lamoureux2023_public_k12.CURATION,
        ),
        aggregation=AggregationRecord(
            n_source_studies=PRECISE1K_PROJECTS.value["projects"],
            attribution_field="metadata_qc.csv DOI (PRECISE-1K) and PMID, DOI, GEO, "
            "BioProject (Public K-12) per sample; the served records name Lamoureux "
            "2023 only",
            value_origin="re_measured",
            n_sources_mirrored=None,
            net_new_vs_served=None,
            evidence=(PRECISE1K_PROJECTS, PRECISE1K_ACCESSIONS),
        ),
    ),
)

FINDINGS_BY_ROW: Final[dict[str, SourceKindFinding]] = {f.row_name: f for f in FINDINGS}


def finding_for(row_name: str) -> SourceKindFinding | None:
    """The recorded finding for a row, or None when G1 has none to read."""
    return FINDINGS_BY_ROW.get(row_name)
