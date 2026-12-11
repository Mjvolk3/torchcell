# torchcell/datasets/scerevisiae/kaplan2009
# [[torchcell.datasets.scerevisiae.kaplan2009]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/kaplan2009
# Test file: tests/torchcell/datasets/scerevisiae/test_kaplan2009.py
"""Kaplan 2009: MNase-seq nucleosome maps of S. cerevisiae, in vivo and in vitro.

Kaplan N, Moore IK, Fondufe-Mittendorf Y, Gossett AJ, Tillo D, Field Y, LeProust EM,
Hughes TR, Lieb JD, Widom J, Segal E. "The DNA-encoded nucleosome organization of a
eukaryotic genome." Nature 458:362-366 (2009), doi:10.1038/nature07667.

What was measured. Nucleosome-protected DNA was isolated by micrococcal nuclease
(MNase) digestion and sequenced, from four kinds of sample: BY4741 cells grown in
YPD, in YP with 2% galactose and in YP with 2.8% ethanol (some samples
formaldehyde-crosslinked before the nucleosomes were isolated, some not), and
nucleosomes reconstituted in vitro from purified genomic DNA of strain YLC8 and
histone octamer purified from chicken erythrocytes.

What is released, and what is stored. GEO series GSE13622, four samples
(GSM351491 to GSM351494), 19 tab-separated tables:

- 15 mapped-read tables, one per replicate (2 in vitro, 6 YPD, 3 YPGal, 4 YPEtOH),
  columns ``Chromosome``, ``Start``, ``End``, ``Amount``;
- 4 normalized tracks, one per sample, columns ``Chromosome``, ``Position``,
  ``Normalized_Nucleosome_Occupancy``.

One record is one released table. ``MnaseMappedFragmentKaplan2009Dataset`` holds 15
records, each a ``MnaseMappedFragmentExperiment`` carrying every row of its replicate
table, column by column per chromosome. ``MnaseNucleosomeOccupancyKaplan2009Dataset``
holds 4 records, each a ``MnaseNucleosomeOccupancyExperiment`` carrying every row of
its track as runs of consecutive positions. No row is filtered, merged or
deduplicated; the run layout is expanded back to the released rows exactly.

Not stored: the four ``GSM35149x_SRA_README.txt.gz`` files, 15 lines in all, each
mapping a replicate label to its SRA run accession. They carry no measurement.

Measured on the release, recorded and not interpreted. In every mapped-read table
``End - Start`` is either 146 or -146, about half the rows each: the reads are
extended to one length, and the higher coordinate is printed first on half the
rows. The release prints no strand column and does not say what the column order
means, so both coordinates are stored as printed and no strand is derived. GEO
states the extension as "the average fragment length in the experiment (140-170
bp)"; the tables print one length for all fifteen replicates. The ``Amount`` column
is not described; it is a positive integer on every row.

Genotype. In vivo, BY4741, which GEO names for the three in vivo samples (the paper
names no strain for them). In vitro, the genomic DNA of strain YLC8, whose genotype
the paper prints as markers with no allele numbers; it is stated as the genotype
string on an S288C background and no allele is typed from it. Each record's strain
is its own reference, so ``Genotype.perturbations`` is empty.

Environment. YPD, YP with 2% galactose, YP with 2.8% ethanol; the growth
temperature and the oxygen regime are not stated and are typed gaps. The in vitro
sample has no culture that acts on the measurement: the medium the YLC8 cells were
grown in before their DNA was purified is not stated, so its medium is a typed gap,
and the reconstitution is stated as ``ChromatinPreparation.reconstituted`` on the
phenotype.

Coordinates. The build the paper names ("May 2006 build", from SGD) is carried as a
``ReleasedGenomeBuild`` under that released name. Chromosomes are printed as "1" to
"16". The release does not say whether positions count from 0 or 1, so the
convention is a typed gap and the positions are stored as printed.

No genome is consulted anywhere in this module.
"""

from __future__ import annotations

import json
import logging
import os
import os.path as osp
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, model_validator

from torchcell.data import (
    ExperimentDataset,
    Organism,
    check_manifest_pin,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import YP, YPD_LIQUID
from torchcell.datamodels.schema import (
    ArtifactRef,
    ChromatinPreparation,
    Concentration,
    ConcentrationUnit,
    CultureGrowthPhase,
    Environment,
    EukaryoticStrainBackground,
    Experiment,
    ExperimentReference,
    Genotype,
    MappedFragmentBlock,
    MatingType,
    Media,
    MediaComponent,
    MediaComponentRole,
    MnaseMappedFragmentExperiment,
    MnaseMappedFragmentExperimentReference,
    MnaseMappedFragmentPhenotype,
    MnaseNucleosomeOccupancyExperiment,
    MnaseNucleosomeOccupancyExperimentReference,
    MnaseNucleosomeOccupancyPhenotype,
    OccupancyRun,
    Publication,
    ReleasedGenomeBuild,
    StrainReferenceGenome,
)
from torchcell.datamodels.strain_background import standard_background
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import Manifest
from torchcell.sequence import GeneSet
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

# --------------------------------------------------------------------------- #
# Pins
# --------------------------------------------------------------------------- #
CITATION_KEY = "kaplanDNAencodedNucleosomeOrganization2009"
PAPER_DOI = "10.1038/nature07667"
PAPER_TITLE = "The DNA-encoded nucleosome organization of a eukaryotic genome"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
GEO_SERIES = "GSE13622"

#: MinerU OCR of the publisher PDF, in the literature mirror.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "08cf76420fab2f544c95a4dd90daaaada5ad9f2153cff4b57850e32c1e6eef62"
#: GEO sample records (SOFT text) of the four samples, in the literature mirror.
GSM_INVITRO = "data/geo/GSM351491.txt"
GSM_INVITRO_SHA256 = "f267dca9bac93fb081474a5a27d544d6aa129c48f45a3dda1df542a3dbcabc6e"
GSM_YPD = "data/geo/GSM351492.txt"
GSM_YPD_SHA256 = "4aa69f01f940d5d04e234cac5446c8c5ab172451f2e7274f435b012addd98650"
GSM_YPGAL = "data/geo/GSM351493.txt"
GSM_YPGAL_SHA256 = "a5b6c13f217478ae093b35b60fb3fcc57c603258f602898981d89ec80e4f5f5f"
GSM_YPETOH = "data/geo/GSM351494.txt"
GSM_YPETOH_SHA256 = "1f72a2a152c1ed4616a96d64fd1e8cfeff0a6d1f7983ebcc9d18be4b17e0b9cd"
_SOURCE_SHA256 = {
    PAPER_MD: PAPER_MD_SHA256,
    GSM_INVITRO: GSM_INVITRO_SHA256,
    GSM_YPD: GSM_YPD_SHA256,
    GSM_YPGAL: GSM_YPGAL_SHA256,
    GSM_YPETOH: GSM_YPETOH_SHA256,
}
_OCR_METHOD = "MinerU OCR of the publisher PDF (torchcell-library mirror)"
_GEO_METHOD = "GEO sample record, SOFT text (torchcell-library mirror)"

IN_VIVO_STRAIN = "BY4741"
IN_VITRO_STRAIN = "YLC8"
GENOME_BUILD = "May 2006 build"
TRACK_COLUMNS = ("Chromosome", "Position", "Normalized_Nucleosome_Occupancy")
FRAGMENT_COLUMNS = ("Chromosome", "Start", "End", "Amount")


class Condition(StrEnum):
    """The four experiment types of the release, one GEO sample each."""

    in_vitro = "in_vitro"
    ypd = "ypd"
    ypgal = "ypgal"
    ypetoh = "ypetoh"


#: GEO sample accession of each condition.
GEO_SAMPLE: dict[Condition, str] = {
    Condition.in_vitro: "GSM351491",
    Condition.ypd: "GSM351492",
    Condition.ypgal: "GSM351493",
    Condition.ypetoh: "GSM351494",
}
#: Replicates averaged into each condition's normalized track.
N_REPLICATES: dict[Condition, int] = {
    Condition.in_vitro: 2,
    Condition.ypd: 6,
    Condition.ypgal: 3,
    Condition.ypetoh: 4,
}


class ReleasedTable(BaseModel):
    """One released table: its condition, where it is mirrored, and its pins.

    ``preparation`` is the replicate's chromatin preparation; ``None`` on a
    normalized track, which averages every replicate of its condition.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    condition: Condition
    preparation: ChromatinPreparation | None
    label: str
    sha256: str
    n_bytes: int
    n_rows: int

    @property
    def filename(self) -> str:
        """The file's name as GEO releases it."""
        return f"{GEO_SAMPLE[self.condition]}_{self.label}.tab.gz"

    @property
    def relpath(self) -> str:
        """The file's path under the raw-mirror key folder."""
        return f"geo/{self.filename}"

    def artifact_ref(self) -> ArtifactRef:
        """The sha256-pinned raw-mirror file the table's rows are read from."""
        return ArtifactRef(
            tier="raw",
            key=CITATION_KEY,
            path=self.relpath,
            sha256=self.sha256,
            bytes=self.n_bytes,
            media_type="application/gzip",
        )


_NATIVE = ChromatinPreparation.native
_CROSSLINKED = ChromatinPreparation.formaldehyde_crosslinked
_RECONSTITUTED = ChromatinPreparation.reconstituted

#: The 15 replicate mapped-read tables, in GEO sample and file order. This is the
#: record order of ``MnaseMappedFragmentKaplan2009Dataset``.
RELEASED_REPLICATES: tuple[ReleasedTable, ...] = (
    ReleasedTable(
        condition=Condition.in_vitro,
        preparation=_RECONSTITUTED,
        label="InVitro_MS_R1",
        sha256="b32729744beb38d088f710614cc3fa7ad026db0117acacdb4390a834a656baec",
        n_bytes=13818760,
        n_rows=2592455,
    ),
    ReleasedTable(
        condition=Condition.in_vitro,
        preparation=_RECONSTITUTED,
        label="InVitro_R2",
        sha256="e6081251a15ca017475464214cfa117aabf6a6ad8668c7ba5495f8d0aa68b157",
        n_bytes=14517489,
        n_rows=2727215,
    ),
    ReleasedTable(
        condition=Condition.ypd,
        preparation=_CROSSLINKED,
        label="YPD_CL_R2",
        sha256="964d71621234d0346866a30c5c3794ac1d3f888d0bc05fbad7fa213cd5174173",
        n_bytes=11835587,
        n_rows=2223118,
    ),
    ReleasedTable(
        condition=Condition.ypd,
        preparation=_CROSSLINKED,
        label="YPD_CL_R3",
        sha256="91cbb26262de7039cdfcf8d51a0d57b057782f78b1b58c5efb2458bdaf5c3904",
        n_bytes=9316061,
        n_rows=1740426,
    ),
    ReleasedTable(
        condition=Condition.ypd,
        preparation=_NATIVE,
        label="YPD_NOCL_R1",
        sha256="3c5913b3d0023a630be4d8190b3b703772c4093cbf04a530f18b4da49bdf84fd",
        n_bytes=8736086,
        n_rows=1609793,
    ),
    ReleasedTable(
        condition=Condition.ypd,
        preparation=_NATIVE,
        label="YPD_NOCL_R2",
        sha256="18a2823d1ba231c8162426a11db5e3cc398305af88a2911d5245f161ce15a379",
        n_bytes=12663116,
        n_rows=2351785,
    ),
    ReleasedTable(
        condition=Condition.ypd,
        preparation=_NATIVE,
        label="YPD_NOCL_R3",
        sha256="f6172d04f8467ba3a3f219f4b7ba44794bcded26e511b207d1f892fa837c5b8a",
        n_bytes=12394111,
        n_rows=2301113,
    ),
    ReleasedTable(
        condition=Condition.ypd,
        preparation=_NATIVE,
        label="YPD_NOCL_R4",
        sha256="854d057d7e997816ffc82a5f6a12823a62fe21ad3a3585b164f225cbe8672e5a",
        n_bytes=13659058,
        n_rows=2544572,
    ),
    ReleasedTable(
        condition=Condition.ypgal,
        preparation=_CROSSLINKED,
        label="YPGal_CL_R1",
        sha256="9d369dbb24172a99cadee213c61f920f3fbcdeabe5e425f4c997c6d7faebd44a",
        n_bytes=14761303,
        n_rows=2783196,
    ),
    ReleasedTable(
        condition=Condition.ypgal,
        preparation=_NATIVE,
        label="YPGal_NOCL_R1",
        sha256="7de19b50f0b6523a3a9892271994bf3e942206cb08d50190d7c697645a18e814",
        n_bytes=9284826,
        n_rows=1722136,
    ),
    ReleasedTable(
        condition=Condition.ypgal,
        preparation=_NATIVE,
        label="YPGal_NOCL_R2",
        sha256="8189df618887bb8f45518513f18a3fbf33495418c19061f08a8ff9c2ce2c9070",
        n_bytes=10784691,
        n_rows=1995647,
    ),
    ReleasedTable(
        condition=Condition.ypetoh,
        preparation=_CROSSLINKED,
        label="YPEtOH_CL_R1",
        sha256="ffae8ca726f87af30d7db4d801e3c259970e9572b9d0c0805b2f04b8affc1103",
        n_bytes=10695138,
        n_rows=1992248,
    ),
    ReleasedTable(
        condition=Condition.ypetoh,
        preparation=_CROSSLINKED,
        label="YPEtOH_CL_R2",
        sha256="a22abc711756ceb484c200a5ef6eb128a674124386317ab4a4cce5ce818903d4",
        n_bytes=13277922,
        n_rows=2495411,
    ),
    ReleasedTable(
        condition=Condition.ypetoh,
        preparation=_NATIVE,
        label="YPEtOH_NOCL_R1",
        sha256="dcdef7cd96c62a3b17ec52a91c544cf769db811b1e4df610848a824fa67fdda9",
        n_bytes=8486612,
        n_rows=1566778,
    ),
    ReleasedTable(
        condition=Condition.ypetoh,
        preparation=_NATIVE,
        label="YPEtOH_NOCL_R2",
        sha256="349f6be9dc2f3be579379c2ecbbc01e8446a2027f1380f5651380a3747f3978b",
        n_bytes=12353640,
        n_rows=2304734,
    ),
)
#: The 4 normalized tracks, in GEO sample order. This is the record order of
#: ``MnaseNucleosomeOccupancyKaplan2009Dataset``.
RELEASED_TRACKS: tuple[ReleasedTable, ...] = (
    ReleasedTable(
        condition=Condition.in_vitro,
        preparation=None,
        label="InVitro_normalized",
        sha256="465b3be7ba118d184d543d924ad2a75f8cf0b4b015f48ebc162c87863f90a70c",
        n_bytes=39173217,
        n_rows=10774972,
    ),
    ReleasedTable(
        condition=Condition.ypd,
        preparation=None,
        label="YPD_normalized",
        sha256="305b2bc46bd6e9edbb49e8778af36d20e29c7bf6f180ff359c7350eccf2d4220",
        n_bytes=44045784,
        n_rows=10812065,
    ),
    ReleasedTable(
        condition=Condition.ypgal,
        preparation=None,
        label="YPGal_normalized",
        sha256="7b097e4ad9b6dd95f05c31a41578c0b4c1ddd8790c836781ccc75536016061f5",
        n_bytes=40532024,
        n_rows=10802647,
    ),
    ReleasedTable(
        condition=Condition.ypetoh,
        preparation=None,
        label="YPEtOH_normalized",
        sha256="2664586076419376e68e4dd54f9fc6473576ce62fc7e2e861bba88d10b4df90b",
        n_bytes=42537589,
        n_rows=10809478,
    ),
)

N_FRAGMENT_ROWS = sum(table.n_rows for table in RELEASED_REPLICATES)
N_TRACK_ROWS = sum(table.n_rows for table in RELEASED_TRACKS)
N_RELEASED_ROWS = N_FRAGMENT_ROWS + N_TRACK_ROWS


# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #
def _sv(
    value: object,
    quote: str,
    *,
    uri: str = PAPER_MD,
    page: str | None = None,
    note: str | None = None,
) -> SourcedValue:
    """A SourcedValue pinned to a mirrored Kaplan 2009 text artifact."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=uri,
            citation_key=CITATION_KEY,
            sha256=_SOURCE_SHA256[uri],
            method=_OCR_METHOD if uri == PAPER_MD else _GEO_METHOD,
            page=page,
        ),
        quote=quote,
        note=note,
    )


IN_VIVO_QUOTE = (
    "In vivo maps from yeast nucleosome DNAs were prepared from log-phase cells "
    "grown in rich medium (YPD, six independent replicates) as described "
    "previously<sup>5</sup>, as well as from cells grown in YP media supplemented "
    "with 2% galactose (three replicates) or 2.8% ethanol (four replicates) instead "
    "of glucose."
)
IN_VITRO_QUOTE = (
    "For the in vitro map, histone octamer was purified from chicken erythrocytes, "
    "assembled on purified yeast genomic DNA by salt gradient "
    "dialysis<sup>13</sup>, digested with micrococcal nuclease and subjected to "
    "Illumina sequencing (two independent replicates)."
)
NATIVE_QUOTE = (
    "Four samples of yeast nucleosome DNAs (‘in vivo nucleosomes’) were prepared "
    "from log-phase cells grown in rich medium (YPD) as described "
    "previously<sup>5</sup>. Additionally, samples were pre-pared from cells grown "
    "in YP media supplemented with 2% galactose (two samples) or 2.8% ethanol (two "
    "samples) instead of glucose."
)
CROSSLINKED_QUOTE = (
    "Five additional samples (two in YPD, one in galactose and two in ethanol) were "
    "prepared from cells that were formaldehyde-crosslinked before isolating "
    "nucleosomes."
)
AVERAGED_QUOTE = (
    "therefore, we averaged the replicates within each growth medium (six YPD, four "
    "YPEtOH, three YPGal)."
)
YLC8_QUOTE = (
    "S. cerevisiae genomic DNA was purified from strain YLC8 (MATa ura3D leu2D his3D "
    "met15D) using standard methods with additional steps to remove contaminating "
    "RNA (see Supplementary Information)."
)
YLC8_GEO_QUOTE = (
    "!Sample_characteristics_ch1 = yeast strain: YLC8 [MAT(a) ura3(∆) leu2(∆) "
    "his3(∆) met15(∆)]"
)
RECONSTITUTIONS_QUOTE = "Two independent reconstitutions were carried out."
BY4741_GEO_QUOTE = "!Sample_characteristics_ch1 = yeast strain: BY4741"
YPD_GEO_QUOTE = "grown to an OD600 of 0.8 in YPD medium"
YP_GEO_QUOTE = (
    "Cells were grown in YP media supplemented by 2% galactose or 2.8% ethanol."
)
BUILD_QUOTE = (
    "The yeast genome sequence (May 2006 build) and gene and chromosome annotations "
    "were obtained from SGD<sup>30</sup>."
)
MAPPING_QUOTE = (
    "We mapped reads resulting from sequencing experiments to the yeast genome, "
    "allowing at most one mismatch and no gaps."
)
MAPPED_READS_GEO_QUOTE = (
    "!Sample_data_processing = Mapped Reads: Unique reads mapped to the yeast "
    "genome, and extended to the average fragment length in the experiment "
    "(140-170 bp)."
)
REPETITIVE_QUOTE = (
    "We excluded repetitive regions and their 150-bp vicinity from our analyses."
)
NORMALIZATION_QUOTE = (
    "Finally, for each replicate we took the log of the ratio at every base pair "
    "and set the genomic mean to zero by subtracting the mean from every base pair."
)
TRACKS_QUOTE = (
    "so we averaged the replicates within each type to create four nucleosome "
    "occupancy maps: three in vivo (YPD, YPEtOH, YPGal) and one in vitro."
)
GEO_QUOTE = "and GEO accession number GSE13622."

_METHODS = "Methods"
_SUMMARY = "Methods Summary"

SOURCED_VALUES: dict[str, SourcedValue] = {
    "in_vivo_replicates": _sv(
        "YPD 6, YP galactose 3, YP ethanol 4",
        IN_VIVO_QUOTE,
        page=_SUMMARY,
        note="the released replicate tables number the same: 6 YPD, 3 YPGal and 4 "
        "YPEtOH",
    ),
    "in_vitro_replicates": _sv(
        N_REPLICATES[Condition.in_vitro], IN_VITRO_QUOTE, page=_SUMMARY
    ),
    "reconstitutions": _sv(
        N_REPLICATES[Condition.in_vitro],
        RECONSTITUTIONS_QUOTE,
        page=f"{_METHODS}, 'Parallel sequencing of nucleosomes reconstituted in vitro "
        "on yeast genomic DNA'",
    ),
    "native_samples": _sv(
        "YPD 4, galactose 2, ethanol 2, not crosslinked",
        NATIVE_QUOTE,
        page=f"{_METHODS}, 'Parallel sequencing of yeast nucleosomes in vivo'",
        note="the released tables labelled NOCL number the same: 4 YPD, 2 YPGal and "
        "2 YPEtOH",
    ),
    "crosslinked_samples": _sv(
        "YPD 2, galactose 1, ethanol 2, formaldehyde-crosslinked",
        CROSSLINKED_QUOTE,
        page=f"{_METHODS}, 'Parallel sequencing of yeast nucleosomes in vivo'",
        note="the released tables labelled CL number the same: 2 YPD, 1 YPGal and 2 "
        "YPEtOH",
    ),
    "averaged": _sv(
        "YPD 6, YPEtOH 4, YPGal 3, crosslinked and uncrosslinked averaged together",
        AVERAGED_QUOTE,
        page=f"{_METHODS}, 'Parallel sequencing of yeast nucleosomes in vivo'",
    ),
    "in_vitro_strain": _sv(
        "YLC8 MATa ura3D leu2D his3D met15D",
        YLC8_QUOTE,
        page=f"{_METHODS}, 'Parallel sequencing of nucleosomes reconstituted in vitro "
        "on yeast genomic DNA'",
        note="the D after each marker is the OCR's reading of a printed delta. No "
        "allele number and no parent strain is printed, so the genotype is kept as a "
        "string on the S288C reference and no allele is typed from it. The strain is "
        "stored as haploid on the single mating type the genotype prints (MATa); the "
        "paper does not use the word",
    ),
    "in_vitro_strain_geo": _sv(
        "MAT(a) ura3(∆) leu2(∆) his3(∆) met15(∆)",
        YLC8_GEO_QUOTE,
        uri=GSM_INVITRO,
        page="Sample_characteristics_ch1",
    ),
    "in_vivo_strain": _sv(
        IN_VIVO_STRAIN,
        BY4741_GEO_QUOTE,
        uri=GSM_YPD,
        page="Sample_characteristics_ch1",
        note="the paper names no strain for the in vivo samples; the GEO records of "
        "GSM351492, GSM351493 and GSM351494 each carry this line",
    ),
    "in_vivo_strain_ypgal": _sv(
        IN_VIVO_STRAIN,
        BY4741_GEO_QUOTE,
        uri=GSM_YPGAL,
        page="Sample_characteristics_ch1",
    ),
    "in_vivo_strain_ypetoh": _sv(
        IN_VIVO_STRAIN,
        BY4741_GEO_QUOTE,
        uri=GSM_YPETOH,
        page="Sample_characteristics_ch1",
    ),
    "ypd": _sv(
        "YPD",
        YPD_GEO_QUOTE,
        uri=GSM_YPD,
        page="Sample_growth_protocol_ch1",
        note="a culture read by optical density, so the medium is stored as liquid "
        "YPD under the library recipe; the harvest density (OD600 0.8) has no schema "
        "field and stays in this quote",
    ),
    "growth_phase": _sv(
        CultureGrowthPhase.exponential.value,
        IN_VIVO_QUOTE,
        page=_SUMMARY,
        note="'log-phase' is written of the YPD cells; the sentence does not attach "
        "it to the galactose and ethanol cultures, whose growth phase is left unset",
    ),
    "yp_galactose": _sv(
        "YP + 2% galactose",
        YP_GEO_QUOTE,
        uri=GSM_YPGAL,
        page="Sample_growth_protocol_ch1",
        note="the percent is printed with no w/v or v/v basis and is stored as a "
        "basis-free percent",
    ),
    "yp_ethanol": _sv(
        "YP + 2.8% ethanol",
        YP_GEO_QUOTE,
        uri=GSM_YPETOH,
        page="Sample_growth_protocol_ch1",
        note="the percent is printed with no w/v or v/v basis and is stored as a "
        "basis-free percent",
    ),
    "genome_build": _sv(
        GENOME_BUILD,
        BUILD_QUOTE,
        page=f"{_METHODS}, 'Data sets'",
        note="the released name, not an assembly-set id",
    ),
    "mapping": _sv(
        "at most one mismatch, no gaps",
        MAPPING_QUOTE,
        page=f"{_METHODS}, 'Mapping and post-processing of parallel sequencing reads'",
    ),
    "mapped_reads": _sv(
        "unique reads, extended to the experiment's average fragment length",
        MAPPED_READS_GEO_QUOTE,
        uri=GSM_INVITRO,
        page="Sample_data_processing",
        note="every released replicate table prints |End - Start| = 146 on every "
        "row, one length for all fifteen replicates",
    ),
    "repetitive_regions": _sv(
        "repetitive regions and their 150-bp vicinity excluded",
        REPETITIVE_QUOTE,
        page=f"{_METHODS}, 'Mapping and post-processing of parallel sequencing reads'",
        note="why the normalized tracks do not print every position of a "
        "chromosome: each track is several hundred runs of consecutive positions",
    ),
    "normalization": _sv(
        "log of coverage over its genomic mean, centered on zero",
        NORMALIZATION_QUOTE,
        page=f"{_METHODS}, 'Mapping and post-processing of parallel sequencing reads'",
        note="the base of the logarithm is not stated",
    ),
    "tracks": _sv(
        len(Condition),
        TRACKS_QUOTE,
        page=f"{_METHODS}, 'Mapping and post-processing of parallel sequencing reads'",
    ),
    "geo": _sv(GEO_SERIES, GEO_QUOTE, page=_SUMMARY),
}

_LOOKED_IN = Provenance(
    source_uri=PAPER_MD,
    citation_key=CITATION_KEY,
    sha256=PAPER_MD_SHA256,
    method="full read of the main text, the Methods, the Supplementary Information "
    "OCR and the four GEO sample records",
)


def _gap(field: str, note: str) -> ProvenanceGap:
    """A ``not_reported_by_primary`` gap on ``field`` after the full read."""
    return ProvenanceGap(
        field=field,
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=_LOOKED_IN,
        note=note,
    )


SEGAL_2006 = Provenance(
    source_uri="https://doi.org/10.1038/nature04979",
    method="not mirrored; the culture protocol this paper defers to: 'prepared from "
    "log-phase cells grown in rich medium (YPD, six independent replicates) as "
    "described previously<sup>5</sup>', where 5 is Segal, E. et al. A genomic code "
    "for nucleosome positioning. Nature 442, 772-778 (2006); the GEO record of "
    "GSM351492 defers the same way ('as described in Segal et. al, Nature 442, 772-8 "
    "(2006)')",
    page="Nature 442:772-778",
)
"""``resolve_with`` target for the culture conditions the paper defers to ref. 5."""


def _deferred_gap(field: str, note: str) -> ProvenanceGap:
    """A gap on a culture value this paper defers to Segal 2006, which is not mirrored."""
    return ProvenanceGap(
        field=field,
        reason=ProvenanceGapReason.deferred_pending_source_review,
        looked_in=_LOOKED_IN,
        resolve_with=SEGAL_2006,
        note=note,
    )


TEMPERATURE_GAP = _deferred_gap(
    "temperature",
    "no growth temperature is stated in this paper, its Supplementary Information or "
    "the GEO records; the culture is deferred to Segal et al. 2006 (ref. 5), which is "
    "not in the mirror. The temperatures this source gives (30 C for the formaldehyde "
    "step, 37 C for the MNase digestion) are of steps after the culture",
)
AEROBICITY_GAP = _deferred_gap(
    "aerobicity",
    "the culture vessel and aeration are not described in this paper, its "
    "Supplementary Information or the GEO records; the culture is deferred to Segal "
    "et al. 2006 (ref. 5), which is not in the mirror",
)
IN_VITRO_TEMPERATURE_GAP = _gap(
    "temperature",
    "the YLC8 cells whose DNA was purified were grown by 'standard methods', with no "
    "temperature and no citation; the assembly and the digestion were cell-free",
)
IN_VITRO_AEROBICITY_GAP = _gap(
    "aerobicity",
    "the YLC8 cells whose DNA was purified were grown by 'standard methods', with no "
    "culture vessel, aeration or citation stated",
)
_IN_VITRO_MEDIUM_NOTE = (
    "the nucleosomes of the in vitro sample were assembled from purified DNA and "
    "purified histone octamer, with no culture at assembly or digestion "
    "(ChromatinPreparation.reconstituted on the phenotype); the medium the YLC8 "
    "cells were grown in before their DNA was purified is not stated ('standard "
    "methods')"
)
IN_VITRO_MEDIA_GAPS = [
    _gap(field, _IN_VITRO_MEDIUM_NOTE) for field in ("name", "state", "is_synthetic")
]
COORDINATE_CONVENTION_GAP = _gap(
    "coordinate_convention",
    "neither the paper, the Supplementary Information nor the GEO records say "
    "whether positions count from 0 or from 1; the smallest printed position is "
    "1191, so the values do not decide it either. Positions are stored as printed",
)
REFERENCE_TRACK_GAP = _gap(
    "occupancy",
    "the mapped strain is its own reference and the release holds one track per "
    "condition: that track is the record's phenotype and no separate reference "
    "track exists",
)
REFERENCE_FRAGMENTS_GAP = _gap(
    "fragments",
    "the mapped strain is its own reference: the replicate's table is the record's "
    "phenotype and no separate reference table exists",
)


# --------------------------------------------------------------------------- #
# Mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/kaplanDNAencodedNucleosomeOrganization2009``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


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


def link_tables(raw_dir: str, tables: tuple[ReleasedTable, ...]) -> None:
    """Link ``tables`` out of the raw mirror into ``raw_dir``, sha256-verified.

    The mirror manifest must record the digest this loader pins
    (``ManifestPinMismatchError`` otherwise), so a re-deposited file with other
    bytes cannot be read as this release.
    """
    data_root = _data_root()
    manifest = load_manifest(data_root)
    os.makedirs(raw_dir, exist_ok=True)
    for table in tables:
        check_manifest_pin(
            table.relpath, manifest_sha256(manifest, table.relpath), table.sha256
        )
        link_verified(
            raw_mirror_dir(data_root) / table.relpath,
            osp.join(raw_dir, table.filename),
            table.sha256,
        )


# --------------------------------------------------------------------------- #
# Reading a released table
# --------------------------------------------------------------------------- #
class ReleaseShapeError(ValueError):
    """A released table does not have the shape this loader pins."""


def _read_table(
    path: str | Path, columns: tuple[str, ...], value_dtype: str, n_rows: int
) -> pd.DataFrame:
    """Every row of one released table; the header and the row count are pinned.

    The chromosome stays a string and the other columns are parsed strictly (an
    empty or non-numeric cell raises), with the round-trip float parser so a printed
    value becomes the same float ``float()`` gives.
    """
    dtypes: dict[Any, Any] = {
        columns[0]: "str",
        **dict.fromkeys(columns[1:-1], "int64"),
        columns[-1]: value_dtype,
    }
    frame: pd.DataFrame = pd.read_csv(
        path, sep="\t", dtype=dtypes, float_precision="round_trip", na_filter=False
    )
    if tuple(frame.columns) != columns:
        raise ReleaseShapeError(
            f"{path} has columns {list(frame.columns)}, expected {list(columns)}"
        )
    if len(frame) != n_rows:
        raise ReleaseShapeError(
            f"{path} holds {len(frame)} rows, the loader pins {n_rows}"
        )
    return frame


def _chromosome_bounds(chromosomes: np.ndarray[Any, Any]) -> list[int]:
    """Row indices where the chromosome column changes, with 0 and the row count."""
    change = np.flatnonzero(chromosomes[1:] != chromosomes[:-1]) + 1
    return [0, *change.tolist(), len(chromosomes)]


def read_track(path: str | Path, n_rows: int) -> list[OccupancyRun]:
    """One normalized track as runs of consecutive positions, in file order.

    A run ends where the chromosome changes or the next position is not the
    previous one plus 1. Every released row lands in exactly one run.
    """
    frame = _read_table(path, TRACK_COLUMNS, "float64", n_rows)
    chromosomes = frame[TRACK_COLUMNS[0]].to_numpy()
    positions = frame[TRACK_COLUMNS[1]].to_numpy()
    values = frame[TRACK_COLUMNS[2]].to_numpy()
    breaks = (chromosomes[1:] != chromosomes[:-1]) | (
        positions[1:] != positions[:-1] + 1
    )
    bounds = [0, *(np.flatnonzero(breaks) + 1).tolist(), len(frame)]
    return [
        OccupancyRun(
            chromosome=str(chromosomes[lo]),
            start=int(positions[lo]),
            end=int(positions[hi - 1]),
            values=values[lo:hi].tolist(),
        )
        for lo, hi in zip(bounds[:-1], bounds[1:], strict=True)
    ]


def read_fragments(path: str | Path, n_rows: int) -> list[MappedFragmentBlock]:
    """One replicate's mapped-read table as one block per chromosome, in file order.

    A chromosome the file prints in two separate stretches would make two blocks of
    one name, which the phenotype refuses: nothing is reordered to hide it.
    """
    frame = _read_table(path, FRAGMENT_COLUMNS, "int64", n_rows)
    chromosomes = frame[FRAGMENT_COLUMNS[0]].to_numpy()
    starts = frame[FRAGMENT_COLUMNS[1]].to_numpy()
    ends = frame[FRAGMENT_COLUMNS[2]].to_numpy()
    amounts = frame[FRAGMENT_COLUMNS[3]].to_numpy()
    bounds = _chromosome_bounds(chromosomes)
    return [
        MappedFragmentBlock(
            chromosome=str(chromosomes[lo]),
            starts=starts[lo:hi].tolist(),
            ends=ends[lo:hi].tolist(),
            amounts=amounts[lo:hi].tolist(),
        )
        for lo, hi in zip(bounds[:-1], bounds[1:], strict=True)
    ]


# --------------------------------------------------------------------------- #
# Record parts
# --------------------------------------------------------------------------- #
def _yp_plus(name: str, compound: str, percent: float, source: SourcedValue) -> Media:
    """Liquid YP with one carbon source at the percent the GEO record prints."""
    return Media(
        name=name,
        state="liquid",
        is_synthetic=False,
        base_medium="YP",
        components=[
            *YP.components,
            MediaComponent(
                compound=resolved_compound(compound),
                role=MediaComponentRole.carbon_source,
                concentration=Concentration(
                    value=percent, unit=ConcentrationUnit.percent
                ),
                provenance=[source],
            ),
        ],
        provenance=[*YP.provenance, source, SOURCED_VALUES["in_vivo_replicates"]],
    )


def kaplan_media(condition: Condition) -> Media:
    """The medium of one condition; the in vitro sample's is a typed gap."""
    if condition is Condition.ypd:
        return Media(
            name=YPD_LIQUID.name,
            state="liquid",
            is_synthetic=False,
            base_medium="YPD",
            components=list(YPD_LIQUID.components),
            provenance=[*YPD_LIQUID.provenance, SOURCED_VALUES["ypd"]],
        )
    if condition is Condition.ypgal:
        return _yp_plus(
            "YP + 2% galactose, liquid",
            "galactose",
            2.0,
            SOURCED_VALUES["yp_galactose"],
        )
    if condition is Condition.ypetoh:
        return _yp_plus(
            "YP + 2.8% ethanol, liquid", "ethanol", 2.8, SOURCED_VALUES["yp_ethanol"]
        )
    return Media(
        name=None,
        state=None,
        is_synthetic=None,
        provenance_gaps=list(IN_VITRO_MEDIA_GAPS),
    )


def kaplan_environment(condition: Condition) -> Environment:
    """One condition's environment; temperature and oxygen regime are typed gaps.

    The in vivo cultures are deferred to Segal 2006 (not mirrored), so their gaps are
    ``deferred_pending_source_review``; the in vitro sample's DNA came from cells grown
    by unstated "standard methods", so its gaps are ``not_reported_by_primary``.
    """
    in_vitro = condition is Condition.in_vitro
    return Environment(
        media=kaplan_media(condition),
        growth_phase=(
            CultureGrowthPhase.exponential if condition is Condition.ypd else None
        ),
        temperature=None,
        aerobicity=None,
        provenance_gaps=(
            [IN_VITRO_TEMPERATURE_GAP, IN_VITRO_AEROBICITY_GAP]
            if in_vitro
            else [TEMPERATURE_GAP, AEROBICITY_GAP]
        ),
    )


def in_vivo_background(condition: Condition) -> EukaryoticStrainBackground:
    """BY4741, which the GEO record of each in vivo sample names."""
    key = {
        Condition.ypd: "in_vivo_strain",
        Condition.ypgal: "in_vivo_strain_ypgal",
        Condition.ypetoh: "in_vivo_strain_ypetoh",
    }[condition]
    return standard_background(IN_VIVO_STRAIN, provenance=[SOURCED_VALUES[key]])


def in_vitro_background() -> EukaryoticStrainBackground:
    """YLC8: the printed genotype string on S288C, with no typed allele."""
    return EukaryoticStrainBackground(
        name=IN_VITRO_STRAIN,
        reference_strain="S288C",
        assembly_set=SGD_S288C_R64,
        genotype_statement="MAT(a) ura3(∆) leu2(∆) his3(∆) met15(∆)",
        mating_type=MatingType.a,
        ploidy="haploid",
        provenance=[
            SOURCED_VALUES["in_vitro_strain"],
            SOURCED_VALUES["in_vitro_strain_geo"],
        ],
    )


def reference_genome(condition: Condition) -> StrainReferenceGenome:
    """The assayed strain of one condition on the S288C R64 assembly set."""
    in_vitro = condition is Condition.in_vitro
    return StrainReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=IN_VITRO_STRAIN if in_vitro else IN_VIVO_STRAIN,
        ploidy="haploid",
        background=in_vitro_background() if in_vitro else in_vivo_background(condition),
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


def kaplan_genotype() -> Genotype:
    """No perturbation: each record's strain is its own reference."""
    return Genotype(perturbations=[])


def released_genome_build() -> ReleasedGenomeBuild:
    """The build the reads were mapped to; its counting convention is not stated."""
    return ReleasedGenomeBuild(
        name=GENOME_BUILD,
        coordinate_convention=None,
        provenance_gaps=[COORDINATE_CONVENTION_GAP],
    )


def track_preparations(condition: Condition) -> list[ChromatinPreparation]:
    """Every preparation among the replicates a condition's track averages."""
    found = [
        table.preparation
        for table in RELEASED_REPLICATES
        if table.condition is condition and table.preparation is not None
    ]
    return [preparation for preparation in ChromatinPreparation if preparation in found]


def track_phenotype(
    table: ReleasedTable, runs: list[OccupancyRun]
) -> MnaseNucleosomeOccupancyPhenotype:
    """One normalized track as a phenotype: its runs, file, build and replicates."""
    return MnaseNucleosomeOccupancyPhenotype(
        genome_build=released_genome_build(),
        chromatin_preparations=track_preparations(table.condition),
        occupancy=runs,
        track_ref=table.artifact_ref(),
        n_samples=N_REPLICATES[table.condition],
    )


def reference_track_phenotype(
    condition: Condition,
) -> MnaseNucleosomeOccupancyPhenotype:
    """The reference of a track record: a typed gap, the strain is its own reference."""
    return MnaseNucleosomeOccupancyPhenotype(
        genome_build=released_genome_build(),
        chromatin_preparations=track_preparations(condition),
        occupancy=None,
        provenance_gaps=[REFERENCE_TRACK_GAP],
    )


def _preparation(table: ReleasedTable) -> ChromatinPreparation:
    """The chromatin preparation of a replicate table."""
    if table.preparation is None:
        raise ValueError(f"{table.filename} is not a replicate table")
    return table.preparation


def fragment_phenotype(
    table: ReleasedTable, blocks: list[MappedFragmentBlock]
) -> MnaseMappedFragmentPhenotype:
    """One replicate table as a phenotype: its rows, file, build and preparation."""
    return MnaseMappedFragmentPhenotype(
        genome_build=released_genome_build(),
        chromatin_preparation=_preparation(table),
        replicate_id=table.label,
        fragments=blocks,
        fragment_ref=table.artifact_ref(),
    )


def reference_fragment_phenotype(table: ReleasedTable) -> MnaseMappedFragmentPhenotype:
    """The reference of a replicate record: a typed gap on the rows."""
    return MnaseMappedFragmentPhenotype(
        genome_build=released_genome_build(),
        chromatin_preparation=_preparation(table),
        fragments=None,
        provenance_gaps=[REFERENCE_FRAGMENTS_GAP],
    )


def publication() -> Publication:
    """The Nature paper."""
    return Publication(doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}")


# --------------------------------------------------------------------------- #
# Count accounting
# --------------------------------------------------------------------------- #
class TableLedger(BaseModel):
    """Released rows against stored rows, for one released table."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    record_index: int
    filename: str
    sha256: str
    condition: Condition
    released_rows: int
    stored_rows: int
    chromosomes: dict[str, int]

    @model_validator(mode="after")
    def _every_row_is_stored(self) -> TableLedger:
        """No released row is left out: stored rows equal released rows."""
        if self.stored_rows != self.released_rows:
            raise ValueError(
                f"{self.filename}: {self.released_rows} released rows but "
                f"{self.stored_rows} stored rows"
            )
        if sum(self.chromosomes.values()) != self.stored_rows:
            raise ValueError(f"{self.filename}: per-chromosome counts do not sum")
        return self


class ReleaseLedger(BaseModel):
    """One store's tables: one entry per table, and the totals a reader checks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    citation_key: str
    tables: list[TableLedger]
    released_rows: int
    stored_rows: int
    stored_records: int
    withheld_rows: int

    @model_validator(mode="after")
    def _accounted(self) -> ReleaseLedger:
        """Totals are the sums of the per-table entries."""
        if self.released_rows != sum(entry.released_rows for entry in self.tables):
            raise ValueError("released_rows is not the sum of the tables")
        if self.stored_rows != sum(entry.stored_rows for entry in self.tables):
            raise ValueError("stored_rows is not the sum of the tables")
        if self.stored_records != len(self.tables):
            raise ValueError("one record per released table")
        if self.withheld_rows != self.released_rows - self.stored_rows:
            raise ValueError("withheld_rows is released minus stored")
        return self


def table_ledger(
    table: ReleasedTable, record_index: int, chromosomes: dict[str, int]
) -> TableLedger:
    """The accounting entry of one stored table from its per-chromosome row counts."""
    return TableLedger(
        record_index=record_index,
        filename=table.filename,
        sha256=table.sha256,
        condition=table.condition,
        released_rows=table.n_rows,
        stored_rows=sum(chromosomes.values()),
        chromosomes=chromosomes,
    )


def run_counts(runs: list[OccupancyRun]) -> dict[str, int]:
    """Stored rows per chromosome of a track, in first-appearance order."""
    counts: dict[str, int] = {}
    for run in runs:
        counts[run.chromosome] = counts.get(run.chromosome, 0) + len(run.values)
    return counts


def block_counts(blocks: list[MappedFragmentBlock]) -> dict[str, int]:
    """Stored rows per chromosome of a replicate table, in file order."""
    return {block.chromosome: len(block.starts) for block in blocks}


def write_ledger(preprocess_dir: str, entries: list[TableLedger]) -> ReleaseLedger:
    """Write ``release_ledger.json`` and ``data.csv`` for one store."""
    ledger = ReleaseLedger(
        citation_key=CITATION_KEY,
        tables=entries,
        released_rows=sum(entry.released_rows for entry in entries),
        stored_rows=sum(entry.stored_rows for entry in entries),
        stored_records=len(entries),
        withheld_rows=0,
    )
    os.makedirs(preprocess_dir, exist_ok=True)
    with open(osp.join(preprocess_dir, "release_ledger.json"), "w") as handle:
        json.dump(ledger.model_dump(mode="json"), handle, indent=2)
    pd.DataFrame(
        [
            {
                "record_index": entry.record_index,
                "filename": entry.filename,
                "condition": entry.condition.value,
                "released_rows": entry.released_rows,
                "stored_rows": entry.stored_rows,
            }
            for entry in entries
        ]
    ).to_csv(osp.join(preprocess_dir, "data.csv"), index=False)
    return ledger


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
class _Kaplan2009Dataset(ExperimentDataset):
    """What the two Kaplan 2009 stores share: no genome, records built in process()."""

    organism = Organism.scerevisiae
    #: Every record is an unperturbed strain, so the gene set is empty by design.
    has_gene_perturbations = False

    @classmethod
    def compute_gene_set(self) -> GeneSet:
        """Empty: every record is an unperturbed strain."""
        return GeneSet(kaplan_genotype().systematic_gene_names)

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing happens inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Records are assembled inside process()."""
        raise NotImplementedError(
            f"{type(self).__name__} builds its records in process()"
        )


@register_dataset
class MnaseNucleosomeOccupancyKaplan2009Dataset(_Kaplan2009Dataset):
    """Kaplan 2009 normalized tracks: one record per track, 4 records."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/mnase_nucleosome_occupancy_kaplan2009",
        io_workers: int = 0,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Build or load the store under ``root``. No genome is consulted."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return MnaseNucleosomeOccupancyExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return MnaseNucleosomeOccupancyExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The four normalized tracks, the only files this store consumes."""
        return [table.filename for table in RELEASED_TRACKS]

    def download(self) -> None:
        """Link the four tracks out of the raw mirror, sha256-verified."""
        link_tables(self.raw_dir, RELEASED_TRACKS)

    @post_process
    def process(self) -> None:
        """Build one record per normalized track, in ``RELEASED_TRACKS`` order."""
        verify_raw_files(
            self.raw_dir, {table.filename: table.sha256 for table in RELEASED_TRACKS}
        )
        genotype = kaplan_genotype()
        pub = publication()
        entries: list[TableLedger] = []
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for idx, table in enumerate(RELEASED_TRACKS):
                runs = read_track(osp.join(self.raw_dir, table.filename), table.n_rows)
                environment = kaplan_environment(table.condition)
                experiment = MnaseNucleosomeOccupancyExperiment(
                    dataset_name=self.name,
                    genotype=genotype,
                    environment=environment,
                    phenotype=track_phenotype(table, runs),
                )
                reference = MnaseNucleosomeOccupancyExperimentReference(
                    dataset_name=self.name,
                    genome_reference=reference_genome(table.condition),
                    environment_reference=environment,
                    phenotype_reference=reference_track_phenotype(table.condition),
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, reference, pub, itxn),
                )
                entries.append(table_ledger(table, idx, run_counts(runs)))
        env.close()
        interned_env.close()
        ledger = write_ledger(self.preprocess_dir, entries)
        log.info(
            "Wrote %d Kaplan 2009 track records carrying %d rows",
            ledger.stored_records,
            ledger.stored_rows,
        )


@register_dataset
class MnaseMappedFragmentKaplan2009Dataset(_Kaplan2009Dataset):
    """Kaplan 2009 mapped reads: one record per replicate table, 15 records."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/mnase_mapped_fragment_kaplan2009",
        io_workers: int = 0,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Build or load the store under ``root``. No genome is consulted."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return MnaseMappedFragmentExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return MnaseMappedFragmentExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The fifteen replicate tables, the only files this store consumes."""
        return [table.filename for table in RELEASED_REPLICATES]

    def download(self) -> None:
        """Link the fifteen replicate tables out of the raw mirror, sha256-verified."""
        link_tables(self.raw_dir, RELEASED_REPLICATES)

    @post_process
    def process(self) -> None:
        """Build one record per replicate table, in ``RELEASED_REPLICATES`` order."""
        verify_raw_files(
            self.raw_dir,
            {table.filename: table.sha256 for table in RELEASED_REPLICATES},
        )
        genotype = kaplan_genotype()
        pub = publication()
        entries: list[TableLedger] = []
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for idx, table in enumerate(RELEASED_REPLICATES):
                blocks = read_fragments(
                    osp.join(self.raw_dir, table.filename), table.n_rows
                )
                environment = kaplan_environment(table.condition)
                experiment = MnaseMappedFragmentExperiment(
                    dataset_name=self.name,
                    genotype=genotype,
                    environment=environment,
                    phenotype=fragment_phenotype(table, blocks),
                )
                reference = MnaseMappedFragmentExperimentReference(
                    dataset_name=self.name,
                    genome_reference=reference_genome(table.condition),
                    environment_reference=environment,
                    phenotype_reference=reference_fragment_phenotype(table),
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, reference, pub, itxn),
                )
                entries.append(table_ledger(table, idx, block_counts(blocks)))
        env.close()
        interned_env.close()
        ledger = write_ledger(self.preprocess_dir, entries)
        log.info(
            "Wrote %d Kaplan 2009 replicate records carrying %d rows",
            ledger.stored_records,
            ledger.stored_rows,
        )


#: The two stores' directory names, which are also their verification-family entries.
STORE_NAMES: tuple[str, ...] = (
    "mnase_nucleosome_occupancy_kaplan2009",
    "mnase_mapped_fragment_kaplan2009",
)


def verify_build(dataset_root: str, data_root: str | None = None) -> Any:
    """L0-L4 report for a built store (``build_dataset_lmdb --verify`` calls this).

    Both stores of this module reach this function, so the gate is picked from the
    store root's directory name; a root that is neither store is refused.
    """
    from torchcell.verification import runners

    store = osp.basename(osp.normpath(dataset_root))
    if store not in STORE_NAMES:
        raise ValueError(f"{dataset_root} is not a Kaplan 2009 store ({STORE_NAMES})")
    return runners.verify_mnase_nucleosome_dataset(
        store, data_root or _data_root(), abs_root=dataset_root
    )


def main() -> None:
    """Build/load both stores and print each record's summary."""
    data_root = _data_root()
    tracks = MnaseNucleosomeOccupancyKaplan2009Dataset(
        root=osp.join(data_root, "data/torchcell/mnase_nucleosome_occupancy_kaplan2009")
    )
    print(f"tracks len = {len(tracks)}")
    for index in range(len(tracks)):
        track = MnaseNucleosomeOccupancyExperiment.model_validate(
            tracks[index]["experiment"]
        )
        print(repr(track.phenotype))
    replicates = MnaseMappedFragmentKaplan2009Dataset(
        root=osp.join(data_root, "data/torchcell/mnase_mapped_fragment_kaplan2009")
    )
    print(f"replicates len = {len(replicates)}")
    for index in range(len(replicates)):
        replicate = MnaseMappedFragmentExperiment.model_validate(
            replicates[index]["experiment"]
        )
        print(repr(replicate.phenotype))


if __name__ == "__main__":
    main()
