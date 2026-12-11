# torchcell/datasets/scerevisiae/sadhu2016
# [[torchcell.datasets.scerevisiae.sadhu2016]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/sadhu2016
# Test file: tests/torchcell/datasets/scerevisiae/test_sadhu2016.py
"""Sadhu 2016 CRISPR-directed loss-of-heterozygosity (LOH) mapping panels: colony
radii of diploid BY/RM LOH lines and of BYxRM segregants, one record per released
replicate measurement (Science 352:1113, doi:10.1126/science.aaf5124; citation key
``sadhuCRISPRdirectedMitoticRecombination2016a``).

RELEASE. The SI names ``https://github.com/joshsbloom/crispr_loh`` (``si/si1.md``); the
raw mirror holds that repository at commit ``add64318`` under ``code_release/``. Three
phenotype lists are released, each an R list of traits, each a named list of strains,
each a numeric vector of replicate colony radii (``NA`` = a colony removed in image
processing, which is missing data and not a measurement):

* ``full_panel/data/phenos.RData`` ``Lpheno``: 384 LOH lines tiling chromosome VII
  left, 16 traits, 13,056 slots, 11,134 values.
* ``full_panel/data/phenos.RData`` ``Spheno``: 768 BYxRM segregants of Bloom 2013
  phenotyped in parallel, 19 traits, 22,272 slots, 20,387 values.
* ``fine_mapping/data/Lphenos.RData`` ``Lpheno``: 384 lines of the fine-mapping panel
  near PMR1, 9 traits, 7,680 slots, 6,733 values.

RECORD. One record per non-``NA`` replicate slot, ``replicate_id`` the 1-based position
of the slot in the released vector, ``n_samples=1`` and no dispersion.

HELD OUT (a strain whose genotype the release does not state; constitution principle
2, never silent, counted by ``check_release`` on every build):

* 8 segregants with phenotypes and no row in ``1000BYxRM_with_names.RData``
  (263 values): 20,124 of 20,387 stored. The authors' mapping code drops the same 8
  ("might as well ignore segregants that never have a phenotype" keeps only the
  genotyped ones, ``full_panel_mapping.R``). Three of them (``A03_96``, ``A05_51``,
  ``A05_52``) have a genotype in another paper's release (Bloom 2019
  ``genotype_A.tsv.gz``; ``A05_51`` also in Bloom 2013 ``BYxRM_GenoData.txt``); that
  is a different marker set and a cross-release join, not this release's genotype,
  so it is a note follow-up and not a record.
* 26 fine-mapping lines with phenotypes and no column in
  ``LOH.384.BYxRM.fm.w.Sanger.RData`` (472 values): 6,261 of 6,733 stored. The SI:
  "Analysis was carried out on 358 lines with genotypes that passed quality control
  filters." In ``processGenotypes_fm.R`` 19 lines fail the coverage and call-count
  filters ("# down to 365") and 7 more are removed after Sanger re-genotyping
  ("# down to 358"); those 7 (140 values) keep 13-marker Sanger calls near PMR1 in
  ``fm_hand_annot_sanger.csv`` that the authors excluded from the genotype matrix.

GENOTYPE. An LOH line is a DIPLOID of the BY/RM hybrid; the release calls every marker
"0 = BY/BY 1 = BY/RM 2 = RM/RM", stored as ``DiploidMosaicGenotype`` blocks of
``parent_2_copies`` (BY = parent 1, RM = parent 2). Marker names are
``<chromosome>:<position>_<ref>/<alt>`` in sacCer3 coordinates and arrive in
chromosome and position order (asserted, not sorted); ``chrM`` markers are stored as
released. The full-panel genotype columns are lower-case in the well letter
(``BY-a2-1``) and the phenotype names upper-case (``BY-A2-1``); the authors join them
with ``toupper`` and so does the loader, storing the phenotype name. The full panel
also releases ``cut_sites.csv`` (gRNA group, chromosome VII position); the group is the
line name without its trailing colony number and its ``BY``/``RM`` prefix is the allele
the gRNA cuts (Supplementary Table 1), stored as ``DirectedBreak``. The fine-mapping
release has no cut-site file, so its lines carry no ``directed_break`` (its six
``noplasmid`` control lines, stored, would carry none in any case). A segregant is a haploid
``SegregantGenotype`` (the Bloom 2019 class) from ``1000BYxRM_with_names.RData``
("-1 = BY 1= RM"), its id the row name before the colon, as the authors' code reads it;
the segregants' parents are the Bloom 2013 cross.

PHENOTYPE. ``MeasurementType.colony_size``: the EBImage ``s.radius.mean`` of one
colony in image pixels, edge- and artifact-filtered and NOT plate-normalized (the
authors' code: "run plate normalization but ultimately not using the normalized
values"). The reference is 0, the scale's physical zero, with a ``ProvenanceGap``: the
unrecombined hybrid is not released as a reference value.

ENVIRONMENT. The dose is the released trait name's (``calcium_chloride;92mM``).

FLAGGED FOR REVIEW (each is also in the dataset note):

* The SI lists "6 mM copper sulfate" and "0.1% sodium dodecyl sulfate"; the trait names
  carry more doses (fine-mapping copper ``6.45mM``; SDS ``0.05%``, ``0.10%``,
  ``0.15%``; manganese ``2mM``, ``4mM``; neomycin ``5 mg/ml``; ``YNB``, ``YNB_pH8``).
  The trait name is stored.
* The base medium of the compound plates is not stated here (the SI defers the
  phenotyping protocol to its reference 31, which is not in the mirror); YPD is a
  documented representative. ``lactate;`` and ``trehalose;`` are typed as YP plus 2%
  of that carbon source, the YP base again a representative.
* Bare percentages (DMSO, SDS) are stored as ``percent``; neomycin mg/ml as ug/mL.
* Which hybrid (YLK3219 or YLK3220) a line derives from is not a released column;
  ``hybrid_background`` is the SI's construction paragraph for both.
"""

from __future__ import annotations

import csv
import logging
import os
import os.path as osp
import pickle
from pathlib import Path
from typing import Any, ClassVar, Literal, cast

import numpy as np
import pandas as pd
from pydantic import BaseModel
from tqdm import tqdm

from torchcell.data import (
    ExperimentDataset,
    Organism,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import YNB, YPD
from torchcell.datamodels.schema import (
    ArtifactRef,
    AssayType,
    Concentration,
    ConcentrationUnit,
    DiploidMosaicBlock,
    DiploidMosaicGenotype,
    DiploidMosaicGrowthExperiment,
    DiploidMosaicGrowthExperimentReference,
    DirectedBreak,
    Environment,
    EnvironmentPhysicalPerturbation,
    EnvironmentResponsePhenotype,
    Experiment,
    ExperimentReference,
    MeasurementType,
    Media,
    MediaComponent,
    MediaComponentRole,
    PhysicalFactor,
    Publication,
    ReferenceGenome,
    SampleUnit,
    SegregantGenotype,
    SegregantGrowthExperiment,
    SegregantGrowthExperimentReference,
    SegregantParent,
    SmallMoleculePerturbation,
    Temperature,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.datasets.scerevisiae import bloom2013
from torchcell.datasets.scerevisiae.bloom2019 import (
    Marker,
    ParentAssemblyRefs,
    encode_blocks,
    expand_blocks,
)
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

CITATION_KEY = "sadhuCRISPRdirectedMitoticRecombination2016a"
PAPER_DOI = "10.1126/science.aaf5124"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
CODE_REPO = "joshsbloom/crispr_loh"
CODE_COMMIT = "add64318f3c1a9a9016b9c3e05ac5f2c329311da"
CODE_DIR_REL = "code_release"

PANEL_PHENO_NAME = "phenos.RData"
PANEL_GENO_NAME = "BYxRM_LOH_segs.RData"
CUT_SITES_NAME = "cut_sites.csv"
SEGREGANT_GENO_NAME = "1000BYxRM_with_names.RData"
FINE_PHENO_NAME = "Lphenos.RData"
FINE_GENO_NAME = "LOH.384.BYxRM.fm.w.Sanger.RData"
PANEL_PHENO_SHA256 = "8e5012202ab5a80726342dc851c701f154e16045aefd6bc064095c4eeb910c5a"
PANEL_GENO_SHA256 = "2185ba17345c820baf02abb7fb1f85ebbe882a3ad56f1b3d4abbf7c535d19954"
CUT_SITES_SHA256 = "ab3b4301d50c78cd2bd2c8c867294e2aa324a26c3ae3421efc51f3e1bf7031c3"
SEGREGANT_GENO_SHA256 = (
    "204402e9dd3bcd2a83c5023fd6743a1c36ed822e1f7debab79381bebe35e73a0"
)
FINE_PHENO_SHA256 = "5d751c35436dcb3655ab75b67e1632a16edf0d982c3974364f41647b08b2784a"
FINE_GENO_SHA256 = "7b6d48ea1fbd582255b0aeb9cf367a7ea5c58058cd8f920fd4c826013ae03ce7"
#: The raw files each store's ``process()`` reads, file name -> sha256.
PANEL_RAW_FILES: dict[str, str] = {
    PANEL_PHENO_NAME: PANEL_PHENO_SHA256,
    PANEL_GENO_NAME: PANEL_GENO_SHA256,
    CUT_SITES_NAME: CUT_SITES_SHA256,
}
SEGREGANT_RAW_FILES: dict[str, str] = {
    PANEL_PHENO_NAME: PANEL_PHENO_SHA256,
    SEGREGANT_GENO_NAME: SEGREGANT_GENO_SHA256,
}
FINE_RAW_FILES: dict[str, str] = {
    FINE_PHENO_NAME: FINE_PHENO_SHA256,
    FINE_GENO_NAME: FINE_GENO_SHA256,
}
#: File name -> path inside the raw mirror.
RAW_RELPATHS: dict[str, str] = {
    PANEL_PHENO_NAME: f"{CODE_DIR_REL}/full_panel/data/{PANEL_PHENO_NAME}",
    PANEL_GENO_NAME: f"{CODE_DIR_REL}/full_panel/data/{PANEL_GENO_NAME}",
    CUT_SITES_NAME: f"{CODE_DIR_REL}/full_panel/data/{CUT_SITES_NAME}",
    SEGREGANT_GENO_NAME: f"{CODE_DIR_REL}/full_panel/data/{SEGREGANT_GENO_NAME}",
    FINE_PHENO_NAME: f"{CODE_DIR_REL}/fine_mapping/data/{FINE_PHENO_NAME}",
    FINE_GENO_NAME: f"{CODE_DIR_REL}/fine_mapping/data/{FINE_GENO_NAME}",
}
# Quoted, not parsed: the SI OCR (literature mirror) and the release's READMEs and R
# code (raw mirror).
SI_MD_REL = "si/si1.md"
SI_MD_SHA256 = "7cfa8ca391cd70d7ff0c209ff01baebf701e6d39114ed617f22b7adfcbcd5213"
PANEL_README_REL = f"{CODE_DIR_REL}/full_panel/README"
PANEL_README_SHA256 = "2afd13c0aeee23a7f6d0e83efabcd43d238ab7c94e623388a33c90e367728094"
FINE_README_REL = f"{CODE_DIR_REL}/fine_mapping/README"
FINE_README_SHA256 = "a394fe65c9e5150d2975656ef29c117df9618de8e5468ea0a35764d6ef178f8b"
PANEL_CODE_REL = f"{CODE_DIR_REL}/full_panel/scripts/full_panel_mapping.R"
PANEL_CODE_SHA256 = "ddd4bd5963d074a6397e217ac6b973d840052fc5f96265ce01ddf454586fe6f4"
FINE_CODE_REL = f"{CODE_DIR_REL}/fine_mapping/scripts/fine_mapping.R"
FINE_CODE_SHA256 = "c5fc03f55c4abe2cb0a2abdb5b0383fa9ea7141f568c325b1e773c14290d7193"


class ReleaseShape(BaseModel):
    """The counts of one pinned phenotype list, re-counted on every build.

    ``strains``/``slots``/``values`` are what the list releases; ``stored_strains``
    and ``records`` what the store holds; the ``held_out_*`` pair is the difference,
    strains with phenotypes whose genotype the release does not state.
    """

    strains: int
    markers: int
    traits: int
    slots: int
    values: int
    stored_strains: int
    records: int
    held_out_strains: int
    held_out_values: int


PANEL_RELEASE = ReleaseShape(
    strains=384,
    markers=40742,
    traits=16,
    slots=13056,
    values=11134,
    stored_strains=384,
    records=11134,
    held_out_strains=0,
    held_out_values=0,
)
SEGREGANT_RELEASE = ReleaseShape(
    strains=768,
    markers=28220,
    traits=19,
    slots=22272,
    values=20387,
    stored_strains=760,
    records=20124,
    held_out_strains=8,
    held_out_values=263,
)
FINE_RELEASE = ReleaseShape(
    strains=384,
    markers=40647,
    traits=9,
    slots=7680,
    values=6733,
    stored_strains=358,
    records=6261,
    held_out_strains=26,
    held_out_values=472,
)


def _sv(
    value: object, quote: str, uri: str, sha: str, note: str | None = None
) -> SourcedValue:
    return SourcedValue(
        value=value,
        provenance=Provenance(source_uri=uri, citation_key=CITATION_KEY, sha256=sha),
        quote=quote,
        note=note,
    )


def _si(value: object, quote: str, note: str | None = None) -> SourcedValue:
    return _sv(value, quote, SI_MD_REL, SI_MD_SHA256, note)


# --------------------------------------------------------------------------- #
# Quoted (not parsed) source values
# --------------------------------------------------------------------------- #
#: The SI construction sentence for the BY and RM parents of the hybrid.
PARENT_QUOTE = (
    "The parent strain used for BY was BY4742 (MATα leu2Δ his3Δ ura3Δ lys2Δ), and for "
    "RM was YLK2442 (MATa leu2Δ his3Δ::NatMX ura3Δ ho::HygMX AMN1"
)
#: The SI sentence listing the phenotyping conditions, YPD base and temperatures.
CONDITIONS_QUOTE = (
    "The conditions tested were: 92 mM calcium chloride, 6 mM copper sulfate, 1.26 mM "
    "diamide, 0.25% DMSO, 2% lactate, 91.7 mM lithium chloride, 10 mM manganese "
    "sulfate, 2.5 mg/mL neomycin, 0.1% sodium dodecyl sulfate, 2% trehalose, and "
    "growth at 15C or 30C on YPD."
)
#: The SI sentence stating the panel colony-radius phenotyping pipeline.
RADIUS_QUOTE = (
    "Colony radii were measured using functions from the EBImage R package (32)."
)
#: The authors' mapping code: the released radius is the unnormalized s.radius.mean.
NORMALIZE_QUOTE = (
    "# run plate normalization but ultimately not using the normalized values"
)
FOI_QUOTE = "foi='s.radius.mean'"
#: The release README's diploid call legend.
PANEL_CALL_QUOTE = (
    "containing LOH mitombinant genotypes [0 = BY/BY 1 = BY/RM 2 = RM/RM]"
)
FINE_CALL_QUOTE = (
    "containing LOH mitombinant genotypes for fine-mapping panel "
    "[0 = BY/BY 1 = BY/RM 2 = RM/RM]"
)
#: The SI sentence stating the 358-line fine-mapping genotype set.
FINE_358_QUOTE = (
    "Analysis was carried out on 358 lines with genotypes that passed quality control "
    "filters."
)

CROSS_NAME = "BYxRM"
#: Peter 2018 strain id of RM11-1a in the 1011-collection assemblies (Bloom 2013 pin).
RM_PETER_ID = bloom2013.RM_PETER_ID
N_SAMPLES = 1
#: README legend: BY = parent 1, RM = parent 2.
DIPLOID_CALL_METHOD = (
    "GATK UnifiedGenotyper likelihoods at known BY/RM variant sites, per-site hidden "
    "Markov model posterior over homozygous BY, heterozygous, homozygous RM, each "
    "marker called to the highest-posterior state; released as a marker x line matrix "
    "(0 = BY/BY, 1 = BY/RM, 2 = RM/RM; BY = parent 1, RM = parent 2)"
)
SEGREGANT_CALL_METHOD = (
    "hidden Markov model hard call per segregant (Bloom 2013), released in "
    "1000BYxRM_with_names.RData as a segregant x marker matrix (-1 = BY = parent 1, "
    "1 = RM = parent 2)"
)

_MM = ConcentrationUnit.millimolar
_UGML = ConcentrationUnit.ug_per_ml
_PERCENT = ConcentrationUnit.percent
_PCT_WV = ConcentrationUnit.percent_w_v


def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/<citation key>``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


# --------------------------------------------------------------------------- #
# Media and traits
# --------------------------------------------------------------------------- #
_YP_COMPONENTS = [c for c in YPD.components if c.compound.name != "D-glucose"]


def _ypd_plate() -> Media:
    return Media(
        name="YPD agar plate (Sadhu 2016)",
        state="solid",
        is_synthetic=False,
        base_medium="YPD",
        components=list(YPD.components),
        provenance=[
            _si(
                "YPD",
                CONDITIONS_QUOTE,
                note="the SI names YPD as the base plate medium; the agar amount is "
                "not stated and the compound-plate base is deferred to reference 31",
            )
        ],
    )


def _ynb_plate() -> Media:
    return Media(
        name="YNB agar plate (Sadhu 2016)",
        state="solid",
        is_synthetic=True,
        base_medium="YNB",
        components=list(YNB.components),
        provenance=[
            _si(
                "YNB",
                CONDITIONS_QUOTE,
                note="YNB is a released trait name; its carbon source, nitrogen "
                "source and agar amount are not stated, so none is entered",
            )
        ],
    )


def _carbon_plate(sugar: str) -> Media:
    """YP + 2% of one carbon source: 2% is the SI's; the YP base a representative."""
    return Media(
        name=f"YP + 2% {sugar} agar plate (Sadhu 2016; base not stated)",
        state="solid",
        is_synthetic=False,
        base_medium="YP",
        components=[
            *_YP_COMPONENTS,
            MediaComponent(
                compound=resolved_compound(sugar),
                role=MediaComponentRole.carbon_source,
                concentration=Concentration(value=2.0, unit=_PCT_WV),
                provenance=[
                    _si(
                        "2%",
                        CONDITIONS_QUOTE,
                        note="the SI writes a bare percent; recorded as w/v",
                    )
                ],
            ),
        ],
        provenance=[
            _si(
                "base medium not stated",
                CONDITIONS_QUOTE,
                note="YP (YPD without glucose) is a documented representative: the SI "
                "defers the compound-plate base to reference 31",
            )
        ],
    )


def _smp(name: str, value: float, unit: ConcentrationUnit) -> SmallMoleculePerturbation:
    return SmallMoleculePerturbation(
        compound=resolved_compound(name),
        concentration=Concentration(value=value, unit=unit),
    )


def _ph(value: float) -> EnvironmentPhysicalPerturbation:
    return EnvironmentPhysicalPerturbation(
        factor=PhysicalFactor.ph,
        magnitude=Concentration(value=value, unit=ConcentrationUnit.ph),
    )


class TraitSpec(BaseModel):
    """One released trait string and the environment it decodes to."""

    model_config = {"arbitrary_types_allowed": True}

    media: Media
    temperature_c: float
    perturbations: list[SmallMoleculePerturbation | EnvironmentPhysicalPerturbation]


#: released trait string -> (compound, value, unit) small-molecule perturbation on YPD.
_COMPOUND_ROWS: list[tuple[str, str, float, ConcentrationUnit]] = [
    ("calcium_chloride;92mM", "calcium chloride", 92.0, _MM),
    ("copper_sulfate;6mM", "copper sulfate", 6.0, _MM),
    ("copper_sulfate;6.45mM", "copper sulfate", 6.45, _MM),
    ("diamide;1.26 mM", "diamide", 1.26, _MM),
    ("DMSO 0.25%;0.25%", "dimethyl sulfoxide", 0.25, _PERCENT),
    ("lithium_chloride;91.7mM", "lithium chloride", 91.7, _MM),
    ("manganese_sulfate;10mM", "manganese sulfate", 10.0, _MM),
    ("manganese_sulfate;2mM", "manganese sulfate", 2.0, _MM),
    ("manganese_sulfate;4mM", "manganese sulfate", 4.0, _MM),
    ("neomycin;2.5 mg/ml", "neomycin", 2500.0, _UGML),
    ("neomycin;5 mg/ml", "neomycin", 5000.0, _UGML),
    ("SDS;0.05%", "sodium dodecyl sulfate", 0.05, _PERCENT),
    ("SDS;0.10%", "sodium dodecyl sulfate", 0.10, _PERCENT),
    ("SDS;0.15%", "sodium dodecyl sulfate", 0.15, _PERCENT),
]
#: released trait string -> carbon source of a YP + 2% carbon plate.
_CARBON_ROWS: list[tuple[str, str]] = [
    ("lactate;", "lactate"),
    ("trehalose;", "trehalose"),
]


def build_traits() -> dict[str, TraitSpec]:
    """Every released trait string across the three lists -> its environment."""
    ypd = _ypd_plate()
    ynb = _ynb_plate()
    specs: dict[str, TraitSpec] = {}
    for name, compound, value, unit in _COMPOUND_ROWS:
        specs[name] = TraitSpec(
            media=ypd, temperature_c=30.0, perturbations=[_smp(compound, value, unit)]
        )
    for name, sugar in _CARBON_ROWS:
        specs[name] = TraitSpec(
            media=_carbon_plate(sugar), temperature_c=30.0, perturbations=[]
        )
    specs["YPD;"] = TraitSpec(media=ypd, temperature_c=30.0, perturbations=[])
    specs["YPD_15C;"] = TraitSpec(media=ypd, temperature_c=15.0, perturbations=[])
    specs["YNB;"] = TraitSpec(media=ynb, temperature_c=30.0, perturbations=[])
    specs["YNB_pH8;"] = TraitSpec(
        media=ynb, temperature_c=30.0, perturbations=[_ph(8.0)]
    )
    return specs


# --------------------------------------------------------------------------- #
# Readers
# --------------------------------------------------------------------------- #
#: karyotype order of the released chromosome names (sacCer3; chrM last).
_CHROM_NAMES = [
    "chrI", "chrII", "chrIII", "chrIV", "chrV", "chrVI", "chrVII", "chrVIII",
    "chrIX", "chrX", "chrXI", "chrXII", "chrXIII", "chrXIV", "chrXV", "chrXVI",
    "chrM",
]  # fmt: skip
_CHROM_ORDER = {name: i for i, name in enumerate(_CHROM_NAMES)}


class DiploidMarker(BaseModel):
    """One ``<chr>:<pos>_<ref>/<alt>`` marker column of the LOH genotype matrix."""

    chromosome: str
    position: int
    ref: str
    alt: str
    column: int


def parse_diploid_marker(name: str, column: int) -> DiploidMarker:
    """Split ``chrVII:187348_G/T`` into chromosome, position, ref, alt."""
    chrom, rest = name.split(":", 1)
    coord, alleles = rest.split("_", 1)
    ref, alt = alleles.split("/", 1)
    if chrom not in _CHROM_ORDER:
        raise ValueError(f"marker {name!r} has unknown chromosome {chrom!r}")
    return DiploidMarker(
        chromosome=chrom, position=int(coord), ref=ref, alt=alt, column=column
    )


def read_phenos(path: str | Path, sublist: str) -> dict[str, dict[str, list[float]]]:
    """A released ``phenos.RData`` sublist (``Spheno`` or ``Lpheno``) or ``Lphenos``:
    trait -> strain -> the released replicate vector.
    """
    import rdata

    loaded = rdata.read_rda(str(path))
    top = next(iter(loaded.values()))
    released = top[sublist] if sublist in top else top
    return {
        str(trait): {
            str(strain): [float(v) for v in np.atleast_1d(values)]
            for strain, values in by_strain.items()
        }
        for trait, by_strain in released.items()
    }


def read_diploid_genotypes(
    path: str | Path,
) -> tuple[list[DiploidMarker], list[str], np.ndarray[Any, Any]]:
    """Markers (file order), line ids (file order) and the int8 state matrix
    (line x marker; 0 = BY/BY, 1 = BY/RM, 2 = RM/RM).
    """
    import rdata

    array = next(iter(rdata.read_rda(str(path)).values()))
    marker_names = [str(x) for x in array.coords["dim_0"].values]
    line_ids = [str(x) for x in array.coords["dim_1"].values]
    markers = [parse_diploid_marker(n, i) for i, n in enumerate(marker_names)]
    for prev, cur in zip(markers, markers[1:]):
        if prev.chromosome == cur.chromosome and cur.position <= prev.position:
            raise ValueError(
                f"markers out of order on {cur.chromosome}: {prev.position} then "
                f"{cur.position}"
            )
        if _CHROM_ORDER[cur.chromosome] < _CHROM_ORDER[prev.chromosome]:
            raise ValueError(
                f"chromosomes out of karyotype order: {prev.chromosome} then "
                f"{cur.chromosome}"
            )
    states = np.asarray(array.values, dtype=np.float64)
    seen = set(np.unique(states))
    if not seen <= {0.0, 1.0, 2.0}:
        raise ValueError(f"diploid states outside {{0, 1, 2}}: {sorted(seen)}")
    return markers, line_ids, states.T.astype(np.int8)


def encode_diploid_blocks(
    calls: np.ndarray[Any, Any], markers: list[DiploidMarker]
) -> list[DiploidMosaicBlock]:
    """Run-length encode one line's sorted calls into per-chromosome diploid blocks."""
    blocks: list[DiploidMosaicBlock] = []
    start = 0
    n = len(markers)
    for i in range(1, n + 1):
        if (
            i == n
            or calls[i] != calls[start]
            or markers[i].chromosome != markers[start].chromosome
        ):
            blocks.append(
                DiploidMosaicBlock(
                    chromosome=markers[start].chromosome,
                    start=markers[start].position,
                    end=markers[i - 1].position,
                    parent_2_copies=int(calls[start]),  # type: ignore[arg-type]
                    posterior=1.0,
                    n_markers=i - start,
                )
            )
            start = i
    return blocks


def expand_diploid_blocks(
    blocks: list[DiploidMosaicBlock], markers: list[DiploidMarker]
) -> np.ndarray[Any, Any]:
    """Inverse of ``encode_diploid_blocks``: the int8 state at every sorted marker."""
    out = np.zeros(len(markers), dtype=np.int8)
    i = 0
    for block in blocks:
        end = i + block.n_markers
        run = markers[i:end]
        if (
            not run
            or run[0].chromosome != block.chromosome
            or run[0].position != block.start
            or run[-1].position != block.end
        ):
            raise ValueError(f"block {block} does not align with the markers at {i}")
        out[i:end] = block.parent_2_copies
        i = end
    if i != len(markers):
        raise ValueError(f"blocks cover {i} of {len(markers)} markers")
    return out


def read_cut_sites(path: str | Path) -> dict[str, DirectedBreak]:
    """``cut_sites.csv`` (``<chrVII position>,<group>``): group -> the designed break.

    The group prefix (``BY``/``RM``) is the parent allele the gRNA cuts (BY = 1,
    RM = 2); the position is on chromosome VII.
    """
    out: dict[str, DirectedBreak] = {}
    with open(path, newline="") as handle:
        for position, group in csv.reader(handle):
            parent = 1 if group.upper().startswith("BY") else 2
            out[group.upper()] = DirectedBreak(
                chromosome="chrVII",
                position=int(position),
                cut_parent=cast(Literal[1, 2], parent),
            )
    return out


def read_segregant_genotypes(
    path: str | Path,
) -> tuple[list[Marker], list[str], np.ndarray[Any, Any]]:
    """The segregant panel matrix (``1000BYxRM_with_names.RData``): markers sorted by
    (chromosome, position), segregant ids (row name before the colon) and the int8 call
    matrix (segregant x marker; 1 = BY, 2 = RM).
    """
    import rdata

    array = next(iter(rdata.read_rda(str(path)).values()))
    seg_ids = [str(x).split(":", 1)[0] for x in array.coords["dim_0"].values]
    header = [str(x) for x in array.coords["dim_1"].values]
    markers = [bloom2013.parse_marker(name, i) for i, name in enumerate(header)]
    for prev, cur in zip(markers, markers[1:]):
        if cur.index <= prev.index:
            raise ValueError(
                f"segregant markers out of order at column {cur.column}: "
                f"{prev.index} then {cur.index}"
            )
    values = np.asarray(array.values, dtype=np.float64)
    seen = set(np.unique(values))
    if not seen <= {-1.0, 1.0}:
        raise ValueError(f"segregant calls outside {{-1, 1}}: {sorted(seen)}")
    calls = np.where(values == -1.0, 1, 2).astype(np.int8)
    return markers, seg_ids, calls


def build_parents(
    assemblies: ParentAssemblyRefs,
) -> tuple[SegregantParent, SegregantParent]:
    """BY pinned to the S288C reference sequence, RM to the RM11-1a tarball member."""
    if RM_PETER_ID not in assemblies.index:
        raise RuntimeError(
            f"RM parent: Peter id {RM_PETER_ID} is not in the assembly member index"
        )
    tarball = assemblies.tarball
    by = SegregantParent(
        name="BY",
        peter_strain_id=None,
        assembly_ref=assemblies.s288c,
        engineered_background=PARENT_QUOTE,
    )
    rm = SegregantParent(
        name="RM",
        peter_strain_id=RM_PETER_ID,
        assembly_ref=ArtifactRef(
            tier=tarball.tier,
            key=tarball.key,
            path=tarball.path,
            member=assemblies.index[RM_PETER_ID],
            sha256=tarball.sha256,
            bytes=tarball.bytes,
            media_type=tarball.media_type,
        ),
        engineered_background=PARENT_QUOTE,
    )
    return by, rm


# --------------------------------------------------------------------------- #
# Count proof
# --------------------------------------------------------------------------- #
def check_release(
    phenos: dict[str, dict[str, list[float]]],
    genotyped_ids: set[str],
    traits: dict[str, TraitSpec],
    release: ReleaseShape,
) -> int:
    """Prove the counts and return the number of records the store will hold.

    ``phenos`` is the released trait -> strain -> replicate vector; ``genotyped_ids``
    the strains with a released genotype (in phenotype casing). Every count is
    re-derived and checked against ``release``; the record count is one per finite slot
    of a genotyped strain.
    """
    if len(phenos) != release.traits:
        raise ValueError(f"{len(phenos)} traits, expected {release.traits}")
    for trait in phenos:
        if trait not in traits:
            raise ValueError(f"released trait {trait!r} has no TraitSpec")
    strains = {str(s) for by_strain in phenos.values() for s in by_strain}
    if len(strains) != release.strains:
        raise ValueError(f"{len(strains)} strains, expected {release.strains}")
    stored_strains = strains & genotyped_ids
    held_out = strains - genotyped_ids
    if len(stored_strains) != release.stored_strains:
        raise ValueError(
            f"{len(stored_strains)} genotyped strains, expected "
            f"{release.stored_strains}"
        )
    if len(held_out) != release.held_out_strains:
        raise ValueError(
            f"{len(held_out)} held-out strains, expected {release.held_out_strains}"
        )
    slots = values = records = held_out_values = 0
    for by_strain in phenos.values():
        for strain, vector in by_strain.items():
            finite = int(np.isfinite(vector).sum())
            slots += len(vector)
            values += finite
            if str(strain) in genotyped_ids:
                records += finite
            else:
                held_out_values += finite
    if slots != release.slots:
        raise ValueError(f"{slots} slots, expected {release.slots}")
    if values != release.values:
        raise ValueError(f"{values} values, expected {release.values}")
    if held_out_values != release.held_out_values:
        raise ValueError(
            f"{held_out_values} held-out values, expected {release.held_out_values}"
        )
    if records != release.records:
        raise ValueError(f"{records} records, expected {release.records}")
    return records


# --------------------------------------------------------------------------- #
# Phenotype / reference builders (shared)
# --------------------------------------------------------------------------- #
_RADIUS_UNITS = (
    "end-point colony radius in image pixels (EBImage s.radius.mean), edge- and "
    "artifact-filtered, NOT plate-normalized; one released replicate measurement"
)


def _phenotype(value: float, replicate_id: str) -> EnvironmentResponsePhenotype:
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.colony_size,
        assay_type=AssayType.colony_size_array,
        environment_response=value,
        n_samples=N_SAMPLES,
        sample_unit=SampleUnit.biological_replicate,
        units=_RADIUS_UNITS,
        replicate_id=replicate_id,
        provenance_gaps=[
            ProvenanceGap(
                field="environment_response_se",
                reason=ProvenanceGapReason.not_applicable_single_measurement,
                note="one released replicate colony radius per record",
            )
        ],
    )


_REFERENCE_NOTE = (
    "absolute colony size: the unrecombined hybrid is not released as a reference "
    "value; 0 is the scale's physical zero (no colony)"
)


def _environment(spec: TraitSpec) -> Environment:
    return Environment(
        media=spec.media,
        temperature=Temperature(value=spec.temperature_c),
        perturbations=list(spec.perturbations),
        aerobicity="aerobic",
    )


class _Sadhu2016Dataset(ExperimentDataset):
    """Shared build for the three Sadhu 2016 colony-radius stores."""

    organism = Organism.scerevisiae
    #: file name -> sha256 of the raw files this store reads.
    RAW_FILES: ClassVar[dict[str, str]]
    #: the pinned-release shape this store proves.
    RELEASE_SHAPE: ClassVar[ReleaseShape]

    def __init__(
        self,
        root: str,
        io_workers: int = 0,
        genome: SCerevisiaeGenome | None = None,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """A genome is REQUIRED (the gene set is the genes the marker map spans)."""
        self.genome = genome
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def raw_file_names(self) -> list[str]:
        """The raw files this store reads."""
        return list(self.RAW_FILES)

    def download(self) -> None:
        """Symlink the mirror files into ``raw/`` after verifying each sha256."""
        mirror = raw_mirror_dir()
        os.makedirs(self.raw_dir, exist_ok=True)
        for name, sha in self.RAW_FILES.items():
            src = mirror / RAW_RELPATHS[name]
            if not src.exists():
                raise RuntimeError(f"required raw artifact missing from mirror: {src}")
            link_verified(src, osp.join(self.raw_dir, name), sha)
        log.info("Sadhu 2016 raw files linked into %s (sha256 verified)", self.raw_dir)

    def _reference(self) -> ExperimentReference:
        raise NotImplementedError

    def _marker_spans(self) -> dict[str, tuple[int, int]]:
        raise NotImplementedError

    def compute_gene_set(self) -> GeneSet:
        """S288C genes overlapping the first-to-last marker span of their chromosome."""
        if self.genome is None:
            raise RuntimeError(
                f"{type(self).__name__} requires a genome for its gene set"
            )
        spans = self._marker_spans()
        gene_set = GeneSet()
        db = self.genome.db
        for gene_id in self.genome.gene_set:
            feature = db[gene_id]
            span = spans.get(str(feature.chrom))
            if span and feature.start <= span[1] and feature.end >= span[0]:
                gene_set.add(gene_id)
        if not gene_set:
            raise ValueError("no S288C gene overlaps the marker map")
        return gene_set

    @staticmethod
    def extract_systematic_gene_names(genotype: dict[str, Any]) -> list[str]:
        """Not applicable: a mosaic/segregant genotype has no gene-keyed perturbations."""
        raise NotImplementedError(
            "a Sadhu 2016 genotype carries no gene perturbations; compute_gene_set "
            "returns the S288C genes the marker map spans"
        )

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing happens inside process() for these datasets."""
        return df

    def create_experiment(self) -> None:
        """Records are assembled inside process()."""
        raise NotImplementedError(
            f"{type(self).__name__} builds its records in process()"
        )

    def _intern_sadhu_record(
        self,
        experiment: Experiment,
        reference: ExperimentReference,
        publication: Publication,
        genotype_hint: str,
        itxn: Any,
    ) -> bytes:
        """Intern the genotype and environment (one per strain / trait, not per record)."""
        rec: dict[str, Any] = {
            "experiment": experiment.model_dump(),
            "reference": reference.model_dump(),
            "publication": publication.model_dump(),
        }
        self._maybe_intern(
            rec["experiment"], "genotype", experiment.genotype, genotype_hint, itxn
        )
        self._maybe_intern(
            rec["experiment"],
            "environment",
            experiment.environment,
            experiment.environment.media.name,
            itxn,
        )
        self._maybe_intern(rec, "reference", reference, reference.dataset_name, itxn)
        self._maybe_intern(
            rec, "publication", publication, publication.doi or "publication", itxn
        )
        return pickle.dumps(rec)


HYBRID_BACKGROUND = PARENT_QUOTE


class _DiploidMosaicSadhu2016Dataset(_Sadhu2016Dataset):
    """Shared build for the two diploid LOH panels (full Chr 7L and fine-mapping)."""

    PHENO_FILE: ClassVar[str]
    PHENO_SUBLIST: ClassVar[str]
    GENO_FILE: ClassVar[str]
    GENO_SHA256: ClassVar[str]
    CUT_FILE: ClassVar[str | None] = None
    UPPERCASE_IDS: ClassVar[bool] = False

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return DiploidMosaicGrowthExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return DiploidMosaicGrowthExperimentReference

    def _reference(self) -> DiploidMosaicGrowthExperimentReference:
        return DiploidMosaicGrowthExperimentReference(
            dataset_name=self.name,
            genome_reference=ReferenceGenome(
                species="Saccharomyces cerevisiae",
                strain="S288C",
                ploidy="diploid",
                assembly_set=SGD_S288C_R64,
                assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
            ),
            environment_reference=_environment(build_traits()["YPD;"]),
            phenotype_reference=EnvironmentResponsePhenotype(
                measurement_type=MeasurementType.colony_size,
                assay_type=AssayType.colony_size_array,
                environment_response=0.0,
                units=_REFERENCE_NOTE,
                provenance_gaps=[
                    ProvenanceGap(
                        field="environment_response_se",
                        reason=ProvenanceGapReason.not_reported_by_primary,
                        note=_REFERENCE_NOTE,
                    )
                ],
            ),
        )

    def _marker_spans(self) -> dict[str, tuple[int, int]]:
        markers, _, _ = read_diploid_genotypes(osp.join(self.raw_dir, self.GENO_FILE))
        spans: dict[str, tuple[int, int]] = {}
        for marker in markers:
            low, high = spans.get(marker.chromosome, (marker.position, marker.position))
            spans[marker.chromosome] = (
                min(low, marker.position),
                max(high, marker.position),
            )
        return spans

    @post_process
    def process(self) -> None:
        """One record per released replicate colony radius of a genotyped line."""
        verify_raw_files(self.raw_dir, self.RAW_FILES)
        os.makedirs(self.preprocess_dir, exist_ok=True)
        traits = build_traits()
        phenos = read_phenos(
            osp.join(self.raw_dir, self.PHENO_FILE), self.PHENO_SUBLIST
        )
        markers, line_ids, calls = read_diploid_genotypes(
            osp.join(self.raw_dir, self.GENO_FILE)
        )
        if (len(markers), len(line_ids)) != (
            self.RELEASE_SHAPE.markers,
            self.RELEASE_SHAPE.stored_strains,
        ):
            raise ValueError(
                f"genotype matrix is {len(markers)} markers x {len(line_ids)} lines, "
                f"expected {self.RELEASE_SHAPE.markers} x "
                f"{self.RELEASE_SHAPE.stored_strains}"
            )
        cut_sites = (
            read_cut_sites(osp.join(self.raw_dir, self.CUT_FILE))
            if self.CUT_FILE is not None
            else {}
        )
        stored_ids = {(i.upper() if self.UPPERCASE_IDS else i): i for i in line_ids}
        expected = check_release(phenos, set(stored_ids), traits, self.RELEASE_SHAPE)
        by, rm = build_parents(ParentAssemblyRefs.from_tier())
        reference = self._reference()
        environments = {name: _environment(spec) for name, spec in traits.items()}
        publication = Publication(doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}")

        columns = {i: j for j, i in enumerate(line_ids)}
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        block_counts: dict[str, int] = {}
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for stored_id in tqdm(sorted(stored_ids), desc="lines"):
                raw_id = stored_ids[stored_id]
                line_calls = calls[columns[raw_id]]
                blocks = encode_diploid_blocks(line_calls, markers)
                if not np.array_equal(
                    expand_diploid_blocks(blocks, markers), line_calls
                ):
                    raise ValueError(f"{stored_id}: block round trip failed")
                group = stored_id.upper().rsplit("-", 1)[0]
                genotype = DiploidMosaicGenotype(
                    cross=CROSS_NAME,
                    line_id=stored_id,
                    parent_1=by,
                    parent_2=rm,
                    hybrid_background=HYBRID_BACKGROUND,
                    blocks=blocks,
                    call_method=DIPLOID_CALL_METHOD,
                    marker_matrix_sha256=self.GENO_SHA256,
                    directed_break=cut_sites.get(group),
                )
                block_counts[stored_id] = genotype.n_blocks
                for name, by_strain in phenos.items():
                    for slot, value in enumerate(by_strain.get(stored_id, []), 1):
                        if np.isnan(value):
                            continue
                        experiment = DiploidMosaicGrowthExperiment(
                            dataset_name=self.name,
                            genotype=genotype,
                            environment=environments[name],
                            phenotype=_phenotype(value, str(slot)),
                        )
                        txn.put(
                            f"{idx}".encode(),
                            self._intern_sadhu_record(
                                experiment, reference, publication, stored_id, itxn
                            ),
                        )
                        idx += 1
        env.close()
        interned_env.close()
        if idx != expected:
            raise ValueError(f"wrote {idx} records, expected {expected}")
        pd.DataFrame(
            {"line_id": list(block_counts), "n_blocks": list(block_counts.values())}
        ).to_csv(osp.join(self.preprocess_dir, "data.csv"), index=False)
        log.info("Wrote %d Sadhu 2016 records to %s", idx, self.processed_dir)


@register_dataset
class DiploidMosaicGrowthSadhu2016Dataset(_DiploidMosaicSadhu2016Dataset):
    """Sadhu 2016 full Chr 7L LOH panel: 384 diploid lines, 16 traits, 11,134 records."""

    organism = Organism.scerevisiae
    RAW_FILES: ClassVar[dict[str, str]] = dict(PANEL_RAW_FILES)
    RELEASE_SHAPE: ClassVar[ReleaseShape] = PANEL_RELEASE
    PHENO_FILE: ClassVar[str] = PANEL_PHENO_NAME
    PHENO_SUBLIST: ClassVar[str] = "Lpheno"
    GENO_FILE: ClassVar[str] = PANEL_GENO_NAME
    GENO_SHA256: ClassVar[str] = PANEL_GENO_SHA256
    CUT_FILE: ClassVar[str | None] = CUT_SITES_NAME
    UPPERCASE_IDS: ClassVar[bool] = True

    def __init__(
        self,
        root: str = "data/torchcell/diploid_mosaic_growth_sadhu2016",
        io_workers: int = 0,
        genome: SCerevisiaeGenome | None = None,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Full Chr 7L LOH panel; a genome is REQUIRED for the gene set."""
        super().__init__(root, io_workers, genome, transform, pre_transform, **kwargs)


@register_dataset
class FineMappingMosaicGrowthSadhu2016Dataset(_DiploidMosaicSadhu2016Dataset):
    """Sadhu 2016 fine-mapping LOH panel: 358 diploid lines, 9 traits, 6,261 records."""

    organism = Organism.scerevisiae
    RAW_FILES: ClassVar[dict[str, str]] = dict(FINE_RAW_FILES)
    RELEASE_SHAPE: ClassVar[ReleaseShape] = FINE_RELEASE
    PHENO_FILE: ClassVar[str] = FINE_PHENO_NAME
    PHENO_SUBLIST: ClassVar[str] = "Lpheno"
    GENO_FILE: ClassVar[str] = FINE_GENO_NAME
    GENO_SHA256: ClassVar[str] = FINE_GENO_SHA256
    CUT_FILE: ClassVar[str | None] = None
    UPPERCASE_IDS: ClassVar[bool] = False

    def __init__(
        self,
        root: str = "data/torchcell/fine_mapping_mosaic_growth_sadhu2016",
        io_workers: int = 0,
        genome: SCerevisiaeGenome | None = None,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Fine-mapping LOH panel; a genome is REQUIRED for the gene set."""
        super().__init__(root, io_workers, genome, transform, pre_transform, **kwargs)


@register_dataset
class SegregantGrowthSadhu2016Dataset(_Sadhu2016Dataset):
    """Sadhu 2016 BYxRM segregant panel phenotyped in parallel: 760 segregants,
    19 traits, 20,124 records.
    """

    organism = Organism.scerevisiae
    RAW_FILES: ClassVar[dict[str, str]] = dict(SEGREGANT_RAW_FILES)
    RELEASE_SHAPE: ClassVar[ReleaseShape] = SEGREGANT_RELEASE

    def __init__(
        self,
        root: str = "data/torchcell/segregant_growth_sadhu2016",
        io_workers: int = 0,
        genome: SCerevisiaeGenome | None = None,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """BYxRM segregant panel; a genome is REQUIRED for the gene set."""
        super().__init__(root, io_workers, genome, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return SegregantGrowthExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return SegregantGrowthExperimentReference

    def _reference(self) -> SegregantGrowthExperimentReference:
        return SegregantGrowthExperimentReference(
            dataset_name=self.name,
            genome_reference=ReferenceGenome(
                species="Saccharomyces cerevisiae",
                strain="S288C",
                ploidy="haploid",
                assembly_set=SGD_S288C_R64,
                assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
            ),
            environment_reference=_environment(build_traits()["YPD;"]),
            phenotype_reference=EnvironmentResponsePhenotype(
                measurement_type=MeasurementType.colony_size,
                assay_type=AssayType.colony_size_array,
                environment_response=0.0,
                units=_REFERENCE_NOTE,
                provenance_gaps=[
                    ProvenanceGap(
                        field="environment_response_se",
                        reason=ProvenanceGapReason.not_reported_by_primary,
                        note=_REFERENCE_NOTE,
                    )
                ],
            ),
        )

    def _marker_spans(self) -> dict[str, tuple[int, int]]:
        markers, _, _ = read_segregant_genotypes(
            osp.join(self.raw_dir, SEGREGANT_GENO_NAME)
        )
        spans: dict[str, tuple[int, int]] = {}
        for marker in markers:
            low, high = spans.get(marker.chromosome, (marker.position, marker.position))
            spans[marker.chromosome] = (
                min(low, marker.position),
                max(high, marker.position),
            )
        return spans

    @post_process
    def process(self) -> None:
        """One record per released replicate colony radius of a genotyped segregant."""
        verify_raw_files(self.raw_dir, self.RAW_FILES)
        os.makedirs(self.preprocess_dir, exist_ok=True)
        traits = build_traits()
        phenos = read_phenos(osp.join(self.raw_dir, PANEL_PHENO_NAME), "Spheno")
        markers, seg_ids, calls = read_segregant_genotypes(
            osp.join(self.raw_dir, SEGREGANT_GENO_NAME)
        )
        if len(markers) != self.RELEASE_SHAPE.markers:
            raise ValueError(
                f"{len(markers)} markers, expected {self.RELEASE_SHAPE.markers}"
            )
        rows = {seg: j for j, seg in enumerate(seg_ids)}
        expected = check_release(phenos, set(seg_ids), traits, self.RELEASE_SHAPE)
        by, rm = build_parents(ParentAssemblyRefs.from_tier())
        reference = self._reference()
        environments = {name: _environment(spec) for name, spec in traits.items()}
        publication = Publication(doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}")
        stored = sorted(set(phenos_strains(phenos)) & set(seg_ids))

        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        block_counts: dict[str, int] = {}
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for seg_id in tqdm(stored, desc="segregants"):
                seg_calls = calls[rows[seg_id]]
                blocks = encode_blocks(seg_calls, markers)
                if not np.array_equal(expand_blocks(blocks, markers), seg_calls):
                    raise ValueError(f"{seg_id}: block round trip failed")
                genotype = SegregantGenotype(
                    cross=CROSS_NAME,
                    segregant_id=seg_id,
                    parent_1=by,
                    parent_2=rm,
                    blocks=blocks,
                    call_method=SEGREGANT_CALL_METHOD,
                    marker_matrix_sha256=SEGREGANT_GENO_SHA256,
                )
                block_counts[seg_id] = genotype.n_blocks
                for name, by_strain in phenos.items():
                    for slot, value in enumerate(by_strain.get(seg_id, []), 1):
                        if np.isnan(value):
                            continue
                        experiment = SegregantGrowthExperiment(
                            dataset_name=self.name,
                            genotype=genotype,
                            environment=environments[name],
                            phenotype=_phenotype(value, str(slot)),
                        )
                        txn.put(
                            f"{idx}".encode(),
                            self._intern_sadhu_record(
                                experiment, reference, publication, seg_id, itxn
                            ),
                        )
                        idx += 1
        env.close()
        interned_env.close()
        if idx != expected:
            raise ValueError(f"wrote {idx} records, expected {expected}")
        pd.DataFrame(
            {
                "segregant_id": list(block_counts),
                "n_blocks": list(block_counts.values()),
            }
        ).to_csv(osp.join(self.preprocess_dir, "data.csv"), index=False)
        log.info("Wrote %d Sadhu 2016 segregant records", idx)


def phenos_strains(phenos: dict[str, dict[str, list[float]]]) -> set[str]:
    """Every strain named across the traits of a released phenotype list."""
    return {str(s) for by_strain in phenos.values() for s in by_strain}


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #
def sourced_values() -> list[SourcedValue]:
    """The paper-side quotes the stores rest on (the SI OCR in the literature mirror)."""
    return [
        _si("BY4742 x YLK2442", PARENT_QUOTE),
        _si("conditions", CONDITIONS_QUOTE),
        _si("colony radius", RADIUS_QUOTE),
        _si(FINE_RELEASE.stored_strains, FINE_358_QUOTE),
    ]


def release_sourced_values() -> list[SourcedValue]:
    """The release-side quotes (READMEs and mapping code in the raw mirror)."""
    return [
        _sv("0/1/2", PANEL_CALL_QUOTE, PANEL_README_REL, PANEL_README_SHA256),
        _sv("0/1/2", FINE_CALL_QUOTE, FINE_README_REL, FINE_README_SHA256),
        _sv("unnormalized", NORMALIZE_QUOTE, PANEL_CODE_REL, PANEL_CODE_SHA256),
        _sv("s.radius.mean", FOI_QUOTE, PANEL_CODE_REL, PANEL_CODE_SHA256),
        _sv("unnormalized", NORMALIZE_QUOTE, FINE_CODE_REL, FINE_CODE_SHA256),
        _sv("s.radius.mean", FOI_QUOTE, FINE_CODE_REL, FINE_CODE_SHA256),
    ]


#: verification name (the store's directory name) -> its dataset class.
VERIFICATION_CLASSES: dict[str, type[_Sadhu2016Dataset]] = {
    "diploid_mosaic_growth_sadhu2016": DiploidMosaicGrowthSadhu2016Dataset,
    "fine_mapping_mosaic_growth_sadhu2016": FineMappingMosaicGrowthSadhu2016Dataset,
    "segregant_growth_sadhu2016": SegregantGrowthSadhu2016Dataset,
}


def verify_build(dataset_root: str, *, data_root: str | None = None) -> Any:
    """L0-L4 report for a built store (``mosaic_growth_replicates``).

    The three stores share this module, so the store is named by the last component of
    ``dataset_root``, which is each class's default root name; a root that is none of
    the three is refused before a genome is built or a record is read.
    """
    import json

    from torchcell.verification import runners
    from torchcell.verification.mosaic_growth_replicates import (
        verify_mosaic_growth_replicates_streaming,
    )

    root = data_root or _data_root()
    name = osp.basename(osp.normpath(dataset_root))
    if name not in VERIFICATION_CLASSES:
        raise ValueError(
            f"{dataset_root} is not a Sadhu 2016 store: its directory name {name!r} "
            f"is none of {sorted(VERIFICATION_CLASSES)}"
        )
    dataset_cls = VERIFICATION_CLASSES[name]
    spec = runners.SEGREGANT_GROWTH_DATASETS[name]
    genome = SCerevisiaeGenome(
        genome_root=osp.join(root, "data/sgd/genome"),
        go_root=osp.join(root, "data/go"),
        overwrite=False,
    )
    with open(osp.join(dataset_root, "preprocess", "gene_set.json")) as handle:
        gene_set = set(json.load(handle))
    parents = build_parents(ParentAssemblyRefs.from_tier(root))
    return verify_mosaic_growth_replicates_streaming(
        runners.stream_records(dataset_root),
        dataset_name=name,
        dataset_cls=dataset_cls,
        provenance=spec["provenance"],
        expected_count=spec["expected_count"],
        raw_dir=osp.join(dataset_root, "raw"),
        library_root=osp.join(root, "torchcell-library"),
        raw_root=osp.join(root, "torchcell-raw"),
        expected_parents=[parent.model_dump() for parent in parents],
        genome=genome,
        sgd_genes=runners._sgd_gene_set(root),
        gene_set=gene_set,
        sourced=sourced_values(),
        release_sourced=release_sourced_values(),
    )
