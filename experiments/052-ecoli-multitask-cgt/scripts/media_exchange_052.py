# experiments/052-ecoli-multitask-cgt/scripts/media_exchange_052.py
# [[experiments.052-ecoli-multitask-cgt.scripts.media_exchange_052]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/052-ecoli-multitask-cgt/scripts/media_exchange_052
"""Turn the media of the nine experiment-052 datasets into iML1515 exchange bounds.

Written for a reader who has not used a constraint-based model before. The chain is:
the stored ``Media`` object of each dataset names compounds with concentrations; a
compound dissociates into the species iML1515 can exchange with its surroundings; each
such species has an exchange reaction ``met_e <=>`` whose flux is negative when the cell
takes the species up, so allowing uptake means setting that reaction's LOWER bound to a
negative number. Everything else is closed. Flux-balance analysis then maximizes the
biomass reaction subject to steady state and those bounds, and its value is a growth
rate in units of 1/h.

Two things are worth stating before any number is read.

* **A bound is a rate, not a concentration.** The medium's 5 g/L glucose does not convert
  into an uptake bound; the bound says how fast a gram of cells may consume glucose. So
  every magnitude here is an assumption, named in the ``basis`` and ``assumption``
  columns of the CSV, while the COMPOSITION is read from the store.
* **LB and casamino acids are undefined mixtures.** Tryptone, yeast extract and casein
  hydrolysate have no formula, so they are approximated by free amino acids, and for
  yeast extract by nucleobases and vitamins as well. In the LB approximation that
  assumed magnitude IS the carbon supply, so the LB growth rate is set by the assumption
  rather than by data, and is reported as such.

Reads the distinct stored environments of the nine datasets from their dev stores under
``$DATA_ROOT/data/torchcell/``, and iML1515 through
``torchcell.metabolism.ecoli_gem.load_ecoli_gem``. Writes to
``experiments/052-ecoli-multitask-cgt/results/``:

  ``media_exchange_052.csv``          one row per (medium, component, exchange).
  ``media_fba_052.json``              per medium: wild-type growth, the single-gene
                                      deletions below 1e-6 and below half of wild type,
                                      and the aerobic and anaerobic secretion of
                                      succinate, acetate, lactate, formate and ethanol.
  ``succinate_fba_baseline_052.csv``  per gene on the Rapp M9 glucose medium: the
                                      deletion's growth and the maximum succinate
                                      secretion at 90 percent of that growth, the
                                      mechanistic baseline the learned model is
                                      compared with.
Figure ``media_fba``; tables ``media_table.tex`` and ``media_exchange_table.tex``.

    PYTHONPATH=$PWD python experiments/052-ecoli-multitask-cgt/scripts/media_exchange_052.py
"""

from __future__ import annotations

import csv
import json
import os
import os.path as osp
import re
import subprocess
import tempfile
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cobra.flux_analysis import pfba, single_gene_deletion
from cobra.manipulation import knock_out_model_genes
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict

from torchcell.datamodels.media import MEDIA_LIBRARY
from torchcell.datasets.ecoli.baba2006 import GeneEssentialityBaba2006Dataset
from torchcell.datasets.ecoli.baba2006_growth import GrowthYieldBaba2006Dataset
from torchcell.datasets.ecoli.campos2018 import (
    GrowthRateCampos2018Dataset,
    MorphologyCampos2018Dataset,
)
from torchcell.datasets.ecoli.fuhrer2017 import MetabolomeFuhrer2017Dataset
from torchcell.datasets.ecoli.rapp2026 import MetabolomeRapp2026Dataset
from torchcell.datasets.ecoli.rapp2026_platforms import (
    GrowthAucRapp2026Dataset,
    TargetedMetabolomeRapp2026Dataset,
)
from torchcell.datasets.ecoli.wang2018 import CrispriGeneFitnessWang2018Dataset
from torchcell.metabolism.ecoli_gem import load_ecoli_gem
from torchcell.utils import (
    PANEL_WIDTHS_MM,
    PLOT_PALETTE,
    apply_paper_style,
    mm_to_in,
    panel_label,
    savefig_true_size_svg,
)

load_dotenv()

DATA_ROOT = os.environ["DATA_ROOT"]
EXPERIMENT_ROOT = os.environ["EXPERIMENT_ROOT"]
ASSET_IMAGES_DIR = os.environ["ASSET_IMAGES_DIR"]
EXPERIMENT = osp.join(EXPERIMENT_ROOT, "052-ecoli-multitask-cgt")
RESULTS = osp.join(EXPERIMENT, "results")
REPO = osp.dirname(EXPERIMENT_ROOT.rstrip("/"))
DOC = osp.join(REPO, "notes-tex", "multimodal", "052-ecoli-multitask-cgt")
IMAGES = osp.join(ASSET_IMAGES_DIR, "052-ecoli-multitask-cgt")
STORES = osp.join(DATA_ROOT, "data", "torchcell")

#: The nine datasets of experiment 052 and the dev store each is read from.
DATASETS: list[tuple[str, str, Any]] = [
    ("MetabolomeRapp2026Dataset", "metabolome_rapp2026", MetabolomeRapp2026Dataset),
    ("GrowthAucRapp2026Dataset", "growth_auc_rapp2026", GrowthAucRapp2026Dataset),
    (
        "TargetedMetabolomeRapp2026Dataset",
        "targeted_metabolome_rapp2026",
        TargetedMetabolomeRapp2026Dataset,
    ),
    (
        "CrispriGeneFitnessWang2018Dataset",
        "crispri_gene_fitness_wang2018",
        CrispriGeneFitnessWang2018Dataset,
    ),
    (
        "MetabolomeFuhrer2017Dataset",
        "metabolome_fuhrer2017",
        MetabolomeFuhrer2017Dataset,
    ),
    (
        "GrowthRateCampos2018Dataset",
        "ecoli_growth_rate_campos2018",
        GrowthRateCampos2018Dataset,
    ),
    (
        "MorphologyCampos2018Dataset",
        "ecoli_morphology_campos2018",
        MorphologyCampos2018Dataset,
    ),
    ("GrowthYieldBaba2006Dataset", "growth_yield_baba2006", GrowthYieldBaba2006Dataset),
    (
        "GeneEssentialityBaba2006Dataset",
        "gene_essentiality_baba2006",
        GeneEssentialityBaba2006Dataset,
    ),
]

#: (dataset, base medium, state, carries an undefined protein hydrolysate) -> medium id.
#: An environment whose key is not here stops the run rather than being folded into a
#: medium it was not read from.
MEDIUM_ID: dict[tuple[str, str | None, str, bool], str] = {
    ("MetabolomeRapp2026Dataset", "M9", "liquid", False): "RAPP_M9_GLUCOSE",
    ("GrowthAucRapp2026Dataset", "M9", "liquid", False): "RAPP_M9_GLUCOSE",
    ("TargetedMetabolomeRapp2026Dataset", "M9", "liquid", False): "RAPP_M9_GLUCOSE",
    ("CrispriGeneFitnessWang2018Dataset", "LB", "liquid", True): "WANG_LB_MILLER",
    (
        "CrispriGeneFitnessWang2018Dataset",
        "MOPS_MINIMAL",
        "liquid",
        False,
    ): "WANG_MOPS_GLUCOSE",
    (
        "CrispriGeneFitnessWang2018Dataset",
        "MOPS_MINIMAL",
        "liquid",
        True,
    ): "WANG_MOPS_CASAMINO_GLUCOSE",
    ("MetabolomeFuhrer2017Dataset", "M9", "liquid", True): "FUHRER_M9_GLUCOSE_CASEIN",
    ("GrowthRateCampos2018Dataset", "M9", "liquid", True): "CAMPOS_M9_CASAMINO_GLUCOSE",
    ("MorphologyCampos2018Dataset", "M9", "liquid", True): "CAMPOS_M9_CASAMINO_GLUCOSE",
    ("GrowthYieldBaba2006Dataset", "LB", "liquid", True): "BABA_LB_LENNOX",
    (
        "GrowthYieldBaba2006Dataset",
        "MOPS_MINIMAL",
        "liquid",
        False,
    ): "BABA_MOPS_GLUCOSE",
    ("GeneEssentialityBaba2006Dataset", "LB", "solid", True): "BABA_LB_LENNOX_AGAR",
}

#: Reading order of the media in every artifact.
MEDIUM_ORDER = [
    "RAPP_M9_GLUCOSE",
    "FUHRER_M9_GLUCOSE_CASEIN",
    "CAMPOS_M9_CASAMINO_GLUCOSE",
    "BABA_MOPS_GLUCOSE",
    "WANG_MOPS_GLUCOSE",
    "WANG_MOPS_CASAMINO_GLUCOSE",
    "BABA_LB_LENNOX",
    "BABA_LB_LENNOX_AGAR",
    "WANG_LB_MILLER",
]

#: A compound of a stored recipe and the iML1515 species it supplies. An empty tuple
#: means iML1515 has no exchange for it, which is recorded rather than dropped.
COMPOUND_SPECIES: dict[str, tuple[str, ...]] = {
    "disodium hydrogen phosphate": ("na1", "pi"),
    "disodium hydrogen phosphate dihydrate": ("na1", "pi"),
    "potassium dihydrogen phosphate": ("k", "pi"),
    "dipotassium hydrogen phosphate": ("k", "pi"),
    "phosphate": ("pi",),
    "ammonium sulfate": ("nh4", "so4"),
    "ammonium chloride": ("nh4", "cl"),
    "sodium chloride": ("na1", "cl"),
    "potassium sulfate": ("k", "so4"),
    "calcium chloride": ("ca2", "cl"),
    "calcium chloride dihydrate": ("ca2", "cl"),
    "magnesium sulfate": ("mg2", "so4"),
    "magnesium sulfate heptahydrate": ("mg2", "so4"),
    "magnesium chloride hexahydrate": ("mg2", "cl"),
    "iron(III) chloride": ("fe3", "cl"),
    "iron(III) chloride hexahydrate": ("fe3", "cl"),
    "iron(II) sulfate heptahydrate": ("fe2", "so4"),
    "zinc sulfate": ("zn2", "so4"),
    "zinc sulfate heptahydrate": ("zn2", "so4"),
    "copper(II) chloride": ("cu2", "cl"),
    "copper(II) chloride dihydrate": ("cu2", "cl"),
    "copper(II) sulfate pentahydrate": ("cu2", "so4"),
    "manganese sulfate": ("mn2", "so4"),
    "manganese(II) sulfate monohydrate": ("mn2", "so4"),
    "manganese(II) chloride tetrahydrate": ("mn2", "cl"),
    "cobalt(II) chloride": ("cobalt2", "cl"),
    "cobalt(II) chloride hexahydrate": ("cobalt2", "cl"),
    "ammonium heptamolybdate tetrahydrate": ("nh4", "mobd"),
    "thiamine hydrochloride": ("thm", "cl"),
    "D-glucose": ("glc__D",),
    "boric acid": (),
    "3-(N-morpholino)propanesulfonic acid": (),
    "tricine": (),
}

#: Roles whose compounds never enter the model: they are not nutrients.
EXCLUDED_ROLES = {"selection_agent", "gelling_agent"}

#: The undefined protein hydrolysates, and what each is approximated by.
HYDROLYSATES = {
    "tryptone": "amino_acids",
    "yeast extract": "amino_acids_nucleobases_vitamins",
    "casamino acids": "amino_acids_acid_hydrolysate",
    "casein hydrolysate (N-Z Case Plus)": "amino_acids_acid_hydrolysate",
}

AMINO_ACIDS = (
    "ala__L",
    "arg__L",
    "asn__L",
    "asp__L",
    "cys__L",
    "glu__L",
    "gln__L",
    "gly",
    "his__L",
    "ile__L",
    "leu__L",
    "lys__L",
    "met__L",
    "phe__L",
    "pro__L",
    "ser__L",
    "thr__L",
    "trp__L",
    "tyr__L",
    "val__L",
)
#: Acid hydrolysis of casein destroys tryptophan and deamidates asparagine and glutamine.
ACID_HYDROLYSATE_ABSENT = ("trp__L", "asn__L", "gln__L")
NUCLEOBASES = ("ade", "gua", "csn", "ura", "thymd")
VITAMINS = ("thm", "nac", "pnto__R", "pydxn", "btn")

#: The carbon source is never opened on the "the biomass requires it" argument: LB has
#: no added sugar, and its carbon is the amino acids of the digest.
NEVER_AUTO_OPENED = ("EX_glc__D_e",)
#: Ferrous and ferric iron substitute for each other in iML1515, so neither is required
#: on its own and a measured per-exchange test cannot see the requirement. Measured by
#: :func:`required_exchanges`, which closes the pair together.
IRON_PAIR = ("EX_fe2_e", "EX_fe3_e")

UNLIMITED = 1000.0
CARBON = 10.0
OXYGEN = 20.0
AA_RICH = 1.0
AA_HYDROLYSATE = 0.5
NUCLEOBASE = 0.5
VITAMIN = 0.01

ASSUMPTION = {
    "carbon": f"carbon uptake capped at {CARBON} mmol/gDW/h, iML1515's own shipped "
    "glucose bound (Monk 2017); the recipe's g/L does not convert to a rate",
    "oxygen": f"aerobic oxygen uptake capped at {OXYGEN} mmol/gDW/h; the stored "
    "aerobicity says aerobic and names no rate",
    "salt": "a salt of the stated recipe is supplied in excess; the bound is not what "
    "limits growth",
    "trace": "not named by the recipe, opened in excess because the iML1515 core biomass "
    "requires it: closing it on the model's own shipped medium gives zero growth "
    "(measured by required_exchanges). Minerals carried by the salts, the water or the "
    "undefined digest are the usual justification",
    "amino_acid": f"an undefined protein hydrolysate approximated by free amino acids at "
    f"{AA_RICH} (digest) or {AA_HYDROLYSATE} (casamino) mmol/gDW/h each; in LB this "
    "magnitude IS the carbon supply, so the growth rate follows the assumption",
    "nucleobase": f"yeast extract nucleic acid approximated by nucleobases at "
    f"{NUCLEOBASE} mmol/gDW/h each",
    "vitamin": f"yeast extract vitamins approximated at {VITAMIN} mmol/gDW/h each",
    "solvent": "water, proton and carbon dioxide exchanges every cobra model keeps open",
    "acid_hydrolysate": "tryptophan is destroyed and asparagine and glutamine are "
    "deamidated by acid hydrolysis of casein, so those three stay closed",
}

#: The fermentation products the secretion profile reports.
SECRETION = {
    "succinate": "EX_succ_e",
    "acetate": "EX_ac_e",
    "D-lactate": "EX_lac__D_e",
    "L-lactate": "EX_lac__L_e",
    "formate": "EX_for_e",
    "ethanol": "EX_etoh_e",
}

#: The medium the per-deletion succinate baseline is computed on.
BASELINE_MEDIUM = "RAPP_M9_GLUCOSE"
#: Growth the baseline holds the deletion to while succinate is maximized.
BASELINE_GROWTH_FRACTION = 0.9
#: Share of wild-type growth a deletion keeps before its succinate maximum is read as a
#: production prediction rather than as the consequence of a dead cell's empty budget.
VIABLE_GROWTH_FRACTION = 0.1


class StoredEnvironment(BaseModel):
    """One distinct environment of one dataset, as the store holds it."""

    model_config = ConfigDict(extra="forbid")

    dataset: str
    store: str
    n_records: int
    medium_id: str
    media_name: str
    base_medium: str | None
    state: str
    is_synthetic: bool | None
    temperature_c: float | None
    aerobicity: str | None
    duration_hours: float | None
    components: list[dict[str, Any]]
    added_agents: list[str]
    carbon_perturbations: list[str]


def read_environments() -> list[StoredEnvironment]:
    """Every distinct environment of the nine datasets, read from the dev stores."""
    out: list[StoredEnvironment] = []
    for name, store, cls in DATASETS:
        dataset = cls(root=osp.join(STORES, store))
        n = len(dataset)
        seen: dict[str, dict[str, Any]] = {}
        step = max(1, n // 400)
        for index in range(0, n, step):
            environment = dataset[index]["experiment"]["environment"]
            seen.setdefault(
                json.dumps(environment, sort_keys=True, default=str), environment
            )
        collapsed: dict[str, StoredEnvironment] = {}
        for environment in seen.values():
            media = environment["media"]
            agents: list[str] = []
            carbon: list[str] = []
            for perturbation in environment.get("perturbations") or []:
                agent = perturbation.get("agent") or perturbation.get("compound") or {}
                label = str(agent.get("name")) if isinstance(agent, dict) else None
                if perturbation.get("factor") is not None:
                    carbon.append(f"{perturbation['factor']}: {label}")
                elif label is not None:
                    agents.append(label)
            hydrolysate = any(
                component["compound"]["name"] in HYDROLYSATES
                for component in media.get("components") or []
            )
            key = (name, media.get("base_medium"), str(media["state"]), hydrolysate)
            if key not in MEDIUM_ID:
                raise KeyError(
                    f"{key}: an environment of {name} that no medium id covers; add it "
                    f"to MEDIUM_ID rather than folding it into another medium"
                )
            medium_id = MEDIUM_ID[key]
            record = StoredEnvironment(
                dataset=name,
                store=store,
                n_records=n,
                medium_id=medium_id,
                media_name=str(media["name"]),
                base_medium=media.get("base_medium"),
                state=str(media["state"]),
                is_synthetic=media.get("is_synthetic"),
                temperature_c=(
                    None
                    if environment.get("temperature") is None
                    else float(environment["temperature"]["value"])
                ),
                aerobicity=(
                    None
                    if environment.get("aerobicity") is None
                    else str(environment["aerobicity"])
                ),
                duration_hours=environment.get("duration_hours"),
                components=[
                    {
                        "name": str(component["compound"]["name"]),
                        "role": str(component["role"]),
                        "value": (
                            None
                            if component.get("concentration") is None
                            else component["concentration"]["value"]
                        ),
                        "unit": (
                            None
                            if component.get("concentration") is None
                            else str(component["concentration"]["unit"])
                        ),
                        "definition": str(component["definition"]),
                    }
                    for component in media.get("components") or []
                ],
                added_agents=sorted(set(agents)),
                carbon_perturbations=sorted(set(carbon)),
            )
            if medium_id in collapsed:
                previous = collapsed[medium_id]
                previous.added_agents = sorted(
                    set(previous.added_agents) | set(record.added_agents)
                )
                previous.carbon_perturbations = sorted(
                    set(previous.carbon_perturbations)
                    | set(record.carbon_perturbations)
                )
                continue
            collapsed[medium_id] = record
        out.extend(collapsed.values())
    return out


def required_exchanges(model: Any) -> dict[str, float]:
    """Exchanges of the shipped medium whose closure stops growth, measured not assumed.

    Each exchange of ``model.medium`` is closed on its own and the wild-type growth
    re-optimized; the iron pair is closed together because its two members substitute
    for each other. The carbon source is excluded by name.
    """
    out: dict[str, float] = {}
    for reaction_id in model.medium:
        if reaction_id in NEVER_AUTO_OPENED:
            continue
        with model:
            model.reactions.get_by_id(reaction_id).lower_bound = 0.0
            growth = model.slim_optimize(error_value=0.0)
        if growth is None or growth < 1e-6:
            out[reaction_id] = float(growth or 0.0)
    with model:
        for reaction_id in IRON_PAIR:
            model.reactions.get_by_id(reaction_id).lower_bound = 0.0
        iron = model.slim_optimize(error_value=0.0)
    if iron is None or iron < 1e-6:
        out[IRON_PAIR[1]] = float(iron or 0.0)
    return out


def mapping_rows(
    environments: list[StoredEnvironment], required: dict[str, float]
) -> list[dict[str, Any]]:
    """One row per (medium, component, exchange), with the bound and what justifies it."""
    rows: list[dict[str, Any]] = []
    by_medium: dict[str, StoredEnvironment] = {}
    for environment in environments:
        by_medium.setdefault(environment.medium_id, environment)

    def add(
        medium: str,
        component: str,
        role: str,
        value: Any,
        unit: Any,
        species: tuple[str, ...],
        bound: float,
        basis: str,
        assumption: str,
        source: str,
        note: str = "",
    ) -> None:
        for metabolite in species or (None,):
            rows.append(
                {
                    "medium_id": medium,
                    "component": component,
                    "role": role,
                    "stored_value": value,
                    "stored_unit": unit,
                    "bigg_metabolite": f"{metabolite}_e" if metabolite else "",
                    "exchange_reaction": f"EX_{metabolite}_e" if metabolite else "",
                    "proposed_lower_bound": -bound if metabolite else "",
                    "basis": basis,
                    "assumption": assumption,
                    "composition_source": source,
                    "note": note,
                }
            )

    for medium_id, environment in by_medium.items():
        stored_names = {component["name"] for component in environment.components}
        source = (
            f"dev store {environment.store}, stored Media '{environment.media_name}'"
        )
        library_source = (
            f"MEDIA_LIBRARY['{environment.base_medium}'] named as base_medium by "
            f"the stored Media"
        )
        entries = [
            (component, "stored", source) for component in environment.components
        ]
        library = MEDIA_LIBRARY.get(environment.base_medium or "")
        if library is not None:
            for component in library.components:
                if component.compound.name in stored_names:
                    continue
                entries.append(
                    (
                        {
                            "name": component.compound.name,
                            "role": str(
                                component.role.value
                                if hasattr(component.role, "value")
                                else component.role
                            ),
                            "value": (
                                None
                                if component.concentration is None
                                else component.concentration.value
                            ),
                            "unit": (
                                None
                                if component.concentration is None
                                else str(component.concentration.unit)
                            ),
                            "definition": str(component.definition),
                        },
                        "base_medium_library",
                        library_source,
                    )
                )
        for component, basis, origin in entries:
            name = component["name"]
            role = component["role"]
            if role in EXCLUDED_ROLES:
                add(
                    medium_id,
                    name,
                    role,
                    component["value"],
                    component["unit"],
                    (),
                    0.0,
                    basis,
                    "",
                    origin,
                    "not a nutrient; excluded by role and not given an exchange",
                )
                continue
            if name in HYDROLYSATES:
                kind = HYDROLYSATES[name]
                hydrolysate = "hydrolysate" in kind
                magnitude = AA_HYDROLYSATE if hydrolysate else AA_RICH
                for amino_acid in AMINO_ACIDS:
                    closed = hydrolysate and amino_acid in ACID_HYDROLYSATE_ABSENT
                    add(
                        medium_id,
                        f"{name} -> {amino_acid}",
                        "amino_acid",
                        component["value"],
                        component["unit"],
                        (amino_acid,),
                        0.0 if closed else magnitude,
                        "assumed",
                        ASSUMPTION["acid_hydrolysate"]
                        if closed
                        else ASSUMPTION["amino_acid"],
                        origin,
                        "the mixture has no formula; this is a stand-in",
                    )
                if "nucleobases" in kind:
                    for base in NUCLEOBASES:
                        add(
                            medium_id,
                            f"{name} -> {base}",
                            "nucleobase",
                            component["value"],
                            component["unit"],
                            (base,),
                            NUCLEOBASE,
                            "assumed",
                            ASSUMPTION["nucleobase"],
                            origin,
                        )
                    for vitamin in VITAMINS:
                        add(
                            medium_id,
                            f"{name} -> {vitamin}",
                            "vitamin",
                            component["value"],
                            component["unit"],
                            (vitamin,),
                            VITAMIN,
                            "assumed",
                            ASSUMPTION["vitamin"],
                            origin,
                        )
                continue
            if name not in COMPOUND_SPECIES:
                raise KeyError(
                    f"{name!r} in {medium_id}: no iML1515 species mapping. Add it to "
                    f"COMPOUND_SPECIES, with an empty tuple when the model has no "
                    f"exchange for it."
                )
            species = COMPOUND_SPECIES[name]
            if not species:
                add(
                    medium_id,
                    name,
                    role,
                    component["value"],
                    component["unit"],
                    (),
                    0.0,
                    basis,
                    "",
                    origin,
                    "no exchange reaction in iML1515; recorded as not representable",
                )
                continue
            if role == "carbon_source":
                add(
                    medium_id,
                    name,
                    role,
                    component["value"],
                    component["unit"],
                    species,
                    CARBON,
                    basis,
                    ASSUMPTION["carbon"],
                    origin,
                )
            elif role == "vitamin":
                add(
                    medium_id,
                    name,
                    role,
                    component["value"],
                    component["unit"],
                    species,
                    VITAMIN,
                    basis,
                    ASSUMPTION["vitamin"],
                    origin,
                )
            else:
                add(
                    medium_id,
                    name,
                    role,
                    component["value"],
                    component["unit"],
                    species,
                    UNLIMITED,
                    basis,
                    ASSUMPTION["salt"],
                    origin,
                )
        for carbon in environment.carbon_perturbations:
            if not carbon.endswith("D-glucose"):
                raise ValueError(f"{medium_id}: unmapped carbon factor {carbon!r}")
            add(
                medium_id,
                carbon,
                "carbon_source",
                None,
                None,
                ("glc__D",),
                CARBON,
                "stored",
                ASSUMPTION["carbon"],
                source,
                "the carbon source is an environment perturbation on a no-carbon base",
            )
        opened = {
            row["exchange_reaction"]
            for row in rows
            if row["medium_id"] == medium_id and row["exchange_reaction"]
        }
        for reaction_id in required:
            if reaction_id in opened:
                continue
            if reaction_id == IRON_PAIR[1] and IRON_PAIR[0] in opened:
                continue
            species = reaction_id[len("EX_") : -len("_e")]
            add(
                medium_id,
                f"required mineral {species}",
                "trace_element",
                None,
                None,
                (species,),
                UNLIMITED,
                "assumed",
                ASSUMPTION["trace"],
                source,
            )
        add(
            medium_id,
            "oxygen",
            "other",
            None,
            None,
            ("o2",),
            OXYGEN,
            "assumed",
            ASSUMPTION["oxygen"],
            source,
            f"stored aerobicity {environment.aerobicity}",
        )
        for solvent in ("h2o", "h", "co2"):
            add(
                medium_id,
                solvent,
                "other",
                None,
                None,
                (solvent,),
                UNLIMITED,
                "assumed",
                ASSUMPTION["solvent"],
                source,
            )
    return rows


def bounds_for(rows: list[dict[str, Any]], medium: str) -> dict[str, float]:
    """Exchange -> uptake magnitude; a shared species keeps the larger supply."""
    out: dict[str, float] = {}
    for row in rows:
        if row["medium_id"] != medium or not row["exchange_reaction"]:
            continue
        magnitude = -float(row["proposed_lower_bound"])
        out[row["exchange_reaction"]] = max(
            out.get(row["exchange_reaction"], 0.0), magnitude
        )
    return {key: value for key, value in out.items() if value > 0.0}


def apply_medium(model: Any, bounds: dict[str, float]) -> None:
    """Close every exchange to uptake, then open exactly this medium."""
    for exchange in model.exchanges:
        exchange.lower_bound = 0.0
    for reaction_id, magnitude in bounds.items():
        model.reactions.get_by_id(reaction_id).lower_bound = -magnitude


def secretion_profile(model: Any) -> dict[str, float]:
    """Growth and the fermentation-product secretion of a parsimonious optimum.

    Flux-balance optima are usually degenerate, so the fluxes of one optimal solution
    are not a prediction. ``pfba`` picks the solution of smallest total flux among those
    that keep the maximum growth, which is the usual way to read individual fluxes. The
    growth reported is the biomass flux of that solution, not ``pfba``'s own objective,
    which is the sum of absolute fluxes.
    """
    biomass = next(r for r in model.reactions if r.objective_coefficient)
    solution = pfba(model)
    out = {
        "growth": float(solution.fluxes[biomass.id]),
        "pfba_total_absolute_flux": float(solution.objective_value),
    }
    for name, reaction_id in SECRETION.items():
        out[name] = float(solution.fluxes[reaction_id])
    return out


def succinate_baseline(
    model: Any, bounds: dict[str, float]
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Per single-gene deletion: growth, and max succinate at 90 percent of it.

    A dead deletion is held at zero growth, so the whole carbon charge may go to
    succinate and its maximum is the largest number in the file. That is a property of
    the constraint, not a production prediction, which is why the growth each gene
    retains is carried in the same row.
    """
    rows: list[dict[str, Any]] = []
    with model:
        apply_medium(model, bounds)
        biomass = next(r for r in model.reactions if r.objective_coefficient)
        succinate = model.reactions.EX_succ_e
        wild_type = float(model.slim_optimize())
        with model:
            biomass.lower_bound = BASELINE_GROWTH_FRACTION * wild_type
            model.objective = succinate
            wild_type_succinate = float(model.slim_optimize())
        reference = {
            "wild_type_growth": wild_type,
            "wild_type_max_succinate_at_90pct_growth": wild_type_succinate,
        }
        for gene in model.genes:
            with model:
                knock_out_model_genes(model, [gene.id])
                growth = model.slim_optimize()
                growth = 0.0 if growth is None or np.isnan(growth) else float(growth)
                biomass.lower_bound = BASELINE_GROWTH_FRACTION * growth
                model.objective = succinate
                value = model.slim_optimize()
                maximum = 0.0 if value is None or np.isnan(value) else float(value)
            rows.append(
                {
                    "gene": gene.id,
                    "growth_after_deletion": growth,
                    "growth_fraction_of_wild_type": growth / wild_type,
                    "max_succinate_secretion_at_90pct_growth": maximum,
                }
            )
    return rows, reference


def write_figure(fig: plt.Figure, name: str) -> None:
    """Write the panel as .png, true-size .svg, and a vector .pdf for the document."""
    os.makedirs(IMAGES, exist_ok=True)
    os.makedirs(osp.join(DOC, "figures"), exist_ok=True)
    fig.savefig(osp.join(IMAGES, f"{name}.png"), dpi=600)
    svg = osp.join(IMAGES, f"{name}.svg")
    savefig_true_size_svg(fig, svg)
    # librsvg reads the unitless width savefig_true_size_svg writes in its own unit, and
    # which unit that is has changed between releases, so measure it on a 100-unit square
    # and zoom by 72/that, exactly as notes-tex/common/Makefile.common does.
    with tempfile.TemporaryDirectory() as tmp:
        probe_svg = osp.join(tmp, "probe.svg")
        probe_pdf = osp.join(tmp, "probe.pdf")
        with open(probe_svg, "w", encoding="utf-8") as handle:
            handle.write(
                '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" '
                'viewBox="0 0 100 100"><rect width="100" height="100"/></svg>'
            )
        subprocess.run(
            ["rsvg-convert", "-f", "pdf", "-o", probe_pdf, probe_svg], check=True
        )
        with open(probe_pdf, "rb") as handle:
            box = re.search(rb"/MediaBox \[([^\]]*)\]", handle.read())
        if box is None:
            raise RuntimeError("rsvg-convert wrote a PDF with no MediaBox to measure")
        points = float(box.group(1).split()[2])
        subprocess.run(
            [
                "rsvg-convert",
                "-z",
                f"{72.0 / points:.6f}",
                "-f",
                "pdf",
                "-o",
                osp.join(DOC, "figures", f"{name}.pdf"),
                svg,
            ],
            check=True,
        )
    plt.close(fig)


def figure(results: dict[str, Any]) -> None:
    """Wild-type growth and the essential-gene count, one row per medium."""
    apply_paper_style()
    media = [m for m in MEDIUM_ORDER if m in results]
    labels = [m.replace("_", " ").lower() for m in media]
    positions = np.arange(len(media))[::-1]
    fig = plt.figure(figsize=(mm_to_in(PANEL_WIDTHS_MM["full"]), mm_to_in(62.0)))
    grid = fig.add_gridspec(
        1, 2, left=0.225, right=0.995, top=0.88, bottom=0.145, wspace=0.08
    )
    left = fig.add_subplot(grid[0, 0])
    left.barh(
        positions,
        [results[m]["wild_type_growth"] for m in media],
        height=0.62,
        color=PLOT_PALETTE[0],
        edgecolor="black",
        linewidth=0.5,
    )
    for position, medium in zip(positions, media):
        left.text(
            results[medium]["wild_type_growth"] + 0.02,
            position,
            f"{results[medium]['wild_type_growth']:.3f}",
            va="center",
            fontsize=5.0,
        )
    left.set_yticks(positions)
    left.set_yticklabels(labels)
    left.set_xlabel("Wild-type growth rate (1/h)")
    left.set_xlim(0.0, 1.55)
    panel_label(left, "a")

    right = fig.add_subplot(grid[0, 1])
    right.barh(
        positions + 0.17,
        [results[m]["n_deletions_below_1e-6"] for m in media],
        height=0.32,
        color=PLOT_PALETTE[4],
        edgecolor="black",
        linewidth=0.5,
        label="growth below 1e-6",
    )
    right.barh(
        positions - 0.17,
        [results[m]["n_deletions_below_half_wild_type"] for m in media],
        height=0.32,
        color=PLOT_PALETTE[1],
        edgecolor="black",
        linewidth=0.5,
        label="growth below half of wild type",
    )
    right.set_yticks(positions)
    right.set_yticklabels([])
    right.set_xlabel("Single-gene deletions of 1,516 (n)")
    right.set_xlim(0.0, 260.0)
    right.legend(loc="lower right", handletextpad=0.4, borderpad=0.4)
    panel_label(right, "b")
    for axis in (left, right):
        axis.set_ylim(-0.7, len(media) - 0.3)
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.5)
        axis.tick_params(axis="y", length=0.0)
    write_figure(fig, "media_fba")


#: The characters LaTeX reads as markup, and what they become in a text cell. The
#: stored media names carry both ``%`` (0.4% glucose) and ``_`` (carbon_source), either
#: of which silently eats the rest of a row.
TEX_ESCAPES = {
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "\\": r"\textbackslash{}",
}


def tex(text: str) -> str:
    """One free-text cell, with every LaTeX special character escaped."""
    return "".join(TEX_ESCAPES.get(character, character) for character in text)


def breakable(text: str) -> str:
    """An identifier a narrow column can break, escaped for LaTeX.

    A medium id or a dataset class name is one unbreakable word to TeX, so a column
    narrow enough to tile across 182 mm overflows it silently. Break points go after
    each underscore and at each capital that starts a word inside a class name.
    """
    escaped = tex(text).replace(r"\_", r"\_\allowbreak{}")
    for character in "-()/,":
        escaped = escaped.replace(character, character + r"\allowbreak{}")
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", r"\\allowbreak{}", escaped)


def shorten(text: str, limit: int) -> str:
    """Cut to the last whole word that fits, so no cell ends mid-word.

    Call it before :func:`tex`, never after, or the cut can land inside an escape.
    """
    if len(text) <= limit:
        return text
    return f"{text[:limit].rsplit(' ', 1)[0]} ..."


def media_table(environments: list[StoredEnvironment]) -> None:
    """Dataset by medium, with temperature and aeration, as the stores hold them."""
    lines = [
        "%% GENERATED by experiments/052-ecoli-multitask-cgt/scripts/media_exchange_052.py",
        "%% SOURCE: the dev stores under $DATA_ROOT/data/torchcell/. Do not edit by hand.",
        r"\begin{table}[htbp]\footnotesize\centering\setlength{\tabcolsep}{3.5pt}",
        r"\caption{\textbf{The medium each of the nine datasets was measured in, read "
        r"from its built store.} \label{tab:media} One row per distinct stored "
        r"environment. \emph{Medium id} is the name this report's exchange mapping uses; "
        r"two datasets measured in the same medium share one. \emph{Added} lists the "
        r"compounds the record carries as environment perturbations on top of the base "
        r"medium, and the carbon source where the release puts it there rather than in "
        r"the recipe; selection agents and inducers are not nutrients and get no "
        r"exchange reaction. Records is the number the dev store holds, not the number "
        r"the query returns. Read by "
        r"\protect\file{experiments/052-ecoli-multitask-cgt/scripts/media_exchange_052.py}.}",
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{34mm}r"
        r">{\raggedright\arraybackslash}p{30mm}"
        r">{\raggedright\arraybackslash}p{36mm}rl"
        r">{\raggedright\arraybackslash}p{28mm}}",
        r"\toprule",
        r"Dataset & Records, n & Medium id & Medium as stored & T ($^\circ$C) & "
        r"Aeration & Added \\",
        r"\midrule",
    ]
    order = {medium: index for index, medium in enumerate(MEDIUM_ORDER)}
    for environment in sorted(
        environments, key=lambda e: (order[e.medium_id], e.dataset)
    ):
        short = environment.media_name.split(":")[0].split("(")[0].strip()
        if environment.state == "solid":
            short = f"{short}, solid"
        added = ", ".join(environment.carbon_perturbations + environment.added_agents)
        records = f"{environment.n_records:,}".replace(",", "{,}")
        temperature = (
            "--"
            if environment.temperature_c is None
            else f"{environment.temperature_c:g}"
        )
        lines.append(
            f"{breakable(environment.dataset)} & {records} & "
            f"{breakable(environment.medium_id)} & {tex(shorten(short, 68))} & "
            f"{temperature} & {environment.aerobicity or '--'} & "
            f"{breakable(shorten(added, 76))} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    with open(osp.join(DOC, "tables", "media_table.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def exchange_table(rows: list[dict[str, Any]], results: dict[str, Any]) -> None:
    """The mapping in compact form: what each medium opens, and on what basis."""
    lines = [
        "%% GENERATED by experiments/052-ecoli-multitask-cgt/scripts/media_exchange_052.py",
        "%% SOURCE: experiments/052-ecoli-multitask-cgt/results/media_exchange_052.csv "
        "and media_fba_052.json. Do not edit by hand.",
        r"\begin{table}[htbp]\footnotesize\centering\setlength{\tabcolsep}{3.5pt}",
        r"\caption{\textbf{Each medium as iML1515 exchange bounds, and what the model "
        r"then predicts.} \label{tab:media-exchange} An exchange reaction is written "
        r"$\mathrm{met}_e \rightleftharpoons$, so uptake is a negative flux and allowing "
        r"uptake means setting a negative lower bound; everything not named is closed. "
        r"\emph{Ions} counts the exchanges opened in excess (bound $-1000$). "
        r"\emph{Assumed} counts the opened exchanges no stored recipe line asks for: a "
        r"mineral the recipe leaves out that the model cannot grow without, measured "
        r"one exchange at a time, and the free amino acids that stand in for an "
        r"undefined hydrolysate. \emph{Carbon} and \emph{O$_2$} are the two capped bounds, "
        r"both assumptions: a recipe's g/L is a concentration and a bound is a rate. "
        r"\emph{Supplements} counts amino acids, nucleobases and vitamins, which stand "
        r"in for the undefined hydrolysates of LB and casamino acids; in the LB rows "
        r"that assumed magnitude is the entire carbon supply, so the growth rate there "
        r"follows the assumption rather than the data. \emph{Not representable} are "
        r"recipe lines with no exchange reaction in iML1515. The full mapping, one row "
        r"per component, is "
        r"\protect\file{experiments/052-ecoli-multitask-cgt/results/media_exchange_052.csv}.}",
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{34mm}rrrrrr"
        r">{\raggedright\arraybackslash}p{40mm}}",
        r"\toprule",
        r"Medium id & Exchanges & Ions & Assumed & Carbon & O$_2$ & "
        r"Supplements & Not representable \\",
        r"\midrule",
    ]
    for medium in MEDIUM_ORDER:
        if medium not in results:
            continue
        medium_rows = [r for r in rows if r["medium_id"] == medium]
        opened = bounds_for(rows, medium)
        ions = sum(1 for key, value in opened.items() if value >= UNLIMITED)
        assumed_trace = len(
            {
                r["exchange_reaction"]
                for r in medium_rows
                if r["basis"] == "assumed" and r["exchange_reaction"]
            }
        )
        supplements = len(
            {
                r["exchange_reaction"]
                for r in medium_rows
                if r["role"] in {"amino_acid", "nucleobase", "vitamin"}
                and r["exchange_reaction"]
                and float(r["proposed_lower_bound"] or 0.0) < 0.0
            }
        )
        absent = sorted(
            {
                r["component"].split(" -> ")[0]
                for r in medium_rows
                if not r["exchange_reaction"] and "not representable" in str(r["note"])
            }
        )
        lines.append(
            f"{breakable(medium)} & {len(opened)} & {ions} & "
            f"{assumed_trace} & {CARBON:g} & {OXYGEN:g} & {supplements} & "
            f"{tex(', '.join(absent) if absent else 'none')} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    with open(
        osp.join(DOC, "tables", "media_exchange_table.tex"), "w", encoding="utf-8"
    ) as fh:
        fh.write("\n".join(lines))


def main() -> None:
    """Read the media, map them onto iML1515, run the FBA, and write the artifacts."""
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(osp.join(DOC, "tables"), exist_ok=True)
    environments = read_environments()
    gem = load_ecoli_gem()
    model = gem.model
    model.solver = "glpk"
    # The deletion screen warm-starts each solve from the previous basis, and under heavy
    # machine load GLPK's simplex has spent minutes inside one screen that takes seven
    # seconds on an idle machine (three of eight runs, all at load 70). The numbers are
    # the same either way; rerun it on a quiet machine rather than turning presolve on,
    # which rebuilds the basis for every one of the 13,644 solves and is slower still.
    required = required_exchanges(model)
    rows = mapping_rows(environments, required)
    with open(
        osp.join(RESULTS, "media_exchange_052.csv"), "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    objective = [r.id for r in model.reactions if r.objective_coefficient]
    results: dict[str, Any] = {}
    for medium in MEDIUM_ORDER:
        bounds = bounds_for(rows, medium)
        if not bounds:
            continue
        with model:
            apply_medium(model, bounds)
            wild_type = float(model.slim_optimize())
            record: dict[str, Any] = {
                "n_open_exchanges": len(bounds),
                "bounds": bounds,
                "wild_type_growth": wild_type,
                "aerobic_secretion": secretion_profile(model),
            }
            with model:
                model.reactions.EX_o2_e.lower_bound = 0.0
                record["anaerobic_secretion"] = secretion_profile(model)
            start = time.time()
            # Serial. cobra's multiprocessing pool forks a parent that already holds the
            # dataset stores' open LMDB handles, and that pool has hung here on a loaded
            # machine; the whole screen is about a minute per medium on one core.
            deletions = single_gene_deletion(model, processes=1)
            growth = deletions["growth"].fillna(0.0)
            record["n_genes_tested"] = int(len(growth))
            record["n_deletions_below_1e-6"] = int((growth < 1e-6).sum())
            record["n_deletions_below_half_wild_type"] = int(
                (growth < 0.5 * wild_type).sum()
            )
            record["n_infeasible"] = int((deletions["status"] != "optimal").sum())
            record["single_gene_deletion_seconds"] = round(time.time() - start, 1)
        results[medium] = record
        print(
            f"{medium:28s} WT={record['wild_type_growth']:.4f} "
            f"open={record['n_open_exchanges']:3d} "
            f"dead={record['n_deletions_below_1e-6']:3d} "
            f"sick={record['n_deletions_below_half_wild_type']:3d} "
            f"({record['single_gene_deletion_seconds']}s)",
            flush=True,
        )

    start = time.time()
    baseline, reference = succinate_baseline(model, bounds_for(rows, BASELINE_MEDIUM))
    baseline_seconds = round(time.time() - start, 1)
    with open(
        osp.join(RESULTS, "succinate_fba_baseline_052.csv"),
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(baseline[0]))
        writer.writeheader()
        writer.writerows(baseline)
    maxima = np.asarray(
        [row["max_succinate_secretion_at_90pct_growth"] for row in baseline]
    )
    viable = [
        row
        for row in baseline
        if row["growth_fraction_of_wild_type"] >= VIABLE_GROWTH_FRACTION
    ]
    best = sorted(viable, key=lambda r: -r["max_succinate_secretion_at_90pct_growth"])[
        :15
    ]

    payload = {
        "generated_by": "experiments/052-ecoli-multitask-cgt/scripts/media_exchange_052.py",
        "gem": {
            "model_id": "iML1515",
            "sha256": gem.manifest().files[0].sha256,
            "objective": objective,
            "solver": "glpk",
            "n_genes": len(model.genes),
            "n_reactions": len(model.reactions),
            "n_exchanges": len(model.exchanges),
            "shipped_medium": dict(model.medium),
            "required_exchanges_measured": sorted(required),
        },
        "assumptions": ASSUMPTION,
        "environments": [environment.model_dump() for environment in environments],
        "media": results,
        "succinate_fba_baseline": {
            "medium": BASELINE_MEDIUM,
            "method": "per single-gene deletion: maximize biomass, hold biomass at "
            f"{BASELINE_GROWTH_FRACTION:g} of that optimum, then maximize EX_succ_e",
            "n_genes": len(baseline),
            "seconds": baseline_seconds,
            **reference,
            "n_genes_with_positive_succinate": int((maxima > 1e-6).sum()),
            "max_over_genes": float(maxima.max()),
            "median_over_genes": float(np.median(maxima)),
            "viability_threshold_fraction_of_wild_type_growth": VIABLE_GROWTH_FRACTION,
            "n_viable_genes": len(viable),
            "n_viable_genes_above_wild_type_succinate": int(
                sum(
                    1
                    for row in viable
                    if row["max_succinate_secretion_at_90pct_growth"]
                    > reference["wild_type_max_succinate_at_90pct_growth"] + 1e-6
                )
            ),
            "top_viable_genes": best,
            "file": "experiments/052-ecoli-multitask-cgt/results/"
            "succinate_fba_baseline_052.csv",
        },
    }
    with open(osp.join(RESULTS, "media_fba_052.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1)

    figure(results)
    media_table(environments)
    exchange_table(rows, results)
    print(
        f"succinate baseline: {len(baseline)} genes in {baseline_seconds}s, "
        f"max {maxima.max():.3f} mmol/gDW/h, "
        f"{int((maxima > 1e-6).sum())} genes above zero"
    )


if __name__ == "__main__":
    main()
