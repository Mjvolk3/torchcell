"""Every dataset in the adapter map must be fully representable in the graph.

BioCypher silently drops a whole node class when the adapter emits a label (or a
property) the schema config does not declare, so an adapter conf that enables a
phenotype method without a matching schema-config entry produces a graph with that
dataset's phenotypes missing and no error. This test closes that gap for every mapped
dataset, and also checks that every conf method name exists in ``CellAdapter``'s
method table and that every experiment type in the schema's registry that a mapped
dataset produces has a phenotype node class.

Also here, because both are properties of the conf enable-lists read as a whole:
``MULTI_CLASS_MODULE_CONFS``, the literal class-to-conf table of the ten adapter modules
that serve more than one dataset class (issue #743), and the dangling-edge rule that
replaced the environment-perturbation exclusivity rule once the two node lanes became a
partition (issue #756).
"""

import inspect
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml

import torchcell
from torchcell.knowledge_graphs.dataset_adapter_map import (
    build_adapter_map,
    dataset_adapter_map,
)
from torchcell.knowledge_graphs.kg_manifest import (
    CELL_ADAPTER_RELPATH,
    SCHEMA_CONFIG_RELPATH,
    GraphSchemaEntry,
    cell_adapter_surface,
    dataset_adapter_files,
    dataset_conf_methods,
    graph_schema_from_yaml,
)

REPO_ROOT = Path(torchcell.__file__).resolve().parent.parent


def _graph_schema() -> dict[str, GraphSchemaEntry]:
    return graph_schema_from_yaml(
        (REPO_ROOT / SCHEMA_CONFIG_RELPATH).read_text(encoding="utf-8")
    )


def test_every_conf_method_exists_in_cell_adapter() -> None:
    _, table = cell_adapter_surface(
        (REPO_ROOT / CELL_ADAPTER_RELPATH).read_text(encoding="utf-8")
    )
    missing: dict[str, list[str]] = {}
    for dataset_class in dataset_adapter_map:
        names = [
            n for n in dataset_conf_methods(dataset_class, REPO_ROOT) if n not in table
        ]
        if names:
            missing[dataset_class.__name__] = names
    assert missing == {}


def test_every_enabled_phenotype_method_is_declared_in_graph_schema() -> None:
    schema = _graph_schema()
    undeclared: dict[str, list[str]] = {}
    for dataset_class in dataset_adapter_map:
        labels = [
            n[: -len(" (chunked)")]
            for n in dataset_conf_methods(dataset_class, REPO_ROOT)
            if n.endswith("phenotype (chunked)")
        ]
        bad = [label for label in labels if label not in schema]
        if bad:
            undeclared[dataset_class.__name__] = bad
    assert undeclared == {}


def test_every_declared_phenotype_is_a_phenotype_member_of_source() -> None:
    schema = _graph_schema()
    sources = set(schema["phenotype member of"].source)
    phenotypes = {
        name
        for name, e in schema.items()
        if e.kind == "node" and name.endswith("phenotype")
    }
    assert phenotypes <= sources, sorted(phenotypes - sources)


def test_every_node_method_property_is_declared() -> None:
    """Node properties an adapter method emits must all be declared in the schema.

    Read from the adapter conf enable-lists + the schema config only (no LMDB): the
    schema property sets are compared against the properties each node method emits,
    which are listed here as the contract for the phenotype methods added for the
    pseudobulk-expression and environment-perturbation families.
    """
    schema = _graph_schema()
    emitted = {
        "pseudobulk expression phenotype": {
            "graph_level",
            "label_name",
            "label_statistic_name",
            "expression_log2_ratio",
            "dispersion",
            "n_cells",
            "measurement_type",
        },
        "environment perturbation": {
            "perturbation_type",
            "description",
            "factor",
            "compound_name",
            "inchikey",
            "concentration_value",
            "concentration_unit",
        },
        "phage perturbation": {
            "perturbation_type",
            "description",
            "phage_name",
            "ncbi_taxid",
            "genome_accession",
            "multiplicity_of_infection",
            "titer_pfu_per_ml",
        },
    }
    for label, properties in emitted.items():
        assert set(schema[label].properties) == properties, label


def test_adapter_confs_are_well_formed_yaml() -> None:
    conf_dir = REPO_ROOT / "torchcell/adapters/conf"
    for path in sorted(conf_dir.glob("*_adapter.yaml")):
        conf = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert set(conf["cell_adapter"]) == {"node_methods", "edge_methods"}, path.name


def test_no_conf_names_a_retired_lane() -> None:
    """The host-keyed lanes are gone (ontology unification G, 2026-10-15).

    ``bacterial perturbation (chunked)``, ``bacterial sequence variant perturbation
    (chunked)``, ``phage perturbation (chunked)`` and ``phage perturbation reference``
    are registered on no adapter, so a conf naming one would enable nothing and its
    records' perturbations would get an edge and no node.
    """
    retired = {
        "bacterial perturbation (chunked)",
        "bacterial sequence variant perturbation (chunked)",
        "phage perturbation (chunked)",
        "phage perturbation reference",
    }
    naming = sorted(
        dataset_class.__name__
        for dataset_class in dataset_adapter_map
        if retired & set(dataset_conf_methods(dataset_class, REPO_ROOT))
    )
    assert naming == []


def test_an_environment_perturbation_edge_has_a_node_lane_to_address() -> None:
    """The one environment-axis method serves every leaf, phages included.

    ``environment perturbation member of`` is emitted for EVERY perturbation of the
    environment, so a conf enabling the edge must enable the node lane, or that edge
    addresses a node the graph does not contain (the lane itself cannot leave a leaf
    out: it chooses the label by leaf, driven on a record in
    ``tests/torchcell/adapters/test_environment_node_identity.py``).
    """
    edge_methods = {
        "environment perturbation to environment (chunked)",
        "environment perturbation to environment reference",
    }
    node_methods = {
        "environment perturbation (chunked)",
        "environment perturbation reference",
    }
    dangling = sorted(
        dataset_class.__name__
        for dataset_class in dataset_adapter_map
        if (enabled := set(dataset_conf_methods(dataset_class, REPO_ROOT)))
        & edge_methods
        and not enabled & node_methods
    )
    assert dangling == []


class _ConfOpened(Exception):
    """Raised by the recording ``open`` to stop an adapter right after it names its conf."""


def test_every_mapped_dataset_fingerprints_the_conf_its_adapter_loads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #743: the gate's conf for a dataset is the file its adapter OPENS.

    Public and private maps together, since ``dataset_adapter_files`` resolves both.

    Each adapter is constructed with ``None`` for every required argument and the
    builtin ``open`` shadowed in its module, so construction stops at the first file it
    opens, which is its conf (every adapter opens the conf before touching the dataset).
    That runtime path is compared with what ``dataset_adapter_files`` resolves from the
    class source. Nine modules serve several dataset classes each, so a module-level
    resolution fails here for every class after the first.
    """
    resolved: dict[str, str] = {}
    opened: dict[str, str] = {}
    every_map = build_adapter_map(include_private=True)
    for dataset_class, adapter_class in every_map.items():
        _, conf_rel = dataset_adapter_files(dataset_class, REPO_ROOT)
        resolved[dataset_class.__name__] = Path(conf_rel).name
        module = sys.modules[adapter_class.__module__]

        def record(path: str, *args: object, **kwargs: object) -> None:
            raise _ConfOpened(path)

        monkeypatch.setattr(module, "open", record, raising=False)
        required = [
            name
            for name, p in inspect.signature(adapter_class).parameters.items()
            if p.default is inspect.Parameter.empty
        ]
        with pytest.raises(_ConfOpened) as caught:
            adapter_class(**dict.fromkeys(required))
        opened[dataset_class.__name__] = Path(str(caught.value)).name
    assert len(opened) == len(every_map)
    assert resolved == opened


#: The ten adapter modules that serve more than one dataset class, and the conf each
#: class binds (issue #743). Pinned as a literal table rather than derived, because the
#: defect was a resolution that silently handed every class the module's FIRST conf: a
#: derived expectation would have agreed with it. Measured 2026-10-09 by
#: ``dataset_adapter_files`` over ``build_adapter_map(include_private=True)``; the first
#: conf of each module (the one the old regex returned) is the alphabetically first value
#: here only for Hillenmeyer and Lopez, so this table is also the record of which classes
#: were mis-attributed.
MULTI_CLASS_MODULE_CONFS: dict[str, dict[str, str]] = {
    # Aulakh 2025: Table S15's two stored columns, two stores, one module.
    "aulakh2025_adapter.py": {
        "EnvMetalDepletionEffectAulakh2025Dataset": (
            "env_metal_depletion_effect_aulakh2025_adapter.yaml"
        ),
        "EnvMetalDepletionFitnessAulakh2025Dataset": (
            "env_metal_depletion_fitness_aulakh2025_adapter.yaml"
        ),
    },
    "costanzo2016_adapter.py": {
        "DmfCostanzo2016Dataset": "dmf_costanzo2016_adapter.yaml",
        "DmiCostanzo2016Dataset": "dmi_costanzo2016_adapter.yaml",
        "SmfCostanzo2016Dataset": "smf_costanzo2016_adapter.yaml",
    },
    # De Chiara 2022 (added after the 2026-10-09 measurement): three stores, one module.
    "dechiara2022_adapter.py": {
        "CellYieldDeChiara2022Dataset": "cell_yield_dechiara2022_adapter.yaml",
        "DoublingTimeDeChiara2022Dataset": "doubling_time_dechiara2022_adapter.yaml",
        "LifeCycleDeChiara2022Dataset": "life_cycle_dechiara2022_adapter.yaml",
    },
    # Guo 2018 (added 2026-11-30): three guide+donor libraries, one module.
    "guo2018_adapter.py": {
        "CrisprOrfSmorfDeletionGuo2018Dataset": "crispr_orf_smorf_guo2018_adapter.yaml",
        "CrisprSgs1SubstitutionGuo2018Dataset": (
            "crispr_sgs1_substitution_guo2018_adapter.yaml"
        ),
        "CrisprSgs1TilingGuo2018Dataset": "crispr_sgs1_tiling_guo2018_adapter.yaml",
    },
    # Added with the Deutschbauer 2005 loaders (one module, strain and tag fitness).
    "deutschbauer2005_adapter.py": {
        "FitnessDeutschbauer2005Dataset": "fitness_deutschbauer2005_adapter.yaml",
        "TagFitnessDeutschbauer2005Dataset": (
            "tag_fitness_deutschbauer2005_adapter.yaml"
        ),
    },
    "hillenmeyer2008_adapter.py": {
        "HetHillenmeyer2008Dataset": "het_hillenmeyer2008_adapter.yaml",
        "HomHillenmeyer2008Dataset": "hom_hillenmeyer2008_adapter.yaml",
    },
    # Kaplan 2009 (#1630): the occupancy tracks and the replicate tables, one module.
    "kaplan2009_adapter.py": {
        "MnaseMappedFragmentKaplan2009Dataset": (
            "mnase_mapped_fragment_kaplan2009_adapter.yaml"
        ),
        "MnaseNucleosomeOccupancyKaplan2009Dataset": (
            "mnase_nucleosome_occupancy_kaplan2009_adapter.yaml"
        ),
    },
    "kofoed2015_adapter.py": {
        "BarcodeIntensityKofoed2015Dataset": (
            "barcode_intensity_kofoed2015_adapter.yaml"
        ),
        "PBodyKofoed2015Dataset": "pbody_kofoed2015_adapter.yaml",
    },
    "kuzmin2018_adapter.py": {
        "DmfKuzmin2018Dataset": "dmf_kuzmin2018_adapter.yaml",
        "DmiKuzmin2018Dataset": "dmi_kuzmin2018_adapter.yaml",
        "SmfKuzmin2018Dataset": "smf_kuzmin2018_adapter.yaml",
        "TmfKuzmin2018Dataset": "tmf_kuzmin2018_adapter.yaml",
        "TmiKuzmin2018Dataset": "tmi_kuzmin2018_adapter.yaml",
    },
    "kuzmin2020_adapter.py": {
        "DmfKuzmin2020Dataset": "dmf_kuzmin2020_adapter.yaml",
        "DmiKuzmin2020Dataset": "dmi_kuzmin2020_adapter.yaml",
        "SmfKuzmin2020Dataset": "smf_kuzmin2020_adapter.yaml",
        "TmfKuzmin2020Dataset": "tmf_kuzmin2020_adapter.yaml",
        "TmiKuzmin2020Dataset": "tmi_kuzmin2020_adapter.yaml",
    },
    # Added 2026-10-11 with the Muenzner 2024 loaders (one module, two adapters).
    "muenzner2024_adapter.py": {
        "ProteinTurnoverMuenzner2024Dataset": (
            "protein_turnover_muenzner2024_adapter.yaml"
        ),
        "ProteomeMuenzner2024Dataset": "proteome_muenzner2024_adapter.yaml",
        # 2026-11-24 (#1176): the SI Table 13 time course, one record per culture.
        "ProteomeTimecourseMuenzner2024Dataset": (
            "proteome_timecourse_muenzner2024_adapter.yaml"
        ),
    },
    "martinperez2017_adapter.py": {
        "ProteinTurnoverMartinPerez2017Dataset": (
            "protein_turnover_martinperez2017_adapter.yaml"
        ),
        "ProteomeMartinPerez2017Dataset": "proteome_martinperez2017_adapter.yaml",
        "ProteomeTimecourseMartinPerez2017Dataset": (
            "proteome_timecourse_martinperez2017_adapter.yaml"
        ),
    },
    # 2026-11-30: the Mukherjee 2021 CRISPRi x acetic acid stores (one module, seven
    # adapters: four Scan-o-matic quantities and three Bioscreen validation ones).
    "mukherjee2021_adapter.py": {
        "BioscreenGenerationTimeMukherjee2021Dataset": (
            "bioscreen_generation_time_mukherjee2021_adapter.yaml"
        ),
        "BioscreenLagTimeMukherjee2021Dataset": (
            "bioscreen_lag_time_mukherjee2021_adapter.yaml"
        ),
        "BioscreenYieldMukherjee2021Dataset": "bioscreen_yield_mukherjee2021_adapter.yaml",
        "CellYieldMukherjee2021Dataset": "cell_yield_mukherjee2021_adapter.yaml",
        "GenerationTimeMukherjee2021Dataset": (
            "generation_time_mukherjee2021_adapter.yaml"
        ),
        "LscCellYieldMukherjee2021Dataset": (
            "lsc_cell_yield_mukherjee2021_adapter.yaml"
        ),
        "LscGenerationTimeMukherjee2021Dataset": (
            "lsc_generation_time_mukherjee2021_adapter.yaml"
        ),
    },
    "lopez2024_adapter.py": {
        "IsobutanolScreenLopez2024Dataset": (
            "isobutanol_screen_lopez2024_adapter.yaml"
        ),
        "IsobutanolValidatedLopez2024Dataset": (
            "isobutanol_validated_lopez2024_adapter.yaml"
        ),
    },
    "sameith2015_adapter.py": {
        "DmMicroarraySameith2015Dataset": "dm_microarray_sameith2015_adapter.yaml",
        "SmMicroarraySameith2015Dataset": "sm_microarray_sameith2015_adapter.yaml",
    },
    "sharifpoor2012_adapter.py": {
        "DmiSharifpoor2012Dataset": "dmi_sharifpoor2012_adapter.yaml",
        "SdlSharifpoor2012Dataset": "sdl_sharifpoor2012_adapter.yaml",
        "SdlSpotAssaySharifpoor2012Dataset": (
            "sdl_spot_assay_sharifpoor2012_adapter.yaml"
        ),
        "SynthRescueSharifpoor2012Dataset": (
            "synth_rescue_sharifpoor2012_adapter.yaml"
        ),
    },
    "synth_leth_db_adapter.py": {
        "SynthLethalityYeastSynthLethDbDataset": (
            "synth_lethality_yeast_synth_leth_db_adapter.yaml"
        ),
        "SynthRescueYeastSynthLethDbDataset": (
            "synth_rescue_yeast_synth_leth_db_adapter.yaml"
        ),
    },
    "tengolics2024_adapter.py": {
        "AminoAcidTengolics2024Dataset": "amino_acid_tengolics2024_adapter.yaml",
        "TcaMetaboliteTengolics2024Dataset": (
            "tca_metabolite_tengolics2024_adapter.yaml"
        ),
        "UntargetedMetabolomeTengolics2024Dataset": (
            "untargeted_metabolome_tengolics2024_adapter.yaml"
        ),
    },
    "zelezniak2018_adapter.py": {
        "MetaboliteZelezniak2018Dataset": "metabolite_zelezniak2018_adapter.yaml",
        "ProteomeZelezniak2018Dataset": "proteome_zelezniak2018_adapter.yaml",
    },
}


def test_the_multi_class_modules_are_exactly_these_ten() -> None:
    """An eleventh multi-class module, or a class added to one of the nine, lands here.

    Both directions: every class the table names resolves to the files the table states,
    AND the classes that SHARE an adapter module are exactly the ones it names. So a new
    dataset class sharing an existing adapter module cannot be added without stating the
    conf it binds.
    """
    resolved = {
        dataset_class.__name__: dataset_adapter_files(dataset_class, REPO_ROOT)
        for dataset_class in build_adapter_map(include_private=True)
    }
    expected = {
        dataset_name: [
            f"torchcell/adapters/{module_name}",
            f"torchcell/adapters/conf/{conf_name}",
        ]
        for module_name, confs in MULTI_CLASS_MODULE_CONFS.items()
        for dataset_name, conf_name in confs.items()
    }
    assert {name: resolved[name] for name in expected} == expected
    per_module = Counter(files[0] for files in resolved.values())
    assert sorted(
        name for name, files in resolved.items() if per_module[files[0]] > 1
    ) == sorted(expected)


@pytest.mark.parametrize(
    ("module_name", "dataset_name", "conf_name"),
    [
        (module_name, dataset_name, conf_name)
        for module_name, confs in sorted(MULTI_CLASS_MODULE_CONFS.items())
        for dataset_name, conf_name in sorted(confs.items())
    ],
)
def test_a_multi_class_module_binds_each_class_to_its_own_conf(
    module_name: str, dataset_name: str, conf_name: str
) -> None:
    (dataset_class,) = [
        cls
        for cls in build_adapter_map(include_private=True)
        if cls.__name__ == dataset_name
    ]
    assert dataset_adapter_files(dataset_class, REPO_ROOT) == [
        f"torchcell/adapters/{module_name}",
        f"torchcell/adapters/conf/{conf_name}",
    ]
