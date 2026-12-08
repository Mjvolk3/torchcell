# tests/torchcell/adapters/_decourty2021_adapter_cases.py
# [[tests.torchcell.adapters._decourty2021_adapter_cases]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/_decourty2021_adapter_cases.py
"""Records and graph checks shared by the two Decourty 2021 adapter tests.

Both stores hold one ``GeneInteractionExperiment`` per numeric (target mutant, query
screen) cell: two gene perturbations (query, target), the haploid selection culture
with its drugs as environment perturbations, no temperature, and a ``gene interaction
phenotype`` at graph level ``edge``. The records are assembled from the loader's own
``query_perturbation`` / ``target_perturbation`` / ``selection_environment``, so an
adapter is exercised on the perturbation leaves the stores hold.
"""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace
from typing import Any

from tests.torchcell.adapters._adapter_init_harness import Shape
from tests.torchcell.adapters._sga_adapter_harness import make_dataset
from torchcell.datamodels import schema as s
from torchcell.datasets.scerevisiae import decourty2021 as d

SHAPE = Shape("gene interaction phenotype", env_perturbation=True)
PUBLICATION = s.Publication(
    pubmed_id=d.PMID,
    pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{d.PMID}/",
    doi=d.DOI,
    doi_url=f"https://doi.org/{d.DOI}",
)


def query(orf: str, gene: str, mutant_type: str) -> d.QueryScreen:
    return d.QueryScreen(
        header=f"{orf}_{gene}_{mutant_type}",
        orf=orf,
        gene=gene,
        mutant_type=mutant_type,
        n_replicate_screens=2,
    )


def experiment(
    name: str, query: d.QueryScreen, target: tuple[str, str, str], value: float
) -> s.GeneInteractionExperiment:
    """One record exactly as ``process()`` assembles it."""
    return s.GeneInteractionExperiment(
        dataset_name=name,
        genotype=s.Genotype(
            perturbations=[d.query_perturbation(query), d.target_perturbation(*target)]
        ),
        environment=d.selection_environment(query.mutant_type),
        phenotype=s.GeneInteractionPhenotype(
            gene_interaction=value,
            graph_level="edge",
            screen_id=query.header,
            n_samples=d.N_SCREENS.value,
            sample_unit=s.SampleUnit.screen,
            provenance_gaps=d.PHENOTYPE_GAPS,
        ),
    )


def graph(
    adapter_cls: Any, name: str, experiments: list[s.GeneInteractionExperiment]
) -> tuple[list[Any], list[Any]]:
    reference = d._Decourty2021Dataset._reference(
        SimpleNamespace(name=name),  # type: ignore[arg-type]  # only .name is read
        experiments[0].environment,
    )
    dataset = make_dataset(
        name,
        experiments,
        reference,
        PUBLICATION,
        s.GeneInteractionExperiment,
        s.GeneInteractionExperimentReference,
    )
    adapter = adapter_cls(
        dataset=dataset,
        process_workers=1,
        io_workers=1,
        chunk_size=2,
        loader_batch_size=2,
    )
    return list(adapter.get_nodes()), list(adapter.get_edges())


def props(nodes: list[Any], label: str) -> list[dict[str, Any]]:
    return [n.get_properties() for n in nodes if n.get_label() == label]


def assert_deletion_screen_graph(adapter_cls: Any, name: str) -> None:
    """Two records of deletion-query screens (one ORF query, one snoRNA query) sharing
    the two-drug selection culture: every released name is on a perturbation node, the
    score and its screen label are on the phenotype node, the two drugs are environment
    perturbation nodes, no temperature node exists (the paper states none) and no edge
    points at a node the adapter did not emit.
    """
    experiments = [
        experiment(
            name, query("YMR184W", "ADD37", "DEL"), ("YAL001C", "TFC3", "DAMP"), -1.5
        ),
        experiment(name, query("snR3", "snR3", "DEL"), ("YAL002W", "VPS8", "DEL"), 0.5),
    ]
    nodes, edges = graph(adapter_cls, name, experiments)
    labels = Counter(n.get_label() for n in nodes)
    assert labels["experiment"] == 2
    assert labels["genotype"] == 2
    assert labels["perturbation"] == 4
    assert labels["gene interaction phenotype"] == 3
    assert labels["temperature"] == 0
    assert labels["dataset"] == 1
    assert {
        (p["systematic_gene_name"], p["perturbed_gene_name"])
        for p in props(nodes, "perturbation")
    } == {
        ("YMR184W", "ADD37"),
        ("YAL001C", "TFC3"),
        ("snR3", "snR3"),
        ("YAL002W", "VPS8"),
    }
    phenotypes = props(nodes, "gene interaction phenotype")
    assert sorted(
        (p["gene_interaction"], p["screen_id"], p["graph_level"])
        for p in phenotypes[:2]
    ) == [(-1.5, "YMR184W_ADD37_DEL", "edge"), (0.5, "snR3_snR3_DEL", "edge")]
    assert {(p["n_samples"], p["sample_unit"]) for p in phenotypes[:2]} == {
        (2, "screen")
    }
    assert (phenotypes[2]["gene_interaction"], phenotypes[2]["graph_level"]) == (
        0.0,
        "edge",
    )
    drugs = props(nodes, "environment perturbation")
    assert {
        (p["compound_name"], p["concentration_value"], p["concentration_unit"])
        for p in drugs
    } == {("G418", 0.2, "g/L"), ("nourseothricin", None, None)}
    ids = {n.get_id() for n in nodes}
    assert [
        e.get_label()
        for e in edges
        if e.get_source_id() not in ids or e.get_target_id() not in ids
    ] == []
    edge_labels = Counter(e.get_label() for e in edges)
    assert edge_labels["perturbation member of"] == 4
    assert edge_labels["phenotype member of"] == 3
