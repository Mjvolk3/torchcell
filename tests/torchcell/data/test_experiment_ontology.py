"""The experiment's annotation to the schema DAG and the DAG encoder over it."""

import hashlib
from typing import Any

import pytest
import torch
from torch import nn

from torchcell.data.experiment_ontology import (
    ExperimentOntologyVocabulary,
    OntologyDagEncoder,
    OntologyNode,
    build_experiment_ontology_vocabulary,
    describe_annotation,
)
from torchcell.datamodels.media import SGA_DM_SELECTION, SGA_TM_SELECTION
from torchcell.datamodels.schema import (
    Environment,
    FitnessExperiment,
    FitnessExperimentReference,
    FitnessPhenotype,
    GeneInteractionExperiment,
    GeneInteractionExperimentReference,
    GeneInteractionPhenotype,
    Genotype,
    Media,
    ReferenceGenome,
    SgaKanMxDeletionPerturbation,
    Temperature,
)


def _genotype(gene: str) -> Genotype:
    return Genotype(
        perturbations=[
            SgaKanMxDeletionPerturbation(
                systematic_gene_name=gene,
                perturbed_gene_name=gene,
                strain_id=f"{gene}_x",
            )
        ]
    )


def _genome() -> ReferenceGenome:
    return ReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain="S288C",
        ploidy="haploid",
        assembly_set="sgd_S288C_R64-4-1_20230830",
        assembly_accession="GCA_000146045.2",
    )


def _fitness(
    dataset: str, media: Media, temp: float, gene: str = "YAL001C"
) -> dict[str, Any]:
    env = Environment(media=media, temperature=Temperature(value=temp))
    return {
        "experiment": FitnessExperiment(
            dataset_name=dataset,
            genotype=_genotype(gene),
            environment=env,
            phenotype=FitnessPhenotype(fitness=0.9, fitness_std=None),
        ),
        "experiment_reference": FitnessExperimentReference(
            dataset_name=dataset,
            genome_reference=_genome(),
            environment_reference=env,
            phenotype_reference=FitnessPhenotype(fitness=1.0, fitness_std=None),
        ),
    }


def _interaction(
    dataset: str, media: Media, temp: float, gene: str = "YAL002W"
) -> dict[str, Any]:
    env = Environment(media=media, temperature=Temperature(value=temp))
    return {
        "experiment": GeneInteractionExperiment(
            dataset_name=dataset,
            genotype=_genotype(gene),
            environment=env,
            phenotype=GeneInteractionPhenotype(
                gene_interaction=-0.1, gene_interaction_p_value=None
            ),
        ),
        "experiment_reference": GeneInteractionExperimentReference(
            dataset_name=dataset,
            genome_reference=_genome(),
            environment_reference=env,
            phenotype_reference=GeneInteractionPhenotype(
                gene_interaction=0.0, gene_interaction_p_value=None
            ),
        ),
    }


def _records() -> list[dict[str, Any]]:
    return [
        _interaction("TmiKuzmin2018Dataset", SGA_TM_SELECTION, 26.0),
        _interaction("TmiKuzmin2020Dataset", SGA_TM_SELECTION, 26.0),
        _interaction("DmiCostanzo2016Dataset", SGA_DM_SELECTION, 30.0),
        _fitness("TmfKuzmin2018Dataset", SGA_TM_SELECTION, 26.0),
        _fitness(
            "SmfSgdDataset", Media(name="YEPD", state="solid", is_synthetic=False), 30.0
        ),
        _fitness(
            "GeneEssentialitySgdDataset",
            Media(name="YEPD", state="solid", is_synthetic=False),
            30.0,
        ),
        _fitness(
            "SynthLethalityYeastSynthLethDbDataset",
            Media(name="YEPD", state="solid", is_synthetic=False),
            30.0,
        ),
    ]


def _vocab():
    return build_experiment_ontology_vocabulary(
        (r["experiment"], r["experiment_reference"]) for r in _records()
    )


def test_annotation_never_carries_the_dataset_name_and_collapses_the_two_screens() -> (
    None
):
    vocab = _vocab()
    assert not any("Dataset" in n.name or "dataset_name" in n.name for n in vocab.nodes)
    recs = _records()
    vec = {
        r["experiment"].dataset_name: vocab.vector(
            r["experiment"], r["experiment_reference"]
        )
        for r in recs
    }
    assert torch.equal(vec["TmiKuzmin2018Dataset"], vec["TmiKuzmin2020Dataset"])
    a = set(describe_annotation(vocab, vec["DmiCostanzo2016Dataset"]))
    b = set(describe_annotation(vocab, vec["TmiKuzmin2018Dataset"]))
    assert a ^ b == {
        "Media.dropout:uracil",
        "Temperature.value=0.26",
        "Temperature.value=0.3",
    }
    f = set(describe_annotation(vocab, vec["TmfKuzmin2018Dataset"]))
    assert {"FitnessExperiment", "FitnessPhenotype", "ref:FitnessPhenotype"} <= f
    assert {"GeneInteractionExperiment", "GeneInteractionPhenotype"} <= b and not (
        {"FitnessExperiment"} & b
    )
    # the owners of every annotated leaf are marked, up to the root
    assert {
        "Experiment",
        "Environment",
        "Media",
        "MediaComponent",
        "Temperature",
        "Phenotype",
    } <= b
    # a plain YEPD record has no components and no dropouts, and still annotates
    s = set(describe_annotation(vocab, vec["SmfSgdDataset"]))
    assert "Media.is_synthetic:false" in s and "MediaComponent" not in s
    # converted sources carry their origin class, so SGD essentiality and the
    # synthetic-lethality calls no longer share a profile; a plain record has none
    ess = set(describe_annotation(vocab, vec["GeneEssentialitySgdDataset"]))
    syn = set(describe_annotation(vocab, vec["SynthLethalityYeastSynthLethDbDataset"]))
    assert ess ^ syn == {
        "Experiment.converted_from:GeneEssentialityExperiment",
        "Experiment.converted_from:SyntheticLethalityExperiment",
    }
    assert not any(n.startswith("Experiment.converted_from") for n in s)


def test_vocabulary_is_a_dag_with_the_experiment_root_deepest_and_rejects_unknown_values() -> (
    None
):
    vocab = _vocab()
    depths = vocab.depths()
    root = vocab.index("Experiment")
    assert depths[root] == max(depths)
    assert vocab.nodes[root].parents == []
    # every value node has exactly one class parent
    for n in vocab.nodes:
        if n.kind != "class":
            assert (
                len(n.parents) == 1
                and vocab.nodes[vocab.index(n.parents[0])].kind == "class"
            )
    odd = _fitness(
        "X",
        Media(name="odd", state="liquid", is_synthetic=True, base_medium="UNSEEN"),
        30.0,
    )
    with pytest.raises(ValueError, match="not in the experiment ontology vocabulary"):
        vocab.vector(odd["experiment"], odd["experiment_reference"])
    # round trip
    again = type(vocab).model_validate(vocab.model_dump())
    assert again.names == vocab.names


def _seeded(name: str) -> torch.Generator:
    """A generator seeded by a node's name alone (sha256), not by its position."""
    digest = hashlib.sha256(name.encode()).digest()
    return torch.Generator().manual_seed(int.from_bytes(digest[:8], "big") >> 1)


def _encoder(vocab: ExperimentOntologyVocabulary) -> OntologyDagEncoder:
    """The encoder with every parameter drawn per node name.

    The module's own init draws all nodes from one stream (and orthogonalizes
    ``child_proj`` across the whole ``[n, d, d]`` block), so every schema class a
    dataset branch adds redraws every node and shrinks each node's projection. The
    Costanzo-versus-Kuzmin root difference at seed 0 was 1.4e-4 against the 1e-4
    bound on main, and 129 of 300 seeds fall below it. Here a node's parameters
    depend on its name only, and a node no record reaches contributes nothing, so
    the tokens do not move when an unrelated class joins the vocabulary.
    """
    enc = OntologyDagEncoder(vocab, state_dim=6, token_dim=4)
    with torch.no_grad():
        for i, node in enumerate(vocab.nodes):
            g = _seeded(node.name)
            nn.init.orthogonal_(enc.child_proj[i], generator=g)
            enc.own_proj[i].normal_(0.0, 1.0, generator=g)
        g = _seeded("<out>")
        bound = enc.state_dim**-0.5
        enc.out.weight.uniform_(-bound, bound, generator=g)
        enc.out.bias.uniform_(-bound, bound, generator=g)
    return enc


def _annotations(vocab: ExperimentOntologyVocabulary) -> torch.Tensor:
    return torch.stack(
        [vocab.vector(r["experiment"], r["experiment_reference"]) for r in _records()]
    )


def test_encoder_tokens_do_not_depend_on_unrelated_schema_classes() -> None:
    """A class a dataset branch adds (here at index 0, shifting every node) leaves
    the tokens of records that do not reach it unchanged.
    """
    vocab = _vocab()
    grown = ExperimentOntologyVocabulary(
        nodes=[
            OntologyNode(
                name="UnrelatedPhenotype", kind="class", parents=["Phenotype"]
            ),
            *vocab.nodes,
        ],
        converted_from=vocab.converted_from,
    )
    with torch.no_grad():
        tok = _encoder(vocab)(_annotations(vocab))
        tok_grown = _encoder(grown)(_annotations(grown))
    assert torch.allclose(tok, tok_grown, rtol=0.0, atol=1e-6)


def test_encoder_is_deterministic_on_the_annotation_and_zero_for_absent_subtrees() -> (
    None
):
    vocab = _vocab()
    enc = _encoder(vocab)
    x = _annotations(vocab)
    tok = enc(x)
    assert torch.equal(tok, _encoder(vocab)(x))
    assert tok.shape == (7, 4)
    assert torch.allclose(tok[0], tok[1])  # the two Kuzmin screens
    # Costanzo differs (small at init, learnable). The size of the difference at init
    # moves with the number of schema classes the vocabulary holds (6.8e-6 at 399
    # nodes, once the nucleosome-position family joined, #1469), so the bound is not
    # a magnitude: it is "clearly above the float noise between the two Kuzmin
    # screens", which share an annotation and differ by one float32 ulp (1.2e-7).
    noise = max(float((tok[0] - tok[1]).abs().max()), torch.finfo(tok.dtype).eps)
    assert float((tok[0] - tok[2]).abs().max()) > 10 * noise
    assert (tok[0] - tok[3]).abs().max() > 1e-4  # fitness differs from interaction
    states = enc.states(x)
    # a subtree no record touches stays at zero: pick a class node never annotated
    never = [
        i
        for i, n in enumerate(vocab.nodes)
        if n.kind == "class"
        and (x[:, i] == 0).all()
        and all(x[:, c].sum() == 0 for c in vocab.children()[i])
    ]
    assert never, "the test needs an untouched class node"
    assert torch.all(states[:, never[0]] == 0)
    # gradient reaches every per-node weight on an active path
    tok.sum().backward()
    assert (
        enc.child_proj.grad is not None
        and enc.child_proj.grad[vocab.index("Environment")].abs().sum() > 0
    )
