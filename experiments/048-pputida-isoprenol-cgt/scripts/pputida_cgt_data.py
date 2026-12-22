# experiments/048-pputida-isoprenol-cgt/scripts/pputida_cgt_data.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.pputida_cgt_data]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/pputida_cgt_data
"""Assemble the P. putida isoprenol cell graph, the dataset, and the splits.

The bacterial counterpart of ``torchcell/scratch/load_batch_005.py``, which is
the canonical yeast assembly. The core objects are organism-blind and live in
``torchcell/``; everything that is specific to this campaign is here, which is
the split the owner asked for.

What goes into the cell graph:

===================  ======================================================
gene nodes           5,729 KT2440 loci from the pinned GCA_000007565.2
gene-gene edges      the six STRING v12.5 evidence channels, taxon 160488
reaction/metabolite  the isoprenol-augmented iJN1463, pinned by sha256
gene features        one-hot, random, Nucleotide Transformer, ESM2, ProtT5, GenSLM
phenotype            isoprenol titer, ug/mL, 1,561 served records
perturbation         the CRISPRi guides, 1 to 4 per strain, on PP_ tags
===================  ======================================================

The CRISPRi guides are the perturbation and the titer is the label, so the
record is exactly the shape the yeast module predicts from: an edit applied to a
reference cell that already carries its production pathway. The five pIY670
pathway genes are constant across every strain, so they are background rather
than signal, and the model never sees them as a gene token because they are not
KT2440 loci. ``Perturbation`` indexes a perturbed gene only when it is in the
cell graph, so they drop out of ``perturbation_indices`` without any filtering
here.

**THE RECORD UNIT IS THE CULTURE, from KG 5.0 on.** The served dataset holds
1,561 records, one per released culture, where KG 4.0 held 502 per-design means.
1,416 of them are campaign cultures over 465 (construct, DBTL cycle)
strain-cycles and 401 distinct constructs; the remaining 145 are Source Data
panel and induced cultures. The aggregator is therefore
:class:`CultureKeyedGenotypeAggregator`, which adds the released
``replicate_id`` to the genotype-and-reference key, so a sample is a culture and
the three replicates of one strain-cycle are three samples rather than their
mean.

**The DBTL cycle is JOINED, not inferred.** The cycle is the campaign's time axis
and the fidelity tier, and it is not a field on a served record.
:func:`campaign_table` joins it from the loader's own
``preprocess/pass_filter.csv``, which keys (construct, cycle,
``passed_crispri_filter``, ``n_targets``) by the released ``replicate_id`` that
the served phenotype carries. The join is proved rather than trusted: every one
of the 1,416 pass-filter rows must be matched exactly once, and the per-cycle
culture counts must equal :data:`EXPECTED_CYCLE_CULTURES`.

A replicate label is NOT unique on its own: 1,224 distinct labels cover the 1,416
cultures, because a construct screened in two cycles repeats its own
``<construct>-R<n>`` labels. For those 192 cultures the cycle is settled by the
record's own ``ExperimentReference``, whose control mean is read against the
loader's ``preprocess/cycle_controls.csv`` rather than against a number written
into this file. That reference join is itself checked on the 1,224 unambiguous
labels, where the label already names the cycle, so the disambiguation rests on a
measurement and not on an assumption.

A record is a campaign culture when its replicate label and its CRISPRi target
set match a pass-filter row. The 145 panel and induced cultures match none, and
they are kept in the table as ``is_campaign = False`` rather than dropped.

**The proteome co-head arm (``with_proteome=True``) is a SECOND store.** It reads
``queries/isoprenol_titer_proteome_048.cql``, which admits the campaign proteome
beside the titer, and groups the titer record and the proteome record of ONE
culture into one sample with :class:`CultureJoinAggregator`. With the flag off
nothing below changes: the query, the dataset root, the aggregator, the graph
processor and the asserted counts are the ones the titer-only arm has always had.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import os.path as osp
import random
from collections import Counter, defaultdict
from functools import lru_cache
from typing import Any

import lmdb
import pandas as pd
import torch
from dotenv import load_dotenv

from torchcell.data import Aggregator, CultureKeyedGenotypeAggregator, Neo4jCellDataset
from torchcell.data.graph_processor import Perturbation
from torchcell.datamodules import CellDataModule
from torchcell.datasets.bacteria_common import bacterial_genome
from torchcell.datasets.pputida.carruthers2025 import LOCUS_TAG_RE
from torchcell.graph.string_db import (
    STRING_SCORE_CHANNELS,
    StringTaxonMirror,
    build_string_gene_multigraph,
)
from torchcell.metabolism.bigg_gem import BiggGEM
from torchcell.sequence import GeneSet

load_dotenv()

log = logging.getLogger(__name__)

DATA_ROOT = os.environ["DATA_ROOT"]
EXPERIMENT_ROOT = os.environ["EXPERIMENT_ROOT"]

EXPERIMENT_DIR = osp.join(EXPERIMENT_ROOT, "048-pputida-isoprenol-cgt")
QUERY_PATH = osp.join(EXPERIMENT_DIR, "queries", "isoprenol_titer_048.cql")
PROTEOME_QUERY_PATH = osp.join(
    EXPERIMENT_DIR, "queries", "isoprenol_titer_proteome_048.cql"
)
RESULTS = osp.join(EXPERIMENT_DIR, "results")

KT2440_TAXON = 160488
STRING_RELEASE = "12.5"
DEFAULT_STRING_ROOT = "/bulk/torchcell-string"
DEFAULT_GEM_ROOT = osp.join(DATA_ROOT, "torchcell-gems")
ISOPRENOL_MODEL_ID = "pputida_isoprenol"

#: The phenotype label, as the served ``ProductTiterPhenotype`` names it.
TITER_LABEL = "titer"

#: The co-head's label, as the served ``ProteinAbundancePhenotype`` names it.
PROTEOME_LABEL = "protein_abundance"

#: The loader's build directory, whose ``preprocess/`` holds the cycle join.
LOADER_ROOT = osp.join(DATA_ROOT, "data/torchcell/isoprenol_titer_carruthers2025")

#: The campaign-proteome loader's build directory, whose ``preprocess/`` holds the
#: proteome side of the same cycle join.
PROTEOME_LOADER_ROOT = osp.join(
    DATA_ROOT, "data/torchcell/campaign_proteome_carruthers2025"
)

#: Cultures per DBTL cycle, asserted by :func:`campaign_table` against the join.
EXPECTED_CYCLE_CULTURES: dict[int, int] = {
    0: 375,
    1: 180,
    2: 177,
    3: 162,
    4: 171,
    5: 174,
    6: 177,
}

#: Strain-cycles (construct x cycle) per DBTL cycle.
EXPECTED_CYCLE_STRAIN_CYCLES: dict[int, int] = {
    0: 121,
    1: 57,
    2: 59,
    3: 54,
    4: 57,
    5: 58,
    6: 59,
}

EXPECTED_CAMPAIGN_CULTURES = 1416
EXPECTED_PANEL_CULTURES = 145
EXPECTED_DISTINCT_CONSTRUCTS = 401
EXPECTED_STRAIN_CYCLES = 465

#: Served records of ``CampaignProteomeCarruthers2025Dataset``, one per non-control
#: culture of the Dryad deposit.
EXPECTED_PROTEOME_CULTURES = 1407

#: Campaign cultures that carry BOTH a titer and a proteome. Measured on the two
#: loaders' own preprocess tables: all 1,407 proteome cultures pair, 9 of the 1,416
#: campaign cultures do not (DBTL1 R4 to R6 of PP_0814_PP_4192, PP_0814_PP_4862 and
#: PP_2137_PP_4189), and the 145 Source Data panel and induced cultures have no
#: proteome by construction.
EXPECTED_PAIRED_CULTURES = 1407

#: The FIXED proteome column count: proteins quantified in ALL 1,407 cultures.
EXPECTED_PROTEOME_COLUMNS = 1016

CRISPRI_PERTURBATION_TYPE = "crispr_interference"

#: The gene-feature names :func:`build_node_embeddings` serves, plus the
#: ``random_<size>`` family, whose size is read off the name. The ``_typed_absence``
#: suffix marks an encoder that appends the no-protein-or-CDS indicator dimension.
VALID_EMBEDDING_NAMES: tuple[str, ...] = (
    "one_hot",
    "codon_frequency",
    "nt_v2",
    "esm2",
    "prot_t5",
    "genslm",
    "nt_v2_50m_gene_body_12288",
    "nt_v2_500m_gene_body_12288",
    "esm2_t6_8M_UR50D_typed_absence",
    "esm2_t12_35M_UR50D_typed_absence",
    "esm2_t30_150M_UR50D_typed_absence",
    "esm2_t33_650M_UR50D_typed_absence",
    "prot_t5_xl_uniref50_typed_absence",
    "genslm_25M_patric_typed_absence",
    "genslm_250M_patric_typed_absence",
)

#: The short ladder name of each encoder, which is what a figure axis and the
#: trainer's ``--embeddings`` carry, and the variant it resolves to. The long name
#: still works and names the exact checkpoint; the short one is the ladder's rung.
EMBEDDING_ALIASES: dict[str, str] = {
    "nt_v2": "nt_v2_50m_gene_body_12288",
    "esm2": "esm2_t12_35M_UR50D_typed_absence",
    "prot_t5": "prot_t5_xl_uniref50_typed_absence",
    "genslm": "genslm_25M_patric_typed_absence",
    "codon_frequency": "cds_codon_frequency_typed_absence",
}


def pputida_genome() -> Any:
    """The pinned KT2440 genome, read-only."""
    return bacterial_genome("pputida", "KT2440")


def string_multigraph(
    gene_set: GeneSet,
    channels: tuple[str, ...] = STRING_SCORE_CHANNELS,
    string_root: str = DEFAULT_STRING_ROOT,
    release: str = STRING_RELEASE,
    above_score: int = 0,
) -> Any:
    """The STRING gene multigraph for KT2440.

    STRING protein ids for taxon 160488 are the ``PP_`` locus tags themselves,
    so no alias table is needed: measured over the v12.5 slice, all 1,324,300
    links have both ends in the genome's gene set and no STRING protein falls
    outside it.
    """
    mirror = StringTaxonMirror(root=string_root, taxon=KT2440_TAXON, release=release)
    return build_string_gene_multigraph(
        mirror, gene_set, channels=channels, above_score=above_score
    )


def metabolism_incidence(
    model_id: str = ISOPRENOL_MODEL_ID, gem_root: str = DEFAULT_GEM_ROOT
) -> dict[str, Any]:
    """The ``incidence_graphs`` argument for the metabolic module.

    ``induced_gene_set`` is deliberately not used. Restricting the model to the
    genome's gene set would drop every OR term whose genes are all outside it,
    and that is exactly the heterologous route: ``APP`` (the pIY670 acid
    phosphatase that releases isoprenol) is gated by ``aphA``, which is not a
    KT2440 locus. Dropping it would remove the product's own reaction from the
    graph. The genes a GEM names but the cell graph does not carry are mapped to
    -1 and left out of the gene-to-reaction edges downstream, which keeps the
    reaction node and drops only the edge.
    """
    gem = BiggGEM(model_id, gem_root=gem_root)
    return {"metabolism_bipartite": gem.bipartite_graph}


def build_node_embeddings(
    genome: Any, names: tuple[str, ...], data_root: str = DATA_ROOT
) -> dict[str, Any]:
    """The gene feature datasets, by name.

    One-hot and random are the floor the ladder measures against; codon frequency
    is the cheapest real sequence feature; the rest are the pretrained encoders.
    None of them is bound to yeast despite the annotations in their modules,
    since each reads only ``genome.gene_set`` and a gene's sequence.

    **The 165 non-coding loci.** 165 of the 5,729 KT2440 loci carry no CDS and no
    protein: 75 tRNA (``PP_t##``), 67 misc RNA (``PP_mr##``), 21 rRNA
    (``PP_16S*``/``PP_23S*``/``PP_5S*``) and 2 others. They split the ladder in
    two, and the earlier claim here that the ladder is blocked by them held only
    for the second half:

    * **A nucleotide encoder has no gap.** ``gene.seq`` is defined for every one
      of the 5,729 loci (``PP_16SA`` is 1,522 bp), so Nucleotide Transformer runs
      over the whole gene set with nothing typed absent. The window it reads is
      the LOCUS SPAN itself, ``nt_v2_*_gene_body_12288``, truncated to the
      checkpoint's context from the 5' end. It is not an upstream window: the
      median intergenic gap in this genome is 88 bp and only 0.7% of genes have
      1,000 bp of clear upstream (``results/kt2440_sequence_window_budget.json``),
      so ``window_five_prime`` reads the neighboring gene for about 99% of genes.
    * **A protein or CDS encoder states the absence.** ESM2, ProtT5 and GenSLM
      embed the all-zero vector for those 165 and carry ONE extra indicator
      dimension on EVERY gene's vector, 1.0 for no protein or CDS and 0.0
      otherwise, so the width is uniform and absence is distinguishable from a
      genuine zero. No sequence is imputed, no gene is skipped, and the gene set
      stays all 5,729 loci for every encoder, which is what keeps the arms
      like-for-like. ``experiments/.../scripts/pputida_embeddings.py`` holds those
      three datasets; the yeast-facing ``Esm2Dataset`` and ``ProtT5Dataset``
      cannot serve them (measured: ``AttributeError: 'PPutidaKT2440Gene' object
      has no attribute 'orf_classification'``) and the library's
      ``GenSLMDataset`` leaves a gene with no CDS out of the store.

    ``codon_frequency`` is typed absence too: the library's
    ``CodonFrequencyDataset`` reads ``genome[gene].cds.seq`` unconditionally and
    raises ``AttributeError: 'NoneType' object has no attribute 'seq'`` on the
    first non-coding locus, so this name resolves to the campaign's class instead.
    ``random_<size>`` resolves there as well, for the same reason on a different
    line: its sizes stop at 6,579 and have no 768 (measured: ``ValueError: Invalid
    model_name 'random_768'``), and for a gene shorter than the embedding size it
    reads ``sequence.cds.seq``, which a tRNA has none of (measured on ``PP_t01``
    with ``random_1000``: ``AttributeError: 'NoneType' object has no attribute
    'seq'``). The floor
    reads no sequence at all, so it carries no indicator dimension and nothing is
    absent; its rows come from a generator seeded with 42.

    The returned dict is keyed by the name as asked for, so a short ladder name
    (:data:`EMBEDDING_ALIASES`) keys the cell graph's feature while the store it
    opens is the variant's. Width inference reads each dataset's own embedding
    keys, not this dict's, so the alias changes nothing downstream.
    """
    embeddings: dict[str, Any] = {}
    for requested in names:
        name = EMBEDDING_ALIASES.get(requested, requested)
        if name == "one_hot":
            from torchcell.datasets.one_hot_gene import OneHotGeneDataset

            embeddings[requested] = OneHotGeneDataset(
                root=osp.join(data_root, "data/pputida/kt2440/one_hot_embedding"),
                genome=genome,
            )
        elif name == "cds_codon_frequency_typed_absence":
            from pputida_embeddings import KT2440CodonFrequencyDataset

            embeddings[requested] = KT2440CodonFrequencyDataset(
                root=osp.join(
                    data_root, "data/pputida/kt2440/codon_frequency_embedding"
                ),
                genome=genome,
                model_name=name,
            )
        elif name.startswith("random_"):
            from pputida_embeddings import KT2440RandomEmbeddingDataset

            size = int(name.split("_")[1])
            embeddings[requested] = KT2440RandomEmbeddingDataset(
                root=osp.join(
                    data_root, f"data/pputida/kt2440/random_{size}_embedding"
                ),
                genome=genome,
                model_name=f"random_{size}",
            )
        elif name.startswith("nt_v2_"):
            from torchcell.datasets.nucleotide_transformer import (
                NucleotideTransformerDataset,
            )

            embeddings[requested] = NucleotideTransformerDataset(
                root=osp.join(
                    data_root, "data/pputida/kt2440/nucleotide_transformer_embedding"
                ),
                genome=genome,
                model_name=name,
                batch_size=8,
            )
        elif name.startswith("esm2_"):
            from pputida_embeddings import KT2440Esm2Dataset

            embeddings[requested] = KT2440Esm2Dataset(
                root=osp.join(data_root, "data/pputida/kt2440/esm2_embedding"),
                genome=genome,
                model_name=name,
            )
        elif name.startswith("prot_t5_"):
            from pputida_embeddings import KT2440ProtT5Dataset

            embeddings[requested] = KT2440ProtT5Dataset(
                root=osp.join(data_root, "data/pputida/kt2440/prot_t5_embedding"),
                genome=genome,
                model_name=name,
            )
        elif name.startswith("genslm_"):
            from pputida_embeddings import KT2440GenSLMDataset

            embeddings[requested] = KT2440GenSLMDataset(
                root=osp.join(data_root, "data/pputida/kt2440/genslm_embedding"),
                genome=genome,
                model_name=name,
            )
        else:
            raise ValueError(
                f"unknown node embedding {requested!r}; this experiment serves "
                f"{', '.join(VALID_EMBEDDING_NAMES)} and random_<size>"
            )
    return embeddings


def build_dataset(
    root: str | None = None,
    graph_channels: tuple[str, ...] = STRING_SCORE_CHANNELS,
    embedding_names: tuple[str, ...] = ("one_hot",),
    use_metabolism: bool = True,
    string_root: str = DEFAULT_STRING_ROOT,
    gem_root: str = DEFAULT_GEM_ROOT,
    with_proteome: bool = False,
) -> Neo4jCellDataset:
    """Build or open the isoprenol CGT dataset.

    ``with_proteome`` is the proteome co-head arm, and it is a different store: a
    different query (the sibling that also admits
    ``CampaignProteomeCarruthers2025Dataset``), a different root, a different
    aggregator (:class:`CultureJoinAggregator`, which pairs the two measurements of
    one culture), a different graph processor
    (:class:`ProteomeAlignedPerturbation`, which attaches the aligned target) and
    two ``phenotype_labels`` instead of one. With the flag off every one of those is
    the titer-only arm's, so the two arms differ in the model and the loss and
    nothing else.

    The aggregator is ``CultureKeyedGenotypeAggregator``, which keys on the
    axis-aware perturbation set, the record's own reference AND the released
    ``replicate_id``. Under KG 5.0 the store's record unit is the culture, so
    every one of the 1,561 served records must stay its own sample: the parent
    ``ReferenceKeyedGenotypeAggregator`` would merge each strain-cycle's three
    replicates into their mean and give 497 samples, which discards released
    measurements. ``deduplicator`` stays ``None`` for the same reason:
    ``MeanExperimentDeduplicator`` keys on the gene set and the experiment type,
    which merges harder still.

    An aggregator is required rather than optional. With ``aggregator=None`` the
    processed store is a byte copy of the raw store, whose keys are ``data_<i>``,
    while ``Neo4jCellDataset.get`` reads the key ``<i>``, so every item would come
    back ``None``. The aggregation stage is what rekeys the store, and with this
    key every group holds exactly one record.

    The result is **1,561 samples from 1,561 served records**, asserted in
    :func:`campaign_table`.

    Grouping by design happens at split time instead, in
    ``build_splits.py`` and :func:`design_splits`, which is where it belongs: the
    records stay distinct and the leak is closed by keeping all cultures of one
    construct in one cycle in one part.
    """
    genome = pputida_genome()
    with open(PROTEOME_QUERY_PATH if with_proteome else QUERY_PATH) as handle:
        query = handle.read()

    dataset_root = root or osp.join(
        DATA_ROOT,
        # A new directory, not the KG 4.0 one beside it. The record unit changed
        # with the store and the aggregation key changed with it, so the old
        # processed store and its data-module caches describe 497 per-design
        # samples and cannot be reused for 1,561 per-culture ones. The old build
        # stays on disk as the reference for every number the low-data trial
        # reported.
        "data/torchcell/experiments/048-pputida-isoprenol-cgt/"
        + ("isoprenol_cgt_kg5_proteome" if with_proteome else "isoprenol_cgt_kg5"),
    )
    incidence = metabolism_incidence(gem_root=gem_root) if use_metabolism else None
    embeddings = (
        build_node_embeddings(genome, embedding_names) if embedding_names else None
    )

    columns = proteome_columns() if with_proteome else []
    dataset = Neo4jCellDataset(
        root=dataset_root,
        query=query,
        gene_set=genome.gene_set,
        graphs=string_multigraph(
            genome.gene_set, channels=graph_channels, string_root=string_root
        ),
        incidence_graphs=incidence,
        node_embeddings=embeddings,
        converter=None,
        deduplicator=None,
        aggregator=(
            CultureJoinAggregator if with_proteome else CultureKeyedGenotypeAggregator
        ),
        graph_processor=(
            ProteomeAlignedPerturbation(columns) if with_proteome else Perturbation()
        ),
        phenotype_labels=(
            [TITER_LABEL, PROTEOME_LABEL] if with_proteome else [TITER_LABEL]
        ),
    )
    # Neo4jCellDataset consumes the embedding datasets into the cell graph's
    # gene.x and does not keep them, but the model needs the objects themselves
    # to infer its input width, so they are attached here rather than rebuilt.
    dataset.node_embedding_datasets = embeddings or {}
    # The pinned column set travels with the dataset so the trainer never has to
    # recompute it, and so the gather index is built against the same list the
    # graph processor aligned every record to.
    dataset.proteome_columns = columns
    return dataset


def _processed_groups(dataset_root: str) -> list[list[dict[str, Any]]]:
    """Read the dataset's PROCESSED record store, in dataset index order.

    The processed store is what ``dataset[i]`` indexes, so reading it is what
    makes a row of :func:`campaign_table` line up with sample ``i``. Reading the
    raw store instead would be an index bug waiting to happen: the aggregation
    stage rekeys and reorders the records, so raw index 500 is not sample 500
    even when the two stores hold the same number of records.

    Each value is a list of the records in that group, carrying both the
    experiment and its reference. The cycle join needs the reference, which the
    processed HeteroData does not keep.

    The aggregated store keys records by their integer index as a string, which
    is the format the dataset's own index passes read. The raw store keys them
    ``data_{i}`` instead, so the two are not interchangeable.
    """
    path = osp.join(dataset_root, "processed", "lmdb")
    env = lmdb.open(path, readonly=True, lock=False, subdir=True)
    groups: list[list[dict[str, Any]]] = []
    with env.begin() as txn:
        index = 0
        while True:
            value = txn.get(str(index).encode())
            if value is None:
                break
            payload = json.loads(value.decode())
            groups.append(payload if isinstance(payload, list) else [payload])
            index += 1
    env.close()
    return groups


def pass_filter_table(loader_root: str = LOADER_ROOT) -> pd.DataFrame:
    """The loader's own per-culture campaign table, read from its build directory.

    ``preprocess/pass_filter.csv`` is written by
    ``IsoprenolTiterCarruthers2025Dataset.process`` from the sha256-pinned Source
    Data workbook, one row per released Figure 4b culture, and it carries the
    columns no served record has: the construct name, the DBTL cycle, the number
    of targets, the non-targeting filler tokens, and the authors' own
    ``passed_crispri_filter`` flag. It is the join table for everything this
    experiment needs about the campaign's time axis.
    """
    path = osp.join(loader_root, "preprocess", "pass_filter.csv")
    table = pd.read_csv(path)
    if len(table) != EXPECTED_CAMPAIGN_CULTURES:
        raise ValueError(
            f"{path} holds {len(table)} rows, the pinned workbook releases "
            f"{EXPECTED_CAMPAIGN_CULTURES} campaign cultures"
        )
    return table


def cycle_control_table(loader_root: str = LOADER_ROOT) -> dict[str, int]:
    """Cycle of each per-cycle control mean titer, as a canonical string key.

    ``preprocess/cycle_controls.csv`` is the loader's own statement of what each
    cycle's no-gRNA control group measured, so reading it is how a record's
    ``ExperimentReference`` is turned back into a cycle number. The key is the
    mean rounded to four decimals, which is the precision the served reference
    carries.
    """
    path = osp.join(loader_root, "preprocess", "cycle_controls.csv")
    table = pd.read_csv(path)
    return {
        f"{round(float(mean), 4):.4f}": int(cycle)
        for cycle, mean in zip(table["cycle"], table["mean_titer_ug_per_ml"])
    }


@lru_cache(maxsize=1)
def _cycle_by_control() -> dict[str, int]:
    """:func:`cycle_control_table`, read once per process.

    The aggregator reads it for every one of the 2,968 records of the co-head
    build, and re-reading a CSV per record would make the aggregation stage's cost
    the CSV rather than the records.
    """
    return cycle_control_table()


@lru_cache(maxsize=1)
def _proteome_cycle_by_culture() -> dict[tuple[str, int], int]:
    """DBTL cycle of every proteome culture, keyed by what the RECORD itself holds.

    The cycle is not a field on a served record, and the proteome record's
    reference is its cycle's control PROFILE rather than a control mean, so the
    titer side's reference join does not transfer. What the proteome record does
    carry is its replicate label and its own key set, and the loader's
    ``preprocess/strain_cycles.csv`` states both per culture. Measured on that
    table: ``(replicate_id, n_proteins)`` is unique over all 1,407 rows, including
    the 381 cultures whose replicate label alone names two cycles because their
    construct was screened twice, so the pair names the culture's cycle exactly.
    The uniqueness is asserted here rather than assumed.
    """
    table = proteome_strain_cycles()
    mapping = {
        (str(label), int(n_proteins)): int(cycle)
        for label, n_proteins, cycle in zip(
            table["replicate_id"], table["n_proteins"], table["cycle"], strict=True
        )
    }
    if len(mapping) != len(table):
        raise ValueError(
            f"{len(table)} proteome cultures collapse to {len(mapping)} "
            "(replicate_id, n_proteins) keys, so the key does not name a culture"
        )
    return mapping


def proteome_strain_cycles(loader_root: str = PROTEOME_LOADER_ROOT) -> pd.DataFrame:
    """The campaign-proteome loader's own per-culture table, from its build directory.

    ``preprocess/strain_cycles.csv`` is written by
    ``CampaignProteomeCarruthers2025Dataset.process`` from the sha256-pinned Dryad
    deposit, one row per released non-control culture, and it carries the construct,
    the DBTL cycle, the released replicate label and the number of proteins the
    culture quantified.
    """
    path = osp.join(loader_root, "preprocess", "strain_cycles.csv")
    table = pd.read_csv(path)
    if len(table) != EXPECTED_PROTEOME_CULTURES:
        raise ValueError(
            f"{path} holds {len(table)} rows, the pinned deposit releases "
            f"{EXPECTED_PROTEOME_CULTURES} non-control cultures"
        )
    return table


def proteome_columns(cache_path: str | None = None) -> list[str]:
    """The FIXED column set of the proteome co-head, as sorted KT2440 locus tags.

    **The column identity has to be pinned, because the COO drops it.** A dict-valued
    label flattens KEY-SORTED into ``phenotype_values`` and the keys are not stored
    (``Perturbation._add_phenotype_data``), so position j of a culture's proteome
    vector is only interpretable against that culture's own key set. Those key sets
    are not equal: a culture quantifies 1,147 to 1,626 proteins, so position j is a
    different protein in different cultures and a head trained on raw positions would
    be fitting a different target per row.

    The columns are therefore the DENSE CORE: the 1,016 proteins quantified in all
    1,407 released cultures, which is a subset of every culture's key set, so every
    paired sample observes every column. The 1,842-locus union is not used, and the
    reason is not convenience: 826 of those loci are missing from at least one
    culture, missing-at-random is not what a mass-spectrometry non-detection is (a
    protein below the detection limit in a culture is a low-abundance protein, not an
    unmeasured one), and a column observed in a minority of cultures would be
    supervised mostly by the handful of cultures that happened to detect it. A
    per-sample observed mask is carried anyway, so a column set that is not dense
    stays expressible without changing the trainer.

    The set is computed from the loader's own build and cached under ``results/`` so
    the pinned list is readable beside the numbers it produced.
    """
    cache = cache_path or osp.join(RESULTS, "proteome_dense_core.json")
    if osp.exists(cache):
        with open(cache) as handle:
            columns = list(json.load(handle)["columns"])
    else:
        from torchcell.datasets.pputida.carruthers2025 import (
            CampaignProteomeCarruthers2025Dataset,
        )

        loader = CampaignProteomeCarruthers2025Dataset(root=PROTEOME_LOADER_ROOT)
        if len(loader) != EXPECTED_PROTEOME_CULTURES:
            raise ValueError(
                f"the campaign proteome loader holds {len(loader)} records, the "
                f"pinned deposit releases {EXPECTED_PROTEOME_CULTURES}"
            )
        detected: Counter[str] = Counter()
        for index in range(len(loader)):
            phenotype = loader[index]["experiment"]["phenotype"]
            detected.update(phenotype[PROTEOME_LABEL].keys())
        columns = sorted(
            locus for locus, n in detected.items() if n == EXPECTED_PROTEOME_CULTURES
        )
        os.makedirs(osp.dirname(cache), exist_ok=True)
        with open(cache, "w") as handle:
            json.dump(
                {
                    "n_cultures": len(loader),
                    "n_union": len(detected),
                    "n_columns": len(columns),
                    "columns": columns,
                },
                handle,
                indent=1,
            )
    if len(columns) != EXPECTED_PROTEOME_COLUMNS:
        raise ValueError(
            f"{len(columns)} proteins are quantified in every culture, the pinned "
            f"deposit gives {EXPECTED_PROTEOME_COLUMNS}"
        )
    return columns


def _culture_token(record: dict[str, Any]) -> str:
    """The identity of the CULTURE a raw record measured, across both datasets.

    This is what makes a titer record and a proteome record of one culture group
    into one sample. Both carry the released ``replicate_id``; the cycle comes from
    the record's own evidence, read differently on the two sides because the two
    references are different objects:

    * a titer record states its cycle through its ``ExperimentReference`` control
      mean, which :func:`cycle_control_table` maps to a cycle. A Source Data panel
      or induced culture belongs to no DBTL cycle, so its control mean matches
      none and the mean itself stands in, which keys those 145 records exactly as
      ``CultureKeyedGenotypeAggregator`` already does;
    * a proteome record states its cycle through its replicate label and its own
      key-set size, by :func:`_proteome_cycle_by_culture`.

    A proteome record that names no cycle is an error rather than a panel case: all
    1,407 released cultures are in the loader's table, so a miss means the store and
    the loader build disagree about what was released.
    """
    phenotype = record["experiment"]["phenotype"]
    label = str(phenotype["label_name"])
    replicate = phenotype.get("replicate_id")
    if label == TITER_LABEL:
        control = float(
            record["experiment_reference"]["phenotype_reference"][TITER_LABEL]
        )
        cycle = _cycle_by_control().get(f"{round(control, 4):.4f}")
        if cycle is None:
            return f"{replicate}@control{format(control, '.17g')}"
        return f"{replicate}@{cycle}"
    if label == PROTEOME_LABEL:
        key = (str(replicate), len(phenotype[PROTEOME_LABEL]))
        cycle = _proteome_cycle_by_culture().get(key)
        if cycle is None:
            raise ValueError(
                f"proteome culture {key} is in the served store and not in the "
                f"loader's strain_cycles.csv; the two disagree about the deposit"
            )
        return f"{replicate}@{cycle}"
    raise ValueError(
        f"record carries label {label!r}; this build admits only {TITER_LABEL!r} "
        f"and {PROTEOME_LABEL!r}"
    )


def _culture_key(record: dict[str, Any]) -> str:
    """Hash the axis-aware perturbation set together with the culture token."""
    pairs = sorted(
        {
            (pert["perturbation_type"], pert["systematic_gene_name"])
            for pert in record["experiment"]["genotype"]["perturbations"]
        }
    )
    return hashlib.sha256(f"{pairs}|{_culture_token(record)}".encode()).hexdigest()


class CultureJoinAggregator(Aggregator):
    """Group the titer record and the proteome record of ONE CULTURE into one sample.

    The co-head arm's aggregator. ``CultureKeyedGenotypeAggregator`` cannot do this
    job: it keys on the reference's own label value, and the two references of one
    culture are a control titer and a control protein profile, so the two records
    could never share a key. Worse, its key path calls ``float()`` on that value, and
    ``protein_abundance`` is a dict, so a proteome record raises ``TypeError`` in
    ``_reference_label_value`` (measured). That path is the served store's, shared by
    every dataset, so this arm brings its own aggregator rather than changing it,
    which is the pattern experiment 043 established with its ``RecordAggregator``.

    The key is the axis-aware perturbation set together with the culture token, so a
    group holds at most the two measurements of one culture. The perturbation half is
    not redundant with the token: it is what makes a label collision between the two
    datasets fail to merge rather than merge silently, and :func:`campaign_table`
    then proves the grouping by counting the pairs.
    """

    def aggregate_check(self, data: dict[str, Any]) -> str:  # type: ignore[override]  # the base narrows to schema types; both halves are models here
        """The same key, read off the validated pydantic pair."""
        return _culture_key({k: v.model_dump() for k, v in data.items()})

    def aggregate_key_raw(self, record: dict[str, Any]) -> str:
        """The culture key, read off one raw record dict."""
        return _culture_key(record)


class ProteomeAlignedPerturbation(Perturbation):
    """:class:`Perturbation` plus the proteome target, aligned to the pinned columns.

    The alignment cannot be done from the collated batch, which is the one place the
    survey's plan was wrong. ``phenotype_values`` is the key-sorted concatenation of a
    record's dict-valued label with the KEYS DISCARDED, and the key set differs per
    culture, so no function of the batch can say which protein a value belongs to.
    The graph processor is the last place the keys still exist, so this subclass
    writes the aligned target where the alignment is still possible:

    ``gene.proteome_values``
        ``[F]`` percent-of-proteome, in :func:`proteome_columns` order, 0 where the
        culture did not quantify the column.
    ``gene.proteome_mask``
        ``[F]`` bool, True where the culture quantified the column.

    Both collate along dim 0 exactly as ``phenotype_values`` does, so the trainer
    reads them back as ``[B, F]`` with ``view``. A sample with no proteome record
    (the 9 unpaired campaign cultures and the 145 panel cultures) carries an
    all-False mask, which is what keeps the masked loss from training on a zero row.

    The values are stored as released. The log1p and the per-protein standardization
    the trainer applies are a MODELING choice made on the train split, not a property
    of the store.
    """

    def __init__(self, columns: list[str]) -> None:
        """Pin the column set this processor aligns every record to."""
        super().__init__()
        self.proteome_columns = list(columns)
        self._column_index = {locus: i for i, locus in enumerate(self.proteome_columns)}

    def process(
        self, cell_graph: Any, phenotype_info: list[Any], data: list[dict[str, Any]]
    ) -> Any:
        """Run the parent, then attach the aligned proteome target and its mask."""
        graph = super().process(cell_graph, phenotype_info, data)
        width = len(self.proteome_columns)
        values = torch.zeros(width, dtype=torch.float, device=self.device)
        mask = torch.zeros(width, dtype=torch.bool, device=self.device)
        measured = 0
        for item in data:
            abundance = getattr(item["experiment"].phenotype, PROTEOME_LABEL, None)
            if abundance is None:
                continue
            measured += 1
            for locus, level in abundance.items():
                column = self._column_index.get(locus)
                if column is not None:
                    values[column] = float(level)
                    mask[column] = True
        if measured > 1:
            raise ValueError(
                f"a sample aggregates {measured} proteome records; the culture key "
                "should admit one, so the aggregation key and the store disagree"
            )
        graph["gene"].proteome_values = values
        graph["gene"].proteome_mask = mask
        return graph


def campaign_table(dataset: Neo4jCellDataset) -> pd.DataFrame:
    """One row per dataset record: construct, cycle, targets, filter flag, titer.

    The DBTL cycle, the construct and the authors' CRISPRi filter flag are joined
    from the loader's ``preprocess/pass_filter.csv`` on the released
    ``replicate_id`` the served phenotype carries, with the record's own CRISPRi
    target set required to equal the row's construct targets. Where one label
    names two cycles, because a construct was screened twice, the record's
    ``ExperimentReference`` control mean settles which, read against the loader's
    ``preprocess/cycle_controls.csv``.

    On the proteome co-head store a sample holds the titer record AND the paired
    proteome record of one culture, so a group of two is the expected shape there
    and the pairing is asserted: exactly one titer record per sample, at most one
    proteome record, and :data:`EXPECTED_PAIRED_CULTURES` pairs in all. ``has_proteome``
    says which rows carry one.

    Raises:
        ValueError: If the join is not a bijection onto the pass-filter rows, if
            the reference-derived cycle disagrees with an unambiguous label's own
            cycle, or if the resulting shape is not the published campaign. The
            cycle is joined rather than stored, so it is gated on reproducing a
            shape that is known independently.
    """
    with_proteome = PROTEOME_LABEL in (dataset.phenotype_labels or [])
    groups = _processed_groups(dataset.root)
    if len(groups) != len(dataset):
        raise ValueError(
            f"processed store holds {len(groups)} groups but the dataset reports "
            f"{len(dataset)} samples; the record table would not align"
        )
    if not with_proteome:
        oversized = [i for i, group in enumerate(groups) if len(group) != 1]
        if oversized:
            raise ValueError(
                f"{len(oversized)} samples aggregate more than one record under a "
                f"culture-keyed aggregator, which would average released cultures: "
                f"indices {oversized[:10]}"
            )

    filters = pass_filter_table()
    cycle_by_control = cycle_control_table()
    rows_by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in filters.to_dict("records"):
        rows_by_label[str(row["replicate_id"])].append(row)
    used: Counter[tuple[str, int]] = Counter()

    rows = []
    for index, group in enumerate(groups):
        titers = [
            item
            for item in group
            if item["experiment"]["phenotype"]["label_name"] == TITER_LABEL
        ]
        proteomes = [
            item
            for item in group
            if item["experiment"]["phenotype"]["label_name"] == PROTEOME_LABEL
        ]
        if len(titers) != 1 or len(titers) + len(proteomes) != len(group):
            raise ValueError(
                f"sample {index} holds {len(titers)} titer and {len(proteomes)} "
                f"proteome records of {len(group)}; a sample is one culture, which "
                "is one titer and at most one proteome"
            )
        record = titers[0]
        experiment = record["experiment"]
        reference = record["experiment_reference"]
        perturbations = experiment["genotype"]["perturbations"]
        guides = sorted(
            p["systematic_gene_name"]
            for p in perturbations
            if p["perturbation_type"] == CRISPRI_PERTURBATION_TYPE
        )
        phenotype = experiment["phenotype"]
        label = str(phenotype["replicate_id"])
        control = float(reference["phenotype_reference"]["titer"])
        reference_cycle = cycle_by_control.get(f"{round(control, 4):.4f}")
        candidates = [
            row
            for row in rows_by_label.get(label, [])
            if sorted(LOCUS_TAG_RE.findall(str(row["construct"]))) == guides
        ]
        if len(candidates) > 1:
            candidates = [row for row in candidates if row["cycle"] == reference_cycle]
        matched = candidates[0] if len(candidates) == 1 else None
        if matched is not None:
            cycle = int(matched["cycle"])
            if len(rows_by_label[label]) == 1 and reference_cycle != cycle:
                raise ValueError(
                    f"record {index} ({label}) is cycle {cycle} by its own "
                    f"replicate label and cycle {reference_cycle} by its "
                    f"reference control mean {control}; the two statements of "
                    f"the cycle no longer agree"
                )
            used[(label, cycle)] += 1
        rows.append(
            {
                "index": index,
                "is_campaign": matched is not None,
                "replicate_id": label,
                "construct": None if matched is None else str(matched["construct"]),
                "cycle": cycle if matched is not None else None,
                "control_titer": round(control, 4),
                "design_key": (
                    str(matched["construct"])
                    if matched is not None
                    else ("|".join(guides) if guides else "no_guide")
                ),
                "n_guides": len(guides),
                "n_targets": None if matched is None else int(matched["n_targets"]),
                "passed_crispri_filter": (
                    None if matched is None else bool(matched["passed_crispri_filter"])
                ),
                "titer": float(phenotype["titer"]),
                "titer_unit": phenotype["titer_unit"],
                "n_samples": int(phenotype["n_samples"]),
                "has_proteome": bool(proteomes),
            }
        )
    table = pd.DataFrame(rows)

    campaign = table[table.is_campaign]
    if len(campaign) != EXPECTED_CAMPAIGN_CULTURES:
        raise ValueError(
            f"{len(campaign)} records joined a pass-filter row, the workbook "
            f"releases {EXPECTED_CAMPAIGN_CULTURES} campaign cultures"
        )
    if len(used) != EXPECTED_CAMPAIGN_CULTURES or max(used.values()) != 1:
        raise ValueError(
            f"the join used {len(used)} of the {EXPECTED_CAMPAIGN_CULTURES} "
            f"pass-filter rows, the most used one {max(used.values())} times; it "
            "is not a one-to-one match onto the released cultures"
        )
    cultures = {int(c): int(n) for c, n in campaign.groupby("cycle").size().items()}
    if cultures != EXPECTED_CYCLE_CULTURES:
        raise ValueError(
            f"joined per-cycle culture counts {cultures} do not match the "
            f"published campaign {EXPECTED_CYCLE_CULTURES}"
        )
    strain_cycles = {
        int(c): int(n)
        for c, n in campaign.drop_duplicates(["construct", "cycle"])
        .groupby("cycle")
        .size()
        .items()
    }
    if strain_cycles != EXPECTED_CYCLE_STRAIN_CYCLES:
        raise ValueError(
            f"joined per-cycle strain-cycle counts {strain_cycles} do not match "
            f"the published campaign {EXPECTED_CYCLE_STRAIN_CYCLES}"
        )
    if campaign.construct.nunique() != EXPECTED_DISTINCT_CONSTRUCTS:
        raise ValueError(
            f"{campaign.construct.nunique()} distinct constructs, the campaign "
            f"screened {EXPECTED_DISTINCT_CONSTRUCTS}"
        )
    panel = int((~table.is_campaign).sum())
    if panel != EXPECTED_PANEL_CULTURES:
        raise ValueError(
            f"expected {EXPECTED_PANEL_CULTURES} panel and induced cultures, "
            f"found {panel}"
        )
    paired = int(table.has_proteome.sum())
    expected_pairs = EXPECTED_PAIRED_CULTURES if with_proteome else 0
    if paired != expected_pairs:
        raise ValueError(
            f"{paired} samples carry a proteome record, the pairing on the culture "
            f"key gives {expected_pairs}"
        )
    if with_proteome and int(table[table.has_proteome].is_campaign.sum()) != paired:
        raise ValueError(
            "a panel or induced culture paired with a proteome record; the deposit "
            "releases proteomes for campaign cultures only"
        )
    return table


def task_splits(table: pd.DataFrame, split_name: str) -> dict[str, list[int]]:
    """One PINNED split of the benchmark task, as dataset indices.

    The task's split file is written against the loader's own store, whose index
    is the LMDB write order, while this dataset's index is whatever order the
    graph query returned. The two are joined on the culture's content key,
    ``<replicate_id>@<cycle>``, which identifies a culture in either store.

    Returns ``train``, ``val`` and ``test`` index lists plus ``refit``, which is
    train and validation together and is what the forward protocol fits the
    scored model on. The samples a split marks ``unused``, which for a forward
    round are the cycles after its test cycle, are in none of them.

    Raises:
        ValueError: A key of the split file names no record of this dataset, or
            the split leaves every culture unused. Both mean the split file and
            this build disagree about what a culture is.
    """
    from torchcell.tasks.pputida import TASK_NAME, read_splits

    pinned = read_splits(TASK_NAME)
    if split_name not in pinned.columns:
        raise ValueError(
            f"no split {split_name!r} in the pinned file; it holds "
            f"{sorted(c for c in pinned.columns if c not in ('record_index', 'key'))}"
        )
    campaign = table[table.is_campaign]
    index_by_key = {
        f"{label}@{int(cycle)}": int(index)
        for label, cycle, index in zip(
            campaign["replicate_id"], campaign["cycle"], campaign["index"], strict=True
        )
    }
    splits: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for key, part in zip(pinned["key"], pinned[split_name], strict=True):
        if key not in index_by_key:
            raise ValueError(
                f"the pinned split file names culture {key!r}, which this build "
                "does not hold; the split file and the store disagree"
            )
        if part in splits:
            splits[part].append(index_by_key[str(key)])
    if not splits["test"] or not splits["train"]:
        raise ValueError(
            f"split {split_name!r} resolved to {len(splits['train'])} train and "
            f"{len(splits['test'])} test records"
        )
    splits = {name: sorted(values) for name, values in splits.items()}
    splits["refit"] = sorted(splits["train"] + splits["val"])
    return splits


def design_splits(
    table: pd.DataFrame,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
    campaign_only: bool = True,
) -> dict[str, list[int]]:
    """Random split over DESIGNS, not records.

    The MVP criterion is a split by design. A design measured in two cycles is
    two records, so splitting records would put the same guide array in train and
    in test and report a leak as generalization. Every record of a design lands
    in one split.
    """
    subset = table[table.is_campaign] if campaign_only else table
    by_design: dict[str, list[int]] = defaultdict(list)
    for design_key, record_index in zip(
        subset["design_key"], subset["index"], strict=True
    ):
        by_design[str(design_key)].append(int(record_index))

    designs = sorted(by_design)
    rng = random.Random(seed)
    rng.shuffle(designs)

    n_train = int(len(designs) * ratios[0])
    n_val = int(len(designs) * ratios[1])
    assignment = {
        "train": designs[:n_train],
        "val": designs[n_train : n_train + n_val],
        "test": designs[n_train + n_val :],
    }
    return {
        name: sorted(i for design in group for i in by_design[design])
        for name, group in assignment.items()
    }


def cycle_splits(
    table: pd.DataFrame,
    holdout_cycle: int = 6,
    val_cycle: int = 5,
    design_disjoint: bool = True,
) -> dict[str, list[int]]:
    """Cycle extrapolation: train on the earlier cycles, predict a later one.

    ``val_cycle`` is held out of training as well, so the model selected for the
    held-out cycle was never fit on it. Cycle 6 is the campaign's last and widest
    cycle, so cycle 5 is worth reporting beside it rather than instead of it.

    **``design_disjoint`` closes a leak that the cycle boundary does not.** The
    campaign re-measured designs across cycles, so a design tested in cycle 6 can
    already have been measured in cycle 4 or 5. Measured at the defaults, three
    cycle-6 designs were also in train or val, which is 3 of 59 test records, and
    a test Pearson computed over them is partly a memory score. The earlier
    measurements are dropped from train and val rather than the later ones from
    test, so the held-out cycle stays the cycle as released and the condition
    becomes what it claims to be: this design has never been seen.

    Raises:
        ValueError: If the three splits do not partition the campaign. At a
            ``holdout_cycle``/``val_cycle`` pair that leaves a cycle out of all
            three, the function would otherwise silently return a split over
            part of the campaign.
    """
    campaign = table[table.is_campaign]
    train = campaign[campaign.cycle < val_cycle]
    val = campaign[campaign.cycle == val_cycle]
    test = campaign[campaign.cycle == holdout_cycle]

    covered = len(train) + len(val) + len(test)
    if covered != len(campaign):
        raise ValueError(
            f"cycles {sorted(campaign.cycle.unique())} with holdout "
            f"{holdout_cycle} and val {val_cycle} cover {covered} of "
            f"{len(campaign)} campaign records; the remainder would be silently "
            f"dropped. Name a holdout and val cycle that partition the campaign."
        )

    splits = {
        "train": sorted(int(i) for i in train["index"]),
        "val": sorted(int(i) for i in val["index"]),
        "test": sorted(int(i) for i in test["index"]),
    }
    if not design_disjoint:
        return splits

    by_index = dict(zip(campaign["index"], campaign["design_key"], strict=True))
    test_designs = {by_index[i] for i in splits["test"]}
    for name in ("train", "val"):
        kept = [i for i in splits[name] if by_index[i] not in test_designs]
        dropped = len(splits[name]) - len(kept)
        if dropped:
            log.info(
                "cycle split: dropped %d %s record(s) whose design is in the "
                "held-out cycle %d",
                dropped,
                name,
                holdout_cycle,
            )
        splits[name] = kept
    return splits


def build_datamodule(
    dataset: Neo4jCellDataset,
    splits: dict[str, list[int]],
    batch_size: int = 16,
    num_workers: int = 2,
    seed: int = 42,
    cache_tag: str = "design",
) -> CellDataModule:
    """Wrap the dataset in the shared data module, pinned to explicit splits.

    ``pinned_split_indices`` assigns a record to a split but never excludes one,
    so ``index_subset`` is passed as the union of the three splits to restrict
    the record pool to exactly what was assigned. Without it the records outside
    the splits, the 37 Source Data panel strains under a campaign-only split,
    would be seed-assigned around the pinned ones and quietly join training.
    """
    pool = sorted({index for group in splits.values() for index in group})
    module = CellDataModule(
        dataset=dataset,
        cache_dir=osp.join(dataset.root, f"data_module_cache_{cache_tag}"),
        batch_size=batch_size,
        random_seed=seed,
        num_workers=num_workers,
        pin_memory=False,
        split_indices=["phenotype_label_index"],
        follow_batch=["perturbation_indices", "phenotype_values"],
        pinned_split_indices=splits,
        index_subset=pool,
    )
    module.setup()
    return module


def load_sample_data_batch(
    batch_size: int = 4,
    num_workers: int = 0,
    embedding_names: tuple[str, ...] = ("one_hot",),
    use_metabolism: bool = True,
    split: str = "design",
    seed: int = 42,
    with_proteome: bool = False,
) -> tuple[Neo4jCellDataset, Any, pd.DataFrame, dict[str, list[int]]]:
    """Build everything and return one batch, for inspecting the data objects."""
    dataset = build_dataset(
        embedding_names=embedding_names,
        use_metabolism=use_metabolism,
        with_proteome=with_proteome,
    )
    table = campaign_table(dataset)
    splits = (
        design_splits(table, seed=seed) if split == "design" else cycle_splits(table)
    )
    module = build_datamodule(
        dataset,
        splits,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
        cache_tag=split,
    )
    batch = next(iter(module.train_dataloader()))
    return dataset, batch, table, splits


def main() -> None:
    """Print the cell graph, one record, one batch and the split sizes.

    ``--with-proteome`` inspects the co-head arm's store instead of the titer-only
    one, which is the quickest way to see what the second head is handed.
    """
    import argparse

    parser = argparse.ArgumentParser(description="inspect the 048 data objects")
    parser.add_argument("--with-proteome", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    os.makedirs(RESULTS, exist_ok=True)

    dataset, batch, table, splits = load_sample_data_batch(
        with_proteome=args.with_proteome
    )

    print("\n=== cell graph ===")
    print(dataset.cell_graph)
    print("\n=== dataset[0] ===")
    print(dataset[0])
    print("\n=== batch ===")
    print(batch)
    print(f"\nrecords {len(dataset)}")
    print(
        f"campaign {int(table.is_campaign.sum())}, panel {int((~table.is_campaign).sum())}"
    )
    print(
        f"per cycle {dict(sorted(Counter(int(c) for c in table.cycle.dropna()).items()))}"
    )
    print(f"designs {table[table.is_campaign].design_key.nunique()}")
    print("design split sizes " + ", ".join(f"{k} {len(v)}" for k, v in splits.items()))
    cycles = cycle_splits(table)
    print("cycle split sizes " + ", ".join(f"{k} {len(v)}" for k, v in cycles.items()))

    # The co-head store's table is a different shape, so it is written beside the
    # titer-only one rather than over it.
    suffix = "_proteome" if args.with_proteome else ""
    table.to_csv(
        osp.join(RESULTS, f"isoprenol_cgt_record_table{suffix}.csv"), index=False
    )
    with open(osp.join(RESULTS, f"isoprenol_cgt_splits{suffix}.json"), "w") as handle:
        json.dump({"design": splits, "cycle": cycles}, handle, indent=1)
    print(f"\nresults -> {RESULTS}")


if __name__ == "__main__":
    main()
