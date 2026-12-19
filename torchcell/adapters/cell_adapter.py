"""BioCypher adapter that turns a cell dataset into graph nodes and edges."""

# torchcell/adapters/cell_adapter
# [[torchcell.adapters.cell_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/cell_adapter
# Test file: tests/torchcell/adapters/test_cell_adapter.py

import copy
import gc
import hashlib
import json
import logging
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from datetime import datetime
from functools import wraps
from itertools import chain
from typing import Any, Final, cast, get_args

import wandb
from biocypher._create import BioCypherEdge, BioCypherNode
from omegaconf import DictConfig
from torch_geometric.data import Dataset
from tqdm import tqdm

from torchcell.build_telemetry import BuildPhase
from torchcell.datamodels.identity import (
    environment_identity,
    environment_perturbation_identity,
    identity_sha256,
    media_identity,
    temperature_identity,
)
from torchcell.datamodels.interned_constant import split_experiment_dump
from torchcell.datamodels.schema import (
    NON_ASSEMBLY_REGISTRY_SETS,
    AssemblySet,
    PhagePerturbation,
    SpanDeletionCallPerturbation,
    VariantCallPerturbation,
)
from torchcell.fast_csv import RenderedChunk, RowSpecs
from torchcell.loader import CpuExperimentLoaderMultiprocessing
from torchcell.sequence.genome.registry import (
    ECOLI_B_REL606,
    ECOLI_K12_BW25113,
    ECOLI_K12_DH10B,
    ECOLI_K12_MG1655,
    ECOLI_K12_W3110,
    PETER2018_1011,
    PPUTIDA_KT2440,
    SCEREVISIAE_CENPK113_7D,
    SGD_S288C_R64,
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

CHUNKS_PER_WORKER = 2

SINGLE_PASS_NODES = "all node types (chunked)"
SINGLE_PASS_EDGES = "all edge types (chunked)"
SINGLE_PASS_CHUNK_BUDGET_BYTES = 48 * 2**20
INPROCESS_MAX_BYTES = 0  # 0: the in-process rule is by record count alone
"""Resolved-record bytes a single-pass chunk may carry.

A folded pass emits every node (or edge) type per record, so a chunk's output scales
with the record's resolved size, not its count. Bloom2019 (segregant genotypes, no
memory reduction factor in its adapter config) got 12,500-record chunks on job 2889;
30 workers plus their loader children took anonymous memory from 36 GB to 104 GB in
20 s and the container was OOM-killed at 128 GB. The budget divides by the sampled
resolved record size so a chunk of big records is proportionally shorter.

r7: the budget is a per-adapter attribute (``single_pass_chunk_budget_bytes``) because
48 MiB cut Costanzo dmf to 2,355-record chunks on job 2905 and its node pass took
5,317 s against 2,794 s at 6,250 records on job 2889 (same code otherwise, same box):
2.7x more chunks, and the pool is rebuilt every chunks_per_worker x workers of them.
"""
SINGLE_PASS_MIN_CHUNK = 256
REGISTRY_SET_OF_NAMESPACE: dict[str, str] = {
    "scerevisiae_s288c_sgd_systematic": SGD_S288C_R64,
    "scerevisiae_cenpk113_7d_locus_tag": SCEREVISIAE_CENPK113_7D,
    "scerevisiae_peter2018_pangenome_orf": PETER2018_1011,
    "ecoli_k12_mg1655_bnumber": ECOLI_K12_MG1655,
    "ecoli_k12_bw25113_locus_tag": ECOLI_K12_BW25113,
    "pputida_kt2440_locus_tag": PPUTIDA_KT2440,
    "ecoli_b_rel606_locus_tag": ECOLI_B_REL606,
    "ecoli_k12_w3110_refseq_locus_tag": ECOLI_K12_W3110,
    "ecoli_k12_dh10b_locus_tag": ECOLI_K12_DH10B,
}
"""``GeneIdNamespace`` member -> the registry set its identifiers are written in.

Total over the namespace vocabulary and a bijection onto registry set ids, pinned by
``tests/torchcell/adapters/test_bacterial_graph_classes.py``. A registry set is not
always an assembly: the Peter 2018 pangenome ORF ids are written in
``peter2018_1011_assemblies``, which ``NON_ASSEMBLY_REGISTRY_SETS`` excludes from the
``AssemblySet`` vocabulary by name (a panel of 1,011 assemblies and the pangenome
matrices, not one reference a record pins). ``HOST_GENOME_OF_NAMESPACE`` below is this
map projected onto that vocabulary.
"""


def _host_genome_of_namespace() -> dict[str, str | None]:
    """Project ``REGISTRY_SET_OF_NAMESPACE`` onto the ``AssemblySet`` vocabulary.

    A namespace whose registry set is an assembly maps to that set id; one whose set is
    listed in ``NON_ASSEMBLY_REGISTRY_SETS`` maps to ``None``; any other set is a defect
    in this module and is refused at import rather than written into a node.
    """
    assemblies = set(get_args(AssemblySet))
    out: dict[str, str | None] = {}
    for namespace, registry_set in REGISTRY_SET_OF_NAMESPACE.items():
        if registry_set in assemblies:
            out[namespace] = registry_set
        elif registry_set in NON_ASSEMBLY_REGISTRY_SETS:
            out[namespace] = None
        else:
            raise ValueError(
                f"namespace {namespace!r} is written in registry set "
                f"{registry_set!r}, which is neither an AssemblySet member nor "
                "listed in NON_ASSEMBLY_REGISTRY_SETS"
            )
    return out


HOST_GENOME_OF_NAMESPACE: dict[str, str | None] = _host_genome_of_namespace()
"""``GeneIdNamespace`` member -> the deposited assembly set its identifiers are written in,
or ``None`` when that set is not an assembly.

The ``host_genome`` property of every ``perturbation`` node (ontology unification G,
2026-10-15). A perturbation states its host as ``gene_namespace``, one identifier space
per deposited registry set (schema.py, P1); a ``genome`` node states the set it pins as
``assembly_set``, a member of the closed ``AssemblySet`` vocabulary or ``None`` for a
typed gap. The two are the same fact in two vocabularies, so this map projects the
namespace into the ``AssemblySet`` vocabulary and ``perturbation.host_genome =
genome.assembly_set`` is a value join. It is the assembly-set id and never the strain
string: BY4741, BY4742 and S288C are three ``genome`` nodes writing their identifiers
against the one S288C set, and a strain-keyed value would fragment the join across them
(review 3 finding 9).

``None`` is the honest value for ``scerevisiae_peter2018_pangenome_orf``: the Peter 2018
pangenome is a registry set and not an assembly (``NON_ASSEMBLY_REGISTRY_SETS``), no
``genome`` node pins it, and a Caudal 2024 record pins S288C for the names and
coordinates of its other perturbations. Before lane Q (2026-10-15) the map carried the
registry id ``peter2018_1011_assemblies`` for that namespace, a value no
``genome.assembly_set`` can hold, so the join could never resolve for the 79,016
pangenome-namespaced perturbations of the served Caudal store; it stayed latent only
because Caudal's conf has no perturbation lane. The node's blob keeps
``gene_namespace``, which is where a ``null`` ``host_genome`` is explained
(``tests/torchcell/adapters/test_host_genome_vocabulary.py``). A namespace outside the
map is a ``KeyError`` at generation, which is the honest failure: a new identifier
space is deposited in the registry first and named in ``REGISTRY_SET_OF_NAMESPACE``
second.
"""
VARIANT_CALL_LEAVES: Final = (VariantCallPerturbation, SpanDeletionCallPerturbation)
"""The gene-perturbation leaves written as ``sequence variant perturbation`` nodes.

The leaves that COMPOSE a ``GenomeVariantCall`` (a ``call`` field, #731): the
``VariantCallPerturbation`` family (locus and site calls) and
``SpanDeletionCallPerturbation``, which is a ``DeletionStrainPerturbation`` by class
(one locus removed entirely by a called span) and carries the call beside it. The rule
is the physical thing the leaf states, a called variant, not a host; the
union-to-label test in ``tests/torchcell/adapters/test_bacterial_graph_classes.py``
pins it to exactly the union members whose ``call`` field is a ``GenomeVariantCall``.
"""
CGROUP_MEMORY_CURRENT = "/sys/fs/cgroup/memory.current"
CGROUP_MEMORY_MAX = "/sys/fs/cgroup/memory.max"


def cgroup_memory_fraction() -> float:
    """Current cgroup v2 memory use as a fraction of the container's limit.

    Raises when the container has no memory limit (``memory.max`` is ``max``) or the
    cgroup files are absent: the memory-driven pool recycling needs a real limit to
    measure against, and running without one is a configuration error, not a case
    to fall back from.
    """
    with open(CGROUP_MEMORY_MAX) as fh:
        limit = fh.read().strip()
    if limit == "max":
        raise RuntimeError(
            "pool_memory_fraction needs a cgroup memory limit; memory.max is 'max'"
        )
    with open(CGROUP_MEMORY_CURRENT) as fh:
        current = int(fh.read().strip())
    return current / int(limit)


"""Phase names of the r3 single-pass traversals (one per adapter per kind)."""
"""Chunks a pool worker may handle before the pool is rebuilt with fresh workers.

Bounds a worker's heap, which ratchets up across chunks because CPython does not
return freed arenas to the OS. ``max_tasks_per_child`` would express this directly
but raises ValueError under the fork start method, and fork is what lets a worker
inherit the built dataset instead of re-importing and re-opening it.
"""


class CellAdapter:
    """Convert a cell experiment dataset into BioCypher nodes and edges for import."""

    def __init__(
        self,
        config: DictConfig,
        dataset: Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
        inprocess_max_records: int = 0,
    ):
        """Store config, dataset, and worker/chunk sizes for graph generation.

        Args:
            config: Hydra config holding the adapter's node and edge methods.
            dataset: Dataset whose items are converted to nodes and edges.
            process_workers: Number of processes for parallel chunk processing.
            io_workers: Number of workers used by the experiment data loader.
            chunk_size: Number of dataset items processed per chunk.
            loader_batch_size: Batch size used within each chunk; must not
                exceed ``chunk_size``.
            inprocess_max_records: Datasets with at most this many records run
                every chunked method in THIS process, with no worker pool and no
                loader children. 0 disables the path. On job 2032 a method cost
                about 30 s of fixed overhead (pool fork from a ~100 GB parent,
                loader forks, LMDB open, teardown) whatever the dataset size, so
                33 small datasets took 9.5 h for a median of 1,484 records each.
        """
        if loader_batch_size > chunk_size:
            raise ValueError(
                "chunk_size must be greater than or equal to loader_batch_size."
                "Our recommendation are chunk_size 2-3 order of magnitude in size."
            )
        self.config = config
        self.dataset = dataset
        self.process_workers = process_workers
        self.io_workers = io_workers
        self.chunk_size = chunk_size
        self.loader_batch_size = loader_batch_size
        self.inprocess_max_records = inprocess_max_records
        # r3: one traversal per adapter for every chunked node method (and one for
        # every chunked edge method) instead of one traversal per method. The
        # per-record work is identical; only the number of passes over the LMDB and
        # the pydantic rehydrations change. Set by the build script from the config.
        self.single_pass = False
        self._single_pass_methods: list[tuple[str, Callable[..., Any]]] = []
        # r5: when set, chunk workers render neo4j-admin rows themselves and return one
        # RenderedChunk per chunk; the build's FastCsvSink dedups and appends. None
        # keeps the BioCypherNode/Edge objects flowing to bc.write_nodes/write_edges.
        self.row_specs: RowSpecs | None = None
        self.chunks_per_worker = CHUNKS_PER_WORKER
        self.single_pass_chunk_budget_bytes = SINGLE_PASS_CHUNK_BUDGET_BYTES
        # r10: the in-process rule is by records only unless this is set; then a
        # dataset also has to fit in this many resolved bytes. Job 2959 ran Caudal
        # (943 records of 3 MB), Kemmeren (1,484 of 780 KB), Messner and Nadal-Ribelles
        # in-process on one core for 39 minutes of a 4 h build.
        self.inprocess_max_bytes = INPROCESS_MAX_BYTES
        # r10: yield chunk results as they complete instead of in submission order.
        # In order, the parent blocks on the oldest chunk and submits a replacement
        # only after consuming it, so one slow chunk idles the rest of the pool: job
        # 2959's Costanzo passes averaged 18 of 64 cores with peaks at 50.
        self.completion_order = False
        # r11: recycle a pool once the container's memory is above this fraction of
        # its cgroup limit (0 keeps the fixed chunks_per_worker groups).
        self.pool_memory_fraction = 0.0
        self._record_bytes: int | None = None
        self.event = 0
        wandb.init()
        self.log_method_table()
        wandb.log(
            {
                "current_adapter_dataset_name": self.dataset.name,
                "current_adapter_dataset_start_time": datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
            }
        )

        # Supported methods
        self.node_methods = [
            ("experiment reference", self._get_experiment_reference_nodes),
            ("genome", self._get_genome_nodes),
            ("experiment (chunked)", self._experiment_node),
            ("genotype (chunked)", self._genotype_node),
            ("segregant genotype (chunked)", self._segregant_genotype_node),
            # --- begin Hale 2024: a perturbation on a segregant background ---
            (
                "perturbed segregant genotype (chunked)",
                self._perturbed_segregant_genotype_node,
            ),
            ("segregant background (chunked)", self._segregant_background_node),
            # --- end Hale 2024 ---
            # --- begin Sadhu 2016: a diploid loss-of-heterozygosity mosaic ---
            ("diploid mosaic genotype (chunked)", self._diploid_mosaic_genotype_node),
            # --- end Sadhu 2016 ---
            ("perturbation (chunked)", self._perturbation_node),
            ("crispr construct (chunked)", self._crispr_construct_node),
            ("environment (chunked)", self._environment_node),
            ("environment reference", self._get_environment_reference_nodes),
            ("media (chunked)", self._media_node),
            ("media reference", self._get_media_reference_nodes),
            ("temperature (chunked)", self._temperature_node),
            ("temperature reference", self._get_temperature_reference_nodes),
            ("environment perturbation (chunked)", self._environment_perturbation_node),
            (
                "environment perturbation reference",
                self._get_environment_perturbation_reference_nodes,
            ),
            ("fitness phenotype (chunked)", self._fitness_phenotype_node),
            (
                "gene interaction phenotype (chunked)",
                self._gene_interaction_phenotype_node,
            ),
            (
                "gene essentiality phenotype (chunked)",
                self._gene_essentiality_phenotype_node,
            ),
            # --- begin #909: the graded essentiality sibling ---
            (
                "graded gene essentiality phenotype (chunked)",
                self._graded_gene_essentiality_phenotype_node,
            ),
            # --- end #909 ---
            (
                "synthetic lethality phenotype (chunked)",
                self._synthetic_lethality_phenotype_node,
            ),
            (
                "synthetic rescue phenotype (chunked)",
                self._synthetic_rescue_phenotype_node,
            ),
            ("calmorph phenotype (chunked)", self._calmorph_phenotype_node),
            (
                "microarray expression phenotype (chunked)",
                self._microarray_expression_phenotype_node,
            ),
            (
                "microarray expression score phenotype (chunked)",
                self._microarray_expression_score_phenotype_node,
            ),
            (  # issue #989
                "microarray expression ratio phenotype (chunked)",
                self._microarray_expression_ratio_phenotype_node,
            ),
            (  # issue #1608
                "single channel microarray expression phenotype (chunked)",
                self._single_channel_microarray_expression_phenotype_node,
            ),
            (  # Hackett 2020 (additive)
                "induction timecourse expression phenotype (chunked)",
                self._induction_timecourse_expression_phenotype_node,
            ),
            (
                "rnaseq expression phenotype (chunked)",
                self._rnaseq_expression_phenotype_node,
            ),
            (
                "pseudobulk expression phenotype (chunked)",
                self._pseudobulk_expression_phenotype_node,
            ),
            ("visual score phenotype (chunked)", self._visual_score_phenotype_node),
            ("metabolite phenotype (chunked)", self._metabolite_phenotype_node),
            (
                "protein abundance phenotype (chunked)",
                self._protein_abundance_phenotype_node,
            ),
            # --- begin #770: the protein fold-change family ---
            (
                "protein fold change phenotype (chunked)",
                self._protein_fold_change_phenotype_node,
            ),
            # --- end #770 ---
            (
                "environment response phenotype (chunked)",
                self._environment_response_phenotype_node,
            ),
            ("product titer phenotype (chunked)", self._product_titer_phenotype_node),
            (
                "specific productivity phenotype (chunked)",
                self._specific_productivity_phenotype_node,
            ),
            (
                "protein turnover phenotype (chunked)",
                self._protein_turnover_phenotype_node,
            ),
            # --- begin #1323: the mRNA turnover family ---
            ("mrna turnover phenotype (chunked)", self._mrna_turnover_phenotype_node),
            (
                "mrna turnover contrast phenotype (chunked)",
                self._mrna_turnover_contrast_phenotype_node,
            ),
            # --- end #1323 ---
            # --- begin #857: the protein synthesis-rate family ---
            (
                "protein synthesis rate phenotype (chunked)",
                self._protein_synthesis_rate_phenotype_node,
            ),
            # --- end #857 ---
            # --- begin #921: the phosphosite intensity family ---
            (
                "phosphosite intensity phenotype (chunked)",
                self._phosphosite_intensity_phenotype_node,
            ),
            # --- end #921 ---
            ("flux phenotype (chunked)", self._flux_phenotype_node),
            (
                "promoter activity phenotype (chunked)",
                self._promoter_activity_phenotype_node,
            ),
            (
                "pooled sort seq expression phenotype (chunked)",
                self._pooled_sort_seq_expression_phenotype_node,
            ),
            (
                "pooled barcode mpra phenotype (chunked)",
                self._pooled_barcode_mpra_phenotype_node,
            ),
            (
                "biosensor fluorescence phenotype (chunked)",
                self._biosensor_fluorescence_phenotype_node,
            ),
            # --- begin #1516: the protein fluorescence family ---
            (
                "protein fluorescence phenotype (chunked)",
                self._protein_fluorescence_phenotype_node,
            ),
            # --- end #1516 ---
            (
                "protein fragment complementation phenotype (chunked)",
                self._protein_fragment_complementation_phenotype_node,
            ),
            (
                "bacterial morphology phenotype (chunked)",
                self._bacterial_morphology_phenotype_node,
            ),
            (
                "mrna number fraction phenotype (chunked)",
                self._mrna_number_fraction_phenotype_node,
            ),
            (
                "fitness contrast phenotype (chunked)",
                self._fitness_contrast_phenotype_node,
            ),
            (
                "single cell expression phenotype (chunked)",
                self._single_cell_expression_phenotype_node,
            ),
            # --- begin urbonaite2021: the Drop-seq sibling leaf ---
            (
                "dropseq expression phenotype (chunked)",
                self._dropseq_expression_phenotype_node,
            ),
            # --- end urbonaite2021 ---
            # --- begin brettner2024: the SPLiT-seq sibling leaf ---
            (
                "splitseq expression phenotype (chunked)",
                self._splitseq_expression_phenotype_node,
            ),
            # --- end brettner2024 ---
            # --- begin De Chiara 2022: the life-cycle family ---
            ("life cycle phenotype (chunked)", self._life_cycle_phenotype_node),
            # --- end De Chiara 2022 ---
            (
                "genome architecture phenotype (chunked)",
                self._genome_architecture_phenotype_node,
            ),
            (
                "full length single cell expression phenotype (chunked)",
                self._full_length_single_cell_expression_phenotype_node,
            ),
            (
                "nucleosome position phenotype (chunked)",
                self._nucleosome_position_phenotype_node,
            ),
            # --- begin #1519: the two RPKM leaves (Weinberg 2016) ---
            (
                "ribosome footprint phenotype (chunked)",
                self._ribosome_footprint_phenotype_node,
            ),
            (
                "rnaseq rpkm expression phenotype (chunked)",
                self._rnaseq_rpkm_expression_phenotype_node,
            ),
            # --- end #1519 ---
            # --- begin Chong 2015 (#1459): the subcellular-localization leaf ---
            (
                "subcellular localization phenotype (chunked)",
                self._subcellular_localization_phenotype_node,
            ),
            # --- end Chong 2015 ---
            # --- begin Nagalakshmi 2008: log2 RNA-seq levels and transcript ends ---
            (
                "rnaseq log expression phenotype (chunked)",
                self._rnaseq_log_expression_phenotype_node,
            ),
            (
                "transcript boundary phenotype (chunked)",
                self._transcript_boundary_phenotype_node,
            ),
            # --- end Nagalakshmi 2008 ---
            (
                "single cell normalized expression phenotype (chunked)",
                self._single_cell_normalized_expression_phenotype_node,
            ),
            # --- begin Gasch 2001: the genomic-DNA comparison leaf ---
            (
                "microarray genomic dna ratio phenotype (chunked)",
                self._microarray_genomic_dna_ratio_phenotype_node,
            ),
            # --- end Gasch 2001 ---
            # --- begin Kaplan 2009 (#1630): the two MNase-seq leaves ---
            (
                "mnase nucleosome occupancy phenotype (chunked)",
                self._mnase_nucleosome_occupancy_phenotype_node,
            ),
            (
                "mnase mapped fragment phenotype (chunked)",
                self._mnase_mapped_fragment_phenotype_node,
            ),
            # --- end Kaplan 2009 ---
            (
                "fitness phenotype reference",
                self._get_fitness_phenotype_reference_nodes,
            ),
            (
                "gene interaction phenotype reference",
                self._get_gene_interaction_phenotype_reference_nodes,
            ),
            (
                "gene essentiality phenotype reference",
                self._get_gene_essentiality_phenotype_reference_nodes,
            ),
            # --- begin #909: the graded essentiality sibling ---
            (
                "graded gene essentiality phenotype reference",
                self._get_graded_gene_essentiality_phenotype_reference_nodes,
            ),
            # --- end #909 ---
            (
                "synthetic lethality phenotype reference",
                self._get_synthetic_lethality_phenotype_reference_nodes,
            ),
            (
                "synthetic rescue phenotype reference",
                self._get_synthetic_rescue_phenotype_reference_nodes,
            ),
            (
                "calmorph phenotype reference",
                self._get_calmorph_phenotype_reference_nodes,
            ),
            (
                "microarray expression phenotype reference",
                self._get_microarray_expression_phenotype_reference_nodes,
            ),
            (
                "microarray expression score phenotype reference",
                self._get_microarray_expression_score_phenotype_reference_nodes,
            ),
            (  # issue #989
                "microarray expression ratio phenotype reference",
                self._get_microarray_expression_ratio_phenotype_reference_nodes,
            ),
            (  # issue #1608
                "single channel microarray expression phenotype reference",
                self._get_single_channel_microarray_expression_phenotype_reference_nodes,
            ),
            (  # Hackett 2020 (additive)
                "induction timecourse expression phenotype reference",
                self._get_induction_timecourse_expression_phenotype_reference_nodes,
            ),
            (
                "rnaseq expression phenotype reference",
                self._get_rnaseq_expression_phenotype_reference_nodes,
            ),
            (
                "pseudobulk expression phenotype reference",
                self._get_pseudobulk_expression_phenotype_reference_nodes,
            ),
            (
                "visual score phenotype reference",
                self._get_visual_score_phenotype_reference_nodes,
            ),
            (
                "metabolite phenotype reference",
                self._get_metabolite_phenotype_reference_nodes,
            ),
            (
                "protein abundance phenotype reference",
                self._get_protein_abundance_phenotype_reference_nodes,
            ),
            # --- begin #770: the protein fold-change family ---
            (
                "protein fold change phenotype reference",
                self._get_protein_fold_change_phenotype_reference_nodes,
            ),
            # --- end #770 ---
            (
                "environment response phenotype reference",
                self._get_environment_response_phenotype_reference_nodes,
            ),
            (
                "product titer phenotype reference",
                self._get_product_titer_phenotype_reference_nodes,
            ),
            (
                "specific productivity phenotype reference",
                self._get_specific_productivity_phenotype_reference_nodes,
            ),
            (
                "protein turnover phenotype reference",
                self._get_protein_turnover_phenotype_reference_nodes,
            ),
            # --- begin #1323: the mRNA turnover family ---
            (
                "mrna turnover phenotype reference",
                self._get_mrna_turnover_phenotype_reference_nodes,
            ),
            (
                "mrna turnover contrast phenotype reference",
                self._get_mrna_turnover_contrast_phenotype_reference_nodes,
            ),
            # --- end #1323 ---
            # --- begin #857: the protein synthesis-rate family ---
            (
                "protein synthesis rate phenotype reference",
                self._get_protein_synthesis_rate_phenotype_reference_nodes,
            ),
            # --- end #857 ---
            # --- begin #921: the phosphosite intensity family ---
            (
                "phosphosite intensity phenotype reference",
                self._get_phosphosite_intensity_phenotype_reference_nodes,
            ),
            # --- end #921 ---
            ("flux phenotype reference", self._get_flux_phenotype_reference_nodes),
            (
                "promoter activity phenotype reference",
                self._get_promoter_activity_phenotype_reference_nodes,
            ),
            (
                "pooled sort seq expression phenotype reference",
                self._get_pooled_sort_seq_expression_phenotype_reference_nodes,
            ),
            (
                "pooled barcode mpra phenotype reference",
                self._get_pooled_barcode_mpra_phenotype_reference_nodes,
            ),
            (
                "biosensor fluorescence phenotype reference",
                self._get_biosensor_fluorescence_phenotype_reference_nodes,
            ),
            # --- begin #1516: the protein fluorescence family ---
            (
                "protein fluorescence phenotype reference",
                self._get_protein_fluorescence_phenotype_reference_nodes,
            ),
            # --- end #1516 ---
            (
                "protein fragment complementation phenotype reference",
                self._get_protein_fragment_complementation_phenotype_reference_nodes,
            ),
            (
                "bacterial morphology phenotype reference",
                self._get_bacterial_morphology_phenotype_reference_nodes,
            ),
            (
                "mrna number fraction phenotype reference",
                self._get_mrna_number_fraction_phenotype_reference_nodes,
            ),
            (
                "fitness contrast phenotype reference",
                self._get_fitness_contrast_phenotype_reference_nodes,
            ),
            (
                "single cell expression phenotype reference",
                self._get_single_cell_expression_phenotype_reference_nodes,
            ),
            # --- begin urbonaite2021: the Drop-seq sibling leaf ---
            (
                "dropseq expression phenotype reference",
                self._get_dropseq_expression_phenotype_reference_nodes,
            ),
            # --- end urbonaite2021 ---
            # --- begin brettner2024: the SPLiT-seq sibling leaf ---
            (
                "splitseq expression phenotype reference",
                self._get_splitseq_expression_phenotype_reference_nodes,
            ),
            # --- end brettner2024 ---
            # --- begin De Chiara 2022: the life-cycle family ---
            (
                "life cycle phenotype reference",
                self._get_life_cycle_phenotype_reference_nodes,
            ),
            # --- end De Chiara 2022 ---
            (
                "genome architecture phenotype reference",
                self._get_genome_architecture_phenotype_reference_nodes,
            ),
            (
                "full length single cell expression phenotype reference",
                self._get_full_length_single_cell_expression_phenotype_reference_nodes,
            ),
            (
                "nucleosome position phenotype reference",
                self._get_nucleosome_position_phenotype_reference_nodes,
            ),
            # --- begin #1519: the two RPKM leaves (Weinberg 2016) ---
            (
                "ribosome footprint phenotype reference",
                self._get_ribosome_footprint_phenotype_reference_nodes,
            ),
            (
                "rnaseq rpkm expression phenotype reference",
                self._get_rnaseq_rpkm_expression_phenotype_reference_nodes,
            ),
            # --- end #1519 ---
            # --- begin Chong 2015 (#1459): the subcellular-localization leaf ---
            (
                "subcellular localization phenotype reference",
                self._get_subcellular_localization_phenotype_reference_nodes,
            ),
            # --- end Chong 2015 ---
            # --- begin Nagalakshmi 2008: log2 RNA-seq levels and transcript ends ---
            (
                "rnaseq log expression phenotype reference",
                self._get_rnaseq_log_expression_phenotype_reference_nodes,
            ),
            (
                "transcript boundary phenotype reference",
                self._get_transcript_boundary_phenotype_reference_nodes,
            ),
            # --- end Nagalakshmi 2008 ---
            (
                "single cell normalized expression phenotype reference",
                self._get_single_cell_normalized_expression_phenotype_reference_nodes,
            ),
            # --- begin Gasch 2001: the genomic-DNA comparison leaf ---
            (
                "microarray genomic dna ratio phenotype reference",
                self._get_microarray_genomic_dna_ratio_phenotype_reference_nodes,
            ),
            # --- end Gasch 2001 ---
            # --- begin Kaplan 2009 (#1630): the two MNase-seq leaves ---
            (
                "mnase nucleosome occupancy phenotype reference",
                self._get_mnase_nucleosome_occupancy_phenotype_reference_nodes,
            ),
            (
                "mnase mapped fragment phenotype reference",
                self._get_mnase_mapped_fragment_phenotype_reference_nodes,
            ),
            # --- end Kaplan 2009 ---
            ("dataset", self._get_dataset_nodes),
            ("publication (chunked)", self._publication_node),
        ]
        self.edge_methods = [
            (
                "experiment reference to dataset",
                self._get_experiment_reference_to_dataset_edges,
            ),
            ("experiment to dataset (chunked)", self._experiment_to_dataset_edge),
            (
                "experiment reference to experiment (chunked)",
                self._experiment_reference_to_experiment_edge,
            ),
            ("genotype to experiment (chunked)", self._genotype_to_experiment_edge),
            (
                "perturbation to genotype (chunked)",
                self._perturbation_to_genotype_edges,
            ),
            # The host-genome edge is OFF in every conf (ontology unification G): the
            # `host_genome` property is the mandatory join key, and this edge adds a
            # row per perturbation per record, the order of `perturbation member of`
            # (47.3 M rows in the job 4901 partial). A conf opts in by listing it.
            ("perturbation to genome (chunked)", self._perturbation_to_genome_edges),
            # --- begin Hale 2024 ---
            (
                "segregant background to genotype (chunked)",
                self._segregant_background_to_genotype_edge,
            ),
            # --- end Hale 2024 ---
            (
                "crispr construct to perturbation (chunked)",
                self._crispr_construct_to_perturbation_edges,
            ),
            (
                "environment to experiment (chunked)",
                self._environment_to_experiment_edge,
            ),
            (
                "environment to experiment reference",
                self._get_environment_to_experiment_reference_edges,
            ),
            ("phenotype to experiment (chunked)", self._phenotype_to_experiment_edge),
            ("media to environment (chunked)", self._media_to_environment_edge),
            (
                "temperature to environment (chunked)",
                self._temperature_to_environment_edge,
            ),
            (
                "environment perturbation to environment (chunked)",
                self._environment_perturbation_to_environment_edges,
            ),
            (
                "environment perturbation to environment reference",
                self._get_environment_perturbation_to_environment_reference_edges,
            ),
            (
                "genome to experiment reference",
                self._get_genome_to_experiment_reference_edges,
            ),
            (
                "phenotype to experiment reference",
                self._get_phenotype_to_experiment_reference_edges,
            ),
            (
                "publication to experiment (chunked)",
                self._publication_to_experiment_edge,
            ),
        ]

    def log_method_table(self) -> None:
        """Log a wandb table summarizing the configured node and edge methods."""
        methods: list[Iterable[Any]] = []
        simulated_event_counter = 0
        for method in (
            self.config.cell_adapter.node_methods
            + self.config.cell_adapter.edge_methods
        ):
            simulated_event_counter += 1
            method_name = method["method_name"]
            data_type = (
                "node" if method in self.config.cell_adapter.node_methods else "edge"
            )

            if "(chunked)" in method_name:
                if "memory_reduction_factor" in method:
                    memory_reduction_factor = method["memory_reduction_factor"]
                else:
                    memory_reduction_factor = 1.0
            else:
                memory_reduction_factor = float("nan")

            method_info = [
                simulated_event_counter,
                method_name,
                data_type,
                memory_reduction_factor,
            ]
            methods.append(method_info)

        columns: list[str | int] = [
            "event",
            "method",
            "data_type",
            "memory_reduction_factor",
        ]
        method_table = wandb.Table(columns=columns, data=methods)
        wandb.log({f"{self.dataset.name}_method_table": method_table})

    def get_data_by_type(
        self,
        chunk_processing_func: Callable[..., Any],
        method_name: str,
        is_edge: bool = False,
    ) -> Iterator[Any]:
        """Yield processed data by chunking the dataset and mapping over processes.

        Submission is windowed: at most ``process_workers + 2`` chunks are in flight,
        and a new one is submitted only as an earlier result is consumed. Results are
        still yielded in submission order, so callers see no behavioral change.

        The window is what keeps peak memory a function of chunk size rather than
        dataset size. Submitting every chunk up front lets workers run arbitrarily far
        ahead of the consumer, and because results are yielded in order, each finished
        chunk is held in this process until its turn -- for a 20.7M-record dataset at
        chunk_size 1e5 that is 207 results of ~1 GB each. Job 1543 died that way, with
        a worker's fork for its loader failing ENOMEM against the container's limit.

        The window bounds what THIS process holds; ``CHUNKS_PER_WORKER`` bounds what a
        worker holds, by rebuilding the pool every group of chunks. Job 1545 needed both:
        windowed but long-lived workers still ratcheted to 38-50 GB of heap apiece.
        """
        memory_reduction_factor = self.get_memory_reduction_factor(method_name, is_edge)
        chunk_size = int(self.chunk_size * memory_reduction_factor)
        if method_name in (SINGLE_PASS_NODES, SINGLE_PASS_EDGES):
            record_bytes = self._estimate_record_bytes()
            budget_chunk = max(
                SINGLE_PASS_MIN_CHUNK,
                self.single_pass_chunk_budget_bytes // record_bytes,
            )
            if budget_chunk < chunk_size:
                log.info(
                    "single-pass chunk %d -> %d records (%d resolved bytes per record)",
                    chunk_size,
                    budget_chunk,
                    record_bytes,
                )
                chunk_size = budget_chunk

        # Small datasets: one chunk, this process, no forks. The whole dataset is
        # the chunk, and data_chunker's in-process branch iterates it directly. With
        # inprocess_max_bytes set, "small" also means small in resolved bytes, so a
        # dataset of a few hundred multi-MB expression records goes to the pool.
        inprocess = 0 < len(self.dataset) <= self.inprocess_max_records
        if inprocess and self.inprocess_max_bytes > 0:
            inprocess = (
                len(self.dataset) * self._estimate_record_bytes()
                <= self.inprocess_max_bytes
            )
        if inprocess:
            whole = self.dataset[0 : len(self.dataset)]
            self.dataset.close_lmdb()
            yield from chunk_processing_func(whole, method_name, inprocess=True)
            return

        # Every chunk view is built BEFORE the first submission, and the dataset's LMDB
        # environment is closed once afterwards, so that no chunk is ever built while
        # submissions are in flight. Dataset.__getitem__ routes through len(), which
        # opens that environment and closes it again, and executor.submit() hands the
        # call item to a feeder THREAD that pickles it asynchronously -- the call item
        # holds a bound adapter method, hence the dataset. Interleaving the two lets the
        # feeder pickle a dataset whose env is transiently open, which raises
        # "TypeError: cannot pickle 'Environment' object" (job 1544, four minutes into
        # DmfCostanzo2016Adapter's environment method, after three methods had passed).
        data_chunks = [
            self.dataset[i : i + chunk_size]
            for i in range(0, len(self.dataset), chunk_size)
        ]
        self.dataset.close_lmdb()

        # Chunks are handed out in groups, one pool per group, so that no worker
        # outlives CHUNKS_PER_WORKER tasks. Pool workers are otherwise reused for the
        # method's whole traversal, and CPython does not return freed arenas to the OS,
        # so a worker's heap ratchets up across the chunks it handles. Job 1545 was
        # measured mid-hang with worker heaps at 38-50 GB each (read off the
        # Shared_Dirty of their forked loader children) against a 400 GB container, six
        # OOM kills, and 316 GB of anon memory. Recycling caps that at roughly one
        # group's working set. The group is a multiple of the pool size, so a 414-chunk
        # method rebuilds the pool ~7 times rather than paying a fork storm.
        # r6: the group size is the knob. Job 2889's telemetry (Costanzo, 30 workers,
        # 6,250-record chunks) shows a 47 s cycle: the pool fills memory to the cgroup
        # cap, is torn down, and the container sits at 3 to 10 cores for about 15 s
        # while the next pool forks. With the byte-budgeted chunks the groups would be
        # 2.7x shorter still, so chunks_per_worker (default CHUNKS_PER_WORKER) sets it.
        group_size = self.process_workers * self.chunks_per_worker
        remaining = iter(data_chunks)

        def pool_chunks() -> Iterator[Any]:
            """The chunks one pool handles: at most group_size, fewer under memory pressure.

            r11: with ``pool_memory_fraction`` set, a pool stops taking chunks once the
            container's cgroup memory is above that fraction of its limit (checked at
            each submission after every worker has had one chunk), so the group size
            follows the box instead of a fixed count. Job 3067's telemetry: live
            workers retain about 1 GB per chunk handled and only the pool teardown
            releases it; at 22 workers x 8 chunks that crossed 96 GB in 89 s, while
            22 x 2 peaked near 57 GB per group.
            """
            n = 0
            for chunk in remaining:
                yield chunk
                n += 1
                if n >= group_size:
                    return
                if (
                    self.pool_memory_fraction > 0
                    and n >= self.process_workers
                    and cgroup_memory_fraction() >= self.pool_memory_fraction
                ):
                    log.info(
                        "pool recycled at %d chunks: cgroup memory at %.2f of its limit",
                        n,
                        cgroup_memory_fraction(),
                    )
                    return

        while True:
            group = pool_chunks()
            first = next(group, None)
            if first is None:
                break
            group = chain([first], group)
            # Move everything currently reachable into the GC's permanent generation
            # before forking this group's pool. Workers inherit the parent's heap
            # copy-on-write, but one collection inside a worker traverses every tracked
            # object and writes to its header, so those pages turn private per worker.
            # Measured with a 3.05 GB parent heap: one trivial worker privatized 1.08 GB
            # and six privatized 6.50 GB; with gc.freeze() first, every worker stayed at
            # 0.00 GB. On the real genotype method with a ballasted parent, peak private
            # across 41 processes went 46.2 GB -> 3.4 GB, which extrapolates to 168 GB ->
            # 12 GB at 29 workers. That gap is what killed jobs 1545, 1552 and 1553.
            #
            # This runs per group, not once: the parent keeps allocating (BioCypher's
            # write buffers above all), and each group forks a fresh pool, so anything
            # allocated since the last freeze would otherwise be privatized by the next
            # group's workers.
            gc.collect()
            gc.freeze()

            def submit_next(
                executor: ProcessPoolExecutor, group: Iterator[Any] = group
            ) -> Future[Any] | None:
                """Submit the next chunk, or None once the group is fully submitted."""
                chunk = next(group, None)
                if chunk is None:
                    return None
                return executor.submit(chunk_processing_func, chunk, method_name)

            with ProcessPoolExecutor(max_workers=self.process_workers) as executor:
                in_flight: deque[Future[Any]] = deque()
                for _ in range(self.process_workers + 2):
                    future = submit_next(executor)
                    if future is None:
                        break
                    in_flight.append(future)
                if self.completion_order:
                    # r10: consume whichever chunk finishes first and refill at once,
                    # so the window stays full and no worker waits on the oldest chunk.
                    # Row order across chunks then depends on timing; the writer dedups
                    # by id, and the import does not depend on row order.
                    pending: set[Future[Any]] = set(in_flight)
                    while pending:
                        done, pending = wait(pending, return_when=FIRST_COMPLETED)
                        for finished in done:
                            yield from finished.result()
                            future = submit_next(executor)
                            if future is not None:
                                pending.add(future)
                    continue
                while in_flight:
                    yield from in_flight.popleft().result()
                    future = submit_next(executor)
                    if future is not None:
                        in_flight.append(future)

    def data_chunker(  # type: ignore[misc]  # in-class decorator factory; first arg is the wrapped method, not self
        data_creation_logic: Callable[..., Any],
    ) -> Callable[..., list[Any]]:
        """Wrap a chunk handler so it loads, transforms, and collects each item."""

        @wraps(data_creation_logic)
        def decorator(
            self: "CellAdapter",
            data_chunk: Any,
            method_name: str,
            inprocess: bool = False,
        ) -> list[Any]:
            if inprocess:
                datas_inproc: list[Any] = []
                for i in range(len(data_chunk)):
                    transformed = data_chunk.transform_item(data_chunk[i])
                    out = data_creation_logic(self, transformed, method_name)
                    if isinstance(out, list):
                        datas_inproc.extend(out)
                    else:
                        datas_inproc.append(out)
                data_chunk.close_lmdb()
                return self._pack_chunk(datas_inproc)
            memory_reduction_factor = self.get_memory_reduction_factor(method_name)
            loader_batch_size = int(self.loader_batch_size * memory_reduction_factor)
            # loader_batch_size = self.loader_batch_size
            data_loader = CpuExperimentLoaderMultiprocessing(
                data_chunk, batch_size=loader_batch_size, num_workers=self.io_workers
            )
            datas = []
            # close() in a finally so an error inside the loop tears the loader's
            # worker processes down instead of orphaning them. Orphaned non-daemon
            # workers block interpreter shutdown, which -- when this runs inside a
            # ProcessPoolExecutor worker -- prevents the worker from ever returning
            # the exception, turning a clean crash into a silent Queue "deadlock".
            try:
                for batch in tqdm(data_loader):
                    for data in batch:
                        transformed_data = data_chunk.transform_item(data)
                        data = data_creation_logic(self, transformed_data, method_name)
                        if isinstance(data, list):
                            datas.extend(data)
                        else:
                            datas.append(data)
            finally:
                data_loader.close()
            return self._pack_chunk(datas)

        return decorator

    def _estimate_record_bytes(self, samples: int = 64) -> int:
        """Median JSON size of a resolved record, from evenly spaced samples (cached)."""
        if self._record_bytes is not None:
            return self._record_bytes
        n = len(self.dataset)
        step = max(1, n // samples)
        sizes = sorted(
            len(json.dumps(self.dataset[i], default=str)) for i in range(0, n, step)
        )
        # get() leaves the LMDB environment open. A full dataset closes it again on
        # the next slice (its len() runs through indices()), but a subset view has
        # stored indices, so every chunk view below would shallow-copy the open
        # environment and the pool's feeder could not pickle it (jobs 2918-2921,
        # Costanzo capped to 2M: "cannot pickle 'Environment' object").
        self.dataset.close_lmdb()
        self._record_bytes = max(1, sizes[len(sizes) // 2])
        return self._record_bytes

    def __getstate__(self) -> dict[str, Any]:
        """Pickle for a pool task WITHOUT the parent's per-record indexes.

        Every chunk task pickles the bound chunk method, hence this adapter, hence
        ``self.dataset``, and the worker only reads records through the chunk view it
        is handed. Two caches on the dataset are per-record and must not travel:

        - ``_indices``: a subset view (a capped or prefiltered build, the benchmark
          ladder) carries the whole index list, 2M entries and 10 MB per task
          (``experiments/tcdb-002-build-speed/scripts/worker_heap_ratchet.py``).
        - ``_experiment_reference_index``: the reference node method runs in the
          parent before the chunked pass and caches one member index per record, so
          every Costanzo task carried 20.7M integers, 103.5 MB, which the loader's
          per-chunk ``gc.freeze`` then pinned in the worker: 0.85 GB retained per
          chunk per worker, released only by the pool teardown; with it dropped the
          worker stays flat at 0.38 GB
          (``experiments/tcdb-002-build-speed/scripts/pool_worker_retention.py``).
        """
        state = self.__dict__.copy()
        shipped = copy.copy(state["dataset"])
        shipped._indices = None
        shipped._experiment_reference_index = None
        state["dataset"] = shipped
        return state

    def _pack_chunk(self, datas: list[Any]) -> list[Any]:
        """Return a chunk's output as objects, or as one RenderedChunk when rendering."""
        if self.row_specs is None:
            return datas
        return [RenderedChunk.from_rows(datas, self.row_specs)]

    def get_memory_reduction_factor(
        self, method_name: str, is_edge: bool = False
    ) -> float:
        """Return the configured memory reduction factor for a method (default 1.0).

        The single-pass method carries every chunked method's output per record, so
        its factor is the smallest configured factor divided by the number of
        methods folded in: a chunk then holds about as much as one method's chunk did.
        """
        if method_name in (SINGLE_PASS_NODES, SINGLE_PASS_EDGES):
            factors = [
                self.get_memory_reduction_factor(name, is_edge)
                for name, _ in self._single_pass_methods
            ]
            return min(factors) / len(factors)
        method_list = (
            self.config.cell_adapter.edge_methods
            if is_edge
            else self.config.cell_adapter.node_methods
        )
        for method in method_list:
            if method["method_name"] == method_name:
                return cast(float, method.get("memory_reduction_factor", 1.0))
        return 1.0

    @data_chunker
    def _all_chunked(self, data: dict[str, Any], method_name: str) -> list[Any]:
        """Apply every folded chunked method to one record (single-pass body)."""
        out: list[Any] = []
        for _, method in self._single_pass_methods:
            # ``__wrapped__`` is the undecorated per-record function that
            # data_chunker wrapped; calling it directly skips a nested loader.
            result = cast(Any, method).__wrapped__(self, data, method_name)
            if isinstance(result, list):
                out.extend(result)
            else:
                out.append(result)
        return out

    def _yield_methods(
        self,
        methods: list[tuple[str, Callable[..., Any]]],
        config_methods: Any,
        kind: str,
    ) -> Iterator[Any]:
        """Run the enabled methods of one kind, per method or as a single pass."""
        enabled = [
            (name, method)
            for name, method in methods
            if name in [i["method_name"] for i in config_methods]
        ]
        chunked = [(n, m) for n, m in enabled if not m.__name__.startswith("_get_")]
        for method_name, method in enabled:
            if self.single_pass and not method.__name__.startswith("_get_"):
                continue
            log.info(f"Running: {method_name}")
            BuildPhase.set(type(self).__name__, method_name, kind)
            if method.__name__.startswith("_get_"):
                yield from method()
            else:
                yield from self.get_data_by_type(
                    method, method_name, is_edge=kind == "edge"
                )
            self.event += 1
            wandb.log({"event": self.event, "method": method_name, "type": kind})
        if self.single_pass and chunked:
            pass_name = SINGLE_PASS_NODES if kind == "node" else SINGLE_PASS_EDGES
            self._single_pass_methods = chunked
            log.info(f"Running: {pass_name} ({len(chunked)} methods folded)")
            BuildPhase.set(type(self).__name__, pass_name, kind)
            yield from self.get_data_by_type(
                self._all_chunked, pass_name, is_edge=kind == "edge"
            )
            self.event += 1
            wandb.log({"event": self.event, "method": pass_name, "type": kind})

    def get_nodes(self) -> Iterator[BioCypherNode]:
        """Yield BioCypher nodes from every enabled node method in config order."""
        yield from self._yield_methods(
            self.node_methods, self.config.cell_adapter.node_methods, "node"
        )

    def get_edges(self) -> Iterator[BioCypherEdge]:
        """Yield BioCypher edges from every enabled edge method in config order."""
        yield from self._yield_methods(
            self.edge_methods, self.config.cell_adapter.edge_methods, "edge"
        )

    @property
    def supported_node_methods(self) -> list[str]:
        """Return the names of all registered node methods."""
        return [method_name for method_name, _ in self.node_methods]

    @property
    def supported_edge_methods(self) -> list[str]:
        """Return the names of all registered edge methods."""
        return [method_name for method_name, _ in self.edge_methods]

    # nodes
    def _get_experiment_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        for i, data in tqdm(enumerate(self.dataset.experiment_reference_index)):
            experiment_ref_id = hashlib.sha256(
                json.dumps(data.reference.model_dump()).encode("utf-8")
            ).hexdigest()
            node = BioCypherNode(
                node_id=experiment_ref_id,
                preferred_id="experiment reference",
                node_label="experiment reference",
                properties={"serialized_data": json.dumps(data.reference.model_dump())},
            )
            nodes.append(node)
        return nodes

    def _get_genome_nodes(self) -> list[BioCypherNode]:
        """One genome node per distinct reference genome.

        ``serialized_data`` is the whole ``genome_reference.model_dump()``, so a
        ``StrainReferenceGenome``'s typed ``background`` rides along in full: its
        ``alleles`` AND its ``integrations`` (the cassettes an engineered host carries at
        a named site) are in the blob with no per-field adapter change, which is how the
        background has always reached the graph. ``species``, ``strain`` and
        ``assembly_set`` are the queryable scalars.

        ``assembly_set`` is the deposited set the reference pins (the registry id an
        ``AssemblyReferenceGenome`` states; P2 of the ontology unification declares it
        on every ``ReferenceGenome``, set or typed gap), the value every ``perturbation``
        node's ``host_genome`` joins on. A reference that states none projects ``None``:
        the host is not invented from the strain string.
        """
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            genome_reference = data.reference.genome_reference
            genome_id = hashlib.sha256(
                json.dumps(genome_reference.model_dump()).encode("utf-8")
            ).hexdigest()
            if genome_id not in seen_node_ids:
                seen_node_ids.add(genome_id)
                node = BioCypherNode(
                    node_id=genome_id,
                    preferred_id="genome",
                    node_label="genome",
                    properties={
                        "species": genome_reference.species,
                        "strain": genome_reference.strain,
                        "assembly_set": self._assembly_set_of(genome_reference),
                        "serialized_data": json.dumps(genome_reference.model_dump()),
                    },
                )
                nodes.append(node)
        return nodes

    @staticmethod
    def _assembly_set_of(genome_reference: Any) -> str | None:
        """The registry id of the assembly set a reference genome pins, or ``None``.

        Read off the ``assembly_set`` field where the reference declares one
        (``AssemblyReferenceGenome`` today, every ``ReferenceGenome`` under P2) and
        ``None`` where it declares none or carries a typed gap in its place. The value is
        the registry id itself, which is what ``HOST_GENOME_OF_NAMESPACE`` projects every
        perturbation's namespace into, so the join needs no second vocabulary.
        """
        assembly_set = getattr(genome_reference, "assembly_set", None)
        return assembly_set if isinstance(assembly_set, str) else None

    @staticmethod
    def _genome_node_id(genome_reference: Any) -> str:
        """The ``genome`` node id: sha256 of the reference genome's dump, as the node uses."""
        return hashlib.sha256(
            json.dumps(genome_reference.model_dump()).encode("utf-8")
        ).hexdigest()

    @data_chunker
    def _experiment_node(
        self, data: dict[str, Any], method_name: str
    ) -> list[BioCypherNode]:
        """The Experiment node plus the interned constants its blob points to.

        The node id is the sha256 of the fully inlined record, as before. The blob
        written to ``serialized_data`` replaces the large sub-objects (environment,
        segregant genotype) with ``{"$ref": <id>}`` pointers and emits each pointed-to
        constant as an ``interned constant`` node once per record; the sink dedups
        nodes by id, so a dataset's constant environment is written once
        (torchcell/datamodels/interned_constant.py).
        """
        dump = data["experiment"].model_dump()
        experiment_id = hashlib.sha256(json.dumps(dump).encode("utf-8")).hexdigest()
        pointered, constants = split_experiment_dump(dump)
        nodes = [
            BioCypherNode(
                node_id=experiment_id,
                preferred_id="experiment",
                node_label="experiment",
                properties={"serialized_data": json.dumps(pointered)},
            )
        ]
        # Literal label: the ontology coherence check reads emitted labels from the
        # source statically (torchcell/datamodels/ontology_checks.py).
        for ref, kind, payload in constants:
            nodes.append(
                BioCypherNode(
                    node_id=ref,
                    preferred_id="interned constant",
                    node_label="interned constant",
                    properties={"kind": kind, "serialized_data": payload},
                )
            )
        return nodes

    # --- No serialized_data on sub-object nodes ---
    # Genotype, segregant genotype, perturbation, crispr construct, environment
    # perturbation and every phenotype node carry ONLY their queryable scalar
    # properties. Their full typed record is a sub-object of the experiment record,
    # so it is already held byte for byte in the Experiment blob (or the interned
    # constant it points to); a reference-side phenotype or environment perturbation
    # is likewise inside the experiment reference blob. The node id is still the
    # sha256 of the sub-object's model_dump, so ids and edges are unchanged.

    @data_chunker
    def _genotype_node(self, data: dict[str, Any], method_name: str) -> BioCypherNode:
        genotype = data["experiment"].genotype
        genotype_id = hashlib.sha256(
            json.dumps(genotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=genotype_id,
            preferred_id="genotype",
            node_label="genotype",
            properties={
                "systematic_gene_names": genotype.systematic_gene_names,
                "perturbed_gene_names": genotype.perturbed_gene_names,
                "perturbation_types": genotype.perturbation_types,
            },
        )

    # --- Segregant genotypes (haplotype mosaics; a sibling of Genotype) ---
    # A SegregantGenotype has no gene-keyed perturbations, so it gets its own node
    # method (never a branch inside _genotype_node, which every served dataset
    # fingerprints). The node id is the sha256 of the whole model_dump, hashed once;
    # the blocks travel in the Experiment blob's interned-constant genotype.

    @staticmethod
    def _segregant_genotype_node_from(genotype: Any) -> BioCypherNode:
        genotype_id = hashlib.sha256(
            json.dumps(genotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=genotype_id,
            preferred_id="segregant genotype",
            node_label="segregant genotype",
            properties={
                "cross": genotype.cross,
                "segregant_id": genotype.segregant_id,
                "parent_1": genotype.parent_1.name,
                "parent_2": genotype.parent_2.name,
                "n_blocks": len(genotype.blocks),
            },
        )

    @data_chunker
    def _segregant_genotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        return self._segregant_genotype_node_from(data["experiment"].genotype)

    # --- Diploid mosaic genotypes (Sadhu 2016; a sibling of Genotype) ---
    # A DiploidMosaicGenotype is a three-state (0, 1 or 2 copies of parent 2) marker
    # mosaic of a diploid line derived from a two-parent hybrid, with the designed cut
    # it was derived with. It has no gene-keyed perturbations and no segregant id, so
    # it gets its own node method and label (never a branch inside _genotype_node or
    # _segregant_genotype_node, which served datasets fingerprint). The node id is the
    # sha256 of the whole model_dump; the blocks travel in the Experiment blob's
    # interned-constant genotype. The cut is projected as three scalars that are null
    # for a line with no stated cut.

    @staticmethod
    def _diploid_mosaic_genotype_node_from(genotype: Any) -> BioCypherNode:
        genotype_id = hashlib.sha256(
            json.dumps(genotype.model_dump()).encode("utf-8")
        ).hexdigest()
        cut = genotype.directed_break
        return BioCypherNode(
            node_id=genotype_id,
            preferred_id="diploid mosaic genotype",
            node_label="diploid mosaic genotype",
            properties={
                "cross": genotype.cross,
                "line_id": genotype.line_id,
                "parent_1": genotype.parent_1.name,
                "parent_2": genotype.parent_2.name,
                "n_blocks": len(genotype.blocks),
                "directed_break_chromosome": None if cut is None else cut.chromosome,
                "directed_break_position": None if cut is None else cut.position,
                "directed_break_cut_parent": None if cut is None else cut.cut_parent,
            },
        )

    @data_chunker
    def _diploid_mosaic_genotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        return self._diploid_mosaic_genotype_node_from(data["experiment"].genotype)

    # --- Perturbed segregant genotypes (Hale 2024; a sibling of Genotype) ---
    # A PerturbedSegregantGenotype is a segregant mosaic PLUS designed gene-keyed
    # perturbations. Its own node carries both halves' queryable scalars (the cross and
    # segregant of the background, the gene lists of the perturbations), so a gene-keyed
    # query that reaches it also sees it is not an S288C derivative. The background is
    # ALSO emitted as the plain ``segregant genotype`` node it is (id = sha256 of its
    # dump), joined by ``segregant background of``, so every perturbation measured on one
    # segregant hangs off one shared background node. ``perturbation (chunked)`` and the
    # CRISPR construct methods read ``genotype.perturbations`` and work unchanged.

    @staticmethod
    def _perturbed_segregant_genotype_node_from(genotype: Any) -> BioCypherNode:
        genotype_id = hashlib.sha256(
            json.dumps(genotype.model_dump()).encode("utf-8")
        ).hexdigest()
        background = genotype.background
        return BioCypherNode(
            node_id=genotype_id,
            preferred_id="perturbed segregant genotype",
            node_label="perturbed segregant genotype",
            properties={
                "cross": background.cross,
                "segregant_id": background.segregant_id,
                "background_role": genotype.background_role,
                "parent_1": background.parent_1.name,
                "parent_2": background.parent_2.name,
                "n_blocks": len(background.blocks),
                "systematic_gene_names": genotype.systematic_gene_names,
                "perturbed_gene_names": genotype.perturbed_gene_names,
                "perturbation_types": genotype.perturbation_types,
            },
        )

    @data_chunker
    def _perturbed_segregant_genotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        return self._perturbed_segregant_genotype_node_from(data["experiment"].genotype)

    @data_chunker
    def _segregant_background_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        """The background mosaic of a perturbed segregant, as a ``segregant genotype``."""
        return self._segregant_genotype_node_from(
            data["experiment"].genotype.background
        )

    @staticmethod
    def _segregant_background_to_genotype_edge_from(genotype: Any) -> BioCypherEdge:
        return BioCypherEdge(
            source_id=hashlib.sha256(
                json.dumps(genotype.background.model_dump()).encode("utf-8")
            ).hexdigest(),
            target_id=hashlib.sha256(
                json.dumps(genotype.model_dump()).encode("utf-8")
            ).hexdigest(),
            relationship_label="segregant background of",
        )

    @data_chunker
    def _segregant_background_to_genotype_edge(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherEdge:
        """Join the background mosaic to the perturbed genotype built on it."""
        return self._segregant_background_to_genotype_edge_from(
            data["experiment"].genotype
        )

    @data_chunker
    def _perturbation_node(
        self, data: dict[str, Any], method_name: str
    ) -> list[BioCypherNode]:
        """One node per gene perturbation of the genotype, the label chosen BY LEAF.

        Every member of ``GenePerturbationType`` is served here (ontology unification G,
        2026-10-15): a leaf that composes a ``GenomeVariantCall``
        (``VARIANT_CALL_LEAVES``, #731) is written as ``sequence variant
        perturbation``, ``is_a perturbation`` in the graph schema, with the call's
        replicon, interval, kind, frequency and mode as columns; every other leaf is
        written as ``perturbation``. The two labels are two literal ``BioCypherNode``
        sites because ``ontology_checks.adapter_property_mismatches`` reads the label
        and the property keys off the AST.

        The lane used to be chosen by CONF (``bacterial perturbation (chunked)`` keyed
        on a class tuple, ``perturbation (chunked)`` on everything), so a leaf a conf did
        not list got an edge from ``_perturbation_to_genotype_edges`` and no node
        (Carruthers 2025's ``GeneAdditionPerturbation`` under the bacterial-only confs,
        audit C 1.3). One method that partitions the union by leaf cannot leave a member
        unserved; ``tests/torchcell/adapters/test_bacterial_graph_classes.py`` pins the
        union-to-label bijection.

        ``host_genome`` is the record's ``gene_namespace`` projected into the
        ``AssemblySet`` vocabulary (``HOST_GENOME_OF_NAMESPACE``), so it equals the
        ``assembly_set`` of the ``genome`` node the record is written against, or is
        ``None`` for a namespace whose registry set is not an assembly (the Peter 2018
        pangenome ORFs). The node id is the sha256 of the leaf's ``model_dump``, the id
        every edge method computes.
        """
        nodes = []
        for perturbation in data["experiment"].genotype.perturbations:
            perturbation_id = hashlib.sha256(
                json.dumps(perturbation.model_dump()).encode("utf-8")
            ).hexdigest()
            if isinstance(perturbation, VARIANT_CALL_LEAVES):
                # the narrowed union's abstract base declares no perturbation_type;
                # the leaf (a GenePerturbation) does
                leaf: Any = perturbation
                call = leaf.call
                nodes.append(
                    BioCypherNode(
                        node_id=perturbation_id,
                        preferred_id=leaf.perturbation_type,
                        node_label="sequence variant perturbation",
                        properties={
                            "systematic_gene_name": leaf.systematic_gene_name,
                            "perturbed_gene_name": leaf.perturbed_gene_name,
                            "perturbation_type": leaf.perturbation_type,
                            "description": leaf.description,
                            "host_genome": HOST_GENOME_OF_NAMESPACE[
                                leaf.gene_namespace
                            ],
                            "reference_sequence": call.reference_sequence,
                            "position_start": call.position_start,
                            "position_end": call.position_end,
                            "variant_type": str(call.variant_type),
                            # None when the release wrote a RANGE rather than one
                            # number; the verbatim cell stays in the Experiment blob.
                            "variant_frequency": call.frequency,
                            "call_mode": str(call.call_mode),
                        },
                    )
                )
                continue
            nodes.append(
                BioCypherNode(
                    node_id=perturbation_id,
                    preferred_id=perturbation.perturbation_type,
                    node_label="perturbation",
                    properties={
                        "systematic_gene_name": perturbation.systematic_gene_name,
                        "perturbed_gene_name": perturbation.perturbed_gene_name,
                        "perturbation_type": perturbation.perturbation_type,
                        "description": perturbation.description,
                        "host_genome": HOST_GENOME_OF_NAMESPACE[
                            perturbation.gene_namespace
                        ],
                        # strain_id is declared only on the Sga*/Marker/Natural*/
                        # SequenceVariant/CopyNumberVariant leaves, not on the base
                        # KanMxDeletion/GeneAddition types or any bacterial leaf, so
                        # read it defensively.
                        "strain_id": getattr(perturbation, "strain_id", None),
                    },
                )
            )
        return nodes

    # Environment.temperature is Optional: a curation layer that never carried a
    # temperature records a typed gap instead of guessing one. Every read of it is
    # therefore bound to a local first and guarded -- an unguarded walk turns a legal
    # record into an AttributeError at KG-build time. A present temperature yields
    # exactly the node, edge and property bytes it did before.

    # --- CRISPR constructs (the reagent a CRISPR perturbation was made with) ---
    # A CrisprConstruct is COMPOSED onto the CRISPR leaves (CrisprDeletionPerturbation
    # and the CRISPRa/CRISPRi expression family), so it is read off the perturbation,
    # not off the genotype. It gets its OWN node class rather than extra properties on
    # `perturbation`: `perturbation` is a served graph class, and adding a property to
    # it would force a full rebuild of all 36 served datasets. `crispr` is declared only
    # on the CRISPR leaves, so -- as with `strain_id` in _perturbation_node -- it is read
    # defensively off a union whose other members do not carry it.

    @staticmethod
    def _crispr_construct_node_from(construct: Any) -> BioCypherNode:
        construct_id = hashlib.sha256(
            json.dumps(construct.model_dump()).encode("utf-8")
        ).hexdigest()
        # The plasmid ArtifactRef is projected flat, as a node property can hold only
        # scalars: its tc:// location string and the sha256 it pins (both None today).
        plasmid = construct.effector_plasmid_ref
        return BioCypherNode(
            node_id=construct_id,
            preferred_id="crispr construct",
            node_label="crispr construct",
            properties={
                "effector": construct.effector,
                "guide_sequence": construct.guide_sequence,
                "n_guides": construct.n_guides,
                "library_pool": construct.library_pool,
                "effector_plasmid_ref": None if plasmid is None else str(plasmid),
                "effector_plasmid_sha256": None if plasmid is None else plasmid.sha256,
            },
        )

    @data_chunker
    def _crispr_construct_node(
        self, data: dict[str, Any], method_name: str
    ) -> list[BioCypherNode]:
        """Emit one node per CRISPR construct carried by this record's perturbations."""
        nodes = []
        for perturbation in data["experiment"].genotype.perturbations:
            construct = getattr(perturbation, "crispr", None)
            if construct is not None:
                nodes.append(self._crispr_construct_node_from(construct))
        return nodes

    @data_chunker
    def _crispr_construct_to_perturbation_edges(
        self, data: dict[str, Any], method_name: str
    ) -> list[BioCypherEdge]:
        """Link each CRISPR construct to the perturbation it was used to make."""
        edges = []
        for perturbation in data["experiment"].genotype.perturbations:
            construct = getattr(perturbation, "crispr", None)
            if construct is None:
                continue
            edges.append(
                BioCypherEdge(
                    source_id=hashlib.sha256(
                        json.dumps(construct.model_dump()).encode("utf-8")
                    ).hexdigest(),
                    target_id=hashlib.sha256(
                        json.dumps(perturbation.model_dump()).encode("utf-8")
                    ).hexdigest(),
                    relationship_label="crispr construct member of",
                )
            )
        return edges

    # --- Environment-side node ids: identity by COMPOSITION, not by quote ---
    # A medium, a temperature, an environment perturbation and an environment are
    # persistent entities two datasets can both state, so their ids come from what
    # the entity IS (``torchcell.datamodels.identity``), not from the full pydantic
    # dump. The dump carries the stating dataset's provenance quotes, notes and free
    # text ``name``, so hashing it gave two datasets on the same YPD two media nodes
    # and no cross-dataset aggregate could form. One function per class, called by
    # the node method AND by every edge method, so an edge can never address a node
    # the graph does not contain.

    @staticmethod
    def _media_node_id(media: Any) -> str:
        """Content-address a ``Media`` by its composition."""
        return identity_sha256(media_identity(media))

    @staticmethod
    def _temperature_node_id(temperature: Any) -> str:
        """Content-address a ``Temperature`` by its value and typed unit."""
        return identity_sha256(temperature_identity(temperature))

    @staticmethod
    def _environment_perturbation_node_id(perturbation: Any) -> str:
        """Content-address an environment perturbation by its typed slots."""
        return identity_sha256(environment_perturbation_identity(perturbation))

    @staticmethod
    def _environment_node_id(environment: Any) -> str:
        """Content-address an ``Environment`` by medium, temperature, edits, duration."""
        return identity_sha256(environment_identity(environment))

    @data_chunker
    def _environment_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        environment = data["experiment"].environment
        environment_id = self._environment_node_id(environment)
        media = json.dumps(environment.media.model_dump())
        temperature = environment.temperature
        return BioCypherNode(
            node_id=environment_id,
            preferred_id="environment",
            node_label="environment",
            properties={
                "temperature": (temperature.value if temperature is not None else None),
                "media": media,
                "serialized_data": json.dumps(environment.model_dump()),
            },
        )

    # --- Environment perturbations (the environment axis of Genotype.perturbations) ---
    # An added compound / physical factor / biologic is its own node, content-addressed
    # like a gene perturbation, so a condition such as "YPD + 0.4 M NaCl" is queryable
    # rather than only embedded in the environment's serialized_data.
    #
    # ONE method serves every member of ``EnvironmentPerturbationType`` and chooses the
    # label by leaf (ontology unification G, 2026-10-15): a ``PhagePerturbation`` is
    # written as ``phage perturbation`` (its own class, with the MOI, the taxon and the
    # accession as columns; the dose is not a concentration) and every other leaf as
    # ``environment perturbation``. The two used to be two conf-enabled lanes, so a conf
    # that enabled the phage lane alone left a small molecule its loader can build with
    # an edge and no node (Mutalik 2020, audit C 1.3 item 2). Each leaf is written
    # exactly once, under one label, by construction.

    @staticmethod
    def _environment_perturbation_node_from(perturbation: Any) -> BioCypherNode:
        perturbation_id = CellAdapter._environment_perturbation_node_id(perturbation)
        # A small molecule carries compound + concentration; a physical factor carries
        # factor + magnitude (+ an optional agent, the acid that set the pH); both
        # project onto the same columns so pH 4.5 is as queryable as 0.4 M NaCl.
        compound = getattr(perturbation, "compound", None)
        if compound is None:
            compound = getattr(perturbation, "agent", None)
        dose = getattr(perturbation, "concentration", None)
        if dose is None:
            dose = getattr(perturbation, "magnitude", None)
        factor = getattr(perturbation, "factor", None)
        return BioCypherNode(
            node_id=perturbation_id,
            preferred_id=perturbation.perturbation_type,
            node_label="environment perturbation",
            properties={
                "perturbation_type": perturbation.perturbation_type,
                "description": perturbation.description,
                "factor": str(factor.value) if factor is not None else None,
                "compound_name": compound.name if compound is not None else None,
                "inchikey": compound.inchikey if compound is not None else None,
                "concentration_value": dose.value if dose is not None else None,
                "concentration_unit": (
                    str(dose.unit.value)
                    if dose is not None and dose.unit is not None
                    else None
                ),
            },
        )

    @staticmethod
    def _environment_axis_node_from(perturbation: Any) -> BioCypherNode:
        """The node of one environment perturbation, its label chosen by leaf."""
        if isinstance(perturbation, PhagePerturbation):
            return CellAdapter._phage_perturbation_node_from(perturbation)
        return CellAdapter._environment_perturbation_node_from(perturbation)

    @data_chunker
    def _environment_perturbation_node(
        self, data: dict[str, Any], method_name: str
    ) -> list[BioCypherNode]:
        """One node per perturbation of the environment, phages under their own label."""
        return [
            self._environment_axis_node_from(perturbation)
            for perturbation in data["experiment"].environment.perturbations
        ]

    def _get_environment_perturbation_reference_nodes(self) -> list[BioCypherNode]:
        """Every reference environment's perturbations, deduplicated by content id."""
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            for perturbation in data.reference.environment_reference.perturbations:
                node = self._environment_axis_node_from(perturbation)
                if node.get_id() not in seen_node_ids:
                    seen_node_ids.add(node.get_id())
                    nodes.append(node)
        return nodes

    # --- Phage challenges (the environment axis of a phage-resistance screen) ---
    # A phage gets its OWN node class for the reason `crispr construct` does: the MOI,
    # the taxon and the accession are its columns, and the dose is not a concentration,
    # so it cannot ride the concentration columns of `environment perturbation`. The id
    # is the same composition projection the other environment-side nodes use, so
    # `_environment_perturbation_to_environment_edges` addresses these nodes unchanged.
    # The projection is called from `_environment_axis_node_from` above; there is no
    # separate phage lane to enable.

    @staticmethod
    def _phage_perturbation_node_from(perturbation: Any) -> BioCypherNode:
        perturbation_id = CellAdapter._environment_perturbation_node_id(perturbation)
        return BioCypherNode(
            node_id=perturbation_id,
            preferred_id=perturbation.perturbation_type,
            node_label="phage perturbation",
            properties={
                "perturbation_type": perturbation.perturbation_type,
                "description": perturbation.description,
                # `phage_name`, not `name`: the sibling `environment perturbation` class
                # names its agent column `compound_name` and the served `media` class
                # uses `name` for a medium's label, so the agent's name is qualified by
                # what it names. The pydantic field stays `name`.
                "phage_name": perturbation.name,
                "ncbi_taxid": perturbation.ncbi_taxid,
                "genome_accession": perturbation.genome_accession,
                "multiplicity_of_infection": perturbation.multiplicity_of_infection,
                "titer_pfu_per_ml": perturbation.titer_pfu_per_ml,
            },
        )

    def _get_environment_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            environment = data.reference.environment_reference
            environment_id = self._environment_node_id(environment)
            if environment_id not in seen_node_ids:
                seen_node_ids.add(environment_id)
                media = json.dumps(environment.media.model_dump())
                temperature = environment.temperature
                node = BioCypherNode(
                    node_id=environment_id,
                    preferred_id="environment",
                    node_label="environment",
                    properties={
                        "temperature": (
                            temperature.value if temperature is not None else None
                        ),
                        "media": media,
                        "serialized_data": json.dumps(environment.model_dump()),
                    },
                )
                nodes.append(node)
        return nodes

    @data_chunker
    def _media_node(self, data: dict[str, Any], method_name: str) -> BioCypherNode:
        media_id = self._media_node_id(data["experiment"].environment.media)
        name = data["experiment"].environment.media.name
        state = data["experiment"].environment.media.state
        return BioCypherNode(
            node_id=media_id,
            preferred_id="media",
            node_label="media",
            properties={
                "name": name,
                "state": state,
                "serialized_data": json.dumps(
                    data["experiment"].environment.media.model_dump()
                ),
            },
        )

    def _get_media_reference_nodes(self) -> list[BioCypherNode]:
        seen_node_ids = set()
        nodes = []
        for data in tqdm(self.dataset.experiment_reference_index):
            media_id = self._media_node_id(data.reference.environment_reference.media)
            if media_id not in seen_node_ids:
                seen_node_ids.add(media_id)
                name = data.reference.environment_reference.media.name
                state = data.reference.environment_reference.media.state
                node = BioCypherNode(
                    node_id=media_id,
                    preferred_id="media",
                    node_label="media",
                    properties={
                        "name": name,
                        "state": state,
                        "serialized_data": json.dumps(
                            data.reference.environment_reference.media.model_dump()
                        ),
                    },
                )
                nodes.append(node)
        return nodes

    @staticmethod
    def _temperature_node_from(temperature: Any) -> BioCypherNode:
        temperature_id = CellAdapter._temperature_node_id(temperature)
        return BioCypherNode(
            node_id=temperature_id,
            preferred_id="temperature",
            node_label="temperature",
            properties={
                "value": temperature.value,
                "unit": temperature.unit,
                "serialized_data": json.dumps(temperature.model_dump()),
            },
        )

    @data_chunker
    def _temperature_node(
        self, data: dict[str, Any], method_name: str
    ) -> list[BioCypherNode]:
        """Emit the temperature node, or nothing when the record gaps temperature."""
        temperature = data["experiment"].environment.temperature
        if temperature is None:
            return []
        return [self._temperature_node_from(temperature)]

    def _get_temperature_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            temperature = data.reference.environment_reference.temperature
            if temperature is None:
                continue
            node = self._temperature_node_from(temperature)
            if node.get_id() not in seen_node_ids:
                seen_node_ids.add(node.get_id())
                nodes.append(node)
        return nodes

    @data_chunker
    def _fitness_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(data["experiment"].phenotype.model_dump()).encode("utf-8")
        ).hexdigest()

        graph_level = phenotype.graph_level
        label_name = phenotype.label_name
        label_statistic_name = phenotype.label_statistic_name
        fitness = phenotype.fitness
        fitness_std = phenotype.fitness_std

        properties = {
            "graph_level": graph_level,
            "label_name": label_name,
            "label_statistic_name": label_statistic_name,
            "fitness": fitness,
            "fitness_std": fitness_std,
            # The screen a measurement came from (Kuzmin 2020 main vs pilot screens,
            # issue #602); None for a source with one screen per measurement.
            "screen_id": phenotype.screen_id,
            "replicate_id": phenotype.replicate_id,
        }

        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="fitness phenotype",
            properties=properties,
        )

    @data_chunker
    def _gene_interaction_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()

        graph_level = phenotype.graph_level
        label_name = phenotype.label_name
        label_statistic_name = phenotype.label_statistic_name
        gene_interaction = phenotype.gene_interaction
        gene_interaction_p_value = phenotype.gene_interaction_p_value

        properties = {
            "graph_level": graph_level,
            "label_name": label_name,
            "label_statistic_name": label_statistic_name,
            "gene_interaction": gene_interaction,
            "gene_interaction_p_value": gene_interaction_p_value,
            "screen_id": phenotype.screen_id,
            # #793: the replicate-design quartet, so a sourced eight-colony design is
            # queryable from the graph instead of living beside the build.
            "n_samples": phenotype.n_samples,
            "sample_unit": (
                str(phenotype.sample_unit.value)
                if phenotype.sample_unit is not None
                else None
            ),
            "gene_interaction_uncertainty": phenotype.gene_interaction_uncertainty,
            "gene_interaction_uncertainty_type": (
                str(phenotype.gene_interaction_uncertainty_type.value)
                if phenotype.gene_interaction_uncertainty_type is not None
                else None
            ),
            "replicate_id": phenotype.replicate_id,
        }

        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="gene interaction phenotype",
            properties=properties,
        )

    @data_chunker
    def _gene_essentiality_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()

        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="gene essentiality phenotype",
            properties=self._gene_essentiality_properties(phenotype),
        )

    # --- begin #924: the typed evidence behind a gene-essentiality call -------- #
    @staticmethod
    def _gene_essentiality_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``GeneEssentialityPhenotype`` (experiment or reference).

        ``evidence`` is the whole descriptor as JSON (class, type, statements, per-record
        statistics), under its field name as every nested phenotype field is served, so
        the node class still matches the pydantic class by its property set.
        """
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "is_essential": phenotype.is_essential,
            "evidence": phenotype.evidence.model_dump_json(),
        }

    # --- end #924 -------------------------------------------------------------- #

    # --- begin #909: the graded essentiality sibling -------------------------- #
    @staticmethod
    def _graded_gene_essentiality_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``GradedGeneEssentialityPhenotype`` (experiment or
        reference): the released call and the evidence descriptor as JSON.
        """
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "essentiality_call": phenotype.essentiality_call,
            "evidence": phenotype.evidence.model_dump_json(),
        }

    @data_chunker
    def _graded_gene_essentiality_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="graded gene essentiality phenotype",
            properties=self._graded_gene_essentiality_properties(phenotype),
        )

    def _get_graded_gene_essentiality_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="graded gene essentiality phenotype",
                    node_label="graded gene essentiality phenotype",
                    properties=self._graded_gene_essentiality_properties(phenotype),
                )
            )
        return nodes

    # --- end #909 -------------------------------------------------------------- #

    @data_chunker
    def _synthetic_lethality_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()

        graph_level = phenotype.graph_level
        label_name = phenotype.label_name
        label_statistic_name = phenotype.label_statistic_name
        is_synthetic_lethal = phenotype.is_synthetic_lethal
        synthetic_lethality_statistic_score = (
            phenotype.synthetic_lethality_statistic_score
        )

        properties = {
            "graph_level": graph_level,
            "label_name": label_name,
            "label_statistic_name": label_statistic_name,
            "is_synthetic_lethal": is_synthetic_lethal,
            "synthetic_lethality_statistic_score": synthetic_lethality_statistic_score,
        }

        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="synthetic lethality phenotype",
            properties=properties,
        )

    @data_chunker
    def _synthetic_rescue_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()

        graph_level = phenotype.graph_level
        label_name = phenotype.label_name
        label_statistic_name = phenotype.label_statistic_name
        is_synthetic_rescue = phenotype.is_synthetic_rescue
        synthetic_rescue_statistic_score = phenotype.synthetic_rescue_statistic_score

        properties = {
            "graph_level": graph_level,
            "label_name": label_name,
            "label_statistic_name": label_statistic_name,
            "is_synthetic_rescue": is_synthetic_rescue,
            "synthetic_rescue_statistic_score": synthetic_rescue_statistic_score,
        }

        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="synthetic rescue phenotype",
            properties=properties,
        )

    # --- Environment response phenotype (chemogenomic / segregant growth) ---
    # The typed record is in the Experiment blob; the scalar response, its SE and two
    # typed axes (measurement_type = WHAT the number is, assay_type = HOW it was
    # measured) are projected so a condition-response query never has to parse JSON.
    # A categorical or ordinal screen carries no number, so its call is projected too:
    # `category` on the shared ResponseCategory axis (what joins across screens) and
    # `category_label` verbatim from the source (what makes the mapping auditable).
    # `screen_id` names the screening run, so two screens of one compound at one dose
    # stay separable.

    @staticmethod
    def _environment_response_properties(phenotype: Any) -> dict[str, Any]:
        assay_type = phenotype.assay_type
        category = phenotype.category
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "environment_response": phenotype.environment_response,
            "environment_response_se": phenotype.environment_response_se,
            "measurement_type": str(phenotype.measurement_type.value),
            "assay_type": str(assay_type.value) if assay_type is not None else None,
            "category": str(category.value) if category is not None else None,
            "category_label": phenotype.category_label,
            "screen_id": phenotype.screen_id,
            # #776: both limits of the released confidence interval plus its level
            # (an asymmetric interval has no half-width), and the replicate id of a
            # per-replicate release.
            "environment_response_lower": phenotype.environment_response_lower,
            "environment_response_upper": phenotype.environment_response_upper,
            "confidence_level": phenotype.confidence_level,
            "replicate_id": phenotype.replicate_id,
            # #863: the released test of the response and its correction.
            "environment_response_p_value": phenotype.environment_response_p_value,
            "environment_response_p_value_adjusted": (
                phenotype.environment_response_p_value_adjusted
            ),
            "p_value_adjustment_method": phenotype.p_value_adjustment_method,
            # Wetmore 2015's own release: the test statistic the source released.
            "environment_response_t_statistic": (
                phenotype.environment_response_t_statistic
            ),
            # #879: the Z score the source released (Wang 2018 equation 4).
            "environment_response_z_score": phenotype.environment_response_z_score,
        }

    @data_chunker
    def _environment_response_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="environment response phenotype",
            properties=self._environment_response_properties(phenotype),
        )

    def _get_environment_response_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="environment response phenotype",
                    node_label="environment response phenotype",
                    properties=self._environment_response_properties(phenotype),
                )
            )
        return nodes

    def _get_fitness_phenotype_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()

            graph_level = phenotype.graph_level
            label_name = phenotype.label_name
            label_statistic_name = phenotype.label_statistic_name
            fitness = phenotype.fitness
            fitness_std = phenotype.fitness_std

            properties = {
                "graph_level": graph_level,
                "label_name": label_name,
                "label_statistic_name": label_statistic_name,
                "fitness": fitness,
                "fitness_std": fitness_std,
                "screen_id": phenotype.screen_id,
                "replicate_id": phenotype.replicate_id,
            }

            node = BioCypherNode(
                node_id=phenotype_id,
                preferred_id="fitness phenotype",
                node_label="fitness phenotype",
                properties=properties,
            )
            nodes.append(node)
        return nodes

    def _get_gene_interaction_phenotype_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference

            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()

            graph_level = phenotype.graph_level
            label_name = phenotype.label_name
            label_statistic_name = phenotype.label_statistic_name
            gene_interaction = phenotype.gene_interaction
            gene_interaction_p_value = phenotype.gene_interaction_p_value

            properties = {
                "graph_level": graph_level,
                "label_name": label_name,
                "label_statistic_name": label_statistic_name,
                "gene_interaction": gene_interaction,
                "gene_interaction_p_value": gene_interaction_p_value,
                "screen_id": phenotype.screen_id,
                # #793: the replicate-design quartet, so a sourced eight-colony design is
                # queryable from the graph instead of living beside the build.
                "n_samples": phenotype.n_samples,
                "sample_unit": (
                    str(phenotype.sample_unit.value)
                    if phenotype.sample_unit is not None
                    else None
                ),
                "gene_interaction_uncertainty": phenotype.gene_interaction_uncertainty,
                "gene_interaction_uncertainty_type": (
                    str(phenotype.gene_interaction_uncertainty_type.value)
                    if phenotype.gene_interaction_uncertainty_type is not None
                    else None
                ),
                "replicate_id": phenotype.replicate_id,
            }

            node = BioCypherNode(
                node_id=phenotype_id,
                preferred_id="gene interaction phenotype",
                node_label="gene interaction phenotype",
                properties=properties,
            )
            nodes.append(node)
        return nodes

    def _get_gene_essentiality_phenotype_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference

            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()

            node = BioCypherNode(
                node_id=phenotype_id,
                preferred_id="gene essentiality phenotype",
                node_label="gene essentiality phenotype",
                properties=self._gene_essentiality_properties(phenotype),
            )
            nodes.append(node)
        return nodes

    def _get_synthetic_lethality_phenotype_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference

            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()

            graph_level = phenotype.graph_level
            label_name = phenotype.label_name
            label_statistic_name = phenotype.label_statistic_name
            is_synthetic_lethal = phenotype.is_synthetic_lethal
            statistic_score = phenotype.synthetic_lethality_statistic_score

            properties = {
                "graph_level": graph_level,
                "label_name": label_name,
                "label_statistic_name": label_statistic_name,
                "is_synthetic_lethal": is_synthetic_lethal,
                "synthetic_lethality_statistic_score": statistic_score,
            }

            node = BioCypherNode(
                node_id=phenotype_id,
                preferred_id="synthetic lethality phenotype",
                node_label="synthetic lethality phenotype",
                properties=properties,
            )
            nodes.append(node)
        return nodes

    def _get_synthetic_rescue_phenotype_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference

            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()

            graph_level = phenotype.graph_level
            label_name = phenotype.label_name
            label_statistic_name = phenotype.label_statistic_name
            is_synthetic_rescue = phenotype.is_synthetic_rescue
            synthetic_rescue_statistic_score = (
                phenotype.synthetic_rescue_statistic_score
            )

            properties = {
                "graph_level": graph_level,
                "label_name": label_name,
                "label_statistic_name": label_statistic_name,
                "is_synthetic_rescue": is_synthetic_rescue,
                "synthetic_rescue_statistic_score": synthetic_rescue_statistic_score,
            }

            node = BioCypherNode(
                node_id=phenotype_id,
                preferred_id="synthetic rescue phenotype",
                node_label="synthetic rescue phenotype",
                properties=properties,
            )
            nodes.append(node)
        return nodes

    @data_chunker
    def _calmorph_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()

        graph_level = phenotype.graph_level
        label_name = phenotype.label_name
        label_statistic_name = phenotype.label_statistic_name
        calmorph = phenotype.calmorph
        calmorph_coefficient_of_variation = phenotype.calmorph_coefficient_of_variation

        properties = {
            "graph_level": graph_level,
            "label_name": label_name,
            "label_statistic_name": label_statistic_name,
            "calmorph": json.dumps(calmorph),  # Store as JSON string
            "calmorph_coefficient_of_variation": json.dumps(
                calmorph_coefficient_of_variation
            )
            if calmorph_coefficient_of_variation
            else None,
            "replicate_id": phenotype.replicate_id,
        }

        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="calmorph phenotype",
            properties=properties,
        )

    def _get_calmorph_phenotype_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference

            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()

            graph_level = phenotype.graph_level
            label_name = phenotype.label_name
            label_statistic_name = phenotype.label_statistic_name
            calmorph = phenotype.calmorph
            calmorph_coefficient_of_variation = (
                phenotype.calmorph_coefficient_of_variation
            )

            properties = {
                "graph_level": graph_level,
                "label_name": label_name,
                "label_statistic_name": label_statistic_name,
                "calmorph": json.dumps(calmorph),  # Store as JSON string
                "calmorph_coefficient_of_variation": json.dumps(
                    calmorph_coefficient_of_variation
                )
                if calmorph_coefficient_of_variation
                else None,
                "replicate_id": phenotype.replicate_id,
            }

            node = BioCypherNode(
                node_id=phenotype_id,
                preferred_id="calmorph phenotype",
                node_label="calmorph phenotype",
                properties=properties,
            )
            nodes.append(node)
        return nodes

    # --- Expression / metabolite / visual-score phenotypes (abstract datasets) ---
    # Multi-valued phenotypes (expression, metabolite) serialize their per-key dicts to
    # JSON strings (the CalMorph pattern); the scalar VisualScore stores plain scalars.

    @data_chunker
    def _microarray_expression_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        properties = {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "expression_log2_ratio": json.dumps(phenotype.expression_log2_ratio),
            "expression_log2_ratio_se": (
                json.dumps(phenotype.expression_log2_ratio_se)
                if phenotype.expression_log2_ratio_se is not None
                else None
            ),
            "replicate_id": phenotype.replicate_id,
        }
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="microarray expression phenotype",
            properties=properties,
        )

    def _get_microarray_expression_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            properties = {
                "graph_level": phenotype.graph_level,
                "label_name": phenotype.label_name,
                "label_statistic_name": phenotype.label_statistic_name,
                "expression_log2_ratio": json.dumps(phenotype.expression_log2_ratio),
                "expression_log2_ratio_se": (
                    json.dumps(phenotype.expression_log2_ratio_se)
                    if phenotype.expression_log2_ratio_se is not None
                    else None
                ),
                "replicate_id": phenotype.replicate_id,
            }
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="microarray expression phenotype",
                    node_label="microarray expression phenotype",
                    properties=properties,
                )
            )
        return nodes

    # --- begin #1022: the error-model microarray score family ---
    @staticmethod
    def _microarray_expression_score_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``MicroarrayExpressionScorePhenotype`` (experiment or
        reference).

        The per-gene dicts serialize to JSON strings, the multi-valued phenotype
        convention; a reference's absent p-value map stays ``None``. The statistic, the
        reference, the platform, the culture count and the harvest density stay typed
        so a query can tell scores of one error model from another without parsing.
        """
        p_values = phenotype.expression_score_p_value
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "expression_score": json.dumps(phenotype.expression_score),
            "expression_score_p_value": (
                json.dumps(p_values) if p_values is not None else None
            ),
            "measurement_type": phenotype.measurement_type,
            "reference_basis": phenotype.reference_basis,
            "array_platform": phenotype.array_platform,
            "n_replicates": phenotype.n_replicates,
            "harvest_optical_density": phenotype.harvest_optical_density,
        }

    @data_chunker
    def _microarray_expression_score_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="microarray expression score phenotype",
            properties=self._microarray_expression_score_properties(phenotype),
        )

    def _get_microarray_expression_score_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="microarray expression score phenotype",
                    node_label="microarray expression score phenotype",
                    properties=self._microarray_expression_score_properties(phenotype),
                )
            )
        return nodes

    # --- end #1022 ---

    # --- begin #989: the ratio-only microarray leaf ---
    @staticmethod
    def _microarray_expression_ratio_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``MicroarrayExpressionRatioPhenotype`` (experiment or
        reference).

        The per-gene dicts serialize to JSON strings, the multi-valued phenotype
        convention; a gapped ``n_replicates`` stays ``None``. The statistic, the
        reference and the platform stay typed, so a query can tell a ratio against a
        time-zero sample from one against another strain without parsing.
        """
        counts = phenotype.n_replicates
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "expression_log2_ratio": json.dumps(phenotype.expression_log2_ratio),
            "measurement_type": phenotype.measurement_type,
            "reference_basis": phenotype.reference_basis,
            "array_platform": phenotype.array_platform,
            "n_replicates": json.dumps(counts) if counts is not None else None,
        }

    @data_chunker
    def _microarray_expression_ratio_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="microarray expression ratio phenotype",
            properties=self._microarray_expression_ratio_properties(phenotype),
        )

    def _get_microarray_expression_ratio_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="microarray expression ratio phenotype",
                    node_label="microarray expression ratio phenotype",
                    properties=self._microarray_expression_ratio_properties(phenotype),
                )
            )
        return nodes

    # --- end #989 ---

    # --- begin #1608: the single-channel microarray leaf ---
    @staticmethod
    def _single_channel_microarray_expression_properties(
        phenotype: Any,
    ) -> dict[str, Any]:
        """Node properties of a ``SingleChannelMicroarrayExpressionPhenotype``.

        The per-gene signal and call dicts serialize to JSON strings, the multi-valued
        phenotype convention; a gapped ``detection_call`` (an aggregate over arrays)
        stays ``None``, as do an unstated ``intensity_floor`` and the ``replicate_id``
        of an aggregate. The platform and the scaling stay typed, so a query can hold a
        comparison to arrays of one platform without parsing.
        """
        calls = phenotype.detection_call
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "expression_intensity": json.dumps(phenotype.expression_intensity),
            "detection_call": (
                json.dumps({gene: call.value for gene, call in calls.items()})
                if calls is not None
                else None
            ),
            "measurement_type": phenotype.measurement_type,
            "array_platform": phenotype.array_platform,
            "intensity_floor": phenotype.intensity_floor,
            "replicate_id": phenotype.replicate_id,
        }

    @data_chunker
    def _single_channel_microarray_expression_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="single channel microarray expression phenotype",
            properties=self._single_channel_microarray_expression_properties(phenotype),
        )

    def _get_single_channel_microarray_expression_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="single channel microarray expression phenotype",
                    node_label="single channel microarray expression phenotype",
                    properties=self._single_channel_microarray_expression_properties(
                        phenotype
                    ),
                )
            )
        return nodes

    # --- end #1608 ---

    # --- begin ADDITIVE (Hackett 2020): induction time course arrays -------------- #
    @data_chunker
    def _induction_timecourse_expression_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        properties = {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "log2_cleaned": json.dumps(phenotype.log2_cleaned),
            "log2_noise_sd": (
                json.dumps(phenotype.log2_noise_sd)
                if phenotype.log2_noise_sd is not None
                else None
            ),
            "log2_shrunken": (
                json.dumps(phenotype.log2_shrunken)
                if phenotype.log2_shrunken is not None
                else None
            ),
            "timecourse_id": phenotype.timecourse_id,
            "strain_label": phenotype.strain_label,
            "experiment_date": phenotype.experiment_date,
            "release_table": phenotype.release_table,
        }
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="induction timecourse expression phenotype",
            properties=properties,
        )

    def _get_induction_timecourse_expression_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            properties = {
                "graph_level": phenotype.graph_level,
                "label_name": phenotype.label_name,
                "label_statistic_name": phenotype.label_statistic_name,
                "log2_cleaned": json.dumps(phenotype.log2_cleaned),
                "log2_noise_sd": (
                    json.dumps(phenotype.log2_noise_sd)
                    if phenotype.log2_noise_sd is not None
                    else None
                ),
                "log2_shrunken": (
                    json.dumps(phenotype.log2_shrunken)
                    if phenotype.log2_shrunken is not None
                    else None
                ),
                "timecourse_id": phenotype.timecourse_id,
                "strain_label": phenotype.strain_label,
                "experiment_date": phenotype.experiment_date,
                "release_table": phenotype.release_table,
            }
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="induction timecourse expression phenotype",
                    node_label="induction timecourse expression phenotype",
                    properties=properties,
                )
            )
        return nodes

    # --- end ADDITIVE (Hackett 2020) ------------------------------------------------ #

    @data_chunker
    def _rnaseq_expression_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        properties = {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "expression_tpm": json.dumps(phenotype.expression_tpm),
            "measurement_type": phenotype.measurement_type,
            "n_mapped_reads": phenotype.n_mapped_reads,
            "replicate_id": phenotype.replicate_id,
        }
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="rnaseq expression phenotype",
            properties=properties,
        )

    def _get_rnaseq_expression_phenotype_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            properties = {
                "graph_level": phenotype.graph_level,
                "label_name": phenotype.label_name,
                "label_statistic_name": phenotype.label_statistic_name,
                "expression_tpm": json.dumps(phenotype.expression_tpm),
                "measurement_type": phenotype.measurement_type,
                "n_mapped_reads": phenotype.n_mapped_reads,
                "replicate_id": phenotype.replicate_id,
            }
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="rnaseq expression phenotype",
                    node_label="rnaseq expression phenotype",
                    properties=properties,
                )
            )
        return nodes

    @staticmethod
    def _pseudobulk_expression_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties for a ``PseudobulkExpressionPhenotype`` (experiment or reference).

        The per-gene log2 fold-change dict is stored as a JSON string (the multi-valued
        phenotype convention); ``dispersion`` and ``n_cells`` are the per-genotype
        single-cell scalars and stay typed so they are queryable.
        """
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "expression_log2_ratio": json.dumps(phenotype.expression_log2_ratio),
            "dispersion": phenotype.dispersion,
            "n_cells": phenotype.n_cells,
            "measurement_type": phenotype.measurement_type,
        }

    @data_chunker
    def _pseudobulk_expression_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="pseudobulk expression phenotype",
            properties=self._pseudobulk_expression_properties(phenotype),
        )

    def _get_pseudobulk_expression_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="pseudobulk expression phenotype",
                    node_label="pseudobulk expression phenotype",
                    properties=self._pseudobulk_expression_properties(phenotype),
                )
            )
        return nodes

    @data_chunker
    def _visual_score_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        properties = {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "visual_score": phenotype.visual_score,
            "n_replicates": phenotype.n_replicates,
            "target_product": phenotype.target_product,
            "target_metabolite_id": phenotype.target_metabolite_id,
            "replicate_id": phenotype.replicate_id,
        }
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="visual score phenotype",
            properties=properties,
        )

    def _get_visual_score_phenotype_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            properties = {
                "graph_level": phenotype.graph_level,
                "label_name": phenotype.label_name,
                "label_statistic_name": phenotype.label_statistic_name,
                "visual_score": phenotype.visual_score,
                "n_replicates": phenotype.n_replicates,
                "target_product": phenotype.target_product,
                "target_metabolite_id": phenotype.target_metabolite_id,
                "replicate_id": phenotype.replicate_id,
            }
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="visual score phenotype",
                    node_label="visual score phenotype",
                    properties=properties,
                )
            )
        return nodes

    @data_chunker
    def _metabolite_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        properties = {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "metabolite_level": json.dumps(phenotype.metabolite_level),
            "metabolite_level_se": (
                json.dumps(phenotype.metabolite_level_se)
                if phenotype.metabolite_level_se is not None
                else None
            ),
            "measurement_type": phenotype.measurement_type,
            "replicate_id": phenotype.replicate_id,
        }
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="metabolite phenotype",
            properties=properties,
        )

    def _get_metabolite_phenotype_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            properties = {
                "graph_level": phenotype.graph_level,
                "label_name": phenotype.label_name,
                "label_statistic_name": phenotype.label_statistic_name,
                "metabolite_level": json.dumps(phenotype.metabolite_level),
                "metabolite_level_se": (
                    json.dumps(phenotype.metabolite_level_se)
                    if phenotype.metabolite_level_se is not None
                    else None
                ),
                "measurement_type": phenotype.measurement_type,
                "replicate_id": phenotype.replicate_id,
            }
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="metabolite phenotype",
                    node_label="metabolite phenotype",
                    properties=properties,
                )
            )
        return nodes

    @data_chunker
    def _protein_abundance_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        properties = {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "protein_abundance": json.dumps(phenotype.protein_abundance),
            "protein_abundance_se": (
                json.dumps(phenotype.protein_abundance_se)
                if phenotype.protein_abundance_se is not None
                else None
            ),
            "measurement_type": phenotype.measurement_type,
            "replicate_id": phenotype.replicate_id,
        }
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="protein abundance phenotype",
            properties=properties,
        )

    def _get_protein_abundance_phenotype_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            properties = {
                "graph_level": phenotype.graph_level,
                "label_name": phenotype.label_name,
                "label_statistic_name": phenotype.label_statistic_name,
                "protein_abundance": json.dumps(phenotype.protein_abundance),
                "protein_abundance_se": (
                    json.dumps(phenotype.protein_abundance_se)
                    if phenotype.protein_abundance_se is not None
                    else None
                ),
                "measurement_type": phenotype.measurement_type,
                "replicate_id": phenotype.replicate_id,
            }
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="protein abundance phenotype",
                    node_label="protein abundance phenotype",
                    properties=properties,
                )
            )
        return nodes

    # --- Product titer, protein turnover and flux phenotypes ---
    # Shaped as _fitness_phenotype_node: id = sha256 of the phenotype's model_dump,
    # preferred_id phenotype_<id> on the experiment side and the class name on the
    # reference side, no serialized_data. The properties are every field except
    # provenance_gaps, named by the field: an enum as its value, a dict and the product
    # Compound as a JSON string, None kept as None.

    @staticmethod
    def _product_titer_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``ProductTiterPhenotype`` (experiment or reference)."""
        uncertainty_type = phenotype.titer_uncertainty_type
        sample_unit = phenotype.sample_unit
        yield_unit = phenotype.product_yield_unit
        productivity_unit = phenotype.productivity_unit
        titer_censoring = phenotype.titer_censoring
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "product": json.dumps(phenotype.product.model_dump()),
            "titer": phenotype.titer,
            "titer_unit": str(phenotype.titer_unit.value),
            "titer_se": phenotype.titer_se,
            "titer_uncertainty": phenotype.titer_uncertainty,
            "titer_uncertainty_type": (
                str(uncertainty_type.value) if uncertainty_type is not None else None
            ),
            "n_samples": phenotype.n_samples,
            "sample_unit": str(sample_unit.value) if sample_unit is not None else None,
            "replicate_id": phenotype.replicate_id,
            "product_yield": phenotype.product_yield,
            "product_yield_unit": (
                str(yield_unit.value) if yield_unit is not None else None
            ),
            "productivity": phenotype.productivity,
            "productivity_unit": (
                str(productivity_unit.value) if productivity_unit is not None else None
            ),
            "quantification_method": phenotype.quantification_method,
            # --- begin #867: a below-detection titer is a bound, not a zero ---
            "titer_censoring": (
                str(titer_censoring.value) if titer_censoring is not None else None
            ),
            # --- end #867 ---
        }

    @data_chunker
    def _product_titer_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="product titer phenotype",
            properties=self._product_titer_properties(phenotype),
        )

    def _get_product_titer_phenotype_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="product titer phenotype",
                    node_label="product titer phenotype",
                    properties=self._product_titer_properties(phenotype),
                )
            )
        return nodes

    # --- begin Farasat 2014: the specific-productivity family ---
    @staticmethod
    def _specific_productivity_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``SpecificProductivityPhenotype`` (either side)."""
        unit = phenotype.specific_productivity_unit
        uncertainty_type = phenotype.specific_productivity_uncertainty_type
        sample_unit = phenotype.sample_unit
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "product": json.dumps(phenotype.product.model_dump()),
            "specific_productivity": phenotype.specific_productivity,
            "specific_productivity_unit": str(unit.value),
            "specific_productivity_se": phenotype.specific_productivity_se,
            "specific_productivity_uncertainty": (
                phenotype.specific_productivity_uncertainty
            ),
            "specific_productivity_uncertainty_type": (
                str(uncertainty_type.value) if uncertainty_type is not None else None
            ),
            "n_samples": phenotype.n_samples,
            "sample_unit": str(sample_unit.value) if sample_unit is not None else None,
            "replicate_id": phenotype.replicate_id,
            "quantification_method": phenotype.quantification_method,
        }

    @data_chunker
    def _specific_productivity_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="specific productivity phenotype",
            properties=self._specific_productivity_properties(phenotype),
        )

    def _get_specific_productivity_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="specific productivity phenotype",
                    node_label="specific productivity phenotype",
                    properties=self._specific_productivity_properties(phenotype),
                )
            )
        return nodes

    # --- end Farasat 2014 ---

    # --- begin #770: the protein fold-change family ---
    @staticmethod
    def _protein_fold_change_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``ProteinFoldChangePhenotype`` (experiment or reference)."""
        standard_errors = phenotype.protein_fold_change_se
        p_values = phenotype.protein_fold_change_p_value
        p_values_adjusted = phenotype.protein_fold_change_p_value_adjusted
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "protein_fold_change": json.dumps(phenotype.protein_fold_change),
            "protein_fold_change_se": (
                json.dumps(standard_errors) if standard_errors is not None else None
            ),
            "protein_fold_change_p_value": (
                json.dumps(p_values) if p_values is not None else None
            ),
            "protein_fold_change_p_value_adjusted": (
                json.dumps(p_values_adjusted) if p_values_adjusted is not None else None
            ),
            "p_value_adjustment_method": phenotype.p_value_adjustment_method,
            "fold_change_scale": str(phenotype.fold_change_scale),
            "reference_basis": phenotype.reference_basis,
            "n_replicates": json.dumps(phenotype.n_replicates),
            "measurement_type": phenotype.measurement_type,
            "replicate_id": phenotype.replicate_id,
        }

    @data_chunker
    def _protein_fold_change_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="protein fold change phenotype",
            properties=self._protein_fold_change_properties(phenotype),
        )

    def _get_protein_fold_change_phenotype_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="protein fold change phenotype",
                    node_label="protein fold change phenotype",
                    properties=self._protein_fold_change_properties(phenotype),
                )
            )
        return nodes

    # --- end #770 ---

    @staticmethod
    def _protein_turnover_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``ProteinTurnoverPhenotype`` (experiment or reference)."""
        degradation_rate_se = phenotype.degradation_rate_se
        half_life = phenotype.half_life
        synthesis_rate = phenotype.synthesis_rate
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "degradation_rate": json.dumps(phenotype.degradation_rate),
            "degradation_rate_se": (
                json.dumps(degradation_rate_se)
                if degradation_rate_se is not None
                else None
            ),
            "half_life": json.dumps(half_life) if half_life is not None else None,
            "synthesis_rate": (
                json.dumps(synthesis_rate) if synthesis_rate is not None else None
            ),
            "n_replicates": json.dumps(phenotype.n_replicates),
            "measurement_type": phenotype.measurement_type,
            # --- begin #753: the published interval and the censoring flag ---
            "degradation_rate_lower": (
                json.dumps(phenotype.degradation_rate_lower)
                if phenotype.degradation_rate_lower is not None
                else None
            ),
            "degradation_rate_upper": (
                json.dumps(phenotype.degradation_rate_upper)
                if phenotype.degradation_rate_upper is not None
                else None
            ),
            "confidence_level": phenotype.confidence_level,
            "interval_method": phenotype.interval_method,
            "censoring": (
                json.dumps(
                    {key: str(value) for key, value in phenotype.censoring.items()}
                )
                if phenotype.censoring is not None
                else None
            ),
            # --- end #753 ---
            "replicate_id": phenotype.replicate_id,
        }

    @data_chunker
    def _protein_turnover_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="protein turnover phenotype",
            properties=self._protein_turnover_properties(phenotype),
        )

    def _get_protein_turnover_phenotype_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="protein turnover phenotype",
                    node_label="protein turnover phenotype",
                    properties=self._protein_turnover_properties(phenotype),
                )
            )
        return nodes

    # --- begin #1323: the mRNA turnover family ---
    @staticmethod
    def _mrna_turnover_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of an ``MRNATurnoverPhenotype`` (experiment or reference).

        Every dict keyed by the released gene identifier is a JSON string, as for
        protein turnover. A field the record does not carry (an interval the release
        does not publish) is ``None``. Every field but ``provenance_gaps`` is
        projected, named by its field. The contrast statistics of a release are not
        on this leaf: they are an ``MRNATurnoverContrastPhenotype``.
        """
        mrna_degradation_rate_lower = phenotype.mrna_degradation_rate_lower
        mrna_degradation_rate_upper = phenotype.mrna_degradation_rate_upper
        total_level = phenotype.total_level
        total_level_lower = phenotype.total_level_lower
        total_level_upper = phenotype.total_level_upper
        labeled_level = phenotype.labeled_level
        labeled_level_lower = phenotype.labeled_level_lower
        labeled_level_upper = phenotype.labeled_level_upper
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "mrna_degradation_rate": json.dumps(phenotype.mrna_degradation_rate),
            "mrna_degradation_rate_lower": (
                json.dumps(mrna_degradation_rate_lower)
                if mrna_degradation_rate_lower is not None
                else None
            ),
            "mrna_degradation_rate_upper": (
                json.dumps(mrna_degradation_rate_upper)
                if mrna_degradation_rate_upper is not None
                else None
            ),
            "total_level": json.dumps(total_level) if total_level is not None else None,
            "total_level_lower": (
                json.dumps(total_level_lower) if total_level_lower is not None else None
            ),
            "total_level_upper": (
                json.dumps(total_level_upper) if total_level_upper is not None else None
            ),
            "labeled_level": (
                json.dumps(labeled_level) if labeled_level is not None else None
            ),
            "labeled_level_lower": (
                json.dumps(labeled_level_lower)
                if labeled_level_lower is not None
                else None
            ),
            "labeled_level_upper": (
                json.dumps(labeled_level_upper)
                if labeled_level_upper is not None
                else None
            ),
            "confidence_level": phenotype.confidence_level,
            "interval_method": phenotype.interval_method,
            "measurement_type": phenotype.measurement_type,
            "rate_time_unit": phenotype.rate_time_unit,
            "labeling_time_minutes": phenotype.labeling_time_minutes,
            "n_replicates": phenotype.n_replicates,
            "replicate_id": phenotype.replicate_id,
        }

    @data_chunker
    def _mrna_turnover_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="mrna turnover phenotype",
            properties=self._mrna_turnover_properties(phenotype),
        )

    def _get_mrna_turnover_phenotype_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="mrna turnover phenotype",
                    node_label="mrna turnover phenotype",
                    properties=self._mrna_turnover_properties(phenotype),
                )
            )
        return nodes

    @staticmethod
    def _mrna_turnover_contrast_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of an ``MRNATurnoverContrastPhenotype`` (either side).

        A contrast block and the global fold summary are the JSON of their
        ``model_dump``; a block the record does not carry (every block of a
        reference, which tests nothing) is ``None``. Every field but
        ``provenance_gaps`` is projected, named by its field.
        """
        rate_contrast = phenotype.mrna_degradation_rate_contrast
        total_level_contrast = phenotype.total_level_contrast
        labeled_level_contrast = phenotype.labeled_level_contrast
        global_fold_summary = phenotype.global_fold_summary
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "measurement_type": phenotype.measurement_type,
            "contrast_label": phenotype.contrast_label,
            "test_name": phenotype.test_name,
            "mrna_degradation_rate_contrast": (
                json.dumps(rate_contrast.model_dump(mode="json"))
                if rate_contrast is not None
                else None
            ),
            "total_level_contrast": (
                json.dumps(total_level_contrast.model_dump(mode="json"))
                if total_level_contrast is not None
                else None
            ),
            "labeled_level_contrast": (
                json.dumps(labeled_level_contrast.model_dump(mode="json"))
                if labeled_level_contrast is not None
                else None
            ),
            "p_value_adjustment_method": phenotype.p_value_adjustment_method,
            "global_fold_summary": (
                json.dumps(global_fold_summary.model_dump(mode="json"))
                if global_fold_summary is not None
                else None
            ),
            "n_replicates_condition": phenotype.n_replicates_condition,
            "n_replicates_reference": phenotype.n_replicates_reference,
        }

    @data_chunker
    def _mrna_turnover_contrast_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="mrna turnover contrast phenotype",
            properties=self._mrna_turnover_contrast_properties(phenotype),
        )

    def _get_mrna_turnover_contrast_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="mrna turnover contrast phenotype",
                    node_label="mrna turnover contrast phenotype",
                    properties=self._mrna_turnover_contrast_properties(phenotype),
                )
            )
        return nodes

    # --- end #1323 ---

    # --- begin #857: the protein synthesis-rate family ---
    @staticmethod
    def _protein_synthesis_rate_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``ProteinSynthesisRatePhenotype`` (either side)."""
        se = phenotype.synthesis_rate_se
        n_replicates = phenotype.n_replicates
        censoring = phenotype.censoring
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "synthesis_rate": json.dumps(phenotype.synthesis_rate),
            "synthesis_rate_se": json.dumps(se) if se is not None else None,
            "n_replicates": (
                json.dumps(n_replicates) if n_replicates is not None else None
            ),
            "rate_unit": phenotype.rate_unit.value,
            "generation_time_minutes": phenotype.generation_time_minutes,
            "measurement_type": phenotype.measurement_type,
            "censoring": (
                json.dumps({key: str(value) for key, value in censoring.items()})
                if censoring is not None
                else None
            ),
        }

    @data_chunker
    def _protein_synthesis_rate_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="protein synthesis rate phenotype",
            properties=self._protein_synthesis_rate_properties(phenotype),
        )

    def _get_protein_synthesis_rate_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="protein synthesis rate phenotype",
                    node_label="protein synthesis rate phenotype",
                    properties=self._protein_synthesis_rate_properties(phenotype),
                )
            )
        return nodes

    # --- end #857 ---

    # --- begin #921: the phosphosite intensity family ---
    @staticmethod
    def _phosphosite_intensity_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``PhosphositeIntensityPhenotype`` (either side)."""
        replicate_unit = phenotype.replicate_unit
        phase = phenotype.harvest_growth_phase
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "phosphosite_intensity": json.dumps(phenotype.phosphosite_intensity),
            "quantification": json.dumps(
                {key: status.value for key, status in phenotype.quantification.items()}
            ),
            "sites": json.dumps(
                {
                    key: site.model_dump(mode="json")
                    for key, site in phenotype.sites.items()
                }
            ),
            "measurement_type": phenotype.measurement_type,
            "sample_label": phenotype.sample_label,
            "replicate": phenotype.replicate,
            "replicate_unit": (
                replicate_unit.value if replicate_unit is not None else None
            ),
            "harvest_growth_phase": phase.value if phase is not None else None,
            "harvest_optical_density": phenotype.harvest_optical_density,
        }

    @data_chunker
    def _phosphosite_intensity_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="phosphosite intensity phenotype",
            properties=self._phosphosite_intensity_properties(phenotype),
        )

    def _get_phosphosite_intensity_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="phosphosite intensity phenotype",
                    node_label="phosphosite intensity phenotype",
                    properties=self._phosphosite_intensity_properties(phenotype),
                )
            )
        return nodes

    # --- end #921 ---

    @staticmethod
    def _flux_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``FluxPhenotype`` (experiment or reference)."""
        lower = phenotype.net_flux_lower
        upper = phenotype.net_flux_upper
        sample_unit = phenotype.sample_unit
        target_reaction_ids = phenotype.target_reaction_ids
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            # #800: a reference map the source does not release is a typed gap.
            "net_flux": (
                json.dumps(phenotype.net_flux)
                if phenotype.net_flux is not None
                else None
            ),
            "net_flux_lower": json.dumps(lower) if lower is not None else None,
            "net_flux_upper": json.dumps(upper) if upper is not None else None,
            "net_flux_se": (
                json.dumps(phenotype.net_flux_se)
                if phenotype.net_flux_se is not None
                else None
            ),
            "exchange_flux": (
                json.dumps(phenotype.exchange_flux)
                if phenotype.exchange_flux is not None
                else None
            ),
            "exchange_flux_lower": (
                json.dumps(phenotype.exchange_flux_lower)
                if phenotype.exchange_flux_lower is not None
                else None
            ),
            "exchange_flux_upper": (
                json.dumps(phenotype.exchange_flux_upper)
                if phenotype.exchange_flux_upper is not None
                else None
            ),
            "confidence_level": phenotype.confidence_level,
            "measurement_type": phenotype.measurement_type,
            "n_samples": phenotype.n_samples,
            "sample_unit": str(sample_unit.value) if sample_unit is not None else None,
            "target_reaction_ids": (
                json.dumps(target_reaction_ids)
                if target_reaction_ids is not None
                else None
            ),
            "replicate_id": phenotype.replicate_id,
        }

    @data_chunker
    def _flux_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="flux phenotype",
            properties=self._flux_properties(phenotype),
        )

    def _get_flux_phenotype_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="flux phenotype",
                    node_label="flux phenotype",
                    properties=self._flux_properties(phenotype),
                )
            )
        return nodes

    @staticmethod
    def _promoter_activity_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``PromoterActivityPhenotype`` (experiment or reference).

        Every value is a scalar: a record measures one promoter, so this family has no
        dict-valued field to JSON-encode the way the profile phenotypes do.
        """
        uncertainty_type = phenotype.promoter_activity_uncertainty_type
        sample_unit = phenotype.sample_unit
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "promoter_activity": phenotype.promoter_activity,
            "promoter_activity_se": phenotype.promoter_activity_se,
            "promoter_activity_uncertainty": phenotype.promoter_activity_uncertainty,
            "promoter_activity_uncertainty_type": (
                uncertainty_type.value if uncertainty_type is not None else None
            ),
            "n_samples": phenotype.n_samples,
            "sample_unit": sample_unit.value if sample_unit is not None else None,
            "promoter_name": phenotype.promoter_name,
            "promoter_gene": phenotype.promoter_gene,
            "readout": phenotype.readout.value,
            "reporter_gene": phenotype.reporter_gene,
            "activity_units": phenotype.activity_units,
            "well_id": phenotype.well_id,
        }

    @data_chunker
    def _promoter_activity_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="promoter activity phenotype",
            properties=self._promoter_activity_properties(phenotype),
        )

    def _get_promoter_activity_phenotype_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="promoter activity phenotype",
                    node_label="promoter activity phenotype",
                    properties=self._promoter_activity_properties(phenotype),
                )
            )
        return nodes

    # --- begin #991: the pooled sort-seq expression family ---
    @staticmethod
    def _pooled_sort_seq_expression_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``PooledSortSeqExpressionPhenotype``.

        Every value is a scalar: one record is one library sequence's estimate, so this
        family has no dict-valued field. ``sequence_id`` is the identity key a pooled
        assay carries in place of the sibling's ``well_id``; the sequence itself stays on
        the genotype's perturbation node, so it is not duplicated here.
        """
        uncertainty_type = phenotype.expression_level_uncertainty_type
        sample_unit = phenotype.sample_unit
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "expression_level": phenotype.expression_level,
            "expression_level_se": phenotype.expression_level_se,
            "expression_level_uncertainty": phenotype.expression_level_uncertainty,
            "expression_level_uncertainty_type": (
                uncertainty_type.value if uncertainty_type is not None else None
            ),
            "n_samples": phenotype.n_samples,
            "sample_unit": sample_unit.value if sample_unit is not None else None,
            "sequence_id": phenotype.sequence_id,
            "library_id": phenotype.library_id,
            "read_count": phenotype.read_count,
            "readout": phenotype.readout.value,
            "reporter_gene": phenotype.reporter_gene,
            "expression_units": phenotype.expression_units,
        }

    @data_chunker
    def _pooled_sort_seq_expression_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="pooled sort seq expression phenotype",
            properties=self._pooled_sort_seq_expression_properties(phenotype),
        )

    def _get_pooled_sort_seq_expression_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="pooled sort seq expression phenotype",
                    node_label="pooled sort seq expression phenotype",
                    properties=self._pooled_sort_seq_expression_properties(phenotype),
                )
            )
        return nodes

    # --- end #991 ---

    # --- begin #1427: the pooled barcode-count MPRA family ---
    @staticmethod
    def _pooled_barcode_mpra_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``PooledBarcodeMpraPhenotype``.

        Every value is a scalar: one record is one library sequence's RNA and DNA
        barcode counts in one released sample. A count the release leaves empty is
        ``None`` here, as on the record (its typed gap travels in the serialized
        record). The sequence itself stays on the genotype's perturbation node.
        """
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "rna_count": phenotype.rna_count,
            "dna_count": phenotype.dna_count,
            "sequence_id": phenotype.sequence_id,
            "library_id": phenotype.library_id,
            "replicate_id": phenotype.replicate_id,
            "reporter_gene": phenotype.reporter_gene,
            "count_units": phenotype.count_units,
        }

    @data_chunker
    def _pooled_barcode_mpra_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="pooled barcode mpra phenotype",
            properties=self._pooled_barcode_mpra_properties(phenotype),
        )

    def _get_pooled_barcode_mpra_phenotype_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="pooled barcode mpra phenotype",
                    node_label="pooled barcode mpra phenotype",
                    properties=self._pooled_barcode_mpra_properties(phenotype),
                )
            )
        return nodes

    # --- end #1427 ---

    # --- begin #990: the biosensor fluorescence family ---
    @staticmethod
    def _biosensor_fluorescence_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``BiosensorFluorescencePhenotype``.

        ``sensed_metabolite`` projects the typed ``Compound``'s name, the spelling the
        environment lane's compounds carry, so the sensed metabolite joins the compound
        layer; the compound's own identifiers travel in the serialized record.
        """
        uncertainty_type = phenotype.biosensor_signal_uncertainty_type
        sample_unit = phenotype.sample_unit
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "biosensor_signal": phenotype.biosensor_signal,
            "biosensor_signal_se": phenotype.biosensor_signal_se,
            "biosensor_signal_uncertainty": phenotype.biosensor_signal_uncertainty,
            "biosensor_signal_uncertainty_type": (
                uncertainty_type.value if uncertainty_type is not None else None
            ),
            "n_samples": phenotype.n_samples,
            "sample_unit": sample_unit.value if sample_unit is not None else None,
            "sensed_metabolite": phenotype.sensed_metabolite.name,
            "sensor_name": phenotype.sensor_name,
            "reporter_gene": phenotype.reporter_gene,
            "readout": phenotype.readout.value,
            "signal_units": phenotype.signal_units,
        }

    @data_chunker
    def _biosensor_fluorescence_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="biosensor fluorescence phenotype",
            properties=self._biosensor_fluorescence_properties(phenotype),
        )

    def _get_biosensor_fluorescence_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="biosensor fluorescence phenotype",
                    node_label="biosensor fluorescence phenotype",
                    properties=self._biosensor_fluorescence_properties(phenotype),
                )
            )
        return nodes

    # --- end #990 ---

    # --- begin #1457: the protein-fragment complementation family ---
    @staticmethod
    def _protein_fragment_complementation_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``ProteinFragmentComplementationPhenotype``.

        Every value is a scalar: one record is one variant's fitness in one assay. The
        variant's sequence stays on the genotype's perturbation node, so it is not
        duplicated here; ``variant_hamming_distance`` is the released mutation order.
        """
        fitness_type = phenotype.pca_score_uncertainty_type
        rate_type = phenotype.growth_rate_uncertainty_type
        sample_unit = phenotype.sample_unit
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "assay": phenotype.assay.value,
            "reporter_enzyme": phenotype.reporter_enzyme,
            "interactor_a": phenotype.interactor_a,
            "interactor_b": phenotype.interactor_b,
            "score_scale": phenotype.score_scale.value,
            "pca_score": phenotype.pca_score,
            "pca_score_se": phenotype.pca_score_se,
            "pca_score_uncertainty": phenotype.pca_score_uncertainty,
            "pca_score_uncertainty_type": (
                fitness_type.value if fitness_type is not None else None
            ),
            "growth_rate": phenotype.growth_rate,
            "growth_rate_uncertainty": phenotype.growth_rate_uncertainty,
            "growth_rate_uncertainty_type": (
                rate_type.value if rate_type is not None else None
            ),
            "n_samples": phenotype.n_samples,
            "sample_unit": sample_unit.value if sample_unit is not None else None,
            "variant_hamming_distance": phenotype.variant_hamming_distance,
            "score_units": phenotype.score_units,
            "growth_rate_units": phenotype.growth_rate_units,
            "input_count": phenotype.input_count,
            "output_count": phenotype.output_count,
            "count_unit": phenotype.count_unit,
            "library_id": phenotype.library_id,
            "replicate_id": phenotype.replicate_id,
        }

    @data_chunker
    def _protein_fragment_complementation_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="protein fragment complementation phenotype",
            properties=self._protein_fragment_complementation_properties(phenotype),
        )

    def _get_protein_fragment_complementation_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="protein fragment complementation phenotype",
                    node_label="protein fragment complementation phenotype",
                    properties=self._protein_fragment_complementation_properties(
                        phenotype
                    ),
                )
            )
        return nodes

    # --- end #1457 ---

    # --- begin #1516: the protein fluorescence family ---
    @staticmethod
    def _protein_fluorescence_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``ProteinFluorescencePhenotype``.

        Every value is a scalar and enums project as their value. ``tagged_protein`` is
        the released identifier of the ORF carrying the fusion, verbatim, and is None
        on the non-fluorescent control a reference record reads.
        """
        uncertainty_type = phenotype.protein_fluorescence_uncertainty_type
        sample_unit = phenotype.sample_unit
        fold_change_scale = phenotype.fold_change_scale
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "protein_fluorescence": phenotype.protein_fluorescence,
            "protein_fluorescence_se": phenotype.protein_fluorescence_se,
            "protein_fluorescence_uncertainty": (
                phenotype.protein_fluorescence_uncertainty
            ),
            "protein_fluorescence_uncertainty_type": (
                uncertainty_type.value if uncertainty_type is not None else None
            ),
            "n_samples": phenotype.n_samples,
            "sample_unit": sample_unit.value if sample_unit is not None else None,
            "quantity": phenotype.quantity.value,
            "tagged_protein": phenotype.tagged_protein,
            "reporter_gene": phenotype.reporter_gene,
            "readout": phenotype.readout.value,
            "signal_units": phenotype.signal_units,
            "replicate_id": phenotype.replicate_id,
            "fold_change": phenotype.fold_change,
            "fold_change_scale": (
                fold_change_scale.value if fold_change_scale is not None else None
            ),
            "fold_change_reference_basis": phenotype.fold_change_reference_basis,
        }

    @data_chunker
    def _protein_fluorescence_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="protein fluorescence phenotype",
            properties=self._protein_fluorescence_properties(phenotype),
        )

    def _get_protein_fluorescence_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="protein fluorescence phenotype",
                    node_label="protein fluorescence phenotype",
                    properties=self._protein_fluorescence_properties(phenotype),
                )
            )
        return nodes

    # --- end #1516 ---

    @staticmethod
    def _bacterial_morphology_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``MorphologyPhenotype`` (experiment or reference).

        The two dict-valued fields serialize to JSON strings, the CalMorph convention,
        and ``assay`` rides beside them because the keys inside those strings are only
        interpretable against the assay vocabulary that named them. A profile declared
        unmeasured (``morphology`` None beside its typed gap) is JSON null.
        """
        coefficients = phenotype.morphology_coefficient_of_variation
        sample_unit = phenotype.sample_unit
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "assay": phenotype.assay,
            "morphology": json.dumps(phenotype.morphology),
            "morphology_coefficient_of_variation": (
                json.dumps(coefficients) if coefficients else None
            ),
            "n_samples": phenotype.n_samples,
            "sample_unit": sample_unit.value if sample_unit is not None else None,
            "replicate_id": phenotype.replicate_id,
            "object_class": phenotype.object_class,
        }

    @data_chunker
    def _bacterial_morphology_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="bacterial morphology phenotype",
            properties=self._bacterial_morphology_properties(phenotype),
        )

    def _get_bacterial_morphology_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="bacterial morphology phenotype",
                    node_label="bacterial morphology phenotype",
                    properties=self._bacterial_morphology_properties(phenotype),
                )
            )
        return nodes

    @staticmethod
    def _mrna_number_fraction_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``MrnaNumberFractionPhenotype`` (experiment or reference).

        The per-gene dict serializes to a JSON string, the multi-valued phenotype
        convention; ``n_libraries`` and ``measurement_type`` stay typed so a query can
        tell a single library from a replicate mean without parsing the dict.
        """
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "mrna_number_fraction": json.dumps(phenotype.mrna_number_fraction),
            "n_libraries": phenotype.n_libraries,
            "measurement_type": phenotype.measurement_type,
        }

    @data_chunker
    def _mrna_number_fraction_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="mrna number fraction phenotype",
            properties=self._mrna_number_fraction_properties(phenotype),
        )

    def _get_mrna_number_fraction_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="mrna number fraction phenotype",
                    node_label="mrna number fraction phenotype",
                    properties=self._mrna_number_fraction_properties(phenotype),
                )
            )
        return nodes

    @staticmethod
    def _single_cell_expression_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``SingleCellExpressionPhenotype`` (experiment or reference).

        The four dicts and the three per-cell lists serialize to JSON strings, the
        multi-valued phenotype convention (a gapped dict is the JSON ``null``); the
        totals, the feature-universe pin and ``n_cells`` stay typed so a query can
        size-normalize or tell a single cell from a pseudobulk without parsing a dict.
        Boocock 2025, Jackson 2020 and N'Guessan 2025 all write this one node class
        (#1016).
        """
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "umi_count": json.dumps(phenotype.umi_count),
            "marker_umi_count": json.dumps(phenotype.marker_umi_count),
            "total_umis": phenotype.total_umis,
            "n_features": phenotype.n_features,
            "feature_universe_sha256": phenotype.feature_universe_sha256,
            "n_cells": phenotype.n_cells,
            "cell_cycle_stage_counts": json.dumps(phenotype.cell_cycle_stage_counts),
            "library_cell_counts": json.dumps(phenotype.library_cell_counts),
            "cell_barcodes": json.dumps(phenotype.cell_barcodes),
            "cell_libraries": json.dumps(phenotype.cell_libraries),
            "cell_total_umis": json.dumps(phenotype.cell_total_umis),
            "measurement_type": phenotype.measurement_type,
        }

    @data_chunker
    def _single_cell_expression_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="single cell expression phenotype",
            properties=self._single_cell_expression_properties(phenotype),
        )

    def _get_single_cell_expression_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="single cell expression phenotype",
                    node_label="single cell expression phenotype",
                    properties=self._single_cell_expression_properties(phenotype),
                )
            )
        return nodes

    # --- begin urbonaite2021: the Drop-seq sibling leaf ----------------------- #
    @staticmethod
    def _dropseq_expression_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``DropSeqExpressionPhenotype`` (experiment or reference).

        The two dicts and the three per-cell lists serialize to JSON strings, the
        multi-valued phenotype convention; the totals, the feature-universe pin and
        ``n_cells`` stay typed, as on the 10x sibling's node, so a query can
        size-normalize or tell a single cell from a pooled reference without parsing.
        """
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "dropseq_umi_count": json.dumps(phenotype.dropseq_umi_count),
            "total_umis": phenotype.total_umis,
            "n_features": phenotype.n_features,
            "feature_universe_sha256": phenotype.feature_universe_sha256,
            "n_cells": phenotype.n_cells,
            "library_cell_counts": json.dumps(phenotype.library_cell_counts),
            "cell_barcodes": json.dumps(phenotype.cell_barcodes),
            "cell_libraries": json.dumps(phenotype.cell_libraries),
            "cell_total_umis": json.dumps(phenotype.cell_total_umis),
            "measurement_type": phenotype.measurement_type,
        }

    @data_chunker
    def _dropseq_expression_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="dropseq expression phenotype",
            properties=self._dropseq_expression_properties(phenotype),
        )

    def _get_dropseq_expression_phenotype_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="dropseq expression phenotype",
                    node_label="dropseq expression phenotype",
                    properties=self._dropseq_expression_properties(phenotype),
                )
            )
        return nodes

    # --- end urbonaite2021 ----------------------------------------------------- #

    # --- begin brettner2024: the SPLiT-seq sibling leaf ----------------------- #
    @staticmethod
    def _json_or_none(value: Any) -> str | None:
        """A list as a JSON string; ``None`` (a pool that lists no member) stays None."""
        return None if value is None else json.dumps(value)

    @staticmethod
    def _splitseq_expression_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``SplitSeqExpressionPhenotype`` (experiment or reference).

        The two dicts and the six per-combination lists serialize to JSON strings, the
        multi-valued phenotype convention; the totals, the feature-universe pin and
        ``n_barcodes`` stay typed, as on the droplet siblings' nodes, so a query can
        size-normalize or tell one combination from a pooled reference without
        parsing. A pool that does not list its combinations carries ``None`` for the
        six lists, and the property is then absent, not the string ``"null"``.
        """
        lists = CellAdapter._json_or_none
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "splitseq_umi_count": json.dumps(phenotype.splitseq_umi_count),
            "total_umis": phenotype.total_umis,
            "n_features": phenotype.n_features,
            "feature_universe_sha256": phenotype.feature_universe_sha256,
            "n_barcodes": phenotype.n_barcodes,
            "library_barcode_counts": json.dumps(phenotype.library_barcode_counts),
            "barcodes": lists(phenotype.barcodes),
            "barcode_libraries": lists(phenotype.barcode_libraries),
            "barcode_total_umis": lists(phenotype.barcode_total_umis),
            "round1_primer_wells": lists(phenotype.round1_primer_wells),
            "round1_primer_types": lists(phenotype.round1_primer_types),
            "rt_wells": lists(phenotype.rt_wells),
            "measurement_type": phenotype.measurement_type,
        }

    @data_chunker
    def _splitseq_expression_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="splitseq expression phenotype",
            properties=self._splitseq_expression_properties(phenotype),
        )

    def _get_splitseq_expression_phenotype_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="splitseq expression phenotype",
                    node_label="splitseq expression phenotype",
                    properties=self._splitseq_expression_properties(phenotype),
                )
            )
        return nodes

    # --- end brettner2024 ----------------------------------------------------- #

    # --- begin De Chiara 2022: the life-cycle family -------------------------- #
    @staticmethod
    def _life_cycle_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``LifeCyclePhenotype`` (experiment or reference).

        The keyed time course serializes to a JSON string, the multi-valued phenotype
        convention; the assay and the sample counts stay typed so a query can select
        microscopy counts from flow-cytometry counts without parsing the dict.
        """
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "life_cycle": json.dumps(dict(phenotype.life_cycle)),
            "assay": phenotype.assay.value,
            "n_samples": phenotype.n_samples,
            "sample_unit": (
                None if phenotype.sample_unit is None else phenotype.sample_unit.value
            ),
            "cells_per_sample": phenotype.cells_per_sample,
            "cells_per_sample_is_minimum": phenotype.cells_per_sample_is_minimum,
        }

    @data_chunker
    def _life_cycle_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="life cycle phenotype",
            properties=self._life_cycle_properties(phenotype),
        )

    def _get_life_cycle_phenotype_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="life cycle phenotype",
                    node_label="life cycle phenotype",
                    properties=self._life_cycle_properties(phenotype),
                )
            )
        return nodes

    # --- end De Chiara 2022 -------------------------------------------------- #

    # --- begin Chong 2015 (#1459): the subcellular-localization leaf ---------- #
    @staticmethod
    def _subcellular_localization_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``SubcellularLocalizationPhenotype``.

        The class-to-score map serializes to a JSON string, the multi-valued phenotype
        convention; the tagged protein, the score type and the cell count stay typed so
        a query can select one protein or one kind of score without parsing the map.
        """
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "protein": phenotype.protein,
            "localization_score": json.dumps(dict(phenotype.localization_score)),
            "score_type": phenotype.score_type,
            "n_cells": phenotype.n_cells,
            "replicate_id": phenotype.replicate_id,
        }

    @data_chunker
    def _subcellular_localization_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="subcellular localization phenotype",
            properties=self._subcellular_localization_properties(phenotype),
        )

    def _get_subcellular_localization_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="subcellular localization phenotype",
                    node_label="subcellular localization phenotype",
                    properties=self._subcellular_localization_properties(phenotype),
                )
            )
        return nodes

    # --- end Chong 2015 ------------------------------------------------------ #

    # --- begin Gasch 2001: the genomic-DNA comparison leaf -------------------- #
    @staticmethod
    def _microarray_genomic_dna_ratio_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``MicroarrayGenomicDnaRatioPhenotype`` (experiment or
        reference).

        The per-element dicts serialize to JSON strings, the multi-valued phenotype
        convention; a gapped ``n_replicates`` stays ``None``. The statistic, the
        reference DNA and the platform stay typed, as on the expression ratio leaf.
        """
        counts = phenotype.n_replicates
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "dna_log2_ratio": json.dumps(phenotype.dna_log2_ratio),
            "measurement_type": phenotype.measurement_type,
            "reference_basis": phenotype.reference_basis,
            "array_platform": phenotype.array_platform,
            "n_replicates": json.dumps(counts) if counts is not None else None,
        }

    @data_chunker
    def _microarray_genomic_dna_ratio_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="microarray genomic dna ratio phenotype",
            properties=self._microarray_genomic_dna_ratio_properties(phenotype),
        )

    def _get_microarray_genomic_dna_ratio_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="microarray genomic dna ratio phenotype",
                    node_label="microarray genomic dna ratio phenotype",
                    properties=self._microarray_genomic_dna_ratio_properties(phenotype),
                )
            )
        return nodes

    # --- end Gasch 2001 ------------------------------------------------------ #

    @staticmethod
    def _genome_architecture_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``GenomeArchitecturePhenotype`` (experiment or reference).

        The two dict-valued fields serialize to JSON strings, the multi-valued phenotype
        convention, and ``assay`` rides beside them because a key inside those strings
        is only interpretable against the assay that declares its unit basis. The sample
        id and its archive accession stay typed: they are what makes one stored profile
        traceable to the reads it was measured from.
        """
        dispersion = phenotype.genome_architecture_sd
        uncertainty = phenotype.uncertainty_type
        sample_unit = phenotype.sample_unit
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "assay": phenotype.assay,
            "genome_architecture": json.dumps(phenotype.genome_architecture),
            "genome_architecture_sd": (json.dumps(dispersion) if dispersion else None),
            "uncertainty_type": (
                uncertainty.value if uncertainty is not None else None
            ),
            "n_samples": phenotype.n_samples,
            "sample_unit": sample_unit.value if sample_unit is not None else None,
            "sample_id": phenotype.sample_id,
            "sample_accession": phenotype.sample_accession,
        }

    @data_chunker
    def _genome_architecture_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="genome architecture phenotype",
            properties=self._genome_architecture_properties(phenotype),
        )

    def _get_genome_architecture_phenotype_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="genome architecture phenotype",
                    node_label="genome architecture phenotype",
                    properties=self._genome_architecture_properties(phenotype),
                )
            )
        return nodes

    # --- begin gasch2017 (#1294): full-length single-cell read counts --------- #
    @staticmethod
    def _full_length_single_cell_expression_properties(
        phenotype: Any,
    ) -> dict[str, Any]:
        """Node properties of a ``FullLengthSingleCellExpressionPhenotype``.

        The three dicts and the cell-id list serialize to JSON strings, the
        multi-valued phenotype convention (a gapped or absent dict is the JSON
        ``null``); ``n_cells`` and the three per-cell statistics stay typed, so a query
        can tell a single cell from a pool without parsing a dict.
        Every field but ``provenance_gaps`` is one property named by its field.
        """
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "read_count": json.dumps(phenotype.read_count),
            "normalized_read_count": json.dumps(phenotype.normalized_read_count),
            "normalization": phenotype.normalization.value,
            "spike_in_normalized_read_count": json.dumps(
                phenotype.spike_in_normalized_read_count
            ),
            "n_cells": phenotype.n_cells,
            "cell_ids": json.dumps(phenotype.cell_ids),
            "total_reads": phenotype.total_reads,
            "spike_in_reads": phenotype.spike_in_reads,
            "n_genes_detected": phenotype.n_genes_detected,
            "measurement_type": phenotype.measurement_type,
        }

    @data_chunker
    def _full_length_single_cell_expression_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="full length single cell expression phenotype",
            properties=self._full_length_single_cell_expression_properties(phenotype),
        )

    def _get_full_length_single_cell_expression_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="full length single cell expression phenotype",
                    node_label="full length single cell expression phenotype",
                    properties=self._full_length_single_cell_expression_properties(
                        phenotype
                    ),
                )
            )
        return nodes

    # --- end gasch2017 -------------------------------------------------------- #

    # --- begin Brogaard 2012 (#1469): the nucleosome-position phenotype ------- #
    @staticmethod
    def _nucleosome_position_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``NucleosomePositionPhenotype`` (experiment or reference).

        The calls serialize to one JSON string, the multi-valued phenotype convention:
        a list of ``[chromosome, start, ncp_score, ncp_score_noise_ratio]`` rows in
        release order, whose column names are the ``NucleosomeCall`` fields a point
        locus sets (``end`` and ``strand`` are ``None`` on every call). A map is
        hundreds of thousands of calls, so the row form is used instead of a dict per
        call. ``genome_build`` rides beside it as the JSON of the
        ``ReleasedGenomeBuild`` (build name, coordinate convention and its typed gap),
        because a position means nothing without the build and the counting
        convention the release names, and ``call_ref`` as the JSON of the
        ``ArtifactRef`` pinning the released table the calls are read from. The
        properties are exactly the
        phenotype's fields, which is what pairs the node class with the schema class.
        A reference map, which does not exist, has no string.
        """
        calls = phenotype.nucleosomes
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "map_kind": phenotype.map_kind.value,
            "genome_build": phenotype.genome_build.model_dump_json(),
            "nucleosomes": (
                json.dumps(
                    [
                        [
                            call.chromosome,
                            call.start,
                            call.ncp_score,
                            call.ncp_score_noise_ratio,
                        ]
                        for call in calls
                    ]
                )
                if calls is not None
                else None
            ),
            "call_ref": (
                phenotype.call_ref.model_dump_json()
                if phenotype.call_ref is not None
                else None
            ),
            "n_samples": phenotype.n_samples,
        }

    @data_chunker
    def _nucleosome_position_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="nucleosome position phenotype",
            properties=self._nucleosome_position_properties(phenotype),
        )

    def _get_nucleosome_position_phenotype_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="nucleosome position phenotype",
                    node_label="nucleosome position phenotype",
                    properties=self._nucleosome_position_properties(phenotype),
                )
            )
        return nodes

    # --- end Brogaard 2012 --------------------------------------------------- #

    # --- begin #1292: the single-cell normalized-expression phenotype -------- #
    @staticmethod
    def _single_cell_normalized_expression_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``SingleCellNormalizedExpressionPhenotype``.

        The per-feature dict (one list of released values per feature name) and the
        cell labels serialize to JSON strings, the multi-valued phenotype convention;
        the cell count, the normalization and the assay tag stay typed so a query can
        tell one cell from a reference mean without parsing the dict.
        """
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "normalized_expression": json.dumps(dict(phenotype.normalized_expression)),
            "n_cells": phenotype.n_cells,
            "cell_ids": json.dumps(phenotype.cell_ids),
            "normalization": phenotype.normalization,
            "measurement_type": phenotype.measurement_type,
        }

    @data_chunker
    def _single_cell_normalized_expression_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="single cell normalized expression phenotype",
            properties=self._single_cell_normalized_expression_properties(phenotype),
        )

    def _get_single_cell_normalized_expression_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="single cell normalized expression phenotype",
                    node_label="single cell normalized expression phenotype",
                    properties=self._single_cell_normalized_expression_properties(
                        phenotype
                    ),
                )
            )
        return nodes

    # --- end #1292 ------------------------------------------------------------ #

    # --- begin Kaplan 2009 (#1630): the two MNase-seq phenotypes -------------- #
    @staticmethod
    def _mnase_nucleosome_occupancy_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``MnaseNucleosomeOccupancyPhenotype``.

        The track is not a property. One track is about 10.8 million per-base-pair
        values, and the record's full typed phenotype is already held byte for byte
        in the Experiment blob, so the node carries what a query filters on: the
        genome build (the JSON of the ``ReleasedGenomeBuild``), every chromatin
        preparation the track averages, the replicate count, and ``track_ref``, the
        JSON of the ``ArtifactRef`` pinning the released file the track is read
        from. A reference track, which does not exist, has no ``track_ref``.
        """
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "genome_build": phenotype.genome_build.model_dump_json(),
            "chromatin_preparations": [
                preparation.value for preparation in phenotype.chromatin_preparations
            ],
            "track_ref": (
                phenotype.track_ref.model_dump_json()
                if phenotype.track_ref is not None
                else None
            ),
            "n_samples": phenotype.n_samples,
        }

    @data_chunker
    def _mnase_nucleosome_occupancy_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="mnase nucleosome occupancy phenotype",
            properties=self._mnase_nucleosome_occupancy_properties(phenotype),
        )

    def _get_mnase_nucleosome_occupancy_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="mnase nucleosome occupancy phenotype",
                    node_label="mnase nucleosome occupancy phenotype",
                    properties=self._mnase_nucleosome_occupancy_properties(phenotype),
                )
            )
        return nodes

    @staticmethod
    def _mnase_mapped_fragment_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``MnaseMappedFragmentPhenotype``.

        The rows are not a property, for the reason the occupancy track is not: a
        replicate table is 2 to 3 million rows and the Experiment blob already holds
        them. The node carries the genome build, the replicate's chromatin
        preparation, its label as released, and ``fragment_ref``, the JSON of the
        ``ArtifactRef`` pinning the released table (``None`` on a reference).
        """
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "genome_build": phenotype.genome_build.model_dump_json(),
            "chromatin_preparation": phenotype.chromatin_preparation.value,
            "replicate_id": phenotype.replicate_id,
            "fragment_ref": (
                phenotype.fragment_ref.model_dump_json()
                if phenotype.fragment_ref is not None
                else None
            ),
        }

    @data_chunker
    def _mnase_mapped_fragment_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="mnase mapped fragment phenotype",
            properties=self._mnase_mapped_fragment_properties(phenotype),
        )

    def _get_mnase_mapped_fragment_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="mnase mapped fragment phenotype",
                    node_label="mnase mapped fragment phenotype",
                    properties=self._mnase_mapped_fragment_properties(phenotype),
                )
            )
        return nodes

    # --- end Kaplan 2009 ------------------------------------------------------ #

    # --- begin #913: the fitness-contrast phenotype --------------------------- #
    @staticmethod
    def _fitness_contrast_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``FitnessContrastPhenotype`` (experiment or reference).

        Every field but ``provenance_gaps`` is a scalar property named by its field, so
        the phenotype <-> node class bijection matches it without an alias table.
        """
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "measurement_type": phenotype.measurement_type,
            "test_name": phenotype.test_name,
            "contrast_label": phenotype.contrast_label,
            "t_statistic": phenotype.t_statistic,
            "p_value": phenotype.p_value,
            "q_value": phenotype.q_value,
            "q_value_method": phenotype.q_value_method,
            "q_value_adjusted": phenotype.q_value_adjusted,
            "q_value_adjustment_method": phenotype.q_value_adjustment_method,
            "n_replicates_condition": phenotype.n_replicates_condition,
            "n_replicates_reference": phenotype.n_replicates_reference,
        }

    @data_chunker
    def _fitness_contrast_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="fitness contrast phenotype",
            properties=self._fitness_contrast_properties(phenotype),
        )

    def _get_fitness_contrast_phenotype_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="fitness contrast phenotype",
                    node_label="fitness contrast phenotype",
                    properties=self._fitness_contrast_properties(phenotype),
                )
            )
        return nodes

    # --- end #913 ---------------------------------------------------------------- #

    # --- begin #1519: the two RPKM leaves (Weinberg 2016) ------------------------- #

    @staticmethod
    def _ribosome_footprint_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``RibosomeFootprintPhenotype`` (experiment or reference).

        The per-gene density dict serializes to a JSON string, the multi-valued
        phenotype convention, keyed by the gene names the release prints; a released 0
        stays a 0 inside it.
        """
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "footprint_rpkm": json.dumps(phenotype.footprint_rpkm),
            "measurement_type": phenotype.measurement_type,
            "replicate_id": phenotype.replicate_id,
        }

    @data_chunker
    def _ribosome_footprint_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="ribosome footprint phenotype",
            properties=self._ribosome_footprint_properties(phenotype),
        )

    def _get_ribosome_footprint_phenotype_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="ribosome footprint phenotype",
                    node_label="ribosome footprint phenotype",
                    properties=self._ribosome_footprint_properties(phenotype),
                )
            )
        return nodes

    @staticmethod
    def _rnaseq_rpkm_expression_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``RNASeqRPKMExpressionPhenotype`` (experiment or reference).

        The per-gene abundance dict serializes to a JSON string, the multi-valued
        phenotype convention. ``rna_selection`` stays typed beside it: two libraries of
        one culture that differ only in the mRNA enrichment are different measurements,
        and it is the property a query tells them apart by.
        """
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "expression_rpkm": json.dumps(phenotype.expression_rpkm),
            "rna_selection": phenotype.rna_selection,
            "measurement_type": phenotype.measurement_type,
            "replicate_id": phenotype.replicate_id,
        }

    @data_chunker
    def _rnaseq_rpkm_expression_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="rnaseq rpkm expression phenotype",
            properties=self._rnaseq_rpkm_expression_properties(phenotype),
        )

    def _get_rnaseq_rpkm_expression_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="rnaseq rpkm expression phenotype",
                    node_label="rnaseq rpkm expression phenotype",
                    properties=self._rnaseq_rpkm_expression_properties(phenotype),
                )
            )
        return nodes

    # --- end #1519 --------------------------------------------------------------- #

    # --- begin Nagalakshmi 2008: log2 RNA-seq levels and transcript ends -------- #

    @staticmethod
    def _rnaseq_log_expression_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of an ``RNASeqLogExpressionPhenotype`` (either side).

        The per-gene log2 level dict serializes to a JSON string, the multi-valued
        phenotype convention, keyed by the gene names the release prints. Every
        property is named by its field.
        """
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "expression_log2": json.dumps(phenotype.expression_log2),
            "measurement_type": phenotype.measurement_type,
            "replicate_id": phenotype.replicate_id,
        }

    @data_chunker
    def _rnaseq_log_expression_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="rnaseq log expression phenotype",
            properties=self._rnaseq_log_expression_properties(phenotype),
        )

    def _get_rnaseq_log_expression_phenotype_reference_nodes(
        self,
    ) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="rnaseq log expression phenotype",
                    node_label="rnaseq log expression phenotype",
                    properties=self._rnaseq_log_expression_properties(phenotype),
                )
            )
        return nodes

    @staticmethod
    def _transcript_boundary_properties(phenotype: Any) -> dict[str, Any]:
        """Node properties of a ``TranscriptBoundaryPhenotype`` (experiment or reference).

        The calls serialize to one JSON string, the multi-valued phenotype convention:
        a list of ``[gene, chromosome, start, end, strand, five_prime_end,
        three_prime_end, five_prime_utr_length, three_prime_utr_length,
        five_prime_utr_flag]`` rows in release order, whose column names are the
        ``TranscriptBoundaryCall`` fields; an end, a length or a flag the release does
        not print is ``null`` in its column. ``genome_build`` rides beside it as the
        JSON of the shared ``ReleasedGenomeBuild``, because a coordinate means nothing
        without the build the release names, and ``call_ref`` as the JSON of the
        ``ArtifactRef`` pinning the released table. A reference map, which does not
        exist, has neither a call string nor a table.
        """
        calls = phenotype.boundaries
        call_ref = phenotype.call_ref
        return {
            "graph_level": phenotype.graph_level,
            "label_name": phenotype.label_name,
            "label_statistic_name": phenotype.label_statistic_name,
            "genome_build": phenotype.genome_build.model_dump_json(),
            "boundaries": (
                json.dumps(
                    [
                        [
                            call.gene,
                            call.chromosome,
                            call.start,
                            call.end,
                            call.strand,
                            call.five_prime_end,
                            call.three_prime_end,
                            call.five_prime_utr_length,
                            call.three_prime_utr_length,
                            call.five_prime_utr_flag,
                        ]
                        for call in calls
                    ]
                )
                if calls is not None
                else None
            ),
            "call_ref": call_ref.model_dump_json() if call_ref is not None else None,
        }

    @data_chunker
    def _transcript_boundary_phenotype_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        phenotype = data["experiment"].phenotype
        phenotype_id = hashlib.sha256(
            json.dumps(phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherNode(
            node_id=phenotype_id,
            preferred_id=f"phenotype_{phenotype_id}",
            node_label="transcript boundary phenotype",
            properties=self._transcript_boundary_properties(phenotype),
        )

    def _get_transcript_boundary_phenotype_reference_nodes(self) -> list[BioCypherNode]:
        nodes = []
        seen_node_ids: set[str] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            phenotype = data.reference.phenotype_reference
            phenotype_id = hashlib.sha256(
                json.dumps(phenotype.model_dump()).encode("utf-8")
            ).hexdigest()
            if phenotype_id in seen_node_ids:
                continue
            seen_node_ids.add(phenotype_id)
            nodes.append(
                BioCypherNode(
                    node_id=phenotype_id,
                    preferred_id="transcript boundary phenotype",
                    node_label="transcript boundary phenotype",
                    properties=self._transcript_boundary_properties(phenotype),
                )
            )
        return nodes

    # --- end Nagalakshmi 2008 ---------------------------------------------------- #

    def _get_dataset_nodes(self) -> list[BioCypherNode]:
        nodes = [
            BioCypherNode(
                node_id=self.dataset.name,
                preferred_id=self.dataset.name,
                node_label="dataset",
            )
        ]
        return nodes

    @data_chunker
    def _publication_node(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherNode:
        publication = data["publication"]
        publication_id = hashlib.sha256(
            json.dumps(publication.model_dump()).encode("utf-8")
        ).hexdigest()
        # A non-journal source (a dissertation, a preliminary-exam report, an in-house
        # measurement) has no PubMed id and no DOI, so the preferred id falls back to
        # the DOI and then to the deposited document's identifier (path + sha256). The
        # fallback order is pubmed -> doi -> identifier, and a source carrying none of
        # the three cannot exist: Publication's validator requires a doi/pmid for a
        # journal article and an identifier for every other source type.
        preferred = publication.pubmed_id or publication.doi or publication.identifier

        return BioCypherNode(
            node_id=publication_id,
            preferred_id=f"publication_{preferred}",
            node_label="publication",
            properties={
                "pubmed_id": publication.pubmed_id,
                "pubmed_url": publication.pubmed_url,
                "doi": publication.doi,
                "doi_url": publication.doi_url,
                "source_type": publication.source_type.value,
                "title": publication.title,
                "identifier": publication.identifier,
                "identifier_url": publication.identifier_url,
                "serialized_data": json.dumps(publication.model_dump()),
            },
        )

    # edges
    def _get_experiment_reference_to_dataset_edges(self) -> list[BioCypherEdge]:
        edges = []
        for data in self.dataset.experiment_reference_index:
            reference_id = hashlib.sha256(
                json.dumps(data.reference.model_dump()).encode("utf-8")
            ).hexdigest()
            edge = BioCypherEdge(
                source_id=reference_id,
                target_id=self.dataset.name,
                relationship_label="experiment reference member of",
            )
            edges.append(edge)
        return edges

    @data_chunker
    def _experiment_to_dataset_edge(
        self, data: dict[str, Any], method_name: str
    ) -> list[BioCypherEdge]:
        experiment_id = hashlib.sha256(
            json.dumps(data["experiment"].model_dump()).encode("utf-8")
        ).hexdigest()
        edge = BioCypherEdge(
            source_id=experiment_id,
            target_id=self.dataset.name,
            relationship_label="experiment member of",
        )
        return edge  # type: ignore[no-any-return]  # BioCypherEdge is Any (biocypher untyped)

    @data_chunker
    def _experiment_reference_to_experiment_edge(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherEdge:
        experiment_id = hashlib.sha256(
            json.dumps(data["experiment"].model_dump()).encode("utf-8")
        ).hexdigest()
        experiment_ref_id = hashlib.sha256(
            json.dumps(data["reference"].model_dump()).encode("utf-8")
        ).hexdigest()
        edge = BioCypherEdge(
            source_id=experiment_ref_id,
            target_id=experiment_id,
            relationship_label="experiment reference of",
        )
        return edge

    @data_chunker
    def _genotype_to_experiment_edge(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherEdge:
        experiment_id = hashlib.sha256(
            json.dumps(data["experiment"].model_dump()).encode("utf-8")
        ).hexdigest()
        genotype = data["experiment"].genotype
        genotype_id = hashlib.sha256(
            json.dumps(genotype.model_dump()).encode("utf-8")
        ).hexdigest()
        edge = BioCypherEdge(
            source_id=genotype_id,
            target_id=experiment_id,
            relationship_label="genotype member of",
        )
        return edge

    @data_chunker
    def _perturbation_to_genotype_edges(
        self, data: dict[str, Any], method_name: str
    ) -> list[BioCypherEdge]:
        edges = []
        genotype = data["experiment"].genotype
        # genotype_id is invariant across this genotype's perturbations, so hash it
        # ONCE. Recomputing it inside the loop re-serializes the entire genotype
        # (all perturbations) every iteration -- O(P^2) per record, catastrophic for
        # natural isolates (~5k perturbations each: ~33 h for Caudal vs seconds).
        genotype_id = hashlib.sha256(
            json.dumps(genotype.model_dump()).encode("utf-8")
        ).hexdigest()
        for perturbation in genotype.perturbations:
            perturbation_id = hashlib.sha256(
                json.dumps(perturbation.model_dump()).encode("utf-8")
            ).hexdigest()
            edges.append(
                BioCypherEdge(
                    source_id=perturbation_id,
                    target_id=genotype_id,
                    relationship_label="perturbation member of",
                )
            )
        return edges

    @data_chunker
    def _perturbation_to_genome_edges(
        self, data: dict[str, Any], method_name: str
    ) -> list[BioCypherEdge]:
        """``perturbation of genome``: each perturbation to the genome it is written against.

        The genome node id is computable per record because the chunk carries the
        record's reference (``data["reference"]``), the same slot the verifiers read, so
        no extra pass is needed. OFF in every conf: the ``host_genome`` property on the
        node is the mandatory join key, and this edge costs one row per perturbation per
        record, the order of ``perturbation member of`` (47.3 M rows in 124 of 170
        adapters of the job 4901 partial). A conf opts in by listing
        ``perturbation to genome (chunked)``; the first build that does measures it.

        A perturbation whose namespace projects to no assembly (``host_genome`` None,
        the Peter 2018 pangenome ORFs) gets no edge: the record's genome node pins the
        S288C set its other identifiers are written against, which is not the set a
        pangenome ORF id is written in, and the edge is the traversal form of the
        property, so it is absent exactly where the property is null.
        """
        genome_id = self._genome_node_id(data["reference"].genome_reference)
        return [
            BioCypherEdge(
                source_id=hashlib.sha256(
                    json.dumps(perturbation.model_dump()).encode("utf-8")
                ).hexdigest(),
                target_id=genome_id,
                relationship_label="perturbation of genome",
            )
            for perturbation in data["experiment"].genotype.perturbations
            if HOST_GENOME_OF_NAMESPACE[perturbation.gene_namespace] is not None
        ]

    @data_chunker
    def _environment_to_experiment_edge(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherEdge:
        experiment_id = hashlib.sha256(
            json.dumps(data["experiment"].model_dump()).encode("utf-8")
        ).hexdigest()
        environment_id = self._environment_node_id(data["experiment"].environment)
        edge = BioCypherEdge(
            source_id=environment_id,
            target_id=experiment_id,
            relationship_label="environment member of",
        )
        return edge

    def _get_environment_to_experiment_reference_edges(self) -> list[BioCypherEdge]:
        edges = []
        seen_environment_experiment_ref_pairs: set[tuple[str, str]] = set()
        for i, data in tqdm(enumerate(self.dataset.experiment_reference_index)):
            experiment_ref_id = hashlib.sha256(
                json.dumps(data.reference.model_dump()).encode("utf-8")
            ).hexdigest()
            environment_id = self._environment_node_id(
                data.reference.environment_reference
            )
            env_experiment_ref_pair = (environment_id, experiment_ref_id)
            if env_experiment_ref_pair not in seen_environment_experiment_ref_pairs:
                seen_environment_experiment_ref_pairs.add(env_experiment_ref_pair)

                edge = BioCypherEdge(
                    source_id=environment_id,
                    target_id=experiment_ref_id,
                    relationship_label="environment member of",
                )
                edges.append(edge)
        return edges

    @data_chunker
    def _phenotype_to_experiment_edge(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherEdge:
        experiment_id = hashlib.sha256(
            json.dumps(data["experiment"].model_dump()).encode("utf-8")
        ).hexdigest()
        phenotype_id = hashlib.sha256(
            json.dumps(data["experiment"].phenotype.model_dump()).encode("utf-8")
        ).hexdigest()
        edge = BioCypherEdge(
            source_id=phenotype_id,
            target_id=experiment_id,
            relationship_label="phenotype member of",
        )
        return edge

    @data_chunker
    def _media_to_environment_edge(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherEdge:
        environment_id = self._environment_node_id(data["experiment"].environment)
        media_id = self._media_node_id(data["experiment"].environment.media)
        edge = BioCypherEdge(
            source_id=media_id,
            target_id=environment_id,
            relationship_label="media member of",
        )
        return edge

    @data_chunker
    def _temperature_to_environment_edge(
        self, data: dict[str, Any], method_name: str
    ) -> list[BioCypherEdge]:
        """Link temperature to environment, or nothing when temperature is gapped."""
        environment = data["experiment"].environment
        temperature = environment.temperature
        if temperature is None:
            return []
        environment_id = self._environment_node_id(environment)
        temperature_id = self._temperature_node_id(temperature)
        return [
            BioCypherEdge(
                source_id=temperature_id,
                target_id=environment_id,
                relationship_label="temperature member of",
            )
        ]

    @data_chunker
    def _environment_perturbation_to_environment_edges(
        self, data: dict[str, Any], method_name: str
    ) -> list[BioCypherEdge]:
        environment = data["experiment"].environment
        environment_id = self._environment_node_id(environment)
        return [
            BioCypherEdge(
                source_id=self._environment_perturbation_node_id(perturbation),
                target_id=environment_id,
                relationship_label="environment perturbation member of",
            )
            for perturbation in environment.perturbations
        ]

    def _get_environment_perturbation_to_environment_reference_edges(
        self,
    ) -> list[BioCypherEdge]:
        edges = []
        seen_pairs: set[tuple[str, str]] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            environment = data.reference.environment_reference
            environment_id = self._environment_node_id(environment)
            for perturbation in environment.perturbations:
                perturbation_id = self._environment_perturbation_node_id(perturbation)
                pair = (perturbation_id, environment_id)
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    edges.append(
                        BioCypherEdge(
                            source_id=perturbation_id,
                            target_id=environment_id,
                            relationship_label="environment perturbation member of",
                        )
                    )
        return edges

    def _get_genome_to_experiment_reference_edges(self) -> list[BioCypherEdge]:
        edges = []
        seen_genome_experiment_ref_pairs: set[tuple[str, str]] = set()
        for i, data in tqdm(enumerate(self.dataset.experiment_reference_index)):
            experiment_ref_id = hashlib.sha256(
                json.dumps(data.reference.model_dump()).encode("utf-8")
            ).hexdigest()
            genome_id = hashlib.sha256(
                json.dumps(data.reference.genome_reference.model_dump()).encode("utf-8")
            ).hexdigest()
            genome_experiment_ref_pair = (genome_id, experiment_ref_id)
            if genome_experiment_ref_pair not in seen_genome_experiment_ref_pairs:
                seen_genome_experiment_ref_pairs.add(genome_experiment_ref_pair)
                edge = BioCypherEdge(
                    source_id=genome_id,
                    target_id=experiment_ref_id,
                    relationship_label="genome member of",
                )
                edges.append(edge)
        return edges

    def _get_phenotype_to_experiment_reference_edges(self) -> list[BioCypherEdge]:
        edges = []
        seen_phenotype_experiment_ref_pairs: set[tuple[str, str]] = set()
        for data in tqdm(self.dataset.experiment_reference_index):
            experiment_ref_id = hashlib.sha256(
                json.dumps(data.reference.model_dump()).encode("utf-8")
            ).hexdigest()
            phenotype_id = hashlib.sha256(
                json.dumps(data.reference.phenotype_reference.model_dump()).encode(
                    "utf-8"
                )
            ).hexdigest()
            phenotype_experiment_ref_pair = (phenotype_id, experiment_ref_id)
            if phenotype_experiment_ref_pair not in seen_phenotype_experiment_ref_pairs:
                seen_phenotype_experiment_ref_pairs.add(phenotype_experiment_ref_pair)
                edge = BioCypherEdge(
                    source_id=phenotype_id,
                    target_id=experiment_ref_id,
                    relationship_label="phenotype member of",
                )
                edges.append(edge)
        return edges

    @data_chunker
    def _publication_to_experiment_edge(
        self, data: dict[str, Any], method_name: str
    ) -> BioCypherEdge:
        experiment_id = hashlib.sha256(
            json.dumps(data["experiment"].model_dump()).encode("utf-8")
        ).hexdigest()
        publication_id = hashlib.sha256(
            json.dumps(data["publication"].model_dump()).encode("utf-8")
        ).hexdigest()
        return BioCypherEdge(
            source_id=publication_id,
            target_id=experiment_id,
            relationship_label="mentions",
        )


if __name__ == "__main__":
    pass
