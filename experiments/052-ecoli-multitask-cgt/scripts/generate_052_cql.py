# experiments/052-ecoli-multitask-cgt/scripts/generate_052_cql.py
# [[experiments.052-ecoli-multitask-cgt.scripts.generate_052_cql]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/052-ecoli-multitask-cgt/scripts/generate_052_cql
"""Generate the experiment 052 query: the E. coli multitask training set as ONE query.

Nine served dataset blocks over two perturbation layers on the same gene axis, the
E. coli analog of the yeast 046 betaxanthin query
(``experiments/046-betaxanthin-omics-cotarget/scripts/generate_046_cql.py``). The target
lives in the CRISPRi layer, in the Rapp 2026 FI-MS metabolome; the Keio deletion layer
carries growth, morphology, yield and essentiality on the same genes through a different
perturbation technology.

* CRISPRi layer, MG1655 pin, M9 glucose and LB: ``MetabolomeRapp2026Dataset``,
  ``GrowthAucRapp2026Dataset``, ``TargetedMetabolomeRapp2026Dataset``,
  ``CrispriGeneFitnessWang2018Dataset``.
* Keio deletion layer, BW25113 pin: ``MetabolomeFuhrer2017Dataset``,
  ``GrowthRateCampos2018Dataset``, ``MorphologyCampos2018Dataset``,
  ``GrowthYieldBaba2006Dataset``, ``GeneEssentialityBaba2006Dataset``.

THE PERTURBATION CLAUSE IS DESIGNED FROM WHAT THE SERVED GRAPH HOLDS, measured
2026-12-29 by read-only COUNT queries against ``tc-neo4j-readonly`` (KG 5.0, release
``2026.12.18-b3a3745c``) and recorded in ``PERTURBATIONS_PER_GENOTYPE`` and
``PERTURBATION_TYPES`` below. Three findings shape it:

1. Each of the nine carries exactly ONE perturbation type, and all three types in use
   (``deletion_strain``, ``crispr_interference``, ``released_identifier``) are
   gene-level. There is no cassette, allele or pathway perturbation to pass through,
   which is what the yeast clause spent most of its length on.
2. Five of the nine carry zero-perturbation records: the wild-type or control strains
   the screen measured alongside its library (Campos 240 each arm, Fuhrer 96, Rapp
   metabolome 30, Rapp targeted 5). They are kept, as a separately counted class.
3. Two carry multi-perturbation records: Wang 2018 gene fitness 85 records over 2 to 8
   knockdowns, Fuhrer 2017 111 records over 2 to 3 deletions. They are excluded and
   counted, because this experiment trains on single-gene perturbation.

NO GENE SET IS GATED INSIDE THE QUERY. The yeast clause tested a deleted ORF against
``$gene_set`` and admitted ``released_identifier`` without that test; here every block
is admitted without any gene test, because the released identifiers of this store are
JW numbers (Baba, Fuhrer) and ``BW25113_`` locus tags (Campos) whose resolution to an
MG1655 b-number is a read-time step (``query_census_052.py``), not a server-side filter.
The query therefore takes no parameters.

Property-shaped RETURN (``e.serialized_data AS e_serialized``), ``ORDER BY e.id`` and
one ``{partition}`` marker per block, so a build can run the partitioned raw stage or a
single session, which strips the marker.

It also writes ONE QUERY PER BLOCK to ``queries/datasets/<slug>.cql``: the same
perturbation clause, that block alone, no ``UNION ALL``, so a single block can be pulled
or counted without streaming the other eight (the Fuhrer block is 8.4 GB of the 10 GB
union). The per-block files are generated from the same ``block()`` function as the union,
so the clause cannot drift between them, and ``ecoli_multitask_052.cql`` is byte-identical
to what it was before they existed.

Run from the repo root; it writes ``queries/ecoli_multitask_052.cql`` and
``queries/datasets/*.cql``:
    python experiments/052-ecoli-multitask-cgt/scripts/generate_052_cql.py
"""

from __future__ import annotations

import os
import os.path as osp

QUERY_NAME = "ecoli_multitask_052.cql"
#: Directory, under ``queries/``, of the one-block queries.
PER_BLOCK_DIR = "datasets"

#: The served release this query was designed and pinned against.
KG_RELEASE = "2026.12.18-b3a3745c"
KG_VERSION = "5.0"

#: Perturbation types that name ONE gene of the host genome, measured on the served
#: nodes of these nine datasets. A record keeps its block when its genotype carries at
#: most one perturbation and every perturbation it carries is of one of these types.
GENE_LEVEL_PERTURBATION_TYPES: tuple[str, ...] = (
    "deletion_strain",
    "crispr_interference",
    "released_identifier",
)

# (dataset id, layer, phenotype class, graph_level); the class is a comment, the filter
# is the level. Both are measured, not assumed: ``MorphologyCampos2018Dataset`` sits on
# ``BacterialMorphologyPhenotype``, not ``MorphologyPhenotype``.
BLOCKS: list[tuple[str, str, str, str]] = [
    ("MetabolomeRapp2026Dataset", "crispri", "MetabolitePhenotype", "metabolism"),
    ("GrowthAucRapp2026Dataset", "crispri", "FitnessPhenotype", "global"),
    (
        "TargetedMetabolomeRapp2026Dataset",
        "crispri",
        "MetabolitePhenotype",
        "metabolism",
    ),
    (
        "CrispriGeneFitnessWang2018Dataset",
        "crispri",
        "EnvironmentResponsePhenotype",
        "global",
    ),
    ("MetabolomeFuhrer2017Dataset", "keio", "MetabolitePhenotype", "metabolism"),
    ("GrowthRateCampos2018Dataset", "keio", "EnvironmentResponsePhenotype", "global"),
    ("MorphologyCampos2018Dataset", "keio", "BacterialMorphologyPhenotype", "global"),
    ("GrowthYieldBaba2006Dataset", "keio", "EnvironmentResponsePhenotype", "global"),
    ("GeneEssentialityBaba2006Dataset", "keio", "GeneEssentialityPhenotype", "node"),
]

#: Served ``n_experiments`` per dataset, KG 5.0 release 2026.12.18-b3a3745c. Read from
#: the served build manifest and confirmed by ``ExperimentMemberOf`` COUNT queries
#: against the live read-only store, which agree exactly. The census reports returned
#: against these, so a block that silently loses records is visible.
SERVED_COUNTS: dict[str, int] = {
    "MetabolomeRapp2026Dataset": 3024,
    "GrowthAucRapp2026Dataset": 1515,
    "TargetedMetabolomeRapp2026Dataset": 482,
    "CrispriGeneFitnessWang2018Dataset": 20158,
    "MetabolomeFuhrer2017Dataset": 11570,
    "GrowthRateCampos2018Dataset": 4024,
    "MorphologyCampos2018Dataset": 4024,
    "GrowthYieldBaba2006Dataset": 11735,
    "GeneEssentialityBaba2006Dataset": 4288,
}

#: Measured histogram of perturbations per genotype, per dataset (read-only COUNT
#: queries, 2026-12-29). The clause keeps bucket 0 (wild type) and bucket 1, and
#: excludes every bucket above 1.
PERTURBATIONS_PER_GENOTYPE: dict[str, dict[int, int]] = {
    "MetabolomeRapp2026Dataset": {0: 30, 1: 2994},
    "GrowthAucRapp2026Dataset": {1: 1515},
    "TargetedMetabolomeRapp2026Dataset": {0: 5, 1: 477},
    "CrispriGeneFitnessWang2018Dataset": {
        1: 20073,
        2: 29,
        3: 19,
        4: 5,
        5: 11,
        6: 10,
        7: 10,
        8: 1,
    },
    "MetabolomeFuhrer2017Dataset": {0: 96, 1: 11363, 2: 90, 3: 21},
    "GrowthRateCampos2018Dataset": {0: 240, 1: 3784},
    "MorphologyCampos2018Dataset": {0: 240, 1: 3784},
    "GrowthYieldBaba2006Dataset": {1: 11735},
    "GeneEssentialityBaba2006Dataset": {1: 4288},
}

#: The ONE perturbation type each dataset's served perturbations carry, measured.
PERTURBATION_TYPES: dict[str, str] = {
    "MetabolomeRapp2026Dataset": "crispr_interference",
    "GrowthAucRapp2026Dataset": "crispr_interference",
    "TargetedMetabolomeRapp2026Dataset": "crispr_interference",
    "CrispriGeneFitnessWang2018Dataset": "crispr_interference",
    "MetabolomeFuhrer2017Dataset": "released_identifier",
    "GrowthRateCampos2018Dataset": "deletion_strain",
    "MorphologyCampos2018Dataset": "deletion_strain",
    "GrowthYieldBaba2006Dataset": "deletion_strain",
    "GeneEssentialityBaba2006Dataset": "released_identifier",
}

#: The assembly set each dataset's PERTURBATIONS are stored against (the ``host_genome``
#: property of the served perturbation node, which agrees with the record's own
#: ``gene_namespace``). This is what decides the read-time resolution route, and it is
#: NOT always the reference genome's assembly set: ``GrowthYieldBaba2006Dataset`` has a
#: BW25113 ``genome_reference`` and stores b-numbers under the MG1655 namespace, while
#: its ``GeneEssentialityBaba2006Dataset`` sibling stores JW numbers under BW25113's.
PERTURBATION_HOST_GENOME: dict[str, str] = {
    "MetabolomeRapp2026Dataset": "ecoli_K12_MG1655_ASM584v2",
    "GrowthAucRapp2026Dataset": "ecoli_K12_MG1655_ASM584v2",
    "TargetedMetabolomeRapp2026Dataset": "ecoli_K12_MG1655_ASM584v2",
    "CrispriGeneFitnessWang2018Dataset": "ecoli_K12_MG1655_ASM584v2",
    "MetabolomeFuhrer2017Dataset": "ecoli_K12_BW25113_ASM75055v1",
    "GrowthRateCampos2018Dataset": "ecoli_K12_BW25113_ASM75055v1",
    "MorphologyCampos2018Dataset": "ecoli_K12_BW25113_ASM75055v1",
    "GrowthYieldBaba2006Dataset": "ecoli_K12_MG1655_ASM584v2",
    "GeneEssentialityBaba2006Dataset": "ecoli_K12_BW25113_ASM75055v1",
}

#: Citation key of each block's primary paper, for the report tables.
CITATION_KEYS: dict[str, str] = {
    "MetabolomeRapp2026Dataset": "rappMetabolomeColiCRISPRi2026",
    "GrowthAucRapp2026Dataset": "rappMetabolomeColiCRISPRi2026",
    "TargetedMetabolomeRapp2026Dataset": "rappMetabolomeColiCRISPRi2026",
    "CrispriGeneFitnessWang2018Dataset": "wangPooledCRISPRInterference2018",
    "MetabolomeFuhrer2017Dataset": "fuhrerGenomewideLandscapeGene2017",
    "GrowthRateCampos2018Dataset": "camposGenomewidePhenotypicAnalysis2018",
    "MorphologyCampos2018Dataset": "camposGenomewidePhenotypicAnalysis2018",
    "GrowthYieldBaba2006Dataset": "babaConstructionEscherichiaColi2006",
    "GeneEssentialityBaba2006Dataset": "babaConstructionEscherichiaColi2006",
}

#: File stem of each block's one-block query, the same short code the census, the cell
#: census columns and the training store use for that block (``query_census_052.CODES``).
BLOCK_SLUGS: dict[str, str] = {
    "MetabolomeRapp2026Dataset": "rapp_met",
    "GrowthAucRapp2026Dataset": "rapp_auc",
    "TargetedMetabolomeRapp2026Dataset": "rapp_tgt",
    "CrispriGeneFitnessWang2018Dataset": "wang_fit",
    "MetabolomeFuhrer2017Dataset": "fuhr_met",
    "GrowthRateCampos2018Dataset": "camp_gr",
    "MorphologyCampos2018Dataset": "camp_morph",
    "GrowthYieldBaba2006Dataset": "baba_yield",
    "GeneEssentialityBaba2006Dataset": "baba_ess",
}

#: Short names for figure axes and table rows, in block order.
SHORT_NAMES: dict[str, str] = {
    "MetabolomeRapp2026Dataset": "Rapp 2026 metabolome",
    "GrowthAucRapp2026Dataset": "Rapp 2026 growth AUC",
    "TargetedMetabolomeRapp2026Dataset": "Rapp 2026 targeted",
    "CrispriGeneFitnessWang2018Dataset": "Wang 2018 fitness",
    "MetabolomeFuhrer2017Dataset": "Fuhrer 2017 metabolome",
    "GrowthRateCampos2018Dataset": "Campos 2018 growth",
    "MorphologyCampos2018Dataset": "Campos 2018 morphology",
    "GrowthYieldBaba2006Dataset": "Baba 2006 yield",
    "GeneEssentialityBaba2006Dataset": "Baba 2006 essentiality",
}

HEADER = f"""\
// {QUERY_NAME}
// [[experiments.052-ecoli-multitask-cgt]]
//
// Experiment 052 query: the E. coli multitask training set of KG {KG_VERSION}
// (release {KG_RELEASE}) as one dataset, nine blocks over two perturbation layers
// on the same gene axis. GENERATED by
// experiments/052-ecoli-multitask-cgt/scripts/generate_052_cql.py. Edit the
// generator, never this file.
//
// Perturbation clause, designed from read-only counts on the served nodes: a record is
// kept when its genotype carries AT MOST ONE perturbation and every perturbation it
// carries names one gene of the host genome (deletion_strain, crispr_interference or
// released_identifier, the three types these nine datasets use). Zero-perturbation
// records are kept as the wild-type or control class and counted separately; a record
// with two or more gene-level perturbations is excluded and counted.
// NO gene set is tested here: a released identifier (JW number, BW25113_ locus tag) is
// resolved to an MG1655 b-number at READ time, so the query takes no parameters.
// RETURN is property-shaped; each block carries the partitioned raw stage's marker once."""


def block(dataset_id: str, layer: str, phenotype: str, graph_level: str) -> str:
    """One dataset's ``MATCH ... RETURN e_serialized, ref_serialized`` block."""
    types = ", ".join(f"'{t}'" for t in GENE_LEVEL_PERTURBATION_TYPES)
    return f"""// {dataset_id} ({layer} layer, {phenotype}, graph_level '{graph_level}')
MATCH (dataset:Dataset)<-[:ExperimentMemberOf]-(e:Experiment)
WHERE dataset.id = '{dataset_id}' {{partition}}
MATCH (e)<-[:GenotypeMemberOf]-(g:Genotype)
MATCH (e)<-[:ExperimentReferenceOf]-(ref:ExperimentReference)
MATCH (e)<-[:PhenotypeMemberOf]-(phen:PhenotypicFeature)
WHERE phen.graph_level = '{graph_level}'
 AND SIZE([(g)<-[:PerturbationMemberOf]-(pert) | pert]) <= 1
 AND ALL(dp IN [(g)<-[:PerturbationMemberOf]-(pert) | pert]
WHERE dp.perturbation_type IN [{types}])
WITH DISTINCT e, ref
 ORDER BY e.id
RETURN e.serialized_data AS e_serialized, ref.serialized_data AS ref_serialized"""


def render() -> str:
    """The full query text."""
    body = "\n\nUNION ALL\n\n".join(block(*b) for b in BLOCKS)
    return f"{HEADER}\n\n{body}\n"


def render_block(dataset_id: str, layer: str, phenotype: str, graph_level: str) -> str:
    """One block's query, on its own: the same clause, without the union."""
    header = f"""\
// {BLOCK_SLUGS[dataset_id]}.cql
// [[experiments.052-ecoli-multitask-cgt]]
//
// Experiment 052, the {dataset_id} block of KG {KG_VERSION} (release {KG_RELEASE})
// ALONE: the same perturbation clause as queries/{QUERY_NAME}, without the UNION ALL,
// for pulling or counting this block on its own. GENERATED by
// experiments/052-ecoli-multitask-cgt/scripts/generate_052_cql.py. Edit the generator,
// never this file.
//
// A record is kept when its genotype carries AT MOST ONE perturbation and every
// perturbation it carries names one gene of the host genome. Zero-perturbation records
// are kept as the wild-type or control class; two or more gene-level perturbations are
// excluded. No gene set is tested: a released identifier is resolved to an MG1655
// b-number at READ time, so this query takes no parameters.
// Served experiments in this block: {SERVED_COUNTS[dataset_id]}."""
    return f"{header}\n\n{block(dataset_id, layer, phenotype, graph_level)}\n"


def main() -> None:
    """Write the union query and the one-block queries beside the experiment folder."""
    here = osp.dirname(osp.abspath(__file__))
    path = osp.join(here, "..", "queries", QUERY_NAME)
    with open(path, "w") as handle:
        handle.write(render())
    per_block = osp.join(here, "..", "queries", PER_BLOCK_DIR)
    os.makedirs(per_block, exist_ok=True)
    for entry in BLOCKS:
        one = osp.join(per_block, f"{BLOCK_SLUGS[entry[0]]}.cql")
        with open(one, "w") as handle:
            handle.write(render_block(*entry))
    print(f"wrote {len(BLOCKS)} one-block queries -> {osp.abspath(per_block)}")
    kept = sum(
        n
        for counts in PERTURBATIONS_PER_GENOTYPE.values()
        for k, n in counts.items()
        if k <= 1
    )
    served = sum(SERVED_COUNTS.values())
    print(f"wrote {osp.abspath(path)}")
    print(f"{len(BLOCKS)} blocks, {served} served experiments, {kept} admissible")
    print(f"{served - kept} excluded: two or more gene-level perturbations")


if __name__ == "__main__":
    main()
