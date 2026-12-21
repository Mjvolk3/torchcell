// isoprenol_titer_proteome_048.cql
// [[experiments.048-pputida-isoprenol-cgt]]
//
// Experiment 048, the PROTEOME CO-HEAD arm: the Carruthers 2025 isoprenol titer
// campaign AND the paired campaign proteome, from KG 5.0 (release
// 2026.12.18-b3a3745c). A SIBLING of isoprenol_titer_048.cql, not an edit of it.
// The titer-only query's 1,561-record count is asserted downstream and the
// without-co-head arm is scored on the store that query builds, so the two arms
// need two stores and two dataset roots.
//
// Two datasets are admitted:
//
//   IsoprenolTiterCarruthers2025Dataset         1,561 records, graph_level 'global'
//   CampaignProteomeCarruthers2025Dataset       1,407 records, graph_level 'node'
//
// 2,968 records in all. The proteome records are the deposit's non-control
// cultures and carry the SAME (construct, DBTL cycle) genotypes as the titer
// family's campaign cultures, so 1,407 of the 1,416 campaign cultures pair on the
// culture key <replicate_id>@<cycle>. The 9 that do not are DBTL1 R4 to R6 of
// PP_0814_PP_4192, PP_0814_PP_4862 and PP_2137_PP_4189, and the 145 Source Data
// panel and induced titer cultures have no proteome by construction. The pairing
// is performed by CultureJoinAggregator in pputida_cgt_data.py, which groups the
// titer record and the proteome record of one culture into ONE sample.
//
// phen.graph_level is 'global' for the titer and 'node' for the per-protein
// abundance, so both are named here. Naming only 'global' would return the titer
// records alone and the co-head would train on nothing.

MATCH (dataset:Dataset)<-[:ExperimentMemberOf]-(e:Experiment)
WHERE dataset.id IN [
    'IsoprenolTiterCarruthers2025Dataset',
    'CampaignProteomeCarruthers2025Dataset'
]
MATCH (e)<-[:GenotypeMemberOf]-(g:Genotype)
MATCH (e)<-[:ExperimentReferenceOf]-(ref:ExperimentReference)
MATCH (e)<-[:PhenotypeMemberOf]-(phen:PhenotypicFeature)
WHERE phen.graph_level IN ['global', 'node']
WITH DISTINCT e, ref
 ORDER BY e.id
RETURN e.serialized_data AS e_serialized, ref.serialized_data AS ref_serialized
