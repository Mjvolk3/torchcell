# experiments/044-organism-similarity/scripts/08_notes_tex_numbers.py
# [[experiments.044-organism-similarity.scripts.08_notes_tex_numbers]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/044-organism-similarity/scripts/08_notes_tex_numbers.py

r"""Every number the 044 notes-tex review document prints, generated from result files.

Writes, under ``notes-tex/database/044-organism-similarity/``:

- ``numbers.tex``: one ``\newcommand`` per number the prose and captions cite, so no
  digit in the document is typed by hand.
- ``tables/headline.tex``: the headline-numbers table.
- ``tables/organisms.tex``: the organism table (34 rows).
- ``figures.tex``: ``\newcommand``s holding the current timestamped figure file names
  (read from ``results/figure_stats.json``), so a re-render only needs this script rerun.

Reads only ``results/`` (written by 01-07). Run from the repo root after 07_figures.py:
``PYTHONPATH=. ~/miniconda3/envs/torchcell/bin/python
experiments/044-organism-similarity/scripts/08_notes_tex_numbers.py``.
"""

from __future__ import annotations

import json
import os
import os.path as osp

import pandas as pd
from dotenv import load_dotenv

load_dotenv()
EXP_DIR = osp.join(os.environ["EXPERIMENT_ROOT"], "044-organism-similarity")
RES = osp.join(EXP_DIR, "results")
REPO = osp.dirname(os.environ["EXPERIMENT_ROOT"].rstrip("/"))
DOC = osp.join(REPO, "notes-tex", "database", "044-organism-similarity")
SCRIPT = "experiments/044-organism-similarity/scripts/08_notes_tex_numbers.py"
HEADER = f"%% GENERATED FILE -- do not hand-edit.\n%% SOURCE: {SCRIPT}\n"

#: Pair labels in headline_numbers.json -> macro stem.
PAIR_STEM = {
    "human/chimp": "HumChimp",
    "human/macaque": "HumMacaque",
    "human/mouse": "HumMouse",
    "human/chicken": "HumChicken",
    "S288C/S. paradoxus": "ScerSpar",
    "S288C/S. eubayanus": "ScerSeub",
    "SD108/CBS573": "SdCbs",
}
#: Pair categories -> (macro stem, table label).
CAT_STEM = {
    "within_genus": ("Genus", r"Within \org{Saccharomyces}"),
    "within_mammals": ("Mammals", "Within mammals"),
    "mammal_bird": ("MammalBird", "Mammal vs chicken"),
    "within_saccharomycotina": ("Ycotina", "Within Saccharomycotina"),
    "within_bacteria": ("Bacteria", "Within bacteria"),
    "yeast_bacteria": ("YeastBacteria", "Saccharomycotina vs bacteria"),
}
#: Fig 5 pair classes -> macro stem.
CLASS_STEM = {
    "within_genus": "Genus",
    "within_mammals": "Mammals",
    "mammal_bird": "MammalBird",
    "within_saccharomycotina": "Ycotina",
    "within_bacteria": "Bacteria",
    "yeast_bacteria": "YeastBacteria",
    "yeast_animal": "YeastAnimal",
    "animal_bacteria": "AnimalBacteria",
    "basidio_yeast": "BasidioYeast",
    "basidio_animal": "BasidioAnimal",
    "basidio_bacteria": "BasidioBacteria",
}


def tex_escape(s: str) -> str:
    """Escape the LaTeX specials that occur in organism names and accessions."""
    for a, b in (
        ("\\", r"\textbackslash{}"),
        ("_", r"\_"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("#", r"\#"),
    ):
        s = s.replace(a, b)
    return s


def org_name(display: str) -> str:
    """Italic binomial (first two tokens), the rest upright."""
    toks = display.split(" ")
    return (
        r"\org{"
        + " ".join(toks[:2])
        + "}"
        + (" " + tex_escape(" ".join(toks[2:])) if len(toks) > 2 else "")
    )


def pct(x: float, nd: int) -> str:
    return f"{x:.{nd}f}"


def main() -> None:
    head = json.load(open(osp.join(RES, "headline_numbers.json")))
    stats = json.load(open(osp.join(RES, "figure_stats.json")))
    lit = json.load(open(osp.join(RES, "literature_values.json")))
    org = json.load(open(osp.join(RES, "organisms.json")))["organisms"]
    summ = pd.read_csv(osp.join(RES, "clade_distance_summary.csv"))
    f4, f5, f6 = stats["fig4"], stats["fig5"], stats["fig6"]
    iso = head["isolates_vs_s288c"]
    macros: dict[str, str] = {}

    def m(name: str, value: str) -> None:
        assert name.isalpha(), name
        assert name not in macros, name
        macros[name] = value

    # organisms and pairs
    n_prot = sum(1 for o in org if o["proteome"] is not None)
    m("nOrganisms", f"{len(org)}")
    m("nProteomes", f"{n_prot}")
    m("nPairs", f"{f5['n_pairs']}")
    # isolates vs S288C
    m("nIsolates", f"{iso['n_isolates']:,}")
    m("nOrfs", f"{iso['n_orfs_per_isolate']:,}")
    m("isoMedMedId", pct(100 * iso["median_of_median_identity"], 2))
    m("isoMedMedDiv", pct(100 * (1 - iso["median_of_median_identity"]), 2))
    m("isoMedMeanId", pct(100 * iso["median_of_mean_identity"], 2))
    m("isoMinMeanId", pct(100 * iso["min_mean_identity"], 2))
    m("isoMaxMeanId", pct(100 * iso["max_mean_identity"], 2))
    m("isoEqLenId", pct(100 * iso["median_of_mean_identity_equal_length"], 2))
    # literature
    lo, hi = lit["protein_identity_vs_reference"]
    m("litIdLo", pct(100 * lo, 2))
    m("litIdHi", pct(100 * hi, 2))
    m("litDivMid", pct(100 * (1 - (lo + hi) / 2), 2))
    m("litSitesLo", f"{lit['peptide_altering_sites'][0]:,}")
    m("litSitesHi", f"{lit['peptide_altering_sites'][1]:,}")
    m("litResiduesM", f"{lit['human_per_gene_proteome_residues'] / 1e6:.1f}")
    # pairs
    for label, stem in PAIR_STEM.items():
        p = head["pairs"][label]
        m(f"aai{stem}", pct(p["aai_mean"], 2))
        m(f"aaiShort{stem}", pct(p["aai_mean"], 1))
        m(f"aaiMed{stem}", pct(p["aai_median"], 2))
        m(f"rbh{stem}", f"{p['n_rbh']:,}")
        m(f"of{stem}", pct(p["ortholog_fraction"], 3))
        m(f"sc{stem}", pct(p["aai_single_copy_og"], 2))
    pe = head["pairs"]["S288C/E. coli"]
    m("aaiScerEcoli", pct(pe["aai_mean"], 2))
    m("rbhScerEcoli", f"{pe['n_rbh']:,}")
    m("ofScerEcoli", pct(pe["ortholog_fraction"], 3))
    # categories
    for cat, (stem, _) in CAT_STEM.items():
        c = head["categories"][cat]
        m(f"n{stem}", f"{c['n_pairs']}")
        m(f"aaiMedian{stem}", pct(c["aai_median"], 1))
        m(f"aaiMin{stem}", pct(c["aai_min"], 1))
        m(f"aaiMax{stem}", pct(c["aai_max"], 1))
    sc = head["single_copy_vs_rbh_aai"]
    m("scN", f"{sc['n_pairs']}")
    m("scR", pct(sc["pearson_r"], 3))
    m("scDiff", pct(-sc["median_difference_sc_minus_rbh"], 2))
    # Fig 6 (document Figure 1)
    m("sdAai", pct(f6["sd108_aai_mean"], 1))
    m("sdOf", pct(f6["sd108_ortholog_fraction"], 3))
    m("sdOfPct", pct(100 * f6["sd108_ortholog_fraction"], 1))
    m("sdRbh", f"{f6['sd108_n_rbh']:,}")
    m("sdGenes", f"{f6['sd108_n_genes']:,}")
    m("cbsAai", pct(f6["cbs573_aai_mean"], 1))
    m("minVertAai", pct(f6["min_vertebrate_aai"], 1))
    m("nVertPairs", f"{f6['n_vertebrate_pairs']}")
    m("ycoAaiMin", pct(f6["saccharomycotina_aai_min"], 1))
    m("ycoAaiMax", pct(f6["saccharomycotina_aai_max"], 1))
    m("ycoOfMin", pct(f6["saccharomycotina_of_min"], 3))
    m("ycoOfMax", pct(f6["saccharomycotina_of_max"], 3))
    m("animAaiMin", pct(f6["animal_from_s288c_aai_min"], 1))
    m("animAaiMax", pct(f6["animal_from_s288c_aai_max"], 1))
    m("bacAaiMin", pct(f6["bacteria_from_s288c_aai_min"], 1))
    m("bacAaiMax", pct(f6["bacteria_from_s288c_aai_max"], 1))
    m("bacOfMax", pct(f6["bacteria_from_s288c_of_max"], 3))
    m("nSccPartners", f"{f6['n_s288c_partners']}")
    m("nYco", f"{f6['n_per_column']['saccharomycotina']}")
    m("nAnimal", f"{f6['n_per_column']['animal']}")
    m("nBac", f"{f6['n_per_column']['bacteria']}")
    m("nYard", f"{f6['n_human_yardstick']}")
    # Fig 4 (document Figure 5)
    m("nLeaves", f"{f4['n_leaves']}")
    m("nNamedClades", f"{f4['n_named_clades']}")
    m("nNoClade", f"{f4['n_isolates_no_clade']}")
    m("nAllPairs", f"{f4['n_all_pairs']:,}")
    m("medAllPairs", pct(f4["median_all_pairs"], 2))
    m("nBelow", f"{f4['n_named_below_overall']}")
    m("nNamedWithPairs", f"{f4['n_named_clades_with_pairs']}")
    m("cladeMedMin", pct(f4["min_clade_median"], 4))
    m("cladeMedMinName", tex_escape(f4["min_clade_median_clade"]))
    m("cladeMedMax", pct(f4["max_clade_median"], 2))
    m("cladeMedMaxName", tex_escape(f4["max_clade_median_clade"]))
    m("medCladeMed", pct(f4["median_of_clade_medians"], 2))
    m("pooledWithin", pct(f4["pooled_within_named_median"], 2))
    m("minBoxPairs", f"{f4['min_box_pairs']}")
    m("nBoxClades", f"{f4['n_box_clades']}")
    m("nStripClades", f"{f4['n_strip_clades']}")
    m("noCladeMed", pct(f4["no_clade_median_within"], 2))
    m("nearestStrain", tex_escape(f4["nearest_to_s288c"]))
    m("nearestDiv", pct(100 * f4["nearest_mean_divergence"], 4))
    m("nearestClade", tex_escape(f4["nearest_clade"]))
    m(
        "nearestCladeN",
        f"{int(summ.set_index('clade').loc[f4['nearest_clade'], 'n_isolates'])}",
    )
    m("nNegBranches", f"{f4['n_negative_branches']}")
    # Fig 5 (document Figure 6)
    for cls, stem in CLASS_STEM.items():
        m(f"nCls{stem}", f"{f5['n_per_class'][cls]}")
    m("nClasses", f"{len(CLASS_STEM)}")

    # genome census (09_genome_census.py)
    cen = json.load(open(osp.join(RES, "genome_census.json")))
    cnode = {n["node"]: n for n in cen["nodes"]}
    cord = pd.read_csv(osp.join(RES, "genome_census_orders.csv")).set_index("order")
    m("cenDate", cen["retrieved_at"][:10])
    m("cenAsmTotal", f"{cen['n_assemblies']:,}")
    for stem, node in (
        ("Scer", "S. cerevisiae"),
        ("Genus", "Saccharomyces"),
        ("Fam", "Saccharomycetaceae"),
        ("Lo", "Saccharomycetes + Pichiomycetes"),
        ("Hi", "Saccharomycotina"),
    ):
        n = cnode[node]
        m(f"cen{stem}Asm", f"{n['assemblies']:,}")
        m(f"cen{stem}AsmGff", f"{n['assemblies_annotated']:,}")
        m(f"cen{stem}AsmChrGff", f"{n['assemblies_chromosome_annotated']:,}")
        m(f"cen{stem}Spp", f"{n['species']:,}")
        m(f"cen{stem}Gff", f"{n['species_annotated']:,}")
        m(f"cen{stem}Chr", f"{n['species_chromosome']:,}")
        m(f"cen{stem}ChrGff", f"{n['species_chromosome_annotated']:,}")
    pk = cen["pkudriavzevii"]
    m("cenPkAsm", f"{pk['assemblies']}")
    m("cenPkAsmGff", f"{pk['assemblies_annotated']}")
    m("cenPkAsmChrGff", f"{pk['assemblies_chromosome_annotated']}")
    m("cenPichSpp", f"{int(cord.loc['Pichiales', 'species'])}")
    m("cenPichGff", f"{int(cord.loc['Pichiales', 'species_annotated'])}")
    m("cenPichChrGff", f"{int(cord.loc['Pichiales', 'species_chromosome_annotated'])}")
    m("shorkieN", f"{cen['shorkie']['n_saccharomycetales_genomes']}")
    m("shorkieFungi", f"{cen['shorkie']['n_fungal_genomes']:,}")
    m("shorkieStrains", f"{cen['shorkie']['n_scerevisiae_strains']}")
    m("shorkieMinContig", f"{cen['shorkie']['min_contig_bp']:,}")
    m("shorkieRelease", f"{cen['shorkie']['ensembl_fungi_release']}")

    # anchors: pairwise AAI and ortholog fraction (03), genes without an ortholog
    pw = pd.read_csv(osp.join(RES, "pairwise_similarity.csv"))
    anchor_stem = {
        "scer_s288c": "Scer",
        "pkud_sd108": "Pk",
        "ecoli_mg1655": "Ecoli",
        "pput_kt2440": "Pput",
    }
    for (ki, si), (kj, sj) in (
        (a, b)
        for i, a in enumerate(anchor_stem.items())
        for b in list(anchor_stem.items())[i + 1 :]
    ):
        r = pw[(pw["org_i"] == ki) & (pw["org_j"] == kj)]
        assert len(r) == 1, (ki, kj)
        r = r.iloc[0]
        m(f"anc{si}{sj}Aai", pct(r["aai_mean"], 1))
        m(f"anc{si}{sj}OfPct", pct(100 * r["ortholog_fraction"], 1))
        m(f"anc{si}{sj}Rbh", f"{int(r['n_rbh']):,}")
    sd = pw[(pw["org_i"] == "scer_s288c") & (pw["org_j"] == "pkud_sd108")].iloc[0]
    n_sd = int(min(sd["n_i"], sd["n_j"]))
    m("sdNoOrth", f"{n_sd - int(sd['n_rbh']):,}")
    m("sdNoOrthPct", pct(100 * (1 - sd["n_rbh"] / n_sd), 1))
    # host census (10_host_genome_census.py)
    hc = pd.read_csv(osp.join(RES, "host_genome_census.csv"))
    hcj = json.load(open(osp.join(RES, "host_genome_census.json")))
    bp = pd.read_csv(osp.join(RES, "bacterial_path_census.csv"))
    m("hostCensusDate", hcj["queries"][0]["retrieved_at"][:10])
    for role, stem in (("anchor", "anchor"), ("host", "host")):
        sub = hc[hc["role"] == role]
        m(f"{stem}Spp", f"{len(sub)}")
        m(f"{stem}Fasta", f"{sub['assemblies_fasta'].sum():,}")
        m(f"{stem}Gff", f"{sub['assemblies_gff'].sum():,}")
        m(f"{stem}ChrGff", f"{sub['assemblies_chromosome_gff'].sum():,}")
    # unique genomes per host species (11_unique_genome_census.py)
    uq = pd.read_csv(osp.join(RES, "unique_genome_census.csv"))
    uqj = json.load(open(osp.join(RES, "unique_genome_census.json")))
    m("uqDate", uqj["files"][0]["retrieved_at"][:10])
    uq_cols = {
        "Asm": "assemblies",
        "Gen": "genomes",
        "Gff": "genomes_gff",
        "NoGff": "genomes_no_gff",
        "Chr": "genomes_chromosome",
        "ChrGff": "genomes_chromosome_gff",
        "ChrNoGff": "genomes_chromosome_no_gff",
        "Named": "named_strains",
        "Unflagged": "genomes_unflagged",
    }
    bacteria = uq["ncbi_group"] == "bacteria"
    ecoli = uq["key"] == "ecoli_mg1655"
    uq_sets = {
        "uqAll": uq,
        "uqNoEc": uq[~ecoli],
        "uqEuk": uq[~bacteria],
        "uqBac": uq[bacteria & ~ecoli],
        "uqEc": uq[ecoli],
        "uqScer": uq[uq["key"] == "scer_s288c"],
        "uqPk": uq[uq["key"] == "pkud_sd108"],
        "uqPput": uq[uq["key"] == "pput_kt2440"],
        "uqKpha": uq[uq["key"] == "kpha_gs115"],
    }
    for stem, sub in uq_sets.items():
        m(f"{stem}Spp", f"{len(sub)}")
        for suffix, col in uq_cols.items():
            m(f"{stem}{suffix}", f"{int(sub[col].sum()):,}")
    for stem in ("uqEuk", "uqBac", "uqEc", "uqNoEc"):
        sub = uq_sets[stem]
        m(
            f"{stem}GffPct",
            pct(100 * sub["genomes_gff"].sum() / sub["genomes"].sum(), 0),
        )
    euk = uq_sets["uqEuk"]
    m("uqEukNoChrGff", f"{int((euk['genomes_chromosome_gff'] == 0).sum())}")
    m("uqEukFewGff", f"{int((euk['genomes_gff'] < 10).sum())}")
    uq_check = uqj["count_check_vs_script_10"]
    m("uqEcFastaDiff", f"{uq_check['ecoli_mg1655']['fasta']:,}")
    m("uqEcGffDiff", f"{uq_check['ecoli_mg1655']['gff']:,}")
    m("uqPputGffDiff", f"{uq_check['pput_kt2440']['gff']:,}")
    # genomes across repositories (12_repository_census.py)
    rp = pd.read_csv(osp.join(RES, "repository_census.csv"))
    rpj = json.load(open(osp.join(RES, "repository_census.json")))
    m("rpDate", rpj["files"][0]["retrieved_at"][:10])
    m("rpMinDepth", f"{rpj['min_depth']:.0f}")
    rp_cols = {
        "Ncbi": "ncbi_genomes",
        "Runs": "ena_runs",
        "Samples": "ena_samples",
        "Studies": "ena_studies",
        "Deep": "ena_samples_deep",
        "Long": "ena_samples_long_read",
        "Assembled": "ena_samples_assembled",
        "ReadOnly": "ena_samples_read_only",
        "ReadOnlyDeep": "ena_samples_read_only_deep",
        "ReadOnlyDeepLong": "ena_samples_read_only_deep_long_read",
        "Potential": "potential_genomes",
        "PotentialNoGff": "potential_without_gff",
        "Gsa": "gsa_genome_records",
        "Gwh": "gwh_assemblies",
        "Myco": "mycocosm_portals",
        "Atb": "atb_samples_hq",
        "AtbNew": "atb_samples_hq_not_in_ncbi",
    }
    rp_bact = rp["ncbi_group"] == "bacteria"
    rp_ecoli = rp["key"] == "ecoli_mg1655"
    rp_sets = {
        "rpAll": rp,
        "rpNoEc": rp[~rp_ecoli],
        "rpEuk": rp[~rp_bact],
        "rpBac": rp[rp_bact & ~rp_ecoli],
        "rpEc": rp[rp_ecoli],
        "rpScer": rp[rp["key"] == "scer_s288c"],
        "rpPk": rp[rp["key"] == "pkud_sd108"],
        "rpBsub": rp[rp["key"] == "bsub_168"],
    }
    for stem, sub in rp_sets.items():
        for suffix, col in rp_cols.items():
            m(f"{stem}{suffix}", f"{int(sub[col].sum()):,}")
        m(
            f"{stem}Fold",
            f"{sub['potential_genomes'].sum() / sub['ncbi_genomes'].sum():.1f}",
        )
    scer = rp_sets["rpScer"].iloc[0]
    m("rpScerLargestStudy", str(scer["ena_largest_study"]))
    m("rpScerLargestStudyN", f"{int(scer['ena_largest_study_read_only_deep']):,}")
    m("rpNoReads", f"{int((rp['ena_samples_read_only_deep'] < 10).sum())}")
    # cost of re-sequencing the record (13_resequencing_cost.py)
    cs = json.load(open(osp.join(RES, "resequencing_cost.json")))
    m("csFloorDepth", f"{cs['floor_depth']}")
    m("csAccessed", cs["quotes"][0]["accessed"])

    def usd(v: float) -> str:
        if v >= 1e6:
            return f"\\${v / 1e6:.1f} million"
        if v >= 1e4:
            return f"\\${round(v, -3):,.0f}"
        return f"\\${v:,.2f}" if v < 100 else f"\\${v:,.0f}"

    cs_sets = {
        "All": "all",
        "NoEc": "without_ecoli",
        "Euk": "eukaryotic",
        "Scer": "scer",
    }
    cs_scen = {
        "List": "short_read_list",
        "Vol": "short_read_volume",
        "Long": "long_read_volume",
        "Floor": "reagent_floor",
    }
    for stem, key in cs_sets.items():
        for cnt, block in (("Asm", "usd_assembled"), ("Pot", "usd_potential")):
            for suffix, scen in cs_scen.items():
                m(f"cs{stem}{cnt}{suffix}", usd(cs["totals"][key][block][scen]))
    per = {s["key"]: s["usd_per_genome"] for s in cs["species"]}
    for stem, key in (("Scer", "scer_s288c"), ("Ec", "ecoli_mg1655")):
        for suffix, scen in cs_scen.items():
            m(f"csPer{stem}{suffix}", usd(per[key][scen]))
    for key, stem in anchor_stem.items():
        r = hc[hc["key"] == key].iloc[0]
        m(f"hc{stem}Fasta", f"{r['assemblies_fasta']:,}")
        m(f"hc{stem}Gff", f"{r['assemblies_gff']:,}")
        m(f"hc{stem}ChrGff", f"{r['assemblies_chromosome_gff']:,}")
    gamma = bp[bp["rank"] == "class"].iloc[0]
    m("bpClassName", gamma["node"])
    m("bpClassFasta", f"{gamma['assemblies_fasta']:,}")
    m("bpClassGff", f"{gamma['assemblies_gff']:,}")
    m("bpClassChrGff", f"{gamma['assemblies_chromosome_gff']:,}")

    os.makedirs(osp.join(DOC, "tables"), exist_ok=True)
    with open(osp.join(DOC, "numbers.tex"), "w") as fh:
        fh.write(HEADER)
        for k, v in macros.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    # figure file names (timestamped until approved)
    with open(osp.join(DOC, "figures.tex"), "w") as fh:
        fh.write(HEADER)
        for key, macro in (
            ("fig6", "figTransfer"),
            ("fig1", "figClaim"),
            ("fig2", "figHeatmaps"),
            ("fig3", "figTangle"),
            ("fig4", "figClades"),
            ("fig5", "figOrthologs"),
        ):
            name = osp.splitext(osp.basename(stats["paths"][key]))[0]
            fh.write(f"\\newcommand{{\\{macro}}}{{figures/{name}.pdf}}\n")
    # headline table
    rows = [
        (
            "Isolate vs S288C protein identity, median over isolates of per-ORF median",
            rf"{macros['isoMedMedId']}\% ($n$ = {macros['nIsolates']} isolates, "
            rf"{macros['nOrfs']} ORFs each)",
            "06",
        ),
        (
            "Same, median over isolates of mean over ORFs",
            rf"{macros['isoMedMeanId']}\% (range {macros['isoMinMeanId']} to "
            rf"{macros['isoMaxMeanId']}\%)",
            "06",
        ),
        (
            "Same, mean over equal-length ORFs only, median over isolates",
            rf"{macros['isoEqLenId']}\%",
            "06",
        ),
        (
            "One human genome vs GRCh38, peptide-altering sites (literature)",
            rf"{macros['litSitesLo']} to {macros['litSitesHi']}, i.e. "
            rf"{macros['litIdLo']} to {macros['litIdHi']}\% identity",
            "00",
        ),
    ]
    for label, stem in PAIR_STEM.items():
        name = label.replace("S. paradoxus", r"\org{S. paradoxus}").replace(
            "S. eubayanus", r"\org{S. eubayanus}"
        )
        rows.append(
            (
                f"{name} AAI, mean / median over RBHs",
                rf"{macros['aai' + stem]} / {macros['aaiMed' + stem]}\% "
                rf"($n_\mathrm{{RBH}}$ {macros['rbh' + stem]}; ortholog fraction "
                rf"{macros['of' + stem]})",
                "03",
            )
        )
    rows.append(
        (
            r"S288C/\org{E. coli} AAI",
            rf"{macros['aaiScerEcoli']}\% ($n_\mathrm{{RBH}}$ "
            rf"{macros['rbhScerEcoli']}; ortholog fraction {macros['ofScerEcoli']})",
            "03",
        )
    )
    rows.append(
        (
            r"S288C/\org{P. kudriavzevii} SD108 AAI",
            rf"{macros['sdAai']}\% ($n_\mathrm{{RBH}}$ {macros['sdRbh']} of "
            rf"{macros['sdGenes']} SD108 genes; ortholog fraction {macros['sdOf']})",
            "03",
        )
    )
    for cat, (stem, lab) in CAT_STEM.items():
        rows.append(
            (
                f"{lab} ({macros['n' + stem]} pairs)",
                rf"AAI median {macros['aaiMedian' + stem]}\%, range "
                rf"{macros['aaiMin' + stem]} to {macros['aaiMax' + stem]}\%",
                "07",
            )
        )
    rows.append(
        (
            f"Single-copy OG AAI vs RBH AAI, {macros['scN']} eukaryote pairs",
            rf"Pearson $r$ {macros['scR']}; proxy lower by {macros['scDiff']} "
            "points at the median",
            "06, 07",
        )
    )
    rows.append(
        (
            f"Within-clade SNP distance, {macros['nNamedWithPairs']} named clades "
            "with a pair",
            rf"clade medians {macros['cladeMedMin']} to {macros['cladeMedMax']}\%; "
            rf"all {macros['nAllPairs']} isolate pairs, median {macros['medAllPairs']}\%",
            "07",
        )
    )
    with open(osp.join(DOC, "tables", "headline.tex"), "w") as fh:
        fh.write(HEADER)
        fh.write(
            "\\begin{table*}\\centering\\footnotesize\n"
            "\\caption[]{Headline numbers. Script column: the numbered script under "
            "\\texttt{experiments/044-organism-similarity/scripts/} that computed the "
            "value; every value is read from \\texttt{results/headline\\_numbers.json} "
            "or \\texttt{results/figure\\_stats.json}.}\n\\label{tab:headline}\n"
            "\\begin{tabular}{@{}L{78mm} L{82mm} l@{}}\n\\toprule\n"
            "Quantity & Value & Script \\\\\n\\midrule\n"
        )
        for q, v, s in rows:
            fh.write(f"{q} & {v} & {s} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    # organism table
    with open(osp.join(DOC, "tables", "organisms.tex"), "w") as fh:
        fh.write(HEADER)
        fh.write(
            "\\begin{table*}\\centering\\footnotesize\n"
            f"\\caption[]{{The {len(org)} organisms, {n_prot} with a proteome. Source: "
            "\\emph{tier} is a torchcell genomes tier set, \\emph{NCBI} an assembly "
            "fetched with \\texttt{datasets}; \\emph{Per gene} is the protein count after "
            "keeping the longest protein per gene (\\texttt{02\\_proteome\\_prep.py}; "
            "\\texttt{results/organisms.json}).}\n\\label{tab:organisms}\n"
            "\\begin{tabular}{@{}l l l l r@{}}\n\\toprule\n"
            "Organism & Source & Accession or tier set & Strain & Per gene \\\\\n"
            "\\midrule\n"
        )
        for o in org:
            p = o["proteome"]
            if p is None:
                src, acc, n = (
                    "absent",
                    tex_escape(o["reference_accession"]) + " (no annotation)",
                    "none",
                )
            else:
                src = p["source"] if p["source"] != "ncbi" else "NCBI"
                acc = tex_escape(p["accession"] or p["tier_set"])
                n = f"{o['prep']['n_proteins_prepped']:,}"
            strain = tex_escape(o["strain"] or "none")
            fh.write(
                f"{org_name(o['display'])} & {src} & {acc} & {strain} & {n} \\\\\n"
            )
        fh.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    print(
        f"wrote {len(macros)} macros, {len(rows)} headline rows, {len(org)} organisms"
    )

    # genome census table
    with open(osp.join(DOC, "tables", "census.tex"), "w") as fh:
        fh.write(HEADER)
        fh.write(
            "\\begin{table*}\\centering\\footnotesize\n"
            "\\caption[]{Public genomes at each node of the NCBI lineage from "
            "\\org{S. cerevisiae} to its common ancestor with \\org{P. kudriavzevii}. "
            f"Rows are cumulative. NCBI Datasets, {macros['cenDate']}, "
            f"{macros['cenAsmTotal']} assemblies after joining each GenBank assembly "
            "with its RefSeq copy. \\emph{GFF}: NCBI holds a gene annotation for the "
            "assembly, so \\emph{+ GFF} is FASTA with GFF. \\emph{Chr.}: assembly "
            "level Chromosome or Complete Genome. The NCBI common ancestor is the subphylum; the two-class row is a "
            "lower bound for the true common-ancestor clade "
            "(\\texttt{09\\_genome\\_census.py}; "
            "\\texttt{results/genome\\_census\\_nodes.csv}).}\n"
            "\\label{tab:census}\n"
            "\\begin{tabular}{@{}l l r r r r r r r@{}}\n\\toprule\n"
            " & & \\multicolumn{3}{c}{Assemblies} & \\multicolumn{4}{c}{Species} \\\\\n"
            "\\cmidrule(lr){3-5}\\cmidrule(l){6-9}\n"
            "Node & Rank & FASTA & + GFF & Chr.\\ + GFF & FASTA & "
            "+ GFF & Chr. & Chr.\\ + GFF \\\\\n\\midrule\n"
        )
        for n in cen["nodes"]:
            name = n["node"]
            if n["rank"] in ("species", "genus"):
                name = rf"\org{{{name}}}"
            fh.write(
                f"{name} & {n['rank']} & {n['assemblies']:,} & "
                f"{n['assemblies_annotated']:,} & "
                f"{n['assemblies_chromosome_annotated']:,} & {n['species']:,} & "
                f"{n['species_annotated']:,} & {n['species_chromosome']:,} & "
                f"{n['species_chromosome_annotated']:,} \\\\\n"
            )
        fh.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

    # unique-genome host table (one column wide) and its full version for the SI
    role_label = {
        "established": "established",
        "emerging": "emerging",
        "cabbi": "CABBI",
    }
    groups = hc.set_index("key")["groups"]
    full_cols = [
        "assemblies",
        "genomes",
        "genomes_unflagged",
        "genomes_gff",
        "genomes_no_gff",
        "genomes_chromosome",
        "genomes_chromosome_gff",
        "genomes_chromosome_no_gff",
        "named_strains",
        "named_strains_gff",
    ]
    main_cols = [
        "genomes",
        "genomes_gff",
        "genomes_chromosome",
        "genomes_chromosome_no_gff",
    ]

    def host_rows(columns: list[str], with_group: bool) -> str:
        out = []
        for role in ("anchor", "host"):
            sub = uq[uq["role"] == role]
            if role == "host":
                sub = sub.sort_values("genomes", ascending=False)
                out.append("\\midrule\n")
            for _, r in sub.iterrows():
                genus, epithet = r["species"].split()[:2]
                grp = "anchor"
                if role == "host":
                    grp = next(
                        role_label[g]
                        for g in groups[r["key"]].split(";")
                        if g in role_label
                    )
                cells = " & ".join(f"{int(r[c]):,}" for c in columns)
                lead = rf"\org{{{genus[0]}. {epithet}}}"
                if with_group:
                    lead += f" & {grp}"
                out.append(f"{lead} & {cells} \\\\\n")
        return "".join(out)

    with open(osp.join(DOC, "tables", "hosts.tex"), "w") as fh:
        fh.write(HEADER)
        fh.write(
            # set in the column where it is called, not floated: a column float on a
            # page that also holds a spanning float overfills the column
            "\\par\\medskip\\noindent\\begin{minipage}{\\columnwidth}\\centering"
            "\\footnotesize\n"
            "\\captionof{table}[]{Unique public genomes per host species. NCBI GenBank "
            f"and RefSeq, {macros['uqDate']}. \\emph{{Genomes}}: distinct BioSamples "
            "with an assembly. \\emph{+ GFF}: with a gene annotation. \\emph{Chr.}: "
            "chromosome level. \\emph{Chr., no GFF}: chromosome level with no "
            "annotation. Anchors above the rule "
            "(\\texttt{11\\_unique\\_genome\\_census.py}; "
            "\\texttt{results/unique\\_genome\\_census.csv}).}\n"
            "\\label{tab:hosts}\n"
            "\\begin{tabular}{@{}l r r r r@{}}\n\\toprule\n"
            "Species & Genomes & + GFF & Chr. & Chr., no GFF \\\\\n\\midrule\n"
        )
        fh.write(host_rows(main_cols, with_group=False))
        fh.write("\\bottomrule\n\\end{tabular}\n\\end{minipage}\\par\\medskip\n")
    with open(osp.join(DOC, "tables", "hosts_full.tex"), "w") as fh:
        fh.write(HEADER)
        fh.write(
            "\\begin{table*}\\centering\\footnotesize\n"
            "\\caption[]{Assemblies (\\emph{Asm.}), unique genomes and named strains per host "
            "species. "
            f"NCBI GenBank and RefSeq assembly summary tables, {macros['uqDate']}. "
            "\\emph{Genomes}: distinct BioSamples. \\emph{Unflagged}: genomes with an "
            "assembly that NCBI does not flag for a sequence problem. \\emph{Named}: "
            "distinct strain or isolate names within the species "
            "(\\texttt{11\\_unique\\_genome\\_census.py}; "
            "\\texttt{results/unique\\_genome\\_census.csv}).}\n"
            "\\label{tab:hostsfull}\n"
            "\\setlength{\\tabcolsep}{3pt}\n"
            "\\begin{tabular}{@{}l r r r r r r r r r r@{}}\n\\toprule\n"
            "Species & Asm. & Genomes & Unflagged & + GFF & No GFF & "
            "Chr. & Chr.\\ + GFF & Chr., no GFF & Named & Named + GFF "
            "\\\\\n\\midrule\n"
        )
        fh.write(host_rows(full_cols, with_group=False))
        totals = [
            ("All host species", uq),
            ("Without \\org{E. coli}", uq[~ecoli]),
            ("Eukaryotic hosts", uq[~bacteria]),
        ]
        fh.write("\\midrule\n")
        for label, sub in totals:
            cells = " & ".join(f"{int(sub[c].sum()):,}" for c in full_cols)
            fh.write(f"{label} ({len(sub)}) & {cells} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    # repository table
    rp_table_cols = [
        "ncbi_genomes",
        "ncbi_genomes_gff",
        "ena_samples",
        "ena_samples_read_only_deep",
        "potential_genomes",
        "gsa_genome_records",
        "gwh_assemblies",
        "mycocosm_portals",
        "atb_samples_hq",
    ]
    with open(osp.join(DOC, "tables", "repositories.tex"), "w") as fh:
        fh.write(HEADER)
        fh.write(
            "\\begin{table*}\\centering\\footnotesize\n"
            "\\caption[]{Genomes of the host species across public repositories, "
            f"{macros['rpDate']}. \\emph{{NCBI}}: unique assembled genomes and those "
            "with a gene annotation (Table~\\ref{tab:hosts}). \\emph{Read samples}: "
            "BioSamples with whole-genome reads in ENA, which mirrors SRA and DRA. "
            "\\emph{Deep, read only}: read samples with at least "
            f"{macros['rpMinDepth']}-fold depth and no NCBI assembly. "
            "\\emph{Potential}: NCBI genomes plus deep read-only samples, an upper "
            "bound on distinct strains. \\emph{GSA}: records of category Genome "
            "deposited at the Genome Sequence Archive, matched on the species name. "
            "\\emph{GWH}: Genome Warehouse assemblies. \\emph{MycoCosm}: JGI fungal "
            "genome portals. \\emph{ATB}: high-quality AllTheBacteria assemblies, "
            "release 0.2, built from public reads; bacteria only "
            "(\\texttt{12\\_repository\\_census.py}; "
            "\\texttt{results/repository\\_census.csv}).}\n"
            "\\label{tab:repositories}\n"
            "\\setlength{\\tabcolsep}{4pt}\n"
            "\\begin{tabular}{@{}l r r r r r r r r r@{}}\n\\toprule\n"
            " & \\multicolumn{2}{c}{NCBI} & \\multicolumn{3}{c}{ENA reads} & "
            "\\multicolumn{4}{c}{Other repositories} \\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\\cmidrule(l){7-10}\n"
            "Species & Genomes & + GFF & Read samples & Deep, read only & Potential & "
            "GSA & GWH & MycoCosm & ATB \\\\\n\\midrule\n"
        )
        for role in ("anchor", "host"):
            sub = rp[rp["role"] == role]
            if role == "host":
                sub = sub.sort_values("potential_genomes", ascending=False)
                fh.write("\\midrule\n")
            for _, r in sub.iterrows():
                genus, epithet = r["species"].split()[:2]
                cells = " & ".join(f"{int(r[c]):,}" for c in rp_table_cols)
                fh.write(f"\\org{{{genus[0]}. {epithet}}} & {cells} \\\\\n")
        fh.write("\\midrule\n")
        for label, sub in (
            ("All host species", rp),
            ("Without \\org{E. coli}", rp[~rp_ecoli]),
            ("Eukaryotic hosts", rp[~rp_bact]),
        ):
            cells = " & ".join(f"{int(sub[c].sum()):,}" for c in rp_table_cols)
            fh.write(f"{label} ({len(sub)}) & {cells} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    # cost table
    with open(osp.join(DOC, "tables", "cost.tex"), "w") as fh:
        fh.write(HEADER)
        fh.write(
            "\\begin{table*}\\centering\\footnotesize\n"
            "\\caption[]{Cost of sequencing the public genome record again at prices "
            f"read on {macros['csAccessed']}. \\emph{{Assembled}}: unique NCBI genomes. "
            "\\emph{Potential}: assembled genomes plus deep read-only samples. "
            "\\emph{Short read, list}: SeqCenter, 1 Gbp per sample. \\emph{Short read, "
            "volume}: the same with its 5\\% discount. \\emph{Long read, volume}: "
            "Plasmidsaurus Oxford Nanopore genomes with its 5\\% discount. "
            "\\emph{Reagent floor}: one low-cost library and "
            f"{macros['csFloorDepth']}-fold sequencing at a core facility's flow-cell "
            "price, with no labor, extraction, or analysis. Quotes are in "
            "Supplementary Table~\\ref{tab:prices} "
            "(\\texttt{13\\_resequencing\\_cost.py}; "
            "\\texttt{results/resequencing\\_cost.json}).}\n"
            "\\label{tab:cost}\n"
            "\\begin{tabular}{@{}l l r r r r r@{}}\n\\toprule\n"
            "Species set & Count & Genomes & Short read, list & Short read, volume & "
            "Long read, volume & Reagent floor \\\\\n\\midrule\n"
        )
        cost_labels = {
            "scer": "\\org{S. cerevisiae}",
            "eukaryotic": "Eukaryotic hosts",
            "without_ecoli": "Without \\org{E. coli}",
            "all": "All host species",
        }
        for key, label in cost_labels.items():
            block = cs["totals"][key]
            for cnt, name in (("assembled", "Assembled"), ("potential", "Potential")):
                cells = " & ".join(
                    usd(block[f"usd_{cnt}"][s]) for s in cs_scen.values()
                )
                lead = label if cnt == "assembled" else ""
                fh.write(
                    f"{lead} & {name} & {int(block['genomes'][cnt]):,} & {cells} \\\\\n"
                )
        fh.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    # price quotes
    with open(osp.join(DOC, "tables", "prices.tex"), "w") as fh:
        fh.write(HEADER)
        fh.write(
            "\\begin{table*}\\centering\\footnotesize\n"
            "\\caption[]{Prices used in Table~\\ref{tab:cost}, each with the line it "
            f"was read from on {macros['csAccessed']}. A discount is given as the "
            "fraction of the list price that is paid "
            "(\\texttt{13\\_resequencing\\_cost.py}; "
            "\\texttt{results/resequencing\\_cost.json}).}\n"
            "\\label{tab:prices}\n"
            "\\begin{tabular}{@{}L{36mm} L{44mm} r L{58mm}@{}}\n\\toprule\n"
            "Source & Product & Price & Line as read \\\\\n\\midrule\n"
        )
        for qd in cs["quotes"]:
            price = (
                f"{qd['usd']:.2f} of list"
                if qd["unit"] == "multiplier"
                else f"\\${qd['usd']:,.2f} per {qd['unit']}"
            )
            line = " ".join(qd["quote"].split())
            line = tex_escape(line).replace("$", "\\$").replace("|", "\\textbar{}")
            line = line.replace(">", "\\textgreater{}")
            fh.write(
                f"{tex_escape(qd['provider'])} & {tex_escape(qd['product'])} & "
                f"{price} & {line} \\\\\n"
            )
        fh.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    # bacterial anchor path table
    with open(osp.join(DOC, "tables", "bacterial_path.tex"), "w") as fh:
        fh.write(HEADER)
        fh.write(
            "\\begin{table*}\\centering\\footnotesize\n"
            "\\caption[]{Public genome assemblies at each node of the NCBI lineages of "
            "\\org{E. coli} and \\org{P. putida}, up to their common ancestor. "
            f"NCBI GenBank, {macros['hostCensusDate']}, count-only queries. An "
            "annotation held only on the RefSeq copy is not counted, so the annotated "
            "columns are lower bounds. Species are not counted "
            "(\\texttt{10\\_host\\_genome\\_census.py}; "
            "\\texttt{results/bacterial\\_path\\_census.csv}).}\n"
            "\\label{tab:bacpath}\n"
            "\\begin{tabular}{@{}l l r r r@{}}\n\\toprule\n"
            "Node & Rank & FASTA & FASTA + GFF & Chromosome level + GFF \\\\\n"
            "\\midrule\n"
        )
        for _, r in bp.iterrows():
            name = r["node"]
            if r["rank"] in ("species", "genus"):
                name = rf"\org{{{name}}}"
            if r["rank"] == "class":
                fh.write("\\midrule\n")
            fh.write(
                f"{name} & {r['rank']} & {r['assemblies_fasta']:,} & "
                f"{r['assemblies_gff']:,} & {r['assemblies_chromosome_gff']:,} \\\\\n"
            )
        fh.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


if __name__ == "__main__":
    main()
