---
id: lgtyko5v1xqverae9nkqvhi
title: Xiao2014
desc: ''
updated: 1796686590878
created: 1796686590878
---

## 2026.12.07 - Loader design and blocker (depends on #1309)

Xiao H, Zhao H. "Genome-wide RNAi screen reveals the E3 SUMO-protein ligase gene
SIZ1 as a novel determinant of furfural tolerance in S. cerevisiae." Biotechnol
Biofuels 2014;7:78. doi `10.1186/1754-6834-7-78`. Citation key
`xiaoGenomewideRNAiScreen2014`. Organism `scerevisiae`.

### What the paper actually releases (the data is the data)

The title says "genome-wide RNAi screen," and the candidate table estimated ~20,000
instances, but the paper releases NO genome-wide per-gene enrichment matrix. The SI
(`si/si1.docx`) has only Figures S1-S3 (plasmid sequencing), Table S1 (primers),
Table S2 (plasmid construction), and the growth/fermentation Tables S3-S5. The screen
itself yielded four confirmed clones (three SIZ1, one GCN4). This is the
abstract-overstates-the-release lesson: the per-record data is the maximum specific
growth-rate measurements of a handful of defined strains, not a 20k-row screen.

### Released per-record data: maximum specific growth rate (h^-1)

Phenotype family = `EnvironmentResponsePhenotype`, `measurement_type=growth_rate`,
`assay_type=liquid_od_growth`, units "h^-1". This mirrors the Crook 2016 RNAi-tolerance
loader (#1309), the direct sibling (RNAi knockdown + alcohol/inhibitor tolerance in
BY4741 with reconstituted Ago/Dcr machinery). Uncertainty is `sample_sd` (every table
caption: "standard deviation of the mean (n=3)"), `n_samples=3`,
`sample_unit=biological_replicate`.

26 released growth-rate rows total:

- Table 1 (main text `paper.md`, 0.8 g/L furfural, SC): 5 rows
  BAD 0.15+/-0.00; siz1D 0.26+/-0.00; siz1D-P 0.26+/-0.01; siz1D-SIZ1 0.19+/-0.00;
  gcn4D 0.16+/-0.01. Caption: "Results are presented as mean +/- SD (n = 3)."
- Table 2 (`paper.md`, 0.8 g/L furfural, other backgrounds): 4 rows
  HZ848 0.15+/-0.01; HZ848-siz1D 0.19+/-0.00; W303a 0.19+/-0.01; W303a-siz1D 0.30+/-0.01.
- Table S3 (`si/si1.docx`, SC + 20 g/L glucose, NO inhibitor = control condition): 7 rows
  BAD 0.33+/-0.03; siz1D 0.33+/-0.02; gcn4D 0.34+/-0.02; siz1D-GCN4-kd 0.35+/-0.03;
  BAD-P 0.37+/-0.01; SIZ1-kd 0.39+/-0.01; GCN4-kd 0.39+/-0.04.
- Table S4 (`si/si1.docx`, 1.2 g/L furfural): 5 rows
  BAD 0.16+/-0.00; siz1D 0.18+/-0.00; gcn4D 0.16+/-0.01; SIZ1-kd 0.18+/-0.03; GCN4-kd 0.18+/-0.02.
- Table S4 (`si/si1.docx`, 2.0 g/L furfural): 5 rows
  BAD "-"; siz1D 0.15+/-0.01; gcn4D "-"; SIZ1-kd 0.17+/-0.01; GCN4-kd "-".
  Caption: "For those mutants with no obvious cell growth observed after 72 h
  incubation, the maximum specific growth rates are represented by dash." The 3 dash
  rows are stored, not dropped: `environment_response=None`,
  `category=ResponseCategory.severely_reduced`, `category_label="-"`, with the caption
  quote. They are real released rows (strain x condition observed), just qualitative.

The SI docx is read with stdlib `zipfile` + regex over `word/document.xml` (no new
dependency; python-docx is not declared). sha256 of `si/si1.docx`:
`e0fb2efbc3b4088ecca09f2b9b726b8511b44a341f9dd4b2e37f69021be6c4da` (mirror manifest).
Tables 1-2 read from `paper.md`
(`/scratch/projects/torchcell-scratch/torchcell-library/xiaoGenomewideRNAiScreen2014/paper.md`),
whose OCR carries both tables intact (verified: Table 1 five rows, Table 2 four rows).
No re-OCR needed.

### Genotype modeling (every strain, from Table 3 "Strains and plasmids")

All identifiers stored verbatim; no genome consulted. Reference host BY4741
(`MATa his3D0 leu2D0 met15D0 ura3D0`); HZ848 and W303a backgrounds carry their own
host strings from Table 3.

- BAD = BY4741/d::TEF1p-ago1-TPI1p-dcr1 -> `GeneAdditionPerturbation` (integrated RNAi
  machinery: Argonaute + Dicer). Present in BAD and every BAD-derived strain and in the
  control, a constant background.
- BAD-P = BAD/pRS416-TTrcx (empty vector) -> machinery + `GeneAdditionPerturbation`
  (empty URA3 plasmid backbone).
- siz1D = BAD/siz1D::leu2 -> machinery + `ReleasedIdentifierPerturbation`
  (`released_kind=deletion`, perturbed_gene SIZ1).
- siz1D-P = siz1D/pRS416e -> siz1D + empty-vector gene addition.
- siz1D-SIZ1 = siz1D/pRS416e-siz1 -> siz1D + `GeneAdditionPerturbation` (plasmid-borne
  SIZ1 complementation / add-back).
- gcn4D = BAD/gcn4D::leu2 -> deletion of GCN4.
- HZ848-siz1D = HZ848/siz1D::ura3; W303a-siz1D = W303a/siz1D::hygromycin B -> deletion,
  each on its own host string.
- **SIZ1-kd = BAD/pRS416-TTrcx-siz1; GCN4-kd = BAD/pRS416-TTrcx-gcn4;
  siz1D-GCN4-kd = siz1D/pRS416-TTrcx-gcn4** -> RNAi knockdown of the target gene,
  modeled as in Crook 2016: a `ReleasedIdentifierPerturbation` with
  `released_kind=ReleasedKind.rnai_knockdown` (SO:0000337 RNAi_reagent) on the target
  PLUS a `GeneAdditionPerturbation` for the dsRNA cassette plasmid. **This is the
  blocker.**

### Environment

`dropout(SC, "uracil")` is NOT used for the growth-rate assays: Methods state the
tolerance assay is run in SC (not SC-URA). Environment = SC (media required), 30 C,
plus the inhibitor as a `SmallMoleculePerturbation`: furfural at 0.8 / 1.2 / 2.0 g/L
(Tables 1,2 / S4 / S4) and NO inhibitor for Table S3 (control condition). pH 5.6
(Methods: "initial pH value of SC medium was adjusted to 5.6"). `screen_id` = source
table name so the same strain at the same furfural dose in different tables stays
distinct.

### What is released but held out, with count and reason

- Table S5 fermentation parameters (BAD, siz1D after 30 h in SC + 20 g/L glucose +
  0.8 g/L furfural): biomass, residual glucose, ethanol, glycerol, ethanol
  productivity [g/(L.h)], ethanol yield (g/g), and a 4-column carbon-balance estimate.
  2 strains. This is a distinct bioprocess-measurement family (not maximum specific
  growth rate) that would need its own phenotype leaves and a separate dataset class;
  out of scope for this single-phenotype growth-rate loader. Counted in
  records_released, deliberately not in records_stored; a follow-up candidate.
- Figures 5, 6A, 6B maximum specific growth rates (SAME family as the 26 stored
  rows), released only as bar-chart figures: Figure 5 (siz1D and siz1D-GCN4-kd at
  0.8 g/L furfural), Figure 6A (siz1D and control at 1.26 g/L HMF), Figure 6B (siz1D
  and wild type at 1.72 mg/L menadione), each n=3. No numeric per-record value is
  printed in any table or in the OCR text, only a lone relative percentage in prose
  ("28% higher than that of the wild type" for menadione). A bar height is not a
  printed value, so this is NOT a needs-reocr case; there is nothing numeric to store
  and no value is guessed. Named here, not stored.

## 2026.12.07 - Review stage

Independent review (five rules against the code). Recounted the raw files directly:
26 released growth-rate rows (Table 1: 5, Table 2: 4, Table S3: 7, Table S4: 10),
and the real-mirror build stores 26 (23 numeric + 3 no-growth severely_reduced),
matching. Three quotes reverified verbatim (tolerance-assay temperature, "Results are
presented as mean ± SD (n = 3)", the Table S4 no-growth caption). The one schema
addition (`ReleasedKind.rnai_knockdown`) is additive, has its schema-change and
grounding records, and needs no owner sign-off. Fix applied: the figure-only growth
rates above (Figures 5, 6A, 6B) were an unnamed same-family holdout; they are now named
in both `dropped_records.json` and this note with their reason. No code-behavior change
and no rebuild; stored count stays 26.

### Counts

- records_released (growth-rate family): 26.
- records_stored (once #1309 lands): 26 (23 numeric + 3 qualitative no-growth dashes).
- Table S5 fermentation: a separate family, held out (reason above).
- Nothing filtered, collapsed or deduplicated.

### BLOCKER: depends on #1309 for `ReleasedKind.rnai_knockdown`

The three RNAi-knockdown strains (SIZ1-kd, GCN4-kd, siz1D-GCN4-kd) appear in released
Tables S3 and S4 and cannot be stored under their released knockdown identity without
`ReleasedKind.rnai_knockdown`. That enum member is additive (SO:0000337 RNAi_reagent)
and is added by the open PR **#1309** (crook2016), not yet on `main`. The stage rule is
to build on that PR's symbol, not add a duplicate (the schema-grounding stage would
send a second copy back). A loader that skipped the knockdown rows would violate the
no-drop rule (the only sanctioned drop is author withdrawal). So the loader is written
against `ReleasedKind.rnai_knockdown` and this stage is blocked until #1309 lands, at
which point the loader (26 records, modeling above) can be committed with passing tests.

## 2026.12.07 - Registration

`FurfuralToleranceXiao2014Dataset` is registered in the environment-response family (`ENVIRONMENT_RESPONSE_DATASETS["furfural_tolerance_xiao2014"]`) and served by `FurfuralToleranceXiao2014Adapter` (`torchcell/adapters/xiao2014_adapter.py`, conf `furfural_tolerance_xiao2014_adapter.yaml`: 17 node and 15 edge methods, the environment-perturbation pair enabled).

The registry entry declares four counts, each an oracle the verifier holds the store to:

| Key | Count | What it is |
|---|---|---|
| `expected_count` | 26 | released rows, all stored |
| `expected_unperturbed` | 7 | Table S3, the no-inhibitor control condition |
| `expected_gapped_reference` | 26 | every reference carries a typed gap on `environment_response` (absolute rates; the wild-type's rate is its own record) |
| `expected_duplicated_pairs` | 1 | HZ848 and W303a in Table 2: two unedited parents with empty genotypes that differ only in `genome_reference.strain`, which the pair key does not read |
| `expected_zero_dispersion` | 6 | rows printed with an SD of 0.00 (Table 1: BAD, siz1Δ, siz1Δ-SIZ1; Table 2: HZ848-siz1Δ; Table S4 1.2 g/L: BAD, siz1Δ) |

`expected_zero_dispersion` is new in the shared rules ([[torchcell.verification.common]]). A trial store built from the committed loader in the onboarding scratch directory passes L0 to L3 with these declarations; the three genome-reference rows (canonical names, containment, current genome) are reported findings, since the store keys genes by the released symbols (SIZ1, GCN4, URA3, ago1, dcr1).

Follow-up, not done here: the HZ848 and W303a rows would key apart without a declaration if their references named a strain background.

## 2026.12.07 - Dev store build and L0-L4 verification

Built under slurm job 8803 (`--retire-existing --verify`): 26 records stored of 26 released rows, gene set 5, 6 references, nothing dropped. Verifier: `verify_build` -> `verify_environment_response_entry` (family runner). Report: `/scratch/projects/torchcell-scratch/data/torchcell/furfural_tolerance_xiao2014/preprocess/verification_report.json`.

| Level | Rule | Result | Class |
| --- | --- | --- | --- |
| L0 | structural | pass | gate |
| L1 | count, pair_uniqueness, provenance_gaps | pass | gate |
| L1 | construct_placement_states | pass | report |
| L1 | canonical_gene_names | finding | report |
| L2 | value_fidelity, se_nonnegative, interval_orientation, uncertainty_sanity | pass | gate |
| L3 | measurement_type_consistent, reference_zero, environment_perturbed, compound_identity, media_compound_identity, media_membership | pass | gate |
| L4 | gene_containment_sgd, current_genome_genes | finding (genome reference) | report |

The three genome-reference findings are reported, not gated.
