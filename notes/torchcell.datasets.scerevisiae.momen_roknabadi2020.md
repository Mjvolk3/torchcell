---
id: q6icx1dyzolxqg5qpyxnjna
title: Momen_roknabadi2020
desc: ''
updated: 1796056024055
created: 1796056024055
---

## 2026.11.30 - Momen-Roknabadi 2020 inducible CRISPRi depletion screen (per-replicate)

`CrispriDepletionMomenRoknabadi2020Dataset` -- 81,452 records, one per released
replicate cell of Supplementary Data 5 (`si/si8.xls`, sha256 `cb845a03...`).

| sheet | ORFs | replicate columns | released cells | released as text `nan` | stored |
| --- | --- | --- | --- | --- | --- |
| `Induced versus Uninduced` | 6,618 | 3 | 19,854 | 308 | 19,546 |
| `Adenine_Arginine_All_gRNAs` | 6,650 | 5 | 33,250 | 1,339 | 31,911 |
| `Adenine_Arginine_PAM_0_150` | 6,423 | 5 | 32,115 | 2,120 | 29,995 |
| total | | | 85,219 | 3,767 | 81,452 |

Each record is a `StrainEnvironmentResponseExperiment`: a
`CrisprInterferencePerturbation` on the released ORF (effector `dCas9-Mxi1`, no spacer
-- a gene score aggregates the gene's three most effective gRNAs and the release does
not say which), a `CultureEnvironment` on a semisolid 0.35% SeaPrep agarose SC drop-out
gel, and an `EnvironmentResponsePhenotype` with `measurement_type=z_score`,
`n_samples=1`, `replicate_id` = the released `Rep_k` token and `screen_id` = the
released sheet name.

### Findings

- **The replicate columns are z scores, and the released average is their Stouffer
  combination.** Measured on the pinned workbook: `sum(z)/sqrt(n)` over a row's
  numeric replicate cells equals the `*_Depletion_Score_Average` cell to within
  1.3e-06 on all 19,691 rows. The average is therefore a function of the stored
  records and is not stored; `process()` re-derives it on every build and refuses
  above 1e-05.
- **A media-label conflict between the Methods and the data.** The Methods list "A)
  SC-His with ATc, B) SC-His-Arg-Ade with ATc C) SC-His-Arg-Ade without ATc", but
  Supplementary Data 4's column labels are `SC-His-ATc`, `SC-His+ATc` and
  `SC-His-Ade-Arg+ATc`, and the random-forest Methods paragraph writes the comparison
  as "the outgrowth experiment (SC-HIS +ATc vs SC-HIS -ATc)". The released label is
  served; the Methods wording is quoted in `UNINDUCED_ARM`'s note.
- **"Semisolid" has no `Media.state` member.** The state axis is solid / liquid / gas,
  so the gelled 0.35% agarose medium is stored as `solid` with the authors' gelling
  sentence as the quote and their word "semisolid" in the note. Colonies form in it,
  which is the solid-phase behavior.
- **The screen's temperature is not stated.** The only temperature sentence for the
  gels is "The media is transferred carefully to 30 C or 37 C incubator", which names
  two and picks neither; the 30 C elsewhere is the qPCR tubes and the transformation.
  Temperature, aerobicity, vessel, agitation and starting OD600 are typed gaps.
- **The Ade/Arg comparison has no stated duration.** The 24 h is stated for the
  induced / uninduced outgrowth only, so that comparison carries `duration_hours=24`
  and `endpoint=fixed_duration` while the drop-out comparison gaps both.
- **The `Non-essential-Genes` sheet is a hit list, not a measurement.** 1,705 rows of
  (ORF, literature reference); its first data row sits in the header, so it is read
  with `header=None`. Every one of its ORFs has a stored record from sheet 1, which
  the build checks.
- **Not inputs:** Supplementary Data 1 (qPCR Ct tables for ERG11 / ERG25 / SEC14, an
  expression readout of three genes), 2 and 3 (library spacers), 6 (gene category
  lists from Deutschbauer 2005 / Giaever 2002) and 7 (primers). Supplementary Data 4
  is read for its column labels only, which is where each reference's `n_samples`
  (3 for SC-His-ATc, 5 for SC-His+ATc) comes from.

## Build verification (L0-L4)

Store: 81452 records (85,219 released replicate cells minus 3,767 cells released as the text `nan`), gene set 6668, 3 references.
Report: `preprocess/verification_report.json` (family runner `run_environment_response`).

| Level | Rule | Result |
|---|---|---|
| L0 | structural | pass, 81452 records validated |
| L1 | count | pass, 81452 observed = 81452 expected |
| L1 | pair_uniqueness | pass, 81452 unique |
| L1 | provenance_gaps | pass, 1,019,784 documented gaps; deferred: inchikey |
| L2 | value_fidelity | pass, 81452 values |
| L2 | se_nonnegative / interval_orientation / uncertainty_sanity | pass, none stored |
| L3 | measurement_type_consistent | pass, z_score |
| L3 | reference_zero | pass, 81452 |
| L3 | environment_perturbed, compound_identity, media_compound_identity, media_membership | pass |
| L4 | gene_containment_sgd | pass, 0.999 of 6668 genes in S288C |
| L4 | current_genome_genes | finding only: 5 names absent from current genome over 48 records |
