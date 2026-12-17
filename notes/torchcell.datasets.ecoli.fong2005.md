---
id: cvepwuofb2uicq7gffnv3rd
title: Fong2005
desc: ''
updated: 1797493976343
created: 1797493976343
---

## 2026.12.17 - Dev store build and L0-L4 verification

Builds ran under slurm (jobs 9866, 9867, 9868) with `--retire-existing --verify`. Released rows: 23 per store (Table I: 11 evolved lineages x Min/Max plus the wild type). Stored records: 23 per store; no row held out.

| Store | Stored | L0 | L1 | L2 | L3 | L4 (finding, not a gate) |
|---|---|---|---|---|---|---|
| lactate_titer_fong2005 | 23 | pass | count 23/23 | value fidelity 23 | unit, uncertainty gap, replicate gap, product: pass | containment 0.000 of 4 genes (adhE, glk, pfkA, pta are not in the MG1655 locus set by symbol) |
| lactate_secretion_rate_fong2005 | 23 | pass | count 23/23 | value fidelity 23 | unit, uncertainty gap, replicate gap, product: pass | containment 0.000 of 4 genes |
| growth_rate_fong2005 | 23 | pass | count 23/23, 11 repeated (study, strain, condition) triples as declared | value fidelity 23 | measurement type, reference, environment, media: pass | containment 0.000 of 4 genes; 4 names not current (adhE x16, glk x6, pfkA x12, pta x22) |

The growth-rate store has no per-dataset verifier, so its report was written by `verify_environment_response_entry('growth_rate_fong2005')`, which `--verify` does not call.
