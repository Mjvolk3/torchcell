---
id: ywsnj187z5s6ox0odk5yfik
title: Host_two_representation_kmer_identity
desc: ''
updated: 1796791373370
created: 1796791373370
---

## 2026.12.08 - Two representations of one strain, measured

`experiments/database/scripts/host_two_representation_kmer_identity.py` answers one question for the host gate ([[torchcell.candidates.gates]]): when the tier holds a Peter 2018 panel member and a deposited assembly under the same strain name, is the member's sequence the deposited assembly's sequence? It reads every input through the genomes tier with sha256 verified and writes `experiments/database/results/host_two_representation_kmer_identity.json`.

Statistic: containment, the share of the panel member's distinct canonical 31-mers that the target assembly holds (nuclear and mitochondrial records together; a window with a base other than A, C, G, T is skipped). One run, 2026-12-08, no replicate: the inputs are fixed files.

| Panel member (query) | Distinct 31-mers | in Yue 2017 SK1 | in Yue 2017 Y12 | in Yue 2017 DBVPG6765 | in S288C R64-4-1 |
| --- | --- | --- | --- | --- | --- |
| `SACE_GAL` (isolate name `SK1`), `GENOMES_ASSEMBLED/GAL.re.fa` | 11,548,596 | 0.9981 | 0.8307 | 0.7982 | 0.8133 |
| `ACK` (isolate name `Y12_1b`), `GENOMES_ASSEMBLED/ACK_7.re.fa` | 11,490,348 | 0.8354 | 0.9821 | 0.7903 | 0.8376 |

Containment says how much of the member's sequence is found unchanged in the target. It is not a variant count, and it does not bound what the target holds that the member lacks.

The same run reads the gene models each Yue 2017 annotation names for the three loci the Liti-lab stable haploids are marked at (`ho::HygMX`, `ura3::KanMX`, `lys2::URA3`):

| Yue 2017 set | HO (YDL227C) | URA3 (YEL021W) | LYS2 (YBR115C) |
| --- | --- | --- | --- |
| SK1 | chrIV, 1,761 bp | chrV, 804 bp | chrII, 4,179 bp |
| Y12 | no gene model | chrII, 804 bp, beside LYS2 | chrII, 3,180 bp |
| DBVPG6765 | no gene model | no gene model | chrII, 4,091 bp |

SK1 carries all three at the S288C chromosome and length, which agrees with the "Wildtype" of Yue 2017 Supplementary Table 1. Y12 and DBVPG6765 do not, which agrees with the genotype that table gives them ("Matα,ura3::KanMX,lys2::URA3,ho::HygMX"). A missing gene model is what the annotation holds; the sequence at the locus was not inspected.
