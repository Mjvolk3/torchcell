---
id: 9h3fj2zk1wdzr8pviqkxskn
title: Provision_yeast_genomes
desc: ''
updated: 1796788075577
created: 1796788075577
---

## 2026.12.08 - Eleven annotated yeast host genomes deposited

`scripts/provision_yeast_genomes.py` held one set (CEN.PK113-7D, #990). It now holds twelve: the eleven added here are the yeast hosts whose candidate rows were blocked at G2 on "genome to deposit" and that have a public assembly released WITH an annotation. FASTA-only assemblies and strains with no public assembly are not in this change.

### Sources, confirmed before the fetch

| Strain | Source | Accession | Level | FASTA | GFF |
|---|---|---|---|---|---|
| YJM789 | NCBI GenBank, Stanford University, 2007-07-13 | GCA_000181435.1 (ASM18143v1) | Scaffold | yes | yes |
| YJM320 | NCBI GenBank, Duke University, 2017-01-23 | GCA_000975885.2 (Sc_YJM320_v1) | Chromosome | yes | yes |
| YJM326 | NCBI GenBank, Duke University, 2017-01-23 | GCA_000975915.3 (Sc_YJM326_v1) | Chromosome | yes | yes |
| YJM428 | NCBI GenBank, Duke University, 2017-01-23 | GCA_000975945.2 (Sc_YJM428_v1) | Chromosome | yes | yes |
| YJM470 | NCBI GenBank, Duke University, 2017-01-05 | GCA_000976095.2 (Sc_YJM470_v1) | Chromosome | yes | yes |
| YJM981 | NCBI GenBank, Duke University, 2017-01-23 | GCA_000976515.2 (Sc_YJM981_v1) | Chromosome | yes | yes |
| YJM1133 | NCBI GenBank, Duke University, 2017-01-05 | GCA_000976695.3 (Sc_YJM1133_v1) | Chromosome | yes | yes |
| Y55 | NCBI GenBank, Boise State University, 2020-11-16 | GCA_903819135.2 (Y55_Assembly_v2) | Complete Genome | yes | yes |
| DBVPG6765 | Yue 2017 data page | none recorded | 16 chromosomes + chrMT | yes | yes |
| Y12 | Yue 2017 data page | none recorded | 16 chromosomes + chrMT | yes | yes |
| SK1 | Yue 2017 data page | none recorded | 16 chromosomes + chrMT | yes | yes |

The NCBI rows were read off each assembly's own directory listing and `_assembly_report.txt` under `https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/...` on 2026-12-08. The Yue 2017 rows come from `https://yjx1217.github.io/Yeast_PacBio_2016/data/` (HTTP 200 on 2026-12-08), the location the paper's data-availability statement gives; the page is served from the GitHub repository `yjx1217/Yeast_PacBio_2016`, branch `gh-pages`, whose last commit is `fabfe0f68a46e97f9e01bca6e6cbd2024cc9661a` (2018-08-22). The ENA copies of the same assemblies (PRJEB7245) carry no annotation, which is why the author page is the source.

### What a set holds

An NCBI set holds the same five members as CEN.PK113-7D: the GenBank flat file, the GFF3, the replicon FASTA, the proteins and the assembly report. A Yue 2017 set holds eight: nuclear and mitochondrial genome, GFF3, CDS and proteins.

Integrity differs by source. An NCBI member is checked against the md5 in its directory's `md5checksums.txt` (40 of 40 matched: eight sets, five members each). The Yue page publishes no checksum, so each of its 24 members carries the sha256 measured at first retrieval on 2026-12-08, typed into the script; a fetch whose bytes differ stops the run, and a changed upstream file would be a new versioned set.

Every member's manifest record carries `source`, `retrieval.method = direct_url`, `retrieval.retriever`, `retrieval.params.url`, `retrieval.sha256` and `retrieval.retrieved_at = 2026-12-08`, and `provenance_complete` is true on all eleven manifests.

### Run on GilaHyper, 2026-12-08

Staged under `/tmp/yeast-genomes-refetch-20261208/<assembly_set>/` (one new directory per set), then deposited into `$DATA_ROOT/torchcell-genomes/`. The interpreter ran with `-I` because the staged files are downloaded data.

```bash
python -I run.py --refetch-dir /tmp/yeast-genomes-refetch-20261208 --data-root $DATA_ROOT --dry-run --set <id> ...
python -I run.py --refetch-dir /tmp/yeast-genomes-refetch-20261208 --data-root $DATA_ROOT --set <id> ...
python -I run.py --refetch-dir /tmp/unused --data-root $DATA_ROOT --readback --set <id> ...
```

where `run.py` puts the worktree on `sys.path` and calls `scripts.provision_yeast_genomes.main`. The deposit printed "deposited and verified" for 11 of 11 sets (`deposit_assembly_set` then `verify_assembly_set`).

### Read back from the tier

`--readback` resolves each genome FASTA and GFF3 through `registry.resolve` (sha256 verified), reads the FASTA with `torchcell.sequence.genome.bacterial.read_fasta` and counts the GFF3 rows by type. Observed on 2026-12-08:

| Assembly set | Sequences | Base pairs | GFF `gene` | GFF `pseudogene` | GFF `CDS` |
|---|---|---|---|---|---|
| `scerevisiae_YJM789_ASM18143v1` | 258 | 11,990,995 | 5,902 | 1 | 6,153 |
| `scerevisiae_YJM320_Sc_YJM320_v1` | 18 | 13,476,050 | 8,006 | 15 | 5,659 |
| `scerevisiae_YJM326_Sc_YJM326_v1` | 18 | 12,350,834 | 6,642 | 14 | 5,686 |
| `scerevisiae_YJM428_Sc_YJM428_v1` | 18 | 12,272,595 | 6,518 | 14 | 5,671 |
| `scerevisiae_YJM470_Sc_YJM470_v1` | 17 | 12,558,521 | 6,910 | 15 | 5,666 |
| `scerevisiae_YJM981_Sc_YJM981_v1` | 18 | 12,897,170 | 7,445 | 12 | 5,748 |
| `scerevisiae_YJM1133_Sc_YJM1133_v1` | 18 | 12,118,690 | 6,592 | 12 | 5,612 |
| `scerevisiae_Y55_Y55_Assembly_v2` | 17 | 11,872,589 | 6,376 | 0 | 6,149 |
| `scerevisiae_DBVPG6765_yue2017` | 17 | 11,894,910 | 5,547 | 0 | 5,775 |
| `scerevisiae_Y12_yue2017` | 17 | 11,964,015 | 5,555 | 0 | 5,792 |
| `scerevisiae_SK1_yue2017` | 17 | 12,147,923 | 5,551 | 0 | 5,788 |

The Yue counts sum the nuclear and mitochondrial members (16 + 1 sequences). Why the NCBI `gene` counts exceed the `CDS` counts by so much in the Duke sets (YJM320: 8,006 against 5,659) was not examined.

A separate read of the staged GenBank flat files with `read_genbank` (the same bytes, by sha256) returned, for the seven YJM sets, a locus count equal to GFF `gene` + `pseudogene` and a replicon count equal to the FASTA's: YJM789 5,903 loci on 258 records (`SCY_NNNN` tags), YJM320 8,021, YJM326 6,656, YJM428 6,532, YJM470 6,925, YJM981 7,457, YJM1133 6,604 (tags of the shape `H<digits>_YJM<digits><letter><digits>`). It REFUSED the Y55 flat file: "locus tag PACBIOSEQ_LOCUS2 is repeated". That is recorded in the Y55 manifest's notes; a genome class for Y55 reads the GFF3 or handles that tag by name.

### What this does and does not unblock

No genome class reads any of the eleven sets and none is in the schema's `YeastAssemblySet` (`torchcell/datamodels/schema.py` is unchanged). So a row naming one of these hosts moves from `blocked:provision` to `blocked:ingest`: the deposit is done, the genome class is the remaining step. The existing `NcbiYeastGenome` does not read them as is. Its `read_assembly_report` accepts the molecule names `I` to `XVI`, `MT` and `p2uM`, while these reports write `2 micron` (Duke), `chrI` (Y55) and unlocalized scaffolds (YJM789), and the Yue sets have no GenBank flat file at all.

SK1 is deposited and no host token points at it. `SK1` is an exact Peter 2018 isolate name (`SACE_GAL`), and whether a row's "SK1" means that isolate or its own assembly is the owner's open decision (item O3 of the onboarding to-do list).

### sha256 of every deposited member

Generated from the deposited `manifest.json` files (`load_genome_manifest`), not typed.

| Assembly set | Member | Bytes | sha256 |
|---|---|---|---|
| `scerevisiae_YJM789_ASM18143v1` | `GCA_000181435.1_ASM18143v1_genomic.gbff.gz` | 8,132,735 | `a1476bfa007895008e72c7f8066c68b1e8f81a1dd1c7b8026edb4f482124dab5` |
| `scerevisiae_YJM789_ASM18143v1` | `GCA_000181435.1_ASM18143v1_genomic.gff.gz` | 685,704 | `a958ac943330fbf827894941b373634bbc973fccd9cfbb48aead4fb9246a19a5` |
| `scerevisiae_YJM789_ASM18143v1` | `GCA_000181435.1_ASM18143v1_genomic.fna.gz` | 3,777,598 | `1d39b3cb16c88b986254e825c8e565379195f6e38e3e7862b2e03e6a67e75fd8` |
| `scerevisiae_YJM789_ASM18143v1` | `GCA_000181435.1_ASM18143v1_protein.faa.gz` | 1,800,076 | `9f0c5cb85fde1798bd77da1a26b25edf35b2d677ed94c6cee29020a78ff0fda8` |
| `scerevisiae_YJM789_ASM18143v1` | `GCA_000181435.1_ASM18143v1_assembly_report.txt` | 25,888 | `ca8f264a197a5a4bc1e6e85170d3f3ff0f39244675dbc9dce786b9a8b539b303` |
| `scerevisiae_YJM320_Sc_YJM320_v1` | `GCA_000975885.2_Sc_YJM320_v1_genomic.gbff.gz` | 8,122,258 | `e26b861766c97ce6a6722acd87f9c2bfd84c4a564d6e8fa6e460cb5e85faea88` |
| `scerevisiae_YJM320_Sc_YJM320_v1` | `GCA_000975885.2_Sc_YJM320_v1_genomic.gff.gz` | 765,076 | `3f9eff969a30e9be5cea44ed8232ba858d0746c83fd6829c119b1c61b366bfc9` |
| `scerevisiae_YJM320_Sc_YJM320_v1` | `GCA_000975885.2_Sc_YJM320_v1_genomic.fna.gz` | 3,791,579 | `0d980abcf3be0807eb17636aa189ce4a10c835d283544fa39334db1d1307ff61` |
| `scerevisiae_YJM320_Sc_YJM320_v1` | `GCA_000975885.2_Sc_YJM320_v1_protein.faa.gz` | 1,651,831 | `7a667cf1a72f244e5f4481a039805ae06df4298bfc23879431007c70175cdc12` |
| `scerevisiae_YJM320_Sc_YJM320_v1` | `GCA_000975885.2_Sc_YJM320_v1_assembly_report.txt` | 2,604 | `6f79b93387440d50cb4a0b21be085358f78e2bf2d075a755d9e02851690933dd` |
| `scerevisiae_YJM326_Sc_YJM326_v1` | `GCA_000975915.3_Sc_YJM326_v1_genomic.gbff.gz` | 7,612,159 | `7665639834ac46e6175f638b56f4fa81309f11fcc98b5dd6d307c49abcb14cc2` |
| `scerevisiae_YJM326_Sc_YJM326_v1` | `GCA_000975915.3_Sc_YJM326_v1_genomic.gff.gz` | 706,310 | `deff4fa97b04203e8650053894852c1a9cff5dd9d9348e23d249d4220267a347` |
| `scerevisiae_YJM326_Sc_YJM326_v1` | `GCA_000975915.3_Sc_YJM326_v1_genomic.fna.gz` | 3,720,886 | `82648a3346bb7805b7a2c49f5f34887865a4f09b13590fbd38fcfb396856c272` |
| `scerevisiae_YJM326_Sc_YJM326_v1` | `GCA_000975915.3_Sc_YJM326_v1_protein.faa.gz` | 1,661,194 | `9d8c1b3d2c6c3a2ced060f04fdf45828a5cc2fcb8a2f7bc6ac20ed317676b3c8` |
| `scerevisiae_YJM326_Sc_YJM326_v1` | `GCA_000975915.3_Sc_YJM326_v1_assembly_report.txt` | 2,555 | `110ccb499fb00db30f73234e0e92a7ca24da9bb59e4cd3876ca6850c6a48385a` |
| `scerevisiae_YJM428_Sc_YJM428_v1` | `GCA_000975945.2_Sc_YJM428_v1_genomic.gbff.gz` | 7,581,597 | `8bb3a8e6cfa62695e8d379c2bc54b9b47b5718a51e079543d6c850580a4c9eb0` |
| `scerevisiae_YJM428_Sc_YJM428_v1` | `GCA_000975945.2_Sc_YJM428_v1_genomic.gff.gz` | 699,766 | `f8c23c88d8ef2871aa70c27431066198765ec2b420d9b6d70e5ba26b6c21e77c` |
| `scerevisiae_YJM428_Sc_YJM428_v1` | `GCA_000975945.2_Sc_YJM428_v1_genomic.fna.gz` | 3,727,074 | `4b6dad9ad6418078d84874b1f827ea71a95d0c21a47fbace10a01b6aca5523e3` |
| `scerevisiae_YJM428_Sc_YJM428_v1` | `GCA_000975945.2_Sc_YJM428_v1_protein.faa.gz` | 1,661,043 | `5c2c11396eb1a128f7e0aab5e427684b606407c68c280f038dfc9ef880b72065` |
| `scerevisiae_YJM428_Sc_YJM428_v1` | `GCA_000975945.2_Sc_YJM428_v1_assembly_report.txt` | 2,554 | `5b0b412dafca72f58ee1fa734c0091981fb7a67e1740b0b9ed0cf22f498ab629` |
| `scerevisiae_YJM470_Sc_YJM470_v1` | `GCA_000976095.2_Sc_YJM470_v1_genomic.gbff.gz` | 7,705,480 | `bb003f193cb589c9bd5ca4cfbd9aecbb801ece6ff99c3705264a23b3451a9bd9` |
| `scerevisiae_YJM470_Sc_YJM470_v1` | `GCA_000976095.2_Sc_YJM470_v1_genomic.gff.gz` | 717,732 | `0c439192705236a99e2f7caada6021c2677aeeec8b9cbb695c8ce686f32123f6` |
| `scerevisiae_YJM470_Sc_YJM470_v1` | `GCA_000976095.2_Sc_YJM470_v1_genomic.fna.gz` | 3,728,939 | `97ed7f20d149eccf80a9fe04fc49cc5c1c7467044e86c055f53bdb354530f1fa` |
| `scerevisiae_YJM470_Sc_YJM470_v1` | `GCA_000976095.2_Sc_YJM470_v1_protein.faa.gz` | 1,658,824 | `c82f4bf9ba58a223a577f7d04eaa0cd6b59bc322422e6c483b02a07bb3b3bbec` |
| `scerevisiae_YJM470_Sc_YJM470_v1` | `GCA_000976095.2_Sc_YJM470_v1_assembly_report.txt` | 2,468 | `1d80ffaf084a404a31835efb9f6a127a4298a5d7461b1bd8ce22022b26ba5566` |
| `scerevisiae_YJM981_Sc_YJM981_v1` | `GCA_000976515.2_Sc_YJM981_v1_genomic.gbff.gz` | 7,882,660 | `778e0b982ce6c27e588ec10f0b64a53056445593f79776aa8fd2b223dcd582f8` |
| `scerevisiae_YJM981_Sc_YJM981_v1` | `GCA_000976515.2_Sc_YJM981_v1_genomic.gff.gz` | 745,910 | `14af091a19002019c6d622c9fb1f0cd418d7a61cd60fcba763ee37ad1011d616` |
| `scerevisiae_YJM981_Sc_YJM981_v1` | `GCA_000976515.2_Sc_YJM981_v1_genomic.fna.gz` | 3,748,060 | `aba9eec3985b45f399ac668d82d98e1f7aff8c67f0d586350e5521713773f709` |
| `scerevisiae_YJM981_Sc_YJM981_v1` | `GCA_000976515.2_Sc_YJM981_v1_protein.faa.gz` | 1,675,644 | `5095b4c1954fb7cee136a6e281aa2df7607213d5aa78ae36cfd0bd909ff911e6` |
| `scerevisiae_YJM981_Sc_YJM981_v1` | `GCA_000976515.2_Sc_YJM981_v1_assembly_report.txt` | 2,555 | `2a167cfaf91a319b5d824072c36872bf18ce91f4a99f7e1fe2b30615a3b4b810` |
| `scerevisiae_YJM1133_Sc_YJM1133_v1` | `GCA_000976695.3_Sc_YJM1133_v1_genomic.gbff.gz` | 7,455,529 | `6ffa96b108dd1e84ff0de037c74c9c954ba23eb361bf90049a09fc1f1ed28a62` |
| `scerevisiae_YJM1133_Sc_YJM1133_v1` | `GCA_000976695.3_Sc_YJM1133_v1_genomic.gff.gz` | 699,280 | `21d7797e91e99cb5f081a00c595d542b6f55c8004c26b9acc171f91b91844788` |
| `scerevisiae_YJM1133_Sc_YJM1133_v1` | `GCA_000976695.3_Sc_YJM1133_v1_genomic.fna.gz` | 3,649,346 | `ad3ff43c4054cda582de1e9848611a289c6f2e2732b211d8ef2961ccde6c22b9` |
| `scerevisiae_YJM1133_Sc_YJM1133_v1` | `GCA_000976695.3_Sc_YJM1133_v1_protein.faa.gz` | 1,631,951 | `1b3fccba9fc80ae27af4d43d1f90ef3b061ad2268bb379c603409fe09f5fad8e` |
| `scerevisiae_YJM1133_Sc_YJM1133_v1` | `GCA_000976695.3_Sc_YJM1133_v1_assembly_report.txt` | 2,558 | `bd92f6d9e65a8065402957930b1bd37740a0922124a37d5f1f00c7d6aaa312cf` |
| `scerevisiae_Y55_Y55_Assembly_v2` | `GCA_903819135.2_Y55_Assembly_v2_genomic.gbff.gz` | 7,524,661 | `5cadbb56bfa302a8badc5105ef7b0b95e72d2a1d512004386d63f4089d373586` |
| `scerevisiae_Y55_Y55_Assembly_v2` | `GCA_903819135.2_Y55_Assembly_v2_genomic.gff.gz` | 614,513 | `09cdd0fb7547cb9c423cb830947e7117c45b038043a3bba1635f0acda38eab40` |
| `scerevisiae_Y55_Y55_Assembly_v2` | `GCA_903819135.2_Y55_Assembly_v2_genomic.fna.gz` | 3,753,003 | `af1502dc7f974336fe0164f89934bbe99fed04f0d341e29942244f53fb1a7023` |
| `scerevisiae_Y55_Y55_Assembly_v2` | `GCA_903819135.2_Y55_Assembly_v2_protein.faa.gz` | 1,726,423 | `d51fd9b1f54ae3bdc40000dd4d888d178dadc94bbbcbf1f647abd92229e2de42` |
| `scerevisiae_Y55_Y55_Assembly_v2` | `GCA_903819135.2_Y55_Assembly_v2_assembly_report.txt` | 2,507 | `153a80895ed9fe753ed9edf87c7fe95c2cd943315cd4b50896fa48e1eec438cd` |
| `scerevisiae_DBVPG6765_yue2017` | `DBVPG6765.genome.fa.gz` | 3,429,108 | `c83bffa37ba032ab5b8a41e3036d305bf894ed469fc7dac0ddb8516e4423e45b` |
| `scerevisiae_DBVPG6765_yue2017` | `DBVPG6765.all_feature.gff.gz` | 226,231 | `f4403aaf71e1ed499b5662254f6aefd77fe4a849ddbde619691ee4d50ae78150` |
| `scerevisiae_DBVPG6765_yue2017` | `DBVPG6765.cds.fa.gz` | 2,500,261 | `2ad366ffe277b113b2c99d5812b5db899bbfc9f92ba9de11c68756c72c48e8b1` |
| `scerevisiae_DBVPG6765_yue2017` | `DBVPG6765.pep.fa.gz` | 1,695,741 | `26a0ab4528cfc6d16e2349bcac6e91790cf1a7cc35fdaa66f8384fcc1d32971b` |
| `scerevisiae_DBVPG6765_yue2017` | `DBVPG6765.mt.genome.fa.gz` | 20,829 | `9cf35a2537ec3ea0c0b301232197cf0992a78c5d839f0232c60d58c48e8349cb` |
| `scerevisiae_DBVPG6765_yue2017` | `DBVPG6765.mt.all_feature.gff.gz` | 1,200 | `71643098923f5447cfde8cceac8617451dea43db268ded3f70adc16997382fc7` |
| `scerevisiae_DBVPG6765_yue2017` | `DBVPG6765.mt.cds.fa.gz` | 2,035 | `0e79191355e86033ee4ef2b706698218ef8ce49ce51bdc3ff0f7c7d2680e454b` |
| `scerevisiae_DBVPG6765_yue2017` | `DBVPG6765.mt.pep.fa.gz` | 1,412 | `87c782a5843738f10848c894f447d7abaaf0bdf7f0c6ccd867333547fdb6f159` |
| `scerevisiae_Y12_yue2017` | `Y12.genome.fa.gz` | 3,438,494 | `3b2cd8bd164711d544323613b86d732d12676d164af1a99ced67129c4bda1fc6` |
| `scerevisiae_Y12_yue2017` | `Y12.all_feature.gff.gz` | 224,640 | `c948cf9371b32b965a7002a58c75c588182922f18cb51edeeac36aa8ae28690d` |
| `scerevisiae_Y12_yue2017` | `Y12.cds.fa.gz` | 2,498,170 | `58a50a829700a0b6203220f6fb6b6cdf3f982f38f4bff1602188229a50f67a76` |
| `scerevisiae_Y12_yue2017` | `Y12.pep.fa.gz` | 1,693,865 | `9ef508f8fe11b3ecd2b6fd6fb4d89d83da9d4da5fe2288edbcded6c501cd2119` |
| `scerevisiae_Y12_yue2017` | `Y12.mt.genome.fa.gz` | 21,190 | `9ff4e292509c27f7d442a6e4bcbc479e4540fbf096a6bec71fbf0aeaf0d4b99c` |
| `scerevisiae_Y12_yue2017` | `Y12.mt.all_feature.gff.gz` | 1,123 | `b8aa1b4354ed89f499ad1abdda7b77ace1b93b0701f118e384a63d3ff9e6d568` |
| `scerevisiae_Y12_yue2017` | `Y12.mt.cds.fa.gz` | 2,033 | `1991f30b6d2cbbbd9e9776a4851c395c559b83abbc6d86b1887b84a607dbf772` |
| `scerevisiae_Y12_yue2017` | `Y12.mt.pep.fa.gz` | 1,408 | `52594afcc8b4d59b3e4bb44b4540e6a1398e20b7e3c3ac29f7f2396af8bfcd8f` |
| `scerevisiae_SK1_yue2017` | `SK1.genome.fa.gz` | 3,488,658 | `90f67a2786ffc6eb800e6e4c1e5fda94e1f85881b439793d5cb298681708a03b` |
| `scerevisiae_SK1_yue2017` | `SK1.all_feature.gff.gz` | 227,409 | `92053837504ff9b22e84676ada38ff7b58a8ab0971c66f64a5b58cb51586edc1` |
| `scerevisiae_SK1_yue2017` | `SK1.cds.fa.gz` | 2,504,631 | `7d7a06336cbff3015405ff01e10dfb08972c9c05f2f3f5865c96f06eafc2f03d` |
| `scerevisiae_SK1_yue2017` | `SK1.pep.fa.gz` | 1,698,988 | `203677c78691b9cffc682a141000698fbcf768e95221be3381ac679e50ce66c9` |
| `scerevisiae_SK1_yue2017` | `SK1.mt.genome.fa.gz` | 21,373 | `2b95688fd47b34211e695e6ad6d8fc3504885ce51478f7fe377b2019062f7d24` |
| `scerevisiae_SK1_yue2017` | `SK1.mt.all_feature.gff.gz` | 1,180 | `39c0c0e1788ce5dad5051fc8eddb58baeccf64b57a7d78a7d44437068fa7953d` |
| `scerevisiae_SK1_yue2017` | `SK1.mt.cds.fa.gz` | 2,030 | `08c8de5e3760ca4836df6cbeb9cfee396fd5bb28560bb92c903248e43fbffc65` |
| `scerevisiae_SK1_yue2017` | `SK1.mt.pep.fa.gz` | 1,406 | `521ce9799f921f83d0280e0a45cb54a250afc68256423199ba695fb0b8cb6004` |

Seeding another machine:

```bash
rsync -a gilahyper:/scratch/projects/torchcell-scratch/torchcell-genomes/scerevisiae_Y12_yue2017/ $DATA_ROOT/torchcell-genomes/scerevisiae_Y12_yue2017/
```

Tests: `tests/torchcell/scripts/test_provision_yeast_genomes.py` (the spec table, each NCBI directory URL, the Yue member paths, the pinned-digest gate, and `readback` on a tmp tier).

## 2026.12.10 - RM11-1a deposited

Third wave: `RM11_1A` (`scerevisiae_RM11-1a_ASM14936v1`, GCA_000149365.1, ASM14936v1). NCBI's dataset report states strain RM11-1a, scaffold level, "Annotation submitted by Broad Institute" released 2016-07-26, and no paired RefSeq assembly, so the GenBank directory is the annotated source. Run with `--set scerevisiae_RM11-1a_ASM14936v1`: every md5 matched NCBI; deposited and verified. `--readback`: 17 sequences, 11,736,985 bp, 5,960 gene rows, 0 pseudogenes, 5,628 CDS rows. Staged bytes: `/scratch/projects/torchcell-scratch/tmp/genome-refetch-2026-12-10/`.
