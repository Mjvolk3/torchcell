---
id: zsbeegriak3vr7n495wtjwh
title: Provision_yeast_derived_annotation
desc: ''
updated: 1796791211244
created: 1796791211244
---

## 2026.12.08 - Fourteen FASTA-only yeast assemblies deposited with a derived annotation

`scripts/provision_yeast_derived_annotation.py` deposits yeast host assemblies that NCBI releases without a gene annotation, each with the SGD S288C R64-4-1 gene models lifted onto it by Liftoff. The lifted GFF is a **derived annotation, not a released one**, and the deposit is opt-in: nothing in the repository reads these sets, none is in `torchcell.candidates.gates.ANNOTATED_ASSEMBLY_SETS` or `READABLE_ASSEMBLY_SETS`, no host token resolves to one, and `torchcell/datamodels/schema.py` is untouched. Whether a derived annotation admits a host is the owner's open decision; the evidence for it is in [[experiments.database.scripts.derived_annotation_liftover]].

### Sources

The hosts are W303 and YPH499 (two public assemblies each) and the "FASTA-only NCBI assemblies" group of the onboarding to-do list (YPS606, BC187, DBVPG1373, Ethanol Red, FL100, L1374, NCYC110, NCYC361, UWOPS05-217.3, YS9; the first accession the investigation's `unplaced_tally.csv` lists for each). Submitter and assembly level are in each spec's notes, from the NCBI Datasets report of 2026-12-08.

| Strain | Accession | Assembly | Assembly set | Retrieved |
|---|---|---|---|---|
| W303 | GCA_002163515.1 | ASM216351v1 | `scerevisiae_W303_ASM216351v1` | 2026-12-09 |
| W303 | GCA_000292815.1 | ASM29281v1 | `scerevisiae_W303_ASM29281v1` | 2026-12-09 |
| YPH499 | GCA_026000965.1 | ScYPH499_1.0 | `scerevisiae_YPH499_ScYPH499_1.0` | 2026-12-09 |
| YPH499 | GCA_000766375.2 | ASM76637v2 | `scerevisiae_YPH499_ASM76637v2` | 2026-12-09 |
| YPS606 | GCA_022695695.1 | ASM2269569v1 | `scerevisiae_YPS606_ASM2269569v1` | 2026-12-09 |
| BC187 | GCA_025727225.1 | ASM2572722v1 | `scerevisiae_BC187_ASM2572722v1` | 2026-12-09 |
| DBVPG1373 | GCA_019394655.1 | ASM1939465v1 | `scerevisiae_DBVPG1373_ASM1939465v1` | 2026-12-09 |
| Ethanol Red | GCA_029255905.1 | ASM2925590v1 | `scerevisiae_EthanolRed_ASM2925590v1` | 2026-12-09 |
| FL100 | GCA_000766515.2 | ASM76651v2 | `scerevisiae_FL100_ASM76651v2` | 2026-12-09 |
| L1374 | GCA_025727185.1 | ASM2572718v1 | `scerevisiae_L1374_ASM2572718v1` | 2026-12-09 |
| NCYC110 | GCA_019394265.1 | ASM1939426v1 | `scerevisiae_NCYC110_ASM1939426v1` | 2026-12-09 |
| NCYC361 | GCA_947344455.1 | NCYC361 | `scerevisiae_NCYC361_NCYC361` | 2026-12-09 |
| UWOPS05-217.3 | GCA_019393945.1 | ASM1939394v1 | `scerevisiae_UWOPS05-217.3_ASM1939394v1` | 2026-12-09 |
| YS9 | GCA_000766165.2 | ASM76616v2 | `scerevisiae_YS9_ASM76616v2` | 2026-12-09 |

D452-2 has no public assembly: NCBI's assembly database returns 0 records for the name (the search and its 14 BioSample hits are in [[experiments.database.scripts.derived_annotation_liftover]]), so there is nothing to deposit.

### The three stages

```bash
R=/scratch/projects/torchcell-scratch/tmp/derived_annotation_refetch_20261208
python -I run.py scripts.provision_yeast_derived_annotation fetch --refetch-dir $R
sbatch --export=ALL,TORCHCELL_SRC=$WT,MODE=hosts,REFETCH_DIR=$R experiments/database/scripts/derived_annotation_liftover.slurm   # job 8928
python -I run.py scripts.provision_yeast_derived_annotation deposit --refetch-dir $R --data-root $DATA_ROOT --dry-run
python -I run.py scripts.provision_yeast_derived_annotation deposit --refetch-dir $R --data-root $DATA_ROOT
```

where `run.py` puts the worktree on `sys.path` and calls the module's `main`; the interpreter runs with `-I` because the staged files are downloaded data, and each set is staged in its own new directory.

- **fetch.** The genome FASTA and the assembly report of each assembly, with the directory's `md5checksums.txt`. 28 of 28 members matched NCBI's md5. Each record carries `source`, `retrieval.method = direct_url`, `retrieval.retriever`, `retrieval.params.url`, `retrieval.sha256` and `retrieval.retrieved_at`.
- **The FASTA-only gate.** A listing that names a `_genomic.gff.gz` is not taken on trust either way: the file is fetched, md5-checked and counted, and one gene-model row stops the run. That happened once. NCBI lists `GCA_002163515.1_ASM216351v1_genomic.gff.gz` for the Princeton W303 assembly; it holds 21 `region` rows and 3 `sequence_feature` rows and no gene, so the assembly is FASTA only. The other 13 listings name no GFF.
- **lift** (slurm job 8928, CPU only). Liftoff v1.6.3 with minimap2 2.31-r1302, default parameters, `PYTHONHASHSEED=0`, in a new directory per assembly. Writes the labeled GFF, the list of unplaced features and `derivation.json` beside the fetch.
- **deposit.** 14 of 14 sets printed "deposited and verified" (`deposit_assembly_set`, then `verify_assembly_set`), and a read-back through `resolve` returned `annotation_origin == "derived"` and the header pragma for every set.

### How the derived annotation is labeled

Each set holds four members: the NCBI FASTA (`sequence`), the NCBI assembly report (`index`), the lifted GFF (`derived_annotation`) and the unplaced list (`derived_annotation_report`). No member has the role `annotation`. The manifest's `derived_annotations` record states `released_by_source: false`, the warning, the tool and aligner versions, the argument vector, the environment, the source set (`sgd_S288C_R64-4-1_20230830`) and source GFF with its sha256 (`64f61e3153083a8ef6d853721c9e83e4469cdc120883ec281e51a0df4ba390fa`), the target FASTA with its sha256, the output sha256, the slurm job id and the measured statistics. The GFF's second line is `#!derived-annotation true`, its file name contains `DERIVED_liftoff_from_sgd_S288C_R64-4-1_20230830`, and column 2 of every row reads `Liftoff_derived`. A manifest whose derived files and derivation records do not match fails validation, so the GFF cannot be relabeled as released ([[torchcell.sequence.genome.derived_annotation]]).

Ty genes are not lifted, and the per-assembly counts (features lifted and unplaced, intact ORFs, protein identity) are Table 4 of [[experiments.database.scripts.derived_annotation_liftover]].

### What this does and does not unblock

Nothing is unblocked. A row naming one of these hosts still reads `blocked:annotation` at G2, because the gate asks for a set in `ANNOTATED_ASSEMBLY_SETS` and these are deliberately absent. If the owner accepts derived annotation, the remaining steps are a gate change that names which derived sets count, a genome class that reads a derived GFF and carries the label to the records, and a choice between the two W303 and the two YPH499 assemblies.

### sha256 of every deposited member

Generated from the deposited `manifest.json` files (`load_genome_manifest`), not typed.

| Assembly set | Member | Role | Bytes | sha256 |
|---|---|---|---|---|
| `scerevisiae_W303_ASM216351v1` | `GCA_002163515.1_ASM216351v1_genomic.fna.gz` | sequence | 3,880,185 | `be51416b213dfeae1f20c51919592d0b85a537854bf7e1067bb5a67707c5fce3` |
| `scerevisiae_W303_ASM216351v1` | `GCA_002163515.1_ASM216351v1_assembly_report.txt` | index | 2,957 | `71cc197356f3d63e2655305ea7de43c67f539b917da4ec5a59558716100e0ab4` |
| `scerevisiae_W303_ASM216351v1` | `GCA_002163515.1_ASM216351v1_genomic.DERIVED_liftoff_from_sgd_S288C_R64-4-1_20230830.gff3.gz` | derived_annotation | 1,422,458 | `9295071f40501539607708cdbf1255bfd4639e7f0bae8e145020e538148af751` |
| `scerevisiae_W303_ASM216351v1` | `GCA_002163515.1_ASM216351v1_genomic.DERIVED_liftoff_unplaced_features.txt` | derived_annotation_report | 378 | `36725baa509c7c866bde06be492d6f84640313c5f1a7818ec3c6ee43608c5c28` |
| `scerevisiae_W303_ASM29281v1` | `GCA_000292815.1_ASM29281v1_genomic.fna.gz` | sequence | 3,773,508 | `7115f9774ff933e89884952f2635ecdffb041e6351ace4fc722d783189f12c7b` |
| `scerevisiae_W303_ASM29281v1` | `GCA_000292815.1_ASM29281v1_assembly_report.txt` | index | 2,644 | `8d5959e4fa7380d777760f28aa69d808a84c213d46bbfa92aaf05fbe0a3e315a` |
| `scerevisiae_W303_ASM29281v1` | `GCA_000292815.1_ASM29281v1_genomic.DERIVED_liftoff_from_sgd_S288C_R64-4-1_20230830.gff3.gz` | derived_annotation | 1,420,274 | `f5fc6e309721284306faa07662ac1d49169d1b32a8ee00604ec09f7f62e42f0d` |
| `scerevisiae_W303_ASM29281v1` | `GCA_000292815.1_ASM29281v1_genomic.DERIVED_liftoff_unplaced_features.txt` | derived_annotation_report | 748 | `9fce20558df862bf3f9908f03d9e012850f476134be0b58ac6854b2933f98195` |
| `scerevisiae_YPH499_ScYPH499_1.0` | `GCA_026000965.1_ScYPH499_1.0_genomic.fna.gz` | sequence | 3,844,254 | `c8e38a46b6c9fb9bfc124759d011dd0785e3599d8bc5ae458380e2fe8b2edcce` |
| `scerevisiae_YPH499_ScYPH499_1.0` | `GCA_026000965.1_ScYPH499_1.0_assembly_report.txt` | index | 2,534 | `7811d6148e715f7c03d0695ae138ddfad50d72a4e3583bb8b0061eea4a119f64` |
| `scerevisiae_YPH499_ScYPH499_1.0` | `GCA_026000965.1_ScYPH499_1.0_genomic.DERIVED_liftoff_from_sgd_S288C_R64-4-1_20230830.gff3.gz` | derived_annotation | 1,418,952 | `1e987b88abd87858a09c6ab81ecf8c663b08fe14307ce0acc4c40e8d0e79b1f0` |
| `scerevisiae_YPH499_ScYPH499_1.0` | `GCA_026000965.1_ScYPH499_1.0_genomic.DERIVED_liftoff_unplaced_features.txt` | derived_annotation_report | 362 | `0672ec6a1fa4c93fa8c46d302cb5d8cdcd461f3358a994bac74f69af12170fa5` |
| `scerevisiae_YPH499_ASM76637v2` | `GCA_000766375.2_ASM76637v2_genomic.fna.gz` | sequence | 3,698,939 | `16118feb9d05bf035488f2a8dc512628ca6e2e8a345115195d51c53928f61745` |
| `scerevisiae_YPH499_ASM76637v2` | `GCA_000766375.2_ASM76637v2_assembly_report.txt` | index | 30,547 | `fbccc9b495ce9427094496b4d3ce4ccc09e6a47010f976e65b4d6b064f38db7d` |
| `scerevisiae_YPH499_ASM76637v2` | `GCA_000766375.2_ASM76637v2_genomic.DERIVED_liftoff_from_sgd_S288C_R64-4-1_20230830.gff3.gz` | derived_annotation | 1,410,066 | `130787fbeac4df305f46735d2f3baad2c278c816530375c1142d7f3cc5a6f57d` |
| `scerevisiae_YPH499_ASM76637v2` | `GCA_000766375.2_ASM76637v2_genomic.DERIVED_liftoff_unplaced_features.txt` | derived_annotation_report | 2,078 | `815e4af6daa1d6c2e956403306006b934d2751952ab8e2a22c977fa73f1b290e` |
| `scerevisiae_YPS606_ASM2269569v1` | `GCA_022695695.1_ASM2269569v1_genomic.fna.gz` | sequence | 3,765,736 | `ed18cc8a66e9d8edd15c2e94bc033836d199e0547bc8e43bde3d229bf72d3bbc` |
| `scerevisiae_YPS606_ASM2269569v1` | `GCA_022695695.1_ASM2269569v1_assembly_report.txt` | index | 2,389 | `62895bdec98d583c388c76e383d87e25dedbedc04d2401d4a4ceb45a5e6e0963` |
| `scerevisiae_YPS606_ASM2269569v1` | `GCA_022695695.1_ASM2269569v1_genomic.DERIVED_liftoff_from_sgd_S288C_R64-4-1_20230830.gff3.gz` | derived_annotation | 1,419,714 | `fe49846ed59865959e1b85c9a5e90bcfb109f142af5929ebf607b8bff113d056` |
| `scerevisiae_YPS606_ASM2269569v1` | `GCA_022695695.1_ASM2269569v1_genomic.DERIVED_liftoff_unplaced_features.txt` | derived_annotation_report | 1,158 | `1e826a98e65f336ded67468024a7f268a55d0500358cac983d029bce0cc69755` |
| `scerevisiae_BC187_ASM2572722v1` | `GCA_025727225.1_ASM2572722v1_genomic.fna.gz` | sequence | 3,739,665 | `688fbe174ba1113efe3491f1830401cb525edb94c7b013647183b2200b7f5ef2` |
| `scerevisiae_BC187_ASM2572722v1` | `GCA_025727225.1_ASM2572722v1_assembly_report.txt` | index | 2,416 | `686a12f0129a6517f2d466124d39b89f1da516536ee1442c907d950d25a0431b` |
| `scerevisiae_BC187_ASM2572722v1` | `GCA_025727225.1_ASM2572722v1_genomic.DERIVED_liftoff_from_sgd_S288C_R64-4-1_20230830.gff3.gz` | derived_annotation | 1,417,215 | `c7d5a67dc3a9a04021820af13ebbced036c43253a9c26426d945dbfa191d5ce3` |
| `scerevisiae_BC187_ASM2572722v1` | `GCA_025727225.1_ASM2572722v1_genomic.DERIVED_liftoff_unplaced_features.txt` | derived_annotation_report | 1,298 | `c8c780e89a80aac9b106585494d928d1c90bd0311a0454f97d81361c2dd4fd51` |
| `scerevisiae_DBVPG1373_ASM1939465v1` | `GCA_019394655.1_ASM1939465v1_genomic.fna.gz` | sequence | 3,604,070 | `99031ed86665c5508cd311aa077ade58b4a1dc9627ff5dc8122c43af425f3216` |
| `scerevisiae_DBVPG1373_ASM1939465v1` | `GCA_019394655.1_ASM1939465v1_assembly_report.txt` | index | 25,621 | `0c946b186ce9c58edd410defe1b3f64f057cc349e54b28b3648278f719f9a7ab` |
| `scerevisiae_DBVPG1373_ASM1939465v1` | `GCA_019394655.1_ASM1939465v1_genomic.DERIVED_liftoff_from_sgd_S288C_R64-4-1_20230830.gff3.gz` | derived_annotation | 1,391,752 | `b441b47ac5fe2f6f686b9d4a7357e55b48e0fbc23c01a30b875609b82393042f` |
| `scerevisiae_DBVPG1373_ASM1939465v1` | `GCA_019394655.1_ASM1939465v1_genomic.DERIVED_liftoff_unplaced_features.txt` | derived_annotation_report | 3,762 | `8fa05e93c2188d70b759870818d1cbaf94d50acd162d8dce68f09fc52e52e94a` |
| `scerevisiae_EthanolRed_ASM2925590v1` | `GCA_029255905.1_ASM2925590v1_genomic.fna.gz` | sequence | 3,662,606 | `5578869a5177c84564912bb318f9a49b36d43ff0317954f368e656a8f63a9d3a` |
| `scerevisiae_EthanolRed_ASM2925590v1` | `GCA_029255905.1_ASM2925590v1_assembly_report.txt` | index | 12,907 | `8344e13cd005eaeded5b95c69e7ea869db7055b9cc6571f94a4ab9fd9e4d878c` |
| `scerevisiae_EthanolRed_ASM2925590v1` | `GCA_029255905.1_ASM2925590v1_genomic.DERIVED_liftoff_from_sgd_S288C_R64-4-1_20230830.gff3.gz` | derived_annotation | 1,407,252 | `5f15b043aa103bdb1eddaffb013a6e8a71766cdbea53fc510bf53229cea242d1` |
| `scerevisiae_EthanolRed_ASM2925590v1` | `GCA_029255905.1_ASM2925590v1_genomic.DERIVED_liftoff_unplaced_features.txt` | derived_annotation_report | 2,644 | `8f705dfd527191acbb846ca5beb500f85ec583b67dcf596a60b5f179170cc951` |
| `scerevisiae_FL100_ASM76651v2` | `GCA_000766515.2_ASM76651v2_genomic.fna.gz` | sequence | 3,679,539 | `8b5b1912ec9c01ecf573379a66698f137933320f808fb88d0f7ba1d45860fe9a` |
| `scerevisiae_FL100_ASM76651v2` | `GCA_000766515.2_ASM76651v2_assembly_report.txt` | index | 35,399 | `6934176b7b24f65bc03e163cd417fead75ff4ce1c75e3014ce66f2a067079a26` |
| `scerevisiae_FL100_ASM76651v2` | `GCA_000766515.2_ASM76651v2_genomic.DERIVED_liftoff_from_sgd_S288C_R64-4-1_20230830.gff3.gz` | derived_annotation | 1,401,891 | `0e55b444b895e12198a81439de5ea732136a638b6f40c0cabfb2133a97997374` |
| `scerevisiae_FL100_ASM76651v2` | `GCA_000766515.2_ASM76651v2_genomic.DERIVED_liftoff_unplaced_features.txt` | derived_annotation_report | 2,904 | `86d4c74ea6fa2166e505b3e25428cfaadd26fe19735049e77931293219e39432` |
| `scerevisiae_L1374_ASM2572718v1` | `GCA_025727185.1_ASM2572718v1_genomic.fna.gz` | sequence | 3,732,606 | `674b95338d0c2c48e3a2e75e19a421db61c6fddb2371f3de22b889bbec77a25e` |
| `scerevisiae_L1374_ASM2572718v1` | `GCA_025727185.1_ASM2572718v1_assembly_report.txt` | index | 2,417 | `b6f3dee35c571fd198d4a77d7dd7def37f4d376c1b9a2d84458e255bc1b4b8c6` |
| `scerevisiae_L1374_ASM2572718v1` | `GCA_025727185.1_ASM2572718v1_genomic.DERIVED_liftoff_from_sgd_S288C_R64-4-1_20230830.gff3.gz` | derived_annotation | 1,421,290 | `0fc05f26193c865ceaa4f3af96a21b1bcf9ee0b9f7a89527552950780b09b73d` |
| `scerevisiae_L1374_ASM2572718v1` | `GCA_025727185.1_ASM2572718v1_genomic.DERIVED_liftoff_unplaced_features.txt` | derived_annotation_report | 960 | `3223bef88aab06b2431a1dd68df34cf681891377da251148e47ce12125b07514` |
| `scerevisiae_NCYC110_ASM1939426v1` | `GCA_019394265.1_ASM1939426v1_genomic.fna.gz` | sequence | 3,607,550 | `b7481dea7a97763473a0b5dde18d269de1007642734fae757783015720730759` |
| `scerevisiae_NCYC110_ASM1939426v1` | `GCA_019394265.1_ASM1939426v1_assembly_report.txt` | index | 26,805 | `86152489d3b9055202d74bbe0ab8e11e3671b216788cb604e1b71260c623348c` |
| `scerevisiae_NCYC110_ASM1939426v1` | `GCA_019394265.1_ASM1939426v1_genomic.DERIVED_liftoff_from_sgd_S288C_R64-4-1_20230830.gff3.gz` | derived_annotation | 1,394,309 | `1576b8cf5c00d823974dfde8d05fc5f62de6eae13266f283ecb22ff4aaaa25f1` |
| `scerevisiae_NCYC110_ASM1939426v1` | `GCA_019394265.1_ASM1939426v1_genomic.DERIVED_liftoff_unplaced_features.txt` | derived_annotation_report | 3,728 | `8472a1d1c9f965110170afa1dc7651b3dc116e59c3a12ee84baf50fecdcaa040` |
| `scerevisiae_NCYC361_NCYC361` | `GCA_947344455.1_NCYC361_genomic.fna.gz` | sequence | 3,650,511 | `e909072afda75913f6a6b5603f36f7320caa261f336c23f7ec5a6223326e9cf2` |
| `scerevisiae_NCYC361_NCYC361` | `GCA_947344455.1_NCYC361_assembly_report.txt` | index | 2,813 | `7f8905ba1c634c0ba58c9c15b48f34c01df66654581d01b461ea6f88b3ebab3e` |
| `scerevisiae_NCYC361_NCYC361` | `GCA_947344455.1_NCYC361_genomic.DERIVED_liftoff_from_sgd_S288C_R64-4-1_20230830.gff3.gz` | derived_annotation | 1,390,218 | `ab1a62cb27d4cd590293060d557590c5420b9b599fce31e2f83c5b91a064abd0` |
| `scerevisiae_NCYC361_NCYC361` | `GCA_947344455.1_NCYC361_genomic.DERIVED_liftoff_unplaced_features.txt` | derived_annotation_report | 3,150 | `43486fa1413506bbff1442f60f0433febe969fb59e679f3ceed425dc0bad2b27` |
| `scerevisiae_UWOPS05-217.3_ASM1939394v1` | `GCA_019393945.1_ASM1939394v1_genomic.fna.gz` | sequence | 3,637,883 | `efdef373d9acb5a949afa25a32721c72453b0bf20f007775eedf2ab3a8830340` |
| `scerevisiae_UWOPS05-217.3_ASM1939394v1` | `GCA_019393945.1_ASM1939394v1_assembly_report.txt` | index | 25,450 | `7bce636fc0585981cf7fef437a49d815cdf9831c2603e6f3481916570b4d61fe` |
| `scerevisiae_UWOPS05-217.3_ASM1939394v1` | `GCA_019393945.1_ASM1939394v1_genomic.DERIVED_liftoff_from_sgd_S288C_R64-4-1_20230830.gff3.gz` | derived_annotation | 1,402,149 | `7b8b3b69da1485584194ecdd447d3ce2643a8c8525c8212dce1003a0eda83799` |
| `scerevisiae_UWOPS05-217.3_ASM1939394v1` | `GCA_019393945.1_ASM1939394v1_genomic.DERIVED_liftoff_unplaced_features.txt` | derived_annotation_report | 3,364 | `5bfdd99c4bb3358849f4db8e9c1cf9ea3df11fa308b0fdb6efa708edce0c1806` |
| `scerevisiae_YS9_ASM76616v2` | `GCA_000766165.2_ASM76616v2_genomic.fna.gz` | sequence | 3,697,760 | `58209f8524a18398a45eff2d9e8843ced87819fd0ce741eebbd3d1d0a99a24ac` |
| `scerevisiae_YS9_ASM76616v2` | `GCA_000766165.2_ASM76616v2_assembly_report.txt` | index | 72,945 | `9ae4f62b08e3f575aab3da2d7cfb3f16cb150698fc0109a75d6042184940ee49` |
| `scerevisiae_YS9_ASM76616v2` | `GCA_000766165.2_ASM76616v2_genomic.DERIVED_liftoff_from_sgd_S288C_R64-4-1_20230830.gff3.gz` | derived_annotation | 1,402,637 | `513eb35296c7bd83f1b660e7d39f207cb3616e64330a7c3b490176bcb71c2e6b` |
| `scerevisiae_YS9_ASM76616v2` | `GCA_000766165.2_ASM76616v2_genomic.DERIVED_liftoff_unplaced_features.txt` | derived_annotation_report | 3,980 | `702c8e58deb4d2b6b9e0929d63837445b3c8b4ba6cf1bdd66f4fcb87f822231a` |

Tests: `tests/torchcell/scripts/test_provision_yeast_derived_annotation.py` (the spec table, the FASTA-only gate, a stubbed fetch, lift and deposit into a tmp tier, the manifest validator, and the three gate tables holding no derived set).
