---
id: wy43fr1eat8hj9y1rbyca9h
title: Provision_bacterial_genomes
desc: ''
updated: 1791371103033
created: 1791371103033
---


## 2026.10.07 - Bacterial assembly sets deposited

`scripts/provision_bacterial_genomes.py` seeds the genomes tier with the four sets of
[[plan.bacteria-ontology-genome]] section 1: one per strain (*E. coli* K-12 MG1655,
*E. coli* K-12 BW25113, *P. putida* KT2440) and one shared GO ontology release. Registry ids
and the tier contract: [[torchcell.sequence.genome.registry]]. Same shape as
[[scripts.migrate_genomes_tier]]: fetch, check, build a pydantic `GenomeManifest` per set,
copy into the tier, `deposit_assembly_set`, `verify_assembly_set`.

Every member is fetched by the `torchcell.literature.retrieve.direct_url` retriever (the
function named in each `RetrievalRecord`) into `--refetch-dir/<assembly_set>/`, with a
`<file>.retrieval.json` sidecar holding the fetch's `RetrievalRecord`. A second run reuses
a fetched file only when its bytes still match that sidecar, so the dry run and the
deposit share one recorded fetch. Before anything reaches the tier the script checks
every NCBI member's md5 against its directory's `md5checksums.txt`, refuses a listing that
names a `_gene_ontology.gaf.gz` the set does not carry, and compares bytes and sha256 with
the digests the plan measured. A difference there is upstream drift: the run prints the
new digest and stops unless the file is named with `--accept-drift`, in which case the
manifest notes record both digests.

### Run on GilaHyper, 2026-10-07

The refetch dir was a fresh, empty directory in the session scratch; the deposit copy in
the tier is the durable one. Python ran isolated (`-I`, worktree put on `sys.path`
explicitly) because the fetched files are untrusted bytes:

```bash
WT=~/Documents/projects/torchcell.worktrees/feat/bacterial-genomes-tier
R=<session scratchpad>/genomes-refetch
python -I -c "import sys,runpy; sys.path.insert(0,'$WT'); \
  sys.argv=['provision', '--refetch-dir', '$R', '--dry-run']; \
  runpy.run_path('$WT/scripts/provision_bacterial_genomes.py', run_name='__main__')"
# then the same without --dry-run
```

- Dry run (09:55 to 09:57 UTC): 29 members and 6 `md5checksums.txt` listings fetched, all
  HTTP 200.
- **Drift: none.** All 29 members equal the plan's Verified digests in bytes and sha256.
- **md5: 26 of 26 NCBI members match** their directory's `md5checksums.txt` (8 for
  MG1655, 9 for BW25113, 9 for KT2440). The three non-NCBI files (`ECOLI-uniprot.gaf.gz`,
  `109.P_putida_KT2440.goa`, `go-basic.obo`) have no published checksum; sha256 is their
  only anchor.
- Deposit: no file re-fetched (sidecars matched), four manifests written, then
  `verify_assembly_set` re-hashed every member: 9 + 9 + 10 + 1 = 29 digests, all equal to
  the table below. Every manifest is `provenance_complete: true`.
- Tier total 71,169,015 bytes of members (10,999,761 / 10,299,467 / 17,642,002 /
  32,227,785).

Headers read from the deposited files themselves (recorded in each manifest's notes):

| file | header |
|---|---|
| `ECOLI-uniprot.gaf.gz` | `!gaf-version: 2.2`, `!generated-by: UniProt`, `!date-generated: 2026-07-28 19:40` |
| `109.P_putida_KT2440.goa` | `!gaf-version: 2.2`, `!generated-by: UniProt`, `!date-generated: 2026-07-28` |
| `go-basic.obo` | `data-version: releases/2026-07-26` |

Replicons, read from the three GCA `_assembly_report.txt` members: MG1655 `U00096.3` /
`NC_000913.3`, 4,641,652 bp; BW25113 `CP009273.1` / `NZ_CP009273.1`, 4,631,469 bp; KT2440
`AE015451.2` / `NC_002947.4`, 6,181,873 bp.

### Members, as measured

### ecoli_K12_MG1655_ASM584v2 (9 members, 10,999,761 bytes)

| member | role | bytes | sha256 | md5 vs NCBI |
|---|---|---|---|---|
| `GCA_000005845.2_ASM584v2_genomic.gbff.gz` | annotation | 3,401,246 | `50d48e5dc7c6ad18699db4819bc11540d61505cacaa57aedf28ac132f26a7d87` | `aa6aa3c65ea561201b606943bdc89f36` match |
| `GCA_000005845.2_ASM584v2_genomic.fna.gz` | sequence | 1,379,898 | `a8bf0111c936605eb3b8d73d5a5c1dbb64ef39c87553608a6752719995e9d9ba` | `7e69874199f23fd21b060dc0b2b72321` match |
| `GCA_000005845.2_ASM584v2_genomic.gff.gz` | annotation | 384,317 | `5be073e97f95efe337d1e5b69cd5af61d8cbee3450f8cb92c3ea722c8cb0af9b` | `a9636a4e6c974711f2950d31d6200f81` match |
| `GCA_000005845.2_ASM584v2_protein.faa.gz` | sequence | 901,247 | `900cb656bba2f4fde8dafc43c80c84ddd326c85ef1d10b476e0a49a104db5263` | `5dc32e1ffb79c813b79c8f356a8fc739` match |
| `GCA_000005845.2_ASM584v2_feature_table.txt.gz` | index | 190,280 | `50ad5af9f85813b68a9a96f7989b588f28eafc5ace492ecbf93213f139da015e` | `0b278507718a42f4d6ec569c02f80f1b` match |
| `GCA_000005845.2_ASM584v2_assembly_report.txt` | index | 1,207 | `b40db266b9b21654c6ba07b8102e6e7451ce41b94539d92e591cc24a46fcc8b9` | `178dd83e5751f91ff7ae70c7716cd5bb` match |
| `GCF_000005845.2_ASM584v2_genomic.gbff.gz` | annotation | 3,401,424 | `cbcc40a9859312cbcdbeb3df484ee471dfe354c5cd8f28056b48431353b28384` | `3a48563f7ebe3e89912f9280cfb7e1ec` match |
| `GCF_000005845.2_ASM584v2_genomic.gff.gz` | annotation | 387,627 | `afdf03dc1d06e423d874ee29d9e0df14f5d32baf893f4da9f93aa721eb5f495e` | `0f52ffc94af5ddf544ff89cc6f546b0c` match |
| `ECOLI-uniprot.gaf.gz` | annotation | 952,515 | `ad338c31d8114ce5579a43be4b8e3b78ab366541968cf76c3a91f82b353a9cdf` | none published |

### ecoli_K12_BW25113_ASM75055v1 (9 members, 10,299,467 bytes)

| member | role | bytes | sha256 | md5 vs NCBI |
|---|---|---|---|---|
| `GCA_000750555.1_ASM75055v1_genomic.gbff.gz` | annotation | 3,416,102 | `41a48b1a84ecf0a533bec6041c65b71894448da3612ed93e4cc7ebc300f59ea3` | `ee5b08815644cbbc72928137c8b24800` match |
| `GCA_000750555.1_ASM75055v1_genomic.fna.gz` | sequence | 1,377,238 | `bdc393dceb31717b63a7b4a87ebfc73b579ca4b014680aa0e066a5a20f9b50ae` | `3fe88314fac8a0dfd3bbd3ec1504532a` match |
| `GCA_000750555.1_ASM75055v1_genomic.gff.gz` | annotation | 385,835 | `9f79536c9b3f134d1f773349144e50a97c0b5b5f8824496a7c8f549a734187a1` | `f456f91024667d5731b0591a543ea23d` match |
| `GCA_000750555.1_ASM75055v1_protein.faa.gz` | sequence | 894,262 | `03bdd3a48e14f35f79a65b40c633b4270917a29ad1f4dd58283edde588f48253` | `9cf96157a7f634239351f7551c912420` match |
| `GCA_000750555.1_ASM75055v1_feature_table.txt.gz` | index | 200,398 | `796f9e961a2d351f8a5a9314700ae32273bd979867af0663b08d4d15c0a7d9ce` | `bfb423a73ec215fae2ae0d9b189d44ef` match |
| `GCA_000750555.1_ASM75055v1_assembly_report.txt` | index | 1,322 | `b79737157aadd821bbfb1df33a063174ff1d22ce705bd794dfa96330ef15e4f4` | `d7dfbe94d7de62c13110379d716640d8` match |
| `GCF_000750555.1_ASM75055v1_genomic.gbff.gz` | annotation | 3,428,964 | `1f28a28be37211bb43ce4bfb520f8acdcd61189de61dd180e5ac2bfc94a6b9bf` | `c6bdc659aec4a7cad60b9484d7d1f652` match |
| `GCF_000750555.1_ASM75055v1_genomic.gff.gz` | annotation | 438,196 | `b5d361ed256bf30f5e2522c54239b241cf2787b7b5a03d4ebf2c95734ee3b1bd` | `082dda2cbb0b99f2bf081a36a884b3df` match |
| `GCF_000750555.1_ASM75055v1_gene_ontology.gaf.gz` | annotation | 157,150 | `20798489747e477161a092f33e0b83f4369e70415d05f372d8d40d08d268f0bd` | `564a508f7a23f0f60ae31681e2a6e1f6` match |

### pputida_KT2440_ASM756v2 (10 members, 17,642,002 bytes)

| member | role | bytes | sha256 | md5 vs NCBI |
|---|---|---|---|---|
| `GCA_000007565.2_ASM756v2_genomic.gbff.gz` | annotation | 4,361,085 | `dbc3666fda5443db2c95040fd870585c92fbfb609ab2939821131fce40579bb0` | `e84e38fd3d7d5a2ebab1db5bf5f458c9` match |
| `GCA_000007565.2_ASM756v2_genomic.fna.gz` | sequence | 1,802,201 | `7893b5160c1ff24ab4e8f5faa2861051d455a2d8ded7e9de1f9eea4b99b66664` | `8e634e2559849e40059c0518e8b35f9d` match |
| `GCA_000007565.2_ASM756v2_genomic.gff.gz` | annotation | 391,311 | `703bff9433dfd5d4b2e9aaebdccc3555be7790efaf5dba227a590f964c4978d0` | `b2f8b0ac6f32be9b3aa4834b15057500` match |
| `GCA_000007565.2_ASM756v2_protein.faa.gz` | sequence | 1,189,638 | `914c6cc763fb5f404dbfe9dcd16c3eacec98d4a477a0bec3caf52bc58a24f0a9` | `657be6d1b352b4f73a55689b36ba4f5a` match |
| `GCA_000007565.2_ASM756v2_feature_table.txt.gz` | index | 217,058 | `cb0fe25120a1e1506b165e5b3091d4a3d66ea0f5c36a447d634ea9912dc90666` | `aaf681e975254a509cb3ba86dfd7bf9d` match |
| `GCA_000007565.2_ASM756v2_assembly_report.txt` | index | 1,143 | `8b685bb9a0965e7db6bc5444bef3306cdac8fc0cdf34d704616b265753baa9c4` | `ecad2f97b3121362c90045456a247218` match |
| `GCF_000007565.2_ASM756v2_genomic.gbff.gz` | annotation | 4,472,217 | `f607d834deae4a5f4a8a041ee16dbf6436d9fdd9cf2fd5c9562820325b8d22c0` | `30a1a7383f973189beb44748684d22ac` match |
| `GCF_000007565.2_ASM756v2_genomic.gff.gz` | annotation | 488,028 | `69e01eb2ee6fdb12db203d0965fc2c4e23d156073378969032a246e31a7914aa` | `f0d37cd3e020899062bba7b69cd024b3` match |
| `GCF_000007565.2_ASM756v2_gene_ontology.gaf.gz` | annotation | 216,610 | `d3e54d8669aaaec1ba28f29f0ecf8b61b152109cdaddf3e533d114106ffded9a` | `aeed2f6f025301da6a9f94a2448f8b76` match |
| `109.P_putida_KT2440.goa` | annotation | 4,502,711 | `575731316d9fcb98580dd7e2209a0239c909ada389e42c4052e5a8f7a1069a81` | none published |

### go_release_2026-08-05 (1 members, 32,227,785 bytes)

| member | role | bytes | sha256 | md5 vs NCBI |
|---|---|---|---|---|
| `go-basic.obo` | ontology | 32,227,785 | `b08d45b268b8c24ccb2513dbbbc7d4df9f6521c099b413f79eb31e06e0fa3bcc` | none published |

The md5 listings themselves (sha256 of the `md5checksums.txt` fetched with the members):

| directory | sha256 of `md5checksums.txt` |
|---|---|
| `GCA_000005845.2_ASM584v2` | `28d8812e38d61c60f1afa64823460648b2683a7d4069088b07f653220f3fb960` |
| `GCF_000005845.2_ASM584v2` | `433d33545422cffdb762278ecc30256c3c45e8bff9f7859f103ba33f57bc6337` |
| `GCA_000750555.1_ASM75055v1` | `07e72ac9318d4804087adbe5b7c52659205c1fc7a5aa149a0917f774d2d2a599` |
| `GCF_000750555.1_ASM75055v1` | `9a864ec5a066fd1ae7fc9a7bdaf62119d2138a4504e67c050d1748a06e214c25` |
| `GCA_000007565.2_ASM756v2` | `0045f1d827b90d46fb2c4a89897efc7793c52a9fdc29600938307ac9b7515868` |
| `GCF_000007565.2_ASM756v2` | `e423e07ec2648f9124cb187c98aa3312e8f00533c9275dc242078e6ad3097a19` |

### Every retrieval URL

```
# ecoli_K12_MG1655_ASM584v2
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/005/845/GCA_000005845.2_ASM584v2/GCA_000005845.2_ASM584v2_genomic.gbff.gz
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/005/845/GCA_000005845.2_ASM584v2/GCA_000005845.2_ASM584v2_genomic.fna.gz
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/005/845/GCA_000005845.2_ASM584v2/GCA_000005845.2_ASM584v2_genomic.gff.gz
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/005/845/GCA_000005845.2_ASM584v2/GCA_000005845.2_ASM584v2_protein.faa.gz
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/005/845/GCA_000005845.2_ASM584v2/GCA_000005845.2_ASM584v2_feature_table.txt.gz
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/005/845/GCA_000005845.2_ASM584v2/GCA_000005845.2_ASM584v2_assembly_report.txt
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/005/845/GCF_000005845.2_ASM584v2/GCF_000005845.2_ASM584v2_genomic.gbff.gz
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/005/845/GCF_000005845.2_ASM584v2/GCF_000005845.2_ASM584v2_genomic.gff.gz
https://release.geneontology.org/2026-08-05/annotations/gaf/ECOLI-uniprot.gaf.gz
# ecoli_K12_BW25113_ASM75055v1
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/750/555/GCA_000750555.1_ASM75055v1/GCA_000750555.1_ASM75055v1_genomic.gbff.gz
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/750/555/GCA_000750555.1_ASM75055v1/GCA_000750555.1_ASM75055v1_genomic.fna.gz
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/750/555/GCA_000750555.1_ASM75055v1/GCA_000750555.1_ASM75055v1_genomic.gff.gz
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/750/555/GCA_000750555.1_ASM75055v1/GCA_000750555.1_ASM75055v1_protein.faa.gz
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/750/555/GCA_000750555.1_ASM75055v1/GCA_000750555.1_ASM75055v1_feature_table.txt.gz
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/750/555/GCA_000750555.1_ASM75055v1/GCA_000750555.1_ASM75055v1_assembly_report.txt
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/750/555/GCF_000750555.1_ASM75055v1/GCF_000750555.1_ASM75055v1_genomic.gbff.gz
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/750/555/GCF_000750555.1_ASM75055v1/GCF_000750555.1_ASM75055v1_genomic.gff.gz
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/750/555/GCF_000750555.1_ASM75055v1/GCF_000750555.1_ASM75055v1_gene_ontology.gaf.gz
# pputida_KT2440_ASM756v2
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/007/565/GCA_000007565.2_ASM756v2/GCA_000007565.2_ASM756v2_genomic.gbff.gz
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/007/565/GCA_000007565.2_ASM756v2/GCA_000007565.2_ASM756v2_genomic.fna.gz
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/007/565/GCA_000007565.2_ASM756v2/GCA_000007565.2_ASM756v2_genomic.gff.gz
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/007/565/GCA_000007565.2_ASM756v2/GCA_000007565.2_ASM756v2_protein.faa.gz
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/007/565/GCA_000007565.2_ASM756v2/GCA_000007565.2_ASM756v2_feature_table.txt.gz
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/007/565/GCA_000007565.2_ASM756v2/GCA_000007565.2_ASM756v2_assembly_report.txt
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/007/565/GCF_000007565.2_ASM756v2/GCF_000007565.2_ASM756v2_genomic.gbff.gz
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/007/565/GCF_000007565.2_ASM756v2/GCF_000007565.2_ASM756v2_genomic.gff.gz
https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/007/565/GCF_000007565.2_ASM756v2/GCF_000007565.2_ASM756v2_gene_ontology.gaf.gz
https://ftp.ebi.ac.uk/pub/databases/GO/goa/proteomes/109.P_putida_KT2440.goa
# go_release_2026-08-05
https://release.geneontology.org/2026-08-05/ontology/go-basic.obo
```

### BW25113 GO (plan D9)

The BW25113 set carries only GO that is about BW25113 itself: the RefSeq GFF's inline
`Ontology_term` rows (`GCF_000750555.1_ASM75055v1_genomic.gff.gz`) and NCBI's `WP_`-keyed
GAF (`GCF_000750555.1_ASM75055v1_gene_ontology.gaf.gz`), both IEA-only per the plan.
MG1655's richer `ECOLI-uniprot.gaf.gz` is NOT copied into it: it is referenced by set id
`ecoli_K12_MG1655_ASM584v2`, because mapping it to BW25113 through the ECK synonym asserts
that each BW25113 gene has its MG1655 orthologue's annotation, which is an inference, not
an annotation of the strain. Which source a BW25113 loader reads is still open and must be
decided before the first BW25113 row's GO is consumed. The reference is recorded as text
in the BW25113 manifest's `notes` (the `GenomeManifest` model has no structured
cross-set field), and the same holds for the three strain sets' pin of
`go_release_2026-08-05`.

### Seeding another machine

The canonical tier is on GilaHyper. A machine running BW25113 or KT2440 code also needs
the GO release set, and BW25113 needs MG1655 for the referenced GAF, so seed all four:

```bash
rsync -a gilahyper:/scratch/projects/torchcell-scratch/torchcell-genomes/ecoli_K12_MG1655_ASM584v2/ $DATA_ROOT/torchcell-genomes/ecoli_K12_MG1655_ASM584v2/
rsync -a gilahyper:/scratch/projects/torchcell-scratch/torchcell-genomes/ecoli_K12_BW25113_ASM75055v1/ $DATA_ROOT/torchcell-genomes/ecoli_K12_BW25113_ASM75055v1/
rsync -a gilahyper:/scratch/projects/torchcell-scratch/torchcell-genomes/pputida_KT2440_ASM756v2/ $DATA_ROOT/torchcell-genomes/pputida_KT2440_ASM756v2/
rsync -a gilahyper:/scratch/projects/torchcell-scratch/torchcell-genomes/go_release_2026-08-05/ $DATA_ROOT/torchcell-genomes/go_release_2026-08-05/
```

then confirm the bytes on the receiving machine:

```bash
python -c "from torchcell.sequence.genome import registry as r; [print(s, len(r.verify_assembly_set(s))) for s in (r.ECOLI_K12_MG1655, r.ECOLI_K12_BW25113, r.PPUTIDA_KT2440, r.GO_RELEASE_20260805)]"
```

which prints 9, 9, 10 and 1. The weekly `scripts/backup_mirrors_to_bulk.sh` copies the
whole tier to `/bulk/torchcell-genomes/` on Sundays, so no extra backup step is needed.

## 2026.10.07 - E. coli B REL606 set added

A fifth set, `ecoli_B_REL606_ASM1798v1` (`registry.ECOLI_B_REL606`), for the Caglar 2017
row ([[torchcell.datasets.ecoli.caglar2017]]); genome class
[[torchcell.sequence.genome.ecoli.rel606]]. The nine NCBI members are the six GCA
suffixes plus the GCF GenBank file, GFF and `_gene_ontology.gaf.gz`, the same shape as
BW25113 and KT2440 without a host GAF. No locus-tag-keyed GAF exists for REL606 (no GO
Consortium E. coli B file, no EBI GOA proteome for taxon 413997, and NCBI's GAF is keyed
on `WP_` proteins), so its GO is the RefSeq GFF's inline terms, already a member.

The script gained `--set ASSEMBLY_SET` (repeatable): it provisions only the named sets,
because the four earlier sets already have manifests and a run refuses any selected set
whose manifest exists. Without `--set` every set is selected, as before.

Run on GilaHyper, 2026-10-07, into a fresh empty refetch dir in the session scratch,
Python isolated (`-I`, worktree on `sys.path`) as before:

```bash
WT=~/Documents/projects/torchcell.worktrees/feat/rel606-genome
R=<session scratchpad>/genomes-refetch-rel606
python -I -c "import sys,runpy; sys.path.insert(0,'$WT'); \
  sys.argv=['provision', '--refetch-dir', '$R', '--set', 'ecoli_B_REL606_ASM1798v1', '--dry-run']; \
  runpy.run_path('$WT/scripts/provision_bacterial_genomes.py', run_name='__main__')"
# then the same without --dry-run
```

- Dry run (15:45 UTC): 9 members and 2 `md5checksums.txt` listings fetched, all HTTP 200.
- **md5: 9 of 9 match** their directory's `md5checksums.txt`.
- **Drift: none.** All 9 members equal, in bytes and sha256, the digests the Caglar
  finding measured the same day (`REL606_TIER_ADDITION` in
  `torchcell/datasets/ecoli/caglar2017.py`, restated in the script's `PLAN_DIGESTS`). The
  two listings also equal the sha256 that finding recorded (`c7a6602a...` GCA,
  `cff986bd...` GCF).
- Deposit: no file re-fetched (sidecars matched), manifest written, then
  `verify_assembly_set` re-hashed all 9 members, every digest equal to the table below.
  `provenance_complete: true`; 9,970,344 bytes of members.

### ecoli_B_REL606_ASM1798v1 (9 members, 9,970,344 bytes)

| member | role | bytes | sha256 | md5 vs NCBI |
|---|---|---|---|---|
| `GCA_000017985.1_ASM1798v1_genomic.gbff.gz` | annotation | 3,239,604 | `aacf2559815f959c9417984ce1632228fd94caeac4b62b7910f714e310542e6b` | `9c93575508d0eb2559106185330e483b` match |
| `GCA_000017985.1_ASM1798v1_genomic.fna.gz` | sequence | 1,375,449 | `070a03fc2e2813853d5327608ee3ebcb4b0b2fe7faa239169921b3362b24adfa` | `84ac547b7fa22c6291aa519f2d1ce444` match |
| `GCA_000017985.1_ASM1798v1_genomic.gff.gz` | annotation | 270,806 | `b928f83a99ea3ec7e64137f36490c37aa4585689de1abb884ff9cbaa4e1199d5` | `673a2039153095efd66128386d2d9b80` match |
| `GCA_000017985.1_ASM1798v1_protein.faa.gz` | sequence | 889,482 | `40f1748bf2e86f5a43d7a8bb1515a0b3812f66f27f4d7fb9dc62a0c348962663` | `732ed5bf0131047db14f5c019a8286db` match |
| `GCA_000017985.1_ASM1798v1_feature_table.txt.gz` | index | 173,353 | `5cba47c018f4a5180eb1af9f06e4b9103837f894a08f05fb5f6f70e8795379ec` | `52ce70f6a9e672ea4f044474c24fc8e2` match |
| `GCA_000017985.1_ASM1798v1_assembly_report.txt` | index | 1,172 | `51968f440a6497669ad8ccf703c437d5a8055990d2c7e27194b9cc1ffeeda369` | `e89ce0ff1c31066a8639ec94e40e66a2` match |
| `GCF_000017985.1_ASM1798v1_genomic.gbff.gz` | annotation | 3,428,153 | `b90a8ab7a8f1e9e736952b6e17017a9cd6bc6567cb11b1ecdc2e7c895695a26b` | `15b4bbd969d274c99919bcd5d57d4d87` match |
| `GCF_000017985.1_ASM1798v1_genomic.gff.gz` | annotation | 433,859 | `27c302a37ac517de79999cc8438c744367e5c12ad4ac60b34f55bfd753214f25` | `9a52f090f2e985a44e5e6752018b0b23` match |
| `GCF_000017985.1_ASM1798v1_gene_ontology.gaf.gz` | annotation | 158,466 | `4cbd6f5767d0f8651346891af174eaf9fd3353c25b6916fdee1f3d6c399374b1` | `42ac1448a06841ec7d7e86aab3f916e0` match |

Replicon, from the deposited assembly report: `CP000819.1` / `NC_012967.1`, 4,629,812 bp,
organism `Escherichia coli B str. REL606 (E. coli)`, taxid 413997.

URLs: `https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/017/985/GCA_000017985.1_ASM1798v1/`
and `https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/017/985/GCF_000017985.1_ASM1798v1/`
plus the member name.

Seeding another machine adds one line to the rsync block above (the set pins
`go_release_2026-08-05` by id, so that set is needed too):

```bash
rsync -a gilahyper:/scratch/projects/torchcell-scratch/torchcell-genomes/ecoli_B_REL606_ASM1798v1/ $DATA_ROOT/torchcell-genomes/ecoli_B_REL606_ASM1798v1/
```

and `verify_assembly_set(registry.ECOLI_B_REL606)` returns 9 digests.

## 2026.10.09 - A sixth set: E. coli K-12 W3110 (ASM1024v1)

Added for row 41 of the bacterial schedule, Teteneva 2024 lake-water RB-TnSeq, whose host
is W3110 rather than the BW25113 or MG1655 the other K-12 rows sit on. Full finding:
[[torchcell.datasets.ecoli.teteneva2024]].

```bash
PYTHONPATH=$WT python scripts/provision_bacterial_genomes.py \
  --refetch-dir $R --set ecoli_K12_W3110_ASM1024v1
```

Ten members, six from `GCA_000010245.1_ASM1024v1` and four from
`GCF_000010245.2_ASM1024v1`, every md5 matched against its directory's own
`md5checksums.txt`, no drift from the digests measured the same day, and
`verify_assembly_set` returning all ten after the deposit.

Two things this set does that the other five do not:

- the **GCF `_assembly_report.txt` is a member**. The GCA report still names the 2006
  RefSeq release `GCF_000010245.1` (RefSeq-Accn `AC_000091.1`) while the current release
  is `GCF_000010245.2` (RefSeq-Accn `NC_007779.1`), so the accession pair is only
  readable off the GCF report. The accession versions differ between GCA and GCF for this
  assembly, which is the first set here where they do.
- the set is deposited but **not yet readable by `BacterialGenome`**. The GCA flat file
  carries 4,444 gene features and zero `locus_tag` qualifiers, so `read_genbank` refuses
  it by name; the GCF flat file parses at 4,531 loci. Which member this set is read
  through is an open decision, so no genome class or schema vocabulary names it yet.

Seeding another machine:

```bash
rsync -a gilahyper:/scratch/projects/torchcell-scratch/torchcell-genomes/ecoli_K12_W3110_ASM1024v1/ $DATA_ROOT/torchcell-genomes/ecoli_K12_W3110_ASM1024v1/
```

and `verify_assembly_set(registry.ECOLI_K12_W3110)` returns 10 digests.

## 2026.12.07 - A seventh set: E. coli B BL21(DE3) (ASM2266v1)

Added because the candidate gate's G2 blocked two bacterial rows on the host BL21: Fang
2021 FFA CRISPRi (host BL21(DE3)) and Jones 2015 ePathOptimize (host BL21star(DE3)). The
owner's rule is that a host needs a public genome with FASTA and GFF in the tier before its
data is admitted.

### Which BL21(DE3) assembly

NCBI Datasets (taxon 469008, 2026-12-07) lists four complete, annotated BL21(DE3)
assemblies, none flagged as reference:

| RefSeq | GenBank | name | replicon | bp | submitter | GenBank REFERENCE 1 | GCA locus tags |
|---|---|---|---|---|---|---|---|
| `GCF_000022665.1` | `GCA_000022665.2` | ASM2266v1 | `CP001509.3` / `NC_012971.2` | 4,558,953 | KRIBB | Jeong et al. 2009, J. Mol. Biol. 394:644-652, PMID 19786035 | `ECD_` |
| `GCF_000009565.1` | `GCA_000009565.2` | ASM956v1 | `AM946981.2` | 4,558,947 | Austrian Center for Biopharmaceutical Technology | Krempl et al., Unpublished | `B21_` |
| `GCF_013167015.1` | `GCA_013167015.1` | ASM1316701v1 | `CP053602.1` | 4,560,251 | New England Biolabs | Sibley and Raleigh, Unpublished | `HO396_` |
| `GCF_019754155.1` | `GCA_019754155.1` | ASM1975415v1 | `CP081489.1` | 4,498,411 | Gennova Biopharmaceuticals | Thakkar et al., Unpublished | `K5T46_` |

Deposited: **ASM2266v1**, for three measured reasons.

- It is the assembly the BL21(DE3) genome paper describes: its GenBank flat file's
  REFERENCE 1 is Jeong et al. 2009, "Genome sequences of Escherichia coli B strains REL606
  and BL21(DE3)", and its COMMENT reads "Bacteria available from F. William Studier". The
  same paper is the source of the REL606 set already in the tier.
- Fang 2021 keys its genes in this assembly's tag space: the mirrored `paper.md`
  (`fangGenomescaleTargetIdentification2021`, sha256 `e860db56...`, equal to its manifest)
  reads "2854 represents the gene numbered ECD\_02854 in BL21(DE3)" and "1466 represents
  the gene numbered ECD\_01466 in BL21(DE3)". Both `ECD_02854` and `ECD_01466` are
  `locus_tag` values in the deposited GCA flat file. The other three assemblies carry
  `B21_`, `HO396_` and `K5T46_` tags.
- Mutalik 2020 maps its BL21 Dub-seq library "to E. coli BL21-DE3 genome sequence [88]",
  and its reference 88 is Jeong et al. 2009 (mirrored `paper.md`, line 449).

The choice is the owner's to confirm; the other three are listed in the set's manifest notes
and are not deposited.

### Run

Run on GilaHyper, 2026-12-07, into a fresh empty refetch dir, Python isolated (`-I`,
worktree on `sys.path`):

```bash
WT=~/Documents/projects/torchcell.worktrees/feat/genome-ecoli-bl21de3
python -I -c "import sys,runpy; sys.path.insert(0,'$WT'); \
  sys.argv=['provision', '--refetch-dir', '/tmp/bl21de3_refetch', \
  '--data-root', '/scratch/projects/torchcell-scratch', \
  '--set', 'ecoli_B_BL21-DE3_ASM2266v1', '--dry-run']; \
  runpy.run_path('$WT/scripts/provision_bacterial_genomes.py', run_name='__main__')"
# then the same without --dry-run
```

- The digests in `PLAN_DIGESTS` were measured the same day on a separate fetch; the dry
  run re-fetched 9 members and 2 `md5checksums.txt` listings (all HTTP 200).
- **md5: 9 of 9 match** their directory's `md5checksums.txt` (GCA listing sha256
  `17784e78...`, GCF listing sha256 `2fb89d1a...`).
- **Drift: none.** All 9 members equal the measured bytes and sha256.
- Deposit: manifest written, `verify_assembly_set` re-hashed all 9 members, every digest
  equal to the table below. `provenance_complete: true`; 9,941,920 bytes of members.

The members are the same shape as REL606: six GCA suffixes plus the GCF GenBank file, GFF
and `_gene_ontology.gaf.gz`. The GCA and GCF `_assembly_report.txt` files are
byte-identical (both sha256 `fc305cf9...`, both naming `CP001509.3` = `NC_012971.2`), so
unlike W3110 the GCF report is not a member.

### ecoli_B_BL21-DE3_ASM2266v1 (9 members, 9,941,920 bytes)

| member | role | bytes | sha256 | md5 vs NCBI |
|---|---|---|---|---|
| `GCA_000022665.2_ASM2266v1_genomic.gbff.gz` | annotation | 3,233,358 | `88c19144417f52e7ae0fa44ab293c888ef5a6b9bb94020c464334544dc3127e1` | `5181c375f8ba83d542b8d8e9f8e9bb4c` match |
| `GCA_000022665.2_ASM2266v1_genomic.fna.gz` | sequence | 1,354,563 | `7033cf3db794f591941eba314e3b52e88197f73800a2890140c2a323eb0b04d0` | `678c285ac5cee1306a394230850e7b27` match |
| `GCA_000022665.2_ASM2266v1_genomic.gff.gz` | annotation | 298,946 | `3c78335b7554ba73964c0c8361c310963544467dd71e3284d427565435bbe0e2` | `e44ed5352cb3728cd6df7497db57a652` match |
| `GCA_000022665.2_ASM2266v1_protein.faa.gz` | sequence | 896,883 | `463dfa6f7899bb4309eaa718dca10f2cd2f3f9cc55c1f8d4feeee506ad5d9dfd` | `ea8c7ecaa49a0e39c368b1bcd3dd3326` match |
| `GCA_000022665.2_ASM2266v1_feature_table.txt.gz` | index | 195,625 | `d65d20d78b92512c1de5f71bf3778f72448481413b1f706c8e05d6762caec929` | `6f6ea28bab344dba0eb8514bb6a566aa` match |
| `GCA_000022665.2_ASM2266v1_assembly_report.txt` | index | 1,193 | `fc305cf924d083fc7a6687ffe4333c0f8946d5813f4490b4eb16d2d31a38f051` | `96f4ef088c30bbea5d400880a332eda0` match |
| `GCF_000022665.1_ASM2266v1_genomic.gbff.gz` | annotation | 3,376,964 | `e4e7329a8f1dfca4c13387363aacf146bbb2fca9f186d627ec9b5449a11e1264` | `8f5c786e60f327b2c1c2d393121dfeb8` match |
| `GCF_000022665.1_ASM2266v1_genomic.gff.gz` | annotation | 429,040 | `5aa6ae370caedc3f970a81e7c1089a5b59cc58dc9982dcc7dc5b31e9b1f70733` | `c82adc4b15a45e6495861aafb1c275a4` match |
| `GCF_000022665.1_ASM2266v1_gene_ontology.gaf.gz` | annotation | 155,348 | `462ab5ee6de688fc4fafa4442e9e6070091e862a91ca6df7ed3b854f00048bd0` | `e42a772759e439dd5fce977e32d1c8d4` match |

Measured on the deposited bytes: one replicon, `CP001509.3`, 4,558,953 bp. The GCA flat
file has 4,439 gene features and 4,439 distinct `locus_tag` values (`ECD_NNNNN`, plus
`ECD_t`, `ECD_r` and `ECD_n` RNA tags) and annotates a "T7 DNA-directed RNA polymerase"
CDS. The GCF flat file retags to `ECD_RS` with the `ECD_` tag as `old_locus_tag`; the GCF
GFF has 2,302 rows with an inline `Ontology_term`; NCBI's GAF has 5,140 rows, every one
keyed on a `WP_` protein. Whether an EBI GOA proteome file covers taxon 469008 was NOT
checked (`ftp.ebi.ac.uk` refused the connection on 2026-12-07).

**Deposited, not yet readable.** No genome class reads the set and the schema's
`BacterialAssemblySet` does not name it, so G2 on a BL21(DE3) host now reads
`resolvable_not_ingestible` (blocked on ingest) instead of `absent_provisionable`. A
genome class (the REL606 pattern, `ECD_` tags GenBank-first) plus the schema vocabulary
change is the next step and belongs to the first loader that writes records against it.

Seeding another machine (the set pins `go_release_2026-08-05` by id, so that set is
needed too):

```bash
rsync -a gilahyper:/scratch/projects/torchcell-scratch/torchcell-genomes/ecoli_B_BL21-DE3_ASM2266v1/ $DATA_ROOT/torchcell-genomes/ecoli_B_BL21-DE3_ASM2266v1/
```

and `verify_assembly_set(registry.ECOLI_B_BL21_DE3)` returns 9 digests.

## 2026.12.10 - DH10B deposited

New set `ecoli_K12_DH10B_ASM1942v1`: GCA_000019425.1 (flat file, FASTA, GFF, proteins, feature table, assembly report) and GCF_000019425.1 (flat file, GFF, GAF), nine members. The GCA and GCF assembly reports are byte-identical, so the report is deposited once. The plan digests were measured first by a separate fetch on 2026-12-10, then the script re-fetched: every member MATCH against NCBI md5 and SAME against the pinned digest; deposited and verified. `provision.readback` on the set counts both GFFs (GCA 4,283 + GCF 4,383 gene rows = 8,666), one sequence, 4,686,137 bp.
