---
id: a6mtyo5ybljxw5ua7n6n06v
title: Provision
desc: ''
updated: 1796792418498
created: 1796792418498
---


## 2026.12.08 - Deposit by data row

`scripts/provision_yeast_genomes.py` and `scripts/provision_bacterial_genomes.py` each hold their strains as Python. `provision.py` is their fetch, check, manifest and deposit steps with the strain taken out: a `NcbiAssemblySource` or an `AuthorSiteSource` says where one strain's files come from and `provision` does the rest. The two scripts are left as they are; they are unlanded (#1598, #1587) and nothing here needs them changed.

| Step | Function | Stops when |
|---|---|---|
| fetch | `fetch` | a staged file no longer matches its `.retrieval.json` sidecar |
| check (NCBI) | `build_ncbi_manifest` | a member's md5 differs from the directory's `md5checksums.txt`, or the FASTA or GFF is not listed |
| check (author site) | `build_author_site_manifest` | a member's sha256 differs from its pin |
| deposit | `deposit` | a file already exists in the set directory |
| read back | `readback` | never; it counts sequences and GFF `gene` rows |

The genome FASTA and the GFF3 are required. The GenBank flat file, the proteins and the assembly report are deposited when the directory lists them.

A set the pipeline deposits gets a `GenomeSourceRow` at `database/genome_sources/<assembly_set>.json`: the source, the read-back counts, the lookup that named it, the date and the dataset. `gates.merge_host_rows` reads these rows to point the strain's host token at the set, and `gates.ANNOTATED_ASSEMBLY_SETS` includes a row's set when its read-back holds a sequence and at least one gene row.

`deposited_set` recognizes a set already in the tier by where its manifest says it came from (`source_url` and strain), never by its name.

The scan reads three keys of each manifest as JSON and does not validate the whole file. The tier is shared by every checkout, and on 2026-12-08 it gained fourteen sets whose manifests carry a `derived_annotations` field this tree's `GenomeManifest` does not know (the derived-annotation deposits of another branch). A scan that validated every manifest stopped on those sets while looking for YJM789.

## 2026.12.11 - deposited_set compares the strain across separators

`deposited_set` compares the manifest's strain with `separator_key` (spaces, hyphens, underscores and dots removed), so NCBI's `L_1374` finds the set deposited as `L1374`. The source URL still decides which assembly it is.
