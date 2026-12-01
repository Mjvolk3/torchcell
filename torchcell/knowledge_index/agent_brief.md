# Dataset knowledge index

A local hybrid (dense + BM25) search over how earlier datasets were handled: every
loader under `torchcell/datasets/`, the dataset notes, the candidate verdicts, the
raw-mirror manifests (how each file was actually fetched: GEO, PMC, Zenodo, Springer
ESM, Elsevier, eLife, GitHub, manual browser deposits), the retrieval scripts and the
database policy. Query it before solving a step an earlier dataset already solved:
fetching from a repository, pinning a supplement, a download that is blocked,
choosing a phenotype class, shaping records. From the worktree root (CPU, about 10 s):

    bash scripts/knowledge_index.sh search "GEO series supplementary tar fetched and pinned by sha256" --kind raw_manifest -k 5
    bash scripts/knowledge_index.sh search "pooled CRISPRi guide-level log2 fold change phenotype class" --kind loader
    bash scripts/knowledge_index.sh search "supplement returns 403, manual browser deposit" --source other

Filters: `--kind loader|note|verdict|raw_manifest|retrieval_script|policy`,
`--source geo|pmc|zenodo|springer_esm|elsevier|elife|github|pride|other`,
`--organism scerevisiae|ecoli|pputida`, `--key <citation key>`, `--phenotype <Class>`,
`--all-chunks` (by default only the best chunk per file is shown). Each hit prints
`path:lines`, its section and the line that best matches the query.

A hit is a pointer, not a source. Read the cited file at those lines before copying a
pattern, and never copy a quote, sha256, count or URL from the excerpt; take it from
the file or the mirror. The index is built from `main` and can lag; the file wins.
