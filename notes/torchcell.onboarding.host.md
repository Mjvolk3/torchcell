---
id: lenqabrviq7ks9ykzpbxxpt
title: Host
desc: ''
updated: 1796792443881
created: 1796792443881
---


## 2026.12.08 - Host resolution as a pipeline stage

Owner, 2026-12-08: "the genome collection and strain processing needs to be part of the pipeline." And: "for genomes we should be able to fetch source by name. for strains we should be able to do the aliasing thing if needed then proof of equivalence by construction."

Before this, a candidate whose host gate (G2) did not pass stopped at the gate and a person was handed the question. `host.py` is the code of a new stage, `host`, that answers it. The stage is defined in [[torchcell.onboarding.stages]] and sits between `gate` and `raw`.

### Two sub-steps, one typed result each

| Sub-step | Function | Input | Result | Stops with |
|---|---|---|---|---|
| STRAIN | `decide` | one `StrainResolution` from the stage's session | `HostResolution` | `undetermined` and the source that would settle it |
| GENOME | `genome_step` | a reference strain with no assembly set | `GenomeResolution` | `fasta_only`, `none`, `several_annotated` |

The session only reads and quotes. Code decides:

- A quote must be in the mirror file it names. `locate` matches it up to whitespace and stores the file's own passage, so the stored quote is a substring of the bytes the `SourcedValue` pins by sha256.
- The verified quotes must between them contain the written name and the reference's name (or a spelling the reference's host token matches). A reference no quote names was reached by elimination, and that is `undetermined`.
- Every edit must sit in a verified quote.
- A name the host table already places on another reference is not placed again.
- A name in `gates.OWNER_HELD_HOSTS` is not resolved and its genome is not looked up (`SK1` on 2026-12-08; none since #1603).

A claim that fails any check is `undetermined` with one problem per defect, whatever the session called it. The stage's audit sends such a claim back to the session once (`CheckResult.ask_session`) before it stands.

### What the stage writes

`resolve` writes into the candidate's worktree and makes one commit on its branch:

| File | Record | Purpose |
|---|---|---|
| `database/host_tokens/<organism>/<name>.json` | `HostRow` | a resolved name, loaded into `gates.HOSTS` ([[torchcell.candidates.host_table]]) |
| `database/genome_sources/<assembly_set>.json` | `GenomeSourceRow` | a deposited or adopted set ([[torchcell.sequence.genome.provision]]) |
| `database/candidates/<citation_key>.json` | `CandidateVerdict` | G2 re-evaluated by `python -m torchcell.candidates rehost` |
| `database/host_resolutions/<citation_key>.json` | `HostStageRecord` | the stage's whole output, undetermined names included |

`HostStageRecord.aliases()` lists every written name beside its reference and edits as `StrainAlias(name, citation_key, reference, edits)`. That is the input of the strain-identity work: equivalence of two names is proved there by construction, from the typed edits, and never asserted here.

### What is not automatic

- A newly deposited set has no genome class, so G2 moves from `blocked:provision` to `blocked:ingest` and the stage reports that line. Binding a class to a deposited set is still written by hand ([[torchcell.sequence.genome.scerevisiae.ncbi]]).
- A quote that exists only on a web page (a catalog entry, an abstract) cannot be verified against the mirror. The session returns `undetermined` with the URL and the sentence in `settling_source`; a person adds the source to the mirror and runs `python -m torchcell.onboarding host --slug <slug>` again.
- Several annotated assemblies for one strain name are listed and none is chosen.

### Where derived annotations plug in

A `fasta_only` lookup stops with `needs-annotation`. When the tier already holds the sequence of one of the FASTA-only assemblies (recognized by its manifest's `source_url` and strain), `GenomeResolution.sequence_sets` names the set and the blocker line says so. That is the handoff to the derived-annotation work, which deposits such sets with a lifted GFF marked as not released by the source. This stage does not decide whether a derived annotation satisfies the host gate; it names the set and stops.

### Run on real rows

The stage was run on seven gate-blocked rows on 2026-12-08, in throwaway worktrees: [[experiments.database.scripts.host_stage_proof]]. Four rows needed no session, three sessions cost 0.9192 USD, and no row reached `resolved_to_existing_set` through a session's quote, because each paper states its strain's background only by citing a paper the mirror does not hold.
