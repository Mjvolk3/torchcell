# Stage: host

The host gate (G2) of this candidate's verdict did not pass:

`{host_g2}`

Establish, for each strain name below, the reference strain it is and the edits
that separate it from that reference, each with a verbatim quote. You decide
nothing by inference: the pipeline's code re-reads every quote in the mirror file
you name, and a resolution it cannot verify is recorded as `undetermined`.

Names to resolve:

{host_names}

The host table for this organism (a reference strain and its assembly set; a name
already placed on a reference):

{host_references}

1. Read the paper and its SI text in `{mirror_dir}` in full for each name: the
   strain table, the Methods sentence that introduces the strain, and the
   reference list entry the paper cites for it. A cited paper may itself be in the
   mirror under its own citation key (`ls` the mirror's parent folder and search by
   author and year); read it there when it is.
2. For each name return one entry of `host_resolutions`:
   - `written_name`: the name exactly as the paper writes it, and only the name:
     `FY4`, never `FY derivative strains` or `the parental strain`. The pipeline
     rejects a phrase, and rejects a name that no quote you return writes. A paper
     that names no strain gets no entry at all: return an empty `host_resolutions`
     and say so in `summary`; never put a placeholder in `written_name`.
   - `reference`: the reference strain, named as the table above names it when it
     is listed there. A natural isolate, or a parent strain known by its own name,
     is its own reference (`reference` equal to `written_name`). A constructed lab
     strain is the strain a quoted source says it was built in or is isogenic to.
     A spore, a segregant or a marked derivative of a named strain is that strain
     plus edits: its `reference` is the strain it came from, so that the two count
     as one host.
   - `species`: the species the source states for the strain, as a full binomial
     (`Saccharomyces paradoxus`), only when it is not this candidate's organism; a
     quote that names the strain must state it. The genome is looked up under it.
   - `same_strain`: true only when the name is the reference strain itself under
     another name (a catalog number, a synonym).
   - `edits`: each edit on the reference the source states, copied verbatim from a
     quote: an allele, a marker, an integrated cassette.
   - `quotes`: the passages that state it. Each is `citation_key` (the mirror
     folder), `file` (relative to that folder, such as `paper.md` or `si/si1.md`),
     `quote` (one passage copied character for character, at least 20 characters)
     and `location` (section, table or line). Between them the quotes must contain
     the written name and the reference's name, and every edit.
   - `outcome`: `resolved_to_existing_set` when the reference has an assembly set
     in the table; `resolved_needs_genome` when the reference is known and the
     table lists no assembly set for it (the pipeline then looks its genome up by
     name in public sources and deposits an annotated one); `undetermined`
     otherwise.
3. `undetermined` is the answer whenever no source you could read in the mirror
   states the background. A genotype is not a statement of background; the
   reference a paper maps reads to is not one; a background that is merely the
   only candidate left is not one. A statement you found on the web and not in the
   mirror is not verifiable by the pipeline: return `undetermined` and put the
   source, its URL and the sentence in `settling_source`, so a person can add it
   to the mirror. In `settling_source` always name exactly what would settle the
   name: the cited strain paper with its DOI, a catalog page, or the authors.
4. Do not edit any file, do not run the gate, and do not write a host token: the
   pipeline writes the rows, deposits genomes and re-evaluates the gate from what
   you return.

Return `done` once every name has its entry, whatever the outcomes are; the
pipeline decides from the entries whether the candidate goes on. Return `blocked`
only when you could not read the mirror at all. In `summary`, say for each name
what you found and where.
