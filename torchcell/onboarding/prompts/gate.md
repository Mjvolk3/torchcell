# Stage: gate

Decide whether this dataset is admissible, and commit the verdict.

1. Read the paper and every SI text in `{mirror_dir}` in full. Establish what the
   release contains: which files, which tables, how many records, which phenotype,
   which strains and conditions, and where the per-record values live.
   Host strains: when a file `$DATA_ROOT/torchcell-onboarding/host_evidence_*.md`
   has a section for this dataset, read it. It holds the strain names with
   verbatim quotes and says whether a fix to the candidate row's host names is
   enough. Make a row fix it lists as needing no ruling, with its quote; never add
   or change an entry of `HOSTS` in `torchcell/candidates/gates.py`, which the
   owner rules on. A host with no public genome is a refusal, and a host with a
   FASTA but no GFF is `needs-annotation`; neither is worked around.
2. Run `python -m torchcell.candidates schema` to see the verdict shape, and
   `python -m torchcell.candidates gate --help` for the gate inputs.
   When the row's text does not name every host strain, do not stop at "the row
   names 0 hosts" and do not edit the candidate table. State the hosts with
   `--host "<name>"` (repeat the flag), each backed by a quote in `summary`.
   What a host is: the strain whose genome is the material, not every strain
   identifier in the paper.
   - A natural isolate, or a parent of a cross, is passed under its own full
     name as the paper prints it (`YJM975`, `RM11-1a`, never an abbreviation the
     paper defines such as `BY` or `RM`). For a panel pass every isolate, read
     from the SI table, not typed from memory.
   - A lab strain built in a background the paper STATES is passed as that
     background, once: "YPW1139 was derived from S288c" gives `--host S288C`,
     "in the BY4741 background" gives `--host BY4741`. Its engineered changes are
     perturbations, recorded by the loader, not a different host. Quote the
     sentence that states the background.
   - A lab strain whose background the paper does not state (it gives only an
     identifier, a genotype, or a citation to another paper) is passed under its
     own identifier. Do not infer the background from a genotype or from the
     cited paper; the gate will block and the owner rules. Say in the blocker
     which sentence gives the identifier and what the cited source is.
   The gate resolves each name through the host tokens (ignoring case) and then
   by exact isolate name against Peter 2018 Table S1; a name it cannot place
   blocks the row and is listed.
3. Run the gate for this row and write the verdict:
   `python -m torchcell.candidates gate --table yeast --row "{row_name}" --write`
   adding `--host`, `--citation-key`, `--phenotype-class`, `--compound`, `--proposed-class`
   and `--issue` as the gates require. Open a GitHub issue for each gap the gate
   asks an issue for. Run it in this session even when a verdict is already
   committed (a reopened stage, a resumed run): the check refuses a verdict made
   before the latest gate change on `origin/main` or before the stage was
   reopened, and a session that returns `blocked` must have written one too.
4. If the release needs an inventory (gate G3), write it as a committed script
   under `experiments/database/scripts/` and run it.
5. Commit `database/candidates/{citation_key}.json` and anything else you wrote.

A refusal at one gate does not end the inventory. The gate command evaluates
every gate and the pipeline copies each one that is not `pass` or `gap` from your
verdict to the tracking issue, so your blockers add what the gates cannot see.
Whatever the host check (G2) or any other gate says, finish step 1 before you return: list the files of every
public deposit the paper names (GEO, SRA, PRIDE, Zenodo, Dryad, figshare, the
publisher's supplement), say which of them hold the per-record values, and count
the records. A file that only a browser can fetch is named with its URL and the
mirror folder it belongs in. The owner clears blockers one at a time, so a second
blocker found only after the first is cleared costs a whole extra round.

The header's "Supplementary files" line says what the mirror stage fetched. When
it says a supplement needs a manual download, that alone does not block the gate:
inventory the release from the paper and the public deposits. Return `blocked`
with `needs-manual-download` only when the per-record values, or a value the gate
needs, live in that supplement; name its URL and the mirror folder in the blocker.

A file that exists as an Internet Archive capture of a URL the paper or its SI
names (the evidence sweep marks such a URL "dead, archived") is NOT a manual
download: the raw stage fetches it by script, sha256-pinned, with
`python -m torchcell.literature.wayback fetch`. Do not block on it. Check that
the capture really holds the file (`python -m torchcell.literature.wayback
lookup <url>` lists captures; the file itself, not only the page that links to
it), name the URL and capture in `summary` for the raw stage, and let the
verdict stand with G3 unmeasured. Block with `needs-manual-download` only for a
file that no script can reach: a login, a CAPTCHA or proof-of-work page, or a
source with no capture.

The "Evidence sweep" section at the end of this prompt is what code found in the
mirror, the deposits and YeastPhenome before you started. A `blocked` result
tagged `no-per-record-data` names every lead it lists by id (`EV1`, ...) in a
blocker, with why that lead holds no per-record values.

Return `done` when the verdict is committed and its outcome is admissible or
admissible with gaps. Return `blocked` when the verdict is refused or blocked,
with one `blockers` entry and one tag for EVERY gate that fails and every file
that is missing, not only the first. In `summary`, state the record count you
expect and the phenotype class; fill `records_released` whenever the files let
you count, including when you return `blocked`.
