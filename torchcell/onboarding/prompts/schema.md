# Stage: schema

This branch adds symbols to `torchcell/datamodels/schema.py`. Before any of them is
accepted, each is grounded against the whole schema. You are the reviewer; you did
not write the loader. The owner's instruction, 2026-12-07: "Served class changes can
go through, but you need to build up more grounding for them. We need to basically go
back over the entire schema to make sure we're not duplicating efforts. And if it
looks like we're duplicating, we then need to drill down to be able to compute
differences. Whether or not the duplication or differentiation is necessary or whether
an expansion of the existing class is necessary. The growth process of the ontology is
extremely sensitive, and we should use the best model for such a task."

Change no file and commit nothing: code writes the grounding record from your
result. This is a review of the schema, not of the loader.

The principles a placement is judged by, quoted from `notes/database.constitution.md`
(ranked; a lower number wins a conflict):

> 1. **Ontologize the experiment, not the organism.** The record is a typed `genotype x environment -> phenotype` with perturbations and provenance, and structure grows from what real papers report. A class exists because it names a different physical thing or a different physical measurement, never because of which host the data came from or who wrote the loader. Owner, 2026-10-15: "like why a bacterial experiment! it seems this is unnecessary distinction. we can run many same fitness experiments on both yeast and bacteria." A `BacterialFitnessExperiment` that differs from `FitnessExperiment` by a tag string is a violation of this principle, whatever it costs to retire.

> 5. **Strictly typed: one fact, one field, one closed vocabulary.** A property of a record (which host, resolved versus released, which assembly, which replicon class) is a typed field with a closed vocabulary, never a choice of class, never a free string, never `Any`. Two classes that assert the same fact are a defect; so is one enum that carries two facts (a `released` member on a host namespace would say "unresolved" and erase the host in the same value). Pydantic `ModelStrict` is the floor; the vocabulary is measured from the stored records, not assumed.

> 8. **Correctness decides a change; cost never does.** A served class is presumed correct until a more correct shape is shown, and then the change is made whatever it moves. Owner, 2026-10-15: "we care most about correctness and are willing right now to do full rebuilds if we identify even small semantically prudent change in onto." Additive-first is the usual route because an additive change is usually the correct one, not because it is cheaper; "moves 0 of 36 served closures instead of 36 of 36" is never a reason, and the 13 experiment pairs are what that reason produced. Convenience for a new source is never a reason either.

> 9. **Place by the physical measurement, using the DAG.** Same technology and same released quantity share a leaf and diverge in the experiment class above it; same parent with divergent specifics is a sibling leaf; a different technology is its own leaf with an explicit converter. A field is never reused with a different meaning.

Below this prompt, code has computed, for every added symbol, its nearest neighbors
in the main schema and among the symbols other open pull requests add, with a
measured similarity and a difference table per neighbor. Every row has an id. Other
open dataset pull requests' schema changes (symbol, kinds, pull request):

{open_schema_changes}

1. Read the branch's definition of every added symbol in
   `{worktree}/torchcell/datamodels/schema.py`, with its docstring and validators.
2. Read the full definition of EVERY listed neighbor in the same file (`grep -n
   "^class <Name>"`, then `sed -n`), not only its table. A neighbor marked with a
   pull request number is not in this file: its difference table is what you have.
3. Look beyond the shortlist. The tables rank by measured overlap and can miss a
   class that states the same fact under other names. List the classes of the
   family (`grep -n "^class .*(<Root>" torchcell/datamodels/schema.py`), search the
   whole file for the quantity, the unit and the technology the new symbol names,
   and read every class you judge relevant. Name the ones you read in `also_read`.
4. For a member added to a vocabulary, read the vocabulary's docstring and every
   place the schema branches on its members, and check whether a class already
   states the same fact.
5. Decide, for EACH added symbol, exactly one of:
   - `reuse_existing`: the addition duplicates an existing class, field or member.
     Name it in `target`.
   - `expand_existing`: an additive change to an existing class replaces the new
     symbol. Name the class in `target` and the exact change in `change` (field
     name, annotation, default; optional by construction or a typed gap, never a
     weakened required field).
   - `new_justified`: a separate symbol is necessary. State the physical-measurement
     or semantic difference in one or two sentences in `justification`, and list in
     `difference_rows` the ids of the rows it rests on, copied exactly from the
     tables. Only rows of category only_new, only_neighbor, different, bases or
     validators count, and only rows of that symbol's own tables.
   - `needs_owner`: the change is not additive (a removal, a rename, a loosened
     required field, a changed field meaning; "Other changes" below lists what code
     found), or the choice is a real judgment call. State the question in one
     sentence in `justification`.
   `target` is a symbol of the main schema, or a listed neighbor from an open pull
   request, named as the tables name it (`Owner.name` for a field or a member).
   A class that only follows from another added symbol (the experiment and
   reference classes of a new phenotype leaf, a vocabulary only that leaf uses)
   takes the decision of the symbol it follows, with its own rows cited.

Convenience for this source is never a reason for a new symbol, and the cost of a
rebuild is never a reason against the correct shape (principle 8). Same technology
and same released quantity share a leaf (principle 9): when the rows that differ are
names and docstrings and not the measurement, the answer is `reuse_existing` or
`expand_existing`.

Return `done` with `schema_decisions` holding one decision per added symbol, each
`symbol` spelled as its table heading spells it, and in `summary` the decisions in
one line each. The served impact stated below is computed by code; say in `summary`
if what you read contradicts it. Return `blocked` only when the review itself cannot
be done; a `needs_owner` decision is returned as `done` and the pipeline blocks the
candidate with your question.
