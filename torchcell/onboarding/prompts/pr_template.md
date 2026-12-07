## Dataset

Two to four sentences: what was measured, in which strains and conditions, with
which technology, and what one record is. Cite the paper (first author, year,
journal, DOI).

| Store (dataset class) | Records | One record is | Values per record | Phenotype class |
|---|---|---|---|---|

## Record accounting

| Store | Released (counted from files) | Stored | Difference | Reason for each difference |
|---|---|---|---|---|

State where the released count was counted (file, sheet, command). A difference
of 0 is stated as 0.

## What the data looks like

Paste the output of `scripts/onboarding_data_card.py` for every store, unedited.
It carries the record fields, perturbation types, phenotype value summaries,
typed gaps and one abridged record.

## Shape in the ontology

Which experiment, genotype, perturbation, environment and phenotype classes the
records use, as a short tree or list, and why this phenotype class and not its
neighbors.

## Ontology and schema changes

`None` when no class, field or enum member was added or changed. Otherwise one
row per change:

| Change | Kind (new leaf / sibling / field / enum member) | Why no served class fits | Schema-change record | Served datasets that rebuild |
|---|---|---|---|---|

Then the schema grounding: the decision per added symbol with its difference-table
summary and the path of the grounding record under `database/schema_grounding/`, as
the pipeline prints them after this template, pasted unedited.

## Similar datasets

The two or three served or in-progress datasets closest to this one (same
technology, same phenotype class, or same strain panel), what is shared and what
differs, and any overlap of records with served data that the gate measured.

## Difficulties and how they were resolved

One bullet per real problem met while adding the dataset (retrieval, file
layout, identifiers, units, replicate structure, missing metadata, OCR), each
with what was done. Include anything left unresolved.

## Unusual properties

Anything a later user would not expect: a transformed released value, a
non-standard reference, held-out rows, a strain background with no genome, a
value read from a figure. Cite the paper's sentence or the file for each.
`None` when there is nothing.

## Verification

L0 to L4 result per store, tests run and their counts, diff coverage, and the
tracking issue number.
