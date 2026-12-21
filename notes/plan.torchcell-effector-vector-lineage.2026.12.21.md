---
id: yyg9ct0o612wd86idft2tjj
title: Effector Vector Lineage
desc: 'Typed plasmid-version lineage for CrisprConstruct, judged against the database constitution'
updated: 1797833961853
created: 1797833961853
---

## 2026.12.21 - A typed vector lineage, and what it needs that we do not have

The occasion is Carruthers 2025, where the dCas9 vector was repaired between DBTL2 and
DBTL3 and 51 arrays were re-measured in the repaired vector. [[torchcell.datasets.pputida.carruthers2025]]
holds the measurements and the evidence; this note is the schema proposal and its
judgment against [[database.constitution]]. Nothing here is implemented.

### What a record cannot say today

PR #1685 adds `CrisprConstruct.effector_vector_name` and `effector_vector_accession`,
two optional strings. They answer "which backbone was this guide built in", which is what
makes the authors' own training split reproducible. They cannot answer three further
questions a consumer asks of the same material:

1. **Are these two versions of one construct, or two unrelated plasmids?** `pIY989` and
   `DBTL3-6_Vector` are two string values with nothing between them. That the second is
   the first with linker L1 replaced by L7 lives in the loader docstring, which is prose,
   not a field. Principle 5 is explicit that a fact of a record is a typed field.
2. **What is the sequence of either one?** Neither carries a pointer to bytes. The
   plasmid present in the cell is part of the material (principle 4) and today it is a
   name.
3. **What exactly changed?** "L1 replaced by L7" is sourced (Supplementary Figure 5
   caption) and is the one statement that reconciles a main text saying the repair
   eliminated a linker with a released name that gains a part. Nothing on the record
   carries it.

The third question is the one that generalizes. Carruthers is the first dataset where the
effector plasmid changes mid-campaign; it will not be the last, and two strings do not
carry a lineage.

### The proposal

One typed object for the vector, one for each edit between versions, and the lineage
stored on the successor pointing back.

```python
class VectorEditKind(StrEnum):
    part_replacement = "part_replacement"


class SequencePart(ModelStrict, ProvenanceGapMixin):
    name: str                                   # the released part token, verbatim
    sequence_ref: ArtifactRef | None = None     # sha256-pinned bytes, when we hold them
    so_term: SOTerm | None = None


class VectorEdit(ModelStrict):
    kind: VectorEditKind
    removed_part: SequencePart | None = None
    added_part: SequencePart | None = None


class EffectorVector(ModelStrict, ProvenanceGapMixin):
    name: str                                   # Supplementary Table 4's cell, verbatim
    accession: str | None = None                # what the record stores
    released_accession: str | None = None       # the source's cell, when they differ
    sequence_ref: ArtifactRef | None = None
    derived_from_name: str | None = None
    derived_from_accession: str | None = None
    edits: list[VectorEdit] = Field(default_factory=list)
```

`CrisprConstruct` then carries `effector_vector: EffectorVector | None`, and
`effector_vector_name` / `effector_vector_accession` retire into it.

Four design choices worth stating, because each is a place a weaker shape was available:

- **The lineage is stored on the successor, pointing back.** The predecessor is complete
  without it, and a third version adds a record rather than editing an existing one. A
  forward `succeeded_by` pointer would have to be rewritten when it appears.
- **`edits` is a list, not a single edit.** One repair happened to be one part
  substitution. A second repair that changes two parts is then a longer list rather than a
  schema change.
- **`VectorEditKind` opens with exactly one member.** Principle 5 wants the vocabulary
  measured from the stored records, and `part_replacement` is the only kind any record
  demonstrates. Insertion, deletion and point mutation are added the day a record needs
  them, which is additive.
- **No quote lives on the record.** The sourcing stays in the loader's `SourcedValue`
  layer, as `effector_vector_name`'s does. A `statement: str` field on the record would be
  a free string carrying a fact that already has a home.

### Judged against the constitution, in rank order

1. **Experiment, not organism.** No class here names a host, an author or a cycle. The
   DBTL cycle is not a field on anything; which vector a culture carries is a property of
   its material, and the cycle boundary stays derivable from the records rather than
   asserted. Passes.
2. **The data is the data.** No record is dropped, refused, remapped or collapsed. The
   experiment stays statable without the sequence: the vector is identified material, a
   registry accession plus a released part string, so these records are not the
   Hoepfner case of an unidentifiable agent. The missing sequence is an attribute of an
   identified thing, which is principle 7's route, not principle 2's holdout. Passes.
3. **Pinned bytes.** `sequence_ref` is an `ArtifactRef`, so a sequence enters as pinned
   bytes in the artifact tier or does not enter. Every deposited file needs its own
   retrieval record. Passes by construction, and the registry's access terms need reading
   before any deposit (open question 3).
4. **Sequence-level material.** This is the principle the proposal exists to serve and
   also the one it cannot yet satisfy. A plasmid present in the cell should be a contig
   with coordinates. With no map for either vector, every `sequence_ref` is `None` and
   every vector carries a typed gap. The proposal makes the gap statable and sized rather
   than invisible; it does not close it. Partial, honestly.
5. **Strict typing.** Replaces two free strings with typed objects, a closed one-member
   enum and no `Any`. The one judgment call is `name` staying a free string, which is
   correct: it is a released token quoted verbatim from the source's own cell, not a
   vocabulary we control. Passes.
6. **External grounding.** Needs work before implementation. `EffectorVector` as a graph
   node reads as a Biolink `nucleic acid entity` and the lineage edge as `derives from`,
   and `SequencePart` wants an `SOTerm` (plasmid is SO:0000155; the right term for an
   engineered linker region is unsettled). **These are candidates, not verified against
   the pinned Biolink 3.2.1 yaml**, and principle 6 says a class with no honest parent is
   a design question rather than a yaml gap. To verify before a record is written.
7. **Required and typed absence.** No required field is loosened, and every new field is
   optional by construction. The absent sequence is a `ProvenanceGap` with `reason` and
   `looked_in` per vector, which is why both new classes take `ProvenanceGapMixin`;
   `CrisprConstruct` does not carry the mixin today, so the gap belongs on the vector,
   not above it. Passes.
8. **Correctness, not cost.** The cost-driven shape here would be additive-only: keep the
   two strings and hang the lineage beside them. That shape is wrong under principle 5,
   because two fields would assert the same fact. The strings retire. **The retirement is
   free exactly once**: #1685 is open and unlanded, so the string pair has never been
   served, and folding the lineage into that PR means no served store ever holds the
   shape we would then have to retire. After it lands, the same change is a removal from a
   served closure. This is the strongest argument for deciding now.
9. **Placement by physical measurement.** The repair changes the material, not the
   measurement technology. Titer by the same assay stays one leaf, and the vector
   discriminates the strain exactly as `library_pool` discriminates the pool. No new
   leaf, no field reused with a new meaning. Passes.
10. **More rigorous than the source.** The edit is sourced from the SI caption rather than
    inferred from the released names, which disagree with the main text. **L7's identity
    is measured** (53 of 70 bases of Carruthers' own `Linker7_Insert` oligos are Yunus
    linker-7 sequence, the other 17 being the flanking primers). **L1's identity remains a
    hypothesis resting on the L-number alone**, and must stay labeled as one on the record
    as it is in the loader. Passes, provided the hypothesis stays labeled.
11. **Superset interoperability.** A plasmid map is where SBOL and GenBank emission would
    begin, and `sequence_ref` pointing at canonical bytes is the shape that allows it. No
    projection is treated as canonical. Passes, latent.
12. **Record and gates.** One schema-change record, disjoint symbols, the impact report,
    the `schema-breaking` label, the exhaustiveness test and the manifest. Retiring two
    properties of the served `crispr construct` node class means `full_kg_rebuild`, which
    #1685 already carries, so folding in costs no additional rebuild. **Needs the owner's
    sign-off as a written quote**, because it removes fields rather than only adding them.

No hard stop is triggered. No host-prefixed class, no `released` or `unknown` enum member,
no default asserting a host or assembly, no `rebuild_scope` chosen to dodge a rebuild, and
no identity gap standing in for an unidentified thing.

The ranking's verdict: the proposal is right on 1, 2, 3, 5, 7, 8 and 9, latent on 11,
partial on 4 for want of data, and blocked on 6 until the Biolink and SO terms are
verified. Nothing below a passing line outranks a failing one.

### What it needs that we do not have

The representation can be built now and will carry typed gaps. Making it a sequence-level
record needs material we do not hold. Measured and unmeasured are kept apart.

| # | What | Why it is needed | Status, 2026-12-21 |
|---|---|---|---|
| 1 | **pIY989** full map (JBx_249567) | The predecessor vector of the repair, carried by 357 DBTL1-2 titer cultures | **IN HAND.** The owner downloaded it logged in and it is deposited at `data/registry/JPUB_024314.gb`, sha256 `835a5e28...`, 11,329 bp circular, 46 features |
| 2 | **pDBTL3-6_Vector** full map (JBx_273384) | The repaired vector, carried by 684 DBTL3-6 titer cultures | **Not found yet, and not shown absent.** A search for `273384` returns no exact match, only near-misses (owner, 2026-12-21), which rules out an accession-named deposit alone. Four plasmids in folder 855 have a lab-named deposit with no accession twin, so the by-name searches `DBTL3` / `pDBTL3` / `DBTL3-6` are the outstanding probe. Until then our repaired sequence is a derived reconstruction |
| 3 | **L1 linker sequence** | The removed part of the one edit | **MEASURED, and the hypothesis is retired.** Reconstructing Yunus linker 1 from `1S_L` / `1P_A` gives a 45-mer byte-identical to the deposited map at both 3821..3865 and 4745..4789 |
| 4 | **L7 linker sequence** | The added part of that edit | **MEASURED.** Built the same way from `7S_L` / `7P_A`, cross-checked against the reverse complement of `7P_L`, and absent from pIY989 |
| 5 | **The 360 sgRNA array sequences** | The guide payload is the perturbation itself. `CrisprConstruct.guide_sequence` is `None` for every Carruthers record today | **Still missing.** Supplementary Data 2's `PP_*_gRNA` oligos are the Cpf1 knockout guides. Each array row carries its own JBEI accession, so the registry is where to look, and the owner's login is the route |
| 6 | pIY993 (JBx_249165) | The sgRNA cloning vector, an assembly intermediate | **No sequence.** The owner's search shows its entry reads "no sample, no sequence". Needed only for the assembly route, not the material in the flask |
| 7 | pIY670 and IY1449b (JBx_273364) | The pathway plasmid and the production background, for a complete statement of cell contents | Separate from this proposal. The KT2440 chassis already resolves through `PPutidaKT2440Genome` with its namespace and assembly pinned |

**Nothing further is needed to state the repair.** Items 1, 3 and 4 closed on 2026-12-21,
which leaves the guide payload (item 5) as the only gap that still bears on the material,
and it is independent of the repair.

### The repair, at base resolution

Measured on the deposited map and the mirrored oligo table, with the code in the loader
and the assertions under `-m data`:

- **L1 is Yunus' linker 1**, `TTACTTACGACACTCCGAGACAGTCAGAGGGTATTTATTGAACTA`, present
  twice at 3821..3865 and 4745..4789. The standing hypothesis that rested on the L-number
  alone is retired by measurement.
- **The redundancy is a 55 bp direct repeat**, `GGCTCG` + L1 + `GTCC`, occurring exactly
  twice in the plasmid and nowhere else.
- **L7 is** `AACTTTTACGGGTGCCGACTCACTATTACAGACTTACTACAATCT`, absent from pIY989.
- **The repaired vector reconstructs** as 45 bases for 45 at one site: 11,329 bp either
  way, one L1 copy left, the repeat destroyed, every base outside the edit identical.

Two things stay labeled rather than asserted. **Which copy was replaced is an inference**
from the released name `pRSF1010-Gm-L7-NagR-...`, which places L7 between GmR and nagR,
that is the 4745 copy; no released name enumerates linkers exhaustively, so whether the
first copy survived is not stated anywhere. And **the SI's description of the position is
wrong against the deposited map**: it says the homologous linkers "flanked dCas9", while
the two copies bracket GmR (complement 3984..4517) with dCas9 at 6022..10128. The repeat
is real; its position is not what the sentence says.

Consequence for the proposal: `EffectorVector.sequence_ref` is a real pinned ref for the
predecessor, and the successor's sequence is **derived**, so it is never stored as
released bytes and never given a pin that stands for the authors' plasmid.

### Open questions for the owner

1. **Retire the two strings, or keep them beside the object?** Retiring is the correct
   shape and is free only while #1685 is unlanded. It needs a written sign-off quote
   because it is a removal.
2. **Fold into #1685, or a second PR?** Folding means no served store ever holds the
   string pair, and no second rebuild. A second PR keeps the reviewed, passing design of
   #1685 untouched and pays a removal later.
3. **May we deposit a registry-fetched plasmid map into the raw mirror?** The map would be
   third-party bytes under the registry's terms, which have not been read. This is a
   licensing question before it is a technical one.

### What is not proposed

A general plasmid or construct store, an SBOL design layer, and any representation of
the assembly route rather than the material. Each is defensible and none is needed to say
which vector a culture carried and how it differed from its predecessor.
