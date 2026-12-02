---
id: 0ard6egkfcecug210u3pvok
title: strain-selection
desc: ''
updated: 1791166409071
created: 1791166409071
---

## 2026.10.04 - Twelve Strains on Hand, Six Selected for the First Run

Working note behind `notes-tex/w037-isobutanol-scrnaseq`. The document is the thing
to read; this note records how it was sourced and what is still open.

### Source and provenance

Twelve strains from Zhang et al. 2022, *Nature Communications* 13:270,
doi `10.1038/s41467-021-27852-x`, citation key
`zhangBiosensorBranchedchainAmino2022`.

The tc-lit mirror on GilaHyper was unreachable while this was first written, so values
were read from the canonical Zotero PDFs. See the 2026.10.05 section below: the mirror
came back and both artifacts were confirmed byte-identical to what it serves, so the
document is mirror-backed after all. Both are pinned by sha256 in the generating script
and re-verify with `--verify`:

| role | sha256 |
|---|---|
| primary article | `551ba08ec3bf584ef49b72186050d4bb3230df59edfa664a8a6af3460a2a8bec` |
| Supplementary Information | `74de9b6cff654c5d9b6988a0a0c08672eb7defad4f002ecce6b9e6b9fa48824f` |

Local paths, which are Zotero storage and therefore machine-specific:

- `/Users/michaelvolk/Zotero/storage/RW8U8ERB/Zhang et al. - 2022 - Biosensor for branched-chain amino acid metabolism in yeast and applications in isobutanol and isope.pdf`
- `/Users/michaelvolk/Zotero/storage/669BLB7N/41467_2021_27852_MOESM1_ESM.pdf`

A third attachment, `41467_2021_27852_MOESM3_ESM.pdf`, is the Peer Review File and
carries no strain data. The Source Data file, which holds the per-strain figure bar
values, is not in Zotero, which is why four titers in the document are derived from
fold changes rather than stated.

### The JC mapping

The `JC00xx` ids are ours and appear nowhere in the paper, so the mapping has to be
carried rather than re-derived:

| JC | paper | JC | paper |
|---|---|---|---|
| JC0043 | YZy311 | JC0049 | YZy452 |
| JC0044 | YZy313 | JC0050 | YZy454 |
| JC0045 | YZy314 | JC0051 | YZy469 |
| JC0046 | YZy148 | JC0052 | YZy91 |
| JC0047 | YZy148 + LEU4 WT (pYZ149) | JC0053 | YZy502 |
| JC0048 | YZy148 + LEU4dS547 (pYZ154) | JC0054 | SHy134 |

JC0047 and JC0048 are not separately named strains in the paper. They are YZy148
carrying pYZ149 or pYZ154, and the plasmid identities were resolved from
Supplementary Table 2 rather than Table 1.

### Host

All twelve are CEN.PK2-1C, `MATa ura3-52 trp1-289 leu2-3,112 his3-1 MAL2-8c SUC2`.
No S288C or BY4741 anywhere in the paper. This is the fact that decides the
reference genome, and it was the original question.

### Selection

Six selected: JC0052, JC0043 (ILV6 deletion against add-back), JC0044, JC0045
(ILV6 allele in a mitochondrial-pathway background), JC0050, JC0051 (Ll_ilvD allele
in a cytosolic-pathway background). All six ferment 15 percent glucose, so one
protocol covers them, and each pair isolates one variable.

Held back: JC0049 produces only on galactose, JC0053 needs a light schedule, and
JC0046 through JC0048 plus JC0054 make isopentanol.

### Discrepancy found in the paper

Supplementary Table 2 labels pYZ24 a "Modified isobutanol-configured biosensor"
while listing its construct as `His3INT, PLEU1-yEGFP-TADH1`, with no PEST tag. The
paper's own convention is that the PEST tag marks the isobutanol configuration, so
Supplementary Table 1's "modified isopentanol-configured" is the label that matches
the construct. Functionally pYZ24 is the reporter alone with no leucine-insensitive
Leu4p, which is the point, since YZy148 receives LEU4 variants on a plasmid.

### Open items

- [ ] Transform JC0052 with empty pYZ125 so all six share SC-ura. Without it Axis 1
      carries a medium difference on top of its genetic one, and the two cannot be
      separated after the fact.
- [ ] Decide whether Axis 1 needs an isogenic native-level ILV6 wild type. JC0043's
      add-back is driven by P_TDH3, so the pair is deletion against overexpression,
      not deletion against wild type.
- [ ] ddPCR the four delta-integrated strains (JC0044, JC0045, JC0050, JC0051) if
      transgene expression level enters the analysis. Copy number is per-isolate.
- [ ] Confirm which genes the isobutanol YKO dataset covers. If it includes TMA29
      and ILV3 then Axis 3 is as valuable as Axis 1 rather than optional.
- [ ] Decide whether to obtain the paper's actual top producers, none of which are
      on hand: YZy505 (681 mg/L isobutanol), YZy470 (443), YZy312 (378), and YZy148
      with LEU4 mutant 6 (963 mg/L isopentanol).
- [ ] Turn the inline paper reference into a real `\cite` once a Zotero collection
      for it is chosen. Adding the paper to a collection is a curation decision and
      was left alone.

### Regenerating

```bash
python experiments/W037-isobutanol-scrnaseq/scripts/strain_tables.py
python experiments/W037-isobutanol-scrnaseq/scripts/strain_tables.py --verify
make -C notes-tex/w037-isobutanol-scrnaseq
make -C notes-tex/w037-isobutanol-scrnaseq check
```

## 2026.10.05 - Mirror Back: Provenance Closed, Citation Wired, SI Numbering Trap

GilaHyper returned, so the three things that were blocked on it are settled.

### The document is mirror-backed, confirmed by hash

Both artifacts read for this document are byte-identical to what tc-lit serves under
`zhangBiosensorBranchedchainAmino2022`. This is now a check rather than an assertion:

```bash
python experiments/W037-isobutanol-scrnaseq/scripts/strain_tables.py --verify-mirror
```

`--verify` proves only that the local file still matches what was read. `--verify-mirror`
asks tc-lit what it holds and compares, which is the claim the document actually makes. An
unreachable mirror is a failure rather than a skip, since a silent skip would let the claim
go unchecked exactly when it stops being true.

| artifact | mirror path | sha256 |
|---|---|---|
| primary article | `paper.pdf` | `551ba08e...` |
| Supplementary Information | `si/si3.pdf` | `74de9b6c...` |

### The mirror's SI numbering is not the publisher's MOESM numbering

Caught by `--verify-mirror` on its first run, which reported DIVERGED for the SI.

| mirror path | bytes | actually is |
|---|---|---|
| `si/si1.pdf` | 3,545,488 | MOESM3, the Peer Review File |
| `si/si2.pdf` | 375,128 | MOESM2 |
| `si/si3.pdf` | 7,881,989 | MOESM1, the Supplementary Information |

So pulling `si/si1.md` for this key expecting the Supplementary Information returns reviewer
comments instead. The strain and plasmid tables are in `si/si3.md`. Worth checking whether
other keys in the mirror share this offset before trusting an `si1` path anywhere.

### Citation is real now

`references.bib` holds the single cited entry, extracted from the `library` bibliography
tc-lit serves (646 entries, exported nightly from Zotero by `scripts/lit_bib.py`). Nothing
was written to Zotero. `make check` reports `1 cited, 1 in bib, 0 missing`.

### Open items, revised

Resolved since 2026.10.04:

- [x] Turn the inline reference into a real `\cite`. Done without a Zotero write, by
      extracting the one entry from the served `library` bib.
- [x] Confirm whether the paper is mirror-backed. It is, and `--verify-mirror` proves it
      on demand.

Still open, unchanged:

- [ ] Transform JC0052 with empty pYZ125 so all six share SC-ura. Without it Axis 1
      carries a medium difference on top of its genetic one.
- [ ] Decide whether Axis 1 needs an isogenic native-level ILV6 wild type.
- [ ] ddPCR the four delta-integrated strains (JC0044, JC0045, JC0050, JC0051) if
      transgene expression level enters the analysis.
- [ ] Confirm which genes the isobutanol YKO dataset covers.
- [ ] Decide whether to obtain the paper's top producers, none of which are on hand.

## 2026.12.02 - Narrowed to Three: One Background, Three Plasmid States

The first run goes from six strains to three. The three are **JC0049 (YZy452),
JC0050 (YZy454), JC0051 (YZy469)**: one background carrying none, `Ll_ilvD` WT, and
`Ll_ilvD`<sup>I433V</sup> on the same CEN `URA3` backbone.

### What the re-read of the paper changed

Re-reading Zhang et al. 2022 off the mirror (`paper.md`, `si/si3.md`) moved one strain
across the line and settled which pairs to cut.

- **JC0049 is not galactose-only in the sense that excluded it.** Its stated 310 +/- 15
  mg/L is a galactose number, but the paper measures YZy452, and YZy452 carrying empty
  pYZ125 (= YZy453), in **15% glucose** as the control of this very series: Fig. 5b, Fig.
  5c, Supplementary Fig. 13a. On glucose its only chromosomal DHAD sits behind P_GAL10
  and is repressed, so it is the zero point of a glucose ladder, not a strain on the
  wrong carbon source. The 2026.10.04 defer reason was about its best titer, not about
  whether it can be grown with the other two.
- **Axis 2 cannot be placed on a ladder.** No absolute titer for JC0044 or JC0045 exists
  in the held artifacts, only "1.6 times higher" (Fig. 3c text). Supplementary Table 1
  gives both as YZy363 + plasmid with no titer. The absolutes are in the Source Data
  file, which is not held.
- **Axis 1 varies feedback control, not capacity**, and compares `ilv6`D with
  P_TDH3-driven `ILV6` rather than a native level. JC0052 would also have needed the
  same empty-vector transformation without being isogenic to anything else.
- **The biosensor is calibrated inside the chosen series.** Supplementary Fig. 15c:
  MFI vs titer, R^2 = 0.95, for YZy452 retransformants at 13 h in 2% glucose. The
  linearity limit (~80 uM alpha-IPM, Supplementary Fig. 3a) is not reached anywhere in
  the series, whose top is 227 mg/L.
- **All plasmids in the old Table 2 are one backbone**, AmpR / CEN / `URA3`: pYZ127,
  pYZ228, pYZ126, pYZ353 (and pYZ125 empty). So SC-ura covers every plasmid-bearing
  strain, and the medium question is only ever about the plasmid-free one.

### The glucose baseline is an inference, and the document marks it

No number is reported for YZy452 on glucose. The paper states it of the parents ("Both
YZy447 and YZy449 ... are unable to make isobutanol from glucose") and shows YZy452 only
as a control bar. Table 2 renders the baseline as `~0` with a double dagger, and the new
`Titer.qualitative` field plus the legend keep a worded value from being read as a
measurement. Measuring it is now an item in Section 5 rather than an assumption.

### Document changes

- Table 2 is now id / strain / plasmid / medium / before the run / titer. The plasmid
  cell names plasmid and cargo, the medium cell is what the strain needs **as held**, and
  the "before the run" cell carries the one transformation. This is the "are these all
  on SC-ura" question answered inside the table.
- Tables 2, 3 and 4 are emitted in JC order, which for the selected three is also the
  order of the titer ladder. Table 4 is now nine rows.
- Sections 3, 4 and 5 rewritten; Section 5's empty-vector prerequisite moves from JC0052
  to JC0049, and its copy-number item is now one ddPCR for the series rather than four.
- `\bibliography{references}` added to the document root. The single `\mirror{}` citation
  had been rendering as `[?]` in every build, including the committed 2026.10.07 PDF:
  `make check` counts the key but nothing typesets a bibliography unless asked.
- Table legends now sit in a `p{0.98\textwidth}` cell so a three-key legend wraps, and
  the genotype column is ragged right, which removes the last TeX warning.

`strain_tables.py` lints the same as before (12 ruff findings after, 14 before, all
pre-existing D101/D102/UP042 on the pydantic models; the file is not under the
experiments-016+ CI lint).

### Open items, revised

- [x] Transform JC0052 with empty pYZ125. Superseded: the transformation is JC0049 x
      pYZ125, which is the paper's own YZy453.
- [x] Decide whether Axis 1 needs an isogenic native-level ILV6 wild type. Moot, Axis 1
      is held back.
- [ ] Transform **JC0049** with empty pYZ125 before the run.
- [ ] Measure the three titers here at 48 h, which also turns the inferred `~0` baseline
      into a measured one. The protocol already ends in OD600 + HPLC.
- [ ] ddPCR the YZy452 isolate once if transgene expression level enters the analysis.
- [ ] Confirm which genes the isobutanol YKO dataset covers. Now bears on `ILV3` and
      `TMA29` only, which are the two deletions in the selected background.
- [ ] Decide whether to obtain the paper's top producers, none of which are on hand.
      YZy470 (443 +/- 6 mg/L) is the nearest: YZy452 with the same I433V allele on a 2mu
      plasmid instead of CEN, so it would extend this ladder by one rung without
      changing the background.

## 2026.12.02 - Revised: No Transformation Before the Run, So the Trio Changes

Owner, same day: "we cannot do transformation right now that is the limiting factor".
That is decisive and it overrides the selection above, because the JC0049 trio needed one
transformation (JC0049 x empty pYZ125 = the paper's YZy453) to put all three on SC-ura.

### The constraint narrows the field to five, then to three

A strain with a `URA3` plasmid is held on SC-ura. A strain without one needs uracil, and
uracil in a shared run strips plasmid selection from every strain that has one, so by 48 h
the plasmid-bearing cultures carry plasmid-free cells that single-cell sequencing resolves
as their own population. Only plasmid-bearing strains can share the run. Five isobutanol
strains qualify: JC0043, JC0044, JC0045, JC0050, JC0051.

**Selected: JC0050 (~73), JC0043 (~118), JC0051 (227 +/- 13).** All SC-ura, all 15% glucose,
all ready as held.

| | why |
|---|---|
| JC0050 | the paper's own control for this series (Fig. 5b green bar), and the low rung |
| JC0051 | 3.1x JC0050, P < 0.0001, the only stated titer of the three, isogenic to JC0050 |
| JC0043 | a second production route (native valine + Ehrlich, no engineered pathway), and a quantified middle rung |

Dropped relative to the morning's selection: JC0049, because it is the one strain that
needed the transformation.

### What this costs, stated plainly

- **No off state.** The ladder now starts at a producing strain. Nothing in the run
  measures this chassis with the pathway off, so a producing-vs-non-producing contrast has
  to be inferred from the slope across three producing states.
- **One of three comparisons is controlled.** JC0050 vs JC0051 is one plasmid cargo.
  JC0043 against either carries the whole genotype difference.
- **The ordering 73 < 118 is soft.** Both are quotients of a stated number by a stated fold
  change, from different figures, with no uncertainty attached. Only 227 +/- 13 is stated.
  This is the argument for measuring all three titers in the run itself; the protocol
  already ends in OD600 + HPLC.
- **Fluorescence does not carry across backgrounds.** R^2 = 0.95 for MFI vs titer within
  YZy452 (Suppl. Fig. 15c) and within YZy91 (Suppl. Fig. 15a), but they are two separate
  fits, so a raw MFI compares JC0050 to JC0051 and not either to JC0043.

### Why JC0043 and not JC0045 as the third

JC0045 also needs no transformation and would add the mitochondrial compartment, which is
the more interesting axis. It loses on quantification: neither JC0044 nor JC0045 has an
absolute titer in the held artifacts, only the 1.6-fold ratio between them, and the
absolutes are in the Source Data file, which is not held. JC0044 and JC0045 are therefore
the first strains to add if that file is obtained, since adding them costs nothing at the
bench.

### Queue, in order

1. Transform JC0049 with empty pYZ125 the moment transformation is possible. One step, adds
   the off state inside the background JC0050 and JC0051 already share.
2. Obtain the Source Data file, which unlocks JC0044 and JC0045 and with them the
   mitochondrial compartment.
3. JC0052 x pYZ125 would pair JC0043, but that pair varies feedback control rather than
   pathway capacity, so it ranks below both of the above.

Document changes: Table 2 is now id / strain / background / pathway / plasmid / medium /
titer, in titer order, with SC-ura on every row and no before-the-run column; Table 4 is
nine rows again with JC0049's reason rewritten as the transformation block; Sections 3, 4
and 5 rewritten to lead with the constraint.

## 2026.12.02 - SI Figures Read as Images: Two Corrections

Owner asked whether the SI PDF tables had actually been looked over. They had not, beyond
Supplementary Tables 1 and 2 and the figure captions in `si/si3.md`. Reading the SI figure
images in the mirror (`si/images/`, mapped to captions through `si3_content_list.json`)
corrected two things written earlier today. Nothing changes the selection.

### JC0049's off state is shown, not inferred

Earlier today this note called the `~0` for YZy452 on glucose an inference from its
parents. It is stronger than that.

- **Supplementary Fig. 13a** plots YZy452 (blue) and YZy453, YZy452 + empty pYZ125 (red),
  as **zero-height bars on 15% glucose**, with their replicate points on the axis. So the
  strain itself and its empty-vector form are both shown at zero, not merely its parents.
- **Supplementary Fig. 16** plots YZy447 and YZy449 at zero on glucose against ~170 mg/L on
  galactose, with replicate points, and names YZy418 and YZy443 as producing no detectable
  isobutanol from either carbon source.
- **Supplementary Fig. 13b**: YZy452 MFI 172, YZy453 167, YZy454 230. The empty vector
  costs essentially nothing in biosensor signal, which is worth knowing before the
  transformation is done.
- Consistency check: the Fig. 13a green bar for YZy454 reads ~80, against the ~73 derived
  by dividing 227 by 3.1.

No number is printed for any of these, so they stay figure-backed rather than stated, but
"shown at zero in a dedicated figure" is a different claim from "inferred from the parents"
and the document now says the former.

### JC0043's plasmid LOWERS production, which the document had backwards in spirit

**Supplementary Fig. 6b**, 48 h titers: YZy91 ~188, YZy91 + empty vector ~190, **YZy91 +
`ILV6`<sup>WT</sup> (JC0043) ~105**, YZy91 + `ILV6`<sup>V90D_L91F</sup> ~320.

Ilv6p is the regulatory subunit that confers valine inhibition on Ilv2p, so supplying
`ILV6` from `P_TDH3` into an `ilv6`D strain restores the feedback the deletion removed.
JC0043 is therefore the **low control of the ILV6 screen**, a feedback-inhibited state, and
it produces about half what its own plasmid-free parent does. It is still a legitimate
third rung at ~118 between 73 and 227, and it is still the only quantified third option,
but describing it as a "more performant" strain would have been wrong. The ~105 bar here
against the ~118 derived from Fig. 3b is agreement to the width of a bar and no better,
which is one more reason to measure the three titers in the run.

### A medium difference that is real but sits at the cytometry step

Methods, flow cytometry sample prep: "The growth media used for flow cytometry assays and
FACS of ILV6-samples contain four times more valine (2.4 mM) than the synthetic defined
medium described above." The **fermentation** methods specify SC or SC-ura with 2% then 15%
glucose and no added valine. So the three selected strains share one fermentation medium,
and JC0043 alone has a cytometry condition of its own; reading it in plain medium is not
the measurement its R^2 = 0.95 fit was made on, because its plasmid acts by restoring
valine inhibition.

### What is in the other two SI attachments

MOESM2 (`si/si2.md`, 2.8 KB) is the Nature Research Reporting Summary, no data. MOESM3
(`si/si1.md`, 74 KB) is the Peer Review File and contains no strain names and no mg/L
values, so it holds none of the missing absolutes. The missing absolutes for JC0044 and
JC0045 are therefore confirmed absent from everything held, not merely unfound: Fig. 3c is
their only appearance and its values live in the Source Data file.

## 2026.12.02 - Six Already Fixed: The Decision Becomes Which to Sequence

Colleagues report that six strains have been streaked, cultured and fixed: JC0052, JC0043,
JC0044, JC0045, JC0050, JC0051. That is the original six-strain selection. **JC0052 was
grown in CSM, the other five in SC-ura.**

This changes the question and most of the reasoning, though not the answer.

### What is no longer true

The transformation constraint is gone. It was the organizing constraint of this morning's
revision, and it is moot: nothing needs transforming, because the cells already exist. The
run is no longer choosing what to grow, it is choosing which fixed samples to sequence.

### The new constraint is the medium, and it is permanent

JC0052 carries no plasmid and CEN.PK2-1C is `ura3-52`, so it could not have been grown in
SC-ura; CSM was the only option for the strain as it stands. The consequence is that
uracil is present in one sample and absent from five. Uracil is not inert for a
transcriptome (pyrimidine biosynthesis, the `URA` genes), so in JC0052 medium is
confounded with genotype, and because the cells are fixed, no analysis and no later
decision removes it.

The upside, not previously guaranteed: the five SC-ura samples each kept plasmid selection
through the 48 h fermentation, so none of them should carry a large plasmid-free
subpopulation.

### The trio is unchanged: JC0050, JC0043, JC0051

All three are SC-ura, so the set carries no medium term. Same ladder, 73 / 118 / 227 mg/L,
same single attributable contrast (JC0050 vs JC0051).

JC0052 was reconsidered seriously and rejected on the medium alone. On titer it would have
been the better third: ~190 mg/L (Suppl Fig 6b), higher than everything but JC0051, no
plasmid and therefore no plasmid-free subpopulation, and at ~190 vs 227 it would have
paired with JC0051 as two strains at nearly the same titer by completely different
machinery, which is the comparison that tests whether a production signature is
background-specific. CSM is what rules it out: every gene separating JC0052 from another
sample would have two candidate causes.

### Consequences for the run, which are new work

1. **The titers cannot be measured by planning a fermentation; the fermentation is done.**
   Ask whether supernatant was retained at harvest. If yes, HPLC those three aliquots and
   the numbers belong to these exact cultures. If no, two of three stay derived divisions
   and the ladder ordering stays defensible only to the nearest tens.
2. **Cytometry as a pre-sequencing gate is behind us.** The paper's R^2 = 0.95 fits are on
   live cells at 13 h in 2% glucose, and these were fixed at 48 h. If a live aliquot was
   held back, read it; otherwise the check is gone.
3. **The biosensor moves into the sequencing**, which suits the question better. yEGFP
   transcript counts are per-cell, as is the plasmid cargo transcript. This requires the
   mapping reference to carry the `yEGFP-PEST` cassette, `LEU4`<sup>1-410</sup> and each
   strain's plasmid cargo. A cell with zero cargo transcript is a plasmid-free escapee, so
   the subpopulation check becomes a post-hoc filter.
4. **Capture the culture metadata now.** OD600 at harvest, time from sampling to fixation,
   fixation chemistry and dwell, and whether samples are separate or already pooled. None
   of it is reconstructable from fixed cells, and the interval to fixation matters because
   cell-wall handling induces CWI and HOG within minutes.

### The three fixed samples not selected

- **JC0044 / JC0045**: fixed, SC-ura, pair internally attributable, waiting only on the
  Source Data file for absolute titers. Cheapest addition available.
- **JC0052**: waiting on a comparison that does not cross a medium boundary.
- **JC0049**: never cultured. Transform with empty pYZ125 first so it grows in SC-ura,
  otherwise culturing it lands it in CSM and repeats JC0052.

### Colleague's question about JC0052 parentage, answered

Supplementary Table 1: YZy311 (JC0043) and YZy312 are the two strains built on YZy91, and
only YZy311 is on hand (YZy312 is the V110E one, 378 +/- 10 mg/L). JC0044 and JC0045 carry
the *same two plasmids*, pYZ127 and pYZ228, which is where the confusion comes from, but
they sit on YZy363, which descends from YZy81 (`bat1`D) rather than YZy91 (`bat1`D
`bat2`D `ilv6`D). Shared plasmids, different backgrounds.

## 2026.12.02 - Supplementary Table 3 Checked, and a Numbering Trap in It

A ChatGPT reading of Supplementary Table 3 was brought in. Checked it against the mirror:
**the table reading is correct, the strain identification in it is not, and the error would
have landed on our own strains.**

### What Supplementary Table 3 actually says (verified)

| gDNA | A | B | C |
|---|---|---|---|
| PSL (pre-sorted library) | 0.21 | 0.22 | 0.67 |
| Y436, Y437, Y438, Y439 | 2 | 0 | 0 |
| Y442, Y443 | 1 | 1 | 0 |

A, B, C are defined in the table's own legend, not by name: "Cassette integrations were
obtained by solving the following system of equations, where X is the copy number of the
zeocin resistance cassette, Y is the copy number of ILV2, and Z is the copy number of
ARO10 measured by ddPCR: A+B+C = X; A+C = Y; B+C+1 = Z". So A is the ILV2-side cassette,
B the ARO10-side, C a complete-pathway cassette, and the +1 is native ARO10. The
"upstream/downstream cassette" wording is not the paper's; the gene contents are inferable
from pJA182/pJA248 but our OCR carries no sentence stating them.

Main text confirms the framing: "using digital droplet PCR (see methods), we found only
two different genotypes in the top 6 isobutanol-producing strains (those producing 700
mg/L isobutanol or more), suggesting a substantial enrichment from the ~2 x 10^5
individual transformants in the original library".

### The trap: Y443 is NOT YZy443, and YZy443 is OUR ancestor

`Y436`-`Y443` are FACS **colony labels**, not `YZy` strain names. Proof from inside the SI:

- Supplementary Table 1: `YZy443 = YZy418, tma29D` -> `ilv3D tma29D` plus the biosensor,
  **no pathway cassette of any kind**.
- Supplementary Fig. 16 caption: "YZy418 and YZy443 produced no detectable isobutanol from
  either carbon source."

A strain with no pathway cassette cannot carry one copy each of A and B, and cannot make
700 mg/L. So the numeric coincidence is just that.

This is not academic, because YZy443 is the **direct ancestor of JC0050 and JC0051**:

```
CEN.PK2-1C -> YZy418 (ilv3D + biosensor) -> YZy443 (+ tma29D)
  -> YZy447 (+ cytosolic pathway at ura3, cassette pYZ196)
  -> YZy449 (URA3 marker looped out)
  -> YZy452 (+ delta-integrated extra Ec_ilvC copies, cassette pYZ206)
  -> YZy454 (JC0050, + pYZ126) and YZy469 (JC0051, + pYZ353)
```

Mapping Y443's copy numbers onto YZy443 would have put mitochondrial-pathway cassettes in
our cytosolic-pathway strains. The copy number of the YZy452 lineage was never measured.

Also: the Y436-Y443 screen is the **mitochondrial** pathway library (Fig. 2). We hold none
of those isolates. Our mitochondrial-pathway strains are JC0044/JC0045 on YZy363, which is
a defined construction from pYZ34, not a sorted isolate.

### Genotypes pulled verbatim for the contrast table

- `YZy418`: `ilv3D::lox71-hphMX-lox66`, `his3::HIS3-PLEU1-yEGFP-PEST-TADH1-PTP11-LEU4(1-410)-TPGK1`
- `YZy443`: `+ tma29D::lox71-kanMX-lox66`
- `YZy447`: `+ ura3D::loxP-URA3-loxP-PTDH3-AFT1-TADH1-[PTEF1-Bs_alsS-TACT1-PTDH3-Ec_ilvC(P2D1-A1)-TADH1]-PGAL10-Ll_ilvD-TACT1`
- `YZy449`: `YZy447, ura3D` (marker looped out, restores uracil auxotrophy for plasmid selection)
- `YZy452`: `+ delta-integration-PTDH3-Ec_ilvC(P2D1-A1)-TADH1-[PTEF1-Ec_ilvC(P2D1-A1)-TACT1]`
- `YZy91`: `CEN.PK2-1C, his3::HIS3-PLEU1-yEGFP-PEST-TADH1-PTP11-LEU4(1-410)-TPGK1, bat1D::hphMX bat2D::lox71-kanMX-lox66 ilv6D::lox71-natMX-lox66`
- `pYZ126` = CEN URA3 `PTDH3-Ll_ilvD-TADH1`; `pYZ353` = CEN URA3 `PTDH3-Ll_ilvD(I433V)-TADH1`;
  `pYZ127` = CEN URA3 `PTDH3-ILV6-TADH1`

### Three consequences for the document

1. **P_GAL10-Ll_ilvD is chromosomal in YZy452 and repressed on 15% glucose, and ILV3 is
   deleted.** So the plasmid is the strain's *only* dehydratase. That is why the empty
   vector sits at zero (Suppl Fig 13a) and why one amino acid, I433V, is worth 3.1-fold:
   the substitution improves the step the whole route waits on.
2. **P_TDH3-AFT1 rides along in the YZy452 background**, installed by the same pYZ196
   cassette. The iron regulon is therefore driven by construction in JC0050 and JC0051 and
   not in JC0043, so iron-responsive genes carry no information about production in that
   comparison.
3. **No optogenetics anywhere in the three.** OptoEXP/OptoINVRT7 under P_C120 are confined
   to JC0053 (YZy502), which is already held back. The only inducible element in the three
   is that P_GAL10, which stays off all fermentation.

Added Table 5 to the document, generated from a new `CONTRAST_AXES` pydantic list in
`strain_tables.py`, with twelve axes and the shared rows italicized.

## 2026.12.02 - JC0052 Production: No Stated Titer, but Two Measurements

Owner asked what JC0052 (YZy91) actually produces, and whether there is a reporter titer
or a GFP proxy. Read Supplementary Fig. 6 as an image. **Both exist, neither is stated as
a number, and they agree.**

Supplementary Fig. 6 plots YZy91 as a control in both panels. Bar reads, +/- about 10:

| strain | MFI, arb. units (Fig 6a) | titer mg/L (Fig 6b) |
|---|---|---|
| YZy91 (JC0052) | ~118 | ~190 |
| YZy91 + empty vector | ~120 | ~190 |
| YZy91 + ILV6 WT (JC0043) | ~75 | ~100 |
| YZy91 + ILV6 V90D_L91F | ~225 | ~320 |

Caption, verbatim on the method: MFI "measured after 13 h of growth in media containing
four times more valine (2.4 mM) than the usual synthetic defined medium"; titers "after 48
h fermentations with the same 48 sorted strains (orange) and controls". And on the
statistics: "All data except the data of sorted mutant are shown as mean values. Open
circles represent individual data points. Error bars of the control strains represent the
standard deviation of at least three biological replicates. Source data are provided as a
Source Data file."

### Why this matters

1. **The reporter and the GC agree in direction and roughly in size.** JC0043 falls to
   ~1.6x below JC0052 in fluorescence and ~1.9x in titer. That is the strongest evidence
   in anything we hold that the ILV6 plasmid is a brake, and it is independent of the
   Fig. 3b division.
2. **A second, independent read on JC0043.** The Fig 6b bar is ~100 mg/L against the 118
   obtained by dividing the stated 378 for YZy312 by the stated 3.2-fold. Different
   experiments, different variant as the comparator, agreement only to the width of a bar.
   Corrected the document's earlier "near 105" to "near 100".
3. **Two cautions on the MFI.** It is a 13 h read in 4x valine, not an endpoint of the 48 h
   fermentation, and MFI is comparable only within a background: YZy91's ~118 and YZy452's
   172 (Suppl Fig 13b) are not two points on one scale.

Recorded as a new `Strain.mfi` field, and JC0052's Titer now carries `qualitative="~190"`
with the Suppl Fig 6b locator instead of `NOT_REPORTED` against Fig 3b.

### Table 2 now explains the genotypic differences

Owner asked for a description in Table 2. Each row is now followed by a full-width
paragraph (new `Strain.selected_desc` field) saying what makes that strain genotypically
different from the other two: the cut-and-rebuilt cytosolic route plus the glucose-
repressed chromosomal `Ll_ilvD` for JC0050, the untouched native route with the plasmid
acting as a brake for JC0043, and chromosomal identity to JC0050 differing by one codon
for JC0051. The medium column was dropped into the caption, since all three are SC-ura.
Table 5 is the same content split across axes.

## 2026.12.02 - Final: Four Strains, Two Isogenic Pairs

Owner's decision: four strains, not three. **JC0050, JC0051, JC0052, JC0043.** That drops
JC0044 and JC0045 (the YZy363 mitochondrial pair, still unquantified) and brings JC0052 in.

### Why four is better than three, which I had not seen

Four buys a **second controlled contrast**. Three samples could only ever give one pair
plus an orphan; four gives two pairs, and the two run in opposite directions:

| pair | background | contrast | direction |
|---|---|---|---|
| JC0050 -> JC0051 | YZy452 | one codon of `Ll_ilvD` (I433V) | 3.1x up, 73 -> 227 |
| JC0052 -> JC0043 | YZy91 | arrival of the `ILV6` plasmid | ~1.9x down, ~190 -> ~100 |

Both engineered-cytosolic and native-metabolism routes are now represented by a pair
rather than a single point, so a transcriptional signature can be required to show up in
both.

### The honest cost, stated in the document

The two pairs are **not equally clean**. The YZy452 pair shares SC-ura, so the only thing
separating it is the plasmid cargo. The YZy91 pair crosses a medium boundary, because
JC0052 has no plasmid and so needed uracil (CSM). That pair gives a **direction**,
corroborated independently by the biosensor (~118 vs ~75 MFI) and the titer (~190 vs
~100), rather than a clean attribution.

What the medium does not spoil: an effect that the reporter, the gas chromatograph and the
mechanism all agree on is not an artifact of uracil.

### Document restructure

- Title: "Six strains fixed, four to sequence as two pairs".
- **Table 2** is now the four, ordered JC0050, JC0051, JC0052, JC0043 (grouped by
  background, reference first in each pair), with a `description` column, two or three
  lines per row. A `longtable`, so it breaks rather than overrunning the bottom margin.
- **Table 5** gained a fourth column and two new axes: `plasmid backbone` and `medium it
  was grown in` were split out of one combined row, because medium is no longer shared and
  pretending otherwise would hide the one real weakness of the design.
- **Table 4** takes JC0044 and JC0045 back, with the `fixed in` column, as the cheapest
  addition if the Source Data file ever arrives.
- JC0052's whole treatment moved from "held back" to "what JC0052 adds, and the one thing
  it costs".

Caught in review: the plasmid cell emitted a literal `\\newline`, which LaTeX rendered as
a line break followed by the visible word "newline". Fixed and verified by extracting text
from the built PDF.
