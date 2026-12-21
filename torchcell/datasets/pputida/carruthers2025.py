# torchcell/datasets/pputida/carruthers2025
# [[torchcell.datasets.pputida.carruthers2025]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/pputida/carruthers2025
# Test file: tests/torchcell/datasets/pputida/test_carruthers2025.py
"""Carruthers 2025 CRISPRi isoprenol production campaign in P. putida KT2440.

Carruthers et al. 2025 (Nat Commun, doi:10.1038/s41467-025-66304-8; PMID 41390487) ran
six automated design-build-test-learn cycles over multiplexed CRISPRi arrays on an
engineered isoprenol-producing KT2440 chassis, with a paired global proteome panel.
This module serves every released readout, as three dataset classes because
``ExperimentDataset.transform_item`` validates against ONE ``experiment_class``:

- :class:`IsoprenolTiterCarruthers2025Dataset` -- ``ProductTiterExperiment``, one record
  per released CULTURE (1,561 of them), each storing that culture's own titer in
  ``ug/mL``.
- :class:`ProteomeCarruthers2025Dataset` -- ``ProteinAbundanceExperiment``, one
  record per released off-target-study or overexpression ``(sample, replicate)``
  (99 of them; Top3 DIA-NN abundances).
- :class:`CampaignProteomeCarruthers2025Dataset` -- ``ProteinAbundanceExperiment``, one
  record per released culture of the deposited campaign matrix (1,407 of them;
  percent-of-proteome Top3).
- :class:`ProteomeFoldChangeCarruthers2025Dataset` --
  ``ProteinFoldChangeExperiment``, one record per released differential
  contrast COLUMN: 14 single-guide CRISPRi contrasts from ``Figure 5b`` plus the 2
  knockout contrasts the Fig. 6 caption names, of the 10 ``Figure 6b`` releases.

THE RELATIVE FAMILY IS NOT A MODE OF THE ABSOLUTE ONE. A Top3 level and a log2 ratio
are different measurements, and ``ProteinAbundancePhenotype`` has no field for the
p-value a differential release ships beside its ratio, so the fold changes are
``ProteinFoldChangePhenotype`` records with their own class, adapter and gate. What a
fold-change record's denominator IS comes from the source, never from this loader:
``Figure 5b``'s is "the non-target control strain", and the Source Data's own
``Supplementary Figure 9`` sheet holds the single cell ``See Figure 5b``, which is what
makes that caption a statement about this sheet. Two sheets are refused with their
measurements rather than guessed: eight of ``Figure 6b``'s ten columns, whose
denominators no mirrored statement names, and ``Supplementary Figure 10`` entirely,
because ``fold_change_scale`` is required and no mirrored statement names a scale or a
unit for it.

THE GENOTYPE, DECOMPOSED. The reference is the chassis ``IY1449b`` (KT2440 with
markerless in-frame deletions), carried as a ``StrainBackground`` on an
``ReferenceGenome`` pinned to ``pputida_KT2440_ASM756v2`` / ``GCA_000007565.2``.
Everything added on top of it is a perturbation in ``Genotype``:

- the five heterologous pIY670 pathway genes as ``HeterologousPathwayPerturbation``
  (IY1449b + pIY670 IS the production strain IY1452b), and
- each guide target as a ``CrisprInterferencePerturbation`` with its ``PP_``
  locus tag (``ProteomeCarruthers2025Dataset`` adds the chromosomal ``PP_0815``
  knockout its panel was built in as a ``DeletionStrainPerturbation``).

WHICH dCas9 VECTOR THE CULTURE CARRIES, BECAUSE THE CAMPAIGN DID NOT RUN ON ONE PLASMID
(#1216). "Following DBTL2, we repaired the dCas9 vector to eliminate a redundant linker
and reduce spurious recombination during adaptation, thereby increasing dCas9 fidelity.
DBTL3 was then repeated with the same sgRNA arrays from DBTL2". Supplementary Table 4
(MOESM7) releases, per built array, which vector it was built in, and the loader READS
that column: measured on the pinned bytes, 360 arrays, 60 in each of DBTL1-6, every row
with its own JBEI accession, and the ``Vector`` cell constant inside a cycle --
``pIY989`` for DBTL1-2 and ``DBTL3-6_Vector`` for DBTL3-6, with no mixing. Each
culture's ``CrisprConstruct`` therefore carries ``effector_vector_name`` (that cell,
verbatim) and ``effector_vector_accession`` (that vector's own row in Supplementary
Table 3: ``JBx_273384`` for pDBTL3-6_Vector, and for pIY989 the CORRECTED ``JBx_249567``
rather than the released ``JBx_249165``, which three sources prove belongs to another
plasmid -- :data:`DCAS9_VECTOR_ACCESSION_DISAGREEMENT` holds the released cell, the
evidence and the owner's authorization).

The cycle is NOT a substitute a consumer can reconstruct. The same array is two
different materials across DBTL2 and DBTL3, and the authors split their own training set
by vector rather than by cycle: "models after DBTL3 were trained only on data from the
improved dCas9 plasmid".

WHERE THE VECTOR IS ABSENT, AND WHY THAT IS NOT A GUESS. ``effector_vector_name`` is
``None`` for the DBTL0 cultures, the four Source Data panels' knockdowns, the off-target
proteome panel and the fold-change contrasts, and the absence is ledgered as a typed
``ProvenanceGap`` in ``preprocess/dcas9_vector_gaps.json``. Supplementary Table 4 is the
only released table with a ``Vector`` column and it covers DBTL1-6; Supplementary Table 3
lists DBTL0's 125 single-guide plasmids and the 14 ``OTS_Screen_*`` plasmids under their
own names and accessions with no vector column. Their part strings DO carry the lineage
-- DBTL0's are pIY989's string with the guide in the sfGFP slot and no ``L7``, the
``OTS_Screen_*`` ones carry ``L7`` -- and the SI says "DBTL0-2 occurred across homologous
linkers that flanked dCas9", but a part string and a cycle range are not a released
vector cell, so the name is not written from them.

THE ``L7`` QUESTION, SETTLED BY THE SI AND NOT BY THE NAME. The Results say the repair
"eliminate[d] a redundant linker" while the repaired plasmid's released description ADDS
a part: ``pRSF1010-Gm-NagR-pNagAa-dCas9-thrLABC-sfGFP`` becomes
``pRSF1010-Gm-L7-NagR-pNagAa-dCas9-thrLABC-sfGFP``. The Supplementary Figure 5 caption
reconciles the two: "This failure mode was repaired in DBTL3 onwards by replacing the
flexible linker, "L1", with a different linker, "L7"". So it is a REPLACEMENT, and
the oligonucleotide workbook ``si/si5.xlsx`` (self-titled "Supplementary Table 2", the
contents list's "Supplementary Data 2") carries the ``Linker7_Insert_F`` /
``Linker7_Insert_R`` pair that built it, exact reverse complements of 70 bp each, plus the
flanking ``Linker7_F`` / ``Linker7_R`` primers. The 70 bp is the INSERT oligo, not the
linker: of its 70 bases, 53 are linker-7 sequence and 17 are the flanking primers' own
annealing sites (see the next section). That the pair was annealed into a duplex is an
inference from the names and the exact reverse complementarity, not a mirrored statement.
What stays unstated is where L1 sat in pIY989's part string, since that description
names no linker at all, so the stored facts are the two released vector names and their
accessions, never a reconstructed part order (:data:`DCAS9_VECTOR_LINKER`).

WHAT ``L7`` IS, FROM THE PAPER'S OWN DEFERRAL, AND WHAT ``L1`` STILL IS NOT. Carruthers
releases no plasmid sequence, so the only route to the linker parts is Supplementary
Reference 1, which pIY989's own Supplementary Table 3 row cites: "Yunus, I. S. et al.
Predictive genome-wide CRISPR-mediated gene downregulation for enhanced bioproduction.
bioRxiv (2025)." That paper is mirrored (``yunusPredictiveCRISPRmediatedGene2026``; note
the mirror holds the PUBLISHED article, doi 10.1016/j.ymben.2025.11.007, while Carruthers
cites the preprint), and its ``si/si1.docx`` carries the linker catalog: six pairs
numbered 1, 2, 3, 5, 6, 7 (no 4), each a prefix and a suffix half, each half a 37 nt long
oligo plus a 12 nt adapter that is the exact reverse complement of the long oligo's bases
4 to 16, leaving a 4 nt 5' overhang. Measured on those bytes, Carruthers'
``Linker7_Insert_F`` is ``CAATTGAGG`` + Yunus ``7S_L`` [9:46) + Yunus ``7P_A`` [46:58) +
``GTCCGCTTATCG``, and ``Linker7_Insert_R`` is ``CGATAAGC`` + ``7P_L`` [8:45) + ``7S_A``
[45:57) + ``CGAGCCTCAATTG``, each reassembling to the released oligo byte for byte. The
union of all four linker-7 hits covers 53 of the 70 bases; the 17 flanking bases are the
annealing sites of Carruthers' own ``Linker7_F`` / ``Linker7_R`` primers. The match is
unique: all 24 Yunus linker oligos searched both ways against all 104 Carruthers oligos
give 8 hits, every one of them linker 7 in the two ``Linker7_Insert`` oligos.
L1 gets no such treatment. No ``Linker1_*`` oligo exists in Carruthers, the Yunus SI never
uses the ``L<n>`` notation, and Storch 2015 (the BASIC standard Yunus cites) is in neither
mirror nor Zotero and is not open access, while the readable BASIC papers name linkers
``LMP`` / ``LMS`` / ``BSEVA_L1`` with no numbered series. That Carruthers' ``L1`` is
Yunus' linker 1 is therefore a HYPOTHESIS resting on the numbering alone, stated as one
wherever it is stated (:data:`DCAS9_VECTOR_L7_PARTS`), and the stored fields are
unaffected.

THE ONE RELEASED CELL THIS LOADER CORRECTS, AND THE ONLY ONE. Parsed from the pinned
bytes, Carruthers' Supplementary Table 3 (229 rows with
an accession) and Yunus' Supplementary Table S6 (475) share 192 accessions and assign
exactly ONE of them to a different plasmid, which is the one this loader stores:

- Carruthers Supplementary Table 3: ``pIY989`` / ``JBx_249165`` /
  ``pRSF1010-Gm-NagR-pNagAa-dCas9-thrLABC-sfGFP``.
- Yunus Supplementary Table S6: ``pIY989`` / ``JBx_249567`` / the SAME part string, and
  ``JBx_249165`` / ``pIY993`` / ``pJET-J23119-sfGFP-dCas9 handle and terminator``.
- Yunus' Methods agrees with its own table: "ligated to PaqCI-digested pIY993 plasmid
  (JBx_249165). The resulting plasmid was digested with BsaI and cloned into pIY989
  plasmid (JBx_249567)."

The two sources AGREE on the part string, so the disagreement is the accession and nothing
else. ``effector_vector_accession`` stores ``JBx_249567`` for pIY989, which is NOT
Carruthers' cell, on the owner's authorization of 2026-12-20: "anything proven wrong needs
to be corrected. I do want to update." The released cell is not erased -- every
:class:`Dcas9Vector` carries ``released_accession`` beside ``accession``,
``preprocess/dcas9_vector.csv`` prints both, and
:data:`DCAS9_VECTOR_ACCESSION_DISAGREEMENT` holds the whole account -- and the
substitution is pinned to exactly one plasmid and one accession in
:data:`DCAS9_VECTOR_ACCESSION_CORRECTIONS`, which the L4 vector rule re-proves against
the released table on every verification.

THE JBEI REGISTRY ADJUDICATES IT, AND AGREES WITH YUNUS (measured 2026-12-20). The
accessions are not searchable as ``JBx_*`` on the instance the paper names: that instance
numbers its parts ``JPUB_*`` and returns "0 matching entries" for ``JBx_249165``.
Searching the plasmid NAME finds them, and the deposit stores each plasmid TWICE, once
under its lab name and once under its accession, at adjacent part ids with the SAME
summary, in the public folder "Yunus et al. 2024" (id 855, 138 entries, readable with no
credential at ``public-registry.jbei.org/rest/folders/855/entries``)::

    JPUB_024312  JBEI-249165  pJET-Carb-J23119-sfGFP-sgRNA
    JPUB_024313  pIY993       pJET-Carb-J23119-sfGFP-sgRNA
    JPUB_024314  JBEI-249567  pRSF1010-Gm-NagR-pNagAa-dCas9-thrLABC-sfGFP
    JPUB_024315  pIY989       pRSF1010-Gm-NagR-pNagAa-dCas9-thrLABC-sfGFP

The summaries alone decide it without the pairing argument: accession 249165's own
registry entry describes a pJET-Carb sgRNA cloning vector, NOT the pRSF1010 dCas9
destination vector, so it cannot be pIY989. The pairing corroborates it and is not an
isolated reading: 67 of the 71 accession-named entries in that folder have a ``pIY*``
twin at part id + 1 with a character-identical summary, and the 4 others are consecutive
accession-named entries whose lab-named twin was not deposited, not counterexamples.

So three independent statements agree that ``JBx_249165`` is pIY993 and that pIY989 is
``JBx_249567``: Yunus Supplementary Table S6, the Yunus Methods, and the registry that
the Carruthers data-availability statement itself names. One Carruthers cell says
otherwise, and that cell is the one this loader corrects.

No sequence is retrievable for any of it. Both deposits report ``hasSequence: false`` and
the open GenBank route 500s for both, so the registry holds metadata only.
``pDBTL3-6_Vector`` (``JBx_273384``) is not publicly deposited: the name finds nothing,
and the "Carruthers et al. 2023" folder (id 785, 63 entries) is a different study with no
dCas9 entry. The ``JBx_*`` scheme itself belongs to ``registry.jbei.org`` (ICE partner 8,
listed by ``public-registry.jbei.org/rest/web``), which answers 403 to every route and
reports ``NEW_REGISTRATION_ALLOWED: NO``, so it is closed to self-registration.

The released part strings cannot be read as topology, which is why the mechanism of the
repair is not stored as one. Supplementary Figure 5 says the recombination ran across
"homologous linkers that flanked dCas9" in DBTL0-2, yet pIY989's own description names
no linker at all, so the descriptions demonstrably omit linker parts; and the repaired
description prints ``L7`` between ``Gm`` and ``NagR``, which is not a position flanking
``dCas9`` in the printed order. The two JBEI accessions hold the sequences that would
settle it; the paper does not.

THE CHASSIS, AND A SOURCE DISAGREEMENT KEPT RATHER THAN RESOLVED BY PREFERENCE. Two
mirrored statements of IY1449b's genotype do not match. Methods: "The selected chassis
strain, P. putida IY1449b, has the in-frame deletions dphaABC, dmvaB, dhbdH, and
4,538,575d86,812 (dzwf, dglZ, and dliuC)". The Fig. 2 caption: "P. putida IY1449b
(dphaABC, dmvaB, dhbdH, dldhA, dzwfB, dgntZ, and dliuC)". Both are recorded as
``provenance`` quotes on the background; what reconciles them is MEASURED, not chosen:

- The stated span 4,538,575 + 86,812 bp = 4,538,575..4,625,386 on GCA_000007565.2
  contains ``PP_4042`` (zwfB, 4,554,991..4,556,496), ``PP_4043`` (gntZ,
  4,556,493..4,557,476) and ``PP_4066`` (liuC, 4,590,930..4,591,745) entirely, while
  the symbol ``zwf`` alone resolves to ``PP_5351`` at 6,099,177 -- OUTSIDE the span. So
  the Methods' bare ``zwf`` is the caption's ``zwfB`` and its ``glZ`` is ``gntZ``.
- ``ldhA`` resolves to ``PP_1649`` at 1,840,974, outside the span, which is consistent
  with the Methods listing it nowhere and the caption listing it as its own deletion.
  It is typed as an allele on the caption's authority and that is said in the note.

TWO FIDELITY GAPS IN THAT BACKGROUND, STATED BECAUSE NEITHER IS REPRESENTABLE. The
86,812 bp span removes 57 annotated genes entirely while the source names three, so 54
removed loci carry no allele record. And ``phaC`` is not a gene symbol of this assembly
(``phaA`` -> ``PP_5003`` and ``phaB`` -> ``PP_5004`` resolve; ``phaC`` does not), so the
third gene of ``dphaABC`` gets no locus. Both survive verbatim in
``genotype_statement``; neither is a ``ProvenanceGap``, because a gap must name a field
that is ``None`` and these are missing ROWS, not missing fields.

TITER UNITS: THE SOURCE'S mg/L IS STORED VERBATIM AS ``ug/mL``. ``ConcentrationUnit``
has no ``mg/L`` member and 1 mg/L is exactly 1 ug/mL, so the released number is stored
unchanged under the numerically identical unit rather than divided by 1000. Adding
``mg_per_l`` to ``ConcentrationUnit`` would be the cleaner fix and is a served-closure
decision, so it is raised in the PR and not taken here.

ONE RECORD PER RELEASED CULTURE, BECAUSE THE RELEASE IS PER CULTURE (2026-11-17). The
record unit of all three absolute families is the CULTURE or the ``(sample, replicate)``
the source releases individually, never a mean this loader computed. A record stores the
released cell verbatim with ``n_samples = 1`` / ``n_replicates = 1`` per key, no
uncertainty and no SE, and the source's own label for that culture in ``replicate_id``;
the mean and the sample SD of a replicate group are a MODELING-TIME derivation, and the
only place this loader states one is a ``phenotype_reference``, which is a labeled
aggregate summary by construction. Collapsing a per-replicate release into a mean
discards released records, which principle 2 of the database constitution forbids. The
before and after:

=====================================  =======  =======
family                                   before    after
=====================================  =======  =======
isoprenol titer                            502    1,525
off-target + overexpression proteome         21       63
campaign proteome                           465    1,407
=====================================  =======  =======

WHERE A ``replicate_id`` COMES FROM, per subset, always the source's own cells:

- ``Figure 4b``: the ``Line Name``'s own ``<construct>-R<n>``, verbatim.
- ``Figure 6d``, ``Supplementary Figure 12bd``, ``Supplementary Figure 13d`` and both
  proteome sheets: the released sample, line or strain label joined to the ``Replicate``
  cell, both verbatim (``PP_0812-15_KO with PP_0815/R1``,
  ``JBEI_OTS_PP_0977_1_P4_48hr/R2``). The label is kept because the replicate cell alone
  does not identify a culture: the release carries the SAME genotype under two sheets
  (``Figure 6a``'s ``PP_0812-15`` Target arm and ``Figure 6d``'s
  ``PP_0812-15_KO with PP_0815`` line) and the SAME genotype as three independent
  cultures (``PP_0977_1``, ``PP_0977_2``, ``PP_0977_3``).
- ``Figure 6a``: the released ROW POSITION in its ``(background, arm)`` group, since
  that sheet prints no replicate column at all.
- the deposited campaign matrix: its own ``Line_name``, verbatim.

WHAT THE REPLICATE LABELS CANNOT CARRY. ``ProductTiterPhenotype`` has no field for the
DBTL cycle, and 63 constructs were screened in more than one cycle, so those cultures
share a ``(genotype, replicate_id)`` key and are told apart only by their values. The
count is pinned in :data:`TITER_DUPLICATED_REPLICATE_KEYS` so a NEW collision fails the
gate, and the cycle-aware checks (the per-target means, the control arithmetic) run at
BUILD time, where the cycle column is in hand.

NO CONTROL CULTURE IS A RECORD, AND THAT IS A SCHEMA LIMIT RATHER THAN A CHOICE. The 90
campaign control cultures (18 in DBTL0, 12 in each of DBTL1-6), the 36 ``Figure 6a``
Non-target cultures, the 6 overexpression Control cultures and the 3 ``Figure 6d``
Control cultures are all released measurements, and all of them stay the per-cycle or
per-panel ``phenotype_reference`` with its mean, its sample SD, its n and
``replicate_id=None``. The reason is :data:`CONTROL_AS_RECORD`: a control strain is the
production strain carrying the dCas9 vector with a NON-TARGETING sgRNA (the
overexpression control carries the RFP vector), and a present plasmid that perturbs no
gene has no home in a ``Genotype`` -- every ``GenePerturbation`` leaf requires a gene.
Storing such a culture with the five pIY670 pathway perturbations alone would assert
IY1452b WITHOUT the vector that makes it the control.

THE PASS-FILTER COLUMN, FROM THE PAPER AND FROM THE COLLABORATORS, SEPARATELY. The
boolean ``pass filter?`` column of ``Figure 4b`` is released PER CULTURE and is carried
in ``preprocess/pass_filter.csv`` keyed by ``(construct, cycle, replicate_id)``; it is
not on the record, and a modeler who wants it joins it from there. What it reports has
two statements, which are never merged:

(a) THE MIRRORED PAPER. The Results: "Guides were filtered out from our training set if
    they (1) had insufficient downregulation compared to the control (e.g., PP_1023),
    (2) downregulated the POI nonspecifically in many other strains (e.g., PP_0582), or
    (3) resulted in isoprenol titers below 66.6 mg/L". The DBTL0 Methods: "(1) below 90%
    of the library mean for the target; (2) in the bottom quartile of target expression;
    and (3) isoprenol titer greater than 66.6 mg/L". The DBTL1-6 Methods add the dCas9
    criterion: "we discarded strains with dCas9 expression below 25% of the control in
    any of the replicates". So the mirrored criteria are target downregulation, dCas9
    expression and a DBTL0 titer floor of 66.6 mg/L.
(b) THE OWNER, 2026-11-17, RELAYING THE COLLABORATORS (not a mirrored source): the
    column is about whether a strain passed QC checks, including growth, and whether the
    cells were robust enough to yield viable proteomics data. No sentence of the
    mirrored paper or SI says this, so it is attributed and never quoted as the paper's.

Either way the filter changed no record: the paper is explicit that it shaped only model
training -- "no data was excluded in our analysis" -- and every released non-control
culture is stored.

THE PROTEOME PANEL IS THE RELEASED ARM, NOT THE WHOLE CAMPAIGN. The 472-strain proteome
lives in seven PRIDE accessions of raw DIA files (PXD063733 DBTL0, PXD063737 DBTL1,
PXD063738 DBTL2, PXD063740 DBTL3, PXD063743 DBTL4, PXD063744 DBTL5, PXD063746 DBTL6)
and in a Dryad deposit of two processed CSVs. All nine locations are enumerated in the
raw mirror's ``si_data_sources``; none is deposited. The PRIDE accessions hold raw mass
spectra, which no loader here consumes, and the Dryad files are UNRETRIEVABLE by script:
``datadryad.org`` serves an Anubis JavaScript proof-of-work challenge on both the public
``/downloads/file_stream/<id>`` route (HTTP 200, challenge page) and the API download
route (HTTP 401, bearer token required), measured 2026-10-07. The manual recipe is in
``si_expected`` and in the note. What IS loaded is the only per-protein, per-replicate
abundance matrix in the Source Data file: 20 samples x 3 replicates x 1,501 protein
groups for the PP_0815 off-target study.

PROTEIN KEYS ARE RECONCILED, AND THE NON-HOST ONES ARE DROPPED BY A SOURCED RULE. The
sheet's ``Protein`` column mixes ``PP_`` tags with title-cased UniProt gene symbols, and
the search database was built to include them: "the latest P. putida KT2440 Uniprot
proteome FASTA sequences in addition to the protein sequences of heterologous proteins
and common proteomic contaminants". Measured on the released file, the organism
mnemonics in ``Protein.Names`` are PSEPK (89,460 rows) plus HUMAN (240), ENTFL (120),
and 60 each of KLEPN, PIG, ECOLI, YEAST, METMA and STRP1. ``reconcile_locus_tags``
resolves 1,425 of 1,501 keys (497 already locus tags, 928 through the gene-symbol
layer); the 76 it keeps as given are not loci of this assembly and are dropped from the
abundance map with every key listed. ``Apha`` is dropped too although it resolves: the
sheet files BOTH the heterologous ``APHA_ECOLI`` (P0AE22) and a native
``Q88C43_PSEPK`` under that one symbol, so the key names two proteins.

WHAT THE PROTEOME INDEPENDENTLY CONFIRMS ABOUT THE PATHWAY. Each pIY670 part token has
a measured UniProt entry in the same Source Data file, and its organism mnemonic agrees
with the token's own suffix: ``MvaSEf`` -> ``HMGCS_ENTFL``, ``MvaEEf`` -> ``Q9FD70_ENTFL``,
``MKMm`` -> ``Q8PW39_METMA``, ``PMDScHKQ`` -> ``MVD1_YEAST`` (which also agrees with the
Methods' "promiscuous mevalonate decarboxylase (PMD*) from S. cerevisiae"), ``AphA`` ->
``APHA_ECOLI``. ``source_organism`` is therefore sourced for all five, never inferred
from the suffix alone. The identifier stored is the VERBATIM pIY670 part token, because
that is what a mirrored file states; an organism-qualified name would be a rewrite.

FOUR BUILD-TIME CROSS-SOURCE ASSERTIONS, all measured to hold on the pinned bytes:

1. ``Figure 1D`` and ``Figure 4b`` are the same 1,506 rows in the same order with
   bit-identical titers (two independently exported sheets of one measurement).
2. ``Figure 3a``'s released per-target mean equals the mean over that target's DBTL0
   replicates for all 119 joinable targets (max |diff| 3.3e-8 mg/L).
3. Supplementary Data 1's ``Mean isoprenol titer (mg/L)`` agrees for all 118 of its
   targets to within its own 2-decimal rounding (max |diff| 0.005 mg/L).
4. ``Figure 2c``'s control titers equal ``Figure 4b``'s control rows exactly in DBTL1-6
   and to 3.3e-6 mg/L in DBTL0 (the sheets export DBTL0 at different precision).

The one cross-source DISAGREEMENT is kept as a finding: ``PP_3365`` is a DBTL0 guide
target in the Source Data but is absent from Supplementary Data 1's 120-row target
table, so that table covers 120 of the 121 targets actually screened.

COUNTS, AND WHY THEY DIFFER FROM THE ABSTRACT'S. The paper reports "472 unique strains
(125 single perturbations and 347 combinations) in triplicate"; 472 is the 1,416
non-control cultures divided by three, which this store now asserts directly, since it
holds one record per culture. Grouping those cultures by (construct, cycle) gives 465
strain-cycles, because seven of them carry SIX replicates (R1-R6) rather than three:
``PP_0812``, ``PP_0813``, ``PP_4678``, ``PP_4679`` in DBTL0 and ``PP_0814_PP_4192``,
``PP_0814_PP_4862``, ``PP_2137_PP_4189`` in DBTL1. 465 + 7 = 472 only under the
divide-by-three reading. The build asserts the grouping on the released bytes and the
store asserts the arithmetic.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import os.path as osp
import re
import shutil
import statistics
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar, Literal

import openpyxl
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from tqdm import tqdm

from torchcell.data import (
    ExperimentDataset,
    Organism,
    check_manifest_pin,
    link_verified,
    post_process,
    verify_raw_files,
    verify_sha256,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import M9_NREL_CARRUTHERS2025
from torchcell.datamodels.schema import (
    AlleleEdit,
    BackgroundAllele,
    BacterialAssemblySet,
    BacterialGeneNamespace,
    Concentration,
    ConcentrationUnit,
    CrisprConstruct,
    CrisprInterferencePerturbation,
    CultureEnvironment,
    CultureFormat,
    DeletionStrainPerturbation,
    EndpointRule,
    Experiment,
    ExperimentReference,
    FoldChangeScale,
    GeneAdditionPerturbation,
    GenomicSpan,
    Genotype,
    HeterologousPathwayPerturbation,
    Localization,
    ProductTiterExperiment,
    ProductTiterExperimentReference,
    ProductTiterPhenotype,
    ProteinAbundanceExperiment,
    ProteinAbundanceExperimentReference,
    ProteinAbundancePhenotype,
    ProteinFoldChangeExperiment,
    ProteinFoldChangeExperimentReference,
    ProteinFoldChangePhenotype,
    Publication,
    ReferenceGenome,
    SampleUnit,
    SmallMoleculePerturbation,
    StrainBackground,
    Temperature,
    UncertaintyType,
)
from torchcell.datasets.bacteria_common import (
    LocusTagReconciliation,
    assembly_reference,
    bacterial_genome,
    reconcile_locus_tags,
    resolve_uniprot_accessions,
    uniprot_locus_crosswalk,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import (
    ROLE_RAW_DATA,
    ROLE_SI_DATA,
    ArtifactRecord,
    Manifest,
    RetrievalMethod,
    RetrievalRecord,
)
from torchcell.sequence.genome.base import GeneNameStatus
from torchcell.sequence.genome.pputida.kt2440 import PPutidaKT2440Genome
from torchcell.verification.levels import l3_convention, l4_cross_source
from torchcell.verification.product_titer import verify_product_titer_dataset
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
)
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

DOI = "10.1038/s41467-025-66304-8"
PMID = "41390487"
PMCID = "PMC12748988"
TITLE = (
    "Automation and machine learning drive rapid optimization of isoprenol production "
    "in Pseudomonas putida"
)

CITATION_KEY = "carruthersAutomationMachineLearning2025"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"

#: PMC Article Datasets bucket prefix of this article's open-access version.
PMC_PREFIX = f"{PMCID}.1"

#: Source Data file (Supplementary MOESM9): every released per-replicate number.
SOURCE_DATA_FILENAME = "41467_2025_66304_MOESM9_ESM.xlsx"
SOURCE_DATA_REL = f"si/{SOURCE_DATA_FILENAME}"
SOURCE_DATA_SHA256 = "1b3a7ab5f165386ba1c11e8873c397e7b03f5189274c0a423c5c60dd3616c1c7"
#: Supplementary Data 1 (MOESM4): the DBTL0 gene-target table, consumed only as the
#: cross-source oracle for the per-target mean titer.
TARGETS_FILENAME = "41467_2025_66304_MOESM4_ESM.xlsx"
TARGETS_REL = f"si/{TARGETS_FILENAME}"
TARGETS_SHA256 = "236c8dc5d3b18b7a459f69a6812efa534bba13cd49e20e1a89a01b7371d1e54b"
#: Supplementary Data 3 (MOESM6) = "Supplementary Table 3: List of plasmids used in this
#: study outside of cycles DBTL1-6". Read for the JBEI accession of each dCas9 VECTOR.
PLASMIDS_FILENAME = "41467_2025_66304_MOESM6_ESM.xlsx"
PLASMIDS_REL = f"si/{PLASMIDS_FILENAME}"
#: Supplementary Data 4 (MOESM7) = "Supplementary Table 4: List of CRISPRi arrays built
#: during cycles DBTL1-6". Read for the ``Vector`` cell of every built array.
ARRAYS_FILENAME = "41467_2025_66304_MOESM7_ESM.xlsx"
ARRAYS_REL = f"si/{ARRAYS_FILENAME}"
ARRAYS_SHA256 = "ddf4badd0cfa60147a6db186bf81ab19eb78683ff9fc8342bbc4de305532d63d"
SI_RETRIEVED_AT = "2026-10-07"
#: When MOESM6 and MOESM7 were deposited into the raw mirror, which is when the loader
#: started READING them rather than only quoting the library mirror's copy (#1216).
VECTOR_SI_RETRIEVED_AT = "2026-12-19"

#: Mirrored OCR / SI files every sourced value quotes (torchcell-library, not raw).
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "ca9a8a2593d2ae3ab3bacfb767e797ece2bdaa0228a4f798f1c38e1af73ef88d"
SI1_MD = "si/si1.md"
SI1_MD_SHA256 = "2f83cfecc539e6607e33c51c420fb0be95c335a494cba6ef485eb5cb627ea0a5"
#: The peer-review file (Supplementary Information 2), whose author replies are the only
#: mirrored statement of the proteomics replicate structure (see
#: :data:`FOLD_CHANGE_N_REPLICATES`).
SI2_MD = "si/si2.md"
SI2_MD_SHA256 = "5961601d89aece72e1f47e39dc1936e00d1fad029653cdbead4db671c5a3b505"
#: The paper pIY989's own Supplementary Table 3 row defers to (Carruthers Supplementary
#: Reference 1), mirrored under its own citation key. It is the ONLY source in either
#: mirror that gives the linker parts ``L7`` is built from, and it is also the source that
#: disagrees with Carruthers about pIY989's accession. Carruthers cites the preprint; the
#: mirror holds the published article, and nothing here compares the two versions.
YUNUS_CITATION_KEY = "yunusPredictiveCRISPRmediatedGene2026"
YUNUS_DOI = "10.1016/j.ymben.2025.11.007"
YUNUS_PAPER_MD = "paper.md"
YUNUS_PAPER_MD_SHA256 = (
    "32ab4cd3753a930c6ad983809e7083a06159b7b0feb6b5252ace180273bbe563"
)
#: The Yunus Supplementary Information, a Word document rather than a PDF, so it is NOT
#: MinerU output: it is read by unzipping the OOXML container and stripping tags from
#: ``word/document.xml``, which is a lossless read of the authored text.
YUNUS_SI1_DOCX = "si/si1.docx"
YUNUS_SI1_DOCX_SHA256 = (
    "daa2c91d0ec7b4560e086517bbdbcbf845c060f0f201c294c5ddef2399b963a9"
)
#: Supplementary Data 3: the plasmid table that states pIY670's part composition, the
#: dCas9 vectors' own descriptions and their JBEI accessions. ``PLASMIDS_XLSX`` is the
#: path a :class:`SourcedValue` quotes (the library mirror); :data:`PLASMIDS_REL` is the
#: same bytes in the raw mirror, which is where the loader READS it from.
PLASMIDS_XLSX = "si/si6.xlsx"
PLASMIDS_SHA256 = "e6704d6176d61c76f12243e8248bcff0767d7d57c6a0737da07d5574072c4759"
#: Supplementary Data 4 in the library mirror, quoted by the vector values; the same
#: bytes the loader reads from :data:`ARRAYS_REL`.
ARRAYS_XLSX = "si/si7.xlsx"

#: The seven PRIDE projects the campaign's raw DIA files were deposited to, one per
#: DBTL cycle. Enumerated in full because a seventh of a campaign is not the campaign.
PRIDE_ACCESSIONS: dict[str, str] = {
    "DBTL0": "PXD063733",
    "DBTL1": "PXD063737",
    "DBTL2": "PXD063738",
    "DBTL3": "PXD063740",
    "DBTL4": "PXD063743",
    "DBTL5": "PXD063744",
    "DBTL6": "PXD063746",
}
DRYAD_DOI = "10.5061/dryad.gtht76hzh"
#: The Dryad deposit, retrieved BY HAND on 2026-10-09 (issue #739) because
#: ``datadryad.org`` serves an Anubis JavaScript proof-of-work challenge to scripts.
#: These three files are the campaign proteome: the per-culture Top3 matrix that
#: :class:`CampaignProteomeCarruthers2025Dataset` reads, its per-culture metadata, and
#: the README whose column descriptions are the authority for what one number IS.
DRYAD_DIR_REL = "data/dryad"
DRYAD_VERSION = "v20250820"
DRYAD_ZIP_FILENAME = "doi_10_5061_dryad_gtht76hzh__v20250820.zip"
DRYAD_ZIP_SHA256 = "0c9e4feda2a0d15ebf481080f9dc2dccfaaa45238afe3f6a18f96ab7018468c0"
DRYAD_TOP3_FILENAME = (
    "CRISPRi_automation_Pputida_proteomic_Top3_peptide_quantification_method_data.csv"
)
DRYAD_TOP3_SHA256 = "3e9d75e573a3d09147ba99f114652ba41632c043fffc0b03f044e25a2e34c580"
DRYAD_METADATA_FILENAME = "CRISPRi_automation_Pputida_proteomic_metadata.csv"
DRYAD_METADATA_SHA256 = (
    "46bc06ca545e727ce18f194487ce0e7086b759faba7815e44015b3fa9da560c8"
)
DRYAD_README_FILENAME = "README.md"
DRYAD_README_SHA256 = "817bd5e0d349effe718acf792b339de42138985aa0c14a2246d0da8784547578"
DRYAD_TOP3_REL = f"{DRYAD_DIR_REL}/{DRYAD_TOP3_FILENAME}"
DRYAD_METADATA_REL = f"{DRYAD_DIR_REL}/{DRYAD_METADATA_FILENAME}"
DRYAD_README_REL = f"{DRYAD_DIR_REL}/{DRYAD_README_FILENAME}"
DRYAD_ZIP_REL = f"{DRYAD_DIR_REL}/{DRYAD_ZIP_FILENAME}"
DRYAD_RETRIEVED_AT = "2026-10-09"

# --------------------------------------------------------------------------- #
# The PRE-REPAIR dCas9 vector's own map, from the JBEI public registry
# --------------------------------------------------------------------------- #
#: The registry entry that actually carries pIY989's sequence. Each plasmid in the
#: public folder "Yunus et al. 2024" (id 855) is deposited TWICE, under its lab name and
#: under its accession, and only the accession-named twin carries a sequence: searching
#: the registry for ``pIY989`` returns ``JPUB_024315`` alone, whose Data column reads
#: "no sample, no sequence" (owner, 2026-12-21). Measured on the saved folder listing,
#: of the folder's 71 accession-named entries exactly TWO report ``hasSequence: true``,
#: and they are this one and ``JPUB_024312`` (pIY993).
REGISTRY_DIR_REL = "data/registry"
REGISTRY_PIY989_ENTRY_ID = 24314
REGISTRY_PIY989_PART_ID = "JPUB_024314"
REGISTRY_PIY989_ENTRY_NAME = "JBEI-249567"
REGISTRY_PIY989_FILENAME = f"{REGISTRY_PIY989_PART_ID}.gb"
REGISTRY_PIY989_REL = f"{REGISTRY_DIR_REL}/{REGISTRY_PIY989_FILENAME}"
REGISTRY_PIY989_SHA256 = (
    "835a5e289ed25ac14fdd6410c30020744d5d6ac2a8185606169127de8fdaf618"
)
REGISTRY_PIY989_URL = (
    f"https://public-registry.jbei.org/entry/{REGISTRY_PIY989_ENTRY_ID}"
)
REGISTRY_RETRIEVED_AT = "2026-12-21"
REGISTRY_RETRIEVED_BY = "the owner (mjvolk3), browser download, logged in"
#: Why it is a manual deposit: the folder listing is anonymous, everything else is not.
#: ``/rest/folders/855/entries`` returns 200 with no credential, while
#: ``/rest/parts/24314``, ``/rest/parts/24314/sequence`` and the GenBank variants all
#: returned HTTP 403 (measured 2026-12-21). A sweep of all 290 public folders also
#: tripped a throttle, after which previously-readable folders returned 403.
REGISTRY_MANUAL_RECIPE = (
    "log in at https://public-registry.jbei.org, open "
    f"{REGISTRY_PIY989_URL}, open its Sequence tab and download the GenBank file, "
    f"saving the bytes unchanged as {REGISTRY_PIY989_FILENAME}"
)
#: The owner's clearance for depositing third-party registry bytes into our mirror.
REGISTRY_LICENSE_SIGNOFF = (
    'owner, 2026-12-21: "the urls do have source . licensing... these are open access '
    'just behind login so it is fine."'
)

# --------------------------------------------------------------------------- #
# The repair, at base resolution (measured 2026-12-21 on the deposited map)
# --------------------------------------------------------------------------- #
#: L1's identity, no longer a hypothesis. Yunus' Supplementary Note 2 linker table gives
#: linker 1 as the oligo pair ``1S_L`` / ``1P_A``; dropping ``1S_L``'s 4 nt ``CTCG``
#: overhang and appending ``1P_A``'s 12 nt adapter reconstructs a 45-mer that is
#: byte-identical to the deposited pIY989 map at BOTH 3821..3865 and 4745..4789. That
#: measurement retires the standing hypothesis that Carruthers' "L1" was Yunus' linker 1
#: on the strength of the L-number alone.
DCAS9_VECTOR_L1_SEQUENCE = "TTACTTACGACACTCCGAGACAGTCAGAGGGTATTTATTGAACTA"
#: L7, reconstructed the same way from ``7S_L`` / ``7P_A``, and cross-checked: the
#: reverse complement of ``7P_L`` ends with ``7P_A`` followed by the ``GTCC`` prefix,
#: exactly as linker 1's oligos do. It does NOT occur in pIY989, as a replacement part
#: must not.
DCAS9_VECTOR_L7_SEQUENCE = "AACTTTTACGGGTGCCGACTCACTATTACAGACTTACTACAATCT"
#: The flanks each linker sits between, which make the repeat 55 bp rather than 45.
DCAS9_VECTOR_LINKER_SUFFIX = "GGCTCG"
DCAS9_VECTOR_LINKER_PREFIX = "GTCC"
#: Where the two identical L1 copies sit in the deposited map, 1-based inclusive, as the
#: GenBank's own ``Neutral Linker 1`` features label them.
DCAS9_VECTOR_L1_SITES = ((3821, 3865), (4745, 4789))
#: WHICH copy the repair replaced. This is an INFERENCE, labeled as one: the repaired
#: vector's released name is ``pRSF1010-Gm-L7-NagR-pNagAa-dCas9-thrLABC-sfGFP``, which
#: places L7 between Gm and NagR, and the second copy (4745..4789) is the one lying
#: between GmR (complement 3984..4517) and nagR (complement 4943..5848). Neither
#: released name enumerates linkers exhaustively (pIY989's names none at all), so
#: whether the FIRST copy survived the repair is not stated anywhere and is not assumed.
DCAS9_VECTOR_REPAIRED_SITE = (4745, 4789)
#: A measured discrepancy, recorded rather than smoothed over. The SI calls the failure
#: mode "homologous linkers that flanked dCas9", but on the deposited map the two
#: identical copies bracket GmR (complement 3984..4517), while dCas9 is at 6022..10128.
#: The repeat is real and is the only one in the plasmid; its position is not what that
#: sentence says.
DCAS9_VECTOR_L1_POSITION_DISCREPANCY = (
    "the SI says the homologous linkers flanked dCas9; measured on the deposited map "
    f"{REGISTRY_PIY989_PART_ID} they flank GmR (complement 3984..4517), with dCas9 at "
    "6022..10128"
)

# --------------------------------------------------------------------------- #
# The authors' code release (Code availability, paper.md L224)
#
# "All code required to reproduce this study, including ART, automation workflows, and
# figure generation, is provided as Jupyter Notebooks and can be accessed at
# https://github.com/JBEI/Isoprenol_CRISPRi or https://doi.org/10.5281/zenodo.17178684".
# It is a RELEASED artifact of this paper and it carries two things the Source Data
# workbook does not: the UNIT of the overexpression panel's inducer dose
# (:data:`INDUCER_UNIT`), and per-replicate proteome tables for cultures the Dryad
# deposit omits. Retrieval is scriptable (a public repository at a pinned commit), so
# these files are fetched by :func:`fetch_code_release` and recorded with the
# ``git_repository`` method rather than deposited by hand like the Dryad files.
# --------------------------------------------------------------------------- #
CODE_REPO = "JBEI/Isoprenol_CRISPRi"
#: The commit the Zenodo archive snapshots, pinned in full: a short sha is not a
#: retrieval anchor, and ``git fetch --depth 1`` refuses one.
CODE_COMMIT = "3ceecf8a6f70c84d088e34c0c68b991e27b0d117"
CODE_ZENODO_DOI = "10.5281/zenodo.17178684"
CODE_DIR_REL = "code"
CODE_RETRIEVED_AT = "2026-11-25"
#: The notebook that builds Supplementary Figure 12 from the two overexpression panels
#: and is the only released statement of the inducer dose's unit.
CODE_FIG_S12_NB = "Other Figures/Fig_S12.ipynb"
CODE_FIG_S12_NB_SHA256 = (
    "d8efdff5f1de6cbba476de890ceb15d8fee49221af9c2aad54727acb2b6ed4b4"
)
#: The four files that notebook reads: the titer and per-protein tables of the two
#: overexpression labels, each a row-for-row re-export of a Source Data sheet
#: (:func:`assert_overexpression_unit_source` proves it cell by cell).
CODE_PSTABL_TITER: dict[str, str] = {
    "pSTABL1": "Other Figures/Figure_Data/pSTABL1_GCFID.csv",
    "pSTABL2": "Other Figures/Figure_Data/pSTABL2_GCFID.csv",
}
CODE_PSTABL_PROTEOME: dict[str, str] = {
    "pSTABL1": "Other Figures/Figure_Data/pSTABL1_proteomics.csv",
    "pSTABL2": "Other Figures/Figure_Data/pSTABL2_proteomics.csv",
}
#: The per-replicate proteome tables behind the DBTL figures and Figure 6b. They are
#: mirrored but NOT read by any loader today; what each one holds beyond the Dryad
#: deposit is measured in the dated note section and tracked in #1200.
CODE_DBTL_PROTEOME: dict[int, str] = {
    0: "DBTL Proteomics Analysis/Figure_Data/DBTL0.csv",
    1: "DBTL Proteomics Analysis/Figure_Data/DBTL1.csv",
}
CODE_FIG6_PROTEOME: dict[str, str] = {
    "target": "DBTL Proteomics Analysis/Figure_Data/Fig6_Targets.csv",
    "non_target": "DBTL Proteomics Analysis/Figure_Data/Fig6_Nontargets.csv",
}
#: The five code-release files that state and anchor the inducer unit: the notebook and
#: the four tables it reads. They are linked into ``raw/`` of both families that store
#: the overexpression panel, so :func:`assert_overexpression_unit_source` runs against
#: sha256-verified bytes at build time rather than against the mirror by path.
#: ``path_in_repo -> (mirror relpath, role, sha256)`` of every deposited file.
CODE_RELEASE_FILES: dict[str, tuple[str, str, str]] = {
    CODE_FIG_S12_NB: (
        f"{CODE_DIR_REL}/Fig_S12.ipynb",
        ROLE_SI_DATA,
        CODE_FIG_S12_NB_SHA256,
    ),
    CODE_PSTABL_TITER["pSTABL1"]: (
        f"{CODE_DIR_REL}/pSTABL1_GCFID.csv",
        ROLE_SI_DATA,
        "96418c1d84c20a2d98d6755be4f684a67b6baa14434405a36a9bb5a00d8ac6ca",
    ),
    CODE_PSTABL_TITER["pSTABL2"]: (
        f"{CODE_DIR_REL}/pSTABL2_GCFID.csv",
        ROLE_SI_DATA,
        "aad5d1daba67637c4b12747b286aee1eddf05dcf672319e3f9a6f22514d5fe62",
    ),
    CODE_PSTABL_PROTEOME["pSTABL1"]: (
        f"{CODE_DIR_REL}/pSTABL1_proteomics.csv",
        ROLE_SI_DATA,
        "b0bb88cda1aaaf3452f0c33f38b0f389e2d653b493ef24b51c53e1563da80713",
    ),
    CODE_PSTABL_PROTEOME["pSTABL2"]: (
        f"{CODE_DIR_REL}/pSTABL2_proteomics.csv",
        ROLE_SI_DATA,
        "33c7d4995e1608a1dc906f825cdba3012d17f056b54a9cb2a09d2639a1f1e48c",
    ),
    CODE_DBTL_PROTEOME[0]: (
        f"{CODE_DIR_REL}/DBTL0.csv",
        ROLE_RAW_DATA,
        "bc4036c548890d6ed8301aed395ff676642167cbae6c77d9eb5c884abeb9f934",
    ),
    CODE_DBTL_PROTEOME[1]: (
        f"{CODE_DIR_REL}/DBTL1.csv",
        ROLE_RAW_DATA,
        "75b4ed5d00ff544bd31f0fc7f731b628e8a3591ca888b3d32f9002a3a3dec35b",
    ),
    CODE_FIG6_PROTEOME["target"]: (
        f"{CODE_DIR_REL}/Fig6_Targets.csv",
        ROLE_RAW_DATA,
        "3ad273bd1b3a2de3ac03a5be3157f2f246333aa470f22af1a02879f5d3539b31",
    ),
    CODE_FIG6_PROTEOME["non_target"]: (
        f"{CODE_DIR_REL}/Fig6_Nontargets.csv",
        ROLE_RAW_DATA,
        "b24ddc8de91690977aede6bd5437426adb8b4973d164ffba23b663019e06f1d2",
    ),
}
#: The code-release files the unit proof reads, as ``(mirror relpath, raw name, sha256)``
#: pins for :func:`_link_mirror_files`, and the ``raw/`` names they take.
UNIT_SOURCE_PINS: tuple[tuple[str, str, str], ...] = tuple(
    (CODE_RELEASE_FILES[path_in_repo][0],)
    + (
        osp.basename(CODE_RELEASE_FILES[path_in_repo][0]),
        CODE_RELEASE_FILES[path_in_repo][2],
    )
    for path_in_repo in (
        CODE_FIG_S12_NB,
        *CODE_PSTABL_TITER.values(),
        *CODE_PSTABL_PROTEOME.values(),
    )
)
UNIT_SOURCE_FILENAMES: tuple[str, ...] = tuple(name for _, name, _ in UNIT_SOURCE_PINS)
#: The manual recipe, verbatim from the deposit's own ``DEPOSIT.md``, recorded as the
#: ``retrieval_command`` of every Dryad file's ``manual_browser`` retrieval record. It
#: is what a rebuild re-runs by hand before verifying the four sha256 digests above.
DRYAD_MANUAL_RECIPE = (
    "open https://doi.org/10.5061/dryad.gtht76hzh in a browser, solve the challenge, "
    'click "Download dataset", save the zip unchanged, then unzip it into this '
    "directory beside the zip."
)
#: Who produced those bytes and how, verbatim from ``DEPOSIT.md``.
DRYAD_RETRIEVED_BY = "the owner (mjvolk3), browser download"
DRYAD_DEPOSIT_NOTE = (
    "retrieval_method: manual_browser (datadryad.org serves an Anubis JavaScript "
    "proof-of-work challenge to scripts; measured 2026-10-07, issue #739). files: the "
    "arrival zip plus its three members, listed with sha256 in SHA256SUMS.txt. The zip "
    "is the bytes that arrived; the members are what loaders read."
)
#: The Dryad columns this loader keys on and the one it reads the measurement from.
DRYAD_KEY_COLUMNS: tuple[str, ...] = (
    "DBTL_Cycle",
    "Line_name",
    "Line",
    "Replicate",
    "Isoprenol_titer",
    "Isoprenol_titer_units",
)
#: The released titer unit of the Dryad table's own ``Isoprenol_titer_units`` column,
#: asserted to be the only value in it.
DRYAD_TITER_UNIT = "mg/L"
#: What one campaign-proteome number is: a PERCENT of the proteome, not the panel's raw
#: Top3 signal, so the two proteome families can never be silently pooled.
CAMPAIGN_MEASUREMENT_TYPE = "dia_nn_top3_percent_of_proteome_mean"
#: One record per released non-control CULTURE of the deposited matrix: 1,407 of its
#: 1,497 rows, which group into the 465 ``(construct, DBTL cycle)`` strain-cycles the
#: titer family also releases (461 of 3 cultures, 4 of 6).
EXPECTED_CAMPAIGN_PROTEOME_RECORDS = 1407
#: The ``(construct, DBTL cycle)`` strain-cycles those cultures group into.
EXPECTED_CAMPAIGN_STRAIN_CYCLES = 465
#: The per-cycle control proteome references, DBTL0 to DBTL6.
EXPECTED_CAMPAIGN_REFERENCES = 7
#: Control cultures of the deposited matrix: 18 in DBTL0 and 12 in each of DBTL1-6,
#: which are the per-cycle references and not records (see :data:`CONTROL_AS_RECORD`).
EXPECTED_CAMPAIGN_CONTROL_CULTURES = 90
#: Accessions of the Dryad matrix reaching exactly one KT2440 locus through the GOA
#: proteome crosswalk: 1,842 of 2,187, measured 2026-10-09. The floor sits just below
#: it; the 345 that do not are listed in ``preprocess/dropped_accessions.csv``.
CAMPAIGN_MIN_RESOLVED_FRACTION = 0.84
#: Accessions the Dryad matrix and ``SHEET_PROTEOME`` BOTH key, so that both the GOA
#: crosswalk and the sheet's own accession -> symbol route reach a locus for them.
#: Measured 2026-10-09 on the pinned bytes.
CAMPAIGN_CROSSWALK_SHARED = 1224
#: The accessions of those 1,224 the two routes send to DIFFERENT loci, as
#: ``accession -> (GOA locus, sheet locus)``, measured 2026-10-09. Pinned EXACTLY and
#: not under a tolerance: each one is a named symbol collision on the sheet's route,
#: explained in :func:`assert_campaign_accession_crosswalk`, and a third disagreement
#: would be a new fact about one of the two files rather than an accepted error rate.
CAMPAIGN_CROSSWALK_DISAGREEMENTS: dict[str, tuple[str, str]] = {
    "Q88G93": ("PP_3832", "PP_4472"),
    "Q88L01": ("PP_2137", "PP_2051"),
}

#: Source Data sheets this module reads.
SHEET_TITER = "Figure 4b"
SHEET_TITER_ALT = "Figure 1D"
SHEET_TARGET_MEANS = "Figure 3a"
SHEET_CONTROLS = "Figure 2c"
SHEET_PROTEOME = "Supplementary Figure 13abc"
#: The KO-against-CRISPRi comparison panel, and its row-for-row duplicate sheet.
SHEET_KO_PANEL = "Figure 6a"
SHEET_KO_PANEL_ALT = "Supplementary Figure 11"
#: The KO-plus-array panel: KO-only and CRISPRi-on-a-KO strains.
SHEET_KO_ARRAYS = "Figure 6d"
#: The titer arm of the PP_0815 off-target panel whose proteome is ``SHEET_PROTEOME``.
SHEET_OFFTARGET_TITER = "Supplementary Figure 13d"
#: The overexpression panel: titer and per-protein abundance across inducer levels.
SHEET_OVEREXPRESSION_TITER = "Supplementary Figure 12bd"
SHEET_OVEREXPRESSION_PROTEOME = "Supplementary Figure 12ac"
#: The per-cycle control proteome. NOT read -- see :data:`CONTROL_PROTEOME_DEFERRAL`.
SHEET_CONTROL_PROTEOME = "Supplementary Figure 15"
#: The released DIFFERENTIAL proteomics: per-protein log2 fold change with a p-value.
#: ``SHEET_FOLD_CHANGE`` is the single-guide CRISPRi panel, ``SHEET_FOLD_CHANGE_POINTER``
#: the sheet whose only cell points at it, and ``SHEET_KO_FOLD_CHANGE`` the KO panel.
SHEET_FOLD_CHANGE = "Figure 5b"
SHEET_FOLD_CHANGE_POINTER = "Supplementary Figure 9"
SHEET_KO_FOLD_CHANGE = "Figure 6b"
#: The best-array heatmap. NOT read -- see :data:`BEST_ARRAY_HEATMAP_REFUSAL`.
SHEET_BEST_ARRAY_HEATMAP = "Supplementary Figure 10"

KT2440_NAMESPACE: BacterialGeneNamespace = "pputida_kt2440_locus_tag"
#: The host species, as the deposited assembly report names it. An extra copy of a
#: NATIVE gene must declare THIS as its ``source_organism`` or the runner's
#: ``host_perturbed_gene_set`` would read it as a gene of another genome and skip it.
SPECIES = "Pseudomonas putida"
KT2440_ASSEMBLY_SET: BacterialAssemblySet = "pputida_KT2440_ASM756v2"
#: The single chromosome of GCA_000007565.2, as the assembly report names it.
KT2440_REPLICON = "AE015451.2"

#: Chassis strain labels. ``IY1449b`` is the background every record is written against;
#: ``IY1452b`` is that strain carrying pIY670 and is what the pathway perturbations make.
CHASSIS_STRAIN = "IY1449b"
PRODUCTION_STRAIN = "IY1452b"

#: 1-based inclusive span of the deletion the Methods state as ``4,538,575d86,812``.
SPAN_START = 4_538_575
SPAN_LENGTH = 86_812
SPAN_END = SPAN_START + SPAN_LENGTH - 1

#: A construct name is ``PP_`` tags joined by ``_``, optionally with a non-targeting
#: filler guide (``NT1`` / ``NT2``) occupying an array position.
LOCUS_TAG_RE = re.compile(r"PP_\d{4}")
REPLICATE_RE = re.compile(r"^(?P<base>.+)-R(?P<replicate>\d+)$")

#: The four dataset families this release serves, one per experiment class.
Family = Literal["titer", "proteome", "campaign_proteome", "fold_change"]
#: The product every titer record measures, as the compound layer canonicalizes it.
PRODUCT_NAME = "isoprenol"
#: One record per released non-control CULTURE of ``Figure 4b``: its 1,506 rows are
#: 1,416 strain cultures plus 90 control cultures.
EXPECTED_CRISPRI_TITER_RECORDS = 1416
#: The ``(construct, DBTL cycle)`` strain-cycles those cultures group into, and the
#: seven of them the release cultured six times rather than three.
EXPECTED_CRISPRI_STRAIN_CYCLES = 465
EXPECTED_SIX_REPLICATE_STRAIN_CYCLES = 7
#: The four Source Data panels below add 145 cultures: 36 + 12 + 55 + 42. The
#: overexpression panel's 42 are its two labels' seven inducer levels in triplicate;
#: before 2026-11-25 only the 6 uninduced ones were stored (see :data:`INDUCER_UNIT`).
EXPECTED_PANEL_TITER_RECORDS = 145
#: One record per released non-control culture the release states a full genotype and
#: environment for.
EXPECTED_TITER_RECORDS = EXPECTED_CRISPRI_TITER_RECORDS + EXPECTED_PANEL_TITER_RECORDS
#: One record per released ``(sample, replicate)`` of ``SHEET_PROTEOME`` bar the three
#: non-targeting reference replicates: 19 samples x 3.
EXPECTED_PP0815_PROTEOME_RECORDS = 57
#: ``SHEET_OVEREXPRESSION_PROTEOME``'s 14 condition samples (two labels x seven inducer
#: levels) x 3 replicates. Before 2026-11-25 only the two uninduced samples were stored,
#: because the dose carried no unit until the code release supplied it
#: (:data:`INDUCER_UNIT`); the two ``Control`` samples stay references.
EXPECTED_OVEREXPRESSION_PROTEOME_SAMPLES = 14
EXPECTED_OVEREXPRESSION_PROTEOME_RECORDS = 42
EXPECTED_PROTEOME_RECORDS = (
    EXPECTED_PP0815_PROTEOME_RECORDS + EXPECTED_OVEREXPRESSION_PROTEOME_RECORDS
)
#: Why no CONTROL culture of this release is a record, although every one of them is a
#: released measurement. The control strain is the production strain carrying the dCas9
#: vector with a NON-TARGETING sgRNA (the overexpression panel's control carries the RFP
#: vector instead), and a present plasmid that perturbs no gene has no home in a
#: ``Genotype``: every ``GenePerturbation`` leaf requires a gene, and ``Genotype`` holds
#: nothing but perturbations. Storing such a culture with the five pIY670 pathway
#: perturbations alone would assert IY1452b WITHOUT the vector that makes it the
#: control, which principle 4 of the database constitution forbids ("a perturbation is
#: an edit to the total genomic content of the cell ... present plasmids"). So the
#: control cultures stay what they are today: the per-cycle and per-panel
#: ``phenotype_reference``, a labeled aggregate with its sample SD, its n and
#: ``replicate_id=None``. Yunus 2026 and Lim 2025, the two sibling CRISPRi releases,
#: keep their non-targeting control as the denominator for the same reason.
CONTROL_AS_RECORD = (
    "a control culture is not a record: the non-targeting sgRNA and the dCas9 vector "
    "carrying it perturb no gene, so the control strain's genotype cannot be stated "
    "without asserting a strain that lacks the vector"
)
#: One record per sgRNA target column of ``SHEET_FOLD_CHANGE``.
EXPECTED_FOLD_CHANGE_RECORDS_FIG5B = 14
#: One record per ``SHEET_KO_FOLD_CHANGE`` column the Fig. 6 caption names (see
#: :data:`KO_FOLD_CHANGE_CONTRASTS`); the other eight columns are ledgered.
EXPECTED_FOLD_CHANGE_RECORDS_FIG6B = 2
EXPECTED_FOLD_CHANGE_RECORDS = (
    EXPECTED_FOLD_CHANGE_RECORDS_FIG5B + EXPECTED_FOLD_CHANGE_RECORDS_FIG6B
)
#: What one stored fold change IS: a log2 ratio tested by the paired two-tailed
#: Student's t-test both captions and the Methods name.
FOLD_CHANGE_MEASUREMENT_TYPE = "dia_log2_fold_change_paired_two_tailed_t_test"
#: The released column suffixes. ``_log10_pval`` is UNSIGNED -log10(p), which
#: :func:`p_value_from_neg_log10` converts by exact arithmetic.
FOLD_CHANGE_SUFFIX = "_log2_FC"
NEG_LOG10_P_VALUE_SUFFIX = "_log10_pval"
#: Tolerance of ``-log10(10**-x) == x``. Measured over all 6,222 released p-values of
#: the two sheets: the maximum round-trip error is exactly 0.0.
P_VALUE_ROUND_TRIP_TOL = 1e-12
#: The significance ceiling both sheets are pre-filtered at, which the Fig. 5b caption
#: states. Measured: the largest released p-value is 0.04999950946964488.
FOLD_CHANGE_P_VALUE_CEILING = 0.05
#: The ``SHEET_KO_FOLD_CHANGE`` columns a verbatim statement names as a contrast.
KO_FOLD_CHANGE_CONTRASTS: tuple[str, ...] = ("PP_0812", "PP_0815")
#: The exact cell ``SHEET_FOLD_CHANGE_POINTER`` holds, which is what makes the
#: Supplementary Fig. 9 caption a statement about ``SHEET_FOLD_CHANGE``'s denominator.
FOLD_CHANGE_POINTER_CELL = "See Figure 5b"
#: What one Top3 number is, named so heterogeneous proteomics is never silently mixed.
PROTEOME_MEASUREMENT_TYPE = "dia_nn_top3_peptide_signal_mean"
#: The proteome panel's background: every sample is a derivative of the PP_0815 KO.
PROTEOME_BACKGROUND_DELETION = "PP_0815"
#: The panel's reference sample: the KO carrying a NON-targeting sgRNA.
PROTEOME_REFERENCE_SAMPLE = "JBEI_PP_0815_NT_48hr"
#: The panel's positive control: the same KO carrying the PP_0815 sgRNA.
PROTEOME_TARGET_SAMPLE = "JBEI_PP_0815_Target_48hr"
PROTEOME_SAMPLE_RE = re.compile(r"^JBEI_OTS_(?P<tag>PP_\d{4})(?:_\d)?(?:_P4)?_48hr$")

#: ``Figure 6a`` / ``Figure 6d`` arm labels. ``CRISPRi`` is the sgRNA-only strain and is
#: a re-export of ``Figure 4b``; the other arms are the genuinely new KO cultures.
ARM_CRISPRI = "CRISPRi"
ARM_KO_TARGET = "Target"
ARM_KO_NONTARGET = "Non-target"
ARM_KO_ONLY = "KO Only"
ARM_KO_PLUS_CRISPRI = "CRISPRi and KO"
#: ``Figure 6d``'s control line, measured to be three DBTL6 control cultures.
KO_ARRAY_CONTROL_LINE = "Control"
KO_ARRAY_CONTROL_CYCLE = 6
#: ``Figure 6d``'s ``KO Only`` lines end in ``_KO``; the combined lines add ``with``.
KO_ARRAY_LINE_RE = re.compile(r"^(?P<deleted>.+?)_KO(?: with (?P<knocked_down>.+))?$")
#: ``PP_0812-15`` names an inclusive locus-number range, not a single tag.
LOCUS_RANGE_RE = re.compile(r"^PP_(?P<start>\d{4})-(?P<end>\d{2})$")

#: ``Supplementary Figure 13d``'s reference and positive-control arm labels. The sheet
#: writes ``Non-Target`` where ``Figure 6a`` writes ``Non-target``.
OFFTARGET_REFERENCE_SAMPLE = "Non-Target"
OFFTARGET_TARGET_SAMPLE = "Target"
#: An off-target sample is a locus tag, optionally with a repeated-culture index.
OFFTARGET_SAMPLE_RE = re.compile(r"^(?P<tag>PP_\d{4})(?:_(?P<culture>\d))?$")
#: Supplementary Table 1 lists the off-target sgRNA targets; this is its row count.
OFFTARGET_CANDIDATE_TARGETS = 14
#: Cultures the two sheets' ``Target`` triplicates share. Measured: exactly one of six,
#: which is why neither triplicate is stored as the other (see :func:`_offtarget_groups`).
OFFTARGET_TARGET_SHARED_CULTURES = 1

#: ``Supplementary Figure 12bd`` / ``12ac`` label the RFP vector control ``Control``.
OVEREXPRESSION_CONTROL_STRAIN = "Control"
#: The released induction series, in the unit the code release states for it
#: (:data:`INDUCER_UNIT`): a two-fold dilution series of the inducer, plus the uninduced
#: level, at which no inducer was added and no dose is recorded.
OVEREXPRESSION_UNINDUCED_LEVEL = 0.0
OVEREXPRESSION_INDUCED_LEVELS: tuple[float, ...] = (
    31.25,
    62.5,
    125.0,
    250.0,
    500.0,
    1000.0,
)
#: Every released level, uninduced first: the sheet's own ``Inducer concentration`` set.
OVEREXPRESSION_LEVELS: tuple[float, ...] = (
    OVEREXPRESSION_UNINDUCED_LEVEL,
    *OVEREXPRESSION_INDUCED_LEVELS,
)
#: ``Supplementary Figure 12ac``'s sample names: ``<label>_Condition_<n>`` / ``_Control``.
OVEREXPRESSION_SAMPLE_RE = re.compile(
    r"^(?P<label>pSTABL[12])_(?:Condition_(?P<condition>\d)|Control)$"
)
#: The two overexpressed operons, keyed by the plotting label the Source Data uses.
#: The LOCI are the Methods' and the Results' own, not the label's: the sheet writes
#: ``pSTABL2 (PP_2971-74)`` while five mirrored statements say ``PP_2791-94``, and
#: :func:`_assert_overexpression_operons` proves the correction against the measured
#: proteome of the same samples.
OVEREXPRESSION_OPERONS: dict[str, tuple[str, ...]] = {
    "pSTABL1": ("PP_2208", "PP_2209"),
    "pSTABL2": ("PP_2791", "PP_2792", "PP_2793", "PP_2794"),
}
#: The label the Source Data attaches to each, verbatim, typo included.
OVEREXPRESSION_SHEET_LABELS: dict[str, str] = {
    "pSTABL1": "pSTABL1 (PP_2208-09)",
    "pSTABL2": "pSTABL2 (PP_2971-74)",
}
#: ``Supplementary Figure 12ac``'s two Phn keys, and the locus each one's FUNCTION puts
#: it at on the pinned assembly. The sheet's own ``Protein.Description`` says the
#: opposite for these two rows; :func:`_assert_phn_crosswalk` pins both statements.
PHN_FUNCTION_CROSSWALK: dict[str, str] = {"Phnw": "PP_2209", "Phnx": "PP_2208"}
PHN_SHEET_DESCRIPTION: dict[str, str] = {"Phnw": "PP_2208", "Phnx": "PP_2209"}


# --------------------------------------------------------------------------- #
# Sourced values: every number below quotes sha256-pinned mirrored bytes
# --------------------------------------------------------------------------- #
def _paper(
    value: Any, quote: str, *, page: str, note: str | None = None
) -> SourcedValue:
    """Bind a value to a verbatim quote in the pinned ``paper.md`` OCR mirror."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
            page=page,
        ),
    )


def _si(value: Any, quote: str, *, page: str, note: str | None = None) -> SourcedValue:
    """Bind a value to a verbatim quote in the pinned Supplementary Information OCR."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=SI1_MD,
            citation_key=CITATION_KEY,
            sha256=SI1_MD_SHA256,
            method="MinerU OCR of the Supplementary Information PDF (mirror)",
            page=page,
        ),
    )


def _si2(value: Any, quote: str, *, page: str, note: str | None = None) -> SourcedValue:
    """Bind a value to a verbatim sentence of the pinned peer-review file's OCR."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=SI2_MD,
            citation_key=CITATION_KEY,
            sha256=SI2_MD_SHA256,
            method="MinerU OCR of the peer-review file PDF (mirror)",
            page=page,
        ),
    )


def _yunus_si(value: Any, quote: str, *, page: str, note: str) -> SourcedValue:
    """Bind a value to a verbatim passage of the deferred-to Yunus SI (Word document)."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=YUNUS_SI1_DOCX,
            citation_key=YUNUS_CITATION_KEY,
            sha256=YUNUS_SI1_DOCX_SHA256,
            method=(
                "OOXML read of word/document.xml (zipfile + tag strip), NOT OCR: the "
                "artifact is a .docx, so MinerU does not apply"
            ),
            page=page,
        ),
    )


def _yunus_paper(value: Any, quote: str, *, page: str, note: str) -> SourcedValue:
    """Bind a value to a verbatim sentence of the deferred-to Yunus paper's OCR."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=YUNUS_PAPER_MD,
            citation_key=YUNUS_CITATION_KEY,
            sha256=YUNUS_PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
            page=page,
        ),
    )


def _plasmid(value: Any, quote: str, *, note: str | None = None) -> SourcedValue:
    """Bind a value to a verbatim cell of Supplementary Data 3's plasmid table."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=PLASMIDS_XLSX,
            citation_key=CITATION_KEY,
            sha256=PLASMIDS_SHA256,
            method="published Supplementary Data 3 workbook (mirror)",
            page="Supplementary Table 3: List of plasmids used in this study",
        ),
    )


def _arrays(value: Any, quote: str, *, note: str | None = None) -> SourcedValue:
    """Bind a value to a verbatim cell of Supplementary Data 4's CRISPRi array table."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=ARRAYS_XLSX,
            citation_key=CITATION_KEY,
            sha256=ARRAYS_SHA256,
            method="published Supplementary Data 4 workbook (mirror)",
            page=(
                "Supplementary Table 4: List of CRISPRi arrays built during cycles "
                "DBTL1-6"
            ),
        ),
    )


def _source_data(
    value: Any, quote: str, *, page: str, note: str | None = None
) -> SourcedValue:
    """Bind a value to a verbatim cell of the Source Data workbook."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=SOURCE_DATA_REL,
            citation_key=CITATION_KEY,
            sha256=SOURCE_DATA_SHA256,
            method="published Source Data workbook (raw mirror)",
            page=page,
        ),
    )


def _code_release(
    value: Any, quote: str, *, path_in_repo: str, note: str | None = None
) -> SourcedValue:
    """Bind a value to a verbatim line of one mirrored file of the code release.

    The provenance names the mirror path, that file's pinned sha256 and the repository
    commit the bytes came from, so the quote is anchored to bytes a rebuild reproduces
    by :func:`fetch_code_release` rather than to a branch that can move.
    """
    relpath, _, sha256 = CODE_RELEASE_FILES[path_in_repo]
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=relpath,
            citation_key=CITATION_KEY,
            sha256=sha256,
            method=(
                f"the authors' code release (raw mirror): git repository {CODE_REPO} "
                f"at commit {CODE_COMMIT}, file {path_in_repo!r}, archived as "
                f"{CODE_ZENODO_DOI}"
            ),
            page=path_in_repo,
        ),
    )


def _dryad_readme(
    value: Any, quote: str, *, page: str, note: str | None = None
) -> SourcedValue:
    """Bind a value to a verbatim sentence of the deposited Dryad ``README.md``.

    The README is the only released statement of what a campaign-proteome cell IS, and
    it is a manually retrieved artifact, so the provenance names the manual recipe as
    its method rather than claiming a scripted retrieval.
    """
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=DRYAD_README_REL,
            citation_key=CITATION_KEY,
            sha256=DRYAD_README_SHA256,
            method=(
                f"Dryad {DRYAD_DOI} {DRYAD_VERSION} README, retrieved by hand "
                f"({DRYAD_MANUAL_RECIPE})"
            ),
            page=page,
        ),
    )


_METHODS_STRAIN = "Methods, 'Automated transformation of P. putida'"
_METHODS_CULTURE = "Methods, 'Passaging and culturing of P. putida strains'"
_METHODS_STATS = "Methods, 'Statistics & reproducibility'"

_Q_CHASSIS = (
    "The selected chassis strain, P. putida IY1449b, has the in-frame deletions "
    "ΔphaABC, ΔmvaB, ΔhbdH, and 4,538,575Δ86,812 (Δzwf, ΔglZ, and ΔliuC) for improved "
    "isoprenol titers"
)
_Q_CHASSIS_FIG2 = (
    "Validated sgRNA arrays were then dispensed with electrocompetent P. putida "
    "IY1449b (ΔphaABC, ΔmvaB, ΔhbdH, ΔldhA, ΔzwfB, ΔgntZ, and ΔliuC) cells harboring "
    "pIY670 again using the ECHO 550."
)
_Q_SI_TABLE2 = "KT2440 ΔphaABC, ΔmvaB, ∆hbdH, 4,538,575 Δ86,812"
_Q_PATHWAY_PLASMID = (
    "made electrocompetent for transformation with pIY670, harboring the IPP-Bypass "
    "MVA pathway, and selected $( 5 0 \\mu \\mathrm { g } / \\mathrm { m L }$ kanamycin "
    "sulfate) to generate $\\mathbf { I Y 1 4 5 2 b ^ { 3 1 } }$ ."
)
_Q_PATHWAY = (
    "The base pathway (Fig. 1a) is an engineered mevalonate (MVA) pathway with a "
    "promiscuous mevalonate decarboxylase (PMD\\*) from S. cerevisiae capable of "
    "converting mevalonate monophosphate into isopentenyl monophosphate, thereby "
    "bypassing isopentenyl diphosphate (IPP-Bypass)"
)
_Q_PIY670 = "pRK2-Kan-araC-PBAD-MvaSEf-MvaEEf-TrpoH-Ptrc1-O-MKMm-PMDScHKQ-AphA"
_Q_PIY989 = "pRSF1010-Gm-NagR-pNagAa-dCas9-thrLABC-sfGFP"
#: Supplementary Table 3's description of the REPAIRED dCas9 vector. It is the pIY989
#: part string with one part added, ``L7``.
_Q_DBTL3_6_VECTOR = "pRSF1010-Gm-L7-NagR-pNagAa-dCas9-thrLABC-sfGFP"
#: The repair itself, in the Results. "eliminate a redundant linker" is what the main
#: text says; the SI says what was eliminated (see :data:`_Q_SI_L7_REPLACED_L1`).
_Q_VECTOR_REPAIR = (
    "Following DBTL2, we repaired the dCas9 vector to eliminate a redundant linker and "
    "reduce spurious recombination during adaptation, thereby increasing dCas9 fidelity."
)
_Q_DBTL3_REPEAT = (
    "DBTL3 was then repeated with the same sgRNA arrays from DBTL2, with a noted $2 5 "
    "\\%$ improvement in dCas9 fidelity."
)
#: Why the vector identity is a MODELING fact and not a footnote: the authors' own
#: training split is by vector, not by cycle number.
_Q_TRAINED_ON_IMPROVED = (
    "models after DBTL3 were trained only on data from the improved dCas9 plasmid"
)
#: The Methods naming BOTH dCas9 vectors. A third spelling of the repaired one:
#: ``pDBTL3-Template`` here, ``pDBTL3-6_Vector`` in Supplementary Table 3,
#: ``DBTL3-6_Vector`` in Supplementary Table 4's own ``Vector`` cells.
_Q_METHODS_DCAS9_VECTORS = (
    "The dCas9-harboring vectors pIY989 or pDBTL3-Template also expressed sfGFP flanked "
    "by BsaI recognition sites, enabling fluorescent screening of successful "
    "transformants."
)
#: The SI's own statement of which cycles carried the UNrepaired vector.
_Q_SI_DBTL0_2_FAILURE = (
    "DBTL0-2 occurred across homologous linkers that flanked dCas9, resulting in a "
    "plasmid that lacked dCas9 altogether."
)
#: What the repair actually did to the linker, which the main text leaves implicit: L1
#: was REPLACED by L7, not merely deleted.
_Q_SI_L7_REPLACED_L1 = (
    "This failure mode was repaired in DBTL3 onwards by replacing the flexible linker, "
    "“L1”, with a different linker, “L7”, which tended to improve dCas9 fidelity."
)
_Q_SI_REENGINEERED = (
    "The dCas9 plasmid was re-engineered after DBTL2 to improve fidelity."
)
_Q_CULTURE = (
    "Following adaptation, strains were inoculated in triplicate into $1 . 5 \\mathsf "
    "{ m l }$ of M9-NREL media in a 48-well BioLector flower plate without optodes and "
    "gas-permeable sealing foil (Beckman Coulter Life Sciences) to reduce evaporation."
)
_Q_TEMPERATURE = (
    "Cultures were grown at $2 4 ^ { \\circ } \\mathrm { C }$ and shaken at 1000 RPM "
    "without humidity control as batch experiments."
)
_Q_INDUCER = (
    "Isoprenol pathway genes were induced after 8 h by the addition of L-arabinose to a "
    "final concentration of ${ 2 \\mathrm { g } } / { \\mathrm { L } }$ . Following $4 8 "
    "\\mathrm { h }$ of production, cultures were transferred from the 48-well BioLector "
    "plate into a 96-well DWP"
)
_Q_MEDIUM = (
    "M9-NREL medium was selected owing to its prevalence as a baseline $P .$ . putida "
    "production medium."
)
_Q_TRIPLICATE = (
    "All strains were cultured as biological triplicates $\\left( n = 3 \\right)$ ."
)
_Q_ERRORBARS = (
    "With the exception of the box-and-whisker plot in Fig. 4d, all error bars represent "
    "standard deviation."
)
_Q_GCFID = (
    "Isoprenol from BioLector experiments was detected using gas "
    "chromatography-flame ionization detection (GC-FID; Agilent Technologies, Santa "
    "Clara, CA)."
)
_Q_CONTROL_N = (
    "In DBTL0, the control strain was cultured across plates $( n = 1 8 )$ while "
    "subsequent cycles had three control strains per plate $( n = 1 2 )$ )."
)
_Q_TOP3 = (
    "The Top3 method, which is the average MS signal response of the three most intense "
    "tryptic peptides of each identified protein, was used to plot the quantity of "
    "targeted proteins in the samples"
)
_Q_DIANN_DB = (
    "The database used in the DIA-NN search (library-free mode) included the latest P. "
    "putida KT2440 Uniprot proteome FASTA sequences in addition to the protein "
    "sequences of heterologous proteins and common proteomic contaminants."
)
_Q_OTS = (
    "To achieve this, IY1452b strains harboring overexpression candidates, along with "
    "IY1452b ΔPP_0815 strains expressing sgRNA for the various off-target candidates, "
    "were transformed, cultured, and characterized for isoprenol production and "
    "proteomics."
)
_Q_SI_TRIPLICATE = (
    "All strains were cultured in triplicate $( \\mathsf { n } = 3 )$ and error bars "
    "represent standard deviation."
)
_Q_SI_THREE_CULTURES = (
    "These strains were cultured three times owing to poor transformation efficiency."
)
_Q_SI_OTS_BACKGROUND = "sgRNA expressed in IY1449b ΔPP_0815"
_Q_NO_EXCLUSION = (
    "Data used to train the active learning model was filtered according to the method "
    "above; however, no data was excluded in our analysis."
)
#: The three mirrored statements of what the ``pass filter?`` column reports. The DBTL0
#: criteria (target downregulation plus a titer floor), the DBTL1-6 criteria (dCas9
#: expression plus target downregulation) and the Results' summary of the same rule.
_Q_FILTER_RESULTS = (
    "Given the failures observed in downregulating certain genes, we developed a filter "
    "to avoid training the machine learning model on sgRNAs that did not effectively "
    "decrease their POI abundance, which would yield poor predictions and "
    "recommendations. Guides were filtered out from our training set if they (1) had "
    "insufficient downregulation compared to the control (e.g., PP_1023), (2) "
    "downregulated the POI nonspecifically in many other strains (e.g., PP_0582), or "
    "(3) resulted in isoprenol titers below $6 6 . 6 \\mathrm { m g / L }$ (Fig. 3b)."
)
_Q_FILTER_DBTL0 = (
    "In DBTL0, we used proteomics to determine whether an sgRNA downregulated a target "
    "gene. We kept the sgRNAs of strains that satisfied the following three "
    "constraints: (1) below $90 \\%$ of the library mean for the target; (2) in the "
    "bottom quartile of target expression; and (3) isoprenol titer greater than $6 6 . "
    "6 \\mathrm { m g / L }$ (approximately $40 \\%$ of control isoprenol titer). "
    "Filtering resulted in 67 validated sgRNA targets."
)
_Q_FILTER_DBTL1_6 = (
    "To ensure that strains used for modeling express dCas9, we discarded strains with "
    "dCas9 expression below $2 5 \\%$ of the control in any of the replicates. Strains "
    "were discarded if any individual POI level was above $50 \\%$ that of the control "
    "in any of the replicates to ensure that strains used for modeling showed target "
    "downregulation."
)
#: What the owner relayed from the collaborators on 2026-11-17. It is NOT a mirrored
#: statement and is never quoted as one: no sentence of ``paper.md`` or the SI says that
#: the column reports growth or proteomics viability, and the mirrored criteria above
#: name target downregulation, dCas9 expression and a titer floor. It is recorded here
#: because it is what the people who made the column say it means.
PASS_FILTER_OWNER_STATEMENT = (
    "owner, 2026-11-17, relaying the collaborators (not a mirrored source): the boolean "
    "'pass filter?' column is about whether a strain passed QC checks, including "
    "growth, and whether the cells were robust enough to yield viable proteomics data."
)
#: What the authors' reply to Reviewer 2 states about the proteomics replicate
#: structure: one measurement per replicate culture, which is what makes the released
#: paired t-test's n the three cultures of :data:`N_REPLICATES`.
_Q_SI2_ONE_MEASUREMENT_PER_REPLICATE = (
    "Our proteomics data set has a single measurement for each replicate at $\\tan = 4 "
    "8$ hours."
)
_Q_REPORTING_SUMMARY_TRIPLICATE = "All strains were cultured in triplicate."
# --- the four unstored titer panels and the overexpression proteome ------------
_Q_KO_PANEL_DESIGN = (
    "We sought to investigate the presence of off-target gene downregulation amongst "
    "our best-performing sgRNAs by comparing isoprenol titers between pairs of "
    "knockout (KO) strains harboring either a non-target sgRNA or the “target” sgRNA "
    "previously used to downregulate the KO gene"
)
_Q_KO_PANEL_FIG6A = (
    "a Comparison of mean isoprenol production between strains expressing either a "
    "PP_0815-targeting sgRNA or a non-targeting control sgRNA in a knockout "
    "background, demonstrating significant off-target effects of the PP_0815 sgRNA "
    "$\\left( n = 3 \\right)$ ."
)
_Q_KO_PANEL_SI11_TITLE = (
    "Supplementary Figure 11: Comparison of titers between KO strains harboring sgRNAs "
    "and their CRISPRi analogues."
)
_Q_KO_PANEL_SI11 = (
    "Most KO strains performed similarly with the non-target and target sgRNAs, "
    "indicating no obvious off-target effects. The ΔPP_2136, ΔPP_0812, and ΔPP_0813 "
    "strains showed higher performance than their CRISPRi analogues. ΔPP_0815 strains "
    "harboring the PP_0815 sgRNA showed clear increases in titer compared to the "
    "non-target sgRNA."
)
_Q_KO_0812_15_GUIDE = (
    "While most KO strains showed similar titers to their CRISPRi counterparts from "
    "DBTL0 (Supplementary Fig. 11), ΔPP_0815 and ΔPP_0812-15 harboring PP_0815 sgRNA "
    "produced significantly more isoprenol compared to those with non-targeting "
    "guides, indicating that an off-target gene was driving isoprenol production "
    "level (Fig. 6a)."
)
_Q_OXIDASE_COMPLEX = "PP_0815 (subunits of a terminal oxidase complex PP_0812-15)"
_Q_KO_CONSTRUCTION = (
    "Stable gene knockouts were generated from the parent strain IY1449b via a "
    "Cpf1-mediated repair63."
)
_Q_SI_TABLE2_KO_STRAINS = (
    "Supplementary Table 2: List of Pseudomonas putida strains constructed in this "
    "study"
)
_Q_KO_ARRAY_RESULT = (
    "Combining KOs with specific sgRNAs for PP_0528 and PP_0815 further improved titer "
    "to 4-fold that of the control $( 6 5 1 \\mathrm { m g / L } )$ and $12 \\%$ more "
    "isoprenol than the two-sgRNA array in a strain without KOs $( 5 8 0 \\mathrm { m "
    "g / L }$ , $p < 0 . 0 2 )$ , indicating the importance of modulating rather than "
    "deleting certain genes (e.g., off-target or essential) to recapitulate production "
    "phenotypes."
)
_Q_SI_FIG13D = (
    "d) Isoprenol titers of off-target sgRNA strains failed to recapitulate the "
    "observed titer of ΔPP_0815 harboring the PP_0815 sgRNA. At best, the off-target "
    "strains performed as well as the ΔPP_0815 strain harboring non-target sgRNA."
)
_Q_SI_TABLE1_OFFTARGETS = (
    "Supplementary Table 1: sgRNA targets selected to investigate PP_0815 off-target "
    "effects."
)
_Q_OVEREXPRESSION_OPERONS = (
    "These operons, PP_2208- PP_2209 and PP_2791-PP_2794, were amplified along with "
    "the DBTL3 Control Vector using Q5 DNA polymerase (NEB) and oligos with 20 bp ${ } "
    "^ { 5 ^ { \\prime } }$ overhangs."
)
_Q_OVEREXPRESSION_RESULTS = (
    "Specifically, we overexpressed two operons, PP_2791-94 (lvaA-D; levulinic acid "
    "degradation) and PP_2208-09 $( p h n W { \\cdot } X ;$ phosphonoacetalaldehyde "
    "hydrolase) on secondary plasmids and further downregulated 14 potential "
    "off-target candidates using CRISPRi."
)
_Q_OVEREXPRESSION_SALICYLATE = (
    "The vector amplicons, designed for salicylic acid induction of the inserted "
    "genes, were digested with dpnI (Thermo Fisher Scientific), assembled (NEBuilder "
    "HiFi Assembly Cloning Kit, NEB), and, as before, cloned into XL-1-blue competent "
    "cells."
)
_Q_OVEREXPRESSION_CULTURE = (
    "Strains harboring genes informed by Stabl were adapted to M9 medium and cultured "
    "for over $4 8 \\mathrm { h }$ in a Biolector Pro with an RFP control (JBx_266188) "
    "before GC-FID analysis."
)
_Q_OVEREXPRESSION_TRANSFORMED = (
    "Plasmid sequences were verified by whole plasmid sequencing (Primordium Labs) and "
    "ultimately transformed into IY1449b with pIY670 to evaluate the impact of "
    "titrated induction on isoprenol titer."
)
_Q_SI_FIG12_PANELS = (
    "a) Top3 protein abundance of PP_2208-09 (PhnW-X; phosphonoacetylaldehyde "
    "hydrolyase) under various inducer concentrations. Induced expression led to "
    "exceptionally high protein abundance. b) Uninduced expression of PP_2207-08 "
    "yielded marginally more isoprenol compared to an RFP control c) Top3 protein "
    "abundance of PP_2791-94 (levulinic acid degradation pathway LvaA-D) under various "
    "induction concentrations."
)
#: The verbatim line of the code release's Supplementary Figure 12 notebook that gives
#: the inducer dose its unit. It occurs once in each of the notebook's four figure
#: cells, which plot the titer and the per-protein table of each overexpression label.
_Q_CODE_INDUCER_UM = (
    'df["Strain_Conc"] = df["Strain"] + ": " + '
    'df["Inducer concentration"].astype(str) + " µM"'
)
#: How many of the notebook's cells carry that line: one per published panel (12a-d).
CODE_INDUCER_UM_CELLS = 4
_Q_SI_FIG12_UNINDUCED = (
    "Uninduced expression, however, showed a $\\sim 1 0 \\%$ increase in titer "
    "compared to the RFP control."
)
_Q_SI_FIG10_LEVULINATE = (
    "Finally, phnX is a phosphonoacetaldehyde hydrolase while PP_2793-94 encodes "
    "proteins in the levulinate degradation pathway."
)
_Q_PSTABL1_PLASMID = "pRSF1010-Gm-NagR-PP_2791-94"
_Q_PSTABL2_PLASMID = "pRSF1010-Gm-NagR-PP_2208-09"
_Q_RFP_CONTROL_PLASMID = "pRSF1010-Gm-mCherry"
_Q_SI_FIG15_TITLE = (
    "Supplementary Figure 15: Levels of heterologous pathway proteins in the controls "
    "across all DBTL cycles as determined by the Top3 Method"
)
_Q_SI_FIG15 = (
    "Pathway proteins typically followed a similar rank-order trend with PMD\\* being "
    "the highest expressed followed by mvaE. MvaS was typically the lowest expression "
    "protein in the pathway. Owing to its toxicity, expression of dCas9 was kept "
    "comparatively low. Error bars represent standard deviation."
)

# --- the deposited Dryad campaign proteome -----------------------------------
CAMPAIGN_TOP3 = _dryad_readme(
    CAMPAIGN_MEASUREMENT_TYPE,
    "All other table values: (float): Percentage of the proteome for the specific "
    "protein as calculated by the Top3 peptide absolute protein quantification method "
    "as detailed in Ahrne et al. 2013 (DOI:10.1002/pmic.201300135), consisting of the "
    "average signal response of the three most intense tryptic peptides for each "
    "protein. When the protein is not detected or is detected with fewer than three "
    "peptides the field is left blank (nan).",
    page=(
        "README, 'Files and variables', "
        "CRISPRi_automation_Pputida_proteomic_Top3_peptide_quantification_method_data"
        ".csv"
    ),
    note="what one stored abundance IS: the PERCENT of the proteome one released "
    "culture's Top3 signal accounts for. The 'mean' of the tag is the mean over the "
    "three most intense PEPTIDES, which is what this sentence defines, and no culture "
    "averaging is in it: the deposited matrix releases one row per CULTURE "
    "(1,497 rows), so a record is one culture with n_replicates = 1 per key and no SE, "
    "and the per-strain-cycle mean is a modeling-time derivation over its 3 or 6 "
    f"records. The panel family's {PROTEOME_MEASUREMENT_TYPE} is the raw Top3 signal of "
    "a different sheet, so the two are different measurement_types and never pooled",
)
CAMPAIGN_BLANK_IS_ABSENT = _dryad_readme(
    "not_detected_or_fewer_than_three_peptides",
    "When the protein is not detected or is detected with fewer than three peptides "
    "the field is left blank (nan).",
    page=(
        "README, 'Files and variables', "
        "CRISPRi_automation_Pputida_proteomic_Top3_peptide_quantification_method_data"
        ".csv"
    ),
    note="the sourced rule for the blank cells: a blank is an ABSENT measurement, not "
    "a zero, so a protein blank in the culture a record IS carries no key in that "
    "record, and the key sets of two cultures of one strain-cycle differ by exactly "
    "which proteins each culture detected. A released 0 is a different cell and is kept "
    "verbatim",
)
CAMPAIGN_ACCESSION_KEYS = _dryad_readme(
    "uniprot_accession",
    "All other column headers: Uniprot accession IDs",
    page=(
        "README, 'Files and variables', "
        "CRISPRi_automation_Pputida_proteomic_Top3_peptide_quantification_method_data"
        ".csv"
    ),
    note="why this family needs a UniProt-accession crosswalk where the panel family "
    "needs reconcile_locus_tags: the campaign matrix is keyed by ACCESSION and the "
    "panel sheet by gene symbol / locus tag",
)
CAMPAIGN_TITER_IN_MG_PER_L = _dryad_readme(
    DRYAD_TITER_UNIT,
    "The file also contains the isoprenol titer measured in mg/L for each line.",
    page=(
        "README, 'Files and variables', "
        "CRISPRi_automation_Pputida_proteomic_Top3_peptide_quantification_method_data"
        ".csv"
    ),
    note="the Dryad table restates the Source Data's titer per CULTURE; it is read "
    "only as the cross-source oracle of the titer family and is never stored twice",
)
CAMPAIGN_LINE_COLUMN_RULE = _dryad_readme(
    "Line_name",
    "Line: (str) The line name with the replicate ID removed",
    page=(
        "README, 'Files and variables', "
        "CRISPRi_automation_Pputida_proteomic_Top3_peptide_quantification_method_data"
        ".csv"
    ),
    note="MEASURED DEVIATION FROM THIS SENTENCE, which is why the strain key is "
    "derived from Line_name and not from Line: in DBTL6 every Line cell carries a "
    "PRT1093_ prefix that its Line_name does not (177 non-control and 12 control rows, "
    "measured 2026-10-09), so Line is not Line_name minus the replicate id there. "
    "PRT1093 appears in no mirrored byte of this paper, so it is recorded and not "
    "typed as a perturbation",
)
CAMPAIGN_GENE_LIST_IS_THE_LINE = _dryad_readme(
    "Line",
    "Genes_targeted_for_CRISPRi:(str)A list of genes targeted for CRISPR interference "
    "(CRISPRi) for each line in the experiment.",
    page=(
        "README, 'Files and variables', "
        "CRISPRi_automation_Pputida_proteomic_metadata.csv"
    ),
    note="measured on the pinned bytes, the column is not a list but the Line cell "
    "verbatim (1,407 of 1,407 non-control rows, and the 12 DBTL6 control rows); it is "
    "blank for the 78 control rows of DBTL0-5. It is asserted against Line and carries "
    "nothing the construct name does not",
)

# --- the released differential proteomics (the fold-change family) -------------
_Q_FIG5B = (
    "b Statistically significant Log2(Fold-change) values (paired two-tailed "
    "Student’s $T -$ test, $p { < } 0 . 0 5 )$ for selected sgRNAs of electron "
    "transport chain complexes and selected proteins from the TCA cycle. POI "
    "$\\mathsf { L o g } _ { 2 } \\mathsf { F C }$ cells are bolded. Source data are "
    "provided in the Source Data file."
)
_Q_SI_FIG9_TITLE = (
    "Supplementary Figure 9: Heatmaps of relevant pathways among best performing "
    "sgRNAs compared to the non-target control strain"
)
_Q_FIG6B = (
    "b Volcano plots of two KO strains, ΔPP_0812 and ΔPP_0815, showing "
    "fold-change differences in global protein expression with a target vs. non-target "
    "sgRNA."
)
_Q_FIG6B_BOTH_DELETIONS = (
    "Furthermore, both deletion strains displayed broad changes in the proteome that "
    "were not reflected in other cytochrome ${ \\mathsf { b o } } _ { 3 }$ subunit "
    "deletions when comparing non-target and target sgRNAs (e.g., ΔPP_0812) "
    "(Fig. 6b)."
)
_Q_STATS_TTEST = (
    "Where applicable, statistical significance was determined using a paired "
    "Student’s T-test, where $p { < } 0 . 0 5$ ."
)
_Q_SI_FIG10_TITLE = (
    "Supplementary Figure 10: Heatmap of significantly changed proteins present in all "
    "25 best performing CRISPRi strain"
)
_Q_SI_FIG10 = (
    "Depicts the protein levels that were significantly changed (paired two-tailed "
    "Student’s T-test, $\\mathsf { p } < 0 . 0 5$ ) across 25 of the best "
    "performing sgRNA combinations."
)

CHASSIS_GENOTYPE = _paper(
    "KT2440 ΔphaABC, ΔmvaB, ΔhbdH, 4,538,575Δ86,812 (Δzwf, ΔglZ, ΔliuC)",
    _Q_CHASSIS,
    page=_METHODS_STRAIN,
    note="the Methods list; the Fig. 2 caption gives a DIFFERENT list for the same "
    "strain (ΔldhA present, zwf/glZ written zwfB/gntZ) and is recorded beside it",
)
CHASSIS_GENOTYPE_FIG2 = _paper(
    "KT2440 ΔphaABC, ΔmvaB, ΔhbdH, ΔldhA, ΔzwfB, ΔgntZ, ΔliuC",
    _Q_CHASSIS_FIG2,
    page="Fig. 2 caption",
    note="the only statement that names ΔldhA and that spells zwfB / gntZ; the stated "
    "86,812 bp span contains PP_4042 (zwfB), PP_4043 (gntZ) and PP_4066 (liuC) while "
    "the bare symbol zwf resolves to PP_5351 outside it, which is what identifies the "
    "Methods' zwf as zwfB",
)
CHASSIS_GENOTYPE_SI = _si(
    "KT2440 ΔphaABC, ΔmvaB, ∆hbdH, 4,538,575 Δ86,812",
    _Q_SI_TABLE2,
    page="Supplementary Table 2: List of Pseudomonas putida strains constructed in "
    "this study (IY1449b, JBx_273364)",
)
PRODUCTION_STRAIN_SOURCE = _paper(
    PRODUCTION_STRAIN,
    _Q_PATHWAY_PLASMID,
    page=_METHODS_STRAIN,
    note="IY1452b IS IY1449b carrying pIY670, so the pathway is a perturbation on the "
    "IY1449b background rather than part of the background",
)
PATHWAY_SOURCE = _paper(
    "isoprenol via the IPP-bypass mevalonate pathway",
    _Q_PATHWAY,
    page="Methods, 'Pathway overview'",
)
PIY670_PARTS = _plasmid(
    _Q_PIY670,
    _Q_PIY670,
    note="the part order is what the operon reading below is read from: araC-PBAD "
    "drives MvaSEf and MvaEEf up to the TrpoH terminator, and Ptrc1-O drives MKMm, "
    "PMDScHKQ and AphA. The source does not draw the operon boundaries in prose",
)
DCAS9_SOURCE = _plasmid(
    "dCas9",
    _Q_PIY989,
    note="the CRISPRi vector pIY989 / pDBTL3-6_Vector; the sgRNA array replaces the "
    "sfGFP placeholder. The spacer sequences are NOT released in any mirrored file "
    "(Supplementary Data 2's PP_*_gRNA oligos are the Cpf1 knockout guides, paired "
    "with PP_*_Repair oligos), so CrisprConstruct.guide_sequence stays None",
)
#: The two dCas9 vectors, named by the Methods. This is the statement that there are
#: exactly two of them, which is what makes the per-cycle ``Vector`` column complete.
DCAS9_VECTORS_NAMED = _paper(
    ("pIY989", "pDBTL3-Template"),
    _Q_METHODS_DCAS9_VECTORS,
    page="Methods, 'Automated construction of sgRNA arrays'",
    note="the Methods name TWO dCas9-harboring vectors and no third. The repaired one "
    "is spelled three ways across the release: 'pDBTL3-Template' here, "
    "'pDBTL3-6_Vector' in Supplementary Table 3 and 'DBTL3-6_Vector' in Supplementary "
    "Table 4's own Vector cells. The stored effector_vector_name is Supplementary "
    "Table 4's cell verbatim, because that is the cell that says which vector an array "
    "was built in; effector_vector_accession is what ties the three spellings together",
)
#: WHY the vector is on the record: the repair, and the authors' own training split.
DCAS9_VECTOR_REPAIR = _paper(
    "repaired after DBTL2",
    _Q_VECTOR_REPAIR,
    page="Results, 'Active learning driven DBTL cycles'",
    note=f"the repair is also why the cycle is not a substitute for the vector: "
    f"'{_Q_DBTL3_REPEAT}' -- DBTL3 re-measured DBTL2's own arrays in the repaired "
    f"vector, so the SAME array is two different materials across the two cycles. And "
    f"the authors split their own training set by vector, not by cycle: "
    f"'{_Q_TRAINED_ON_IMPROVED}'",
)
#: What the repair DID, from the SI, which is the only mirrored sentence that reconciles
#: "eliminate a redundant linker" with a released name that GAINS a part.
DCAS9_VECTOR_LINKER = _si(
    "L1 replaced by L7",
    _Q_SI_L7_REPLACED_L1,
    page="Supplementary Figure 5 caption: Modes of CRISPRi failure across DBTL cycles",
    note="the main text says the repair 'eliminate[d] a redundant linker' while the "
    f"repaired plasmid's released description ADDS a part: '{_Q_PIY989}' becomes "
    f"'{_Q_DBTL3_6_VECTOR}'. This SI sentence settles it as a REPLACEMENT, L1 -> L7, "
    "and the oligonucleotide workbook si/si5.xlsx (self-titled 'Supplementary Table 2', "
    "the contents list's 'Supplementary Data 2') carries the Linker7_Insert_F / "
    "Linker7_Insert_R pair that built it plus the flanking Linker7_F / Linker7_R "
    "primers; what the insert's bases ARE is settled against the deferred-to paper in "
    "DCAS9_VECTOR_L7_PARTS. "
    "What no mirrored file states is where L1 sat in pIY989's part string, since that "
    "description names no linker at all, so the stored fact is the two released vector "
    "NAMES and their accessions, never a reconstructed part order",
)
#: WHAT ``L7`` is, from the paper Carruthers' own Supplementary Reference 1 defers to.
#: This is the only statement in either mirror that gives the linker parts, and the
#: Carruthers insert oligos decompose into them exactly (see the module docstring).
DCAS9_VECTOR_L7_PARTS = _yunus_si(
    ("7S_L", "7P_A", "7P_L", "7S_A"),
    "Prefix and suffix linkers are synthesized as pairs of oligos, with six pairs of "
    "linkers available (see the table below). Each prefix and suffix linker pair "
    "features complementary overhang sequences.",
    page="Supplementary Note 2, the prefix/suffix linker oligo table",
    note="MEASURED on the pinned bytes of both papers: Carruthers' Linker7_Insert_F is "
    "CAATTGAGG + 7S_L at [9:46) + 7P_A at [46:58) + GTCCGCTTATCG, and Linker7_Insert_R "
    "is CGATAAGC + 7P_L at [8:45) + 7S_A at [45:57) + CGAGCCTCAATTG, each reassembling "
    "to the released oligo byte for byte; the union of the four linker-7 hits covers 53 "
    "of 70 bases and the 17 flanking bases are the annealing sites of Carruthers' own "
    "Linker7_F / Linker7_R primers. The match is UNIQUE: 24 Yunus linker oligos searched "
    "both ways against 104 Carruthers oligos give 8 hits, all linker 7. The table "
    "numbers linkers 1, 2, 3, 5, 6, 7 with no 4, and every 12 nt adapter is the exact "
    "reverse complement of its 37 nt long oligo's bases 4 to 16, leaving a 4 nt 5' "
    "overhang. THAT CARRUTHERS' 'L1' IS THIS TABLE'S LINKER 1 IS A HYPOTHESIS and not a "
    "measurement: no Linker1_* oligo exists in Carruthers, this document never uses the "
    "L<n> notation, and Storch 2015 (the cited BASIC standard) is in neither mirror nor "
    "Zotero and is not open access, so nothing in our files states the identity",
)
#: The owner's authorization for the one released cell this loader does not store,
#: verbatim and dated. It is NOT a mirrored source and is never quoted as one.
DCAS9_VECTOR_ACCESSION_CORRECTION_SIGNOFF = (
    'owner, 2026-12-20: "anything proven wrong needs to be corrected. I do want to '
    'update."'
)
#: The whole of that correction: ``(Supplementary Table 3 plasmid name, its released
#: accession) -> the accession stored instead``. Exactly one entry, so a release whose
#: cell is some third accession is not corrected silently, and the L4 vector rule
#: re-derives the stored pairs from the released table through this mapping, so a stored
#: accession that is neither the released one nor this one fails.
DCAS9_VECTOR_ACCESSION_CORRECTIONS: dict[tuple[str, str], str] = {
    ("pIY989", "JBx_249165"): "JBx_249567"
}
#: The cross-reference the two sources disagreed on, now RESOLVED: the full account of
#: the correction, its three sources and the authorization it was made under.
DCAS9_VECTOR_ACCESSION_DISAGREEMENT = _yunus_paper(
    "JBx_249567",
    "Hybridized oligo was digested with BsaI (New England Biolabs) and ligated to "
    "PaqCI-digested pIY993 plasmid (JBx_249165). The resulting plasmid was digested with "
    "BsaI and cloned into pIY989 plasmid (JBx_249567).",
    page="Methods, 'CRISPRi-mediated gene downregulation'",
    note="the stored effector_vector_accession for pIY989 is JBx_249567 and NOT "
    "Carruthers Supplementary Table 3's own cell, JBx_249165, which is proven wrong and "
    f"is corrected on the owner's authorization -- {DCAS9_VECTOR_ACCESSION_CORRECTION_SIGNOFF} "
    "The released cell is kept and not erased: it is Dcas9Vector.released_accession, it "
    "is printed beside the stored accession in preprocess/dcas9_vector.csv, and the L4 "
    "vector rule re-reads it from the pinned workbook and states the substitution in "
    "its verdict. Yunus disagrees with it in three places: its Supplementary Table S6 "
    "gives pIY989 the accession JBx_249567 and gives JBx_249165 to pIY993 "
    "('pJET-J23119-sfGFP-dCas9 handle and terminator'), and this Methods sentence "
    "agrees with that table. Measured on the pinned bytes the two tables otherwise "
    "agree: 229 Carruthers rows carry an accession, 475 Yunus rows do, 192 accessions "
    "are shared and exactly ONE is assigned to a different plasmid, this one. The two "
    "sources AGREE on pIY989's part string, so only the accession differs. Both "
    "statements stay recorded, as with the IY1449b genotype, but unlike that case the "
    "tie IS broken, by the registry the Carruthers "
    "data-availability statement itself names. Its public folder 'Yunus et al. 2024' "
    "(id 855) deposits each plasmid twice, under its lab name and its accession, at "
    "adjacent part ids with the same summary: JPUB_024312 'JBEI-249165' and "
    "JPUB_024313 'pIY993' both summarized 'pJET-Carb-J23119-sfGFP-sgRNA', while "
    "JPUB_024314 'JBEI-249567' and JPUB_024315 'pIY989' both carry pIY989's part "
    "string. Accession 249165's own entry therefore describes a pJET-Carb sgRNA "
    "cloning vector and not the pRSF1010 dCas9 destination vector, which decides it "
    "without the pairing argument; the pairing holds for 67 of the 71 "
    "accession-named entries in that folder. Three statements against one cell",
)
#: Which cycles carried the UNrepaired vector, from the SI. DBTL0 is inside the span.
DCAS9_VECTOR_PRE_REPAIR_CYCLES = _si(
    "DBTL0-2",
    _Q_SI_DBTL0_2_FAILURE,
    page="Supplementary Figure 5 caption: Modes of CRISPRi failure across DBTL cycles",
    note=f"grouped with '{_Q_SI_REENGINEERED}'. Supplementary Table 4 independently "
    "releases pIY989 for all 120 of its DBTL1 and DBTL2 arrays, so the two agree "
    "wherever they overlap. They do NOT agree on DBTL0 because Supplementary Table 4 "
    "does not cover DBTL0 at all, and Supplementary Table 3's 125 DBTL0 single-guide "
    "plasmids carry their OWN names and accessions with no Vector column, so no "
    "released cell states a vector for a DBTL0 culture. The DBTL0 records therefore "
    "leave effector_vector_name None and the absence is ledgered with this quote",
)
MEDIUM = _paper(
    "M9-NREL",
    _Q_MEDIUM,
    page=_METHODS_CULTURE,
    note="served as the shared media.M9_NREL_CARRUTHERS2025 object, whose Teknova "
    "T1001 trace-metal amount is an open gap recorded in media.py",
)
TEMPERATURE_C = _paper(24.0, _Q_TEMPERATURE, page=_METHODS_CULTURE)
DURATION_HOURS = _paper(48.0, _Q_INDUCER, page=_METHODS_CULTURE)
CULTURE_FORMAT = _paper(
    {
        "vessel": "48-well BioLector flower plate",
        "working_volume_ul": 1500.0,
        "shaking_rpm": 1000.0,
    },
    _Q_CULTURE,
    page=_METHODS_CULTURE,
    note="the vessel, 1.5 mL working volume, 1000 RPM shaking and 48 h endpoint are "
    "CultureEnvironment fields, and ProductTiterExperiment.environment is now annotated "
    "CultureEnvironment, so production_environment() carries them on the record; the "
    "proteome family's slot is still Environment, which drops them on dump",
)
AEROBICITY = _paper(
    "aerobic",
    _Q_CULTURE,
    page=_METHODS_CULTURE,
    note="a flower plate shaken at 1000 RPM under a gas-permeable seal, the standard "
    "aerobic configuration; the source never uses the word",
)
INDUCER_G_PER_L = _paper(2.0, _Q_INDUCER, page=_METHODS_CULTURE)
N_REPLICATES = _paper(
    3,
    _Q_TRIPLICATE,
    page=_METHODS_STATS,
    note="biological triplicates, which is the size of a REPLICATE GROUP and not a "
    "record's n_samples: one record is one released culture and carries n_samples = 1. "
    "Seven (construct, cycle) strains were cultured six times and the rest three "
    "times, measured on the pinned workbook, and the group a record belongs to is "
    "recovered from its genotype plus its replicate_id",
)
UNCERTAINTY = _paper(
    "sample_sd",
    _Q_ERRORBARS,
    page=_METHODS_STATS,
    note="the uncertainty of an AGGREGATE: the sample SD across a group's replicate "
    "cultures, which is what each phenotype_reference stores (so SE = SD / sqrt(n)). A "
    "record is one culture and carries no uncertainty, because one measurement has no "
    "dispersion; Fig. 4d is the one box-and-whisker panel and this loader reads no "
    "value from it",
)
FOLD_CHANGE_N_REPLICATES = _si2(
    3,
    _Q_SI2_ONE_MEASUREMENT_PER_REPLICATE,
    page="Peer review file, reply to Reviewer 2, point 4",
    note="the replicate count behind one released log2 fold change and its paired "
    "two-tailed t-test, sourced from a PROTEOMICS statement rather than from the titer "
    f"triplicate sentence: the authors state '{_Q_SI2_ONE_MEASUREMENT_PER_REPLICATE}', "
    f"so the pairs the test runs over are the cultures of '{_Q_TRIPLICATE}' "
    f"(Methods, 'Statistics & reproducibility'), restated in the Reporting Summary as "
    f"'{_Q_REPORTING_SUMMARY_TRIPLICATE}'. Neither the Fig. 5b nor the Fig. 6b caption "
    "prints an n for the contrast, and the measured per-culture releases agree: the "
    f"off-target panel sheet carries 3 replicates per sample and {DRYAD_TOP3_FILENAME} "
    "carries 3 cultures for 461 of the 465 campaign strain-cycles",
)
PASS_FILTER = _paper(
    "crispri_training_filter",
    _Q_FILTER_RESULTS,
    page="Results, 'Rapid characterization of isoprenol production and gene "
    "downregulation'",
    note="what the released 'pass filter?' column reports, in the paper's own words: a "
    "guide fails on insufficient target downregulation, on nonspecific downregulation "
    "of the POI in other strains, or on an isoprenol titer below 66.6 mg/L. The "
    f"DBTL0 criteria are stated as '{_Q_FILTER_DBTL0}' and the DBTL1-6 criteria as "
    f"'{_Q_FILTER_DBTL1_6}'. SEPARATELY, and not from any mirrored byte, "
    f"{PASS_FILTER_OWNER_STATEMENT} The column is carried in "
    "preprocess/pass_filter.csv per CULTURE (it is released per row and is measured "
    "constant within every strain-cycle group) and is not on the record: it is a QC "
    "flag about a strain, and the paper is explicit that it shaped only model training "
    f"('{_Q_NO_EXCLUSION}')",
)
QUANTIFICATION = _paper(
    "GC-FID", _Q_GCFID, page="Methods, 'Quantification of isoprenol using GC-FID'"
)
CONTROL_N = _paper(
    {"DBTL0": 18, "DBTL1-6": 12},
    _Q_CONTROL_N,
    page="Fig. 2 caption",
    note="the control cultures per cycle; they are the per-cycle phenotype_reference, "
    "not records",
)
TOP3 = _paper(
    PROTEOME_MEASUREMENT_TYPE,
    _Q_TOP3,
    page="Methods, 'Proteomics analysis'",
    note="what one stored abundance IS: the Top3 signal of ONE released replicate. The "
    "'mean' of the tag and of the released column name Top_3pep_counts_mean is the mean "
    "over the three most intense PEPTIDES, which is what this sentence defines, and no "
    "replicate averaging is in it: the sheet releases one cell per (sample, protein, "
    "replicate) and all 60 (sample, replicate) blocks carry 1,503 rows (measured on the "
    "pinned workbook). A record is therefore one (sample, replicate) with "
    "n_replicates = 1 per key and no SE, and the per-sample mean is a modeling-time "
    "derivation over the three records of that sample",
)
DIANN_DATABASE = _paper(
    "P. putida KT2440 UniProt proteome + heterologous proteins + common contaminants",
    _Q_DIANN_DB,
    page="Methods, 'Proteomics analysis'",
    note="the sourced reason non-host keys appear in the released abundance table and "
    "are dropped from the per-record abundance map",
)
PROTEOME_PANEL_BACKGROUND = _paper(
    f"{PRODUCTION_STRAIN} Δ{PROTEOME_BACKGROUND_DELETION}",
    _Q_OTS,
    page="Results, 'Investigating off-target effects by candidate sgRNAs via gene "
    "knockout'",
    note="the SI caption writes the same strain as the chromosomal designation "
    f"'{_Q_SI_OTS_BACKGROUND}'; both mean IY1449b ΔPP_0815 carrying pIY670, since "
    "Supplementary Fig. 13d reports isoprenol titers for these strains",
)
PROTEOME_N_REPLICATES = _si(
    3,
    _Q_SI_TRIPLICATE,
    page="Supplementary Figure 13 caption",
    note="the size of a replicate GROUP, not a record's n_replicates: every released "
    "sample of this panel carries exactly 3 replicates (measured) and each one is its "
    "own record with n_replicates = 1 per key",
)
PROTEOME_REPEATED_CULTURES = _si(
    3,
    _Q_SI_THREE_CULTURES,
    page="Supplementary Figure 13 caption",
    note="why PP_0977 and PP_1638 appear as several samples: each is an independent "
    "culture of the same genotype, so its three replicates are three records of their "
    "own and the released sample name rides each record's replicate_id, which is the "
    "only thing that keeps two cultures of one genotype apart",
)
NO_EXCLUSION = _paper(
    True,
    _Q_NO_EXCLUSION,
    page=_METHODS_STATS,
    note="the authors' pass/fail CRISPRi filter shaped model training only, which is "
    "why every released culture becomes a record and the flag is carried in preprocess/",
)

KO_PANEL_DESIGN = _paper(
    {"arms": [ARM_KO_TARGET, ARM_KO_NONTARGET]},
    _Q_KO_PANEL_DESIGN,
    page="Results, 'Investigating off-target effects by candidate sgRNAs via gene "
    "knockout'",
    note="what the two new Figure 6a arms ARE: a KO strain carrying the sgRNA that "
    "previously knocked the SAME gene down (Target), and the same KO strain carrying "
    "a non-targeting sgRNA (Non-target), which perturbs no gene and is the reference. "
    "The sheet's third arm, CRISPRi, is the un-deleted knockdown strain and is a "
    "re-export of Figure 4b",
)
KO_PANEL_N = _paper(
    3,
    _Q_KO_PANEL_FIG6A,
    page="Fig. 6 caption",
    note="the Supplementary Fig. 11 caption restates it as "
    f"'{_Q_SI_TRIPLICATE}', and Supplementary Figure 11 is row-for-row identical to "
    "Figure 6a on the pinned bytes",
)
KO_MULTI_GENE_GUIDE = _paper(
    {"PP_0812-15": "PP_0815"},
    _Q_KO_0812_15_GUIDE,
    page="Results, 'Investigating off-target effects by candidate sgRNAs via gene "
    "knockout'",
    note="the ONE multi-gene KO background of Figure 6a whose Target sgRNA the "
    "released sheet does not name: no plasmid of Supplementary Data 3 carries a "
    "PP_0812-15 spacer and Supplementary Data 2's only PP_0812-15 entry is the Cpf1 "
    "PP_0812-15_Repair oligo, so this sentence is the sole statement of it. A new "
    "multi-gene background absent from this map stops the build",
)
OXIDASE_COMPLEX = _paper(
    {"PP_0812-15": ("PP_0812", "PP_0813", "PP_0814", "PP_0815")},
    _Q_OXIDASE_COMPLEX,
    page="Results, 'Rapid characterization of isoprenol production and gene "
    "downregulation'",
    note="what the hyphen in a PP_xxxx-yy designation means: an inclusive locus-number "
    "range. Supplementary Table 5 corroborates the four members by building "
    "IY1449b ΔPP_0812-15 as PP_0813-15 deleted from IY1449b ΔPP_0812",
)
KO_STRAIN_CONSTRUCTION = _paper(
    "Cpf1-mediated recombineering from IY1449b",
    _Q_KO_CONSTRUCTION,
    page="Methods, 'Generation of stable gene knockouts'",
    note="every KO background of Figure 6a and Figure 6d is a row of Supplementary "
    f"Table 2 ('{_Q_SI_TABLE2_KO_STRAINS}'); the JBEI part id of each is carried in "
    "preprocess/ko_backgrounds.csv rather than on the perturbation, so a deletion "
    "object built here is bit-identical to the PP_0815 deletion the proteome family "
    "already stores",
)
KO_ARRAY_RESULT = _paper(
    {"PP_0368_PP_0812-15_KO with PP_0528_PP_0815": 651.0, "PP_0528_PP_0815": 580.0},
    _Q_KO_ARRAY_RESULT,
    page="Results, 'Investigating off-target effects by candidate sgRNAs via gene "
    "knockout'",
    note="the Results text's own integer mg/L for one NEW Figure 6d record and one "
    "already-stored Figure 4b array, which is the cross-source oracle for this panel",
)
OFFTARGET_TITER_SOURCE = _si(
    OFFTARGET_CANDIDATE_TARGETS,
    _Q_SI_FIG13D,
    page="Supplementary Figure 13 caption, panel d",
    note="the titer arm of exactly the panel whose proteome is "
    f"{SHEET_PROTEOME}: 20 released groups, 18 off-target sgRNAs over the "
    f"{OFFTARGET_CANDIDATE_TARGETS} targets of Supplementary Table 1 "
    f"('{_Q_SI_TABLE1_OFFTARGETS}') plus the Target and Non-Target anchors",
)
OVEREXPRESSION_OPERON_SOURCE = _paper(
    OVEREXPRESSION_OPERONS,
    _Q_OVEREXPRESSION_OPERONS,
    page="Methods, 'Overexpression of candidate genes'",
    note="the loci are PP_2208-PP_2209 and PP_2791-PP_2794. The Source Data labels the "
    f"second strain '{OVEREXPRESSION_SHEET_LABELS['pSTABL2']}', a digit transposition "
    "contradicted by five mirrored statements: this sentence, the Results' "
    f"'{_Q_OVEREXPRESSION_RESULTS}', the Supplementary Fig. 12 caption's panels c and "
    "d, the Supplementary Fig. 10 caption's levulinate note, and Supplementary Data "
    "3's own plasmid composition. The measured proteome of the same samples proves it",
)
OVEREXPRESSION_NATIVE_COPIES = _paper(
    PRODUCTION_STRAIN,
    _Q_OVEREXPRESSION_TRANSFORMED,
    page="Methods, 'Overexpression of candidate genes'",
    note="the overexpression strains are IY1449b carrying pIY670 (so the five pathway "
    "perturbations stand) plus an extra plasmid-borne copy of a NATIVE operon, which "
    "is a GeneAdditionPerturbation with is_heterologous=False and the locus tag of the "
    "real gene",
)
PSTABL1_PLASMID = _plasmid(
    _Q_PSTABL1_PLASMID,
    _Q_PSTABL1_PLASMID,
    note="Supplementary Data 3 row pSTABL1 / JBx_273326. The plasmid NAMES are swapped "
    "between this table and the Source Data, which labels its pSTABL1 samples "
    f"'{OVEREXPRESSION_SHEET_LABELS['pSTABL1']}' and measures PP_2208 and PP_2209 in "
    "them. Neither name is stored on a perturbation: what is stored is the operon the "
    "sample's own measured proteome names",
)
PSTABL2_PLASMID = _plasmid(
    _Q_PSTABL2_PLASMID,
    _Q_PSTABL2_PLASMID,
    note="Supplementary Data 3 row pSTABL2 / JBx_273327; the mirror image of the "
    "swap recorded on PSTABL1_PLASMID",
)
RFP_CONTROL_PLASMID = _plasmid(
    _Q_RFP_CONTROL_PLASMID,
    _Q_RFP_CONTROL_PLASMID,
    note="Supplementary Data 3 row pTE519 / JBx_266188, the 'RFP control (JBx_266188)' "
    f"of '{_Q_OVEREXPRESSION_CULTURE}'. It is the overexpression panel's Control "
    "group, which is a phenotype_reference and therefore carries no genotype, so the "
    "mCherry marker is recorded here rather than typed as a perturbation",
)
OVEREXPRESSION_DURATION_GAP = _paper(
    None,
    _Q_OVEREXPRESSION_CULTURE,
    page="Methods, 'Overexpression of candidate genes'",
    note="the overexpression panel's own culturing sentence states the endpoint as "
    "'over 48 h' while the shared culturing Methods state 'Following 48 h of "
    "production', so duration_hours is a typed ProvenanceGap on these records rather "
    "than the shared 48.0. Everything else these records carry (M9-NREL, 24 C, the "
    "flower plate, the L-arabinose induction) the sentence leaves to the shared "
    "protocol and does not contradict",
)
INDUCER_COMPOUND = _paper(
    "salicylic acid",
    _Q_OVEREXPRESSION_SALICYLATE,
    page="Methods, 'Overexpression of candidate genes'",
    note="the inducer of the two overexpression vectors, as the Methods name it. It "
    "resolves through the compound-identity table as the LABEL 'salicylic acid' with a "
    "typed gap on its InChIKey: the table's nearest row is the anion 'salicylate', and "
    "the acid and its conjugate base are not the same chemical entity, so no "
    "identifier is asserted for the species the Methods name",
)
INDUCER_UNIT = _code_release(
    ConcentrationUnit.micromolar,
    _Q_CODE_INDUCER_UM,
    path_in_repo=CODE_FIG_S12_NB,
    note="the UNIT of Supplementary Figure 12's 'Inducer concentration' column, which "
    "the Source Data releases as bare numbers (31.25 to 1000). The authors' own figure "
    "code labels every tick of both panels with that column's value followed by ' "
    f"µM', in four cells of {CODE_FIG_S12_NB}: one per published panel, reading "
    f"{', '.join(sorted({*CODE_PSTABL_TITER.values(), *CODE_PSTABL_PROTEOME.values()}))}"
    ". Those four tables are row-for-row re-exports of "
    "the two Source Data sheets this loader reads, which "
    ":func:`assert_overexpression_unit_source` proves cell by cell (48 and 144 rows), "
    "so the unit belongs to the same numbers. BEFORE 2026-11-25 the six induced levels "
    "of both panels were dropped by a rule named "
    "``inducer_concentration_has_no_released_unit`` (#1064, #1200 item 3), because the "
    "unit appears in no mirrored PDF or workbook: 'salicyl' occurs once in paper.md "
    "(the Methods sentence, with no dose), 'inducer' once in si1.md (the Supplementary "
    "Fig. 12 caption's 'under various inducer concentrations', with no unit), and the "
    "dose series nowhere else in paper.md, si1.md, si2.md, si3.md or si8.md. The code "
    "release is the released artifact that states it, so the dose is typed and the 36 "
    "induced cultures of each panel are stored",
)
CONTROL_PROTEOME_DEFERRAL = _si(
    None,
    _Q_SI_FIG15,
    page="Supplementary Figure 15 caption",
    note=f"why {SHEET_CONTROL_PROTEOME} is NOT loaded here. Its six columns are the "
    "percent-of-total Top3 basis, established by elimination over the three columns "
    f"{SHEET_OVEREXPRESSION_PROTEOME} releases from the same pipeline: all 540 of its "
    "cells lie in 0.00037341..3.43366 with zero negatives, while Top_3pep_counts_mean "
    "runs 0..1.0027e8 and log10_%_abundance runs -2.5027..1.1373, leaving "
    "'%_of protein_abundance_Top3-method' (0.0031..13.7169) as the only basis whose "
    "range contains it; the caption's three rank claims also hold on that reading "
    "(column means PMD* 2.480 highest, mvaE 1.214 second, mvaS 0.589 lowest of the "
    "five pathway proteins, dCas9 0.034). That is a DIFFERENT measurement_type from "
    "the raw Top3 signal every record of this family stores, and "
    "verify_protein_dataset's measurement_type_consistent rule exists to stop exactly "
    "that mixing, so serving it needs its own dataset class and the full adapter gate. "
    "Two further blockers: five of its six keys are the pIY670 pathway tokens, which "
    "are not loci of the pinned assembly and so fail the runner's "
    "protein_and_perturbed_locus_containment_assembly, and the sixth names the dCas9 "
    "effector, which this release carries on CrisprConstruct rather than as a gene "
    "with a systematic name. Its 90 cultures are the per-cycle controls whose titers "
    "are already this dataset's phenotype_reference (18, 12, 12, 12, 12, 12, 12 "
    "measured, matching CONTROL_N), so nothing it holds is lost silently",
)

FOLD_CHANGE_SCALE = _paper(
    FoldChangeScale.log2.value,
    _Q_FIG5B,
    page="Fig. 5 caption",
    note="the caption names the scale of the stored number: Log2(Fold-change). The "
    f"column headers of {SHEET_FOLD_CHANGE} and {SHEET_KO_FOLD_CHANGE} say the same "
    "thing in the file ('<target>_log2_FC' beside '<target>_log10_pval')",
)
FOLD_CHANGE_TEST = _paper(
    FOLD_CHANGE_MEASUREMENT_TYPE,
    _Q_FIG5B,
    page="Fig. 5 caption",
    note="the test behind every stored p-value, stated identically by the Fig. 6c "
    f"caption and by the Methods' '{_Q_STATS_TTEST}'. One measurement_type for both "
    "sheets, because both report the same statistic of the same DIA-NN pipeline",
)
FOLD_CHANGE_P_VALUE_SCALE = _source_data(
    NEG_LOG10_P_VALUE_SUFFIX,
    "PP_0368_log10_pval",
    page=f"Source Data '{SHEET_FOLD_CHANGE}', header row",
    note="the released column is UNSIGNED -log10(p): measured over both sheets it runs "
    "1.30103425637741 to 19.3125325679514 with no negative value, and 10**-1.30103 = "
    "0.049999, so the sheets are pre-filtered at the caption's p<0.05. The stored "
    "number is the probability, recovered by the exact arithmetic p = 10**-x whose "
    "round trip :func:`p_value_from_neg_log10` asserts",
)
FOLD_CHANGE_REFERENCE_BASIS = _si(
    "the non-target control strain",
    _Q_SI_FIG9_TITLE,
    page="Supplementary Information contents, Supplementary Figure 9",
    note=f"the denominator of every {SHEET_FOLD_CHANGE} column, in the source's own "
    f"words. What binds this caption to that sheet is MEASURED, not assumed: the "
    f"Source Data's own '{SHEET_FOLD_CHANGE_POINTER}' sheet holds exactly one cell, "
    f"'{FOLD_CHANGE_POINTER_CELL}', so the figure this caption describes IS that "
    "sheet; :func:`assert_fold_change_pointer` stops the build if the cell changes",
)
KO_FOLD_CHANGE_REFERENCE_BASIS = _paper(
    "a non-targeting control sgRNA in a knockout background",
    _Q_KO_PANEL_FIG6A,
    page="Fig. 6 caption",
    note=f"the denominator of the two {SHEET_KO_FOLD_CHANGE} columns that are stored, "
    "in the source's own words. The Fig. 6a caption is the titer arm of exactly these "
    f"strain pairs, and the Fig. 6b caption states the proteome contrast itself: "
    f"'{_Q_FIG6B}'",
)
KO_FOLD_CHANGE_SOURCE = _paper(
    KO_FOLD_CHANGE_CONTRASTS,
    _Q_FIG6B,
    page="Fig. 6 caption",
    note=f"the only verbatim statement of a {SHEET_KO_FOLD_CHANGE} contrast, and it "
    "names two KO strains and which two. The sheet releases ten columns, so eight are "
    "ledgered unbuilt rather than given a guessed denominator (see "
    ":data:`KO_FOLD_CHANGE_UNSOURCED_REASONS`)",
)
BEST_ARRAY_HEATMAP_REFUSAL = _si(
    None,
    _Q_SI_FIG10,
    page="Supplementary Figure 10 caption",
    note=f"why {SHEET_BEST_ARRAY_HEATMAP} is NOT loaded. Measured on the pinned "
    "workbook: 26 keys x 25 strain columns, 650 cells with no empty cell, no p-value "
    "column at all, values signed from -7.05757655263963 to 3.92161053900316 with "
    "median -1.0118185429312652, and 24 of the 26 keys title-cased protein symbols "
    "(AcsA1, CyoA, ValS) rather than locus tags. ``fold_change_scale`` is a required "
    "field and no mirrored statement names a scale or a unit for this sheet: the "
    f"caption says only '{_Q_SI_FIG10_TITLE}', and its body says only that the values "
    "are 'protein levels that were significantly changed'. A log2 reading is a "
    "HYPOTHESIS the release does not support, and storing it would assert a scale the "
    "source never states, so the sheet is refused with its measurement recorded",
)


#: Every other ``SHEET_KO_FOLD_CHANGE`` column and the measurement that refuses it. The
#: sheet releases ten columns and the Fig. 6 caption names a contrast for two, so these
#: eight have no sourced denominator; each reason is a measurement on the pinned bytes.
KO_FOLD_CHANGE_UNSOURCED_REASONS: dict[str, str] = {
    "Control": (
        "the sheet's own label for a column no mirrored statement describes. 'Control' "
        "is also the name of the campaign's non-targeting control line in Figure 4b, "
        "so the header cannot even be read as a strain designation without choosing "
        "between a control strain and a contrast against one"
    ),
    "PP_0368": (
        "a Figure 6a KO-background label, but no mirrored statement names it as a "
        "Figure 6b contrast; the Fig. 6 caption names two KO strains and this is "
        "neither"
    ),
    "PP_0751": (
        "a Figure 6a KO-background label, but no mirrored statement names it as a "
        "Figure 6b contrast"
    ),
    "PP_0813": (
        "a Figure 6a KO-background label, but no mirrored statement names it as a "
        "Figure 6b contrast"
    ),
    "PP_0814": (
        "a Figure 6a KO-background label, but no mirrored statement names it as a "
        "Figure 6b contrast"
    ),
    "PP_0812_15": (
        "a Figure 6a KO-background label (the sheet writes with an underscore what "
        "Figure 6a writes PP_0812-15), and the nearest statement is the Results' "
        f"'{_Q_FIG6B_BOTH_DELETIONS}'. Reading that as this column means resolving the "
        "pronoun 'both deletion strains' to the previous sentence's pair against a "
        "caption that says 'two KO strains' and names which two, so the contrast would "
        "be inferred, not sourced"
    ),
    "PP_0751_PP_0812": (
        "not a KO background at all: measured on the pinned workbook, PP_0751_PP_0812 "
        "is a BUILT two-sgRNA CRISPRi array, released as a Figure 4b line name and "
        "listed in Supplementary Table 4's DBTL1-6 array list, so the column's "
        "denominator could be the campaign's non-targeting control or a KO carrying "
        "one, and the release states neither"
    ),
    "PP_1317_PP_0812": (
        "matches no released strain: measured on the pinned workbook it is absent from "
        "Figure 4b's line names and from Figure 6a's KO-background labels, and it is "
        "not in Supplementary Table 4's array list either, so neither the numerator "
        "strain nor the denominator can be sourced"
    ),
}

#: The five heterologous pIY670 genes. ``token`` is the verbatim part name in the
#: plasmid description, ``symbol`` the ``Protein`` id the released proteomics uses, and
#: ``entry`` that protein's UniProt entry name in the same file -- the mirrored evidence
#: for ``organism``. ``promoter`` is read from the part order (see :data:`PIY670_PARTS`).
PATHWAY_GENES: tuple[dict[str, str | None], ...] = (
    {
        "token": "MvaSEf",
        "symbol": "Mvas",
        "entry": "HMGCS_ENTFL",
        "accession": "Q9FD71",
        "organism": "Enterococcus faecalis",
        "promoter": "PBAD",
        "variant": None,
    },
    {
        "token": "MvaEEf",
        "symbol": "Mvae",
        "entry": "Q9FD70_ENTFL",
        "accession": "Q9FD70",
        "organism": "Enterococcus faecalis",
        "promoter": "PBAD",
        "variant": None,
    },
    {
        "token": "MKMm",
        "symbol": "Mvk",
        "entry": "Q8PW39_METMA",
        "accession": "Q8PW39",
        "organism": "Methanosarcina mazei",
        "promoter": "Ptrc1-O",
        "variant": None,
    },
    {
        "token": "PMDScHKQ",
        "symbol": "Mvd1",
        "entry": "MVD1_YEAST",
        "accession": "P32377",
        "organism": "Saccharomyces cerevisiae",
        "promoter": "Ptrc1-O",
        "variant": "HKQ",
    },
    {
        "token": "AphA",
        "symbol": "Apha",
        "entry": "APHA_ECOLI",
        "accession": "P0AE22",
        "organism": "Escherichia coli",
        "promoter": "Ptrc1-O",
        "variant": None,
    },
)

#: The chassis deletions this loader types as alleles: the source's own symbol, the
#: designation verbatim, which quote states it, and whether it sits in the stated span.
CHASSIS_ALLELES: tuple[dict[str, Any], ...] = (
    {"symbol": "phaA", "allele": "ΔphaABC", "in_span": False, "both_sources": True},
    {"symbol": "phaB", "allele": "ΔphaABC", "in_span": False, "both_sources": True},
    {"symbol": "mvaB", "allele": "ΔmvaB", "in_span": False, "both_sources": True},
    {"symbol": "hbdH", "allele": "ΔhbdH", "in_span": False, "both_sources": True},
    {"symbol": "ldhA", "allele": "ΔldhA", "in_span": False, "both_sources": False},
    {"symbol": "zwfB", "allele": "ΔzwfB", "in_span": True, "both_sources": False},
    {"symbol": "gntZ", "allele": "ΔgntZ", "in_span": True, "both_sources": False},
    {"symbol": "liuC", "allele": "ΔliuC", "in_span": True, "both_sources": True},
)
#: The designation of ``ΔphaABC`` whose gene the assembly does not annotate.
CHASSIS_UNMAPPED_SYMBOLS: tuple[str, ...] = ("phaC",)


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirror + build tree live under it)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/carruthersAutomationMachineLearning2025``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def _sha256(path: str | Path) -> str:
    """Streaming sha256 of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pmc_cloud_key(filename: str) -> str:
    """Bucket key of one supplementary file in the PMC Article Datasets bucket."""
    return f"{PMC_PREFIX}/{filename}"


def dryad_deposits() -> tuple[tuple[str, str, str], ...]:
    """``(relpath, role, sha256)`` of the four files the owner deposited by hand.

    The zip is the bytes that ARRIVED and the three members are what loaders read, so
    all four are recorded: a rebuild re-runs the recipe, gets the zip, and verifies
    every member. The digests are read HERE rather than captured in a module constant,
    so a test that re-points the pins at a synthetic deposit re-points this too.
    """
    return (
        (DRYAD_ZIP_REL, ROLE_RAW_DATA, DRYAD_ZIP_SHA256),
        (DRYAD_TOP3_REL, ROLE_RAW_DATA, DRYAD_TOP3_SHA256),
        (DRYAD_METADATA_REL, ROLE_RAW_DATA, DRYAD_METADATA_SHA256),
        (DRYAD_README_REL, ROLE_SI_DATA, DRYAD_README_SHA256),
    )


def dryad_artifact_records(root: Path) -> list[ArtifactRecord]:
    """The four manual-deposit records, verified in place under ``root``.

    The owner retrieved these bytes in a browser and deposited them, so this function
    never copies or fetches: it asserts each file is present with its pinned sha256 and
    describes it. An absent or altered file raises WITH the manual recipe, which is the
    only way to produce it again.
    """
    records: list[ArtifactRecord] = []
    for relpath, role, expected in dryad_deposits():
        path = root / relpath
        if not path.exists():
            raise RuntimeError(
                f"{path} is missing; the Dryad campaign proteome is a manual deposit. "
                f"MANUAL RECIPE: {DRYAD_MANUAL_RECIPE}"
            )
        verify_sha256(path, expected)
        records.append(
            ArtifactRecord(
                path=relpath,
                role=role,
                bytes=path.stat().st_size,
                sha256=expected,
                source=f"https://doi.org/{DRYAD_DOI}",
                retrieval=RetrievalRecord(
                    method=RetrievalMethod.manual_browser,
                    source_url=f"https://doi.org/{DRYAD_DOI}",
                    retriever="manual",
                    params={
                        "retrieval_command": DRYAD_MANUAL_RECIPE,
                        "dataset": (
                            f"Dryad {DRYAD_DOI}, version of 2025-08-20 (the Dryad "
                            f"download is named `{DRYAD_ZIP_FILENAME}`)"
                        ),
                        "retrieved_by": DRYAD_RETRIEVED_BY,
                        "deposit_note": DRYAD_DEPOSIT_NOTE,
                        "deposit_record": f"{DRYAD_DIR_REL}/DEPOSIT.md",
                        "checksums": f"{DRYAD_DIR_REL}/SHA256SUMS.txt",
                    },
                    sha256=expected,
                    retrieved_at=DRYAD_RETRIEVED_AT,
                ),
            )
        )
    return records


def registry_artifact_records(root: Path) -> list[ArtifactRecord]:
    """The pre-repair vector's map, verified in place under ``root``.

    Like :func:`dryad_artifact_records` this never copies or fetches: the owner
    retrieved the bytes in a logged-in browser because every part and sequence route of
    the registry is 403 to an anonymous client, so this asserts the file is present with
    its pinned sha256 and describes it. An absent or altered file raises WITH the manual
    recipe, which is the only way to produce it again.

    The repaired vector has no record here yet. What is measured is narrower than its
    absence: a registry search for ``273384`` returns no exact match, only near-misses
    such as ``JBEI-273084`` (owner, 2026-12-21), which rules out an ACCESSION-named
    deposit and nothing more. Four plasmids in the same folder carry a lab-named deposit
    with no accession twin, so ``pDBTL3-6_Vector`` may yet be there under a name; the
    by-name searches (``DBTL3``, ``pDBTL3``, ``DBTL3-6``) have not been run.
    """
    path = root / REGISTRY_PIY989_REL
    if not path.exists():
        raise RuntimeError(
            f"{path} is missing; the pre-repair dCas9 vector's map is a manual "
            f"deposit. MANUAL RECIPE: {REGISTRY_MANUAL_RECIPE}"
        )
    verify_sha256(path, REGISTRY_PIY989_SHA256)
    return [
        ArtifactRecord(
            path=REGISTRY_PIY989_REL,
            role=ROLE_RAW_DATA,
            bytes=path.stat().st_size,
            sha256=REGISTRY_PIY989_SHA256,
            source=REGISTRY_PIY989_URL,
            retrieval=RetrievalRecord(
                method=RetrievalMethod.manual_browser,
                source_url=REGISTRY_PIY989_URL,
                retriever="manual",
                params={
                    "retrieval_command": REGISTRY_MANUAL_RECIPE,
                    "dataset": (
                        f"JBEI public registry entry {REGISTRY_PIY989_PART_ID}, named "
                        f"{REGISTRY_PIY989_ENTRY_NAME}, the accession-named deposit of "
                        f"the plasmid the Yunus Methods call pIY989 ({_Q_PIY989}). The "
                        f"lab-named twin JPUB_024315 carries NO sequence"
                    ),
                    "retrieved_by": REGISTRY_RETRIEVED_BY,
                    "licensing": REGISTRY_LICENSE_SIGNOFF,
                    "deposit_record": f"{REGISTRY_DIR_REL}/DEPOSIT.md",
                    "checksums": f"{REGISTRY_DIR_REL}/SHA256SUMS.txt",
                },
                sha256=REGISTRY_PIY989_SHA256,
                retrieved_at=REGISTRY_RETRIEVED_AT,
            ),
        )
    ]


def fetch_code_release(data_root: str | None = None) -> Path:
    """Fetch the authors' code release into the raw mirror under ``code/``.

    One clone of :data:`CODE_REPO` at :data:`CODE_COMMIT`, then one
    ``git show <commit>:<path>`` per file, which is what
    ``torchcell.literature.retrieve.git_repository`` does per file; doing the clone once
    is the same retrieval without nine clones of a 795-file repository. Every file is
    verified against its pinned sha256 after it is written, an existing file whose
    digest matches is left alone, and a differing one raises rather than being
    overwritten. Nothing is fetched when every file is already present and verified.
    """
    from torchcell.literature.retrieve import git_checkout, git_show

    root = raw_mirror_dir(data_root)
    missing = {
        path_in_repo: deposit
        for path_in_repo, deposit in CODE_RELEASE_FILES.items()
        if not (root / deposit[0]).exists()
    }
    for path_in_repo, (relpath, _, expected) in CODE_RELEASE_FILES.items():
        dest = root / relpath
        if dest.exists() and _sha256(dest) != expected:
            raise RuntimeError(f"{dest} exists with a different sha256; refusing")
    if missing:
        with tempfile.TemporaryDirectory(prefix="carruthers2025-code-") as scratch:
            directory = osp.join(scratch, "repo")
            git_checkout(CODE_REPO, CODE_COMMIT, directory)
            for path_in_repo, (relpath, _, expected) in missing.items():
                dest = root / relpath
                dest.parent.mkdir(parents=True, exist_ok=True)
                payload = git_show(directory, CODE_COMMIT, path_in_repo)
                dest.write_bytes(payload)
                verify_sha256(dest, expected)
    return root


def code_release_artifact_records(root: Path) -> list[ArtifactRecord]:
    """The nine code-release records, verified in place under ``root``.

    Each one names the file's path INSIDE the repository as the retriever's
    ``path_in_repo``, so re-running the recorded retrieval reproduces exactly these
    bytes from the pinned commit. An absent file raises with the command that writes
    it, which is :func:`fetch_code_release`.
    """
    records: list[ArtifactRecord] = []
    for path_in_repo, (relpath, role, expected) in CODE_RELEASE_FILES.items():
        path = root / relpath
        if not path.exists():
            raise RuntimeError(
                f"{path} is missing; run "
                f"torchcell.datasets.pputida.carruthers2025.fetch_code_release() to "
                f"retrieve the code release at {CODE_COMMIT}"
            )
        verify_sha256(path, expected)
        records.append(
            ArtifactRecord(
                path=relpath,
                role=role,
                bytes=path.stat().st_size,
                sha256=expected,
                source=f"https://github.com/{CODE_REPO}/blob/{CODE_COMMIT}/{path_in_repo}",
                original_filename=path_in_repo,
                retrieval=RetrievalRecord(
                    method=RetrievalMethod.git_repository,
                    source_url=f"https://github.com/{CODE_REPO}",
                    retriever="torchcell.literature.retrieve.git_repository",
                    params={
                        "repo": CODE_REPO,
                        "commit": CODE_COMMIT,
                        "path_in_repo": path_in_repo,
                        "archived_as": f"https://doi.org/{CODE_ZENODO_DOI}",
                        "named_by": (
                            "Code availability: 'All code required to reproduce this "
                            "study, including ART, automation workflows, and figure "
                            "generation, is provided as Jupyter Notebooks and can be "
                            f"accessed at https://github.com/{CODE_REPO} or "
                            f"https://doi.org/{CODE_ZENODO_DOI}'"
                        ),
                    },
                    sha256=expected,
                    retrieved_at=CODE_RETRIEVED_AT,
                ),
            )
        )
    return records


def deposit_raw_mirror(
    *,
    source_data_path: str | Path,
    targets_path: str | Path,
    plasmids_path: str | Path,
    arrays_path: str | Path,
    retrieved_at: str = SI_RETRIEVED_AT,
    vector_retrieved_at: str = VECTOR_SI_RETRIEVED_AT,
    data_root: str | None = None,
) -> Path:
    """Write the raw mirror (Source Data + Supplementary Data 1, 3 and 4) and its manifest.

    Idempotent by sha256: an existing mirror file whose digest matches is left alone and
    a differing one raises rather than being overwritten. Every file is verified BEFORE
    anything is written, so a refusal leaves no partial deposit. All four come from the
    PMC Article Datasets bucket, which is directly scriptable: the recorded retrieval
    re-runs as-is and reproduced every pinned digest on its ``retrieved_at``.

    Supplementary Data 3 and 4 joined the mirror on 2026-12-19 (#1216), when the loader
    started READING them for each culture's dCas9 vector; before that they were only
    quoted from the library mirror.
    """
    root = raw_mirror_dir(data_root)
    deposits = (
        (
            source_data_path,
            SOURCE_DATA_REL,
            SOURCE_DATA_FILENAME,
            SOURCE_DATA_SHA256,
            retrieved_at,
        ),
        (targets_path, TARGETS_REL, TARGETS_FILENAME, TARGETS_SHA256, retrieved_at),
        (
            plasmids_path,
            PLASMIDS_REL,
            PLASMIDS_FILENAME,
            PLASMIDS_SHA256,
            vector_retrieved_at,
        ),
        (arrays_path, ARRAYS_REL, ARRAYS_FILENAME, ARRAYS_SHA256, vector_retrieved_at),
    )
    for source, _, _, expected, _ in deposits:
        verify_sha256(source, expected)
    files: list[ArtifactRecord] = []
    for source, relpath, filename, expected, file_retrieved_at in deposits:
        dest = root / relpath
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if _sha256(dest) != expected:
                raise RuntimeError(f"{dest} exists with a different sha256; refusing")
        else:
            shutil.copy2(source, dest)
        key = pmc_cloud_key(filename)
        url = f"https://pmc-oa-opendata.s3.amazonaws.com/{key}"
        files.append(
            ArtifactRecord(
                path=relpath,
                role=ROLE_SI_DATA,
                bytes=dest.stat().st_size,
                sha256=expected,
                source=url,
                retrieval=RetrievalRecord(
                    method=RetrievalMethod.pmc_cloud,
                    source_url=url,
                    retriever="torchcell.literature.retrieve.pmc_cloud_object",
                    params={"key": key},
                    sha256=expected,
                    retrieved_at=file_retrieved_at,
                ),
            )
        )
    files.extend(dryad_artifact_records(root))
    files.extend(registry_artifact_records(root))
    # The code release is fetched by fetch_code_release(), as the Dryad files are
    # deposited by hand: the deposit DESCRIBES bytes already in the mirror and never
    # reaches the network itself.
    files.extend(code_release_artifact_records(root))
    manifest = Manifest(
        citation_key=CITATION_KEY,
        doi=DOI,
        title=TITLE,
        files=files,
        si_data_sources=[
            f"https://pmc-oa-opendata.s3.amazonaws.com/{pmc_cloud_key(SOURCE_DATA_FILENAME)}",
            f"https://pmc-oa-opendata.s3.amazonaws.com/{pmc_cloud_key(TARGETS_FILENAME)}",
            f"https://pmc-oa-opendata.s3.amazonaws.com/{pmc_cloud_key(PLASMIDS_FILENAME)}",
            f"https://pmc-oa-opendata.s3.amazonaws.com/{pmc_cloud_key(ARRAYS_FILENAME)}",
            f"https://doi.org/{DRYAD_DOI}",
            f"https://github.com/{CODE_REPO}",
            f"https://doi.org/{CODE_ZENODO_DOI}",
            *(
                f"https://www.ebi.ac.uk/pride/archive/projects/{accession}"
                for accession in PRIDE_ACCESSIONS.values()
            ),
        ],
        si_expected=[
            "Source Data (MOESM9) -- deposited; the per-replicate isoprenol titers "
            "(Figure 1D / Figure 4b) and the off-target-study proteome matrix "
            f"({SHEET_PROTEOME}) are what the two loaders consume",
            "Supplementary Data 1 (MOESM4) -- deposited; consumed only as the "
            "cross-source oracle for the per-target DBTL0 mean titer. It lists 120 "
            "targets while 121 were screened: PP_3365 is absent from it",
            "Supplementary Data 3 (MOESM6) -- DEPOSITED 2026-12-19; the plasmid table. "
            "Quoted for pIY670's part composition, and READ for the JBEI accession and "
            "description of each dCas9 vector (pIY989 / JBx_249165, pDBTL3-6_Vector / "
            "JBx_273384; pIY989's released accession is the one cell this loader "
            "corrects, storing JBx_249567 instead, see "
            "DCAS9_VECTOR_ACCESSION_DISAGREEMENT). It also lists the 125 DBTL0 "
            "single-guide plasmids and the 14 "
            "OTS_Screen off-target plasmids under their own names, with NO vector "
            "column, which is why those cultures carry no effector_vector_name",
            "Supplementary Data 4 (MOESM7) -- DEPOSITED 2026-12-19; the DBTL1-6 CRISPRi "
            "array list, READ for the Vector cell of every built array. Measured on the "
            f"pinned bytes: {EXPECTED_BUILT_ARRAYS} arrays, "
            f"{EXPECTED_ARRAYS_PER_CYCLE} in EACH of DBTL1-6 (an earlier note in this "
            "field said it covered cycles 1 and 3-6 only; that was wrong, DBTL2's 60 "
            "arrays are there), every row with its own JBEI accession, and the Vector "
            "cell constant within a cycle. It does not cover DBTL0, and 11 measured "
            "(construct, cycle) pairs of Figure 4b have no row in it, so the Source "
            "Data's own cycle column stays the authority for WHICH cultures exist",
            "Supplementary Data 2 (MOESM5) -- oligonucleotides. NOT deposited: no "
            "loader reads it. It carries the Linker7_F / Linker7_R oligos of the vector "
            "repair and the Cpf1 knockout guides",
            "the CRISPRi sgRNA SPACER sequences were never released; Supplementary "
            "Data 2's PP_*_gRNA entries are the Cpf1 knockout guides",
            f"Dryad {DRYAD_DOI} {DRYAD_VERSION} -- the processed campaign proteomics "
            f"({DRYAD_TOP3_FILENAME}, 29,700,365 B; {DRYAD_METADATA_FILENAME}, 333,287 "
            f"B; {DRYAD_README_FILENAME}, 5,768 B). DEPOSITED "
            f"{DRYAD_RETRIEVED_AT} by hand under {DRYAD_DIR_REL}/, with the arrival "
            f"zip beside them, because datadryad.org serves an Anubis JavaScript "
            "proof-of-work challenge to scripts (measured 2026-10-07: "
            "/downloads/file_stream/<id> returns the challenge page with HTTP 200, "
            "/api/v2/files/<id>/download returns HTTP 401 'must have current bearer "
            f"token'). MANUAL RECIPE, re-run on rebuild: {DRYAD_MANUAL_RECIPE} The "
            "Top3 matrix and the metadata are what "
            "CampaignProteomeCarruthers2025Dataset consumes; the README is the "
            "authority for what one cell is",
            f"the code release at github.com/{CODE_REPO} commit {CODE_COMMIT} "
            f"(archived as {CODE_ZENODO_DOI}) -- DEPOSITED {CODE_RETRIEVED_AT} under "
            f"{CODE_DIR_REL}/, nine files of the Code availability statement's "
            f"repository. {CODE_FIG_S12_NB} is the only released statement of the "
            "overexpression panel's inducer UNIT, which the Source Data column leaves "
            f"bare (see INDUCER_UNIT); the four Figure_Data tables it reads are "
            f"row-for-row re-exports of {SHEET_OVEREXPRESSION_TITER} and "
            f"{SHEET_OVEREXPRESSION_PROTEOME}. DBTL0.csv, DBTL1.csv, Fig6_Targets.csv "
            "and Fig6_Nontargets.csv are per-replicate proteome tables no loader reads "
            "today: DBTL1.csv holds 9 '_Bat2' cultures and DBTL0.csv 27 cultures that "
            "the Dryad matrix does not, and the two Fig6 tables hold 60 per-replicate "
            "KO proteomes on a Counts_sum basis (#1200)",
            "the seven PRIDE projects "
            + ", ".join(f"{cycle} {acc}" for cycle, acc in PRIDE_ACCESSIONS.items())
            + " -- raw DIA mass-spectrometry files, enumerated above and not "
            "deposited: no loader consumes raw spectra",
        ],
        provenance_complete=True,
        created_at=datetime.now(UTC).isoformat(),
    )
    (root / "manifest.json").write_text(manifest.model_dump_json(indent=2))
    return root


def load_manifest(data_root: str | None = None) -> Manifest:
    """Read the raw mirror's ``manifest.json``."""
    path = raw_mirror_dir(data_root) / "manifest.json"
    return Manifest.model_validate_json(path.read_text())


def manifest_sha256(manifest: Manifest, relpath: str) -> str:
    """The recorded sha256 of one mirror file."""
    for record in manifest.files:
        if record.path == relpath:
            return record.sha256
    raise KeyError(f"{relpath} is not in the raw-mirror manifest")


# --------------------------------------------------------------------------- #
# Genotype and environment builders
# --------------------------------------------------------------------------- #
def publication() -> Publication:
    """This paper, by PubMed id and DOI."""
    return Publication(
        pubmed_id=PMID,
        pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{PMID}/",
        doi=DOI,
        doi_url=f"https://doi.org/{DOI}",
    )


def chassis_background(genome: PPutidaKT2440Genome) -> StrainBackground:
    """IY1449b: KT2440 with the markerless in-frame deletions the sources state.

    Each allele's locus comes from the genome's own resolution of the SOURCE's symbol,
    never from a borrowed identifier. ``phaC`` is deliberately absent (see the module
    docstring), and so are the other 54 genes the stated 86,812 bp span removes.
    """
    span = GenomicSpan(
        chromosome=KT2440_REPLICON,
        start=SPAN_START,
        end=SPAN_END,
        assembly=KT2440_ASSEMBLY_SET,
    )
    for symbol in CHASSIS_UNMAPPED_SYMBOLS:
        resolved = genome.resolve_gene_name(symbol)
        if resolved.status is not GeneNameStatus.RETIRED:
            raise RuntimeError(
                f"{symbol!r} now resolves to {resolved.systematic_name} "
                f"({resolved.status}); it is documented as carrying no locus of this "
                "assembly and must become a typed allele"
            )
    alleles: list[BackgroundAllele] = []
    for entry in CHASSIS_ALLELES:
        symbol = str(entry["symbol"])
        resolution = genome.resolve_gene_name(symbol)
        if (
            resolution.status
            not in (
                GeneNameStatus.CURRENT,
                GeneNameStatus.RENAMED,
                GeneNameStatus.NON_GENE_FEATURE,
            )
            or resolution.systematic_name is None
        ):
            raise RuntimeError(
                f"chassis symbol {symbol!r} does not resolve to a {KT2440_ASSEMBLY_SET} "
                f"locus ({resolution.status}); the background cannot be typed"
            )
        source = CHASSIS_GENOTYPE if entry["both_sources"] else CHASSIS_GENOTYPE_FIG2
        alleles.append(
            BackgroundAllele(
                systematic_gene_name=resolution.systematic_name,
                gene_namespace=KT2440_NAMESPACE,
                gene_name=symbol,
                allele_name=str(entry["allele"]),
                edit=AlleleEdit.full_deletion,
                functional=False,
                deleted_span=span if entry["in_span"] else None,
                provenance=[source],
            )
        )
    return StrainBackground(
        name=CHASSIS_STRAIN,
        reference_strain="KT2440",
        assembly_set=KT2440_ASSEMBLY_SET,
        parents=["KT2440"],
        construction=(
            "markerless in-frame deletions in KT2440; the production strain "
            f"{PRODUCTION_STRAIN} is {CHASSIS_STRAIN} carrying pIY670, which this "
            "dataset records as HeterologousPathwayPerturbations rather than as part "
            "of the background"
        ),
        genotype_statement=_Q_SI_TABLE2,
        alleles=alleles,
        provenance=[
            CHASSIS_GENOTYPE,
            CHASSIS_GENOTYPE_FIG2,
            CHASSIS_GENOTYPE_SI,
            PRODUCTION_STRAIN_SOURCE,
        ],
    )


def chassis_reference(genome: PPutidaKT2440Genome) -> ReferenceGenome:
    """The assembly-pinned reference every record of this paper is written against."""
    return assembly_reference("KT2440", background=chassis_background(genome))


def pathway_perturbations() -> list[HeterologousPathwayPerturbation]:
    """The five heterologous pIY670 genes of the IPP-bypass mevalonate pathway.

    Each part token must appear in the quoted plasmid description, so the identifiers
    stay the source's own and a changed quote cannot drift away from them unnoticed.
    """
    parts = str(PIY670_PARTS.value)
    for gene in PATHWAY_GENES:
        token = str(gene["token"])
        if token not in parts:
            raise RuntimeError(
                f"pathway part {token!r} is not in the quoted pIY670 description "
                f"{parts!r}"
            )
    return [
        HeterologousPathwayPerturbation(
            systematic_gene_name=str(gene["token"]),
            perturbed_gene_name=str(gene["symbol"]),
            gene_namespace=KT2440_NAMESPACE,
            pathway_name=str(PATHWAY_SOURCE.value),
            source_organism=str(gene["organism"]),
            is_heterologous=True,
            localization=Localization.episomal_replicon,
            construct_name="pIY670",
            variant=gene["variant"],
            promoter_name=gene["promoter"],
            copy_number=1.0,
            placement=None,
            provenance_gaps=[placement_gap()],
        )
        for gene in PATHWAY_GENES
    ]


#: What was read before concluding that no construct sequence is available.
_PLACEMENT_GAP_NOTE = (
    "Supplementary Data 2-4 and Supplementary Table 2 describe the plasmids, the "
    "Methods state 'Plasmid sequences were verified by whole plasmid sequencing "
    "(Primordium Labs)' and the data statement says 'Plasmids and strains are "
    "available in the public domain of the JBEI Registry "
    "(https://public-registry.jbei.org)'; the verified sequence therefore exists "
    "and is not released, and that registry answers 403 to an anonymous REST "
    "request (measured 2026-10-15)"
)


def placement_gap() -> ProvenanceGap:
    """The typed absence of a construct sequence for this dataset's plasmids."""
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        looked_in=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the published PDF (mirror), the Methods and "
            "the data-availability statement",
            page=_METHODS_STRAIN,
        ),
        note=_PLACEMENT_GAP_NOTE,
    )


def crispri_perturbation(
    locus_tag: str, gene_name: str, vector: Dcas9Vector | None = None
) -> CrisprInterferencePerturbation:
    """One dCas9 knockdown of a KT2440 gene; the spacer was never released.

    ``vector`` is the released dCas9 vector this culture's array was built in, from
    Supplementary Table 4's own ``Vector`` cell (:func:`dcas9_vectors_by_cycle`). It is
    ``None`` for a culture no released cell covers, and that absence is ledgered with
    :func:`dcas9_vector_gap` rather than filled from a part string.
    """
    return CrisprInterferencePerturbation(
        systematic_gene_name=locus_tag,
        perturbed_gene_name=gene_name,
        gene_namespace=KT2440_NAMESPACE,
        crispr=CrisprConstruct(
            effector=str(DCAS9_SOURCE.value),
            guide_sequence=None,
            n_guides=1,
            effector_vector_name=None if vector is None else vector.name,
            effector_vector_accession=None if vector is None else vector.accession,
        ),
    )


def deletion_perturbation(locus_tag: str, gene_name: str) -> DeletionStrainPerturbation:
    """One chromosomal gene deletion of a Cpf1-built KO background.

    Built from exactly the three fields the proteome family's ``PP_0815`` deletion
    already carries, so the same genotype is the same object in both families: the
    JBEI registry part id of each background goes to ``preprocess/``, not here.
    """
    return DeletionStrainPerturbation(
        systematic_gene_name=locus_tag,
        perturbed_gene_name=gene_name,
        gene_namespace=KT2440_NAMESPACE,
    )


def native_copy_perturbation(
    locus_tag: str, gene_name: str
) -> GeneAdditionPerturbation:
    """An extra plasmid-borne copy of a NATIVE KT2440 operon member.

    ``is_heterologous`` is False and ``systematic_gene_name`` is the real locus tag, so
    the runner's ``host_perturbed_gene_set`` keeps it (``source_organism`` is the host's
    own species) and the containment gate checks it like any other host identifier.

    ``construct_name`` is deliberately ``None``: Supplementary Data 3 and the Source
    Data name the two overexpression plasmids in the OPPOSITE order (see
    :data:`PSTABL1_PLASMID`), so no plasmid name is asserted on a perturbation.

    NOT a ``HeterologousPathwayPerturbation``, although that class is the one carrying
    ``gene_namespace``. These operons are not part of the isoprenol pathway: typing
    them there would put them in a ``pathway_name`` they do not belong to and would
    make the family's ``heterologous_pathway_gene_counts`` rule accept 7 or 9 where it
    accepts 5 today, which is the rule that catches a production strain that lost its
    pathway. The cost is that ``GeneAdditionPerturbation`` declares no
    ``gene_namespace``, so the locus tag's namespace is recoverable from the record's
    ``genome_reference`` rather than stated on the leaf; that gap is raised in the PR.
    """
    return GeneAdditionPerturbation(
        systematic_gene_name=locus_tag,
        gene_namespace=KT2440_NAMESPACE,
        perturbed_gene_name=gene_name,
        source_organism=SPECIES,
        is_heterologous=False,
        localization=Localization.episomal_replicon,
        construct_name=None,
        placement=None,
        provenance_gaps=[placement_gap()],
    )


def production_environment() -> CultureEnvironment:
    """M9-NREL at 24 C for 48 h in the flower plate, with the L-arabinose inducer.

    A ``CultureEnvironment``, since ``ProductTiterExperiment.environment`` is now
    annotated as one: a titer is read with its vessel, and the slot's narrowing is what
    makes :data:`CULTURE_FORMAT`'s vessel, working volume and shaking survive the dump
    (pydantic serializes by the DECLARED type, so the same object in an
    ``Environment``-typed slot loses them silently -- which is what the proteome family
    still does, and a test pins both halves).

    The production culture's kanamycin and gentamicin levels are stated only for the LB
    and passaging steps, so they are not recorded as doses here; that is said in the
    note rather than typed, because a ``ProvenanceGap`` must name a field that is
    ``None`` and ``perturbations`` is set.
    """
    if str(MEDIUM.value) not in M9_NREL_CARRUTHERS2025.stated_name.replace(" ", "-"):
        raise RuntimeError(
            f"the served medium {M9_NREL_CARRUTHERS2025.name!r} is not the "
            f"{MEDIUM.value!r} the Methods name"
        )
    culture = CULTURE_FORMAT.value
    if not isinstance(culture, dict):
        raise RuntimeError(f"CULTURE_FORMAT.value is not a mapping: {culture!r}")
    return CultureEnvironment(
        media=M9_NREL_CARRUTHERS2025,
        temperature=Temperature(value=float(TEMPERATURE_C.value)),
        culture_format=CultureFormat(
            vessel=str(culture["vessel"]),
            working_volume_ul=float(culture["working_volume_ul"]),
            shaking_rpm=float(culture["shaking_rpm"]),
            endpoint=EndpointRule.fixed_duration,
            provenance=[CULTURE_FORMAT],
        ),
        perturbations=[
            SmallMoleculePerturbation(
                compound=resolved_compound("L-arabinose"),
                concentration=Concentration(
                    value=float(INDUCER_G_PER_L.value), unit=ConcentrationUnit.g_per_l
                ),
            )
        ],
        aerobicity=str(AEROBICITY.value),
        duration_hours=float(DURATION_HOURS.value),
    )


def overexpression_environment(
    inducer_level: float = OVEREXPRESSION_UNINDUCED_LEVEL,
) -> CultureEnvironment:
    """The overexpression panel's environment at one released inducer level.

    The panel has its own one-sentence culturing statement, and it states the endpoint
    as "cultured for over 48 h" where the shared culturing Methods state "Following
    48 h of production". The two do not agree, so ``duration_hours`` is ``None`` with a
    typed ``ProvenanceGap`` rather than the shared 48.0. Everything else -- M9-NREL,
    24 C, the flower plate, the L-arabinose induction of pIY670 -- the sentence leaves
    to the shared protocol and does not contradict, so it is carried unchanged.

    An INDUCED level adds the salicylic-acid dose as a second
    ``SmallMoleculePerturbation``, the released number in the unit the authors' own
    figure code states for that column (:data:`INDUCER_UNIT`). At level 0 no inducer was
    added, so the environment carries no salicylate dose and none is invented: that
    environment is byte-identical to the one the uninduced cultures carried before the
    induced arm was storable.
    """
    base = production_environment()
    perturbations = list(base.perturbations)
    if inducer_level != OVEREXPRESSION_UNINDUCED_LEVEL:
        if inducer_level not in OVEREXPRESSION_INDUCED_LEVELS:
            raise RuntimeError(
                f"inducer level {inducer_level!r} is not one of the released "
                f"{OVEREXPRESSION_INDUCED_LEVELS}"
            )
        perturbations.append(
            SmallMoleculePerturbation(
                compound=resolved_compound(str(INDUCER_COMPOUND.value)),
                concentration=Concentration(
                    value=inducer_level, unit=ConcentrationUnit(INDUCER_UNIT.value)
                ),
            )
        )
    return base.model_copy(
        update={
            "duration_hours": None,
            "perturbations": perturbations,
            "provenance_gaps": [
                ProvenanceGap(
                    field="duration_hours",
                    reason=ProvenanceGapReason.not_reported_by_primary,
                    note=str(OVEREXPRESSION_DURATION_GAP.note),
                )
            ],
        }
    )


def isoprenol_product() -> Any:
    """The product as a typed ``Compound`` through the shared compound-identity layer.

    ``isoprenol`` (3-methyl-3-buten-1-ol) resolves through the committed
    ``compound_identity_table.json`` row (PubChem CID 12988, InChIKey
    ``CPJRRXSHAYUTGL-UHFFFAOYSA-N``), so the product carries its full identity.
    """
    return resolved_compound("isoprenol")


def _titer_yield_gaps(subject: str) -> list[ProvenanceGap]:
    """The four typed absences every titer phenotype of this release carries."""
    return [
        ProvenanceGap(
            field=field,
            reason=ProvenanceGapReason.not_reported_by_primary,
            note=(
                "the campaign reports titer only; neither a yield on substrate nor a "
                f"volumetric productivity is released for {subject}"
            ),
        )
        for field in (
            "product_yield",
            "product_yield_unit",
            "productivity",
            "productivity_unit",
        )
    ]


#: Why a record carries no uncertainty: it is ONE culture. The quote on
#: :data:`UNCERTAINTY` is a statement about error bars, which are a property of the
#: replicate group that each ``phenotype_reference`` stores, not of a single culture.
_SINGLE_CULTURE_UNCERTAINTY_NOTE = (
    "a record is ONE released culture, and one measurement has no dispersion of its "
    "own, so neither an uncertainty number nor its type exists to store. The release's "
    f"own dispersion statement is about a group of cultures ('{_Q_ERRORBARS}', "
    f"'{_Q_TRIPLICATE}'), which is what each phenotype_reference carries with its "
    "sample SD and its n; the per-group mean and SD over the records of one genotype "
    "are a modeling-time derivation"
)


def titer_phenotype(titer_mg_per_l: float, replicate_id: str) -> ProductTiterPhenotype:
    """One released culture's titer, verbatim, in ``ug/mL``.

    The released numbers are mg/L and 1 mg/L is exactly 1 ug/mL, so no arithmetic is
    applied to a source value: the stored number IS the cell. ``n_samples`` is 1 and
    ``sample_unit`` is the biological replicate the Methods name, ``replicate_id`` is
    the source's own label for that culture, and the two uncertainty fields are typed
    absences (:data:`_SINGLE_CULTURE_UNCERTAINTY_NOTE`). ``product_yield`` and
    ``productivity`` are typed absences too: the campaign released neither.
    """
    if not math.isfinite(titer_mg_per_l):
        raise RuntimeError(f"non-finite released titer {titer_mg_per_l!r}")
    if not replicate_id:
        raise RuntimeError("a per-culture titer record needs the source's own label")
    return ProductTiterPhenotype(
        product=isoprenol_product(),
        titer=titer_mg_per_l,
        titer_unit=ConcentrationUnit.ug_per_ml,
        titer_uncertainty=None,
        titer_uncertainty_type=None,
        n_samples=1,
        sample_unit=SampleUnit.biological_replicate,
        replicate_id=replicate_id,
        quantification_method=str(QUANTIFICATION.value),
        provenance_gaps=[
            *(
                ProvenanceGap(
                    field=field,
                    reason=ProvenanceGapReason.not_applicable_single_measurement,
                    note=_SINGLE_CULTURE_UNCERTAINTY_NOTE,
                )
                for field in ("titer_uncertainty", "titer_uncertainty_type")
            ),
            *_titer_yield_gaps("any strain"),
        ],
    )


def titer_reference_phenotype(values: Sequence[float]) -> ProductTiterPhenotype:
    """The control group's mean titer with its sample SD, in ``ug/mL``.

    This is the only titer phenotype of this release that states an AGGREGATE, which is
    what a ``phenotype_reference`` is: the per-cycle or per-panel control group summarized
    by its mean, its sample SD and its n, with ``replicate_id=None`` because no single
    culture is what it reports. It needs at least two cultures, since a sample SD over
    one is undefined.
    """
    n = len(values)
    if n < 2:
        raise RuntimeError(
            f"a control reference needs at least two cultures for a sample SD, got {n}"
        )
    mean = statistics.fmean(values)
    sd = statistics.stdev(values)
    if not math.isfinite(mean) or not math.isfinite(sd):
        raise RuntimeError(f"non-finite titer statistics over {list(values)!r}")
    return ProductTiterPhenotype(
        product=isoprenol_product(),
        titer=mean,
        titer_unit=ConcentrationUnit.ug_per_ml,
        titer_uncertainty=sd,
        titer_uncertainty_type=UncertaintyType(UNCERTAINTY.value),
        n_samples=n,
        sample_unit=SampleUnit.biological_replicate,
        replicate_id=None,
        quantification_method=str(QUANTIFICATION.value),
        provenance_gaps=_titer_yield_gaps("the control group"),
    )


# --------------------------------------------------------------------------- #
# Source Data readers
# --------------------------------------------------------------------------- #
#: Why a per-replicate abundance record carries no standard error: it IS one replicate.
#: The release's own dispersion statement is about a sample's three cultures, which is
#: what each ``phenotype_reference`` states.
_SINGLE_REPLICATE_SE_NOTE = (
    "a record is ONE released replicate, and one measurement has no dispersion of its "
    "own, so there is no standard error to store. The release's dispersion statement is "
    f"about a group of cultures ('{_Q_SI_TRIPLICATE}'), which is what each "
    "phenotype_reference carries with SD / sqrt(n) and n; the per-sample mean and SE "
    "over the records of one sample are a modeling-time derivation"
)


def _sheet_rows(path: str, sheet: str) -> tuple[tuple[Any, ...], list[tuple[Any, ...]]]:
    """``(header, rows)`` of one Source Data sheet, read-only."""
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        if sheet not in book.sheetnames:
            raise RuntimeError(f"{osp.basename(path)} has no sheet {sheet!r}")
        stream = book[sheet].iter_rows(values_only=True)
        header = next(stream)
        return header, [row for row in stream if any(cell is not None for cell in row)]
    finally:
        book.close()


class TiterRow(BaseModel):
    """One released culture: its construct, DBTL cycle, replicate and titer."""

    construct_name: str
    cycle: int
    replicate: int
    is_control: bool
    titer_mg_per_l: float
    passed_filter: bool


def read_titer_rows(path: str) -> list[TiterRow]:
    """Every row of ``Figure 4b``, after asserting ``Figure 1D`` carries the same values.

    The two sheets are independent exports of one measurement; a mismatch means the
    pinned workbook is not the one this loader was written against, so it refuses.
    """
    _, rows = _sheet_rows(path, SHEET_TITER)
    _, alt = _sheet_rows(path, SHEET_TITER_ALT)
    if len(rows) != len(alt):
        raise RuntimeError(
            f"{SHEET_TITER} has {len(rows)} rows and {SHEET_TITER_ALT} has {len(alt)}"
        )
    for index, (a, b) in enumerate(zip(rows, alt, strict=True)):
        if str(a[0]) != str(b[0]) or float(a[3]) != float(b[3]):
            raise RuntimeError(
                f"{SHEET_TITER} and {SHEET_TITER_ALT} disagree at row {index}: "
                f"{a[0]!r}/{a[3]!r} vs {b[0]!r}/{b[3]!r}"
            )
    parsed: list[TiterRow] = []
    for line, cycle, is_control, titer, passed in rows:
        match = REPLICATE_RE.match(str(line))
        if match is None:
            raise RuntimeError(f"line name {line!r} has no -R<n> replicate suffix")
        parsed.append(
            TiterRow(
                construct_name=match.group("base"),
                cycle=int(cycle),
                replicate=int(match.group("replicate")),
                is_control=str(is_control) == "True",
                titer_mg_per_l=float(titer),
                passed_filter=str(passed) == "True",
            )
        )
    return parsed


def read_target_means(path: str) -> dict[str, float]:
    """``Figure 3a``'s released per-target mean DBTL0 titer, keyed by locus tag."""
    header, rows = _sheet_rows(path, SHEET_TARGET_MEANS)
    if list(header[:4]) != ["Strain", "Target", "cog_base_function", "Isoprenol mean"]:
        raise RuntimeError(f"{SHEET_TARGET_MEANS} header changed: {header!r}")
    return {str(row[1]).strip(): float(row[3]) for row in rows if row[1] is not None}


def read_control_titers(path: str) -> dict[int, list[float]]:
    """``Figure 2c``'s control titers per DBTL cycle, as the second control source."""
    header, rows = _sheet_rows(path, SHEET_CONTROLS)
    if list(header[:3]) != ["Line Name", "Cycle", "Titer"]:
        raise RuntimeError(f"{SHEET_CONTROLS} header changed: {header!r}")
    out: dict[int, list[float]] = defaultdict(list)
    for _, cycle, titer in rows:
        if titer is None:
            continue
        label = str(cycle)
        if not label.startswith("DBTL-"):
            raise RuntimeError(
                f"{SHEET_CONTROLS} cycle label {label!r} is not DBTL-<n>"
            )
        out[int(label.removeprefix("DBTL-"))].append(float(titer))
    return dict(out)


def read_si_target_means(path: str) -> dict[str, float]:
    """Supplementary Data 1's ``Mean isoprenol titer (mg/L)`` per locus number."""
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        stream = book.worksheets[0].iter_rows(values_only=True)
        next(stream)
        next(stream)
        header = next(stream)
        if str(
            header[0]
        ).strip() != "Locus number" or "Mean isoprenol titer" not in str(header[4]):
            raise RuntimeError(f"Supplementary Data 1 header changed: {header!r}")
        return {
            str(row[0]).strip(): float(row[4])
            for row in stream
            if row[0] is not None and row[4] is not None
        }
    finally:
        book.close()


# --------------------------------------------------------------------------- #
# The dCas9 VECTOR each CRISPRi culture carries (#1216)
#
# The campaign did not run on one plasmid. "Following DBTL2, we repaired the dCas9
# vector to eliminate a redundant linker and reduce spurious recombination during
# adaptation", and Supplementary Table 4 releases, per built array, WHICH of the two
# vectors it was built in. The vector is a property of the material in the flask, so it
# belongs on the CrisprConstruct of every culture whose vector a released cell states,
# and nowhere else: the DBTL cycle is NOT a substitute for it, because DBTL3 re-measured
# DBTL2's own arrays in the repaired vector.
#
# Both tables are READ here rather than quoted from a constant, so a repinned workbook
# that changed a Vector cell fails the build instead of agreeing with a frozen dict.
# --------------------------------------------------------------------------- #
#: The title cell and the header row of Supplementary Table 4, asserted before any row
#: is read; the released header carries stray whitespace, which is stripped.
ARRAY_TABLE_TITLE = (
    "Supplementary Table 4: List of CRISPRi arrays built during cycles DBTL1-6"
)
ARRAY_TABLE_HEADER: tuple[str, ...] = (
    "Plasmid Name",
    "JBEI Accession No.",
    "DBTL Cycle",
    "Construct",
    "# sgRNAs",
    "Vector",
)
#: The same for Supplementary Table 3.
PLASMID_TABLE_TITLE = (
    "Supplementary Table 3: List of plasmids used in this study outside of cycles "
    "DBTL1-6"
)
PLASMID_TABLE_HEADER: tuple[str, ...] = (
    "Plasmid",
    "JBEI Accession No.",
    "Plasmid Description",
    "Supplementary Reference",
)
#: Measured on the pinned MOESM7: 360 arrays, 60 in each of DBTL1-6, every one with its
#: own JBEI accession, and the ``Vector`` cell constant within a cycle.
EXPECTED_BUILT_ARRAYS = 360
EXPECTED_ARRAYS_PER_CYCLE = 60
ARRAY_CYCLES: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
#: The DBTL cycle the released array table does not cover. Supplementary Table 3 lists
#: the DBTL0 single-guide plasmids under their own names with no ``Vector`` column.
DBTL0_CYCLE = 0
#: Every dCas9 vector's description must name its effector, so a renamed column or a
#: non-dCas9 plasmid in the ``Vector`` cell stops the build.
DCAS9_PART_TOKEN = "dCas9"


class ArrayRow(BaseModel):
    """One built CRISPRi array of Supplementary Table 4, verbatim."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    plasmid_name: str
    accession: str
    cycle: int
    construct_index: int
    n_sgrnas: int
    vector: str


class PlasmidRow(BaseModel):
    """One plasmid of Supplementary Table 3, verbatim."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    accession: str
    description: str
    reference: str


class Dcas9Vector(BaseModel):
    """One released dCas9 vector: its ``Vector`` cell joined to its plasmid row.

    ``name`` is Supplementary Table 4's own cell, stored verbatim on the record, and
    ``plasmid_table_name`` is how Supplementary Table 3 spells the same plasmid. The two
    differ for the repaired vector (``DBTL3-6_Vector`` against ``pDBTL3-6_Vector``), so
    the accession is what identifies it.

    ``released_accession`` is Supplementary Table 3's cell verbatim and ``accession`` is
    what the record carries. They are the same for every vector but pIY989, whose
    released cell is proven wrong by three sources and corrected through
    :data:`DCAS9_VECTOR_ACCESSION_CORRECTIONS`; keeping both is what makes the released
    cell readable from our own files beside the correction.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    accession: str
    released_accession: str
    plasmid_table_name: str
    description: str

    @property
    def accession_was_corrected(self) -> bool:
        """Whether the stored accession is not the one Supplementary Table 3 printed."""
        return self.accession != self.released_accession


def read_piy989_sequence(data_root: str | None = None) -> str:
    """The pre-repair vector's sequence, read from the pinned deposit.

    Verifies the deposited GenBank's sha256 before parsing, then returns the ``ORIGIN``
    sequence uppercased. 11,329 bp circular, as the LOCUS line states.
    """
    path = raw_mirror_dir(data_root) / REGISTRY_PIY989_REL
    if not path.exists():
        raise RuntimeError(
            f"{path} is missing; MANUAL RECIPE: {REGISTRY_MANUAL_RECIPE}"
        )
    verify_sha256(path, REGISTRY_PIY989_SHA256)
    text = path.read_text()
    origin = text[text.index("ORIGIN") :].split("\n", 1)[1]
    return "".join(re.findall(r"[acgtACGT]+", origin)).upper()


def dcas9_vector_repeat_sites(data_root: str | None = None) -> tuple[int, ...]:
    """Every 1-based start of the 55 bp linker-1 repeat in the deposited map.

    Re-derived from the bytes rather than trusted from :data:`DCAS9_VECTOR_L1_SITES`, so
    a re-deposit that changed the plasmid would move these and fail the test that pins
    them. The unit searched is suffix + L1 + prefix, which is what makes it a repeat a
    recombinase can act on.
    """
    sequence = read_piy989_sequence(data_root)
    unit = (
        DCAS9_VECTOR_LINKER_SUFFIX
        + DCAS9_VECTOR_L1_SEQUENCE
        + DCAS9_VECTOR_LINKER_PREFIX
    )
    starts: list[int] = []
    at = sequence.find(unit)
    while at != -1:
        starts.append(at + 1)
        at = sequence.find(unit, at + 1)
    return tuple(starts)


def derived_dbtl3_6_vector_sequence(data_root: str | None = None) -> str:
    """The repaired vector, DERIVED and never released, as L1 -> L7 at one site.

    No bytes for pDBTL3-6_Vector are in our files: a registry search for ``273384``
    returns no exact match (owner, 2026-12-21), which rules out an accession-named
    deposit, while a by-name search is still outstanding. This substitutes L7 for the L1 copy at
    :data:`DCAS9_VECTOR_REPAIRED_SITE`, which is 45 bases for 45, so the derived plasmid
    keeps pIY989's 11,329 bp and carries one L1 copy instead of two.

    The result is a RECONSTRUCTION and is never stored as released bytes, never given a
    sha256 pin standing for the authors' plasmid, and never pointed at by an
    ``ArtifactRef`` that claims to be the repaired vector. It is superseded the moment
    the released map is found or the authors confirm it.
    """
    sequence = read_piy989_sequence(data_root)
    start, end = DCAS9_VECTOR_REPAIRED_SITE
    if sequence[start - 1 : end] != DCAS9_VECTOR_L1_SEQUENCE:
        raise RuntimeError(
            f"the deposited map does not carry L1 at {start}..{end}; the repair cannot "
            "be derived against bytes that moved"
        )
    return sequence[: start - 1] + DCAS9_VECTOR_L7_SEQUENCE + sequence[end:]


def _supplementary_table_rows(
    path: str, *, title: str, header: tuple[str, ...], label: str
) -> list[tuple[Any, ...]]:
    """Body rows of a one-sheet supplementary table, title and header asserted first."""
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows = [row for row in book.worksheets[0].iter_rows(values_only=True)]
    finally:
        book.close()
    if not rows or str(rows[0][0]).strip() != title:
        raise RuntimeError(f"{label} title cell is {rows[0][0]!r}, not {title!r}")
    found = tuple(str(cell).strip() for cell in rows[2][: len(header)])
    if found != header:
        raise RuntimeError(f"{label} header changed: {found!r} is not {header!r}")
    return [row for row in rows[3:] if any(cell is not None for cell in row)]


def read_array_rows(path: str) -> list[ArrayRow]:
    """Supplementary Table 4's 360 built CRISPRi arrays, verbatim."""
    rows = _supplementary_table_rows(
        path,
        title=ARRAY_TABLE_TITLE,
        header=ARRAY_TABLE_HEADER,
        label="Supplementary Table 4",
    )
    return [
        ArrayRow(
            plasmid_name=str(name).strip(),
            accession=str(accession).strip(),
            cycle=int(cycle),
            construct_index=int(construct),
            n_sgrnas=int(n_sgrnas),
            vector=str(vector).strip(),
        )
        for name, accession, cycle, construct, n_sgrnas, vector in (
            row[:6] for row in rows
        )
    ]


def read_plasmid_rows(path: str) -> list[PlasmidRow]:
    """Supplementary Table 3's plasmids, verbatim."""
    rows = _supplementary_table_rows(
        path,
        title=PLASMID_TABLE_TITLE,
        header=PLASMID_TABLE_HEADER,
        label="Supplementary Table 3",
    )
    return [
        PlasmidRow(
            name=str(name).strip(),
            accession=str(accession).strip(),
            description=str(description).strip(),
            reference=str(reference).strip(),
        )
        for name, accession, description, reference in (row[:4] for row in rows)
    ]


def dcas9_vectors_by_cycle(
    arrays: Sequence[ArrayRow], plasmids: Sequence[PlasmidRow]
) -> dict[int, Dcas9Vector]:
    """The dCas9 vector each DBTL1-6 cycle's arrays were built in, from the two tables.

    The table decides, not this function: it groups Supplementary Table 4's rows by
    cycle and refuses a cycle whose ``Vector`` cells are not all one value, so a release
    that mixed two vectors inside a cycle could not be flattened to one. Each cell is
    then resolved to its Supplementary Table 3 row -- by the cell verbatim, or by the
    cell with Table 3's leading ``p`` -- and the row's description must name dCas9.

    The row's accession is carried as ``released_accession`` and is what the record
    stores, with ONE pinned substitution: pIY989's released ``JBx_249165`` is a proven
    mis-citation of another plasmid's accession and is stored as ``JBx_249567``
    (:data:`DCAS9_VECTOR_ACCESSION_CORRECTIONS`, authorized by
    :data:`DCAS9_VECTOR_ACCESSION_CORRECTION_SIGNOFF`). The substitution is keyed on the
    plasmid name AND the released accession together, so it applies only to the exact
    cell it was proven against.
    """
    by_cycle: dict[int, set[str]] = defaultdict(set)
    counts: Counter[int] = Counter()
    for row in arrays:
        by_cycle[row.cycle].add(row.vector)
        counts[row.cycle] += 1
    if tuple(sorted(by_cycle)) != ARRAY_CYCLES:
        raise RuntimeError(
            f"Supplementary Table 4 covers cycles {sorted(by_cycle)}, not "
            f"{list(ARRAY_CYCLES)}"
        )
    if len(arrays) != EXPECTED_BUILT_ARRAYS or set(counts.values()) != {
        EXPECTED_ARRAYS_PER_CYCLE
    }:
        raise RuntimeError(
            f"Supplementary Table 4 releases {len(arrays)} arrays "
            f"{dict(sorted(counts.items()))}; the pinned workbook holds "
            f"{EXPECTED_BUILT_ARRAYS}, {EXPECTED_ARRAYS_PER_CYCLE} per cycle"
        )
    accessions = {row.accession for row in arrays}
    if len(accessions) != len(arrays):
        raise RuntimeError(
            f"Supplementary Table 4's {len(arrays)} arrays carry {len(accessions)} "
            "distinct JBEI accessions; each built array has its own"
        )
    mixed = {
        cycle: sorted(cells) for cycle, cells in by_cycle.items() if len(cells) > 1
    }
    if mixed:
        raise RuntimeError(
            f"Supplementary Table 4 releases more than one Vector per cycle: {mixed}. "
            "A per-cycle vector is then wrong and the join must be per array"
        )
    by_name: dict[str, list[PlasmidRow]] = defaultdict(list)
    for plasmid in plasmids:
        by_name[plasmid.name].append(plasmid)
    resolved: dict[int, Dcas9Vector] = {}
    for cycle, cells in sorted(by_cycle.items()):
        cell = cells.pop()
        candidates = by_name.get(cell) or by_name.get(f"p{cell}") or []
        if len(candidates) != 1:
            raise RuntimeError(
                f"Supplementary Table 4's Vector {cell!r} matches {len(candidates)} "
                "Supplementary Table 3 plasmids by name or by a leading 'p'; exactly "
                "one row must carry its accession"
            )
        plasmid = candidates[0]
        if DCAS9_PART_TOKEN not in plasmid.description:
            raise RuntimeError(
                f"Supplementary Table 3 describes vector {cell!r} as "
                f"{plasmid.description!r}, which does not name {DCAS9_PART_TOKEN}"
            )
        resolved[cycle] = Dcas9Vector(
            name=cell,
            accession=DCAS9_VECTOR_ACCESSION_CORRECTIONS.get(
                (plasmid.name, plasmid.accession), plasmid.accession
            ),
            released_accession=plasmid.accession,
            plasmid_table_name=plasmid.name,
            description=plasmid.description,
        )
    return resolved


def dcas9_vector_gap() -> ProvenanceGap:
    """The typed absence of a released vector cell, for a culture outside Table 4.

    Supplementary Table 4 is the only released table with a ``Vector`` column and it
    covers DBTL1-6 only. The DBTL0 cultures, the four Source Data panels and the
    off-target proteome panel therefore have no released statement of which dCas9 vector
    they carry, and the loader states that absence rather than reading one off a part
    string: the DBTL0 plasmid descriptions and the off-target ``OTS_Screen_*``
    descriptions ARE the pre- and post-repair part strings respectively, but a part
    string is not a vector cell and inferring the name from it would be this loader
    asserting what the release does not.
    """
    return ProvenanceGap(
        field="effector_vector_name",
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=Provenance(
            source_uri=ARRAYS_XLSX,
            citation_key=CITATION_KEY,
            sha256=ARRAYS_SHA256,
            method="published Supplementary Data 4 workbook (mirror), every row",
            page=ARRAY_TABLE_TITLE,
        ),
        note=str(DCAS9_VECTOR_PRE_REPAIR_CYCLES.note),
    )


class ProteomeRow(BaseModel):
    """One (sample, replicate, protein) cell of the released off-target proteome."""

    sample: str
    replicate: str
    protein: str
    accession: str
    entry_name: str
    description: str
    top3_signal: float


def read_proteome_rows(path: str) -> list[ProteomeRow]:
    """Every cell of the released off-target-study Top3 abundance matrix."""
    header, rows = _sheet_rows(path, SHEET_PROTEOME)
    expected = [
        "Protein.Group",
        "Protein.Names",
        "Protein",
        "Protein.Description",
        "Sample",
        "Replicate",
        "Top_3pep_counts_mean",
    ]
    if list(header[:7]) != expected:
        raise RuntimeError(f"{SHEET_PROTEOME} header changed: {header!r}")
    return [
        ProteomeRow(
            accession=str(row[0]).strip(),
            entry_name=str(row[1]).strip(),
            protein=str(row[2]).strip(),
            description=str(row[3]).strip(),
            sample=str(row[4]).strip(),
            replicate=str(row[5]).strip(),
            top3_signal=float(row[6]),
        )
        for row in rows
    ]


# --- the deposited Dryad campaign proteome ------------------------------------
class CampaignCulture(BaseModel):
    """One released culture of the campaign proteome: its identity and its titer.

    ``construct_name`` and ``replicate`` come from ``Line_name``, which the titer
    family also keys on, NOT from ``Line``: measured on the pinned bytes, ``Line``
    carries a ``PRT1093_`` prefix in DBTL6 that ``Line_name`` does not
    (:data:`CAMPAIGN_LINE_COLUMN_RULE`).
    """

    cycle: int
    construct_name: str
    replicate: int
    line_cell: str = Field(description="the 'Line' cell, verbatim")
    is_control: bool
    titer_mg_per_l: float


class CampaignProteome(BaseModel):
    """The deposited campaign proteome: its cultures, accessions and cells."""

    model_config = ConfigDict(extra="forbid")

    accessions: tuple[str, ...] = Field(
        description="the UniProt accession column headers, in released order"
    )
    cultures: tuple[CampaignCulture, ...]
    #: ``(culture index, accession) -> released percent-of-proteome``. Blank cells are
    #: ABSENT from this map by :data:`CAMPAIGN_BLANK_IS_ABSENT`; a released 0 is in it.
    cells: dict[tuple[int, str], float]
    blank_cells: int
    zero_cells: int


def read_campaign_proteome(path: str) -> CampaignProteome:
    """Read the deposited Top3 matrix: every culture, every accession, every cell.

    Refuses a header whose six leading columns are not :data:`DRYAD_KEY_COLUMNS`, a
    titer unit column holding anything but :data:`DRYAD_TITER_UNIT`, a ``Line_name``
    with no ``-R<n>`` suffix, and a repeated ``(cycle, Line_name)`` identity.
    """
    frame = pd.read_csv(path)
    header = tuple(str(column) for column in frame.columns)
    if header[: len(DRYAD_KEY_COLUMNS)] != DRYAD_KEY_COLUMNS:
        raise RuntimeError(
            f"{osp.basename(path)} leads with {header[:6]!r}, not {DRYAD_KEY_COLUMNS!r}"
        )
    units = set(frame["Isoprenol_titer_units"].astype(str))
    if units != {DRYAD_TITER_UNIT}:
        raise RuntimeError(
            f"{osp.basename(path)} states titer units {sorted(units)!r}; "
            f"{CAMPAIGN_TITER_IN_MG_PER_L.quote!r} says {DRYAD_TITER_UNIT}"
        )
    accessions = header[len(DRYAD_KEY_COLUMNS) :]
    cultures: list[CampaignCulture] = []
    seen: set[tuple[int, str, int]] = set()
    for cycle, line_name, line_cell in zip(
        frame["DBTL_Cycle"], frame["Line_name"], frame["Line"], strict=True
    ):
        match = REPLICATE_RE.match(str(line_name))
        if match is None:
            raise RuntimeError(f"Line_name {line_name!r} has no -R<n> replicate suffix")
        construct = match.group("base")
        replicate = int(match.group("replicate"))
        identity = (int(cycle), construct, replicate)
        if identity in seen:
            raise RuntimeError(f"{identity} appears twice in {osp.basename(path)}")
        seen.add(identity)
        cultures.append(
            CampaignCulture(
                cycle=int(cycle),
                construct_name=construct,
                replicate=replicate,
                line_cell=str(line_cell),
                is_control=construct.startswith(KO_ARRAY_CONTROL_LINE),
                titer_mg_per_l=0.0,
            )
        )
    titers = frame["Isoprenol_titer"].astype(float).tolist()
    cultures = [
        culture.model_copy(update={"titer_mg_per_l": float(titer)})
        for culture, titer in zip(cultures, titers, strict=True)
    ]
    block = frame[list(accessions)]
    values = block.to_numpy(dtype=float, na_value=math.nan)
    cells: dict[tuple[int, str], float] = {}
    blank = 0
    zero = 0
    for row_index in range(values.shape[0]):
        row = values[row_index]
        for column_index, accession in enumerate(accessions):
            value = float(row[column_index])
            if math.isnan(value):
                blank += 1
                continue
            if value == 0.0:
                zero += 1
            cells[(row_index, accession)] = value
    return CampaignProteome(
        accessions=accessions,
        cultures=tuple(cultures),
        cells=cells,
        blank_cells=blank,
        zero_cells=zero,
    )


class CampaignMetadataRow(BaseModel):
    """One row of the deposited per-culture metadata CSV, as the loader reads it."""

    model_config = ConfigDict(extra="forbid")

    cycle: int
    line_name: str
    line_cell: str
    genes_targeted: str | None = Field(
        description="the 'Genes_targeted_for_CRISPRi' cell, or None when it is blank"
    )
    values: dict[str, str] = Field(
        description="the environment columns, as strings, verbatim"
    )


#: The metadata columns this loader asserts the shared environment against, and the
#: value each must carry in every row. Every one is the same in all 1,497 rows
#: (measured 2026-10-09), which is what makes the file a cross-source oracle for
#: :func:`production_environment` rather than a per-culture variable.
CAMPAIGN_ENVIRONMENT_COLUMNS: dict[str, str] = {
    "Culture_volume": "1.5",
    "Culture_format": "48-well BioLector flower plate",
    "Growth_temperature_Celsius": "24",
    "Shaking_speed_rpm": "1000",
    "Media": "M9-NREL",
    "Carbon_source": "Glucose",
    "Carbon_source_concentration": "20",
    "Carbon_source_concentration_units": "g/L",
    "Inducer": "L-arabinose",
    "Inducer_concentration": "2",
    "Inducer_concentration_units": "g/L",
    "Induction_time_point": "8",
    "Induction_time_point_units": "hr",
    "Assay_type": "Proteomics, Isoprenol_titer",
    "Assay_time_point": "48",
    "Assay_time_point_units": "hr",
    "Organism": "Pseudomonas putida KT2440",
    "Strain_ID": "IY1449b",
}


def read_campaign_metadata(path: str) -> list[CampaignMetadataRow]:
    """Read the deposited per-culture metadata CSV.

    The file is UTF-8 with a BOM, so its first header cell is read by position rather
    than by name; every other column is read by name and a missing one refuses.
    """
    frame = pd.read_csv(path)
    frame = frame.rename(columns={frame.columns[0]: "DBTL_Cycle"})
    missing = sorted(
        set(CAMPAIGN_ENVIRONMENT_COLUMNS)
        | {"DBTL_Cycle", "Line_name", "Line", "Genes_targeted_for_CRISPRi"}
        - set(frame.columns)
    )
    absent = [column for column in missing if column not in frame.columns]
    if absent:
        raise RuntimeError(f"{osp.basename(path)} has no columns {absent}")
    rows: list[CampaignMetadataRow] = []
    for record in frame.to_dict("records"):
        gene_cell = record["Genes_targeted_for_CRISPRi"]
        rows.append(
            CampaignMetadataRow(
                cycle=int(record["DBTL_Cycle"]),
                line_name=str(record["Line_name"]),
                line_cell=str(record["Line"]),
                genes_targeted=(
                    None if gene_cell is None or pd.isna(gene_cell) else str(gene_cell)
                ),
                values={
                    column: str(record[column])
                    for column in CAMPAIGN_ENVIRONMENT_COLUMNS
                },
            )
        )
    return rows


class KoPanelRow(BaseModel):
    """One released culture of ``Figure 6a``: a KO background, an arm and a titer."""

    background: str
    arm: Literal["CRISPRi", "Target", "Non-target"]
    titer_mg_per_l: float


def read_ko_panel_rows(path: str) -> list[KoPanelRow]:
    """Every row of ``Figure 6a``, after asserting ``Supplementary Figure 11`` matches.

    The two sheets are one export of one panel: measured on the pinned workbook they
    are the same 105 rows in the same order, cell for cell. A disagreement means the
    workbook is not the one this loader was written against, so it refuses.
    """
    header, rows = _sheet_rows(path, SHEET_KO_PANEL)
    alt_header, alt = _sheet_rows(path, SHEET_KO_PANEL_ALT)
    expected = ["Strain", "Type", "Titer"]
    if list(header[:3]) != expected or list(alt_header[:3]) != expected:
        raise RuntimeError(
            f"{SHEET_KO_PANEL} / {SHEET_KO_PANEL_ALT} header changed: "
            f"{header!r} / {alt_header!r}"
        )
    if [tuple(row) for row in rows] != [tuple(row) for row in alt]:
        raise RuntimeError(
            f"{SHEET_KO_PANEL} and {SHEET_KO_PANEL_ALT} are not the same rows; they "
            "are one export of one panel on the pinned bytes"
        )
    return [
        KoPanelRow(
            background=str(background).strip(),
            arm=str(arm).strip(),  # type: ignore[arg-type]
            titer_mg_per_l=float(titer),
        )
        for background, arm, titer in rows
    ]


class KoArrayRow(BaseModel):
    """One released culture of ``Figure 6d``: a line name, an arm and a titer."""

    line_name: str
    arm: Literal["CRISPRi", "KO Only", "CRISPRi and KO"]
    replicate: str
    titer_mg_per_l: float


def read_ko_array_rows(path: str) -> list[KoArrayRow]:
    """Every row of ``Figure 6d``, the KO-only and CRISPRi-on-a-KO panel."""
    header, rows = _sheet_rows(path, SHEET_KO_ARRAYS)
    if list(header[:4]) != ["Line Name", "Type", "Replicate", "Isoprenol"]:
        raise RuntimeError(f"{SHEET_KO_ARRAYS} header changed: {header!r}")
    return [
        KoArrayRow(
            line_name=str(row[0]).strip(),
            arm=str(row[1]).strip(),  # type: ignore[arg-type]
            replicate=str(row[2]).strip(),
            titer_mg_per_l=float(row[3]),
        )
        for row in rows
    ]


class OffTargetTiterRow(BaseModel):
    """One released culture of ``Supplementary Figure 13d``."""

    sample: str
    replicate: str
    titer_mg_per_l: float


def read_offtarget_titer_rows(path: str) -> list[OffTargetTiterRow]:
    """Every row of ``Supplementary Figure 13d``, the off-target panel's titer arm."""
    header, rows = _sheet_rows(path, SHEET_OFFTARGET_TITER)
    if list(header[:3]) != ["Sample", "Replicate", "titer"]:
        raise RuntimeError(f"{SHEET_OFFTARGET_TITER} header changed: {header!r}")
    return [
        OffTargetTiterRow(
            sample=str(sample).strip(),
            replicate=str(replicate).strip(),
            titer_mg_per_l=float(titer),
        )
        for sample, replicate, titer in rows
    ]


class OverexpressionTiterRow(BaseModel):
    """One released culture of ``Supplementary Figure 12bd``."""

    strain: str
    replicate: str
    inducer_level: float
    titer_mg_per_l: float


def read_overexpression_titer_rows(path: str) -> list[OverexpressionTiterRow]:
    """Every row of ``Supplementary Figure 12bd``, the overexpression titer panel."""
    header, rows = _sheet_rows(path, SHEET_OVEREXPRESSION_TITER)
    if list(header[:4]) != [
        "Strain",
        "Replicate",
        "Inducer concentration",
        "Isoprenol",
    ]:
        raise RuntimeError(f"{SHEET_OVEREXPRESSION_TITER} header changed: {header!r}")
    return [
        OverexpressionTiterRow(
            strain=str(strain).strip(),
            replicate=str(replicate).strip(),
            inducer_level=float(inducer),
            titer_mg_per_l=float(titer),
        )
        for strain, replicate, inducer, titer in rows
    ]


class OverexpressionProteomeRow(BaseModel):
    """One (sample, replicate, protein) cell of ``Supplementary Figure 12ac``."""

    sample: str
    strain: str
    inducer_level: float
    replicate: str
    protein: str
    accession: str
    entry_name: str
    description: str
    top3_signal: float


def read_overexpression_proteome_rows(path: str) -> list[OverexpressionProteomeRow]:
    """Every cell of ``Supplementary Figure 12ac``'s Top3 abundance matrix.

    Same column set and same Top3 scale as :data:`SHEET_PROTEOME`, plus the ``Strain``
    and ``Inducer concentration`` columns the overexpression panel varies. The loader
    consumes ``Top_3pep_counts_mean``, so both proteome panels store one
    ``measurement_type``.
    """
    header, rows = _sheet_rows(path, SHEET_OVEREXPRESSION_PROTEOME)
    expected = [
        "Protein.Group",
        "Protein.Names",
        "Protein",
        "Protein.Description",
        "Sample",
        "Strain",
        "Inducer concentration",
        "Replicate",
        "Top_3pep_counts_mean",
    ]
    if list(header[:9]) != expected:
        raise RuntimeError(
            f"{SHEET_OVEREXPRESSION_PROTEOME} header changed: {header!r}"
        )
    return [
        OverexpressionProteomeRow(
            accession=str(row[0]).strip(),
            entry_name=str(row[1]).strip(),
            protein=str(row[2]).strip(),
            description=str(row[3]).strip(),
            sample=str(row[4]).strip(),
            strain=str(row[5]).strip(),
            inducer_level=float(row[6]),
            replicate=str(row[7]).strip(),
            top3_signal=float(row[8]),
        )
        for row in rows
    ]


class FoldChangeRow(BaseModel):
    """One released ``(protein key, contrast)`` log2 fold change and its -log10 p-value."""

    sheet: str
    contrast: str
    protein: str
    log2_fold_change: float
    neg_log10_p_value: float


def p_value_from_neg_log10(value: float) -> float:
    """``p = 10**-x`` for an UNSIGNED -log10 p-value, with the round trip asserted.

    The released column is -log10(p), so the probability is recovered by exact
    arithmetic rather than estimated. The inverse is checked on every value because a
    conversion that is not reversible is not the same number the source released.
    """
    if value < 0.0 or not math.isfinite(value):
        raise RuntimeError(
            f"a -log10 p-value must be a non-negative finite number, got {value!r}"
        )
    probability = float(10.0**-value)
    if not 0.0 < probability <= 1.0:
        raise RuntimeError(f"10**-{value} is {probability}, not a probability")
    back = -math.log10(probability)
    if abs(back - value) > P_VALUE_ROUND_TRIP_TOL:
        raise RuntimeError(
            f"the p-value conversion is not reversible: -log10(10**-{value}) = {back}"
        )
    if probability >= FOLD_CHANGE_P_VALUE_CEILING:
        raise RuntimeError(
            f"p = {probability} is not below the {FOLD_CHANGE_P_VALUE_CEILING} the "
            f"caption states the sheet is filtered at ('{_Q_FIG5B}')"
        )
    return probability


def _fold_change_column_pairs(
    header: Sequence[Any], sheet: str
) -> list[tuple[str, int, int]]:
    """``(contrast, fold-change column, p-value column)`` for each released contrast.

    The p-value column must be the fold-change column's immediate right neighbor and
    must carry the same contrast name, so a reordered or renamed export is refused
    rather than silently paired with the wrong statistic.
    """
    pairs: list[tuple[str, int, int]] = []
    for index, cell in enumerate(header):
        name = "" if cell is None else str(cell)
        if not name.endswith(FOLD_CHANGE_SUFFIX):
            continue
        contrast = name[: -len(FOLD_CHANGE_SUFFIX)]
        expected = f"{contrast}{NEG_LOG10_P_VALUE_SUFFIX}"
        neighbor = index + 1
        if neighbor >= len(header) or str(header[neighbor]) != expected:
            raise RuntimeError(
                f"{sheet}: column {name!r} is not followed by {expected!r}; the sheet's "
                "fold-change / p-value pairing changed"
            )
        pairs.append((contrast, index, neighbor))
    if not pairs:
        raise RuntimeError(f"{sheet}: no {FOLD_CHANGE_SUFFIX} column")
    return pairs


def read_fold_change_rows(path: str, sheet: str) -> list[FoldChangeRow]:
    """Every released fold-change cell of one sheet, long-form.

    A fold change and its p-value are released together or not at all, and the two
    sheets are ragged: a protein a contrast did not test is an empty pair of cells and
    becomes no row, never a 0 and never a 1. ``SHEET_KO_FOLD_CHANGE`` additionally
    carries 181 rows that hold a ``primary_name`` with no ``Locus Name`` and no value;
    they are skipped, and one that ever carries a value stops the build.
    """
    header, rows = _sheet_rows(path, sheet)
    pairs = _fold_change_column_pairs(header, sheet)
    out: list[FoldChangeRow] = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        key = row[0]
        if key is None:
            if any(row[fc] is not None or row[pv] is not None for _, fc, pv in pairs):
                raise RuntimeError(
                    f"{sheet}: a row with no 'Locus Name' carries a value; the key "
                    "column cannot be dropped"
                )
            continue
        protein = str(key)
        for contrast, fc, pv in pairs:
            value, significance = row[fc], row[pv]
            if value is None:
                if significance is not None:
                    raise RuntimeError(
                        f"{sheet}/{contrast}/{protein}: a p-value with no fold change"
                    )
                continue
            if significance is None:
                raise RuntimeError(
                    f"{sheet}/{contrast}/{protein}: a fold change with no p-value"
                )
            identity = (contrast, protein)
            if identity in seen:
                raise RuntimeError(
                    f"{sheet}: {identity} appears twice; one contrast cannot give one "
                    "protein two fold changes"
                )
            seen.add(identity)
            out.append(
                FoldChangeRow(
                    sheet=sheet,
                    contrast=contrast,
                    protein=protein,
                    log2_fold_change=float(value),
                    neg_log10_p_value=float(significance),
                )
            )
    if not out:
        raise RuntimeError(f"{sheet}: no released fold change")
    return out


def fold_change_contrasts(path: str, sheet: str) -> tuple[str, ...]:
    """The sheet's contrast column names, in released order."""
    header, _ = _sheet_rows(path, sheet)
    return tuple(
        contrast for contrast, _, _ in _fold_change_column_pairs(header, sheet)
    )


def read_best_array_heatmap(
    path: str,
) -> tuple[tuple[str, ...], tuple[str, ...], list[float]]:
    """``SHEET_BEST_ARRAY_HEATMAP``'s keys, strain columns and values.

    Read ONLY to measure the refusal in :data:`BEST_ARRAY_HEATMAP_REFUSAL`; nothing
    this returns reaches a record.
    """
    header, rows = _sheet_rows(path, SHEET_BEST_ARRAY_HEATMAP)
    strains = tuple(str(cell) for cell in header[1:] if cell is not None)
    keys = tuple(str(row[0]) for row in rows)
    values = [float(cell) for row in rows for cell in row[1:] if cell is not None]
    return keys, strains, values


def assert_fold_change_pointer(path: str) -> str:
    """Prove the Supplementary Fig. 9 caption describes ``SHEET_FOLD_CHANGE``.

    The Source Data devotes a sheet to Supplementary Figure 9 and puts one cell in it.
    That cell is what makes the caption's "compared to the non-target control strain" a
    statement about this sheet's denominator rather than about a different figure, so
    it is asserted on the pinned bytes before a ``reference_basis`` is written.
    """
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        if SHEET_FOLD_CHANGE_POINTER not in book.sheetnames:
            raise RuntimeError(
                f"{osp.basename(path)} has no sheet {SHEET_FOLD_CHANGE_POINTER!r}"
            )
        cells = [
            str(cell)
            for row in book[SHEET_FOLD_CHANGE_POINTER].iter_rows(values_only=True)
            for cell in row
            if cell is not None
        ]
    finally:
        book.close()
    if cells != [FOLD_CHANGE_POINTER_CELL]:
        raise RuntimeError(
            f"{SHEET_FOLD_CHANGE_POINTER} holds {cells!r}, not "
            f"[{FOLD_CHANGE_POINTER_CELL!r}]; the Supplementary Fig. 9 caption can no "
            f"longer be read as a statement about {SHEET_FOLD_CHANGE}"
        )
    return (
        f"{SHEET_FOLD_CHANGE_POINTER} holds exactly one cell, "
        f"{FOLD_CHANGE_POINTER_CELL!r}, so its caption "
        f"('{_Q_SI_FIG9_TITLE}') states {SHEET_FOLD_CHANGE}'s denominator"
    )


def assert_fold_change_contrasts_are_released_strains(path: str) -> list[str]:
    """Join every fold-change contrast column to the strains the release names.

    ``SHEET_FOLD_CHANGE``'s columns must all be single-guide CRISPRi constructs of the
    campaign, which is what licenses the genotype each record is written with; a column
    that is not stops the build. The ``SHEET_KO_FOLD_CHANGE`` columns are only MEASURED
    against the same universes, because the eight unstored ones are ledgered by that
    measurement rather than built.
    """
    titer_rows = read_titer_rows(path)
    constructs = {row.construct_name for row in titer_rows}
    ko_backgrounds = {row.background for row in read_ko_panel_rows(path)}
    proofs: list[str] = []
    singles = fold_change_contrasts(path, SHEET_FOLD_CHANGE)
    missing = [tag for tag in singles if tag not in constructs]
    if missing:
        raise RuntimeError(
            f"{SHEET_FOLD_CHANGE} columns {missing} are not released {SHEET_TITER} "
            "constructs, so the single-guide CRISPRi genotype is not sourced for them"
        )
    off_pattern = [tag for tag in singles if not LOCUS_TAG_RE.fullmatch(tag)]
    if off_pattern:
        raise RuntimeError(
            f"{SHEET_FOLD_CHANGE} columns {off_pattern} are not single PP_ locus tags"
        )
    proofs.append(
        f"all {len(singles)} {SHEET_FOLD_CHANGE} contrast columns are single PP_ locus "
        f"tags released as single-guide {SHEET_TITER} constructs"
    )
    for contrast in fold_change_contrasts(path, SHEET_KO_FOLD_CHANGE):
        normalized = contrast.replace("_15", "-15") if "_15" in contrast else contrast
        proofs.append(
            f"{SHEET_KO_FOLD_CHANGE} column {contrast!r}: "
            f"{SHEET_KO_PANEL} KO background {normalized in ko_backgrounds}, "
            f"{SHEET_TITER} line name {contrast in constructs}"
        )
    return proofs


def assert_best_array_heatmap_refusal(path: str) -> list[str]:
    """Measure, and record, why ``SHEET_BEST_ARRAY_HEATMAP`` is refused.

    A refusal is a measurement here, not an opinion: the sheet's shape, density, value
    range and key form are read off the pinned bytes, and the absence of any p-value
    column is proved by the header rather than assumed.
    """
    keys, strains, values = read_best_array_heatmap(path)
    header, _ = _sheet_rows(path, SHEET_BEST_ARRAY_HEATMAP)
    significance = [
        str(cell)
        for cell in header
        if cell is not None and str(cell).endswith(NEG_LOG10_P_VALUE_SUFFIX)
    ]
    if significance:
        raise RuntimeError(
            f"{SHEET_BEST_ARRAY_HEATMAP} now releases p-value columns {significance}; "
            "the recorded refusal is stale and must be re-measured"
        )
    tags = [key for key in keys if LOCUS_TAG_RE.fullmatch(key)]
    if len(values) != len(keys) * len(strains):
        raise RuntimeError(
            f"{SHEET_BEST_ARRAY_HEATMAP} is no longer dense: {len(values)} values for "
            f"{len(keys)} keys x {len(strains)} strain columns"
        )
    return [
        f"{SHEET_BEST_ARRAY_HEATMAP} refused: {len(keys)} keys x {len(strains)} strain "
        f"columns = {len(values)} values with no empty cell, no "
        f"{NEG_LOG10_P_VALUE_SUFFIX} column, values in "
        f"[{min(values)}, {max(values)}] with median {statistics.median(values)}, and "
        f"only {len(tags)} of {len(keys)} keys a PP_ locus tag",
        f"{SHEET_BEST_ARRAY_HEATMAP} refusal reason: {BEST_ARRAY_HEATMAP_REFUSAL.note}",
    ]


def expand_locus_designation(token: str) -> tuple[str, ...]:
    """The locus tags one KO designation names, e.g. ``PP_0812-15`` -> four tags.

    A bare ``PP_xxxx`` is itself; ``PP_xxxx-yy`` is the INCLUSIVE locus-number range
    whose end shares the start's leading digits, which is what the Results' "PP_0815
    (subunits of a terminal oxidase complex PP_0812-15)" names and what Supplementary
    Table 5 corroborates by building ``IY1449b ΔPP_0812-15`` as ``PP_0813-15`` deleted
    from ``IY1449b ΔPP_0812``. A range that does not ascend is a parse error, not a
    datum to accept.
    """
    if LOCUS_TAG_RE.fullmatch(token):
        return (token,)
    match = LOCUS_RANGE_RE.match(token)
    if match is None:
        raise RuntimeError(
            f"KO designation {token!r} is neither a PP_ locus tag nor a PP_xxxx-yy "
            "locus-number range"
        )
    start = int(match.group("start"))
    end = int(f"{match.group('start')[:2]}{match.group('end')}")
    if end <= start:
        raise RuntimeError(f"KO designation {token!r} does not ascend: {start}..{end}")
    return tuple(f"PP_{number:04d}" for number in range(start, end + 1))


def parse_ko_array_line(name: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """``(deleted designations, knocked-down designations)`` of a ``Figure 6d`` line.

    ``PP_0812-15_KO`` deletes one designation and knocks nothing down;
    ``PP_0368_PP_0812-15_KO with PP_0528_PP_0815`` deletes two and knocks two down.
    Anything else raises: a line name this loader cannot read is a changed release.
    """
    match = KO_ARRAY_LINE_RE.match(name)
    if match is None:
        raise RuntimeError(
            f"{SHEET_KO_ARRAYS} line name {name!r} is neither '<designations>_KO' nor "
            "'<designations>_KO with <designations>'"
        )
    deleted = _split_designations(match.group("deleted"))
    knocked = match.group("knocked_down")
    return deleted, _split_designations(knocked) if knocked else ()


def _split_designations(label: str) -> tuple[str, ...]:
    """``PP_0368_PP_0812-15`` -> ``('PP_0368', 'PP_0812-15')``."""
    parts = re.findall(r"PP_\d{4}(?:-\d{2})?", label)
    if "_".join(parts) != label:
        raise RuntimeError(
            f"{label!r} is not PP_ designations joined by '_': parsed {parts!r}"
        )
    return tuple(parts)


def parse_construct(name: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """``(locus tags, non-tag tokens)`` of a CRISPRi construct's released name.

    ``PP_0528_PP_0751_PP_0815`` is three targets; ``PP_1607_NT1`` is one target plus a
    non-targeting filler guide occupying an array position, which perturbs no gene.
    """
    tags = tuple(LOCUS_TAG_RE.findall(name))
    residue = LOCUS_TAG_RE.sub("", name).strip("_")
    extras = tuple(token for token in residue.split("_") if token)
    return tags, extras


# --------------------------------------------------------------------------- #
# Retention bookkeeping
# --------------------------------------------------------------------------- #
class DropRule(BaseModel):
    """One retention rule, what it removed, and the items it removed."""

    rule: str
    scope: Literal["culture", "strain", "protein_key", "protein_accession"]
    description: str
    n_records: int
    items: list[str] = []


class BuildAccounting(BaseModel):
    """Everything a reader needs to audit one build's retention arithmetic."""

    dataset: str
    source_rows: int
    control_rows: int
    candidate_records: int
    kept_records: int
    dropped_records: int
    rules: list[DropRule] = []
    reconciliation: LocusTagReconciliation | None = None
    notes: list[str] = []

    def check(self) -> None:
        """The rules must account for every candidate record that was not written."""
        accounted = sum(rule.n_records for rule in self.rules)
        if self.kept_records + self.dropped_records != self.candidate_records:
            raise RuntimeError(
                f"{self.dataset}: {self.kept_records} kept + {self.dropped_records} "
                f"dropped != {self.candidate_records} candidates"
            )
        if accounted != self.dropped_records:
            raise RuntimeError(
                f"{self.dataset}: rules total {accounted}, {self.dropped_records} "
                "records are missing from the build"
            )


def _write_accounting(accounting: BuildAccounting, preprocess_dir: str) -> None:
    """Validate and write ``preprocess/build_accounting.json``."""
    accounting.check()
    os.makedirs(preprocess_dir, exist_ok=True)
    path = osp.join(preprocess_dir, "build_accounting.json")
    with open(path, "w") as handle:
        handle.write(accounting.model_dump_json(indent=2))


def _link_mirror_files(raw_dir: str, pins: Iterable[tuple[str, str, str]]) -> None:
    """Link each pinned mirror file into ``raw/`` after checking it against the manifest."""
    data_root = _data_root()
    manifest = load_manifest(data_root)
    os.makedirs(raw_dir, exist_ok=True)
    for relpath, filename, expected in pins:
        check_manifest_pin(relpath, manifest_sha256(manifest, relpath), expected)
        src = raw_mirror_dir(data_root) / relpath
        if not src.exists():
            raise RuntimeError(f"required raw artifact missing from mirror: {src}")
        link_verified(src, osp.join(raw_dir, filename), expected)


def _standard_names(genome: PPutidaKT2440Genome, tags: Iterable[str]) -> dict[str, str]:
    """Locus tag -> the genome's own gene symbol for it, falling back to the tag.

    The symbol is read from the annotation, so one gene carries one spelling across
    datasets; a locus the annotation gives no symbol keeps its tag as the common name.
    ``feature_index["symbol"]`` is ``(exact map, case-folded map)`` of name -> locus
    tags, so the exact map is inverted here.
    """
    exact, _ = genome.feature_index["symbol"]
    by_tag: dict[str, str] = {}
    for symbol, loci in exact.items():
        for locus in loci:
            by_tag.setdefault(str(locus), str(symbol))
    return {tag: by_tag.get(tag, tag) for tag in tags}


# --------------------------------------------------------------------------- #
# The four unstored titer panels of the Source Data file
#
# ``Figure 4b`` is the CRISPRi campaign and is what the 465 stored records are. Four
# further sheets release per-replicate titers of strains the campaign does NOT contain:
# chromosomal KO backgrounds, the off-target sgRNA panel, and the two overexpression
# strains. Each sheet also re-exports campaign values, so the first thing this section
# does is prove the partition, in both directions, before a record is built.
# --------------------------------------------------------------------------- #
class PanelTiterGroup(BaseModel):
    """One group of released cultures of a non-``Figure 4b`` panel: one record EACH.

    ``titers_mg_per_l`` and ``replicate_ids`` are parallel and in released order, so a
    record is one ``(replicate_id, titer)`` pair of the group. The group itself survives
    as the unit the cross-sheet proofs and the released means are stated over.
    """

    sheet: str
    group: str
    deletions: tuple[str, ...] = ()
    knockdowns: tuple[str, ...] = ()
    native_copies: tuple[str, ...] = ()
    titers_mg_per_l: tuple[float, ...]
    replicate_ids: tuple[str, ...]
    reference_key: str
    overexpression_environment: bool = False
    #: The released inducer level these cultures were grown at, in the unit
    #: :data:`INDUCER_UNIT` states. ``None`` for every panel but the overexpression one,
    #: whose cultures carry the dose as an environment perturbation.
    inducer_level: float | None = None
    note: str | None = None

    @model_validator(mode="after")
    def _check_cultures(self) -> PanelTiterGroup:
        """One label per released culture, and no label used twice in one group."""
        if len(self.replicate_ids) != len(self.titers_mg_per_l):
            raise ValueError(
                f"{self.sheet} {self.group}: {len(self.replicate_ids)} replicate labels "
                f"for {len(self.titers_mg_per_l)} released cultures"
            )
        if len(set(self.replicate_ids)) != len(self.replicate_ids):
            raise ValueError(
                f"{self.sheet} {self.group}: repeated replicate label in "
                f"{self.replicate_ids}"
            )
        return self

    def cultures(self) -> tuple[tuple[str, float], ...]:
        """``(replicate_id, titer)`` per released culture, in released order."""
        return tuple(zip(self.replicate_ids, self.titers_mg_per_l, strict=True))


class PanelTiterReference(BaseModel):
    """One reference group of a panel. Two sheets exporting ONE group share one key."""

    key: str
    sheets: tuple[str, ...]
    group: str
    titers_mg_per_l: tuple[float, ...]
    note: str


class PanelTiterPlan(BaseModel):
    """Every titer record and reference the four panels contribute, with its proofs.

    ``stored_cycle_reference`` maps a reference key to a DBTL cycle of the ALREADY
    STORED per-cycle controls, for a panel whose own control rows are a measured
    re-export of those cultures. ``proofs`` are the measured cross-sheet statements the
    build asserted, written to ``preprocess/`` so the arithmetic stays auditable.
    """

    records: list[PanelTiterGroup]
    references: list[PanelTiterReference]
    stored_cycle_reference: dict[str, int] = {}
    proofs: list[str] = []
    drops: list[DropRule] = []


def _ordered(values: Iterable[float]) -> tuple[float, ...]:
    """A group's titers sorted, so a cross-sheet identity test is replicate-order free."""
    return tuple(sorted(values))


def _assert_panel_partition(
    reexported: Mapping[str, Sequence[float]],
    novel: Mapping[str, Sequence[float]],
    stored: Collection[float],
) -> list[str]:
    """Prove the partition: the CRISPRi arms are re-exports, the KO arms are new.

    Both directions are asserted, because each is a different failure. A ``CRISPRi``
    culture that stopped matching ``Figure 4b`` means the sheets have diverged and the
    re-export reading is wrong; a KO culture that started matching it means the
    revision is about to store one titer twice. Measured on the pinned workbook: 33 of
    33 ``Figure 6a`` and 99 of 99 ``Figure 6d`` CRISPRi cultures are stored values, and
    0 of the 190 cultures of the four new arms are.
    """
    proofs: list[str] = []
    stored_set = set(stored)
    for label, values in sorted(reexported.items()):
        missing = [value for value in values if value not in stored_set]
        if missing:
            raise RuntimeError(
                f"{label}: {len(missing)} of {len(values)} {ARM_CRISPRI} cultures are "
                f"NOT {SHEET_TITER} values, so the sheets have diverged: {missing[:5]}"
            )
        proofs.append(
            f"{label} {ARM_CRISPRI}: {len(values)} of {len(values)} cultures are "
            f"already-stored {SHEET_TITER} titers, so none is taken"
        )
    for label, values in sorted(novel.items()):
        collisions = [value for value in values if value in stored_set]
        if collisions:
            raise RuntimeError(
                f"{label}: {len(collisions)} of {len(values)} new cultures ALREADY "
                f"appear in {SHEET_TITER}, so taking them would store a titer twice: "
                f"{collisions[:5]}"
            )
        proofs.append(
            f"{label}: 0 of {len(values)} cultures appear in {SHEET_TITER}, so all are "
            "genuinely new"
        )
    return proofs


def _ko_panel_groups(
    rows: Sequence[KoPanelRow],
) -> tuple[list[PanelTiterGroup], list[PanelTiterReference], list[str]]:
    """``Figure 6a``: one record per Target CULTURE, its Non-target arm the reference.

    The design is the Results' own: "pairs of knockout (KO) strains harboring either a
    non-target sgRNA or the 'target' sgRNA previously used to downregulate the KO
    gene". So the Target arm is the KO plus a knockdown of the gene it deleted, and the
    Non-target arm is the same KO carrying a sgRNA that perturbs no gene, which is a
    ``phenotype_reference`` rather than a record.

    This sheet prints NO replicate column (its three columns are ``Strain``, ``Type``
    and ``Titer``), so a culture's ``replicate_id`` is its POSITION among the rows the
    sheet releases for that ``(background, arm)``, written
    ``<background>/<arm> row <n>``. One background, ``PP_0812-15``,
    deletes four genes and its sgRNA is named only in the Results text
    (:data:`KO_MULTI_GENE_GUIDE`); a multi-gene background absent from that sourced map
    stops the build rather than getting a guessed guide.
    """
    arms: dict[str, dict[str, list[tuple[str, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        label = (
            f"{row.background}/{row.arm} row {len(arms[row.background][row.arm]) + 1}"
        )
        arms[row.background][row.arm].append((label, row.titer_mg_per_l))
    guides = dict(KO_MULTI_GENE_GUIDE.value)
    records: list[PanelTiterGroup] = []
    references: list[PanelTiterReference] = []
    proofs: list[str] = []
    for background, by_arm in sorted(arms.items()):
        deletions = expand_locus_designation(background)
        if len(deletions) == 1:
            knockdown = deletions[0]
        elif background in guides:
            knockdown = str(guides[background])
            proofs.append(
                f"{SHEET_KO_PANEL} {background}: deletes {len(deletions)} genes "
                f"{deletions} and its Target arm carries the {knockdown} sgRNA, which "
                "only the Results text names"
            )
        else:
            raise RuntimeError(
                f"{SHEET_KO_PANEL} background {background!r} deletes "
                f"{len(deletions)} genes and no mirrored statement names the sgRNA its "
                f"{ARM_KO_TARGET} arm carries; KO_MULTI_GENE_GUIDE must gain a sourced "
                "entry before it can be stored"
            )
        target = by_arm[ARM_KO_TARGET]
        non_target = by_arm[ARM_KO_NONTARGET]
        if not target or not non_target:
            raise RuntimeError(
                f"{SHEET_KO_PANEL} background {background!r} has {len(target)} "
                f"{ARM_KO_TARGET} and {len(non_target)} {ARM_KO_NONTARGET} cultures; "
                "the panel is pairs"
            )
        key = f"non_target:{background}"
        records.append(
            PanelTiterGroup(
                sheet=SHEET_KO_PANEL,
                group=f"{background}/{ARM_KO_TARGET}",
                deletions=deletions,
                knockdowns=(knockdown,),
                titers_mg_per_l=tuple(titer for _, titer in target),
                replicate_ids=tuple(label for label, _ in target),
                reference_key=key,
            )
        )
        references.append(
            PanelTiterReference(
                key=key,
                sheets=(SHEET_KO_PANEL,),
                group=f"{background}/{ARM_KO_NONTARGET}",
                titers_mg_per_l=tuple(titer for _, titer in non_target),
                note=(
                    f"the Δ{background} background carrying a NON-targeting sgRNA, "
                    f"which perturbs no gene, so it is this record's reference rather "
                    f"than a record of its own ({CONTROL_AS_RECORD})"
                ),
            )
        )
    return records, references, proofs


def _ko_array_groups(
    rows: Sequence[KoArrayRow], control_titers: Mapping[int, Sequence[float]]
) -> tuple[list[PanelTiterGroup], list[str]]:
    """``Figure 6d``: one record per KO-only and CRISPRi-on-a-KO CULTURE.

    The sheet's own ``Control`` triplicate is measured to be three of the twelve DBTL6
    control cultures ``Figure 4b`` already releases, so these records point at the
    stored DBTL6 ``phenotype_reference`` (n = 12) rather than at a three-culture copy
    of three of its members, and those three cultures are stored nowhere twice.

    This sheet DOES print a ``Replicate`` column, so a culture's ``replicate_id`` is
    ``<Line Name>/<Replicate>``, both cells verbatim. The line name is kept because a
    genotype can be released by two sheets: ``PP_0812-15_KO with PP_0815`` here and
    ``PP_0812-15`` / ``Target`` in ``Figure 6a`` are the same deletion set with the same
    knockdown, so the released group a culture belongs to must stay readable off the
    record.
    """
    groups: dict[tuple[str, str], list[tuple[str, float]]] = defaultdict(list)
    for row in rows:
        groups[(row.line_name, row.arm)].append(
            (f"{row.line_name}/{row.replicate}", row.titer_mg_per_l)
        )
    control = groups.pop((KO_ARRAY_CONTROL_LINE, ARM_CRISPRI), None)
    if control is None:
        raise RuntimeError(
            f"{SHEET_KO_ARRAYS} has no {KO_ARRAY_CONTROL_LINE!r} / {ARM_CRISPRI!r} "
            "row, so its reference cannot be matched to a stored cycle"
        )
    stored_cycle = set(control_titers[KO_ARRAY_CONTROL_CYCLE])
    foreign = [value for _, value in control if value not in stored_cycle]
    if foreign:
        raise RuntimeError(
            f"{SHEET_KO_ARRAYS}'s control cultures {foreign} are not DBTL"
            f"{KO_ARRAY_CONTROL_CYCLE} control titers of {SHEET_TITER}, so the panel's "
            "reference cannot be the stored per-cycle one"
        )
    proofs = [
        f"{SHEET_KO_ARRAYS} {KO_ARRAY_CONTROL_LINE}: all {len(control)} cultures are "
        f"DBTL{KO_ARRAY_CONTROL_CYCLE} control cultures of {SHEET_TITER}, so the "
        f"records reuse the stored DBTL{KO_ARRAY_CONTROL_CYCLE} reference "
        f"(n = {len(control_titers[KO_ARRAY_CONTROL_CYCLE])}) instead of storing three "
        "of its twelve members a second time"
    ]
    records: list[PanelTiterGroup] = []
    for (line, arm), values in sorted(groups.items()):
        if arm == ARM_CRISPRI:
            continue
        deleted, knocked = parse_ko_array_line(line)
        deletions = tuple(
            tag for token in deleted for tag in expand_locus_designation(token)
        )
        knockdowns = tuple(
            tag for token in knocked for tag in expand_locus_designation(token)
        )
        if (arm == ARM_KO_ONLY) != (not knockdowns):
            raise RuntimeError(
                f"{SHEET_KO_ARRAYS} line {line!r} is arm {arm!r} but parses to "
                f"{len(knockdowns)} knockdowns"
            )
        records.append(
            PanelTiterGroup(
                sheet=SHEET_KO_ARRAYS,
                group=f"{line}/{arm}",
                deletions=deletions,
                knockdowns=knockdowns,
                titers_mg_per_l=tuple(titer for _, titer in values),
                replicate_ids=tuple(label for label, _ in values),
                reference_key=f"stored_cycle:{KO_ARRAY_CONTROL_CYCLE}",
            )
        )
    return records, proofs


def _offtarget_groups(
    rows: Sequence[OffTargetTiterRow],
    ko_reference: PanelTiterReference,
    ko_target_arm: Sequence[float],
) -> tuple[list[PanelTiterGroup], PanelTiterReference, list[str]]:
    """``Supplementary Figure 13d``: the titer arm of the stored PP_0815 proteome panel.

    This is where the release's two internal duplications are settled, and both are
    settled by measurement rather than by preference.

    The ``Non-Target`` arm is bit-identical to ``Figure 6a``'s ``PP_0815`` /
    ``Non-target`` arm, so it is ONE group exported twice: it gets ONE reference
    object, shared with that sheet's record, and is never stored as two groups.

    The ``Target`` arm is NOT. The two sheets export triplicates that share exactly one
    of six values, and each of the other four occurs in its own sheet and nowhere else
    in the 31-sheet workbook. Both captions state ``n = 3``, so neither triplicate is
    stored as the other, neither is dropped, and the five distinct cultures are not
    pooled into a group no caption states: each sheet's released cultures are their own
    records and both groups carry the disagreement on them.

    This sheet prints a ``Replicate`` column, and its ``Sample`` column is what keeps
    the REPEATED cultures of one genotype apart (``PP_0977_1``, ``PP_0977_2``,
    ``PP_0977_3`` are three independent cultures of the same strain, per
    :data:`PROTEOME_REPEATED_CULTURES`). A culture's ``replicate_id`` is therefore
    ``<Sample>/<Replicate>``, both cells verbatim: the replicate cell alone would make
    three records of one genotype indistinguishable.
    """
    groups: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for row in rows:
        groups[row.sample].append((f"{row.sample}/{row.replicate}", row.titer_mg_per_l))
    reference_values = groups.pop(OFFTARGET_REFERENCE_SAMPLE, None)
    if reference_values is None:
        raise RuntimeError(
            f"{SHEET_OFFTARGET_TITER} has no {OFFTARGET_REFERENCE_SAMPLE!r} arm"
        )
    reference_titers = [titer for _, titer in reference_values]
    if _ordered(reference_titers) != _ordered(ko_reference.titers_mg_per_l):
        raise RuntimeError(
            f"{SHEET_OFFTARGET_TITER}'s {OFFTARGET_REFERENCE_SAMPLE} arm "
            f"{_ordered(reference_titers)} is not bit-identical to {SHEET_KO_PANEL}'s "
            f"Δ{PROTEOME_BACKGROUND_DELETION} {ARM_KO_NONTARGET} arm "
            f"{_ordered(ko_reference.titers_mg_per_l)}; the deduplication this loader "
            "documents no longer holds and the two groups must be re-decided"
        )
    reference = ko_reference.model_copy(
        update={
            "sheets": (SHEET_KO_PANEL, SHEET_OFFTARGET_TITER),
            "note": (
                f"{ko_reference.note}; {SHEET_OFFTARGET_TITER} exports the same "
                "triplicate bit for bit, so the two sheets share this one reference "
                "object and the group is stored once"
            ),
        }
    )
    proofs = [
        f"{SHEET_OFFTARGET_TITER} {OFFTARGET_REFERENCE_SAMPLE} == {SHEET_KO_PANEL} "
        f"{PROTEOME_BACKGROUND_DELETION}/{ARM_KO_NONTARGET} bit for bit "
        f"{_ordered(reference_titers)}, stored once as one reference"
    ]
    target_values = groups.get(OFFTARGET_TARGET_SAMPLE)
    if target_values is None:
        raise RuntimeError(
            f"{SHEET_OFFTARGET_TITER} has no {OFFTARGET_TARGET_SAMPLE!r} arm"
        )
    target_titers = [titer for _, titer in target_values]
    overlap = sorted(set(target_titers) & set(ko_target_arm))
    if len(overlap) != OFFTARGET_TARGET_SHARED_CULTURES:
        raise RuntimeError(
            f"{SHEET_OFFTARGET_TITER}'s {OFFTARGET_TARGET_SAMPLE} arm "
            f"{_ordered(target_titers)} and {SHEET_KO_PANEL}'s "
            f"{PROTEOME_BACKGROUND_DELETION}/{ARM_KO_TARGET} arm "
            f"{_ordered(ko_target_arm)} share {len(overlap)} values, not the "
            f"{OFFTARGET_TARGET_SHARED_CULTURES} this loader documents; the "
            "disagreement has changed and must be re-decided before either is stored"
        )
    disagreement = (
        f"{SHEET_KO_PANEL} exports {_ordered(ko_target_arm)} for this strain and "
        f"{SHEET_OFFTARGET_TITER} exports {_ordered(target_titers)}: two triplicates "
        f"sharing exactly the one value {overlap[0]}, with each of the other four "
        "occurring in its own sheet and nowhere else in the workbook. Both captions "
        "state n = 3, so neither triplicate is stored as the other, neither is "
        "dropped, and the five distinct cultures are not pooled into an n = 5 design "
        "no caption states"
    )
    proofs.append(
        f"{SHEET_OFFTARGET_TITER} {OFFTARGET_TARGET_SAMPLE} vs {SHEET_KO_PANEL} "
        f"{PROTEOME_BACKGROUND_DELETION}/{ARM_KO_TARGET}: {len(overlap)} shared value "
        f"({overlap[0]}), 2 disagreeing each way; both triplicates kept as their own "
        "record"
    )
    records: list[PanelTiterGroup] = []
    tags: set[str] = set()
    for sample, values in sorted(groups.items()):
        if sample == OFFTARGET_TARGET_SAMPLE:
            tag = PROTEOME_BACKGROUND_DELETION
            note: str | None = disagreement
        else:
            match = OFFTARGET_SAMPLE_RE.match(sample)
            if match is None:
                raise RuntimeError(
                    f"{SHEET_OFFTARGET_TITER} sample {sample!r} is neither "
                    f"{OFFTARGET_REFERENCE_SAMPLE!r}, {OFFTARGET_TARGET_SAMPLE!r} nor "
                    "a PP_xxxx[_n] off-target sgRNA strain"
                )
            tag = match.group("tag")
            note = _Q_SI_THREE_CULTURES if match.group("culture") is not None else None
            tags.add(tag)
        records.append(
            PanelTiterGroup(
                sheet=SHEET_OFFTARGET_TITER,
                group=sample,
                deletions=(PROTEOME_BACKGROUND_DELETION,),
                knockdowns=(tag,),
                titers_mg_per_l=tuple(titer for _, titer in values),
                replicate_ids=tuple(label for label, _ in values),
                reference_key=reference.key,
                note=note,
            )
        )
    if len(tags) != OFFTARGET_CANDIDATE_TARGETS:
        raise RuntimeError(
            f"{SHEET_OFFTARGET_TITER} screens {len(tags)} distinct off-target genes; "
            f"Supplementary Table 1 lists {OFFTARGET_CANDIDATE_TARGETS}"
        )
    proofs.append(
        f"{SHEET_OFFTARGET_TITER}: {len(records)} records over {len(tags)} distinct "
        f"off-target genes, which is Supplementary Table 1's "
        f"{OFFTARGET_CANDIDATE_TARGETS} targets plus the repeated cultures"
    )
    return records, reference, proofs


def _overexpression_titer_groups(
    rows: Sequence[OverexpressionTiterRow],
) -> tuple[list[PanelTiterGroup], PanelTiterReference, list[str], list[DropRule]]:
    """``Supplementary Figure 12bd``: every released culture, at all seven levels.

    One group per ``(label, inducer level)``, so each group is a released triplicate at
    one dose and each record carries that dose as an environment perturbation. The six
    induced levels are released as bare numbers, and the authors' own figure code states
    the unit they are in (:data:`INDUCER_UNIT`); until that code release was mirrored
    they were dropped, which lost 36 cultures. At level 0 no inducer was added, and the
    uninduced arm is the one the paper's own claim rests on: "Uninduced expression,
    however, showed a ~10% increase in titer compared to the RFP control".

    This sheet prints a ``Replicate`` column, so a culture's ``replicate_id`` is
    ``<Strain>/<Inducer concentration>/<Replicate>``, all three cells verbatim: the
    label alone repeats across the seven levels, and the level is what tells the seven
    cultures of one replicate position apart. The ``Control`` group
    is the RFP vector control and stays a reference rather than becoming records
    (:data:`CONTROL_AS_RECORD`): the sheet releases it as six uninduced cultures in two
    blocks, which is why its replicate cells repeat.
    """
    groups: dict[tuple[str, float], list[tuple[str, float]]] = defaultdict(list)
    for row in rows:
        groups[(row.strain, row.inducer_level)].append(
            (f"{row.strain}/{row.inducer_level:g}/{row.replicate}", row.titer_mg_per_l)
        )
    levels = {level for _, level in groups}
    expected = {OVEREXPRESSION_UNINDUCED_LEVEL, *OVEREXPRESSION_INDUCED_LEVELS}
    if levels != expected:
        raise RuntimeError(
            f"{SHEET_OVEREXPRESSION_TITER} releases levels {sorted(levels)}; this "
            f"loader was written against {sorted(expected)}"
        )
    labels = {strain for strain, _ in groups} - {OVEREXPRESSION_CONTROL_STRAIN}
    if labels != set(OVEREXPRESSION_SHEET_LABELS.values()):
        raise RuntimeError(
            f"{SHEET_OVEREXPRESSION_TITER} strain labels {sorted(labels)} are not the "
            f"pinned {sorted(OVEREXPRESSION_SHEET_LABELS.values())}"
        )
    by_label = {label: key for key, label in OVEREXPRESSION_SHEET_LABELS.items()}
    operons = dict(OVEREXPRESSION_OPERON_SOURCE.value)
    control = groups[(OVEREXPRESSION_CONTROL_STRAIN, OVEREXPRESSION_UNINDUCED_LEVEL)]
    reference = PanelTiterReference(
        key="overexpression_control",
        sheets=(SHEET_OVEREXPRESSION_TITER,),
        group=f"{OVEREXPRESSION_CONTROL_STRAIN}/{OVEREXPRESSION_UNINDUCED_LEVEL:g}",
        titers_mg_per_l=tuple(titer for _, titer in control),
        note=(
            f"the RFP vector control of '{_Q_OVEREXPRESSION_CULTURE}', carrying "
            f"{_Q_RFP_CONTROL_PLASMID} (Supplementary Data 3, pTE519 / JBx_266188). "
            f"The sheet releases it as one {OVEREXPRESSION_CONTROL_STRAIN!r} group of "
            f"{len(control)} uninduced cultures in two blocks and names no field that "
            "assigns a block to a plasmid, so all of them are this one reference"
        ),
    )
    records: list[PanelTiterGroup] = []
    for (label, level), values in sorted(groups.items()):
        if label == OVEREXPRESSION_CONTROL_STRAIN:
            continue
        records.append(
            PanelTiterGroup(
                sheet=SHEET_OVEREXPRESSION_TITER,
                group=f"{label}/{level:g}",
                native_copies=tuple(operons[by_label[label]]),
                titers_mg_per_l=tuple(titer for _, titer in values),
                replicate_ids=tuple(rep for rep, _ in values),
                reference_key=reference.key,
                overexpression_environment=True,
                inducer_level=level,
                note=(
                    _Q_SI_FIG12_UNINDUCED
                    if level == OVEREXPRESSION_UNINDUCED_LEVEL
                    else f"induced at {level:g} {INDUCER_UNIT.value} "
                    f"{INDUCER_COMPOUND.value} ({INDUCER_UNIT.quote})"
                ),
            )
        )
    induced = sum(
        len(record.titers_mg_per_l)
        for record in records
        if record.inducer_level != OVEREXPRESSION_UNINDUCED_LEVEL
    )
    drops: list[DropRule] = []
    proofs = [
        f"{SHEET_OVEREXPRESSION_TITER}: "
        f"{sum(len(record.titers_mg_per_l) for record in records)} cultures kept as "
        f"records over {len(records)} (label, inducer level) groups, of which "
        f"{induced} are induced and carry the dose in "
        f"{INDUCER_UNIT.value} ({INDUCER_UNIT.provenance.page}), and "
        f"{len(reference.titers_mg_per_l)} uninduced Control cultures are the "
        "reference; no culture of this panel is dropped"
    ]
    return records, reference, proofs, drops


def assert_phn_crosswalk(
    rows: Sequence[OverexpressionProteomeRow], stored_by_key: Mapping[str, str]
) -> list[str]:
    """Pin the one accession-to-locus crosswalk two pinned sources disagree on.

    ``Supplementary Figure 12ac`` is the only sheet of the release that puts a locus
    tag in ``Protein.Description``, and for its two Phn rows it puts the WRONG one. The
    pinned assembly annotates ``PP_2208`` as ``phnX`` with CDS product
    "phosphonoacetaldehyde hydrolase" and ``PP_2209`` as ``phnW`` with
    "2-aminoethylphosphonate--pyruvate transaminase"; the Source Data's own
    ``Protein.Names`` make ``Phnw`` the transaminase (``PHNW_PSEPK``, Q88KT0) and
    ``Phnx`` the hydrolase (``PHNX_PSEPK``, Q88KT1). Matching on the FUNCTION both
    files state therefore puts Q88KT0 at ``PP_2209`` and Q88KT1 at ``PP_2208``, which is
    what the symbol layer resolves and what the already-stored
    ``Supplementary Figure 13abc`` records are keyed by. This sheet's two description
    cells say the opposite, and they are the lone outlier.

    Both halves are asserted, so a corrected annotation or a corrected sheet stops the
    build instead of silently swapping two measurements of one operon.
    """
    described: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        described[row.protein].add(row.description)
    proofs: list[str] = []
    for key, locus in sorted(PHN_FUNCTION_CROSSWALK.items()):
        if stored_by_key.get(key) != locus:
            raise RuntimeError(
                f"{key!r} reconciles to {stored_by_key.get(key)!r}, not the {locus!r} "
                "its FUNCTION puts it at on the pinned assembly; the crosswalk this "
                "loader documents has changed"
            )
        sheet_says = PHN_SHEET_DESCRIPTION[key]
        if described[key] != {sheet_says}:
            raise RuntimeError(
                f"{SHEET_OVEREXPRESSION_PROTEOME} now describes {key!r} as "
                f"{sorted(described[key])}, not the {sheet_says!r} this loader records "
                "as contradicting the assembly; the disagreement must be re-decided"
            )
        proofs.append(
            f"{SHEET_OVEREXPRESSION_PROTEOME} {key}: keyed to {locus} on the function "
            f"both files state, while the sheet's Protein.Description cell says "
            f"{sheet_says}; the stored {SHEET_PROTEOME} records key it the same way"
        )
    return proofs


def assert_overexpression_operons(
    rows: Sequence[OverexpressionProteomeRow], stored_by_key: Mapping[str, str]
) -> list[str]:
    """Prove each overexpression label's operon from the proteome of its own samples.

    The Source Data labels one strain ``pSTABL2 (PP_2971-74)`` while the Methods, the
    Results, the Supplementary Fig. 12 caption's panels c and d, the Supplementary
    Fig. 10 caption and Supplementary Data 3 all say ``PP_2791-94``. The samples' own
    measured proteins settle it: nothing but an operon's members is quantified for it.
    """
    measured: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        match = OVEREXPRESSION_SAMPLE_RE.match(row.sample)
        if match is None:
            raise RuntimeError(
                f"{SHEET_OVEREXPRESSION_PROTEOME} sample {row.sample!r} is neither "
                "'<label>_Condition_<n>' nor '<label>_Control'"
            )
        measured[match.group("label")].add(stored_by_key[row.protein])
    proofs: list[str] = []
    for label, operon in sorted(OVEREXPRESSION_OPERONS.items()):
        if measured[label] != set(operon):
            raise RuntimeError(
                f"{SHEET_OVEREXPRESSION_PROTEOME}'s {label} samples quantify "
                f"{sorted(measured[label])}, not the operon {sorted(operon)} the "
                "Methods and the Results name"
            )
        sheet_label = OVEREXPRESSION_SHEET_LABELS[label]
        designations = re.findall(r"PP_\d{4}(?:-\d{2})?", sheet_label)
        labeled = {
            tag
            for designation in designations
            for tag in expand_locus_designation(designation)
        }
        proofs.append(
            f"{label}: its samples quantify exactly {sorted(operon)}, the operon the "
            f"Methods name; the sheet labels it {sheet_label!r}, which names "
            f"{sorted(labeled)} and so "
            + (
                "agrees"
                if labeled == set(operon)
                else "does NOT name those loci: it is the transposition the Methods, "
                "the Results, the Supplementary Fig. 12 caption body, the "
                "Supplementary Fig. 10 caption and Supplementary Data 3 all correct"
            )
        )
    return proofs


def _comparable_cell(cell: Any) -> str:
    """One cell in the form that compares a workbook value with a CSV export of it.

    A cell that is a number on either side is rendered as ``repr`` of its float, so
    ``1000`` in the workbook and ``1000`` in the CSV are the same cell while
    ``249.62`` stays exact; anything else is compared as its own text.
    """
    if cell is None:
        return ""
    if isinstance(cell, int | float):
        return repr(float(cell))
    text = str(cell)
    try:
        return repr(float(text))
    except ValueError:
        return text


def _code_table_rows(path: str) -> tuple[list[str], list[tuple[str, ...]]]:
    """``(header, rows)`` of one mirrored code-release CSV, cells made comparable."""
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = [cell.strip("﻿") for cell in next(reader)]
        rows = [
            tuple(_comparable_cell(cell) for cell in row)
            for row in reader
            if any(cell != "" for cell in row)
        ]
    return header, rows


def _sheet_cells_as_text(path: str, sheet: str) -> list[tuple[str, ...]]:
    """One released sheet's rows in the same comparable form as a CSV export of it."""
    _, body = _sheet_rows(path, sheet)
    return [tuple(_comparable_cell(cell) for cell in row) for row in body]


def assert_overexpression_unit_source(raw_dir: str) -> list[str]:
    """Prove the inducer UNIT belongs to the numbers this loader stores.

    Three statements, all measured on the pinned bytes:

    1. the code release's Supplementary Figure 12 notebook carries the verbatim line
       that labels the ``Inducer concentration`` column in micromolar, in each of its
       four figure cells (:data:`CODE_INDUCER_UM_CELLS`);
    2. ``pSTABL1_GCFID.csv`` + ``pSTABL2_GCFID.csv``, the two tables those cells plot,
       are the 48 rows of ``SHEET_OVEREXPRESSION_TITER``, cell for cell;
    3. ``pSTABL1_proteomics.csv`` + ``pSTABL2_proteomics.csv`` are the 144 rows of
       ``SHEET_OVEREXPRESSION_PROTEOME``, cell for cell.

    Together they are why a unit stated in the authors' figure code is a statement about
    the Source Data column this loader reads, rather than about a different table.
    """
    notebook = json.loads(
        Path(
            osp.join(raw_dir, osp.basename(CODE_RELEASE_FILES[CODE_FIG_S12_NB][0]))
        ).read_text(encoding="utf-8")
    )
    cells = [
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    ]
    carrying = [cell for cell in cells if _Q_CODE_INDUCER_UM in cell]
    if len(carrying) != CODE_INDUCER_UM_CELLS:
        raise RuntimeError(
            f"{CODE_FIG_S12_NB} carries the unit line in {len(carrying)} of its "
            f"{len(cells)} code cells; this loader was written against "
            f"{CODE_INDUCER_UM_CELLS}"
        )
    proofs = [
        f"{CODE_FIG_S12_NB}: {len(carrying)} of {len(cells)} code cells carry "
        f"'{_Q_CODE_INDUCER_UM}', which is the only released statement of the "
        f"{SHEET_OVEREXPRESSION_TITER} / {SHEET_OVEREXPRESSION_PROTEOME} inducer unit"
    ]
    source_data = osp.join(raw_dir, SOURCE_DATA_FILENAME)
    for sheet, tables in (
        (SHEET_OVEREXPRESSION_TITER, CODE_PSTABL_TITER),
        (SHEET_OVEREXPRESSION_PROTEOME, CODE_PSTABL_PROTEOME),
    ):
        released = sorted(_sheet_cells_as_text(source_data, sheet))
        exported: list[tuple[str, ...]] = []
        for path_in_repo in tables.values():
            relpath = CODE_RELEASE_FILES[path_in_repo][0]
            header, rows = _code_table_rows(osp.join(raw_dir, osp.basename(relpath)))
            sheet_header, _ = _sheet_rows(source_data, sheet)
            if header != [str(cell) for cell in sheet_header]:
                raise RuntimeError(
                    f"{path_in_repo} heads {header}, which is not {sheet}'s "
                    f"{list(sheet_header)}"
                )
            exported.extend(rows)
        exported.sort()
        if len(exported) != len(released):
            raise RuntimeError(
                f"{sheet} releases {len(released)} rows and the code release exports "
                f"{len(exported)}"
            )
        differing = [(a, b) for a, b in zip(released, exported, strict=True) if a != b]
        if differing:
            raise RuntimeError(
                f"{sheet} and its code-release export differ in "
                f"{len(differing)} rows, e.g. {differing[0]}"
            )
        proofs.append(
            f"{sheet}: all {len(released)} released rows are reproduced cell for cell "
            f"by the code release's {', '.join(sorted(tables.values()))}, so the unit "
            "that code states is a statement about these numbers"
        )
    return proofs


def overexpression_proteome_samples(
    rows: Sequence[OverexpressionProteomeRow],
) -> tuple[dict[str, tuple[str, float]], list[str]]:
    """``{record sample: (its Control sample, its inducer level)}``, plus its proofs.

    One record per released condition sample of each overexpression label, referenced
    against that label's own ``Control``, which the sheet releases uninduced. The six
    induced conditions of each label are stored with their dose: the authors' figure
    code states the unit the sheet's bare ``Inducer concentration`` numbers are in
    (:data:`INDUCER_UNIT`), where before it they were dropped.
    """
    levels: dict[str, float] = {}
    strains: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row.sample in levels and levels[row.sample] != row.inducer_level:
            raise RuntimeError(
                f"{SHEET_OVEREXPRESSION_PROTEOME} sample {row.sample!r} carries two "
                "inducer levels"
            )
        levels[row.sample] = row.inducer_level
        strains[row.sample].add(row.strain)
    pairs: dict[str, tuple[str, float]] = {}
    for sample, level in sorted(levels.items()):
        match = OVEREXPRESSION_SAMPLE_RE.match(sample)
        if match is None or match.group("condition") is None:
            continue
        control = f"{match.group('label')}_Control"
        if control not in levels:
            raise RuntimeError(
                f"{SHEET_OVEREXPRESSION_PROTEOME} has no {control!r} for {sample!r}"
            )
        if levels[control] != OVEREXPRESSION_UNINDUCED_LEVEL:
            raise RuntimeError(
                f"{SHEET_OVEREXPRESSION_PROTEOME} control {control!r} is at inducer "
                f"level {levels[control]}, not {OVEREXPRESSION_UNINDUCED_LEVEL}"
            )
        if strains[control] != {OVEREXPRESSION_CONTROL_STRAIN}:
            raise RuntimeError(
                f"{SHEET_OVEREXPRESSION_PROTEOME} control {control!r} is strain "
                f"{sorted(strains[control])}, not {OVEREXPRESSION_CONTROL_STRAIN!r}"
            )
        pairs[sample] = (control, level)
    if len(pairs) != EXPECTED_OVEREXPRESSION_PROTEOME_SAMPLES:
        raise RuntimeError(
            f"{SHEET_OVEREXPRESSION_PROTEOME} yields {len(pairs)} condition samples; "
            f"this loader was written against "
            f"{EXPECTED_OVEREXPRESSION_PROTEOME_SAMPLES}"
        )
    induced = sorted(
        sample
        for sample, (_, level) in pairs.items()
        if level != OVEREXPRESSION_UNINDUCED_LEVEL
    )
    proofs = [
        f"{SHEET_OVEREXPRESSION_PROTEOME}: {len(pairs)} condition samples "
        f"({', '.join(sorted(pairs))}) each against its own Control sample, of which "
        f"{len(induced)} are induced and carry the dose in {INDUCER_UNIT.value} "
        f"({INDUCER_UNIT.provenance.page}); no sample of this panel is dropped"
    ]
    return pairs, proofs


def _overexpression_cells(
    rows: Sequence[OverexpressionProteomeRow],
    sample: str,
    stored_by_key: Mapping[str, str],
) -> dict[str, list[float]]:
    """``{reconciled locus: its replicate Top3 signals}`` for one released sample.

    A repeated ``(sample, protein, replicate)`` raises: a doubled replicate would
    shrink the standard error the record carries.
    """
    cells: dict[str, list[float]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for row in rows:
        if row.sample != sample:
            continue
        identity = (row.protein, row.replicate)
        if identity in seen:
            raise RuntimeError(
                f"{SHEET_OVEREXPRESSION_PROTEOME} {sample} {identity} appears twice; a "
                "repeated replicate would shrink the SE"
            )
        seen.add(identity)
        cells[stored_by_key[row.protein]].append(row.top3_signal)
    if not cells:
        raise RuntimeError(
            f"{SHEET_OVEREXPRESSION_PROTEOME} has no rows for sample {sample!r}"
        )
    return dict(cells)


def _overexpression_replicate_cells(
    rows: Sequence[OverexpressionProteomeRow],
    sample: str,
    stored_by_key: Mapping[str, str],
) -> dict[str, dict[str, float]]:
    """``{replicate: {reconciled locus: its Top3 signal}}`` for one released sample.

    The per-replicate shape of :func:`_overexpression_cells`, which is what a record is
    now; the aggregate that function returns is what the sample's reference states. A
    repeated ``(sample, protein, replicate)`` raises: one released cell is one record's
    value, so a doubled one would store a measurement twice.
    """
    cells: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows:
        if row.sample != sample:
            continue
        locus = stored_by_key[row.protein]
        if locus in cells[row.replicate]:
            raise RuntimeError(
                f"{SHEET_OVEREXPRESSION_PROTEOME} {sample} {row.replicate} {locus} "
                "appears twice; one released cell is one record's value"
            )
        cells[row.replicate][locus] = row.top3_signal
    if not cells:
        raise RuntimeError(
            f"{SHEET_OVEREXPRESSION_PROTEOME} has no rows for sample {sample!r}"
        )
    return dict(cells)


def build_panel_titer_plan(
    path: str,
    *,
    stored_titers: Collection[float],
    control_titers: Mapping[int, Sequence[float]],
) -> PanelTiterPlan:
    """Read the four unstored titer panels and prove every cross-sheet claim.

    ``stored_titers`` is every ``Figure 4b`` value and ``control_titers`` its control
    cultures by DBTL cycle: the partition proof and the ``Figure 6d`` reference reuse
    are both joins against the already-stored campaign, so they are passed in rather
    than re-read.

    The record COUNT is not pinned here. It is pinned in the dataset's ``process()``,
    beside the sha256 check that makes it meaningful: a count assertion is a statement
    about one specific workbook, so it belongs where that workbook is verified.
    """
    ko_rows = read_ko_panel_rows(path)
    array_rows = read_ko_array_rows(path)
    offtarget_rows = read_offtarget_titer_rows(path)
    overexpression_rows = read_overexpression_titer_rows(path)

    proofs = _assert_panel_partition(
        reexported={
            SHEET_KO_PANEL: [
                row.titer_mg_per_l for row in ko_rows if row.arm == ARM_CRISPRI
            ],
            SHEET_KO_ARRAYS: [
                row.titer_mg_per_l for row in array_rows if row.arm == ARM_CRISPRI
            ],
        },
        novel={
            SHEET_KO_PANEL: [
                row.titer_mg_per_l for row in ko_rows if row.arm != ARM_CRISPRI
            ],
            SHEET_KO_ARRAYS: [
                row.titer_mg_per_l for row in array_rows if row.arm != ARM_CRISPRI
            ],
            SHEET_OFFTARGET_TITER: [row.titer_mg_per_l for row in offtarget_rows],
            SHEET_OVEREXPRESSION_TITER: [
                row.titer_mg_per_l for row in overexpression_rows
            ],
        },
        stored=stored_titers,
    )

    ko_records, ko_references, ko_proofs = _ko_panel_groups(ko_rows)
    array_records, array_proofs = _ko_array_groups(array_rows, control_titers)
    shared_key = f"non_target:{PROTEOME_BACKGROUND_DELETION}"
    by_key = {reference.key: reference for reference in ko_references}
    if shared_key not in by_key:
        raise RuntimeError(
            f"{SHEET_KO_PANEL} has no Δ{PROTEOME_BACKGROUND_DELETION} "
            f"{ARM_KO_NONTARGET} arm for {SHEET_OFFTARGET_TITER}'s reference to be "
            "deduplicated against"
        )
    ko_target_group = f"{PROTEOME_BACKGROUND_DELETION}/{ARM_KO_TARGET}"
    ko_target_arm = next(
        record.titers_mg_per_l
        for record in ko_records
        if record.group == ko_target_group
    )
    offtarget_records, shared_reference, offtarget_proofs = _offtarget_groups(
        offtarget_rows, by_key[shared_key], ko_target_arm
    )
    by_key[shared_key] = shared_reference
    (overexpression_records, overexpression_reference, overexpression_proofs, drops) = (
        _overexpression_titer_groups(overexpression_rows)
    )
    by_key[overexpression_reference.key] = overexpression_reference

    records = [*ko_records, *array_records, *offtarget_records, *overexpression_records]
    return PanelTiterPlan(
        records=records,
        references=[by_key[key] for key in sorted(by_key)],
        stored_cycle_reference={
            f"stored_cycle:{KO_ARRAY_CONTROL_CYCLE}": KO_ARRAY_CONTROL_CYCLE
        },
        proofs=[
            *proofs,
            *ko_proofs,
            *array_proofs,
            *offtarget_proofs,
            *overexpression_proofs,
        ],
        drops=drops,
    )


# --------------------------------------------------------------------------- #
# Family 1: isoprenol titer
# --------------------------------------------------------------------------- #
@register_dataset
class IsoprenolTiterCarruthers2025Dataset(ExperimentDataset):
    """Carruthers 2025 per-strain isoprenol titer across six DBTL cycles."""

    organism = Organism.pputida

    REFERENCE_STRAIN: ClassVar[Literal["KT2440"]] = "KT2440"
    #: Every guide target must resolve to a locus of the pinned assembly. Measured on
    #: the pinned workbook: 121 of 121 are current standard locus tags, so a value
    #: below 1.0 means the annotation or the released names moved and the build stops.
    MIN_RESOLVED_FRACTION: ClassVar[float] = 1.0

    def __init__(
        self,
        root: str = "data/torchcell/isoprenol_titer_carruthers2025",
        io_workers: int = 0,
        pputida_genome: PPutidaKT2440Genome | None = None,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; the KT2440 genome resolves guide targets and chassis symbols."""
        self.pputida_genome = pputida_genome
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProductTiterExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProductTiterExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """Source Data, Supplementary Data 1, 3 and 4, and the unit's source files."""
        return [
            SOURCE_DATA_FILENAME,
            TARGETS_FILENAME,
            PLASMIDS_FILENAME,
            ARRAYS_FILENAME,
            *UNIT_SOURCE_FILENAMES,
        ]

    def download(self) -> None:
        """Link every mirror file into ``raw/`` after verifying each against its pin."""
        _link_mirror_files(
            self.raw_dir,
            (
                (SOURCE_DATA_REL, SOURCE_DATA_FILENAME, SOURCE_DATA_SHA256),
                (TARGETS_REL, TARGETS_FILENAME, TARGETS_SHA256),
                (PLASMIDS_REL, PLASMIDS_FILENAME, PLASMIDS_SHA256),
                (ARRAYS_REL, ARRAYS_FILENAME, ARRAYS_SHA256),
                *UNIT_SOURCE_PINS,
            ),
        )
        log.info("Carruthers 2025 titer artifacts linked into %s", self.raw_dir)

    def _genome(self) -> PPutidaKT2440Genome:
        """The injected KT2440 genome, or one opened from the genomes tier."""
        if self.pputida_genome is None:
            self.pputida_genome = bacterial_genome("pputida", self.REFERENCE_STRAIN)
        return self.pputida_genome

    @post_process
    def process(self) -> None:
        """Build one titer record per released non-control culture; write LMDB."""
        verify_raw_files(
            self.raw_dir,
            {
                SOURCE_DATA_FILENAME: SOURCE_DATA_SHA256,
                TARGETS_FILENAME: TARGETS_SHA256,
                PLASMIDS_FILENAME: PLASMIDS_SHA256,
                ARRAYS_FILENAME: ARRAYS_SHA256,
                **{name: sha256 for _, name, sha256 in UNIT_SOURCE_PINS},
            },
        )
        unit_proofs = assert_overexpression_unit_source(self.raw_dir)
        source_path = osp.join(self.raw_dir, SOURCE_DATA_FILENAME)
        rows = read_titer_rows(source_path)
        arrays = read_array_rows(osp.join(self.raw_dir, ARRAYS_FILENAME))
        plasmids = read_plasmid_rows(osp.join(self.raw_dir, PLASMIDS_FILENAME))
        vectors = dcas9_vectors_by_cycle(arrays, plasmids)
        # The ARRAY plasmid's own accession, for preprocess/ only: Supplementary Table 4
        # releases one accession per built array, and 11 measured (construct, cycle)
        # pairs have no row in it at all, so it identifies a build and not a record.
        array_accessions = {
            (row.plasmid_name, row.cycle): row.accession for row in arrays
        }
        genome = self._genome()

        strains: dict[tuple[str, int], list[TiterRow]] = defaultdict(list)
        controls: dict[int, list[float]] = defaultdict(list)
        for row in rows:
            if row.is_control:
                controls[row.cycle].append(row.titer_mg_per_l)
            else:
                strains[(row.construct_name, row.cycle)].append(row)

        self._assert_control_sources(source_path, controls)
        self._assert_target_means(source_path, strains)

        replicate_counts = Counter(len(group) for group in strains.values())
        modal, _ = replicate_counts.most_common(1)[0]
        if modal != int(N_REPLICATES.value):
            raise RuntimeError(
                f"the modal replicate-group size is {modal}, not the stated "
                f"{N_REPLICATES.value}; the replicate design changed"
            )
        six = replicate_counts.get(2 * int(N_REPLICATES.value), 0)
        if (
            set(replicate_counts)
            != {int(N_REPLICATES.value), 2 * int(N_REPLICATES.value)}
            or six != EXPECTED_SIX_REPLICATE_STRAIN_CYCLES
        ):
            raise RuntimeError(
                f"{SHEET_TITER} groups into sizes {dict(sorted(replicate_counts.items()))}; "
                f"the pinned workbook holds {EXPECTED_SIX_REPLICATE_STRAIN_CYCLES} "
                "six-culture strain-cycles and triplicates for the rest"
            )
        cultures = sum(len(group) for group in strains.values())
        if cultures != EXPECTED_CRISPRI_TITER_RECORDS:
            raise RuntimeError(
                f"{SHEET_TITER} releases {cultures} non-control cultures; the "
                f"sha256-pinned workbook holds {EXPECTED_CRISPRI_TITER_RECORDS}"
            )
        if len(strains) != EXPECTED_CRISPRI_STRAIN_CYCLES:
            raise RuntimeError(
                f"{SHEET_TITER}'s cultures group into {len(strains)} strain-cycles; the "
                f"sha256-pinned workbook holds {EXPECTED_CRISPRI_STRAIN_CYCLES}"
            )

        plan = build_panel_titer_plan(
            source_path,
            stored_titers={row.titer_mg_per_l for row in rows},
            control_titers=controls,
        )
        panel_cultures = sum(len(record.titers_mg_per_l) for record in plan.records)
        if panel_cultures != EXPECTED_PANEL_TITER_RECORDS:
            raise RuntimeError(
                f"the four Source Data panels release {panel_cultures} non-control "
                f"cultures; the sha256-pinned workbook holds "
                f"{EXPECTED_PANEL_TITER_RECORDS}"
            )

        tags = sorted(
            {tag for name, _ in strains for tag in parse_construct(name)[0]}
            | {
                tag
                for record in plan.records
                for tag in (
                    *record.deletions,
                    *record.knockdowns,
                    *record.native_copies,
                )
            }
        )
        stored, report = reconcile_locus_tags(genome, pd.Series(tags), label=self.name)
        report.require_resolved(self.MIN_RESOLVED_FRACTION)
        if report.outside_namespace:
            raise RuntimeError(
                f"{self.name}: guide targets outside {KT2440_NAMESPACE}: "
                f"{report.outside_namespace}"
            )
        stored_by_tag = dict(zip(tags, stored, strict=True))
        common = _standard_names(genome, stored_by_tag.values())

        reference_genome = chassis_reference(genome)
        environment = production_environment()
        pathway = pathway_perturbations()
        references = {
            cycle: ProductTiterExperimentReference(
                dataset_name=self.name,
                genome_reference=reference_genome,
                environment_reference=environment.model_copy(),
                phenotype_reference=titer_reference_phenotype(values),
            )
            for cycle, values in sorted(controls.items())
        }
        if reference_genome.species != SPECIES:
            raise RuntimeError(
                f"the pinned assembly's species is {reference_genome.species!r}, not "
                f"{SPECIES!r}; a native extra copy declaring {SPECIES!r} would be read "
                "as a gene of another genome by the host-containment gate"
            )
        overexpression_environments = {
            level: overexpression_environment(level) for level in OVEREXPRESSION_LEVELS
        }
        overexpression = overexpression_environments[OVEREXPRESSION_UNINDUCED_LEVEL]
        panel_references: dict[str, ProductTiterExperimentReference] = {
            key: references[cycle] for key, cycle in plan.stored_cycle_reference.items()
        }
        for panel_reference in plan.references:
            panel_references[panel_reference.key] = ProductTiterExperimentReference(
                dataset_name=self.name,
                genome_reference=reference_genome,
                environment_reference=(
                    overexpression.model_copy()
                    if panel_reference.key == "overexpression_control"
                    else environment.model_copy()
                ),
                phenotype_reference=titer_reference_phenotype(
                    panel_reference.titers_mg_per_l
                ),
            )
        pub = publication()

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        filter_rows: list[dict[str, Any]] = []
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for (construct, cycle), group in tqdm(
                sorted(strains.items()), desc="carruthers2025-titer"
            ):
                tag_list, extras = parse_construct(construct)
                vector = vectors.get(cycle)
                perturbations = [
                    crispri_perturbation(
                        stored_by_tag[tag], common[stored_by_tag[tag]], vector
                    )
                    for tag in tag_list
                ]
                genotype = Genotype(perturbations=[*pathway, *perturbations])
                for row in sorted(group, key=lambda row: row.replicate):
                    experiment = ProductTiterExperiment(
                        dataset_name=self.name,
                        genotype=genotype,
                        environment=environment,
                        phenotype=titer_phenotype(
                            row.titer_mg_per_l, f"{construct}-R{row.replicate}"
                        ),
                    )
                    txn.put(
                        f"{idx}".encode(),
                        self._intern_record(experiment, references[cycle], pub, itxn),
                    )
                    filter_rows.append(
                        {
                            "sheet": SHEET_TITER,
                            "construct": construct,
                            "cycle": cycle,
                            "replicate_id": f"{construct}-R{row.replicate}",
                            "n_cultures_in_group": len(group),
                            "n_targets": len(tag_list),
                            "non_targeting_tokens": ";".join(extras),
                            "passed_crispri_filter": row.passed_filter,
                            "dcas9_vector_name": (
                                "" if vector is None else vector.name
                            ),
                            "dcas9_vector_accession": (
                                "" if vector is None else vector.accession
                            ),
                            "dcas9_vector_released_accession": (
                                "" if vector is None else vector.released_accession
                            ),
                            "array_plasmid_accession": array_accessions.get(
                                (construct, cycle), ""
                            ),
                        }
                    )
                    idx += 1
            # The panels' knockdowns carry NO effector_vector_name: Supplementary Table
            # 4 releases a Vector cell for the DBTL1-6 arrays only, and no mirrored
            # statement names the vector of a KO-background guide, a KO array or an
            # off-target guide. The absence is ledgered in dcas9_vector_gaps.json.
            for record in tqdm(plan.records, desc="carruthers2025-titer-panels"):
                genotype = Genotype(
                    perturbations=[
                        *pathway,
                        *(
                            deletion_perturbation(
                                stored_by_tag[tag], common[stored_by_tag[tag]]
                            )
                            for tag in record.deletions
                        ),
                        *(
                            native_copy_perturbation(
                                stored_by_tag[tag], common[stored_by_tag[tag]]
                            )
                            for tag in record.native_copies
                        ),
                        *(
                            crispri_perturbation(
                                stored_by_tag[tag], common[stored_by_tag[tag]]
                            )
                            for tag in record.knockdowns
                        ),
                    ]
                )
                record_environment = (
                    overexpression_environments[
                        record.inducer_level
                        if record.inducer_level is not None
                        else OVEREXPRESSION_UNINDUCED_LEVEL
                    ]
                    if record.overexpression_environment
                    else environment
                )
                for replicate_id, titer in record.cultures():
                    experiment = ProductTiterExperiment(
                        dataset_name=self.name,
                        genotype=genotype,
                        environment=record_environment,
                        phenotype=titer_phenotype(titer, replicate_id),
                    )
                    txn.put(
                        f"{idx}".encode(),
                        self._intern_record(
                            experiment,
                            panel_references[record.reference_key],
                            pub,
                            itxn,
                        ),
                    )
                    idx += 1
        env.close()
        interned_env.close()

        pd.DataFrame(filter_rows).to_csv(
            osp.join(self.preprocess_dir, "pass_filter.csv"), index=False
        )
        pd.DataFrame(
            [
                {
                    "cycle": cycle,
                    "n_control_cultures": len(values),
                    "mean_titer_ug_per_ml": statistics.fmean(values),
                    "sd_titer_ug_per_ml": statistics.stdev(values),
                    "cv_percent": statistics.stdev(values)
                    / statistics.fmean(values)
                    * 100.0,
                }
                for cycle, values in sorted(controls.items())
            ]
        ).to_csv(osp.join(self.preprocess_dir, "cycle_controls.csv"), index=False)
        pd.DataFrame(
            [
                {
                    "sheet": record.sheet,
                    "group": record.group,
                    "n_cultures": len(record.titers_mg_per_l),
                    "replicate_ids": ";".join(record.replicate_ids),
                    "deletions": ";".join(record.deletions),
                    "knockdowns": ";".join(record.knockdowns),
                    "native_copies": ";".join(record.native_copies),
                    "reference_key": record.reference_key,
                    "note": record.note or "",
                }
                for record in plan.records
            ]
        ).to_csv(osp.join(self.preprocess_dir, "source_data_panels.csv"), index=False)
        Path(osp.join(self.preprocess_dir, "panel_proofs.json")).write_text(
            json.dumps([*unit_proofs, *plan.proofs], indent=2)
        )
        # The dCas9-vector ledger: which cycles' cultures carry which released vector,
        # and how many stored records have none because no released cell covers them.
        stored_by_vector: Counter[str] = Counter(
            str(row["dcas9_vector_name"]) for row in filter_rows
        )
        panel_knockdown_cultures = sum(
            len(record.titers_mg_per_l) for record in plan.records if record.knockdowns
        )
        stored_by_vector[""] += panel_knockdown_cultures
        arrays_per_cycle = Counter(row.cycle for row in arrays)
        pd.DataFrame(
            [
                {
                    "cycle": cycle,
                    "dcas9_vector_name": vector.name,
                    "dcas9_vector_accession": vector.accession,
                    "dcas9_vector_released_accession": vector.released_accession,
                    "plasmid_table_name": vector.plasmid_table_name,
                    "plasmid_description": vector.description,
                    "n_arrays_released": arrays_per_cycle[cycle],
                    "n_cultures_stored": sum(
                        1 for row in filter_rows if row["cycle"] == cycle
                    ),
                }
                for cycle, vector in sorted(vectors.items())
            ]
        ).to_csv(osp.join(self.preprocess_dir, "dcas9_vector.csv"), index=False)
        vector_gap = dcas9_vector_gap()
        Path(osp.join(self.preprocess_dir, "dcas9_vector_gaps.json")).write_text(
            json.dumps(
                [
                    {
                        "group": "DBTL0 campaign cultures",
                        "n_records": sum(
                            1 for row in filter_rows if row["cycle"] == DBTL0_CYCLE
                        ),
                        "gap": vector_gap.model_dump(mode="json"),
                    },
                    {
                        "group": (
                            "the Source Data panels' CRISPRi cultures "
                            f"({SHEET_KO_PANEL}, {SHEET_KO_ARRAYS}, "
                            f"{SHEET_OFFTARGET_TITER})"
                        ),
                        "n_records": panel_knockdown_cultures,
                        "gap": vector_gap.model_dump(mode="json"),
                    },
                ],
                indent=2,
            )
        )
        panel_control_cultures = sum(
            len(reference.titers_mg_per_l) for reference in plan.references
        )
        _write_accounting(
            BuildAccounting(
                dataset=self.name,
                source_rows=len(rows),
                control_rows=sum(len(v) for v in controls.values()),
                candidate_records=cultures
                + panel_cultures
                + sum(rule.n_records for rule in plan.drops),
                kept_records=idx,
                dropped_records=sum(rule.n_records for rule in plan.drops),
                rules=plan.drops,
                reconciliation=report,
                notes=[
                    "ONE RECORD PER RELEASED CULTURE: the record unit is the culture, "
                    f"not the strain. {cultures} non-control {SHEET_TITER} cultures "
                    f"group into {len(strains)} (construct, DBTL cycle) strain-cycles "
                    f"({dict(sorted(replicate_counts.items()))} cultures per group), "
                    "and each culture's own titer is stored verbatim with "
                    "n_samples = 1 and the replicate_id the release prints for it. The "
                    "per-group mean and sample SD are a modeling-time derivation; "
                    "before 2026-11-17 this store held 502 records, 465 campaign "
                    "strain-cycle means and 37 panel group means",
                    "nothing is dropped from the CRISPRi campaign: every non-control "
                    f"{SHEET_TITER} culture is in a record, and the paper is explicit "
                    "that its CRISPRi filter shaped only model training "
                    f"({_Q_NO_EXCLUSION})",
                    f"{sum(len(v) for v in controls.values())} control cultures are the "
                    f"per-cycle phenotype_reference ({_Q_CONTROL_N}) and "
                    f"{panel_control_cultures} more are the panels' own references; "
                    f"{CONTROL_AS_RECORD}",
                    "the authors' pass/fail CRISPRi filter is released PER CULTURE and "
                    "is in preprocess/pass_filter.csv keyed by (construct, cycle, "
                    "replicate_id); measured on the pinned workbook it is constant "
                    f"within every strain-cycle group. {PASS_FILTER.note}",
                    f"{panel_cultures} further records come from {SHEET_KO_PANEL}, "
                    f"{SHEET_KO_ARRAYS}, {SHEET_OFFTARGET_TITER} and "
                    f"{SHEET_OVEREXPRESSION_TITER}; their cross-sheet proofs are in "
                    "preprocess/panel_proofs.json and their genotypes and replicate "
                    "labels in preprocess/source_data_panels.csv",
                    "where each replicate_id comes from: the Line Name's own "
                    f"<construct>-R<n> for {SHEET_TITER}, the released Replicate cell "
                    f"for {SHEET_KO_ARRAYS} and {SHEET_OVEREXPRESSION_TITER}, "
                    f"<Sample>/<Replicate> for {SHEET_OFFTARGET_TITER} (whose Sample "
                    "column is the only thing that keeps the repeated cultures of one "
                    f"genotype apart) and the released row position for {SHEET_KO_PANEL}, "
                    "which prints no replicate column",
                    "WHICH dCas9 VECTOR each culture carries is now on the record. "
                    f"'{DCAS9_VECTOR_REPAIR.quote}' The Methods name both vectors and "
                    f"no third ('{DCAS9_VECTORS_NAMED.quote}'), and the SI states what "
                    f"the repair did ('{DCAS9_VECTOR_LINKER.quote}'). "
                    "Supplementary Table 4 releases the Vector "
                    f"cell of all {EXPECTED_BUILT_ARRAYS} built arrays, "
                    f"{EXPECTED_ARRAYS_PER_CYCLE} per cycle, and it is constant within "
                    "every cycle: "
                    + ", ".join(
                        f"DBTL{cycle} {vector.name} ({vector.accession})"
                        for cycle, vector in sorted(vectors.items())
                    )
                    + ". Each culture's CrisprConstruct carries its cycle's cell "
                    "verbatim plus that vector's Supplementary Table 3 accession, with "
                    "pIY989's corrected: "
                    + ", ".join(
                        f"{vector.plasmid_table_name} released "
                        f"{vector.released_accession}, stored {vector.accession}"
                        for vector in sorted(
                            {
                                vector.plasmid_table_name: vector
                                for vector in vectors.values()
                            }.values(),
                            key=lambda vector: vector.plasmid_table_name,
                        )
                    )
                    + ". The per-record counts are "
                    + f"{dict(sorted(stored_by_vector.items()))} "
                    "(the empty key is the typed absence, preprocess/"
                    "dcas9_vector_gaps.json) and the per-cycle join is in "
                    "preprocess/dcas9_vector.csv with each array's own accession in "
                    "preprocess/pass_filter.csv",
                    "WHAT the repaired vector's L7 part IS comes from the paper "
                    "Carruthers' own Supplementary Reference 1 defers to "
                    f"({YUNUS_CITATION_KEY}, doi {YUNUS_DOI}), whose linker table "
                    f"('{DCAS9_VECTOR_L7_PARTS.quote}') the Carruthers Linker7_Insert "
                    f"oligos decompose into exactly. {DCAS9_VECTOR_L7_PARTS.note}",
                    "pIY989's ACCESSION is the one released cell this store corrects "
                    f"('{DCAS9_VECTOR_ACCESSION_DISAGREEMENT.quote}'). "
                    f"{DCAS9_VECTOR_ACCESSION_DISAGREEMENT.note}",
                    "the vector is NOT recoverable from the DBTL cycle alone by a "
                    f"consumer: '{_Q_DBTL3_REPEAT}', so one array is two materials "
                    "across DBTL2 and DBTL3, and the authors split their own training "
                    f"set by vector rather than by cycle ('{_Q_TRAINED_ON_IMPROVED}')",
                    f"the {SHEET_OVEREXPRESSION_TITER} records carry the released "
                    f"inducer dose in {INDUCER_UNIT.value}, from "
                    f"{INDUCER_UNIT.provenance.page} of the code release; the 36 "
                    "induced cultures it makes storable were dropped before 2026-11-25 "
                    "(#1064, #1200 item 3)",
                    *unit_proofs,
                    *plan.proofs,
                ],
            ),
            self.preprocess_dir,
        )
        log.info(
            "Carruthers2025 titer: %d records = %d %s campaign cultures over %d "
            "(construct, cycle) strain-cycles (%d control cultures held as references) "
            "+ %d from the four Source Data panels; replicate-group histogram %s; "
            "%d host loci",
            idx,
            cultures,
            SHEET_TITER,
            len(strains),
            sum(len(v) for v in controls.values()),
            panel_cultures,
            dict(sorted(replicate_counts.items())),
            len(tags),
        )

    def _assert_control_sources(
        self, source_path: str, controls: dict[int, list[float]]
    ) -> None:
        """``Figure 2c`` and ``Figure 4b`` must report the same control cultures.

        DBTL0 is exported at a different precision in the two sheets, so the tolerance
        is 1e-5 mg/L; the measured worst disagreement is 3.3e-6 in DBTL0 and 0 elsewhere.
        """
        expected_n = dict(CONTROL_N.value)
        for cycle, values in sorted(controls.items()):
            want = expected_n["DBTL0"] if cycle == 0 else expected_n["DBTL1-6"]
            if len(values) != want:
                raise RuntimeError(
                    f"DBTL{cycle} has {len(values)} control cultures; the Fig. 2 "
                    f"caption states {want}"
                )
        other = read_control_titers(source_path)
        if set(other) != set(controls):
            raise RuntimeError(
                f"{SHEET_CONTROLS} covers cycles {sorted(other)} and {SHEET_TITER} "
                f"{sorted(controls)}"
            )
        for cycle, values in sorted(controls.items()):
            mine, theirs = sorted(values), sorted(other[cycle])
            if len(mine) != len(theirs):
                raise RuntimeError(
                    f"cycle {cycle}: {len(mine)} control cultures in {SHEET_TITER}, "
                    f"{len(theirs)} in {SHEET_CONTROLS}"
                )
            worst = max(abs(a - b) for a, b in zip(mine, theirs, strict=True))
            if worst > 1e-5:
                raise RuntimeError(
                    f"cycle {cycle} control titers disagree by {worst} between "
                    f"{SHEET_TITER} and {SHEET_CONTROLS}"
                )

    def _assert_target_means(
        self, source_path: str, strains: dict[tuple[str, int], list[TiterRow]]
    ) -> None:
        """Both released per-target means must equal the mean over the DBTL0 replicates.

        ``Figure 3a`` is exported at full precision (tolerance 1e-6) and Supplementary
        Data 1 at two decimals (tolerance 0.005). Measured: 119 of 119 and 118 of 118
        joinable targets agree.
        """
        cycle0 = {
            name: [row.titer_mg_per_l for row in group]
            for (name, cycle), group in strains.items()
            if cycle == 0
        }
        oracles = (
            (SHEET_TARGET_MEANS, read_target_means(source_path), 1e-6),
            (
                "Supplementary Data 1",
                read_si_target_means(osp.join(self.raw_dir, TARGETS_FILENAME)),
                5e-3,
            ),
        )
        for label, released, tol in oracles:
            shared = sorted(set(released) & set(cycle0))
            if not shared:
                raise RuntimeError(f"{label} joins no DBTL0 construct by name")
            disagreements = [
                (tag, statistics.fmean(cycle0[tag]), released[tag])
                for tag in shared
                if abs(statistics.fmean(cycle0[tag]) - released[tag]) > tol
            ]
            if disagreements:
                raise RuntimeError(
                    f"{label}: {len(disagreements)} of {len(shared)} per-target means "
                    f"disagree with the replicate mean by more than {tol}: "
                    f"{disagreements[:5]}"
                )
            log.info(
                "%s cross-source check: all %d joinable targets agree within %g; %d of "
                "its %d targets do not join a DBTL0 construct name",
                label,
                len(shared),
                tol,
                len(set(released) - set(cycle0)),
                len(released),
            )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# Family 2: the released off-target-study proteome
# --------------------------------------------------------------------------- #
@register_dataset
class ProteomeCarruthers2025Dataset(ExperimentDataset):
    """Carruthers 2025 Top3 proteome of the PP_0815 off-target-study strains."""

    organism = Organism.pputida

    REFERENCE_STRAIN: ClassVar[Literal["KT2440"]] = "KT2440"
    #: Measured on the pinned workbook: 1,425 of 1,501 protein keys (0.9494) resolve to
    #: a locus of this assembly. The threshold sits just below that, because the 76 that
    #: do not are the heterologous, marker and contaminant proteins the DIA-NN search
    #: database was built to include; a real drop below this means the keying changed.
    MIN_RESOLVED_FRACTION: ClassVar[float] = 0.94

    def __init__(
        self,
        root: str = "data/torchcell/proteome_carruthers2025",
        io_workers: int = 0,
        pputida_genome: PPutidaKT2440Genome | None = None,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; the KT2440 genome resolves protein keys and chassis symbols."""
        self.pputida_genome = pputida_genome
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProteinAbundanceExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProteinAbundanceExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The Source Data workbook and the files that state the inducer's unit."""
        return [SOURCE_DATA_FILENAME, *UNIT_SOURCE_FILENAMES]

    def download(self) -> None:
        """Link the Source Data workbook into ``raw/`` after verifying its pin."""
        _link_mirror_files(
            self.raw_dir,
            (
                (SOURCE_DATA_REL, SOURCE_DATA_FILENAME, SOURCE_DATA_SHA256),
                *UNIT_SOURCE_PINS,
            ),
        )
        log.info("Carruthers 2025 proteome artifact linked into %s", self.raw_dir)

    def _genome(self) -> PPutidaKT2440Genome:
        """The injected KT2440 genome, or one opened from the genomes tier."""
        if self.pputida_genome is None:
            self.pputida_genome = bacterial_genome("pputida", self.REFERENCE_STRAIN)
        return self.pputida_genome

    @staticmethod
    def _replicate_phenotype(
        levels: Mapping[str, float], replicate_id: str
    ) -> ProteinAbundancePhenotype:
        """One released (sample, replicate)'s Top3 profile, verbatim.

        ``n_replicates`` is 1 per key and ``protein_abundance_se`` is ``None`` with a
        typed gap, because one measurement has no dispersion. A released 0 is kept
        verbatim; nothing is imputed.
        """
        return ProteinAbundancePhenotype(
            protein_abundance=dict(levels),
            protein_abundance_se=None,
            n_replicates=dict.fromkeys(levels, 1),
            measurement_type=str(TOP3.value),
            replicate_id=replicate_id,
            provenance_gaps=[
                ProvenanceGap(
                    field="protein_abundance_se",
                    reason=ProvenanceGapReason.not_applicable_single_measurement,
                    note=_SINGLE_REPLICATE_SE_NOTE,
                )
            ],
        )

    @staticmethod
    def _aggregate(
        cells: dict[str, list[float]], sample: str
    ) -> tuple[dict[str, float], dict[str, float], dict[str, int]]:
        """Per-protein mean, SE and replicate count over one sample's replicates.

        This is the AGGREGATE a ``phenotype_reference`` states, not a record: a record
        is one (sample, replicate). A released 0 is the number the source reports for a
        protein with no Top3 peptide signal in that replicate; it is kept, not imputed
        and not dropped, so ``n_replicates`` is the replicate count the sample actually
        has.
        """
        abundance: dict[str, float] = {}
        se: dict[str, float] = {}
        n_reps: dict[str, int] = {}
        for protein, values in cells.items():
            n = len(values)
            if n < 1:
                raise RuntimeError(f"{sample}/{protein}: no replicate values")
            abundance[protein] = statistics.fmean(values)
            n_reps[protein] = n
            se[protein] = (
                statistics.stdev(values) / math.sqrt(n) if n > 1 else float("nan")
            )
        return abundance, se, n_reps

    def _genotype(
        self,
        sample: str,
        pathway: list[HeterologousPathwayPerturbation],
        background_deletion: DeletionStrainPerturbation,
        common: dict[str, str],
    ) -> Genotype:
        """The strain one proteome sample was taken from.

        Every sample is the chassis plus pIY670 plus the chromosomal ``PP_0815``
        knockout; the off-target samples add that sample's CRISPRi target, and the
        positive control adds the ``PP_0815`` guide itself. The non-targeting control is
        the reference and never reaches this method.

        No ``effector_vector_name``: Supplementary Table 4's ``Vector`` column covers the
        DBTL1-6 arrays only, and this panel's own ``OTS_Screen_*`` plasmids are listed in
        Supplementary Table 3 with no vector column. Their descriptions carry the
        repaired vector's ``L7`` part, which says the backbone LINEAGE and not a released
        vector cell, so the field stays absent (:func:`dcas9_vector_gap`).
        """
        perturbations: list[Any] = [*pathway, background_deletion]
        if sample == PROTEOME_TARGET_SAMPLE:
            tag = PROTEOME_BACKGROUND_DELETION
        else:
            match = PROTEOME_SAMPLE_RE.match(sample)
            if match is None:
                raise RuntimeError(
                    f"proteome sample {sample!r} is neither the non-targeting control, "
                    "the PP_0815 target control, nor a JBEI_OTS_<tag>[_n][_P4]_48hr "
                    "off-target sample"
                )
            tag = match.group("tag")
        perturbations.append(crispri_perturbation(tag, common.get(tag, tag)))
        return Genotype(perturbations=perturbations)

    @post_process
    def process(self) -> None:
        """Build one record per released (sample, replicate); write LMDB."""
        verify_raw_files(
            self.raw_dir,
            {
                SOURCE_DATA_FILENAME: SOURCE_DATA_SHA256,
                **{name: sha256 for _, name, sha256 in UNIT_SOURCE_PINS},
            },
        )
        unit_proofs = assert_overexpression_unit_source(self.raw_dir)
        rows = read_proteome_rows(osp.join(self.raw_dir, SOURCE_DATA_FILENAME))
        genome = self._genome()

        overexpression_rows = read_overexpression_proteome_rows(
            osp.join(self.raw_dir, SOURCE_DATA_FILENAME)
        )
        keys = sorted({row.protein for row in rows})
        stored, report = reconcile_locus_tags(genome, pd.Series(keys), label=self.name)
        report.require_resolved(self.MIN_RESOLVED_FRACTION)
        stored_by_key = dict(zip(keys, stored, strict=True))
        novel = sorted({row.protein for row in overexpression_rows} - set(keys))
        if novel:
            raise RuntimeError(
                f"{SHEET_OVEREXPRESSION_PROTEOME} quantifies {novel}, which "
                f"{SHEET_PROTEOME} does not, so the two panels would key one protein "
                "two ways; the reconciliation must cover both sheets"
            )
        proofs = [
            *unit_proofs,
            *assert_phn_crosswalk(overexpression_rows, stored_by_key),
            *assert_overexpression_operons(overexpression_rows, stored_by_key),
        ]
        overexpression_pairs, pair_proofs = overexpression_proteome_samples(
            overexpression_rows
        )
        proofs.extend(pair_proofs)

        accessions: dict[str, set[str]] = defaultdict(set)
        entries: dict[str, set[str]] = defaultdict(set)
        descriptions: dict[str, str] = {}
        for row in rows:
            accessions[row.protein].add(row.accession)
            entries[row.protein].add(row.entry_name)
            descriptions.setdefault(row.protein, row.description)

        outside = set(report.outside_namespace)
        merged = {key for key, group in accessions.items() if len(group) > 1}
        dropped_keys = sorted(outside | merged)
        kept_keys = [key for key in keys if key not in set(dropped_keys)]
        if not kept_keys:
            raise RuntimeError(f"{self.name}: every protein key was dropped")

        per_replicate: dict[str, dict[str, dict[str, float]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        seen: set[tuple[str, str, str]] = set()
        for row in rows:
            if row.protein in set(dropped_keys):
                continue
            identity = (row.sample, row.protein, row.replicate)
            if identity in seen:
                raise RuntimeError(
                    f"{identity} appears twice; one (sample, protein, replicate) is one "
                    "released cell and one record's value"
                )
            seen.add(identity)
            per_replicate[row.sample][row.replicate][stored_by_key[row.protein]] = (
                row.top3_signal
            )
        cells: dict[str, dict[str, list[float]]] = {
            sample: {
                locus: [
                    replicates[replicate][locus]
                    for replicate in sorted(replicates)
                    if locus in replicates[replicate]
                ]
                for locus in sorted(
                    {locus for levels in replicates.values() for locus in levels}
                )
            }
            for sample, replicates in per_replicate.items()
        }

        if PROTEOME_REFERENCE_SAMPLE not in cells:
            raise RuntimeError(
                f"{self.name}: the non-targeting reference sample "
                f"{PROTEOME_REFERENCE_SAMPLE!r} is not in the released matrix"
            )
        ref_abundance, ref_se, ref_n = self._aggregate(
            cells[PROTEOME_REFERENCE_SAMPLE], PROTEOME_REFERENCE_SAMPLE
        )
        observed_reps = {
            n for sample in cells.values() for n in (len(v) for v in sample.values())
        }
        if observed_reps != {int(PROTEOME_N_REPLICATES.value)}:
            raise RuntimeError(
                f"the panel's replicate counts are {sorted(observed_reps)}; the "
                f"Supplementary Fig. 13 caption states {PROTEOME_N_REPLICATES.value}"
            )

        reference_genome = chassis_reference(genome)
        environment = production_environment()
        pathway = pathway_perturbations()
        background_deletion = DeletionStrainPerturbation(
            systematic_gene_name=PROTEOME_BACKGROUND_DELETION,
            perturbed_gene_name=PROTEOME_BACKGROUND_DELETION,
            gene_namespace=KT2440_NAMESPACE,
        )
        common = _standard_names(
            genome, [PROTEOME_BACKGROUND_DELETION, *stored_by_key.values()]
        )
        reference = ProteinAbundanceExperimentReference(
            dataset_name=self.name,
            genome_reference=reference_genome,
            environment_reference=environment.model_copy(),
            phenotype_reference=ProteinAbundancePhenotype(
                protein_abundance=ref_abundance,
                protein_abundance_se=ref_se,
                n_replicates=ref_n,
                measurement_type=str(TOP3.value),
                replicate_id=None,
            ),
        )
        pub = publication()

        samples = sorted(set(cells) - {PROTEOME_REFERENCE_SAMPLE})
        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        sample_rows: list[dict[str, Any]] = []
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for sample in tqdm(samples, desc="carruthers2025-proteome"):
                genotype = self._genotype(sample, pathway, background_deletion, common)
                for replicate in sorted(per_replicate[sample]):
                    levels = per_replicate[sample][replicate]
                    experiment = ProteinAbundanceExperiment(
                        dataset_name=self.name,
                        genotype=genotype,
                        environment=environment,
                        phenotype=self._replicate_phenotype(
                            levels, f"{sample}/{replicate}"
                        ),
                    )
                    txn.put(
                        f"{idx}".encode(),
                        self._intern_record(experiment, reference, pub, itxn),
                    )
                    sample_rows.append(
                        {
                            "sheet": SHEET_PROTEOME,
                            "sample": sample,
                            "replicate_id": f"{sample}/{replicate}",
                            "n_proteins": len(levels),
                        }
                    )
                    idx += 1
            operons = dict(OVEREXPRESSION_OPERON_SOURCE.value)
            overexpression_environments = {
                level: overexpression_environment(level)
                for level in OVEREXPRESSION_LEVELS
            }
            uninduced = overexpression_environments[OVEREXPRESSION_UNINDUCED_LEVEL]
            for sample, (control, level) in tqdm(
                sorted(overexpression_pairs.items()),
                desc="carruthers2025-proteome-overexpression",
            ):
                overexpression = overexpression_environments[level]
                label = str(OVEREXPRESSION_SAMPLE_RE.match(sample).group("label"))  # type: ignore[union-attr]
                control_abundance, control_se, control_n = self._aggregate(
                    _overexpression_cells(overexpression_rows, control, stored_by_key),
                    control,
                )
                genotype = Genotype(
                    perturbations=[
                        *pathway,
                        *(
                            native_copy_perturbation(tag, common.get(tag, tag))
                            for tag in operons[label]
                        ),
                    ]
                )
                control_reference = ProteinAbundanceExperimentReference(
                    dataset_name=self.name,
                    genome_reference=reference_genome,
                    # The reference is the label's own Control sample, which the sheet
                    # releases UNINDUCED at every level, so its environment carries no
                    # salicylate dose even where the record's does.
                    environment_reference=uninduced.model_copy(),
                    phenotype_reference=ProteinAbundancePhenotype(
                        protein_abundance=control_abundance,
                        protein_abundance_se=control_se,
                        n_replicates=control_n,
                        measurement_type=str(TOP3.value),
                        replicate_id=None,
                    ),
                )
                replicates = _overexpression_replicate_cells(
                    overexpression_rows, sample, stored_by_key
                )
                for replicate in sorted(replicates):
                    levels = replicates[replicate]
                    experiment = ProteinAbundanceExperiment(
                        dataset_name=self.name,
                        genotype=genotype,
                        environment=overexpression,
                        phenotype=self._replicate_phenotype(
                            levels, f"{sample}/{replicate}"
                        ),
                    )
                    txn.put(
                        f"{idx}".encode(),
                        self._intern_record(experiment, control_reference, pub, itxn),
                    )
                    sample_rows.append(
                        {
                            "sheet": SHEET_OVEREXPRESSION_PROTEOME,
                            "sample": sample,
                            "replicate_id": f"{sample}/{replicate}",
                            "n_proteins": len(levels),
                            "inducer_level": level,
                            "inducer_unit": str(INDUCER_UNIT.value),
                        }
                    )
                    idx += 1
        env.close()
        interned_env.close()

        pd.DataFrame(sample_rows).to_csv(
            osp.join(self.preprocess_dir, "samples.csv"), index=False
        )
        Path(osp.join(self.preprocess_dir, "panel_proofs.json")).write_text(
            json.dumps(proofs, indent=2)
        )
        pd.DataFrame(
            [
                {
                    "protein_key": key,
                    "accessions": ";".join(sorted(accessions[key])),
                    "entry_names": ";".join(sorted(entries[key])),
                    "description": descriptions[key],
                    "reason": (
                        "merged_accessions"
                        if key in merged
                        else "not_a_locus_of_the_pinned_assembly"
                    ),
                }
                for key in dropped_keys
            ]
        ).to_csv(osp.join(self.preprocess_dir, "dropped_protein_keys.csv"), index=False)
        induced_samples = sorted(
            sample
            for sample, (_, level) in overexpression_pairs.items()
            if level != OVEREXPRESSION_UNINDUCED_LEVEL
        )
        induced_cultures = sum(
            len(
                _overexpression_replicate_cells(
                    overexpression_rows, sample, stored_by_key
                )
            )
            for sample in induced_samples
        )
        panel_cultures = sum(len(per_replicate[sample]) for sample in samples)
        overexpression_cultures = idx - panel_cultures
        control_cultures = len(per_replicate[PROTEOME_REFERENCE_SAMPLE]) + sum(
            len(
                _overexpression_replicate_cells(
                    overexpression_rows, control, stored_by_key
                )
            )
            for control in sorted(
                {control for control, _ in overexpression_pairs.values()}
            )
        )
        _write_accounting(
            BuildAccounting(
                dataset=self.name,
                source_rows=len(rows) + len(overexpression_rows),
                control_rows=control_cultures,
                candidate_records=panel_cultures + overexpression_cultures,
                kept_records=idx,
                dropped_records=0,
                rules=[
                    DropRule(
                        rule="protein_key_is_not_a_locus_of_the_pinned_assembly",
                        scope="protein_key",
                        description=(
                            "the key names a heterologous pathway protein, the dCas9 "
                            "effector, a resistance marker or a proteomic contaminant, "
                            "which the DIA-NN search database was built to include "
                            f"({_Q_DIANN_DB}); it is no locus of "
                            f"{KT2440_ASSEMBLY_SET}, so it has no gene node to key an "
                            "abundance to"
                        ),
                        n_records=0,
                        items=sorted(outside),
                    ),
                    DropRule(
                        rule="protein_key_merges_two_accessions",
                        scope="protein_key",
                        description=(
                            "the released table files two distinct protein groups under "
                            "one symbol, so the key names two proteins and its "
                            "abundance cannot be attributed to either"
                        ),
                        n_records=0,
                        items=sorted(merged),
                    ),
                ],
                reconciliation=report,
                notes=[
                    "ONE RECORD PER RELEASED (SAMPLE, REPLICATE): the record unit is "
                    f"the replicate, not the sample. {len(samples)} record samples x "
                    f"{int(PROTEOME_N_REPLICATES.value)} replicates = {panel_cultures} "
                    f"records from {SHEET_PROTEOME} and {overexpression_cultures} from "
                    f"{SHEET_OVEREXPRESSION_PROTEOME}. Each record stores that "
                    "replicate's own released Top3 value with n_replicates = 1 per key "
                    "and no SE; the per-sample mean and SD / sqrt(n) are a "
                    "modeling-time derivation. Before 2026-11-17 this store held 21 "
                    "per-sample means over the same 63 released sample-replicates",
                    f"no SAMPLE and no REPLICATE is dropped; {len(dropped_keys)} of "
                    f"{len(keys)} protein KEYS are, leaving {len(kept_keys)} in every "
                    "record's abundance map",
                    f"the non-targeting control {PROTEOME_REFERENCE_SAMPLE} is the "
                    f"phenotype_reference over its {int(PROTEOME_N_REPLICATES.value)} "
                    f"replicates, not records, and so are the two overexpression "
                    f"Control samples: {CONTROL_AS_RECORD}",
                    "PP_0977, PP_1638 and PP_3416 appear as several samples because "
                    f"'{_Q_SI_THREE_CULTURES}'; each is an independent culture of the "
                    "same genotype, and the released sample name rides its records' "
                    "replicate_id (<Sample>/<Replicate>), which is the only thing that "
                    "keeps cultures of one genotype apart",
                    "a released Top3 value of 0 is kept verbatim; the source floors the "
                    "companion percent-abundance column at 1e-05 for those cells, and "
                    "this loader imputes nothing",
                    f"{induced_cultures} of the {overexpression_cultures} "
                    f"{SHEET_OVEREXPRESSION_PROTEOME} records are INDUCED cultures, "
                    f"stored since 2026-11-25: they carry the released "
                    f"'Inducer concentration' as a {INDUCER_COMPOUND.value} dose in "
                    f"{INDUCER_UNIT.value}, the unit the authors' own figure code "
                    f"states for that column ({INDUCER_UNIT.provenance.page}). Before "
                    f"that the mirror held no statement of the unit and all "
                    f"{induced_cultures} were dropped by a rule named "
                    "inducer_concentration_has_no_released_unit (#1064, #1200)",
                    f"{overexpression_cultures} further records come from "
                    f"{SHEET_OVEREXPRESSION_PROTEOME}, the second per-protein "
                    "per-replicate abundance matrix the Source Data carries. It reads "
                    "the same Top_3pep_counts_mean column on the same Top3 scale, so "
                    "both panels store one measurement_type; each record is referenced "
                    "against its own label's Control sample mean, whose key set it "
                    "matches",
                    f"{SHEET_CONTROL_PROTEOME} is NOT loaded: {CONTROL_PROTEOME_DEFERRAL.note}",
                    *proofs,
                ],
            ),
            self.preprocess_dir,
        )
        log.info(
            "Carruthers2025 proteome: %d records = %d %s sample-replicates (%d samples "
            "x %d, plus the non-targeting reference's %d held as its aggregate) x %d "
            "protein keys + %d %s sample-replicates; %d keys dropped "
            "(%d outside the namespace, %d merged accessions) from %d released cells",
            idx,
            panel_cultures,
            SHEET_PROTEOME,
            len(samples),
            int(PROTEOME_N_REPLICATES.value),
            len(per_replicate[PROTEOME_REFERENCE_SAMPLE]),
            len(kept_keys),
            overexpression_cultures,
            SHEET_OVEREXPRESSION_PROTEOME,
            len(dropped_keys),
            len(outside),
            len(merged),
            len(rows) + len(overexpression_rows),
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# Family 3: the deposited Dryad campaign proteome, paired to the 465 titer records
# --------------------------------------------------------------------------- #
#: Why a per-culture campaign record carries no standard error: it IS one culture.
_SINGLE_CULTURE_CAMPAIGN_SE_NOTE = (
    "a record is ONE released culture of the deposited matrix, and one measurement has "
    "no dispersion of its own, so there is no standard error to store. The per-cycle "
    "control reference states the aggregate with SD / sqrt(n) over its cultures, and "
    "the per-strain-cycle mean and SE over the records of one genotype are a "
    "modeling-time derivation"
)


class CampaignAggregate(BaseModel):
    """One strain-cycle's aggregated profile, before it becomes a phenotype."""

    model_config = ConfigDict(extra="forbid")

    abundance: dict[str, float]
    se: dict[str, float]
    n_replicates: dict[str, int]
    cultures: int = Field(description="cultures the strain-cycle has in the matrix")


def aggregate_campaign_profile(
    proteome: CampaignProteome,
    row_indices: Sequence[int],
    locus_of: Mapping[str, str],
    *,
    label: str,
) -> CampaignAggregate:
    """Mean, SE and replicate count per locus over one strain-cycle's cultures.

    A blank cell is an ABSENT measurement (:data:`CAMPAIGN_BLANK_IS_ABSENT`), so it is
    excluded from the protein's mean and from its ``n_replicates``, and a protein blank
    in every culture of the strain-cycle carries no key at all. A released 0 is a
    present measurement and is averaged in verbatim. The SE is ``SD / sqrt(n)`` over
    the present values, and ``nan`` for a protein present in exactly one culture, which
    is the same convention the panel family uses.
    """
    values: dict[str, list[float]] = defaultdict(list)
    for row_index in row_indices:
        for accession, locus in locus_of.items():
            cell = proteome.cells.get((row_index, accession))
            if cell is not None:
                values[locus].append(cell)
    if not values:
        raise RuntimeError(f"{label}: every protein is blank in every culture")
    abundance: dict[str, float] = {}
    se: dict[str, float] = {}
    n_replicates: dict[str, int] = {}
    for locus, present in values.items():
        n = len(present)
        abundance[locus] = statistics.fmean(present)
        n_replicates[locus] = n
        se[locus] = statistics.stdev(present) / math.sqrt(n) if n > 1 else float("nan")
    return CampaignAggregate(
        abundance=abundance, se=se, n_replicates=n_replicates, cultures=len(row_indices)
    )


def assert_campaign_rows_are_percentages(proteome: CampaignProteome) -> str:
    """Every released culture row sums to 100 within :data:`CAMPAIGN_ROW_SUM_TOL`.

    The strong form of :data:`CAMPAIGN_TOP3`'s "Percentage of the proteome": a row that
    did not sum to 100 would mean the released cells are not percentages and the whole
    family's unit would be wrong. Checked over ALL accessions, including the ones with
    no locus tag, because the percentage is of the whole measured proteome.
    """
    sums: list[float] = []
    for row_index in range(len(proteome.cultures)):
        sums.append(
            sum(
                value
                for accession in proteome.accessions
                if (value := proteome.cells.get((row_index, accession))) is not None
            )
        )
    low, high = min(sums), max(sums)
    if (
        abs(low - 100.0) > CAMPAIGN_ROW_SUM_TOL
        or abs(high - 100.0) > CAMPAIGN_ROW_SUM_TOL
    ):
        raise RuntimeError(
            f"released culture rows sum to {low:.4f}-{high:.4f} over all "
            f"{len(proteome.accessions)} accessions; {CAMPAIGN_TOP3.quote!r} says each "
            "cell is a percentage of the proteome, so a row sums to 100 within "
            f"{CAMPAIGN_ROW_SUM_TOL}"
        )
    return (
        f"L3: all {len(sums)} released culture rows sum to {low:.4f}-{high:.4f} over "
        f"the {len(proteome.accessions)} accessions, which is what makes the cells "
        "percentages of the proteome"
    )


def assert_campaign_titers_match_source_data(
    proteome: CampaignProteome, titer_rows: Sequence[TiterRow]
) -> str:
    """The Dryad matrix's titer column against the Source Data's, culture by culture.

    Two independently released files of one measurement, so the join is exact and any
    difference refuses. The Dryad file covers 1,497 of the Source Data's 1,506
    cultures; the nine it does not are named in the returned proof.
    """
    source = {
        (row.construct_name, row.cycle, row.replicate): row.titer_mg_per_l
        for row in titer_rows
    }
    missing: list[tuple[str, int, int]] = []
    worst = 0.0
    for culture in proteome.cultures:
        key = (culture.construct_name, culture.cycle, culture.replicate)
        if key not in source:
            raise RuntimeError(
                f"{DRYAD_TOP3_FILENAME} culture {key} is in no Source Data row; the "
                "two releases do not describe the same cultures"
            )
        worst = max(worst, abs(source[key] - culture.titer_mg_per_l))
    joined = {
        (culture.construct_name, culture.cycle, culture.replicate)
        for culture in proteome.cultures
    }
    missing = sorted(key for key in source if key not in joined)
    if worst != 0.0:
        raise RuntimeError(
            f"{DRYAD_TOP3_FILENAME} and {SHEET_TITER} disagree about a culture titer by "
            f"{worst} mg/L; they are two exports of one GC-FID measurement"
        )
    return (
        f"L4: the Dryad matrix's Isoprenol_titer equals {SHEET_TITER}'s titer EXACTLY "
        f"(max |diff| 0.0 mg/L) on all {len(joined)} cultures the two share; the "
        f"{len(missing)} Source Data cultures with no proteome row are "
        + ", ".join(
            f"{name}-R{replicate} (DBTL{cycle})" for name, cycle, replicate in missing
        )
    )


def assert_campaign_metadata(
    rows: Sequence[CampaignMetadataRow], proteome: CampaignProteome
) -> list[str]:
    """The metadata CSV against the matrix and against the shared environment.

    Three independent checks, each a cross-source statement about bytes this loader did
    not author: the metadata describes the same cultures as the matrix, its environment
    columns carry one value each and that value is what :func:`production_environment`
    serves, and its ``Genes_targeted_for_CRISPRi`` column is the ``Line`` cell verbatim
    rather than a gene list (:data:`CAMPAIGN_GENE_LIST_IS_THE_LINE`).
    """
    metadata_cultures = Counter((row.cycle, row.line_name) for row in rows)
    matrix_cultures = Counter(
        (culture.cycle, f"{culture.construct_name}-R{culture.replicate}")
        for culture in proteome.cultures
    )
    if metadata_cultures != matrix_cultures:
        raise RuntimeError(
            f"{DRYAD_METADATA_FILENAME} and {DRYAD_TOP3_FILENAME} describe different "
            "cultures"
        )
    deviating = [
        row.line_name for row in rows if row.values != CAMPAIGN_ENVIRONMENT_COLUMNS
    ]
    if deviating:
        raise RuntimeError(
            f"{DRYAD_METADATA_FILENAME} rows {deviating[:5]} carry environment values "
            "other than the one set every row was measured to carry; the campaign's "
            "environment is no longer a constant and production_environment() cannot "
            "stand for it"
        )
    environment = production_environment()
    culture_format = environment.culture_format
    if culture_format is None:
        raise RuntimeError("production_environment() carries no culture_format")
    if (
        environment.temperature is None
        or environment.duration_hours is None
        or culture_format.working_volume_ul is None
        or culture_format.shaking_rpm is None
    ):
        raise RuntimeError(
            "production_environment() carries no temperature, duration, working volume "
            f"or shaking speed, which the {DRYAD_METADATA_FILENAME} columns are "
            "asserted against"
        )
    expected: dict[str, float] = {
        "Growth_temperature_Celsius": float(environment.temperature.value),
        "Culture_volume": culture_format.working_volume_ul / 1000.0,
        "Shaking_speed_rpm": float(culture_format.shaking_rpm),
        "Assay_time_point": float(environment.duration_hours),
        "Inducer_concentration": float(INDUCER_G_PER_L.value),
    }
    for column, served in expected.items():
        released = float(CAMPAIGN_ENVIRONMENT_COLUMNS[column])
        if float(served) != released:
            raise RuntimeError(
                f"{DRYAD_METADATA_FILENAME} states {column}={released}, the served "
                f"environment {served}"
            )
    if CAMPAIGN_ENVIRONMENT_COLUMNS["Culture_format"] != str(
        CULTURE_FORMAT.value["vessel"]
    ):
        raise RuntimeError(
            f"{DRYAD_METADATA_FILENAME} states the vessel "
            f"{CAMPAIGN_ENVIRONMENT_COLUMNS['Culture_format']!r}, the Methods "
            f"{CULTURE_FORMAT.value['vessel']!r}"
        )
    gene_list_rows = 0
    for row in rows:
        if row.genes_targeted is None:
            if not row.line_name.startswith(KO_ARRAY_CONTROL_LINE):
                raise RuntimeError(
                    f"{DRYAD_METADATA_FILENAME} leaves Genes_targeted_for_CRISPRi blank "
                    f"for the non-control culture {row.line_name!r}"
                )
            continue
        if row.genes_targeted != row.line_cell:
            raise RuntimeError(
                f"{DRYAD_METADATA_FILENAME} row {row.line_name!r}: "
                f"Genes_targeted_for_CRISPRi {row.genes_targeted!r} is not its Line "
                f"cell {row.line_cell!r}"
            )
        gene_list_rows += 1
    prefixed = sorted(
        {
            culture.cycle
            for culture in proteome.cultures
            if culture.line_cell != f"{culture.construct_name}"
        }
    )
    return [
        f"L4: {DRYAD_METADATA_FILENAME} describes the same {len(rows)} cultures as "
        f"{DRYAD_TOP3_FILENAME}, and every one of its "
        f"{len(CAMPAIGN_ENVIRONMENT_COLUMNS)} environment columns carries one value in "
        "all of them; the five numeric ones equal what production_environment() serves "
        "(24 C, 1.5 mL, 1000 rpm, 48 h, 2 g/L L-arabinose) and the vessel string equals "
        "the Methods'",
        f"L4: Genes_targeted_for_CRISPRi is the Line cell verbatim in {gene_list_rows} "
        f"of {len(rows)} rows and blank in the other "
        f"{len(rows) - gene_list_rows}, all of them controls; it is therefore not a "
        "gene list and nothing is read from it",
        f"L1: the Line cell differs from the Line_name construct in DBTL{prefixed} "
        f"only, by the PRT1093_ prefix ({CAMPAIGN_LINE_COLUMN_RULE.note})",
    ]


def assert_campaign_accession_crosswalk(
    proteome: CampaignProteome,
    resolution: Any,
    panel_rows: Sequence[ProteomeRow],
    panel_locus_of: Mapping[str, str],
) -> list[str]:
    """The GOA accession crosswalk against the paper's own accession -> symbol route.

    The panel sheet carries both an accession (``Protein.Group``) and a gene key
    (``Protein``) for 1,426 accessions, so for every accession both files know, there
    are two independent routes to a locus. Measured 2026-10-09 on the pinned bytes:
    :data:`CAMPAIGN_CROSSWALK_SHARED` (1,224) of the campaign's accessions take both
    routes and 1,222 agree. The two that do not are
    :data:`CAMPAIGN_CROSSWALK_DISAGREEMENTS`, pinned by accession and by both loci, and
    the GOA route is the stored one, because each disagreement is a SYMBOL collision on
    the paper's route: the GOA file states the accession's own locus tags in its synonym
    column, while the panel route goes through a title-cased gene symbol that this
    assembly can carry at another locus.
    """
    panel_route: dict[str, str] = {}
    for row in panel_rows:
        locus = panel_locus_of.get(row.protein)
        if locus is not None:
            panel_route.setdefault(row.accession, locus)
    shared = sorted(set(resolution.resolved) & set(panel_route))
    disagreements = {
        accession: (resolution.resolved[accession], panel_route[accession])
        for accession in shared
        if resolution.resolved[accession] != panel_route[accession]
    }
    if len(shared) != CAMPAIGN_CROSSWALK_SHARED:
        raise RuntimeError(
            f"the Dryad matrix and {SHEET_PROTEOME} both key {len(shared)} accessions; "
            f"{CAMPAIGN_CROSSWALK_SHARED} were measured 2026-10-09, so one of the two "
            "files is not the one this loader was written against"
        )
    if disagreements != CAMPAIGN_CROSSWALK_DISAGREEMENTS:
        raise RuntimeError(
            f"the GOA crosswalk and {SHEET_PROTEOME}'s symbol route disagree on "
            f"{sorted(disagreements)}, not on the measured "
            f"{sorted(CAMPAIGN_CROSSWALK_DISAGREEMENTS)}; each disagreement is a named "
            "symbol collision, so a different set is a new fact about one of the two "
            "files and not an accepted error rate"
        )
    return [
        f"L4: of the {len(shared)} accessions the Dryad matrix and {SHEET_PROTEOME} "
        f"both key, {len(shared) - len(disagreements)} reach the same locus by the GOA "
        f"crosswalk and by the sheet's own accession -> symbol route; the "
        f"{len(disagreements)} that do not are "
        + "; ".join(
            f"{accession} (GOA {goa}, sheet {sheet})"
            for accession, (goa, sheet) in sorted(disagreements.items())
        ),
        "L1: the GOA route is the stored one. Each disagreement above is a symbol "
        "collision on the sheet's route, not a GOA defect: the GOA synonym column "
        "states the accession's own locus tags, so Q88G93 (CSRA_PSEPK) is PP_3832 and "
        "Q88L01 (FADA_PSEPK) is PP_2137, while the symbols csrA and fadA reach another "
        "locus of this assembly. Q877U6 carries BOTH PP_1157 and PP_3365 in the GOA "
        "file, so it names two genes and is dropped rather than keyed to either",
    ]


@register_dataset
class CampaignProteomeCarruthers2025Dataset(ExperimentDataset):
    """Carruthers 2025 campaign proteome: one record per released CRISPRi culture.

    The paired feature set of :class:`IsoprenolTiterCarruthers2025Dataset`. Its 1,407
    records are the deposit's non-control cultures, which carry the SAME
    ``(construct, DBTL cycle)`` genotypes as that family's campaign cultures, so a
    proteome-conditioned baseline on the target dataset joins the two on the genotype
    and the replicate label. It reads the Dryad deposit of issue #739, not the Source
    Data: the Source Data's only abundance matrix is the 19-sample off-target panel that
    :class:`ProteomeCarruthers2025Dataset` serves, which is a different experiment on a
    different background and a different scale.
    """

    organism = Organism.pputida

    REFERENCE_STRAIN: ClassVar[Literal["KT2440"]] = "KT2440"
    #: 1,842 of 2,187 released accessions (0.8422) reach exactly one KT2440 locus
    #: through the GOA proteome crosswalk, measured 2026-10-09. The 345 that do not are
    #: the heterologous, marker and contaminant proteins the DIA-NN search database was
    #: built to include plus the host proteins UniProt-GOA carries no locus tag for;
    #: every one is listed in ``preprocess/dropped_accessions.csv``.
    MIN_RESOLVED_FRACTION: ClassVar[float] = CAMPAIGN_MIN_RESOLVED_FRACTION

    def __init__(
        self,
        root: str = "data/torchcell/campaign_proteome_carruthers2025",
        io_workers: int = 0,
        pputida_genome: PPutidaKT2440Genome | None = None,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; the KT2440 genome resolves accessions and guide-target tags."""
        self.pputida_genome = pputida_genome
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProteinAbundanceExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProteinAbundanceExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The Dryad matrix, its metadata, the README, and the Source Data workbook.

        The Source Data is here because two of this build's cross-source assertions
        read it: the titer column of the Dryad matrix is checked against ``Figure 4b``
        and the accession crosswalk against ``Supplementary Figure 13abc``.
        Supplementary Data 3 and 4 give each culture's dCas9 vector.
        """
        return [
            DRYAD_TOP3_FILENAME,
            DRYAD_METADATA_FILENAME,
            DRYAD_README_FILENAME,
            SOURCE_DATA_FILENAME,
            PLASMIDS_FILENAME,
            ARRAYS_FILENAME,
        ]

    def download(self) -> None:
        """Link the Dryad deposit and the Source Data into ``raw/`` after pin checks."""
        _link_mirror_files(
            self.raw_dir,
            (
                (DRYAD_TOP3_REL, DRYAD_TOP3_FILENAME, DRYAD_TOP3_SHA256),
                (DRYAD_METADATA_REL, DRYAD_METADATA_FILENAME, DRYAD_METADATA_SHA256),
                (DRYAD_README_REL, DRYAD_README_FILENAME, DRYAD_README_SHA256),
                (SOURCE_DATA_REL, SOURCE_DATA_FILENAME, SOURCE_DATA_SHA256),
                (PLASMIDS_REL, PLASMIDS_FILENAME, PLASMIDS_SHA256),
                (ARRAYS_REL, ARRAYS_FILENAME, ARRAYS_SHA256),
            ),
        )
        log.info(
            "Carruthers 2025 campaign proteome linked into %s from the manual Dryad "
            "deposit",
            self.raw_dir,
        )

    def _genome(self) -> PPutidaKT2440Genome:
        """The injected KT2440 genome, or one opened from the genomes tier."""
        if self.pputida_genome is None:
            self.pputida_genome = bacterial_genome("pputida", self.REFERENCE_STRAIN)
        return self.pputida_genome

    @post_process
    def process(self) -> None:
        """Build one record per CRISPRi strain-cycle, referenced to its cycle's control."""
        verify_raw_files(
            self.raw_dir,
            {
                DRYAD_TOP3_FILENAME: DRYAD_TOP3_SHA256,
                DRYAD_METADATA_FILENAME: DRYAD_METADATA_SHA256,
                DRYAD_README_FILENAME: DRYAD_README_SHA256,
                SOURCE_DATA_FILENAME: SOURCE_DATA_SHA256,
                PLASMIDS_FILENAME: PLASMIDS_SHA256,
                ARRAYS_FILENAME: ARRAYS_SHA256,
            },
        )
        vectors = dcas9_vectors_by_cycle(
            read_array_rows(osp.join(self.raw_dir, ARRAYS_FILENAME)),
            read_plasmid_rows(osp.join(self.raw_dir, PLASMIDS_FILENAME)),
        )
        source_path = osp.join(self.raw_dir, SOURCE_DATA_FILENAME)
        proteome = read_campaign_proteome(osp.join(self.raw_dir, DRYAD_TOP3_FILENAME))
        metadata = read_campaign_metadata(
            osp.join(self.raw_dir, DRYAD_METADATA_FILENAME)
        )
        genome = self._genome()

        proofs: list[str] = [
            assert_campaign_rows_are_percentages(proteome),
            assert_campaign_titers_match_source_data(
                proteome, read_titer_rows(source_path)
            ),
        ]
        proofs.extend(assert_campaign_metadata(metadata, proteome))

        crosswalk = uniprot_locus_crosswalk(genome)
        resolution = resolve_uniprot_accessions(
            crosswalk, proteome.accessions, label=self.name
        )
        resolution.require_resolved(self.MIN_RESOLVED_FRACTION)
        if resolution.collisions:
            raise RuntimeError(
                f"{self.name}: {resolution.collisions} name one locus from several "
                "accessions, so a stored abundance would be two proteins'"
            )
        panel_rows = read_proteome_rows(source_path)
        panel_keys = sorted({row.protein for row in panel_rows})
        panel_stored, panel_report = reconcile_locus_tags(
            genome, pd.Series(panel_keys), label=f"{self.name}-panel-oracle"
        )
        panel_outside = set(panel_report.outside_namespace)
        panel_locus_of = {
            key: stored
            for key, stored in zip(panel_keys, panel_stored, strict=True)
            if key not in panel_outside
        }
        proofs.extend(
            assert_campaign_accession_crosswalk(
                proteome, resolution, panel_rows, panel_locus_of
            )
        )
        locus_of = dict(resolution.resolved)

        by_strain: dict[tuple[str, int], list[int]] = defaultdict(list)
        controls: dict[int, list[int]] = defaultdict(list)
        for row_index, culture in enumerate(proteome.cultures):
            if culture.is_control:
                controls[culture.cycle].append(row_index)
            else:
                by_strain[(culture.construct_name, culture.cycle)].append(row_index)
        if len(by_strain) != EXPECTED_CAMPAIGN_STRAIN_CYCLES:
            raise RuntimeError(
                f"the deposit groups into {len(by_strain)} strain-cycles; the titer "
                f"family releases {EXPECTED_CAMPAIGN_STRAIN_CYCLES}"
            )
        non_control_cultures = sum(len(group) for group in by_strain.values())
        if non_control_cultures != EXPECTED_CAMPAIGN_PROTEOME_RECORDS:
            raise RuntimeError(
                f"the deposit releases {non_control_cultures} non-control cultures; the "
                f"pinned matrix holds {EXPECTED_CAMPAIGN_PROTEOME_RECORDS}"
            )
        control_cultures = sum(len(group) for group in controls.values())
        if control_cultures != EXPECTED_CAMPAIGN_CONTROL_CULTURES:
            raise RuntimeError(
                f"the deposit releases {control_cultures} control cultures; the pinned "
                f"matrix holds {EXPECTED_CAMPAIGN_CONTROL_CULTURES}"
            )
        if len(controls) != EXPECTED_CAMPAIGN_REFERENCES:
            raise RuntimeError(
                f"the deposit carries controls for {sorted(controls)}; the campaign ran "
                f"{EXPECTED_CAMPAIGN_REFERENCES} cycles"
            )

        tags = sorted(
            {tag for name, _ in by_strain for tag in parse_construct(name)[0]}
        )
        stored, report = reconcile_locus_tags(genome, pd.Series(tags), label=self.name)
        if report.outside_namespace:
            raise RuntimeError(
                f"{self.name}: guide targets outside {KT2440_NAMESPACE}: "
                f"{report.outside_namespace}"
            )
        stored_by_tag = dict(zip(tags, stored, strict=True))
        common = _standard_names(genome, stored_by_tag.values())

        reference_genome = chassis_reference(genome)
        environment = production_environment()
        pathway = pathway_perturbations()
        pub = publication()
        # The per-cycle control profile, from which each record's reference is PROJECTED
        # onto that record's own key set. The projection is not a choice: a record's key
        # set is the proteins ITS OWN CULTURE detected, and the shared protein gate
        # requires experiment and reference to be key-matched so that a per-protein
        # ratio against the control is defined everywhere. A per-culture key set is a
        # subset of its strain-cycle's union, and every strain-cycle union was measured
        # (2026-10-09) to be a subset of its cycle's control key set, so the projection
        # discards nothing and invents nothing; a key the control lacks still stops the
        # build.
        controls_profile: dict[int, CampaignAggregate] = {}
        reference_rows: list[dict[str, Any]] = []
        for cycle, row_indices in sorted(controls.items()):
            aggregate = aggregate_campaign_profile(
                proteome, row_indices, locus_of, label=f"DBTL{cycle} control"
            )
            controls_profile[cycle] = aggregate
            reference_rows.append(
                {
                    "cycle": cycle,
                    "control_cultures": aggregate.cultures,
                    "n_proteins": len(aggregate.abundance),
                }
            )

        def cycle_reference(
            cycle: int, keys: Collection[str]
        ) -> ProteinAbundanceExperimentReference:
            """The cycle's control profile over exactly ``keys``."""
            control = controls_profile[cycle]
            absent = sorted(set(keys) - set(control.abundance))
            if absent:
                raise RuntimeError(
                    f"DBTL{cycle}'s control measures none of {absent[:10]}, which a "
                    "record of that cycle does; the control cannot reference it"
                )
            return ProteinAbundanceExperimentReference(
                dataset_name=self.name,
                genome_reference=reference_genome,
                environment_reference=environment.model_copy(),
                phenotype_reference=ProteinAbundancePhenotype(
                    protein_abundance={k: control.abundance[k] for k in keys},
                    protein_abundance_se={k: control.se[k] for k in keys},
                    n_replicates={k: control.n_replicates[k] for k in keys},
                    measurement_type=str(CAMPAIGN_TOP3.value),
                    replicate_id=None,
                ),
            )

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        strain_rows: list[dict[str, Any]] = []
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for (construct, cycle), row_indices in tqdm(
                sorted(by_strain.items()), desc="carruthers2025-campaign-proteome"
            ):
                tag_list, extras = parse_construct(construct)
                vector = vectors.get(cycle)
                genotype = Genotype(
                    perturbations=[
                        *pathway,
                        *(
                            crispri_perturbation(
                                stored_by_tag[tag], common[stored_by_tag[tag]], vector
                            )
                            for tag in tag_list
                        ),
                    ]
                )
                for row_index in sorted(
                    row_indices, key=lambda index: proteome.cultures[index].replicate
                ):
                    culture = proteome.cultures[row_index]
                    levels = {
                        locus: cell
                        for accession, locus in locus_of.items()
                        if (cell := proteome.cells.get((row_index, accession)))
                        is not None
                    }
                    if not levels:
                        raise RuntimeError(
                            f"{culture.construct_name}-R{culture.replicate} "
                            f"(DBTL{culture.cycle}): every stored protein is blank in "
                            "this culture"
                        )
                    experiment = ProteinAbundanceExperiment(
                        dataset_name=self.name,
                        genotype=genotype,
                        environment=environment,
                        phenotype=ProteinAbundancePhenotype(
                            protein_abundance=levels,
                            protein_abundance_se=None,
                            n_replicates=dict.fromkeys(levels, 1),
                            measurement_type=str(CAMPAIGN_TOP3.value),
                            replicate_id=(
                                f"{culture.construct_name}-R{culture.replicate}"
                            ),
                            provenance_gaps=[
                                ProvenanceGap(
                                    field="protein_abundance_se",
                                    reason=ProvenanceGapReason.not_applicable_single_measurement,
                                    note=_SINGLE_CULTURE_CAMPAIGN_SE_NOTE,
                                )
                            ],
                        ),
                    )
                    txn.put(
                        f"{idx}".encode(),
                        self._intern_record(
                            experiment,
                            cycle_reference(cycle, sorted(levels)),
                            pub,
                            itxn,
                        ),
                    )
                    strain_rows.append(
                        {
                            "construct": construct,
                            "cycle": cycle,
                            "replicate_id": (
                                f"{culture.construct_name}-R{culture.replicate}"
                            ),
                            "n_cultures_in_group": len(row_indices),
                            "n_targets": len(tag_list),
                            "non_targeting_tokens": ";".join(extras),
                            "n_proteins": len(levels),
                            "dcas9_vector_name": (
                                "" if vector is None else vector.name
                            ),
                            "dcas9_vector_accession": (
                                "" if vector is None else vector.accession
                            ),
                            "dcas9_vector_released_accession": (
                                "" if vector is None else vector.released_accession
                            ),
                        }
                    )
                    idx += 1
        env.close()
        interned_env.close()

        pd.DataFrame(strain_rows).to_csv(
            osp.join(self.preprocess_dir, "strain_cycles.csv"), index=False
        )
        pd.DataFrame(reference_rows).to_csv(
            osp.join(self.preprocess_dir, "cycle_references.csv"), index=False
        )
        pd.DataFrame(
            [
                {"accession": accession, "reason": reason, "detail": detail}
                for accession, reason, detail in (
                    *(
                        (accession, "accession_names_several_loci", ";".join(loci))
                        for accession, loci in sorted(resolution.multi_locus.items())
                    ),
                    *(
                        (accession, "no_locus_tag_in_the_goa_proteome_file", "")
                        for accession in resolution.unmapped
                    ),
                )
            ]
        ).to_csv(osp.join(self.preprocess_dir, "dropped_accessions.csv"), index=False)
        Path(osp.join(self.preprocess_dir, "campaign_proofs.json")).write_text(
            json.dumps(proofs, indent=2)
        )
        key_sizes = Counter(row["n_proteins"] for row in strain_rows)
        _write_accounting(
            BuildAccounting(
                dataset=self.name,
                source_rows=len(proteome.cultures),
                control_rows=sum(len(group) for group in controls.values()),
                candidate_records=non_control_cultures,
                kept_records=idx,
                dropped_records=0,
                rules=[
                    DropRule(
                        rule="accession_has_no_locus_tag_in_the_goa_proteome_file",
                        scope="protein_accession",
                        description=(
                            "the deposited matrix is keyed by UniProt accession "
                            f"({CAMPAIGN_ACCESSION_KEYS.quote}) and the only mirrored "
                            "statement of accession -> locus tag is the assembly set's "
                            f"GOA proteome file {crosswalk.member} (sha256 "
                            f"{crosswalk.sha256}), which carries no locus tag for these "
                            "accessions. They are the heterologous pathway proteins, "
                            "the dCas9 effector, resistance markers and proteomic "
                            "contaminants the DIA-NN search database was built to "
                            f"include ({_Q_DIANN_DB}), plus host proteins UniProt-GOA "
                            "files no locus tag for; none has a gene node to key an "
                            "abundance to"
                        ),
                        n_records=0,
                        items=list(resolution.unmapped),
                    ),
                    DropRule(
                        rule="accession_names_several_loci",
                        scope="protein_accession",
                        description=(
                            "the GOA file gives the accession more than one locus tag, "
                            "so one abundance column stands for two genes and cannot be "
                            "attributed to either"
                        ),
                        n_records=0,
                        items=sorted(resolution.multi_locus),
                    ),
                ],
                reconciliation=report,
                notes=[
                    "ONE RECORD PER RELEASED CULTURE: the record unit is the culture of "
                    f"the deposited matrix, not the strain-cycle. {non_control_cultures} "
                    f"non-control cultures over {len(by_strain)} (construct, DBTL cycle) "
                    "strain-cycles, each storing its own culture's released "
                    "percent-of-proteome with n_replicates = 1 per key and no SE; the "
                    "per-strain-cycle mean and SE are a modeling-time derivation. "
                    f"Before 2026-11-17 this store held {len(by_strain)} strain-cycle "
                    f"means over the same {non_control_cultures} cultures",
                    "every one of the titer family's campaign cultures gains a paired "
                    f"feature row where the deposit has one: the deposit's "
                    f"{len(proteome.cultures)} cultures are "
                    f"{non_control_cultures} non-control plus {control_cultures} control "
                    f"cultures, over all {EXPECTED_CAMPAIGN_REFERENCES} cycles",
                    "the nine Source Data cultures with no proteome row are R4-R6 of "
                    "PP_0814_PP_4192, PP_0814_PP_4862 and PP_2137_PP_4189 in DBTL1; "
                    "all three strain-cycles still have records, from their R1-R3",
                    "each culture's CrisprConstruct carries the dCas9 VECTOR its array "
                    "was built in, from Supplementary Table 4's own Vector cell joined "
                    "on the DBTL cycle ("
                    + ", ".join(
                        f"DBTL{cycle} {vector.name} ({vector.accession})"
                        for cycle, vector in sorted(vectors.items())
                    )
                    + f"); '{_Q_VECTOR_REPAIR}' The DBTL0 cultures carry none, because "
                    "that table does not cover DBTL0 and no other released cell states "
                    "a vector for them. pIY989's accession is the one released cell "
                    "this store corrects, from Supplementary Table 3's JBx_249165 to "
                    "JBx_249567; both are in preprocess/strain_cycles.csv and the "
                    "account is in DCAS9_VECTOR_ACCESSION_DISAGREEMENT. "
                    "The per-record counts are in "
                    "preprocess/strain_cycles.csv. The same join runs in the titer "
                    "family, so one strain-cycle is the same genotype in both stores",
                    f"{len(locus_of)} of {len(proteome.accessions)} accessions are "
                    f"stored ({len(locus_of) / len(proteome.accessions):.4f}); "
                    f"{len(resolution.unmapped)} carry no locus tag in "
                    f"{crosswalk.member} and {len(resolution.multi_locus)} carry "
                    "several",
                    "a record's key set is the proteins ITS OWN CULTURE detected, so "
                    "the sets differ by culture: "
                    f"{min(key_sizes)} to {max(key_sizes)} proteins, median "
                    f"{int(statistics.median([row['n_proteins'] for row in strain_rows]))}. "
                    f"{CAMPAIGN_BLANK_IS_ABSENT.note}",
                    f"the {control_cultures} control cultures are the per-cycle "
                    f"phenotype_reference and not records, as in the titer family: "
                    f"{CONTROL_N.note}; {CONTROL_AS_RECORD}. Each record's reference is "
                    "its cycle's control profile PROJECTED onto that record's own key "
                    "set, which the shared protein gate requires and which discards "
                    "nothing: a per-culture key set is a subset of its strain-cycle's "
                    "union, and every union is a subset of its cycle control's "
                    "(0 of 658,405 strain-cycle keys lost, measured 2026-10-09)",
                    f"{proteome.blank_cells} of "
                    f"{len(proteome.cultures) * len(proteome.accessions)} released cells "
                    f"are blank and {proteome.zero_cells} are a released 0; the blank "
                    "is absent by the README's own rule and the 0 is kept verbatim",
                    *proofs,
                ],
            ),
            self.preprocess_dir,
        )
        log.info(
            "Carruthers2025 campaign proteome: %d records = %d released cultures over "
            "%d (construct, cycle) strain-cycles, %d accessions stored as %d loci, "
            "referenced to the %d per-cycle controls (%d control cultures)",
            idx,
            non_control_cultures,
            len(by_strain),
            len(proteome.accessions),
            len(locus_of),
            len(controls_profile),
            control_cultures,
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# Family 3: the released differential proteomics (per-protein log2 fold change)
# --------------------------------------------------------------------------- #
@register_dataset
class ProteomeFoldChangeCarruthers2025Dataset(ExperimentDataset):
    """Carruthers 2025 per-protein log2 fold changes of the CRISPRi and KO contrasts.

    The RELATIVE sibling of :class:`ProteomeCarruthers2025Dataset`: that class stores an
    absolute Top3 level per strain, this one stores the ratio of a strain's proteome to
    a control's, which is a different measurement and so a different experiment class.
    One record per released contrast COLUMN:

    - ``Figure 5b`` (14 records): one single-guide CRISPRi strain per column, against
      the non-target control strain. Both the scale and the denominator are sourced.
    - ``Figure 6b`` (2 records): the two KO-plus-target-sgRNA strains the Fig. 6 caption
      names, against the same KO carrying a non-targeting sgRNA. The sheet releases ten
      columns; the other eight have no sourced denominator and are ledgered unbuilt,
      with the measurement that refused each one, in
      :data:`KO_FOLD_CHANGE_UNSOURCED_REASONS`.

    ``Supplementary Figure 10`` is refused entirely and its measurement recorded: see
    :data:`BEST_ARRAY_HEATMAP_REFUSAL`.

    THE REFERENCE IS NOT A MEASUREMENT. A fold change's denominator is the neutral value
    of its scale by definition, so each record's ``phenotype_reference`` is
    ``ProteinFoldChangePhenotype.neutral_reference()`` over the record's own keys, and
    experiment over reference reproduces the released number exactly. Nothing is
    imputed, and no absolute control level is invented.
    """

    organism = Organism.pputida

    REFERENCE_STRAIN: ClassVar[Literal["KT2440"]] = "KT2440"
    #: Measured on the pinned workbook over the UNION of both sheets' row keys: 1,395 of
    #: 1,414 (0.9866) resolve to a locus of this assembly. Per sheet it is 1,284 of
    #: 1,290 (Figure 5b) and 358 of 372 (Figure 6b). The 19 that do not are heterologous
    #: and contaminant keys (``EF_1364``, ``MM_1762``, ``SPy_1046``, ``YNR043W``,
    #: ``b4055 JW4015``, ``Q9FD70``, twelve ``A0A140F*`` UniProt accessions) plus the
    #: one two-tag key ``PP_1157 PP_3365``; the threshold sits just below the measured
    #: fraction, so a real drop means the keying changed.
    MIN_RESOLVED_FRACTION: ClassVar[float] = 0.98

    def __init__(
        self,
        root: str = "data/torchcell/proteome_fold_change_carruthers2025",
        io_workers: int = 0,
        pputida_genome: PPutidaKT2440Genome | None = None,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; the KT2440 genome resolves protein keys and chassis symbols."""
        self.pputida_genome = pputida_genome
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProteinFoldChangeExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProteinFoldChangeExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The Source Data workbook, which holds both released contrast sheets."""
        return [SOURCE_DATA_FILENAME]

    def download(self) -> None:
        """Link the Source Data workbook into ``raw/`` after verifying its pin."""
        _link_mirror_files(
            self.raw_dir, ((SOURCE_DATA_REL, SOURCE_DATA_FILENAME, SOURCE_DATA_SHA256),)
        )
        log.info("Carruthers 2025 fold-change artifact linked into %s", self.raw_dir)

    def _genome(self) -> PPutidaKT2440Genome:
        """The injected KT2440 genome, or one opened from the genomes tier."""
        if self.pputida_genome is None:
            self.pputida_genome = bacterial_genome("pputida", self.REFERENCE_STRAIN)
        return self.pputida_genome

    @staticmethod
    def _phenotype(
        cells: Sequence[FoldChangeRow],
        stored_by_key: Mapping[str, str],
        dropped: Collection[str],
        *,
        reference_basis: str,
    ) -> ProteinFoldChangePhenotype:
        """One contrast column's fold changes, p-values and replicate counts.

        A key the reconciliation could not place as a locus of the pinned assembly is
        dropped from the map and ledgered; there is no gene node to key its ratio to.
        """
        fold_change: dict[str, float] = {}
        p_values: dict[str, float] = {}
        n_replicates: dict[str, int] = {}
        replicates = int(FOLD_CHANGE_N_REPLICATES.value)
        for cell in cells:
            if cell.protein in dropped:
                continue
            tag = stored_by_key[cell.protein]
            if tag in fold_change:
                raise RuntimeError(
                    f"{cell.sheet}/{cell.contrast}: two released keys reconcile to "
                    f"{tag}, so one locus would carry two fold changes"
                )
            fold_change[tag] = cell.log2_fold_change
            p_values[tag] = p_value_from_neg_log10(cell.neg_log10_p_value)
            n_replicates[tag] = replicates
        if not fold_change:
            raise RuntimeError("a contrast with no resolved protein key")
        return ProteinFoldChangePhenotype(
            protein_fold_change=fold_change,
            fold_change_scale=FoldChangeScale(FOLD_CHANGE_SCALE.value),
            reference_basis=reference_basis,
            protein_fold_change_p_value=p_values,
            n_replicates=n_replicates,
            measurement_type=str(FOLD_CHANGE_TEST.value),
        )

    @staticmethod
    def _reference_phenotype(
        phenotype: ProteinFoldChangePhenotype,
    ) -> ProteinFoldChangePhenotype:
        """The denominator: the neutral value of this record's scale, per stored key."""
        neutral = phenotype.neutral_reference()
        return ProteinFoldChangePhenotype(
            protein_fold_change=neutral,
            fold_change_scale=phenotype.fold_change_scale,
            reference_basis=phenotype.reference_basis,
            n_replicates=dict(phenotype.n_replicates),
            measurement_type=phenotype.measurement_type,
        )

    @post_process
    def process(self) -> None:
        """Build one fold-change record per sourced contrast column; write LMDB."""
        verify_raw_files(self.raw_dir, {SOURCE_DATA_FILENAME: SOURCE_DATA_SHA256})
        path = osp.join(self.raw_dir, SOURCE_DATA_FILENAME)
        genome = self._genome()

        single_rows = read_fold_change_rows(path, SHEET_FOLD_CHANGE)
        ko_rows = read_fold_change_rows(path, SHEET_KO_FOLD_CHANGE)
        proofs = [
            assert_fold_change_pointer(path),
            *assert_fold_change_contrasts_are_released_strains(path),
            *assert_best_array_heatmap_refusal(path),
        ]

        keys = sorted({row.protein for row in (*single_rows, *ko_rows)})
        stored, report = reconcile_locus_tags(genome, pd.Series(keys), label=self.name)
        report.require_resolved(self.MIN_RESOLVED_FRACTION)
        stored_by_key = dict(zip(keys, stored, strict=True))
        dropped_keys = sorted(set(report.outside_namespace))
        kept_keys = [key for key in keys if key not in set(dropped_keys)]
        if not kept_keys:
            raise RuntimeError(f"{self.name}: every protein key was dropped")

        by_contrast: dict[tuple[str, str], list[FoldChangeRow]] = defaultdict(list)
        for row in (*single_rows, *ko_rows):
            by_contrast[(row.sheet, row.contrast)].append(row)

        single_contrasts = fold_change_contrasts(path, SHEET_FOLD_CHANGE)
        if len(single_contrasts) != EXPECTED_FOLD_CHANGE_RECORDS_FIG5B:
            raise RuntimeError(
                f"{SHEET_FOLD_CHANGE} releases {len(single_contrasts)} contrast "
                f"columns, not {EXPECTED_FOLD_CHANGE_RECORDS_FIG5B}"
            )
        ko_contrasts = fold_change_contrasts(path, SHEET_KO_FOLD_CHANGE)
        unsourced = [
            contrast
            for contrast in ko_contrasts
            if contrast not in KO_FOLD_CHANGE_CONTRASTS
        ]
        if set(unsourced) != set(KO_FOLD_CHANGE_UNSOURCED_REASONS):
            raise RuntimeError(
                f"{SHEET_KO_FOLD_CHANGE} releases unsourced columns {sorted(unsourced)}; "
                f"the ledger covers {sorted(KO_FOLD_CHANGE_UNSOURCED_REASONS)}. A new "
                "column needs its own sourced contrast or its own ledgered refusal"
            )
        missing = [
            contrast
            for contrast in KO_FOLD_CHANGE_CONTRASTS
            if contrast not in ko_contrasts
        ]
        if missing:
            raise RuntimeError(
                f"{SHEET_KO_FOLD_CHANGE} no longer releases {missing}, which the Fig. 6 "
                f"caption names ('{_Q_FIG6B}')"
            )

        reference_genome = chassis_reference(genome)
        environment = production_environment()
        pathway = pathway_perturbations()
        common = _standard_names(genome, [*single_contrasts, *KO_FOLD_CHANGE_CONTRASTS])
        pub = publication()

        # No effector_vector_name on either contrast family: Figure 5b's columns are
        # named by target and carry no DBTL cycle, and Supplementary Table 4's Vector
        # cells are keyed by (array, cycle), so nothing released joins a contrast to a
        # vector. The absence is the typed one of dcas9_vector_gap().
        plan: list[tuple[str, str, str, Genotype]] = []
        for contrast in single_contrasts:
            name = common.get(contrast, contrast)
            plan.append(
                (
                    SHEET_FOLD_CHANGE,
                    contrast,
                    str(FOLD_CHANGE_REFERENCE_BASIS.value),
                    Genotype(
                        perturbations=[*pathway, crispri_perturbation(contrast, name)]
                    ),
                )
            )
        for contrast in KO_FOLD_CHANGE_CONTRASTS:
            name = common.get(contrast, contrast)
            plan.append(
                (
                    SHEET_KO_FOLD_CHANGE,
                    contrast,
                    str(KO_FOLD_CHANGE_REFERENCE_BASIS.value),
                    Genotype(
                        perturbations=[
                            *pathway,
                            deletion_perturbation(contrast, name),
                            crispri_perturbation(contrast, name),
                        ]
                    ),
                )
            )
        if len(plan) != EXPECTED_FOLD_CHANGE_RECORDS:
            raise RuntimeError(
                f"{len(plan)} contrasts planned, not {EXPECTED_FOLD_CHANGE_RECORDS}"
            )

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        contrast_rows: list[dict[str, Any]] = []
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for sheet, contrast, basis, genotype in tqdm(
                plan, desc="carruthers2025-fold-change"
            ):
                phenotype = self._phenotype(
                    by_contrast[(sheet, contrast)],
                    stored_by_key,
                    dropped_keys,
                    reference_basis=basis,
                )
                experiment = ProteinFoldChangeExperiment(
                    dataset_name=self.name,
                    genotype=genotype,
                    environment=environment,
                    phenotype=phenotype,
                )
                reference = ProteinFoldChangeExperimentReference(
                    dataset_name=self.name,
                    genome_reference=reference_genome,
                    environment_reference=environment.model_copy(),
                    phenotype_reference=self._reference_phenotype(phenotype),
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, reference, pub, itxn),
                )
                contrast_rows.append(
                    {
                        "sheet": sheet,
                        "contrast": contrast,
                        "reference_basis": basis,
                        "n_proteins": len(phenotype.protein_fold_change),
                        "n_released": len(by_contrast[(sheet, contrast)]),
                    }
                )
                idx += 1
        env.close()
        interned_env.close()

        pd.DataFrame(contrast_rows).to_csv(
            osp.join(self.preprocess_dir, "contrasts.csv"), index=False
        )
        Path(osp.join(self.preprocess_dir, "fold_change_proofs.json")).write_text(
            json.dumps(proofs, indent=2)
        )
        pd.DataFrame(
            [
                {"protein_key": key, "reason": "not_a_locus_of_the_pinned_assembly"}
                for key in dropped_keys
            ]
        ).to_csv(osp.join(self.preprocess_dir, "dropped_protein_keys.csv"), index=False)
        heatmap_keys, heatmap_strains, heatmap_values = read_best_array_heatmap(path)
        _write_accounting(
            BuildAccounting(
                dataset=self.name,
                source_rows=len(single_rows) + len(ko_rows),
                control_rows=0,
                candidate_records=len(single_contrasts)
                + len(ko_contrasts)
                + len(heatmap_strains),
                kept_records=idx,
                dropped_records=len(unsourced) + len(heatmap_strains),
                rules=[
                    DropRule(
                        rule="protein_key_is_not_a_locus_of_the_pinned_assembly",
                        scope="protein_key",
                        description=(
                            "the key is a heterologous, contaminant or multi-tag "
                            f"identifier, no locus of {KT2440_ASSEMBLY_SET}, so it has "
                            "no gene node to key a fold change to"
                        ),
                        n_records=0,
                        items=dropped_keys,
                    ),
                    DropRule(
                        rule="ko_fold_change_contrast_has_no_sourced_denominator",
                        scope="strain",
                        description=(
                            f"{SHEET_KO_FOLD_CHANGE} releases ten contrast columns and "
                            f"the Fig. 6 caption names two ('{_Q_FIG6B}'). The other "
                            "eight are refused rather than given a guessed "
                            "denominator; the per-column measurement is in "
                            "KO_FOLD_CHANGE_UNSOURCED_REASONS and is listed here as "
                            "'<column>: <measurement>'"
                        ),
                        n_records=len(unsourced),
                        items=[
                            f"{contrast}: {KO_FOLD_CHANGE_UNSOURCED_REASONS[contrast]}"
                            for contrast in unsourced
                        ],
                    ),
                    DropRule(
                        rule="best_array_heatmap_states_no_scale",
                        scope="strain",
                        description=str(BEST_ARRAY_HEATMAP_REFUSAL.note),
                        n_records=len(heatmap_strains),
                        items=list(heatmap_strains),
                    ),
                ],
                reconciliation=report,
                notes=[
                    f"{len(single_contrasts)} {SHEET_FOLD_CHANGE} records + "
                    f"{len(KO_FOLD_CHANGE_CONTRASTS)} {SHEET_KO_FOLD_CHANGE} records; "
                    f"{len(dropped_keys)} of {len(keys)} protein KEYS are dropped, "
                    f"leaving {len(kept_keys)} across the two sheets",
                    f"the maps are RAGGED by release: {SHEET_FOLD_CHANGE} carries "
                    f"{len(single_rows)} fold changes over {len(single_contrasts)} "
                    f"columns and {SHEET_KO_FOLD_CHANGE} carries {len(ko_rows)} over "
                    f"{len(ko_contrasts)}, because both sheets are pre-filtered at the "
                    f"caption's p<{FOLD_CHANGE_P_VALUE_CEILING}; a protein a contrast "
                    "did not significantly change is simply not a key",
                    f"{SHEET_KO_FOLD_CHANGE} also releases "
                    "181 rows that carry a 'primary_name' with no 'Locus Name' and no "
                    "value; they are skipped, and one that ever carries a value stops "
                    "the build",
                    "the reference phenotype is neutral_reference(), 0.0 on the log2 "
                    "scale for every stored key: a fold change's denominator is its "
                    "scale's neutral value by definition, so nothing is imputed",
                    f"{SHEET_BEST_ARRAY_HEATMAP} is NOT loaded: its "
                    f"{len(heatmap_keys)} keys x {len(heatmap_strains)} strain columns "
                    f"are refused because no mirrored statement names their scale",
                    f"the released p-value column is {NEG_LOG10_P_VALUE_SUFFIX}, "
                    "unsigned -log10(p); the stored number is the probability "
                    "p = 10**-x and every conversion's round trip is asserted",
                    *proofs,
                ],
            ),
            self.preprocess_dir,
        )
        log.info(
            "Carruthers2025 fold change: %d records = %d %s contrasts + %d %s "
            "contrasts (%d of %d released %s columns refused); %d keys dropped from "
            "%d released cells",
            idx,
            len(single_contrasts),
            SHEET_FOLD_CHANGE,
            len(KO_FOLD_CHANGE_CONTRASTS),
            SHEET_KO_FOLD_CHANGE,
            len(unsourced),
            len(ko_contrasts),
            SHEET_KO_FOLD_CHANGE,
            len(dropped_keys),
            len(single_rows) + len(ko_rows),
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# L0-L4 verification of a built tree. The shared family gates do L0-L3
# (``verify_product_titer_dataset`` / ``verify_protein_dataset``); the two rules below
# are this release's own, and the two L4 rows join the built store to a DIFFERENT
# released file from the one its loader read.
#
# ``run_product_titer`` and ``run_bacterial_protein_abundance`` in
# ``torchcell.verification.runners`` call :func:`verify_build` and add the host-aware
# gene-universe containment, so these levels run from ``run_all``.
# --------------------------------------------------------------------------- #
#: Strains the paper's own "472 unique strains" count reaches by dividing its 1,416
#: non-control cultures by three; seven of the 465 ``(construct, cycle)`` strains carry
#: SIX replicates rather than three, and 465 + 7 == 472.
PAPER_STRAIN_COUNT = 472
#: Protein keys a ``SHEET_PROTEOME`` record carries: 1,501 released minus the 77
#: dropped. A ``SHEET_OVEREXPRESSION_PROTEOME`` record carries only the operon its
#: strain overexpresses, so the two panels have different, pinned key-set sizes. Each
#: released replicate of a sample carries the same key set as its siblings, because this
#: panel's sheets have no blank cell (measured: all 60 (sample, replicate) blocks carry
#: 1,503 rows), so the sizes are the per-sample ones repeated per replicate.
PROTEOME_KEYS_PER_RECORD = 1424
PROTEOME_KEY_SET_SIZES: tuple[int, ...] = (
    *(PROTEOME_KEYS_PER_RECORD,) * EXPECTED_PP0815_PROTEOME_RECORDS,
    *(
        len(operon)
        for operon in OVEREXPRESSION_OPERONS.values()
        for _ in range(len(OVEREXPRESSION_LEVELS) * int(PROTEOME_N_REPLICATES.value))
    ),
)
#: The Results text prints the KO-plus-array titers to integer mg/L, inconsistently
#: rounded (651.860 printed 651, 579.534 printed 580), so the tolerance is that unit.
KO_ARRAY_TITER_TOL = 1.0
#: Records on the Δ PP_0815 background alone: ``Figure 6a``'s Target arm (3 cultures)
#: plus every culture ``Supplementary Figure 13d`` releases for its Target and
#: off-target arms (3 + 52). All share the one deduplicated reference.
OFFTARGET_SHARED_REFERENCE_RECORDS = 3 + 3 + 52
#: Replicate-group sizes in the stored CAMPAIGN half, measured on the pinned workbook.
#: A group is one genotype (one CRISPRi target set), which is coarser than the released
#: ``(construct, DBTL cycle)`` group because the DBTL cycle is not a field of
#: ``ProductTiterPhenotype``: a construct screened in two cycles contributes both of its
#: triplicates to one group, which is why 6 is frequent and 9 occurs twice. Every size is
#: a multiple of the released triplicate, and the modal size is that triplicate.
CAMPAIGN_REPLICATE_GROUP_SIZES: dict[int, int] = {3: 332, 6: 67, 9: 2}
#: Replicate-group sizes in the stored PANEL half, measured on the pinned workbook. The
#: two groups of 2 are the off-target strains ``Supplementary Figure 13d`` releases two
#: cultures for (``PP_0378`` and ``PP_3416``, which carry no R3 row). The two groups of 6
#: are the two genotypes TWO sheets each release a triplicate of: Δ PP_0815 + the PP_0815
#: sgRNA (``Figure 6a``'s Target arm and ``Supplementary Figure 13d``'s, whose values
#: disagree and are both kept, :func:`_offtarget_groups`) and Δ PP_0812-15 + the PP_0815
#: sgRNA (``Figure 6a``'s ``PP_0812-15`` Target arm and ``Figure 6d``'s
#: ``PP_0812-15_KO with PP_0815`` line). The groups of 9 are ``PP_0977`` and ``PP_1638``,
#: each released as three independent cultures of one genotype. The two groups of 21 are
#: the two overexpression labels: one genotype each, cultured in triplicate at each of
#: the seven released inducer levels, which the records tell apart by their environment
#: and their ``<Strain>/<level>/<Replicate>`` label rather than by their genotype.
PANEL_REPLICATE_GROUP_SIZES: dict[int, int] = {2: 2, 3: 23, 6: 2, 9: 2, 21: 2}
#: ``(genotype, replicate_id)`` keys that more than one record carries, measured on the
#: pinned workbook. They are the campaign constructs screened in several DBTL cycles:
#: the release prints ``R1``..``R3`` once per cycle and ``ProductTiterPhenotype`` has no
#: field for the cycle, so those cultures are distinguished only by their values. Pinned
#: EXACTLY, so a new collision (which would be a real duplicate) fails the gate.
TITER_DUPLICATED_REPLICATE_KEYS = 189
#: Tolerance of the derived standard error against ``SD / sqrt(n)``. The loader derives
#: it in float from the two stored numbers, so the identity holds to float noise.
TITER_SE_TOL = 1e-9
#: Supplementary Data 1 prints its per-target means to two decimals in mg/L.
SI_TARGET_MEAN_TOL = 5e-3
#: Targets of Supplementary Data 1's 120-row table that join a single-guide record. All
#: of them do: the RECORD-level join reaches ``PP_1607`` and ``PP_4194``, released only
#: under the filler names ``PP_1607_NT1`` / ``PP_4194_NT2`` whose filler guide is not a
#: perturbation, which a construct-name join cannot.
SI_TARGET_OVERLAP = 120
#: A campaign record's stored percentages sum to at most this. The cells ARE percentages
#: of the proteome, so their sum cannot exceed 100 by more than the release's own
#: rounding: measured 2026-10-09, the 1,497 released per-culture rows sum to
#: 99.9096-100.0128 over all 2,187 accessions.
CAMPAIGN_PERCENT_CEILING = 100.05
#: Tolerance of that per-CULTURE row sum against 100, asserted at build time on the
#: released bytes. It is the strong form of "these numbers are percentages"; the stored
#: per-record sum is necessarily lower, because the 345 accessions with no locus tag are
#: dropped and they carry proteome mass.
CAMPAIGN_ROW_SUM_TOL = 0.1
#: Replicate-group sizes of the stored PANEL proteome, measured on the pinned workbook.
#: A group is one genotype: 3 for a genotype the release carries as one sample, 9 for
#: ``PP_0977`` and ``PP_1638``, which it carries as three independent cultures each
#: (:data:`PROTEOME_REPEATED_CULTURES`), over the 15 off-target genotypes plus the two
#: overexpression ones.
PROTEOME_REPLICATE_GROUP_SIZES: dict[int, int] = {3: 13, 9: 2, 21: 2}
#: What the dropped accessions carry, measured 2026-10-09: 17.2% of the proteome on
#: average over the 1,497 cultures, so a stored record sums to about 83%. The spread is
#: WIDE and the reason is a sample-prep artifact rather than biology: the worst culture
#: (PP_1506_PP_4120-R3, DBTL6) is 63.1% porcine trypsin (P00761), leaving 23.6%, and the
#: stored per-record sums run 28.705-92.951. So this family carries no floor: a floor
#: would be a claim about contamination, not about the unit.
CAMPAIGN_DROPPED_MASS_SHARE = 0.172


def _titer_provenance() -> Provenance:
    """Where the titer family's numbers came from."""
    return Provenance(
        source_uri=SOURCE_DATA_REL,
        citation_key=CITATION_KEY,
        sha256=SOURCE_DATA_SHA256,
        method=(
            "Source Data sheet 'Figure 4b', column 'isoprenoli titer (mg/L)' (the typo "
            "is the source's), ONE RECORD PER RELEASED CULTURE: the cell is stored "
            "verbatim as ug/mL since 1 mg/L == 1 ug/mL, with n_samples = 1 and the Line "
            "Name's own R<n> label as replicate_id; the group mean and sample SD are "
            "stated only on the per-cycle control phenotype_reference"
        ),
        page="Source Data 'Figure 4b'; Supplementary Data 1 as the cross-source oracle",
    )


def _proteome_provenance() -> Provenance:
    """Where the proteome family's numbers came from."""
    return Provenance(
        source_uri=SOURCE_DATA_REL,
        citation_key=CITATION_KEY,
        sha256=SOURCE_DATA_SHA256,
        method=(
            "Source Data sheet 'Supplementary Figure 13abc', column "
            "'Top_3pep_counts_mean' (the mean over a protein's three most intense "
            "peptides, one cell per released (sample, protein, replicate)), ONE RECORD "
            "PER RELEASED (sample, replicate) of the PP_0815 off-target panel with "
            "n_replicates = 1 per key and no SE; 77 of 1,501 protein keys dropped by a "
            "sourced rule"
        ),
        page="Source Data 'Supplementary Figure 13abc'",
    )


def _perturbation_types(record: Mapping[str, Any]) -> set[str]:
    """The ``perturbation_type`` values one record's genotype carries."""
    return {
        str(perturbation["perturbation_type"])
        for perturbation in record["experiment"]["genotype"]["perturbations"]
    }


def _is_campaign_record(record: Mapping[str, Any]) -> bool:
    """True for a ``Figure 4b`` CRISPRi strain: no deletion and no extra native copy.

    The four Source Data panels add chromosomal KO backgrounds and plasmid-borne native
    copies, and neither exists in the campaign. Every rule written against the
    campaign's own oracles -- the paper's 472, Supplementary Data 1's per-target means
    -- is scoped by this predicate, so a panel record can never be joined to an oracle
    that does not describe it.
    """
    return not ({"deletion_strain", "gene_addition"} & _perturbation_types(record))


def _l1_panel_partition(records: Sequence[dict[str, Any]]) -> LevelResult:
    """L1: the store splits into the campaign's 1,416 cultures and the panels' 109.

    This is the stored half of the partition the build proves on the released bytes:
    the campaign records carry only the pathway and CRISPRi perturbations, and every
    record that carries a deletion or an extra native copy came from one of the four
    panels. Both halves count CULTURES, because the record unit is the culture.
    """
    campaign = sum(1 for record in records if _is_campaign_record(record))
    panels = len(records) - campaign
    passed = (
        campaign == EXPECTED_CRISPRI_TITER_RECORDS
        and panels == EXPECTED_PANEL_TITER_RECORDS
    )
    return LevelResult(
        level=Level.L1,
        name="campaign_and_panel_records_partition",
        passed=passed,
        message=(
            f"{campaign} {SHEET_TITER} campaign cultures + {panels} Source Data panel "
            f"cultures = {len(records)}"
        ),
        details={
            "n_campaign": campaign,
            "n_panel": panels,
            "expected_campaign": EXPECTED_CRISPRI_TITER_RECORDS,
            "expected_panel": EXPECTED_PANEL_TITER_RECORDS,
        },
    )


def _l4_ko_array_titer_vs_results_text(
    records: Sequence[dict[str, Any]],
) -> LevelResult:
    """L4: the KO-plus-array record against the titer the Results text prints for it.

    The Results state "Combining KOs with specific sgRNAs for PP_0528 and PP_0815
    further improved titer to 4-fold that of the control (651 mg/L) and 12% more
    isoprenol than the two-sgRNA array in a strain without KOs (580 mg/L, p < 0.02)".
    The first number is the ``Figure 6d`` strain this revision adds and the second is a
    ``Figure 4b`` array already stored, so one prose sentence joins the new panel and
    the campaign at once. The text prints both to integer mg/L and is not consistent
    about rounding (651.860 printed 651, 579.534 printed 580), so the tolerance is the
    integer unit it prints in.

    The prose states a strain MEAN and the store holds its cultures, so the oracle is
    compared against the mean over the records that carry that exact deletion /
    knockdown split -- the triplicate the sentence summarizes -- rather than against a
    single record. A split that matches a number of records other than that triplicate
    raises, because the sentence names one strain.
    """
    expected = dict(KO_ARRAY_RESULT.value)
    #: The exact (deleted, knocked down) split of each strain the sentence names, so a
    #: strain with the same gene UNION but a different split can never satisfy it: the
    #: whole point of the comparison is deletion against knockdown of the same loci.
    genotypes: dict[str, tuple[frozenset[str], frozenset[str]]] = {
        "PP_0368_PP_0812-15_KO with PP_0528_PP_0815": (
            frozenset({"PP_0368", "PP_0812", "PP_0813", "PP_0814", "PP_0815"}),
            frozenset({"PP_0528", "PP_0815"}),
        ),
        "PP_0528_PP_0815": (frozenset(), frozenset({"PP_0528", "PP_0815"})),
    }
    found: dict[str, list[float]] = defaultdict(list)
    for record in records:
        experiment = record["experiment"]
        split = (
            frozenset(
                perturbation["systematic_gene_name"]
                for perturbation in experiment["genotype"]["perturbations"]
                if perturbation["perturbation_type"] == "deletion_strain"
            ),
            frozenset(
                perturbation["systematic_gene_name"]
                for perturbation in experiment["genotype"]["perturbations"]
                if perturbation["perturbation_type"] == "crispr_interference"
            ),
        )
        for label, genotype in genotypes.items():
            if split == genotype:
                found[label].append(float(experiment["phenotype"]["titer"]))
    triplicate = int(N_REPLICATES.value)
    wrong = {
        label: len(found[label])
        for label in expected
        if len(found[label]) != triplicate
    }
    if wrong:
        raise AssertionError(
            f"the Results text names {sorted(wrong)} and the store holds {wrong} "
            f"records with that exact deletion / knockdown split; each names one "
            f"strain, whose release is {triplicate} cultures"
        )
    shared = [
        (label, statistics.fmean(found[label]), float(expected[label]))
        for label in sorted(expected)
    ]
    return l4_cross_source(shared, tol=KO_ARRAY_TITER_TOL).model_copy(
        update={"name": "ko_array_titer_vs_results_text"}
    )


def _l1_strain_count_reconciles(records: Sequence[dict[str, Any]]) -> LevelResult:
    """L1: the stored campaign cultures over the triplicate are the paper's 472.

    The paper reports "472 unique strains (125 single perturbations and 347
    combinations) in triplicate", which is its 1,416 non-control cultures divided by
    three, and that arithmetic is now assertable directly: the store holds one record
    per culture, so 1,416 / 3 == 472. (Grouping those cultures by
    ``(construct, DBTL cycle)`` gives 465 rather than 472, because seven of them were
    cultured six times; the build asserts that grouping on the released bytes, where
    the cycle column is in hand.)

    Scoped to the CAMPAIGN records: the four Source Data panels are KO backgrounds and
    overexpression strains that the abstract's 472 does not count, so counting them
    here would silently break a rule about a different experiment.
    """
    campaign = [record for record in records if _is_campaign_record(record)]
    triplicate = int(N_REPLICATES.value)
    quotient, remainder = divmod(len(campaign), triplicate)
    return LevelResult(
        level=Level.L1,
        name="strain_count_reconciles_with_the_papers_472",
        passed=remainder == 0 and quotient == PAPER_STRAIN_COUNT,
        message=(
            f"{len(campaign)} campaign cultures / {triplicate} = {quotient} "
            f"remainder {remainder} (the paper's {PAPER_STRAIN_COUNT})"
        ),
        details={
            "n_campaign_records": len(campaign),
            "n_records": len(records),
            "triplicate": triplicate,
            "quotient": quotient,
            "remainder": remainder,
            "paper_strain_count": PAPER_STRAIN_COUNT,
        },
    )


def _genotype_signature(record: Mapping[str, Any]) -> tuple[str, ...]:
    """``(perturbation_type, gene)`` pairs of one record's genotype, sorted.

    The replicate GROUP key: every culture of one released group carries the identical
    genotype, and the environment of this release varies only between the shared
    protocol and the overexpression panel's gapped endpoint, which the genotype's extra
    native copies already imply.
    """
    return tuple(
        sorted(
            f"{perturbation['perturbation_type']}:{perturbation['systematic_gene_name']}"
            for perturbation in record["experiment"]["genotype"]["perturbations"]
        )
    )


def _replicate_group_sizes(records: Sequence[dict[str, Any]]) -> Counter[int]:
    """Histogram of how many records share one genotype signature."""
    groups: Counter[tuple[str, ...]] = Counter(
        _genotype_signature(record) for record in records
    )
    return Counter(groups.values())


def _l3_titer_replicate_groups(records: Sequence[dict[str, Any]]) -> LevelResult:
    """L3: every record is ONE culture, and the replicate groups are the released ones.

    Two halves of one question: is the record unit the culture, and do the cultures
    still group the way the release groups them? Every record carries ``n_samples`` 1,
    ``sample_unit`` the biological replicate, a ``replicate_id``, and no uncertainty;
    and the per-genotype group sizes are exactly
    :data:`CAMPAIGN_REPLICATE_GROUP_SIZES` and :data:`PANEL_REPLICATE_GROUP_SIZES`,
    whose entries each name a released design (the triplicate, the seven six-culture
    strain-cycles, the two two-culture off-target strains, the one genotype whose two
    triplicates the release disagrees about, the two strains released as three
    independent cultures).
    """
    phenotypes = [record["experiment"]["phenotype"] for record in records]
    singles = sum(
        1
        for phenotype in phenotypes
        if phenotype["n_samples"] == 1
        and phenotype["sample_unit"] == SampleUnit.biological_replicate.value
        and phenotype.get("replicate_id")
        and phenotype["titer_uncertainty"] is None
        and phenotype["titer_se"] is None
    )
    campaign = _replicate_group_sizes(
        [record for record in records if _is_campaign_record(record)]
    )
    panel = _replicate_group_sizes(
        [record for record in records if not _is_campaign_record(record)]
    )
    holds = (
        singles == len(records)
        and campaign == Counter(CAMPAIGN_REPLICATE_GROUP_SIZES)
        and panel == Counter(PANEL_REPLICATE_GROUP_SIZES)
    )
    return l3_convention(
        "records_are_cultures_in_the_released_replicate_groups",
        holds,
        detail=(
            f"{singles} of {len(records)} records are one labeled biological replicate "
            f"with no uncertainty; campaign group sizes "
            f"{dict(sorted(campaign.items()))} (expected "
            f"{dict(sorted(CAMPAIGN_REPLICATE_GROUP_SIZES.items()))}) and panel group "
            f"sizes {dict(sorted(panel.items()))} (expected "
            f"{dict(sorted(PANEL_REPLICATE_GROUP_SIZES.items()))}); a group is one "
            "genotype, which merges a construct's triplicates across DBTL cycles "
            "because the cycle is not a field of ProductTiterPhenotype"
        ),
    )


def _l1_titer_replicate_ids_are_distinct(
    records: Sequence[dict[str, Any]],
) -> LevelResult:
    """L1: one record per (genotype, replicate_id), with the release's own exceptions.

    The uniqueness key a per-replicate store needs, and the one place this release does
    not satisfy it is measured rather than tolerated: a construct screened in several
    DBTL cycles releases ``R1``..``R3`` once per cycle and the DBTL cycle is not a field
    of ``ProductTiterPhenotype``, so those cultures share a (genotype, replicate_id)
    key and are told apart only by their values. The count is pinned exactly in
    :data:`TITER_DUPLICATED_REPLICATE_KEYS`, so a NEW collision -- which would be a
    genuine duplicate -- fails. The panel half has none: its repeated cultures carry the
    released sample name in their label.
    """
    pairs = Counter(
        (_genotype_signature(record), record["experiment"]["phenotype"]["replicate_id"])
        for record in records
    )
    duplicated = {key: n for key, n in pairs.items() if n > 1}
    expected = TITER_DUPLICATED_REPLICATE_KEYS
    return LevelResult(
        level=Level.L1,
        name="one_record_per_genotype_and_replicate_id",
        passed=len(duplicated) == expected,
        message=(
            f"{len(pairs)} distinct (genotype, replicate_id) keys over {len(records)} "
            f"records; {len(duplicated)} carry more than one record (expected "
            f"{expected}: a construct screened in several DBTL cycles releases its "
            "R<n> labels once per cycle and the cycle is not a stored field)"
        ),
        details={
            "n_keys": len(pairs),
            "n_duplicated": len(duplicated),
            "expected_duplicated": expected,
            "worst": max(duplicated.values(), default=1),
        },
    )


def _record_vector_pairs(
    record: Mapping[str, Any],
) -> set[tuple[str | None, str | None]]:
    """The ``(vector name, accession)`` pairs this record's CRISPRi constructs carry."""
    return {
        (
            perturbation["crispr"]["effector_vector_name"],
            perturbation["crispr"]["effector_vector_accession"],
        )
        for perturbation in record["experiment"]["genotype"]["perturbations"]
        if perturbation["perturbation_type"] == "crispr_interference"
    }


def _dcas9_vector_check(
    records: Sequence[dict[str, Any]],
    *,
    data_root: str | None,
    released_cultures_per_cycle: Mapping[int, int],
    name: str,
    campaign_only: bool,
) -> LevelResult:
    """L4: every stored vector is the one Supplementary Table 4 releases for its cycle.

    Four statements in one rule, all joined to a DIFFERENT released file from the one
    the records' values came from:

    1. Every CRISPRi construct of one record carries ONE vector. A record is one
       culture, which carries one plasmid, so two vectors inside a genotype would mean
       the join ran per guide instead of per culture.
    2. Every stored ``(name, accession)`` is a pair the two supplementary tables
       release, after the ONE correction of statement 4 and no other, so neither a
       renamed cell nor a mismatched accession passes.
    3. The per-vector RECORD HISTOGRAM equals the released per-cycle culture counts
       mapped through the table's own per-cycle vector, with the DBTL0 cultures counted
       under the typed absence. This is what makes the rule a per-culture check: a build
       that gave one cycle the wrong vector moves two of these counts.
    4. THE CORRECTION IS STATED, NOT TOLERATED. pIY989's released accession is wrong and
       the store carries ``JBx_249567`` instead, so the stored pair is deliberately
       absent from Carruthers' table. The rule re-reads Supplementary Table 3 from the
       pinned workbook, pins each vector's ``released_accession`` to that row's own
       cell, and requires every stored accession to be either that released cell or the
       single pinned substitution of it
       (:data:`DCAS9_VECTOR_ACCESSION_CORRECTIONS`) -- so a store that carried some
       third accession FAILS here, and so does a store that applied the substitution to
       a second plasmid or dropped it. The substitutions actually applied are listed in
       the verdict with the released cell they superseded, so a reader sees which cell
       was corrected rather than a check that passed quietly.
    """
    root = raw_mirror_dir(data_root)
    plasmids = read_plasmid_rows(str(root / PLASMIDS_REL))
    vectors = dcas9_vectors_by_cycle(read_array_rows(str(root / ARRAYS_REL)), plasmids)
    accession_faults: list[str] = []
    for candidate in vectors.values():
        rows = [row for row in plasmids if row.name == candidate.plasmid_table_name]
        if len(rows) != 1 or rows[0].accession != candidate.released_accession:
            accession_faults.append(
                f"{candidate.plasmid_table_name}: {len(rows)} Supplementary Table 3 "
                f"rows, carrying released_accession {candidate.released_accession!r}"
            )
            continue
        permitted = DCAS9_VECTOR_ACCESSION_CORRECTIONS.get(
            (candidate.plasmid_table_name, candidate.released_accession),
            candidate.released_accession,
        )
        if candidate.accession != permitted:
            accession_faults.append(
                f"{candidate.plasmid_table_name}: stores {candidate.accession!r}, "
                f"which is neither the released {candidate.released_accession!r} nor "
                f"its one pinned correction {permitted!r}"
            )
    corrections = sorted(
        (vector.plasmid_table_name, vector.released_accession, vector.accession)
        for vector in {
            vector.plasmid_table_name: vector for vector in vectors.values()
        }.values()
        if vector.accession_was_corrected
    )
    expected_corrections = sorted(
        (plasmid_name, released, stored)
        for (plasmid_name, released), stored in (
            DCAS9_VECTOR_ACCESSION_CORRECTIONS.items()
        )
        if plasmid_name in {vector.plasmid_table_name for vector in vectors.values()}
    )
    absent: tuple[str | None, str | None] = (None, None)
    releasable = {(vector.name, vector.accession) for vector in vectors.values()} | {
        absent
    }
    released: Counter[tuple[str | None, str | None]] = Counter()
    for cycle, n_cultures in released_cultures_per_cycle.items():
        vector = vectors.get(cycle)
        key = absent if vector is None else (vector.name, vector.accession)
        released[key] += n_cultures
    stored: Counter[tuple[str | None, str | None]] = Counter()
    mixed: list[str] = []
    unreleased: list[str] = []
    panel_with_vector: list[str] = []
    for record in records:
        pairs = _record_vector_pairs(record)
        if not pairs:
            continue
        label = str(record["experiment"]["phenotype"]["replicate_id"])
        if len(pairs) != 1:
            mixed.append(label)
            continue
        pair = pairs.pop()
        if pair not in releasable:
            unreleased.append(label)
            continue
        if campaign_only and not _is_campaign_record(record):
            if pair != absent:
                panel_with_vector.append(label)
            continue
        stored[pair] += 1
    passed = (
        not mixed
        and not unreleased
        and not panel_with_vector
        and stored == released
        and not accession_faults
        and corrections == expected_corrections
    )
    correction_statement = (
        f"{len(corrections)} released accession(s) corrected on "
        f"{len(corrections)} plasmid(s), expected {len(expected_corrections)}: "
        + (
            "; ".join(
                f"{plasmid_name} released {released_accession} (superseded), stored "
                f"{stored_accession}"
                for plasmid_name, released_accession, stored_accession in corrections
            )
            or "none"
        )
        + f" -- {DCAS9_VECTOR_ACCESSION_CORRECTION_SIGNOFF}"
    )
    return LevelResult(
        level=Level.L4,
        name=name,
        passed=passed,
        message=(
            f"{sum(stored.values())} CRISPRi cultures over vectors "
            f"{ {str(key): n for key, n in sorted(stored.items(), key=str)} }; the "
            "released per-cycle Vector cells give "
            f"{ {str(key): n for key, n in sorted(released.items(), key=str)} }; "
            + correction_statement
            + (f"; {len(mixed)} records mix two vectors" if mixed else "")
            + (f"; {len(unreleased)} carry an unreleased pair" if unreleased else "")
            + (
                f"; {len(panel_with_vector)} panel records carry a vector"
                if panel_with_vector
                else ""
            )
            + (
                f"; {len(accession_faults)} vectors store an accession that is neither "
                "released nor the pinned correction"
                if accession_faults
                else ""
            )
        ),
        details={
            "per_cycle_vector": {
                str(cycle): [vector.name, vector.accession]
                for cycle, vector in sorted(vectors.items())
            },
            "per_cycle_released_accession": {
                str(cycle): vector.released_accession
                for cycle, vector in sorted(vectors.items())
            },
            "accession_corrections_applied": [list(row) for row in corrections],
            "accession_corrections_expected": [
                list(row) for row in expected_corrections
            ],
            "accession_correction_signoff": DCAS9_VECTOR_ACCESSION_CORRECTION_SIGNOFF,
            "vectors_with_an_unpinned_accession": accession_faults[:10],
            "stored": {str(key): n for key, n in sorted(stored.items(), key=str)},
            "released": {str(key): n for key, n in sorted(released.items(), key=str)},
            "records_mixing_vectors": mixed[:10],
            "records_with_unreleased_vector": unreleased[:10],
            "panel_records_with_a_vector": panel_with_vector[:10],
        },
    )


def _l4_titer_dcas9_vector_vs_released_table(
    records: Sequence[dict[str, Any]], data_root: str | None
) -> LevelResult:
    """L4: the titer store's vectors against Supplementary Table 4, culture by culture."""
    rows = read_titer_rows(str(raw_mirror_dir(data_root) / SOURCE_DATA_REL))
    per_cycle: Counter[int] = Counter(row.cycle for row in rows if not row.is_control)
    return _dcas9_vector_check(
        records,
        data_root=data_root,
        released_cultures_per_cycle=per_cycle,
        name="dcas9_vector_vs_released_array_table",
        campaign_only=True,
    )


def _l4_campaign_proteome_dcas9_vector_vs_released_table(
    records: Sequence[dict[str, Any]], data_root: str | None
) -> LevelResult:
    """L4: the campaign proteome's vectors against Supplementary Table 4, per culture."""
    proteome = read_campaign_proteome(str(raw_mirror_dir(data_root) / DRYAD_TOP3_REL))
    per_cycle: Counter[int] = Counter(
        culture.cycle for culture in proteome.cultures if not culture.is_control
    )
    return _dcas9_vector_check(
        records,
        data_root=data_root,
        released_cultures_per_cycle=per_cycle,
        name="dcas9_vector_vs_released_array_table",
        campaign_only=False,
    )


def _l1_protein_key_sets(records: Sequence[dict[str, Any]]) -> LevelResult:
    """L1: each record's protein key set is one of the panels', with the pinned count.

    The release carries TWO per-protein per-replicate matrices and they quantify
    different things: ``Supplementary Figure 13abc`` profiles 1,424 host loci for every
    one of its 19 samples, and ``Supplementary Figure 12ac`` quantifies only the operon
    a sample overexpresses, which is 2 loci for one label and 4 for the other. So the
    rule is not "one key set" but "the measured key-set sizes are exactly the panels'",
    which a record that silently lost or gained a protein still fails.
    """
    sizes = Counter(
        len(record["experiment"]["phenotype"]["protein_abundance"])
        for record in records
    )
    expected = Counter(PROTEOME_KEY_SET_SIZES)
    passed = sizes == expected
    return LevelResult(
        level=Level.L1,
        name="protein_key_set_sizes_are_the_panels",
        passed=passed,
        message=(
            f"{len(records)} records over key-set sizes {dict(sorted(sizes.items()))}"
            + ("" if passed else f"; expected {dict(sorted(expected.items()))}")
        ),
        details={
            # String keys, so the report round-trips through JSON unchanged.
            "key_set_sizes": {str(size): n for size, n in sorted(sizes.items())},
            "expected": {str(size): n for size, n in sorted(expected.items())},
        },
    )


def _l3_biological_triplicate(records: Sequence[dict[str, Any]]) -> LevelResult:
    """L3: every record is ONE replicate, and the groups are the released triplicates.

    Supplementary Fig. 13 caption, verbatim: "All strains were cultured in triplicate
    (n = 3) and error bars represent standard deviation." That is a statement about a
    GROUP, so the stored form of it is: every record carries ``n_replicates`` 1 per key,
    no SE and a ``replicate_id``, and the records of one genotype group in the sizes the
    release prints -- a triplicate per released sample, so 3 for a genotype released as
    one sample and 9 for ``PP_0977`` and ``PP_1638``, released as three independent
    cultures each (:data:`PROTEOME_REPEATED_CULTURES`).
    """
    phenotypes = [record["experiment"]["phenotype"] for record in records]
    counts = {
        int(n) for phenotype in phenotypes for n in phenotype["n_replicates"].values()
    }
    labeled = sum(
        1
        for phenotype in phenotypes
        if phenotype.get("replicate_id") and phenotype["protein_abundance_se"] is None
    )
    groups = _replicate_group_sizes(records)
    expected = Counter(PROTEOME_REPLICATE_GROUP_SIZES)
    holds = counts == {1} and labeled == len(records) and groups == expected
    return l3_convention(
        "records_are_replicates_in_the_released_triplicates",
        holds,
        detail=(
            f"stored replicate counts {sorted(counts)}, {labeled} of {len(records)} "
            f"records labeled with no SE, genotype group sizes "
            f"{dict(sorted(groups.items()))} (expected "
            f"{dict(sorted(expected.items()))}); Supplementary Fig. 13: 'All strains "
            "were cultured in triplicate (n = 3)'"
        ),
    )


def _l4_titer_vs_supplementary_data_1(
    records: Sequence[dict[str, Any]], data_root: str | None
) -> LevelResult:
    """L4: the store's single-guide titers against Supplementary Data 1's own means.

    The oracle is a DIFFERENT released file from the one the loader reads, so this
    joins the built records to an independent statement of the same measurement. Its
    means are printed to two decimals, hence the 0.005 mg/L tolerance.

    THE STORE HOLDS CULTURES AND THE ORACLE HOLDS A MEAN, so the statement asserted here
    is that the released mean IS the mean of one released GROUP of stored cultures of
    that target: the rule searches that target's stored single-guide cultures for a
    subset of a released group size (3, or the 6 of a strain cultured twice over) whose
    mean matches. For most targets there is exactly one triplicate to try; for
    ``PP_0812``, ``PP_0813``, ``PP_4678`` and ``PP_4679``, whose DBTL0 strain was
    cultured six times, the matching subset is the six, and for ``PP_0815`` and
    ``PP_1317``, screened in DBTL0 and DBTL3, the subset search is what replaces the
    DBTL cycle the store cannot carry. The
    cycle-aware equality is asserted at BUILD time, where the cycle column is in hand
    (:meth:`IsoprenolTiterCarruthers2025Dataset._assert_target_means`).

    Scoped to the CAMPAIGN records. Supplementary Data 1 reports the DBTL0 screen of
    single-guide CRISPRi strains, and three of the four panels also produce records
    with exactly one CRISPRi perturbation -- a KO background carrying the sgRNA of the
    gene it deleted. Those are a different strain with the same guide, so joining them
    to this oracle would be a false join.
    """
    from itertools import combinations

    released = read_si_target_means(str(raw_mirror_dir(data_root) / TARGETS_REL))
    triplicate = int(N_REPLICATES.value)
    by_tag: dict[str, list[float]] = {}
    for record in records:
        if not _is_campaign_record(record):
            continue
        experiment = record["experiment"]
        targets = [
            perturbation["systematic_gene_name"]
            for perturbation in experiment["genotype"]["perturbations"]
            if perturbation["perturbation_type"] == "crispr_interference"
        ]
        if len(targets) == 1:
            by_tag.setdefault(targets[0], []).append(experiment["phenotype"]["titer"])
    shared: list[tuple[str, float, float]] = []
    for tag, mean in sorted(released.items()):
        cultures = by_tag.get(tag)
        if cultures is None:
            continue
        best = min(
            (
                statistics.fmean(subset)
                for size in (triplicate, 2 * triplicate)
                if size <= len(cultures)
                for subset in combinations(cultures, size)
            ),
            key=lambda candidate: abs(candidate - mean),
        )
        shared.append((tag, best, mean))
    if len(shared) != SI_TARGET_OVERLAP:
        raise AssertionError(
            f"{len(shared)} of Supplementary Data 1's {len(released)} targets join a "
            f"single-guide record; all {SI_TARGET_OVERLAP} do on the pinned bytes"
        )
    return l4_cross_source(shared, tol=SI_TARGET_MEAN_TOL).model_copy(
        update={"name": "single_guide_titer_vs_supplementary_data_1"}
    )


def _l4_proteome_vs_released_sheet(
    records: Sequence[dict[str, Any]], data_root: str | None
) -> LevelResult:
    """L4: the store's PP_0815-target records against the released sheet, re-read.

    Every stored abundance must be the released CELL, so the join is per
    ``(replicate_id, protein)`` rather than per protein of an aggregate: a record's
    ``replicate_id`` is ``<Sample>/<Replicate>``, which names exactly one released
    column of the sheet, and a store that drifted from its source is caught cell by
    cell. All three replicates of the ``PP_0815`` target sample are checked.
    """
    rows = read_proteome_rows(str(raw_mirror_dir(data_root) / SOURCE_DATA_REL))
    genome = bacterial_genome("pputida", "KT2440", data_root)
    keys = sorted({row.protein for row in rows})
    stored_keys, _ = reconcile_locus_tags(genome, pd.Series(keys), label="l4")
    key_map = dict(zip(keys, stored_keys, strict=True))
    cells: dict[tuple[str, str], float] = {}
    for row in rows:
        if row.sample != PROTEOME_TARGET_SAMPLE:
            continue
        cells[(f"{row.sample}/{row.replicate}", key_map[row.protein])] = row.top3_signal
    targets = [
        record["experiment"]
        for record in records
        if any(
            perturbation["systematic_gene_name"] == PROTEOME_BACKGROUND_DELETION
            and perturbation["perturbation_type"] == "crispr_interference"
            for perturbation in record["experiment"]["genotype"]["perturbations"]
        )
    ]
    if len(targets) != int(PROTEOME_N_REPLICATES.value):
        raise AssertionError(
            f"{len(targets)} records carry the PP_0815 sgRNA on the "
            f"Δ{PROTEOME_BACKGROUND_DELETION} background; the sheet releases "
            f"{PROTEOME_N_REPLICATES.value} replicates of it"
        )
    shared: list[tuple[str, float, float]] = []
    for experiment in targets:
        replicate_id = str(experiment["phenotype"]["replicate_id"])
        abundance = experiment["phenotype"]["protein_abundance"]
        missing = sorted(key for key in abundance if (replicate_id, key) not in cells)
        if missing:
            raise AssertionError(
                f"{len(missing)} stored proteins of {replicate_id} are not in the "
                f"released sheet under their reconciled key: {missing[:5]}"
            )
        shared.extend(
            (f"{replicate_id}/{key}", float(value), cells[(replicate_id, key)])
            for key, value in sorted(abundance.items())
        )
    return l4_cross_source(shared, tol=0.0).model_copy(
        update={"name": "stored_target_profile_vs_released_sheet"}
    )


def _l3_panel_reference_is_stored_once(
    records: Sequence[dict[str, Any]],
) -> LevelResult:
    """L3: the Δ PP_0815 non-targeting reference is ONE object, not two copies.

    ``Figure 6a``'s ``PP_0815`` / ``Non-target`` arm and ``Supplementary Figure 13d``'s
    ``Non-Target`` arm are bit-identical, so the build shares one reference object
    between the records of both sheets. In the store that shows up as a single distinct
    reference phenotype across all of them: the three ``Figure 6a`` Δ PP_0815 Target
    cultures, the three ``Supplementary Figure 13d`` Target cultures and the 52 cultures
    of its off-target arm. Two distinct objects with the same numbers would mean the
    group was stored twice.
    """
    deltas = [
        record
        for record in records
        if {
            perturbation["systematic_gene_name"]
            for perturbation in record["experiment"]["genotype"]["perturbations"]
            if perturbation["perturbation_type"] == "deletion_strain"
        }
        == {PROTEOME_BACKGROUND_DELETION}
    ]
    distinct = {
        (
            record["reference"]["phenotype_reference"]["titer"],
            record["reference"]["phenotype_reference"]["titer_uncertainty"],
            record["reference"]["phenotype_reference"]["n_samples"],
        )
        for record in deltas
    }
    return l3_convention(
        "off_target_non_targeting_reference_is_stored_once",
        len(deltas) == OFFTARGET_SHARED_REFERENCE_RECORDS and len(distinct) == 1,
        detail=(
            f"{len(deltas)} records on the Δ{PROTEOME_BACKGROUND_DELETION} background "
            f"share {len(distinct)} distinct non-targeting reference phenotype(s); "
            f"{SHEET_KO_PANEL} and {SHEET_OFFTARGET_TITER} export that triplicate "
            "identically, so there must be exactly one"
        ),
    )


def _l4_panel_titers_vs_released_sheets(
    records: Sequence[dict[str, Any]], data_root: str | None
) -> LevelResult:
    """L4: every panel record's titer re-read from the released sheets, per CULTURE.

    The four panels are re-read from the deposited workbook and regrouped, so each
    stored value is checked against the released cell of the culture its
    ``replicate_id`` names. This is what catches a record that drifted from its source,
    including the one group the two sheets disagree on: both triplicates must still be
    present, each culture under its own record and its own label.
    """
    path = str(raw_mirror_dir(data_root) / SOURCE_DATA_REL)
    rows = read_titer_rows(path)
    controls: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        if row.is_control:
            controls[row.cycle].append(row.titer_mg_per_l)
    plan = build_panel_titer_plan(
        path,
        stored_titers={row.titer_mg_per_l for row in rows},
        control_titers=controls,
    )
    released = Counter(
        (replicate_id, round(titer, 9))
        for group in plan.records
        for replicate_id, titer in group.cultures()
    )
    stored = Counter(
        (
            str(record["experiment"]["phenotype"]["replicate_id"]),
            round(float(record["experiment"]["phenotype"]["titer"]), 9),
        )
        for record in records
        if not _is_campaign_record(record)
    )
    only_stored = stored - released
    only_released = released - stored
    passed = not only_stored and not only_released
    return LevelResult(
        level=Level.L4,
        name="panel_titers_vs_released_sheets",
        passed=passed,
        message=(
            f"{sum(stored.values())} stored panel cultures are exactly the "
            f"{sum(released.values())} (label, titer) cells the four panels release"
            if passed
            else f"{sum(only_stored.values())} stored cultures are in no released cell "
            f"and {sum(only_released.values())} released cells are in no record"
        ),
        details={
            "n_stored": sum(stored.values()),
            "n_released": sum(released.values()),
            "only_in_store": [f"{label} {titer}" for label, titer in only_stored][:5],
            "only_in_release": [f"{label} {titer}" for label, titer in only_released][
                :5
            ],
        },
    )


def _l4_campaign_titers_vs_released_sheet(
    records: Sequence[dict[str, Any]], data_root: str | None
) -> LevelResult:
    """L4: every campaign record's titer is a released ``Figure 4b`` cell.

    The per-culture form of the campaign's own oracle: the sheet is re-read and keyed by
    ``(construct, replicate label)``, which is exactly what a record carries as its
    ``replicate_id``, and the stored value must be that cell. A construct screened in
    several DBTL cycles releases one cell per cycle under that label, so the rule
    asserts that each stored value is ONE of the released cells of its label and that
    every released cell is used exactly once -- a multiset identity, which is the
    strongest statement the store supports without a field for the cycle.
    """
    rows = read_titer_rows(str(raw_mirror_dir(data_root) / SOURCE_DATA_REL))
    released = Counter(
        (f"{row.construct_name}-R{row.replicate}", round(row.titer_mg_per_l, 9))
        for row in rows
        if not row.is_control
    )
    stored = Counter(
        (
            str(record["experiment"]["phenotype"]["replicate_id"]),
            round(float(record["experiment"]["phenotype"]["titer"]), 9),
        )
        for record in records
        if _is_campaign_record(record)
    )
    only_stored = stored - released
    only_released = released - stored
    passed = not only_stored and not only_released
    return LevelResult(
        level=Level.L4,
        name="campaign_titers_vs_released_sheet",
        passed=passed,
        message=(
            f"{sum(stored.values())} stored campaign cultures are exactly the "
            f"{sum(released.values())} (line name, titer) cells {SHEET_TITER} releases"
            if passed
            else f"{sum(only_stored.values())} stored cultures are in no released cell "
            f"and {sum(only_released.values())} released cells are in no record"
        ),
        details={
            "n_stored": sum(stored.values()),
            "n_released": sum(released.values()),
            "only_in_store": [f"{label} {titer}" for label, titer in only_stored][:5],
            "only_in_release": [f"{label} {titer}" for label, titer in only_released][
                :5
            ],
        },
    )


def _l4_overexpression_proteome_vs_released_sheet(
    records: Sequence[dict[str, Any]], data_root: str | None
) -> LevelResult:
    """L4: the overexpression records' abundances re-read from the released sheet.

    Per ``(replicate_id, protein)``, so a swapped pair inside an operon is caught: the
    ``Phnw`` / ``Phnx`` crosswalk is the one place in this release where two pinned
    sources disagree about which locus a measured accession is, and this row re-runs
    that resolution from the bytes rather than trusting the store. The join is by label,
    since a record's ``replicate_id`` is ``<Sample>/<Replicate>`` and names exactly one
    released column.
    """
    path = str(raw_mirror_dir(data_root) / SOURCE_DATA_REL)
    rows = read_overexpression_proteome_rows(path)
    genome = bacterial_genome("pputida", "KT2440", data_root)
    keys = sorted({row.protein for row in read_proteome_rows(path)})
    stored_keys, _ = reconcile_locus_tags(genome, pd.Series(keys), label="l4")
    key_map = dict(zip(keys, stored_keys, strict=True))
    assert_phn_crosswalk(rows, key_map)
    pairs, _ = overexpression_proteome_samples(rows)
    expected: dict[str, dict[str, float]] = {}
    for sample in sorted(pairs):
        for replicate, levels in _overexpression_replicate_cells(
            rows, sample, key_map
        ).items():
            expected[f"{sample}/{replicate}"] = levels
    shared: list[tuple[str, float, float]] = []
    joined: set[str] = set()
    for record in records:
        phenotype = record["experiment"]["phenotype"]
        replicate_id = str(phenotype.get("replicate_id"))
        released = expected.get(replicate_id)
        if released is None:
            continue
        joined.add(replicate_id)
        if set(phenotype["protein_abundance"]) != set(released):
            raise AssertionError(
                f"{replicate_id}: the stored key set differs from the released one by "
                f"{sorted(set(phenotype['protein_abundance']) ^ set(released))}"
            )
        shared.extend(
            (f"{replicate_id}/{locus}", float(value), released[locus])
            for locus, value in sorted(phenotype["protein_abundance"].items())
        )
    if joined != set(expected):
        raise AssertionError(
            f"{len(joined)} of the {len(expected)} released uninduced "
            f"overexpression (sample, replicate) columns are in the store; missing "
            f"{sorted(set(expected) - joined)}"
        )
    return l4_cross_source(shared, tol=0.0).model_copy(
        update={"name": "overexpression_proteome_vs_released_sheet"}
    )


def _campaign_provenance() -> Provenance:
    """Where the campaign-proteome family's numbers came from."""
    return Provenance(
        source_uri=DRYAD_TOP3_REL,
        citation_key=CITATION_KEY,
        sha256=DRYAD_TOP3_SHA256,
        method=(
            f"Dryad {DRYAD_DOI} {DRYAD_VERSION} {DRYAD_TOP3_FILENAME}, retrieved by "
            f"hand ({DRYAD_MANUAL_RECIPE}); the per-culture percent-of-proteome cells "
            "grouped by (construct, DBTL cycle) from Line_name, mean over the "
            "strain-cycle's cultures with SD / sqrt(n); blank cells are absent "
            "measurements and a released 0 is kept verbatim; UniProt accessions keyed "
            "to KT2440 locus tags through the assembly set's GOA proteome file"
        ),
        page=(
            "Dryad README, 'Files and variables'; Source Data 'Figure 4b' and "
            "'Supplementary Figure 13abc' as the cross-source oracles"
        ),
    )


def _l1_campaign_strain_cycles_pair_the_titers(
    records: Sequence[dict[str, Any]], data_root: str | None
) -> LevelResult:
    """L1: the stored (genotype, replicate) pairs are the titer family's own cultures.

    The whole point of this family is to be the titer records' paired feature set, so
    the assertion is identity of the KEY, not of a count: each record's
    ``(CRISPRi target loci, replicate_id)`` must be the same multiset the Source Data's
    non-control cultures give, restricted to the cultures the deposit carries. The nine
    Source Data cultures with no proteome row (R4-R6 of three DBTL1 strains) are the
    only difference, and they are named in the message rather than tolerated silently.
    """

    def key(record: Mapping[str, Any]) -> tuple[str, ...]:
        return (
            *sorted(
                str(perturbation["systematic_gene_name"])
                for perturbation in record["experiment"]["genotype"]["perturbations"]
                if perturbation["perturbation_type"] == "crispr_interference"
            ),
            str(record["experiment"]["phenotype"]["replicate_id"]),
        )

    genome = bacterial_genome("pputida", "KT2440", data_root)
    rows = read_titer_rows(str(raw_mirror_dir(data_root) / SOURCE_DATA_REL))
    cultures = [row for row in rows if not row.is_control]
    tags = sorted(
        {tag for row in cultures for tag in parse_construct(row.construct_name)[0]}
    )
    stored, _ = reconcile_locus_tags(genome, pd.Series(tags), label="l1-campaign")
    tag_map = dict(zip(tags, stored, strict=True))
    expected = Counter(
        (
            *sorted(tag_map[tag] for tag in parse_construct(row.construct_name)[0]),
            f"{row.construct_name}-R{row.replicate}",
        )
        for row in cultures
    )
    observed = Counter(key(record) for record in records)
    only_in_titers = expected - observed
    passed = not (observed - expected) and sum(only_in_titers.values()) == len(
        cultures
    ) - len(records)
    return LevelResult(
        level=Level.L1,
        name="campaign_genotypes_are_the_titer_familys",
        passed=passed,
        message=(
            f"{len(records)} records over {len(observed)} distinct (CRISPRi target set, "
            f"replicate) keys; the titer family releases {len(cultures)} campaign "
            f"cultures, of which {sum(only_in_titers.values())} have no row in the "
            "deposited matrix"
        ),
        details={
            "records": len(records),
            "titer_cultures": len(cultures),
            "only_in_store": sorted(";".join(k) for k in (observed - expected)),
            "only_in_titers": sorted(";".join(k) for k in only_in_titers),
        },
    )


def _l3_campaign_records_are_cultures(records: Sequence[dict[str, Any]]) -> LevelResult:
    """L3: every campaign-proteome record is ONE culture of the deposited matrix.

    ``n_replicates`` is 1 for every key, the SE map is absent with a typed gap, and the
    ``replicate_id`` is the deposit's own ``Line_name``. The groups those cultures form
    are asserted against the titer family's own cultures by
    :func:`_l1_campaign_strain_cycles_pair_the_titers`, which is the stronger statement,
    so this rule is about the record UNIT.
    """
    phenotypes = [record["experiment"]["phenotype"] for record in records]
    counts = {
        int(n) for phenotype in phenotypes for n in phenotype["n_replicates"].values()
    }
    labeled = sum(
        1
        for phenotype in phenotypes
        if phenotype.get("replicate_id")
        and phenotype["protein_abundance_se"] is None
        and "protein_abundance_se"
        in {gap["field"] for gap in phenotype["provenance_gaps"]}
    )
    groups = _replicate_group_sizes(records)
    return l3_convention(
        "records_are_cultures_of_the_deposited_matrix",
        counts == {1} and labeled == len(records),
        detail=(
            f"stored replicate counts {sorted(counts)}; {labeled} of {len(records)} "
            "records carry a replicate_id and a typed protein_abundance_se gap; "
            f"per-genotype group sizes {dict(sorted(groups.items()))}"
        ),
    )


def _l3_campaign_percent_of_proteome(records: Sequence[dict[str, Any]]) -> LevelResult:
    """L3: no record's abundances sum past 100, because they ARE percentages.

    :data:`CAMPAIGN_TOP3` says each cell is a "Percentage of the proteome", so a
    record's sum is the share of the proteome its stored loci account for and cannot
    exceed 100 by more than the release's rounding. There is deliberately NO floor: the
    remainder is the 345 accessions with no locus tag, which carry
    :data:`CAMPAIGN_DROPPED_MASS_SHARE` of the proteome on average but 76.4% in the one
    culture that is mostly porcine trypsin, so a floor would assert a contamination
    level rather than a unit. The build-time
    :func:`assert_campaign_rows_are_percentages` is the strong form of this rule,
    checked on the released rows over ALL accessions; this one guards the store.
    """
    sums = [
        sum(record["experiment"]["phenotype"]["protein_abundance"].values())
        for record in records
    ]
    low, high = min(sums), max(sums)
    return l3_convention(
        "stored_abundances_are_percent_of_proteome",
        high <= CAMPAIGN_PERCENT_CEILING,
        detail=(
            f"per-record stored percentage sums to {low:.3f}-{high:.3f} over "
            f"{len(records)} records, under the {CAMPAIGN_PERCENT_CEILING} ceiling; the "
            "remainder of each is the dropped accessions' share of the proteome "
            f"({CAMPAIGN_DROPPED_MASS_SHARE:.1%} on average over the released cultures)"
        ),
    )


def _l4_campaign_profile_vs_deposited_matrix(
    records: Sequence[dict[str, Any]], data_root: str | None
) -> LevelResult:
    """L4: one stored culture re-read from the deposited bytes, protein by protein.

    The culture re-read is the first of the first strain-cycle in sorted order, picked
    deterministically, and the join is by ``replicate_id``: a record is one culture, so
    the oracle is that culture's own released row rather than an aggregate over its
    strain-cycle.
    """
    root = raw_mirror_dir(data_root)
    proteome = read_campaign_proteome(str(root / DRYAD_TOP3_REL))
    genome = bacterial_genome("pputida", "KT2440", data_root)
    crosswalk = uniprot_locus_crosswalk(genome, data_root)
    resolution = resolve_uniprot_accessions(
        crosswalk, proteome.accessions, label="l4-campaign"
    )
    by_strain: dict[tuple[str, int], list[int]] = defaultdict(list)
    for row_index, culture in enumerate(proteome.cultures):
        if not culture.is_control:
            by_strain[(culture.construct_name, culture.cycle)].append(row_index)
    construct, cycle = sorted(by_strain)[0]
    row_index = sorted(
        by_strain[(construct, cycle)],
        key=lambda index: proteome.cultures[index].replicate,
    )[0]
    culture = proteome.cultures[row_index]
    released = {
        locus: cell
        for accession, locus in resolution.resolved.items()
        if (cell := proteome.cells.get((row_index, accession))) is not None
    }
    tags = sorted(parse_construct(construct)[0])
    stored, _ = reconcile_locus_tags(genome, pd.Series(tags), label="l4-campaign-tags")
    want = tuple(sorted(stored))
    label = f"{culture.construct_name}-R{culture.replicate}"
    match = next(
        (
            record
            for record in records
            if record["experiment"]["phenotype"]["replicate_id"] == label
            and tuple(
                sorted(
                    str(perturbation["systematic_gene_name"])
                    for perturbation in record["experiment"]["genotype"][
                        "perturbations"
                    ]
                    if perturbation["perturbation_type"] == "crispr_interference"
                )
            )
            == want
        ),
        None,
    )
    if match is None:
        raise AssertionError(
            f"no stored record carries the CRISPRi target set {want} with replicate "
            f"{label!r}"
        )
    abundance = match["experiment"]["phenotype"]["protein_abundance"]
    if set(abundance) != set(released):
        raise AssertionError(
            f"{label} (DBTL{cycle}): the stored key set differs from the one the "
            f"deposited matrix gives by {sorted(set(abundance) ^ set(released))[:10]}"
        )
    shared = [
        (locus, float(value), released[locus])
        for locus, value in sorted(abundance.items())
    ]
    return l4_cross_source(shared, tol=0.0).model_copy(
        update={"name": "stored_campaign_profile_vs_deposited_matrix"}
    )


def campaign_proteome_report(
    records: Sequence[dict[str, Any]], data_root: str | None = None
) -> VerificationReport:
    """The campaign-proteome family's L0-L4 report over already-loaded records."""
    from torchcell.verification.protein import verify_protein_dataset

    report = verify_protein_dataset(
        [dict(record) for record in records],
        dataset_name="campaign_proteome_carruthers2025",
        provenance=_campaign_provenance(),
        expected_count=EXPECTED_CAMPAIGN_PROTEOME_RECORDS,
        # The five pIY670 pathway tokens are in every record, as in the panel family.
        allow_duplicate_orfs=True,
    )
    report.add(_l1_campaign_strain_cycles_pair_the_titers(records, data_root))
    report.add(_l3_campaign_records_are_cultures(records))
    report.add(_l3_campaign_percent_of_proteome(records))
    report.add(_l4_campaign_profile_vs_deposited_matrix(records, data_root))
    report.add(_l4_campaign_proteome_dcas9_vector_vs_released_table(records, data_root))
    return report


def _fold_change_provenance() -> Provenance:
    """Where the fold-change family's numbers came from."""
    return Provenance(
        source_uri=SOURCE_DATA_REL,
        citation_key=CITATION_KEY,
        sha256=SOURCE_DATA_SHA256,
        method=(
            f"Source Data sheets '{SHEET_FOLD_CHANGE}' (14 single-guide CRISPRi "
            f"contrasts) and '{SHEET_KO_FOLD_CHANGE}' (the 2 KO contrasts the Fig. 6 "
            "caption names, of 10 released), columns '<contrast>_log2_FC' and "
            "'<contrast>_log10_pval'; the fold change is stored verbatim on the log2 "
            "scale and the p-value as the probability p = 10**-x"
        ),
        page=(
            f"Source Data '{SHEET_FOLD_CHANGE}' and '{SHEET_KO_FOLD_CHANGE}'; the "
            f"Fig. 5 and Fig. 6 captions and '{SHEET_FOLD_CHANGE_POINTER}' as the "
            "statements of scale, test and denominator"
        ),
    )


def _fold_change_contrast(record: Mapping[str, Any]) -> tuple[str, str]:
    """``(sheet, contrast)`` of one stored fold-change record, read off its genotype.

    A record of the single-guide panel carries one CRISPRi leaf and no deletion; a
    record of the KO panel carries a deletion of the SAME locus beside it. That is the
    whole distinction, so neither sheet name nor contrast is stored twice.
    """
    knockdowns = sorted(
        str(perturbation["systematic_gene_name"])
        for perturbation in record["experiment"]["genotype"]["perturbations"]
        if perturbation["perturbation_type"] == "crispr_interference"
    )
    deletions = sorted(
        str(perturbation["systematic_gene_name"])
        for perturbation in record["experiment"]["genotype"]["perturbations"]
        if perturbation["perturbation_type"] == "deletion_strain"
    )
    if len(knockdowns) != 1:
        raise AssertionError(
            f"a fold-change record carries {len(knockdowns)} CRISPRi leaves"
        )
    if not deletions:
        return SHEET_FOLD_CHANGE, knockdowns[0]
    if deletions != knockdowns:
        raise AssertionError(
            f"a KO fold-change record deletes {deletions} and knocks down {knockdowns}"
        )
    return SHEET_KO_FOLD_CHANGE, knockdowns[0]


def _released_fold_change_cells(
    data_root: str | None,
) -> tuple[dict[tuple[str, str, str], FoldChangeRow], dict[str, str]]:
    """Re-read both released sheets and reconcile their keys, for the L4 oracles."""
    path = str(raw_mirror_dir(data_root) / SOURCE_DATA_REL)
    rows = [
        *read_fold_change_rows(path, SHEET_FOLD_CHANGE),
        *read_fold_change_rows(path, SHEET_KO_FOLD_CHANGE),
    ]
    genome = bacterial_genome("pputida", "KT2440", data_root)
    keys = sorted({row.protein for row in rows})
    stored, _ = reconcile_locus_tags(genome, pd.Series(keys), label="l4-fold-change")
    key_map = dict(zip(keys, stored, strict=True))
    return (
        {(row.sheet, row.contrast, key_map[row.protein]): row for row in rows},
        key_map,
    )


def _l1_fold_change_contrast_coverage(records: Sequence[dict[str, Any]]) -> LevelResult:
    """L1: the stored contrasts are exactly the sourced ones, per sheet."""
    observed: dict[str, set[str]] = defaultdict(set)
    for record in records:
        sheet, contrast = _fold_change_contrast(record)
        observed[sheet].add(contrast)
    ko = sorted(observed[SHEET_KO_FOLD_CHANGE])
    holds = len(
        observed[SHEET_FOLD_CHANGE]
    ) == EXPECTED_FOLD_CHANGE_RECORDS_FIG5B and ko == sorted(KO_FOLD_CHANGE_CONTRASTS)
    return LevelResult(
        level=Level.L1,
        name="fold_change_contrast_coverage",
        passed=holds,
        message=(
            f"{len(observed[SHEET_FOLD_CHANGE])} {SHEET_FOLD_CHANGE} contrasts and "
            f"{SHEET_KO_FOLD_CHANGE} contrasts {ko}"
        ),
        details={
            "n_single_guide": len(observed[SHEET_FOLD_CHANGE]),
            "ko_contrasts": ko,
            "expected_single_guide": EXPECTED_FOLD_CHANGE_RECORDS_FIG5B,
            "expected_ko_contrasts": sorted(KO_FOLD_CHANGE_CONTRASTS),
        },
    )


def _l3_fold_change_triplicate(records: Sequence[dict[str, Any]]) -> LevelResult:
    """L3: every protein's replicate count is the sourced proteomics triplicate.

    Unlike the two absolute families, a fold-change record IS an aggregate: the released
    number is one statistic over the paired replicates, so its ``n_replicates`` is the
    pair count and the record carries no ``replicate_id``. The count is sourced from
    :data:`FOLD_CHANGE_N_REPLICATES`, a PROTEOMICS statement, rather than from the titer
    triplicate sentence this rule used to quote.
    """
    expected = int(FOLD_CHANGE_N_REPLICATES.value)
    counts = {
        int(value)
        for record in records
        for value in record["experiment"]["phenotype"]["n_replicates"].values()
    }
    replicate_ids = {
        record["experiment"]["phenotype"].get("replicate_id") for record in records
    }
    return l3_convention(
        "fold_change_biological_triplicate",
        counts == {expected} and replicate_ids == {None},
        detail=(
            f"replicate counts {sorted(counts)} and replicate_ids "
            f"{sorted(str(value) for value in replicate_ids)}; the authors state "
            f"'{_Q_SI2_ONE_MEASUREMENT_PER_REPLICATE}' over the cultures of "
            f"'{_Q_TRIPLICATE}', so every fold change carries {expected} and states an "
            "aggregate rather than one replicate"
        ),
    )


def _l4_fold_change_vs_released_sheets(
    records: Sequence[dict[str, Any]], data_root: str | None
) -> LevelResult:
    """L4: every stored fold change is the released cell, re-read from the mirror."""
    cells, _ = _released_fold_change_cells(data_root)
    shared: list[tuple[str, float, float]] = []
    for record in records:
        sheet, contrast = _fold_change_contrast(record)
        for tag, value in sorted(
            record["experiment"]["phenotype"]["protein_fold_change"].items()
        ):
            row = cells.get((sheet, contrast, tag))
            if row is None:
                raise AssertionError(
                    f"{sheet}/{contrast}/{tag} is stored but is not in the released "
                    "sheet under its reconciled key"
                )
            shared.append((f"{sheet}/{contrast}/{tag}", value, row.log2_fold_change))
    return l4_cross_source(shared, tol=0.0).model_copy(
        update={"name": "stored_fold_changes_vs_released_sheets"}
    )


def _l4_fold_change_p_values_vs_released_sheets(
    records: Sequence[dict[str, Any]], data_root: str | None
) -> LevelResult:
    """L4: every stored p-value inverts to the released -log10 value exactly.

    The stored number is a probability and the released number is -log10 of it, so the
    oracle is the inverse of the loader's own conversion rather than a re-derivation.
    """
    cells, _ = _released_fold_change_cells(data_root)
    shared: list[tuple[str, float, float]] = []
    for record in records:
        sheet, contrast = _fold_change_contrast(record)
        p_values = record["experiment"]["phenotype"]["protein_fold_change_p_value"]
        for tag, probability in sorted(p_values.items()):
            row = cells[(sheet, contrast, tag)]
            shared.append(
                (
                    f"{sheet}/{contrast}/{tag}",
                    -math.log10(float(probability)),
                    row.neg_log10_p_value,
                )
            )
    return l4_cross_source(shared, tol=P_VALUE_ROUND_TRIP_TOL).model_copy(
        update={"name": "stored_p_values_invert_to_released_neg_log10"}
    )


def fold_change_report(
    records: Sequence[dict[str, Any]], data_root: str | None = None
) -> VerificationReport:
    """The fold-change family's L0-L4 report over already-loaded records."""
    from torchcell.verification.protein_fold_change import (
        verify_protein_fold_change_dataset,
    )

    report = verify_protein_fold_change_dataset(
        [dict(record) for record in records],
        dataset_name="proteome_fold_change_carruthers2025",
        provenance=_fold_change_provenance(),
        expected_count=EXPECTED_FOLD_CHANGE_RECORDS,
    )
    report.add(_l1_fold_change_contrast_coverage(records))
    report.add(_l3_fold_change_triplicate(records))
    report.add(_l4_fold_change_vs_released_sheets(records, data_root))
    report.add(_l4_fold_change_p_values_vs_released_sheets(records, data_root))
    return report


def titer_report(
    records: Sequence[dict[str, Any]], data_root: str | None = None
) -> VerificationReport:
    """The titer family's L0-L4 report over already-loaded records."""
    report = verify_product_titer_dataset(
        [dict(record) for record in records],
        dataset_name="isoprenol_titer_carruthers2025",
        provenance=_titer_provenance(),
        expected_count=EXPECTED_TITER_RECORDS,
        titer_unit=ConcentrationUnit.ug_per_ml.value,
        titer_unit_detail=(
            "Supplementary Data 1 and the Source Data release mg/L and "
            "ConcentrationUnit has no mg/L member; 1 mg/L == 1 ug/mL exactly, so the "
            "released number is stored verbatim under the numerically identical unit"
        ),
        se_tol=TITER_SE_TOL,
        pathway_gene_counts=(len(PATHWAY_GENES),),
        product_names=(PRODUCT_NAME,),
    )
    report.add(_l1_panel_partition(records))
    report.add(_l1_strain_count_reconciles(records))
    report.add(_l1_titer_replicate_ids_are_distinct(records))
    report.add(_l3_titer_replicate_groups(records))
    report.add(_l3_panel_reference_is_stored_once(records))
    report.add(_l4_campaign_titers_vs_released_sheet(records, data_root))
    report.add(_l4_titer_vs_supplementary_data_1(records, data_root))
    report.add(_l4_titer_dcas9_vector_vs_released_table(records, data_root))
    report.add(_l4_ko_array_titer_vs_results_text(records))
    report.add(_l4_panel_titers_vs_released_sheets(records, data_root))
    return report


def proteome_report(
    records: Sequence[dict[str, Any]], data_root: str | None = None
) -> VerificationReport:
    """The proteome family's L0-L4 report over already-loaded records."""
    from torchcell.verification.protein import verify_protein_dataset

    report = verify_protein_dataset(
        [dict(record) for record in records],
        dataset_name="proteome_carruthers2025",
        provenance=_proteome_provenance(),
        expected_count=EXPECTED_PROTEOME_RECORDS,
        # The panel repeats a genotype by design: PP_0977 and PP_1638 were "cultured
        # three times owing to poor transformation efficiency", each kept as its own
        # record, and the five pIY670 tokens plus the PP_0815 background are in every
        # record. Per-record uniqueness is what the L1 count asserts.
        allow_duplicate_orfs=True,
    )
    report.add(_l1_protein_key_sets(records))
    report.add(_l3_biological_triplicate(records))
    report.add(_l4_proteome_vs_released_sheet(records, data_root))
    report.add(_l4_overexpression_proteome_vs_released_sheet(records, data_root))
    return report


def verify_build(
    dataset_root: str, data_root: str | None = None, *, family: Family
) -> VerificationReport:
    """Run this release's L0-L4 gate over a built tree and write the report.

    ``family`` is ``"titer"``, ``"proteome"``, ``"campaign_proteome"`` or
    ``"fold_change"``. The report is written to
    ``<dataset_root>/preprocess/verification_report.json``.
    """
    from torchcell.verification.runners import load_records

    records = load_records(dataset_root)
    build = {
        "titer": titer_report,
        "proteome": proteome_report,
        "campaign_proteome": campaign_proteome_report,
        "fold_change": fold_change_report,
    }[family]
    report = build(records, data_root)
    out = osp.join(dataset_root, "preprocess", "verification_report.json")
    os.makedirs(osp.dirname(out), exist_ok=True)
    with open(out, "w") as handle:
        handle.write(report.model_dump_json(indent=2))
    return report


def main() -> None:
    """Build/load all three families for interactive debugging.

    Verification is NOT run here: the L4 oracles need the real raw mirror, and
    ``run_product_titer`` / ``run_bacterial_protein_abundance`` in
    ``torchcell.verification.runners`` are the entry points that run them.
    """
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    genome = bacterial_genome("pputida", "KT2440", data_root)
    for cls, rel in (
        (
            IsoprenolTiterCarruthers2025Dataset,
            "data/torchcell/isoprenol_titer_carruthers2025",
        ),
        (ProteomeCarruthers2025Dataset, "data/torchcell/proteome_carruthers2025"),
        (
            ProteomeFoldChangeCarruthers2025Dataset,
            "data/torchcell/proteome_fold_change_carruthers2025",
        ),
        (
            CampaignProteomeCarruthers2025Dataset,
            "data/torchcell/campaign_proteome_carruthers2025",
        ),
    ):
        root = osp.join(data_root, rel)
        dataset = cls(root=root, pputida_genome=genome)
        print(f"{cls.__name__}: len = {len(dataset)}")
        accounting = json.loads(
            Path(osp.join(root, "preprocess/build_accounting.json")).read_text()
        )
        print(
            json.dumps(
                {
                    key: accounting[key]
                    for key in (
                        "source_rows",
                        "control_rows",
                        "candidate_records",
                        "kept_records",
                        "dropped_records",
                        "notes",
                    )
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
