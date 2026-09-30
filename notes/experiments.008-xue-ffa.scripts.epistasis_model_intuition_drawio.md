---
id: x6c86igzh97r10njprsb7yf
title: Epistasis_model_intuition_drawio
desc: ''
updated: 1789598715078
created: 1789598715078
---

## 2026.09.16 - The schematic and the table

Assembles Fig. 3 of the 008 perspective: the three measured panels from
[[experiments.008-xue-ffa.scripts.epistasis_model_intuition_panels]] across the top, then
two native draw.io blocks.

**Panel d, where the two families of null come from.** Left, a flux through two steps, each
keeping a fraction, which is how independent steps of one flux compose and is why the
growth interaction screens use a multiplicative null. Right, one pool that each deletion
takes an absolute amount out of, which is the reading a titer in mg/L invites. The second
counts the part of the first deletion's loss that the second would have taken again, and
that double-counted term, $(1-f_i)(1-f_j)$, is the entire difference between them.

**Panel e**, the four models on one grid: what each expects, the scale its residual is
measured on, what it is fit to, and the reading of the system under which it is the natural
null.

### Layout traps

- The print box must be created with `parent="printbox"`. Left on the default layer it is
  exported, and the page comes out 179.4 x 170 mm plus a border regardless of the content.
- The table columns must sum to the panel width minus the left inset. A first pass summed
  to 179 starting at x = 2 and exported 181.5 mm wide, over the cap.

## 2026.09.18 - Four full-width rows

The page was three rows with the surface panel and the schematic sharing row 2. It is now
four rows, each the full width: a b c at 5 mm, the four models' level sets at 63 mm, the
schematic at 104 mm, the table at 131 mm, content to 168.5 mm of the 170 mm cap.

The schematic is a row of its own and its two halves sit side by side, fractions left and
amounts right, with the identity that separates them centered underneath. Stacked in half
the page width it ran 52 mm tall for 22 mm of content and made the reader meet the second
story only after the first, though the two are a pair.

Table rows went 10 mm to 8 mm and the header 6 to 5.5. Two lines of 5.98 pt type occupy
4.2 mm, so 8 mm is the text plus a millimetre of air above and below it; at 10 mm every row
carried a visible band of empty space (author review).

Every expression in the schematic and in the table is still a rendered math image placed at
its measured size. draw.io's HTML `<sub>` is not typesetting, and it put a serif fallback in
the exported PDF.

## 2026.09.18 - Review round 7: two schematic panels on top, eight panels in five rows

- New row 0 (31 mm): panel a, the motivation (a cell drawn as a cross-linked web against a bioreactor with one arrow out; the Wu 2026 underground-metabolism numbers in the text and caption), and panel b, the classic picture (base, two singles, expected double as a dashed outline, measured double filled, the interaction bracketed and defined as `eps_ij = f_ij - f_i f_j`; the Costanzo 2016 and Kuzmin 2018 genome-wide counts on growth at the right). The two glyphs are native shapes in fixed boxes (`a-cell`, `a-vessel`) so an illustration can replace either.
- Old a-f are now c-h. The schematic (g) lost its two titles and its second sentence per half; one line under each pair of boxes and the identity line under both, 15.5 mm instead of 22. The table (h): "expects, for a double" 18 mm (was 27), "residual measured on" 30 mm (was 21), rows 6.4 mm (were 8), the multiplicative "reading" cell shortened so it stays at two lines.
- Layout rule learned: a text cell with `verticalAlign=middle` and more lines than its height overflows both up and down; the schematic panels use `verticalAlign=top` with the full remaining height. Content reaches 169.1 mm; the export is 179.2 x 169.1 mm.

## 2026.09.18 - Review round 8: back to six panels, larger level sets

The two schematic panels moved to the top of Fig. 1 (`perspective_motivation_drawio.py` imports `motivation` and `classic` from here). Rows: measured panels at 5 mm (52 tall), level sets at 62 (40 tall, up from 36), schematic at 107, table at 125 with 6.4 mm rows; content to 155.6 mm. The lines under the schematic's boxes name the null they describe ("multiplicative: the second deletion acts only on what the first let through"; "additive: each loss comes off the whole pool, so their overlap is removed twice") and the identity line ends ", what the second deletion would take again from the part the first removed".

## 2026.09.27 - Fig 3e and f state each null as a hypothesis

Author review on `notes-tex/008-xue-ffa-epistasis`: the null-model schematic read as a list of formulas rather than as the biological assumption that makes each model the natural null, which is what a reader needs in order to choose one. The panel now leads with the hypothesis (main `c845c014e`).

- Fig 3e: one line of text over each null, the drawings on one baseline, and the identity directly under the row. The additive pool is drawn as f_i f_j bracketed over its whole width, split into f_i + f_j - 1 and the overlap (1 - f_i)(1 - f_j) it removes a second time.
- Fig 3f: the last column is the hypothesis under which each model is the natural null, one line per row; the second column is each model's digenic interaction in the Methods' symbols (eps^x, eps^+, beta_ij, g_ij - g_i - g_j), typeset by [[experiments.008-xue-ffa.scripts.epistasis_model_intuition_panels]].
