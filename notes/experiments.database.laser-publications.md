---
id: io0cd4f8y0tatbxc6jc5o0v
title: Laser Publications
desc: ''
updated: 1796756586993
created: 1796756586993
---

## 2026.12.08 - LASER Publication List

LASER (Winkler, Halweg-Edwards and Gill, CU Boulder) is a hand-curated database of metabolic engineering strain designs. Its only live source is `https://bitbucket.org/jdwinkler/laser_release`, last commit 2016-04-28, `master.zip` sha256 `db709c13c3f34328da73133e16accc82873e03c688add3b02878717c2e5a3918`.

Typeset list: `notes-tex/database/laser-publications/laser-publications.pdf`, built from

- [[experiments.database.scripts.laser_publication_manifest]], which parses the 456 record files and looks each DOI up in Europe PMC
- [[experiments.database.scripts.laser_publication_tables]], which writes the LaTeX tables

Counts from the release bytes:

- 456 record files: 323 with an *E. coli* host, 134 with an *S. cerevisiae* host, one paper in both. No other host organism; *Pseudomonas putida* appears only as a gene donor.
- 638 curated designs (441 *E. coli*, 197 *S. cerevisiae*), 3,785 mutation blocks.
- 440 records hold a DOI (435 distinct); 16 hold a pre-DOI citation string, a copyright code or a name.
- Europe PMC returned a record for 427 of the 440; 148 have a PMC id and 69 are open access.

The ranking is by LASER's `total` field, the strains the curator counted in the paper, with pooled-method papers set apart. 33 *E. coli* and 23 *S. cerevisiae* papers built 20 strains or more with no pooled tag. No supplementary file was opened for the ranking, so it is a first sort and not a measured data volume.

Open item: read the tables and supplementary files of the ranked papers and count the released per-strain values.
