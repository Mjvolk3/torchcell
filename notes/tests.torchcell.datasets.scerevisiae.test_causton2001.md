---
id: x2j8pe3w8jt3yqwufu39geo
title: Test_causton2001
desc: ''
updated: 1796809682835
created: 1796809682835
---

## 2026.12.09 - Tests for the Causton 2001 single-channel microarray loader

Pure tests pin the 45 released column labels and their series, the three strains'
genotypes and reference genomes, each environmental change (agent, dose, pH,
temperature, duration), the parser and every refusal it makes, the shape pins, the
second-copy audit, and the sample and reference phenotypes. A four-ORF synthetic copy
of the release (real header, 1/0 and P/A call codes, empty S98 cells) runs the loader
end to end, download and process, without the mirror. Mirror-backed: the verbatim
quote audit of all 32 sourced values, and three `data` tests that build from the pinned
files and assert 45 records, 275,419 values, 207,452 present calls, 32,099 values at
the floor, and named cells of YAL001C, YAL002W and YAL003W.
