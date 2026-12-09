---
id: do73ivd0vma4h0jzygbnoil
title: Test_causton2001_adapter
desc: ''
updated: 1796811098484
created: 1796811098484
---

## 2026.12.09 - Tests of the Causton 2001 adapter (#1608)

The constructor loads exactly the conf its dataset's graph shape needs (single channel
microarray expression phenotype, perturbation and environment-perturbation lanes) and
refuses a missing conf. The phenotype node method projects the signal and call maps as
sorted JSON in the graph class's property order; a two-array reference projects a
`None` call and label; the reference collector writes one node per distinct reference.
