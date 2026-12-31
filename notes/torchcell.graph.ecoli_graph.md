---
id: h305foxq357e5vh5fr1x63n
title: Ecoli
desc: ''
updated: 1796832311553
created: 1796832311553
---

## 2026.12.09 - STRING graphs loaded from the organism

`EColiGraph` gives the six STRING v12.5 evidence-channel graphs of E. coli K-12 (taxon 511145) for the MG1655 or the BW25113 genome. The three files a graph build reads are fetched on first use into `$TORCHCELL_STRING_ROOT`, or `$DATA_ROOT/torchcell-string`, and held to the sha256 pins in `ECOLI_STRING_PINS`.

```python
from torchcell.graph import EColiGraph

graph = EColiGraph()                      # MG1655
graph.string_multigraph                   # six GeneGraph objects
graph.G_string12_5_experimental.graph     # one channel, networkx
```

Measured on MG1655: neighborhood 4,091 nodes and 145,736 edges; fusion 2,280 and 5,090; cooccurence 3,474 and 192,321; coexpression 4,068 and 186,838; experimental 3,231 and 51,725; database 2,123 and 35,915. For BW25113, 4,248 one-to-one ECK pairs rename the nodes, and between 9 and 65 nodes per channel have no pair and leave (`crosswalk_report`).

On GilaHyper `$DATA_ROOT/torchcell-string` is a symlink to `/bulk/torchcell-string`.
