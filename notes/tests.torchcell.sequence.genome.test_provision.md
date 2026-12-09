---
id: rtat0a061a9soszrcto7idr
title: Test_provision
desc: ''
updated: 1796792452292
created: 1796792452292
---


## 2026.12.08 - Deposit by data row tests

Hermetic: every fetch goes through an injected `get` and the tier is `tmp_path`. The cases pin the NCBI directory URL and member names, the md5 gate against the directory's own listing, the reuse of a staged file, a deposit that reads back annotated (and one that does not), the author-site sha256 pin, and the source row's round trip. Module: [[torchcell.sequence.genome.provision]].
