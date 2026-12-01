---
id: egnqo8ztez07dqzqcy6uz5q
title: Pipeline
desc: ''
updated: 1796147330772
created: 1796147330772
---

## 2026.12.01 - Dataset onboarding pipeline, paper in, dataset out

High-level view of the automated pipeline in `torchcell/onboarding/`: a primary paper goes
in, a verified dataset that can be admitted to the TorchCell database comes out. Every
stage is closed by a code check, and a stage that cannot finish posts its reason to the
dataset's tracking issue.

| Color | Meaning | Fill / border |
|---|---|---|
| Purple | what goes in and what comes out | `#E1D5E7` / `#846592` |
| Orange | retrieval and pinning of source material | `#FFE6CC` / `#BD8800` |
| Red | stages a model session performs | `#F8CECC` / `#A24A46` |
| Yellow | checks, records and human decisions | `#FFF2CC` / `#BCA04C` |

```mermaid
%%{init: {'theme':'base','themeVariables':{'background':'#F5EEDD','clusterBkg':'#F5EEDD','clusterBorder':'#E0D6BE','lineColor':'#8C8372','fontFamily':'Arial'},'themeCSS':'math, mtext, mi, mn, mo { font-family: Arial, Helvetica, sans-serif; }'}}%%
graph TD
  Paper["$$\begin{gathered}\textbf{Paper}\\\ \text{DOI and PDF in Zotero}\end{gathered}$$"]

  subgraph Sources["$$\text{1. Pin the source}$$"]
    direction LR
    Mirror["$$\begin{gathered}\textbf{Mirror and OCR}\\\ \text{PDF } \to \text{ text (MinerU)}\\\ \text{sha256 and OCR version}\end{gathered}$$"]
    Gate["$$\begin{gathered}\textbf{Gate}\\\ \text{primary data, host genome,}\\\ \text{per-record values, not a}\\\ \text{duplicate, phenotype class}\end{gathered}$$"]
    Raw["$$\begin{gathered}\textbf{Raw data}\\\ \text{released files from the}\\\ \text{source the paper names}\\\ \text{URL, command, sha256}\end{gathered}$$"]
    Mirror --> Gate --> Raw
  end

  subgraph Build["$$\text{2. Build the dataset}$$"]
    direction LR
    Loader["$$\begin{gathered}\textbf{Loader}\\\ \text{genotype } \times \text{ environment}\\\ \to \text{ phenotype records}\\\ \text{every value quoted or typed gap}\end{gathered}$$"]
    Register["$$\begin{gathered}\textbf{Register}\\\ \text{verifier, graph adapter,}\\\ \text{dataset registry}\end{gathered}$$"]
    Store["$$\begin{gathered}\textbf{Build and verify}\\\ \text{store built under slurm}\\\ \text{L0 to L4 verification}\end{gathered}$$"]
    Loader --> Register --> Store
  end

  subgraph Check["$$\text{3. Prove it}$$"]
    direction LR
    Review["$$\begin{gathered}\textbf{Independent review}\\\ \text{second model recounts}\\\ \text{released vs stored records}\end{gathered}$$"]
    PR["$$\begin{gathered}\textbf{Pull request and CI}\\\ \text{tests, coverage, typing,}\\\ \text{schema and ontology gates}\end{gathered}$$"]
    Owner["$$\begin{gathered}\textbf{Owner review}\\\ \text{land by rebase}\end{gathered}$$"]
    Review --> PR --> Owner
  end

  Database["$$\begin{gathered}\textbf{TorchCell database}\\\ \text{admitted to the}\\\ \text{knowledge graph}\end{gathered}$$"]

  Issue["$$\begin{gathered}\textbf{Tracking issue}\\\ \text{needs manual download,}\\\ \text{needs genome, duplicate,}\\\ \text{records held out, owner decision}\end{gathered}$$"]
  Ledger["$$\begin{gathered}\textbf{Run database}\\\ \text{models, accounts, cost,}\\\ \text{prompts, full trajectories,}\\\ \text{pipeline commit}\end{gathered}$$"]
  Know["$$\begin{gathered}\textbf{Know-how}\\\ \text{dataset rules, lessons from}\\\ \text{past runs, search over}\\\ \text{earlier datasets}\end{gathered}$$"]

  Paper --> Sources
  Know -.-> Sources
  Sources --> Build
  Build --> Check
  Check --> Database

  Sources -. "$$\text{blocked: fix by hand, retry}$$" .-> Issue
  Check -. "$$\text{status}$$" .-> Issue
  Build -. "$$\text{every session logged}$$" .-> Ledger

  classDef io fill:#E1D5E7,stroke:#846592,stroke-width:1px,color:#000
  classDef fetch fill:#FFE6CC,stroke:#BD8800,stroke-width:1px,color:#000
  classDef model fill:#F8CECC,stroke:#A24A46,stroke-width:1px,color:#000
  classDef record fill:#FFF2CC,stroke:#BCA04C,stroke-width:1px,color:#000
  class Paper,Database io
  class Mirror,Raw fetch
  class Gate,Loader,Register,Store,Review model
  class PR,Owner,Issue,Ledger,Know record
```

Rendered with `bash notes/assets/publish/scripts/mermaid_pdf.sh notes/torchcell.onboarding.mermaid.pipeline.md`:

![](./assets/pdf-output/torchcell.onboarding.mermaid.pipeline.svg)
