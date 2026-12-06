---
id: ie3amiq7ezigu7lcxv5xfpr
title: Ocr
desc: ''
updated: 1783563734958
created: 1783563734958
---

## 2026.07.08 - A deterministic, isolated OCR recipe for the PDFs a text layer can't cover

This module exists to turn a paper's PDFs into markdown artifacts via a repeatable MinerU recipe -- the fallback path for scans and image-heavy pages that [[torchcell.literature.extract]]'s born-digital text layer cannot handle. The processing is provenance-worthy (tool + version + DPI recorded in [[torchcell.literature.manifest]]) so an OCR artifact is reproducible, not a one-off. MinerU pins an incompatible torch + PaddleOCR, so it is deliberately quarantined in its own conda env and invoked as a subprocess ([[torchcell.literature._run_mineru]]) -- never imported into the torchcell env.

- `ocr_pdf` / `ocr_artifact`: OCR one PDF (or all of paper.pdf + si/si*.pdf) to markdown alongside it, with no silent skips -- a non-zero MinerU exit or a missing output file raises.
- Exposes DPI as a first-class knob because rasterization resolution is the lever that recovers rows MinerU's default 200 DPI drops from dense tables; the multi-pass sweep that exploits this lives in [[torchcell.literature.scanned]].
- Resolves the HuggingFace model cache under `$DATA_ROOT` and the isolated MinerU interpreter via env override, so first-run model downloads are deterministic and relocatable.

## 2026.10.01 - Refusals, natural SI order and the OCR processing record (issues #546, #579)

Previous behavior: no existence check on the PDF (the runner's exit 2 was the only refusal), no MinerU version, arguments or DPI recorded, SI PDFs sorted lexicographically (`si10` before `si2`), and a directory with no `paper.pdf` returned SI-only results or `[]`.

Now: `ocr_pdf` raises `PdfNotFoundError` before starting MinerU; passes `--images-dir` from `images_dir_for` (`images` for `paper.pdf`, `images/<stem>` otherwise); and writes a `ProcessingRecord` (processor `torchcell.literature.ocr.ocr_pdf`, tool `mineru`, version and effective DPI as the runner printed them, `backend`, `lang`, `method`, `device_mode`, `dpi_requested`, `images_dir`, the exact `command`, and the PDF's sha256 as `input_sha256`) to `<stem>_ocr_provenance.json` beside the markdown. A runner that does not print `MINERU_VERSION` and `MINERU_DPI` exactly once raises `RunnerReportError`. `ocr_artifact` runs SI PDFs in natural order and raises `MissingPaperPdfError` when `paper.pdf` is absent; its only caller, `capture.capture_by_doi`, always downloads the article as `paper.pdf` first, so no caller relied on the SI-only result.

Evidence: [[tests.torchcell.literature.test_ocr]].

## 2026.10.01 - natural_key public, images_dir_for docstring

`natural_key` is public (used by `scripts/lit_reocr_si.py`). The `images_dir_for` docstring no longer claims `paper.pdf` is the only PDF in its directory: root PDFs such as `SOM.pdf` get `images/<stem>/` inside the paper's `images/`, which the paper's re-run leaves alone.

## 2026.11.30 - MinerU 4.2.3 port (env torchcell-mineru)

- Interpreter: `~/miniconda3/envs/torchcell-mineru/bin/python`, built with `pip install "mineru[full]==4.2.3"` (torch for the small models on CUDA, vLLM for MinerU2.5-Pro in bf16). `$TORCHCELL_MINERU_PYTHON` still overrides.
- `ocr_pdfs(paths)` runs every PDF in one runner process (one model load); a failed PDF is listed in `failed` and the rest are recorded. `ocr_pdf` is a batch of one and raises `OcrFailedError`; `ocr_artifact` runs the paper and its SI in one batch and raises after recording the successes.
- `backend` and `lang` are gone (4.x has tiers and no language hint); `tier` defaults to `DEFAULT_TIER`. `dpi` still patches the render DPI (default 200, long edge capped at 3500 px).
- Directories from `$DATA_ROOT`: `MINERU_HOME=torchcell-library/_mineru_home` (stays empty: the in-process parser writes no config or doclib library), weights in `models/mineru/v4`, vLLM and Triton caches in `models/mineru/cache`.
- `fetch_models(tier)` is the only networked step; OCR runs offline.
- The `ProcessingRecord` now carries tier, effort, resolved parse mode, the model repos with their HuggingFace commits, the package versions (mineru, docvortex, mineru_vl_utils, vllm, torch, transformers), DPI default, effective DPI and edge cap, and the exact command (which lists every PDF of its batch).

Existing mirror markdown (2.7.6) is not re-OCR'd: loaders pin quotes against its bytes.

## 2026.11.30 - ocr_pdfs_into and installed_mineru_version (versioned backfill)

- `ocr_pdfs_into([(pdf, out_dir), ...])`: the same one-process batch as `ocr_pdfs`, but each PDF's markdown, layout JSON, figures and `ProcessingRecord` (processor `torchcell.literature.ocr.ocr_pdfs_into`) go into `out_dir`; nothing is written beside the PDF. Used by [[torchcell.literature.ocr_backfill]] to write `ocr/mineru-<version>-<tier>/` without replacing the pinned `paper.md`.
- `installed_mineru_version()`: reads the `mineru` package version in the MinerU env through `importlib.metadata` (MinerU is not imported), so the backfill can name its directory before any OCR starts.
