# experiments/database/scripts/mineru4_vs_276_comparison.py
# [[experiments.database.scripts.mineru4_vs_276_comparison]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/mineru4_vs_276_comparison.py

"""MinerU 4.2.3 against the mirror's MinerU 2.7.6 OCR, on copies of mirror PDFs.

``--ocr`` copies each paper's ``paper.pdf`` out of the mirror into
``$DATA_ROOT/tmp/scratch/mineru4-compare/<tier>/<key>/`` (sha256 checked against the
mirror's file) and OCRs all of them in one ``ocr_pdfs`` batch at ``--tier``, writing
``batch.json`` (total wall time and the runner's per-PDF seconds) beside them. The
mirror's own 2.7.6 outputs are only read, never written.

Without ``--ocr`` it compares every tier directory present against the mirror's
``paper.md`` / ``paper_content_list.json`` and writes
``experiments/database/results/mineru4_vs_276_comparison.json`` and ``.csv``: per
paper and version the characters, tables (``<table`` in the markdown), figures
(markdown image references), content-list block types, headings, and the numeric
tokens (``0.42``, ``1,234``, ``5e-3``) found in only one of the two markdowns, with
examples and each table's caption. 4.x writes a table without merged cells as a
markdown pipe table and one with merged cells as HTML, so tables are counted as HTML
tables plus pipe tables (and from the content list), by rows (``<tr`` plus pipe rows)
and by the numeric tokens in their cells; ``table_numbers_of_2_7_6_kept`` is how many of the
2.7.6 table numbers (as a multiset) reappear in the 4.2.3 tables. Character
fidelity is measured against the PDF's own text layer (poppler ``pdftotext``): non-ASCII characters
the markdown has beyond the source, and the micro sign against Greek mu.

Run from the repo root (``CUDA_VISIBLE_DEVICES`` picks the card)::

    CUDA_VISIBLE_DEVICES=2 PYTHONPATH=$PWD ~/miniconda3/envs/torchcell/bin/python \
      experiments/database/scripts/mineru4_vs_276_comparison.py --ocr --tier advanced
    PYTHONPATH=$PWD ~/miniconda3/envs/torchcell/bin/python \
      experiments/database/scripts/mineru4_vs_276_comparison.py
"""

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from torchcell.literature.manifest import sha256_file
from torchcell.literature.ocr import ocr_pdfs

load_dotenv()

#: The three papers the port was asked to be measured on, plus one dense-table paper
#: (42 HTML tables in its 2.7.6 OCR) used to choose the tier.
PAPERS = (
    "albertGeneticsTransregulatoryVariation2018",
    "teyssonniereSpecieswideQuantitativeTranscriptomes2024",
    "lenstraSpecificityTopologyChromatin2011",
    "gaisserHighthroughputSinglecellTranscriptomics2024",
)
EXPERIMENT = Path(__file__).resolve().parents[1]
RESULTS = EXPERIMENT / "results"
NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*\.?\d*(?:[eE]-?\d+)?(?![\w])")
IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
HEADING = re.compile(r"^#{1,6} ", re.MULTILINE)
TABLE = re.compile(r"<table.*?</table>", re.DOTALL)
PIPE_ROW = re.compile(r"^\|.*\|\s*$", re.MULTILINE)
PIPE_SEPARATOR = re.compile(r"^\|(?:\s*:?-+:?\s*\|)+\s*$", re.MULTILINE)


def _data_root() -> Path:
    return Path(os.environ["DATA_ROOT"])


def _mirror(key: str) -> Path:
    return _data_root() / "torchcell-library" / key


def _scratch(tier: str) -> Path:
    return _data_root() / "tmp" / "scratch" / "mineru4-compare" / tier


def run_ocr(tier: str) -> None:
    """Copy the PDFs to scratch (sha256-checked) and OCR them in one batch."""
    pdfs = []
    for key in PAPERS:
        source = _mirror(key) / "paper.pdf"
        target = _scratch(tier) / key / "paper.pdf"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if sha256_file(target) != sha256_file(source):
            raise RuntimeError(f"copy of {source} does not match its sha256")
        pdfs.append(target)
    started = time.perf_counter()
    result = ocr_pdfs(pdfs, tier=tier)  # type: ignore[arg-type]
    total = round(time.perf_counter() - started, 1)
    (_scratch(tier) / "batch.json").write_text(
        json.dumps(
            {
                "tier": tier,
                "total_seconds": total,
                "failed": [str(f.pdf) for f in result.failed],
                "seconds": {Path(r.pdf).parent.name: r.seconds for r in result.reports},
            },
            indent=2,
        )
    )


def _table_captions(content_list: list[dict[str, Any]]) -> list[str]:
    captions = []
    for block in content_list:
        if block.get("type") != "table":
            continue
        caption = block.get("table_caption") or block.get("caption") or []
        text = " ".join(caption) if isinstance(caption, list) else str(caption)
        captions.append(text[:120])
    return captions


def _measure(md: Path, content_list: Path) -> dict[str, Any]:
    text = md.read_text(encoding="utf-8")
    blocks = json.loads(content_list.read_text(encoding="utf-8"))
    return {
        "characters": len(text),
        "tables": text.count("<table") + len(PIPE_SEPARATOR.findall(text)),
        "html_tables": text.count("<table"),
        "pipe_tables": len(PIPE_SEPARATOR.findall(text)),
        "content_list_tables": sum(b["type"] == "table" for b in blocks),
        "table_rows": text.count("<tr")
        + len(PIPE_ROW.findall(text))
        - len(PIPE_SEPARATOR.findall(text)),
        "table_numbers": sum(_table_numbers(text).values()),
        "figures": len(IMAGE.findall(text)),
        "headings": len(HEADING.findall(text)),
        "content_list_types": dict(sorted(Counter(b["type"] for b in blocks).items())),
        "table_captions": _table_captions(blocks),
    }


def _numbers(text: str) -> Counter[str]:
    return Counter(NUMBER.findall(text))


def _table_numbers(text: str) -> Counter[str]:
    """Numeric tokens in the markdown's tables: HTML cells (tags dropped) and the
    pipe-table rows 4.x writes for tables without merged cells.
    """
    cells = [re.sub(r"<[^>]+>", " ", t) for t in TABLE.findall(text)]
    cells += [row.replace("|", " ") for row in PIPE_ROW.findall(text)]
    return _numbers(" ".join(cells))


def _non_ascii(text: str) -> Counter[str]:
    return Counter(c for c in text if ord(c) > 127 and not c.isspace())


def _pdf_text_layer(pdf: Path) -> str:
    """The PDF's own text layer, by poppler's ``pdftotext`` (one form feed per page)."""
    return subprocess.run(
        ["pdftotext", "-enc", "UTF-8", str(pdf), "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def _codepoint_fidelity(md_text: str, pdf_chars: Counter[str]) -> dict[str, int]:
    """Non-ASCII characters of the markdown measured against the PDF's text layer.

    ``non_ascii_not_in_pdf`` counts, over every non-ASCII codepoint, how many more
    times the markdown has it than the PDF's text layer (``pdftotext``): characters
    the OCR wrote that the source does not carry, such as Greek mu (U+03BC) for the
    micro sign (U+00B5).
    """
    md_chars = _non_ascii(md_text)
    return {
        "non_ascii_not_in_pdf": sum((md_chars - pdf_chars).values()),
        "micro_sign_u00b5": md_chars["\u00b5"],
        "greek_mu_u03bc": md_chars["\u03bc"],
    }


def compare() -> dict[str, Any]:
    """Every tier directory present against the mirror's 2.7.6 outputs."""
    root = _data_root() / "tmp" / "scratch" / "mineru4-compare"
    tiers = sorted(p.name for p in root.iterdir() if (p / "batch.json").is_file())
    out: dict[str, Any] = {"tiers": {}, "papers": {}}
    for tier in tiers:
        out["tiers"][tier] = json.loads((root / tier / "batch.json").read_text())
    for key in PAPERS:
        old_md = _mirror(key) / "paper.md"
        entry: dict[str, Any] = {
            "mineru_2_7_6": _measure(old_md, _mirror(key) / "paper_content_list.json")
        }
        layer = _pdf_text_layer(_mirror(key) / "paper.pdf")
        pdf_chars = _non_ascii(layer)
        entry["pages"] = layer.count("\f")
        entry["pdf_text_layer"] = {
            "micro_sign_u00b5": pdf_chars["\u00b5"],
            "greek_mu_u03bc": pdf_chars["\u03bc"],
        }
        old_text = old_md.read_text(encoding="utf-8")
        entry["mineru_2_7_6"].update(_codepoint_fidelity(old_text, pdf_chars))
        old_numbers = _numbers(old_text)
        old_table_numbers = _table_numbers(old_text)
        for tier in tiers:
            new_md = root / tier / key / "paper.md"
            if not new_md.is_file():
                continue
            measured = _measure(new_md, root / tier / key / "paper_content_list.json")
            new_text = new_md.read_text(encoding="utf-8")
            new_numbers = _numbers(new_text)
            kept = old_table_numbers & _table_numbers(new_text)
            measured["table_numbers_of_2_7_6_kept"] = sum(kept.values())
            measured.update(_codepoint_fidelity(new_text, pdf_chars))
            only_old = old_numbers - new_numbers
            only_new = new_numbers - old_numbers
            measured["seconds"] = out["tiers"][tier]["seconds"].get(key)
            measured["numbers_only_in_2_7_6"] = sum(only_old.values())
            measured["numbers_only_in_4_2_3"] = sum(only_new.values())
            measured["numbers_only_in_2_7_6_examples"] = sorted(only_old)[:25]
            measured["numbers_only_in_4_2_3_examples"] = sorted(only_new)[:25]
            measured["numbers_total"] = sum(new_numbers.values())
            entry[f"mineru_4_2_3_{tier}"] = measured
        entry["numbers_total_2_7_6"] = sum(old_numbers.values())
        out["papers"][key] = entry
    return out


def write(results: dict[str, Any]) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "mineru4_vs_276_comparison.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
    columns = (
        "seconds",
        "characters",
        "tables",
        "content_list_tables",
        "table_rows",
        "table_numbers",
        "table_numbers_of_2_7_6_kept",
        "figures",
        "headings",
        "non_ascii_not_in_pdf",
        "micro_sign_u00b5",
        "greek_mu_u03bc",
        "numbers_only_in_2_7_6",
        "numbers_only_in_4_2_3",
    )
    with (RESULTS / "mineru4_vs_276_comparison.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(("paper", "version", *columns))
        for key, entry in results["papers"].items():
            for version, measured in entry.items():
                if isinstance(measured, dict):
                    writer.writerow(
                        (key, version, *(measured.get(c, "") for c in columns))
                    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ocr", action="store_true", help="OCR the scratch copies first")
    p.add_argument("--tier", default="advanced")
    args = p.parse_args()
    if args.ocr:
        run_ocr(args.tier)
        return
    write(compare())


if __name__ == "__main__":
    main()
