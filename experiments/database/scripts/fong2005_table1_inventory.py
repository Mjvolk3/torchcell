# experiments/database/scripts/fong2005_table1_inventory.py
"""G3 inventory for Fong 2005: Table I of the article is the only per-strain release.

Extracts Table I from the sha256-pinned OCR text (paper.md) of fongSilicoDesignAdaptive2005c
with torchcell.candidates.gates.extract_article_table (caption regex and row regex; no value
is typed here) and writes database/candidates/article_tables/<key>.json.
"""

import os.path as osp

from dotenv import load_dotenv

from torchcell.candidates.gates import extract_article_table, write_article_table

load_dotenv()
KEY = "fongSilicoDesignAdaptive2005c"
extraction = extract_article_table(
    KEY,
    osp.expandvars("$DATA_ROOT"),
    label="Table I",
    caption=r"Table I\. Phenotype measurements",
    rows=r"\| (Unevolved wild-type|pta-)",
    script="experiments/database/scripts/fong2005_table1_inventory.py",
)
path = write_article_table(extraction)
evolved = [r for r in extraction.rows if r.text.startswith("| pta-")]
print(f"{path}: {len(extraction.rows)} rows (evolved {len(evolved)})")
print(f"paper.md sha256 {extraction.source_sha256}")
