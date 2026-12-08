# experiments/database/scripts/vanbrempt2022_inventory.py
"""G3 inventory for Van Brempt 2022: count the strains in Additional file 1, Table S1.

The docx repeats the table once (two copies of 35 strains), so the distinct count is
half the number of Promoter rows. Run from the repo root:
python experiments/database/scripts/vanbrempt2022_inventory.py <si1.docx>
"""
import re
import sys
import zipfile

x = zipfile.ZipFile(sys.argv[1]).read("word/document.xml").decode()
x = re.sub(r"</w:p>", "\n", x)
x = re.sub(r"</w:tc>", "\t", x)
x = re.sub(r"<[^>]+>", "", x)
promoter_rows = len(re.findall(r"^\tPromoter", x, flags=re.M))
print(f"Promoter rows: {promoter_rows}; distinct strains (table printed twice): {promoter_rows // 2}")
