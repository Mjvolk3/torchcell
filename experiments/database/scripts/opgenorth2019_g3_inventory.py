# experiments/database/scripts/opgenorth2019_g3_inventory.py
"""G3 inventory for Opgenorth 2019 (opgenorthLessonsTwoDesign2019a).

Counts, from files, the released per-replicate dodecanol titers. Two places hold values:
the ACS SI (si/si2-si5.xlsx, in the library mirror) holds design tables, predicted titers
(Table S2) and Table S6 laurate LC/MS for 14 lines, and no dodecanol titers; the per-line
dodecanol titers (g/L, GC-MS, 27 h) are in the public JBEI/Ajinomoto repository's EDD exports,
which the raw stage fetches (sha256-pinned). Usage:
    python experiments/database/scripts/opgenorth2019_g3_inventory.py <dir with the repo data files>
"""

import sys

import pandas as pd

d = sys.argv[1]
wide = pd.read_csv(f"{d}/EDD_Ajinomoto_Data.csv", header=None, low_memory=False).iloc[3:]
col = int(pd.Index(pd.read_csv(f"{d}/EDD_Ajinomoto_Data.csv", header=None, nrows=2, low_memory=False).iloc[1]).get_loc("dodecan-1-ol"))
vals = pd.to_numeric(wide[col], errors="coerce")
cyc = wide[0].astype(str).str.split("-").str[0]
print("EDD_Ajinomoto_Data.csv dodecanol values:", int(vals.notna().sum()), cyc[vals.notna()].value_counts().to_dict())
tot = 0
for f in ("Cycle2Batch3", "Cycle2Batch4", "Cycle2Batch5"):
    t = pd.read_csv(f"{d}/{f}.csv")
    s = t[t["Measurement Type"] == "dodecan-1-ol"]
    tot += len(s)
    print(f, "dodecanol rows:", len(s), "units:", s["Y Units"].unique().tolist())
print("Cycle2Batch3-5 total:", tot)
lng = pd.read_csv(f"{d}/ajinomoto.csv")
print("ajinomoto.csv (Cycle 1 long) dodecanol rows:", int(lng["Measurement Type"].str.contains("odecan-1-ol|odecanol", case=False).sum()))
