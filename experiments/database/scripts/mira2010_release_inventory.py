"""G3 inventory of the Mira 2010 release (si/si1.xls, Table S1).

Counts per-record rows: a row carries a gene and a '+' or '++' susceptibility
call; rows with a blank call are functional-category headings or notes.
Usage: python mira2010_release_inventory.py <path to si1.xls>
"""

import collections
import sys

import xlrd


def main(path: str) -> None:
    sheet = xlrd.open_workbook(path).sheet_by_index(0)
    rows = [sheet.row_values(r) for r in range(5, sheet.nrows)]
    calls = [r for r in rows if r[2] in ("+", "++")]
    print("worksheet rows after header:", len(rows))
    print("gene rows with a call:", len(calls))
    print("by call:", dict(collections.Counter(r[2] for r in calls)))
    print("distinct genes (case-folded):", len({r[0].upper() for r in calls}))
    print("blank-call rows (headings or notes):", len(rows) - len(calls))


if __name__ == "__main__":
    main(sys.argv[1])
