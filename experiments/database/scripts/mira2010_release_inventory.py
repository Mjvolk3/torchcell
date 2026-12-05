"""G3 inventory of the Mira 2010 release (si/si1.xls, Table S1).

Sorts every row below the header into the three kinds the sheet holds, read
independently of the loader: a blank row (all three cells empty), a functional-class
heading (a 'Gene' cell and no 'Function' text), and a gene row (a 'Gene' token and a
'Function' text). A gene row carries a '+' or '++' susceptibility call or an EMPTY
grade cell; both are released gene rows and both are counted as records.
Usage: python mira2010_release_inventory.py <path to si1.xls>
"""

import collections
import sys

import xlrd


def main(path: str) -> None:
    sheet = xlrd.open_workbook(path).sheet_by_index(0)
    rows = [
        tuple(str(v).strip() for v in sheet.row_values(r)[:3])
        for r in range(5, sheet.nrows)
    ]
    blank = [r for r in rows if not any(r)]
    headings = [r for r in rows if r[0] and not r[1]]
    genes = [r for r in rows if r[0] and r[1]]
    print("worksheet rows after header:", len(rows))
    print("blank rows:", len(blank))
    print("functional-class heading rows:", len(headings))
    print("gene rows (released records):", len(genes))
    print("by grade cell:", dict(collections.Counter(r[2] for r in genes)))
    print("distinct gene tokens (as released):", len({r[0] for r in genes}))
    print("unclassified rows:", len(rows) - len(blank) - len(headings) - len(genes))


if __name__ == "__main__":
    main(sys.argv[1])
