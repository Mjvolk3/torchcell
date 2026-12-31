# experiments/052-ecoli-multitask-cgt/scripts/report_tables_query_052.py
# [[experiments.052-ecoli-multitask-cgt.scripts.report_tables_query_052]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/052-ecoli-multitask-cgt/scripts/report_tables_query_052
"""LaTeX table bodies of the experiment 052 query, from the result files and nothing else.

Every number comes from ``results/query_census_052.json`` and
``results/cell_census_052.csv``, both written by ``query_census_052.py``, so a table that
disagrees with the served graph cannot survive a regeneration, and a table whose source
has not been produced yet prints its own absence instead of a plausible blank.

Fragments written into ``notes-tex/multimodal/052-ecoli-multitask-cgt/tables/``:

``query_blocks_table.tex``      one row per block: citation, layer, phenotype class,
                                label and width, medium, served, returned single-gene,
                                wild type, distinct genes, genes in iML1515.
``label_set_census_table.tex``  the gene axis: genes by number of label sets held, by
                                layer, with the iML1515 and gene-token share of each.
``tables_provenance.json``      the sha256 of every input the fragments were built from.

The fragments are bare ``tabular`` environments carrying a ``%% SOURCE:`` line, as the
043 primer's are; the caption and the float belong to the document, which is written by
hand. Column widths sum under the 182 mm text block of the note PDF look.

    python experiments/052-ecoli-multitask-cgt/scripts/report_tables_query_052.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import os.path as osp
import sys
from collections import Counter

from dotenv import load_dotenv

load_dotenv()

HERE = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, HERE)
from generate_052_cql import CITATION_KEYS  # noqa: E402

EXPERIMENT = "052-ecoli-multitask-cgt"
RESULTS = osp.join(HERE, "..", "results")
REPO = osp.dirname(osp.dirname(osp.dirname(osp.abspath(HERE))))
TABLES = osp.join(REPO, "notes-tex", "multimodal", EXPERIMENT, "tables")
SOURCE = f"%% SOURCE: experiments/{EXPERIMENT}/scripts/report_tables_query_052.py\n"

#: Phenotype class of each block, as the served ``PhenotypicFeature`` node labels it,
#: written as words so the cell wraps: ``EnvironmentResponsePhenotype`` is one
#: unbreakable box three millimeters wider than any column this table can afford.
PHENOTYPE_CLASS: dict[str, str] = {
    "MetabolomeRapp2026Dataset": "Metabolite",
    "GrowthAucRapp2026Dataset": "Fitness",
    "TargetedMetabolomeRapp2026Dataset": "Metabolite",
    "CrispriGeneFitnessWang2018Dataset": "Environment response",
    "MetabolomeFuhrer2017Dataset": "Metabolite",
    "GrowthRateCampos2018Dataset": "Environment response",
    "MorphologyCampos2018Dataset": "Bacterial morphology",
    "GrowthYieldBaba2006Dataset": "Environment response",
    "GeneEssentialityBaba2006Dataset": "Gene essentiality",
}
LAYER_NAME = {"crispri": "CRISPRi", "keio": "Keio deletion"}


def latex(text: str) -> str:
    """Escape the characters a medium name or an ion name brings into LaTeX."""
    for old, new in (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ):
        text = text.replace(old, new)
    return text


def number(value: int) -> str:
    """A thousands-separated integer in the form the other notes-tex tables use."""
    return f"{value:,}".replace(",", "{,}")


def missing(what: str, source: str) -> str:
    r"""A fragment that states an absence instead of implying a measurement."""
    return (
        f"\\textbf{{{what}: NOT MEASURED.}} The generating script has not written "
        f"\\texttt{{{latex(osp.basename(source))}}} yet.\n"
    )


def short_medium(name: str) -> str:
    r"""The medium without its formulation and without its parenthetical attributions.

    A served medium name carries the whole recipe and the paper it came from (``M9
    glucose (Rapp 2026): 7.52 g/L Na2HPO4 2H2O, ...``), which is right in the record and
    far too long for a table cell. What is kept is the part before the colon with every
    parenthesized group removed, which is the medium as a reader names it; the full
    string stays in the census JSON. Cutting at the first parenthesis instead would turn
    Campos's medium into ``M9 with 0.1\%``, which names nothing.
    """
    name = name.split(":")[0]
    while "(" in name and ")" in name:
        name = name[: name.index("(")] + name[name.index(")") + 1 :]
    name = " ".join(name.split()).replace(" ,", ",").replace(" ;", ";")
    return name.strip(" ,;")


def breakable(key: str) -> str:
    r"""A citation key with a zero-width break before each capital, so it wraps.

    ``\\texttt`` does not hyphenate, so a 38-character key is one unbreakable box that
    runs out of its column; the capitals are where the key reads as words anyway. A
    break goes before a capital only when a lowercase letter follows it, so an acronym
    stays whole: breaking on every capital turned ``CRISPRi`` into seven pieces. A break
    also goes before the year, which is what keeps ``ColiCRISPRi2026`` inside a 24 mm
    column.
    """
    parts: list[str] = []
    current = ""
    for index, character in enumerate(key):
        starts_word = (
            character.isupper()
            and current
            and index + 1 < len(key)
            and key[index + 1].islower()
        ) or (character.isdigit() and current and not current[-1].isdigit())
        if starts_word:
            parts.append(current)
            current = character
        else:
            current += character
    parts.append(current)
    return "\\hspace{0pt}".join(latex(part) for part in parts)


def query_blocks_table(census: dict) -> str:
    """One row per query block, with its served and returned accounting."""
    # The eleven columns must fit the 182 mm text block of the note PDF look. The six
    # free-text columns sum to 115 mm, the five numeric ones to about 45 mm with their
    # headers stacked, and \tabcolsep at 3 pt with @{} on the outside adds 21 mm.
    widths = [
        ("p{18mm}", "Dataset"),
        ("p{24mm}", "Citation key"),
        ("p{12mm}", "Layer"),
        ("p{17mm}", "Phenotype class"),
        ("p{21mm}", "Label, width"),
        ("p{23mm}", "Medium, temperature"),
        ("r", "Served"),
        ("r", "\\shortstack[r]{Single\\\\gene}"),
        ("r", "\\shortstack[r]{Wild\\\\type}"),
        ("r", "Genes"),
        ("r", "\\shortstack[r]{In\\\\iML1515}"),
    ]
    spec = (
        "@{}"
        + "".join(
            w if w == "r" else f">{{\\raggedright\\arraybackslash}}{w}"
            for w, _ in widths
        )
        + "@{}"
    )
    lines = [
        "{\\footnotesize\\setlength{\\tabcolsep}{3pt}",
        f"\\begin{{tabular}}{{{spec}}}",
        "\\toprule",
        " & ".join(head for _, head in widths) + " \\\\",
        "\\midrule",
    ]
    for block in census["datasets"]:
        # An escaped underscore is not a break point, so ``environment_response`` is
        # one box wider than any column here; a zero-width space after it lets the
        # label wrap where it reads as two words.
        label = latex(block["label_name"]).replace("\\_", "\\_\\hspace{0pt}")
        width = (
            str(block["label_width_mode"])
            if block["label_width_min"] == block["label_width_max"]
            else f"{block['label_width_min']}--{block['label_width_max']}"
        )
        media = "; ".join(sorted({short_medium(m) for m in block["media"]}))
        temperature = ", ".join(f"{t:g}" for t in block["temperature_celsius"])
        lines.append(
            " & ".join(
                [
                    latex(block["short_name"]),
                    f"\\texttt{{{breakable(CITATION_KEYS[block['dataset']])}}}",
                    LAYER_NAME[block["layer"]],
                    PHENOTYPE_CLASS[block["dataset"]],
                    f"{label}, {width}",
                    f"{latex(media)}, {temperature} C",
                    number(block["served"]),
                    number(block["single_gene_records"]),
                    number(block["wild_type_records"]),
                    number(block["distinct_genes_resolved"]),
                    number(block["genes_in_iml1515"]),
                ]
            )
            + " \\\\"
        )
    total_served = sum(block["served"] for block in census["datasets"])
    total_single = sum(block["single_gene_records"] for block in census["datasets"])
    total_wild = sum(block["wild_type_records"] for block in census["datasets"])
    lines += [
        "\\midrule",
        " & ".join(
            [
                "Union",
                "",
                "",
                "",
                "",
                "",
                number(total_served),
                number(total_single),
                number(total_wild),
                number(census["genes_total"]),
                number(census["iml1515_covered"]),
            ]
        )
        + " \\\\",
        "\\bottomrule",
        "\\end{tabular}}",
        "",
    ]
    return "\n".join(lines)


def label_set_census_table(census: dict, cells: str) -> str:
    """Genes by how many label sets hold them, split by layer, with the two references."""
    with open(cells) as handle:
        rows = list(csv.DictReader(handle))
    by_held: dict[int, Counter[str]] = {}
    for row in rows:
        held = int(row["n_label_sets"])
        by_held.setdefault(held, Counter())[row["layers"]] += 1
    lines = [
        "{\\footnotesize",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Label sets held & Genes & CRISPRi only & Keio only & Both layers & "
        "Share of genes \\\\",
        "\\midrule",
    ]
    total = len(rows)
    for held in sorted(by_held):
        counts = by_held[held]
        genes = sum(counts.values())
        lines.append(
            " & ".join(
                [
                    str(held),
                    number(genes),
                    number(counts["crispri"]),
                    number(counts["keio"]),
                    number(counts["both"]),
                    f"{100 * genes / total:.1f}\\%",
                ]
            )
            + " \\\\"
        )
    layers = census["genes_by_layer"]
    lines += [
        "\\midrule",
        " & ".join(
            [
                "Any",
                number(total),
                number(layers.get("crispri", 0)),
                number(layers.get("keio", 0)),
                number(layers.get("both", 0)),
                "100.0\\%",
            ]
        )
        + " \\\\",
        "\\bottomrule",
        "\\end{tabular}}",
        "",
        "\\smallskip",
        "",
        "{\\footnotesize",
        "\\begin{tabular}{lrr}",
        "\\toprule",
        "Reference gene set & Members & Covered by the query \\\\",
        "\\midrule",
        " & ".join(
            [
                "iML1515 GPR genes that are MG1655 loci",
                number(census["iml1515_genes"]),
                number(census["iml1515_covered"]),
            ]
        )
        + " \\\\",
        " & ".join(
            [
                "MG1655 protein-coding gene tokens",
                number(census["gene_tokens"]),
                number(census["gene_tokens_covered"]),
            ]
        )
        + " \\\\",
        "\\bottomrule",
        "\\end{tabular}}",
        "",
    ]
    return "\n".join(lines)


def sha256(path: str) -> str:
    """The sha256 of one input file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    """Write every fragment, and the provenance of the inputs it read."""
    os.makedirs(TABLES, exist_ok=True)
    census_path = osp.join(RESULTS, "query_census_052.json")
    cells_path = osp.join(RESULTS, "cell_census_052.csv")
    if not osp.exists(census_path):
        fragments = {
            "query_blocks_table.tex": missing("The query blocks", census_path),
            "label_set_census_table.tex": missing("The gene axis", census_path),
        }
    else:
        census = json.load(open(census_path))
        fragments = {
            "query_blocks_table.tex": query_blocks_table(census),
            "label_set_census_table.tex": label_set_census_table(census, cells_path),
        }
    for name, body in fragments.items():
        path = osp.join(TABLES, name)
        with open(path, "w") as handle:
            handle.write(SOURCE + body)
        state = "NOT MEASURED" if "NOT MEASURED" in body else "written"
        print(f"{state:<12} {osp.abspath(path)}")
    provenance = {
        "generated_by": f"experiments/{EXPERIMENT}/scripts/report_tables_query_052.py",
        "inputs_sha256": {
            osp.relpath(path, osp.dirname(osp.dirname(HERE))): sha256(path)
            for path in (census_path, cells_path)
            if osp.exists(path)
        },
    }
    path = osp.join(TABLES, "tables_provenance.json")
    with open(path, "w") as handle:
        json.dump(provenance, handle, indent=1)
    print(f"written      {osp.abspath(path)}")


if __name__ == "__main__":
    main()
