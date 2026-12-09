# experiments/database/scripts/laser_publication_tables
# [[experiments.database.scripts.laser_publication_tables]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/laser_publication_tables

r"""
LaTeX tables for notes-tex/database/laser-publications.

Reads the manifest written by `laser_publication_manifest.py`
(experiments/database/results/laser/laser_publications.csv) and writes every
file under notes-tex/database/laser-publications/tables/:

    counts.tex          \newcommand macros for each number the prose quotes
    t1-summary.tex      papers, designs and identifiers by organism
    t2-journals.tex     the journals with the most curated papers
    t3-ecoli.tex        E. coli papers with an arrayed panel, most strains first
    t4-yeast.tex        S. cerevisiae papers with an arrayed panel
    t5-pooled.tex       pooled-method papers that built 1,000 strains or more
    t6-ecoli-all.tex    every E. coli paper with its links
    t7-yeast-all.tex    every S. cerevisiae paper with its links

Usage:
    python experiments/database/scripts/laser_publication_tables.py
"""

import os
import os.path as osp
import unicodedata

import pandas as pd
from dotenv import load_dotenv

load_dotenv()
EXPERIMENT_ROOT = os.environ["EXPERIMENT_ROOT"]

SCRIPT = "experiments/database/scripts/laser_publication_tables.py"
CSV_PATH = osp.join(
    EXPERIMENT_ROOT, "database", "results", "laser", "laser_publications.csv"
)
ON_HAND_PATH = osp.join(
    EXPERIMENT_ROOT, "database", "results", "publications_on_hand.csv"
)
TABLES_DIR = osp.join(
    osp.dirname(EXPERIMENT_ROOT),
    "notes-tex",
    "database",
    "laser-publications",
    "tables",
)
GENERATED = f"%% GENERATED FILE -- do not hand-edit.\n%% SOURCE: {SCRIPT}\n"

MAX_AUTHORS = 6
ARRAYED_MIN_STRAINS = 20
POOLED_MIN_STRAINS = 1000
TOP_JOURNALS = 10
ORGANISMS = {
    "ecoli": ("escherichia coli", r"\emph{E.~coli}", "designs_ecoli"),
    "yeast": (
        "saccharomyces cerevisiae",
        r"\emph{S.~cerevisiae}",
        "designs_scerevisiae",
    ),
}

ASCII_TEX = {
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "\\": r"\textbackslash{}",
}
# Characters with no canonical decomposition into a base letter and an accent.
SPECIAL_TEX = {
    "\xa0": " ",
    "ø": r"\o{}",
    "Ø": r"\O{}",
    "æ": r"\ae{}",
    "ı": r"\i{}",
    "α": r"$\alpha$",
    "β": r"$\beta$",
    "γ": r"$\gamma$",
    "ω": r"$\omega$",
    "₁": r"$_1$",
    "₂": r"$_2$",
    "₄": r"$_4$",
}
ACCENT_TEX = {
    "\u0301": r"\'",
    "\u0300": r"\`",
    "\u0308": r"\"",
    "\u0303": r"\~",
    "\u0302": r"\^",
    "\u030a": r"\r",
    "\u0327": r"\c",
    "\u030c": r"\v",
    "\u0304": r"\=",
}


def tex_escape(s: str) -> str:
    """ASCII specials escaped; every other character written as its LaTeX form.

    An unmapped character raises KeyError: the document is typeset in T1 Latin
    Modern and a silently dropped glyph would misprint an author's name.
    """
    out = []
    for ch in s:
        if ch in ASCII_TEX:
            out.append(ASCII_TEX[ch])
        elif ord(ch) < 128:
            out.append(ch)
        elif ch in SPECIAL_TEX:
            out.append(SPECIAL_TEX[ch])
        else:
            decomposed = unicodedata.normalize("NFD", ch)
            if len(decomposed) != 2:
                raise KeyError(ch)
            out.append(ACCENT_TEX[decomposed[1]] + "{" + decomposed[0] + "}")
    return "".join(out)


def href(url: str, shown: str) -> str:
    return r"\href{" + url.replace("%", r"\%").replace("#", r"\#") + "}{" + shown + "}"


def breakable(s: str) -> str:
    """Escape, then allow a line break after each separator in an identifier."""
    body = tex_escape(s)
    for sep in ("/", ".", r"\_", "-"):
        body = body.replace(sep, sep + r"\allowbreak ")
    return body


def authors_tex(authors: str) -> str:
    names = authors.rstrip(".").split(", ")
    if len(names) > MAX_AUTHORS:
        names = names[:3] + ["et al."] + names[-1:]
    return tex_escape(", ".join(names))


def label(row: pd.Series) -> str:
    """First author and year from Europe PMC; LASER's research group otherwise."""
    if row.epmc_found:
        first = str(row.epmc_authors).split(", ")[0].rstrip(".")
        return f"{first.rsplit(' ', 1)[0]} {row.epmc_year}"
    return f"{row.research_group} group {row.laser_year}"


def citation_tex(row: pd.Series) -> str:
    head = r"\textbf{" + tex_escape(label(row)) + r"}\newline "
    if row.epmc_found:
        return str(
            head
            + r"\sourcetext{"
            + authors_tex(row.epmc_authors)
            + ". "
            + tex_escape(row.epmc_title.rstrip("."))
            + r". \emph{"
            + tex_escape(row.epmc_journal)
            + "}} "
            + row.epmc_year
            + "."
        )
    return str(
        head
        + r"\sourcetext{"
        + tex_escape(row.laser_title.rstrip("."))
        + r". \emph{"
        + tex_escape(row.laser_journal)
        + "}} "
        + row.laser_year
        + "."
    )


def links_tex(row: pd.Series) -> str:
    if not row.doi:
        return r"no DOI\newline \sourcetext{" + breakable(row.laser_doi_field) + "}"
    parts = [href(f"https://doi.org/{row.doi}", "doi:" + breakable(row.doi))]
    if row.epmc_pmid:
        parts.append(
            href(
                f"https://pubmed.ncbi.nlm.nih.gov/{row.epmc_pmid}/",
                f"PMID {row.epmc_pmid}",
            )
        )
    if row.epmc_pmcid:
        tag = " (open access)" if row.epmc_open_access else ""
        parts.append(
            href(
                f"https://pmc.ncbi.nlm.nih.gov/articles/{row.epmc_pmcid}/",
                row.epmc_pmcid,
            )
            + tag
        )
    return r"\newline ".join(parts)


def write(name: str, body: str) -> None:
    path = osp.join(TABLES_DIR, name)
    with open(path, "w") as fh:
        fh.write(GENERATED + body)
    print(path)


def longtable(
    colspec: str, header: str, ncols: int, caption: str, label: str, rows: list[str]
) -> str:
    return (
        r"\begin{landscape}"
        + "\n"
        + r"\begingroup"
        + "\n"
        + r"\footnotesize"
        + "\n"
        + r"\setlength{\tabcolsep}{4pt}"
        + "\n"
        + r"\renewcommand{\arraystretch}{1.1}"
        + "\n"
        + r"\begin{longtable}{"
        + colspec
        + "}\n"
        + r"\caption[]{"
        + caption
        + "}\n"
        + r"\label{"
        + label
        + r"}\\"
        + "\n"
        + "\\toprule\n"
        + header
        + " \\\\\n\\midrule\n\\endfirsthead\n"
        + rf"\multicolumn{{{ncols}}}{{@{{}}l}}{{\footnotesize\emph{{Table~\ref{{{label}}}, continued}}}}\\"
        + "\n\\toprule\n"
        + header
        + " \\\\\n\\midrule\n\\endhead\n"
        + "\\bottomrule\n\\endfoot\n"
        + "\n\\addlinespace[3pt]\n".join(rows)
        + "\n\\end{longtable}\n\\endgroup\n\\end{landscape}\n"
    )


PAPER_COLSPEC = r"@{}r@{\hspace{5pt}} L{88mm} L{38mm} L{32mm} L{34mm} r r r@{}"
PAPER_HEADER = (
    r"\textbf{\#} & \textbf{Publication} & \textbf{Links} & \textbf{Products} & "
    r"\textbf{LASER methods} & \textbf{strains built} & \textbf{designs} & "
    r"\textbf{mutations}"
)
COLUMN_NOTE = (
    r" The bold label is the first author and year. \emph{Links} gives the DOI, "
    r"the PubMed record and the PubMed Central copy where Europe PMC lists one. "
    r"\emph{Products} and \emph{LASER methods} are LASER's own tags. "
    r"\emph{Strains built} is LASER's \texttt{total} field, the number of strains "
    r"the curator counted in the paper. \emph{Designs} is the number of strains of "
    r"this organism LASER curated in full, and \emph{mutations} the number of "
    r"genetic changes recorded across them. A red row is a paper already on hand, "
    r"as a dataset loader or as a paper in the mirror, and takes precedence over "
    r"any other shade."
)


def row_shade(number: int, highlighted: bool, on_hand: bool = False) -> str:
    """Even rows are shaded so the eye can hold a row; a highlight keeps its hue.

    Red, for a paper already on hand, takes precedence over yellow.
    """
    if on_hand:
        return r"\rowcolor{laserhave}" if number % 2 else r"\rowcolor{laserhavealt}"
    if highlighted:
        return r"\rowcolor{laserhl}" if number % 2 else r"\rowcolor{laserhlalt}"
    return "" if number % 2 else r"\rowcolor{laserband}"


def paper_rows(df: pd.DataFrame, designs: str, shade: bool = False) -> list[str]:
    """One row per paper; with `shade`, the papers of the ranked table are shaded."""
    rows = []
    for number, (_, r) in enumerate(df.iterrows(), 1):
        in_ranked = not r.pooled_method and r.strains_built >= ARRAYED_MIN_STRAINS
        rows.append(
            row_shade(number, shade and in_ranked, bool(r.on_hand))
            + f"{number} & {citation_tex(r)}{r.on_hand} & {links_tex(r)} & "
            f"{tex_escape(r.products)} & {tex_escape(r.methods)} & "
            f"{r.strains_built:,} & {r[designs]} & {r.mutations} \\\\"
        )
    return rows


def on_hand_tex(loader_files: str, mirror_citation_key: str) -> str:
    """The line under a citation that says how the paper is already on hand."""
    parts = []
    if loader_files:
        names = ", ".join(osp.basename(f) for f in loader_files.split("|"))
        parts.append(r"loader \texttt{" + tex_escape(names) + "}")
    if mirror_citation_key:
        parts.append("paper in the mirror")
    return r"\newline\textbf{On hand:} " + "; ".join(parts) + "." if parts else ""


def ranked(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(
        ["strains_built", "laser_year", "laser_title"], ascending=[False, True, True]
    )


def arrayed(df: pd.DataFrame) -> pd.DataFrame:
    return ranked(df[~df.pooled_method & (df.strains_built >= ARRAYED_MIN_STRAINS)])


def count_macro(name: str, value: int | str) -> str:
    shown = f"{value:,}".replace(",", "{,}") if isinstance(value, int) else value
    return rf"\newcommand{{\laser{name}}}{{{shown}}}" + "\n"


def counts_tex(df: pd.DataFrame, per: dict[str, pd.DataFrame]) -> str:
    out = count_macro("NFiles", len(df))
    out += count_macro("NDoi", int((df.doi != "").sum()))
    out += count_macro("NNoDoi", int((df.doi == "").sum()))
    out += count_macro("NUniqueDoi", int(df.doi[df.doi != ""].nunique()))
    out += count_macro("NEpmc", int(df.epmc_found.sum()))
    out += count_macro("NNotEpmc", int(((df.doi != "") & ~df.epmc_found).sum()))
    out += count_macro("NPmc", int((df.epmc_pmcid != "").sum()))
    out += count_macro("NOpen", int(df.epmc_open_access.sum()))
    out += count_macro(
        "NDesigns", int(df.designs_ecoli.sum() + df.designs_scerevisiae.sum())
    )
    out += count_macro("NBoth", int((df.organism.str.contains(r"\+")).sum()))
    out += count_macro("YearMin", str(df.laser_year.min()))
    out += count_macro("YearMax", str(df.laser_year.max()))
    out += count_macro("NJournalStrings", int(df.journal_key.nunique()))
    out += count_macro("NPooled", int(df.pooled_method.sum()))
    out += count_macro("ArrayedMin", ARRAYED_MIN_STRAINS)
    out += count_macro("PooledMin", POOLED_MIN_STRAINS)
    for key, (_, _, designs) in ORGANISMS.items():
        sub = per[key]
        tag = key.capitalize()
        out += count_macro(f"N{tag}", len(sub))
        out += count_macro(f"N{tag}Designs", int(sub[designs].sum()))
        out += count_macro(f"N{tag}Arrayed", len(arrayed(sub)))
        out += count_macro(f"N{tag}Open", int(sub.epmc_open_access.sum()))
        out += count_macro(f"N{tag}Pooled", int(sub.pooled_method.sum()))
    return out


def summary_tex(df: pd.DataFrame, per: dict[str, pd.DataFrame]) -> str:
    lines = []
    for key, (_, shown, designs) in ORGANISMS.items():
        sub = per[key]
        lines.append(
            f"{shown} & {len(sub)} & {sub[designs].sum()} & {sub.mutations.sum():,} & "
            f"{(sub.doi != '').sum()} & {(sub.epmc_pmcid != '').sum()} & "
            f"{sub.epmc_open_access.sum()} & {len(arrayed(sub))} & "
            f"{sub.laser_year.min()}--{sub.laser_year.max()} \\\\"
        )
    total_designs = df.designs_ecoli.sum() + df.designs_scerevisiae.sum()
    return (
        r"\begin{table}[H]\centering" + "\n" + r"\footnotesize" + "\n"
        r"\caption[]{Papers curated in LASER by host organism. One paper has a design "
        r"in each organism and is counted in both rows, so the paper columns of the "
        r"two rows sum to one more than the total. \emph{Designs} counts the strains "
        r"LASER curated in full and \emph{mutations} the genetic changes recorded "
        r"across them. \emph{DOI} counts the records whose DOI field holds a DOI. "
        r"\emph{PMC id} and \emph{open access} are read from the Europe PMC record of "
        r"that DOI. \emph{Arrayed} counts the papers that built "
        + str(ARRAYED_MIN_STRAINS)
        + r" strains or more and carry no pooled-method tag (Sec.~\ref{sec:ranking}). "
        r"\emph{Years} is the range of publication years LASER records.}"
        r"\label{tab:summary}" + "\n"
        r"\begin{tabular}{lrrrrrrrl}" + "\n" + r"\toprule" + "\n"
        r"& papers & designs & mutations & DOI & PMC id & open access & arrayed & years \\"
        + "\n"
        + r"\midrule"
        + "\n"
        + "\n".join(lines)
        + "\n"
        + r"\midrule"
        + "\n"
        + rf"\textbf{{all}} & {len(df)} & {total_designs} & {df.mutations.sum():,} & "
        f"{(df.doi != '').sum()} & {(df.epmc_pmcid != '').sum()} & "
        f"{df.epmc_open_access.sum()} & {len(arrayed(df))} & "
        f"{df.laser_year.min()}--{df.laser_year.max()} \\\\\n"
        r"\bottomrule" + "\n" + r"\end{tabular}" + "\n" + r"\end{table}" + "\n"
    )


def journals_tex(df: pd.DataFrame, per: dict[str, pd.DataFrame]) -> str:
    top = df.journal_key.value_counts().head(TOP_JOURNALS)
    lines = []
    for key, n in top.items():
        name = df.laser_journal[df.journal_key == key].value_counts().index[0]
        ecoli = (per["ecoli"].journal_key == key).sum()
        yeast = (per["yeast"].journal_key == key).sum()
        lines.append(
            f"\\sourcetext{{{tex_escape(name)}}} & {n} & {ecoli} & {yeast} \\\\"
        )
    return (
        r"\begin{table}[H]\centering" + "\n" + r"\footnotesize" + "\n"
        r"\caption[]{The " + str(TOP_JOURNALS) + r" journals with the most papers "
        r"curated in LASER. Journal names are LASER's own strings, matched after "
        r"lower-casing and replacing an ampersand with \emph{and}; a journal LASER "
        r"spells two other ways is counted in separate rows.}\label{tab:journals}"
        + "\n"
        r"\begin{tabular}{lrrr}" + "\n" + r"\toprule" + "\n"
        r"journal & papers & \emph{E.~coli} & \emph{S.~cerevisiae} \\" + "\n"
        r"\midrule" + "\n" + "\n".join(lines) + "\n"
        r"\bottomrule" + "\n" + r"\end{tabular}" + "\n" + r"\end{table}" + "\n"
    )


def main() -> None:
    df = pd.read_csv(CSV_PATH, dtype=str, keep_default_na=False)
    for column in (
        "strains_built",
        "designs_ecoli",
        "designs_scerevisiae",
        "mutations",
    ):
        df[column] = df[column].astype(int)
    for column in ("pooled_method", "epmc_found", "epmc_open_access"):
        df[column] = df[column] == "True"
    have = pd.read_csv(ON_HAND_PATH, dtype=str, keep_default_na=False)
    have = have[have.source_list == "laser"].set_index("row_key")
    df["on_hand"] = [
        on_hand_tex(have.loader_files[f], have.mirror_citation_key[f])
        if f in have.index
        else ""
        for f in df.laser_file
    ]
    df["journal_key"] = df.laser_journal.str.lower().str.replace("&", "and")
    per = {
        key: df[df.organism.str.contains(name)]
        for key, (name, _, _) in ORGANISMS.items()
    }
    os.makedirs(TABLES_DIR, exist_ok=True)
    write("counts.tex", counts_tex(df, per))
    write("t1-summary.tex", summary_tex(df, per))
    write("t2-journals.tex", journals_tex(df, per))

    for key, name, all_name in (
        ("ecoli", "t3-ecoli.tex", "t6-ecoli-all.tex"),
        ("yeast", "t4-yeast.tex", "t7-yeast-all.tex"),
    ):
        _, shown, designs = ORGANISMS[key]
        sub = per[key]
        write(
            name,
            longtable(
                PAPER_COLSPEC,
                PAPER_HEADER,
                8,
                f"{shown} papers in LASER that built {ARRAYED_MIN_STRAINS} strains or "
                "more and carry no pooled-method tag, most strains built first."
                + COLUMN_NOTE,
                f"tab:{key}",
                paper_rows(arrayed(sub), designs),
            ),
        )
        write(
            all_name,
            longtable(
                PAPER_COLSPEC,
                PAPER_HEADER,
                8,
                f"Every {shown} paper in LASER, most strains built first. Papers "
                "with the same count are ordered by year. A yellow row is a paper of "
                rf"Table~\ref{{tab:{key}}}: {ARRAYED_MIN_STRAINS} strains or more and no "
                "pooled-method tag. Every second row is shaded darker to mark the rows."
                + COLUMN_NOTE,
                f"tab:{key}-all",
                paper_rows(ranked(sub), designs, shade=True),
            ),
        )

    pooled = ranked(df[df.pooled_method & (df.strains_built >= POOLED_MIN_STRAINS)])
    rows = []
    for number, (_, r) in enumerate(pooled.iterrows(), 1):
        host = " and ".join(
            shown for name, shown, _ in ORGANISMS.values() if name in r.organism
        )
        rows.append(
            row_shade(number, False, bool(r.on_hand))
            + f"{number} & {citation_tex(r)}{r.on_hand} & {links_tex(r)} & {host} & "
            f"{tex_escape(r.products)} & {tex_escape(r.methods)} & "
            f"{r.strains_built:,} \\\\"
        )
    write(
        "t5-pooled.tex",
        longtable(
            r"@{}r@{\hspace{5pt}} L{92mm} L{38mm} L{24mm} L{30mm} L{38mm} r@{}",
            r"\textbf{\#} & \textbf{Publication} & \textbf{Links} & \textbf{Host} & "
            r"\textbf{Products} & \textbf{LASER methods} & \textbf{strains built}",
            7,
            f"Papers with a pooled-method tag that built {POOLED_MIN_STRAINS:,} "
            "strains or more, most strains built first. The strain count of these "
            "papers is the size of a mutant or variant population. A red row is a "
            "paper already on hand.",
            "tab:pooled",
            rows,
        ),
    )


if __name__ == "__main__":
    main()
