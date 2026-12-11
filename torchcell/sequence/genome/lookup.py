# torchcell/sequence/genome/lookup.py
# [[torchcell.sequence.genome.lookup]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/sequence/genome/lookup.py
# Test file: tests/torchcell/sequence/genome/test_lookup.py
"""Find a strain's public genome by name, and say whether it is annotated.

Two documented sources, both read with plain GETs through the injected ``get``:

- **NCBI Datasets v2** (``api.ncbi.nlm.nih.gov/datasets/v2``), the genome dataset
  report of a taxon filtered by search text. A report is kept only when its
  ``organism.infraspecific_names.strain`` IS the name asked for, or names it as a
  substrain (``K-12 substr. DH10B``, :func:`label_names`), compared ignoring case,
  punctuation and the Greek spelling of a letter (:func:`strain_key`; ``DH10β`` is
  searched and matched as ``DH10B``); the search itself is fuzzy (``W303`` also
  returns ``W303-G49``) and a fuzzy hit is counted, never used. Whether a kept
  assembly is annotated is then MEASURED on its own FTP directory: its
  ``md5checksums.txt`` lists ``*_genomic.fna.gz``, and the ``*_genomic.gff.gz`` it
  lists is fetched and its ``gene`` rows counted. A GFF with no gene row is not an
  annotation: the Princeton W303 assembly (GCA_002163515.1) ships one holding 21
  ``region`` and 3 ``sequence_feature`` rows (measured 2026-12-08). The report's
  ``annotation_info`` is not trusted either way, because the files the deposit
  fetches are the directory's.
- **Spellings the tier holds.** NCBI's search is literal about separators
  (``EthanolRed`` does not find ``Ethanol Red``, nor ``L1374`` find ``L_1374``), so
  :func:`lookup` also searches each spelling in ``spellings``, which must differ from
  the name asked for only in spaces, hyphens, underscores or dots between the same
  alphanumeric runs (:func:`same_spelling`). :func:`held_spellings` reads such
  spellings off the tier's deposited sets (the manifest's strain and the strain its
  NCBI assembly report states). No looser match is made.
- **Known author sites** (``database/genome_sites/<name>.json``, a :class:`KnownSite`
  each), for assemblies NCBI holds without annotation and the authors release with
  one. The first row is the Yue 2017 PacBio page. A site lists its strains per
  species; a strain's files are the ones the site's index page links, and its GFF
  is fetched and its ``gene`` rows counted the same way.

:func:`lookup` classifies what the two return, and never chooses between rivals:

- ``annotated``: exactly one source has a FASTA and a GFF with gene rows. That one
  is the genome.
- ``several_annotated``: more than one does. Which assembly is the strain's reference
  is the owner's decision, so the candidates are listed and nothing is fetched.
- ``fasta_only``: assemblies exist and none has a gene annotation (the backlog case:
  the annotation has to be developed).
- ``none``: no public assembly carries the strain's name.

Nothing here writes to the tier; :mod:`torchcell.sequence.genome.provision` deposits
the source :func:`source_for` builds from the chosen candidate.
"""

from __future__ import annotations

import gzip
import json
import re
from collections.abc import Callable
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal
from urllib.parse import quote, urlencode

from pydantic import BaseModel, ConfigDict, Field

from torchcell.sequence.genome.provision import (
    MD5_LISTING,
    NCBI_FASTA_SUFFIX,
    NCBI_GFF_SUFFIX,
    AuthorSiteMember,
    AuthorSiteSource,
    NcbiAssemblySource,
    direct_get,
    ncbi_directory_url,
    ncbi_stem,
    pin_author_site,
    published_md5s,
    separator_key,
)
from torchcell.sequence.genome.registry import (
    MANIFEST_FILENAME,
    GenomeManifest,
    genomes_root,
)

REPO: Final = Path(__file__).resolve().parents[3]
SITES_DIR: Final = REPO / "database" / "genome_sites"
DATASETS_API: Final = "https://api.ncbi.nlm.nih.gov/datasets/v2"
PAGE_SIZE: Final = 200

Get = Callable[[str], bytes]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


OrganismLabel = Literal["E. coli", "P. putida", "S. cerevisiae"]


class Organism(_Frozen):
    """One organism of the candidate tables, under each name the tier uses for it."""

    slug: str = Field(description="The onboarding candidate's organism.")
    label: OrganismLabel = Field(
        description="The candidate table's and the host table's label."
    )
    binomial: str
    taxon: int = Field(description="NCBI Taxonomy id of the species.")
    set_prefix: str = Field(description="How the species' assembly-set ids start.")


ORGANISMS: Final[dict[str, Organism]] = {
    o.slug: o
    for o in (
        Organism(
            slug="scerevisiae",
            label="S. cerevisiae",
            binomial="Saccharomyces cerevisiae",
            taxon=4932,
            set_prefix="scerevisiae",
        ),
        Organism(
            slug="ecoli",
            label="E. coli",
            binomial="Escherichia coli",
            taxon=562,
            set_prefix="ecoli",
        ),
        Organism(
            slug="pputida",
            label="P. putida",
            binomial="Pseudomonas putida",
            taxon=303,
            set_prefix="pputida",
        ),
    )
}


#: Greek letters a paper writes in a strain name, to the Latin letter the strain's
#: name is spelled with everywhere else. One entry per letter whose equivalence a
#: source states: "DH10β" (Jervis 2019, #1623) is DH10B, the name Durfee et al.
#: 2008 give the strain in the title of its genome paper ("The complete genome
#: sequence of Escherichia coli DH10B") and NCBI gives its assembly
#: (sub_strain="DH10B", GCA_000019425.1). A letter not listed is kept as written.
#: Small beta (U+03B2) and capital beta (U+0392, which prints like a Latin B).
GREEK_TO_LATIN: Final = MappingProxyType({"\u03b2": "B", "\u0392": "B"})
_GREEK_TABLE: Final[dict[int, str]] = {
    ord(letter): latin for letter, latin in GREEK_TO_LATIN.items()
}


def latin_spelling(name: str) -> str:
    """``name`` with each Greek letter of :data:`GREEK_TO_LATIN` spelled in Latin.

    The spelling the NCBI search is sent and the one :func:`strain_key` compares, so
    ``DH10β`` is searched and matched as ``DH10B``.
    """
    return name.translate(_GREEK_TABLE)


def strain_key(name: str) -> str:
    """A strain name compared ignoring case, punctuation, whitespace and the Greek
    spelling of a letter (:func:`latin_spelling`).
    """
    return re.sub(r"[\W_]+", "", latin_spelling(name)).casefold()


#: NCBI's label for a substrain: ``<strain> substr. <substrain>``, as in "K-12 substr.
#: DH10B" (GCA_000019425.1) and "K-12 substr. MG1655" (GCA_000005845.2).
_SUBSTRAIN: Final = re.compile(r"(?P<strain>.+?)\s+substr\.\s+(?P<substrain>.+)")


def label_names(label: str) -> tuple[str, ...]:
    """The strain names an NCBI strain label states: the label, and for a substrain
    label (:data:`_SUBSTRAIN`) the substrain it names.

    "K-12 substr. DH10B" names the K-12 substrain DH10B, so a lookup of ``DH10B`` keeps
    it. The lineage alone ("K-12") is not returned: it names every K-12 substrain.
    """
    found = _SUBSTRAIN.fullmatch(label.strip())
    return (label,) if found is None else (label, found.group("substrain"))


def same_spelling(name: str, other: str) -> bool:
    """Whether two strain names differ only in spaces, hyphens, underscores or dots
    between the same alphanumeric runs (``EthanolRed`` and ``Ethanol Red``,
    ``UWOPS05_217_3`` and ``UWOPS05-217.3``, ``L1374`` and ``L_1374``).
    """
    return separator_key(name) == separator_key(other)


#: How an NCBI assembly report states its strain.
_REPORT_STRAIN: Final = re.compile(r"# Infraspecific name:\s+strain=(?P<strain>.+)")


def held_spellings(
    strain: str, organism: Organism, data_root: str | None = None
) -> tuple[str, ...]:
    """The other spellings of ``strain`` the tier's deposited sets of ``organism`` use.

    Read off each set's manifest (``strain_or_population``) and the strain its NCBI
    assembly report states (``*_assembly_report.txt`` beside it); a spelling is kept
    when it is :func:`same_spelling` as ``strain`` and not ``strain`` itself. These
    are only search texts: the set a search lands on is recognized and verified by
    :func:`provision.deposited_set` and the deposit's sha256 values, so the manifest
    is read as JSON for one key, as there.
    """
    root = Path(genomes_root(data_root))
    found: set[str] = set()
    for path in sorted(root.glob(f"{organism.set_prefix}_*/{MANIFEST_FILENAME}")):
        found.add(str(json.loads(path.read_text())["strain_or_population"]))
        for report in sorted(path.parent.glob("*_assembly_report.txt")):
            stated = _REPORT_STRAIN.search(report.read_text())
            if stated is not None:
                found.add(stated["strain"].strip())
    return tuple(sorted(s for s in found if s != strain and same_spelling(s, strain)))


def set_name_part(text: str) -> str:
    """A strain or assembly name as a part of an assembly-set id.

    Letters, digits, ``.`` and ``-`` are kept; a space becomes ``_`` and a parenthesis
    or any other character ``-``, with repeats and ends trimmed, so ``BL21(DE3)`` is
    ``BL21-DE3`` and ``Y55 Assembly v2`` is ``Y55_Assembly_v2`` (the ids the tier
    already uses).
    """
    part = re.sub(r"[^\w.\- ]+", "-", text.strip()).replace(" ", "_")
    return re.sub(r"-{2,}", "-", part).strip("-_")


class SiteLayout(_Frozen):
    """One member an author site releases per strain: where, and what it is."""

    directory: str
    suffix: str
    role: str


class KnownSite(_Frozen):
    """An author-hosted release that holds annotated assemblies NCBI does not."""

    name: str = Field(pattern=r"^[a-z0-9]+$", description="Ends the set ids it gives.")
    citation_key: str
    source: str
    release: str
    index_url: str = Field(description="The page that links every member file.")
    base_url: str
    strains: dict[str, tuple[str, ...]] = Field(
        description="Binomial to the strain names the site releases for that species, "
        "each spelled as the site's file names spell it."
    )
    layout: tuple[SiteLayout, ...] = Field(min_length=1)
    gff_directory: str = Field(description="The layout directory of the genome GFF.")
    notes: str

    def member_path(self, strain: str, member: SiteLayout) -> str:
        """One member's path under ``base_url``."""
        return f"{member.directory}/{strain}.{member.suffix}"


def load_sites(directory: Path = SITES_DIR) -> tuple[KnownSite, ...]:
    """Every known site row, in file-name order; a row under another name raises."""
    sites = []
    for path in sorted(directory.glob("*.json")):
        site = KnownSite.model_validate_json(path.read_text())
        if path.stem != site.name:
            raise ValueError(f"{path} holds the site {site.name!r}")
        sites.append(site)
    return tuple(sites)


class AssemblyCandidate(_Frozen):
    """One public assembly that carries the strain's name."""

    origin: Literal["ncbi", "site"]
    strain: str = Field(description="The strain as the source spells it.")
    fasta: bool
    gff: bool = Field(description="The source releases a GFF file for the assembly.")
    gff_genes: int = Field(
        default=0, description='"gene" rows counted in that GFF; 0 with no GFF.'
    )
    accession: str | None = Field(
        default=None, description="NCBI: the accession whose directory was measured."
    )
    assembly_name: str | None = None
    level: str | None = None
    release_date: str | None = None
    submitter: str | None = None
    site: str | None = Field(default=None, description="Site: the KnownSite's name.")
    url: str = Field(description="The directory or index page that was measured.")

    @property
    def annotated(self) -> bool:
        """A FASTA and gene rows on it: the minimum a host must have."""
        return self.fasta and self.gff_genes > 0

    @property
    def label(self) -> str:
        """How a blocker names the candidate."""
        if self.origin == "site":
            return f"{self.site} site ({self.strain})"
        return f"{self.accession} {self.assembly_name} ({self.level}, {self.submitter})"


LookupOutcome = Literal["annotated", "several_annotated", "fasta_only", "none"]


class GenomeLookup(_Frozen):
    """What public sources hold under one strain name, and what that amounts to."""

    strain: str
    organism: str = Field(description="The binomial.")
    outcome: LookupOutcome
    candidates: tuple[AssemblyCandidate, ...]
    chosen: AssemblyCandidate | None = Field(
        description="The one annotated candidate; None for every other outcome."
    )
    other_strains: tuple[str, ...] = Field(
        description="Strain labels the NCBI search returned that are not the name "
        "asked for (or the accession, for a report with no strain label); listed, "
        "never used."
    )
    queries: tuple[str, ...] = Field(description="Every URL that was read.")
    looked_up_on: str

    @property
    def summary(self) -> str:
        """One line for a blocker or a note."""
        listed = "; ".join(c.label for c in self.candidates) or "no assembly"
        return f"{self.strain}: {self.outcome} ({listed})"


def search_url(taxon: int | str, strain: str, page_token: str | None = None) -> str:
    """The Datasets v2 genome report of ``taxon`` filtered by ``strain``.

    ``taxon`` is an NCBI Taxonomy id or a species' scientific name; the endpoint
    takes either.
    """
    params = {
        "filters.search_text": latin_spelling(strain),
        "page_size": str(PAGE_SIZE),
    }
    if page_token:
        params["page_token"] = page_token
    return (
        f"{DATASETS_API}/genome/taxon/{quote(str(taxon))}/dataset_report"
        f"?{urlencode(params)}"
    )


def _reports(
    taxon: int | str, strain: str, get: Get, read: list[str]
) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    token: str | None = None
    while True:
        url = search_url(taxon, strain, token)
        read.append(url)
        page = json.loads(get(url))
        reports.extend(page.get("reports", []))
        token = page.get("next_page_token")
        if not token:
            return reports


def gene_rows(gff_gz: bytes) -> int:
    """``gene`` rows of a gzipped GFF3, counted by the type column."""
    rows = 0
    for line in gzip.decompress(gff_gz).decode("utf-8", errors="replace").splitlines():
        if line.startswith("#"):
            continue
        columns = line.split("\t")
        if len(columns) > 2 and columns[2] == "gene":
            rows += 1
    return rows


def _measure(
    accession: str, name: str, get: Get, read: list[str]
) -> tuple[bool, bool, int]:
    """An NCBI assembly directory: lists a genome FASTA, lists a GFF, its gene rows."""
    directory = ncbi_directory_url(accession, name)
    read.append(f"{directory}/{MD5_LISTING}")
    listed = published_md5s(get(read[-1]).decode())
    stem = ncbi_stem(accession, name)
    gff = f"{stem}{NCBI_GFF_SUFFIX}" in listed
    genes = 0
    if gff:
        read.append(f"{directory}/{stem}{NCBI_GFF_SUFFIX}")
        genes = gene_rows(get(read[-1]))
    return f"{stem}{NCBI_FASTA_SUFFIX}" in listed, gff, genes


def ncbi_candidates(
    strain: str,
    taxon: int | str,
    get: Get,
    read: list[str],
    spellings: tuple[str, ...] = (),
) -> tuple[tuple[AssemblyCandidate, ...], tuple[str, ...]]:
    """NCBI assemblies whose strain label is ``strain``, each measured on its directory.

    The search runs for ``strain`` and then for each of ``spellings`` (see
    :func:`lookup`). A GenBank assembly and its RefSeq copy are one assembly: the
    GenBank directory is measured first and the RefSeq one only when GenBank holds no
    GFF, so the accession a candidate carries is the directory its files would be
    fetched from. Returns the candidates and the labels of the reports that were not
    the strain.
    """
    wanted = strain_key(strain)
    candidates: list[AssemblyCandidate] = []
    others: list[str] = []
    seen: set[str] = set()
    reports = [
        report
        for text in (strain, *spellings)
        for report in _reports(taxon, text, get, read)
    ]
    for report in reports:
        accession = str(report["accession"])
        paired = report.get("paired_accession")
        pair = tuple(sorted(a for a in (accession, paired) if a))
        if pair[0] in seen:
            continue
        seen.add(pair[0])
        label = report["organism"].get("infraspecific_names", {}).get("strain")
        if label is None or wanted not in {strain_key(n) for n in label_names(label)}:
            others.append(label or accession)
            continue
        info = report["assembly_info"]
        name = str(info["assembly_name"])
        measured = accession
        fasta, gff, genes = _measure(accession, name, get, read)
        for other in pair:
            if not genes and other != accession:
                found = _measure(other, name, get, read)
                if found[2]:
                    measured, (fasta, gff, genes) = other, found
        candidates.append(
            AssemblyCandidate(
                origin="ncbi",
                strain=label,
                fasta=fasta,
                gff=gff,
                gff_genes=genes,
                accession=measured,
                assembly_name=name,
                level=info.get("assembly_level"),
                release_date=info.get("release_date"),
                submitter=info.get("submitter"),
                url=ncbi_directory_url(measured, name),
            )
        )
    return tuple(candidates), tuple(others)


def site_candidates(
    strain: str, binomial: str, sites: tuple[KnownSite, ...], get: Get, read: list[str]
) -> tuple[AssemblyCandidate, ...]:
    """Known-site assemblies of ``strain``, each measured on the site's index page."""
    wanted = strain_key(strain)
    candidates = []
    for site in sites:
        spelled = next(
            (s for s in site.strains.get(binomial, ()) if strain_key(s) == wanted), None
        )
        if spelled is None:
            continue
        read.append(site.index_url)
        index = get(site.index_url).decode()
        linked = {
            member.directory: site.member_path(spelled, member) in index
            for member in site.layout
        }
        genes = 0
        if linked[site.gff_directory]:
            gff_member = next(
                m for m in site.layout if m.directory == site.gff_directory
            )
            read.append(f"{site.base_url}/{site.member_path(spelled, gff_member)}")
            genes = gene_rows(get(read[-1]))
        candidates.append(
            AssemblyCandidate(
                origin="site",
                strain=spelled,
                fasta=any(
                    linked[m.directory] and m.suffix.endswith("genome.fa.gz")
                    for m in site.layout
                ),
                gff=linked[site.gff_directory],
                gff_genes=genes,
                site=site.name,
                url=site.index_url,
            )
        )
    return tuple(candidates)


def lookup(
    strain: str,
    organism: Organism,
    *,
    looked_up_on: str,
    get: Get = direct_get,
    sites: tuple[KnownSite, ...] | None = None,
    species: str | None = None,
    spellings: tuple[str, ...] = (),
) -> GenomeLookup:
    """Every public assembly carrying ``strain``'s name, classified.

    ``spellings`` are other spellings of the same name NCBI is also searched under
    (:func:`held_spellings` finds the ones the tier uses); each must be
    :func:`same_spelling` as ``strain``, and one that is not raises.

    ``species`` is the binomial a source states for the strain when it is not the
    candidate table's organism (an S. paradoxus isolate in a yeast panel). NCBI is
    then searched under that species by its name and the known sites under that
    binomial, so a strain of another species is never reported as having no
    assembly because it was looked for under the wrong taxon.
    """
    other = [s for s in spellings if not same_spelling(s, strain)]
    if other:
        raise ValueError(
            f"{other} differ from {strain!r} in more than spaces, hyphens, "
            "underscores or dots"
        )
    read: list[str] = []
    binomial = species or organism.binomial
    taxon: int | str = organism.taxon if binomial == organism.binomial else binomial
    found, others = ncbi_candidates(strain, taxon, get, read, spellings)
    known = load_sites() if sites is None else sites
    candidates = (*found, *site_candidates(strain, binomial, known, get, read))
    annotated = [c for c in candidates if c.annotated]
    outcome: LookupOutcome
    if len(annotated) == 1:
        outcome = "annotated"
    elif annotated:
        outcome = "several_annotated"
    elif candidates:
        outcome = "fasta_only"
    else:
        outcome = "none"
    return GenomeLookup(
        strain=strain,
        organism=binomial,
        outcome=outcome,
        candidates=candidates,
        chosen=annotated[0] if outcome == "annotated" else None,
        other_strains=others,
        queries=tuple(read),
        looked_up_on=looked_up_on,
    )


def assembly_set_id(candidate: AssemblyCandidate, organism: Organism) -> str:
    """The set id a candidate is deposited under: species, strain, then the release."""
    release = candidate.site if candidate.origin == "site" else candidate.assembly_name
    return "_".join(
        (
            organism.set_prefix,
            set_name_part(candidate.strain),
            set_name_part(str(release)),
        )
    )


def source_url(candidate: AssemblyCandidate, sites: tuple[KnownSite, ...]) -> str:
    """What a deposited set's manifest records as ``source_url`` for this candidate."""
    if candidate.origin == "site":
        return next(s for s in sites if s.name == candidate.site).base_url
    return candidate.url


def source_for(
    candidate: AssemblyCandidate,
    organism: Organism,
    *,
    found_by: str,
    staging_root: Path,
    get: Get = direct_get,
    sites: tuple[KnownSite, ...] | None = None,
) -> NcbiAssemblySource | AuthorSiteSource:
    """The provisioning source of an annotated candidate.

    An NCBI candidate needs nothing but its accession and name. A site candidate is
    fetched here, once, so that each member is pinned by the sha256 measured
    (:func:`torchcell.sequence.genome.provision.pin_author_site`); the staged files
    are the ones the deposit then copies.
    """
    if not candidate.annotated:
        raise ValueError(f"{candidate.label} is not annotated; nothing to deposit")
    assembly_set = assembly_set_id(candidate, organism)
    if candidate.origin == "ncbi":
        return NcbiAssemblySource(
            assembly_set=assembly_set,
            organism=organism.binomial,
            strain=candidate.strain,
            source=f"NCBI GenBank ({candidate.assembly_name})",
            release=f"{candidate.release_date} ({candidate.accession})",
            accession=str(candidate.accession),
            assembly_name=str(candidate.assembly_name),
            notes=(
                f"{found_by}. The one assembly with strain={candidate.strain} whose "
                f"directory lists a genome FASTA and a GFF3: {candidate.label}. "
                "Deposited by the onboarding pipeline's host stage. No GO file."
            ),
        )
    site = next(
        s
        for s in (load_sites() if sites is None else sites)
        if s.name == candidate.site
    )
    return pin_author_site(
        assembly_set=assembly_set,
        organism=organism.binomial,
        strain=candidate.strain,
        source=site.source,
        release=site.release,
        citation_key=site.citation_key,
        base_url=site.base_url,
        layout=tuple(
            (site.member_path(candidate.strain, member), member.role)
            for member in site.layout
        ),
        notes=(
            f"{found_by}. {site.notes} The page lists no checksum: each sha256 was "
            "measured at this first retrieval and is pinned in the set's source row."
        ),
        staged=staging_root / assembly_set,
        get=get,
    )


def adopted_source(
    manifest: GenomeManifest,
    candidate: AssemblyCandidate,
    organism: Organism,
    sites: tuple[KnownSite, ...],
) -> NcbiAssemblySource | AuthorSiteSource:
    """The source of a set the tier ALREADY holds, read off its own manifest.

    For a set deposited before by-name lookup existed, which the lookup then lands on.
    The set keeps its id; an author-site member's pin is the sha256 its manifest
    records, the digest that deposit measured.
    """
    if candidate.origin == "ncbi":
        return NcbiAssemblySource(
            assembly_set=manifest.assembly_set,
            organism=organism.binomial,
            strain=candidate.strain,
            source=manifest.source,
            release=manifest.release,
            accession=str(candidate.accession),
            assembly_name=str(candidate.assembly_name),
            notes=manifest.notes or "",
        )
    site = next(s for s in sites if s.name == candidate.site)
    return AuthorSiteSource(
        assembly_set=manifest.assembly_set,
        organism=organism.binomial,
        strain=candidate.strain,
        source=manifest.source,
        release=manifest.release,
        citation_key=site.citation_key,
        base_url=site.base_url,
        members=tuple(
            AuthorSiteMember(
                site_path=str(record.source).removeprefix(f"{site.base_url}/"),
                role=str(record.role),
                sha256=record.sha256,
            )
            for record in manifest.files
        ),
        notes=manifest.notes or "",
    )
