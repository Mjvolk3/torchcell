# torchcell/candidates/gates.py
# [[torchcell.candidates.gates]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/candidates/gates.py
# Test file: tests/torchcell/candidates/test_gates.py
"""Deterministic evaluators for the five candidate gates.

Every function here reads bytes we already hold: a candidate row's fields, the dataset
modules' source, the genomes tier, the literature and raw mirror manifests, a dev store's
LMDB (read-only), the committed compound identity table. Nothing fetches, nothing builds,
and nothing that needs reading a paper is decided here: the agentic halves of G1 (a
borderline aggregation), G3 (which SI file is which table) and G5 (the proposed class) come
in as typed inputs (:class:`SourceKindFinding`, a phenotype class name, an issue number).

What each gate reads:

- **G1** a :class:`SourceKindFinding` when one is recorded for the row
  (:mod:`torchcell.candidates.findings`), else the row's ``status``, ``klass`` and
  ``accession_confirmed``: a row marked as an aggregation without a finding is a borderline
  row and stays ``unmeasured``, as does a row whose accession was never confirmed. An
  aggregation's per-source decomposition (decision 16) is measured by the experiment-036
  audit and folded in by :func:`with_decomposition`; nothing here measures it. An
  unconfirmed accession passes as primary when the values are an admitted article table
  (below).
- **G2** host strains named in the row's text against :data:`HOSTS`, then the genomes tier
  through :func:`torchcell.sequence.genome.registry.resolve`. Readable means the set is in
  the schema's ``BacterialAssemblySet`` vocabulary or is a set a genome class or a loader
  already reads (:data:`READABLE_ASSEMBLY_SETS`; the derived sets since 2026-12-11,
  :mod:`torchcell.sequence.genome.scerevisiae.derived`). Annotated means the set holds a
  gene annotation released with it (:data:`ANNOTATED_ASSEMBLY_SETS`) or one we derived by
  lifting the S288C models onto it (:data:`DERIVED_ANNOTATION_ASSEMBLY_SETS`), and a
  derived one is carried on the host as :class:`G2DerivedAnnotation` with its method,
  its counts and its caveats. G2 checks the strain BACKGROUND only:
  that it resolves to a genomes-tier assembly, or to a declared probabilistic
  representation (the ``haplotype_mosaic`` branch, a segregant panel over its parents).
  It is NOT a per-record gate (owner, 2026-10-12: "the genome is separate.. it doesn't
  gate anything"): an admitted dataset's records are never dropped, refused or failed
  because a released name or position disagrees with that assembly; that comparison is a
  ``report``-class verification finding.
- **G3** the ``si/`` and ``data/`` entries of ``torchcell-library/<key>/manifest.json`` and
  ``torchcell-raw/<key>/manifest.json``, kept apart (#495). When neither lists one, a
  table printed in the article is the release (owner, 2026-12-17) if a committed script
  extracted it from the mirrored ``paper.md`` and the extraction is pinned to the
  manifest's sha256 (:func:`admit_article_table`); G1 and G3 are then measured on it.
- **G4** DOI, accessions and PMID against every module under ``torchcell/datasets`` (G4-key),
  then a released table against a dev store's records on matched samples (G4-value).
  G4 refuses duplicate CONTENT, not a shared identifier: a key another module holds makes
  the value comparison mandatory, and only subsumed values fail (owner, 2026-10-12, #913;
  :func:`g4_result`).
- **G5** the phenotype class against ``torchcell.datamodels.schema`` and compound names
  against ``compound_identity_table.json``, offline (#726).
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import logging
import os.path as osp
import pickle
import re
import subprocess
import zipfile
import zlib
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Final, Literal, get_args

import lmdb
from openpyxl import load_workbook
from pydantic import BaseModel, ConfigDict, Field, model_validator

from torchcell.candidates.host_table import (
    HOST_TOKENS_DIR,
    HostRow,
    load_rows,
    name_pattern,
    row_path,
)
from torchcell.candidates.verdict import (
    G2_GATE,
    AggregationRecord,
    CandidateTable,
    CandidateVerdict,
    CompendiumDerivation,
    G2Branch,
    G2DerivedAnnotation,
    G2Host,
    G2Placement,
    G2Record,
    G4KeyHit,
    G4KeyRecord,
    G4Relation,
    G4ValueMatch,
    G4ValueRecord,
    G5Record,
    GateName,
    GateResult,
    InventoryFile,
    InventoryRecord,
    PlacementKind,
    SheetCount,
    SourceDecomposition,
    SourceKind,
    ZoteroItem,
    worst_g2_outcome,
)
from torchcell.datamodels import schema
from torchcell.datamodels.compound_identity import resolve_compound_identity
from torchcell.literature.manifest import (
    MANIFEST_FILENAME,
    Manifest,
    RetrievalMethod,
    scan_mirror,
)
from torchcell.sequence.genome.derived_annotation import (
    LIFTOFF_VALIDATION,
    DerivedAnnotationRecord,
    MethodValidation,
    mitochondrial_caveats,
)
from torchcell.sequence.genome.lookup import ORGANISMS, strain_key
from torchcell.sequence.genome.provision import (
    SOURCES_DIR,
    GenomeSourceRow,
    load_source_rows,
    source_row_path,
)
from torchcell.sequence.genome.registry import (
    ECOLI_B_BL21_DE3,
    ECOLI_B_REL606,
    ECOLI_K12_BW25113,
    ECOLI_K12_DH10B,
    ECOLI_K12_MG1655,
    ECOLI_K12_W3110,
    HALE2024_3S_VARIANTS,
    PETER2018_1011,
    PKUDRIAVZEVII_SD108,
    PPUTIDA_KT2440,
    SCEREVISIAE_CENPK113_7D,
    SCEREVISIAE_DBVPG6765_YUE2017,
    SCEREVISIAE_DERIVED_ANNOTATION_SETS,
    SCEREVISIAE_RM11_1A,
    SCEREVISIAE_SK1_YUE2017,
    SCEREVISIAE_W303_ASM216351V1,
    SCEREVISIAE_Y12_YUE2017,
    SCEREVISIAE_Y55,
    SCEREVISIAE_YJM320,
    SCEREVISIAE_YJM326,
    SCEREVISIAE_YJM428,
    SCEREVISIAE_YJM470,
    SCEREVISIAE_YJM789,
    SCEREVISIAE_YJM981,
    SCEREVISIAE_YJM1133,
    SCEREVISIAE_YPH499_SCYPH499,
    SGD_S288C_R64,
    GenomeManifest,
    assembly_set_dir,
    load_genome_manifest,
    resolve,
)
from torchcell.verification.report import Provenance
from torchcell.verification.sourced import SourcedValue

log = logging.getLogger(__name__)

REPO: Final = Path(__file__).resolve().parents[2]
DATASETS_DIR: Final = REPO / "torchcell" / "datasets"
LIBRARY_DIR: Final = "torchcell-library"
RAW_DIR: Final = "torchcell-raw"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# --------------------------------------------------------------------------- #
# The candidate row, table-neutral
# --------------------------------------------------------------------------- #
#: Free-text fields scanned for host strain names, per table.
TEXT_FIELDS: Final[dict[str, tuple[str, ...]]] = {
    "bacteria": (
        "citation",
        "genotypes",
        "env",
        "phenotype",
        "seq_basis",
        "modality",
        "why",
        "accession",
        "schema_need",
    ),
    "yeast": (
        "citation",
        "genotypes",
        "env",
        "phenotype",
        "shape",
        "seq_basis",
        "why",
        "accession",
    ),
}

_DOI_URL = re.compile(r"^https?://(?:dx\.)?doi\.org/(.+?)/?$")


class CandidateRow(_Frozen):
    """The fields of either table's ``Candidate`` the gates read."""

    table: CandidateTable
    name: str
    organism: str = Field(description="'S. cerevisiae' for every yeast row")
    status: str
    klass: str
    seq_basis: str
    url: str
    accession: str
    accession_confirmed: bool | None = Field(
        description="the bacteria table's flag; None for the yeast table, which has none"
    )
    text: str = Field(description="the TEXT_FIELDS of the row joined by newlines")

    @property
    def doi(self) -> str | None:
        """The DOI in the row's ``url``, when the url is a doi.org link."""
        match = _DOI_URL.match(self.url.strip())
        return match.group(1) if match else None


def row_from_table(table: CandidateTable, row: BaseModel) -> CandidateRow:
    """Project a table script's ``Candidate`` onto :class:`CandidateRow`."""
    data = row.model_dump()
    return CandidateRow(
        table=table,
        name=data["name"],
        organism=data["organism"] if table == "bacteria" else "S. cerevisiae",
        status=data["status"],
        klass=data["klass"],
        seq_basis=data["seq_basis"],
        url=data["url"],
        accession=data["accession"],
        accession_confirmed=data["accession_confirmed"]
        if table == "bacteria"
        else None,
        text="\n".join(str(data[f]) for f in TEXT_FIELDS[table]),
    )


def find_row(rows: Iterable[CandidateRow], name: str) -> CandidateRow:
    """The row named ``name`` exactly, else the one row whose name starts with it."""
    pool = list(rows)
    exact = [r for r in pool if r.name == name]
    if exact:
        return exact[0]
    prefixed = [r for r in pool if r.name.startswith(name)]
    if len(prefixed) != 1:
        names = ", ".join(repr(r.name) for r in prefixed) or "none"
        raise LookupError(f"row {name!r}: {len(prefixed)} prefix matches ({names})")
    return prefixed[0]


# --------------------------------------------------------------------------- #
# Gate assembly helpers
# --------------------------------------------------------------------------- #
def unmeasured(gate: GateName, reason: str) -> GateResult:
    """A gate that was not evaluated, and why."""
    return GateResult(gate=gate, outcome="unmeasured", reason=reason)


class GateRun(_Frozen):
    """One gate's result plus the record the verdict carries for it (None if none)."""

    result: GateResult
    record: Any = None


class SourceKindFinding(_Frozen):
    """A recorded G1 judgment for one row: the source kind and the quotes that decide it.

    The deterministic G1 cannot tell an aggregation from a transcription off row fields
    alone; a finding is the typed answer, written once from a settled-row module's sourced
    values (:mod:`torchcell.candidates.findings`) or returned by the agentic G1 stage.
    """

    row_name: str
    citation_key: str
    source_kind: SourceKind
    reason: str = Field(min_length=1)
    evidence: tuple[SourcedValue, ...] = Field(min_length=1)
    aggregation: AggregationRecord | None

    @model_validator(mode="after")
    def _aggregation_iff_kind(self) -> SourceKindFinding:
        if (self.source_kind == "aggregation") != (self.aggregation is not None):
            raise ValueError(
                f"{self.row_name}: aggregation record required for, and only for, "
                "an aggregation"
            )
        return self


class G1Run(_Frozen):
    """G1's result, the source kind it settled on, and the aggregation record."""

    result: GateResult
    source_kind: SourceKind | None
    aggregation: AggregationRecord | None


# --------------------------------------------------------------------------- #
# G1 decomposition (plan decision 16): an aggregation's sources, measured elsewhere
# --------------------------------------------------------------------------- #
class DecompositionRecord(_Frozen):
    """One compendium's decomposition as the audit script writes it for the CLI."""

    citation_key: str = Field(min_length=1)
    sources: tuple[SourceDecomposition, ...] = Field(min_length=1)


def read_decompositions(path: Path) -> dict[str, DecompositionRecord]:
    """The ``decompositions`` list of an audit results file, keyed by citation key.

    The file is ``aggregation_decomposition_audit.json`` of experiment 036; only its
    ``decompositions`` key is a contract, the rest is the audit's own detail.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    records = [DecompositionRecord.model_validate(r) for r in data["decompositions"]]
    out: dict[str, DecompositionRecord] = {}
    for record in records:
        if record.citation_key in out:
            raise ValueError(f"{path}: {record.citation_key} is decomposed twice")
        out[record.citation_key] = record
    return out


def decompose(
    aggregation: AggregationRecord,
    sources: tuple[SourceDecomposition, ...],
    index: tuple[ModuleKeys, ...],
) -> AggregationRecord:
    """The aggregation record with its decomposition and the counts it implies.

    ``n_source_studies`` and ``n_sources_mirrored`` become the decomposition's counts;
    ``net_new_vs_served`` keeps its documented meaning (studies whose DOI is not the own
    DOI of any dataset module), now counted over the decomposed studies, so a study with
    no DOI counts as net new.
    """
    module_dois = {d.lower() for m in index for d in m.own_dois}
    studies: dict[str, SourceDecomposition] = {}
    for source in sources:
        studies.setdefault(source.source_label, source)
    data = aggregation.model_dump()
    data.update(
        n_source_studies=len(studies),
        n_sources_mirrored=sum(1 for s in studies.values() if s.mirrored),
        net_new_vs_served=sum(
            1
            for s in studies.values()
            if s.doi is None or s.doi.lower() not in module_dois
        ),
        sources=[s.model_dump() for s in sources],
    )
    return AggregationRecord.model_validate(data)


def with_decomposition(
    g1: G1Run, record: DecompositionRecord, index: tuple[ModuleKeys, ...]
) -> G1Run:
    """G1 with its aggregation replaced by the decomposed one; only an aggregation has one."""
    if g1.aggregation is None:
        raise ValueError(
            f"{record.citation_key}: G1 settled on {g1.source_kind!r}, not an "
            "aggregation, so there is nothing to decompose"
        )
    return G1Run(
        result=g1.result,
        source_kind=g1.source_kind,
        aggregation=decompose(g1.aggregation, record.sources, index),
    )


# --------------------------------------------------------------------------- #
# G1: primary measurement
# --------------------------------------------------------------------------- #
AGGREGATION_KLASS: Final = "Aggregation / support"


def evaluate_g1(
    row: CandidateRow,
    finding: SourceKindFinding | None,
    article: ArticleTableAdmission | None = None,
) -> G1Run:
    """Classify the row's source kind; pass primary and recorded aggregations.

    An unconfirmed accession passes as primary when the values are an admitted table
    of the article itself (:func:`admit_article_table`); the caption is the evidence.
    """
    if finding is not None:
        if finding.row_name != row.name:
            raise ValueError(f"finding for {finding.row_name!r} given for {row.name!r}")
        passes = finding.source_kind in ("primary", "aggregation")
        return G1Run(
            result=GateResult(
                gate="G1",
                outcome="pass" if passes else "fail",
                reason=f"{finding.source_kind}: {finding.reason}",
                evidence=finding.evidence,
            ),
            source_kind=finding.source_kind,
            aggregation=finding.aggregation,
        )
    if row.status == "aggregation" or row.klass == AGGREGATION_KLASS:
        return G1Run(
            result=unmeasured(
                "G1",
                f"status={row.status!r}, klass={row.klass!r} mark an aggregation and no "
                "source-kind finding is recorded: aggregation or transcription is the "
                "agentic G1 judgment, with the verbatim quote as evidence",
            ),
            source_kind=None,
            aggregation=None,
        )
    if row.accession_confirmed is False and article is not None and article.admitted:
        return G1Run(
            result=GateResult(
                gate="G1",
                outcome="pass",
                reason=f"primary: {article.summary()}",
                evidence=(article_table_evidence(article),),
            ),
            source_kind="primary",
            aggregation=None,
        )
    if row.accession_confirmed is False:
        route = "" if article is None else f"; {article.summary()}"
        return G1Run(
            result=unmeasured(
                "G1",
                "accession_confirmed=False: whether the values sit in a deposited "
                f"artifact is not established{route}",
            ),
            source_kind=None,
            aggregation=None,
        )
    return G1Run(
        result=GateResult(
            gate="G1",
            outcome="pass",
            reason=f"primary: status={row.status!r}, klass={row.klass!r}, no "
            "aggregation marker",
        ),
        source_kind="primary",
        aggregation=None,
    )


class NamePlacement(_Frozen):
    """How the written names ``names`` matches were placed on the token's reference.

    ``quoted`` when a source prints the placement, or each link of a chain of printed
    placements; ``inferred`` when it follows from printed pieces that no source joins.
    The verdict carries it on the host (``G2Host.placement``), so an inferred placement
    is visible wherever the host is read.
    """

    names: str = Field(
        description="regex, anchored whole, of the written names this placement covers"
    )
    kind: PlacementKind
    basis: str = Field(
        min_length=1,
        description="the sources (citation key, file:line) and, for an inferred "
        "placement, the reasoning no source prints",
    )

    def record(self) -> G2Placement:
        """The placement as the G2 record holds it."""
        return G2Placement(kind=self.kind, basis=self.basis)


class HostToken(_Frozen):
    """A host strain name as candidate rows write it, and its assembly set if deposited."""

    name: str
    organism: str
    pattern: str = Field(description="regex matched against the row text")
    assembly_set: str | None
    public_assembly: bool = Field(
        default=True,
        description="False when no public genome exists for the strain anywhere: "
        "naming it refuses the row (owner rule, 2026-12-04)",
    )
    reference_spellings: str | None = Field(
        default=None,
        description="regex, anchored whole, of the names that ARE this reference "
        "strain. None means every name the pattern matches is the reference itself, "
        "spelled differently (BY4716 and S288C). When set, any other name the pattern "
        "matches is that reference plus edits the loader states.",
    )
    reference: str | None = Field(
        default=None,
        description="the reference strain a resolved name was placed on (a HostRow); "
        "None for a token that is its own reference",
    )
    origin: str | None = Field(
        default=None,
        description="the committed data row the token was loaded from; None for a "
        "token written in this module",
    )
    panel_member: str | None = Field(
        default=None,
        description="the Peter 2018 standardized name of this same strain's member of "
        "the 1,011 panel, set only when sources show the token's own assembly and "
        "that member are one strain sequenced twice. The token's set is the "
        "reference a host resolves to; the member is recorded on the host as a "
        "second representation and is never resolved to.",
    )
    placements: tuple[NamePlacement, ...] = Field(
        default=(),
        description="per written name, whether a source prints its placement on the "
        "reference or it is inferred, with the basis; the first entry whose names "
        "match the written name whole applies. A name no entry covers declares none "
        "(its evidence is the comment above the token).",
    )


#: Hosts a row can name. ``assembly_set`` None: a public strain with no set in the tier
#: yet, so naming it makes the row ``blocked:provision``, never refused. A strain with
#: no public genome at all carries ``public_assembly=False`` and refuses the row: "if
#: we don't know the material we don't know what we are modeling" (owner, 2026-12-04).
#: These are the tokens a person wrote. ``HOSTS``, below, is these plus the names the
#: onboarding pipeline's host stage resolved, which are committed data rows.
HAND_HOSTS: Final[tuple[HostToken, ...]] = (
    HostToken(
        name="MG1655",
        organism="E. coli",
        pattern=r"\bMG1655\b",
        assembly_set=ECOLI_K12_MG1655,
    ),
    HostToken(
        name="BW25113",
        organism="E. coli",
        pattern=r"\bBW25113\b|\bKeio\b",
        assembly_set=ECOLI_K12_BW25113,
    ),
    # DY330 is W3110 plus edits, never a spelling of it (2026-12-10, for the Taniguchi
    # 2010 row, #1622, whose host is "an existing chromosomally affinity-tagged E. coli
    # library (19, 20)", refs. 19 and 20 being Butland 2005 and Hu 2009):
    #   Hu et al. 2009 (PLoS Biol 7:e96, PMC2672614, Materials and Methods) "The
    #     cassette was then transformed and integrated using homologous recombination
    #     in the lysogenic E. coli strain DY330 (W3110 background), which harbors the
    #     highly efficient λ-phage–encoded homologous recombination enzymes exo, bet,
    #     and gam under the control of the temperature-sensitive CI857 repressor (the
    #     “Red” system), to create a C-terminal fusion with the protein of interest."
    #   Yu et al. 2000 (PNAS 97:5978, PMC18544, Table 1) gives DY330 as "W3110
    #     ΔlacU169 gal490 λcI857 Δ(cro-bioA)", the edits a loader states.
    HostToken(
        name="W3110",
        organism="E. coli",
        pattern=r"\bW3110\b|\bDY330\b",
        assembly_set=ECOLI_K12_W3110,
        reference_spellings=r"W3110",
    ),
    HostToken(
        name="REL606",
        organism="E. coli",
        pattern=r"\bREL606\b",
        assembly_set=ECOLI_B_REL606,
    ),
    HostToken(
        name="KT2440",
        organism="P. putida",
        pattern=r"\bKT2440\b",
        assembly_set=PPUTIDA_KT2440,
    ),
    # Every BL21-family strain is written against the BL21(DE3) reference (Jeong 2009,
    # ASM2266v1), the way every CEN.PK strain is written against CEN.PK113-7D and every
    # BY47xx strain against S288C (owner, 2026-12-08: "pert on ref is more general").
    # The name a paper writes ("BL21star(DE3)", "BL21-trxB(DE3)", "BL21(DE3)pLysS",
    # "BL21DE3C43", "C41(DE3)", a bare "BL21") is an annotation kept for verification,
    # not a strain definition: the gate records it as ``G2Host.written_as``, and whatever
    # separates that strain from the reference (rne131, a trxB allele, a plasmid, an
    # absent DE3 prophage) is stated by the loader as edits on the reference, each
    # sourced or gapped. No table of derivative strains is kept here.
    HostToken(
        name="BL21(DE3)",
        organism="E. coli",
        pattern=r"\bBL21|\bC4[13]\s?\(DE3\)",
        assembly_set=ECOLI_B_BL21_DE3,
        reference_spellings=r"BL21\s?(?:\(DE3\)|-DE3)",
    ),
    HostToken(name="DH1", organism="E. coli", pattern=r"\bDH1\b", assembly_set=None),
    HostToken(
        name="DH5alpha",
        organism="E. coli",
        pattern=r"\bDH5(?:α|a|alpha)\b",
        assembly_set=None,
    ),
    # DH10B is written against the Durfee 2008 assembly (GCA_000019425.1, ASM1942v1),
    # the BL21(DE3) way: a name a paper writes for this strain is a spelling of the
    # reference or the reference plus edits the loader states.
    #   Reference spellings: "DH10B", the Greek "DH10β" (Jervis 2019, #1623) and
    #     "DH10-beta". The genome lookup reads "β" as "B" for the same reason
    #     (torchcell.sequence.genome.lookup.GREEK_TO_LATIN).
    #   NEB 10-beta is a DERIVATIVE, not a spelling, so it is matched and never in
    #     ``reference_spellings``. NEB's product page (C3019, Wayback snapshot
    #     web.archive.org/web/20250123141822/https://www.neb.com/en-us/products/
    #     c3019-neb-10-beta-competent-e-coli-high-efficiency, read 2026-12-10; neb.com
    #     itself answered a security check) reads "NEB 10-beta Competent E. coli is a
    #     derivative of the popular DH10B. It is T1 phage resistant and endonuclease I
    #     (endA1) deficient for high-quality plasmid preparations." and gives the
    #     genotype "Δ(ara-leu) 7697 araD139 fhuA ΔlacX74 galK16 galE15 e14-
    #     ϕ80dlacZΔM15 recA1 relA1 endA1 nupG rpsL (StrR) rph spoT1
    #     Δ(mrr-hsdRMS-mcrBC)". The stated difference is the fhuA lesion (T1
    #     resistance); Durfee 2008 (PMC2293198) records DH10B's own tonA (= fhuA) as
    #     "Approximately half the tonA sequence reads are wild type and half are
    #     mutant", so a loader states fhuA as an edit with its source.
    #   DH10B-T1R (the GenBank record's COMMENT: "DH10B and DH10B-T1R are available
    #     from Invitrogen Corporation") is matched by ``\bDH10B\b`` and read whole as "DH10B-T1R", which is
    #     not a reference spelling: reference plus edits.
    HostToken(
        name="DH10B",
        organism="E. coli",
        pattern=r"\bDH10(?:B|β|-beta)\b|\bNEB[ ]?10-beta\b",
        assembly_set=ECOLI_K12_DH10B,
        reference_spellings=r"DH10(?:B|β|-beta)",
    ),
    HostToken(
        name="JM109", organism="E. coli", pattern=r"\bJM109\b", assembly_set=None
    ),
    HostToken(
        name="Nissle 1917", organism="E. coli", pattern=r"\bNissle\b", assembly_set=None
    ),
    HostToken(
        name="MDS42", organism="E. coli", pattern=r"\bMDS42\b", assembly_set=None
    ),
    HostToken(
        name="EM42", organism="P. putida", pattern=r"\bEM42\b", assembly_set=None
    ),
    HostToken(
        name="DOT-T1E", organism="P. putida", pattern=r"\bDOT-T1E\b", assembly_set=None
    ),
    # Names a paper writes for a strain whose reference is S288C, each placed there by
    # a quoted source (owner, 2026-12-08: a strain is a reference plus edits, and a
    # name whose reference a citable source settles is added). ``reference_spellings``
    # keeps what the token always treated as the reference itself (S288C, BY47xx,
    # BY4716) and adds the catalog number of BY4741; every other name is reported as
    # that reference plus the edits the loader states.
    #   ATCC 201388: the ATCC catalog page (atcc.org/products/201388, read
    #     2026-12-08) reads "BY4741 [ATCC 4040002]" and "Derived from S288C, ATCC
    #     204508". Written by Huh 2003 (paper.md:86) and Ghaemmaghami 2003 (si1.doc).
    #   FY4, FY5, FY: Jackson 2023 (paper.md:215) "the prototrophic FY4 (MATa) and FY5
    #     (MATα) parental strains (47)", ref. 47 being Winston 1995, whose title is
    #     "Construction of a set of convenient Saccharomyces cerevisiae strains that
    #     are isogenic to S288C" and whose abstract (PMID 7762301) reads "A set of
    #     GAL2+ yeast strains that are isogenic to strain S288C have been constructed."
    #     Boer 2010 (paper.md:43) "Three isogenic FY derivative strains (Winston et
    #     al., 1995) were used", which Hackett 2016 (paper.md:209) defers to. A bare
    #     "FY" matches only as a whole stated name, never inside a row's text.
    #   Y8205: Kong 2021 (doi 10.1016/j.molcel.2021.04.018, key resources table)
    #     "Saccharomyces cerevisiae strain Y8205: S288c MATalpha his3Δ1 leu2Δ0
    #     met15Δ0 ura3Δ0 can1Δ::STE2pr-spHIS5 lyp1Δ::STE3pr-LEU2 Tong and Boone, 2007".
    #     A third party's statement of the Boone-lab strain Sharon 2012 used
    #     (paper.md:315); Tong and Boone 2007 itself was not retrieved.
    #   DBY7286 (Spellman 1998 paper.md:51, Gasch 2000 paper.md:21): Ogawa, DeRisi
    #     and Brown 2000 (Mol Biol Cell 11:4309, PMC15074, Results) "In a repeat
    #     experiment using strain DBY7286, derived from S288C, (the standard S.
    #     cerevisiae strain for the genome database)"; Hose 2015 (eLife 4:e05462,
    #     PMC4448642) "the S288c-derived DBY7286".
    #   DBY8724 (Spellman 1998 paper.md:52): Shapira, Segal and Botstein 2004 (Mol
    #     Biol Cell 15:5659, PMC532044, Strains) "S. cerevisiae strains used in this
    #     study are listed in Table 1. All share the S288C genetic background, except
    #     DBY8834 and DBY8781, that have the W303 background.", Table 1 listing
    #     "DBY8724 MATa ura3Δ(EcoRV-StuI) bar1::URA3 Spellman et al. ( 1998 )".
    #   DBY9439, DBY9440, DBY9441: Gasch 2000 Table 1 (paper.md:21) "DBY7286
    #     harboring pRS416", "DBY7286 harboring pTS1", "DBY7286 harboring pTS2".
    #   DBY9435: MacDiarmid 2016 (J Biol Chem 291:18880, PMC5009263, Experimental
    #     Procedures) "DBY9435 (BY4741 msn2 :: KanMX4 msn4 Δ:: URA3 )". A third
    #     party's statement, and Gasch 2000 writes the genotype with GAL2, which
    #     BY4741 does not carry: the two disagree on the edits, not on the reference.
    #     First party (2026-12-11): Gasch 2000's web supplement
    #     (gaschGenomicExpressionPrograms2000/si/si1.md:7) "A DBY7286 derivative in
    #     which MSN2 and MSN4 had been deleted was received from J. DeRisi (Mata
    #     msn2::KanMX msn4::URA3 GAL2)."
    #   DBY7286 in the mirror (2026-12-11): Hose 2015
    #     (hoseDosageCompensationCan2015/paper.md:239) "Haploid strains (derived from
    #     S288c (DBY7286), oak strain YPS163 or vineyard strain KCY40)", and :51 "the
    #     S288c-derived DBY7286".
    #   DBY8768, DBY9434, DBY9518: INFERRED, never printed (lead's ruling of
    #     2026-12-11 on the owner's delegation of 2026-12-10; ``placements`` below
    #     carries the kind into the verdict). Each is printed with the DBY7286 markers
    #     ura3-52 and GAL2: Gasch 2000 Table 1 (gaschGenomicExpressionPrograms2000/
    #     paper.md:21) "<td>DBY7286</td><td>MATa ura3-52 GAL2</td><td>Ferea et al.,
    #     1999</td>", "<td>DBY8768</td><td>ura3-52/ura3-52 GAL2/GAL2</td><td>Ferea et
    #     al., 1999</td>", "<td>DBY9434</td><td>MATa ura3-52 yap1:KANMX4
    #     GAL2</td><td>This study</td>", "<td>DBY9439</td><td>DBY7286 harboring
    #     pRS416</td><td>Tae Bum Shin</td>"; Gasch 2001 Table 1
    #     (gaschGenomicExpressionResponses2001/paper.md:32 and :33) "| DBY9439 | MATa
    #     ura3-52 GAL2 pRS416 | Gasch et al., 2000 |" and "| DBY9518 | MATa ura3-52 GAL2
    #     pTS3 | Tae Bum Shin |", so DBY9518 is written the way DBY9439, "DBY7286
    #     harboring pRS416", is written, with pTS3. Gasch 2000's web supplement
    #     (si/si1.md:5) says of the yap1 deletion (DBY9434) "Diploid cells transformed
    #     with the resulting PCR product and resistant to 0.5 mg/mL G418 were
    #     selected." and "Diploids were sporulated, and G418 resistance segregated 2:2
    #     in the dissected tetrads."; the diploid is not named. Reasoning (the
    #     lead's, not printed): S288C is gal2, so a GAL2 marker is the DBY7286-family
    #     signature. DBY8768 is the weakest: no source gives its construction or its
    #     mating type, and its cited source, Ferea 1999, is not mirrored.
    #   DBY8725 is NOT placed (same ruling) and no token matches it: Spellman 1998
    #     (spellmanComprehensiveIdentificationCell1998/paper.md:54 and :96) prints
    #     only "| #31 | MATa leu2 ura3 cln1::HIS3 cln2::TRP1 cdc34-2<sup>ts</sup>
    #     ura3-GAL-CLN3 | Schneider et al., 1996 |" and "For the Cln3 experiment
    #     strain 31 (DBY8725)", with no strain background; Schneider 1996 is not
    #     mirrored.
    #   YLC8: INFERRED (same ruling), BY4741 by its printed markers, at the gene level
    #     only: Kaplan 2009 (kaplanDNAencodedNucleosomeOrganization2009/paper.md:157)
    #     "S. cerevisiae genomic DNA was purified from strain YLC8 (MATa ura3D leu2D
    #     his3D met15D)" (the file's D is a printed delta) and si/si1.md:9 "genomic
    #     DNA was purified from strain YLC8 [MAT(a) ura3(**∆) **leu2(**∆**)his3(**∆**)
    #     met15(**∆**)]"; no allele number is printed and no source gives its parent.
    #     GEO GSE13622 (data/geo/GSM351491.txt:12) "!Sample_characteristics_ch1 =
    #     yeast strain: YLC8 [MAT(a) ura3(∆) leu2(∆) his3(∆) met15(∆)]", while the in
    #     vivo samples (GSM351492.txt to GSM351494.txt, line 12) read
    #     "!Sample_characteristics_ch1 = yeast strain: BY4741". YLC8 is not a
    #     reference spelling: it is S288C plus the four deletions the loader states.
    #   YLK3218: Sadhu 2016 Supplementary Materials, the owner's deposit of 2026-12-08
    #     (sadhuCRISPRdirectedMitoticRecombination2016a/si/si1.md:27 and :242) "The
    #     parent strain used for BY was BY4742 (MATα leu2Δ his3Δ ura3Δ lys2Δ)" and
    #     "| YLK3218 | MATα leu2Δ his3Δ ura3Δ lys2Δ | BY parent | Steven Clarke |";
    #     Boocock 2025
    #     (paper.md:344) "(YLK3218, BY4742; MATα leu2Δ his3Δ ura3Δ lys2Δ)". It is
    #     BY4742 under a lab stock number, so it is the reference the way BY4742 is.
    #   YMS196: Braberg 2020, the MDAR reproducibility checklist the owner deposited
    #     on 2026-12-08 (brabergGeneticInteractionMapping2020/si/si2.md:29) "All S.
    #     cerevisiae strains are derived from S288C. The histone mutant strains are
    #     in the YMS196background", and the article (paper.md:251) "generated in the
    #     YMS196 background (MATa his3D leu2D ura3D can1:: STE2pr-spHIS5
    #     lyp1::STE3pr-LEU2)". A derivative: the reference plus the edits stated.
    #   GSY5306, GSY5929, GSY6704: a chain of stated links ending in Levy 2015
    #     Supplementary Information (the Nature file MOESM94_ESM.pdf, sections 1.3
    #     and 2): "The barcode “landing pad” was inserted by replacing
    #     the YBR209W dubious open reading frame in an S288C derivative, BY4709",
    #     "to create the SHA118 strain", "transformed into SHA118 to create SHA185",
    #     and "BY4709, which is the ancestral strain to the barcode library, was
    #     transformed with the plasmid pGS63 [4]. This generates an ancestral clone
    #     with a genomically-integrated YFP construct". Venkataram 2016 names that
    #     clone (paper.md:443 "S. cerevisiae YFP-tagged ancestor strain | Levy et
    #     al., 2015 | GSY5306") and builds its own reference strain GSY5929
    #     (paper.md:444) by a ligation "transformed directly into SHA185 (Levy et
    #     al., 2015) to generate the modified ancestral clone" (paper.md:528).
    #     Kinsler 2020's key resources table (paper.md:276, a cell wrapped onto
    #     :277) lists "S. cerevisiae constructed" "reference strain" with source
    #     "Venkataram et al., 2016a" and identifier "GSY 6704". That number differs
    #     from Venkataram's GSY5929; Kinsler states the construction, not the stock.
    HostToken(
        name="S288C",
        organism="S. cerevisiae",
        pattern=(
            r"\bS288C\b|\bBY47\d\d\b|\bBY4716\b|\bATCC[ ]?201388\b"
            r"|\bFY[45]\b|^FY$|\bY8205\b"
            r"|\bDBY(?:7286|8724|8768|9434|9435|9439|9440|9441|9518)\b|\bYLK3218\b"
            r"|\bGSY[ ]?(?:5306|5929|6704)\b"
            r"|\bYMS196\b|\bYLC8\b"
        ),
        assembly_set=SGD_S288C_R64,
        reference_spellings=r"S288C|BY47\d\d|BY4716|ATCC[ ]?201388|YLK3218",
        placements=(
            NamePlacement(
                names=r"DBY8768",
                kind="inferred",
                basis="gaschGenomicExpressionPrograms2000 paper.md:21 prints DBY8768 "
                "as 'ura3-52/ura3-52 GAL2/GAL2' (Ferea et al., 1999), the DBY7286 "
                "markers made homozygous; reasoning (the lead's, 2026-12-11): S288C is "
                "gal2, so GAL2 is the DBY7286-family signature; DBY7286 is 'derived "
                "from S288c' (hoseDosageCompensationCan2015 paper.md:239). Weak: no "
                "source gives its construction or mating type, and Ferea 1999 is not "
                "mirrored",
            ),
            NamePlacement(
                names=r"DBY9434",
                kind="inferred",
                basis="gaschGenomicExpressionPrograms2000 paper.md:21 prints DBY9434 "
                "as 'MATa ura3-52 yap1:KANMX4 GAL2', the DBY7286 markers plus yap1; "
                "its web supplement (si/si1.md:5) made the yap1 deletion in diploid "
                "cells that were sporulated, the diploid unnamed; reasoning (the "
                "lead's, 2026-12-11): S288C is gal2, so GAL2 is the DBY7286-family "
                "signature; DBY7286 is 'derived from S288c' "
                "(hoseDosageCompensationCan2015 paper.md:239)",
            ),
            NamePlacement(
                names=r"DBY9518",
                kind="inferred",
                basis="gaschGenomicExpressionResponses2001 paper.md:33 prints "
                "DBY9518 as 'MATa ura3-52 GAL2 pTS3', as :32 prints DBY9439 'MATa "
                "ura3-52 GAL2 pRS416', which gaschGenomicExpressionPrograms2000 "
                "paper.md:21 calls 'DBY7286 harboring pRS416'; no source writes "
                "DBY7286 harboring pTS3; reasoning (the lead's, 2026-12-11): S288C is "
                "gal2, so GAL2 is the DBY7286-family signature; DBY7286 is 'derived "
                "from S288c' (hoseDosageCompensationCan2015 paper.md:239)",
            ),
            NamePlacement(
                names=r"YLC8",
                kind="inferred",
                basis="BY4741 by its printed markers at the gene level only: "
                "kaplanDNAencodedNucleosomeOrganization2009 paper.md:157 'strain YLC8 "
                "(MATa ura3D leu2D his3D met15D)' and si/si1.md:9, no allele numbers "
                "and no parent printed; GEO data/geo/GSM351491.txt:12 'yeast strain: "
                "YLC8', GSM351492.txt to GSM351494.txt:12 'yeast strain: BY4741'",
            ),
        ),
    ),
    HostToken(
        name="Peter 2018 isolates",
        organism="S. cerevisiae",
        pattern=r"\b1,?011\b",
        assembly_set=PETER2018_1011,
    ),
    # Every CEN.PK-derived strain is written against the CEN.PK113-7D reference
    # (#990): the set holds that assembly and `CenPk1137DGenome` reads it, keyed by its
    # own SCEN_* locus tags.
    HostToken(
        name="CEN.PK",
        organism="S. cerevisiae",
        pattern=r"\bCEN\.PK",
        assembly_set=SCEREVISIAE_CENPK113_7D,
    ),
    # W303 resolves to its own chromosome-level assembly, GCA_002163515.1 (ASM216351v1,
    # Princeton University 2017; its assembly report reads "strain=W303"), whose only
    # gene annotation is DERIVED: the S288C R64-4-1 models lifted by Liftoff
    # (scripts/provision_yeast_derived_annotation.py, slurm job 8928). The host gate
    # admits it as annotated and its G2 record says the annotation is derived, with
    # the counts below and the mitochondrial caveat (decided 2026-12-10 on the owner's
    # delegation). Of the two W303 assemblies deposited it lifts best
    # (experiments/database/results/derived_annotation_hosts.csv): 5,223 of 5,238
    # Verified ORFs placed and 5,161 intact, against 5,206 and 4,819 on
    # GCA_000292815.1 (ASM29281v1, MPI Molecular Genetics 2013); 27 of 28
    # mitochondrial ORFs intact, against 23.
    # Every W303-prefixed name a paper writes (W303a, W303-1A, W303-1B) is that
    # reference plus the edits the loader states, as every BL21 name is BL21(DE3)
    # plus edits. Peter 2018 Table S1 also lists an isolate named W303 (SACE_GAV);
    # no source read shows the two are one stock, so no panel member is recorded.
    # The Elledge-lab strains of Gasch 2001 Table 1 (gaschGenomicExpressionResponses2001
    # paper.md:27 to :31) are W303 plus edits (lead's ruling of 2026-12-11 on the
    # owner's delegation of 2026-12-10), each QUOTED:
    #   Y300: Hu, Alcasabas and Elledge 2001 (huAsf1LinksRad532001/paper.md:129) "All
    #     strains used in this study are isogenic with the W303-derived Y300 strain
    #     (Zhou and Elledge 1993)". Genotype, Desany 1998
    #     (desanyRecoveryDNAReplicational1998/paper.md:268) "| Y300 | MATa trp1-1
    #     ura3-1 his3-11,15 leu2-3,112 ade2-1 can1-100 | Allen et al. (1994) |" and
    #     Gasch 2001 (paper.md:30) "| Y300 | MATa can1-100, ade2-1, his3-11,15,
    #     leu2-3,12, trp1-1, ura3-1 | Zhou and Elledge, 1993 |" (Gasch's "leu2-3,12"
    #     is a misprint of leu2-3,112). No source prints W303's own genotype or
    #     Y300's RAD5 allele.
    #   Y580, Y581: Desany 1998 Table 2 (desanyRecoveryDNAReplicational1998/
    #     paper.md:273 and :274) "| Y580 | as Y300 TRP1::GAP-RNR1 | this study |" and
    #     "| Y581 | as Y300 Dmec1::HIS3 TRP1::GAP-RNR1 | this study |" (the OCR writes
    #     the printed delta as D; the file is never edited), both segregants of the
    #     diploid Y619 (:335) "Y619 was sporulated to obtain Y580 and Y581." Y581 also
    #     carries a duplicated chromosome IV: Gasch 2001 (paper.md:95) "Microarray
    #     analysis comparing genomic DNA in the mutant and MEC1 cells revealed that
    #     chromosome IV was duplicated in the mec1 strain (see Web supplement Figure
    #     ii)."
    #   Y578: Schollaert 2004 (schollaertRoleSaccharomycesCerevisiae2004/paper.md:35)
    #     "| Y578 | As Y300 dun1Δ::HIS3 | Desany et al. (1998) |". Desany 1998, which
    #     it cites, lists no Y578.
    #   Y577: Basrai 1999 (basraiNORF5HUG1Component1999/paper.md:41) "Y577
    #     (crt1-D1::LEU2 in Y300) from S. Elledge (16)" (printed crt1-Δ1).
    #   Y577, Y578 and Y581 are W303 through Y300, a chain of two printed statements.
    #   Gasch 2001's rows for them (paper.md:28, :29, :31) hold a U+0003 control
    #   character where a delta is printed, so none of the three rows is quoted here.
    HostToken(
        name="W303",
        organism="S. cerevisiae",
        pattern=r"\bW303|\bY(?:300|577|578|580|581)\b",
        assembly_set=SCEREVISIAE_W303_ASM216351V1,
        reference_spellings=r"W303",
        placements=(
            NamePlacement(
                names=r"Y300",
                kind="quoted",
                basis="huAsf1LinksRad532001 paper.md:129 'isogenic with the "
                "W303-derived Y300 strain'; genotype "
                "desanyRecoveryDNAReplicational1998 paper.md:268",
            ),
            NamePlacement(
                names=r"Y580",
                kind="quoted",
                basis="desanyRecoveryDNAReplicational1998 paper.md:273 'as Y300 "
                "TRP1::GAP-RNR1', and Y300 is W303-derived (huAsf1LinksRad532001 "
                "paper.md:129): W303 by that chain",
            ),
            NamePlacement(
                names=r"Y581",
                kind="quoted",
                basis="desanyRecoveryDNAReplicational1998 paper.md:274 'as Y300 "
                "Dmec1::HIS3 TRP1::GAP-RNR1' (printed delta), and Y300 is "
                "W303-derived (huAsf1LinksRad532001 paper.md:129): W303 by that "
                "chain; chromosome IV is duplicated in this strain "
                "(gaschGenomicExpressionResponses2001 paper.md:95)",
            ),
            NamePlacement(
                names=r"Y578",
                kind="quoted",
                basis="schollaertRoleSaccharomycesCerevisiae2004 paper.md:35 'As "
                "Y300 dun1Δ::HIS3', and Y300 is W303-derived (huAsf1LinksRad532001 "
                "paper.md:129): W303 by that chain",
            ),
            NamePlacement(
                names=r"Y577",
                kind="quoted",
                basis="basraiNORF5HUG1Component1999 paper.md:41 'Y577 "
                "(crt1-D1::LEU2 in Y300)' (printed delta), and Y300 is W303-derived "
                "(huAsf1LinksRad532001 paper.md:129): W303 by that chain",
            ),
        ),
    ),
    # YPH499 resolves to its own chromosome-level assembly, GCA_026000965.1
    # (ScYPH499_1.0, Ohta Lab, The University of Tokyo 2022; "strain=YPH499"), with a
    # DERIVED annotation made the same way (job 8928). It is S288C-congenic, which is
    # not S288C, so it is not placed on the S288C token: Drozdova 2016 (doi
    # 10.1371/journal.pone.0154722) "YPH499 originates from a strain congenic to S288C
    # [ 77 ] but is known to have some non-S288C SNVs [ 78 ]." (recorded in
    # [[torchcell.candidates.gates]], 2026-12-08). Of the two YPH499 assemblies it
    # lifts best: 5,213 of 5,238 Verified ORFs placed and 5,194 intact, against 5,185
    # and 5,066 on GCA_000766375.2 (ASM76637v2, Stanford 2014, 344 scaffolds); 28 of
    # 28 mitochondrial ORFs intact, against 18.
    # In the mirror (2026-12-11): Song 2015 (songAGAPEAutomatedGenome2015/paper.md:90)
    # "| YPH499* | S288C-congenic laboratory strain |", and Schulte 2023
    # Supplementary Table 4 (schulteMitochondrialComplexomeReveals2023/si/si1.md:85)
    # "| YPH499 (WT) MATa, ura3-52, lys2-801_amber, ade2-101_ochre, trp1-∆63,
    # his3-∆200, leu2∆1 | Ref. 43 | TB1 |". Which strain Schulte's complexome sample
    # used is not stated anywhere read, and nothing here rules on it.
    HostToken(
        name="YPH499",
        organism="S. cerevisiae",
        pattern=r"\bYPH[ -]?499\b",
        assembly_set=SCEREVISIAE_YPH499_SCYPH499,
        reference_spellings=r"YPH[ -]?499",
    ),
    HostToken(
        name="Sigma1278b",
        organism="S. cerevisiae",
        pattern=r"(?:\bSigma|Σ)1278b\b",
        assembly_set=None,
    ),
    # RM11-1a is a member of the 1011 assemblies: Peter 2018 Table S1 lists it as
    # standardized name AAA, the member Bloom 2019 and Boocock 2025 pin their RM parent to.
    # RM11-1a's own Broad assembly is also deposited (scerevisiae_RM11-1a_ASM14936v1,
    # read by RM11_1aGenome); this token stays on the Peter 2018 member.
    # Spellings "RM-11a" and "RM11a", and the Kruglyak-lab stock YLK2442 as RM11-1a
    # plus edits (lead's ruling of 2026-12-11 on the owner's delegation of
    # 2026-12-10):
    #   Lutz 2019 S8 Table (lutzDNAVariantsAffecting2019/si/si1.xlsx, Sheet1, row 2)
    #     "YLK2442 | RM-11a | MAT a leu2Δ0 his3Δ1::ClonNAT ura3Δ0 ho::HYG AMN1(BY
    #     allele) | NA | Leonid Kruglyak", QUOTED: YLK2442 is the strain Lutz calls
    #     RM-11a. Lutz also writes "RM-11a" (paper.md:307) and "a wine strain (RM11a,
    #     “RM”)" (paper.md:59). That "RM-11a" and "RM11a" are RM11-1a, the standard
    #     name of the Kruglyak RM parent, is the lead's reading of the spelling, not
    #     printed; ``placements`` marks the two spellings inferred.
    #   Sadhu 2016, the dataset side (sadhuCRISPRdirectedMitoticRecombination2016a/
    #     si/si1.md:241) "| YLK2442 | MATa leu2Δ his3Δ::NatMX ura3Δho::HygMX AMN1_BY
    #     | RM parent | Amy Caudy |" and (:27) "and for RM was YLK2442 (MATa leu2Δ
    #     his3Δ::NatMX ura3Δ ho::HygMX AMN1<sup>BY</sup>)."
    #   The hoΔ::hphMX4 flo8Δ::natMX4 genotype of Bloom 2013's and Albert 2018's RM
    #     parent is a different strain and is not YLK2442's.
    HostToken(
        name="RM11-1a",
        organism="S. cerevisiae",
        pattern=r"\bRM11|\bRM-11a\b|\bYLK2442\b",
        assembly_set=PETER2018_1011,
        reference_spellings=r"RM11(?:[-_]1a|a)?|RM-11a",
        placements=(
            NamePlacement(
                names=r"YLK2442",
                kind="quoted",
                basis="lutzDNAVariantsAffecting2019 si/si1.xlsx (S8 Table) row 2 "
                "'YLK2442 | RM-11a | MAT a leu2Δ0 his3Δ1::ClonNAT ura3Δ0 ho::HYG "
                "AMN1(BY allele)'; that RM-11a is RM11-1a is the lead's reading of the "
                "standard name of the Kruglyak RM parent (2026-12-11); dataset side "
                "sadhuCRISPRdirectedMitoticRecombination2016a si/si1.md:241 'RM parent "
                "| Amy Caudy' and :27",
            ),
            NamePlacement(
                names=r"RM-11a|RM11a",
                kind="inferred",
                basis="a spelling of RM11-1a, the standard name of the Kruglyak RM "
                "parent: the lead's reading (2026-12-11), not printed; "
                "lutzDNAVariantsAffecting2019 paper.md:307 writes 'RM-11a' and "
                "paper.md:59 'RM11a'",
            ),
        ),
    ),
    # The clinical parent of the Ehrenreich-lab BYx3S cross (Hale 2024, Matsui 2022). No
    # public assembly exists; the tier holds the authors' 3S-vs-S288C variant table.
    HostToken(
        name="322134S",
        organism="S. cerevisiae",
        pattern=r"\b322134S\b",
        assembly_set=HALE2024_3S_VARIANTS,
    ),
    # SK1 is one strain the tier holds twice, and its own assembly is the reference.
    # Rule (proposed 2026-12-08, the owner's to confirm): when a strain has a de novo
    # annotated assembly of its own AND is a member of the 1,011 panel, and sources
    # show both are the same unedited strain, the name resolves to the strain's own
    # assembly; the panel member (short reads assembled, and variants called against
    # S288C) is recorded as ``G2Host.panel_member``, a second representation and
    # never a second host. Where the two are different derivatives the names differ
    # (Peter 2018 ``Y12_1b`` is not ``Y12``) and each resolves to its own.
    #   Peter 2018 Table S1 (41586_2018_30_MOESM3_ESM.xls, sheet "Table S1", row 817):
    #     "SK1 | SACE_GAL | Lab strain | Lab strain | USA | no [HO deletion] | ... |
    #     2 [Ploidy] | euploid | homozygous | ... | Rosenstiel Basic Medical Sciences
    #     Research Center (James E Haber) | 6", reference 6 being Bergstrom 2014, whose
    #     reads Peter 2018 reused (peterGenomeEvolution10112018/paper.md:174 "we
    #     included 93 strains sequenced in previous studies").
    #   Yue 2017 Supplementary Table 1 (si/si9.md:136): "S.cerevisiae | SK1 | USA |
    #     Soil | Wildtype | OS981 | Labstrain". The DBVPG6765 and Y12 rows beside it
    #     read "Matα,ura3::KanMX,lys2::URA3,ho::HygMX", so "Wildtype" is a statement.
    #   Both come from the Liti collection, where Liti 2009 (si/si2.md:730) lists
    #     "17/A | SK1 | USA, Kane S, pre-1974$^{49}$ | Soil | Haber JE | Laboratory
    #     strain used in meiotic studies." That the two stocks (17 and OS981) are one vial
    #     is not stated by any source read.
    #   Measured (experiments/database/scripts/host_two_representation_kmer_identity.py):
    #     0.9981 of SACE_GAL's distinct 31-mers are in the Yue SK1 assembly, against
    #     0.8133 in S288C R64-4-1, 0.8307 in Yue Y12 and 0.7982 in Yue DBVPG6765.
    # No edit separates the SK1 of Warringer 2011 (si/si20.doc Table S1: "SK1 | 17 |
    # S. cerevisiae | Mosaic, African | Lab | Haber JE", "Diploid isolates"), of Sardi
    # 2018 (si/si10.xlsx DATA row 34: "SK1 | Lab | unknown") or of Strope 2015
    # (si/si2.md:39 "SK1 (single spore clone: YJM1077) (Nishant et al. 2010)") from
    # this reference: each source records an unmodified homothallic diploid, so
    # YJM1077 is an alias. A marked SK1 derivative (ho::LYS2, ho::hisG, an NKY or EAY
    # strain) is this reference plus the edits its loader states.
    HostToken(
        name="SK1",
        organism="S. cerevisiae",
        pattern=r"\bSK1\b|\bYJM1077\b",
        assembly_set=SCEREVISIAE_SK1_YUE2017,
        reference_spellings=r"SK1|YJM1077",
        panel_member="SACE_GAL",
    ),
    # Hosts with a public ANNOTATED assembly, deposited 2026-12-08 by
    # scripts/provision_yeast_genomes.py. One strain, one set: `\b` keeps a Peter 2018
    # isolate name that extends the strain name with a suffix (`Y12_1b`, `YJM320b`,
    # `YJM428_1b`) off the token, because a suffix may name another isolate. No genome
    # class reads these sets yet, so a row naming one is blocked on ingest.
    # Yue 2017 PacBio assemblies with the authors' GFF.
    HostToken(
        name="DBVPG6765",
        organism="S. cerevisiae",
        pattern=r"\bDBVPG6765\b",
        assembly_set=SCEREVISIAE_DBVPG6765_YUE2017,
    ),
    HostToken(
        name="Y12",
        organism="S. cerevisiae",
        pattern=r"\bY12\b",
        assembly_set=SCEREVISIAE_Y12_YUE2017,
    ),
    # NCBI GenBank assemblies with NCBI's GFF: YJM789 (Stanford 2007 scaffolds), the
    # Duke 100-genomes strains (Strope 2015) and Y55 (Boise State 2020).
    HostToken(
        name="YJM789",
        organism="S. cerevisiae",
        pattern=r"\bYJM789\b",
        assembly_set=SCEREVISIAE_YJM789,
    ),
    HostToken(
        name="YJM320",
        organism="S. cerevisiae",
        pattern=r"\bYJM320\b",
        assembly_set=SCEREVISIAE_YJM320,
    ),
    HostToken(
        name="YJM326",
        organism="S. cerevisiae",
        pattern=r"\bYJM326\b",
        assembly_set=SCEREVISIAE_YJM326,
    ),
    HostToken(
        name="YJM428",
        organism="S. cerevisiae",
        pattern=r"\bYJM428\b",
        assembly_set=SCEREVISIAE_YJM428,
    ),
    HostToken(
        name="YJM470",
        organism="S. cerevisiae",
        pattern=r"\bYJM470\b",
        assembly_set=SCEREVISIAE_YJM470,
    ),
    HostToken(
        name="YJM981",
        organism="S. cerevisiae",
        pattern=r"\bYJM981\b",
        assembly_set=SCEREVISIAE_YJM981,
    ),
    HostToken(
        name="YJM1133",
        organism="S. cerevisiae",
        pattern=r"\bYJM1133\b",
        assembly_set=SCEREVISIAE_YJM1133,
    ),
    HostToken(
        name="Y55",
        organism="S. cerevisiae",
        pattern=r"\bY55\b",
        assembly_set=SCEREVISIAE_Y55,
    ),
    # No public assembly was found on NCBI for either strain (host evidence dossier,
    # 2026-12-04: 4CAR1 is a parent of the Eder 2020 cross, YS2 a Skelly 2013 isolate).
    # Reads exist for the Eder parents, but an assembly of our own is not a public
    # genome; the entry flips when one is deposited.
    HostToken(
        name="4CAR1",
        organism="S. cerevisiae",
        pattern=r"\b4CAR1\b",
        assembly_set=None,
        public_assembly=False,
    ),
    HostToken(
        name="YS2",
        organism="S. cerevisiae",
        pattern=r"\bYS2\b",
        assembly_set=None,
        public_assembly=False,
    ),
)

#: Names whose genome is the owner's open decision. The onboarding pipeline's host
#: stage looks nothing up for them and places no name on them; it reports the reason.
#: None is held today: SK1 was, until it resolved to its own Yue 2017 assembly.
OWNER_HELD_HOSTS: Final[dict[tuple[str, str], str]] = {}

#: The ``reference_spellings`` of a resolved name that is its reference plus edits:
#: it matches no name, so the gate always reports the written name as an edit on the
#: reference.
NO_REFERENCE_SPELLING: Final = r"(?!)"
HAND_ORIGIN: Final = "torchcell/candidates/gates.py"


class HostCollision(ValueError):
    """One strain name would map to two references; both rows are named."""


def reference_of(token: HostToken) -> str:
    """The reference strain a token places a name on: its own name unless resolved."""
    return token.reference or token.name


def _origin(token: HostToken) -> str:
    return f"{token.name!r} in {token.origin or HAND_ORIGIN}"


def _rivals(tokens: list[HostToken], organism: str, name: str) -> list[HostToken]:
    """Tokens of the organism whose pattern already matches ``name``."""
    return [
        t
        for t in tokens
        if t.organism == organism and re.search(t.pattern, name, re.IGNORECASE)
    ]


def merge_host_rows(
    hand: tuple[HostToken, ...],
    rows: tuple[HostRow, ...],
    sources: tuple[GenomeSourceRow, ...],
    *,
    rows_dir: Path | None = None,
    sources_dir: Path | None = None,
) -> tuple[HostToken, ...]:
    """The host table: the hand-written tokens plus the committed data rows.

    A genome source row (a set the host stage deposited) gives its strain a set: it
    fills the hand-written token of that strain when the token has none, and is a new
    reference token otherwise. A resolved name (a ``HostRow``) becomes a token that
    carries its reference's set, so a reference that gains a genome gives it to every
    name placed on it; a name whose reference has no token resolves to no set.

    One name never maps to two references. A row whose name another token already
    matches with a different reference, a source row whose strain a token already
    places on another set, and two rows for one name each raise :class:`HostCollision`
    naming both. A row that repeats what a token already says is allowed: it is the
    same fact written twice, not a second reference.
    """
    tokens = list(hand)
    labels = {o.binomial: o.label for o in ORGANISMS.values()}
    for source_row in sources:
        source = source_row.source
        organism = labels[source.organism]
        origin = str(source_row_path(source.assembly_set, sources_dir or SOURCES_DIR))
        named = next(
            (
                i
                for i, t in enumerate(tokens)
                if t.organism == organism
                and t.reference is None
                and strain_key(t.name) == strain_key(source.strain)
            ),
            None,
        )
        if named is not None:
            token = tokens[named]
            if token.assembly_set is None:
                tokens[named] = token.model_copy(
                    update={
                        "assembly_set": source.assembly_set,
                        "public_assembly": True,
                    }
                )
            elif token.assembly_set != source.assembly_set:
                raise HostCollision(
                    f"{source.strain!r} maps to two assembly sets: {origin} deposits "
                    f"{source.assembly_set}, {_origin(token)} says {token.assembly_set}"
                )
            continue
        rivals = _rivals(tokens, organism, source.strain)
        if rivals:
            raise HostCollision(
                f"{source.strain!r} maps to two references: {origin} deposits it as "
                f"its own reference, {_origin(rivals[0])} places it on "
                f"{reference_of(rivals[0])!r}"
            )
        tokens.append(
            HostToken(
                name=source.strain,
                organism=organism,
                pattern=name_pattern(source.strain),
                assembly_set=source.assembly_set,
                origin=origin,
            )
        )
    for row in rows:
        origin = str(row_path(row, rows_dir or HOST_TOKENS_DIR))
        twin = next(
            (
                t
                for t in tokens
                if t.organism == row.organism
                and t.reference is not None
                and strain_key(t.name) == strain_key(row.name)
            ),
            None,
        )
        if twin is not None:
            raise HostCollision(
                f"{row.name!r} has two rows: {origin} and {twin.origin}"
            )
        for rival in _rivals(tokens, row.organism, row.name):
            if reference_of(rival) != row.reference:
                raise HostCollision(
                    f"{row.name!r} maps to two references: {origin} says "
                    f"{row.reference!r}, {_origin(rival)} says {reference_of(rival)!r}"
                )
        reference = next(
            (
                t
                for t in tokens
                if t.organism == row.organism
                and t.reference is None
                and t.name == row.reference
            ),
            None,
        )
        tokens.append(
            HostToken(
                name=row.name,
                organism=row.organism,
                pattern=name_pattern(row.name),
                assembly_set=reference.assembly_set if reference else None,
                public_assembly=reference.public_assembly if reference else True,
                reference_spellings=None if row.same_strain else NO_REFERENCE_SPELLING,
                reference=row.reference,
                origin=origin,
            )
        )
    return tuple(tokens)


#: Sets the host stage deposited, each with what its deposit read back as.
SOURCE_ROWS: Final[tuple[GenomeSourceRow, ...]] = load_source_rows()
#: Hosts a row can name: :data:`HAND_HOSTS` plus the committed data rows
#: (``database/host_tokens``, ``database/genome_sources``).
HOSTS: Final[tuple[HostToken, ...]] = merge_host_rows(
    HAND_HOSTS, load_rows(), SOURCE_ROWS
)

#: "K-12" names the lineage, not the strain (the bacteria table's SeqBasis note: the
#: exact background is a per-row provenance item recorded when the loader is written).
#: A row naming only the lineage resolves to the K-12 sets the tier can read.
K12_LINEAGE: Final = re.compile(r"\bK-12\b")
K12_READABLE_HOSTS: Final = ("MG1655", "BW25113")

#: Sets a genome class already reads: the schema's bacterial vocabulary (W3110 joined it
#: on 2026-10-12, read RefSeq first, #910) plus the two yeast sets the loaders resolve.
READABLE_ASSEMBLY_SETS: Final[frozenset[str]] = frozenset(
    (
        *get_args(schema.BacterialAssemblySet),
        SGD_S288C_R64,
        PETER2018_1011,
        # Read by hale2024.build_parents (every BYx3S mosaic pins its 3S parent to it)
        # and re-read row by row by the segregant-perturbation verifier against R64-4-1.
        HALE2024_3S_VARIANTS,
        # Read by CenPk1137DGenome (torchcell/sequence/genome/scerevisiae/ncbi.py).
        SCEREVISIAE_CENPK113_7D,
        # Read by PKudriavzeviiSD108Genome
        # (torchcell/sequence/genome/pkudriavzevii/sd108.py). No host token names it
        # yet: the candidate tables hold no P. kudriavzevii row.
        PKUDRIAVZEVII_SD108,
        # Read by EcoliBBL21DE3Genome (torchcell/sequence/genome/ecoli/bl21de3.py),
        # GenBank first. Listed by its registry id because it is not yet a member of
        # the schema's BacterialAssemblySet: that member is owed by the first loader
        # that writes records against the set, not by the reader.
        ECOLI_B_BL21_DE3,
        # Read GenBank first by the classes ncbi_yeast_classes binds to each set
        # (torchcell/sequence/genome/scerevisiae/ncbi.py, NCBI_YEAST_GENOMES).
        SCEREVISIAE_YJM789,
        SCEREVISIAE_YJM320,
        SCEREVISIAE_YJM326,
        SCEREVISIAE_YJM428,
        SCEREVISIAE_YJM470,
        SCEREVISIAE_YJM981,
        SCEREVISIAE_YJM1133,
        # RM11-1a's own Broad assembly (2026-12-10), read by RM11_1aGenome. No host
        # token resolves to it: the RM11-1a token resolves to the Peter 2018 member
        # AAA, and which representation the name resolves to is not decided here.
        SCEREVISIAE_RM11_1A,
        # Read by EcoliK12DH10BGenome (torchcell/sequence/genome/ecoli/dh10b.py),
        # GenBank first; not yet in the schema's BacterialAssemblySet.
        ECOLI_K12_DH10B,
        # Read GFF3 + FASTA by the classes gff3_fasta_classes binds to each set
        # (torchcell/sequence/genome/scerevisiae/gff3_fasta.py, GFF3_FASTA_GENOMES):
        # Y55 because read_genbank refuses its flat file (46 repeated locus tags), the
        # Yue 2017 sets because they ship no flat file. SK1 is readable and still has
        # no host token pointing at it (it is also a Peter 2018 isolate name).
        SCEREVISIAE_Y55,
        SCEREVISIAE_DBVPG6765_YUE2017,
        SCEREVISIAE_Y12_YUE2017,
        SCEREVISIAE_SK1_YUE2017,
        # Read by the classes derived_annotation_classes binds to each set
        # (torchcell/sequence/genome/scerevisiae/derived.py,
        # DERIVED_ANNOTATION_GENOMES): the set's FASTA with its DERIVED GFF, the
        # S288C models lifted by Liftoff. Readable does not make them released: a
        # host on one is still carried with its G2DerivedAnnotation, caveats
        # included (DERIVED_ANNOTATION_ASSEMBLY_SETS).
        *SCEREVISIAE_DERIVED_ANNOTATION_SETS,
    )
)

_ORGANISM_OF_TABLE_ROW: Final = {"E. coli", "P. putida", "S. cerevisiae"}


#: Sets that hold the minimum a host must have: a sequence (FASTA) and a gene
#: annotation on it (GFF). A set in the tier but not here is sequence only, and a row
#: naming its host is ``blocked:annotation`` (backlog) until the annotation exists.
#: Each entry was checked on disk under ``$DATA_ROOT/torchcell-genomes`` on 2026-12-04.
ANNOTATED_ASSEMBLY_SETS: Final[frozenset[str]] = frozenset(
    (
        # NCBI deposits: *_genomic.fna.gz with *_genomic.gff.gz.
        *get_args(schema.BacterialAssemblySet),
        SCEREVISIAE_CENPK113_7D,
        # saccharomyces_cerevisiae_R64-4-1_20230830.gff inside the SGD release.
        SGD_S288C_R64,
        # 1,011 per-isolate GFF3 files we derived (derived/<ID>/<ID>.gff3), one per
        # assembly of the tarball.
        PETER2018_1011,
        # A variant table against S288C R64: the parent's sequence and annotation
        # are the reference's, edited by the listed variants.
        HALE2024_3S_VARIANTS,
        # FASTA with its GFF in the deposit.
        PKUDRIAVZEVII_SD108,
        # NCBI deposit, GCA_000022665.2 fna.gz with gff.gz (and the GCF gff.gz),
        # checked on disk 2026-12-07.
        ECOLI_B_BL21_DE3,
        # NCBI deposits, *_genomic.fna.gz with *_genomic.gff.gz, read back from the
        # tier on 2026-12-08 (scripts/provision_yeast_genomes.py --readback): every
        # GFF holds gene rows on the FASTA's sequences.
        SCEREVISIAE_YJM789,
        SCEREVISIAE_YJM320,
        SCEREVISIAE_YJM326,
        SCEREVISIAE_YJM428,
        SCEREVISIAE_YJM470,
        SCEREVISIAE_YJM981,
        SCEREVISIAE_YJM1133,
        SCEREVISIAE_Y55,
        # NCBI deposits of 2026-12-10, read back from the tier: RM11-1a (17 scaffolds,
        # 5,960 GFF gene rows) and DH10B (one replicon, 4,283 GCA GFF gene rows).
        SCEREVISIAE_RM11_1A,
        ECOLI_K12_DH10B,
        # Yue 2017: <strain>.genome.fa.gz with <strain>.all_feature.gff.gz (and the
        # mitochondrial pair), read back the same way. SK1 is declared here because
        # its set is annotated, although no host token resolves to it yet.
        SCEREVISIAE_DBVPG6765_YUE2017,
        SCEREVISIAE_Y12_YUE2017,
        SCEREVISIAE_SK1_YUE2017,
        # Sets the onboarding pipeline's host stage deposited: annotated when the
        # deposit read back with a sequence and gene rows on it
        # (database/genome_sources/<set>.json, GenomeSourceRow.readback).
        *(row.source.assembly_set for row in SOURCE_ROWS if row.annotated),
    )
)

#: Sets whose only gene annotation is one we DERIVED: the S288C R64-4-1 models lifted
#: onto a FASTA-only assembly by Liftoff (``scripts/provision_yeast_derived_annotation.py``).
#: A host on one of them is annotated for G2, because a labeled derived annotation is
#: more information than none and the genome never gates a record (decided 2026-12-10
#: on the owner's delegation; precedent, Peter 2018's blastn-transferred annotation).
#: It is never listed in :data:`ANNOTATED_ASSEMBLY_SETS`: :func:`probe_host` reads the
#: set's manifest record and carries it on the host as :class:`G2DerivedAnnotation`.
DERIVED_ANNOTATION_ASSEMBLY_SETS: Final[frozenset[str]] = frozenset(
    SCEREVISIAE_DERIVED_ANNOTATION_SETS
)


def derived_annotation_of(
    manifest: GenomeManifest, validation: MethodValidation = LIFTOFF_VALIDATION
) -> G2DerivedAnnotation:
    """The verdict's label for a set whose only gene annotation is derived.

    Read from the manifest's one derivation record. A set declared derived whose
    manifest holds a released annotation, or not exactly one derived GFF, raises: the
    declaration and the bytes disagree, and the gate does not pick one.
    """
    if (
        manifest.annotation_origin != "derived"
        or len(manifest.derived_annotations) != 1
    ):
        raise ValueError(
            f"{manifest.assembly_set}: declared derived, but its manifest's annotation "
            f"is {manifest.annotation_origin!r} with "
            f"{len(manifest.derived_annotations)} derivation record(s)"
        )
    record: DerivedAnnotationRecord = manifest.derived_annotations[0]
    verified = record.stats.orfs["nuclear_verified"]
    mito = record.stats.orfs["mitochondrial"]
    return G2DerivedAnnotation(
        method=record.method,
        tool=record.tool,
        tool_version=record.tool_version,
        aligner=record.aligner,
        aligner_version=record.aligner_version,
        python_hash_seed=record.environment["PYTHONHASHSEED"],
        source_assembly_set=record.source_assembly_set,
        output=record.output,
        output_sha256=record.output_sha256,
        slurm_job_id=record.slurm_job_id,
        verified_orfs=verified.reference_intact,
        verified_lifted=verified.lifted,
        verified_intact=verified.intact,
        mitochondrial_orfs=mito.reference_intact,
        mitochondrial_lifted=mito.lifted,
        mitochondrial_intact=mito.intact,
        validation_job=validation.slurm_job_id,
        exact_cds_agreement_min=validation.exact_cds_fraction_min,
        exact_cds_agreement_max=validation.exact_cds_fraction_max,
        caveats=(record.warning, *mitochondrial_caveats(record, validation)),
    )


#: Peter 2018 Table S1 in the tier: every isolate's name and its standardized name,
#: which is also its assembly's member name in the tarball.
PETER2018_STRAIN_TABLE: Final = "41586_2018_30_MOESM3_ESM.xls"

Isolates = Mapping[str, str]


def peter2018_isolates(data_root: str, *, verify: bool = True) -> dict[str, str]:
    """Isolate name to standardized name for the 1,011 isolates (Peter 2018 Table S1)."""
    import pandas as pd

    path = resolve(
        PETER2018_1011, PETER2018_STRAIN_TABLE, verify=verify, data_root=data_root
    )
    table = pd.read_excel(path, sheet_name="Table S1", header=3)
    pairs = table[["Isolate name", "Standardized name"]].dropna()
    return {
        str(name).strip(): str(member).strip()
        for name, member in pairs.itertuples(index=False)
    }


#: What a written strain name runs on through after a host token's match: the letters,
#: digits and punctuation strain names carry, a parenthesized part, and one space before
#: a ``Star`` or a ``(DE3)`` the source spaced out.
_NAME_TAIL: Final = re.compile(
    r"(?:[\w.\-\u2122\u0394]|\([\w.\-]+\)|[ ](?=star\b|\(DE3\)))*", re.IGNORECASE
)


def written_name(token: HostToken, text: str) -> str | None:
    """The strain name ``text`` writes where ``token`` matches, or None for no match.

    The match extended over the rest of the written name, so the ``BL21`` of "E. coli
    BL21star(DE3) cells" reads ``BL21star(DE3)``. This is the source's own label, kept
    for verification; it never selects a strain definition, because a definition is a
    reference plus edits and the label is neither.
    """
    found = re.search(token.pattern, text, re.IGNORECASE)
    if found is None:
        return None
    tail = _NAME_TAIL.match(text, found.end())
    end = found.end() if tail is None else tail.end()
    return text[found.start() : end].strip()


def is_reference_name(token: HostToken, written: str) -> bool:
    """True when the written name is the token's reference strain itself.

    A token with no ``reference_spellings`` names one strain, so every name it matched
    is that strain. A token that declares them is a family: a name those spellings
    match whole is the reference (``BL21 (DE3)`` and ``BL21-DE3`` both are), and any
    other is the reference plus edits the loader states.
    """
    if token.reference_spellings is None:
        return True
    return (
        re.fullmatch(token.reference_spellings, written.strip(), re.IGNORECASE)
        is not None
    )


def placement_of(token: HostToken, written: str) -> G2Placement | None:
    """The placement the token declares for the written name, or None when it declares
    none: the first entry whose ``names`` match the name whole, ignoring case.
    """
    found = next(
        (
            p
            for p in token.placements
            if re.fullmatch(p.names, written.strip(), re.IGNORECASE)
        ),
        None,
    )
    return None if found is None else found.record()


def _with_written(host: G2Host, token: HostToken, text: str) -> G2Host:
    """``host`` carrying the name the text writes, whether that is the reference, and
    how the name was placed on it when the token declares that.
    """
    written = written_name(token, text)
    if written is None or host.assembly_set is None:
        return host
    return host.model_copy(
        update={
            "written_as": written,
            "edits_on_reference": not is_reference_name(token, written),
            "placement": placement_of(token, written),
        }
    )


def hosts_named(row: CandidateRow) -> tuple[str, ...]:
    """Host names the row's text names, in :data:`HOSTS` order, for the row's organism."""
    if row.organism not in _ORGANISM_OF_TABLE_ROW:
        raise ValueError(f"{row.name}: unknown organism {row.organism!r}")
    named = [
        h.name
        for h in HOSTS
        if h.organism == row.organism and re.search(h.pattern, row.text)
    ]
    if not named and row.organism == "E. coli" and K12_LINEAGE.search(row.text):
        named = list(K12_READABLE_HOSTS)
    return tuple(named)


def g2_branch(row: CandidateRow) -> G2Branch:
    """``haplotype_mosaic`` for a segregant panel, ``assembly_set`` otherwise."""
    return "haplotype_mosaic" if row.seq_basis == "segregant-WGS" else "assembly_set"


def probe_host(name: str, data_root: str, *, verify: bool = True) -> G2Host:
    """What the genomes tier says about one host: resolvable, then readable."""
    token = next(h for h in HOSTS if h.name == name)
    if token.assembly_set is None:
        return G2Host(
            name=name,
            assembly_set=None,
            resolvable=False,
            readable=False,
            public=token.public_assembly,
        )
    manifest_path = (
        Path(assembly_set_dir(token.assembly_set, data_root)) / MANIFEST_FILENAME
    )
    if not manifest_path.is_file():
        return G2Host(
            name=name, assembly_set=token.assembly_set, resolvable=False, readable=False
        )
    manifest = load_genome_manifest(token.assembly_set, data_root)
    for rec in manifest.files:
        resolve(token.assembly_set, rec.path, verify=verify, data_root=data_root)
    derived = (
        derived_annotation_of(manifest)
        if token.assembly_set in DERIVED_ANNOTATION_ASSEMBLY_SETS
        else None
    )
    return G2Host(
        name=name,
        assembly_set=token.assembly_set,
        resolvable=True,
        readable=token.assembly_set in READABLE_ASSEMBLY_SETS,
        annotated=token.assembly_set in ANNOTATED_ASSEMBLY_SETS or derived is not None,
        panel_member=token.panel_member,
        derived_annotation=derived,
    )


def isolate_key(name: str) -> str:
    """An isolate name compared ignoring case, punctuation and whitespace."""
    return re.sub(r"[\W_]+", "", name).casefold()


def match_isolate(name: str, isolates: Isolates) -> str | None:
    """The Peter 2018 isolate name ``name`` denotes, or None.

    Exact first; else the one isolate whose name equals it ignoring case,
    punctuation and whitespace (``UWOPS87_2421`` is ``UWOPS87-2421``). Two isolates
    that compare equal that way match neither. Nothing is stripped: ``YJM975_1b``
    is not ``YJM975``, because a suffix may name another isolate and identity is
    not confirmed by spelling.
    """
    if name in isolates:
        return name
    key = isolate_key(name)
    found = [isolate for isolate in isolates if isolate_key(isolate) == key]
    return found[0] if len(found) == 1 else None


def _isolate_host(
    name: str, isolate: str, data_root: str, isolates: Isolates, *, verify: bool
) -> G2Host:
    """``name`` resolved as the Peter 2018 isolate ``isolate``, recording its member."""
    panel = probe_host("RM11-1a", data_root, verify=verify)
    return panel.model_copy(
        update={
            "name": name,
            "member": isolates[isolate],
            "isolate_name": isolate if isolate != name else None,
        }
    )


def _probe_token(
    token: HostToken, name: str, data_root: str, isolates: Isolates, *, verify: bool
) -> G2Host:
    """A host token's resolution, unless the name is a Peter 2018 isolate it shadows.

    A token with no assembly set and a public genome (``Sigma1278b``) only says the
    tier holds no set of its own; when the name is also an isolate name of Peter 2018
    Table S1, the isolate's assembly is the material. A token whose strain has no
    public genome still refuses. A token WITH a set (``SK1``, ``W303``) resolves to
    that set whatever the isolate table holds: one name, one reference, and a panel
    member it declares is only recorded.
    """
    if (
        token.assembly_set is None
        and token.public_assembly
        and token.organism == "S. cerevisiae"
    ):
        isolate = match_isolate(name, isolates)
        if isolate is not None:
            return _isolate_host(name, isolate, data_root, isolates, verify=verify)
    return probe_host(token.name, data_root, verify=verify)


def named_token(name: str, organism: str) -> HostToken | None:
    """The host token a stated name denotes: by the token's own name, then by pattern.

    A token's name is not always a name its pattern matches (``Peter 2018 isolates``
    is matched by ``1,011``), and a stored G2 names a host by its token, so the
    token's own name always denotes it: a re-evaluation that restates a host by the
    name the record holds reaches the token that host came from.
    """
    own = [h for h in HOSTS if h.organism == organism]
    exact = next((h for h in own if h.name == name), None)
    if exact is not None:
        return exact
    return next((h for h in own if re.search(h.pattern, name, re.IGNORECASE)), None)


def probe_named(
    name: str, organism: str, data_root: str, isolates: Isolates, *, verify: bool = True
) -> G2Host:
    """Resolve one strain name the paper gives, stated outside the row's text.

    A name a host token denotes (:func:`named_token`) resolves as that token does
    (:func:`_probe_token`);
    the match ignores case, because papers write ``S288c`` and ``BY4741`` alike. A
    name that is an isolate name of Peter 2018 Table S1 (:func:`match_isolate`)
    resolves to that member of the 1,011 assemblies; the match is by name alone and
    the verdict records the member. Any other name has no assembly set in the tier,
    so the row is blocked until one is deposited: a strain the gate cannot place is
    never skipped.
    """
    token = named_token(name, organism)
    if token is not None:
        host = _probe_token(token, name, data_root, isolates, verify=verify)
        return host if host.member is not None else _with_written(host, token, name)
    isolate = match_isolate(name, isolates) if organism == "S. cerevisiae" else None
    if isolate is not None:
        return _isolate_host(name, isolate, data_root, isolates, verify=verify)
    return G2Host(name=name, assembly_set=None, resolvable=False, readable=False)


def evaluate_g2(
    row: CandidateRow,
    data_root: str,
    *,
    source_kind: SourceKind | None,
    verify: bool = True,
    stated_hosts: tuple[str, ...] = (),
    isolates: Isolates | None = None,
) -> GateRun:
    """Resolve every host the row names; the worst host decides (plan decision 5).

    A check on the strain background a candidate names, run once per candidate row:
    each host must resolve to a genomes-tier assembly set (``assembly_set``) or, for a
    segregant panel, its parents to the sets of a declared probabilistic representation
    (``haplotype_mosaic``). It is not a per-record gate. Whether each released gene name
    or position is a locus of that assembly is never asked here, and never decides
    whether a record is stored: it is a reported verification finding
    (``torchcell.verification.report.FindingClass.report``) and a modeling-time choice.
    """
    branch = g2_branch(row)
    names = hosts_named(row)
    if stated_hosts:
        return _g2_with_stated_hosts(
            row, names, stated_hosts, data_root, isolates, verify=verify
        )
    if not names and source_kind == "aggregation":
        return GateRun(
            result=unmeasured(
                "G2",
                "an aggregation names no single host: hosts are per source record and "
                "are resolved per source study, not off the row",
            )
        )
    if not names or (branch == "haplotype_mosaic" and len(names) < 2):
        record = G2Record(
            branch=branch,
            outcome="absent_unnamed",
            hosts=tuple(probe_host(n, data_root, verify=verify) for n in names),
        )
        reason = (
            f"{branch}: the row names {len(names)} host(s) "
            f"({', '.join(names) or 'none'}); refused like Excluded.rule='no-sequence'"
        )
    else:
        hosts = tuple(
            _with_written(
                probe_host(n, data_root, verify=verify),
                next(h for h in HOSTS if h.name == n),
                row.text,
            )
            for n in names
        )
        record = G2Record(branch=branch, outcome=worst_g2_outcome(hosts), hosts=hosts)
        reason = f"{branch}: " + "; ".join(_host_phrase(h) for h in hosts)
    outcome, kind = G2_GATE[record.outcome]
    return GateRun(
        result=GateResult(gate="G2", outcome=outcome, reason=reason, blocked_kind=kind),
        record=record,
    )


def _g2_with_stated_hosts(
    row: CandidateRow,
    row_names: tuple[str, ...],
    stated: tuple[str, ...],
    data_root: str,
    isolates: Isolates | None,
    *,
    verify: bool,
) -> GateRun:
    """G2 over the row's hosts plus the strain names the paper states.

    A mosaic still needs exactly two parents; any other count is refused with the
    count, since a panel with more founders has no declared representation.
    """
    branch = g2_branch(row)
    table = isolates if isolates is not None else {}
    hosts = [
        _with_written(
            _probe_token(token, n, data_root, table, verify=verify), token, row.text
        )
        for n in row_names
        for token in (next(h for h in HOSTS if h.name == n),)
    ]
    references = {h.name: strain_key(h.name) for h in hosts}
    for name in stated:
        host = probe_named(name, row.organism, data_root, table, verify=verify)
        if host.name not in references:
            hosts.append(host)
            token = named_token(name, row.organism)
            references[host.name] = strain_key(
                reference_of(token) if token is not None else host.name
            )
    if branch == "haplotype_mosaic":
        hosts = _distinct_references(hosts, references)
    if branch == "haplotype_mosaic" and len(hosts) != 2:
        record = G2Record(branch=branch, outcome="absent_unnamed", hosts=tuple(hosts))
        reason = (
            f"{branch}: {len(hosts)} parent(s) named "
            f"({', '.join(h.name for h in hosts)}); a mosaic needs exactly two"
        )
    else:
        record = G2Record(
            branch=branch, outcome=worst_g2_outcome(tuple(hosts)), hosts=tuple(hosts)
        )
        reason = f"{branch}: " + "; ".join(_host_phrase(h) for h in hosts)
    outcome, kind = G2_GATE[record.outcome]
    return GateRun(
        result=GateResult(gate="G2", outcome=outcome, reason=reason, blocked_kind=kind),
        record=record,
    )


def _distinct_references(
    hosts: list[G2Host], references: dict[str, str]
) -> list[G2Host]:
    """One host per reference strain, in the order the references were first named.

    A mosaic's parents are genomes. A strain and a name placed on it (a spore of the
    strain, a marked derivative: ``MTF2621`` on ``4CAR1``) are one parent, so they
    count once; the host kept is the reference itself when it was named, else the
    first name placed on it.
    """
    kept: dict[str, G2Host] = {}
    for host in hosts:
        key = references[host.name]
        if key not in kept or strain_key(host.name) == key:
            kept[key] = host
    return list(kept.values())


def restated_hosts(record: G2Record, row: CandidateRow) -> tuple[str, ...]:
    """The host names an earlier G2 was given beyond the row's own text.

    What a re-evaluation of G2 passes as ``stated_hosts`` so that it asks about the
    same strains: every host of the record the row's text does not name, under the
    name the source writes when the gate recorded one (``BY4741``, not the ``S288C``
    it resolved to).
    """
    named = set(hosts_named(row))
    return tuple(h.written_as or h.name for h in record.hosts if h.name not in named)


def _host_phrase(host: G2Host) -> str:
    """How one host resolved, plus the written name when it is not the reference."""
    phrase = _resolution_phrase(host)
    if host.panel_member is not None and host.resolvable:
        phrase = (
            f"{phrase}; the same strain is also Peter 2018 member "
            f"{host.panel_member}, a second representation and not a second host"
        )
    if host.derived_annotation is not None:
        phrase = f"{phrase}; {derived_phrase(host.derived_annotation)}"
    if host.edits_on_reference:
        phrase = (
            f"{phrase}; the source writes {host.written_as!r}, which is that reference "
            "plus the edits the loader states"
        )
    if host.placement is None:
        return phrase
    how = (
        "by INFERENCE, which no source prints"
        if host.placement.kind == "inferred"
        else "by quote"
    )
    return (
        f"{phrase}; {host.written_as!r} is placed on that reference {how}: "
        f"{host.placement.basis}"
    )


def derived_phrase(derived: G2DerivedAnnotation) -> str:
    """The derived annotation in the G2 reason: what it is, what lifted, its caveats."""
    return (
        f"its annotation is DERIVED, not released: a {derived.tool} "
        f"{derived.tool_version} {derived.method} of {derived.source_assembly_set} "
        f"(job {derived.slurm_job_id}), {derived.verified_lifted:,} of "
        f"{derived.verified_orfs:,} Verified ORFs placed and "
        f"{derived.verified_intact:,} intact; the method's exact-CDS agreement with "
        f"released annotations is {derived.exact_cds_agreement_min:.1%} to "
        f"{derived.exact_cds_agreement_max:.1%} (job {derived.validation_job}); "
        + "; ".join(derived.caveats[1:])
    )


def _resolution_phrase(host: G2Host) -> str:
    if not host.public:
        return f"{host.name} has no public genome (refused: FASTA and GFF required)"
    if host.assembly_set is None:
        return f"{host.name} has no assembly set (genomes-tier deposit PR first)"
    if not host.resolvable:
        return f"{host.name} -> {host.assembly_set} is not in the tier"
    if host.annotated is False:
        return (
            f"{host.name} -> {host.assembly_set} has sequence but no gene annotation "
            "(backlog: develop the GFF)"
        )
    if not host.readable:
        return (
            f"{host.name} -> {host.assembly_set} resolves but no genome class reads it"
        )
    if host.member is not None:
        how = (
            f"isolate name {host.isolate_name}, ignoring case and punctuation"
            if host.isolate_name
            else "isolate name"
        )
        return (
            f"{host.name} -> {host.assembly_set} member {host.member} "
            f"(matched by {how}) resolves and reads"
        )
    return f"{host.name} -> {host.assembly_set} resolves and reads"


# --------------------------------------------------------------------------- #
# G3: deposit inventory
# --------------------------------------------------------------------------- #
_EOCD_SIGNATURE: Final = b"PK\x05\x06"
_EOCD_FIXED_BYTES: Final = 22
_XLSX_SUFFIXES: Final = (".xlsx", ".xlsm")
INVENTORY_PREFIXES: Final = ("si/", "data/")


_CENTRAL_DIRECTORY_SIGNATURE: Final = b"PK\x01\x02"
_ZIP64_LOCATOR_SIGNATURE: Final = b"PK\x06\x07"
_ZIP64_SENTINEL: Final = 0xFFFFFFFF


def _is_eocd(data: bytes, eocd: int) -> bool:
    """Whether the signature at ``eocd`` is a real end-of-central-directory record.

    The four signature bytes also occur by chance inside compressed member data (the
    Hackett 2020 IDEA zip, 368 MB, carries one at byte 164,465,128 ahead of its real
    record), so a candidate counts only when its own fields agree with the bytes: the
    record and its comment fit, and the central directory it points to ends exactly at
    the record and starts with a central-directory header. A zip64 record stores the
    0xFFFFFFFF sentinel there and is preceded by the zip64 locator instead.
    """
    if eocd + _EOCD_FIXED_BYTES > len(data):
        return False
    cd_size = int.from_bytes(data[eocd + 12 : eocd + 16], "little")
    cd_offset = int.from_bytes(data[eocd + 16 : eocd + 20], "little")
    comment_length = int.from_bytes(data[eocd + 20 : eocd + 22], "little")
    if eocd + _EOCD_FIXED_BYTES + comment_length > len(data):
        return False
    if _ZIP64_SENTINEL in (cd_size, cd_offset):
        return data[eocd - 20 : eocd - 16] == _ZIP64_LOCATOR_SIGNATURE
    if cd_offset + cd_size != eocd:
        return False
    return cd_size == 0 or data[cd_offset : cd_offset + 4] == (
        _CENTRAL_DIRECTORY_SIGNATURE
    )


def leading_archive(data: bytes) -> bytes:
    """The bytes up to and including the FIRST end-of-central-directory record.

    The concatenated-archive pattern of ``torchcell/datasets/ecoli/tong2020.py``: a file
    that is a complete zip followed by more bytes reads as the trailing archive, so the
    leading archive is hashed separately. Only a candidate :func:`_is_eocd` accepts is a
    record, so a signature inside compressed data does not truncate the archive.
    """
    eocd = data.find(_EOCD_SIGNATURE)
    if eocd < 0:
        raise ValueError("no zip end-of-central-directory record in the bytes")
    while eocd >= 0 and not _is_eocd(data, eocd):
        eocd = data.find(_EOCD_SIGNATURE, eocd + 1)
    if eocd < 0:
        raise ValueError(
            "no consistent zip end-of-central-directory record: every signature found "
            "disagrees with the central directory it would point to"
        )
    comment_length = int.from_bytes(data[eocd + 20 : eocd + 22], "little")
    return data[: eocd + _EOCD_FIXED_BYTES + comment_length]


def _zip_ok(data: bytes) -> bool:
    """``testzip()`` over the archive; a directory that will not open, or a member
    whose deflate stream is corrupt (``zlib.error``, raised before the CRC check), is bad.
    """
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            return archive.testzip() is None
    except (zipfile.BadZipFile, zlib.error):
        return False


def _sheet_counts(data: bytes) -> tuple[SheetCount, ...]:
    workbook = load_workbook(io.BytesIO(data), read_only=True)
    counts = tuple(
        SheetCount(sheet=ws.title, rows=sum(1 for _ in ws.iter_rows(values_only=True)))
        for ws in workbook.worksheets
    )
    workbook.close()
    return counts


def inventory_file(
    tree: Literal["library", "raw"], root: Path, entry: Any
) -> InventoryFile:
    """Measure one manifest entry's bytes (``entry`` is an ``ArtifactRecord``)."""
    path = root / entry.path
    method = entry.retrieval.method.value if entry.retrieval is not None else None
    base: dict[str, Any] = {
        "tree": tree,
        "path": entry.path,
        "role": entry.role,
        "bytes": entry.bytes,
        "sha256_manifest": entry.sha256,
        "retrieval_method": method,
    }
    if not path.is_file():
        return InventoryFile(
            **base,
            sha256_disk=None,
            is_zip=False,
            zip_ok=None,
            leading_archive_sha256=None,
        )
    data = path.read_bytes()
    is_zip = data.startswith(b"PK\x03\x04")
    leading_sha: str | None = None
    zip_ok: bool | None = None
    sheets: tuple[SheetCount, ...] = ()
    if is_zip and _EOCD_SIGNATURE not in data:
        zip_ok = False  # a truncated archive: no end-of-central-directory record
    elif is_zip:
        leading = leading_archive(data)
        if len(leading) < len(data):
            leading_sha = hashlib.sha256(leading).hexdigest()
        zip_ok = _zip_ok(leading)
        if zip_ok and entry.path.lower().endswith(_XLSX_SUFFIXES):
            sheets = _sheet_counts(leading)
    return InventoryFile(
        **base,
        sha256_disk=hashlib.sha256(data).hexdigest(),
        is_zip=is_zip,
        zip_ok=zip_ok,
        leading_archive_sha256=leading_sha,
        sheets=sheets,
    )


def inventory(citation_key: str, data_root: str) -> InventoryRecord | None:
    """Walk both mirrors' manifests for ``si/`` and ``data/``; None when neither exists."""
    trees: list[Literal["library", "raw"]] = []
    files: list[InventoryFile] = []
    walls: list[str] = []
    for tree, top in (("library", LIBRARY_DIR), ("raw", RAW_DIR)):
        root = Path(data_root) / top / citation_key
        manifest_path = root / MANIFEST_FILENAME
        if not manifest_path.is_file():
            continue
        trees.append(tree)  # type: ignore[arg-type]
        manifest = Manifest.model_validate_json(manifest_path.read_text())
        for entry in manifest.files:
            if not entry.path.startswith(INVENTORY_PREFIXES):
                continue
            measured = inventory_file(tree, root, entry)  # type: ignore[arg-type]
            files.append(measured)
            if (
                measured.sha256_disk is None
                and entry.retrieval is not None
                and entry.retrieval.method == RetrievalMethod.manual_browser
            ):
                walls.append(f"{tree}:{entry.path}: {entry.retrieval.params}")
    if not trees:
        return None
    return InventoryRecord(
        citation_key=citation_key,
        trees_read=tuple(trees),
        files=tuple(files),
        walls=tuple(walls),
    )


# --------------------------------------------------------------------------- #
# G1 + G3: a table printed in the article as the released artifact
# --------------------------------------------------------------------------- #
#: Owner, 2026-12-17: "Yes, if it has strains, then we need them, so this should be
#: admitted and we should adjust our rule accordingly." A paper with no data supplement
#: whose per-strain values are a table of the article itself is admitted with that table
#: as the release, under three conditions :func:`admit_article_table` checks.
ARTICLE_TABLES_DIR: Final = REPO / "database" / "candidates" / "article_tables"
ARTICLE_SOURCE: Final = "paper.md"
_SHA256: Final = r"^[0-9a-f]{64}$"

#: The conditions of the route, in the order they are checked:
#:   no_supplement      neither mirror lists a file under si/ or data/
#:   committed_script   the extraction was made by a script committed at HEAD, byte for
#:                      byte (its sha256 at HEAD is the one the extraction records)
#:   pinned_to_article  the extraction's sha256 is the library manifest's for paper.md,
#:                      the bytes on disk hash the same, and every extracted line is that
#:                      line of paper.md verbatim
ArticleTableCondition = Literal[
    "no_supplement", "committed_script", "pinned_to_article"
]


class ArticleTableLine(_Frozen):
    """One line of the article's OCR text, by its 1-based line number."""

    line: int = Field(ge=1)
    text: str = Field(min_length=1)


class ArticleTableExtraction(_Frozen):
    """A table printed in the article, as a committed script extracted it from paper.md.

    Written by :func:`extract_article_table` to
    ``database/candidates/article_tables/<citation_key>.json``; the gate never trusts it,
    it re-checks every condition against the mirror and the repository.
    """

    citation_key: str = Field(min_length=1)
    label: str = Field(min_length=1, description="the article's name, e.g. 'Table I'")
    source_path: Literal["paper.md"]
    source_sha256: str = Field(pattern=_SHA256)
    script: str = Field(min_length=1, description="repo-relative path of the script")
    script_sha256: str = Field(pattern=_SHA256)
    caption: ArticleTableLine
    rows: tuple[ArticleTableLine, ...] = Field(min_length=1)


class ArticleTableAdmission(_Frozen):
    """Whether an extraction is admitted as the release, and the condition that failed."""

    extraction: ArticleTableExtraction
    failed: ArticleTableCondition | None
    reason: str = Field(min_length=1)
    article_file: InventoryFile | None = Field(
        description="paper.md as G3 measured it; set when, and only when, admitted"
    )

    @model_validator(mode="after")
    def _file_iff_admitted(self) -> ArticleTableAdmission:
        if (self.failed is None) != (self.article_file is not None):
            raise ValueError("article_file is set when, and only when, admitted")
        return self

    @property
    def admitted(self) -> bool:
        """Every condition held."""
        return self.failed is None

    def summary(self) -> str:
        """The route's verdict in one clause, for a gate reason."""
        if self.admitted:
            return f"article table: {self.reason}"
        return f"article-table route not used, {self.failed} failed: {self.reason}"


def _manifest_entry(root: Path, path: str) -> Any:
    """The library manifest's entry for ``path`` under ``root``, None if not listed."""
    manifest_path = root / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return None
    manifest = Manifest.model_validate_json(manifest_path.read_text())
    return next((e for e in manifest.files if e.path == path), None)


def extract_article_table(
    citation_key: str,
    data_root: str,
    *,
    label: str,
    caption: str,
    rows: str,
    script: str,
    repo: Path = REPO,
) -> ArticleTableExtraction:
    """Extract an article table from the mirrored paper.md, for a committed script.

    ``caption`` and ``rows`` are regexes matched (``re.match``) against each line of
    paper.md; exactly one line must match ``caption`` and at least one ``rows``. The
    bytes must hash as the library manifest pins them. ``script`` is the calling
    script's path relative to ``repo``, hashed from disk.
    """
    root = Path(data_root) / LIBRARY_DIR / citation_key
    entry = _manifest_entry(root, ARTICLE_SOURCE)
    if entry is None:
        raise ValueError(f"{citation_key}: the library manifest lists no paper.md")
    data = (root / ARTICLE_SOURCE).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != entry.sha256:
        raise ValueError(
            f"{citation_key}: paper.md hashes {digest}, the manifest pins {entry.sha256}"
        )
    lines = data.decode("utf-8").splitlines()
    captions = [
        ArticleTableLine(line=n, text=t)
        for n, t in enumerate(lines, 1)
        if re.match(caption, t)
    ]
    if len(captions) != 1:
        raise ValueError(f"{citation_key}: {len(captions)} lines match {caption!r}")
    matched = tuple(
        ArticleTableLine(line=n, text=t)
        for n, t in enumerate(lines, 1)
        if re.match(rows, t)
    )
    if not matched:
        raise ValueError(f"{citation_key}: no line matches {rows!r}")
    return ArticleTableExtraction(
        citation_key=citation_key,
        label=label,
        source_path=ARTICLE_SOURCE,
        source_sha256=digest,
        script=script,
        script_sha256=hashlib.sha256((repo / script).read_bytes()).hexdigest(),
        caption=captions[0],
        rows=matched,
    )


def article_table_path(citation_key: str, store_dir: Path = ARTICLE_TABLES_DIR) -> Path:
    """Where the extraction for ``citation_key`` is committed."""
    return store_dir / f"{citation_key}.json"


def write_article_table(
    extraction: ArticleTableExtraction, store_dir: Path = ARTICLE_TABLES_DIR
) -> Path:
    """Write the extraction as JSON; the script's caller commits it."""
    path = article_table_path(extraction.citation_key, store_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(extraction.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def _committed_sha256(repo: Path, path: str) -> str | None:
    """sha256 of ``path`` as committed at HEAD of ``repo``; None when not committed."""
    shown = subprocess.run(
        ["git", "-C", str(repo), "show", f"HEAD:{path}"],
        capture_output=True,
        check=False,
    )
    if shown.returncode != 0:
        return None
    return hashlib.sha256(shown.stdout).hexdigest()


def admit_article_table(
    extraction: ArticleTableExtraction,
    record: InventoryRecord | None,
    data_root: str,
    *,
    repo: Path = REPO,
) -> ArticleTableAdmission:
    """Check the three conditions in order; the first that fails is named."""

    def refuse(condition: ArticleTableCondition, reason: str) -> ArticleTableAdmission:
        return ArticleTableAdmission(
            extraction=extraction, failed=condition, reason=reason, article_file=None
        )

    x = extraction
    if record is not None and record.files:
        held = ", ".join(f"{f.tree}:{f.path}" for f in record.files)
        return refuse("no_supplement", f"the mirror holds a supplement ({held})")
    committed = _committed_sha256(repo, x.script)
    if committed is None:
        return refuse("committed_script", f"{x.script} is not committed at HEAD")
    if committed != x.script_sha256:
        return refuse(
            "committed_script",
            f"{x.script} at HEAD hashes {committed}, the extraction was made by "
            f"{x.script_sha256}: re-run the script and commit its output",
        )
    root = Path(data_root) / LIBRARY_DIR / x.citation_key
    entry = _manifest_entry(root, x.source_path)
    if entry is None:
        return refuse(
            "pinned_to_article", f"the library manifest lists no {x.source_path}"
        )
    if x.source_sha256 != entry.sha256:
        return refuse(
            "pinned_to_article",
            f"the extraction pins {x.source_path} at {x.source_sha256}, the manifest "
            f"at {entry.sha256}",
        )
    measured = inventory_file("library", root, entry)
    if not measured.intact:
        return refuse(
            "pinned_to_article",
            f"{x.source_path} on disk hashes {measured.sha256_disk}, the manifest "
            f"pins {entry.sha256}",
        )
    lines = (root / x.source_path).read_text(encoding="utf-8").splitlines()
    for kept in (x.caption, *x.rows):
        on_disk = lines[kept.line - 1] if kept.line <= len(lines) else None
        if on_disk != kept.text:
            return refuse(
                "pinned_to_article",
                f"line {kept.line} of {x.source_path} is not the extracted text "
                f"{kept.text!r}",
            )
    return ArticleTableAdmission(
        extraction=x,
        failed=None,
        reason=f"{x.label} of {x.source_path} (sha256 {x.source_sha256}), "
        f"{len(x.rows)} row(s) extracted by {x.script}; the mirror holds no supplement",
        article_file=measured,
    )


def article_table_admission(
    citation_key: str,
    data_root: str,
    record: InventoryRecord | None,
    *,
    store_dir: Path = ARTICLE_TABLES_DIR,
    repo: Path = REPO,
) -> ArticleTableAdmission | None:
    """The committed extraction for ``citation_key`` checked; None when none exists."""
    path = article_table_path(citation_key, store_dir)
    if not path.is_file():
        return None
    extraction = ArticleTableExtraction.model_validate_json(path.read_text())
    if extraction.citation_key != citation_key:
        raise ValueError(f"{path} holds the extraction for {extraction.citation_key}")
    return admit_article_table(extraction, record, data_root, repo=repo)


def article_table_evidence(admission: ArticleTableAdmission) -> SourcedValue:
    """The table's caption, quoted from paper.md at the pinned sha256."""
    x = admission.extraction
    return SourcedValue(
        value=x.label,
        provenance=Provenance(
            source_uri=x.source_path,
            citation_key=x.citation_key,
            sha256=x.source_sha256,
            method=x.script,
            page=f"line {x.caption.line}",
        ),
        quote=x.caption.text,
    )


def evaluate_g3(
    record: InventoryRecord | None, article: ArticleTableAdmission | None = None
) -> GateRun:
    """Pass an intact deposit; block on a wall or a missing scripted file; fail on drift.

    With no supplement, an admitted article table (:func:`admit_article_table`) is the
    inventory: paper.md, measured, is the record's one file.
    """
    if article is not None and article.admitted:
        if record is None or article.article_file is None:
            raise ValueError("an admitted article table implies a library manifest")
        return GateRun(
            result=GateResult(gate="G3", outcome="pass", reason=article.summary()),
            record=InventoryRecord(
                citation_key=record.citation_key,
                trees_read=record.trees_read,
                files=(article.article_file,),
            ),
        )
    route = "" if article is None else f"; {article.summary()}"
    if record is None:
        return GateRun(
            result=unmeasured(
                "G3", f"no manifest in the literature or the raw mirror{route}"
            )
        )
    if not record.files:
        return GateRun(
            result=unmeasured(
                "G3",
                f"the manifests in {record.trees_read} list nothing under si/ or "
                f"data/{route}",
            ),
            record=None,
        )
    drifted = [f for f in record.files if f.sha256_disk is not None and not f.intact]
    missing = [f for f in record.files if f.sha256_disk is None]
    counted = sum(s.rows for f in record.files for s in f.sheets)
    summary = (
        f"{len(record.files)} file(s) in {'+'.join(record.trees_read)}, "
        f"{counted} worksheet row(s) counted"
    )
    if drifted:
        names = ", ".join(f"{f.tree}:{f.path}" for f in drifted)
        result = GateResult(
            gate="G3",
            outcome="fail",
            reason=f"{summary}; sha256 drift or a bad zip member: {names}",
        )
    elif record.walls:
        result = GateResult(
            gate="G3",
            outcome="blocked",
            blocked_kind="wall",
            reason=f"{summary}; behind a manual_browser wall: {'; '.join(record.walls)}",
        )
    elif missing:
        names = ", ".join(f"{f.tree}:{f.path}" for f in missing)
        result = GateResult(
            gate="G3",
            outcome="blocked",
            blocked_kind="deposit",
            reason=f"{summary}; listed but not on disk, re-run the retrieval: {names}",
        )
    else:
        result = GateResult(gate="G3", outcome="pass", reason=f"{summary}; all intact")
    return GateRun(result=result, record=record)


# --------------------------------------------------------------------------- #
# G4-key: identifiers against every dataset module
# --------------------------------------------------------------------------- #
#: Accession shapes, from experiments/database/scripts/check_candidate_overlap.py (a
#: bare number is never enough, so the PubChem form keeps its AID prefix).
ACCESSION: Final = re.compile(
    r"(GSE\d+|PXD\d+|PRJ[EN][AB]\d+|E-MTAB-\d+|SRP\d+|AID\s*\d+|MTBLS\d+|"
    r"10\.5061/dryad\.[A-Za-z0-9]+)"
)
#: Module-level names a dataset module declares its own paper's DOI under.
OWN_DOI_NAMES: Final = frozenset({"DOI", "PAPER_DOI"})


class ModuleKeys(_Frozen):
    """What a dataset module declares and says: its key, its DOI, its source text."""

    path: str = Field(description="repo-relative path of the module")
    citation_key: str | None
    own_dois: tuple[str, ...]
    text: str


def _module_constants(tree: ast.Module) -> dict[str, str]:
    out: dict[str, str] = {}
    for node in tree.body:
        target: ast.expr | None = None
        value: ast.expr | None = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign):
            target, value = node.target, node.value
        if (
            isinstance(target, ast.Name)
            and isinstance(value, ast.Constant)
            and isinstance(value.value, str)
        ):
            out[target.id] = value.value
    return out


def module_index(datasets_dir: Path = DATASETS_DIR) -> tuple[ModuleKeys, ...]:
    """Every module under ``datasets_dir``, parsed with ``ast`` (nothing is imported)."""
    out: list[ModuleKeys] = []
    for path in sorted(datasets_dir.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        constants = _module_constants(ast.parse(text))
        out.append(
            ModuleKeys(
                path=path.relative_to(datasets_dir.parents[1]).as_posix(),
                citation_key=constants.get("CITATION_KEY"),
                own_dois=tuple(
                    sorted(v for k, v in constants.items() if k in OWN_DOI_NAMES)
                ),
                text=text,
            )
        )
    return tuple(out)


def citation_key_for_doi(
    doi: str, index: tuple[ModuleKeys, ...], data_root: str | None
) -> str | None:
    """The citation key a DOI is filed under: a module's own DOI, else a mirror manifest.

    A mirror manifest that fails validation is skipped with a warning naming its key
    (it cannot be searched, and another key's record must not block this lookup).
    """
    keys = {m.citation_key for m in index if doi in m.own_dois and m.citation_key}
    if len(keys) > 1:
        raise LookupError(
            f"{doi}: modules disagree on its citation key: {sorted(keys)}"
        )
    if keys:
        return keys.pop()
    if data_root is None:
        return None
    for top in (LIBRARY_DIR, RAW_DIR):
        base = Path(data_root) / top
        if not base.is_dir():
            continue
        scan = scan_mirror(base)
        # Another key's broken record must not stop this row's lookup (#923); it is
        # named here and stays a failure under ``python -m
        # torchcell.literature.manifest validate`` and the --data mirror test.
        for failure in scan.failures:
            log.warning(
                "%s/%s: manifest fails validation (%d errors), not searched for %s; "
                "run `python -m torchcell.literature.manifest validate`",
                top,
                failure.citation_key,
                failure.n_errors,
                doi,
            )
        for manifest in scan.manifests.values():
            if manifest.doi is not None and manifest.doi.lower() == doi.lower():
                return manifest.citation_key
    return None


def evaluate_g4_key(
    row: CandidateRow,
    citation_key: str,
    index: tuple[ModuleKeys, ...],
    *,
    doi_to_pmid: Mapping[str, str] | None,
    aggregator_pmids: Mapping[str, frozenset[str]] | None,
) -> GateRun:
    """DOI, accession and PMID against every dataset module; fail on another's key."""
    doi = row.doi
    own_modules = {m.path for m in index if m.citation_key == citation_key}
    hits: list[G4KeyHit] = []
    relation: G4Relation
    if doi is not None:
        for m in index:
            if doi in m.own_dois:
                relation = "own" if m.path in own_modules else "primary_of_other"
                hits.append(
                    G4KeyHit(key_kind="doi", key=doi, where=m.path, relation=relation)
                )
            elif doi in m.text:
                relation = "own" if m.path in own_modules else "mentioned"
                hits.append(
                    G4KeyHit(key_kind="doi", key=doi, where=m.path, relation=relation)
                )
    accessions = tuple(sorted(set(ACCESSION.findall(f"{row.accession} {row.url}"))))
    for token in accessions:
        for m in index:
            if token in m.text:
                relation = "own" if m.path in own_modules else "primary_of_other"
                hits.append(
                    G4KeyHit(
                        key_kind="accession", key=token, where=m.path, relation=relation
                    )
                )
    pmid = None
    if doi is not None and doi_to_pmid is not None:
        pmid = doi_to_pmid.get(doi.lower())
    pmid_checked = pmid is not None and aggregator_pmids is not None
    if pmid is not None and aggregator_pmids is not None:
        for name, pmids in sorted(aggregator_pmids.items()):
            if pmid in pmids:
                hits.append(
                    G4KeyHit(
                        key_kind="pmid",
                        key=pmid,
                        where=name,
                        relation="aggregator_source",
                    )
                )
    record = G4KeyRecord(
        doi=doi,
        pmid=pmid,
        accessions=accessions,
        hits=tuple(hits),
        pmid_checked=pmid_checked,
    )
    return GateRun(result=g4_result(record, None), record=record)


def g4_result(key: G4KeyRecord, value: G4ValueRecord | None) -> GateResult:
    """G4 refuses duplicate CONTENT, never a shared identifier on its own.

    Owner, 2026-10-12 (#913): "we just don't want accidential duplicate data... or even
    data that was duplicate then waas preprocessed differently st it is hard to tell it
    is duplicate... in all cases where we collect compendium data / aggregated data
    from db or follow up study - the answer is to alwayst try to eventually collect it
    from source." So a compendium, a database aggregate or a follow-up study that cites
    a primary paper's DOI, accession or PMID is the DERIVED copy, and the primary
    release is the source that is always collected. A key found in another module
    (``G4KeyRecord.overlapping``) therefore does not fail G4 by itself: it makes the
    content comparison (G4-value, ``candidate-gate overlap``) mandatory.

    - a value record whose every released column is matched by a served sample within
      tolerance is a genuine duplicate (the same released values under another key) and
      FAILS, shared key or not;
    - an overlapping key with no value record is ``unmeasured``: the content has not
      been compared yet, so the row cannot be admitted, and nothing is refused on the
      identifier alone;
    - an overlapping key with a value record that is not subsumed PASSES, and the reason
      names the shared key and the store compared against.
    """
    overlapping = key.overlapping
    shared = "; ".join(f"{h.key_kind} {h.key} in {h.where}" for h in overlapping)
    if value is not None and value.subsumed:
        worst = max(m.best_max_abs_diff for m in value.matches)
        margins = [m.margin for m in value.matches if m.margin is not None]
        margin = f", nearest-wrong margin >= {min(margins):.3g}" if margins else ""
        return GateResult(
            gate="G4",
            outcome="fail",
            reason=f"subsumed: every released column matches a sample of {value.store} "
            f"within {value.tolerance} (max abs diff {worst:.3g}{margin})",
        )
    if overlapping and value is None:
        return GateResult(
            gate="G4",
            outcome="unmeasured",
            reason=f"key shared with {shared}: a citation is not a duplicate; compare "
            "the released values against that store (candidate-gate overlap) before "
            "admitting",
        )
    if overlapping and value is not None:
        return GateResult(
            gate="G4",
            outcome="pass",
            reason=f"key shared with {shared}, content not held: released values "
            f"checked on {len(value.matches)} column(s) against {value.store}, not "
            "subsumed (the compendium is the derived copy; the primary release is "
            "collected from source)",
        )
    mentioned = sum(h.relation == "mentioned" for h in key.hits)
    pmid = "PMID checked against aggregators" if key.pmid_checked else "no PMID check"
    values = (
        f"values checked on {len(value.matches)} column(s), not subsumed"
        if value is not None
        else "values not compared (no dev store named)"
    )
    return GateResult(
        gate="G4",
        outcome="pass",
        reason=f"no key held by another module ({mentioned} mention(s)); {pmid}; {values}",
    )


# --------------------------------------------------------------------------- #
# G4-value: released values against a dev store, read-only
# --------------------------------------------------------------------------- #
class DirtyStoreError(RuntimeError):
    """The dev store was built from a tree with uncommitted changes (gotcha 6)."""


def _dotted(record: Any, path: str) -> Any:
    out = record
    for part in path.split("."):
        out = out[int(part)] if isinstance(out, list) else out[part]
    return out


def read_store_values(
    store_dir: str,
    *,
    sample_path: str,
    key_path: str,
    value_path: str,
    samples: frozenset[str] | None = None,
) -> tuple[int, str | None, dict[str, dict[str, float]]]:
    """``(records read, build commit, {sample: {key: value}})`` off a dev store's LMDB.

    Opens ``processed/lmdb`` read-only and never instantiates the dataset class, so no
    ``process()`` or download can run. Refuses a store with no build manifest and one
    built from a dirty tree. Interned ``$ref`` pointers are resolved the way
    ``ExperimentDataset.get_single_item`` resolves them.
    """
    from torchcell.data.experiment_dataset import resolve_interned
    from torchcell.provenance.build_manifest import BuildManifest

    root = Path(store_dir)
    manifest_path = root / "preprocess" / "build_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"{manifest_path}: no build manifest; not a built store"
        )
    manifest = BuildManifest.model_validate_json(manifest_path.read_text())
    if manifest.torchcell_dirty:
        raise DirtyStoreError(
            f"{store_dir} was built from a dirty tree at {manifest.torchcell_commit}; "
            "rebuild it from a clean commit before comparing values"
        )
    lmdb_dir = root / "processed" / "lmdb"
    if not lmdb_dir.is_dir():
        raise FileNotFoundError(f"{lmdb_dir}: the store has no records LMDB")
    interned: dict[str, Any] = {}
    interned_dir = root / "processed" / "interned"
    if interned_dir.is_dir():
        ienv = lmdb.open(str(interned_dir), readonly=True, lock=False)
        with ienv.begin() as txn:
            for key, value in txn.cursor():
                interned[key.decode()] = pickle.loads(value)
        ienv.close()
    env = lmdb.open(str(lmdb_dir), readonly=True, lock=False, readahead=False)
    values: dict[str, dict[str, float]] = {}
    n = 0
    with env.begin() as txn:
        for _, raw in txn.cursor():
            n += 1
            record = resolve_interned(pickle.loads(raw), interned)
            sample = str(_dotted(record, sample_path))
            if samples is not None and sample not in samples:
                continue
            values.setdefault(sample, {})[str(_dotted(record, key_path))] = float(
                _dotted(record, value_path)
            )
    env.close()
    return n, manifest.torchcell_commit, values


def match_by_value(
    released: Mapping[str, Mapping[str, float]],
    served: Mapping[str, Mapping[str, float]],
) -> tuple[G4ValueMatch, ...]:
    """Score every released column against every served sample by max abs difference.

    A sample is scored only on the keys it shares with the column; a sample sharing none
    is skipped. The best and the runner-up are kept, so the margin of the identification
    is part of the record (the Thompson 2019 lysine measurement, PR #856).
    """
    out: list[G4ValueMatch] = []
    for column, reported in sorted(released.items()):
        scores: list[tuple[float, str, int]] = []
        for sample, held in sorted(served.items()):
            shared = [k for k in reported if k in held]
            if not shared:
                continue
            diff = max(abs(held[k] - reported[k]) for k in shared)
            scores.append((diff, sample, len(shared)))
        if not scores:
            raise LookupError(
                f"released column {column!r} shares no key with any sample"
            )
        scores.sort()
        best, runner = scores[0], scores[1] if len(scores) > 1 else None
        out.append(
            G4ValueMatch(
                released_column=column,
                best_sample=best[1],
                best_max_abs_diff=best[0],
                runner_up_sample=runner[1] if runner else None,
                runner_up_max_abs_diff=runner[0] if runner else None,
                keys_compared=best[2],
            )
        )
    return tuple(out)


# --------------------------------------------------------------------------- #
# G5: schema fit
# --------------------------------------------------------------------------- #
def phenotype_class_exists(name: str) -> bool:
    """``name`` is a ``Phenotype`` subclass defined in ``torchcell.datamodels.schema``."""
    candidate = getattr(schema, name, None)
    return isinstance(candidate, type) and issubclass(candidate, schema.Phenotype)


def evaluate_g5(
    phenotype_class: str,
    compounds: Iterable[str],
    *,
    issue: int | None,
    proposed_class: str | None = None,
) -> GateRun:
    """Pass when the class exists and every compound resolves; else a gap or unfiled."""
    exists = phenotype_class_exists(phenotype_class)
    unresolved = tuple(
        sorted(c for c in set(compounds) if not resolve_compound_identity(c).identified)
    )
    record = G5Record(
        phenotype_class=phenotype_class,
        class_exists=exists,
        unresolved_compounds=unresolved,
        proposed_class=proposed_class,
    )
    problems = []
    if not exists:
        problems.append(f"no Phenotype subclass {phenotype_class!r} in schema.py")
    if unresolved:
        problems.append(
            f"{len(unresolved)} compound(s) unresolved: {', '.join(unresolved)}"
        )
    if not problems:
        result = GateResult(
            gate="G5",
            outcome="pass",
            reason=f"{phenotype_class} exists; compounds resolve",
        )
    elif issue is not None:
        result = GateResult(
            gate="G5", outcome="gap", reason="; ".join(problems), issue=issue
        )
    else:
        result = GateResult(
            gate="G5",
            outcome="blocked",
            blocked_kind="unfiled_gap",
            reason="; ".join(problems) + "; file the issue and re-run with its number",
        )
    return GateRun(result=result, record=record)


# --------------------------------------------------------------------------- #
# Zotero and the verdict
# --------------------------------------------------------------------------- #
def zotero_item(citation_key: str, data_root: str) -> ZoteroItem:
    """``present`` when the literature mirror's manifest names a Zotero item."""
    path = Path(data_root) / LIBRARY_DIR / citation_key / MANIFEST_FILENAME
    if not path.is_file():
        return "absent"
    manifest = Manifest.model_validate_json(path.read_text())
    return "present" if manifest.zotero_item_key else "absent"


LATER_GATES: Final[tuple[GateName, ...]] = ("G2", "G3", "G4", "G5")


def compose_verdict(
    *,
    row: CandidateRow,
    citation_key: str,
    g1: G1Run,
    runs: Mapping[GateName, GateRun],
    zotero: ZoteroItem,
    decided_at: str,
    torchcell_commit: str,
    g4_value: G4ValueRecord | None = None,
    derived_from_compendium: CompendiumDerivation | None = None,
) -> CandidateVerdict:
    """Assemble the verdict from every gate that was evaluated.

    ``runs`` holds G2..G5 where they were evaluated, and each is kept with its record
    whatever an earlier gate said, so the verdict lists every blocker at once (the
    outcome is still decided by the first ``fail`` or ``blocked``). A gate missing from
    ``runs`` is ``unmeasured``: "not evaluated: <gate> stopped the run" when a caller
    stopped after an earlier ``fail`` or ``blocked``, else "not evaluated on this call".
    """
    results: list[GateResult] = [g1.result]
    records: dict[GateName, Any] = {}
    stopper: GateName | None = (
        "G1" if g1.result.outcome in ("fail", "blocked") else None
    )
    for gate in LATER_GATES:
        run = runs.get(gate)
        if run is None:
            reason = (
                "not evaluated on this call"
                if stopper is None
                else f"not evaluated: {stopper} stopped the run"
            )
            results.append(unmeasured(gate, reason))
            continue
        results.append(run.result)
        records[gate] = run.record
        if stopper is None and run.result.outcome in ("fail", "blocked"):
            stopper = gate
    return CandidateVerdict(
        citation_key=citation_key,
        table=row.table,
        row_name=row.name,
        gates=tuple(results),
        zotero_item=zotero,
        source_kind=g1.source_kind,
        aggregation=g1.aggregation,
        g2=records.get("G2"),
        g3=records.get("G3"),
        g4_key=records.get("G4"),
        g4_value=g4_value if "G4" in records else None,
        g5=records.get("G5"),
        derived_from_compendium=derived_from_compendium,
        decided_at=decided_at,
        torchcell_commit=torchcell_commit,
    )


def aggregator_pmid_sets(data_root: str) -> dict[str, frozenset[str]] | None:
    """Source PMIDs of the built aggregators (check_candidate_overlap.py's AGGREGATORS).

    None when any aggregator file is not built, so a partial set is never read as
    "checked".
    """
    aggregators = (
        ("SynLethDB SL", "data/torchcell/syn_leth_db_yeast/raw/Yeast_SL.csv", 5),
        ("SynLethDB SR", "data/torchcell/syn_rescue_db_yeast/raw/Yeast_SR.csv", 5),
    )
    out: dict[str, frozenset[str]] = {}
    for name, rel, col in aggregators:
        path = osp.join(data_root, rel)
        if not osp.isfile(path):
            return None
        pmids = set()
        for line in Path(path).read_text(errors="replace").splitlines()[1:]:
            parts = line.split(",")
            if len(parts) > col and parts[col].strip().isdigit():
                pmids.add(parts[col].strip())
        out[name] = frozenset(pmids)
    return out
