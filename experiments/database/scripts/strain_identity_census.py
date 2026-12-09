# experiments/database/scripts/strain_identity_census.py
# [[experiments.database.scripts.strain_identity_census]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/strain_identity_census
r"""Census of strain names against name-free strain identities, over every dev store.

For each loader-built store under ``$DATA_ROOT/data/torchcell`` (deprecated and
superseded copies skipped) this reads the records READ-ONLY and writes, per store, the
distinct ``(written name, reference_strain, assembly_set, alleles)`` tuples its
reference genomes state, each with its ``StrainIdentity`` hash
(``torchcell.datamodels.strain_identity``). The aggregate step then joins the stores:
alias groups (one fully described hash, several names), indistinguishable groups (one
hash that carries an unknown, several names), collisions (one name, several hashes),
review candidates (one site hash, several hashes) and the names that have no identity
because their record states no edit for a strain that is not its reference.

Sampling: none. EVERY record of every store is streamed through one LMDB cursor.

- The reference side is deduplicated, not loaded: a record's ``reference`` is an
  interned ``$ref`` pointer in nearly every store, so the scan counts records per
  pointer and reads each distinct reference once. An inline reference is reduced to
  the genome references and backgrounds it states and keyed by their canonical JSON.
- The experiment side is walked for where a strain NAME is stored: every string value
  under ``experiment["genotype"]`` whose key matches ``NAME_KEY_PATTERN``, counted per
  key with its distinct values (capped at ``MAX_DISTINCT`` per key, and the cap is
  reported when hit), plus any strain background found there. An interned genotype is
  walked once per pointer.

A background is validated through the CURRENT schema class before it is hashed. Many
stores were built under an older schema; one whose background no longer validates is
recorded with ``status = "background_invalid"`` and the error, never skipped. A store
whose LMDB cannot be opened or unpickled is recorded with ``readable = false``.

Usage (from the repo root, the torchcell environment; heavy passes under slurm, see
``strain_identity_census.slurm``)::

    python experiments/database/scripts/strain_identity_census.py scan \\
        --data-root /scratch/projects/torchcell-scratch --shard-dir <dir> \\
        [--workers 8] [--min-gb 0] [--max-gb 10] [--only slug ...]
    python experiments/database/scripts/strain_identity_census.py aggregate \\
        --data-root /scratch/projects/torchcell-scratch --shard-dir <dir> \\
        --out-dir experiments/database/results

Writes ``strain_identity_census.json`` (per store) and
``strain_identity_alias_table.json`` (global) into ``--out-dir``. Nothing under
``--data-root`` is written.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import os.path as osp
import pickle
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Literal

import lmdb
from pydantic import BaseModel, ConfigDict, ValidationError

from torchcell.data.experiment_dataset import canonical_json
from torchcell.datamodels.schema import (
    REFERENCE_STRAIN_ASSEMBLY_SETS,
    EukaryoticStrainBackground,
    StrainBackground,
)
from torchcell.datamodels.strain_identity import (
    StrainIdentity,
    reference_identity,
    strain_identity,
)

NAME_KEY_PATTERN = re.compile(r"strain|isolate|background|parent|collection|segregant")
"""Genotype keys that can hold a strain or stock name the source wrote."""

MAX_DISTINCT = 500_000
"""Distinct values kept per name key and store; the cap is reported when it is hit."""

N_EXAMPLES = 5

Status = Literal[
    "background",
    "bare_reference",
    "bare_reference_named_otherwise",
    "background_no_edit_named_otherwise",
    "reference_unpinned",
    "reference_no_assembly_set_field",
    "background_invalid",
]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StrainRow(_Model):
    """One distinct strain statement of one store, with its identity when it has one."""

    slug: str
    dataset_name: str | None
    where: str
    n_records: int
    status: Status
    written_name: str | None
    species: str | None
    reference_ploidy: str | None
    background_class: str | None
    reference_strain: str | None
    assembly_set: str | None
    mating_type: str | None
    ploidy: str | None
    alleles: list[str]
    integrations: list[str]
    genotype_statement: str | None
    parents: list[str] | None
    sha256: str | None
    site_sha256: str | None
    unknowns: list[str]
    n_unsourced: int | None
    error: str | None


class NameField(_Model):
    """One genotype key that holds names, with how many distinct values it carries."""

    key: str
    n_occurrences: int
    n_distinct: int
    capped: bool
    examples: list[str]


class StoreReport(_Model):
    """Everything the census read from one store."""

    slug: str
    readable: bool
    error: str | None
    n_records: int
    n_references: int
    n_records_with_inline_reference: int
    lmdb_gb: float
    wall_s: float
    rows: list[StrainRow]
    experiment_name_fields: list[NameField]
    citation_keys: list[str]


def _value(value: Any) -> Any:
    """Stand-in for a pickled torchcell enum class: the member's plain value."""
    return value


class _SchemaFreeUnpickler(pickle.Unpickler):
    """Unpickle a stored record without the schema that wrote it.

    A record is a ``model_dump`` dict whose only torchcell objects are enum members,
    pickled as ``Class(value)``. A store built under another schema can name an enum
    class this checkout has retired, or a member it never had (``ReporterReadout``
    ``growth_selection``, job 8914), and either one fails a plain ``pickle.loads``.
    Every ``torchcell`` class is therefore replaced by a function returning the stored
    value, so the read does not depend on the checkout's vocabulary; the background is
    validated against the current schema afterwards, where a refusal is recorded.
    """

    def find_class(self, module: str, name: str) -> Any:
        if module.split(".")[0] == "torchcell":
            return _value
        return super().find_class(module, name)


def _loads(raw: bytes) -> Any:
    return _SchemaFreeUnpickler(io.BytesIO(raw)).load()


def _load_interned(processed_dir: str) -> dict[str, Any]:
    interned_dir = osp.join(processed_dir, "interned")
    interned: dict[str, Any] = {}
    if not osp.isdir(interned_dir):
        return interned
    env = lmdb.open(interned_dir, readonly=True, lock=False, max_readers=256)
    with env.begin() as txn:
        for key, value in txn.cursor():
            interned[key.decode()] = _loads(value)
    env.close()
    return interned


def _is_background(node: dict[str, Any]) -> bool:
    return "reference_strain" in node and "alleles" in node and "name" in node


def _is_genome_reference(node: dict[str, Any]) -> bool:
    return "species" in node and "strain" in node


class _Finds:
    """What one walk found: name-key values, backgrounds and genome references."""

    def __init__(self) -> None:
        self.names: list[tuple[str, str]] = []
        self.backgrounds: list[dict[str, Any]] = []
        self.genome_references: list[dict[str, Any]] = []
        self.refs: list[str] = []


def _walk(node: Any, finds: _Finds, inside_reference: bool) -> None:
    """Collect name values, backgrounds, genome references and interned pointers.

    A background nested in a genome reference is reported with that reference, not a
    second time, so the walk does not descend into a genome reference's ``background``.
    """
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str):
            finds.refs.append(ref)
            return
        if _is_genome_reference(node):
            finds.genome_references.append(node)
            return
        if _is_background(node):
            finds.backgrounds.append(node)
            return
        for key, value in node.items():
            if (
                not inside_reference
                and isinstance(value, str)
                and NAME_KEY_PATTERN.search(key)
            ):
                finds.names.append((key, value))
            elif isinstance(value, (dict, list)):
                _walk(value, finds, inside_reference)
    elif isinstance(node, list):
        for value in node:
            _walk(value, finds, inside_reference)


def _validate_background(node: dict[str, Any]) -> StrainBackground:
    """Validate a stored background through the current class its fields name."""
    if "mating_type" in node or "integrations" in node:
        return EukaryoticStrainBackground.model_validate(node)
    return StrainBackground.model_validate(node)


def _row(
    slug: str,
    dataset_name: str | None,
    where: str,
    n_records: int,
    genome_reference: dict[str, Any] | None,
    background: dict[str, Any] | None,
) -> StrainRow:
    """One census row for a genome reference (with or without a background)."""
    reference = genome_reference or {}
    written = reference.get("strain")
    row: dict[str, Any] = {
        "slug": slug,
        "dataset_name": dataset_name,
        "where": where,
        "n_records": n_records,
        "written_name": written,
        "species": reference.get("species"),
        "reference_ploidy": reference.get("ploidy"),
        "background_class": None,
        "reference_strain": None,
        "assembly_set": reference.get("assembly_set"),
        "mating_type": None,
        "ploidy": None,
        "alleles": [],
        "integrations": [],
        "genotype_statement": None,
        "parents": None,
        "sha256": None,
        "site_sha256": None,
        "unknowns": [],
        "n_unsourced": None,
        "error": None,
    }
    identity: StrainIdentity | None = None
    if background is None:
        if "assembly_set" not in reference:
            row["status"] = "reference_no_assembly_set_field"
        elif reference["assembly_set"] is None:
            row["status"] = "reference_unpinned"
        else:
            row["status"] = "bare_reference"
            identity = reference_identity(reference["assembly_set"])
    else:
        mating_type = background.get("mating_type")
        row.update(
            written_name=background.get("name") if written is None else written,
            reference_strain=background.get("reference_strain"),
            assembly_set=background.get("assembly_set"),
            mating_type=None if mating_type is None else str(mating_type),
            ploidy=background.get("ploidy"),
            alleles=[str(a.get("allele_name")) for a in background.get("alleles", [])],
            integrations=[
                str(c.get("name")) for c in background.get("integrations", [])
            ],
            genotype_statement=background.get("genotype_statement"),
            parents=background.get("parents"),
        )
        # A store built under an older schema can hold a background the current class
        # refuses; that is a finding to record per store, which is why this is caught.
        try:
            validated = _validate_background(background)
        except ValidationError as error:
            row["status"] = "background_invalid"
            row["error"] = str(error)[:600]
        else:
            row["status"] = "background"
            row["background_class"] = type(validated).__name__
            identity = strain_identity(validated)
    if identity is not None:
        row.update(
            sha256=identity.sha256,
            site_sha256=identity.site_sha256,
            unknowns=identity.unknowns,
            n_unsourced=identity.n_unsourced,
        )
    return StrainRow.model_validate(row)


def _scan(slug: str, processed_dir: str) -> StoreReport:
    """Stream one store; return its distinct strain statements and name fields."""
    started = time.time()
    data_file = osp.join(processed_dir, "lmdb", "data.mdb")
    interned = _load_interned(processed_dir)
    reference_counts: Counter[str] = Counter()
    inline_references: dict[str, Any] = {}
    genotype_ref_counts: Counter[str] = Counter()
    name_counts: Counter[str] = Counter()
    name_values: dict[str, set[str]] = defaultdict(set)
    capped: set[str] = set()
    experiment_backgrounds: dict[str, tuple[dict[str, Any], int]] = {}
    citation_keys: set[str] = set()
    n = 0
    n_inline = 0

    def take_names(names: list[tuple[str, str]], weight: int) -> None:
        for key, value in names:
            name_counts[key] += weight
            values = name_values[key]
            if len(values) < MAX_DISTINCT:
                values.add(value)
            elif value not in values:
                capped.add(key)

    def take_backgrounds(found: _Finds, weight: int) -> None:
        for node in [*found.backgrounds, *found.genome_references]:
            key = hashlib.sha256(canonical_json(node).encode("utf-8")).hexdigest()
            earlier = experiment_backgrounds.get(key)
            experiment_backgrounds[key] = (
                node,
                weight if earlier is None else earlier[1] + weight,
            )

    env = lmdb.open(
        osp.join(processed_dir, "lmdb"), readonly=True, lock=False, max_readers=256
    )
    with env.begin() as txn:
        for _key, raw in txn.cursor():
            record = _loads(raw)
            n += 1
            reference = record["reference"]
            ref = reference.get("$ref") if isinstance(reference, dict) else None
            if isinstance(ref, str):
                reference_counts[ref] += 1
            else:
                # An inline reference can differ on every record (a reporter
                # sequence, say), so only its strain statements are kept and keyed.
                n_inline += 1
                finds = _Finds()
                _walk(reference, finds, inside_reference=True)
                slim = {
                    "dataset_name": reference.get("dataset_name"),
                    "found": [*finds.genome_references, *finds.backgrounds],
                    "pointers": [{"$ref": pointer} for pointer in finds.refs],
                }
                key = hashlib.sha256(canonical_json(slim).encode("utf-8")).hexdigest()
                inline_references.setdefault(key, slim)
                reference_counts[key] += 1
            publication = record.get("publication")
            if isinstance(publication, dict) and len(citation_keys) < 50:
                for field in ("citation_key", "pubmed_id", "doi"):
                    value = publication.get(field)
                    if isinstance(value, str):
                        citation_keys.add(f"{field}={value}")
            experiment = record["experiment"]
            genotype = (
                experiment.get("genotype") if isinstance(experiment, dict) else None
            )
            if genotype is None:
                continue
            finds = _Finds()
            _walk(genotype, finds, inside_reference=False)
            take_names(finds.names, 1)
            take_backgrounds(finds, 1)
            for pointer in finds.refs:
                genotype_ref_counts[pointer] += 1
    env.close()

    # Each interned genotype is walked once and weighted by the records pointing at it.
    pending = list(genotype_ref_counts.items())
    while pending:
        pointer, weight = pending.pop()
        finds = _Finds()
        _walk(interned[pointer], finds, inside_reference=False)
        take_names(finds.names, weight)
        take_backgrounds(finds, weight)
        pending.extend((nested, weight) for nested in finds.refs)

    rows: list[StrainRow] = []
    for key, count in sorted(reference_counts.items()):
        reference = (
            inline_references[key] if key in inline_references else interned[key]
        )
        dataset_name = reference.get("dataset_name")
        finds = _Finds()
        _walk(reference, finds, inside_reference=True)
        seen: set[str] = set()
        while finds.refs:
            pointer = finds.refs.pop()
            if pointer not in seen:
                seen.add(pointer)
                _walk(interned[pointer], finds, inside_reference=True)
        for genome_reference in finds.genome_references:
            background = genome_reference.get("background")
            rows.append(
                _row(
                    slug, dataset_name, "reference", count, genome_reference, background
                )
            )
        for background in finds.backgrounds:
            rows.append(_row(slug, dataset_name, "reference", count, None, background))
    for node, count in experiment_backgrounds.values():
        if _is_genome_reference(node):
            rows.append(
                _row(slug, None, "experiment", count, node, node.get("background"))
            )
        else:
            rows.append(_row(slug, None, "experiment", count, None, node))

    # Several references of one store (one per environment, say) state one genome
    # reference; they are one strain statement, with the record counts added.
    merged: dict[str, StrainRow] = {}
    for row in rows:
        key = row.model_copy(update={"n_records": 0}).model_dump_json()
        earlier = merged.get(key)
        merged[key] = row.model_copy(
            update={
                "n_records": row.n_records
                + (0 if earlier is None else earlier.n_records)
            }
        )
    rows = list(merged.values())

    fields = [
        NameField(
            key=key,
            n_occurrences=name_counts[key],
            n_distinct=len(values),
            capped=key in capped,
            examples=sorted(values)[:N_EXAMPLES],
        )
        for key, values in sorted(name_values.items())
    ]
    return StoreReport(
        slug=slug,
        readable=True,
        error=None,
        n_records=n,
        n_references=len(reference_counts),
        n_records_with_inline_reference=n_inline,
        lmdb_gb=round(osp.getsize(data_file) / 1e9, 3),
        wall_s=round(time.time() - started, 1),
        rows=rows,
        experiment_name_fields=fields,
        citation_keys=sorted(citation_keys),
    )


def scan_store(slug: str, processed_dir: str, shard_dir: str) -> str:
    """Scan one store and write its shard; an unreadable store is a recorded result."""
    data_file = osp.join(processed_dir, "lmdb", "data.mdb")
    started = time.time()
    # The census must name every store it could not read, so a failure to open or
    # unpickle one is caught here and written out as that store's result.
    try:
        report = _scan(slug, processed_dir)
    except (
        lmdb.Error,
        pickle.UnpicklingError,
        KeyError,
        TypeError,
        EOFError,
        ImportError,
        ValueError,
    ) as e:
        report = StoreReport(
            slug=slug,
            readable=False,
            error=f"{type(e).__name__}: {str(e)[:500]}",
            n_records=0,
            n_references=0,
            n_records_with_inline_reference=0,
            lmdb_gb=round(osp.getsize(data_file) / 1e9, 3),
            wall_s=round(time.time() - started, 1),
            rows=[],
            experiment_name_fields=[],
            citation_keys=[],
        )
    with open(osp.join(shard_dir, f"{slug}.json"), "w") as fh:
        fh.write(report.model_dump_json(indent=1))
    return (
        f"{slug}: readable={report.readable} records={report.n_records} "
        f"references={report.n_references} rows={len(report.rows)} "
        f"{report.wall_s} s"
    )


def _first_byte(processed_dir: str) -> bytes:
    env = lmdb.open(
        osp.join(processed_dir, "lmdb"), readonly=True, lock=False, max_readers=256
    )
    with env.begin() as txn:
        cursor = txn.cursor()
        first = bytes(cursor.value()[:1]) if cursor.first() else b""
    env.close()
    return first


def list_stores(data_root: str) -> tuple[list[tuple[str, str, float]], dict[str, str]]:
    """Every store directory with a records LMDB, and the directories left out."""
    base = osp.join(data_root, "data", "torchcell")
    stores: list[tuple[str, str, float]] = []
    left_out: dict[str, str] = {}
    for slug in sorted(os.listdir(base)):
        processed = osp.join(base, slug, "processed")
        data_file = osp.join(processed, "lmdb", "data.mdb")
        if "deprecated" in slug or "superseded" in slug:
            left_out[slug] = "a deprecated or superseded copy"
        elif not osp.isfile(data_file):
            left_out[slug] = "no processed/lmdb/data.mdb (not a record store)"
        else:
            stores.append((slug, processed, osp.getsize(data_file) / 1e9))
    return stores, left_out


def run_scan(args: argparse.Namespace) -> None:
    """Scan the selected stores into one shard file each."""
    os.makedirs(args.shard_dir, exist_ok=True)
    stores, _ = list_stores(args.data_root)
    todo = [
        (slug, processed)
        for slug, processed, gb in sorted(stores, key=lambda s: -s[2])
        if args.min_gb <= gb < args.max_gb
        and (not args.only or slug in args.only)
        and not osp.isfile(osp.join(args.shard_dir, f"{slug}.json"))
    ]
    print(f"{len(stores)} stores, {len(todo)} to scan", file=sys.stderr, flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(scan_store, slug, processed, args.shard_dir)
            for slug, processed in todo
        ]
        for future in as_completed(futures):
            print(future.result(), file=sys.stderr, flush=True)


REFERENCE_STRAIN_OF_SET = {v: k for k, v in REFERENCE_STRAIN_ASSEMBLY_SETS.items()}


def _letters(name: str) -> str:
    """A name reduced to its letters and digits, so ``CEN.PK113-7D`` is ``CENPK113-7D``."""
    return re.sub(r"[^A-Za-z0-9]", "", name).upper()


def judge_unstated_edits(row: StrainRow) -> StrainRow:
    """Withhold the identity of a no-edit statement whose name is not its reference.

    A ``ReferenceGenome`` with no background, or a background with no allele, no
    cassette, no genotype statement and no gap, describes the deposited reference and
    no edit. When its name is something else (``BY4741`` on the S288C set, ``DH1`` on
    the MG1655 set), the record names a derivative and states none of its edits, so the
    strain is unknown as described, and handing it the bare reference's hash would
    alias BY4741, BY4742 and S288C to one another. The name is read here only to
    WITHHOLD an identity, never to grant one, and it is compared on letters and digits
    alone. The rule errs toward withholding: ``MG1655 (EQ353)``, a stock number of the
    reference itself, loses its identity too.
    """
    no_edit_background = (
        row.status == "background"
        and not row.alleles
        and not row.integrations
        and not row.unknowns
    )
    if row.status != "bare_reference" and not no_edit_background:
        return row
    if _letters(str(row.written_name)) == _letters(
        REFERENCE_STRAIN_OF_SET[str(row.assembly_set)]
    ):
        return row
    return row.model_copy(
        update={
            "status": (
                "bare_reference_named_otherwise"
                if row.status == "bare_reference"
                else "background_no_edit_named_otherwise"
            ),
            "sha256": None,
            "site_sha256": None,
            "unknowns": ["edits_not_stated"],
        }
    )


def _group(rows: list[StrainRow], key: str, value: str) -> dict[str, dict[str, Any]]:
    """Rows grouped by ``key``; a group is kept when it spans several ``value``s."""
    groups: dict[str, list[StrainRow]] = defaultdict(list)
    for row in rows:
        groups[str(getattr(row, key))].append(row)
    out: dict[str, dict[str, Any]] = {}
    for group_key, members in sorted(groups.items()):
        values = sorted({str(getattr(m, value)) for m in members})
        if len(values) < 2:
            continue
        out[group_key] = {
            f"n_{value}": len(values),
            "n_stores": len({m.slug for m in members}),
            "n_records": sum(m.n_records for m in members),
            "members": [
                {
                    "written_name": m.written_name,
                    "sha256": m.sha256,
                    "site_sha256": m.site_sha256,
                    "slug": m.slug,
                    "status": m.status,
                    "assembly_set": m.assembly_set,
                    "mating_type": m.mating_type,
                    "ploidy": m.ploidy,
                    "alleles": m.alleles,
                    "integrations": m.integrations,
                    "genotype_statement": m.genotype_statement,
                    "unknowns": m.unknowns,
                    "n_records": m.n_records,
                }
                for m in sorted(members, key=lambda m: (str(m.sha256), m.slug))
            ],
        }
    return out


def run_aggregate(args: argparse.Namespace) -> None:
    """Join the shards into the per-store census and the global alias table."""
    stores, left_out = list_stores(args.data_root)
    reports: list[StoreReport] = []
    not_pickle: dict[str, str] = {}
    missing: list[str] = []
    for slug, processed, _gb in stores:
        shard = osp.join(args.shard_dir, f"{slug}.json")
        if not osp.isfile(shard):
            missing.append(slug)
            continue
        with open(shard) as fh:
            report = StoreReport.model_validate_json(fh.read())
        if not report.readable and _first_byte(processed) != b"\x80":
            not_pickle[slug] = report.error or ""
            continue
        reports.append(report)
    if missing:
        raise SystemExit(f"{len(missing)} stores have no shard yet: {missing[:20]}")

    reports = [
        report.model_copy(
            update={"rows": [judge_unstated_edits(row) for row in report.rows]}
        )
        for report in reports
    ]
    rows = [row for report in reports for row in report.rows]
    unidentified: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.sha256 is None:
            entry = unidentified.setdefault(
                f"{row.written_name} | {row.status} | {row.assembly_set}",
                {"n_stores": 0, "n_records": 0, "stores": []},
            )
            entry["n_stores"] += 1
            entry["n_records"] += row.n_records
            entry["stores"].append(row.slug)
    identified = [r for r in rows if r.sha256 is not None and r.written_name]
    status_counts = Counter(r.status for r in rows)
    # An equal hash is an equivalence only between fully described identities; a hash
    # that carries an unknown groups names that are merely indistinguishable as written.
    described = [r for r in identified if not r.unknowns]
    aliases = _group(described, "sha256", "written_name")
    indistinguishable = _group(
        [r for r in identified if r.unknowns], "sha256", "written_name"
    )
    collisions = _group(identified, "written_name", "sha256")
    candidates = _group(identified, "site_sha256", "sha256")
    name_fields: dict[str, dict[str, Any]] = {}
    for report in reports:
        for field in report.experiment_name_fields:
            entry = name_fields.setdefault(
                field.key,
                {"n_stores": 0, "n_occurrences": 0, "sum_distinct": 0, "stores": []},
            )
            entry["n_stores"] += 1
            entry["n_occurrences"] += field.n_occurrences
            entry["sum_distinct"] += field.n_distinct
            entry["stores"].append(
                {
                    "slug": report.slug,
                    "n_distinct": field.n_distinct,
                    "capped": field.capped,
                    "examples": field.examples[:3],
                }
            )
    readable = [r for r in reports if r.readable]
    # A name some stores describe with edits and other stores leave undescribed.
    partially_identified = sorted(
        {str(r.written_name) for r in identified}
        & {str(r.written_name) for r in rows if r.sha256 is None}
    )
    # Stores whose reference states the bare deposited strain while the genotype
    # carries a per-strain name: the strain's name is on the perturbation, and the
    # reference does not say which strain the perturbation was made in.
    per_strain_keys = {
        "strain_id",
        "strain_label",
        "strain_accession",
        "isolate",
        "segregant_id",
    }
    reference_bare_genotype_named = {
        report.slug: {
            "reference_names": sorted({str(r.written_name) for r in report.rows}),
            "genotype_name_fields": {
                f.key: f.n_distinct
                for f in report.experiment_name_fields
                if f.key in per_strain_keys
            },
        }
        for report in readable
        if report.rows
        and all(r.status == "bare_reference" for r in report.rows)
        and any(f.key in per_strain_keys for f in report.experiment_name_fields)
    }
    with_background = {r.slug for r in rows if r.status == "background"}
    summary = {
        "data_root": args.data_root,
        "n_store_directories": len(stores) + len(left_out),
        "n_left_out": len(left_out),
        "n_not_record_pickles": len(not_pickle),
        "n_stores_scanned": len(reports),
        "n_stores_readable": len(readable),
        "n_stores_unreadable": len(reports) - len(readable),
        "unreadable": {r.slug: r.error for r in reports if not r.readable},
        "n_records_streamed": sum(r.n_records for r in readable),
        "n_strain_rows": len(rows),
        "status_counts": dict(sorted(status_counts.items())),
        "n_stores_with_a_valid_background": len(with_background),
        "n_stores_bare_reference_only": len(
            {r.slug for r in rows if r.status == "bare_reference"} - with_background
        ),
        "n_rows_with_identity": len(identified),
        "n_rows_with_no_identity": sum(r.sha256 is None for r in rows),
        "n_distinct_names_with_no_identity": len(
            {r.written_name for r in rows if r.sha256 is None}
        ),
        "n_records_with_identity": sum(r.n_records for r in identified),
        "n_records_with_no_identity": sum(
            r.n_records for r in rows if r.sha256 is None and r.where == "reference"
        ),
        "n_distinct_written_names": len({r.written_name for r in identified}),
        "n_distinct_identities": len({r.sha256 for r in identified}),
        "n_distinct_site_hashes": len({r.site_sha256 for r in identified}),
        "n_distinct_fully_described_identities": len({r.sha256 for r in described}),
        "n_alias_groups": len(aliases),
        "n_indistinguishable_groups": len(indistinguishable),
        "n_collisions": len(collisions),
        "n_review_candidates": len(candidates),
        "n_names_with_and_without_identity": len(partially_identified),
        "names_with_and_without_identity": partially_identified,
        "n_identities_with_unknowns": len({r.sha256 for r in identified if r.unknowns}),
        "n_stores_reference_bare_genotype_named": len(reference_bare_genotype_named),
        "n_rows_in_experiments": sum(r.where == "experiment" for r in rows),
        "readable_stores_with_no_strain_statement": sorted(
            r.slug for r in readable if not r.rows
        ),
    }
    os.makedirs(args.out_dir, exist_ok=True)
    census = {
        "summary": summary,
        "left_out": left_out,
        "not_record_pickles": not_pickle,
        "stores": [json.loads(r.model_dump_json()) for r in reports],
    }
    with open(osp.join(args.out_dir, "strain_identity_census.json"), "w") as fh:
        json.dump(census, fh, indent=1, ensure_ascii=False)
    table = {
        "summary": summary,
        "alias_groups": aliases,
        "indistinguishable_groups": indistinguishable,
        "collisions": collisions,
        "review_candidates": candidates,
        "names_with_no_identity": dict(sorted(unidentified.items())),
        "reference_bare_genotype_named": reference_bare_genotype_named,
        "experiment_name_fields": dict(sorted(name_fields.items())),
    }
    with open(osp.join(args.out_dir, "strain_identity_alias_table.json"), "w") as fh:
        json.dump(table, fh, indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1))


def main() -> None:
    """Parse the subcommand and run it."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    scan = sub.add_parser("scan")
    scan.add_argument("--data-root", required=True)
    scan.add_argument("--shard-dir", required=True)
    scan.add_argument("--workers", type=int, default=4)
    scan.add_argument("--min-gb", type=float, default=0.0)
    scan.add_argument("--max-gb", type=float, default=1e9)
    scan.add_argument("--only", nargs="*", default=[])
    scan.set_defaults(run=run_scan)
    aggregate = sub.add_parser("aggregate")
    aggregate.add_argument("--data-root", required=True)
    aggregate.add_argument("--shard-dir", required=True)
    aggregate.add_argument("--out-dir", required=True)
    aggregate.set_defaults(run=run_aggregate)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
