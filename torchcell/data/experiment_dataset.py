"""Abstract LMDB-backed experiment dataset and reference-index utilities."""

# torchcell/dataset/experiment_dataset
# [[torchcell.dataset.experiment_dataset]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/dataset/experiment_dataset
# Test file: tests/torchcell/dataset/test_experiment_dataset.py

import hashlib
import json
import logging
import os
import os.path as osp
import pickle
import shutil
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping
from enum import StrEnum
from functools import wraps
from pathlib import Path
from typing import Any, ClassVar, cast

import lmdb
import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel
from torch_geometric.data import Dataset
from tqdm import tqdm

from torchcell import __version__
from torchcell.data import ExperimentReferenceIndex, compute_sha256_hash
from torchcell.datamodels import (
    Experiment,
    ExperimentReference,
    ExperimentReferenceType,
    Publication,
)
from torchcell.loader import CpuExperimentLoaderMultiprocessing
from torchcell.provenance.build_manifest import MANIFEST_FILENAME, write_build_manifest
from torchcell.sequence import GeneSet

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

TC_DATA_URL_VAR = "TC_DATA_URL"


def process_reference_batch(batch: list[dict[str, Any]]) -> list[str]:
    """Compute SHA-256 reference hashes for each item in a batch."""
    # This function will process a batch of data to compute reference hashes.
    # Adjust the implementation based on your data structure.
    reference_hashes = []
    for data in batch:
        reference_hash = compute_sha256_hash(serialize_for_hashing(data["reference"]))
        reference_hashes.append(reference_hash)
    return reference_hashes


def _compute_reference_hash_parallel(data: dict[str, Any]) -> str:
    """Return the SHA-256 hash of a single item's reference."""
    # Parallel processing function for computing reference hash
    reference = data["reference"]
    return compute_sha256_hash(serialize_for_hashing(reference))


# --------------------------------------------------------------------------- #
# Raw-file sha256 pins (provenance rule: the stored artifact plus its sha256 is
# canonical, and every built LMDB traces to an exact, hash-pinned raw version).
#
# PyG skips ``download()`` whenever ``raw/`` is populated, so a pin checked only in
# ``download()`` never sees a file that was copied or edited into ``raw/`` by hand.
# Loaders therefore call ``verify_raw_files`` at the start of ``process()``, before
# any record is read, and stage files into ``raw/`` (or a mirror) only through
# ``copy_verified``/``write_verified``/``link_verified``, which hash first and never
# leave unverified bytes at the destination.
# --------------------------------------------------------------------------- #


class RawSha256MismatchError(RuntimeError):
    """A file's bytes do not match the sha256 pin its loader records."""

    def __init__(self, path: str | Path, expected: str, observed: str) -> None:
        """Record the offending file and both digests in the message."""
        self.path = str(path)
        self.expected = expected
        self.observed = observed
        super().__init__(
            f"sha256 mismatch for {self.path}: expected {expected}, observed {observed}"
        )


class ManifestPinMismatchError(RuntimeError):
    """A raw-mirror manifest records a sha256 other than its loader's module pin.

    The module constant is the one pin; the manifest is the retrieval record that
    ``deposit_raw_mirror`` writes from that constant, so the two disagree only when one
    of them was edited by hand.
    """

    def __init__(self, relpath: str, recorded: str, pin: str) -> None:
        """Record the mirror path and both digests in the message."""
        self.relpath = relpath
        self.recorded = recorded
        self.pin = pin
        super().__init__(
            f"raw-mirror manifest records sha256 {recorded} for {relpath}, but the "
            f"loader pins {pin}"
        )


def check_manifest_pin(relpath: str, recorded: str, pin: str) -> None:
    """Raise ``ManifestPinMismatchError`` unless the manifest's ``recorded`` is ``pin``."""
    if recorded != pin:
        raise ManifestPinMismatchError(relpath, recorded, pin)


def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Hex sha256 of a file's bytes (symlinks are followed), read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: str | Path, expected: str) -> None:
    """Raise ``RawSha256MismatchError`` unless ``path`` hashes to ``expected``."""
    observed = file_sha256(path)
    if observed != expected:
        raise RawSha256MismatchError(path, expected, observed)


def verify_raw_files(raw_dir: str, pins: Mapping[str, str]) -> None:
    """Verify every pinned file in ``raw_dir`` (``{file name: sha256}``).

    Called at the start of a loader's ``process()`` so a file placed in or edited
    inside ``raw/`` after ``download()`` never reaches a record unchecked.
    """
    for name, expected in pins.items():
        verify_sha256(osp.join(raw_dir, name), expected)


def write_verified(data: bytes, dest: str | Path, expected: str, source: str) -> None:
    """Write ``data`` to ``dest`` only if it hashes to ``expected``.

    The digest is checked before anything is written; the bytes go to a sibling
    ``.partial`` file that is renamed into place, so ``dest`` never holds a partial
    or unverified payload. ``source`` names the origin (a URL) in the error.
    """
    observed = hashlib.sha256(data).hexdigest()
    if observed != expected:
        raise RawSha256MismatchError(source, expected, observed)
    partial = f"{dest}.partial"
    with open(partial, "wb") as handle:
        handle.write(data)
    os.replace(partial, dest)


def copy_verified(src: str | Path, dest: str | Path, expected: str) -> None:
    """Copy ``src`` to ``dest`` after verifying ``src`` against ``expected``.

    The source is hashed before anything is written and the copy goes to a sibling
    ``.partial`` file renamed into place, so a refusal leaves ``dest`` as it was. The
    copied bytes are re-verified at build time by ``verify_raw_files``.
    """
    verify_sha256(src, expected)
    partial = f"{dest}.partial"
    shutil.copyfile(src, partial)
    os.replace(partial, dest)


def link_verified(src: str | Path, dest: str | Path, expected: str) -> None:
    """Symlink ``dest`` to ``src`` after verifying ``src``; an existing link is kept.

    The link target is re-verified at build time by ``verify_raw_files``, so an
    edit to the mirror after linking is still caught before any record is read.
    """
    verify_sha256(src, expected)
    if not osp.lexists(dest):
        os.symlink(src, dest)


# return reference_indices
# TODO FitnessExperimentReference Will need to generalize away from fitness
def serialize_for_hashing(obj: Any) -> str:
    """Return a deterministic JSON string for hashing a reference or object."""
    if isinstance(obj, ExperimentReferenceType):
        # A model hashes as its dump, with keys sorted at every depth like a dict.
        obj = obj.model_dump()
    return json.dumps(obj, sort_keys=True)


# --------------------------------------------------------------------------- #
# Content-addressed interning of constant sub-objects.
#
# The component-based Environment (~7.9 KB with Media components + SourcedValue
# provenance) is constant across a dataset yet was stored inline on every record
# (twice: experiment.environment + reference.environment_reference, plus the
# constant reference/publication), ballooning dmi_costanzo2016 45 GB -> 159 GB.
# We store each DISTINCT constant sub-object ONCE in a SEPARATE sibling LMDB env
# ``processed/interned/`` (NOT a named sub-db: a named sub-db registers its name as
# a key in the records db, poisoning compute_gene_set's raw cursor and the txn.stat
# entry count) keyed by a content hash, and replace the inline value in a record
# with a tiny ``{"$ref": <hash>, "name": <hint>}`` pointer. ``resolve_interned``
# splices the full object back on read, so ``get_single_item`` returns the whole
# record unchanged (public API preserved). Raw readers that bypass get_single_item
# (e.g. verification runners, neo4j adapters) must call ``resolve_interned`` too.
# A record with no ``$ref`` (legacy inline store) passes through untouched --
# backward compatible.
# Design: ``[[plan.experiment-dataset-interning.2026.07.15]]``.
# --------------------------------------------------------------------------- #
INTERN_MIN_BYTES = 512


def canonical_json(obj: Any) -> str:
    """Deterministic JSON for content-hashing (mode=json -> stable enum strings)."""
    if isinstance(obj, BaseModel):
        obj = obj.model_dump(mode="json")
    return json.dumps(obj, sort_keys=True)


class InternedDict(dict):  # type: ignore[type-arg]  # a plain dict that remembers its ref
    """An interned constant sub-object, spliced back into records by reference.

    Behaves exactly as the dict it wraps (every raw reader sees a dict), and carries
    the content hash it was interned under so ``transform_item`` can recognize the
    same constant across records and reuse one validated pydantic instance for it
    instead of re-validating the same 9.5 KB Environment 20 million times.
    """

    def __init__(self, data: dict[str, Any], ref: str) -> None:
        """Wrap ``data`` (shared, never mutated) under content hash ``ref``."""
        super().__init__(data)
        self.ref = ref


_INTERNED_BY_DIR: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
"""Per-process cache of each ``interned`` env: (raw table, validated instances).

Keyed by the env's directory, filled by ``ExperimentDataset._load_interned``. Datasets
drop their references when pickled or copied (``__getstate__``) and re-attach from
here, so pool workers forked after the first load share the parent's table
copy-on-write instead of each unpickling its own.
"""


def resolve_interned(obj: Any, interned: dict[str, Any]) -> Any:
    """Recursively splice interned sub-objects back into a record dict.

    A dict carrying a ``$ref`` key is replaced by the interned object it points
    to; every other value is returned unchanged -- so a legacy record (no
    ``$ref`` anywhere) is a byte-for-byte no-op. Reusable by any raw LMDB reader
    (e.g. neo4j adapters) that bypasses ``get_single_item``.
    """
    if isinstance(obj, dict):
        ref = obj.get("$ref")
        if ref is not None:
            return interned[ref]
        return {k: resolve_interned(v, interned) for k, v in obj.items()}
    if isinstance(obj, list):
        return [resolve_interned(v, interned) for v in obj]
    return obj


def compute_experiment_reference_index_sequential(
    dataset: Dataset,
) -> list[ExperimentReferenceIndex]:
    """Build the reference index in ONE streaming grouping pass (memory-bounded).

    Streams every record in TRUE dataset-index order, hashes its reference, and appends
    the record's index to that reference's bucket -- keeping each unique reference object
    exactly once (first sighting). Time is O(N); memory is O(unique references) + the O(N)
    output (member indices sum to N), never the former O(references x N) dense masks. This
    is what makes genome-scale datasets (Hoepfner ~30M records) buildable. First-sighting
    order is preserved so the output is deterministic.
    """
    print("Computing experiment_reference_index (streaming)...")
    buckets: dict[str, list[int]] = {}
    references: dict[str, Any] = {}
    order: list[str] = []
    for i in tqdm(range(len(dataset))):
        reference = dataset[i]["reference"]
        ref_hash = compute_sha256_hash(serialize_for_hashing(reference))
        if ref_hash not in buckets:
            buckets[ref_hash] = []
            references[ref_hash] = reference
            order.append(ref_hash)
        buckets[ref_hash].append(i)

    return [
        ExperimentReferenceIndex(
            reference=references[ref_hash], member_indices=buckets[ref_hash]
        )
        for ref_hash in order
    ]


def compute_experiment_reference_index_parallel(
    dataset: Dataset, batch_size: int = int(1e4), io_workers: int = 1
) -> list[ExperimentReferenceIndex]:
    """Build the reference index (streaming member-index grouping).

    Delegates to the sequential streaming build: the sparse member-index representation
    requires each record's TRUE dataset index, but the multiprocessing loader's workers
    return batches out of order, so consumption-order positions cannot be trusted. The
    former hash-parallelism gave marginal benefit (the build is LMDB-I/O-bound, not
    hash-CPU-bound) and silently depended on in-order delivery; a single streaming pass is
    both correct and sufficient. Signature kept for API compatibility.
    """
    return compute_experiment_reference_index_sequential(dataset)


def post_process(func: Callable[..., Any]) -> Callable[..., Any]:
    """Decorate ``process`` to rebuild the gene set/reference index and validate."""

    @wraps(func)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        # Execute the original process method
        result = func(self, *args, **kwargs)

        # Perform the original post-processing tasks
        self.gene_set = self.compute_gene_set()
        self.experiment_reference_index

        # Coverage check: mark each reference's member indices into ONE length-N bool
        # array (O(N) total, one pass), NOT a dense mask per reference (which would
        # reintroduce the O(references x N) blowup the sparse representation removes).
        n = len(self)
        covered = torch.zeros(n, dtype=torch.bool)
        for eri in self.experiment_reference_index:
            covered[eri.member_indices] = True

        assert torch.all(covered).item() is True, (
            "Each item in the dataset must be covered by exactly one reference."
        )

        # Record the schema contract this LMDB was built against (schema-dependency tracking):
        # writes preprocess/build_manifest.json with the contract fingerprint of every schema
        # symbol in this loader's closure, so the dataset can be flagged for rebuild when a
        # depended-on symbol changes. See torchcell/provenance/.
        write_build_manifest(self)

        return result

    return wrapper


class Visibility(StrEnum):
    """Whether a dataset may leave the house.

    - ``public``: servable on the public knowledge graph and publishable in a
      ``tc-data`` release. Every dataset built from a published source.
    - ``private``: in-house data (``torchcell/datasets/private_torchcell/``). It is
      never written into the public graph and never packaged into a release; the build
      and the packager each refuse it, rather than relying on a human to leave it out
      of a config.

    Filtering is exact rather than heuristic: every record carries ``dataset_name``,
    which is the dataset class's own name, so the set of private records in any store is
    exactly the records whose ``dataset_name`` names a class with
    ``visibility is private``.
    """

    public = "public"
    private = "private"


class Organism(StrEnum):
    """The host organism every record of a dataset describes.

    Declared on each loader class (``organism = Organism.ecoli``), never derived from
    anything at run time: the knowledge-graph build selects its datasets by it
    (``--organisms``, the ``KG_ORGANISMS`` switch of the live rebuild), and
    ``tests/torchcell/datasets/test_dataset_organism.py`` holds each declaration to the
    package the loader lives in (``torchcell.datasets.<organism>``; the in-house
    ``private_torchcell`` loaders are yeast). Members are in the order a build lists
    them, yeast first and then the bacteria, which is the order
    :func:`format_organisms` writes.
    """

    scerevisiae = "scerevisiae"
    ecoli = "ecoli"
    pputida = "pputida"


#: Every organism: the organism set of a build that names none.
ALL_ORGANISMS: frozenset[Organism] = frozenset(Organism)


class OrganismUndeclared(TypeError):
    """A dataset class reached an organism gate without declaring ``organism``."""


def dataset_organism(dataset_class: type) -> Organism:
    """The ``organism`` a dataset class declares, or :class:`OrganismUndeclared`.

    ``ExperimentDataset`` annotates the ClassVar without a value, so a loader that
    forgot it has none to inherit and is refused here by name rather than being filed
    under some organism.
    """
    organism = getattr(dataset_class, "organism", None)
    if not isinstance(organism, Organism):
        raise OrganismUndeclared(
            f"{dataset_class.__name__} declares no organism; set "
            "`organism = Organism.<scerevisiae|ecoli|pputida>` on the class"
        )
    return organism


def ordered_organisms(organisms: Iterable[Organism]) -> list[Organism]:
    """``organisms`` in ``Organism`` order, each once."""
    chosen = set(organisms)
    return [organism for organism in Organism if organism in chosen]


def format_organisms(organisms: Iterable[Organism]) -> str:
    """The canonical spelling of an organism set: comma-joined in ``Organism`` order."""
    return ",".join(organism.value for organism in ordered_organisms(organisms))


def parse_organisms(text: str) -> frozenset[Organism]:
    """``"scerevisiae,ecoli"`` -> that organism set.

    The spelling ``--organisms`` and ``KG_ORGANISMS`` take. An empty name, an unknown
    name, or a name given twice raises ``ValueError`` naming it, so a typo stops the
    build instead of quietly narrowing it.
    """
    names = [name.strip() for name in text.split(",")]
    if any(not name for name in names):
        raise ValueError(f"empty organism name in {text!r}")
    known = {organism.value for organism in Organism}
    unknown = sorted({name for name in names if name not in known})
    if unknown:
        raise ValueError(
            f"unknown organism(s) {', '.join(unknown)} in {text!r}; known: "
            f"{format_organisms(ALL_ORGANISMS)}"
        )
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"organism(s) {', '.join(repeated)} given twice in {text!r}")
    return frozenset(Organism(name) for name in names)


#: ``perturbation_type`` of the called-variant leaf whose identifier is a genomic SITE
#: rather than a locus tag (``LocusVariantCallPerturbation``'s sibling, issue
#: #731). Stated as a string, not imported as a class, because this module is the
#: dataset base and must not depend on which leaves exist.
SITE_VARIANT_PERTURBATION_TYPE = "site_variant_call"

#: ``perturbation_type`` of the called whole-chromosome copy change
#: (``ChromosomeCopyChangeCallPerturbation``, Duveau 2021): its identifier is the
#: chromosome the release names, which is no gene, so it stays out of the gene set.
CHROMOSOME_COPY_CHANGE_PERTURBATION_TYPE = "chromosome_copy_change_call"


class ExperimentDataset(Dataset, ABC):  # type: ignore[misc]  # Dataset is untyped (Any) in torch_geometric
    """Abstract PyG dataset storing experiment items in an LMDB store."""

    #: Whether this dataset may be served publicly or published in a release. A
    #: ClassVar, not a field: it is a property of the LOADER, decided once in code, and
    #: the build and release gates read it off the class without instantiating it.
    visibility: ClassVar[Visibility] = Visibility.public

    #: The host organism every record describes. Annotated here WITHOUT a value: each
    #: loader declares its own, the build's organism switch reads it off the class
    #: (``dataset_organism``), and a loader that forgot it is refused by name instead of
    #: inheriting an organism it may not have.
    organism: ClassVar[Organism]

    #: Whether the records carry gene-keyed perturbations. True for every screen of
    #: edited strains, where an empty gene set after a build is a broken build and the
    #: ``gene_set`` setter refuses it. A dataset whose every record is the unedited host
    #: in a varied environment (the in-house Bioscreen runs, ``Genotype(perturbations=[])``
    #: on a typed background) declares False here, in code, and its gene set is legitimately
    #: empty: the edits that define the strain live on the reference's background.
    has_gene_perturbations: ClassVar[bool] = True

    def __init__(
        self,
        root: str,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        skip_process_file_exist: bool = False,
    ):
        """Set up paths/state and trigger PyG download/process via super().__init__."""
        self.io_workers = io_workers
        self.preprocess_dir = osp.join(root, "preprocess")
        # TODO This is part of our custom Dataset to speed things up but should be removed when using pure pyg
        self.skip_process_file_exist = skip_process_file_exist
        self.env: Any = None
        self._length: int | None = None
        self._gene_set: GeneSet | None = None
        self._df: pd.DataFrame | None = None
        self._experiment_reference_index: list[ExperimentReferenceIndex] | None = None
        # Interned constant sub-objects, loaded once from the sibling `interned`
        # env. Kept on its OWN attribute (NOT cleared by close_lmdb, which
        # nulls self.env and re-runs _init_db many times) so it loads exactly once.
        self._interned: dict[str, Any] | None = None
        # Validated pydantic instances of interned constants, keyed by ref. Filled
        # lazily by transform_item: the first record carrying a constant validates it
        # from the dict as before and harvests the instance; every later record gets
        # the instance spliced in, which pydantic accepts without re-validation
        # (revalidate_instances is 'never'; the models are frozen so sharing is safe).
        self._validated_interned: dict[str, Any] = {}

        # Automatically set the name based on the class name
        self.name = self.__class__.__name__

        super().__init__(root, transform, pre_transform)

    @property
    @abstractmethod
    def experiment_class(self) -> type[Experiment]:
        """Return the Experiment subclass produced by this dataset."""
        ...

    @property
    @abstractmethod
    def reference_class(self) -> type[ExperimentReference]:
        """Return the ExperimentReference subclass produced by this dataset."""
        ...

    @property
    @abstractmethod
    def raw_file_names(self) -> list[str]:
        """Return the raw file names expected under the raw directory."""
        ...

    @property
    def processed_file_names(self) -> str | list[str]:
        """Return the processed artifact name (the LMDB directory)."""
        return "lmdb"

    @post_process
    @abstractmethod
    def process(self) -> None:
        """Build the processed LMDB store from raw data (implemented by subclasses)."""
        raise NotImplementedError

    def _download(self) -> None:
        """Skip PyG's raw download when the processed LMDB already exists.

        Consumers -- the BioCypher KG build and any training run -- read the
        processed ``lmdb`` store, not the raw files, so once it is present the
        raw data is not needed. PyG's default ``_download`` re-fetches whenever
        ``raw_file_names`` are absent/incomplete, which for a dataset restored
        from a built LMDB (raw pruned, or a partially-extracted leftover) means
        an unnecessary network download that either 403s or collides on move.

        With ``TC_DATA_URL`` set, an un-built dataset is fetched as a packaged
        artifact from the ``tc-data`` endpoint instead (``_download_artifact``),
        which fills ``processed/`` so PyG then skips ``process()``. With the
        variable unset, a genuinely un-built dataset (no ``lmdb``) downloads its
        raw files from the publisher as before.
        """
        if osp.isdir(osp.join(self.processed_dir, "lmdb")):
            return
        if os.environ.get(TC_DATA_URL_VAR):
            self._download_artifact()
            return
        super()._download()

    def _download_artifact(self) -> None:
        """Fetch, verify and unpack this dataset's artifact from the ``tc-data`` endpoint.

        Selects the newest ``supported`` artifact for this root's slug whose
        ``torchcell_version`` shares the installed ``major.minor``; the endpoint
        being set and having nothing compatible is an error, never a silent fall
        back to the publisher download. The unpacked tree must carry
        ``preprocess/build_manifest.json`` (the schema contract of the LMDB).
        """
        # Local import: ``torchcell.datasets`` eagerly imports the loader modules,
        # which import this module, so a top-level import would be circular.
        from torchcell.datasets.client import DatasetClient, unpack_artifact

        client = DatasetClient.from_env()
        slug = osp.basename(osp.normpath(self.root))
        artifact = client.select(slug)
        if artifact is None:
            raise RuntimeError(
                f"{client.url} has no supported artifact for {slug!r} compatible "
                f"with torchcell {__version__}; unset {TC_DATA_URL_VAR} to build "
                "from the publisher files instead"
            )
        if artifact.dataset_class != self.__class__.__name__:
            raise RuntimeError(
                f"artifact {artifact.rel_path} was built by "
                f"{artifact.dataset_class}, not {self.__class__.__name__}"
            )
        archive = client.download(
            artifact, Path(self.root) / "artifacts" / artifact.archive
        )
        unpack_artifact(archive, Path(self.root))
        manifest = Path(self.preprocess_dir) / MANIFEST_FILENAME
        if not manifest.is_file():
            raise FileNotFoundError(
                f"{artifact.rel_path} unpacked without preprocess/{MANIFEST_FILENAME}"
            )
        log.info("unpacked %s (%d records)", artifact.rel_path, artifact.n_experiments)

    @abstractmethod
    def download(self) -> None:
        """Download raw data into the raw directory (implemented by subclasses)."""
        raise NotImplementedError

    def _init_db(self) -> None:
        """Initialize the records LMDB environment (interned lives in a sibling env)."""
        self.env = lmdb.open(
            osp.join(self.processed_dir, "lmdb"),
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )

    def _interned_dir(self) -> str:
        """Path to the sibling `interned` env (separate from the records `lmdb`)."""
        return osp.join(self.processed_dir, "interned")

    def _load_interned(self) -> None:
        """Load the whole `interned` env into a RAM dict once (idempotent).

        A SEPARATE env (sibling of the records `lmdb`), NOT a named sub-db: a named
        sub-db registers its name as a key in the main db, which would pollute the
        records cursor (``compute_gene_set``) and the ``txn.stat`` entry count.
        A legacy store with no `interned` dir -> empty dict, so pre-existing inline
        LMDBs read unchanged.
        """
        if self._interned is not None:
            return
        interned_dir = self._interned_dir()
        shared = _INTERNED_BY_DIR.get(interned_dir)
        if shared is not None:
            self._interned, self._validated_interned = shared
            return
        interned: dict[str, Any] = {}
        if osp.isdir(interned_dir):
            ienv = lmdb.open(
                interned_dir, readonly=True, lock=False, readahead=False, meminit=False
            )
            with ienv.begin() as txn:
                for key, value in txn.cursor():
                    ref = key.decode()
                    loaded = pickle.loads(value)
                    interned[ref] = (
                        InternedDict(loaded, ref)
                        if isinstance(loaded, dict)
                        else loaded
                    )
            ienv.close()
        self._interned = interned
        _INTERNED_BY_DIR[interned_dir] = (self._interned, self._validated_interned)

    def __getstate__(self) -> dict[str, Any]:
        """Pickle and copy WITHOUT the interned table and its validated instances.

        Both are per-directory constants held in ``_INTERNED_BY_DIR`` and re-attached
        by ``_load_interned`` on first use. Carrying them in the object meant every
        chunk view (PyG slices are ``copy.copy``) and every pool submission pickled the
        whole table: 152 MB per Bloom2019 chunk (13,992 entries, about 1 GB loaded),
        unpickled again by every worker and loader child. Full builds 2889 and 2905
        were OOM-killed at Bloom's node pass; Bloom alone peaked at 70.5 GB (job 2934).
        A forked worker finds the table in the module cache it inherited; a spawned
        process loads it from disk once.

        The cached ``_experiment_reference_index`` is dropped for the same reason: one
        member index per record, 20.7M integers for Costanzo, which every chunk view
        (a ``copy.copy``) and so every pool task carried, 103.5 MB per task pickled by
        the parent's feeder thread and unpickled by the worker. The property recomputes
        or reloads it from JSON when a copy ever needs it.
        """
        state = self.__dict__.copy()
        state["_interned"] = None
        state["_validated_interned"] = {}
        state["_experiment_reference_index"] = None
        return state

    def _open_write_lmdb(self, path: str) -> tuple[Any, Any]:
        """Open the records WRITE env and a SEPARATE `interned` WRITE env (sibling).

        Crash-safety invariant: callers MUST commit the interned txn BEFORE the records
        txn -- write ``with env.begin() as txn, interned_env.begin() as itxn:`` so the
        context managers exit LIFO (itxn commits first). A crash between the two commits
        then leaves only orphan interned rows (harmless), never a record with a dangling
        ``$ref``.
        """
        env = lmdb.open(path, map_size=int(1e12))
        interned_env = lmdb.open(
            osp.join(osp.dirname(path), "interned"), map_size=int(1e10)
        )
        return env, interned_env

    def _maybe_intern(
        self, container: dict[str, Any], key: str, obj: Any, hint: Any, itxn: Any
    ) -> None:
        """Intern ``container[key]`` if its canonical JSON is >= INTERN_MIN_BYTES.

        Put-if-absent into the `interned` env (LMDB serializes write txns per env,
        so a `txn.get` sees all previously-committed interned rows -> no shared
        dedup state needed), then replace the inline value with a `{"$ref", "name"}`
        pointer. Small sub-objects stay inline.
        """
        payload = canonical_json(obj)
        if len(payload) < INTERN_MIN_BYTES:
            return
        digest = compute_sha256_hash(payload)
        digest_key = digest.encode()
        if itxn.get(digest_key) is None:
            itxn.put(digest_key, pickle.dumps(container[key]))
        container[key] = {"$ref": digest, "name": str(hint)}

    def _intern_record(
        self,
        experiment: Experiment,
        reference: ExperimentReference,
        publication: Publication,
        itxn: Any,
    ) -> bytes:
        """Serialize one record, interning the constant sub-objects.

        Interns `experiment.environment`, the whole `reference`, and `publication`
        (each when >= INTERN_MIN_BYTES) into the sibling `interned` env via ``itxn``.
        `genotype`/`phenotype`/`experiment_type` stay inline (they vary per record /
        drive reconstruction).
        """
        rec: dict[str, Any] = {
            "experiment": experiment.model_dump(),
            "reference": reference.model_dump(),
            "publication": publication.model_dump(),
        }
        self._maybe_intern(
            rec["experiment"],
            "environment",
            experiment.environment,
            (
                "media gapped"
                if experiment.environment.media.name is None
                else experiment.environment.media.name
            ),
            itxn,
        )
        self._maybe_intern(rec, "reference", reference, reference.dataset_name, itxn)
        self._maybe_intern(
            rec,
            "publication",
            publication,
            getattr(publication, "pubmed_id", None) or "publication",
            itxn,
        )
        return pickle.dumps(rec)

    def close_lmdb(self) -> None:
        """Close the LMDB environment if it is open."""
        if self.env is not None:
            self.env.close()
            self.env = None

    @property
    def df(self) -> pd.DataFrame | None:
        """Return the preprocessed data CSV as a DataFrame, if present."""
        if osp.exists(osp.join(self.preprocess_dir, "data.csv")):
            self._df = pd.read_csv(osp.join(self.preprocess_dir, "data.csv"))
        return self._df

    @abstractmethod
    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Clean/normalize the raw DataFrame (implemented by subclasses)."""
        ...

    @abstractmethod
    def create_experiment(self) -> None:
        """Construct experiment records from preprocessed data (subclasses)."""
        ...

    def len(self) -> int:
        """Return the number of entries stored in the LMDB database."""
        if self.env is None:
            self._init_db()

        with self.env.begin() as txn:
            length = txn.stat()["entries"]

        # Must be closed for dataloader io_workers > 0
        self.close_lmdb()

        return cast(int, length)

    def get(self, idx: int | list[int] | np.ndarray[Any, Any]) -> Any:
        """Return one item, or a list of items for list/array/boolean indices."""
        if self.env is None:
            self._init_db()

        # Handling boolean index arrays or numpy arrays
        if isinstance(idx, (list, np.ndarray)):
            indices: np.ndarray[Any, Any] = np.asarray(idx)
            if indices.dtype == np.bool_:
                indices = np.where(indices)[0]

            # If idx is a list/array of indices, return a list of data objects
            return [self.get_single_item(int(i)) for i in indices]
        else:
            # Single item retrieval
            return self.get_single_item(idx)

    def get_single_item(self, idx: int) -> Any:
        """Return the deserialized item at ``idx``, or None if absent.

        Resolves any interned ``$ref`` pointers back to the full sub-objects, so
        the returned three-key dict is identical to the pre-interning format (a
        no-op for legacy inline stores).
        """
        if self.env is None:
            self._init_db()
        if self._interned is None:
            self._load_interned()
        with self.env.begin() as txn:
            serialized_data = txn.get(f"{idx}".encode())
            if serialized_data is None:
                return None

            deserialized_data = pickle.loads(serialized_data)
            return resolve_interned(
                deserialized_data, cast("dict[str, Any]", self._interned)
            )

    @staticmethod
    def extract_systematic_gene_names(genotype: dict[str, Any]) -> list[str]:
        """Return the systematic gene names of all perturbations in a genotype.

        A SITE-keyed called variant (``bacterial_site_variant``, issue #731) is left
        out: its identifier is the derived ``<replicon>:<position>``, and the whole
        point of that leaf is that no locus of the assembly holds the call, so putting
        it in the gene set would create a gene node for a place that is not a gene.
        The call's flanking loci, where the release names them, ARE loci and are
        collected, so an intergenic variant still reaches the genes it sits between. A
        called whole-chromosome copy change is left out for the same reason: its
        identifier is a chromosome, not a gene.
        """
        gene_names: list[str] = []
        for perturbation in cast(list[dict[str, Any]], genotype.get("perturbations")):
            if perturbation.get("perturbation_type") == SITE_VARIANT_PERTURBATION_TYPE:
                gene_names.extend(
                    cast(
                        list[str],
                        perturbation.get("flanking_systematic_gene_names") or [],
                    )
                )
                continue
            if (
                perturbation.get("perturbation_type")
                == CHROMOSOME_COPY_CHANGE_PERTURBATION_TYPE
            ):
                continue
            gene_name = cast(str, perturbation.get("systematic_gene_name"))
            gene_names.append(gene_name)
        return gene_names

    def compute_gene_set(self) -> GeneSet:
        """Compute the dataset gene set sequentially or in parallel."""
        if self.io_workers > 0:
            log.info("Computing gene set in parallel...")
            return self.compute_gene_set_parallel(io_workers=self.io_workers)
        else:
            log.info("Computing gene set sequentially...")
            return self.compute_gene_set_sequential()

    def compute_gene_set_sequential(self) -> GeneSet:
        """Compute the gene set by scanning every LMDB entry in order.

        The genotype is resolved through the sibling ``interned`` env, so a store that
        interns a genotype shared by many records (a natural isolate's perturbation
        set, constant across its environments) reads the same as an inline one.
        """
        gene_set = GeneSet()
        if self.env is None:
            self._init_db()
        if self._interned is None:
            self._load_interned()
        interned = cast("dict[str, Any]", self._interned)

        with self.env.begin() as txn:
            cursor = txn.cursor()
            log.info("Computing gene set...")
            for key, value in tqdm(cursor):
                deserialized_data = pickle.loads(value)
                experiment = deserialized_data["experiment"]

                extracted_gene_names = self.extract_systematic_gene_names(
                    resolve_interned(experiment["genotype"], interned)
                )
                for gene_name in extracted_gene_names:
                    gene_set.add(gene_name)

        self.close_lmdb()
        return gene_set

    def compute_gene_set_parallel(
        self, batch_size: int = int(1e4), io_workers: int = 1
    ) -> GeneSet:
        """Compute the gene set using a multiprocessing batch loader."""
        gene_set = GeneSet()

        log.info("Computing gene set in parallel...")
        data_loader = CpuExperimentLoaderMultiprocessing(
            self, batch_size=batch_size, num_workers=io_workers
        )
        for batch in tqdm(data_loader, total=len(data_loader)):
            gene_names_batch = set()
            for data in batch:
                gene_names = self.extract_systematic_gene_names(
                    data["experiment"]["genotype"]
                )
                gene_names_batch.update(gene_names)
            gene_set.update(gene_names_batch)

        return gene_set

    @property
    def experiment_reference_index(self) -> list[ExperimentReferenceIndex] | None:
        """Load or compute (and cache) the experiment reference index."""
        index_file_path = osp.join(
            self.preprocess_dir, "experiment_reference_index.json"
        )

        if osp.exists(index_file_path):
            with open(index_file_path) as file:
                data = json.load(file)
                self._experiment_reference_index = [
                    ExperimentReferenceIndex.from_stored(item) for item in data
                ]
        elif self._experiment_reference_index is None:
            if self.io_workers > 1:
                log.info("Computing experiment reference index in parallel...")
                self._experiment_reference_index = (
                    compute_experiment_reference_index_parallel(
                        dataset=self, io_workers=self.io_workers
                    )
                )
            else:
                log.info("Computing experiment reference index sequentially...")
                self._experiment_reference_index = (
                    compute_experiment_reference_index_sequential(dataset=self)
                )

            with open(index_file_path, "w") as file:
                json.dump(
                    [eri.model_dump() for eri in self._experiment_reference_index],
                    file,
                    indent=4,
                )

        self.close_lmdb()
        return self._experiment_reference_index

    @property
    def gene_set(self) -> GeneSet:
        """Return the gene set, loading the cached JSON or computing it."""
        if osp.exists(osp.join(self.preprocess_dir, "gene_set.json")):
            with open(osp.join(self.preprocess_dir, "gene_set.json")) as f:
                self._gene_set = GeneSet(json.load(f))
        else:
            self._gene_set = self.compute_gene_set()
        return self._gene_set

    @gene_set.setter
    def gene_set(self, value: GeneSet) -> None:
        """Persist the sorted gene set to JSON and cache it in memory.

        An empty set is refused unless the loader declares ``has_gene_perturbations =
        False``; ``None`` is always refused.
        """
        if value is None:
            raise ValueError("Cannot set None as gene_set")
        if not value and self.has_gene_perturbations:
            raise ValueError(
                "Cannot set an empty gene_set: every record of a dataset with "
                "has_gene_perturbations=True carries gene perturbations, so an empty "
                "set is a broken build"
            )
        with open(osp.join(self.preprocess_dir, "gene_set.json"), "w") as f:
            json.dump(list(sorted(value)), f, indent=0)
        self._gene_set = value

    def _splice_validated(self, obj: Any) -> tuple[Any, bool]:
        """Replace cached interned constants by their validated instances.

        Copy-on-write: a container is copied only when one of its values changed, so
        the shared interned dicts are never mutated. The flag reports whether any
        interned constant was met that has NO cached instance yet.
        """
        if isinstance(obj, InternedDict):
            cached = self._validated_interned.get(obj.ref)
            return (obj, True) if cached is None else (cached, False)
        if isinstance(obj, dict):
            out: dict[str, Any] | None = None
            pending = False
            for key, value in obj.items():
                new_value, value_pending = self._splice_validated(value)
                pending = pending or value_pending
                if new_value is not value:
                    if out is None:
                        out = dict(obj)
                    out[key] = new_value
            return (obj if out is None else out), pending
        if isinstance(obj, list):
            new_list = [self._splice_validated(v) for v in obj]
            pending = any(p for _, p in new_list)
            if any(nv is not v for (nv, _), v in zip(new_list, obj, strict=True)):
                return [nv for nv, _ in new_list], pending
            return obj, pending
        return obj, False

    def _harvest_validated(self, model: Any, raw: Any) -> None:
        """Cache the validated instance behind every InternedDict still in ``raw``."""
        if isinstance(raw, InternedDict):
            if raw.ref not in self._validated_interned:
                self._validated_interned[raw.ref] = model
            return
        if isinstance(raw, dict):
            for key, value in raw.items():
                if isinstance(value, dict | list):
                    child = (
                        model[key] if isinstance(model, dict) else getattr(model, key)
                    )
                    self._harvest_validated(child, value)
        elif isinstance(raw, list):
            for child, value in zip(model, raw, strict=True):
                if isinstance(value, dict | list):
                    self._harvest_validated(child, value)

    def _build(self, model_class: Any, data: Any) -> Any:
        """Validate ``data`` into ``model_class``, reusing cached constant instances."""
        spliced, pending = self._splice_validated(data)
        if isinstance(spliced, BaseModel):
            # The whole object is an interned constant already validated once
            # (the reference is, for every dataset with one reference).
            return spliced
        model = model_class(**spliced)
        if pending:
            self._harvest_validated(model, spliced)
        return model

    def transform_item(self, item: dict[str, Any]) -> dict[str, Any]:
        """Rebuild typed experiment/reference/publication objects from a raw item."""
        return {
            "experiment": self._build(self.experiment_class, item["experiment"]),
            "reference": self._build(self.reference_class, item["reference"]),
            "publication": self._build(Publication, item["publication"]),
        }

    def __repr__(self) -> str:
        """Return ``ClassName(<length>)``."""
        return f"{self.__class__.__name__}({len(self)})"
