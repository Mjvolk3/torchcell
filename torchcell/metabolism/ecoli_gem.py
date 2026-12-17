# torchcell/metabolism/ecoli_gem
# [[torchcell.metabolism.ecoli_gem]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/metabolism/ecoli_gem
# Test file: tests/torchcell/metabolism/test_ecoli_gem.py
"""The *E. coli* K-12 MG1655 genome-scale model iML1515, loaded from the organism.

:func:`load_ecoli_gem` returns a :class:`~torchcell.metabolism.bigg_gem.BiggGEM` for
iML1515 (Monk et al. 2017, PMID 29020004). When the model is not in the GEM mirror it
is fetched from BiGG and accepted only at the pinned size and sha256, then deposited
with its manifest, so nothing is seeded by hand.

BiGG records the model against ``NC_000913.3``, the RefSeq accession of the replicon
in the pinned ``ecoli_K12_MG1655_ASM584v2`` genome, and its GPR gene ids are ``b####``
locus tags. Three of its 1,516 GPR ids are not loci of that genome: ``s0001``, BiGG's
placeholder for a spontaneous reaction, and ``b2092`` and ``b4104``.

BiGG publishes no checksum, so the pin is the first observation (2026-12-09). A copy
in the data lake is not served yet: when BiGG's bytes differ from the pin or the URL
fails, the fetch raises and never accepts different bytes.
"""

from __future__ import annotations

import os
import os.path as osp
from pathlib import Path
from typing import Any, Final

from torchcell.metabolism.bigg_gem import DEFAULT_GEM_ROOT, BiggGEM, bigg_model_url
from torchcell.provenance.pinned_fetch import fetch_pinned
from torchcell.sequence import GeneSet

ECOLI_GEM_MODEL_ID: Final = "iML1515"
ECOLI_GEM_NBYTES: Final = 3062491
ECOLI_GEM_SHA256: Final = (
    "b0f9199f048779bb08a14dfa6c09ec56d35b8750d2f99681980d0f098355fbf5"
)
#: GPR ids of iML1515 that are not loci of ``ecoli_K12_MG1655_ASM584v2``.
ECOLI_GEM_IDS_NOT_IN_GENOME: Final = frozenset({"s0001", "b2092", "b4104"})


def _no_data_lake_copy(dest: Path) -> None:
    """Stand in for the data-lake mirror, which does not serve GEM files yet."""
    raise RuntimeError(
        f"{dest.name}: BiGG did not return the pinned bytes and no data-lake copy "
        f"of the GEM tier is served yet, so the model cannot be fetched here."
    )


def load_ecoli_gem(
    gem_root: str | None = None,
    induced_gene_set: GeneSet | None = None,
    http: Any | None = None,
) -> BiggGEM:
    """iML1515 from the GEM mirror, fetching and depositing it on first use.

    Args:
        gem_root: The GEM mirror root; ``None`` uses ``$DATA_ROOT/torchcell-gems``.
        induced_gene_set: Restrict GPR terms to these genes in the bipartite graph.
        http: Injected HTTP client for the BiGG request (tests).
    """
    root = gem_root or DEFAULT_GEM_ROOT
    gem = BiggGEM(ECOLI_GEM_MODEL_ID, gem_root=root, induced_gene_set=induced_gene_set)
    if not osp.exists(gem.manifest_path):
        url = bigg_model_url(ECOLI_GEM_MODEL_ID)
        staged = Path(root) / "_staging" / f"{ECOLI_GEM_MODEL_ID}.json"
        fetch_pinned(
            staged,
            sha256=ECOLI_GEM_SHA256,
            nbytes=ECOLI_GEM_NBYTES,
            source_url=url,
            mirror=_no_data_lake_copy,
            label=staged.name,
            http=http,
        )
        gem.deposit(
            source_path=str(staged),
            organism="Escherichia coli str. K-12 substr. MG1655",
            source="BiGG Models",
            source_url=url,
            retrieval_method="direct_url",
            retrieval_command=(
                f"torchcell.provenance.pinned_fetch.fetch_pinned(source_url={url!r}, "
                f"sha256={ECOLI_GEM_SHA256!r}, nbytes={ECOLI_GEM_NBYTES})"
            ),
            notes=(
                "iML1515, Monk et al. 2017 (PMID 29020004), as served by BiGG. "
                "GPR gene ids are b#### locus tags of MG1655; s0001 is BiGG's "
                "placeholder for spontaneous reactions and names no gene."
            ),
            extra={
                "published_filename": "iML1515.json",
                "published_model_name": "iML1515",
                "genome_ref": "ncbi_accession:NC_000913.3",
                "last_updated": "Oct 31, 2019",
                "gene_namespace": "ecoli_k12_mg1655_locus_tag",
            },
        )
        os.remove(staged)
    recorded = gem.manifest().files[0].sha256
    if recorded != ECOLI_GEM_SHA256:
        raise ValueError(
            f"{gem.model_path} is recorded with sha256 {recorded}, and the source "
            f"pins {ECOLI_GEM_SHA256}"
        )
    return gem
