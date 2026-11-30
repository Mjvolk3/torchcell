# torchcell/adapters/guo2018_adapter.py
# [[torchcell.adapters.guo2018_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/guo2018_adapter.py
# Test file: tests/torchcell/adapters/test_guo2018_adapter.py
"""BioCypher adapters exposing the three Guo 2018 guide+donor CRISPR libraries as
knowledge-graph nodes and edges.

One record is one released (library member, screen) cell: a genotype, the screen's
environment and an ``environment response phenotype`` holding the released average log2
fold change. The three libraries are three datasets, so they get one adapter class and
one conf each:

- the SGS1 tiling-deletion and Sgs1 substitution libraries state their edit as a
  ``ReleasedIdentifierPerturbation`` (the released allele label) plus the Cas9 cassette
  as a ``GeneAdditionPerturbation``; neither leaf carries a CRISPR construct, so their
  confs do not enable the construct pair;
- the ORF/smORF library states a ``CrisprDeletionPerturbation`` with the SpCas9
  construct, the N20 spacer and the 80 nt donor, so its conf enables the
  ``crispr construct`` node and its edge.

Every conf enables the environment-perturbation pair (hydroxyurea, fluconazole and the
heat shift are typed edits); the essentiality screen's records simply carry none.
"""

import os.path as osp

import yaml
from omegaconf import DictConfig, OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.guo2018 import (
    CrisprOrfSmorfDeletionGuo2018Dataset,
    CrisprSgs1SubstitutionGuo2018Dataset,
    CrisprSgs1TilingGuo2018Dataset,
)


def _config(filename: str) -> DictConfig:
    """Load one adapter enable-list from ``torchcell/adapters/conf``."""
    config_path = osp.join(osp.dirname(osp.abspath(__file__)), "conf", filename)
    if not osp.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path) as file:
        config = OmegaConf.create(yaml.safe_load(file))
    if not isinstance(config, DictConfig):
        raise TypeError(f"{filename} must parse to a mapping, got {type(config)}")
    return config


class CrisprSgs1TilingGuo2018Adapter(CellAdapter):
    """Cell adapter serving the SGS1 tiling-deletion library to BioCypher."""

    def __init__(
        self,
        dataset: CrisprSgs1TilingGuo2018Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the tiling conf enable-list and initialize the base CellAdapter."""
        super().__init__(
            _config("crispr_sgs1_tiling_guo2018_adapter.yaml"),
            dataset,
            process_workers,
            io_workers,
            chunk_size,
            loader_batch_size,
        )
        self.dataset = dataset
        self.process_workers = process_workers
        self.io_workers = io_workers
        self.chunk_size = chunk_size
        self.loader_batch_size = loader_batch_size


class CrisprSgs1SubstitutionGuo2018Adapter(CellAdapter):
    """Cell adapter serving the Sgs1 residue-substitution library to BioCypher."""

    def __init__(
        self,
        dataset: CrisprSgs1SubstitutionGuo2018Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the substitution conf enable-list and initialize the base CellAdapter."""
        super().__init__(
            _config("crispr_sgs1_substitution_guo2018_adapter.yaml"),
            dataset,
            process_workers,
            io_workers,
            chunk_size,
            loader_batch_size,
        )
        self.dataset = dataset
        self.process_workers = process_workers
        self.io_workers = io_workers
        self.chunk_size = chunk_size
        self.loader_batch_size = loader_batch_size


class CrisprOrfSmorfDeletionGuo2018Adapter(CellAdapter):
    """Cell adapter serving the ORF/smORF 5' deletion library to BioCypher."""

    def __init__(
        self,
        dataset: CrisprOrfSmorfDeletionGuo2018Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the ORF/smORF conf enable-list and initialize the base CellAdapter."""
        super().__init__(
            _config("crispr_orf_smorf_guo2018_adapter.yaml"),
            dataset,
            process_workers,
            io_workers,
            chunk_size,
            loader_batch_size,
        )
        self.dataset = dataset
        self.process_workers = process_workers
        self.io_workers = io_workers
        self.chunk_size = chunk_size
        self.loader_batch_size = loader_batch_size
