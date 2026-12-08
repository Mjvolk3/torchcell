# torchcell/adapters/deutschbauer2005_adapter.py
# [[torchcell.adapters.deutschbauer2005_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/deutschbauer2005_adapter.py
# Test file: tests/torchcell/adapters/test_deutschbauer2005_adapter.py
"""BioCypher adapters exposing the Deutschbauer 2005 haploinsufficiency fitness profiles
as knowledge-graph nodes and edges.

One record is one released numeric fitness cell. The genotype is gene-keyed, so it
serves a ``genotype`` node plus one ``perturbation`` node per deleted ORF (a
heterozygous deletion in the het arm, a barcoded KanMX deletion in the hom arm, or the
released identifier where the ORF is not in the systematic form). The environment is
the YPD or minimal-medium pool culture, with its media a first-class node and no
environment perturbation, and the readout is an ``environment response phenotype``.

The strain-level and the tag-level tables are separate datasets (a strain value is the
mean of its tag values), so they get one adapter class and one conf each; the two confs
are identical in structure and differ only in the comment naming their table.
"""

import os.path as osp

import yaml
from omegaconf import DictConfig, OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.deutschbauer2005 import (
    FitnessDeutschbauer2005Dataset,
    TagFitnessDeutschbauer2005Dataset,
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


class FitnessDeutschbauer2005Adapter(CellAdapter):
    """Cell adapter serving the strain-level relative fitness dataset to BioCypher."""

    def __init__(
        self,
        dataset: FitnessDeutschbauer2005Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the strain-level conf enable-list and initialize the base CellAdapter."""
        super().__init__(
            _config("fitness_deutschbauer2005_adapter.yaml"),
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


class TagFitnessDeutschbauer2005Adapter(CellAdapter):
    """Cell adapter serving the tag-level relative fitness dataset to BioCypher."""

    def __init__(
        self,
        dataset: TagFitnessDeutschbauer2005Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the tag-level conf enable-list and initialize the base CellAdapter."""
        super().__init__(
            _config("tag_fitness_deutschbauer2005_adapter.yaml"),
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
