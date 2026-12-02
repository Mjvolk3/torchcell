# torchcell/adapters/aulakh2025_adapter.py
# [[torchcell.adapters.aulakh2025_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/aulakh2025_adapter.py
# Test file: tests/torchcell/adapters/test_aulakh2025_adapter.py
"""BioCypher adapters exposing the Aulakh 2025 metal-depletion growth screen.

Each record is one (deletion strain, medium) pair of Table S15. The genotype is
gene-keyed, a single ``KanMxDeletionPerturbation`` or, for the three released ORF
spellings that are not ORF-shaped, a ``ReleasedIdentifierPerturbation``, so it serves
as a ``genotype`` node plus a ``perturbation`` node and the edge between them. The
condition is an ``environment`` with its medium and temperature as first-class nodes.
Sixteen of the seventeen conditions edit the medium itself (one salt omitted or
reduced) and carry no ``environment perturbation``; ``Fe_DiP`` adds 2,2'-dipyridyl as
one. The readout is an ``environment response phenotype``: the log2 colony fitness
against the control strain on the same plate, or the effect against the same strain
on the control medium.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.aulakh2025 import (
    EnvMetalDepletionEffectAulakh2025Dataset,
    EnvMetalDepletionFitnessAulakh2025Dataset,
)


class EnvMetalDepletionFitnessAulakh2025Adapter(CellAdapter):
    """Cell adapter serving the Aulakh 2025 log2 colony-fitness dataset to BioCypher."""

    def __init__(
        self,
        dataset: EnvMetalDepletionFitnessAulakh2025Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "env_metal_depletion_fitness_aulakh2025_adapter.yaml"
        )
        if not osp.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")
        with open(config_path) as file:
            yaml_config = yaml.safe_load(file)
        config = OmegaConf.create(yaml_config)
        super().__init__(
            config, dataset, process_workers, io_workers, chunk_size, loader_batch_size
        )
        self.dataset = dataset
        self.process_workers = process_workers
        self.io_workers = io_workers
        self.chunk_size = chunk_size
        self.loader_batch_size = loader_batch_size


class EnvMetalDepletionEffectAulakh2025Adapter(CellAdapter):
    """Cell adapter serving the Aulakh 2025 effect-size dataset to BioCypher."""

    def __init__(
        self,
        dataset: EnvMetalDepletionEffectAulakh2025Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "env_metal_depletion_effect_aulakh2025_adapter.yaml"
        )
        if not osp.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")
        with open(config_path) as file:
            yaml_config = yaml.safe_load(file)
        config = OmegaConf.create(yaml_config)
        super().__init__(
            config, dataset, process_workers, io_workers, chunk_size, loader_batch_size
        )
        self.dataset = dataset
        self.process_workers = process_workers
        self.io_workers = io_workers
        self.chunk_size = chunk_size
        self.loader_batch_size = loader_batch_size
