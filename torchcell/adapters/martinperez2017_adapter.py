# torchcell/adapters/martinperez2017_adapter.py
# [[torchcell.adapters.martinperez2017_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/martinperez2017_adapter.py
# Test file: tests/torchcell/adapters/test_martinperez2017_adapter.py
"""BioCypher adapters exposing the Martin-Perez 2017 wild-type protein turnover, its
copies-per-cell time course and the single-point relative intensities.
"""

import os.path as osp

import yaml
from omegaconf import DictConfig, OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.martinperez2017 import (
    ProteinTurnoverMartinPerez2017Dataset,
    ProteomeMartinPerez2017Dataset,
    ProteomeTimecourseMartinPerez2017Dataset,
)


def _load_conf(name: str) -> DictConfig:
    """Read ``conf/<name>`` beside this module; a missing conf raises."""
    config_path = osp.join(osp.dirname(osp.abspath(__file__)), "conf", name)
    if not osp.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path) as file:
        config = OmegaConf.create(yaml.safe_load(file))
    if not isinstance(config, DictConfig):
        raise TypeError(f"{config_path} is not a mapping")
    return config


class ProteomeMartinPerez2017Adapter(CellAdapter):
    """Serves the 22 single-point cultures' relative intensities (ppm).

    Every record is the unperturbed strain, so no genotype-perturbation node or edge is
    enabled; the 500 mM NaCl cultures carry an environment perturbation.
    """

    def __init__(
        self,
        dataset: ProteomeMartinPerez2017Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        config = _load_conf("proteome_martinperez2017_adapter.yaml")
        super().__init__(
            config, dataset, process_workers, io_workers, chunk_size, loader_batch_size
        )
        self.dataset = dataset
        self.process_workers = process_workers
        self.io_workers = io_workers
        self.chunk_size = chunk_size
        self.loader_batch_size = loader_batch_size


class ProteinTurnoverMartinPerez2017Adapter(CellAdapter):
    """Serves the 24 cultures' half-lives and rates (``ProteinTurnoverPhenotype``).

    Unperturbed strain throughout; the salt cultures carry an environment perturbation.
    """

    def __init__(
        self,
        dataset: ProteinTurnoverMartinPerez2017Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        config = _load_conf("protein_turnover_martinperez2017_adapter.yaml")
        super().__init__(
            config, dataset, process_workers, io_workers, chunk_size, loader_batch_size
        )
        self.dataset = dataset
        self.process_workers = process_workers
        self.io_workers = io_workers
        self.chunk_size = chunk_size
        self.loader_batch_size = loader_batch_size


class ProteomeTimecourseMartinPerez2017Adapter(CellAdapter):
    """Serves the 12 time-course samples of Data S1B (``ProteinAbundancePhenotype``).

    One record per (replicate culture, time point) in copies per cell; no genotype or
    environment perturbation.
    """

    def __init__(
        self,
        dataset: ProteomeTimecourseMartinPerez2017Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        config = _load_conf("proteome_timecourse_martinperez2017_adapter.yaml")
        super().__init__(
            config, dataset, process_workers, io_workers, chunk_size, loader_batch_size
        )
        self.dataset = dataset
        self.process_workers = process_workers
        self.io_workers = io_workers
        self.chunk_size = chunk_size
        self.loader_batch_size = loader_batch_size
