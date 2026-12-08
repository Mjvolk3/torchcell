# torchcell/adapters/valencia2022_degradation_adapter.py
# [[torchcell.adapters.valencia2022_degradation_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/valencia2022_degradation_adapter.py
# Test file: tests/torchcell/adapters/test_valencia2022_degradation_adapter.py
"""BioCypher adapter exposing the Valencia 2022 Figure 2 free fatty acid
degradation assay as knowledge-graph nodes and edges.

One record per released replicate culture and fatty acid: the CoA-ligase
deletions as ``DeletionStrainPerturbation`` leaves served as ``perturbation``
nodes (the wild type carries none), and the residual concentration as a
``MetabolitePhenotype``.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.pputida.valencia2022 import (
    FreeFattyAcidDegradationValencia2022Dataset,
)


class FreeFattyAcidDegradationValencia2022Adapter(CellAdapter):
    """Cell adapter that serves FreeFattyAcidDegradationValencia2022Dataset to BioCypher."""

    def __init__(
        self,
        dataset: FreeFattyAcidDegradationValencia2022Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "free_fatty_acid_degradation_valencia2022_adapter.yaml"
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
