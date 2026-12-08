# torchcell/adapters/silvis2021_adapter.py
# [[torchcell.adapters.silvis2021_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/silvis2021_adapter.py
# Test file: tests/torchcell/adapters/test_silvis2021_adapter.py
"""BioCypher adapter exposing the Silvis 2021 CRISPRi cell-shape screen.

One record per strain-condition: a single ``ReleasedIdentifierPerturbation`` (kind
``crispr_interference``, keyed by the released ``Gene`` symbol) served as a
``perturbation`` node with its ``crispr construct`` (dCas9 plus the 20 nt Table S1
spacer), and the strain's four shape features as a
``bacterial morphology phenotype``. The induced condition adds 1 mM IPTG as a
``SmallMoleculePerturbation`` on the environment, so the environment-perturbation pair
is served; the uninduced condition and both references carry none.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.ecoli.silvis2021 import MorphologySilvis2021Dataset


class MorphologySilvis2021Adapter(CellAdapter):
    """Cell adapter that serves MorphologySilvis2021Dataset to BioCypher."""

    def __init__(
        self,
        dataset: MorphologySilvis2021Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "ecoli_morphology_silvis2021_adapter.yaml"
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
