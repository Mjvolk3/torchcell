# torchcell/adapters/taniguchi2010_adapter.py
# [[torchcell.adapters.taniguchi2010_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/taniguchi2010_adapter.py
# Test file: tests/torchcell/adapters/test_taniguchi2010_adapter.py
"""BioCypher adapter exposing the Taniguchi 2010 YFP-library protein copy numbers as
knowledge-graph nodes and edges.

Each record is one library strain of *E. coli* DY330: the released mean, cell-to-cell
SD and bootstrap error of the mean of its Venus fusion's signal, a ``protein
fluorescence phenotype`` whose reference is the fluorophore-free control. Every
genotype carries one perturbation (the C-terminal Venus fusion on the released
b-number), so the perturbation pair is served; all 1,018 strains were grown in one
medium with no added compound, so the environment-perturbation pair is not.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.ecoli.taniguchi2010 import ProteinCopyNumberTaniguchi2010Dataset


class ProteinCopyNumberTaniguchi2010Adapter(CellAdapter):
    """Cell adapter that serves ProteinCopyNumberTaniguchi2010Dataset to BioCypher."""

    def __init__(
        self,
        dataset: ProteinCopyNumberTaniguchi2010Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "protein_copy_number_taniguchi2010_adapter.yaml"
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
