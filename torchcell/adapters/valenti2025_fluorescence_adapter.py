# torchcell/adapters/valenti2025_fluorescence_adapter.py
# [[torchcell.adapters.valenti2025_fluorescence_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/valenti2025_fluorescence_adapter.py
# Test file: tests/torchcell/adapters/test_valenti2025_fluorescence_adapter.py
"""BioCypher adapter exposing the Valenti 2025 AID-GFP degron library's GFP signal as
knowledge-graph nodes and edges.

Each record is one (strain, imaging session, per-cell quantity) reading: the released
center, SD over cells and cell count of the fusion's signal, a ``protein fluorescence
phenotype`` whose reference is the non-fluorescent control of the same session. The
genotype is gene-keyed with two perturbation nodes per strain (the ``AID*-eGFP`` degron
fusion on the released systematic name and the integrated OsTIR1(F74G)), and the inducer
is a first-class environment perturbation node on the after-induction sessions.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.valenti2025 import (
    ProteinFluorescenceValenti2025Dataset,
)


class ProteinFluorescenceValenti2025Adapter(CellAdapter):
    """Cell adapter that serves ProteinFluorescenceValenti2025Dataset to BioCypher."""

    def __init__(
        self,
        dataset: ProteinFluorescenceValenti2025Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "protein_fluorescence_valenti2025_adapter.yaml"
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
