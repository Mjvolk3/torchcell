# torchcell/adapters/tkach2012_abundance_adapter.py
# [[torchcell.adapters.tkach2012_abundance_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/tkach2012_abundance_adapter.py
# Test file: tests/torchcell/adapters/test_tkach2012_abundance_adapter.py
"""BioCypher adapter serving a Tkach 2012 GFP-collection store to the graph:
the released median GFP fluorescences in medium alone, MMS and hydroxyurea.

Every genotype carries one ``MarkedAllelePerturbation`` (the ORF fused to GFP), so the
perturbation pair is enabled; the drug is a ``SmallMoleculePerturbation`` in the
environment, so the environment-perturbation pair is enabled.
"""

import os.path as osp

import yaml
from omegaconf import DictConfig, OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.tkach2012 import ProteinAbundanceTkach2012Dataset


class ProteinAbundanceTkach2012Adapter(CellAdapter):
    """Serves the released median GFP fluorescences (``ProteinAbundancePhenotype``)."""

    def __init__(
        self,
        dataset: ProteinAbundanceTkach2012Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        config_path = osp.join(
            osp.dirname(osp.abspath(__file__)),
            "conf",
            "protein_abundance_tkach2012_adapter.yaml",
        )
        if not osp.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")
        with open(config_path) as file:
            config = OmegaConf.create(yaml.safe_load(file))
        if not isinstance(config, DictConfig):
            raise TypeError(f"{config_path} is not a mapping")
        super().__init__(
            config, dataset, process_workers, io_workers, chunk_size, loader_batch_size
        )
        self.dataset = dataset
        self.process_workers = process_workers
        self.io_workers = io_workers
        self.chunk_size = chunk_size
        self.loader_batch_size = loader_batch_size
