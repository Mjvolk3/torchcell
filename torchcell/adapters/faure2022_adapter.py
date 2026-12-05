# torchcell/adapters/faure2022_adapter.py
# [[torchcell.adapters.faure2022_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/faure2022_adapter.py
# Test file: tests/torchcell/adapters/test_faure2022_adapter.py
"""BioCypher adapter exposing Faure 2022 ddPCA domain variants as graph nodes.

Each record is one variant's fitness in one assay: a genotype whose plasmid-borne
domain variant is a first-class ``perturbation`` node carrying the released amino-acid
sequence, an SC-Ura/Met/Ade ``environment`` whose methotrexate selection is an
``environment perturbation`` node, and a ``protein fragment complementation
phenotype``.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.faure2022 import (
    ProteinFragmentComplementationFaure2022Dataset,
)


class ProteinFragmentComplementationFaure2022Adapter(CellAdapter):
    """Cell adapter that serves the Faure 2022 ddPCA records to BioCypher."""

    def __init__(
        self,
        dataset: ProteinFragmentComplementationFaure2022Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir,
            "conf",
            "protein_fragment_complementation_faure2022_adapter.yaml",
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
