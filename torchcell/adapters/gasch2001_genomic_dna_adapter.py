# torchcell/adapters/gasch2001_genomic_dna_adapter.py
# [[torchcell.adapters.gasch2001_genomic_dna_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/gasch2001_genomic_dna_adapter.py
# Test file: tests/torchcell/adapters/test_gasch2001_genomic_dna_adapter.py
"""BioCypher adapter exposing the Gasch 2001 genomic DNA comparisons as knowledge-graph
nodes and edges.

Each record is one two-channel array hybridized with mutant and wild-type DNA: a
``microarray genomic dna ratio phenotype`` with the strain's Table 1 edits as
perturbation nodes. The cultures are untreated, so no environment perturbation is
enabled.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.gasch2001 import GenomicDnaRatioGasch2001Dataset


class GenomicDnaRatioGasch2001Adapter(CellAdapter):
    """Cell adapter that serves the Gasch 2001 genomic DNA comparisons to BioCypher."""

    def __init__(
        self,
        dataset: GenomicDnaRatioGasch2001Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "genomic_dna_ratio_gasch2001_adapter.yaml"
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
