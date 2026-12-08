# torchcell/adapters/pelechano2013_adapter.py
# [[torchcell.adapters.pelechano2013_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/pelechano2013_adapter.py
# Test file: tests/torchcell/adapters/test_pelechano2013_adapter.py
"""BioCypher adapter exposing Pelechano 2013's TIF-Seq transcript isoforms as
knowledge-graph nodes and edges.

Each record is one released isoform list (the unique isoforms of Supplementary Data 1
or the major isoforms of Supplementary Data 2) in one culture condition of the
unperturbed diploid SLS045: an empty ``genotype``, the YPD or YPGal batch culture as an
``environment`` with its media as a first-class node, and the list as a ``transcript
isoform phenotype`` carrying every call (both ends, the read count and the source's own
annotation) as one column-laid JSON string beside the list kind and the genome build
the coordinates are on. The wild type carries no perturbation, so no ``perturbation``
node is served; the paper states no temperature, so the temperature methods emit
nothing for these records.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.pelechano2013 import (
    TranscriptIsoformPelechano2013Dataset,
)


class TranscriptIsoformPelechano2013Adapter(CellAdapter):
    """Cell adapter that serves the Pelechano 2013 transcript-isoform dataset."""

    def __init__(
        self,
        dataset: TranscriptIsoformPelechano2013Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "transcript_isoform_pelechano2013_adapter.yaml"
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
