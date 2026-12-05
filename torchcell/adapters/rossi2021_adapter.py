# torchcell/adapters/rossi2021_adapter.py
# [[torchcell.adapters.rossi2021_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/rossi2021_adapter.py
# Test file: tests/torchcell/adapters/test_rossi2021_adapter.py
"""BioCypher adapter exposing Rossi 2021's per-sample binding locations as
knowledge-graph nodes and edges.

Each record is one GEO GSE147927 sample that has a ChExMix peak file: the epitope tag
on the target (or the released target name whose strain the paper does not state) is a
``perturbation`` on a ``genotype``, the YPD culture or the heat shock after it is an
``environment`` with its media and temperature as first-class nodes, and the called
locations are a ``protein dna binding phenotype`` carrying the release's BED rows as a
JSON string beside the genome build that names their coordinates.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.rossi2021 import ProteinDnaBindingRossi2021Dataset


class ProteinDnaBindingRossi2021Adapter(CellAdapter):
    """Cell adapter that serves the Rossi 2021 protein-DNA binding dataset."""

    def __init__(
        self,
        dataset: ProteinDnaBindingRossi2021Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "protein_dna_binding_rossi2021_adapter.yaml"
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
