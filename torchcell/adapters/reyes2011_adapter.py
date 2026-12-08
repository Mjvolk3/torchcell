# torchcell/adapters/reyes2011_adapter.py
# [[torchcell.adapters.reyes2011_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/reyes2011_adapter.py
# Test file: tests/torchcell/adapters/test_reyes2011_adapter.py
"""BioCypher adapter exposing the Reyes 2011 n-butanol genomic-library enrichment as
knowledge-graph nodes and edges.

One record per released (array, probe) log2 ratio: a single plasmid-borne
``GeneAdditionPerturbation`` served as a ``perturbation`` node, and the ratio as an
``EnvironmentResponsePhenotype``. A challenge step's environment carries exactly one
``SmallMoleculePerturbation`` (n-butanol at the step's concentration) and a control
step carries none, so the environment-perturbation pair is enabled and a control
record simply has no such edge. No phage and no CRISPRi construct appears in any
record, so those pairs stay off.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.ecoli.reyes2011 import ButanolLibraryEnrichmentReyes2011Dataset


class ButanolLibraryEnrichmentReyes2011Adapter(CellAdapter):
    """Cell adapter that serves ButanolLibraryEnrichmentReyes2011Dataset to BioCypher."""

    def __init__(
        self,
        dataset: ButanolLibraryEnrichmentReyes2011Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "butanol_library_enrichment_reyes2011_adapter.yaml"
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
