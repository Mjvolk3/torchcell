# torchcell/adapters/kaplan2009_adapter.py
# [[torchcell.adapters.kaplan2009_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/kaplan2009_adapter.py
# Test file: tests/torchcell/adapters/test_kaplan2009_adapter.py
"""BioCypher adapters exposing Kaplan 2009's MNase-seq nucleosome maps as
knowledge-graph nodes and edges.

Two stores, one adapter each. A record of the occupancy store is one released
per-base-pair track of normalized nucleosome occupancy; a record of the
mapped-fragment store is one released replicate table of mapped reads. Every record
is an unperturbed strain (BY4741 in vivo, YLC8 genomic DNA in vitro), so the
``genotype`` has no ``perturbation`` node. The culture is an ``environment`` with its
medium as a first-class node (the growth temperature is a typed gap, so no
temperature node is written). The phenotype node carries the genome build, the
chromatin preparation and the ``ArtifactRef`` of the released file; the track or the
rows themselves stay in the Experiment blob.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.kaplan2009 import (
    MnaseMappedFragmentKaplan2009Dataset,
    MnaseNucleosomeOccupancyKaplan2009Dataset,
)


class MnaseNucleosomeOccupancyKaplan2009Adapter(CellAdapter):
    """Cell adapter that serves the Kaplan 2009 normalized occupancy tracks."""

    def __init__(
        self,
        dataset: MnaseNucleosomeOccupancyKaplan2009Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "mnase_nucleosome_occupancy_kaplan2009_adapter.yaml"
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


class MnaseMappedFragmentKaplan2009Adapter(CellAdapter):
    """Cell adapter that serves the Kaplan 2009 replicate mapped-read tables."""

    def __init__(
        self,
        dataset: MnaseMappedFragmentKaplan2009Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "mnase_mapped_fragment_kaplan2009_adapter.yaml"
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
