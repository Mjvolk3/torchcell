# torchcell/adapters/jervis2019_pmvalib_adapter.py
# [[torchcell.adapters.jervis2019_pmvalib_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/jervis2019_pmvalib_adapter.py
# Test file: tests/torchcell/adapters/test_jervis2019_pmvalib_adapter.py
"""BioCypher adapter exposing the Jervis 2019 pMVA2lib limonene fold changes as
knowledge-graph nodes and edges.

One record per sequenced pMVA2lib clone (Table S4): the four mevalonate-module genes,
each carrying its realized RBS sequence and predicted translation initiation rate as an
``RbsVariantPathwayPerturbation`` (a heterologous-pathway leaf), served as
``perturbation`` nodes, and the measured limonene production fold change relative to the
pMVA2 control as a ``MetabolitePhenotype``. The shared ``CultureEnvironment`` carries the
IPTG, aTet and two antibiotic ``SmallMoleculePerturbation`` edits, so the
environment-perturbation pair is enabled.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.ecoli.jervis2019 import (
    LimoneneFoldChangePmvaLibJervis2019Dataset,
)


class LimoneneFoldChangePmvaLibJervis2019Adapter(CellAdapter):
    """Cell adapter that serves LimoneneFoldChangePmvaLibJervis2019Dataset to BioCypher."""

    def __init__(
        self,
        dataset: LimoneneFoldChangePmvaLibJervis2019Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "limonene_fold_change_pmvalib_jervis2019_adapter.yaml"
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
