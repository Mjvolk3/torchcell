# torchcell/adapters/duveau2021_ems_adapter
# [[torchcell.adapters.duveau2021_ems_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/duveau2021_ems_adapter
# Test file: tests/torchcell/adapters/test_duveau2021_ems_adapter.py
"""BioCypher adapter for the Duveau 2021 PTDH3-YFP EMS mutant store.

RECORD = one mutagenized strain's ``PromoterActivityExperiment``, holding every
mutation called in that strain. The served nodes are the ``promoter activity phenotype``
class plus the shared experiment, genotype, perturbation, environment, media,
temperature, dataset and publication classes.

The perturbation pair is on: every genotype carries the PTDH3-YFP reporter
(``GeneAdditionPerturbation``) and its called variants, which the one perturbation
method serves by leaf. No record edits the environment, so the
environment-perturbation pair is off. No CRISPR construct. The single-site store's
adapter is ``duveau2021_adapter``.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.duveau2021 import (
    PromoterActivityEmsDuveau2021Dataset,
)


class PromoterActivityEmsDuveau2021Adapter(CellAdapter):
    """Cell adapter that serves the Duveau 2021 EMS mutants to BioCypher."""

    def __init__(
        self,
        dataset: PromoterActivityEmsDuveau2021Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "promoter_activity_ems_duveau2021_adapter.yaml"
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
