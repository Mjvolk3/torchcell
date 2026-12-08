# torchcell/adapters/kofoed2015_adapter.py
# [[torchcell.adapters.kofoed2015_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/kofoed2015_adapter.py
# Test file: tests/torchcell/adapters/test_kofoed2015_adapter.py
"""BioCypher adapters exposing the two Kofoed 2015 stores as graph nodes and edges.

Both stores key a record by a temperature-sensitive allele under its released label (a
``ReleasedIdentifierPerturbation``), served as a ``genotype`` node, a ``perturbation``
node and the edge between them; the P-body store adds the LSM1-GFP tag as a second
perturbation of every genotype. No environment carries a perturbation: the conditions
are a medium, a temperature and a duration.

- ``BarcodeIntensityKofoed2015Adapter``: Table S4, one ``environment response
  phenotype`` per barcode intensity. The reference of a 37 C record is the same
  barcode's control intensity; the reference of a scrapate record has no value.
- ``PBodyKofoed2015Adapter``: Table S5, one ``bacterial morphology phenotype`` per
  allele. That node class is the graph class of every ``MorphologyPhenotype`` (an
  assay-keyed feature profile); its name predates this yeast store.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.kofoed2015 import (
    BarcodeIntensityKofoed2015Dataset,
    PBodyKofoed2015Dataset,
)


class _Kofoed2015Adapter(CellAdapter):
    """A Kofoed 2015 store served through the conf its subclass names."""

    conf_name: str

    def __init__(
        self,
        dataset: BarcodeIntensityKofoed2015Dataset | PBodyKofoed2015Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(current_dir, "conf", self.conf_name)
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


class BarcodeIntensityKofoed2015Adapter(_Kofoed2015Adapter):
    """Serves BarcodeIntensityKofoed2015Dataset (Table S4 barcode intensities)."""

    conf_name = "barcode_intensity_kofoed2015_adapter.yaml"


class PBodyKofoed2015Adapter(_Kofoed2015Adapter):
    """Serves PBodyKofoed2015Dataset (Table S5 Lsm1-GFP P-body screen)."""

    conf_name = "pbody_kofoed2015_adapter.yaml"
