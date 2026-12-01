# torchcell/adapters/mukherjee2021_adapter.py
# [[torchcell.adapters.mukherjee2021_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/mukherjee2021_adapter.py
# Test file: tests/torchcell/adapters/test_mukherjee2021_adapter.py
"""BioCypher adapters exposing the seven Mukherjee 2021 stores as graph nodes and edges.

Mukherjee 2021 screened the CRISPRi essential-gene library on solid YNB with and
without 150 mM acetic acid (four Scan-o-matic stores, one released quantity each) and
validated a subset in liquid Bioscreen cultures (three stores, one per PRECOG
quantity: generation time, growth lag, growth yield). Every store has the same
graph shape: one guide per strain, served as a perturbation node plus its CRISPR
construct node (effector and spacer), and an environment carrying anhydrotetracycline,
the pH 4.5 adjustment and, on the treated arm, acetic acid as environment-perturbation
nodes. Each subclass names its own conf so a store's enable-list can change alone.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.mukherjee2021 import (
    BioscreenGenerationTimeMukherjee2021Dataset,
    BioscreenLagTimeMukherjee2021Dataset,
    BioscreenYieldMukherjee2021Dataset,
    CellYieldMukherjee2021Dataset,
    GenerationTimeMukherjee2021Dataset,
    LscCellYieldMukherjee2021Dataset,
    LscGenerationTimeMukherjee2021Dataset,
)


class _Mukherjee2021Adapter(CellAdapter):
    """A Mukherjee 2021 store served through the conf its subclass names."""

    conf_name: str

    def __init__(
        self,
        dataset: (
            GenerationTimeMukherjee2021Dataset
            | CellYieldMukherjee2021Dataset
            | LscGenerationTimeMukherjee2021Dataset
            | LscCellYieldMukherjee2021Dataset
            | BioscreenGenerationTimeMukherjee2021Dataset
            | BioscreenLagTimeMukherjee2021Dataset
            | BioscreenYieldMukherjee2021Dataset
        ),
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


class GenerationTimeMukherjee2021Adapter(_Mukherjee2021Adapter):
    """Serves GenerationTimeMukherjee2021Dataset (colony generation time, h)."""

    conf_name = "generation_time_mukherjee2021_adapter.yaml"


class CellYieldMukherjee2021Adapter(_Mukherjee2021Adapter):
    """Serves CellYieldMukherjee2021Dataset (colony yield, cells)."""

    conf_name = "cell_yield_mukherjee2021_adapter.yaml"


class LscGenerationTimeMukherjee2021Adapter(_Mukherjee2021Adapter):
    """Serves LscGenerationTimeMukherjee2021Dataset (log2 GT vs spatial control)."""

    conf_name = "lsc_generation_time_mukherjee2021_adapter.yaml"


class LscCellYieldMukherjee2021Adapter(_Mukherjee2021Adapter):
    """Serves LscCellYieldMukherjee2021Dataset (log2 yield vs spatial control)."""

    conf_name = "lsc_cell_yield_mukherjee2021_adapter.yaml"


class BioscreenGenerationTimeMukherjee2021Adapter(_Mukherjee2021Adapter):
    """Serves BioscreenGenerationTimeMukherjee2021Dataset (culture generation time)."""

    conf_name = "bioscreen_generation_time_mukherjee2021_adapter.yaml"


class BioscreenLagTimeMukherjee2021Adapter(_Mukherjee2021Adapter):
    """Serves BioscreenLagTimeMukherjee2021Dataset (culture growth lag)."""

    conf_name = "bioscreen_lag_time_mukherjee2021_adapter.yaml"


class BioscreenYieldMukherjee2021Adapter(_Mukherjee2021Adapter):
    """Serves BioscreenYieldMukherjee2021Dataset (culture growth yield, OD600)."""

    conf_name = "bioscreen_yield_mukherjee2021_adapter.yaml"
