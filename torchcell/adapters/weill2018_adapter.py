# torchcell/adapters/weill2018_adapter.py
# [[torchcell.adapters.weill2018_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/weill2018_adapter.py
# Test file: tests/torchcell/adapters/test_weill2018_adapter.py
"""BioCypher adapters serving the Weill 2018 SWAT library intensities to the graph."""

import os.path as osp
from typing import Any

import yaml
from omegaconf import DictConfig, OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.weill2018 import (
    ProteinAbundanceNativeprGfpWeill2018Dataset,
    ProteinAbundanceNop1prGfpWeill2018Dataset,
    ProteinAbundanceTef2prMcherryWeill2018Dataset,
)


def _load_conf(conf_name: str) -> DictConfig:
    """The adapter conf enable-list ``conf/<conf_name>`` beside this module."""
    config_path = osp.join(osp.dirname(osp.abspath(__file__)), "conf", conf_name)
    if not osp.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path) as file:
        config = OmegaConf.create(yaml.safe_load(file))
    if not isinstance(config, DictConfig):
        raise TypeError(f"{config_path} is not a mapping")
    return config


class _SwatLibraryAdapter(CellAdapter):
    """One SWAT library: a tagged-allele perturbation and one protein's score."""

    CONF_NAME: str

    def __init__(
        self,
        dataset: Any,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        super().__init__(
            _load_conf(self.CONF_NAME),
            dataset,
            process_workers,
            io_workers,
            chunk_size,
            loader_batch_size,
        )
        self.dataset = dataset
        self.process_workers = process_workers
        self.io_workers = io_workers
        self.chunk_size = chunk_size
        self.loader_batch_size = loader_batch_size


class ProteinAbundanceNop1prGfpWeill2018Adapter(_SwatLibraryAdapter):
    """Serves the 5455 ``NOP1pr-GFP Intensity`` scores (``ProteinAbundancePhenotype``)."""

    CONF_NAME = "protein_abundance_nop1pr_gfp_weill2018_adapter.yaml"

    def __init__(
        self,
        dataset: ProteinAbundanceNop1prGfpWeill2018Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Initialize with the ``nop1pr_gfp`` library's dataset and conf."""
        super().__init__(
            dataset, process_workers, io_workers, chunk_size, loader_batch_size
        )


class ProteinAbundanceNativeprGfpWeill2018Adapter(_SwatLibraryAdapter):
    """Serves the 5300 ``NATIVEpr-GFP intensity`` scores (``ProteinAbundancePhenotype``)."""

    CONF_NAME = "protein_abundance_nativepr_gfp_weill2018_adapter.yaml"

    def __init__(
        self,
        dataset: ProteinAbundanceNativeprGfpWeill2018Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Initialize with the ``nativepr_gfp`` library's dataset and conf."""
        super().__init__(
            dataset, process_workers, io_workers, chunk_size, loader_batch_size
        )


class ProteinAbundanceTef2prMcherryWeill2018Adapter(_SwatLibraryAdapter):
    """Serves the 5171 ``Tef2pr-mCherry intensity`` scores (``ProteinAbundancePhenotype``)."""

    CONF_NAME = "protein_abundance_tef2pr_mcherry_weill2018_adapter.yaml"

    def __init__(
        self,
        dataset: ProteinAbundanceTef2prMcherryWeill2018Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Initialize with the ``tef2pr_mcherry`` library's dataset and conf."""
        super().__init__(
            dataset, process_workers, io_workers, chunk_size, loader_batch_size
        )
