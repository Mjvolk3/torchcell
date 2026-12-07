# torchcell/adapters/grossbach2022_adapter.py
# [[torchcell.adapters.grossbach2022_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/grossbach2022_adapter.py
# Test file: tests/torchcell/adapters/test_grossbach2022_adapter.py
"""BioCypher adapters exposing the five Grossbach 2022 BY x RM segregant multi-omics
stores as knowledge-graph nodes and edges.

Each record is one culture of one released trait sheet. The genotype is a ``segregant
genotype`` node (the strain's haplotype mosaic over its called ``fullGenotype``
polymorphisms; no ``perturbation`` nodes), the culture is an ``environment`` (S.D.
medium at 30 C, no environment perturbation), and the readout is the sheet's phenotype
node: ``rnaseq log expression phenotype`` (transcriptome), ``protein abundance
phenotype`` (proteome), ``phosphopeptide abundance phenotype`` (phosphopeptides) or
``molecular trait residual phenotype`` (both residual sheets). One adapter per store,
each loading its own ``conf/<store>_adapter.yaml``.
"""

import os.path as osp
from typing import Any

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.grossbach2022 import (
    PhosphoproteomeGrossbach2022Dataset,
    PhosphoResidualGrossbach2022Dataset,
    ProteinResidualGrossbach2022Dataset,
    ProteomeGrossbach2022Dataset,
    TranscriptomeGrossbach2022Dataset,
)


def _load_conf(conf_name: str) -> Any:
    """Read ``conf/<conf_name>`` next to this module; refuse when it is absent."""
    current_dir = osp.dirname(osp.abspath(__file__))
    config_path = osp.join(current_dir, "conf", conf_name)
    if not osp.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path) as file:
        yaml_config = yaml.safe_load(file)
    return OmegaConf.create(yaml_config)


class TranscriptomeGrossbach2022Adapter(CellAdapter):
    """Serves the Grossbach 2022 transcriptome sheet to BioCypher (rnaseq log expression phenotype)."""

    def __init__(
        self,
        dataset: TranscriptomeGrossbach2022Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load ``conf/grossbach2022_transcriptome_adapter.yaml`` and initialize the base CellAdapter."""
        config = _load_conf("grossbach2022_transcriptome_adapter.yaml")
        super().__init__(
            config, dataset, process_workers, io_workers, chunk_size, loader_batch_size
        )
        self.dataset = dataset
        self.process_workers = process_workers
        self.io_workers = io_workers
        self.chunk_size = chunk_size
        self.loader_batch_size = loader_batch_size


class ProteomeGrossbach2022Adapter(CellAdapter):
    """Serves the Grossbach 2022 proteome sheet to BioCypher (protein abundance phenotype)."""

    def __init__(
        self,
        dataset: ProteomeGrossbach2022Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load ``conf/grossbach2022_proteome_adapter.yaml`` and initialize the base CellAdapter."""
        config = _load_conf("grossbach2022_proteome_adapter.yaml")
        super().__init__(
            config, dataset, process_workers, io_workers, chunk_size, loader_batch_size
        )
        self.dataset = dataset
        self.process_workers = process_workers
        self.io_workers = io_workers
        self.chunk_size = chunk_size
        self.loader_batch_size = loader_batch_size


class PhosphoproteomeGrossbach2022Adapter(CellAdapter):
    """Serves the Grossbach 2022 phosphopeptides sheet to BioCypher (phosphopeptide abundance phenotype)."""

    def __init__(
        self,
        dataset: PhosphoproteomeGrossbach2022Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load ``conf/grossbach2022_phosphoproteome_adapter.yaml`` and initialize the base CellAdapter."""
        config = _load_conf("grossbach2022_phosphoproteome_adapter.yaml")
        super().__init__(
            config, dataset, process_workers, io_workers, chunk_size, loader_batch_size
        )
        self.dataset = dataset
        self.process_workers = process_workers
        self.io_workers = io_workers
        self.chunk_size = chunk_size
        self.loader_batch_size = loader_batch_size


class ProteinResidualGrossbach2022Adapter(CellAdapter):
    """Serves the Grossbach 2022 protein residuals sheet to BioCypher (molecular trait residual phenotype)."""

    def __init__(
        self,
        dataset: ProteinResidualGrossbach2022Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load ``conf/grossbach2022_protein_residual_adapter.yaml`` and initialize the base CellAdapter."""
        config = _load_conf("grossbach2022_protein_residual_adapter.yaml")
        super().__init__(
            config, dataset, process_workers, io_workers, chunk_size, loader_batch_size
        )
        self.dataset = dataset
        self.process_workers = process_workers
        self.io_workers = io_workers
        self.chunk_size = chunk_size
        self.loader_batch_size = loader_batch_size


class PhosphoResidualGrossbach2022Adapter(CellAdapter):
    """Serves the Grossbach 2022 phosphoresiduals sheet to BioCypher (molecular trait residual phenotype)."""

    def __init__(
        self,
        dataset: PhosphoResidualGrossbach2022Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load ``conf/grossbach2022_phospho_residual_adapter.yaml`` and initialize the base CellAdapter."""
        config = _load_conf("grossbach2022_phospho_residual_adapter.yaml")
        super().__init__(
            config, dataset, process_workers, io_workers, chunk_size, loader_batch_size
        )
        self.dataset = dataset
        self.process_workers = process_workers
        self.io_workers = io_workers
        self.chunk_size = chunk_size
        self.loader_batch_size = loader_batch_size
