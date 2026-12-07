# torchcell/adapters/sharifpoor2012_adapter.py
# [[torchcell.adapters.sharifpoor2012_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/sharifpoor2012_adapter.py
# Test file: tests/torchcell/adapters/test_sharifpoor2012_adapter.py
"""BioCypher adapters exposing the four Sharifpoor 2012 stores as graph nodes and edges.

Every record is a two-perturbation genotype with a ``GeneInteractionPhenotype`` at
graph level "edge": a kinase deletion plus a GAL-induced GST-ORF overexpression plasmid
in the two synthetic dosage lethality stores (Tables S3 and S4), and a query allele plus
a deletion-array allele in the double-mutant SGA store (Table S7). Each perturbation is
served as its own node. The SGA store states no temperature (a typed gap on the
environment), so its temperature methods emit nothing; they stay enabled so the conf is
the same graph shape as every other gene-interaction store.

The fourth store (Table S9) is a ``SyntheticRescueExperiment`` per released yes/no
call: two released-name deletions, YEPD with caffeine or calcofluor white as an
environment perturbation, and a synthetic rescue phenotype. Its temperature is a typed
gap, so its temperature methods emit nothing either.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.sharifpoor2012 import (
    DmiSharifpoor2012Dataset,
    SdlSharifpoor2012Dataset,
    SdlSpotAssaySharifpoor2012Dataset,
)
from torchcell.datasets.scerevisiae.sharifpoor2012_suppression import (
    SynthRescueSharifpoor2012Dataset,
)


class _Sharifpoor2012Adapter(CellAdapter):
    """A Sharifpoor 2012 store served through the conf its subclass names."""

    conf_name: str

    def __init__(
        self,
        dataset: (
            SdlSharifpoor2012Dataset
            | SdlSpotAssaySharifpoor2012Dataset
            | DmiSharifpoor2012Dataset
            | SynthRescueSharifpoor2012Dataset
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


class SdlSharifpoor2012Adapter(_Sharifpoor2012Adapter):
    """Serves SdlSharifpoor2012Dataset (Table S3 kinase deletion x GST-ORF scores)."""

    conf_name = "sdl_sharifpoor2012_adapter.yaml"


class SdlSpotAssaySharifpoor2012Adapter(_Sharifpoor2012Adapter):
    """Serves SdlSpotAssaySharifpoor2012Dataset (Table S4 spot-dilution differences)."""

    conf_name = "sdl_spot_assay_sharifpoor2012_adapter.yaml"


class DmiSharifpoor2012Adapter(_Sharifpoor2012Adapter):
    """Serves DmiSharifpoor2012Dataset (Table S7 kinome double-mutant SGA scores)."""

    conf_name = "dmi_sharifpoor2012_adapter.yaml"


class SynthRescueSharifpoor2012Adapter(_Sharifpoor2012Adapter):
    """Serves SynthRescueSharifpoor2012Dataset (Table S9 suppression calls)."""

    conf_name = "synth_rescue_sharifpoor2012_adapter.yaml"
