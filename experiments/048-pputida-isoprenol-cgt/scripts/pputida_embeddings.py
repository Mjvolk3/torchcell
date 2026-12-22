# experiments/048-pputida-isoprenol-cgt/scripts/pputida_embeddings.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.pputida_embeddings]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/pputida_embeddings
"""Protein and CDS embedding stores for KT2440, with TYPED ABSENCE.

165 of the 5,729 KT2440 loci are non-coding and carry no protein and no CDS: 75
tRNA (``PP_t##``), 67 misc RNA (``PP_mr##``), 21 rRNA (``PP_16S*``/``PP_23S*``/
``PP_5S*``) and 2 others. A protein or codon language model has nothing to read
for them, and the campaign's rule is that this is said in the feature rather than
worked around:

* the gene keeps its place in the gene set, so every encoder arm is scored over
  the same 5,729 gene tokens and the arms are like-for-like;
* its embedding is the all-zero vector, never an imputed or substituted sequence;
* ONE extra indicator dimension is appended to EVERY gene's vector, 1.0 when the
  gene has no protein or CDS and 0.0 when it has one, so the width is uniform and
  the model can tell absence from a genuine zero.

The yeast-facing classes in ``torchcell/datasets/`` cannot do this. Measured on
this genome: ``Esm2Dataset`` and ``ProtT5Dataset`` raise ``AttributeError:
'PPutidaKT2440Gene' object has no attribute 'orf_classification'`` before they
reach a sequence, and ``GenSLMDataset`` runs but leaves a gene with no CDS out of
the store altogether, which changes the gene set per encoder. The classes here
reuse the same backbones (``torchcell.models.esm2``, ``.protT5``, ``.genslm``) and
differ only in the gene loop.

Truncation is the backbone's own context, applied from the sequence start:
ESM2 1,022 residues (83 of 5,564 proteins are longer), ProtT5 none needed (its
declared maximum is 40,000 and the longest KT2440 protein is 8,682), GenSLM 6,144
nucleotides, which is 2,048 codons and stays in frame.
"""

from __future__ import annotations

import json
import logging
import os
import os.path as osp
from abc import abstractmethod
from collections.abc import Callable
from typing import Any, cast

import torch
from torch_geometric.data import Data
from tqdm import tqdm

from torchcell.data.embedding import BaseEmbeddingDataset
from torchcell.models.genslm import GENSLM_MODELS, GENSLM_SEQ_LENGTH
from torchcell.sequence import ParsedGenome

log = logging.getLogger(__name__)


class TypedAbsenceEmbeddingDataset(BaseEmbeddingDataset):
    """Per-gene embeddings over a whole gene set, absence stated in a dimension.

    A subclass says which sequence a gene contributes (:meth:`sequence_for`,
    ``None`` when the gene has none) and how a batch of sequences is embedded
    (:meth:`embed_batch`). This class owns the gene loop, the indicator dimension
    and the on-disk record of which genes were absent.
    """

    #: Sequences per forward pass. One by default because a backbone that means
    #: over padded positions without a mask (ProtT5) is only correct at one.
    BATCH_SIZE = 1

    #: Whether the indicator dimension is appended. It is for every encoder that
    #: reads a protein or a CDS, and false only for a feature that reads no
    #: sequence at all and therefore has no absence to state.
    APPEND_ABSENCE_INDICATOR = True

    def __init__(
        self,
        root: str,
        genome: Any,
        model_name: str,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
    ) -> None:
        """Parse the genome and build or load the store at ``root``."""
        self.genome: Any = genome
        self.model_name = model_name
        # LAZY: PyG calls process() from inside super().__init__() only when the
        # store is absent, so a store already on disk loads without the weights.
        self.model: Any = None
        super().__init__(root, model_name, transform, pre_transform)
        self.genome = self.parse_genome(genome)
        del genome
        # HACK the store is reloaded on the cpu because lightning moves batches
        # itself and refuses tensors that are already on a device.
        self.data, self.slices = torch.load(
            self.processed_paths[0], map_location="cpu", weights_only=False
        )

    @staticmethod
    def parse_genome(genome: Any) -> ParsedGenome | None:
        """Reduce a genome to its gene set, which is all a loaded store needs."""
        if genome is None:
            return None
        return ParsedGenome(gene_set=genome.gene_set)

    @abstractmethod
    def sequence_for(self, gene: Any) -> str | None:
        """The string this gene contributes, or ``None`` when it has none."""

    @abstractmethod
    def embed_batch(self, sequences: list[str]) -> torch.Tensor:
        """Embed ``sequences`` to one ``[len(sequences), dim]`` tensor."""

    @property
    def typed_absence_path(self) -> str:
        """Where the ids embedded as typed absence are recorded."""
        return osp.join(self.processed_dir, f"{self.model_name}.typed_absence.json")

    def process(self) -> None:
        """Embed every gene that has a sequence and type the absence of the rest."""
        if self.model is None:
            self.model = self.initialize_model()
        model_name = cast(str, self.model_name)

        gene_ids = list(self.genome.gene_set)
        sequences = [self.sequence_for(self.genome[gene_id]) for gene_id in gene_ids]
        present = [i for i, seq in enumerate(sequences) if seq is not None]
        absent = [i for i, seq in enumerate(sequences) if seq is None]

        rows: dict[int, torch.Tensor] = {}
        for start in tqdm(range(0, len(present), self.BATCH_SIZE)):
            batch = present[start : start + self.BATCH_SIZE]
            embedded = (
                self.embed_batch([cast(str, sequences[i]) for i in batch])
                .detach()
                .cpu()
                .to(torch.float32)
                .reshape(len(batch), -1)
            )
            for row, i in zip(embedded, batch):
                rows[i] = row.reshape(1, -1)

        dim = rows[present[0]].shape[1]
        if any(vector.shape[1] != dim for vector in rows.values()):
            raise ValueError(f"{model_name}: the backbone returned ragged widths")

        if absent and not self.APPEND_ABSENCE_INDICATOR:
            raise ValueError(
                f"{model_name}: {len(absent)} genes have no sequence but this "
                "feature appends no indicator, so their absence could not be read"
            )

        data_list: list[Data] = []
        for i, gene_id in enumerate(gene_ids):
            if i in rows:
                # The indicator is 0.0: this gene has a sequence of its own.
                vector = rows[i]
                if self.APPEND_ABSENCE_INDICATOR:
                    vector = torch.cat([vector, torch.zeros(1, 1)], dim=1)
                window = cast(str, sequences[i])
            else:
                # Typed absence: the embedding is zero and the indicator is 1.0.
                vector = torch.zeros(1, dim + 1, dtype=torch.float32)
                vector[0, -1] = 1.0
                window = ""
            data = Data(id=gene_id, dna_windows={model_name: window})
            data.embeddings = {model_name: vector}
            if self.pre_transform is not None:
                data = self.pre_transform(data)
            data_list.append(data)

        os.makedirs(self.processed_dir, exist_ok=True)
        with open(self.typed_absence_path, "w") as handle:
            json.dump(
                {
                    "model_name": model_name,
                    "n_genes": len(gene_ids),
                    "embedding_dim": dim + int(self.APPEND_ABSENCE_INDICATOR),
                    "indicator_index": dim if self.APPEND_ABSENCE_INDICATOR else None,
                    "n_typed_absent": len(absent),
                    "typed_absent_ids": [gene_ids[i] for i in absent],
                },
                handle,
                indent=2,
            )
        if absent:
            log.warning(
                "%s: %d of %d genes embedded as typed absence (ids in %s)",
                model_name,
                len(absent),
                len(gene_ids),
                self.typed_absence_path,
            )

        torch.save(self.collate(data_list), self.processed_paths[0])


class KT2440RandomEmbeddingDataset(TypedAbsenceEmbeddingDataset):
    """The random floor: one fixed random vector per gene, no sequence read.

    The library's ``RandomEmbeddingDataset`` cannot serve this genome. Measured:
    for a gene shorter than the embedding size it records a DNA window of the
    CDS's length and reads ``sequence.cds.seq``, which is ``None`` for all 165
    non-coding loci, and its ``MODEL_TO_WINDOW`` has no 768 either.

    There is no absence to state, because no sequence is read: every gene gets a
    vector of the same width and the store carries no indicator dimension. Rows
    come from a private generator seeded with 42, so the store is reproducible and
    the caller's global RNG is untouched.
    """

    MODEL_TO_WINDOW = {
        f"random_{size}": size for size in (64, 128, 256, 512, 768, 1000, 1280)
    }

    BATCH_SIZE = 256

    APPEND_ABSENCE_INDICATOR = False

    def initialize_model(self) -> Any:
        """The seeded generator the rows are drawn from."""
        return torch.Generator().manual_seed(42)

    def sequence_for(self, gene: Any) -> str | None:
        """The empty string: the floor reads no sequence, and no gene is absent."""
        return ""

    def embed_batch(self, sequences: list[str]) -> torch.Tensor:
        """Uniform rows, as many as the batch, at the name's width."""
        size = self.MODEL_TO_WINDOW[cast(str, self.model_name)]
        return torch.rand(len(sequences), size, generator=self.model)


class KT2440CodonFrequencyDataset(TypedAbsenceEmbeddingDataset):
    """CDS codon frequencies over the whole KT2440 gene set.

    No model is involved, so ``embed_batch`` counts codons. The library's
    ``CodonFrequencyDataset`` reads ``genome[gene].cds.seq`` unconditionally and
    raises on the first non-coding locus, which is why this class exists.
    """

    MODEL_TO_WINDOW = {"cds_codon_frequency_typed_absence": "codon_counting"}

    BATCH_SIZE = 64

    def initialize_model(self) -> Any:
        """Return None: a codon frequency is counted, not learned."""
        return None

    def sequence_for(self, gene: Any) -> str | None:
        """The spliced CDS, or ``None`` for a non-coding locus."""
        if gene.cds is None:
            return None
        return str(gene.cds.seq)

    def embed_batch(self, sequences: list[str]) -> torch.Tensor:
        """The 64 codon frequencies of each CDS."""
        from torchcell.sequence import compute_codon_frequency

        return torch.tensor(
            [list(compute_codon_frequency(seq).values()) for seq in sequences],
            dtype=torch.float32,
        )


class KT2440Esm2Dataset(TypedAbsenceEmbeddingDataset):
    """ESM2 protein embeddings over the whole KT2440 gene set."""

    MODEL_TO_WINDOW = {
        "esm2_t6_8M_UR50D_typed_absence": "esm2_t6_8M_UR50D",
        "esm2_t12_35M_UR50D_typed_absence": "esm2_t12_35M_UR50D",
        "esm2_t30_150M_UR50D_typed_absence": "esm2_t30_150M_UR50D",
        "esm2_t33_650M_UR50D_typed_absence": "esm2_t33_650M_UR50D",
    }

    #: ESM2 masks the padded positions out of its mean, so a batch is exact.
    BATCH_SIZE = 8

    def initialize_model(self) -> Any:
        """Load the ESM2 checkpoint this model name names."""
        from torchcell.models.esm2 import Esm2

        return Esm2(model_name=self.MODEL_TO_WINDOW[cast(str, self.model_name)])

    def sequence_for(self, gene: Any) -> str | None:
        """The protein sequence, or ``None`` for a non-coding locus."""
        if gene.protein is None:
            return None
        return str(gene.protein.seq)

    def embed_batch(self, sequences: list[str]) -> torch.Tensor:
        """Mean-pool ESM2 over each protein, truncated to 1,022 residues."""
        return self.model.embed(sequences, mean_embedding=True)


class KT2440ProtT5Dataset(TypedAbsenceEmbeddingDataset):
    """ProtT5 protein embeddings over the whole KT2440 gene set."""

    MODEL_TO_WINDOW = {"prot_t5_xl_uniref50_typed_absence": "prot_t5_xl_uniref50"}

    #: ProtT5's mean is taken over every position, pads included, so one sequence
    #: per forward pass is the only batch size that gives the sequence's own mean.
    BATCH_SIZE = 1

    def initialize_model(self) -> Any:
        """Load the pinned ProtT5 checkpoint."""
        from torchcell.models.protT5 import ProtT5

        return ProtT5(self.MODEL_TO_WINDOW[cast(str, self.model_name)])

    def sequence_for(self, gene: Any) -> str | None:
        """The protein sequence, or ``None`` for a non-coding locus."""
        if gene.protein is None:
            return None
        return str(gene.protein.seq)

    def embed_batch(self, sequences: list[str]) -> torch.Tensor:
        """Mean-pool ProtT5 over the protein."""
        return self.model.embed(sequences, mean_embedding=True)


class KT2440GenSLMDataset(TypedAbsenceEmbeddingDataset):
    """GenSLM codon embeddings over the whole KT2440 gene set."""

    MODEL_TO_WINDOW = {
        f"{model_id}_typed_absence": model_id for model_id in GENSLM_MODELS
    }

    #: GenSLM masks the padded codons out of its mean, so a batch is exact.
    BATCH_SIZE = 16

    #: 6,144 = 2,048 codons * 3, a multiple of 3, so truncation stays in frame.
    WINDOW_SIZE = GENSLM_SEQ_LENGTH * 3

    def initialize_model(self) -> Any:
        """Load the GenSLM checkpoint from ``$DATA_ROOT/models/genslm``."""
        from torchcell.models.genslm import GenSLM

        return GenSLM(self.MODEL_TO_WINDOW[cast(str, self.model_name)])

    def sequence_for(self, gene: Any) -> str | None:
        """The spliced CDS truncated to the context, or ``None`` for an RNA gene."""
        if gene.cds is None:
            return None
        return str(gene.cds.seq)[: self.WINDOW_SIZE]

    def embed_batch(self, sequences: list[str]) -> torch.Tensor:
        """Mean-pool GenSLM's last hidden layer over the CDS codons."""
        return self.model.embed(sequences, mean_embedding=True)
