"""Dataset of Nucleotide Transformer embeddings, keyed by checkpoint and window.

The window models read only ``genome.gene_set`` and a gene's own sequence, so the
yeast annotations below are the origin of the class and not a restriction: the
``gene_body`` models are computed over the P. putida KT2440 assembly.
"""

# torchcell/datasets/nucleotide_transformer.py
# [[torchcell.datasets.nucleotide_transformer]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/nucleotide_transformer.py
# Test file: tests/torchcell/datasets/test_datasets_nucleotide_transformer.py
import os
import os.path as osp
from collections.abc import Callable
from typing import Any, cast

import torch
from torch_geometric.data import Data
from tqdm import tqdm

from torchcell.data.embedding import BaseEmbeddingDataset
from torchcell.models.nucleotide_transformer import MODEL_NAME, NucleotideTransformer
from torchcell.sequence import ParsedGenome
from torchcell.sequence.genome.scerevisiae.s288c import SCerevisiaeGenome


class NucleotideTransformerDataset(BaseEmbeddingDataset):
    """Per-gene Nucleotide Transformer sequence embeddings keyed by window model."""

    MODEL_TO_WINDOW = {
        "nt_window_5979_max": ("window", 5979, True),
        "nt_window_5979": ("window", 5979, False),
        "nt_window_three_prime_5979": ("window_three_prime", 5979, True, True),
        "nt_window_five_prime_5979": ("window_five_prime", 5979, True, True),
        "nt_window_three_prime_300": ("window_three_prime", 300, True, True),
        "nt_window_five_prime_1003": ("window_five_prime", 1003, True, True),
        # The locus span itself, truncated to the checkpoint's context from the 5'
        # end. This is the window for a compact bacterial genome: in P. putida
        # KT2440 the median intergenic gap is 88 bp and only 0.7% of genes have
        # 1,000 bp of clear upstream, so a promoter window reads the neighboring
        # gene for ~99% of genes, while the gene body is the gene's own sequence
        # and is defined for every locus, non-coding ones included.
        "nt_v2_50m_gene_body_12288": ("gene_body", 12288),
        "nt_v2_500m_gene_body_12288": ("gene_body", 12288),
    }

    #: The Hub checkpoint each model name is computed with. Every v1 name predates
    #: the choice and keeps the 2.5b multi-species default it was computed under.
    MODEL_TO_CHECKPOINT = {
        "nt_v2_50m_gene_body_12288": (
            "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species"
        ),
        "nt_v2_500m_gene_body_12288": (
            "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species"
        ),
    }

    def __init__(
        self,
        root: str,
        genome: SCerevisiaeGenome,
        model_name: str | None = None,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        batch_size: int = 1,
    ) -> None:
        """Set up the dataset, computing or loading embeddings if a model is given.

        Args:
            root: Root directory for raw and processed data.
            genome: Genome providing gene sequences and the gene set.
            model_name: Key into ``MODEL_TO_WINDOW`` selecting the embedding model.
            transform: Optional transform applied at access time.
            pre_transform: Optional transform applied before saving.
            batch_size: Sequences per forward pass. One is what every stored v1
                window embedding was computed with; the v2 checkpoints pad to the
                longest sequence of the batch, so a larger batch is cheaper and
                the masked mean is unchanged.
        """
        self.genome: SCerevisiaeGenome | ParsedGenome | None = genome
        self.model_name = model_name
        self.batch_size = batch_size
        # LAZY: PyG's InMemoryDataset.__init__ calls process() from inside
        # super().__init__() when the store is absent, so the backbone is built there
        # (and only there); a store already on disk is loaded without building it.
        self.transformer: NucleotideTransformer | None = None
        super().__init__(root, self.model_name, transform, pre_transform)

        # Conditionally load the data
        if self.model_name:
            # TODO me might consider adding this to others
            # only her bc computed on delta.
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.data, self.slices = torch.load(
                self.processed_paths[0],
                map_location=torch.device(device),
                weights_only=False,
            )

        self.genome = self.parse_genome(genome)
        del genome

    @staticmethod
    def parse_genome(genome: SCerevisiaeGenome | None) -> ParsedGenome | None:
        """Build a ParsedGenome holding the gene set, or None if genome is None."""
        # BUG we have to do this black magic because when you merge datasets with +
        # the genome is None
        if genome is None:
            return None
        else:
            data = {}
            data["gene_set"] = genome.gene_set
            return ParsedGenome(**data)

    def initialize_model(self) -> NucleotideTransformer | None:
        """Instantiate the model name's checkpoint, or None if no model name."""
        if self.model_name:
            return NucleotideTransformer(
                self.MODEL_TO_CHECKPOINT.get(self.model_name, MODEL_NAME)
            )
        return None

    def process(self) -> None:
        """Embed each gene's windowed sequence and save the collated dataset."""
        if self.model_name is None:
            return

        if self.transformer is None:
            self.transformer = self.initialize_model()

        data_list = []
        if "gene_body" in self.model_name:
            window_method, window_size = self.MODEL_TO_WINDOW[self.model_name]
        elif "five_prime" in self.model_name or "three_prime" in self.model_name:
            window_method, window_size, has_special_codon, allow_undersize = (
                self.MODEL_TO_WINDOW[self.model_name]
            )
        else:
            window_method, window_size, is_max_size = self.MODEL_TO_WINDOW[
                self.model_name
            ]
        window_method = cast(str, window_method)

        # TODO check that genome gene set is SortedSet
        sequences = []
        gene_ids = []
        genome = cast(SCerevisiaeGenome, self.genome)
        transformer = cast(NucleotideTransformer, self.transformer)
        for gene_id in tqdm(genome.gene_set):
            sequence = genome[gene_id]

            if window_method == "gene_body":
                # The locus span, truncated from the 5' end to the context. No
                # window object is involved, so the stored string is the gene's
                # own sequence; a non-coding locus has one too.
                if sequence is None:
                    raise KeyError(f"{gene_id} is in the gene set but not the genome")
                sequences.append(str(sequence.seq)[: int(window_size)])
                gene_ids.append(gene_id)
                continue

            if "three_prime" in window_method or "five_prime" in window_method:
                # has_special_codon is include_start_codon for window_five_prime and
                # include_stop_codon for window_three_prime (the second positional),
                # the same flag the fungal up/down dataset passes.
                dna_selection = getattr(sequence, window_method)(
                    window_size, has_special_codon, allow_undersize=allow_undersize
                )
            else:
                dna_selection = getattr(sequence, window_method)(
                    window_size, is_max_size=is_max_size
                )

            sequences.append(dna_selection.seq)
            gene_ids.append(gene_id)
        # Compute embeddings in batches
        batch_size = self.batch_size
        embeddings_list = []
        for i in tqdm(range(0, len(sequences), batch_size)):
            batch_sequences = sequences[i : i + batch_size]
            batch_embeddings = transformer.embed(batch_sequences, mean_embedding=True)
            embeddings_list.append(batch_embeddings)

        # The backbone's mean embedding is [batch, dim]; the concatenation is
        # [n_genes, dim] and each gene stores its row as [1, dim], so the collate is
        # [n_genes, dim] and integer and gene-id lookup both return the gene's [1, dim].
        embeddings = torch.cat(embeddings_list, dim=0)

        for gene_id, dna_selection, embedding in zip(
            gene_ids, sequences, embeddings.unsqueeze(1)
        ):
            # Create or update the dna_window dictionary
            dna_window_dict = {self.model_name: dna_selection}

            data = Data(id=gene_id, dna_windows=dna_window_dict)
            data.embeddings = {self.model_name: embedding}
            data_list.append(data)

        if self.pre_transform:
            data_list = [self.pre_transform(data) for data in data_list]

        torch.save(self.collate(data_list), self.processed_paths[0])


def main() -> None:
    """Build embedding datasets for all configured window models."""
    import wandb
    from dotenv import load_dotenv

    print("Starting main...")
    wandb.init(mode="online", project="torchcell_embeddings")
    load_dotenv()
    DATA_ROOT = os.getenv("DATA_ROOT")

    genome = SCerevisiaeGenome(
        data_root=osp.join(cast(str, DATA_ROOT), "data/sgd/genome")
    )  # type: ignore[call-arg]  # data_root is a valid Genome param; attrs hides it from mypy
    model_names = [
        "nt_window_5979",
        "nt_window_5979_max",
        "nt_window_three_prime_5979",
        "nt_window_five_prime_5979",
        "nt_window_three_prime_300",
        "nt_window_five_prime_1003",
    ]
    event = 0
    for model_name in model_names:
        print(f"event: {event}")
        print(f"starting model_name: {model_name}")
        wandb.log({"event": event})
        dataset = NucleotideTransformerDataset(
            root=osp.join(
                cast(str, DATA_ROOT), "data/scerevisiae/nucleotide_transformer_embed"
            ),
            genome=genome,
            model_name=model_name,
        )
        print(f"Completed Dataset for {model_name}: {dataset}")
        event += 1


if __name__ == "__main__":
    main()
