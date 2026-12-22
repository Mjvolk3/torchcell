"""Nucleotide Transformer wrapper for embedding DNA sequences."""

import os

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from torchcell.models.llm import NucleotideModel

MODEL_NAME = "InstaDeepAI/nucleotide-transformer-2.5b-multi-species"

#: The most input bases a checkpoint accepts. v1's 5,979 was found empirically
#: (the paper lists 6 kb); the v2 checkpoints tokenize 6-mers over a 2,048 token
#: context, so 2,048 * 6 = 12,288 bases.
MODEL_MAX_BASES: dict[str, int] = {
    "InstaDeepAI/nucleotide-transformer-2.5b-multi-species": 5979,
    "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species": 12288,
    "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species": 12288,
}

#: Checkpoints whose repository ships its own modeling code. InstaDeep publishes
#: the v2 models as a custom ESM variant (rotary positions, no feed-forward bias)
#: under ``auto_map``, so transformers refuses to load them without
#: ``trust_remote_code``. v1 is plain ``EsmForMaskedLM`` and loads without it.
TRUST_REMOTE_CODE: frozenset[str] = frozenset(
    {
        "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species",
        "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species",
    }
)


class NucleotideTransformer(NucleotideModel):
    """InstaDeepAI Nucleotide Transformer for DNA sequence embeddings.

    ``model_name`` selects the checkpoint and defaults to the v1 2.5b
    multi-species model, which is what every stored yeast window embedding was
    computed with. The v2 checkpoints are the same architecture family at a
    quarter and a twentieth of the parameters, with twice the token context.
    """

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        """Select the device and load the named checkpoint's tokenizer and model."""
        if model_name not in MODEL_MAX_BASES:
            valid = ", ".join(MODEL_MAX_BASES)
            raise ValueError(f"unknown checkpoint {model_name!r}; valid: {valid}")
        self.tokenizer = None
        self.model = None
        self.model_name = model_name
        # v1 pads every batch out to the tokenizer's full context, which is what
        # the stored yeast embeddings were computed under; the v2 checkpoints pad
        # to the longest sequence of the batch instead, which the masked mean
        # makes numerically identical and is an order of magnitude cheaper.
        self.pads_to_max_length = model_name == MODEL_NAME
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.load_model(model_name)

    @staticmethod
    def _check_and_download_model(model_name: str = MODEL_NAME) -> None:
        """Download the pretrained model and tokenizer if not already cached."""
        # Define the directory where you want the model to be saved
        script_dir = os.path.dirname(os.path.realpath(__file__))
        target_directory = os.path.join(
            script_dir, "pretrained_LLM", "nucleotide_transformer"
        )

        # Create the target directory if it doesn't exist
        if not os.path.exists(target_directory):
            os.makedirs(target_directory)

        model_directory = os.path.join(target_directory, model_name)

        # Check if the model has already been downloaded
        if os.path.exists(model_directory):
            print(f"{model_name} model already downloaded.")
        else:
            print(f"Downloading {model_name} model to {model_directory}...")
            # tokenizer
            AutoTokenizer.from_pretrained(model_name, cache_dir=target_directory)  # type: ignore[no-untyped-call, unused-ignore]  # AutoTokenizer.from_pretrained is untyped in transformers 4.57 and typed in CI's newer transformers
            # model
            AutoModelForMaskedLM.from_pretrained(
                model_name,
                cache_dir=target_directory,
                trust_remote_code=model_name in TRUST_REMOTE_CODE,
            )
            print("Download finished.")

    @property
    def max_sequence_size(self) -> int:
        """Return the maximum supported input sequence length in bases."""
        # v1's 5,979 was found empirically... listed as 6kb in paper.
        return MODEL_MAX_BASES[self.model_name]

    def load_model(self, model_name: str = MODEL_NAME) -> None:
        """Load the named Hub checkpoint's tokenizer and model onto the device."""
        # Check and download the model if necessary
        self._check_and_download_model(model_name)

        # Load the tokenizer and the model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)  # type: ignore[no-untyped-call, unused-ignore]  # AutoTokenizer.from_pretrained is untyped in transformers 4.57 and typed in CI's newer transformers
        self.model = AutoModelForMaskedLM.from_pretrained(
            model_name, trust_remote_code=model_name in TRUST_REMOTE_CODE
        )

        # Move the model to the selected device
        self.model.to(self.device)

    def embed(
        self, sequences: str | list[str], mean_embedding: bool = False
    ) -> torch.Tensor:
        """Embed DNA sequences: per-token ``[batch, tokens, dim]`` or mean ``[batch, dim]``.

        With ``mean_embedding`` the last hidden state is averaged over the non-pad
        tokens of each sequence.
        """
        if isinstance(sequences, str):
            sequences = [sequences]  # Convert single string to a list

        tokens_ids = self.tokenizer.batch_encode_plus(
            sequences,
            return_tensors="pt",
            padding="max_length" if self.pads_to_max_length else "longest",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
        )["input_ids"]

        # Move the input data to the selected device
        tokens_ids = tokens_ids.to(self.device)

        # Compute the embeddings on the selected device
        attention_mask = tokens_ids != self.tokenizer.pad_token_id
        with torch.no_grad():
            torch_outs = self.model(
                tokens_ids,
                attention_mask=attention_mask,
                encoder_attention_mask=attention_mask,
                output_hidden_states=True,
            )

        embeddings: torch.Tensor = torch_outs["hidden_states"][-1].detach()

        if mean_embedding:
            # Add embed dimension axis
            attention_mask = torch.unsqueeze(attention_mask, dim=-1)
            # Compute mean embeddings per sequence
            embeddings = torch.sum(attention_mask * embeddings, dim=-2) / torch.sum(
                attention_mask, dim=-2
            )

        return embeddings


def main() -> None:
    """Run a small embedding demonstration on dummy sequences."""
    # Initialize the NucleotideTransformer
    transformer = NucleotideTransformer()

    # Create a dummy dna sequence
    sequences = ["ACTACG" * 100, "ACTACG" * 100]
    sequences = [i[:5979] for i in sequences]
    print(len(sequences[0]))
    # Get embeddings
    embeddings = transformer.embed(sequences)

    # print(f"Embeddings per token: {embeddings}")
    print(f"Embeddings shape: {embeddings.shape}")

    # Get Mean embeddings
    embeddings = transformer.embed(sequences, mean_embedding=True)

    # print(f"Embeddings per token: {embeddings}")
    print(f"Embeddings shape: {embeddings.shape}")


if __name__ == "__main__":
    main()
