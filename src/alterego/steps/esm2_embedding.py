#!/usr/bin/env python3

"""Generate ESM2-3B protein-level embeddings for AltereGO."""

import gc
from typing import List, Optional, Union

import numpy as np
import torch


MODEL_NAME = "esm2_t36_3B_UR50D"
REPRESENTATION_LAYER = 36
EMBEDDING_DIMENSION = 2560
MAX_RESIDUES_PER_CHUNK = 1022

VALID_AMINO_ACIDS = set(
    "ACDEFGHIKLMNPQRSTVWY"
)


def clean_sequence(sequence: str) -> str:
    """
    Reproduce the sequence cleaning used to construct the training embeddings.

    Characters other than the 20 canonical amino acids are removed.
    """

    sequence = str(sequence).upper().strip()

    cleaned = "".join(
        amino_acid
        for amino_acid in sequence
        if amino_acid in VALID_AMINO_ACIDS
    )

    if not cleaned:
        raise ValueError(
            "The sequence contains no canonical amino-acid residues "
            "after cleaning."
        )

    return cleaned


def split_sequence(
    sequence: str,
    max_length: int = MAX_RESIDUES_PER_CHUNK,
) -> List[str]:
    """Split a cleaned sequence into nonoverlapping residue chunks."""

    if max_length < 1:
        raise ValueError(
            "max_length must be at least 1."
        )

    return [
        sequence[start:start + max_length]
        for start in range(0, len(sequence), max_length)
    ]


class ESM2Embedder:
    """Lazy-loaded ESM2-3B protein embedding generator."""

    def __init__(
        self,
        device: Optional[Union[str, torch.device]] = None,
    ):
        if device is None:
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        self.device = torch.device(device)
        self.model = None
        self.batch_converter = None

    def load(self) -> None:
        """Load the pretrained ESM2-3B model when first needed."""

        if self.model is not None:
            return

        try:
            import esm
        except ImportError as exc:
            raise ImportError(
                "ESM2 embedding generation requires the fair-esm package. "
                "Install it with: pip install fair-esm"
            ) from exc

        model, alphabet = (
            esm.pretrained.esm2_t36_3B_UR50D()
        )

        model.eval()
        model.to(self.device)

        self.model = model
        self.batch_converter = (
            alphabet.get_batch_converter()
        )

    @torch.inference_mode()
    def _residue_sum(
        self,
        sequence_chunk: str,
    ) -> np.ndarray:
        data = [
            ("protein", sequence_chunk)
        ]

        _, _, tokens = self.batch_converter(
            data
        )

        tokens = tokens.to(
            self.device,
            non_blocking=True,
        )

        with torch.amp.autocast(
            "cuda",
            enabled=(self.device.type == "cuda"),
        ):
            results = self.model(
                tokens,
                repr_layers=[
                    REPRESENTATION_LAYER
                ],
                return_contacts=False,
            )

        representations = results[
            "representations"
        ][REPRESENTATION_LAYER]

        embedding = (
            representations[
                0,
                1:len(sequence_chunk) + 1,
            ]
            .sum(dim=0, dtype=torch.float32)
            .detach()
            .cpu()
            .float()
            .numpy()
        )

        del tokens
        del results
        del representations

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        return embedding

    def embed(
        self,
        sequence: str,
    ) -> np.ndarray:
        """
        Generate one 2,560-dimensional protein-level ESM2 embedding.

        Encode the full cleaned sequence first. On an out-of-memory error,
        sum the residue representations across nonoverlapping chunks.
        """

        self.load()

        sequence = clean_sequence(
            sequence
        )

        total = None
        try:
            total = self._residue_sum(sequence)
        except RuntimeError as error:
            if not isinstance(error, torch.OutOfMemoryError) and "out of memory" not in str(error).lower():
                raise

        if total is None:
            # Release the failed forward pass before retrying shorter chunks.
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            sums = [self._residue_sum(chunk) for chunk in split_sequence(sequence)]
            total = np.sum(sums, axis=0, dtype=np.float32)

        embedding = (total / len(sequence)).astype(np.float32, copy=False)

        if embedding.shape != (
            EMBEDDING_DIMENSION,
        ):
            raise RuntimeError(
                "Unexpected ESM2 embedding shape: "
                f"{embedding.shape}; expected "
                f"({EMBEDDING_DIMENSION},)."
            )

        return embedding
