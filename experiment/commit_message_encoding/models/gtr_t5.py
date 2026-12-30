
"""GTR-T5-large configuration, loading, and encoding."""

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/gtr-t5-large"

EXPECTED_DIMENSION = 768
EXPECTED_MAX_SEQUENCE_LENGTH = 512


def load_model(device: str = "mps", *, revision: str | None = None) -> SentenceTransformer:
    """Load GTR-T5-large on the requested device."""
    snapshot = {"revision": revision, "local_files_only": True} if revision else {}

    model = SentenceTransformer(
        MODEL_NAME,
        device=device,
        **snapshot,
    )

    if model.get_embedding_dimension() != EXPECTED_DIMENSION:
        raise ValueError("Unexpected embedding dimension.")

    if model.max_seq_length != EXPECTED_MAX_SEQUENCE_LENGTH:
        raise ValueError("Unexpected maximum sequence length.")

    return model


def encode_texts(
    model: SentenceTransformer,
    texts: list[str],
    batch_size: int = 16,
) -> np.ndarray:
    """Generate float32, L2-normalized sentence embeddings."""

    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    if not all(isinstance(text, str) for text in texts):
        raise TypeError("All input texts must be strings.")

    if not texts:
        return np.empty((0, EXPECTED_DIMENSION), dtype=np.float32)

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=False,
        show_progress_bar=False,
    )

    embeddings = embeddings.astype(np.float32)

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)

    embeddings = embeddings / np.maximum(norms, 1e-12)

    return embeddings