
"""MPNet encoder configuration, loading, and encoding."""

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
EXPECTED_DIMENSION = 768
EXPECTED_MAX_SEQUENCE_LENGTH = 384


def load_model(device: str = "mps", *, revision: str | None = None) -> SentenceTransformer:
    """Load MPNet on the requested device."""
    snapshot = {"revision": revision, "local_files_only": True} if revision else {}

    model = SentenceTransformer(
        MODEL_NAME,
        device=device,
        **snapshot,
    )

    actual_dimension = model.get_embedding_dimension()
    actual_max_length = model.max_seq_length

    if actual_dimension != EXPECTED_DIMENSION:
        raise ValueError(
            f"Expected {EXPECTED_DIMENSION} dimensions, "
            f"received {actual_dimension}."
        )

    if actual_max_length != EXPECTED_MAX_SEQUENCE_LENGTH:
        raise ValueError(
            f"Expected maximum sequence length "
            f"{EXPECTED_MAX_SEQUENCE_LENGTH}, "
            f"received {actual_max_length}."
        )

    return model


def encode_texts(
    model: SentenceTransformer,
    texts: list[str],
    batch_size: int = 16,
) -> np.ndarray:
    """Encode commit messages into normalized float32 embeddings."""

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    if not all(isinstance(text, str) for text in texts):
        raise TypeError("All input texts must be strings.")

    if not texts:
        return np.empty(
            (0, EXPECTED_DIMENSION),
            dtype=np.float32,
        )

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=False,
        show_progress_bar=False,
    )

    # Convert to float32 before normalization.
    embeddings = embeddings.astype(np.float32)

    # Perform L2 normalization in float32.
    norms = np.linalg.norm(
        embeddings,
        axis=1,
        keepdims=True,
    )

    embeddings = embeddings / np.maximum(norms, 1e-12)

    return embeddings