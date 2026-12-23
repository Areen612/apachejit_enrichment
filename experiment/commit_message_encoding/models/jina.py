"""Jina Embeddings v3 configuration and model loading."""

from sentence_transformers import SentenceTransformer

MODEL_NAME = "jinaai/jina-embeddings-v3"
EXPECTED_DIMENSION = 1024
EXPECTED_MAX_SEQUENCE_LENGTH = 8192

TASKS = ("classification", "text-matching")


def load_model(device: str = "mps") -> SentenceTransformer:
    """Load Jina Embeddings v3 on the requested device."""

    model = SentenceTransformer(
        MODEL_NAME,
        device=device,
        trust_remote_code=True,
    )

    actual_dimension = model.get_embedding_dimension()

    if actual_dimension != EXPECTED_DIMENSION:
        raise ValueError(
            f"Expected {EXPECTED_DIMENSION} dimensions, "
            f"got {actual_dimension}."
        )

    if model.max_seq_length != EXPECTED_MAX_SEQUENCE_LENGTH:
        raise ValueError(
            f"Expected maximum sequence length "
            f"{EXPECTED_MAX_SEQUENCE_LENGTH}, "
            f"got {model.max_seq_length}."
        )

    return model