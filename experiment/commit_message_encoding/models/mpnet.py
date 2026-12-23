
"""MPNet encoder configuration and model loading."""

from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
EXPECTED_DIMENSION = 768
EXPECTED_MAX_SEQUENCE_LENGTH = 384


def load_model(device: str = "mps") -> SentenceTransformer:
    """Load MPNet on the requested device."""

    model = SentenceTransformer(
        MODEL_NAME,
        device=device,
    )

    actual_dimension = model.get_sentence_embedding_dimension()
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