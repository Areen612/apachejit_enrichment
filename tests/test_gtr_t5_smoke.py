
"""Smoke tests for GTR-T5-large."""

import numpy as np
import pytest
import torch

from experiment.commit_message_encoding.models.gtr_t5 import (
    EXPECTED_DIMENSION,
    EXPECTED_MAX_SEQUENCE_LENGTH,
    load_model,
)


@pytest.fixture(scope="module")
def model():
    if not torch.backends.mps.is_available():
        pytest.skip("MPS is not available.")

    return load_model(device="mps")


def test_model_configuration(model):
    assert model.device.type == "mps"
    assert model.get_embedding_dimension() == EXPECTED_DIMENSION
    assert model.max_seq_length == EXPECTED_MAX_SEQUENCE_LENGTH


def test_embedding_generation(model):
    messages = [
        "Fix null pointer exception in request handler.",
        "Improve performance of database query execution.",
        "Add unit tests for authentication service.",
    ]

    embeddings = model.encode(
        messages,
        batch_size=2,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)

    assert embeddings.shape == (3, EXPECTED_DIMENSION)
    assert embeddings.dtype == np.float32
    assert np.isfinite(embeddings).all()

    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)


def test_empty_input(model):
    embeddings = model.encode(
        [],
        convert_to_numpy=True,
    )

    assert embeddings.size == 0


def test_reusable_encoder(model):
    from experiment.commit_message_encoding.models.gtr_t5 import encode_texts

    messages = [
        "Fix null pointer exception in request handler.",
        "Improve database query performance.",
    ]

    embeddings = encode_texts(model, messages, batch_size=1)

    assert embeddings.shape == (2, EXPECTED_DIMENSION)
    assert embeddings.dtype == np.float32
    assert np.isfinite(embeddings).all()

    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)


def test_reusable_encoder_empty_input(model):
    from experiment.commit_message_encoding.models.gtr_t5 import encode_texts

    embeddings = encode_texts(model, [])

    assert embeddings.shape == (0, EXPECTED_DIMENSION)
    assert embeddings.dtype == np.float32
