
"""Smoke tests for the MPNet commit-message encoder."""

import numpy as np
import pytest
import torch

from experiment.commit_message_encoding.models.mpnet import (
    EXPECTED_DIMENSION,
    EXPECTED_MAX_SEQUENCE_LENGTH,
    encode_texts,
    load_model,
)


@pytest.fixture(scope="module")
def model():
    if not torch.backends.mps.is_available():
        pytest.skip("Apple MPS is not available.")

    return load_model(device="mps")


def test_model_configuration(model):
    assert model.device.type == "mps"
    assert model.get_embedding_dimension() == EXPECTED_DIMENSION
    assert model.max_seq_length == EXPECTED_MAX_SEQUENCE_LENGTH


def test_embedding_generation(model):
    sentences = [
        "Fix null pointer exception in request handler.",
        "Improve performance of database query execution.",
        "Add unit tests for authentication service.",
    ]

    embeddings = encode_texts(
        model,
        sentences,
        batch_size=2,
    )

    assert isinstance(embeddings, np.ndarray)
    assert embeddings.shape == (3, EXPECTED_DIMENSION)
    assert embeddings.dtype == np.float32
    assert np.isfinite(embeddings).all()
    assert np.all(np.linalg.norm(embeddings, axis=1) > 0)

    np.testing.assert_allclose(
        np.linalg.norm(embeddings, axis=1),
        np.ones(3),
        atol=1e-6,
    )


def test_empty_input(model):
    embeddings = encode_texts(model, [])

    assert isinstance(embeddings, np.ndarray)
    assert embeddings.shape == (0, EXPECTED_DIMENSION)
    assert embeddings.dtype == np.float32


def test_reusable_encoder(model):
    sentences = [
        "Fix null pointer exception.",
        "Improve database performance.",
    ]

    embeddings = encode_texts(
        model,
        sentences,
        batch_size=1,
    )

    assert embeddings.shape == (2, EXPECTED_DIMENSION)
    assert embeddings.dtype == np.float32
    assert np.isfinite(embeddings).all()


def test_invalid_batch_size(model):
    with pytest.raises(ValueError, match="batch_size"):
        encode_texts(model, ["Test message"], batch_size=0)


def test_invalid_input_type(model):
    with pytest.raises(TypeError, match="strings"):
        encode_texts(model, ["Valid message", 123])