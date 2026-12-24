
"""Smoke tests for CommitBART."""

import numpy as np
import pytest
import torch

from experiment.commit_message_encoding.models.commitbart import (
    EXPECTED_DIMENSION,
    EXPECTED_MAX_SEQUENCE_LENGTH,
    MESSAGE_MARKER,
    encode_texts,
    load_model,
)


@pytest.fixture(scope="module")
def commitbart():
    if not torch.backends.mps.is_available():
        pytest.skip("MPS is not available.")

    return load_model(device="mps")


def test_model_configuration(commitbart):
    model, tokenizer = commitbart

    assert next(model.parameters()).device.type == "mps"
    assert model.config.d_model == EXPECTED_DIMENSION

    marker_id = tokenizer.convert_tokens_to_ids(MESSAGE_MARKER)

    assert marker_id != tokenizer.unk_token_id


def test_embedding_generation(commitbart):
    model, tokenizer = commitbart

    messages = [
        "Fix null pointer exception in request handler.",
        "Improve performance of database query execution.",
        "Add unit tests for authentication service.",
    ]

    embeddings = encode_texts(
        model,
        tokenizer,
        messages,
        batch_size=2,
    )

    assert embeddings.shape == (3, EXPECTED_DIMENSION)
    assert embeddings.dtype == np.float32
    assert np.isfinite(embeddings).all()

    norms = np.linalg.norm(embeddings, axis=1)

    assert np.allclose(norms, 1.0, atol=1e-6)


def test_empty_input(commitbart):
    model, tokenizer = commitbart

    embeddings = encode_texts(
        model,
        tokenizer,
        [],
    )

    assert embeddings.shape == (0, EXPECTED_DIMENSION)
    assert embeddings.dtype == np.float32


def test_invalid_max_length(commitbart):
    model, tokenizer = commitbart

    with pytest.raises(ValueError):
        encode_texts(
            model,
            tokenizer,
            ["Test message"],
            max_length=EXPECTED_MAX_SEQUENCE_LENGTH + 1,
        )