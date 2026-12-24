
"""Smoke tests for CommitBART."""

import numpy as np
import pytest
import torch

from experiment.commit_message_encoding.models.commitbart import (
    EXPECTED_DIMENSION,
    EXPECTED_MAX_SEQUENCE_LENGTH,
    MESSAGE_MARKER,
    _build_valid_token_mask,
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
    assert marker_id in tokenizer.get_added_vocab().values()


def test_special_token_mask(commitbart):
    model, tokenizer = commitbart

    messages = [
        f"{MESSAGE_MARKER} Fix null pointer exception",
        f"{MESSAGE_MARKER} Improve database performance and query execution",
    ]

    encoded = tokenizer(
        messages,
        padding=True,
        return_tensors="pt",
    )

    input_ids = encoded["input_ids"].to("mps")
    attention_mask = encoded["attention_mask"].to("mps")

    valid_tokens = _build_valid_token_mask(
        input_ids,
        attention_mask,
        tokenizer,
    )

    special_ids = tokenizer.all_special_ids
    marker_id = tokenizer.convert_tokens_to_ids(MESSAGE_MARKER)

    # No registered special token should enter pooling.
    for token_id in special_ids:
        assert not valid_tokens[input_ids == token_id].any().item()

    # The [MSG] marker must not enter pooling.
    assert not valid_tokens[input_ids == marker_id].any().item()

    # Padding must not enter pooling.
    assert not valid_tokens[attention_mask == 0].any().item()

    # Actual message tokens must remain available for pooling.
    assert valid_tokens.any(dim=1).all().item()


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

    assert isinstance(embeddings, np.ndarray)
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


def test_invalid_batch_size(commitbart):
    model, tokenizer = commitbart

    with pytest.raises(ValueError, match="batch_size"):
        encode_texts(
            model,
            tokenizer,
            ["Test message"],
            batch_size=0,
        )


def test_invalid_input_type(commitbart):
    model, tokenizer = commitbart

    with pytest.raises(TypeError, match="strings"):
        encode_texts(
            model,
            tokenizer,
            ["Valid message", 123],
        )