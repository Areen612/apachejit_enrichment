
"""Smoke tests for Jina Embeddings v3."""

import numpy as np
import pytest
import torch

from experiment.commit_message_encoding.models.jina import (
    EXPECTED_DIMENSION,
    EXPECTED_MAX_SEQUENCE_LENGTH,
    TASKS,
    encode_texts,
    load_model,
)


@pytest.fixture(scope="module")
def jina():
    if not torch.backends.mps.is_available():
        pytest.skip("MPS is not available.")

    return load_model(device="mps")


def test_model_configuration(jina):
    model, tokenizer = jina

    assert next(model.parameters()).device.type == "mps"
    assert model.config.hidden_size == EXPECTED_DIMENSION
    assert tokenizer.model_max_length >= EXPECTED_MAX_SEQUENCE_LENGTH

    assert set(TASKS).issubset(set(model.peft_config.keys()))


@pytest.mark.parametrize("task", TASKS)
def test_embedding_generation(jina, task):
    model, tokenizer = jina

    messages = [
        "Fix null pointer exception in request handler.",
        "Improve performance of database query execution.",
        "Add unit tests for authentication service.",
    ]

    embeddings = encode_texts(
        model=model,
        tokenizer=tokenizer,
        texts=messages,
        task=task,
        batch_size=2,
    )

    assert embeddings.shape == (3, EXPECTED_DIMENSION)
    assert embeddings.dtype == np.float32
    assert np.isfinite(embeddings).all()

    norms = np.linalg.norm(embeddings, axis=1)

    assert np.allclose(norms, 1.0, atol=1e-5)


def test_empty_input(jina):
    model, tokenizer = jina

    embeddings = encode_texts(
        model=model,
        tokenizer=tokenizer,
        texts=[],
        task="classification",
    )

    assert embeddings.shape == (0, EXPECTED_DIMENSION)


def test_invalid_task(jina):
    model, tokenizer = jina

    with pytest.raises(ValueError):
        encode_texts(
            model=model,
            tokenizer=tokenizer,
            texts=["Test message"],
            task="invalid",
        )