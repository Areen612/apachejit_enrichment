
"""Smoke tests for Jina Embeddings v3."""

import pytest
import torch
import torch.nn.functional as F

from experiment.commit_message_encoding.models.jina import (
    EXPECTED_DIMENSION,
    EXPECTED_MAX_SEQUENCE_LENGTH,
    TASKS,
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


@pytest.mark.parametrize("task", TASKS)
def test_embedding_generation(jina, task):
    model, tokenizer = jina

    messages = [
        "Fix null pointer exception in request handler.",
        "Improve performance of database query execution.",
        "Add unit tests for authentication service.",
    ]

    model.set_adapter(task)

    encoded = tokenizer(
        messages,
        padding=True,
        truncation=True,
        max_length=EXPECTED_MAX_SEQUENCE_LENGTH,
        return_tensors="pt",
    )

    encoded = {
        key: value.to("mps")
        for key, value in encoded.items()
    }

    with torch.no_grad():
        outputs = model(**encoded)

    attention_mask = encoded["attention_mask"].unsqueeze(-1)

    embeddings = (
        outputs.last_hidden_state * attention_mask
    ).sum(dim=1) / attention_mask.sum(dim=1)

    embeddings = F.normalize(embeddings, p=2, dim=1)

    assert embeddings.shape == (3, EXPECTED_DIMENSION)
    assert embeddings.device.type == "mps"
    assert torch.isfinite(embeddings).all().item()
    assert (embeddings.norm(dim=1) > 0).all().item()