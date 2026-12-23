"""Smoke tests for Jina Embeddings v3."""

import pytest
import torch

from experiment.commit_message_encoding.models.jina import (
    EXPECTED_DIMENSION,
    EXPECTED_MAX_SEQUENCE_LENGTH,
    TASKS,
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


@pytest.mark.parametrize("task", TASKS)
def test_embedding_generation(model, task):
    messages = [
        "Fix null pointer exception in request handler.",
        "Improve performance of database query execution.",
        "Add unit tests for authentication service.",
    ]

    embeddings = model.encode(
        messages,
        task=task,
        prompt_name=task,
        convert_to_tensor=True,
        show_progress_bar=False,
    )

    assert embeddings.shape == (3, EXPECTED_DIMENSION)
    assert embeddings.device.type == "mps"
    assert torch.isfinite(embeddings).all().item()
    assert (embeddings.norm(dim=1) > 0).all().item()