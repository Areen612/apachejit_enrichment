"""Jina Embeddings v3 configuration and model loading."""

import torch
from transformers import AutoModel, AutoTokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformers.models.jina_embeddings_v3.modeling_jina_embeddings_v3 import (
    JinaEmbeddingsV3Model,
)

MODEL_NAME = "jinaai/jina-embeddings-v3-hf"

EXPECTED_DIMENSION = 1024
EXPECTED_MAX_SEQUENCE_LENGTH = 8192

TASKS = ("classification", "text_matching")


def load_model(
    device: str = "mps",
) -> tuple[JinaEmbeddingsV3Model, PreTrainedTokenizerBase]:
    """Load Jina Embeddings v3 and its tokenizer."""

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModel.from_pretrained(
        MODEL_NAME,
        dtype=torch.float32,
    )

    model.to(device)
    model.eval()

    for task in TASKS:
        model.load_adapter(
            MODEL_NAME,
            adapter_name=task,
            adapter_kwargs={"subfolder": task},
        )

    registered_adapters = set(model.peft_config.keys())

    if not set(TASKS).issubset(registered_adapters):
        raise RuntimeError(
            f"Expected adapters {TASKS}, "
            f"but found {registered_adapters}."
        )

    return model, tokenizer
