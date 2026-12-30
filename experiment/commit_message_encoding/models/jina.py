
"""Jina Embeddings v3 configuration, loading, and encoding."""

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "jinaai/jina-embeddings-v3-hf"

EXPECTED_DIMENSION = 1024
EXPECTED_MAX_SEQUENCE_LENGTH = 8192

TASKS = ("classification", "text_matching")


def load_model(device: str = "mps", *, revision: str | None = None):
    """Load Jina Embeddings v3 and its tokenizer."""
    snapshot = {"revision": revision, "local_files_only": True} if revision else {}

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, **snapshot)

    model = AutoModel.from_pretrained(
        MODEL_NAME,
        dtype=torch.float32,
        **snapshot,
    )

    model.to(device)
    model.eval()

    for task in TASKS:
        model.load_adapter(
            MODEL_NAME,
            adapter_name=task,
            adapter_kwargs={"subfolder": task, **snapshot},
        )

    registered_adapters = set(model.peft_config.keys())

    if not set(TASKS).issubset(registered_adapters):
        raise RuntimeError(
            f"Expected adapters {TASKS}, "
            f"but found {registered_adapters}."
        )

    return model, tokenizer


def encode_texts(
    model,
    tokenizer,
    texts: list[str],
    task: str,
    batch_size: int = 16,
    max_length: int = EXPECTED_MAX_SEQUENCE_LENGTH,
) -> np.ndarray:
    """Generate float32, L2-normalized sentence embeddings."""

    if task not in TASKS:
        raise ValueError(
            f"Unsupported task '{task}'. Choose from {TASKS}."
        )

    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    if not 1 <= max_length <= EXPECTED_MAX_SEQUENCE_LENGTH:
        raise ValueError(
            f"max_length must be between 1 and "
            f"{EXPECTED_MAX_SEQUENCE_LENGTH}."
        )

    if not all(isinstance(text, str) for text in texts):
        raise TypeError("All input texts must be strings.")

    if not texts:
        return np.empty((0, EXPECTED_DIMENSION), dtype=np.float32)

    device = next(model.parameters()).device
    model.set_adapter(task)

    all_embeddings = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]

        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

        encoded = {
            key: value.to(device)
            for key, value in encoded.items()
        }

        with torch.inference_mode():
            outputs = model(**encoded)

            attention_mask = encoded["attention_mask"].unsqueeze(-1)
            token_embeddings = outputs.last_hidden_state

            summed_embeddings = (
                token_embeddings * attention_mask
            ).sum(dim=1)

            token_counts = attention_mask.sum(dim=1).clamp(min=1)

            embeddings = summed_embeddings / token_counts

        # Convert to NumPy float32 before normalization.
        embeddings = embeddings.cpu().numpy().astype(np.float32)

        # Perform L2 normalization in float32.
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / np.maximum(norms, 1e-12)

        all_embeddings.append(embeddings)

    return np.concatenate(all_embeddings, axis=0)