
"""CommitBART configuration, loading, and message encoding."""

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "NTU-LYZ/CommitBART-unseg"

EXPECTED_DIMENSION = 768
EXPECTED_MAX_SEQUENCE_LENGTH = 1024

MESSAGE_MARKER = "[MSG]"


def load_model(device: str = "mps"):
    """Load CommitBART and its tokenizer."""

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=False,
    )

    model = AutoModel.from_pretrained(MODEL_NAME)

    model.to(device)
    model.eval()

    actual_dimension = model.config.d_model

    if actual_dimension != EXPECTED_DIMENSION:
        raise ValueError(
            f"Expected {EXPECTED_DIMENSION} dimensions, "
            f"got {actual_dimension}."
        )

    return model, tokenizer


def encode_texts(
    model,
    tokenizer,
    texts: list[str],
    batch_size: int = 16,
    max_length: int = EXPECTED_MAX_SEQUENCE_LENGTH,
) -> np.ndarray:
    """Generate normalized message embeddings using the CommitBART encoder."""

    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    if not 1 <= max_length <= EXPECTED_MAX_SEQUENCE_LENGTH:
        raise ValueError("Invalid maximum sequence length.")

    if not all(isinstance(text, str) for text in texts):
        raise TypeError("All input texts must be strings.")

    if not texts:
        return np.empty((0, EXPECTED_DIMENSION), dtype=np.float32)

    formatted_texts = [
        f"{MESSAGE_MARKER} {text}"
        for text in texts
    ]

    embeddings_list = []

    device = next(model.parameters()).device

    for start in range(0, len(formatted_texts), batch_size):
        batch = formatted_texts[start:start + batch_size]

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
            outputs = model.get_encoder()(
                **encoded,
                return_dict=True,
            )

            token_embeddings = outputs.last_hidden_state

            special_tokens_mask = torch.zeros_like(
                encoded["attention_mask"]
            )

            special_tokens_mask[:, 0] = 1

            msg_token_id = tokenizer.convert_tokens_to_ids(
                MESSAGE_MARKER
            )

            special_tokens_mask |= (
                encoded["input_ids"] == msg_token_id
            ).long()

            valid_tokens = (
                encoded["attention_mask"]
                * (1 - special_tokens_mask)
            ).unsqueeze(-1)

            summed = (token_embeddings * valid_tokens).sum(dim=1)

            counts = valid_tokens.sum(dim=1).clamp(min=1)

            pooled = summed / counts

            embeddings_list.append(pooled.cpu().numpy())

    embeddings = np.concatenate(embeddings_list, axis=0)
    embeddings = embeddings.astype(np.float32)

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)

    embeddings = embeddings / np.maximum(norms, 1e-12)

    return embeddings