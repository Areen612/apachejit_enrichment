
"""CommitBART configuration, loading, and message encoding."""

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "NTU-LYZ/CommitBART-unseg"

EXPECTED_DIMENSION = 768
EXPECTED_MAX_SEQUENCE_LENGTH = 1024

MESSAGE_MARKER = "[MSG]"


def load_model(device: str = "mps", *, revision: str | None = None):
    """Load CommitBART and its tokenizer."""
    snapshot = {"revision": revision, "local_files_only": True} if revision else {}

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=False,
        **snapshot,
    )

    model = AutoModel.from_pretrained(MODEL_NAME, **snapshot)

    model.to(device)
    model.eval()

    actual_dimension = model.config.d_model

    if actual_dimension != EXPECTED_DIMENSION:
        raise ValueError(
            f"Expected {EXPECTED_DIMENSION} dimensions, "
            f"got {actual_dimension}."
        )

    return model, tokenizer


def _build_valid_token_mask(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    tokenizer,
) -> torch.Tensor:
    """Identify actual message tokens, excluding structural tokens and padding."""

    device = input_ids.device

    registered_special_ids = torch.tensor(
        tokenizer.all_special_ids,
        dtype=input_ids.dtype,
        device=device,
    )

    special_tokens_mask = torch.isin(
        input_ids,
        registered_special_ids,
    )

    msg_token_id = tokenizer.convert_tokens_to_ids(
        MESSAGE_MARKER
    )

    if msg_token_id == tokenizer.unk_token_id:
        raise RuntimeError(
            f"{MESSAGE_MARKER} is not available in the tokenizer."
        )

    special_tokens_mask |= input_ids.eq(msg_token_id)

    valid_tokens = (
        attention_mask.bool() & ~special_tokens_mask
    )

    return valid_tokens


def encode_texts(
    model,
    tokenizer,
    texts: list[str],
    batch_size: int = 16,
    max_length: int = EXPECTED_MAX_SEQUENCE_LENGTH,
) -> np.ndarray:
    """Generate float32, L2-normalized message embeddings."""

    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    if not 1 <= max_length <= EXPECTED_MAX_SEQUENCE_LENGTH:
        raise ValueError("Invalid maximum sequence length.")

    if not all(isinstance(text, str) for text in texts):
        raise TypeError("All input texts must be strings.")

    if not texts:
        return np.empty(
            (0, EXPECTED_DIMENSION),
            dtype=np.float32,
        )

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

            valid_tokens = _build_valid_token_mask(
                encoded["input_ids"],
                encoded["attention_mask"],
                tokenizer,
            ).unsqueeze(-1)

            summed = (
                token_embeddings * valid_tokens
            ).sum(dim=1)

            counts = valid_tokens.sum(dim=1).clamp(min=1)

            pooled = summed / counts

        # Convert to NumPy float32 before normalization.
        embeddings = pooled.cpu().numpy().astype(np.float32)

        # Perform L2 normalization in float32.
        norms = np.linalg.norm(
            embeddings,
            axis=1,
            keepdims=True,
        )

        embeddings = embeddings / np.maximum(norms, 1e-12)

        embeddings_list.append(embeddings)

    return np.concatenate(embeddings_list, axis=0)