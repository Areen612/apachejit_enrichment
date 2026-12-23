"""Extract one message-only CommitBART encoder representation.

This probe is intentionally separate from the production experiment modules.
It uses the official unseg checkpoint without adding segment embeddings or
introducing file paths and code into the input.
"""

from __future__ import annotations

import argparse

import torch
from transformers import PLBartModel, PLBartTokenizer


MODEL_ID = "NTU-LYZ/CommitBART-unseg"
DEFAULT_MESSAGE = "Fix parser bug when empty input is received."
MSG_TOKEN = "[MSG]"


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def extract_message_embedding(
    message: str,
    model: PLBartModel,
    tokenizer: PLBartTokenizer,
    device: torch.device,
) -> torch.Tensor:
    """Return a mean-pooled 768-dimensional encoder representation."""
    # The official preprocessing puts the message field after [MSG] and
    # manually frames each sequence with the tokenizer's CLS/BOS and EOS IDs.
    # Keep that field marker for compatibility, but do not pool it as message
    # content.  No file or code field is added.
    message_ids = tokenizer(
        message,
        add_special_tokens=False,
        truncation=True,
        max_length=model.config.max_position_embeddings - 3,
    )["input_ids"]
    msg_id = tokenizer.convert_tokens_to_ids(MSG_TOKEN)
    if msg_id == tokenizer.unk_token_id:
        raise RuntimeError(f"{MSG_TOKEN} is not available in the checkpoint tokenizer.")
    input_ids = [tokenizer.cls_token_id, msg_id, *message_ids, tokenizer.eos_token_id]

    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_tensor, device=device)

    with torch.inference_mode():
        encoder_output = model.encoder(
            input_ids=input_tensor,
            attention_mask=attention_mask,
            return_dict=True,
        ).last_hidden_state

    # get_special_tokens_mask does not consistently mark every manually
    # framed token across tokenizer versions, so also exclude all registered
    # special-token IDs explicitly.  Padding is excluded by attention_mask.
    special_mask = torch.tensor(
        tokenizer.get_special_tokens_mask(input_ids, already_has_special_tokens=True),
        dtype=torch.bool,
        device=device,
    )
    registered_special_ids = torch.tensor(
        tokenizer.all_special_ids,
        dtype=torch.long,
        device=device,
    )
    special_mask |= torch.isin(input_tensor[0], registered_special_ids)
    message_mask = attention_mask[0].bool() & ~special_mask
    message_mask[0] = False  # CLS/BOS
    message_mask[1] = False  # [MSG] field marker, not message content
    if not torch.any(message_mask):
        raise ValueError("The message produced no non-special tokens.")

    pooled = encoder_output[0, message_mask].mean(dim=0)
    if pooled.shape != (model.config.d_model,):
        raise RuntimeError(f"Unexpected embedding shape: {tuple(pooled.shape)}")
    if not torch.isfinite(pooled).all():
        raise RuntimeError("The pooled embedding contains non-finite values.")
    return pooled


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe message-only CommitBART embeddings")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--message", default=DEFAULT_MESSAGE)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    args = parser.parse_args()

    device = select_device(args.device)
    tokenizer = PLBartTokenizer.from_pretrained(args.model)
    model = PLBartModel.from_pretrained(args.model).to(device)
    model.eval()

    print(f"model={args.model}")
    print(f"device={device}")
    print(f"[MSG] registered_as_added_token={'[MSG]' in tokenizer.get_added_vocab()}")
    print(f"[MSG] registered_as_special_token={'[MSG]' in tokenizer.all_special_tokens}")
    print(f"hidden_size={model.config.d_model}")
    embedding = extract_message_embedding(args.message, model, tokenizer, device)
    print(f"embedding_shape={tuple(embedding.shape)}")
    print(f"embedding_finite={bool(torch.isfinite(embedding).all())}")
    print(f"embedding_norm={embedding.norm().item():.6f}")


if __name__ == "__main__":
    main()
