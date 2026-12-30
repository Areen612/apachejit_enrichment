"""Extract counts from bounded, unpadded and untruncated tokenizer batches."""

import pandas as pd

from .chunking_estimates import minimum_chunks


def count_tokens(pipeline, ids, mask):
    """Use insertion masks, so literal special IDs and unknown IDs remain content."""
    if len(ids) != len(mask) or any(value not in (0, 1) for value in mask):
        raise ValueError("Invalid special-token mask")
    framing = sum(mask)
    if pipeline.marker_id is not None:
        # Only the injected prefix is framing. A literal [MSG] in the text is content.
        first = next((i for i, flag in enumerate(mask) if not flag), None)
        if first is None or ids[first] != pipeline.marker_id:
            raise ValueError("Missing injected CommitBART marker")
        framing += 1
    total = len(ids)
    content = total - framing
    unknown = ids.count(pipeline.tokenizer.unk_token_id)
    if pipeline.marker_id is not None:
        excluded = set(pipeline.tokenizer.all_special_ids) | {pipeline.marker_id}
        usable = sum(token not in excluded for token in ids)
        usable_content = usable
    else:
        usable = total
        usable_content = content
    return total, framing, content, unknown, usable, usable_content


def tokenize_batch(pipeline, texts):
    formatted = [pipeline.spec.format_input(text) for text in texts]
    encoded = pipeline.tokenizer(
        formatted, add_special_tokens=True, padding=False, truncation=False,
        return_special_tokens_mask=True, return_attention_mask=False, verbose=False,
    )
    ids, masks = encoded["input_ids"], encoded["special_tokens_mask"]
    if len(ids) != len(texts) or len(masks) != len(texts):
        raise ValueError("Tokenizer returned a different number of rows")
    return [count_tokens(pipeline, tokens, mask) for tokens, mask in zip(ids, masks, strict=True)]


def measure(pipeline, dataset, batch_size, progress=None):
    """Keep only scalar counts. Missing inputs keep their source row and null measurements."""
    columns = ["tokens", "framing_tokens", "content_tokens", "unknown_tokens",
               "pooling_eligible_tokens", "usable_content_tokens"]
    records = [None] * len(dataset.texts)
    for start in range(0, len(records), batch_size):
        end = min(start + batch_size, len(records))
        indices = [i for i in range(start, end) if dataset.texts[i] is not None]
        if indices:
            counts = tokenize_batch(pipeline, [dataset.texts[i] for i in indices])
            for index, row in zip(indices, counts, strict=True):
                records[index] = row
        if progress:
            progress(end, len(records))
    frame = dataset.rows.copy()
    frame["tokenizer"] = pipeline.spec.family
    frame["limit"] = pipeline.spec.limit
    for i, name in enumerate(columns):
        frame[name] = pd.array([row[i] if row is not None else None for row in records], dtype="Int64")
    frame["exceeds_limit"] = frame.tokens > frame.limit
    frame["excess_tokens"] = (frame.tokens - frame.limit).clip(lower=0)
    frame["excess_fraction"] = frame.excess_tokens / frame.tokens.where(frame.tokens > 0)
    frame["no_content"] = frame.content_tokens == 0
    frame["no_usable_content"] = frame.usable_content_tokens == 0
    frame["no_usable_tokens"] = frame.pooling_eligible_tokens == 0
    # A variable framing count invalidates a fixed-capacity planning assumption.
    verified = bool(frame.framing_tokens.notna().any() and frame.framing_tokens.dropna().eq(pipeline.overhead).all())
    capacity = pipeline.spec.limit - pipeline.overhead if verified and pipeline.overhead < pipeline.spec.limit else None
    frame["content_capacity"] = pd.array([capacity] * len(frame), dtype="Int64")
    frame["minimum_chunks"] = minimum_chunks(frame, capacity)
    return frame
