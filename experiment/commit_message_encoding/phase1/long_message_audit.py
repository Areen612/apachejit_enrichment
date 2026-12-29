"""Single-input boundary probes and longest real messages for each tokenizer."""

from .empty_message_audit import probe
from .encoder_registry import release
from .memory_monitor import snapshot
from .tokenizer_audit import measure


def controlled_text(encoder, target):
    """Find an exact formatted token count, bounding both text size and search."""
    for word in ("fix", "update", "a"):
        low, high = 1, target
        while low <= high:
            count = (low + high) // 2
            text = (word + " ") * count
            length = len(encoder.token_ids(text))
            if length == target:
                return text
            if length < target:
                low = count + 1
            else:
                high = count - 1
    raise ValueError(f"Could not construct an exact {target}-token input")


def audit(encoder, sample, config, lengths=None):
    limit = encoder.spec.limit
    if lengths is None:
        lengths = [measure(encoder, text) for text in sample.texts]
    longest = sorted(range(len(lengths)), key=lambda i: -lengths[i]["tokens"])[:3]
    cases = [("below", limit // 2, None), ("near", limit - 1, None),
             ("at_limit", limit, None), ("above", limit + 32, None)]
    cases.extend(("sample", lengths[i]["tokens"], i) for i in longest)

    for case, target, index in cases:
        row = {"case": case, "target_tokens": target, "limit": limit}
        if index is not None:
            row.update(sample.identity(index), **lengths[index])
        if target > config.max_probe_tokens:
            yield {**row, "status": "skipped", "reason": "token safety cap"}
            continue
        # Release cached buffers from earlier passes before checking headroom.
        if encoder.device != "cpu":
            release(encoder.device)
        memory = snapshot(encoder.device)
        available = memory["available"]
        row["available_before_bytes"] = available
        # Long attention matrices can dominate the memory cost of a single probe.
        minimum = config.min_available_bytes * (2 if target > 4096 else 1)
        if available is None or available < minimum:
            yield {**row, "status": "skipped", "reason": "insufficient or unknown available memory"}
            continue
        driver, recommended = memory.get("mps_driver"), memory.get("mps_recommended")
        if driver is not None and recommended is not None:
            row["mps_headroom_bytes"] = recommended - driver
            if recommended - driver < minimum:
                yield {**row, "status": "skipped", "reason": "insufficient MPS allocator headroom"}
                continue
        try:
            text = controlled_text(encoder, target) if index is None else sample.texts[index]
            counts = measure(encoder, text)
            if counts["tokens"] != target:
                raise ValueError("Token length differs from target")
            # A lower bound, ignoring additional structural tokens per chunk.
            row["minimum_chunks"] = (target + limit - 1) // limit
            row.update(probe(encoder, text, config.norm_atol, counts=counts))
        except Exception as error:
            row.update(status="failed", error=f"{type(error).__name__}: {error}")
        yield row
