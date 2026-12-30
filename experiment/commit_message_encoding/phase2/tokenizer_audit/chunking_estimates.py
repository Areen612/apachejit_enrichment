"""Lower-bound workload estimates under fixed framing and unchanged token counts."""

import pandas as pd


def minimum_chunks(frame, capacity):
    """Empty and whitespace-only inputs are outside the non-empty encoding baseline."""
    result = pd.Series(pd.NA, index=frame.index, dtype="Int64")
    blank = frame["empty"] | frame.whitespace_only
    result.loc[blank] = 0
    if capacity is not None and capacity > 0:
        counts = frame.content_tokens.loc[~blank & ~frame.missing]
        # A nonempty message that yields no tokens still contributes one baseline input.
        result.loc[counts.index] = ((counts + capacity - 1) // capacity).clip(lower=1)
    return result


def workload(frame):
    baseline = int((~(frame["empty"] | frame.whitespace_only | frame.missing)).sum())
    counts = frame.minimum_chunks.dropna()
    affected = counts[counts > 1]
    complete = int((counts > 0).sum()) == baseline
    total = int(counts.sum()) if complete else None
    extra = total - baseline if complete else None
    return {
        "messages": len(frame), "nonempty_baseline": baseline, "excluded_missing": int(frame.missing.sum()),
        "excluded_blank": int((frame["empty"] | frame.whitespace_only).sum()),
        "unavailable": int(frame.minimum_chunks.isna().sum()) - int(frame.missing.sum()),
        "multiple_chunks": len(affected) if complete else None, "estimated_minimum_total": total,
        "estimated_additional": extra, "increase_percent": 100 * extra / baseline if baseline and complete else None,
        "affected_mean": float(affected.mean()) if len(affected) else None,
        "affected_max": int(affected.max()) if len(affected) else None,
        "distribution": {int(k): int(v) for k, v in counts.value_counts().sort_index().items()},
    }
