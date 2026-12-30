"""Measure total model input lengths before truncation and estimate exposure."""

import numpy as np


def measure(encoder, text):
    ids = encoder.token_ids(text)
    limit = encoder.spec.limit
    special = set(encoder.tokenizer.all_special_ids)
    if encoder.marker_id is not None:
        special.add(encoder.marker_id)
    content = sum(token not in special for token in ids)
    lost = max(0, len(ids) - limit)
    return {
        "tokens": len(ids), "non_special_tokens": content, "structural_or_special": len(ids) - content,
        "limit": limit, "exceeds_limit": bool(lost), "estimated_lost_tokens": lost,
        "estimated_lost_fraction": lost / len(ids) if ids else 0.0,
    }


def distribution(counts):
    """Population standard deviation and linear percentiles over valid observations."""
    counts = np.asarray(counts)
    percentiles = (75, 90, 95, 99)
    if not counts.size:
        return dict.fromkeys(["min", "max", "mean", "std_population", "median",
                              *(f"p{p}" for p in percentiles)])
    return {
        "min": counts.min().item(), "max": counts.max().item(), "mean": float(counts.mean()),
        "std_population": float(counts.std()), "median": float(np.median(counts)),
        **{f"p{p}": float(np.percentile(counts, p)) for p in percentiles},
    }


def statistics(rows):
    counts = np.array([row["tokens"] for row in rows])
    lost = sum(row["estimated_lost_tokens"] for row in rows)
    exceeded = sum(row["exceeds_limit"] for row in rows)
    total = int(counts.sum())
    return {
        "messages": len(rows), "limit": rows[0]["limit"], **distribution(counts),
        "total_tokens": total, "messages_exceeding": exceeded,
        "percentage_exceeding": 100 * exceeded / len(rows),
        "estimated_lost_tokens": lost, "estimated_lost_fraction": lost / total if total else 0.0,
    }


def audit(encoder, sample):
    return [{**sample.identity(i), **measure(encoder, text)} for i, text in enumerate(sample.texts)]
