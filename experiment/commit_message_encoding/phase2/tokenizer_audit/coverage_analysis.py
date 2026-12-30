"""Descriptive token coverage and workload summaries from the primary records."""

import json

import numpy as np
import pandas as pd

from ...phase1.tokenizer_audit import distribution
from .chunking_estimates import workload


def percent(numerator, denominator):
    return 100 * numerator / denominator if denominator else None


def length_stats(series):
    values = series.dropna().to_numpy(dtype=np.int64)
    return {
        "valid": len(values), "total": int(values.sum()), **distribution(values),
        "p99_9": float(np.percentile(values, 99.9)) if len(values) else None,
    }


def exposure(frame):
    affected = frame.loc[frame.exceeds_limit.fillna(False), "excess_tokens"]
    valid = int(frame.tokens.count())
    excess = int(affected.sum())
    proportions = frame.excess_fraction.dropna().to_numpy(dtype=float)
    return {
        "messages": len(frame), "valid": valid, "fitting": valid - len(affected),
        "exceeding": len(affected), "exceeding_percent": percent(len(affected), valid),
        "total_input_tokens": int(frame.tokens.sum()), "excess_tokens": excess,
        "excess_token_percent": percent(excess, int(frame.tokens.sum())),
        "affected_mean_excess": float(affected.mean()) if len(affected) else None,
        "affected_median_excess": float(affected.median()) if len(affected) else None,
        "affected_max_excess": int(affected.max()) if len(affected) else None,
        "valid_proportions": len(proportions),
        **{f"excess_fraction_{key}": val for key, val in distribution(proportions).items()},
    }


def thresholds(frame, limit, values):
    lengths = frame.tokens.dropna().to_numpy(dtype=np.int64)
    for threshold in values:
        over = int((lengths > threshold).sum())
        yield {
            "threshold": threshold, "descriptive_only": threshold > limit, "valid": len(lengths),
            "accommodated": len(lengths) - over, "exceeding": over,
            "accommodated_percent": percent(len(lengths) - over, len(lengths)),
            "exceeding_percent": percent(over, len(lengths)),
            "excess_tokens": int(np.maximum(lengths - threshold, 0).sum()),
        }


def groups(frame):
    yield "overall", {}, frame
    for project, group in frame.groupby("project", sort=True):
        yield "project", {"project": project}, group
        for label in (0, 1):
            yield "project_label", {"project": project, "buggy": label}, group[group.buggy == label]
    for label in (0, 1):
        yield "label", {"buggy": label}, frame[frame.buggy == label]


def empty_flags(frame):
    nonempty = ~(frame.missing | frame["empty"] | frame.whitespace_only)
    return {
        "missing": frame.missing, "empty": frame["empty"], "whitespace_only": frame.whitespace_only,
        "nonempty_no_content": nonempty & frame.no_content,
        "nonempty_no_usable_content": nonempty & frame.no_usable_content,
        "nonempty_no_usable_tokens": nonempty & frame.no_usable_tokens,
    }


def empty_summary(frame):
    result = {"messages": len(frame)}
    for name, flag in empty_flags(frame).items():
        count = int(flag.sum())
        result[name] = count
        result[f"{name}_percent"] = percent(count, len(frame))
    return result


def longest(frame, count):
    """Use source row as the deterministic tie-breaker and retain full retrieval keys."""
    result = frame.dropna(subset=["tokens"]).sort_values(["tokens", "source_row"], ascending=[False, True])
    result = result.head(count).copy()
    result["rank"] = np.arange(1, len(result) + 1)
    return result


def longest_union(longest_rows):
    keys = ["source_row", "project", "commit_id", "buggy", "characters", "words"]
    return (longest_rows.pivot(index=keys, columns="tokenizer", values="rank")
            .rename(columns=lambda name: f"{name}_rank").reset_index().sort_values("source_row"))


def analyze(frame, config):
    """Produce small report tables for one pipeline, preserving the primary frame."""
    family = frame.tokenizer.iloc[0]
    limit = int(frame.limit.iloc[0])
    base = {"tokenizer": family, "limit": limit}
    tables = {
        "tokenizer_statistics": [{**base, "metric": name, **length_stats(frame[name])}
                                for name in ("tokens", "content_tokens")],
        "sequence_limit_exposure": [{**base, **exposure(frame)}],
        "coverage_by_threshold": [{**base, **row} for row in thresholds(frame, limit, config.thresholds)],
        "project_statistics": [], "label_statistics": [], "project_label_statistics": [],
        "empty_message_summary": [], "chunking_estimates": [], "project_chunking_estimates": [],
    }
    for scope, identity, group in groups(frame):
        fields = {**base, **identity}
        tables["empty_message_summary"].append({**fields, "scope": scope, **empty_summary(group)})
        if scope != "overall":
            tables[f"{scope}_statistics"].append({
                **fields, **length_stats(group.tokens), **exposure(group),
            })
        if scope in ("overall", "project"):
            summary = workload(group)
            summary["distribution"] = json.dumps(summary["distribution"], sort_keys=True)
            name = "chunking_estimates" if scope == "overall" else "project_chunking_estimates"
            tables[name].append({**fields, **summary})
    flagged = pd.DataFrame(empty_flags(frame)).any(axis=1)
    result = {name: pd.DataFrame(rows) for name, rows in tables.items()}
    result["empty_message_identities"] = frame.loc[flagged].copy()
    result["longest_messages"] = longest(frame, config.longest)
    return result
