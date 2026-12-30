"""Build and independently repeat each partition without using defect labels."""

from collections import Counter
from dataclasses import asdict
import json
from time import perf_counter

import numpy as np

from .chunking import HIERARCHIES, plan_message, splitter


def boundary(chunk, last):
    if last:
        return "end"
    for sep in HIERARCHIES["custom"][:-1]:
        if chunk.text.endswith(sep):
            return repr(sep)
    return "other"


def distribution(values, prefix):
    return {f"{prefix}_{name}": float(value) for name, value in zip(
        ("min", "p25", "median", "p75", "p95", "max"),
        np.percentile(values, [0, 25, 50, 75, 95, 100]), strict=True)}


def prepare(target, pipeline, hierarchy, report):
    family = pipeline.spec.family
    rows = target.measurements[family]
    limit = pipeline.spec.limit
    capacity = limit - pipeline.overhead
    common = {"tokenizer": family, "hierarchy": hierarchy, "limit": limit}
    first, second = splitter(pipeline, hierarchy), splitter(pipeline, hierarchy)
    plans, details = [], []
    seconds = 0.0
    for row, text in zip(rows.itertuples(), target.sample.texts, strict=True):
        key = dict(common, project=row.project, commit_id=row.commit_id, source_row=row.source_row)
        try:
            start = perf_counter()
            plan = plan_message(text, pipeline, first)
            elapsed = perf_counter() - start
            expected = "zero" if row.empty else ("chunked" if row.exceeds_limit else "standard")
            if plan.tokens != row.tokens or plan.route != expected:
                raise ValueError("Route or formatted length changed since Phase 2.1")
            plans.append(plan)
            if plan.route != "chunked":
                continue
            seconds += elapsed
            if plan != plan_message(text, pipeline, second):
                raise ValueError("Non-deterministic partition")
            report.add("content_preservation", dict(
                key, status="passed", reconstructed=True, contiguous=True, deterministic=True,
                overlap=0, original_tokens=plan.tokens, chunks=len(plan.chunks),
                theoretical=row.minimum_chunks, difference=len(plan.chunks) - row.minimum_chunks,
                seconds=elapsed))
            for index, chunk in enumerate(plan.chunks):
                detail = dict(key, **asdict(chunk), chunk_index=index, reconstructed=True,
                              boundary=boundary(chunk, index == len(plan.chunks) - 1),
                              utilization=chunk.content / capacity, encode=bool(chunk.usable),
                              fallback_reason="formatted overflow" if chunk.fallback_depth else None)
                details.append(detail)
                report.add("chunk_details", detail)
        except Exception as error:
            report.add("content_preservation", dict(key, status="failed", error=str(error)))
            raise ValueError(f"{key}: {error}") from error

    theoretical = int(rows.loc[rows.exceeds_limit, "minimum_chunks"].sum())
    summary = dict(common, status="passed", routes_checked=len(plans),
                   messages=int(rows.exceeds_limit.sum()), theoretical=theoretical,
                   chunks=len(details), difference=len(details) - theoretical, split_seconds=seconds)
    if details:
        fractions = [d["utilization"] for d in details]
        summary.update(
            mean_utilization=float(np.mean(fractions)),
            below_10pct=sum(f < .1 for f in fractions),
            from_10_to_below_25pct=sum(.1 <= f < .25 for f in fractions),
            excluded_no_usable=sum(not d["encode"] for d in details),
            fallback_children=sum(d["fallback_depth"] > 0 for d in details),
            boundaries=json.dumps(Counter(d["boundary"] for d in details)),
            chunks_per_message=json.dumps(Counter(len(p.chunks) for p in plans if p.route == "chunked")),
            **distribution([d["tokens"] for d in details], "formatted"),
            **distribution([d["content"] for d in details], "content"),
            **distribution(fractions, "utilization"))
    report.add("separator_comparison", summary)
    return plans
