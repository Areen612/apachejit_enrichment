"""Bounded production-wrapper measurements with independent memory safeguards."""

from statistics import mean

import numpy as np

from ...phase1.embedding_validation import compare
from ...phase1.memory_monitor import snapshot
from ...phase1.performance_benchmark import timed_encode
from .aggregation import check_units


class GuardStop(RuntimeError):
    """Do not try larger batches after a guard stop."""


def guard(settings, size, longest, report, stage):
    counters = snapshot(settings.device)
    # Conservative headroom heuristic, not an allocator or runtime prediction.
    allowance = size * longest**2 * 16 * 4 * 3
    available = counters["available"]
    driver, budget = counters["mps_driver"], counters["mps_recommended"]
    reason = None
    if available is None or available < settings.min_available_bytes + allowance:
        reason = "insufficient or unknown available system memory"
    elif driver is not None and budget and driver + allowance > 0.8 * budget:
        reason = "MPS driver guard"
    report.add("memory_guards", dict(stage=stage, batch_size=size, longest=longest, **counters,
                                     allowance=allowance, status="skipped" if reason else "allowed", reason=reason))
    if reason:
        raise GuardStop(reason)


def measured(encoder, texts, lengths, size, settings, report, stage, iteration):
    guard(settings, size, max(lengths), report, stage)
    matrix, elapsed = timed_encode(encoder, texts, size, settings, report, stage, iteration)
    timing = report.rows["performance_results"][-1]
    timing.update(min_tokens=min(lengths), max_tokens=max(lengths), mean_tokens=mean(lengths),
                  actual_max_batch=min(size, len(texts)), final_batch=len(texts) % size or size)
    if matrix is None:
        raise RuntimeError(timing.get("error", "encoding failed"))
    try:
        norms = check_units(matrix, len(texts), encoder.spec.dimension, settings.norm_atol)
    except ValueError as error:
        report.add("unit_validation", dict(stage=stage, iteration=iteration, batch_size=size,
                                           status="failed", error=str(error)))
        raise
    report.add("unit_validation", dict(stage=stage, iteration=iteration, batch_size=size, rows=len(texts),
                                       status="passed", min_norm=float(norms.min()), max_norm=float(norms.max())))
    memory = report.rows["memory_results"][-1]
    available = memory["sampled_min_available_bytes"]
    peak = memory["sampled_peak_mps_driver_bytes"]
    budget = memory["mps_recommended_before_bytes"]
    if (available is None or available < settings.min_available_bytes
            or (peak is not None and budget and peak > 0.8 * budget)):
        raise GuardStop("sampled memory crossed guard")
    return matrix, elapsed


def encode_units(encoder, units, config, report):
    size = config.validation_batch
    matrices = []
    for start in range(0, len(units), size):
        batch = units[start:start + size]
        matrix, _ = measured(encoder, [c.text for _, _, c in batch], [c.tokens for _, _, c in batch],
                             size, config.inference, report, "validation", start // size + 1)
        for i, (row, index, chunk) in enumerate(batch):
            report.add("encoded_units", dict(row=row, chunk_index=index, tokens=chunk.tokens,
                                             norm=float(np.linalg.norm(matrix[i])), status="passed"))
        matrices.append(matrix)
    return np.concatenate(matrices) if matrices else np.empty((0, encoder.spec.dimension), np.float32)


def benchmark(encoder, units, config, report):
    settings = config.inference
    # Identical actual inputs across candidates. Include the longest first and
    # a short block. No repeated padding examples or artificial stress lengths.
    ordered = sorted(units, key=lambda item: item[2].tokens)
    width = min(16, len(ordered) // 2)
    if not width:
        raise ValueError("Need both short and long inputs")
    workload = ordered[-width:][::-1] + ordered[:width]
    texts, lengths = [], []
    for order, (row, index, chunk) in enumerate(workload):
        texts.append(chunk.text)
        lengths.append(chunk.tokens)
        report.add("benchmark_inputs", dict(order=order, row=row, chunk_index=index, tokens=chunk.tokens))
    reference = None
    passed = {}
    stop = None
    for size in settings.batch_sizes:
        if stop or size > width:
            report.add("batch_results", dict(batch_size=size, status="skipped", reason=stop or "too few inputs"))
            continue
        durations = []
        try:
            for i in range(settings.warmups):
                measured(encoder, texts[:size], lengths[:size], size, settings, report, "warmup", i + 1)
            for i in range(settings.repeats):
                matrix, seconds = measured(encoder, texts, lengths, size, settings, report, "benchmark", i + 1)
                if reference is None:
                    reference = matrix
                else:
                    comparison = compare(reference, matrix, settings.repeat_atol, settings.repeat_rtol)
                    report.add("batch_consistency", dict(batch_size=size, iteration=i + 1, **comparison))
                    if comparison["status"] != "passed":
                        raise ValueError("Batch equivalence failed")
                durations.append(seconds)
            passed[size] = len(texts) / mean(durations)
            report.add("batch_results", dict(batch_size=size, status="passed", units_per_second=passed[size],
                                             mean_seconds=mean(durations)))
        except Exception as error:
            stop = str(error)
            report.add("batch_results", dict(batch_size=size, status="skipped" if isinstance(error, GuardStop)
                                             else "failed", reason=stop))
    if not passed:
        raise RuntimeError("No candidate cleared the memory and numerical checks")
    # Prefer a smaller measured batch within 5% of the fastest qualifying one.
    choice = min(s for s, rate in passed.items() if rate >= .95 * max(passed.values()))
    return {"provisional_batch": choice, "units_per_second": passed[choice],
            "cross_batch": "passed" if len(passed) > 1 else "unavailable", "stop": stop,
            "review": "required"}
