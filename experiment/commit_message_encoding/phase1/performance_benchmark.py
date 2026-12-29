"""Measure end-to-end production encoding, including tokenization and CPU transfer."""

from statistics import mean, pstdev
from time import perf_counter

from ..config import FULL_ROWS
from .embedding_validation import compare, validate
from .encoder_registry import release, synchronize
from .memory_monitor import MemoryMonitor


def summarize(seconds, rows, dimension):
    average = mean(seconds)
    return {
        "completed_repeats": len(seconds), "mean_seconds": average,
        "std_seconds": pstdev(seconds), "min_seconds": min(seconds), "max_seconds": max(seconds),
        "commits_per_second": rows / average,
        "estimated_full_seconds": average * FULL_ROWS / rows,
        "estimated_full_float32_bytes": FULL_ROWS * dimension * 4,
    }


def timed_encode(encoder, texts, size, config, report, stage, iteration):
    fields = {"stage": stage, "batch_size": size, "iteration": iteration, "rows": len(texts)}
    monitor = MemoryMonitor(encoder.device, config.memory_interval)
    try:
        with monitor:
            synchronize(encoder.device)
            start = perf_counter()
            matrix = encoder.encode(texts, size)
            synchronize(encoder.device)
            elapsed = perf_counter() - start
        fields.update(status="passed", seconds=elapsed, commits_per_second=len(texts) / elapsed)
        return matrix, elapsed
    except Exception as error:
        fields.update(status="failed", error=f"{type(error).__name__}: {error}")
        return None, None
    finally:
        report.add("performance_results", fields)
        report.add("memory_results", {**fields, **monitor.results()})


def benchmark_size(encoder, sample, config, report, size):
    """Return a validated first pass only after all requested repetitions succeed."""
    for iteration in range(1, config.warmups + 1):
        _, seconds = timed_encode(encoder, sample.texts[:size], size, config, report, "warmup", iteration)
        if seconds is None:
            report.add("embedding_validation", {"batch_size": size, "iteration": None, "status": "skipped",
                                                "reason": "warmup failed"})
            return None

    reference = None
    durations = []
    for iteration in range(1, config.repeats + 1):
        matrix, seconds = timed_encode(encoder, sample.texts, size, config, report, "encoding", iteration)
        if seconds is None:
            report.add("embedding_validation", {"batch_size": size, "iteration": iteration,
                                                "status": "skipped", "reason": "encoding failed"})
            return None
        fields = {"batch_size": size, "iteration": iteration}
        validation = validate(matrix, sample, report.keys, encoder.spec.dimension, config.norm_atol)
        report.add("embedding_validation", {**fields, **validation})
        if validation["status"] != "passed":
            return None
        if reference is None:
            reference = matrix
        else:
            comparison = compare(reference, matrix, config.repeat_atol, config.repeat_rtol)
            report.add("reproducibility_results", {**fields, **comparison})
            if comparison["status"] != "passed":
                return None
        durations.append(seconds)

    if config.repeats == 1:
        report.add("reproducibility_results", {"batch_size": size, "status": "skipped",
                                               "reason": "only one repeat requested"})
    summary = summarize(durations, len(sample.texts), encoder.spec.dimension)
    report.add("performance_results", {"stage": "summary", "batch_size": size, "status": "passed", **summary})
    return reference


def benchmark(encoder, sample, config, report):
    saved = False
    for size in config.batch_sizes:
        matrix = benchmark_size(encoder, sample, config, report, size)
        if matrix is None:
            report.add("performance_results", {"stage": "summary", "batch_size": size, "status": "failed"})
            release(encoder.device)
        elif not saved:
            report.save_embedding(matrix, size)
            saved = True
        del matrix
        report.flush()
