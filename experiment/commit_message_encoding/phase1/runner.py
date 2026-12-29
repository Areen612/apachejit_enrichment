"""Coordinate the fixed sample, serial model residency and incremental reporting."""

from time import perf_counter
import warnings

from . import empty_message_audit, long_message_audit, tokenizer_audit
from .dataset import load_sample
from .encoder_registry import Encoder, families, release, synchronize
from .memory_monitor import MemoryMonitor
from .performance_benchmark import benchmark
from .reporting import Report


def load_family(encoder, config):
    monitor = MemoryMonitor(config.device, config.memory_interval)
    result = {"stage": "load", "status": "failed"}
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        try:
            with monitor:
                synchronize(config.device)
                start = perf_counter()
                encoder.load()
                synchronize(config.device)
                result.update(status="passed", seconds=perf_counter() - start)
        except Exception as error:
            result["error"] = f"{type(error).__name__}: {error}"
    result["warnings"] = " | ".join(str(w.message) for w in captured)
    return result, monitor.results()


def investigate(encoder, sample, config, report):
    lengths = None
    for name in ("tokenizer", "benchmark", "empty_messages", "long_messages"):
        if name not in config.investigations:
            continue
        try:
            if name == "tokenizer":
                lengths = tokenizer_audit.audit(encoder, sample)
                report.add("tokenizer_statistics", {"status": "passed", **tokenizer_audit.statistics(lengths)})
                for row in lengths:
                    report.add("token_lengths", row)
            elif name == "empty_messages":
                for result in empty_message_audit.audit(encoder, sample, config):
                    report.add("empty_message_results", result)
            elif name == "long_messages":
                for result in long_message_audit.audit(encoder, sample, config, lengths):
                    report.add("long_message_results", result)
            else:
                benchmark(encoder, sample, config, report)
        except Exception as error:
            report.add("investigation_errors", {"investigation": name, "status": "failed",
                                                "error": f"{type(error).__name__}: {error}"})
        report.flush()


def run(config):
    sample = load_sample()
    report = Report(config, sample)
    print(f"Phase 1 output directory {report.path}", flush=True)
    for group in families(config.encoders):
        encoder = Encoder(group[0], config.device)
        try:
            load, memory = load_family(encoder, config)
            for spec in group:
                print(f"Processing {spec.identifier}", flush=True)
                report.start(spec.identifier)
                fields = {**load, "shared_load": spec.family == "jina",
                          "load_id": spec.family, "adapter": spec.adapter}
                report.add("performance_results", fields)
                report.add("memory_results", {**fields, **memory})
                if load["status"] == "failed":
                    for name in config.investigations:
                        report.add("skipped_checks", {"investigation": name, "status": "skipped",
                                                      "reason": "model load failed"})
                else:
                    try:
                        encoder.activate(spec)
                        report.metadata["models"][spec.identifier] = encoder.metadata()
                        investigate(encoder, sample, config, report)
                        if spec.adapter and spec != group[-1]:
                            # Release cached allocations from the first adapter before the next benchmark.
                            release(config.device)
                    except Exception as error:
                        report.add("configuration_errors", {"status": "failed",
                                   "error": f"{type(error).__name__}: {error}"})
                report.finish()
        finally:
            try:
                encoder.close()
            except Exception as error:
                report.add("cleanup_errors", {"status": "failed", "error": f"{type(error).__name__}: {error}"})
                report.finish()
    return int(any(row["status"] == "failed" for row in report.comparison.values()))
