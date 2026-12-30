"""Run one CPU tokenizer at a time, preserving completed measurements on failure."""

from time import perf_counter

from ...phase1.reporting import write_json
from . import consistency, coverage_analysis, dataset, token_lengths, tokenizer_registry
from .reporting import Report


def audit_pipeline(config, data, specs, report):
    family = specs[0].family
    info = {"tokenizer": family, "status": "failed", "rows": 0}
    report.summary["pipelines"][family] = info
    start = perf_counter()
    print(f"Loading {family} tokenizer", flush=True)
    try:
        pipeline = tokenizer_registry.load_pipeline(specs)
        metadata = report.metadata["pipelines"][family] = pipeline.metadata()

        def progress(done, total):
            if done == total or done // 10000 != (done - config.batch_size) // 10000:
                print(f"{family} {done:,}/{total:,}", flush=True)

        frame = token_lengths.measure(pipeline, data, config.batch_size, progress)
        if not frame[data.rows.columns].equals(data.rows):
            raise ValueError("Measurement order or source identities changed")
        tables = coverage_analysis.analyze(frame, config)
        report.add(frame, tables)
        info.update(tables["sequence_limit_exposure"].iloc[0].to_dict())
        info["rows"] = len(frame)
        try:
            reference = consistency.compare_reference(frame, metadata, config.phase1_dir)
        except (ValueError, KeyError, OSError, TypeError) as error:
            reference = {"status": "failed", "discrepancies": [f"{type(error).__name__}: {error}"]}
        report.consistency[family] = reference
        info["phase1_status"] = reference["status"]
        info["status"] = "failed" if reference["status"] == "failed" else "complete"
        if info["status"] != "failed" and not frame.content_capacity.notna().any():
            info.update(status="partial", error="Fixed framing capacity could not be verified")
    except Exception as error:
        info.update(error=f"{type(error).__name__}: {error}")
        report.consistency.setdefault(family, {"status": "skipped", "reason": "Pipeline failed"})
        info.setdefault("phase1_status", "skipped")
        print(f"{family} failed. {info['error']}", flush=True)
    finally:
        info["elapsed_seconds"] = perf_counter() - start
        report.save_status()


def run(config):
    start = perf_counter()
    report = Report(config)
    print(f"Phase 2.1 output directory {report.path}", flush=True)
    try:
        data = dataset.load_dataset(config.dataset)
    except (ValueError, OSError, TypeError) as error:
        validation = {"status": "failed", "path": str(config.dataset), "error": f"{type(error).__name__}: {error}"}
        report.summary["dataset"] = validation
        write_json(report.path / "dataset_validation.json", validation)
        report.finish(perf_counter() - start)
        print(validation["error"], flush=True)
        return 1

    validation = data.validation
    report.summary["expected_records"] = len(data.rows) * len(config.tokenizers)
    report.metadata["dataset_sha256"] = validation["sha256"]
    report.summary["dataset"] = {
        "status": validation["status"], "observed_empty": validation["messages"]["commit_message_clean"]["empty"],
        "historical_empty": validation["historical_empty"], "deviations": validation["deviations"],
    }
    write_json(report.path / "dataset_validation.json", validation)
    report.save_status()
    try:
        for specs in tokenizer_registry.selected_pipelines(config.tokenizers):
            audit_pipeline(config, data, specs, report)
    finally:
        report.finish(perf_counter() - start)
    return int(report.summary["status"] != "complete")
