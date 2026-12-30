"""Run one Phase 2.2 stage, isolating model families and preserving partial evidence."""

import argparse
import json
from pathlib import Path

from ...config import ENCODERS, Config, ValidationConfig
from .dataset import load_target


def validation_main(argv, selector):
    defaults = ValidationConfig()
    settings = defaults.inference
    parser = argparse.ArgumentParser(description=__doc__, parents=[selector], allow_abbrev=False)
    parser.add_argument("--stage", choices=("compare", "validate", "benchmark", "readiness"), default="compare",
                        help="compare is tokenizer-only. Only validate and benchmark load cached weights")
    parser.add_argument("--hierarchy", choices=("default", "custom"),
                        help="omit to compare both. Explicit researcher selection required after comparison")
    parser.add_argument("--evidence", nargs=3, type=Path, metavar=("COMPARE", "VALIDATE", "BENCHMARK"),
                        help="prior run directories for readiness only")
    parser.add_argument("--encoder", action="append", choices=ENCODERS)
    parser.add_argument("--phase1-dir", type=Path, default=defaults.phase1_dir)
    parser.add_argument("--phase2-audit-dir", type=Path, default=defaults.audit_dir)
    parser.add_argument("--dataset", type=Path, default=defaults.dataset)
    parser.add_argument("--output-dir", type=Path, default=defaults.output_dir)
    parser.add_argument("--device", choices=("mps", "cpu"), default=settings.device)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=settings.batch_sizes)
    parser.add_argument("--validation-batch", type=int, default=defaults.validation_batch)
    parser.add_argument("--warmups", type=int, default=settings.warmups)
    parser.add_argument("--repeats", type=int, default=settings.repeats)
    parser.add_argument("--memory-interval", type=float, default=settings.memory_interval)
    parser.add_argument("--reserve-mib", type=int, default=settings.min_available_bytes // 2**20)
    parser.add_argument("--dry-run", action="store_true", help="validate inputs without tokenizers, weights or writes")
    args = parser.parse_args(argv)
    try:
        inference = Config(encoders=tuple(args.encoder or ENCODERS), device=args.device,
                           batch_sizes=tuple(args.batch_sizes), warmups=args.warmups, repeats=args.repeats,
                           memory_interval=args.memory_interval, min_available_bytes=args.reserve_mib * 2**20)
        config = ValidationConfig(stage=args.stage, hierarchy=args.hierarchy, dataset=args.dataset,
                                  phase1_dir=args.phase1_dir, audit_dir=args.phase2_audit_dir,
                                  output_dir=args.output_dir, inference=inference,
                                  validation_batch=args.validation_batch, evidence=tuple(args.evidence or ()))
        target = load_target(config)
        if args.dry_run:
            from .provenance import assess, cached_evidence

            if config.stage == "readiness":
                assess(config, target)
            print("Dry run passed. No tokenization, inference or writes.")
            print(json.dumps(target.sample.validation, indent=2))
            for family, pipeline in target.pipelines.items():
                if set(pipeline["configurations"]) & set(inference.encoders):
                    print(family, cached_evidence(family, pipeline))
            for name in ("sample_keys.parquet", *(f"{n}.npy" for n in inference.encoders)):
                path = config.phase1_dir / "embeddings" / name
                if not path.is_file():
                    print(f"Historical regression unavailable for {path}")
            if not target.history:
                print("Historical Phase 1 metadata unavailable")
            return 0
        return run(config, target)
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as error:
        parser.error(str(error))


def validate_encoder(encoder, target, plans, units, metadata, config, report):
    import numpy as np

    from .encoding_pipeline import assemble, validate_final
    from .production_readiness import encode_units
    from .regression import regression

    spec = encoder.spec
    vectors = encode_units(encoder, units, config, report)
    matrix = assemble(plans, units, vectors, target.sample.texts, spec.dimension,
                      config.inference.norm_atol, report)
    checks = validate_final(matrix, target.sample, report.keys, spec, plans, config)
    report.add("embedding_validation", checks)
    if checks["status"] != "passed":
        raise ValueError("Final embedding validation failed")
    folder = report.path / "embeddings"
    folder.mkdir(exist_ok=True)
    np.save(folder / f"{spec.identifier}.npy", matrix, allow_pickle=False)
    return dict(embeddings=checks["status"], **regression(
        encoder, target, plans, matrix, metadata, config, report))


def inference_stage(group, pipeline, plans, target, config, report):
    from ...phase1.encoder_registry import Encoder, release
    from ...phase1.runner import load_family
    from .encoding_pipeline import verified_units
    from .production_readiness import benchmark, guard
    from .provenance import model_metadata

    settings = config.inference
    encoder = Encoder(group[0], settings.device, revision=pipeline.revision)
    try:
        guard(settings, 0, 0, report, "load")
        load, memory = load_family(encoder, settings)
        report.add("performance_results", load)
        report.add("memory_results", {**load, **memory})
        if load["status"] != "passed":
            raise RuntimeError(load["error"])
        for spec in group:
            report.current = spec.identifier
            encoder.activate(spec)
            metadata = model_metadata(encoder, pipeline)
            report.metadata["models"][spec.identifier] = metadata
            units = verified_units(encoder, plans, pipeline)
            if config.stage == "validate":
                outcome = validate_encoder(encoder, target, plans, units, metadata, config, report)
            else:
                outcome = benchmark(encoder, units, config, report)
            report.summary["completed"][spec.identifier] = outcome
            if outcome.get("historical") in ("incomparable", "unavailable"):
                report.summary["outstanding"].append(f"{spec.identifier} historical regression {outcome['historical']}")
            if outcome.get("cross_batch") == "unavailable":
                report.summary["outstanding"].append(f"{spec.identifier} cross-batch consistency unavailable")
            report.flush()
            if spec != group[-1]:
                release(settings.device)
    finally:
        encoder.close()


def partition_digest(plans):
    """Source hash plus these ordered routes and offsets uniquely specify all texts."""
    from hashlib import sha256

    records = [(p.route, p.tokens, [(c.start, c.end, c.tokens, c.usable) for c in p.chunks]) for p in plans]
    return sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()


def process_family(group, config, target, report):
    from ..tokenizer_audit.tokenizer_registry import load_pipeline, selected_pipelines
    from .chunking import HIERARCHIES
    from .provenance import cached_evidence
    from .separator_comparison import prepare

    family = group[0].family
    pipeline = load_pipeline(selected_pipelines([family])[0],
                             expected_revision=target.pipelines[family]["revision"])
    metadata = json.loads(json.dumps(pipeline.metadata()))
    if metadata != target.pipelines[family]:
        raise ValueError("Tokenizer metadata differs from the completed audit")
    report.metadata["tokenizers"][family] = metadata
    report.metadata.setdefault("cache", {})[family] = cached_evidence(family, metadata)
    choices = (config.hierarchy,) if config.hierarchy else HIERARCHIES
    for choice in choices:
        plans = prepare(target, pipeline, choice, report)
        report.metadata["partitions"].setdefault(family, {})[choice] = partition_digest(plans)
        report.flush()
        if config.stage == "compare":
            report.summary["completed"].setdefault(family, []).append(choice)
        else:
            inference_stage(group, pipeline, plans, target, config, report)


def run(config, target):
    from .reporting import Report

    report = Report(config, target)
    print(f"Phase 2.2 {config.stage} output {report.path}", flush=True)
    if config.stage == "readiness":
        from .provenance import assess

        try:
            outcomes, pending = assess(config, target)
            report.summary.update(completed=outcomes, outstanding=pending)
        except Exception as error:
            report.summary["errors"].append(str(error))
    else:
        from ...phase1.encoder_registry import families

        for group in families(config.inference.encoders):
            report.current = group[0].family
            print(f"Processing {report.current}", flush=True)
            try:
                process_family(group, config, target, report)
            except Exception as error:
                for spec in group:
                    if spec.identifier not in report.summary["completed"]:
                        report.summary["outstanding"].append(f"{spec.identifier} incomplete after family failure")
                message = f"{report.current} {type(error).__name__}: {error}"
                report.summary["errors"].append(message)
                print(message, flush=True)
            report.flush()
    failed = bool(report.summary["errors"])
    report.summary["status"] = "failed" if failed else "complete"
    report.flush()
    return int(failed)
