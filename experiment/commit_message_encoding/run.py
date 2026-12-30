"""Commit-message experiments. Phase 1 is the default. Use --phase 2.1 for the audit or 2.2 for targeted validation."""

import argparse
from pathlib import Path

from .config import ENCODERS, FULL_ROWS, INVESTIGATIONS, TOKENIZERS, AuditConfig, Config


def main(argv=None):
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--phase", choices=("1", "2.1", "2.2"), default="1")
    phase, remaining = selector.parse_known_args(argv)
    if phase.phase == "2.2":
        from .phase2.chunking_validation.runner import validation_main

        return validation_main(remaining, selector)
    if phase.phase == "2.1":
        return audit_main(remaining, selector)

    defaults = Config()
    parser = argparse.ArgumentParser(description=__doc__, parents=[selector], allow_abbrev=False)
    parser.add_argument("--encoder", action="append", choices=ENCODERS, help="repeat to select several")
    parser.add_argument("--investigation", action="append", choices=INVESTIGATIONS,
                        help="repeat to select several. embedding_validation requires benchmark")
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default=defaults.device)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=defaults.batch_sizes,
                        help="common comparison size first, then optional additional sizes")
    parser.add_argument("--warmups", type=int, default=defaults.warmups, help="warm-up batches per size")
    parser.add_argument("--repeats", type=int, default=defaults.repeats, help="full sample passes per size")
    parser.add_argument("--memory-interval", type=float, default=defaults.memory_interval, help="seconds")
    parser.add_argument("--output-dir", type=Path, default=defaults.output_dir, help="parent for unique runs")
    parser.add_argument("--dry-run", action="store_true", help="check settings and sample only, without models or writes")
    args = parser.parse_args(remaining)
    try:
        config = Config(
            encoders=tuple(args.encoder or ENCODERS),
            investigations=tuple(args.investigation or INVESTIGATIONS),
            device=args.device, batch_sizes=tuple(args.batch_sizes), warmups=args.warmups,
            repeats=args.repeats, memory_interval=args.memory_interval, output_dir=args.output_dir,
        )
        if args.dry_run:
            from .phase1.dataset import load_sample

            sample = load_sample(verify_sources=False)
            print(config)
            print(f"Dry run passed for {len(sample.texts)} rows. SHA-256 {sample.validation['sha256']}")
            print("Full-source verification and device checks deferred to execution.")
            return 0
        from .phase1.runner import run

        return run(config)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))


def audit_main(argv, selector):
    defaults = AuditConfig()
    parser = argparse.ArgumentParser(description="Phase 2.1 CPU tokenizer-only audit",
                                     parents=[selector], allow_abbrev=False)
    parser.add_argument("--dataset", type=Path, default=defaults.dataset)
    parser.add_argument("--output-dir", type=Path, default=defaults.output_dir)
    parser.add_argument("--tokenizer", action="append", choices=TOKENIZERS, help="repeat to select several")
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--longest", type=int, default=defaults.longest)
    parser.add_argument("--thresholds", type=int, nargs="+", default=defaults.thresholds)
    parser.add_argument("--phase1-dir", type=Path, default=defaults.phase1_dir)
    parser.add_argument("--dry-run", action="store_true", help="inspect metadata without tokenization or writes")
    args = parser.parse_args(argv)
    try:
        config = AuditConfig(dataset=args.dataset, output_dir=args.output_dir,
                             tokenizers=tuple(args.tokenizer or TOKENIZERS), batch_size=args.batch_size,
                             longest=args.longest, thresholds=tuple(args.thresholds), phase1_dir=args.phase1_dir)
        if args.dry_run:
            from .phase2.tokenizer_audit.dataset import inspect_dataset

            inspect_dataset(config.dataset)
            print(config)
            print(f"Metadata check passed. Expected {FULL_ROWS:,} rows × {len(config.tokenizers)} "
                  f"pipelines = {FULL_ROWS * len(config.tokenizers):,} records.")
            print(f"Output {config.output_dir}/<run_id>/reports/token_lengths.parquet")
            return 0
        from .phase2.tokenizer_audit.runner import run

        return run(config)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
