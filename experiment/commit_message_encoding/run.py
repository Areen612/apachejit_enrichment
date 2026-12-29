"""Command line entry point for Phase 1."""

import argparse
from pathlib import Path

from .config import ENCODERS, INVESTIGATIONS, Config


def main(argv=None):
    defaults = Config()
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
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
    args = parser.parse_args(argv)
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


if __name__ == "__main__":
    raise SystemExit(main())
