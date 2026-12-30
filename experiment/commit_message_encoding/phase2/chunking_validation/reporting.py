"""Incremental evidence stored in a fresh directory for every stage."""

from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from uuid import uuid4

import pandas as pd
import pyarrow.parquet as pq

from ...config import ROOT
from ...phase1.reporting import environment, write_json
from .aggregation import MIN_MEAN_NORM
from .chunking import HIERARCHIES


class Report:
    def __init__(self, config, target):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.path = config.output_dir / f"{stamp}-{uuid4().hex[:8]}"
        self.folder = self.path / "reports"
        self.folder.mkdir(parents=True)
        self.current = None
        self.rows = defaultdict(list)
        self.dirty = set()
        self.environment = environment()
        self.environment["device"] = config.inference.device if config.stage in ("validate", "benchmark") else "cpu"
        self.environment["packages"]["langchain-text-splitters"] = version("langchain-text-splitters")
        self.environment["lock_sha256"] = sha256((ROOT / "uv.lock").read_bytes()).hexdigest()
        self.metadata = {"models": {}, "tokenizers": {}, "partitions": {}, "environment": self.environment}
        settings = asdict(config)
        settings["inference"] = {k: v for k, v in settings["inference"].items()
                                 if k not in ("output_dir", "investigations", "max_probe_tokens")}
        self.summary = {
            "stage": config.stage, "hierarchy": config.hierarchy, "run_id": self.path.name,
            "status": "running", "completed": {}, "errors": [], "outstanding": [], "phase2_3": "pending researcher review",
            "source": target.sample.validation["sha256"], "audit": target.sample.validation["audit_run"],
        }
        write_json(self.path / "experiment_config.json", dict(
            settings=settings, environment=self.environment, separators=HIERARCHIES,
            keep_separator="end", strip_whitespace=False, overlap=0, min_mean_norm=MIN_MEAN_NORM))
        write_json(self.folder / "dataset_validation.json", target.sample.validation)
        path = self.folder / "validation_keys.parquet"
        pq.write_table(target.sample.keys, path)
        self.keys = pq.read_table(path)
        if not self.keys.equals(target.sample.keys):
            raise ValueError("Saved target keys differ from source")
        self.flush()

    def add(self, table, row):
        self.rows[table].append({"encoder": self.current, **row})
        self.dirty.add(table)

    def flush(self):
        for table in self.dirty:
            frame = pd.DataFrame(self.rows[table])
            if table == "chunk_details":
                frame.to_parquet(self.folder / "chunk_details.parquet", index=False)
                # Complete chunks from the first and largest partitions per family/hierarchy.
                examples = []
                for _, group in frame.groupby(["tokenizer", "hierarchy"]):
                    ids = [group.source_row.iloc[0], group.source_row.value_counts().idxmax()]
                    examples.append(group[group.source_row.isin(ids)])
                pd.concat(examples).to_parquet(self.folder / "inspection_examples.parquet", index=False)
            else:
                frame.to_csv(self.folder / f"{table}.csv", index=False)
        self.dirty.clear()
        write_json(self.folder / "reproducibility_metadata.json", self.metadata)
        write_json(self.path / "validation_summary.json", self.summary)
        lines = [
            f"# Phase 2.2 {self.summary['stage']} — {self.summary['status']}", "",
            "Only listed checks ran. Other stages remain unverified by this run.",
            "See validation_summary.json for outcomes and reports/ for supporting measurements.",
            "Theoretical counts assume ideal packing. Observed chunk counts include retained fragments "
            "with no usable tokens, excluded from inference. Offsets are half-open Python character indices.",
            "Boundary labels describe suffixes. Punctuation is a heuristic. Inspect complete examples "
            "before choosing a hierarchy. Counts and utilization cannot establish semantic quality.",
            "Timing covers production encoding with tokenization and CPU transfer. Memory counters overlap. "
            "Sampled peaks can miss allocations. RSS does not measure total unified memory.",
            "Batch recommendations are provisional and require review. No automatic Phase 2.3 approval.",
            "", "## Recorded outcomes", "",
        ]
        lines.extend(f"- **{name}** {value}" for name, value in self.summary["completed"].items())
        lines.extend(f"- {error}" for error in self.summary["errors"])
        lines.extend(f"- Pending {issue}" for issue in self.summary.get("outstanding", []))
        (self.path / "validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
