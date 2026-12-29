"""Incremental, run-scoped Phase 1 artifacts."""

import json
import platform
import subprocess
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq

from ..config import FULL_ROWS, INVESTIGATIONS, ROOT


def command(*args):
    try:
        return subprocess.check_output(args, cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment():
    packages = {}
    for name in ("torch", "transformers", "sentence-transformers", "numpy", "pandas", "pyarrow",
                 "psutil", "peft", "tokenizers", "huggingface-hub", "sentencepiece", "scikit-learn"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    hardware = platform.processor()
    if platform.system() == "Darwin":
        hardware = command("sysctl", "-n", "machdep.cpu.brand_string") or hardware
    return {
        "platform": platform.platform(), "machine": platform.machine(), "processor": hardware,
        "python": platform.python_version(), "system_memory_bytes": psutil.virtual_memory().total,
        "packages": packages, "git_commit": command("git", "rev-parse", "HEAD"),
        "git_status": command("git", "status", "--porcelain", "--untracked-files=all"),
    }


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")


class Report:
    def __init__(self, config, sample):
        self.config = config
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.path = config.output_dir / f"{stamp}-{uuid4().hex[:8]}"
        self.path.mkdir(parents=True)
        (self.path / "reports").mkdir()
        (self.path / "embeddings").mkdir()
        self.metadata = {
            "run_id": self.path.name, "settings": asdict(config), "environment": environment(),
            "sample_sha256": sample.validation["sha256"], "estimate_rows": FULL_ROWS, "models": {},
        }
        self.rows = defaultdict(list)
        self.comparison = {}
        self.source_checks = sample.validation.get("source_checks", {})
        self.current = None
        self.dirty = set()
        write_json(self.path / "dataset_validation.json", sample.validation)
        write_json(self.path / "experiment_config.json", self.metadata)
        key_path = self.path / "embeddings/sample_keys.parquet"
        pq.write_table(sample.keys, key_path)
        self.keys = pq.read_table(key_path)
        if not self.keys.equals(sample.keys):
            raise ValueError("Saved keys or labels differ from the sample")

    def start(self, name):
        self.current = name
        self.comparison[name] = {"encoder": name, "status": "running", "feasibility": "undetermined"}

    def add(self, table, row):
        self.rows[table].append({"encoder": self.current, **row})
        self.dirty.add(table)

    def save_embedding(self, matrix, size):
        path = self.path / "embeddings" / f"{self.current}.npy"
        temporary = path.with_suffix(".tmp")
        with temporary.open("xb") as stream:
            np.save(stream, matrix, allow_pickle=False)
        saved = np.load(temporary, allow_pickle=False)
        if saved.dtype != matrix.dtype or not np.array_equal(saved, matrix):
            raise ValueError("Saved embedding values differ from the validated matrix")
        temporary.replace(path)
        self.comparison[self.current].update(embedding=str(path.relative_to(self.path)), saved_batch_size=size)

    def flush(self):
        """Replace each table atomically within this run, retaining earlier configurations."""
        for name in sorted(self.dirty):
            frame = pd.DataFrame(self.rows[name])
            extension = "parquet" if name == "token_lengths" else "csv"
            path = self.path / "reports" / f"{name}.{extension}"
            temporary = path.with_suffix(".tmp")
            if extension == "parquet":
                frame.to_parquet(temporary, index=False)
            else:
                frame.to_csv(temporary, index=False)
            temporary.replace(path)
        self.dirty.clear()
        for path, data in (
            (self.path / "experiment_config.json", self.metadata),
            (self.path / "encoder_comparison.json", list(self.comparison.values())),
        ):
            temporary = path.with_suffix(".tmp")
            write_json(temporary, data)
            temporary.replace(path)
        temporary = self.path / "encoder_comparison.tmp"
        pd.DataFrame(self.comparison.values()).to_csv(temporary, index=False)
        temporary.replace(self.path / "encoder_comparison.csv")

    def finish(self):
        name = self.current
        summary = self.comparison[name]
        rows = {key: [row for row in values if row["encoder"] == name]
                for key, values in self.rows.items()}
        failed = [key for key, values in rows.items() if any(r.get("status") == "failed" for r in values)]
        skipped = [key for key, values in rows.items() if key != "skipped_checks"
                   and any(r.get("status") == "skipped" for r in values)]
        skipped.extend(row["investigation"] for row in rows.get("skipped_checks", []))
        for row in rows.get("memory_results", []):
            metrics = ["sampled_peak_rss_bytes", "sampled_min_available_bytes"]
            if self.config.device == "mps":
                metrics.extend(["sampled_peak_mps_current_bytes", "sampled_peak_mps_driver_bytes"])
            if any(row[metric] is None for metric in metrics):
                skipped.append("unavailable memory counters")
                break
        summary.update(status="failed" if failed else "passed", failed_checks=", ".join(failed),
                       skipped_checks=", ".join(skipped))
        for row in rows.get("tokenizer_statistics", []):
            summary.update(messages_exceeding=row["messages_exceeding"], max_tokens=row["max"])
        for row in rows.get("performance_results", []):
            if row["stage"] == "load":
                summary.update(load_seconds=row.get("seconds"), shared_load=row["shared_load"])
            if row["stage"] == "summary" and row["batch_size"] == self.config.batch_sizes[0]:
                summary.update(common_batch_size=row["batch_size"])
                if row["status"] == "passed":
                    for key in ("mean_seconds", "std_seconds", "commits_per_second",
                                "estimated_full_seconds", "estimated_full_float32_bytes"):
                        summary[key] = row[key]
        common = [row for row in rows.get("memory_results", [])
                  if row["stage"] == "encoding" and row["batch_size"] == self.config.batch_sizes[0]]
        for metric in ("rss", "mps_current", "mps_driver"):
            field = f"sampled_peak_{metric}_bytes"
            peaks = [row[field] for row in common if row[field] is not None]
            summary[f"sampled_peak_encoding_{metric}_bytes"] = max(peaks, default=None)
        for row in rows.get("embedding_validation", []):
            if row["batch_size"] == summary.get("saved_batch_size") and row["iteration"] == 1:
                summary.update(dimension=self.metadata["models"][name]["dimension"],
                               zero_vectors=row["zero_vectors"], empty_zero_vectors=row["empty_zero_vectors"])
        if "embedding" in summary:
            complete = set(self.config.investigations) == set(INVESTIGATIONS)
            sources_verified = all(check["status"] == "passed" for check in self.source_checks.values())
            summary["feasibility"] = ("feasible" if complete and sources_verified and not failed and not skipped
                                      else "conditionally feasible")
        elif ("benchmark" in self.config.investigations or "configuration_errors" in failed
              or "performance_results" in failed):
            summary["feasibility"] = "infeasible under tested settings"
        self.flush()
        self.markdown()

    def markdown(self):
        lines = [
            "# Phase 1 engineering feasibility", "", f"Run {self.path.name} on {self.config.device}.",
            "The workload is the fixed sample of 150 commits. Encoding times include tokenization, "
            "inference, CPU transfer and normalization. Loading and warm-up are separate. "
            "Both Jina adapters share one load and its memory footprint. The first batch size is the "
            "common comparison setting. Additional sizes have separate results.", "",
            "| Configuration | Checks | Feasibility | Common batch | Mean seconds | Commits/s | Estimated full seconds |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for row in self.comparison.values():
            values = [row.get(key, "—") for key in ("encoder", "status", "feasibility", "common_batch_size",
                                                     "mean_seconds", "commits_per_second", "estimated_full_seconds")]
            lines.append("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in values) + " |")
        lines.extend(["", "## Checks", ""])
        for name, check in self.source_checks.items():
            lines.append(f"- {name} source check {check['status']}. {check.get('reason', '')}".rstrip())
        for row in self.comparison.values():
            lines.append(f"- {row['encoder']} failed checks {row.get('failed_checks') or 'none'}. "
                         f"Skipped checks {row.get('skipped_checks') or 'none'}.")
        excluded = set(INVESTIGATIONS) - set(self.config.investigations)
        if excluded:
            lines.append(f"- Outside the requested scope {', '.join(sorted(excluded))}.")
        lines.extend([
            "", "See dataset_validation.json for source coverage and reports/ for individual outcomes. "
            "Missing measurements appear as blank fields. Model and tokenizer revisions are recorded "
            "when exposed by the loaded objects.", "",
            "## Interpretation limits", "",
            f"- Estimated seconds scale the sample mean linearly to {FULL_ROWS:,} rows. Storage estimates "
            "cover dense float32 values only. Token exposure describes the sample.",
            "- RSS measures resident process memory. Available memory is a system estimate. MPS current "
            "allocation measures tensor memory and driver allocation includes cached memory. These counters "
            "overlap. Keep them separate. Sampled peaks can miss brief allocations.",
            "- Empty-message handling and truncation versus chunking remain open pending full token coverage. "
            "CommitBART uses experimental message-only pooling. License and revision verification remain open.",
            "- Feasibility applies to the tested settings. Predictive evaluation and encoder selection remain pending.",
        ])
        (self.path / "experiment_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
