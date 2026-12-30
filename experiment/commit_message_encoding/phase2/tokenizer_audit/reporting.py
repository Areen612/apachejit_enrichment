"""Run-scoped reports for the tokenizer audit. Only scalar measurements are persisted."""

from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from uuid import uuid4

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ...config import FULL_ROWS
from ...phase1.reporting import environment, write_json
from .coverage_analysis import longest_union

METHOD = {
    "input": "commit_message_clean in original Parquet order, without padding or truncation",
    "counts": "Framing is tokenizer-inserted tokens plus the injected CommitBART marker. "
              "Content includes unknown IDs and literal reserved tokens from the message.",
    "pooling": "Counts apply to the untruncated sequence. CommitBART excludes all registered "
               "special IDs and every marker. Other pipelines use all attended positions.",
    "statistics": "Population standard deviation, linear percentiles, all valid rows including blanks. "
                  "Missing text has null measurements. Undefined ratios are unavailable.",
    "exposure": "Excess is max(total input tokens minus configured limit, 0). Message percentages "
                "use valid messages in each group. Token percentages use total input tokens in that group.",
    "chunks": "Lower bound with fixed framing and unchanged token counts. Nonempty inputs contribute "
              "max(1, ceil(content / capacity)). Blank inputs contribute zero and missing inputs are excluded.",
}


class Report:
    def __init__(self, config):
        stamp = datetime.now(timezone.utc)
        self.path = config.output_dir / f"{stamp:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
        self.reports = self.path / "reports"
        self.path.mkdir(parents=True)
        self.reports.mkdir()
        self.metadata = {"run_id": self.path.name, "started_utc": stamp.isoformat(),
                         "settings": asdict(config), "device": "cpu", "environment": environment(),
                         "method": METHOD, "pipelines": {}}
        self.summary = {"run_id": self.path.name, "status": "running",
                        "expected_records": FULL_ROWS * len(config.tokenizers), "records": 0, "pipelines": {}}
        self.consistency = {}
        self.tables = defaultdict(list)
        self.writer = None
        self.save_status()

    def save_status(self):
        write_json(self.path / "experiment_config.json", self.metadata)
        write_json(self.path / "audit_summary.json", self.summary)
        write_json(self.reports / "phase1_consistency.json", self.consistency)

    def add(self, frame, tables):
        """Write one ordered row group per tokenizer without retaining earlier full frames."""
        table = pa.Table.from_pandas(frame, preserve_index=False)
        if self.writer is None:
            self.writer = pq.ParquetWriter(self.reports / "token_lengths.parquet", table.schema,
                                           compression="zstd")
        self.writer.write_table(table)
        self.summary["records"] += len(frame)
        for name, data in tables.items():
            self.tables[name].append(data)

    def finish(self, elapsed):
        if self.writer is not None:
            self.writer.close()
        statuses = [entry["status"] for entry in self.summary["pipelines"].values()]
        if self.summary["records"] == self.summary["expected_records"] and all(s == "complete" for s in statuses):
            status = "complete"
        else:
            status = "partial" if self.summary["records"] else "failed"
        self.summary.update(status=status, elapsed_seconds=elapsed)
        for name, frames in self.tables.items():
            table = pd.concat(frames, ignore_index=True)
            if name == "empty_message_identities":
                table.to_parquet(self.reports / f"{name}.parquet", index=False)
            else:
                table.to_csv(self.reports / f"{name}.csv", index=False)
            if name == "longest_messages":
                longest_union(table).to_csv(self.reports / "longest_messages_union.csv", index=False)
        pd.DataFrame(self.summary["pipelines"].values()).to_csv(self.reports / "execution_statistics.csv", index=False)
        self.save_status()
        self.markdown()

    def markdown(self):
        lines = ["# Phase 2.1 tokenizer audit", "", f"Run {self.path.name}", "",
                 f"Status **{self.summary['status']}**. Primary records {self.summary['records']:,} "
                 f"of {self.summary['expected_records']:,}. Elapsed {self.summary['elapsed_seconds']:.2f} seconds.",
                 "", "## Dataset", ""]
        validation = self.summary["dataset"]
        if validation["status"] == "failed":
            lines.append(validation["error"])
        else:
            lines.append(f"Exactly empty cleaned messages {validation['observed_empty']}. "
                         f"Historical count {validation['historical_empty']}.")
            lines.extend(f"- {note}" for note in validation["deviations"])
        lines.extend(["", "## Tokenizer coverage", "",
                      "| Tokenizer | Status | Valid | Limit | Exceeding | Messages % | Excess tokens | Tokens % | Phase 1 |",
                      "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"])
        for name, info in self.summary["pipelines"].items():
            fields = [name, info["status"], *(info.get(key) for key in (
                "valid", "limit", "exceeding", "exceeding_percent", "excess_tokens", "excess_token_percent",
                "phase1_status"))]
            lines.append("| " + " | ".join("—" if value is None else f"{value:.5f}" if isinstance(value, float)
                                            else str(value) for value in fields) + " |")
        for name, info in self.summary["pipelines"].items():
            if "error" in info:
                lines.append(f"\n{name} error {info['error']}")
            for note in self.consistency.get(name, {}).get("discrepancies", []):
                lines.append(f"\n- {note}")
        lines.extend(["", "## Measurement conventions", ""])
        lines.extend(f"- {value}" for value in METHOD.values())
        lines.extend([
            "- Thresholds above the configured limit are descriptive only. Excess measures hypothetical exposure.",
            "- Chunk estimates describe encoding units. Separators, overlap and retokenization may increase them.",
            "- Project and label breakdowns are descriptive. Input handling, model and adapter revisions, "
            "and license verification remain open.",
            "- See reports/phase1_consistency.json for reference coverage. Matching lengths alone cannot "
            "establish identity of every token ID.",
        ])
        (self.path / "audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
