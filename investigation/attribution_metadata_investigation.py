"""Read-only audit of attribution-like expressions in ApacheJIT messages.

This is an investigation tool, not a cleaning stage. It reports every
occurrence of selected attribution-like expressions and includes the original
message beside the output of the production cleaner for manual comparison.

Run from the project root:
    uv run python investigation/attribution_metadata_investigation.py

Reads:
    inputs/apachejit_total_enriched.csv

Writes:
    outputs/investigation/attribution_metadata_investigation.csv
    outputs/investigation/attribution_metadata_investigation.txt

The input dataset and production cleaner outputs are never modified.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from experiment.preprocess_commit_messages import clean_commit_message


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "inputs" / "apachejit_total_enriched.csv"
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "outputs"
    / "investigation"
    / "attribution_metadata_investigation.csv"
)
DEFAULT_SUMMARY = (
    PROJECT_ROOT
    / "outputs"
    / "investigation"
    / "attribution_metadata_investigation.txt"
)

REPORT_COLUMNS = [
    "commit_id",
    "project",
    "commit_message",
    "commit_message_clean",
    "matched_expression",
    "matched_line",
    "line_number",
    "classification",
]

INVESTIGATION_PATTERNS = [
    ("patch by", re.compile(r"\bpatch\s+by\b", re.IGNORECASE)),
    ("reviewed by", re.compile(r"\breviewed\s+by\b", re.IGNORECASE)),
    ("reviewed-by", re.compile(r"\breviewed-by\b", re.IGNORECASE)),
    ("contributed by", re.compile(r"\bcontributed\s+by\b", re.IGNORECASE)),
]

CODE_OR_URL_MARKER = re.compile(
    r"(?:`|https?://|www\.|\b(?:class|method|function|stack trace)\b|"
    r"[{}=])",
    re.IGNORECASE,
)


def classify_match(line: str, expression: str) -> str:
    """Assign a conservative category using only visible line structure.

    A line beginning with the investigated expression is marked as a possible
    attribution. Lines with explicit code/URL markers are marked as technical
    prose. Everything else remains ambiguous; no semantic certainty is claimed.
    """

    stripped = line.strip()
    if re.match(rf"^{re.escape(expression)}\b", stripped, re.IGNORECASE):
        return "possible_attribution"

    if CODE_OR_URL_MARKER.search(line):
        return "technical_prose"

    return "ambiguous"


def one_line(value: str, limit: int = 300) -> str:
    """Make a message suitable for a compact text report example."""

    compact = re.sub(r"\s+", " ", str(value)).strip()
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def build_report(input_path: Path) -> pd.DataFrame:
    """Build the report in memory without modifying the source dataset."""

    df = pd.read_csv(
        input_path,
        usecols=["commit_id", "project", "commit_message"],
        dtype={
            "commit_id": "string",
            "project": "string",
            "commit_message": "string",
        },
        keep_default_na=False,
        low_memory=False,
    )

    records = []

    for row in df.itertuples(index=False):
        original = str(row.commit_message)
        matches = []

        for line_number, line in enumerate(original.splitlines(), start=1):
            for expression, pattern in INVESTIGATION_PATTERNS:
                if pattern.search(line):
                    matches.extend(
                        (expression, line, line_number)
                        for match in pattern.finditer(line)
                    )

        if not matches:
            continue

        cleaned = clean_commit_message(original)

        for expression, matched_line, line_number in matches:
            records.append(
                {
                    "commit_id": row.commit_id,
                    "project": row.project,
                    "commit_message": original,
                    "commit_message_clean": cleaned,
                    "matched_expression": expression,
                    "matched_line": matched_line,
                    "line_number": line_number,
                    "classification": classify_match(matched_line, expression),
                }
            )

    return pd.DataFrame(records, columns=REPORT_COLUMNS)


def write_summary(report: pd.DataFrame, output_path: Path) -> None:
    """Write a concise, reproducible summary beside the CSV report."""

    unique_rows = report[["commit_id", "project"]].drop_duplicates()
    expression_counts = report["matched_expression"].value_counts()
    classification_counts = report["classification"].value_counts()

    lines = [
        "ATTRIBUTION METADATA INVESTIGATION",
        "=" * 65,
        "",
        f"Total matching rows: {len(unique_rows)}",
        f"Total expression occurrences: {len(report)}",
        f"Unique projects represented: {unique_rows['project'].nunique()}",
        "",
        "Frequency by matched expression:",
    ]

    if expression_counts.empty:
        lines.append("(none)")
    else:
        lines.extend(
            f"  {expression}: {count}"
            for expression, count in expression_counts.items()
        )

    lines.extend(["", "Frequency by provisional classification:"])
    if classification_counts.empty:
        lines.append("(none)")
    else:
        lines.extend(
            f"  {classification}: {count}"
            for classification, count in classification_counts.items()
        )

    lines.extend(["", "Representative examples:"])
    if report.empty:
        lines.append("(none)")
    else:
        for expression in expression_counts.index:
            lines.extend(["", f"[{expression}]"])
            examples = report[
                report["matched_expression"] == expression
            ].drop_duplicates(subset=["commit_id", "matched_line"]).head(3)

            for row in examples.itertuples(index=False):
                lines.extend(
                    [
                        f"  commit_id: {row.commit_id}",
                        f"  project: {row.project}",
                        f"  classification: {row.classification}",
                        f"  matched_line: {one_line(row.matched_line)}",
                        f"  original: {one_line(row.commit_message)}",
                        f"  cleaned: {one_line(row.commit_message_clean)}",
                    ]
                )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit attribution-like expressions without changing data"
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()

    required = {"commit_id", "project", "commit_message"}
    header = pd.read_csv(args.input, nrows=0)
    missing = required - set(header.columns)
    if missing:
        raise ValueError(
            f"Missing required columns in {args.input}: {sorted(missing)}"
        )

    report = build_report(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.output, index=False, encoding="utf-8")
    write_summary(report, args.summary)

    print(f"Total matching rows: {report[['commit_id', 'project']].drop_duplicates().shape[0]}")
    print(f"Total expression occurrences: {len(report)}")
    print(f"CSV report: {args.output}")
    print(f"Text summary: {args.summary}")


if __name__ == "__main__":
    main()
