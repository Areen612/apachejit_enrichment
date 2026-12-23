#!/usr/bin/env python3
"""
Read-only URL-cleaning audit for the regenerated ApacheJIT dataset.

Run from the project root:
    uv run python investigation/investigate_url_cleaning.py

Optional:
    uv run python investigation/investigate_url_cleaning.py --max-examples 200

Reads the regenerated Parquet file and writes:
    outputs/investigation/url_cleaning_audit_report.txt
    outputs/investigation/url_cleaning_suspicious_examples.csv

By default, all flagged rows are exported. The optional --max-examples
argument limits the number of exported rows.

It does not modify the dataset or preprocessing script.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PARQUET_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "apachejit_commit_messages_preprocessed.parquet"
)
INVESTIGATION_DIR = PROJECT_ROOT / "outputs" / "investigation"
REPORT_PATH = INVESTIGATION_DIR / "url_cleaning_audit_report.txt"
EXAMPLES_PATH = INVESTIGATION_DIR / "url_cleaning_suspicious_examples.csv"

# Keep aligned with URL_PATTERN in preprocess_commit_messages.py.
URL_PATTERN = re.compile(
    r"""\b(?:https?://|www\.)[^\s<>"')\]]+""",
    flags=re.IGNORECASE,
)
MARKDOWN_LINK_PATTERN = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
URL_PLACEHOLDER_PATTERN = re.compile(r"\[URL\]", flags=re.IGNORECASE)


def count_matches(pattern: re.Pattern, value: str) -> int:
    return len(pattern.findall(value or ""))


def has_url(value: str) -> bool:
    return bool(URL_PATTERN.search(value or ""))


def is_url_only_message(value: str) -> bool:
    """True when the original contains URL(s) and no other meaningful text."""
    if not has_url(value):
        return False

    remainder = URL_PATTERN.sub("", value or "")
    remainder = re.sub(r"[\s.,!?;:()\[\]{}<>-]+", "", remainder)
    return remainder == ""


def inspect_message(original: str, cleaned: str) -> list[str]:
    """Return review flags. A flag is a candidate, not automatic proof of error."""
    flags = []

    if has_url(cleaned):
        flags.append("residual_url")
    if is_url_only_message(original) and cleaned.strip():
        flags.append("url_only_message_should_be_empty")
    if MARKDOWN_LINK_PATTERN.search(cleaned):
        flags.append("remaining_markdown_link")
    if re.search(r"\(\s*\[URL\]\s*\)", cleaned):
        flags.append("url_only_parentheses_not_removed")
    if re.search(r"\[URL\]\s*\[URL\]", cleaned, flags=re.IGNORECASE):
        flags.append("adjacent_duplicate_placeholders")
    if re.search(r"\]\s*\(", cleaned):
        flags.append("possible_markdown_link_residue")
    if original and URL_PLACEHOLDER_PATTERN.search(original):
        flags.append("original_already_contains_url_placeholder")

    return flags


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Maximum flagged rows to save. Default: all flagged rows.",
    )
    args = parser.parse_args()

    if args.max_examples is not None and args.max_examples < 0:
        parser.error("--max-examples must be zero or a positive integer.")

    if not PARQUET_PATH.exists():
        raise FileNotFoundError(
            f"Parquet output not found: {PARQUET_PATH}\n"
            "Run the preprocessing pipeline first."
        )

    INVESTIGATION_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Reading {PARQUET_PATH}")
    df = pd.read_parquet(PARQUET_PATH)

    required = {"commit_message", "commit_message_clean"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    original = df["commit_message"].fillna("").astype(str)
    cleaned = df["commit_message_clean"].fillna("").astype(str)

    original_url_counts = original.map(lambda x: count_matches(URL_PATTERN, x))
    cleaned_url_counts = cleaned.map(lambda x: count_matches(URL_PATTERN, x))
    cleaned_placeholder_counts = cleaned.map(
        lambda x: count_matches(URL_PLACEHOLDER_PATTERN, x)
    )

    flags_by_row = [
        inspect_message(before, after)
        for before, after in zip(original, cleaned)
    ]
    flagged_mask = pd.Series(
        [bool(flags) for flags in flags_by_row], index=df.index
    )

    missing_placeholder_mask = (
        original_url_counts.gt(0) & cleaned_placeholder_counts.eq(0)
    )
    url_only_mask = original.map(is_url_only_message)
    url_only_not_empty_mask = url_only_mask & cleaned.str.strip().ne("")

    examples = df.loc[
        flagged_mask, ["commit_message", "commit_message_clean"]
    ].copy()
    examples.insert(
        0,
        "audit_flags",
        [";".join(flags) for flags in flags_by_row if flags],
    )

    examples_to_save = (
        examples
        if args.max_examples is None
        else examples.head(args.max_examples)
    )
    examples_to_save.to_csv(EXAMPLES_PATH, index=False)

    report_lines = [
        "APACHEJIT URL CLEANING AUDIT",
        "=" * 32,
        f"Dataset: {PARQUET_PATH}",
        f"Rows: {len(df):,}",
        "",
        "URL coverage",
        "-" * 32,
        f"Rows containing URL matches before cleaning: {int(original_url_counts.gt(0).sum()):,}",
        f"Total URL matches before cleaning: {int(original_url_counts.sum()):,}",
        f"Rows containing residual URL matches after cleaning: {int(cleaned_url_counts.gt(0).sum()):,}",
        f"Total residual URL matches after cleaning: {int(cleaned_url_counts.sum()):,}",
        f"Rows with original URL(s) but no [URL] placeholder afterward: {int(missing_placeholder_mask.sum()):,}",
        f"Total [URL] placeholders after cleaning: {int(cleaned_placeholder_counts.sum()):,}",
        "",
        "URL-only commit messages",
        "-" * 32,
        f"Original messages containing only URL(s): {int(url_only_mask.sum()):,}",
        f"URL-only messages that correctly became empty: {int((url_only_mask & cleaned.str.strip().eq('')).sum()):,}",
        f"URL-only messages that still contain output: {int(url_only_not_empty_mask.sum()):,}",
        "",
        "Output health",
        "-" * 32,
        f"Empty cleaned messages: {int(cleaned.str.strip().eq('').sum()):,}",
        f"Rows flagged for manual review: {int(flagged_mask.sum()):,}",
        f"Flagged examples saved: {len(examples_to_save):,}",
        (
            "Export limit: all flagged rows"
            if args.max_examples is None
            else f"Export limit: {args.max_examples:,}"
        ),
        f"Examples file: {EXAMPLES_PATH}",
        "",
        "Interpretation",
        "-" * 32,
        "- Residual URLs are candidates for inspection, not automatically failures.",
        "- Missing [URL] placeholders may be expected if the URL was inside a code block, metadata line, or content removed by another cleaning rule.",
        "- Review the examples CSV before treating any flagged case as a defect.",
        "- This audit does not modify the cleaner or dataset.",
    ]

    report = "\n".join(report_lines)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print()
    print(report)
    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()