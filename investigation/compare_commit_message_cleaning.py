"""Compare original and cleaned ApacheJIT commit-message lengths.

Place this file in the project's ``investigation/`` directory and run:
    python investigation/compare_commit_message_cleaning.py

The script reads the final preprocessed dataset. It does not modify the
source dataset or the production preprocessing pipeline.

By default, "long messages" are defined as messages at or above the 95th
percentile of ORIGINAL character length. The percentile can be changed
with --long-percentile.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT.parent) not in sys.path:
    # The flat repository is executed directly from its root, so Python does
    # not otherwise expose the parent needed for the project package import.
    sys.path.insert(0, str(PROJECT_ROOT.parent))

from apachejit_enrichment.experiment.preprocess_commit_messages import (
    CLEAN_COLUMN,
    MESSAGE_COLUMN,
    preprocess_dataframe,
)


DEFAULT_PARQUET = (
    PROJECT_ROOT / "outputs" / "apachejit_commit_messages_preprocessed.parquet"
)
DEFAULT_CSV = (
    PROJECT_ROOT / "outputs" / "apachejit_commit_messages_preprocessed.csv"
)
DEFAULT_REPORT_DIR = PROJECT_ROOT / "outputs" / "investigation"

# These fields help identify rows in the exported comparison, when present.
IDENTIFIER_COLUMNS = ["project", "commit_id", "sha", "id", "buggy"]


def load_dataset(input_path: Path | None) -> tuple[pd.DataFrame, Path]:
    """Load the explicitly supplied file, or prefer the expected Parquet output."""
    if input_path is not None:
        path = input_path
    elif DEFAULT_PARQUET.exists():
        path = DEFAULT_PARQUET
    elif DEFAULT_CSV.exists():
        path = DEFAULT_CSV
    else:
        raise FileNotFoundError(
            "Could not find the final preprocessed dataset. Expected one of:\n"
            f"  {DEFAULT_PARQUET}\n  {DEFAULT_CSV}\n"
            "Pass its location with --input."
        )

    if not path.exists():
        raise FileNotFoundError(f"Input dataset not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        try:
            df = pd.read_parquet(path)
        except Exception as parquet_error:
            # The checked-in Parquet artifact can be unreadable with some
            # PyArrow versions (for example, ``Repetition level histogram
            # size mismatch``). Use the paired CSV artifact without changing
            # either dataset.
            csv_path = path.with_suffix(".csv")
            if not csv_path.exists():
                raise RuntimeError(
                    f"Could not read Parquet input: {path}. No paired CSV "
                    f"fallback exists at {csv_path}."
                ) from parquet_error

            print(
                f"Warning: could not read Parquet input ({parquet_error}). "
                f"Falling back to CSV: {csv_path}"
            )
            try:
                df = pd.read_csv(csv_path, low_memory=False)
            except Exception as csv_error:
                raise RuntimeError(
                    f"Could not read either input dataset. Parquet: {path}; "
                    f"CSV: {csv_path}"
                ) from csv_error
            return df, csv_path
    elif suffix == ".csv":
        df = pd.read_csv(path, low_memory=False)
    else:
        raise ValueError("Input must be a .parquet or .csv file.")

    return df, path


def whitespace_word_count(series: pd.Series) -> pd.Series:
    """Count whitespace-separated tokens, matching the earlier investigation."""
    return series.fillna("").astype(str).str.split().str.len()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare original and cleaned commit-message lengths."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Final preprocessed .parquet or .csv file (optional).",
    )
    parser.add_argument(
        "--long-percentile",
        type=float,
        default=95.0,
        help="Original character-length percentile defining long messages (default: 95).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help="Directory for the exported long-message comparison CSV.",
    )
    args = parser.parse_args()

    if not 0 < args.long_percentile < 100:
        parser.error("--long-percentile must be greater than 0 and less than 100.")

    df, source_path = load_dataset(args.input)

    required = [MESSAGE_COLUMN]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}. Found columns: {df.columns.tolist()}"
        )

    # Recompute the cleaned column through the production pipeline, even when
    # the input already contains a previously generated cleaned column.
    df = preprocess_dataframe(df)

    original = df[MESSAGE_COLUMN].fillna("").astype(str)
    cleaned = df[CLEAN_COLUMN].fillna("").astype(str)

    # Calculate lengths consistently for both versions.
    comparison = df[[c for c in IDENTIFIER_COLUMNS if c in df.columns]].copy()
    comparison["original_char_count"] = original.str.len()
    comparison["cleaned_char_count"] = cleaned.str.len()
    comparison["original_word_count"] = whitespace_word_count(original)
    comparison["cleaned_word_count"] = whitespace_word_count(cleaned)
    comparison["char_reduction"] = (
        comparison["original_char_count"] - comparison["cleaned_char_count"]
    )
    comparison["word_reduction"] = (
        comparison["original_word_count"] - comparison["cleaned_word_count"]
    )

    comparison["char_reduction_pct"] = comparison.apply(
        lambda row: (
            100 * row["char_reduction"] / row["original_char_count"]
            if row["original_char_count"] else 0.0
        ),
        axis=1,
    )
    comparison["word_reduction_pct"] = comparison.apply(
        lambda row: (
            100 * row["word_reduction"] / row["original_word_count"]
            if row["original_word_count"] else 0.0
        ),
        axis=1,
    )

    # Keep the full text in the exported subset so it can be inspected later.
    comparison["commit_message"] = original
    comparison["commit_message_clean"] = cleaned

    nonempty_original_lengths = comparison.loc[
        comparison["original_char_count"] > 0, "original_char_count"
    ]
    if nonempty_original_lengths.empty:
        raise ValueError("The dataset contains no non-empty original commit messages.")

    threshold = float(nonempty_original_lengths.quantile(args.long_percentile / 100))
    long_messages = comparison[
        comparison["original_char_count"] >= threshold
    ].copy()
    long_messages = long_messages.sort_values(
        ["original_char_count", "original_word_count"], ascending=False
    )

    def describe_pair(label: str, original_values: pd.Series, cleaned_values: pd.Series) -> None:
        original_total = int(original_values.sum())
        cleaned_total = int(cleaned_values.sum())
        reduction = original_total - cleaned_total
        reduction_pct = (100 * reduction / original_total) if original_total else 0.0
        print(f"\n{label}")
        print("-" * len(label))
        print(f"Original total: {original_total:,}")
        print(f"Cleaned total:  {cleaned_total:,}")
        print(f"Net reduction:  {reduction:,} ({reduction_pct:.2f}%)")
        print(f"Original median: {original_values.median():,.1f}")
        print(f"Cleaned median:  {cleaned_values.median():,.1f}")

    print("COMMIT-MESSAGE BEFORE/AFTER COMPARISON")
    print("=" * 58)
    print(f"Input: {source_path}")
    print(f"Rows: {len(comparison):,}")
    print(f"Long-message definition: original character length >= P{args.long_percentile:g}")
    print(f"Character threshold: {threshold:,.0f}")
    print(f"Long-message rows: {len(long_messages):,}")

    describe_pair(
        "ALL MESSAGES — CHARACTER COUNTS",
        comparison["original_char_count"],
        comparison["cleaned_char_count"],
    )
    describe_pair(
        "ALL MESSAGES — WORD COUNTS",
        comparison["original_word_count"],
        comparison["cleaned_word_count"],
    )
    describe_pair(
        f"LONG MESSAGES (ORIGINAL LENGTH >= P{args.long_percentile:g}) — CHARACTER COUNTS",
        long_messages["original_char_count"],
        long_messages["cleaned_char_count"],
    )
    describe_pair(
        f"LONG MESSAGES (ORIGINAL LENGTH >= P{args.long_percentile:g}) — WORD COUNTS",
        long_messages["original_word_count"],
        long_messages["cleaned_word_count"],
    )

    fully_removed = int((long_messages["cleaned_char_count"] == 0).sum())
    expanded = int((long_messages["char_reduction"] < 0).sum())
    unchanged = int((long_messages["char_reduction"] == 0).sum())
    reduced = int((long_messages["char_reduction"] > 0).sum())

    print("\nLONG-MESSAGE OUTCOMES")
    print("-" * 58)
    print(f"Reduced in character length: {reduced:,}")
    print(f"Unchanged in character length: {unchanged:,}")
    print(f"Increased in character length: {expanded:,}")
    print(f"Became empty after cleaning: {fully_removed:,}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "long_message_before_after_comparison.csv"
    long_messages.to_csv(output_path, index=False, encoding="utf-8")
    print(f"\nDetailed long-message comparison saved to:\n{output_path}")
    print("\nNote: this script measures length changes; it does not determine whether removed text was meaningful.")


if __name__ == "__main__":
    main()
