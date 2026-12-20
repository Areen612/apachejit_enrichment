
"""
Inspect inline-code removal in the ApacheJIT commit-message cleaning pipeline.

This investigation:
1. Loads the enriched ApacheJIT dataset.
2. Applies the actual production preprocessing functions up to the
   inline-code removal stage.
3. Identifies inline snippets that the production classifier considers
   code-like.
4. Calls the actual production remove_inline_code_snippets() function.
5. Records before/after examples for manual semantic review.

This script does NOT modify the production cleaner or the dataset.

Run from the repository root:

    python -m apachejit_enrichment.investigation.inspect_inline_code_removal
"""

from pathlib import Path
import sys
import unicodedata

import pandas as pd

# When this file is run directly from the repository root, Python puts only
# ``investigation/`` on sys.path. Add the parent of the project directory so
# the package import below works without requiring PYTHONPATH to be set.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT.parent))

from apachejit_enrichment.experiment import preprocess_commit_messages as cleaner


# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_PATH = PROJECT_ROOT / "outputs" / "apachejit_enriched_v2.parquet"

OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "investigation"
    / "inline_code_review.csv"
)

MESSAGE_COLUMN = "commit_message"
PROJECT_COLUMN = "project"
BUGGY_COLUMN = "buggy"


# ============================================================
# 2. PREPARE MESSAGE UP TO INLINE-CODE REMOVAL
# ============================================================

def prepare_message_before_inline_removal(value):
    """
    Apply the production preprocessing stages that precede inline-code
    removal.

    The actual production functions are called directly. Only the initial
    Unicode, line-ending, and invisible-character normalization is
    reproduced here because it is currently performed inline inside
    clean_commit_message(), rather than exposed as a separate function.
    """

    if pd.isna(value):
        return ""

    text = str(value)

    # Match the initial normalization in clean_commit_message().
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    text = "".join(
        char
        for char in text
        if char in "\n\t"
        or unicodedata.category(char) not in {"Cc", "Cf"}
    )

    # Call the actual production preprocessing functions.
    text = cleaner.remove_metadata_lines(text)
    text = cleaner.remove_squashed_commit_history(text)
    text = cleaner.remove_fenced_code_blocks(text)
    text = cleaner.remove_non_prose_lines(text)

    return text


# ============================================================
# 3. INSPECT INLINE-CODE REMOVAL
# ============================================================

def inspect_message(row_index, row):
    """
    Inspect one commit message.

    The production regex and classifier identify candidate snippets.
    The production removal function performs the actual transformation.
    """

    original_message = row[MESSAGE_COLUMN]

    if pd.isna(original_message):
        return []

    message_before = prepare_message_before_inline_removal(
        original_message
    )

    if not message_before:
        return []

    # Identify code-like inline snippets using production logic.
    candidates = []

    for line_number, line in enumerate(
        message_before.split("\n"),
        start=1,
    ):
        for match in cleaner.INLINE_CODE_PATTERN.finditer(line):

            snippet = match.group(1).strip()

            if cleaner.is_code_like_inline(snippet):
                candidates.append(
                    {
                        "line_number": line_number,
                        "removed_inline_code": snippet,
                        "original_line": line,
                    }
                )

    if not candidates:
        return []

    # Apply the actual production function to the entire message.
    message_after = cleaner.remove_inline_code_snippets(
        message_before
    )

    after_lines = message_after.split("\n")

    # Build one review record per removed snippet.
    records = []

    for candidate in candidates:

        line_number = candidate["line_number"]

        line_after = (
            after_lines[line_number - 1]
            if line_number <= len(after_lines)
            else ""
        )

        records.append(
            {
                "row_index": row_index,
                "project": row.get(PROJECT_COLUMN, None),
                "buggy": row.get(BUGGY_COLUMN, None),
                "line_number": line_number,
                "removed_inline_code": candidate[
                    "removed_inline_code"
                ],
                "original_line": candidate["original_line"],
                "line_after_removal": line_after,
                "original_message": original_message,
                "message_before_inline_removal": message_before,
                "message_after_inline_removal": message_after,
            }
        )

    return records


# ============================================================
# 4. MAIN
# ============================================================

def main():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_PATH}"
        )

    print(f"Loading dataset: {INPUT_PATH}")

    df = pd.read_parquet(INPUT_PATH)

    required_columns = {
        MESSAGE_COLUMN,
        PROJECT_COLUMN,
        BUGGY_COLUMN,
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required dataset columns: {missing_columns}"
        )

    print(f"Loaded {len(df):,} commit messages.")
    print("Inspecting inline-code removal...")

    records = []

    for row_index, row in df.iterrows():

        message_records = inspect_message(
            row_index=row_index,
            row=row,
        )

        records.extend(message_records)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    review_df = pd.DataFrame(records)

    expected_columns = [
        "row_index",
        "project",
        "buggy",
        "line_number",
        "removed_inline_code",
        "original_line",
        "line_after_removal",
        "original_message",
        "message_before_inline_removal",
        "message_after_inline_removal",
    ]

    review_df = review_df.reindex(columns=expected_columns)

    review_df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    # ========================================================
    # 5. SUMMARY
    # ========================================================

    print("\n" + "=" * 60)
    print("INLINE-CODE REMOVAL INVESTIGATION SUMMARY")
    print("=" * 60)

    print(f"Dataset messages:       {len(df):,}")
    print(f"Removal occurrences:    {len(review_df):,}")

    if not review_df.empty:

        print(
            "Unique commits:         "
            f"{review_df['row_index'].nunique():,}"
        )

        print("\nOccurrences by project:")
        print(
            review_df["project"]
            .value_counts(dropna=False)
            .to_string()
        )

        print("\nOccurrences by bug label:")
        print(
            review_df["buggy"]
            .value_counts(dropna=False)
            .to_string()
        )

        print("\nMost frequently removed snippets:")
        print(
            review_df["removed_inline_code"]
            .value_counts()
            .head(20)
            .to_string()
        )

    else:
        print("No code-like inline snippets were found.")

    print(f"\nReview CSV saved to:\n{OUTPUT_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
