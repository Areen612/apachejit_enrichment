"""Inspect the production cleaner's un-fenced removal candidates.

The production implementation combines state-based removal and consecutive
source-code-line removal inside ``remove_non_prose_lines``. This investigation
calls that function directly, then classifies the removed line blocks for
review without copying its internal matching logic.
"""

from __future__ import annotations

from difflib import SequenceMatcher
import sys
from pathlib import Path

import pandas as pd


# The project is a flat repository. Add its parent only so direct execution
# from the repository root can use the canonical package import below.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT.parent))

from apachejit_enrichment.experiment.preprocess_commit_messages import (
    AUTHOR_OR_REVIEW_METADATA_PATTERN,
    CONFIG_PATTERN,
    DIFF_START_PATTERN,
    LOG_PATTERN,
    STACK_TRACE_PATTERN,
    remove_fenced_code_blocks,
    remove_metadata_lines,
    remove_non_prose_lines,
    remove_squashed_commit_history,
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

INPUT = PROJECT_ROOT / "outputs/apachejit_enriched_v2.parquet"
OUTPUT = PROJECT_ROOT / "outputs/investigation/unfenced_full_dataset_review.csv"

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

MESSAGE_COLUMN = "commit_message"
PROJECT_COLUMN = "project"
BUGGY_COLUMN = "buggy"

CONTEXT_LINES = 3


# These are references to the production patterns, not duplicate patterns.
STATE_START_PATTERNS = {
    "DIFF": DIFF_START_PATTERN,
    "STACK_TRACE": STACK_TRACE_PATTERN,
    "LOG": LOG_PATTERN,
    "CONFIG": CONFIG_PATTERN,
    "AUTHOR_METADATA": AUTHOR_OR_REVIEW_METADATA_PATTERN,
}


# ==================================================
# 2. PRODUCTION-STAGE PREPARATION AND LINE MAPPING
# ==================================================

def original_lines_for(message) -> list[str]:
    """Return original message lines using the production line-ending convention."""
    return (
        str(message)
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .split("\n")
    )


def map_transformed_lines_to_original(
    original_lines: list[str],
    transformed_lines: list[str],
) -> list[int | None]:
    """Map lines surviving production pre-stages back to original line numbers."""
    mapping: list[int | None] = [None] * len(transformed_lines)
    matcher = SequenceMatcher(
        None,
        original_lines,
        transformed_lines,
        autojunk=False,
    )

    for tag, original_start, original_end, transformed_start, transformed_end in matcher.get_opcodes():
        if tag != "equal":
            continue
        for offset in range(transformed_end - transformed_start):
            mapping[transformed_start + offset] = original_start + offset + 1

    return mapping


def prepare_for_unfenced_removal(
    message,
) -> tuple[list[str], list[tuple[int | None, str]]]:
    """Apply production stages preceding ``remove_non_prose_lines``.

    Fenced content is removed by the production function before un-fenced
    candidates are inspected, so fenced blocks cannot be reported as un-fenced
    removals. Line numbers are restored by aligning surviving production-stage
    lines with the original message.
    """
    original_lines = original_lines_for(message)
    text = "\n".join(original_lines)

    text = remove_metadata_lines(text)
    text = remove_squashed_commit_history(text)
    text = remove_fenced_code_blocks(text)

    prepared_lines = text.split("\n")
    line_mapping = map_transformed_lines_to_original(
        original_lines,
        prepared_lines,
    )

    return original_lines, list(zip(line_mapping, prepared_lines))


def removed_blocks(
    before_lines: list[str],
    after_lines: list[str],
) -> list[tuple[int, int]]:
    """Return index ranges removed by the production un-fenced stage."""
    matcher = SequenceMatcher(
        None,
        before_lines,
        after_lines,
        autojunk=False,
    )
    return [
        (before_start, before_end)
        for tag, before_start, before_end, _, _ in matcher.get_opcodes()
        if tag in {"delete", "replace"} and before_start < before_end
    ]


# ==================================================
# 3. CONTEXT AND RECORDING
# ==================================================

def get_context(original_lines, start_line, end_line):
    """Retrieve surrounding original message lines using one-based numbers."""
    before = "\n".join(
        original_lines[
            max(0, start_line - 1 - CONTEXT_LINES):
            start_line - 1
        ]
    )
    after = "\n".join(
        original_lines[
            end_line:
            min(len(original_lines), end_line + CONTEXT_LINES)
        ]
    )
    return before, after


def create_record(
    mechanism,
    trigger,
    row_index,
    row,
    original_lines,
    removed_lines,
):
    """Create the existing review-record schema for one candidate block."""
    start_line = removed_lines[0][0]
    end_line = removed_lines[-1][0]
    before, after = get_context(original_lines, start_line, end_line)

    return {
        "mechanism": mechanism,
        "trigger": trigger,
        "row_index": row_index,
        "project": row.get(PROJECT_COLUMN, ""),
        "buggy": row.get(BUGGY_COLUMN, ""),
        "start_line": start_line,
        "end_line": end_line,
        "removed_content": "\n".join(
            line for _, line in removed_lines
        ),
        "context_before": before,
        "context_after": after,
        "original_message": "\n".join(original_lines),
    }


def split_removed_mechanisms(removed_lines):
    """Split adjacent production removals without copying production matchers.

    ``remove_non_prose_lines`` exposes one combined result. When a state-based
    block is immediately adjacent to a source-code sequence, the line diff
    naturally merges them. Replacing the production state triggers with prose
    sentinels and calling the same production function again reveals which
    lines still qualify for the source-code branch.
    """
    lines = [line for _, line in removed_lines]
    state_positions = {
        index
        for index, line in enumerate(lines)
        if any(pattern.match(line) for pattern in STATE_START_PATTERNS.values())
    }

    if not state_positions:
        yield "SOURCE_CODE_SEQUENCE", "CODE_LINE_PATTERN", removed_lines
        return

    variant_lines = list(lines)
    for index in state_positions:
        variant_lines[index] = "__production_state_trigger_sentinel__"

    variant_cleaned = remove_non_prose_lines("\n".join(variant_lines)).split("\n")
    source_positions = set()
    for start, end in removed_blocks(variant_lines, variant_cleaned):
        source_positions.update(range(start, end))

    if not source_positions:
        trigger = next(
            trigger
            for trigger, pattern in STATE_START_PATTERNS.items()
            if any(pattern.match(line) for line in lines)
        )
        yield "STATE_BASED", trigger, removed_lines
        return

    ordered_positions = range(len(removed_lines))
    current_positions = []
    current_mechanism = None

    def emit_current():
        if not current_positions:
            return
        items = [removed_lines[index] for index in current_positions]
        if current_mechanism == "SOURCE_CODE_SEQUENCE":
            yield current_mechanism, "CODE_LINE_PATTERN", items
        else:
            trigger = next(
                (
                    trigger
                    for trigger, pattern in STATE_START_PATTERNS.items()
                    if any(pattern.match(line) for _, line in items)
                ),
                "STATE_CONTINUATION",
            )
            yield current_mechanism, trigger, items

    for index in ordered_positions:
        mechanism = (
            "SOURCE_CODE_SEQUENCE"
            if index in source_positions
            else "STATE_BASED"
        )
        if current_mechanism != mechanism:
            yield from emit_current()
            current_positions = []
            current_mechanism = mechanism
        current_positions.append(index)

    yield from emit_current()


# ==================================================
# 4. INSPECT ONE COMMIT MESSAGE
# ==================================================

def inspect_message(message, row_index, row):
    if pd.isna(message):
        return []

    original_lines, prepared_with_numbers = prepare_for_unfenced_removal(message)
    prepared_lines = [line for _, line in prepared_with_numbers]

    # This is the production removal stage under investigation.
    cleaned_text = remove_non_prose_lines("\n".join(prepared_lines))
    cleaned_lines = cleaned_text.split("\n")

    records = []
    line_ranges = removed_blocks(prepared_lines, cleaned_lines)

    for start, end in line_ranges:
        removed_lines = [
            item
            for item in prepared_with_numbers[start:end]
            if item[0] is not None
        ]
        if not removed_lines:
            continue

        for mechanism, trigger, mechanism_lines in split_removed_mechanisms(
            removed_lines
        ):
            records.append(
                create_record(
                    mechanism=mechanism,
                    trigger=trigger,
                    row_index=row_index,
                    row=row,
                    original_lines=original_lines,
                    removed_lines=mechanism_lines,
                )
            )

    return records


# ==================================================
# 5. FULL DATASET INSPECTION
# ==================================================

def main():
    print("Loading ApacheJIT dataset...")
    df = pd.read_parquet(INPUT)

    if MESSAGE_COLUMN not in df.columns:
        raise ValueError(f"Missing required column: {MESSAGE_COLUMN}")

    print(f"Total commits: {len(df):,}")
    all_records = []

    for position, (_, row) in enumerate(df.iterrows()):
        if position % 10000 == 0:
            print(f"Inspected {position:,}/{len(df):,} messages...")

        all_records.extend(
            inspect_message(
                row[MESSAGE_COLUMN],
                position,
                row,
            )
        )

    result = pd.DataFrame(all_records)

    if result.empty:
        print("\nNo candidate removals found.")
        return

    result.to_csv(OUTPUT, index=False, encoding="utf-8")

    print("\n" + "=" * 65)
    print("FULL DATASET INSPECTION SUMMARY")
    print("=" * 65)
    print(f"Total commits: {len(df):,}")
    print(f"Candidate removals: {len(result):,}")
    print(f"Unique affected commits: {result['row_index'].nunique():,}")

    print("\nBy mechanism:")
    print(result["mechanism"].value_counts().to_string())

    print("\nBy trigger:")
    print(result["trigger"].value_counts().to_string())

    print("\nBy project:")
    print(result.groupby("project").size().sort_values(ascending=False).to_string())

    print("\nBy bug label:")
    print(result.groupby("buggy").size().to_string())

    print(f"\nReview CSV: {OUTPUT}")
    print("Original dataset was not modified.")


if __name__ == "__main__":
    main()
