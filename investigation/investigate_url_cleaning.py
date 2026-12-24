#!/usr/bin/env python3
"""
Stage-aware, read-only URL-cleaning audit for ApacheJIT.

Run from the project root:
    uv run python investigation/investigate_url_cleaning.py

Optional:
    uv run python investigation/investigate_url_cleaning.py --max-examples 200

The audit imports the project's actual preprocessing module and replays its
cleaning stages in order. It does not duplicate URL/metadata/template regexes.

Reads:
    outputs/apachejit_commit_messages_preprocessed.parquet

Writes:
    outputs/investigation/url_cleaning_audit_report.txt
    outputs/investigation/url_cleaning_disappearance_classification.csv
    outputs/investigation/url_cleaning_unexplained_examples.csv
    outputs/investigation/url_cleaning_cleaner_mismatches.csv

The classification CSV contains every original URL-containing row that has no
[URL] placeholder in the final cleaned message. The unexplained CSV contains
only cases the audit cannot attribute to a known cleaner stage.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEANER_PATH = PROJECT_ROOT / "experiment" / "preprocess_commit_messages.py"
PARQUET_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "apachejit_commit_messages_preprocessed.parquet"
)
INVESTIGATION_DIR = PROJECT_ROOT / "outputs" / "investigation"
REPORT_PATH = INVESTIGATION_DIR / "url_cleaning_audit_report.txt"
CLASSIFICATION_PATH = (
    INVESTIGATION_DIR / "url_cleaning_disappearance_classification.csv"
)
UNEXPLAINED_PATH = (
    INVESTIGATION_DIR / "url_cleaning_unexplained_examples.csv"
)
MISMATCH_PATH = (
    INVESTIGATION_DIR / "url_cleaning_cleaner_mismatches.csv"
)

# This must remain identical to URL_PATTERN in the preprocessing module.
URL_PATTERN = re.compile(
    r"""\b(?:https?://|www\.)[^\s<>"')\]]+""",
    flags=re.IGNORECASE,
)
URL_PLACEHOLDER_PATTERN = re.compile(r"\[URL\]", flags=re.IGNORECASE)


def count_matches(pattern: re.Pattern[str], value: str) -> int:
    return len(pattern.findall(value or ""))


def load_cleaner():
    """Load the exact cleaner used by the preprocessing pipeline."""
    if not CLEANER_PATH.exists():
        raise FileNotFoundError(
            f"Preprocessing module not found: {CLEANER_PATH}\n"
            "Expected experiment/preprocess_commit_messages.py."
        )

    spec = importlib.util.spec_from_file_location(
        "apachejit_preprocess_commit_messages",
        CLEANER_PATH,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load preprocessing module: {CLEANER_PATH}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    required_functions = [
        "remove_metadata_lines",
        "remove_squashed_commit_history",
        "remove_fenced_code_blocks",
        "remove_non_prose_lines",
        "remove_inline_code_snippets",
        "clean_markdown",
        "replace_urls_with_placeholder",
        "remove_pr_template_prompts",
        "remove_placeholder_lines",
        "remove_empty_template_headings",
        "clean_commit_message",
    ]
    missing = [
        name for name in required_functions
        if not callable(getattr(module, name, None))
    ]
    if missing:
        raise AttributeError(
            "The preprocessing module is missing required functions: "
            + ", ".join(missing)
            + ". Update the audit's stage replay to match the cleaner."
        )

    return module


def normalize_initial_text(value: Any) -> str:
    """Reproduce the cleaner's initial normalization steps."""
    if pd.isna(value):
        return ""

    text = str(value)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(
        char
        for char in text
        if char in "\n\t"
        or unicodedata.category(char) not in {"Cc", "Cf"}
    )
    return text


def normalize_final_whitespace(text: str) -> str:
    """Reproduce the cleaner's final line/whitespace normalization."""
    normalized_lines = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line).strip()
        if line:
            normalized_lines.append(line)
    return "\n".join(normalized_lines).strip()


def trace_cleaning_stages(value: Any, cleaner) -> dict[str, Any]:
    """
    Replay the cleaner stage by stage and record URL/placeholder transitions.

    The order below mirrors clean_commit_message(). If that function changes,
    update this replay in the same commit. The final output is compared with
    cleaner.clean_commit_message() to detect drift.
    """
    text = normalize_initial_text(value)
    stages: list[tuple[str, str]] = []

    def record(stage: str) -> None:
        stages.append((stage, text))

    record("initial_normalization")

    text = cleaner.remove_metadata_lines(text)
    record("metadata_removal")

    text = cleaner.remove_squashed_commit_history(text)
    record("squashed_history_removal")

    text = cleaner.remove_fenced_code_blocks(text)
    record("fenced_code_removal")

    text = cleaner.remove_non_prose_lines(text)
    record("non_prose_removal")

    text = cleaner.remove_pr_template_prompts(text)
    record("pr_template_prompt_removal")
    text = cleaner.remove_empty_template_headings(text)
    record("empty_template_section_removal")
    text = cleaner.remove_embedded_html_images(text)
    record("html_image_removal")

    text = cleaner.remove_inline_code_snippets(text)
    record("inline_code_cleanup")

    text = cleaner.clean_markdown(text)
    record("markdown_cleanup")
    text = cleaner.remove_placeholder_lines(text)
    record("placeholder_instruction_removal")

    text = cleaner.replace_urls_with_placeholder(text)
    record("url_replacement")

    text = cleaner.EMAIL_PATTERN.sub(cleaner.EMAIL_PLACEHOLDER, text)
    text = re.sub(
        rf"<\s*{re.escape(cleaner.EMAIL_PLACEHOLDER)}\s*>",
        cleaner.EMAIL_PLACEHOLDER,
        text,
    )
    record("email_replacement")

    text = re.sub(r"<\s*>", " ", text)
    record("empty_angle_bracket_cleanup")

    text = re.sub(
        r"\[\s*[A-Z][A-Z0-9]+-\d+\s*\]",
        cleaner.ISSUE_PLACEHOLDER,
        text,
        flags=re.IGNORECASE,
    )
    text = cleaner.ISSUE_PATTERN.sub(cleaner.ISSUE_PLACEHOLDER, text)
    text = re.sub(r"[ \t]+([,.;:!?])", r"\1", text)
    record("issue_id_replacement")

    text = normalize_final_whitespace(text)
    record("whitespace_normalization")

    # Newer versions apply this final cleanup after placeholder replacement so
    # nested parentheses containing only [URL] are removed iteratively.
    final_parentheses_cleanup = getattr(
        cleaner, "remove_empty_url_parentheses", None
    )
    if callable(final_parentheses_cleanup):
        text = final_parentheses_cleanup(text)
        record("empty_url_parentheses_cleanup")

    # Mirror the cleaner's URL-only-message rule.
    before_empty_message_rule = text
    if not re.sub(
        r"[\s\W_]+",
        "",
        re.sub(r"\[URL\]", "", text, flags=re.IGNORECASE),
    ):
        text = ""
    record("url_only_message_emptying")

    expected = cleaner.clean_commit_message(value)

    return {
        "replayed_cleaned": text,
        "expected_cleaned": expected,
        "stages": stages,
        "before_empty_message_rule": before_empty_message_rule,
    }


def first_stage_without_urls(stages: list[tuple[str, str]]) -> str | None:
    """Return the first stage after which no original URL pattern remains."""
    for stage_name, stage_text in stages:
        if not URL_PATTERN.search(stage_text):
            return stage_name
    return None


def first_stage_without_placeholder(
    stages: list[tuple[str, str]],
) -> str | None:
    """Return the first post-replacement stage with no [URL] placeholder."""
    replacement_seen = False
    for stage_name, stage_text in stages:
        if stage_name == "url_replacement":
            replacement_seen = True
            continue
        if replacement_seen and not URL_PLACEHOLDER_PATTERN.search(stage_text):
            return stage_name
    return None


def classify_disappearance(
    original: str,
    final_cleaned: str,
    stages: list[tuple[str, str]],
) -> tuple[str, str]:
    """
    Classify rows with original URLs but no final [URL] placeholder.

    Categories are based on the actual first stage where URL/placeholder
    content disappears, not broad text-shape heuristics.
    """
    stage_without_urls = first_stage_without_urls(stages)

    if stage_without_urls and stage_without_urls != "url_replacement":
        if stage_without_urls == "metadata_removal":
            return "metadata_removed_before_url_replacement", stage_without_urls
        if stage_without_urls == "squashed_history_removal":
            return "squashed_history_removed_before_url_replacement", stage_without_urls
        if stage_without_urls == "fenced_code_removal":
            return "fenced_code_removed_before_url_replacement", stage_without_urls
        if stage_without_urls == "non_prose_removal":
            return "non_prose_removed_before_url_replacement", stage_without_urls
        if stage_without_urls == "html_image_removal":
            return "html_image_removed_before_url_replacement", stage_without_urls
        if stage_without_urls == "inline_code_cleanup":
            return "inline_code_removed_before_url_replacement", stage_without_urls
        if stage_without_urls == "markdown_cleanup":
            return "markdown_cleanup_removed_url_destination", stage_without_urls
        if stage_without_urls == "email_replacement":
            return "email_stage_changed_remaining_url", stage_without_urls
        return "url_removed_before_replacement_other_stage", stage_without_urls

    placeholder_stage = first_stage_without_placeholder(stages)
    if placeholder_stage:
        if placeholder_stage == "pr_template_prompt_removal":
            return "pr_template_prompt_removed_placeholder", placeholder_stage
        if placeholder_stage == "placeholder_instruction_removal":
            return "placeholder_instruction_removed_with_line", placeholder_stage
        if placeholder_stage == "empty_template_section_removal":
            return "empty_template_section_removed_placeholder", placeholder_stage
        if placeholder_stage == "whitespace_normalization":
            return "placeholder_lost_during_whitespace_normalization", placeholder_stage
        if placeholder_stage == "empty_url_parentheses_cleanup":
            return "empty_url_parentheses_cleanup", placeholder_stage
        if placeholder_stage == "url_only_message_emptying":
            return "url_only_message_became_empty", placeholder_stage
        return "placeholder_removed_at_other_stage", placeholder_stage

    if not final_cleaned.strip():
        return "empty_final_message_no_placeholder", "final_output"

    if not URL_PATTERN.search(final_cleaned) and not URL_PLACEHOLDER_PATTERN.search(final_cleaned):
        return "unexplained_url_disappearance", "unclassified"

    return "unclassified", "unclassified"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Maximum unexplained examples to save. Default: all.",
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
    cleaner = load_cleaner()

    print(f"Reading {PARQUET_PATH}")
    df = pd.read_parquet(PARQUET_PATH)

    required = {"commit_message", "commit_message_clean"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    original = df["commit_message"].fillna("").astype(str)
    cleaned = df["commit_message_clean"].fillna("").astype(str)

    original_counts = original.map(lambda value: count_matches(URL_PATTERN, value))
    cleaned_url_counts = cleaned.map(lambda value: count_matches(URL_PATTERN, value))
    placeholder_counts = cleaned.map(
        lambda value: count_matches(URL_PLACEHOLDER_PATTERN, value)
    )

    url_only_mask = original.map(
        lambda value: bool(URL_PATTERN.search(value))
        and not re.sub(
            r"[\s.,!?;:()\[\]{}<>-]+",
            "",
            URL_PATTERN.sub("", value),
        )
    )
    url_only_empty_mask = url_only_mask & cleaned.str.strip().eq("")

    disappearance_rows: list[dict[str, Any]] = []
    unexplained_rows: list[dict[str, Any]] = []
    mismatch_rows: list[dict[str, Any]] = []
    replay_mismatch_count = 0
    dataset_mismatch_count = 0
    category_counts: Counter[str] = Counter()
    stage_counts: Counter[str] = Counter()

    url_row_indices = original_counts[original_counts.gt(0)].index.tolist()
    print(f"Tracing {len(url_row_indices):,} URL-containing rows...")

    for position, row_index in enumerate(url_row_indices, start=1):
        before = original.at[row_index]
        after = cleaned.at[row_index]
        trace = trace_cleaning_stages(before, cleaner)
        replayed = trace["replayed_cleaned"]
        expected = trace["expected_cleaned"]
        stages = trace["stages"]

        replay_mismatch = replayed != expected
        dataset_mismatch = after != expected
        replay_mismatch_count += int(replay_mismatch)
        dataset_mismatch_count += int(dataset_mismatch)

        if replay_mismatch or dataset_mismatch:
            mismatch_rows.append(
                {
                    "row_index": row_index,
                    "stage_replay_matches_cleaner": not replay_mismatch,
                    "dataset_matches_cleaner": not dataset_mismatch,
                    "commit_message": before,
                    "dataset_cleaned": after,
                    "replayed_cleaned": replayed,
                    "cleaner_function_output": expected,
                }
            )

        if placeholder_counts.at[row_index] == 0:
            category, stage = classify_disappearance(before, after, stages)
            category_counts[category] += 1
            stage_counts[stage] += 1

            record = {
                "row_index": row_index,
                "disappearance_category": category,
                "first_disappearance_stage": stage,
                "original_url_matches": int(original_counts.at[row_index]),
                "residual_url_matches": int(cleaned_url_counts.at[row_index]),
                "commit_message": before,
                "commit_message_clean": after,
            }
            disappearance_rows.append(record)

            if category in {
                "unexplained_url_disappearance",
                "unclassified",
                "placeholder_removed_at_other_stage",
                "url_removed_before_replacement_other_stage",
            }:
                unexplained_rows.append(record)

        if position % 10000 == 0:
            print(f"  Processed {position:,}/{len(url_row_indices):,}")

    disappearance_df = pd.DataFrame(disappearance_rows)
    unexplained_df = pd.DataFrame(unexplained_rows, columns=[
        "row_index", "disappearance_category", "first_disappearance_stage",
        "original_url_matches", "residual_url_matches", "commit_message",
        "commit_message_clean",
    ])
    mismatch_df = pd.DataFrame(mismatch_rows, columns=[
        "row_index", "stage_replay_matches_cleaner", "dataset_matches_cleaner",
        "commit_message", "dataset_cleaned", "replayed_cleaned",
        "cleaner_function_output",
    ])

    if args.max_examples is not None:
        unexplained_to_save = unexplained_df.head(args.max_examples)
    else:
        unexplained_to_save = unexplained_df

    disappearance_df.to_csv(CLASSIFICATION_PATH, index=False)
    unexplained_to_save.to_csv(UNEXPLAINED_PATH, index=False)
    mismatch_df.drop_duplicates().to_csv(MISMATCH_PATH, index=False)

    original_url_rows = int(original_counts.gt(0).sum())
    original_url_matches = int(original_counts.sum())
    residual_url_rows = int(cleaned_url_counts.gt(0).sum())
    residual_url_matches = int(cleaned_url_counts.sum())
    placeholder_total = int(placeholder_counts.sum())
    placeholder_rows = int(placeholder_counts.gt(0).sum())
    missing_placeholder_rows = int(
        (original_counts.gt(0) & placeholder_counts.eq(0)).sum()
    )
    empty_cleaned_rows = int(cleaned.str.strip().eq("").sum())

    report_lines = [
        "APACHEJIT STAGE-AWARE URL CLEANING AUDIT",
        "=" * 44,
        f"Dataset: {PARQUET_PATH}",
        f"Cleaner: {CLEANER_PATH}",
        f"Rows: {len(df):,}",
        "",
        "URL coverage",
        "-" * 44,
        f"Rows containing URL matches before cleaning: {original_url_rows:,}",
        f"Total URL matches before cleaning: {original_url_matches:,}",
        f"Rows containing residual URL matches after cleaning: {residual_url_rows:,}",
        f"Total residual URL matches after cleaning: {residual_url_matches:,}",
        f"Rows containing at least one [URL] placeholder: {placeholder_rows:,}",
        f"Total [URL] placeholder occurrences: {placeholder_total:,}",
        f"Original URL-containing rows without a final [URL] placeholder: {missing_placeholder_rows:,}",
        "",
        "URL-only messages",
        "-" * 44,
        f"Original URL-only messages: {int(url_only_mask.sum()):,}",
        f"URL-only messages correctly empty: {int(url_only_empty_mask.sum()):,}",
        f"URL-only messages with non-empty output: {int((url_only_mask & cleaned.str.strip().ne('')).sum()):,}",
        "",
        "Disappearance classification",
        "-" * 44,
    ]

    for category, count in sorted(category_counts.items()):
        report_lines.append(f"{category}: {count:,}")

    report_lines.extend(
        [
            "",
            "Cleaner consistency",
            "-" * 44,
            f"Rows where stage replay differs from clean_commit_message(): {replay_mismatch_count:,}",
            f"Rows where cleaner output differs from dataset output: {dataset_mismatch_count:,}",
            f"Rows with either kind of mismatch: {len(mismatch_df):,}",
            "",
            "Output health",
            "-" * 44,
            f"Empty cleaned messages: {empty_cleaned_rows:,}",
            f"Rows requiring manual review: {len(unexplained_df):,}",
            f"Unexplained examples saved: {len(unexplained_to_save):,}",
            f"Full disappearance classification: {CLASSIFICATION_PATH}",
            f"Unexplained examples: {UNEXPLAINED_PATH}",
            f"Cleaner mismatches: {MISMATCH_PATH}",
            "",
            "Interpretation",
            "-" * 44,
            "- A URL is considered accounted for when its disappearance is attributed to a specific cleaner stage.",
            "- URLs removed with metadata, code, non-prose, Markdown/template content, or URL-only output are reported separately.",
            "- Only unexplained or unclassified cases are exported for manual review.",
            "- Adjacent [URL] placeholders are not flagged: separate URLs may legitimately produce adjacent placeholders.",
            "- The audit reuses the preprocessing module's functions and compares replayed output with the cleaner and saved dataset.",
            "- This audit is read-only; it does not modify the dataset or preprocessing script.",
        ]
    )

    report = "\n".join(report_lines)
    REPORT_PATH.write_text(report, encoding="utf-8")

    print()
    print(report)
    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
