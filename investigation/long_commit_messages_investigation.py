
"""
Investigate long ApacheJIT commit messages.

Input (Parquet preferred, with CSV fallback):
    outputs/apachejit_commit_messages_preprocessed.parquet
    outputs/apachejit_commit_messages_preprocessed.csv

Outputs:
    outputs/investigation/baseline_long_messages.csv
    outputs/investigation/baseline_long_messages.txt
"""

import re
import sys
from pathlib import Path

import pandas as pd

# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT.parent) not in sys.path:
    # The flat repository is executed directly from its root, so Python does
    # not otherwise expose the parent needed for the project package import.
    sys.path.insert(0, str(PROJECT_ROOT.parent))

from apachejit_enrichment.experiment.preprocess_commit_messages import (
    CLEAN_COLUMN,
    preprocess_dataframe,
)


OUTPUT_DIR = PROJECT_ROOT / "outputs"
INVESTIGATION_DIR = OUTPUT_DIR / "investigation"

INPUT_PATH = (
    OUTPUT_DIR / "apachejit_commit_messages_preprocessed.parquet"
)

CSV_INPUT_PATH = (
    OUTPUT_DIR / "apachejit_commit_messages_preprocessed.csv"
)

REPORT_PATH = (
    INVESTIGATION_DIR / "baseline_long_messages.csv"
)

SAMPLES_PATH = (
    INVESTIGATION_DIR / "baseline_long_messages.txt"
)

TOP_N = 30


# ==================================================
# 2. PATTERNS TO INVESTIGATE
# ==================================================

PATTERNS = {
    "markdown_code_blocks": (
        r"```[\s\S]*?```"
    ),

    "inline_code": (
        r"`[^`\n]+`"
    ),

    "stack_trace": (
        r"(?im)^\s*at\s+[\w.$<>]+\([^)]*\)"
    ),

    "diff_lines": (
        r"(?m)^\s*(?:\+\+\+|---|@@|diff --git)"
    ),

    "code_like_lines": (
        r"(?m)^\s*(?:public |private |protected |"
        r"class |def |function |import |package |"
        r"return |const |var |let |if\s*\(|"
        r"for\s*\(|while\s*\()"
    ),

    "pull_request_headings": (
        r"(?im)^#{1,6}\s+"
    ),

    "bullet_lines": (
        r"(?m)^\s*(?:[-*+])\s+"
    ),

    "numbered_lists": (
        r"(?m)^\s*\d+[.)]\s+"
    ),

    "urls": (
        r"https?://\S+"
    ),

    "email_metadata": (
        r"(?im)^(?:Signed-off-by|Co-authored-by|"
        r"Reviewed-by|Acked-by):.*$"
    ),
}


# ==================================================
# 3. HELPER FUNCTIONS
# ==================================================

def count_matches(pattern, text):

    return len(
        re.findall(pattern, text)
    )


def count_words(text):

    return len(
        re.findall(r"\b[\w'-]+\b", text)
    )


def inspect_message(message):

    message = str(message)

    result = {
        "char_length": len(message),
        "word_count": count_words(message),
        "line_count": len(message.splitlines()),
    }

    for name, pattern in PATTERNS.items():

        result[name] = count_matches(
            pattern,
            message,
        )

    result["has_pull_request_sections"] = any(
        heading in message.lower()
        for heading in [
            "what changes were proposed",
            "why are the changes needed",
            "how was this patch tested",
            "how was this tested",
            "what is this pr for",
            "does this pr introduce",
            "how to verify",
        ]
    )

    result["has_code_fence"] = "```" in message

    result["has_stack_trace"] = (
        result["stack_trace"] > 0
    )

    result["has_diff"] = (
        result["diff_lines"] > 0
    )

    return result


# ==================================================
# 4. LOAD DATA
# ==================================================

def load_input_dataset():
    """Load Parquet when available, falling back to the paired CSV artifact."""

    if not INPUT_PATH.exists():
        if not CSV_INPUT_PATH.exists():
            raise FileNotFoundError(
                "Could not find the preprocessed dataset. Expected one of:\n"
                f"  {INPUT_PATH}\n  {CSV_INPUT_PATH}"
            )

        print(f"Parquet input not found; loading CSV: {CSV_INPUT_PATH}")
        return pd.read_csv(CSV_INPUT_PATH, low_memory=False), CSV_INPUT_PATH

    try:
        return pd.read_parquet(INPUT_PATH), INPUT_PATH
    except Exception as parquet_error:
        if not CSV_INPUT_PATH.exists():
            raise RuntimeError(
                f"Could not read Parquet input: {INPUT_PATH}. No paired CSV "
                f"fallback exists at {CSV_INPUT_PATH}."
            ) from parquet_error

        print(
            f"Warning: could not read Parquet input ({parquet_error}). "
            f"Falling back to CSV: {CSV_INPUT_PATH}"
        )
        try:
            return pd.read_csv(CSV_INPUT_PATH, low_memory=False), CSV_INPUT_PATH
        except Exception as csv_error:
            raise RuntimeError(
                f"Could not read either input dataset. Parquet: {INPUT_PATH}; "
                f"CSV: {CSV_INPUT_PATH}"
            ) from csv_error

print("Loading dataset...")

INVESTIGATION_DIR.mkdir(parents=True, exist_ok=True)
df, source_path = load_input_dataset()
print(f"Loaded input: {source_path}")

# Recompute cleaned messages through the production pipeline rather than
# trusting a possibly stale cleaned column in the input artifact.
df = preprocess_dataframe(df)

print("Dataset shape:", df.shape)

if CLEAN_COLUMN not in df.columns:
    raise ValueError(
        f"Missing column: {CLEAN_COLUMN}"
    )


# ==================================================
# 5. CALCULATE MESSAGE STATISTICS
# ==================================================

print("\nAnalyzing messages...")

analysis = pd.DataFrame(
    df[CLEAN_COLUMN].fillna("").apply(inspect_message).tolist(),
    index=df.index,
)

df = pd.concat(
    [df, analysis],
    axis=1,
)


# ==================================================
# 6. LENGTH DISTRIBUTION
# ==================================================

print("\nMESSAGE LENGTH DISTRIBUTION")
print("=" * 75)

print(
    df[
        ["char_length", "word_count", "line_count"]
    ]
    .describe(
        percentiles=[
            .50, .75, .90, .95, .99, .999
        ]
    )
    .round(2)
)


# ==================================================
# 7. STRUCTURAL FREQUENCIES
# ==================================================

print("\nMESSAGE STRUCTURE FREQUENCIES")
print("=" * 75)

structure_columns = list(PATTERNS.keys()) + [
    "has_pull_request_sections",
    "has_code_fence",
    "has_stack_trace",
    "has_diff",
]

for column in structure_columns:

    count = df[column].sum()

    print(
        f"{column:35s}: "
        f"{count:>8,} "
        f"({count / len(df) * 100:6.2f}%)"
    )


# ==================================================
# 8. LONGEST MESSAGES
# ==================================================

longest = df.nlargest(
    TOP_N,
    "word_count",
)

print("\nLONGEST MESSAGES")
print("=" * 75)

with open(
    SAMPLES_PATH,
    "w",
    encoding="utf-8",
) as output:

    for rank, (index, row) in enumerate(
        longest.iterrows(),
        start=1,
    ):

        message = row[CLEAN_COLUMN]

        print("\n" + "=" * 75)
        print(f"RANK: {rank}")

        print("Project:", row["project"])
        print("Commit:", row["commit_id"])
        print("Buggy:", row["buggy"])

        print("Words:", row["word_count"])
        print("Characters:", row["char_length"])
        print("Lines:", row["line_count"])

        print(
            "Code blocks:",
            row["markdown_code_blocks"],
        )

        print(
            "Stack traces:",
            row["stack_trace"],
        )

        print(
            "Diff lines:",
            row["diff_lines"],
        )

        print(
            "PR sections:",
            row["has_pull_request_sections"],
        )

        print("\nMESSAGE:\n")

        print(message[:6000])

        if len(message) > 6000:
            print("\n... [TRUNCATED FOR DISPLAY ONLY]")

        output.write(
            "\n" + "=" * 90 + "\n"
        )

        output.write(
            f"RANK: {rank}\n"
            f"PROJECT: {row['project']}\n"
            f"COMMIT: {row['commit_id']}\n"
            f"BUGGY: {row['buggy']}\n"
            f"WORDS: {row['word_count']}\n"
            f"CHARACTERS: {row['char_length']}\n"
        )

        output.write("\n" + message + "\n")


# ==================================================
# 9. SAVE INVESTIGATION REPORT
# ==================================================

report_columns = [
    "commit_id",
    "project",
    "buggy",
    "char_length",
    "word_count",
    "line_count",
] + structure_columns

df[report_columns].to_csv(
    REPORT_PATH,
    index=False,
)

print("\nINVESTIGATION COMPLETED")
print("=" * 75)

print("Report:", REPORT_PATH)
print("Long message samples:", SAMPLES_PATH)
