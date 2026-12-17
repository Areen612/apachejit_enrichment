
"""
ApacheJIT Commit Message Preprocessing
======================================

Full dataset input:
    outputs/apachejit_enriched_v2.parquet

Full dataset outputs:
    outputs/apachejit_commit_messages_preprocessed.parquet
    outputs/apachejit_commit_messages_preprocessed.csv

Sample input:
    outputs/samples/apachejit_enriched_v2_sample_150.csv

Sample output:
    outputs/samples/apachejit_commit_messages_preprocessed_sample_150.csv

The original commit_message column is preserved.
Cleaned messages are stored in commit_message_clean.
"""

import argparse
import re
import unicodedata
from pathlib import Path

import pandas as pd


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent

OUTPUT_DIR = PROJECT_ROOT / "outputs"
SAMPLES_DIR = OUTPUT_DIR / "samples"

# Full dataset
FULL_INPUT_PATH = OUTPUT_DIR / "apachejit_enriched_v2.parquet"

FULL_PARQUET_OUTPUT = (
    OUTPUT_DIR / "apachejit_commit_messages_preprocessed.parquet"
)

FULL_CSV_OUTPUT = (
    OUTPUT_DIR / "apachejit_commit_messages_preprocessed.csv"
)

# Existing 150-row sample
SAMPLE_INPUT_PATH = (
    SAMPLES_DIR / "apachejit_enriched_v2_sample_150.csv"
)

SAMPLE_CSV_OUTPUT = (
    SAMPLES_DIR
    / "apachejit_commit_messages_preprocessed_sample_150.csv"
)

MESSAGE_COLUMN = "commit_message"
PROJECT_COLUMN = "project"
CLEAN_COLUMN = "commit_message_clean"


# ==================================================
# 2. REGULAR EXPRESSIONS
# ==================================================

ISSUE_PATTERN = re.compile(
    r"\b[A-Z][A-Z0-9]+-\d+\b",
    re.IGNORECASE,
)

URL_PATTERN = re.compile(
    r"""
    \b
    (?:
        https?://
        |
        www\.
    )
    [^\s<>"']+
    """,
    flags=re.IGNORECASE | re.VERBOSE,
)

EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

METADATA_PATTERNS = [
    re.compile(r"^\s*git-svn-id\s*:.*$", re.IGNORECASE),
    re.compile(r"^\s*Signed-off-by\s*:.*$", re.IGNORECASE),
    re.compile(r"^\s*Co-authored-by\s*:.*$", re.IGNORECASE),
    re.compile(r"^\s*Reviewed-by\s*:.*$", re.IGNORECASE),
    re.compile(r"^\s*Change-Id\s*:.*$", re.IGNORECASE),
    re.compile(r"^\s*Differential Revision\s*:.*$", re.IGNORECASE),
]


# ==================================================
# 3. METADATA DETECTION
# ==================================================

def is_metadata_line(line: str) -> bool:
    """Check whether a line is a recognized metadata trailer."""

    return any(
        pattern.match(line)
        for pattern in METADATA_PATTERNS
    )


# ==================================================
# 4. COMMIT MESSAGE CLEANING
# ==================================================

def clean_commit_message(value) -> str:

    # Handle missing values
    if pd.isna(value):
        return ""

    text = str(value)

    # Normalize Unicode
    text = unicodedata.normalize("NFKC", text)

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove invisible control and formatting characters
    text = "".join(
        char
        for char in text
        if char in "\n\t"
        or unicodedata.category(char) not in {"Cc", "Cf"}
    )

    # Extract issue IDs before removing URLs
    issue_ids = ISSUE_PATTERN.findall(text)

    # Remove recognized metadata lines
    lines = text.split("\n")

    cleaned_lines = [
        line
        for line in lines
        if not is_metadata_line(line)
    ]

    text = "\n".join(cleaned_lines)

    # Remove email addresses
    text = EMAIL_PATTERN.sub(" ", text)

    # Remove URLs
    text = URL_PATTERN.sub(" ", text)

    # Normalize whitespace while preserving paragraph boundaries
    normalized_lines = []

    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line).strip()

        if line:
            normalized_lines.append(line)

    text = "\n".join(normalized_lines)

    # Restore issue IDs found in removed URLs
    existing_ids = {
        match.upper()
        for match in ISSUE_PATTERN.findall(text)
    }

    missing_ids = [
        issue_id.upper()
        for issue_id in issue_ids
        if issue_id.upper() not in existing_ids
    ]

    if missing_ids:
        text = " ".join(
            part
            for part in [text, *dict.fromkeys(missing_ids)]
            if part
        )

    return text.strip()


# ==================================================
# 5. UNIT TESTS
# ==================================================

def run_tests():

    test_messages = [
        (
            "Fix bug in parser. "
            "https://issues.apache.org/jira/browse/GROOVY-41",
            "Fix bug in parser. GROOVY-41",
        ),
        (
            "Fixing some debug stuff.\n\n"
            "git-svn-id: http://svn.codehaus.org/groovy/trunk@50 abc123",
            "Fixing some debug stuff.",
        ),
        (
            "Fix null handling.\n\n"
            "Signed-off-by: Developer <dev@example.com>",
            "Fix null handling.",
        ),
        (
            "Backend borks on && binary op.\n\n"
            "See GROOVY-41 for details.",
            "Backend borks on && binary op.\nSee GROOVY-41 for details.",
        ),
        (
            "https://issues.apache.org/jira/browse/AMQ-4909",
            "AMQ-4909",
        ),
        (
            "Do not remove this functionality!",
            "Do not remove this functionality!",
        ),
    ]

    print("\nRUNNING PREPROCESSING TESTS")
    print("=" * 65)

    passed = 0

    for index, (original, expected) in enumerate(
        test_messages,
        start=1,
    ):

        actual = clean_commit_message(original)
        success = actual == expected

        if success:
            passed += 1

        print(f"\nTest {index}: {'PASSED' if success else 'FAILED'}")
        print(f"Expected: {repr(expected)}")
        print(f"Actual:   {repr(actual)}")

    print("\n" + "=" * 65)
    print(f"Tests passed: {passed}/{len(test_messages)}")

    if passed != len(test_messages):
        raise AssertionError(
            "Some preprocessing tests failed."
        )

    print("All preprocessing tests passed.")


# ==================================================
# 6. DATASET VALIDATION
# ==================================================

def validate_input_dataset(df: pd.DataFrame, source: Path):

    required_columns = [
        MESSAGE_COLUMN,
        PROJECT_COLUMN,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns in {source}: {missing_columns}"
        )

    if CLEAN_COLUMN in df.columns:
        raise ValueError(
            f"Column '{CLEAN_COLUMN}' already exists in {source}."
        )


# ==================================================
# 7. PREPROCESSING FUNCTION
# ==================================================

def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Add the cleaned commit message column."""

    df = df.copy()

    df[CLEAN_COLUMN] = df[MESSAGE_COLUMN].apply(
        clean_commit_message
    )

    return df


# ==================================================
# 8. SUMMARY REPORT
# ==================================================

def print_summary(df: pd.DataFrame, dataset_name: str):

    original = df[MESSAGE_COLUMN]
    cleaned = df[CLEAN_COLUMN]

    summary = {
        "Rows": len(df),
        "Projects": df[PROJECT_COLUMN].nunique(),
        "Missing original messages": int(original.isna().sum()),
        "Empty original messages": int(
            (original.fillna("").astype(str).str.strip() == "").sum()
        ),
        "Empty cleaned messages": int(
            (cleaned.str.strip() == "").sum()
        ),
        "URLs found": int(
            original.fillna("").astype(str)
            .str.count(URL_PATTERN).sum()
        ),
        "Emails found": int(
            original.fillna("").astype(str)
            .str.count(EMAIL_PATTERN).sum()
        ),
    }

    print(f"\n{dataset_name} SUMMARY")
    print("=" * 65)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("=" * 65)


# ==================================================
# 9. FULL DATASET PROCESSING
# ==================================================

def preprocess_full_dataset():

    if not FULL_INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Full input dataset not found: {FULL_INPUT_PATH}"
        )

    print("\nLOADING FULL DATASET")

    df = pd.read_parquet(FULL_INPUT_PATH)

    print(f"Original shape: {df.shape}")

    validate_input_dataset(df, FULL_INPUT_PATH)

    processed_df = preprocess_dataframe(df)

    # Save Parquet
    processed_df.to_parquet(
        FULL_PARQUET_OUTPUT,
        index=False,
    )

    # Save CSV
    processed_df.to_csv(
        FULL_CSV_OUTPUT,
        index=False,
        encoding="utf-8",
    )

    print_summary(processed_df, "FULL DATASET")

    print("Full dataset outputs:")
    print(f"Parquet: {FULL_PARQUET_OUTPUT}")
    print(f"CSV:     {FULL_CSV_OUTPUT}")


# ==================================================
# 10. SAMPLE DATASET PROCESSING
# ==================================================

def preprocess_sample_dataset():

    if not SAMPLE_INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Sample input dataset not found: {SAMPLE_INPUT_PATH}"
        )

    print("\nLOADING EXISTING SAMPLE DATASET")

    df = pd.read_csv(SAMPLE_INPUT_PATH)

    print(f"Original shape: {df.shape}")

    validate_input_dataset(df, SAMPLE_INPUT_PATH)

    # Verify sample size
    if len(df) != 150:
        raise ValueError(
            f"Expected 150 sample rows, found {len(df)}."
        )

    # Verify project distribution
    project_counts = df[PROJECT_COLUMN].value_counts()

    print("\nSAMPLE PROJECT DISTRIBUTION")
    print("=" * 65)
    print(project_counts.to_string())
    print("=" * 65)

    invalid_projects = project_counts[project_counts != 10]

    if not invalid_projects.empty:
        raise ValueError(
            "Expected exactly 10 rows per project.\n"
            f"Projects with incorrect counts:\n{invalid_projects}"
        )

    print(
        f"Validated: {df[PROJECT_COLUMN].nunique()} projects, "
        "10 rows per project."
    )

    # Apply the same cleaning function
    processed_df = preprocess_dataframe(df)

    # Save sample CSV
    SAMPLES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    processed_df.to_csv(
        SAMPLE_CSV_OUTPUT,
        index=False,
        encoding="utf-8",
    )

    print_summary(processed_df, "SAMPLE DATASET")

    print(f"Sample CSV: {SAMPLE_CSV_OUTPUT}")


# ==================================================
# 11. MAIN
# ==================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="ApacheJIT commit message preprocessing"
    )

    parser.add_argument(
        "--test-only",
        action="store_true",
        help="Run unit tests without processing datasets",
    )

    args = parser.parse_args()

    run_tests()

    if not args.test_only:
        preprocess_full_dataset()
        preprocess_sample_dataset()

        print("\nALL PREPROCESSING TASKS COMPLETED.")