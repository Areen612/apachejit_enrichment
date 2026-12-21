
"""
Validate semantic retention in preprocessed ApacheJIT commit messages.

Input:
    outputs/apachejit_commit_messages_preprocessed.parquet

Output:
    outputs/investigation/validate_cleaned_message_retention_review.csv

The script:
    1. Loads the already-preprocessed dataset.
    2. Checks the required columns.
    3. Divides original messages into short, medium, and long groups.
    4. Stratifies by project, buggy label, and message length.
    5. Selects a reproducible random sample.
    6. Exports original and cleaned messages side by side.
    7. Adds columns for manual semantic-retention assessment.

This script does not modify the dataset or production cleaner.
"""

from pathlib import Path
import argparse
import math

import pandas as pd


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_INPUT = (
    PROJECT_ROOT
    / "outputs"
    / "apachejit_commit_messages_preprocessed.csv"
)

DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "outputs"
    / "investigation"
    / "validate_cleaned_message_retention_review.csv"
)

RANDOM_SEED = 42
DEFAULT_SAMPLE_SIZE = 100

REQUIRED_COLUMNS = [
    "commit_id",
    "project",
    "buggy",
    "commit_message",
    "commit_message_clean",
]

REVIEW_COLUMNS = [
    "motivation_intent",
    "problem_defect",
    "expected_behavior_outcome",
    "affected_component_scope",
    "testing_validation",
]


# ==================================================
# 2. SAMPLE ALLOCATION
# ==================================================

def allocate_sample_counts(groups, sample_size):
    """
    Allocate sample counts proportionally across non-empty strata.

    Each stratum receives at least one observation when possible.
    Remaining observations are distributed proportionally to
    the number of available rows in each stratum.
    """

    sizes = groups.size().astype(int)
    total = int(sizes.sum())

    if sample_size >= total:
        return sizes.to_dict()

    if len(sizes) > sample_size:
        raise ValueError(
            f"There are {len(sizes)} non-empty strata but only "
            f"{sample_size} requested sample rows. Increase sample size."
        )

    allocation = {
        key: 1
        for key in sizes.index
    }

    remaining = sample_size - len(allocation)

    while remaining > 0:

        available = {
            key: int(size - allocation[key])
            for key, size in sizes.items()
            if allocation[key] < size
        }

        if not available:
            break

        total_available = sum(available.values())

        exact = {
            key: remaining * capacity / total_available
            for key, capacity in available.items()
        }

        additions = {
            key: min(
                available[key],
                math.floor(exact[key]),
            )
            for key in available
        }

        added = sum(additions.values())

        for key, count in additions.items():
            allocation[key] += count

        remaining -= added

        if remaining <= 0:
            break

        # Distribute remaining places using largest remainders.
        candidates = sorted(
            (
                key for key in available
                if allocation[key] < sizes[key]
            ),
            key=lambda key: (
                exact[key] - math.floor(exact[key])
            ),
            reverse=True,
        )

        if not candidates:
            break

        for key in candidates:
            if remaining == 0:
                break

            allocation[key] += 1
            remaining -= 1

    return allocation


# ==================================================
# 3. DATA VALIDATION
# ==================================================

def validate_dataset(df, input_path):
    """Validate the preprocessed dataset and required columns."""

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns in {input_path}: "
            f"{missing_columns}\n"
            f"Available columns: {list(df.columns)}"
        )

    if df["commit_id"].isna().any():
        raise ValueError(
            "The dataset contains missing commit_id values."
        )

    if df["commit_id"].duplicated().any():
        raise ValueError(
            "The dataset contains duplicate commit_id values. "
            "Unique commit identifiers are required for traceability."
        )

    if df["project"].isna().any():
        raise ValueError(
            "The dataset contains missing project values."
        )

    if df["buggy"].isna().any():
        raise ValueError(
            "The dataset contains missing buggy labels."
        )

    if df["commit_message"].isna().all():
        raise ValueError(
            "All original commit messages are missing."
        )

    if df["commit_message_clean"].isna().all():
        raise ValueError(
            "All cleaned commit messages are missing."
        )


# ==================================================
# 4. MESSAGE LENGTH GROUPS
# ==================================================

def assign_length_bands(df):
    """
    Divide messages into short, medium, and long groups.

    Bands are based on original message character lengths,
    using dataset-wide tertiles.
    """

    df = df.copy()

    original_lengths = (
        df["commit_message"]
        .fillna("")
        .astype(str)
        .str.len()
    )

    # Rank first to handle duplicate length values safely.
    df["original_length"] = original_lengths

    df["message_length_band"] = pd.qcut(
        original_lengths.rank(method="first"),
        q=3,
        labels=["short", "medium", "long"],
    )

    return df


# ==================================================
# 5. STRATIFIED SAMPLING
# ==================================================

def create_stratified_sample(df, sample_size):
    """
    Sample across project, buggy label, and message-length band.
    """

    strata_columns = [
        "project",
        "buggy",
        "message_length_band",
    ]

    grouped = df.groupby(
        strata_columns,
        observed=True,
        dropna=False,
    )

    actual_sample_size = min(
        sample_size,
        len(df),
    )

    allocations = allocate_sample_counts(
        grouped,
        actual_sample_size,
    )

    sampled_parts = []

    for stratum, group in grouped:

        count = allocations[stratum]

        sampled_parts.append(
            group.sample(
                n=count,
                random_state=RANDOM_SEED,
            )
        )

    sample = pd.concat(
        sampled_parts,
        ignore_index=True,
    )

    sample = sample.sample(
        frac=1,
        random_state=RANDOM_SEED,
    ).reset_index(drop=True)

    return sample


# ==================================================
# 6. REVIEW FILE GENERATION
# ==================================================

def create_review_file(sample):
    """Prepare the manual semantic-retention review columns."""

    output = pd.DataFrame({
        "review_id": range(1, len(sample) + 1),
        "commit_id": sample["commit_id"].values,
        "project": sample["project"].values,
        "buggy_label": sample["buggy"].values,
        "message_length_band": (
            sample["message_length_band"].astype(str).values
        ),
        "original_length": sample["original_length"].values,
        "cleaned_length": (
            sample["commit_message_clean"]
            .fillna("")
            .astype(str)
            .str.len()
            .values
        ),
        "original_message": (
            sample["commit_message"].fillna("").values
        ),
        "cleaned_message": (
            sample["commit_message_clean"].fillna("").values
        ),
    })

    output["characters_removed"] = (
        output["original_length"] - output["cleaned_length"]
    )

    output["reduction_percentage"] = (
        output["characters_removed"]
        / output["original_length"].replace(0, pd.NA)
        * 100
    ).round(2)

    # Manual assessment fields.
    for column in REVIEW_COLUMNS:
        output[column] = ""

    output["overall_retention_assessment"] = ""
    output["removed_meaningful_information"] = ""
    output["review_notes"] = ""

    return output


# ==================================================
# 7. MAIN
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Create a stratified manual review sample "
            "for commit-message semantic retention."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Preprocessed Parquet dataset.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output CSV review file.",
    )

    parser.add_argument(
        "--sample-size",
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help="Target sample size. Default: 100.",
    )

    args = parser.parse_args()

    if args.sample_size <= 0:
        raise ValueError(
            "--sample-size must be greater than zero."
        )

    if not args.input.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {args.input}"
        )

    print("\nLOADING PREPROCESSED DATASET")
    print("=" * 65)

    df = pd.read_csv(
        args.input,
        low_memory=False,
    )

    print(f"Dataset shape: {df.shape}")

    validate_dataset(df, args.input)

    print("Dataset validation passed.")

    # Exclude rows without usable original or cleaned messages.
    df = df.copy()

    df["commit_message"] = (
        df["commit_message"].fillna("").astype(str)
    )

    df["commit_message_clean"] = (
        df["commit_message_clean"].fillna("").astype(str)
    )

    df = df[
        (df["commit_message"].str.strip() != "")
        | (df["commit_message_clean"].str.strip() != "")
    ].copy()

    if df.empty:
        raise ValueError(
            "No usable commit messages remain after filtering."
        )

    # Assign short, medium, and long groups.
    df = assign_length_bands(df)

    # Generate stratified sample.
    sample = create_stratified_sample(
        df,
        args.sample_size,
    )

    # Prepare manual review CSV.
    review_df = create_review_file(sample)

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    review_df.to_csv(
        args.output,
        index=False,
        encoding="utf-8",
    )

    # ==================================================
    # 8. SUMMARY
    # ==================================================

    print("\nPRIORITY 2 REVIEW SAMPLE")
    print("=" * 65)

    print(f"Input rows:       {len(df):,}")
    print(f"Eligible rows:    {len(df):,}")
    print(f"Sample rows:      {len(review_df):,}")
    print(f"Projects covered: {review_df['project'].nunique()}")

    print("\nDistribution by project, label, and length:")

    distribution = (
        review_df.groupby(
            [
                "project",
                "buggy_label",
                "message_length_band",
            ],
            observed=True,
        )
        .size()
        .unstack(
            ["buggy_label", "message_length_band"],
            fill_value=0,
        )
    )

    print(distribution.to_string())

    print("\nLabel distribution:")
    print(
        review_df["buggy_label"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nLength-band distribution:")
    print(
        review_df["message_length_band"]
        .value_counts()
        .to_string()
    )

    print("\nReview CSV created:")
    print(args.output)

    print("\n" + "=" * 65)
    print("VALIDATION SAMPLE GENERATION COMPLETED.")


if __name__ == "__main__":
    main()
