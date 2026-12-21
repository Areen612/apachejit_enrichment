
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "apachejit_commit_messages_preprocessed.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "investigation"
    / "remaining_issue_ids_review.csv"
)

TARGET_IDS = [
    "H-5438",
    "C-8789",
    "G-10964",
]

def main():
    df = pd.read_csv(INPUT_FILE, low_memory=False)

    required_columns = [
        "commit_id",
        "project",
        "buggy",
        "commit_message",
        "commit_message_clean",
    ]

    missing = set(required_columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    pattern = "|".join(TARGET_IDS)

    matches = df[
        df["commit_message"].fillna("").str.contains(
            pattern, case=False, regex=True
        )
    ].copy()

    matches["matched_identifier"] = matches[
        "commit_message"
    ].apply(
        lambda message: ", ".join(
            identifier
            for identifier in TARGET_IDS
            if identifier.lower() in str(message).lower()
        )
    )

    matches = matches[
        [
            "commit_id",
            "project",
            "buggy",
            "matched_identifier",
            "commit_message",
            "commit_message_clean",
        ]
    ]

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    matches.to_csv(OUTPUT_FILE, index=False)

    print(f"Total matching messages: {len(matches)}")
    print("\nOccurrences by identifier:")
    print(matches["matched_identifier"].value_counts())

    print("\nOriginal and cleaned messages:\n")

    for _, row in matches.iterrows():
        print("=" * 100)
        print(f"Commit: {row['commit_id']}")
        print(f"Project: {row['project']} | Buggy: {row['buggy']}")
        print(f"Identifier: {row['matched_identifier']}")
        print(f"\nORIGINAL:\n{row['commit_message']}")
        print(f"\nCLEANED:\n{row['commit_message_clean']}")

    print(f"\nReview CSV saved to:\n{OUTPUT_FILE}")


if __name__ == "__main__":
    main()
