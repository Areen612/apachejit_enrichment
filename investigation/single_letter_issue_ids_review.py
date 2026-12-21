import re
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "apachejit_commit_messages_preprocessed.csv"
)

df = pd.read_csv(INPUT_FILE, low_memory=False)

pattern = re.compile(r"\b[A-Z]-\d+\b")

matches = []

for _, row in df.iterrows():
    message = str(row["commit_message"])
    identifiers = pattern.findall(message)

    if identifiers:
        matches.append({
            "commit_id": row["commit_id"],
            "project": row["project"],
            "identifiers": ", ".join(identifiers),
            "original_message": message,
        })

result = pd.DataFrame(matches)

print(f"Matching messages: {len(result)}")
print("\nIdentifier frequencies:")
print(
    result["identifiers"]
    .str.split(", ")
    .explode()
    .value_counts()
)

output = (
    PROJECT_ROOT
    / "outputs"
    / "investigation"
    / "single_letter_issue_ids_review.csv"
)

result.to_csv(output, index=False)
print(f"\nSaved to: {output}")