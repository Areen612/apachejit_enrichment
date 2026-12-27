"""
Read-only investigation of issue-ID recognition in ApacheJIT.

Investigates:
- Current regex matches
- Prefix and identifier frequencies
- Project-level distributions
- Technical expressions and version references
- Branch-related contexts
- Potential single-letter issue IDs

Does not modify the production cleaner or dataset.
"""

import re
from pathlib import Path

import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

DATA_PATH = Path(
    "outputs/investigation/commit_message_final_analysis.parquet"
)

OUTPUT_DIR = Path(
    "outputs/investigation/issue_id_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact current production issue-ID regex
ISSUE_PATTERN = re.compile(
    r"\b[A-Z][A-Z0-9]+-\d+\b",
    re.IGNORECASE
)

# Broader pattern used ONLY to investigate missed candidates
SINGLE_LETTER_PATTERN = re.compile(
    r"\b[A-Z]-\d+\b",
    re.IGNORECASE
)

CONTEXT_WINDOW = 100
SAMPLES_PER_PREFIX = 20
RANDOM_STATE = 42

# Investigation hints, NOT proposed production exclusions.
TECHNICAL_PREFIX_HINTS = {
    "UTF", "ASCII", "ISO", "SHA", "SHA1", "SHA2",
    "MD", "AES", "RSA", "TLS", "SSL", "HTTP",
    "HTTP2", "IP", "IPV", "TCP", "UDP", "AMQP",
    "CDH", "JDK", "JRE", "JAVA", "PYTHON",
    "PRE", "POST", "RFC", "IEEE", "POSIX",
    "X86", "ARM", "BASE", "UCS", "GB",
    "CP", "WINDOWS", "UNICODE"
}

BRANCH_CONTEXT_PATTERN = re.compile(
    r"\b(?:merge|branch|release|sprint|"
    r"cherry[- ]pick(?:ed)?|backport)\b",
    re.IGNORECASE
)

URL_PATTERN = re.compile(
    r"""\b(?:https?://|www\.)[^\s<>"')\]]+""",
    re.IGNORECASE
)

EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@"
    r"[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)


# ============================================================
# 2. Helper functions
# ============================================================

def get_case_type(identifier):
    prefix = identifier.rsplit("-", 1)[0]

    if prefix.isupper():
        return "uppercase"

    if prefix.islower():
        return "lowercase"

    return "mixed_case"


def overlaps_span(start, end, spans):
    return any(
        start < span_end and end > span_start
        for span_start, span_end in spans
    )


def get_context_flags(text, match, prefix):
    """
    Return overlapping contextual hints.

    These are investigation flags, not semantic classifications.
    """

    start, end = match.span()

    before = text[max(0, start - CONTEXT_WINDOW):start]
    after = text[end:end + CONTEXT_WINDOW]

    context = before + match.group() + after

    url_spans = [
        item.span()
        for item in URL_PATTERN.finditer(text)
    ]

    email_spans = [
        item.span()
        for item in EMAIL_PATTERN.finditer(text)
    ]

    return {
        "technical_prefix_hint":
            prefix in TECHNICAL_PREFIX_HINTS,

        "followed_by_version_suffix":
            bool(re.match(r"\.\d+", after)),

        "preceded_by_hyphen":
            before.endswith("-"),

        "followed_by_hyphen":
            after.startswith("-"),

        "branch_context":
            bool(BRANCH_CONTEXT_PATTERN.search(context)),

        "inside_url":
            overlaps_span(start, end, url_spans),

        "inside_email":
            overlaps_span(start, end, email_spans),
    }


def build_record(row, text, cleaned, match):
    identifier = match.group()
    prefix = identifier.rsplit("-", 1)[0].upper()

    start, end = match.span()

    flags = get_context_flags(
        text, match, prefix
    )

    return {
        "project": row.project,
        "commit_id": row.commit_id,
        "buggy": row.buggy,

        "matched_identifier": identifier,
        "normalized_identifier": identifier.upper(),
        "prefix": prefix,
        "case_type": get_case_type(identifier),

        "match_start": start,
        "match_end": end,
        "identifier_length": len(identifier),

        "context_before":
            text[max(0, start - CONTEXT_WINDOW):start],

        "context_after":
            text[end:end + CONTEXT_WINDOW],

        "context":
            text[
                max(0, start - CONTEXT_WINDOW):
                end + CONTEXT_WINDOW
            ],

        **flags,

        # Message-level evidence, not proof of an
        # individual occurrence's replacement.
        "cleaned_has_issue_placeholder":
            "[ISSUE]" in cleaned,

        "cleaned_contains_exact_identifier":
            identifier in cleaned,

        "cleaned_issue_placeholder_count":
            cleaned.count("[ISSUE]"),

        "original_message": text,
        "cleaned_message": cleaned,
    }


# ============================================================
# 3. Load and validate dataset
# ============================================================

df = pd.read_parquet(DATA_PATH)

required_columns = {
    "project",
    "commit_id",
    "buggy",
    "commit_message",
    "commit_message_clean",
}

missing_columns = required_columns - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if df[["project", "commit_id"]].isna().any().any():
    raise ValueError("Missing commit keys detected.")

if df.duplicated(["project", "commit_id"]).any():
    raise ValueError("Duplicate commit keys detected.")

print("=" * 80)
print("APACHEJIT ISSUE-ID INVESTIGATION")
print("=" * 80)

print(f"Dataset: {DATA_PATH}")
print(f"Total commits: {len(df):,}")
print(f"Projects: {df['project'].nunique()}")
print(f"Current regex: {ISSUE_PATTERN.pattern}")
print(f"Regex flags: {ISSUE_PATTERN.flags}")


# ============================================================
# 4. Extract every regex occurrence
# ============================================================

records = []
single_letter_records = []

for row in df.itertuples(index=False):

    original = (
        ""
        if pd.isna(row.commit_message)
        else str(row.commit_message)
    )

    cleaned = (
        ""
        if pd.isna(row.commit_message_clean)
        else str(row.commit_message_clean)
    )

    for match in ISSUE_PATTERN.finditer(original):
        records.append(
            build_record(row, original, cleaned, match)
        )

    for match in SINGLE_LETTER_PATTERN.finditer(original):
        single_letter_records.append(
            build_record(row, original, cleaned, match)
        )

matches = pd.DataFrame(records)

if matches.empty:
    raise RuntimeError("No issue-pattern matches found.")

single_letter = pd.DataFrame(
    single_letter_records,
    columns=matches.columns
)

# Unique commit keys used for message-level counting
matches["message_key"] = list(
    zip(matches["project"], matches["commit_id"])
)

single_letter["message_key"] = list(
    zip(single_letter["project"], single_letter["commit_id"])
)

print("\n" + "=" * 80)
print("1. OVERALL MATCH STATISTICS")
print("=" * 80)

print(f"Regex occurrences: {len(matches):,}")

print(
    "Messages containing regex matches:",
    f"{matches['message_key'].nunique():,}"
)

print(f"Unique prefixes: {matches['prefix'].nunique():,}")

print(
    "Unique normalized identifiers:",
    f"{matches['normalized_identifier'].nunique():,}"
)

print(
    "Single-letter candidate occurrences:",
    f"{len(single_letter):,}"
)

print("\nCase distribution:")
print(matches["case_type"].value_counts().to_string())


# ============================================================
# 5. Prefix-level summary
# ============================================================

prefix_summary = (
    matches.groupby("prefix")
    .agg(
        occurrences=("matched_identifier", "size"),
        unique_identifiers=("normalized_identifier", "nunique"),
        affected_messages=("message_key", "nunique"),
        projects=("project", "nunique"),

        uppercase_matches=(
            "case_type",
            lambda s: (s == "uppercase").sum()
        ),

        lowercase_matches=(
            "case_type",
            lambda s: (s == "lowercase").sum()
        ),

        mixed_case_matches=(
            "case_type",
            lambda s: (s == "mixed_case").sum()
        ),

        technical_hint_matches=(
            "technical_prefix_hint", "sum"
        ),

        version_suffix_matches=(
            "followed_by_version_suffix", "sum"
        ),

        preceding_hyphen_matches=(
            "preceded_by_hyphen", "sum"
        ),

        following_hyphen_matches=(
            "followed_by_hyphen", "sum"
        ),

        branch_context_matches=(
            "branch_context", "sum"
        ),

        inside_url_matches=("inside_url", "sum"),
        inside_email_matches=("inside_email", "sum"),
    )
    .reset_index()
    .sort_values("occurrences", ascending=False)
)

prefix_summary["occurrence_percentage"] = (
    prefix_summary["occurrences"] / len(matches) * 100
)

prefix_summary.to_csv(
    OUTPUT_DIR / "prefix_summary.csv",
    index=False
)

print("\n" + "=" * 80)
print("2. COMPLETE PREFIX SUMMARY")
print("=" * 80)

print(prefix_summary.to_string(index=False))


# ============================================================
# 6. Prefix distribution across projects
# ============================================================

project_prefix = (
    matches.groupby(["project", "prefix"])
    .agg(
        occurrences=("matched_identifier", "size"),
        affected_messages=("message_key", "nunique"),
        unique_identifiers=("normalized_identifier", "nunique")
    )
    .reset_index()
    .sort_values(
        ["project", "occurrences"],
        ascending=[True, False]
    )
)

project_prefix.to_csv(
    OUTPUT_DIR / "project_prefix_summary.csv",
    index=False
)

prefix_matrix = pd.crosstab(
    matches["prefix"],
    matches["project"]
)

prefix_matrix.to_csv(
    OUTPUT_DIR / "prefix_project_matrix.csv"
)


# ============================================================
# 7. Exact identifier frequencies
# ============================================================

identifier_summary = (
    matches.groupby(["prefix", "normalized_identifier"])
    .agg(
        occurrences=("matched_identifier", "size"),
        affected_messages=("message_key", "nunique"),
        projects=("project", "nunique")
    )
    .reset_index()
    .sort_values("occurrences", ascending=False)
)

identifier_summary.to_csv(
    OUTPUT_DIR / "identifier_frequencies.csv",
    index=False
)


# ============================================================
# 8. Contextual investigation subsets
# ============================================================

flag_columns = [
    "technical_prefix_hint",
    "followed_by_version_suffix",
    "preceded_by_hyphen",
    "followed_by_hyphen",
    "branch_context",
    "inside_url",
    "inside_email",
]

print("\n" + "=" * 80)
print("3. CONTEXTUAL FLAGS")
print("=" * 80)

flag_summary = []

for flag in flag_columns:

    subset = matches[matches[flag]].copy()

    subset.drop(columns="message_key").to_csv(
        OUTPUT_DIR / f"{flag}_matches.csv",
        index=False
    )

    flag_summary.append({
        "flag": flag,
        "occurrences": len(subset),
        "affected_messages":
            subset["message_key"].nunique()
    })

    print(
        f"{flag}: "
        f"{len(subset):,} occurrences, "
        f"{subset['message_key'].nunique():,} messages"
    )

pd.DataFrame(flag_summary).to_csv(
    OUTPUT_DIR / "context_flag_summary.csv",
    index=False
)

# These flags identify candidates requiring review.
# They do not establish that a match is a false positive.

review_flags = [
    "technical_prefix_hint",
    "followed_by_version_suffix",
    "preceded_by_hyphen",
    "followed_by_hyphen",
    "branch_context",
]

review_candidates = matches[
    matches[review_flags].any(axis=1)
].copy()

review_candidates["review_status"] = "unreviewed"
review_candidates["review_notes"] = ""

review_candidates.drop(columns="message_key").to_csv(
    OUTPUT_DIR / "contextual_review_candidates.csv",
    index=False
)


# ============================================================
# 9. Representative examples for every prefix
# ============================================================

sample_groups = []

for prefix, group in matches.groupby("prefix"):

    # Prefer diversity of identifiers rather than
    # repeatedly sampling the most frequent identifier.
    distinct = (
        group.sample(frac=1, random_state=RANDOM_STATE)
        .drop_duplicates("normalized_identifier")
    )

    sample = distinct.head(SAMPLES_PER_PREFIX)

    sample_groups.append(sample)

prefix_examples = pd.concat(
    sample_groups,
    ignore_index=True
)

prefix_examples["review_status"] = "unreviewed"
prefix_examples["review_notes"] = ""

prefix_examples.drop(columns="message_key").to_csv(
    OUTPUT_DIR / "prefix_review_examples.csv",
    index=False
)


# ============================================================
# 10. Single-letter candidate investigation
# ============================================================

single_letter.drop(columns="message_key").to_csv(
    OUTPUT_DIR / "single_letter_candidates.csv",
    index=False
)

print("\n" + "=" * 80)
print("4. SINGLE-LETTER CANDIDATES")
print("=" * 80)

if not single_letter.empty:

    single_summary = (
        single_letter.groupby("prefix")
        .agg(
            occurrences=("matched_identifier", "size"),
            affected_messages=("message_key", "nunique")
        )
        .reset_index()
        .sort_values("occurrences", ascending=False)
    )

    print(single_summary.to_string(index=False))

else:
    print("No single-letter candidates found.")


# ============================================================
# 11. Message-level cleaning impact
# ============================================================

message_impact = (
    matches.groupby(["project", "commit_id"])
    .agg(
        original_regex_matches=("matched_identifier", "size"),
        unique_prefixes=("prefix", "nunique"),
        cleaned_issue_placeholders=(
            "cleaned_issue_placeholder_count", "first"
        ),
        original_message=("original_message", "first"),
        cleaned_message=("cleaned_message", "first"),
        buggy=("buggy", "first")
    )
    .reset_index()
)

message_impact["match_placeholder_difference"] = (
    message_impact["original_regex_matches"]
    - message_impact["cleaned_issue_placeholders"]
)

message_impact.to_csv(
    OUTPUT_DIR / "message_level_impact.csv",
    index=False
)

print("\n" + "=" * 80)
print("5. MESSAGE-LEVEL CLEANING IMPACT")
print("=" * 80)

print(
    "Messages with original matches:",
    f"{len(message_impact):,}"
)

print(
    "Messages with original matches and at least "
    "one cleaned [ISSUE]:",
    f"{(message_impact['cleaned_issue_placeholders'] > 0).sum():,}"
)

print(
    "Messages with original matches but no cleaned [ISSUE]:",
    f"{(message_impact['cleaned_issue_placeholders'] == 0).sum():,}"
)

print(
    "\nNote: Placeholder differences do not establish errors."
    "\nEarlier cleaning stages may remove matched expressions."
)


# ============================================================
# 12. Export complete occurrence-level evidence
# ============================================================

matches.drop(columns="message_key").to_csv(
    OUTPUT_DIR / "all_issue_pattern_matches.csv",
    index=False
)

print("\n" + "=" * 80)
print("6. GENERATED FILES")
print("=" * 80)

for path in sorted(OUTPUT_DIR.glob("*.csv")):
    size_mb = path.stat().st_size / (1024 ** 2)
    print(f"{path.name}: {size_mb:.2f} MB")

print("\n" + "=" * 80)
print("INVESTIGATION COMPLETE")
print("No dataset files or production cleaner modified.")
print("=" * 80)

