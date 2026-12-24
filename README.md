# ApacheJIT Experiment 2 — Commit-Level Change Extraction

## Overview

This project enriches the ApacheJIT dataset with commit-level source-code change information extracted from Git repositories.

The workflow:
- Extracts added and deleted text lines from Git commit diffs.
- Stores file-level and commit-level extraction checkpoints.
- Combines the extracted line arrays with the original ApacheJIT dataset.
- Calculates six additional commit-level features.
- Validates extraction results and investigates differences between ApacheJIT's original LA/LD metrics and independently calculated Git line counts.
- Exports the enriched dataset in Parquet and CSV formats, including a 150-row illustrative sample.

## Dataset summary

| Property | Value |
|---|---:|
| Projects | 15 |
| Commits / dataset rows | 106,674 |
| Dataset columns | 34 |
| File-level extraction records | 678,000 |
| Extracted added text lines | 20,156,256 |
| Extracted deleted text lines | 8,181,768 |

## Project structure

```text
apachejit_enrichment/
├── inputs/
│   └── apachejit_total_enriched.csv
├── git_repos/
│   └── <repository_name>.git
├── outputs/
│   ├── commit_extraction_status.parquet
│   ├── commit_file_changes.parquet
│   ├── commit_extraction_errors.csv
│   ├── apachejit_enriched_v2.parquet
│   ├── extraction_coverage.csv
│   ├── unresolved_commit_extraction.csv
│   ├── apachejit_enriched_v2.csv
│   ├── apachejit_enriched_v2.zip
│   ├── samples/
│   │   └── apachejit_enriched_v2_sample_150.csv
│   └── investigation/
│       ├── investigation_report.xlsx
│       ├── baseline_long_messages.csv
│       └── baseline_long_messages.txt
├── notebooks/
│   └── ApacheJIT_Dataset_Completion.ipynb
├── investigation/
│   └── long_commit_messages_investigation.py
├── experiment/
│   ├── extract_la_ld_code.py
│   ├── preprocess_commit_messages.py
│   └── encode_commit_messages.py
└── README.md
```

The experiment and investigation scripts resolve paths from the project root, not from their own subdirectories. The `inputs/` directory must contain the original enriched dataset. Extraction modes also require the corresponding bare Git repositories under `git_repos/`.

## Requirements and setup

- Python 3.10 or later
- Git
- pandas
- NumPy
- PyArrow
- openpyxl

Activate the project virtual environment, then install the dependencies:

```bash
python -m pip install pandas numpy pyarrow openpyxl
```

Check the installed versions:

```bash
python --version
python -m pip show pandas numpy pyarrow openpyxl
git --version
```

## Running the extraction workflow

Run commands from the project directory, with the virtual environment activated.

### 1. Finalize the enriched Parquet dataset

```bash
python experiment/extract_la_ld_code.py --finalize-only
```

Builds the final enriched Parquet dataset using:
- The original Experiment 1 CSV.
- The existing commit-level extraction checkpoint.
- The existing file-level extraction checkpoint.

This mode does **not** run Git or repeat extraction. It validates the checkpoint counts, aggregates the file-level line arrays by commit, and writes the final Parquet dataset.

Existing final outputs and reports are preserved rather than overwritten.

### 2. Run the investigation and generate the Excel report

```bash
python experiment/extract_la_ld_code.py --investigate
```

Performs dataset-level checks and independently recomputes Git diffs for two manually audited Apache Hive commits. It generates:

`outputs/investigation/investigation_report.xlsx`

This mode requires the final Parquet dataset and the local Apache Hive bare repository.

**Note:** The Excel report is written using `openpyxl` and is regenerated when this mode is run.

### 3. Export the full dataset as CSV

```bash
python experiment/extract_la_ld_code.py --create-csv
```

Creates:

`outputs/apachejit_enriched_v2.csv`

The `added_lines` and `deleted_lines` columns are serialized as JSON arrays within CSV cells. This preserves the individual line strings, including blank lines, in a format that can be parsed later.

### 4. Create the 150-row sample

```bash
python experiment/extract_la_ld_code.py --create-sample
```

Creates:

`outputs/samples/apachejit_enriched_v2_sample_150.csv`

The sample contains:
- 10 commits from each of the 15 projects.
- 150 rows in total.
- Deterministic sampling using `random_state=42`.

This is an illustrative, equally allocated project sample. It is **not statistically representative of the full dataset's project distribution**.

### 5. Package the full CSV into a ZIP archive

```bash
python experiment/extract_la_ld_code.py --create-csv-zip
```

Creates:

`outputs/apachejit_enriched_v2.zip`

If the full CSV does not exist, the script creates it first. The ZIP archive contains the full CSV dataset.

### 6. Run a small extraction test

```bash
python experiment/extract_la_ld_code.py --test --limit 10
```

Processes at most 10 eligible commits. The limit can be changed:

```bash
python experiment/extract_la_ld_code.py --test --limit 25
```

**Important:** Test mode uses Git and updates the extraction checkpoints. It is not a read-only validation command.

### 7. Run full extraction

```bash
python experiment/extract_la_ld_code.py --run-full
```

Processes all eligible commits using the local bare repositories. Extraction is checkpointed in batches of 100 commits, and failed commits can be retried up to three attempts.

After extraction, run finalization separately:

```bash
python experiment/extract_la_ld_code.py --finalize-only
```

## Command-line options

The script accepts one workflow mode per execution:

| Argument | Purpose |
|---|---|
| `--finalize-only` | Build the final Parquet dataset from existing checkpoints without running Git. |
| `--investigate` | Run dataset checks and generate the Excel investigation report. |
| `--create-csv` | Export the full enriched dataset to CSV. |
| `--create-sample` | Generate the deterministic 150-row sample. |
| `--create-csv-zip` | Package the full CSV into a ZIP archive, creating the CSV if necessary. |
| `--test` | Run a limited extraction test using Git. |
| `--limit N` | Set the maximum number of commits processed in test mode; default is 10. |
| `--run-full` | Run extraction for all eligible commits. |
| `--base-dir PATH` | Specify a project directory containing `inputs/`, `outputs/`, and `git_repos/`. |

Example using a different project directory:

```bash
python experiment/extract_la_ld_code.py --finalize-only --base-dir "/path/to/apachejit_enrichment"
```

The workflow modes are mutually exclusive. Run each required operation as a separate command.

## Commit-message preprocessing

Run the existing preprocessing self-tests and generate the full and 150-row sample outputs:

```bash
python experiment/preprocess_commit_messages.py
```

The source `commit_message` column is preserved. The processed datasets contain exactly one cleaned-message column, `commit_message_clean`, generated directly from the original message. Any prior intermediate columns such as `commit_message_clean_v2` or `commit_message_clean_v3` are omitted from the final outputs.

The final cleaner replaces recognized issue identifiers with `[ISSUE]`, email
addresses with `[EMAIL]`, and URLs with `[URL]`; it removes metadata trailers
and recognized non-prose blocks. Inline technical content is preserved by default;
only clearly procedural commands and obvious implementation statements are
removed, while simple non-configuration assignments may be reduced to their
identifier.

Complete Markdown image expressions and associated image-reference definitions
are removed before URL replacement; ordinary Markdown links retain their visible
text and existing `[URL]` behavior. Complete-line Signed-off attribution
variations found in ApacheJIT are removed conservatively. Ambiguous prose such
as `patch by` or `reviewed by` is preserved and can be reviewed with the
read-only attribution investigation.

Image cleanup also removes observed clickable Markdown images and embedded HTML
`<img>` tags, including image-only links. A literal tag inside a single-backtick
technical example is retained and its URL follows the usual `[URL]` rule. These
are targeted syntax rules, not a general Markdown or HTML parser. In the
pre-regeneration audit, 66 HTML tags occurred across 31 messages; in-memory
validation removed 65 embedded tags and retained one technical example.
Template instructions are checked after Markdown bullet cleanup, and punctuation
normalization no longer joins adjacent lines. The URL investigation checks its
stage replay against the current cleaner separately from comparing the cleaner
with the saved dataset; the saved dataset remains from the previous run until
regeneration.

The regenerated Parquet dataset has 106,674 rows and 72 empty cleaned messages.
Its 34 source columns and original messages are unchanged; it adds only
`commit_message_clean`, and `(project, commit_id)` has no missing or duplicate
keys. The final URL audit found zero recognized raw URLs, 4,792 `[URL]`
occurrences, zero replay or saved-dataset mismatches, and zero cases requiring
manual review. Ten URL disappearances are explicitly attributed to embedded
HTML-image removal. The sole remaining recognized `<img>` tag is the retained
backticked technical example; ambiguous attribution expressions remain outside
the automatic cleaning rules.

The final cleaned outputs are:

- `outputs/apachejit_commit_messages_preprocessed.parquet`
- `outputs/apachejit_commit_messages_preprocessed.csv`
- `outputs/samples/apachejit_commit_messages_preprocessed_sample_150.csv`

## Long-message investigation

After preprocessing, run the existing baseline investigation:

```bash
uv run python investigation/long_commit_messages_investigation.py
```

It reads `outputs/apachejit_commit_messages_preprocessed.parquet` and writes `baseline_long_messages.csv` and `baseline_long_messages.txt` under `outputs/investigation/`. If the Parquet artifact is unavailable to the local PyArrow version, the paired CSV output is used instead.

To compare original and cleaned message lengths, run:

```bash
uv run python investigation/compare_commit_message_cleaning.py
```

The comparison report is written to `outputs/investigation/long_message_before_after_comparison.csv`.

To audit attribution-like expressions without changing the dataset or cleaner
outputs, run:

```bash
uv run python investigation/attribution_metadata_investigation.py
```

The audit writes `attribution_metadata_investigation.csv` and
`attribution_metadata_investigation.txt` under `outputs/investigation/`.

## Extraction methodology

### Commit comparison

- Commits with parents are compared against their **first parent**.
- Root commits are compared against the empty Git tree.
- Git diff options:
  - `--no-ext-diff`
  - `--no-color`
  - `--unified=0`
  - `--find-renames`
  - `--no-textconv`

The parser extracts added and deleted text lines from diff hunks. Binary changes are identified separately and excluded from text-line totals. Blank lines are preserved.

### Checkpoints

The extraction process maintains two primary Parquet checkpoints:

- `commit_extraction_status.parquet`: one commit-level extraction outcome, including status and line counts.
- `commit_file_changes.parquet`: file-level extraction results, including paths and added/deleted line arrays.

These checkpoints allow extraction to resume without repeating commits already marked successful.

### Derived features

Six additional features are calculated from the original ApacheJIT metrics:

| Feature | Formula |
|---|---|
| `total_lines_changed` | `la + ld` |
| `net_change` | `la - ld` |
| `change_ratio` | `la / (ld + 1)` |
| `change_intensity` | `log1p(la + ld)` |
| `files_per_directory` | `nf / (nd + 1)` |
| `changes_per_file` | `(la + ld) / nf` |

When `nf` is zero, `changes_per_file` is undefined and remains missing.

## Validation and interpretation

The final dataset contains 106,674 rows across 15 projects, with no duplicate `(project, commit_id)` keys. The extraction checkpoint validation recorded 106,674 successful commit outcomes, zero unresolved outcomes, and 678,000 file-level records.

Two Apache Hive commits were manually compared against fresh Git first-parent diffs. For both examples, the extracted added/deleted line arrays matched the independently recomputed Git text-line counts.

However, ApacheJIT's original `la` and `ld` values differ from those Git-derived counts in these examples. The original ApacheJIT values are preserved in the enriched dataset. The investigation does not establish how ApacheJIT originally calculated those metrics; the discrepancy is therefore treated as an unresolved methodological difference.

The two-commit manual audit is a limited validation and should not be interpreted as independent manual verification of every commit in the dataset.

## Main deliverables

- `outputs/apachejit_enriched_v2.parquet` — full enriched dataset in Parquet format.
- `outputs/apachejit_enriched_v2.csv` — full enriched dataset in CSV format.
- `outputs/apachejit_enriched_v2.zip` — ZIP archive containing the full CSV.
- `outputs/samples/apachejit_enriched_v2_sample_150.csv` — illustrative 150-row sample.
- `outputs/investigation/investigation_report.xlsx` — dataset investigation and two-commit Git comparison.
- `outputs/investigation/baseline_long_messages.csv` and `baseline_long_messages.txt` — long-message investigation outputs.
- `outputs/investigation/attribution_metadata_investigation.csv` and `.txt` — read-only attribution audit outputs.
- `outputs/apachejit_commit_messages_preprocessed.parquet` and `.csv` — preprocessed full dataset with `commit_message_clean`.
- `outputs/samples/apachejit_commit_messages_preprocessed_sample_150.csv` — preprocessed 150-row sample.
- `outputs/commit_extraction_status.parquet` and `outputs/commit_file_changes.parquet` — extraction checkpoints.
- `experiment/extract_la_ld_code.py` — extraction, finalization, investigation, and export script.
- `experiment/preprocess_commit_messages.py` — commit-message preprocessing script.
- `investigation/long_commit_messages_investigation.py` — baseline long-message investigation script.
- `investigation/attribution_metadata_investigation.py` — read-only attribution metadata investigation script.

## Reproducibility note

For a complete reproduction from the supplied input data and local Git repositories, run the extraction workflow first, followed by finalization, investigation, and the desired export commands.

For reproducing the already completed final dataset from existing checkpoints, use `--finalize-only`; this does not rerun Git extraction.
