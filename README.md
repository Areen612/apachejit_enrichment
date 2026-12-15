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
│   ├── investigation_report.xlsx
│   ├── apachejit_enriched_v2.csv
│   ├── apachejit_enriched_v2.zip
│   └── samples/
│       └── apachejit_enriched_v2_sample_150.csv
└── extract_experiment.py
```

The script resolves paths relative to its own directory by default. The `inputs/` directory must contain the original enriched dataset. Extraction modes also require the corresponding bare Git repositories under `git_repos/`.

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

## Running the script

Run commands from the project directory, with the virtual environment activated.

### 1. Finalize the enriched Parquet dataset

```bash
python extract_experiment.py --finalize-only
```

Builds the final enriched Parquet dataset using:
- The original Experiment 1 CSV.
- The existing commit-level extraction checkpoint.
- The existing file-level extraction checkpoint.

This mode does **not** run Git or repeat extraction. It validates the checkpoint counts, aggregates the file-level line arrays by commit, and writes the final Parquet dataset.

Existing final outputs and reports are preserved rather than overwritten.

### 2. Run the investigation and generate the Excel report

```bash
python extract_experiment.py --investigate
```

Performs dataset-level checks and independently recomputes Git diffs for two manually audited Apache Hive commits. It generates:

`outputs/investigation_report.xlsx`

This mode requires the final Parquet dataset and the local Apache Hive bare repository.

**Note:** The Excel report is written using `openpyxl` and is regenerated when this mode is run.

### 3. Export the full dataset as CSV

```bash
python extract_experiment.py --create-csv
```

Creates:

`outputs/apachejit_enriched_v2.csv`

The `added_lines` and `deleted_lines` columns are serialized as JSON arrays within CSV cells. This preserves the individual line strings, including blank lines, in a format that can be parsed later.

### 4. Create the 150-row sample

```bash
python extract_experiment.py --create-sample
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
python extract_experiment.py --create-csv-zip
```

Creates:

`outputs/apachejit_enriched_v2.zip`

If the full CSV does not exist, the script creates it first. The ZIP archive contains the full CSV dataset.

### 6. Run a small extraction test

```bash
python extract_experiment.py --test --limit 10
```

Processes at most 10 eligible commits. The limit can be changed:

```bash
python extract_experiment.py --test --limit 25
```

**Important:** Test mode uses Git and updates the extraction checkpoints. It is not a read-only validation command.

### 7. Run full extraction

```bash
python extract_experiment.py --run-full
```

Processes all eligible commits using the local bare repositories. Extraction is checkpointed in batches of 100 commits, and failed commits can be retried up to three attempts.

After extraction, run finalization separately:

```bash
python extract_experiment.py --finalize-only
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
python extract_experiment.py --finalize-only --base-dir "/path/to/apachejit_enrichment"
```

The workflow modes are mutually exclusive. Run each required operation as a separate command.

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

- `apachejit_enriched_v2.parquet` — full enriched dataset in Parquet format.
- `apachejit_enriched_v2.csv` — full enriched dataset in CSV format.
- `apachejit_enriched_v2.zip` — ZIP archive containing the full CSV.
- `apachejit_enriched_v2_sample_150.csv` — illustrative 150-row sample.
- `investigation_report.xlsx` — dataset investigation and two-commit Git comparison.
- `commit_extraction_status.parquet` and `commit_file_changes.parquet` — extraction checkpoints.
- `extract_experiment.py` — extraction, finalization, investigation, and export script.

## Reproducibility note

For a complete reproduction from the supplied input data and local Git repositories, run the extraction workflow first, followed by finalization, investigation, and the desired export commands.

For reproducing the already completed final dataset from existing checkpoints, use `--finalize-only`; this does not rerun Git extraction.