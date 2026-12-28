# ApacheJIT — Multimodal Just-in-Time Software Defect Prediction

> **Research status:** In progress. Dataset enrichment and commit-message preprocessing are complete; encoder selection, representation learning, predictive modeling, and evaluation remain ongoing or planned.

## Overview

This repository supports an ongoing experiment in **commit-level (just-in-time) software defect prediction** using the ApacheJIT dataset. The goal is to investigate whether representations of different aspects of a software change—**numerical change metrics, natural-language commit messages, added code, and deleted code**—can improve the prediction of defect-inducing commits.

The work is organized as a complete experimental pipeline, rather than solely as a dataset-enrichment project:

1. **Dataset enrichment:** Retrieve commit changes, extract added and deleted code lines, engineer additional numerical features, and validate the resulting data.
2. **Data preprocessing and representation learning:** Clean and inspect each input modality; select and compare pretrained text/code encoders; generate embeddings; and investigate normalization, dimensionality reduction, and feature combinations.
3. **Predictive model development:** Define data-partitioning and model-selection protocols, train baseline and candidate models, and compare single-modality and combined representations.
4. **Software defect prediction and evaluation:** Predict the commit-level `buggy` label, evaluate generalization, and analyze the contribution of different representations and models.

**Only the first stage and the commit-message cleaning substage are complete.** Encoder choices, model architectures, final evaluation protocol, and predictive results have not yet been finalized. The README will evolve as experimental decisions are made.

## Research objectives

- Construct a validated commit-level dataset with complementary numerical, textual, and source-code information.
- Investigate suitable pretrained encoders for commit messages and for added and deleted source code.
- Compare alternative feature representations and combinations in defect prediction.
- Evaluate predictive performance using a leakage-aware experimental protocol and appropriate classification metrics.
- Document methodological decisions, limitations, and reproducible experimental artifacts.

These are **research objectives**, not claims of achieved predictive improvements.

## Experimental pipeline

```text
ApacheJIT source dataset + corresponding Git repositories
                         |
                         v
1. DATASET ENRICHMENT                                   [COMPLETED]
   - Repository acquisition and commit lookup
   - Added/deleted source-code line extraction
   - Commit- and file-level extraction checkpoints
   - Six derived numerical features
   - Data integration, investigation, and validation
                         |
                         v
2. PREPROCESSING AND REPRESENTATION LEARNING            [IN PROGRESS]
   +-------------------+-------------------+-------------------+
   | Numerical metrics | Commit messages   | Source-code       |
   |                   |                   | changes           |
   | Inspect / prepare | Rule-based clean  | Added lines (LA)  |
   | Transform / scale | [COMPLETED]       | Deleted lines(LD) |
   |                   | Select text       | Select code       |
   |                   | encoder           | encoder(s)        |
   |                   | Generate vectors  | Generate vectors  |
   +-------------------+-------------------+-------------------+
                         |
   - Embedding normalization and representation comparison
   - Dimensionality reduction and feature combinations
                         |
                         v
3. PREDICTIVE MODEL DEVELOPMENT                          [PLANNED]
   - Experimental design and leakage-aware splitting
   - Baseline and candidate models
   - Model training, tuning, and feature/fusion comparisons
                         |
                         v
4. DEFECT PREDICTION AND EVALUATION                      [PLANNED]
   - Commit-level buggy / non-buggy predictions
   - Predictive performance and generalization analysis
   - Ablation, model comparison, and interpretation
```

The diagram is conceptual: **data splitting must precede fitting data-dependent preprocessing**, such as scalers or dimensionality-reduction models, on evaluation data. The exact partitioning and cross-project evaluation strategy are experimental decisions to document before model training.

## Dataset and input modalities

The current enriched dataset contains **106,674 commits from 15 projects**. There are 34 enriched/source columns; the completed message-cleaning step adds one new column, `commit_message_clean`, giving **35 columns** in the preprocessed dataset. The original `commit_message` is preserved.

| Input / label | Examples / columns | Role |
|---|---|---|
| Numerical software-change metrics | `la`, `ld`, `nf`, `ent`, `aexp` and derived features | Structured change characteristics |
| Commit-message text | `commit_message`, `commit_message_clean` | Natural-language change intent and context |
| Added source-code text | `added_lines` | Code introduced in a commit |
| Deleted source-code text | `deleted_lines` | Code removed in a commit |
| Prediction target | `buggy` | Commit-level defect label |

Added and deleted code will be considered **separate representation channels**, even when the same code-encoder family is investigated for both. No selected encoder or representation dimension is claimed at this stage.

### Completed dataset enrichment

The enrichment workflow extracts source-code changes from Git, stores extraction checkpoints, and creates six numerical features:

| Derived feature | Formula |
|---|---|
| `total_lines_changed` | `la + ld` |
| `net_change` | `la - ld` |
| `change_ratio` | `la / (ld + 1)` |
| `change_intensity` | `log1p(la + ld)` |
| `files_per_directory` | `nf / (nd + 1)` |
| `changes_per_file` | `(la + ld) / nf`; missing when `nf == 0` |

| Enrichment validation property | Recorded result |
|---|---:|
| Commits / successful extraction outcomes | 106,674 |
| Projects | 15 |
| File-level extraction records | 678,000 |
| Extracted added text lines | 20,156,256 |
| Extracted deleted text lines | 8,181,768 |
| Unresolved extraction outcomes | 0 |

Git changes are compared against the **first parent**, with root commits compared against the empty Git tree. Text-line extraction uses `--no-ext-diff --no-color --unified=0 --find-renames --no-textconv`; binary changes are handled separately and blank lines preserved.

Two Apache Hive commits were manually checked against independently recomputed Git diffs. Their extracted text-line arrays matched, but ApacheJIT's original `la`/`ld` metrics did not match these independently calculated line counts. Original `la` and `ld` values were retained; the original metric-generation methodology is not established by that limited audit.

### Completed commit-message preprocessing

The conservative, deterministic cleaner removes recognized metadata, non-prose material, template noise, and presentation markup while preserving technical context by default. It:

- Replaces retained URLs, email addresses, and validated issue identifiers with `[URL]`, `[EMAIL]`, and `[ISSUE]`; an explicit tracker-prefix allowlist and version safeguards reduce technical false positives.
- Removes recognized Signed-off/other metadata trailers, fenced code, identifiable non-prose blocks, squashed history, embedded images, and template instructions.
- Preserves useful inline technical references, developer-written explanations, unresolved adjacent Markdown brackets, and ambiguous attribution prose rather than applying broad semantic deletions.
- Preserves the original message and all source columns; cleaned-empty messages remain in the dataset.

| Final message-cleaning validation | Recorded result |
|---|---:|
| Dataset rows | 106,674 |
| Original columns retained | 34 |
| Added cleaned-message columns | 1 |
| Empty cleaned messages | 72 |
| Changed / unchanged message text | 89,814 / 16,860 |
| Mean character length: original → cleaned | 158.904 → 101.558 |
| Mean whitespace-word count: original → cleaned | 17.069 → 14.272 |
| Total character / word reduction | 36.088% / 16.389% |
| Final `[ISSUE]` occurrences | 77,226 |
| Final `[EMAIL]` occurrences | 4,168 |
| Original URL-containing messages | 37,658 |
| Original recognized URL occurrences | 40,951 |
| Final `[URL]` occurrences | 4,792 |
| Recognized residual raw URLs | 0 |
| Stage-replay mismatches | 0 |
| Cleaner-versus-saved-dataset mismatches | 0 |
| URL disappearance cases requiring manual review | 0 |

The stage-aware URL audit explains why URLs in removed metadata, code, images, or URL-only messages may disappear without leaving a `[URL]` placeholder. These figures are **rule-compliance and integrity results**, not evidence that all possible textual noise has been removed or that preprocessing improves model performance.

The final cleaning revision is `383ae7606fe159aea5ab9f51398d4a023a1181c0`. Dataset-wide comparisons verified the issue-recognition refinement and the targeted adjacent-bracket correction. The final message fingerprint matched the expected regenerated output, and the analysis was reproduced locally. See the [stage-specific methodology record](docs/COMMIT_MESSAGE_PREPROCESSING.md) for decisions, investigations, limitations, descriptive distributions and reproducibility.

## Project status and next milestones

| Stage | Work item | Status |
|---|---|---|
| Enrichment | Commit code extraction, numerical features, integration, and validation | **Complete** |
| Preprocessing | Commit-message cleaning and targeted validation | **Complete** |
| Representation | Commit-message encoder selection and embeddings | **Next** |
| Representation | Added/deleted code preprocessing and encoder selection | Planned |
| Representation | Code embeddings, normalization, dimensionality reduction | Planned |
| Modeling | Experimental splitting, baselines, models, tuning, feature fusion | Planned |
| Evaluation | Defect prediction metrics, comparisons, ablations, interpretation | Planned |

Numerical-feature preprocessing requirements and other representation decisions will be recorded as they are finalized. Do not interpret “planned” items as implemented.

## Repository structure

The repository is **currently named** `apachejit_enrichment`. The proposed research-level title does not require renaming its directory, GitHub remote, or existing file paths.

```text
apachejit_enrichment/
├── inputs/                         # Original ApacheJIT input
├── git_repos/                       # Local bare Git repositories (when present)
├── experiment/
│   ├── extract_la_ld_code.py       # Enrichment/extraction workflow
│   ├── preprocess_commit_messages.py
│   └── encode_commit_messages.py   # Encoder-related experimentation
├── investigation/
│   ├── long_commit_messages_investigation.py
│   ├── compare_commit_message_cleaning.py
│   ├── attribution_metadata_investigation.py
│   └── investigate_url_cleaning.py
├── notebooks/
│   └── ApacheJIT_Dataset_Completion.ipynb
├── tests/
│   ├── test_preprocess_commit_messages.py
│   └── test_url_audit_classification.py
├── outputs/
│   ├── apachejit_enriched_v2.parquet
│   ├── apachejit_enriched_v2.csv
│   ├── apachejit_enriched_v2.zip
│   ├── apachejit_commit_messages_preprocessed.parquet
│   ├── apachejit_commit_messages_preprocessed.csv
│   ├── commit_extraction_status.parquet
│   ├── commit_file_changes.parquet
│   ├── samples/
│   └── investigation/
└── README.md
```

This is a **selected structure**, not an exhaustive directory listing. Investigation outputs may include audit reports, CSV classifications, samples, and validation files. Planned `docs/` files listed below will be added when their corresponding methodology records are prepared.

## Environment and setup

The completed extraction and preprocessing workflows require Python 3.10+, Git, pandas, NumPy, PyArrow, and openpyxl. Run regression tests with pytest. Model-specific dependencies for later experiments will be documented separately.

From the project root, use the existing virtual environment or `uv`:

```bash
python -m pip install pandas numpy pyarrow openpyxl pytest
python --version
git --version
```

### Enrichment commands

Run **one extraction mode at a time**:

| Command | Purpose |
|---|---|
| `python experiment/extract_la_ld_code.py --finalize-only` | Build the enriched Parquet from existing checkpoints; does not rerun Git extraction |
| `python experiment/extract_la_ld_code.py --investigate` | Generate the extraction investigation report |
| `python experiment/extract_la_ld_code.py --create-csv` | Export the enriched CSV |
| `python experiment/extract_la_ld_code.py --create-sample` | Generate the deterministic 150-row, 10-per-project illustrative sample |
| `python experiment/extract_la_ld_code.py --create-csv-zip` | Package the full CSV |
| `python experiment/extract_la_ld_code.py --test --limit 10` | Process a limited set of eligible commits **and update checkpoints** |
| `python experiment/extract_la_ld_code.py --run-full` | Run eligible extraction with checkpointing |

Extraction requires the appropriate input CSV, checkpoints, and—when accessing Git—the local bare repositories under `git_repos/`. `--base-dir PATH` can specify a different project root. The extraction test is **not read-only**.

### Completed message-preprocessing commands

Generate the finalized cleaned-message outputs:

```bash
uv run python experiment/preprocess_commit_messages.py
```

Run the read-only, stage-aware URL audit and attribution investigation:

```bash
uv run python investigation/investigate_url_cleaning.py
uv run python investigation/attribution_metadata_investigation.py
```

Run before-and-after and long-message investigations:

```bash
uv run python investigation/compare_commit_message_cleaning.py
uv run python investigation/long_commit_messages_investigation.py
```

Generate final descriptive statistics and figures, and verify the CSV and sample message views against Parquet:

```bash
uv run python investigation/analyze_commit_messages.py --validate-exports
```

Run focused regression tests:

```bash
uv run python -m pytest tests/test_preprocess_commit_messages.py tests/test_url_audit_classification.py -q
```

Run the complete test suite:

```bash
uv run python -m pytest -q
```

Final recorded validation included **68/68 cleaner self-tests**, **168 preprocessing pytest tests**, **4 URL-audit pytest tests**, and **195 passing tests in the full suite**, with one existing PEFT warning. These groups overlap and are not additive; the numbers describe the recorded validation run, not a new GitHub CI execution.

## Outputs and reproducibility

| Artifact | Location | Purpose |
|---|---|---|
| Enriched full dataset | `outputs/apachejit_enriched_v2.parquet` | Numerical and extracted source-code data |
| Cleaned-message full dataset | `outputs/apachejit_commit_messages_preprocessed.parquet` | Original data plus `commit_message_clean` |
| CSV exports and 150-row samples | `outputs/` and `outputs/samples/` | Presentation and inspection; not authoritative for nested code arrays |
| Extraction checkpoints | `outputs/commit_extraction_status.parquet`, `outputs/commit_file_changes.parquet` | Resume and validate extraction |
| Extraction investigation | `outputs/investigation/investigation_report.xlsx` | Coverage and manual Git comparison |
| URL audit | `outputs/investigation/url_cleaning_audit_report.txt` | URL coverage, stage attribution, replay and saved-output checks |
| Attribution investigation | `outputs/investigation/attribution_metadata_investigation.csv` and `.txt` | Review ambiguous attribution-like expressions |
| Message length comparisons | `outputs/investigation/long_message_before_after_comparison.csv` | Earlier diagnostic comparison |
| Final message statistics and figures | `outputs/investigation/final_commit_message_statistics/` | Reproducible descriptive tables, length distributions, PNG/PDF figures and message fingerprint |

**Use Parquet for all subsequent computations.** The full CSV and 150-row sample were validated for keys, labels and original/cleaned message text against Parquet. However, CSV serialization truncates some nested added/deleted code arrays (4,854 affected commits in the format audit). Parquet retains their complete contents; the CSV is an inspection artifact, not a lossless alternative.

The enriched and cleaned datasets are separate, and the original `commit_message` is retained. The completed cleaning pipeline can be rerun from the enriched dataset without repeating Git extraction.

As experiments proceed, record dataset versions, encoder checkpoints, preprocessing fitted on training data, random seeds, split definitions, model configurations, and evaluation results. Avoid fitting learned transformations on held-out evaluation partitions.

## Evaluation approach

The exact experimental design has **not yet been finalized**. Candidate analyses include comparisons of numerical-only, commit-message-only, added-code-only, deleted-code-only, and combined representations, together with ablation studies.

Possible classification measures include precision, recall, F1, MCC, and ranking measures appropriate to the label distribution. Final metrics, aggregation, data-splitting strategy, hyperparameter selection, and cross-project transfer settings will be specified before the modeling results are reported.

No predictive-performance claims are made in this README.

## Limitations and open decisions

- **Original metric discrepancies:** The source ApacheJIT `la` and `ld` values need not equal independently extracted Git text-line counts; a limited two-commit audit does not resolve the methodological difference.
- **Conservative cleaning:** Ambiguous attribution and technical prose may be retained to avoid destroying potentially useful information. Regex-based rules do not cover every possible URL, identifier, Markdown, HTML, or code structure.
- **Empty cleaned messages:** 72 cleaned messages are empty, but their dataset rows remain intact.
- **Limited qualitative validation:** Automated consistency checks verify defined rules; they do not establish semantic correctness for every commit message.
- **Open research choices:** Encoder selection, source-code representations, dimensionality reduction, model fusion, evaluation splits, and final model performance remain to be determined.

## Detailed methodology documentation

To keep this README representative of the **whole experiment**, detailed stage-level decision records will live under `docs/` as they are prepared:

| Planned document | Scope |
|---|---|
| `docs/DATASET_ENRICHMENT.md` | Git extraction, derived features, checks, and limitations |
| [COMMIT_MESSAGE_PREPROCESSING.md](docs/COMMIT_MESSAGE_PREPROCESSING.md) | Cleaning decisions, tested examples, limitations, attribution/URL audits, and validation and final descriptive distributions (completed methodology record) |
| `docs/REPRESENTATION_LEARNING.md` | Encoder candidates, selection criteria, tokenization, embeddings, normalization, and reduction |
| `docs/EXPERIMENTAL_DESIGN.md` | Splits, baselines, candidate models, tuning, fusion, and evaluation protocol |
| `docs/RESULTS.md` | Experimental findings, comparisons, ablations, and interpretation |

The commit-message preprocessing record is now available. The remaining filenames describe planned documentation and will be linked when their records are created.

## Development note

This repository is an evolving research experiment. Sections describing **completed work** are based on the current dataset and recorded validations; sections describing **planned work** should be updated when designs are selected and results become available.

The README is the project-level entry point. Detailed scientific justifications, examples, investigation statistics, and research-paper methodology belong in the relevant stage-specific documentation.
