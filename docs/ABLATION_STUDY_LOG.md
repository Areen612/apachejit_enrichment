# Ablation Study --- Experimental Log

**Project:** ApacheJIT Software Defect Prediction\
**Status:** Planning\
**Primary validation strategy:** Leave-One-Project-Out (LOPO)\
**Dataset:** ApacheJIT enriched dataset (expected: 106,674 commits
across 15 projects)

> Living research record. Record observations separately from
> interpretations and decisions. Append dated updates; do not overwrite
> earlier decisions.

## 1. Research objective

Investigate whether semantic representations of software commit messages
improve cross-project software defect prediction, and identify an
encoder offering a useful trade-off between predictive performance,
context coverage, computational cost, and reproducibility.

### Research questions

1.  Do commit-message representations provide predictive information for
    software defect prediction?
2.  Do contextual embeddings provide value beyond traditional TF-IDF
    representations?
3.  Do commit-message embeddings improve predictions when combined with
    software metrics?
4.  Which candidate encoder offers the best practical and predictive
    trade-off?

## 2. Dataset and evaluation design

-   Full dataset: expected 106,674 commits; verify before experiments.
-   Projects: expected 15; verify against the final dataset.
-   Target: `buggy`.
-   Commit-message input: `commit_message_clean`.
-   Project identifier: `project`.
-   Primary evaluation: Leave-One-Project-Out (15 folds).
-   Each fold trains on 14 projects and tests on the remaining project.

### Evaluation safeguards

-   The held-out project's labels must not influence training, feature
    selection, preprocessing, or hyperparameter tuning.
-   Fit TF-IDF vocabulary and IDF weights on training projects only.
-   Fit imputers, scalers, selectors, and classifiers on training data
    only.
-   Determine the majority class from the training projects in each
    fold.
-   Report per-project results and aggregate results.
-   Report metrics that are undefined for a fold as unavailable, with
    the reason documented.
-   Check for duplicate or related commits across projects and document
    any handling.

## 3. Candidate encoders

  ---------------------------------------------------------------------------------------------------------
  Candidate      Model identifier                               Context limit        Embedding Status
                                                                                     dimension 
  -------------- ------------------------------------------- ---------------- ---------------- ------------
  MPNet          `sentence-transformers/all-mpnet-base-v2`        Verify from        Verify at Candidate
                                                                 loaded model          runtime 

  Jina           `jinaai/jina-embeddings-v3`                      Verify from        Verify at Candidate
                                                                 loaded model          runtime 

  GTR-T5-large   `sentence-transformers/gtr-t5-large`             Verify from        Verify at Candidate
                                                                 loaded model          runtime 
  ---------------------------------------------------------------------------------------------------------

Record exact model revisions, tokenizer revisions, library versions,
model licenses, and model-specific encoding instructions when loaded.

## 4. Experiment phases

### Phase 1 --- Encoder feasibility and pilot comparison

**Pilot dataset:**
`outputs/samples/apachejit_commit_messages_preprocessed_sample_150.csv`

Tasks: - Verify model loading and inference compatibility. - Inspect
tokenizer limits and token-length distributions. - Measure encoding time
and peak memory on the experimental machine. - Measure messages
exceeding each model's context limit. - Evaluate long-message handling
options. - Verify embedding dimensions, dtype, finite values, missing
values, and zero vectors. - Verify embeddings can be passed into the
downstream classifier pipeline.

**Additional full-dataset audit:** Run tokenizer-only length analysis
over all commits before finalizing long-message handling. This does not
require generating full embeddings.

**Phase 1 decision:** Select which encoder candidates proceed to full
embedding generation. If downstream comparison of all candidates is
intended, generate full embeddings for every candidate retained.

### Phase 2 --- Full embedding generation

-   Generate embeddings for the full dataset for each retained
    candidate.
-   Apply the documented long-message strategy.
-   Preserve commit IDs, project identifiers, and row alignment.
-   Store embeddings separately from source data.
-   Store token counts, chunk counts, model identifiers, revisions, and
    processing metadata.
-   Validate all generated outputs.

### Phase 3 --- Downstream evaluation

  ID   Representation
  ---- ----------------------------------------------
  B1   Majority-class prediction
  B2   TF-IDF commit-message features
  B3   Existing software metrics
  E1   Commit-message embeddings only
  E2   Commit-message embeddings + software metrics

Use the same classifier and comparable training/evaluation procedure
across representation experiments. Document model-specific adjustments.

Suggested metrics: PR-AUC, MCC, F1, precision, recall, and ROC-AUC when
defined.

Report project-level results and aggregate summaries. State the
averaging method and treatment of undefined metrics.

### Phase 4 --- Analysis and encoder selection

Select based on: - Downstream predictive performance. - Variation across
held-out projects. - Token/context coverage. - Runtime and throughput. -
Memory requirements. - Embedding dimensions and storage requirements. -
Licensing, reproducibility, and implementation complexity.

Do not select an encoder solely from generic embedding benchmarks or
150-row smoke-test classifier scores.

## 5. Experimental environment

  Item                                Value
  ----------------------------------- -------------
  Machine                             Mac mini M4
  Unified memory                      To record
  Operating system                    To record
  Python version                      To record
  PyTorch version                     To record
  Sentence Transformers version       To record
  Transformers version                To record
  scikit-learn version                To record
  Device used (CPU/MPS)               To record
  Project Git commit / code version   To record

Record package versions and hardware details for each major run.

## 6. Run log

Create one entry per run. Do not replace previous entries.

### Run template

#### Run ID: `RUN-YYYYMMDD-XX`

-   **Date/time:**
-   **Phase:**
-   **Purpose:**
-   **Dataset path and version:**
-   **Dataset row count:**
-   **Model identifier and revision:**
-   **Tokenizer identifier and revision:**
-   **Model context limit:**
-   **Long-message strategy:**
-   **Batch size:**
-   **Device:**
-   **Random seed (if applicable):**
-   **Code version / Git commit:**

**Observed results** - Load status: - Token-length statistics: -
Messages exceeding context limit: - Encoding duration: - Throughput: -
Peak memory: - Embedding dimension: - Embedding dtype: - NaN / Inf
count: - Zero-vector count: - Output paths:

**Interpretation**

Record what the observations mean, distinguishing evidence from
assumptions.

**Decision**

Record the decision and rationale, including alternatives considered.

**Limitations / issues**

Record errors, deviations, unresolved questions, and limitations.

## 7. Encoder comparison summary

  --------------------------------------------------------------------------------------------
  Candidate         Sample   Full-data      Peak   Embedding      Full Downstream   Decision
                   runtime       token    memory   dimension   runtime results      
                              coverage                                              
  -------------- --------- ----------- --------- ----------- --------- ------------ ----------
  MPNet            Pending     Pending   Pending     Pending   Pending Pending      Pending

  Jina             Pending     Pending   Pending     Pending   Pending Pending      Pending
  Embeddings v3                                                                     

  GTR-T5-large     Pending     Pending   Pending     Pending   Pending Pending      Pending
  --------------------------------------------------------------------------------------------

## 8. Research decisions and change history

  -----------------------------------------------------------------------
  Date                    Decision / change       Evidence or rationale
  ----------------------- ----------------------- -----------------------
  To record               Use a 150-commit sample Small pilot limits cost
                          for Phase 1 engineering while checking
                          smoke tests             implementation

  To record               Use tokenizer-only      Sample token lengths
                          analysis on the full    may not represent the
                          dataset before choosing full distribution
                          long-message handling   

  To record               Use project-held-out    Measures generalization
                          evaluation as the       to unseen projects
                          primary validation      
                          strategy                

  To record               Keep embeddings-only as Separates semantic
                          an additional           signal from the
                          experiment              contribution of
                                                  software metrics
  -----------------------------------------------------------------------

## 9. Paper-ready reporting notes

When preparing the paper, report: - Dataset composition and project
distribution. - Encoder model identifiers, revisions, and
configurations. - Tokenization limits and long-message treatment. -
Hardware and software environment. - Embedding generation runtime and
resource requirements. - LOPO protocol and leakage safeguards. -
Classifier configuration and tuning procedure. - Metrics, aggregation
method, and per-project results. - Ablation comparisons and limitations.

Do not describe pilot measurements as final predictive results. Clearly
distinguish engineering feasibility tests from the full downstream
evaluation.

---

## 10. Consolidated design update — 2026-12-29

**Record status:** Agreed experimental plan and verified technical observations. This addendum extends the original log without erasing earlier planning entries. Earlier tables with three encoders and CSV sample are historical; the configuration and phase definitions below take precedence for subsequent runs. Do not mistake a plan for an executed experiment.

### 10.1 Scientific purpose and selection rule

The primary objective remains **extrinsic evaluation**: determine whether commit-message embeddings help predict the commit-level `buggy` label on held-out projects. The encoder itself generates a representation; a separately trained classifier predicts defects. Generic sentence-embedding benchmark rankings, visually attractive embeddings, and 150-commit classification scores must **not** determine the final winner.

Evaluate both questions:

- **Goal A — standalone semantic information:** Does the message embedding alone predict defects, compared with TF-IDF and majority-class controls?
- **Goal B — complementary semantic information:** Does the message embedding improve prediction **beyond** existing numerical software-change metrics? Compare embeddings + metrics against metrics-only and TF-IDF + metrics.

We distinguish a **Phase 1 feasibility shortlist** from the **Phase 4 predictive decision**. Retain all viable candidates for full-dataset downstream evaluation when computationally practical; log exclusions and reasons.

### 10.2 Candidate set and implementation state

| Encoder configuration | Repository checkpoint | Output dimension | Configured maximum sequence length | Technical status |
| --- | --- | ---: | ---: | --- |
| MPNet | `sentence-transformers/all-mpnet-base-v2` | 768 | 384 | Implemented; smoke tested |
| Jina v3 — classification adapter | `jinaai/jina-embeddings-v3-hf` | 1024 | 8192 | Implemented; smoke tested |
| Jina v3 — text-matching adapter (local name `text_matching`) | `jinaai/jina-embeddings-v3-hf` | 1024 | 8192 | Implemented; smoke tested |
| GTR-T5-large | `sentence-transformers/gtr-t5-large` | 768 | 512 | Implemented; smoke tested |
| CommitBART message-only | `NTU-LYZ/CommitBART-unseg` | 768 | 1024 | Implemented; smoke tested; task suitability provisional |

These are **five configurations of four model families**. Confirm licenses and redistribution/use restrictions before publication or release; Jina v3's noncommercial license is particularly material. Freeze and record actual repository commit, model/tokenizer revisions, adapter revisions, library versions, pooling and formatting choices for reproducible runs.

The native Jina Hugging Face checkpoint replaces the earlier remote-code path after compatibility issues; adapters are separately evaluated while sharing base weights. CommitBART uses encoder-only `[MSG]` message formatting, excludes structural tokens from mean pooling, and is **an experimental adaptation**, not evidence that the checkpoint was trained as a standalone message-embedding model. Its mean-pooling choice and special-token/unknown-token policy remain caveats to document. No model is assumed superior.

### 10.3 Completed pre-Phase 1 checks and observed precision

- Four encoder modules implemented in `experiment/commit_message_encoding/models/`.
- Combined encoder smoke tests previously reported as **23 passed, 1 expected PEFT multi-adapter warning** (tests cover loading, dimensions, output validity, basic API behavior; they do not measure defect prediction).
- A subsequent precision audit on **Apple MPS**, PyTorch **2.16.0**, NumPy **2.5.5**, using **three short diagnostic messages**, reported all four model audits as passed. Exact local artifact: `outputs/investigation/encoder_precision_audit.json` (output directory is **investigation**, singular; if an older script points to `investigations`, correct or relocate the artifact deliberately).
- Recorded results:

| Encoder | Parameter values | Parameter dtype distribution | Observed token output dtype | Observed pooled output dtype | Production embedding dtype |
| --- | ---: | --- | --- | --- | --- |
| MPNet | 109,486,464 | 100% FP32 | FP32 | FP32 | NumPy FP32 |
| Jina v3 (both adapters loaded) | 564,935,832 | 100% FP32 | FP32 (both tasks) | FP32 (both tasks) | NumPy FP32 |
| GTR-T5-large | 335,726,080 | 70.02% FP16; 29.98% FP32 by element count | FP16 | FP16 | NumPy FP32 |
| CommitBART | 139,227,648 | 100% FP32 | FP32 | FP32 | NumPy FP32 |

All diagnostic final vectors were finite, correctly shaped and L2 normalized within audit tolerance. GTR-T5 includes a 1024-to-768 dense projection; final FP32 casting cannot restore precision already lost in FP16 inference. MPNet and GTR-T5 have built-in Normalize pipeline modules, independent of the wrapper's post-inference FP32 normalization. Parameter dtypes and observed activations **do not establish the precision of every kernel or arithmetic operation**. No changes to default model precision are approved on the basis of this audit.

**Dataset/sample status:** The full cleaned ApacheJIT dataset is reported as **106,674 commits across 15 projects**, preserving `(project, commit_id)` as composite key, with `commit_message_clean` as model input and `buggy` as target. The final cleaner report records **72 cleaned-empty messages**. The sample target is **150 commits, 10 per project**. A Parquet-producing sample method was proposed/implemented locally; its read-back, alignment and representativeness are to be explicitly verified by the Phase 1 dataset loader rather than inferred solely from previous conversation. Phase 1 must include intentional synthetic empty/whitespace inputs even if no cleaned-empty row appears in the sample.

### 10.4 Frozen four-phase encoder comparison workflow

**Pre-Phase 1 — technical preparation (largely complete):** candidate identification, four model implementations, implementation smoke tests, sample creation and precision audit. Only the sample's final integrity verification remains to be confirmed.

**Phase 1 — engineering feasibility, 150 identical commits:** use the existing sample identities resolved against full-source Parquet and the validated cleaned-message Parquet. Modular audits measure tokenizer token-count distributions, truncation exposure, empty/whitespace behavior, long-input behavior, encoder/adapter-specific output correctness, runtime/throughput, measured process/MPS memory (state metric limitations), practical batch sizes, repeatability, estimated full-dataset encoding/storage cost, and a classifier **pipeline integration smoke test**. No Phase 1 classifier score is used as an encoder ranking. Classify each configuration as feasible/conditionally feasible/infeasible, with evidence; keep candidates for downstream evaluation whenever practical.

**Phase 2 — full-dataset tokenizer audit + full embeddings:** audit all **106,674** messages for tokenizer limits and potentially lost tokens before locking policies for truncation vs chunking and empty messages. Generate full, independently keyed and checkpointed NumPy FP32, post-inference L2-normalized embeddings for all retained feasible configurations (not necessarily one winner); validate key alignment, coverage, dimensions, finite values, zero vectors, and reproducibility metadata. Embeddings and metadata are saved separately from the source dataset. A frozen pretrained encoder may embed texts independently of training folds when extraction is deterministic and uses no supervised fit, but any fitted transformation/model-selection steps must occur within training folds.

**Phase 3 — controlled downstream prediction, primary LOPO:** train on 14 projects, test on the unseen fifteenth; repeat for all 15 held-out projects. Use the same simple classifier family initially (provisionally Logistic Regression) to isolate representation differences; document preprocessing and tuning and fit all learned transformations on training data only. Prioritize **PR-AUC / average precision (define exact implementation), MCC and F1**, also precision, recall, ROC-AUC, class prevalence and undefined-metric handling, reporting per-project and macro aggregates (and optionally pooled). Before training, audit whether timestamps and labels support a temporally constrained cross-project setting; ordinary LOPO evaluates cross-project transfer but is **not automatically a chronological prediction simulation**.

| Experiment ID | Representation | Goal |
| --- | --- | --- |
| B1 | Train-fold majority-class prediction | Baseline |
| B2 | Train-fold TF-IDF messages | Baseline for Goal A |
| B3 | Existing numerical change metrics | Baseline for Goal B |
| B4 | Train-fold TF-IDF + numerical metrics | Complementary baseline |
| E1–E5 | Each of five encoder configurations alone | Goal A |
| E6–E10 | Each encoder configuration + numerical metrics | Goal B |

When all five configurations are viable, this is **14 configurations × 15 held-out projects = 210 configuration-fold evaluations**, before hyperparameter searches or repeats. Use leakage-safe fitting: TF-IDF vocab and IDF, imputation, scaling, reduction, feature selection, classifier parameters and hyperparameter selection are fit exclusively on eligible training data. Do not claim statistical superiority without accounting for project-level variation and uncertainty.

**Phase 4 — interpret and select:** compare Goals A and B, cross-project variability, meaningful baselines, token coverage, runtime/memory, storage, licenses, and reproducibility. The selected encoder may differ for standalone vs combined settings; do not define an arbitrary score that disguises these trade-offs. Present exploratory and final conclusions separately.

### 10.5 Code architecture and distinction between smoke tests

- Retain shared `experiment/commit_message_encoding/config.py` and `run.py` (empty on GitHub main when checked 2026-12-29); do not add a second configuration file needlessly.
- Put Phase 1 implementation components in `experiment/commit_message_encoding/phase1/`: dataset validation, encoder registry, tokenizer audit, empty-message audit, long-message audit, performance benchmark, memory monitor, embedding validation, reporting, and a coordinating `runner.py`.
- Existing unit/model smoke tests remain in `tests/test_{mpnet,jina,gtr_t5,commitbart}_smoke.py` and are **complete for their current scope**.
- The proposed **classifier pipeline integration smoke test is different**: it asserts that Phase 1 embeddings can be indexed/aligned, passed through downstream transformations, and fitted/predicted by a toy classifier without errors. **Place its test in `tests/test_phase1_classifier_pipeline.py`**, not a production `phase1/classifier_smoke_test.py`, unless reusable pipeline-building logic later justifies a separate implementation module. This test should be fast, deterministic, self-contained, and may use synthetic data; it does not use the 150-row sample's predictive scores for ranking. If representative 150-row pipeline testing is desirable, expose it as an optional integration check, still with no predictive ranking.
- Output convention: `outputs/investigation/` (singular) for diagnostic artifacts and `outputs/experiments/commit_message_encoding/phase1/` for experiment reports, sample embeddings and keyed metadata.
- Run the complete Phase 1 suite from a single entry point, load one model at a time, reuse one Jina base model for both adapters, save per-configuration results incrementally, and prevent cache/extra model residency from contaminating memory benchmarks. Model-loading time must be separated from encoding time and warm-up/runs must be reported. Benchmark policies must be transparent about different sequence limits and selected batch sizes.

### 10.6 Open questions / not-yet-finalized decisions

1. Verify the produced 150-row Parquet sample against source and cleaned full Parquet data, including source keys, order, values, nested-list preservation and original/cleaned message alignment.
2. Determine fair batch-size/warm-up/repeat strategy and MPS/process peak-memory definitions; do not represent MPS allocator usage as total system peak unified memory.
3. Decide the full-dataset empty-message policy (retained row with zero vector, model-empty encoding or explicit missingness indicator), before full embedding runs and downstream comparison.
4. Decide truncation vs chunking **after** dataset-wide tokenizer coverage statistics, and document per-model context handling.
5. Confirm adapter and model licenses and exact immutable checkpoint/tokenizer revisions, especially for Jina and experimental CommitBART usage.
6. Freeze predictive classifier/tuning and metric conventions, duplication and temporal safeguards, and numerical-feature inclusion/exclusion before the Phase 3 runs.
7. Update README only after the corresponding code implementation, tests, output regeneration and final validation are complete; keep this living log updated with dated evidence and decisions after each major run.

### 10.7 Next action

Implement the complete **modular Phase 1 feasibility runner**, using production encoder wrappers without changing their behavior. Put integration assertions under `tests/`, not alongside production audits. Execute on the 150-commit Parquet sample and record results under this log's Run log section; then audit full token coverage and generate embeddings in Phase 2. Do not infer final predictive superiority from the feasibility report.

---

## 11. Phase 1 implementation — 2026-12-29

**Implementation complete. Experimental execution pending.** The new infrastructure passed lightweight tests and dry runs. No pretrained weights were loaded, no checkpoints were downloaded, and no comparison, full-data tokenizer audit or embedding generation was run. The existing encoder smoke tests were outside this verification. Record the manual experiment under Section 6 after execution.

### 11.1 Implementation and sample integrity

The empty local package directory had a leading space. It was moved to `experiment/commit_message_encoding/phase1/`. The implementation follows Section 10.5. The four production model modules, preprocessing pipeline and main README retain their existing contents.

| File under `experiment/commit_message_encoding/` | Responsibility |
| --- | --- |
| `__init__.py`, `phase1/__init__.py` | Package declarations |
| `config.py`, `run.py` | Shared settings, validation, CLI, dry run |
| `phase1/dataset.py` | Fixed Parquet sample, composite keys, ordered labels, fingerprint and source checks |
| `phase1/encoder_registry.py` | Production loading and encoding, tokenizer access, adapter activation, synchronization and cleanup |
| `phase1/tokenizer_audit.py` | Keyed untruncated lengths, population standard deviation, linear percentiles and estimated truncation loss |
| `phase1/empty_message_audit.py` | Synthetic blanks, ordinary control and natural cleaned blanks |
| `phase1/long_message_audit.py` | Verified token boundaries, longest sample inputs and memory guards |
| `phase1/embedding_validation.py` | Matrix, key, label and normalization checks, repeatability |
| `phase1/performance_benchmark.py`, `phase1/memory_monitor.py` | Timed production passes, batch feasibility, estimates and sampled memory |
| `phase1/reporting.py`, `phase1/runner.py` | Run isolation, metadata, incremental reports, serial family execution and error handling |

The dry run verified `outputs/samples/apachejit_commit_messages_preprocessed_sample_150.parquet` with 150 rows, 15 projects, 10 rows per project, unique ordered composite keys, valid labels and string inputs. Its SHA-256 was `ff242e934a43d7a1f2a4d3547ff4e893075f164839726501298d9b3801a2478e`. The sample has 35 columns including native code-line lists. The original sample generator sorts by project and commit ID. The loader checks this order without sorting or resampling. Missing original messages are counted. Missing cleaned inputs stop validation. Empty and whitespace-only strings are retained.

During manual execution, the loader checks the original sample CSV identities in sequence and streams the enriched and cleaned full Parquet files in batches of 512 rows. It checks full row counts and project membership, resolves each sampled key exactly once, and compares all applicable source fields including nested lists in their native form. The CSV supplies keys only. An absent source is reported as skipped. A mismatch stops execution. These source comparisons remain pending for the actual data. Equal allocation across projects supports feasibility checks and gives each project equal weight in the sample. Full-data message and label distributions remain unverified by this sample.

### 11.2 Measurement choices and limits

- The registry reads checkpoints, dimensions and configured sequence limits from the production modules. Import checks confirmed the five configurations in Section 10.2. Jina loads both adapters once and runs them sequentially. Its shared load time and memory measurements carry the same load ID for both configurations. Count that load once. Each family is released before the next. Filtered investigations use the same production loaders.
- Token counts include special tokens and CommitBART's `[MSG]` marker. Sentence Transformers uses its own preprocessing with truncation disabled for the length audit. The non-special count excludes registered special IDs and the marker, including any registered unknown ID. Total estimated loss sums the excess above the limit and divides by total untruncated tokens for the loss fraction. Diagnostics additionally measure the actual truncated input length.
- Single-message probes target half the limit, one token below, exactly at and 32 above, plus the three longest sample inputs per configuration. A bounded search verifies the token count before inference. The cap is 8,224 input tokens. Probes require at least 2 GiB available memory, increased to 4 GiB above 4,096 tokens. When both MPS counters are available, the same margin applies to recommended working-set size minus driver allocation. These heuristics can skip probes and cannot guarantee sufficient memory. The minimum chunk count is a lower bound that ignores repeated structural overhead.
- The common batch size defaults to 4, with one warm-up on the first batch and three timed passes over the same ordered sample per size. Additional sizes are optional. Synchronization brackets MPS and CUDA timings. Encoding includes tokenization, inference, CPU transfer and float32 normalization. Loading, validation, reporting and serialization are timed separately from encoding or excluded from its timer. Throughput uses sample rows divided by mean elapsed seconds. Population standard deviation describes repetition variability.
- Full-data time estimates scale the sample mean to 106,674 rows. Dense storage estimates use four bytes per element and exclude keys and file overhead. Actual token lengths, padding, device load and memory pressure can change throughput. Sample coverage applies only to the sample.
- Memory sampling defaults to 50 ms and includes operation boundaries. RSS describes the resident process. System available memory is an estimate. MPS current allocation tracks tensors and driver allocation includes cached memory. These quantities overlap on unified memory. Keep them separate. Sampled maxima can miss transient peaks. Unavailable counters are recorded as missing.
- Each sample pass checks the saved key and label table, expected shape, NumPy float32 dtype, finite values and unit norms within absolute tolerance 1e-5. An exact zero is permitted only for an empty or whitespace-only input. Repeats compare against the first pass at each size using absolute tolerance 1e-4 and relative tolerance 1e-3, with matching zero positions. Cosines exclude zero pairs. These provisional tolerances apply within a configuration and device. The first pass of the first successful size is saved after validation and a serialization read-back check. Alignment relies on the production wrappers returning outputs in input order.
- A complete successful configuration with verified sources and all checks performed is feasible under the tested settings. A validated matrix with incomplete checks or failures elsewhere is conditionally feasible. A load failure or absence of a validated matrix after benchmarking is infeasible under the tested settings. Diagnostic-only runs leave feasibility undetermined when loading succeeds. The runner returns 1 for failed checks, 2 for CLI or input validation errors and 0 for successful execution. Review skipped checks separately.
- Exact revisions are recorded when exposed by loaded configuration or identifiable tokenizer snapshot files. Unavailable revisions and licenses remain null. License review, immutable adapter provenance, empty-message policy, truncation versus chunking, predictive tuning and cross-project safeguards remain open. CommitBART's message-only adaptation remains provisional. No predictive evaluation or encoder ranking belongs to this phase.

### 11.3 Verification

Added `tests/test_phase1_dataset.py`, `tests/test_phase1_audits.py`, `tests/test_phase1_runner.py` and `tests/test_phase1_classifier_pipeline.py`. The classifier test uses synthetic embeddings with 768 and 1024 dimensions, shuffled composite-key lookups, optional numerical features and training-only scaling before logistic regression. It checks fit and prediction compatibility without reporting scores.

The final offline test command `HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q tests/test_phase1_*.py` produced **62 passed in 7.00 seconds**. PyTorch native initialization required execution outside the filesystem sandbox. Syntax compilation, encoder imports, CLI help, full and filtered dry runs and `git diff --check` passed. The initial two test failures involved a duplicate key in a distribution fixture and a mock keyword mismatch. Both were corrected. The test suite exercises synthetic data and mocked operations. Actual MPS feasibility, production token behavior and resource use await manual execution.

`pyproject.toml` and `uv.lock` now declare the already resolved `psutil` for runtime memory monitoring and `scikit-learn` for development tests. No new package versions were required.

### 11.4 Manual commands from the repository root

```bash
uv run python -m experiment.commit_message_encoding.run --help
uv run python -m experiment.commit_message_encoding.run --dry-run
uv run python -m experiment.commit_message_encoding.run
```

The last command starts the full Phase 1 comparison on MPS. Optional filtered and batch-size runs follow.

```bash
uv run python -m experiment.commit_message_encoding.run --encoder mpnet
uv run python -m experiment.commit_message_encoding.run --investigation tokenizer
uv run python -m experiment.commit_message_encoding.run --encoder commitbart --investigation empty_messages
uv run python -m experiment.commit_message_encoding.run --encoder jina_classification --encoder jina_text_matching --investigation benchmark --investigation embedding_validation --device mps --batch-sizes 4 8 --warmups 1 --repeats 3 --memory-interval 0.05
```

Repeat `--encoder` for any of `mpnet`, `jina_classification`, `jina_text_matching`, `gtr_t5`, `commitbart`. Repeat `--investigation` for `tokenizer`, `empty_messages`, `long_messages`, `benchmark`, `embedding_validation`. Benchmarking always validates generated embeddings. Explicit embedding validation requires benchmarking in the same run. Device choices are `mps`, `cpu` and `cuda`. Use `--output-dir PATH` to change the parent directory. Dry runs check settings and the local sample without model loading, source scans or report writes.

Each execution uses a new UTC timestamp and unique suffix under `outputs/experiments/commit_message_encoding/phase1/`. This extra directory level protects earlier comparisons from partial or filtered runs. Each run contains `experiment_config.json`, `dataset_validation.json`, `encoder_comparison.csv`, `encoder_comparison.json` and `experiment_report.md`. The `reports/` directory contains `token_lengths.parquet` and CSV tables for tokenizer statistics, empty and long messages, performance, memory, embedding validation and reproducibility as applicable. Additional error and skipped-check tables appear when needed. The `embeddings/` directory holds `sample_keys.parquet` with row, composite identity and label, and one validated `<encoder>.npy` per successful benchmark. Standalone diagnostic scripts use `outputs/investigation/`.

---

## 12. Phase 2.1 tokenizer audit implementation — 2026-12-29

**Implementation and lightweight verification complete. Full-dataset execution pending.** The Phase 1 findings report records run `20261229T135924Z-acc444ce` and retains all five configurations. Its 150-row sample had no over-limit inputs. The full-data audit will determine coverage independently. This entry records implementation choices and checks only.

### 12.1 Scope and architecture

The preferred direction is standard encoding for messages within each configured limit and future tokenizer-aware, structure-preserving chunking for longer messages. The intention is to retain content without deliberate truncation. LangChain is a candidate for Phase 2.2. Splitters, separators, overlap, aggregation, empty-message representation, memory safeguards and final input policies remain open until the Phase 2.1 evidence is reviewed.

- Updated `experiment/commit_message_encoding/config.py` and `run.py` with audit settings and explicit `--phase 2.1` routing. The default entry point still runs Phase 1.
- Extracted reusable row validation in `phase1/dataset.py`, input formatting on `Spec` in `phase1/encoder_registry.py` and distribution calculations in `phase1/tokenizer_audit.py`. Phase 1 retains its balanced sample, sorted keys and cleaned-input requirements. Reused family grouping, revision lookup, environment metadata and JSON writing from Phase 1.
- Added `phase2/__init__.py` and `phase2/tokenizer_audit/__init__.py` under `experiment/commit_message_encoding/`. The new audit package contains the modules below.

| Module | Responsibility |
| --- | --- |
| `dataset.py` | Footer preflight, five-column projection, row integrity, source order, class and message counts, fingerprints |
| `tokenizer_registry.py` | Local tokenizer loading, saved preprocessing settings, checkpoint and class checks, mapping five configurations to four pipelines |
| `token_lengths.py` | Bounded untruncated batches, structural and pooling counts, overflow, keyed per-message records |
| `coverage_analysis.py` | Distributions, thresholds, project and label descriptions, empty cases, longest messages and their union |
| `chunking_estimates.py` | Capacity-based lower bounds and workload summaries |
| `consistency.py` | Phase 1 per-key comparisons, metadata checks and discrepancy records |
| `runner.py`, `reporting.py` | Serial execution, progress, timings, error handling, unique run directories and reports |

No dependency changes were required. The installed Transformers, Sentence Transformers, pandas, PyArrow and NumPy versions support the implementation. The production encoder modules, preprocessing pipeline, Phase 1 findings and README retain their existing contents.

### 12.2 Source and tokenizer contracts

The audit projects `project`, `commit_id`, `buggy`, `commit_message` and `commit_message_clean` from the cleaned Parquet file. It verifies 106,674 rows, 15 projects, unique nonblank composite keys, binary labels and text types before tokenization. It retains zero-based Parquet row order and records project counts, class totals, missing values, empty strings and whitespace-only inputs. The file SHA-256 is streamed separately from the column projection. A second SHA-256 follows the preprocessing investigation's ordered compact JSON message convention. The historical count of 72 exactly empty cleaned messages and the message fingerprint are comparison references. Differences are recorded alongside the observed values. Missing cleaned values retain their identities with null measurements.

The CPU audit uses cached files only. It resolves the tokenizer configuration snapshot, checks its revision where available and verifies tokenizer identity, class and fast-tokenizer setting. It never constructs a SentenceTransformer or AutoModel. MPNet and GTR-T5 use the same AutoProcessor path and sequence-limit settings as the installed Sentence Transformers 6.3.0 input module. The current saved configurations have no default prompt or extra lowercasing. Plain strings pass through without extra stripping. The processor retains its native normalization. The loader rejects unsupported changes to that contract. Jina uses AutoTokenizer once for both adapters, preserving the configured 8,192-token limit separately from the reported tokenizer maximum of 8,194. CommitBART uses AutoTokenizer with `use_fast=False` and the shared `[MSG]` plus space prefix.

Offline checks on synthetic inputs confirmed the cached tokenizer classes and framing counts. MPNet and Jina insert two framing tokens, GTR-T5 inserts one, and CommitBART adds one end token plus the explicit marker. The audit rechecks framing on each measured input. Unknown IDs belong to content. Only the injected marker contributes to framing, even when a literal marker appears in the message. CommitBART's production mask excludes all registered special IDs, including unknown IDs, and all marker IDs. The other pipelines pool all attended tokens. Pooling eligibility describes the untruncated sequence and does not predict an embedding.

The raw Phase 1 archive was absent from this checkout. The audit checks `reports/token_lengths.parquet`, `embeddings/sample_keys.parquet` and `experiment_config.json` under the reference directory. It matches the 150 pilot keys, limits, lengths and overflow flags independently for both Jina adapters and the other configurations. It also checks labels, formatting, tokenizer identity and available revisions. Historical maxima are secondary checks. Missing files produce skipped or partial checks. Discrepancies retain row-level evidence and cause a nonzero exit. Matching lengths cannot establish identical token IDs. Immutable model and adapter revisions and license verification remain outstanding.

### 12.3 Statistical conventions

- Use all valid observations, including blanks and extremes. Report population standard deviation and linearly interpolated percentiles through 99.9 for total input and content lengths. Per-message excess fractions include zero-overflow cases with positive total length. Undefined ratios are unavailable.
- Excess equals the positive part of total length minus the configured limit. Message percentages use valid messages in the relevant group. Token percentages use total input tokens in that group. Affected-only excess statistics use over-limit messages. Excess is hypothetical exposure. Thresholds above the configured limit are descriptive.
- Project, label and project-by-label groups use their own denominators. Empty-case percentages use all rows in each group. The analysis is descriptive and labels do not affect encoding decisions.
- The longest 30 inputs per tokenizer use descending total length and ascending source row for ties. Character counts use Unicode code points and word counts use whitespace splitting. Retrieval uses composite keys and original row positions.
- With content count C and verified fixed framing F, capacity K equals the configured limit minus F. A nonempty input contributes at least one unit and otherwise uses ceil(C / K). Empty and whitespace-only inputs contribute zero to this planning baseline. Missing inputs and unknown capacities yield unavailable estimates. Additional units compare against one per nonempty message. The estimates assume unchanged content tokenization, repeated framing and no overlap. Real splitting can require more units. The estimates do not imply runtime or a final policy.

### 12.4 Verification and execution

Added `tests/test_phase2_tokenizer_audit.py` and `tests/test_phase2_runner.py`. The combined offline command `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q tests/test_phase1_*.py tests/test_phase2_*.py` produced **92 passed in 8.53 seconds**. Tests cover projected synthetic datasets, bounded tokenization, framing, pooling eligibility, summaries, missing and discrepant references, partial failures, CLI routing and output isolation. Model construction and embedding functions are blocked in the loader and runner tests. Four synthetic rows yielded 16 primary records across the four pipelines. Offline cached-tokenizer checks used synthetic text only. Syntax compilation, CLI help, the default Phase 1 dry run, complete and filtered Phase 2.1 dry runs and `git diff --check` passed.

The Phase 2.1 dry run verified the Parquet footer and expected workload of 426,696 primary records. It did not read the full message view or create results. The actual full-dataset audit, independent empty-count verification and reference comparison remain pending. No tokenizer downloads, model weights, inference or embedding generation were involved.

Run from the repository root on the Mac mini.

```bash
uv run python -m experiment.commit_message_encoding.run --phase 2.1 --help
uv run python -m experiment.commit_message_encoding.run --phase 2.1 --dry-run
uv run python -m experiment.commit_message_encoding.run --phase 2.1
```

Use `--phase1-dir PATH` to point to the original run directory if restored elsewhere. The default reference is `outputs/experiments/commit_message_encoding/phase1/20261229T135924Z-acc444ce/`. Override `--dataset`, `--output-dir`, `--batch-size` (default 256), `--longest` (default 30) and `--thresholds` as needed. Repeat `--tokenizer` for `mpnet`, `jina`, `gtr_t5` or `commitbart`. The default thresholds are 64, 128, 256, 384, 512, 768, 1024, 2048, 4096 and 8192.

Each execution creates a unique directory at `outputs/experiments/commit_message_encoding/phase2/tokenizer_audit/<run_id>/`. It contains `experiment_config.json`, `dataset_validation.json`, `audit_summary.json` and `audit_report.md`. Under `reports/`, `token_lengths.parquet` contains one row per source commit and tokenizer with identity, label, text flags, lengths, framing, unknown and pooling counts, exposure, capacity and minimum units. `empty_message_identities.parquet` contains flagged rows. `phase1_consistency.json` records reference availability and differences. CSV tables cover tokenizer statistics, sequence-limit exposure, threshold coverage, project and label groups, empty-message summaries, longest messages and their union, overall and project chunk estimates, and execution statistics. Completed pipelines remain available after a later tokenizer failure. Review the status and reference checks before interpreting the audit.

## 13. Phase 2.2 implementation — 2026-12-30

**Implementation and lightweight verification complete. Experimental execution and researcher approval pending.** The completed Phase 2.1 audit supersedes the execution status recorded in §12. See [Phase 1 feasibility](PHASE1_ENCODER_FEASIBILITY_REPORT.md) and [Phase 2.1 tokenizer audit](PHASE2_1_TOKENIZER_AUDIT_REPORT.md). The objective is to validate lossless long-input handling, empty-input handling, aggregation and bounded production settings. Defect labels are retained for identity checks only. No predictive selection occurs here.

### 13.1 Approved design and scope

1. Keep standard production encoding for every nonempty input that fits. Split only actual overflow with LangChain's tokenizer-aware `RecursiveCharacterTextSplitter`. Preserve the source rather than intentionally truncating it.
2. Use zero overlap to avoid intentional content duplication and simplify aggregation. Relationships spanning adjacent chunks may be weakened because chunks are encoded independently. Zero overlap was selected as a controlled methodological choice and has not been established as empirically superior to overlapping strategies.
3. Give each independently encoded, normalized chunk equal weight. Compute the element-wise mean in float32 and normalize the result in float32. This operation follows the encoder's own token-level pooling. Length is not an established proxy for defect information. Short technical statements can be important, and equal coefficients avoid automatically downweighting them. The method is simple and has no trainable parameters. It is partition-sensitive. A short uninformative fragment can count as much as a long informative chunk, and splitting one section into several chunks can increase its collective influence. Independent encoding and averaging cannot reproduce full-context encoding in general. Predictive superiority has not been established.
4. Retain every commit. A temporary exact-empty mask assigns native-dimensional float32 zeros without inference, placeholders or new predictive features. This provides a consistent representation for missing content. Its optimality is unknown. Reject missing, invalid and whitespace-only whole inputs. Never convert an invalid aggregate to a zero representation.
5. Combine the overflow union, cleaned-empty identities and unchanged Phase 1 pilot. Use synthetic edge cases, independent numerical tests, pilot regression and a bounded short/long benchmark. Keep the actual hierarchy and batch choices open for researcher review.

### 13.2 Implementation and measurement contracts

`config.py` and `run.py` extend the shared CLI. The new `phase2/chunking_validation/` package contains the following components.

- `dataset.py` reuses Phase 2.1's projected Parquet reader, byte SHA-256 and ordered compact JSON message fingerprint, plus Phase 1's sample reader. It checks the complete audit against source rows, keys, labels, flags, counts, configured limits, pinned revisions, theoretical distributions and nested overflow sets. It resolves the original sample in pilot order and selects the disjoint union in source order. A separate mapping restores pilot order.
- `chunking.py` and `separator_comparison.py` compare literal separators `["\n\n", "\n", " ", ""]` and `["\n\n", "\n", ". ", "! ", "? ", "; ", " ", ""]`. Punctuation is a boundary heuristic, without linguistic or semantic classification. Keep delimiters at the end, disable stripping and regex matching, and set overlap to zero. Raw fragment costs exclude structural tokens. Each nonempty fragment costs at least one planning unit because the installed merge loop can retain trailing zero-cost fragments. Capacity subtracts verified framing once. Every complete chunk is retokenized untruncated through Phase 2.1 formatting, including CommitBART's injected `[MSG] `. The stored text contains only the source slice. Oversized merged chunks are bisected at character midpoints until they fit. Each child strictly shrinks, independent of token-count monotonicity. A single offending character fails explicitly. Validate half-open contiguous offsets, exact concatenation and independent repeatability. Preserve zero-usable fragments in reconstruction and reports but exclude them from inference and the mean. Fail when a nonempty message has no usable units.
- `aggregation.py` and `encoding_pipeline.py` require matching untruncated production token IDs and lengths before encoding, check per-unit and final finite float32 matrices, retain single vectors unchanged, and reject cancellation at mean norm ≤ 1e-5. Unit-norm absolute tolerance is 1e-5 with zero relative tolerance. Validate keyed ordering and both directions of the zero-mask contract.
- `regression.py` compares the reindexed pilot against direct production encoding in the same session and separately against saved Phase 1 matrices. Phase 1 tolerances are absolute 1e-4 and relative 1e-3. Report exact equality, deltas and cosine diagnostics. Missing artifacts are unavailable. Unverified or changed revisions, precision, software, device, hardware or batch settings make historical comparison inconclusive even when values match.
- `production_readiness.py` reuses Phase 1 synchronized timings and memory monitoring. Compare up to 16 longest and 16 shortest eligible actual units in fixed order, including Jina's observed maximum. Measure wrapper time including tokenization and CPU transfer, separately from model load, warmup and report writing. Report units per second, not whole-dataset runtime. Run increasing candidates and stop escalation after failure or a guard stop. Reserve 2 GiB by default plus a conservative attention allowance of batch × longest² × 16 × 4 × 3 bytes. Check available memory and, where supported, 80% of the MPS recommended budget against driver allocations. These are engineering heuristics with no OOM guarantee. RSS and MPS counters overlap and must not be summed. Sampling can miss peaks. Prefer the smallest successful candidate within 5% of the fastest qualifying throughput, subject to consistency and human review. Larger candidates may fail or be skipped.
- `runner.py`, `reporting.py` and `provenance.py` isolate stages and model families, share the Jina base and its two loaded adapters, preserve partial evidence, and join compatible runs by dataset, audit, tokenizer metadata and ordered partition digests. A completed stage means the requested work ran. Consult individual outcomes and outstanding checks before interpreting results. Readiness never grants automatic approval.

Added `langchain-text-splitters` 1.2.0 via `uv add langchain-text-splitters` and updated `pyproject.toml` and `uv.lock`. No existing dependency versions changed. No full LangChain framework or additional embedding model was added. The existing loaders had no way to request a specific cached revision. Optional snapshot arguments in the four model loaders, Phase 1 registry and Phase 2.1 tokenizer loader preserve unpinned calls. Phase 2.2 explicitly requests the audited immutable snapshot for tokenizer, model and any Jina adapter subfolder, cache-only. Checkpoint identifiers, production tokenization, precision, pooling and normalization are unchanged.

The local cache contained weight entries at all four audited snapshots, including both Jina adapters. The MPNet and GTR-T5 cached README front matter declared `apache-2.0`. Source paths are recorded when available. Jina, its adapters and CommitBART require additional license evidence. Historical model and adapter revisions were absent in the Phase 1 configuration. Cache presence and a tokenizer hash cannot establish historical weight identity. Resolve provenance and licensing before Phase 2.3.

### 13.3 Lightweight verification and acceptance criteria

Added `tests/test_phase22_chunking.py` and `tests/test_phase22_validation.py`. The offline suite covered both hierarchies, unusual text, non-additivity and fallback, reconstruction, framing, numerical safeguards, row and zero alignment, optional loader pins, missing history, staged execution with mocked models, output isolation, memory stops and evidence consistency.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q tests/test_phase1_audits.py tests/test_phase1_dataset.py tests/test_phase1_runner.py tests/test_phase2*.py
```

**157 passed in 8.80 seconds.** Compilation, imports, CLI help and dry runs for all three phase routes passed. An offline synthetic-text probe with the four cached tokenizers matched the archived metadata and reconstructed the test text for both hierarchies. No neural weights were loaded. No real separator comparison, 380-commit validation, model benchmark, classifier or full embedding generation ran.

The read-only Phase 2.2 dry run used the locally archived Phase 1 directory and an extracted copy of the Phase 2.1 audit outside this checkout. It matched the file and cleaned-message fingerprints, 426,696 audit records and three disjoint groups of 158, 72 and 150 commits, yielding 380 source identities. Expected routing totals were 1,278 standard, 262 chunked and 360 direct zeros across five configurations. Theoretical overflow chunk totals were 353 MPNet, 219 GTR-T5 and 12 CommitBART. These are ideal-packing estimates, not measured split counts or guaranteed lower bounds.

Actual acceptance requires both hierarchies evaluated over all 262 overflow instances, deterministic exact partitions, no introduced overlap, no over-limit fragments and reviewed manual examples. Verify all 1,900 final records in native dimensions, 72 exact zeros per configuration, no unexpected zeros, finite normalized nonempty vectors, independently checked means and successful ordinary-message regression. Resolve incomparable or missing evidence, confirm safe batches, licenses, immutable revisions and reproducible execution metadata. No production hierarchy or batch has been selected.

### 13.4 Staged Mac mini workflow

Run from the synchronized repository root with the original run directories and cached snapshots. Override `--phase1-dir`, `--phase2-audit-dir`, `--dataset` and `--output-dir` if needed. The paths below are the CLI defaults.

```bash
uv sync --locked
phase22() {
  uv run --locked python -m experiment.commit_message_encoding.run --phase 2.2 \
    --phase1-dir outputs/experiments/commit_message_encoding/phase1/20261229T135924Z-acc444ce \
    --phase2-audit-dir outputs/experiments/commit_message_encoding/phase2/tokenizer_audit/20261230T112025Z-ff243d8c \
    "$@"
}
phase22 --help
phase22 --dry-run
phase22 --stage compare
```

Review the comparison, complete examples and fallback cases. Neither compactness nor higher utilization establishes semantic preservation. After researcher approval, set `HIERARCHY` to `default` or `custom`. Record the directory printed by each stage.

```bash
phase22 --stage validate --hierarchy "${HIERARCHY:?set approved hierarchy}" --device mps --validation-batch 4
phase22 --stage benchmark --hierarchy "${HIERARCHY:?}" --device mps \
  --batch-sizes 1 4 8 16 --warmups 1 --repeats 2 --memory-interval 0.05 --reserve-mib 2048
phase22 --stage readiness --hierarchy "${HIERARCHY:?}" \
  --evidence "${COMPARE_DIR:?}" "${VALIDATE_DIR:?}" "${BENCHMARK_DIR:?}"
```

Set the three directory variables to the corresponding complete run paths. Repeat `--encoder` to filter exploratory runs. A filtered execution cannot establish all-encoder readiness. `--stage compare --hierarchy custom` restricts a diagnostic run to that hierarchy. The full comparison omits this option. Validation and benchmarking require explicit selection. Dry runs perform input checks without tokenization, model construction or report writes.

Each stage writes to `outputs/experiments/commit_message_encoding/phase2/chunking_validation/<run_id>/`. Inspect `experiment_config.json`, `validation_summary.json`, `validation_report.md`, and `reports/` for dataset and reproducibility metadata, `validation_keys.parquet`, `separator_comparison.csv` (including distribution statistics), `content_preservation.csv`, `chunk_details.parquet`, `inspection_examples.parquet` and applicable unit, aggregation, embedding, regression, benchmark, timing and memory tables. The validation stage saves `embeddings/<encoder>.npy` in key-table order. Row numbers in unit reports index that key table. No empty indicator becomes a classifier feature.

### 13.5 Deferred research

Investigate the impact of alternative chunking mechanisms, including semantic chunking, different overlap strategies, and alternative chunk-level aggregation methods on contextual preservation, embedding quality, computational cost and downstream defect-prediction performance.

Alternative missing-modality representation strategies may also be investigated in future work.
