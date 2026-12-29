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
