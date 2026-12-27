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
