# Phase 1 — Commit-Message Encoder Feasibility: Experimental Findings

**Project:** ApacheJIT cross-project just-in-time software defect prediction  
**Run ID:** `20261229T135924Z-acc444ce`  
**Run date:** 2026-12-29 (UTC; run identifier 13:59:24Z)  
**Status:** Phase 1 completed on the fixed 150-commit sample; Phase 2.1 not yet executed  
**Run code revision:** `f665e6c235bd9a1bdb106452d2fdb45703b81a19` (clean working tree)  
**Source of record:** the run-generated `experiment_report.md`, `encoder_comparison.csv`, `encoder_comparison.json`, `experiment_config.json`, `dataset_validation.json` and detailed `reports/` archive supplied after execution. Full matrices were not independently inspected during the present analytical review.

> **Scope:** This is **engineering feasibility**, not extrinsic evaluation. No defect-prediction classifier was trained to rank the encoders, and no encoder has been established as superior for predicting `buggy`. The predictive comparison and final model selection remain Phases 3 and 4, respectively.

## 1. Objective and experiment design

Determine whether the current four model families, comprising **five configurations**, reliably generate normalized commit-message embeddings on the 16 GiB Apple M4 Mac mini, and characterize input coverage, empty/long-input behavior, runtime, memory, and repeatability. The identical, fixed **150-commit sample** was used for ordinary benchmarks. The sample is deliberately balanced by project, **not** intended for statistically reliable downstream model ranking.

- **Models:** MPNet, Jina v3 classification adapter, Jina v3 text-matching adapter, GTR-T5-large and experimental CommitBART message-only encoder.
- **Input:** `commit_message_clean`; **target reserved for later prediction:** `buggy`.
- **Common encoding benchmark:** MPS, batch size **4**, **one warm-up batch**, **three timed passes**, memory-sampling interval **50 ms**.
- **Time definition:** tokenizer preprocessing, model inference, CPU transfer and final normalization are included; model loading, warm-up and output serialization are not included in the timed encoding passes.
- **Numerical contract:** NumPy **float32** embeddings with final L2 normalization performed in float32 after inference. CommitBART's message-only pooling is a provisional adaptation.
- **Full-data cost extrapolation:** **106,674 rows**; estimates scale 150-row sample mean throughput linearly. They are not measured full-data runtimes.

## 2. Dataset identity, provenance and integrity

| Dataset check | Recorded result |
| --- | --- |
| Sample rows | **150** |
| Apache projects | **15**, exactly **10** per project |
| Binary labels | **53 buggy**, **97 non-buggy**; pilot positive prevalence **35.33%** |
| Sample identity/order | Unique `(project, commit_id)`, sorted `project, commit_id` in original sample |
| Original and cleaned message values | No missing, empty or whitespace-only inputs in this sample |
| Original sample identities | **Passed** against `outputs/samples/apachejit_enriched_v2_sample_150.csv` |
| Full original dataset comparison | **Passed**; 150/150 keys and checked source columns matched against `outputs/apachejit_enriched_v2.parquet` (106,674 rows) |
| Full cleaned dataset comparison | **Passed**; 150/150 keys and checked source columns matched against `outputs/apachejit_commit_messages_preprocessed.parquet` (106,674 rows) |
| Nested `added_lines` / `deleted_lines` | Included among checked source fields |
| Sample file SHA-256 | `ff242e934a43d7a1f2a4d3547ff4e893075f164839726501298d9b3801a2478e` |

**Interpretation:** The previously open Parquet-sample fidelity check is closed for the checked 150 rows. The positive prevalence here should **not** be interpreted as full-dataset prevalence. The preprocessing project's earlier full-data audit reported **72 cleaned-empty messages**; Phase 2.1 must independently confirm that number and identities.

## 3. Outcome summary

| Encoder | Run status | Phase 1 feasibility | Sample truncation | Failed checks | Skipped checks |
| --- | --- | --- | --- | --- | --- |
| MPNet | Passed | **Feasible** | 0/150 | None | None |
| Jina v3 — classification | Passed | **Conditionally feasible** | 0/150 | None | Long-message cases |
| Jina v3 — text matching | Passed | **Feasible** | 0/150 | None | None |
| GTR-T5-large | Passed | **Feasible** | 0/150 | None | None |
| CommitBART | Passed | **Feasible** | 0/150 | None | None |

All five produced valid pilot embeddings. **Conditional feasibility for Jina classification reflects skipped memory-guarded synthetic long-input checks; it is not an observed out-of-memory failure.**

## 4. Ordinary sample throughput, load time and extrapolation

| Configuration | Dimension | Model load (s) | Mean encode 150 (s) | Sample throughput (commits/s) | Estimated full 106,674 rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| MPNet | 768 | 3.857 | 1.3743 | 109.15 | 16m 17s |
| Jina classification | 1024 | 6.249 shared | 3.7036 | 40.50 | 43m 54s |
| Jina text matching | 1024 | 6.249 shared | 3.5101 | 42.73 | 41m 36s |
| GTR-T5-large | 768 | 1.784 | 2.1631 | 69.35 | 25m 38s |
| CommitBART | 768 | 1.779 | 0.4974 | 301.60 | 5m 54s |

**Estimated summed encoding time:** approximately **2h 13m 19s**, excluding loading, IO, checkpointing, extensive long-input handling and any other overhead. The Jina base model was loaded once for both adapters; the repeated load-time entry is **one shared load**, not two sequential loads. Estimates may materially change with full-dataset length distributions, batch settings and actual memory pressure.

**Computational ranking only:** CommitBART was fastest in the tested sample. This is **not** evidence that it is the strongest defect-prediction representation, or that its message-only pooling is optimal.

### Timing variability and warm-up caveat

The full run records one warm-up **batch**, not a warm-up pass through all messages. The first of three timed passes was materially slower than later passes, especially for MPNet. Inspect the detailed `reports/performance_results.csv` for exact per-pass measurements. This suggests warm-up/caching/input-shape effects, but the experiment does not isolate their cause. Retain all reported passes and avoid reclassifying later passes as the official benchmark without a preregistered rule. Capture **observed** full-data runtime in Phase 2 rather than treating the pilot extrapolation as definitive.

## 5. MPS and process memory

**Sampled peak memory during ordinary encoding**, from `encoder_comparison.json`; GiB = bytes / 2³⁰:

| Encoder | Sampled peak process RSS (GiB) | Peak MPS current allocation (GiB) | Peak MPS driver allocation (GiB) |
| --- | ---: | ---: | ---: |
| MPNet | 0.62 | 0.47 | 1.02 |
| Jina classification | 0.30 | 2.15 | 3.06 |
| Jina text matching | 0.57 | 2.16 | 3.07 |
| GTR-T5-large | 1.19 | 0.85 | 1.02 |
| CommitBART | 1.21 | 0.52 | 1.02 |

Memory measurements require caution: process RSS, MPS allocated tensor memory and driver allocation reflect **overlapping** categories and must **not** be summed. Fifty-millisecond sampling can miss transient peaks. MPS driver allocation includes cached memory, and process RSS can decrease when previously loaded models or host-side buffers are released. These values are stage-specific peaks, **not** a directly comparable measurement of total unified-memory requirements. Jina's memory footprint is shared across its two adapters.

No ordinary 150-message benchmark failed due to memory. This demonstrates feasibility at tested batch size 4, not safety at larger batches or extreme sequence lengths.

## 6. Pilot tokenizer coverage

| Tokenizer/configuration | Mean tokens | Median | 95th percentile | Longest sampled message | Configured limit | Over limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MPNet | 35.59 | 24 | 107.20 | 270 | 384 | 0/150 |
| Jina classification | 39.31 | 28 | 112.95 | 291 | 8192 | 0/150 |
| Jina text matching | 39.31 | 28 | 112.95 | 291 | 8192 | 0/150 |
| GTR-T5-large | 39.32 | 26 | 110.75 | 293 | 512 | 0/150 |
| CommitBART | 33.95 | 24 | 95.65 | 241 | 1024 | 0/150 |

All 150 sampled inputs were shorter than all five configured limits; **estimated pilot token loss was zero**. Token counts are tokenizer- and input-format-specific (including structural overhead), so differences do not directly establish semantic efficiency. A zero-overflow result from 150 rows says **nothing definitive** about the maximum, tails, or truncation fraction across all 106,674 messages. Phase 2.1 must audit the complete cleaned dataset **before** a final truncation/chunking policy is selected.

## 7. Empty and whitespace-only messages

The pilot itself contained **no empty cleaned messages**, so the Phase 1 investigation used explicit diagnostic inputs (empty string, spaces, tabs, newline-only and mixed whitespace, with an ordinary control).

- MPNet, both Jina adapters and GTR-T5 generated **finite, normalized nonzero** embeddings for empty/whitespace-only inputs, reflecting their production pipelines and structural-token handling.
- CommitBART's provisional message-only content pooling yielded a **zero vector** when no usable message-content tokens remained. This was intentional according to its pooling/masking contract, not an unexpected numerical failure.
- Reported ordinary-sample matrices contained **no zero vectors**. The diagnostic differences indicate that **missing semantic content is not represented equivalently** by default across encoder implementations.

**Proposed, not finalized, Phase 2 policy:** preserve all rows and labels; consider assigning the same **zero embedding** to cleaned-empty messages for each encoder, while recording an explicit empty-message flag. If chosen, define the policy before generation, exempt expected zero vectors from the unit-norm invariant, and consider treating the missingness indicator as a controlled downstream ablation rather than silently adding it to some representations but not others. Reconfirm the full-data empty count first; do not alter production wrappers solely on the basis of this report.

## 8. Synthetic long-message investigation

Controlled tokenizer-aware probes exercised messages below, near, at, and above model limits, plus the longest actual pilot messages. Completed above-limit probes verified that the encoder output remains numerically valid when truncation occurs:

| Encoder | Above-limit diagnostic (untruncated input tokens) | Encoded length | Status |
| --- | ---: | ---: | --- |
| MPNet | 416 | 384 | Passed |
| Jina classification | 8224 | — | **Skipped by memory guard** |
| Jina text matching | 8224 | 8192 | Passed |
| GTR-T5-large | 544 | 512 | Passed |
| CommitBART | 1056 | 1024 | Passed |

For Jina classification, probes at **8191**, **8192**, and **8224** tokens were skipped under the runner's resource-headroom heuristic (`insufficient or unknown available memory`). The adapter **did** successfully process a 4096-token probe and the longest ordinary sample inputs. Its skipped cases do **not** demonstrate an out-of-memory exception or incompatibility. Jina text matching passed the corresponding 8192-token bounded probe; that does not automatically establish the same margin for classification when both adapters share a loaded model.

**Follow-up conditional on Phase 2.1 coverage:** if meaningful numbers of actual messages approach these lengths, run targeted, memory-controlled classification probes (potentially batch size 1 and a fresh process). Do not exclude Jina classification merely due to a conservative skip.

## 9. Embedding validation, repeatability and storage

All **15** ordinary-sample validation passes (five configurations × three timed repeats) passed the recorded contracts: expected shape, aligned sample keys/labels, NumPy float32, finite values, zero NaN/Inf, zero unexpected zero vectors and norm tolerance **1e-5**. Configurations saved **150×768** or **150×1024** float32 matrices, respectively.

Reported reproducibility comparisons (timed passes 2 and 3 vs pass 1, for each encoder) had **zero maximum and mean absolute differences**, and reported mean/min cosine similarity **1.0** on all 150 nonzero vectors. This demonstrates repeatability **within the recorded environment, input order and batch settings**; it does not guarantee bitwise identity across different operating systems, accelerators or libraries.

Estimated dense float32 storage for the full data, **excluding metadata/checkpoints**:

| Encoder | Dimensions | Estimated bytes | Approx. MiB |
| --- | ---: | ---: | ---: |
| MPNet | 768 | 327,702,528 | 312.52 |
| Jina classification | 1024 | 436,936,704 | 416.70 |
| Jina text matching | 1024 | 436,936,704 | 416.70 |
| GTR-T5-large | 768 | 327,702,528 | 312.52 |
| CommitBART | 768 | 327,702,528 | 312.52 |
| **Combined** | — | **1,857,980,992** | **1,771.96 MiB (~1.73 GiB)** |

These are matrix storage estimates, not peak model/inference memory requirements.

## 10. Experimental environment and provenance

| Item | Recorded setting |
| --- | --- |
| Platform | `macOS-27.3-arm64-arm-64bit` |
| Hardware | Apple M4, 16 GiB unified memory |
| Device | Apple MPS |
| Python | 3.12.16 |
| PyTorch | 2.16.0 |
| Transformers | 5.27.1 |
| Sentence Transformers | 6.3.0 |
| NumPy | 2.5.5 |
| pandas | 3.1.2 |
| PyArrow | 27.0.0 |
| psutil | 7.2.2 |
| PEFT | 0.22.0 |
| tokenizers | 0.23.3 |
| huggingface-hub | 2.8.0 |
| sentencepiece | 0.2.3 |
| scikit-learn | 1.10.0 |
| Encoding batch size | 4 |
| Timed passes | 3 |
| Warm-up | 1 batch |
| Memory sampling | 0.05 s |
| Normalization tolerance | 1e-5 |
| Repeated-output tolerance | atol 1e-4; rtol 1e-3 |

**Checkpoints/configurations:**

| Configuration | Model identifier | Tokenizer revision recorded | Model revision recorded |
| --- | --- | --- | --- |
| MPNet | `sentence-transformers/all-mpnet-base-v2` | `e8c3b32edf5434bc2275fc9bab85f82640a19130` | Not resolved |
| Jina classification | `jinaai/jina-embeddings-v3-hf` | Not resolved | Not resolved |
| Jina text matching | `jinaai/jina-embeddings-v3-hf` | Not resolved | Not resolved |
| GTR-T5-large | `sentence-transformers/gtr-t5-large` | `51aab2cd10b205ba0f3f1ebaf1d4d5460bbf728d` | Not resolved |
| CommitBART | `NTU-LYZ/CommitBART-unseg` | `e252167a1a2009c2dee5d32e8976a26b10b82e11` | Not resolved |

The checkpoint `model_revision`, `license`, and Jina adapter immutable revision metadata were **null** in the run config. These must be verified and frozen as feasible before Phase 2 production generation. A tokenizer revision alone does not establish a complete immutable model snapshot. Model licensing restrictions must be checked before redistribution or planned deployment; Jina v3's noncommercial terms merit explicit attention.

## 11. Interpretation, limitations and decisions

### Supported conclusions

1. All five candidate configurations **passed ordinary-sample encoding and numerical validation** on the tested MPS machine and batch size.
2. The 150-row sample has verified identity and value correspondence with both full Parquet sources.
3. No sampled message exceeded any encoder's configured sequence limit; **full-dataset context coverage remains unknown**.
4. CommitBART had the highest observed **pilot throughput**, while Jina required the most sampled MPS driver allocation. Neither result predicts defect-classification accuracy.
5. Jina classification is **conditionally feasible** solely because some very long synthetic probes were skipped by the memory guard.
6. The encoding outputs were repeatable under the observed configuration, but portability and full-data numerical behavior remain to be tested.

### Retention decision

**Retain all five encoder configurations for Phase 2.1**. Do not remove Jina classification, do not choose a predictive winner, and do not change encoder pooling, precision or preprocessing solely based on Phase 1 engineering results.

### Limitations

- Small sample, equal project representation, and positive prevalence not necessarily matching full data.
- Warm-up and first-pass timing variability.
- Batch size **4 only** in this run; no measured batch-size scaling results.
- Conservative skip of some Jina classification synthetic long probes.
- 50 ms sampled memory peaks do not measure total peak unified-memory usage.
- No actual full-data throughput or tokenizer coverage yet.
- No supervised/extrinsic defect-prediction evaluation.
- Missing immutable checkpoint and license provenance; experimental CommitBART pooling remains a methodological caveat.

## 12. Phase 2.1 handoff checklist

The **next permitted step** is the **full-dataset tokenizer-only audit**, before selecting long-message handling strategies or generating full embeddings.

1. Audit all **106,674** cleaned messages with the **four distinct tokenizer/formatting configurations** (Jina adapters share tokenization).
2. Report token-length distributions, maxima, percentiles through 99.9%, overflow counts, estimated lost tokens and per-project coverage.
3. Break down truncation exposure by `buggy` label and report class counts; report potential association descriptively, **not** as evidence of causal impact.
4. Identify and inspect the longest actual messages and calculate approximate chunk-count requirements **without** running full embedding inference.
5. Reconfirm all cleaned-empty identities (previous preprocessing count: **72**), missing-message types and provenance against final full Parquet.
6. Investigate source/version-specific token formatting and reserved structural tokens, particularly for experimental CommitBART.
7. Before Phase 2.3 full generation, decide empty-message policy, truncation/chunking policy, batch/memory safeguards, reproducibility metadata, licenses and immutable model/tokenizer/adapter revisions.
8. Keep Phase 3 extrinsic evaluation design: project-held-out LOPO, fixed classifier family and training-only fitting of all learned preprocessing; compare embeddings only, metrics only, TF-IDF and combined representations.
9. Record observed findings in `docs/ABLATION_STUDY_LOG.md`; append dated research decisions rather than rewriting previous plans.

**Phase boundary:** Do **not** begin full-dataset embedding generation merely because Phase 1 passed. Review Phase 2.1 coverage and input-handling choices first.

## 13. Original run artifacts

This document is a synthesis of the **uploaded execution artifacts**, not a replacement for immutable raw results. The run's local output root was:

`outputs/experiments/commit_message_encoding/phase1/20261229T135924Z-acc444ce/`

Expected contents include:

- `experiment_report.md` — run-generated engineering summary.
- `encoder_comparison.csv` and `encoder_comparison.json` — per-configuration status, timing, memory, dimensions.
- `experiment_config.json` — exact environment, encoder metadata and settings.
- `dataset_validation.json` — source alignment and sample integrity.
- `reports/tokenizer_statistics.csv`, `reports/token_lengths.parquet`.
- `reports/empty_message_results.csv`, `reports/long_message_results.csv`.
- `reports/performance_results.csv`, `reports/memory_results.csv`.
- `reports/embedding_validation.csv`, `reports/reproducibility_results.csv`.
- `embeddings/sample_keys.parquet` and five sample `.npy` matrices (not independently revalidated in this review).

**Source preservation:** Keep the original run directory and provenance available for subsequent reproducibility checks; never substitute this summary for the raw measurements.
