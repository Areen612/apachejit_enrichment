# Phase 2.1 — Full-Dataset Tokenizer Audit

**Date:** 30 December 2026  
**Run:** `20261230T112025Z-ff243d8c`  
**Status:** Completed; principal record-level checks independently verified.

## 1. Objective and experimental context

Phase 1 established engineering feasibility for five encoder configurations on a fixed sample of 150 commits. None exceeded its configured sequence limit. Phase 2.1 characterizes the full cleaned ApacheJIT dataset before designing long-message handling. It measures tokenization requirements, hypothetical truncation exposure, empty-input behavior and theoretical chunking workload. It does not generate embeddings, evaluate prediction performance or select a winning encoder.

The preferred subsequent strategy is standard encoding for inputs within each encoder's configured limit and tokenizer-aware, structure-preserving chunking for over-limit inputs. LangChain remains a candidate, not a finalized dependency or algorithm. Intentional truncation is not the preferred production strategy.

## 2. Execution and reproducibility

| Item | Value |
|---|---|
| Dataset | outputs/apachejit_commit_messages_preprocessed.parquet |
| Dataset SHA-256 | db06c8b0f2e39b87ba20b88ed544db0044280340dba6cea8bb4b1f818ac20438 |
| Message SHA-256 | 2a97ce70f70a06037161d046accd0a1f3121dc8eb77662ee53e593450c927d01 |
| Git revision | 53d5724413ade22b4b7e921f0374752ec7fceb62 |
| Working tree | Clean |
| Hardware | Apple M4, 16 GiB unified memory |
| Device | CPU |
| Platform | macOS-27.3-arm64-arm-64bit |
| Python | 3.12.16 |
| Batch size | 256 |
| Longest-message selection | 30 per tokenizer |
| Phase 1 reference | 20261229T135924Z-acc444ce |
| Reported total elapsed time | 12.75 seconds |

Package versions: PyTorch 2.16.0, Transformers 5.27.1, Sentence Transformers 6.3.0, NumPy 2.5.5, pandas 3.1.2, PyArrow 27.0.0, tokenizers 0.23.3, huggingface-hub 2.8.0, sentencepiece 0.2.3, PEFT 0.22.0, psutil 7.2.2, scikit-learn 1.10.0.

Implementation testing reported 92 lightweight Phase 1 and Phase 2.1 tests passing in 8.53 seconds. The audit used cached tokenizers without pretrained neural network inference. No new dependencies were introduced.

Execution command:

```bash
uv run python -m experiment.commit_message_encoding.run \
  --phase 2.1 \
  --phase1-dir outputs/experiments/commit_message_encoding/phase1/20261229T135924Z-acc444ce
```

## 3. Dataset integrity

The audit read five columns: project, commit_id, buggy, commit_message and commit_message_clean. Original Parquet order was preserved through zero-based source_row. The composite identity is (project, commit_id).

| Measurement | Result |
|---|---:|
| Commits | 106,674 |
| Projects | 15 |
| Buggy | 28,239 (26.47%) |
| Non-buggy | 78,435 (73.53%) |
| Distinct tokenizer pipelines | 4 |
| Encoder configurations | 5 |
| Expected and observed primary records | 426,696 |
| Missing cleaned messages | 0 |
| Exactly empty cleaned messages | 72 |
| Whitespace-only cleaned messages | 0 |
| Historical empty-count discrepancy | 0 |

Dataset validation passed without deviations. The historical message fingerprint matched. Original messages contained no missing, empty or whitespace-only entries.

## 4. Tokenizer configuration and measurement conventions

| Pipeline | Checkpoint | Configured limit | Framing | Content capacity |
|---|---|---:|---:|---:|
| MPNet | sentence-transformers/all-mpnet-base-v2 | 384 | 2 | 382 |
| Jina | jinaai/jina-embeddings-v3-hf | 8192 | 2 | 8190 |
| GTR-T5 | sentence-transformers/gtr-t5-large | 512 | 1 | 511 |
| CommitBART | NTU-LYZ/CommitBART-unseg | 1024 | 2 | 1022 |

Jina classification and text matching share one tokenizer pipeline. Its tokenizer reports a maximum of 8194, distinct from the configured encoder limit of 8192. MPNet and GTR-T5 reproduce Sentence Transformers preprocessing; Jina uses cleaned text directly; CommitBART uses the injected [MSG] marker followed by a space and cleaned text. CommitBART uses the slow tokenizer; the other three are fast tokenizers according to the run metadata.

Tokenizer snapshot revisions:

| Pipeline | Revision |
|---|---|
| MPNet | e8c3b32edf5434bc2275fc9bab85f82640a19130 |
| Jina | d18862d9a48706220815554fac3ebb4dfa46fc28 |
| GTR-T5 | 51aab2cd10b205ba0f3f1ebaf1d4d5460bbf728d |
| CommitBART | e252167a1a2009c2dee5d32e8976a26b10b82e11 |

Lengths were measured without padding or truncation. Framing includes tokenizer-inserted tokens and the injected CommitBART marker. Content includes unknown IDs and literal reserved tokens from the message. Pooling eligibility is distinct: CommitBART excludes registered special IDs and every marker, while other pipelines use attended positions. Population standard deviation and linear percentiles include all valid rows, including blanks. Excess tokens = max(total input tokens − configured limit, 0). Message percentages use valid group message counts; token percentages use total group input tokens. Thresholds above configured limits are descriptive only.

## 5. Full-dataset token distributions

| Statistic | MPNet | Jina | GTR-T5 | CommitBART |
|---|---:|---:|---:|---:|
| Total input tokens | 3,010,232 | 3,343,236 | 3,331,159 | 2,888,081 |
| Total content tokens | 2,796,884 | 3,129,888 | 3,224,485 | 2,674,733 |
| Minimum input length | 2 | 2 | 1 | 2 |
| Mean | 28.2190 | 31.3407 | 31.2275 | 27.0739 |
| Population SD | 37.0929 | 40.2827 | 41.8316 | 33.4054 |
| Median | 22 | 25 | 24 | 21 |
| P75 | 30 | 34 | 34 | 31 |
| P90 | 44 | 48 | 50 | 43 |
| P95 | 69 | 75 | 76 | 64 |
| P99 | 170 | 187 | 191 | 157 |
| P99.9 | 436.308 | 481.981 | 492.327 | 400.327 |
| Maximum | 1636 | 1787 | 1863 | 1410 |

The 99th percentile fits every configured limit. Overflow is concentrated in the extreme upper tail. Differences in token counts reflect tokenizer granularity, not semantic quality. Coverage was also measured at 64, 128, 256, 384, 512, 768, 1024, 2048, 4096 and 8192 tokens; detailed results are retained in coverage_by_threshold.csv.

## 6. Sequence-limit exposure

| Metric | MPNet | Jina | GTR-T5 | CommitBART |
|---|---:|---:|---:|---:|
| Fitting messages | 106,516 | 106,674 | 106,576 | 106,668 |
| Over-limit messages | 158 | 0 | 98 | 6 |
| Overflow rate (%) | 0.14811 | 0 | 0.09187 | 0.00562 |
| Coverage (%) | 99.85189 | 100 | 99.90813 | 99.99438 |
| Total excess tokens | 33,350 | 0 | 27,715 | 867 |
| Excess / all input tokens (%) | 1.10789 | 0 | 0.83199 | 0.03002 |
| Mean excess among affected | 211.08 | N/A | 282.81 | 144.50 |
| Median excess among affected | 124.5 | N/A | 159 | 106 |
| Maximum excess | 1252 | 0 | 1351 | 386 |
| Maximum individual excess (%) | 76.53 | 0 | 72.52 | 27.38 |

Although overflow rates are small, the longest MPNet input exceeds its limit by 1252 tokens, or 76.53% of its formatted length. These are hypothetical exposure measurements, not actual discarded tokens or measured semantic loss. Neither Jina adapter requires chunking at its configured limit for this dataset.

## 7. Cross-encoder overlap (additional record-level analysis)

The 262 tokenizer-message overflow instances represent exactly 158 distinct commits (0.14811% of the dataset).

| Overflow combination | Unique commits |
|---|---:|
| MPNet only | 60 |
| MPNet and GTR-T5 only | 92 |
| MPNet, GTR-T5 and CommitBART | 6 |
| Total | 158 |

The observed CommitBART overflow set is contained in the GTR-T5 set, which is contained in the MPNet set. This is an empirical property of this dataset and configuration, not a general relationship between tokenizers. The 158-commit union provides a focused real-data validation set for Phase 2.2.

## 8. Theoretical chunking workload

Under fixed framing, unchanged token counts and no overlap, the planning estimate is max(1, ceil(content tokens / content capacity)) for nonempty inputs. Blank inputs contribute zero units to this planning baseline; this is not a final empty-message encoding policy.

| Pipeline | Nonempty baseline | Minimum estimated units | Additional units | Increase (%) |
|---|---:|---:|---:|---:|
| MPNet | 106,602 | 106,797 | 195 | 0.18292 |
| Jina (per adapter) | 106,602 | 106,602 | 0 | 0 |
| GTR-T5 | 106,602 | 106,723 | 121 | 0.11351 |
| CommitBART | 106,602 | 106,608 | 6 | 0.00563 |
| All five configurations | 533,010 | 533,332 | 322 | 0.06041 |

| Estimated chunks per affected message | MPNet | GTR-T5 | CommitBART |
|---|---:|---:|---:|
| 2 | 131 | 79 | 6 |
| 3 | 18 | 15 | 0 |
| 4 | 8 | 4 | 0 |
| 5 | 1 | 0 | 0 |

The estimated increase in encoding units is small, supporting investigation of content-preserving chunking. It is not a runtime estimate or a guaranteed bound under arbitrary text re-tokenization. Actual separator choices, overlap, framing and re-tokenization can change chunk counts. Long sequences, padding and batching affect inference cost.

## 9. Defect-label analysis

| Pipeline | Mean buggy length | Mean non-buggy length | Relative increase |
|---|---:|---:|---:|
| MPNet | 36.60 | 25.20 | 45.24% |
| Jina | 40.77 | 27.95 | 45.90% |
| GTR-T5 | 40.97 | 27.72 | 47.83% |
| CommitBART | 35.66 | 23.98 | 48.66% |

| Pipeline | Buggy overflow (rate) | Non-buggy overflow (rate) | Rate ratio |
|---|---:|---:|---:|
| MPNet | 107 (0.37891%) | 51 (0.06502%) | 5.83 |
| Jina | 0 (0%) | 0 (0%) | Undefined |
| GTR-T5 | 67 (0.23726%) | 31 (0.03952%) | 6.00 |
| CommitBART | 4 (0.01416%) | 2 (0.00255%) | 5.55 |

Buggy commits constitute 26.47% of the full dataset but 67.72% of MPNet overflow cases, 68.37% of GTR-T5 overflow cases and 66.67% of CommitBART overflow cases. CommitBART has only six affected observations, so its ratio should be interpreted cautiously.

The pooled association indicates disproportionate exposure of the defective class to hypothetical truncation. It does not establish causation, the importance of omitted content, or a predictive advantage from chunking. Project conventions and other confounders may explain part of the association. Label-level and project-by-label summaries are descriptive only; the encoding policy must remain label-independent. Do not tune chunking or select encoders using held-out project labels.

## 10. Project-level findings

MPNet overflow by project, independently counted from the exported records:

| Project | Commits | Overflow | Rate (%) |
|---|---:|---:|---:|
| Spark | 1465 | 52 | 3.54949 |
| Zeppelin | 1451 | 21 | 1.44728 |
| ZooKeeper | 839 | 6 | 0.71514 |
| Kafka | 2384 | 16 | 0.67114 |
| HBase | 8730 | 36 | 0.41237 |
| Flink | 11691 | 9 | 0.07698 |
| Ignite | 12036 | 8 | 0.06647 |
| Hive | 6842 | 2 | 0.02923 |
| Groovy | 8059 | 2 | 0.02482 |
| Camel | 22700 | 4 | 0.01762 |
| Cassandra | 8159 | 1 | 0.01226 |
| Hadoop | 11964 | 1 | 0.00836 |
| ActiveMQ | 6126 | 0 | 0 |
| Hadoop HDFS | 2907 | 0 | 0 |
| Hadoop MapReduce | 1321 | 0 | 0 |

Spark's rate is approximately 24 times the pooled MPNet rate. Aggregate coverage can conceal project-specific exposure, relevant to the cross-project setting. The full four-tokenizer project and project-by-label summaries remain in the raw reports; no causal or predictive conclusion follows from these descriptive differences.

## 11. Empty-message behavior

The 72 exactly empty cleaned messages (0.06750% of commits) comprise 12 buggy and 60 non-buggy commits. The original messages were nonempty. The empty-message export contains 288 records (72 × 4 tokenizers).

| Condition | MPNet | Jina | GTR-T5 | CommitBART |
|---|---:|---:|---:|---:|
| No content tokens | 72 | 72 | 72 | 72 |
| No usable content tokens | 72 | 72 | 72 | 72 |
| No pooling-eligible tokens | 0 | 0 | 0 | 72 |
| Nonempty messages with no usable content | 0 | 0 | 0 | 0 |

MPNet, Jina and GTR-T5 retain pooling-eligible structural positions for empty inputs; CommitBART excludes them. This agrees with Phase 1 observations of nonzero structural-token embeddings for the former and zero embeddings for CommitBART. A consistent zero-vector policy remains a proposal for Phase 2.2, not an approved implementation. Preserve all commit identities.

## 12. Phase 1 consistency and execution time

| Configuration | Compared sample rows | Mismatches | Maximum sample length |
|---|---:|---:|---:|
| MPNet | 150 | 0 | 270 |
| Jina classification | 150 | 0 | 291 |
| Jina text matching | 150 | 0 | 291 |
| GTR-T5 | 150 | 0 | 293 |
| CommitBART | 150 | 0 | 241 |

All five reference checks passed with no missing reference files. Matching recorded lengths and metadata supports consistency but does not establish identical token-ID sequences.

| Tokenizer | Reported elapsed seconds |
|---|---:|
| MPNet | 3.825 |
| Jina | 2.001 |
| GTR-T5 | 1.473 |
| CommitBART | 4.680 |
| Overall audit | 12.75 |

These are tokenizer audit timings, not neural inference benchmarks. The full audit was computationally inexpensive on the observed machine.

## 13. Independent record-level verification

The original Parquet tables were exported on the Mac mini to gzip-compressed CSV without modifying the source artifacts. The exported token_lengths.csv.gz (426,696 × 25) and empty_message_identities.csv.gz (288 × 25) were read for independent checks.

| Check | Result |
|---|---|
| Missing table values | 0 |
| Duplicate (project, commit_id, tokenizer) | 0 |
| Unique commits | 106,674 |
| Records per commit | Exactly 4 |
| Total tokens != content + framing | 0 |
| Overflow flag != (tokens > limit) | 0 |
| Excess != max(tokens − limit, 0) | 0 |
| Minimum chunk formula discrepancies | 0 |
| Empty export equality with corresponding full-table rows | Exact match |

Principal token totals, means, maxima, overflow counts, chunk distributions, empty behavior and overlap were checked against the exported measurements. The overlap analysis is an additional descriptive investigation beyond the original audit reports.

Limitations: CSV does not retain all Parquet-specific type metadata; original types were separately printed during export. This verification does not independently re-tokenize source messages, establish token-ID equivalence, validate all report rows, or measure actual chunking or inference. Full source dataset fingerprints and execution metadata are reported by the original run, not independently recomputed here.

## 14. Conclusions and Phase 2.2 handoff

All four tokenizer pipelines completed, with five encoder configurations retained. The evidence supports keeping the existing configured limits and investigating conditional chunking only for over-limit messages. The 158-commit union covers all observed overflow cases; Jina's longest observed input is 1787 tokens, well below 8192. The skipped near-limit Jina classification probes from Phase 1 do not represent observed message lengths, but realistic batch-memory feasibility still requires validation.

Phase 2.2 decisions remain open:

- LangChain splitter selection and separator hierarchy appropriate to commit messages.
- Exact tokenizer-aware length enforcement, including framing and validation of every chunk.
- Text coverage, overlap, fallback splitting and re-tokenization checks.
- Embedding aggregation and final float32 L2 normalization.
- Consistent empty-message representation.
- Realistic long-input and batch-memory validation.
- Immutable model-weight and adapter revisions and license verification.

Structure-aware splitting may reduce semantic disruption but cannot guarantee preservation of all contextual relationships. No actual chunking, embedding generation, predictive comparison or final encoder selection has been performed in Phase 2.1. The audit is complete; Phase 2.2 requires explicit methodological decisions before implementation.

## 15. Artifact inventory

Run directory: `outputs/experiments/commit_message_encoding/phase2/tokenizer_audit/20261230T112025Z-ff243d8c/`.

Root artifacts: experiment_config.json, dataset_validation.json, audit_summary.json, audit_report.md.

Reports: token_lengths.parquet, tokenizer_statistics.csv, sequence_limit_exposure.csv, coverage_by_threshold.csv, project_statistics.csv, label_statistics.csv, project_label_statistics.csv, empty_message_summary.csv, empty_message_identities.parquet, longest_messages.csv, longest_messages_union.csv, chunking_estimates.csv, project_chunking_estimates.csv, phase1_consistency.json, execution_statistics.csv.

Verification exports: verification_exports/token_lengths.csv.gz and verification_exports/empty_message_identities.csv.gz.

Related documentation: [Phase 1 feasibility report](PHASE1_ENCODER_FEASIBILITY_REPORT.md), [ablation study log](ABLATION_STUDY_LOG.md), [commit-message preprocessing](COMMIT_MESSAGE_PREPROCESSING.md).

This report records the completed audit and subsequent record-level review. It does not replace the raw run artifacts.
