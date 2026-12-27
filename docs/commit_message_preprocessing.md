# Commit-Message Preprocessing — Methodology, Decisions, Limitations, and Validation

**Project:** ApacheJIT — Multimodal Just-in-Time Software Defect Prediction  
**Stage:** Data preprocessing and representation learning → commit-message cleaning  
**Status:** Finalized cleaning rules and validated cleaned dataset; downstream encoder/model experiments remain in progress  
**Record date:** 27 December 2026  
**Production implementation:** `experiment/preprocess_commit_messages.py`

> **Reading note.** This is a detailed methodological decision record for supervisory review, not the final paper's condensed methodology section. Results marked **final** refer to the regenerated dataset and final stage-aware URL audit. Counts marked **historical investigation** describe earlier diagnostic scans or intermediate versions and must not be substituted for final dataset statistics. Illustrative examples are distinguished from exact regression-tested transformations.

## Executive summary

The experiment investigates commit-level defect prediction using numerical change metrics, natural-language commit messages, added source code, and deleted source code. This stage prepares the **commit-message modality** for later encoder comparison and embedding generation. Its objective is **conservative noise reduction**: remove recognized metadata, presentation artifacts, irrelevant code/log dumps, and uninformative templates without indiscriminately deleting software-change meaning.

The final dataset contains **106,674 commits from 15 projects**, preserving all **34 original/enriched columns** and adding only `commit_message_clean` (35 columns total). Every commit row and the original `commit_message` are retained. **72 messages** (0.0675%) have an empty cleaned representation; 106,602 (99.9325%) remain non-empty. The stage-aware final URL audit recorded **40,951 original recognized URL matches**, **4,792 final `[URL]` placeholders**, **zero recognized residual raw URLs**, **zero stage-replay mismatches**, **zero saved-dataset mismatches**, and **zero URL disappearance cases requiring review**. These checks validate the stated rules, not universal semantic preservation or predictive benefit.

**Core policy:** preserve technical meaning by default; prefer placeholders to deleting identifiers used in retained prose; remove whole structurally recognized non-prose components; retain ambiguous cases when a broad regex could erase relevant information. Future predictive effects remain to be measured experimentally.

## 1. Purpose, scope, and data provenance

### 1.1 Research purpose

Commit messages often describe the developer's intent, defects, change behavior, test outcomes, and affected components. The preprocessing design seeks to make this information usable by pretrained language encoders while limiting boilerplate, repository metadata, URLs, pasted traces, formatting syntax, and unnecessary implementation listings.

The stage **does not** attempt to generate a polished natural-language summary, reconstruct omitted technical context, or determine the true semantic relevance of every token. Rule-based cleaning was selected for traceability, reproducibility, and direct comparison with the unmodified text.

### 1.2 Input, output, and invariants

| Item | Specification |
|---|---|
| Input | `outputs/apachejit_enriched_v2.parquet` |
| Original column | `commit_message` |
| New column | `commit_message_clean` |
| Full output | `outputs/apachejit_commit_messages_preprocessed.parquet` |
| Interoperable output | `outputs/apachejit_commit_messages_preprocessed.csv` |
| Illustrative sample | `outputs/samples/apachejit_commit_messages_preprocessed_sample_150.csv` |
| Observation unit | One commit, identified by `(project, commit_id)` |
| Row handling | **Never drop a commit** solely because cleaned text is empty |
| Source preservation | Preserve source columns and original commit message |
| Out of scope | Stop-word experiments, encoder selection, embeddings, token truncation, normalization of embeddings, dimensionality reduction, classifier training, and prediction evaluation |

The five-column research-analysis export (`project`, `commit_id`, `buggy`, `commit_message`, `commit_message_clean`) is an analytical convenience and **not** the complete 35-column production dataset. The `buggy` label is available for later descriptive checks but was **not used to decide cleaning transformations**.

### 1.3 Design principles

1. **Meaning over deletion volume.** A reduction in length is not automatically an improvement.
2. **Conservative default.** Preserve ambiguous code or prose unless an identifiable structure supports removal.
3. **Structural before token replacement.** Remove known metadata, blocks, templates, and images before deciding which identifiers in the remaining text require placeholders.
4. **Placeholder transparency.** Use `[URL]`, `[EMAIL]`, and `[ISSUE]` to retain the existence of an external reference, identity, or issue in meaningful surviving text.
5. **Reversibility at dataset level.** Keep `commit_message` intact; derived text is never a replacement for source evidence.
6. **Evidence-driven exceptions.** Review actual dataset cases, implement targeted rules, add regression tests, and replay cleaning stages before accepting a change.

## 2. Actual processing methodology

### 2.1 Production execution order

The following sequence follows `clean_commit_message()` in the final production cleaner; it is **not** an abstract ordering of policies:

1. Handle missing values as empty strings; normalize Unicode using **NFKC**, CRLF/CR newlines, and invisible control/formatting characters (retaining tabs and newlines).
2. Remove recognized complete-line metadata trailers.
3. Remove recognized appended squashed commit-history sections.
4. Remove recognized fenced code blocks.
5. Remove recognizable unfenced diffs, stack traces, logs, and configuration dumps.
6. Remove recognized PR-template prompts and empty template headings.
7. Remove embedded HTML images, while protecting recognized single-backtick technical examples.
8. Simplify or remove selected inline code snippets; preserve ambiguous and meaningful inline technical expressions.
9. Remove Markdown presentation syntax and image expressions; process ordinary Markdown links; then remove placeholder instructions after bullet markers have disappeared.
10. Replace surviving recognized URLs with `[URL]`.
11. Replace surviving recognized emails with `[EMAIL]`; remove email-only angle-bracket wrappers and empty angle brackets.
12. Replace surviving recognized Jira-style issue IDs with `[ISSUE]`, including bracketed issue references.
13. Normalize spacing/punctuation **within lines** and remove empty lines, preserving meaningful line boundaries.
14. Iteratively unwrap parentheses containing nothing but `[URL]`.
15. Return an empty string when the result consists solely of URL placeholders and removable punctuation/whitespace.

In particular, **URLs are processed before issue IDs**, protecting issue paths inside URLs; **image removal precedes URL replacement**, preventing irrelevant image destinations from becoming artificial `[URL]` tokens; and **placeholder instructions are removed after Markdown bullet normalization**, preventing bullets from disguising template text.

### 2.2 Decision and verification procedure

`Candidate noisy pattern → examine occurrences and contexts → assess loss of technical meaning → choose targeted removal, placeholder, or preservation → add regression examples → run cleaner → compare source/cleaned samples → run full integrity and stage-aware audits.`

Case reviews included URL disappearance, email references in prose, rare issue-key shapes, Signed-off metadata variants, ambiguous attribution expressions, embedded Markdown/HTML images, PR-template residues, and accidental newline joining. A finding did not automatically justify adding a new regex: uncertain cases were intentionally left unchanged.

## 3. Final cleaning policy tables

The tables use the requested **four columns**: **Area | Policy | Original message | Cleaned message**. Unless marked otherwise, the paired strings below are **complete-pipeline regression-tested examples** from `tests/test_preprocess_commit_messages.py`. Multiline transformations use `⏎` to show a newline, and `(empty)` denotes the empty string, not an output token.

### 3.1 URLs, email addresses, and issue identifiers

| Area | Policy | Original message | Cleaned message |
|---|---|---|---|
| Issue ID — single | Replace recognized identifier with `[ISSUE]` | `Fixes BUG-1234` | `Fixes [ISSUE]` |
| Issue ID — multiple | Replace separately; keep conjunction | `Resolves SPARK-6026 and HADOOP-123` | `Resolves [ISSUE] and [ISSUE]` |
| Issue ID — bracketed prefix | Avoid redundant square brackets around identifier | `[SPARK-123] Fix serialization` | `[ISSUE] Fix serialization` |
| Issue ID — in meaningful parentheses | Keep meaningful parentheses | `See (SPARK-6026) for details.` | `See ([ISSUE]) for details.` |
| Issue ID — unrecognized shape | Do not guess that all lookalikes are Jira IDs | `SPARK_123 is not a Jira issue ID` | `SPARK_123 is not a Jira issue ID` |
| URL — sentence | Replace recognized URL and retain prose/punctuation | `See https://issues.apache.org/jira/browse/SPARK-123 for details.` | `See [URL] for details.` |
| URL — only content | Do not keep a URL-only commit as an isolated placeholder | `https://example.com/SPARK-6026` | `(empty)` |
| Markdown ordinary link | Retain visible label, represent destination | `See [guide](https://example.com) for details.` | `See guide [URL] for details.` |
| Markdown issue link | Keep recognizable issue reference and destination separately | `Fix parser. See [SPARK-123](https://issues.apache.org/jira/browse/SPARK-123)` | `Fix parser. See [ISSUE] [URL]` |
| Email — prose | Retain sentence and mark email's presence | `Contact admin@example.com for details` | `Contact [EMAIL] for details` |
| Email — contributor reference | Avoid breaking attribution language | `Applied patch by dev@example.com` | `Applied patch by [EMAIL]` |
| Email — name/angle brackets | Unwrap email-only angle brackets | `The author is John <john@example.com>` | `The author is John [EMAIL]` |
| Email — spaces in wrapper | Tolerate spaces around recognized address | `Chris Egerton <  email@example.com  >` | `Chris Egerton [EMAIL]` |
| Email — multiple | Replace each recognized email | `first@example.com and second@example.com` | `[EMAIL] and [EMAIL]` |
| Mixed references | Apply placeholders without corrupting one another | `Contact dev@example.com about SPARK-6026 at https://issues.apache.org/jira/browse/SPARK-6026.` | `Contact [EMAIL] about [ISSUE] at [URL].` |

**URL-parentheses policy (implementation behavior):** nested parentheses containing only `[URL]` are unwrapped iteratively (`(([URL]))` → `[URL]`); meaningful parentheses with surrounding explanatory words remain. The final URL-only rule operates **after** placeholder replacement. A URL, email, or issue ID **inside already removed metadata or blocks** is not independently restored.

### 3.2 Metadata, attribution, code, and technical content

| Area | Policy | Original message | Cleaned message |
|---|---|---|---|
| Signed-off metadata | Remove recognized complete-line trailer | `Signed-off-by: Developer <dev@example.com>` | `(empty)` |
| Signed-off variant | Handle observed non-colon form | `Signed-off-by Developer <dev@example.com>` | `(empty)` |
| Signed-off variant | Handle spacing variant | `Signed off by : Developer <dev@example.com>` | `(empty)` |
| Signed-off variant | Handle observed attribution-name/email form | `Signed-off Duo Zhang, Anoop Sam John <one@example.com, two@example.com>` | `(empty)` |
| Ordinary prose | Do not remove sentences merely containing “signed off” | `Signed off the release after testing.` | `Signed off the release after testing.` |
| Ambiguous review phrase | Preserve plausible technical meaning | `The patch was reviewed by the test harness.` | `The patch was reviewed by the test harness.` |
| Ambiguous contributor phrase | Keep prose and independently replace email | `Patch by reviewer@example.com was applied.` | `Patch by [EMAIL] was applied.` |
| Technical review phrase | Preserve statement | `Reviewed by the benchmark output.` | `Reviewed by the benchmark output.` |
| Mixed metadata/code block | Remove explicit trailer and fenced block, retain prose | `Keep this explanation.⏎Signed-off-by: Developer <dev@example.com>⏎[fenced text block containing SPARK-6026 dev@example.com]` | `Keep this explanation.` |
| Test invocation as meaningful line | Preserve meaningful unfenced line boundaries rather than merging commands | `username squito⏎./dev/run-tests⏎testOnly Suite` | `username squito⏎./dev/run-tests⏎testOnly Suite` |

**Additional targeted transformations:** The production cleaner removes recognized fenced backtick/tilde blocks with matching opening/closing fence tokens, characteristic stack-trace/log/diff/config-dump lines, and appended squashed-commit histories. For single-backtick spans, a procedure/implementation heuristic is used; plain method names, filenames, paths, comparisons, negation, configuration values, and ambiguous technical expressions are preserved by default. Eligible simple assignments can be simplified to their identifier; obvious complex implementation statements may be removed. These are **pattern-dependent policies**, not general source-code semantic analysis. Review `run_tests()` in the cleaner for additional local transformation cases.

**Metadata scope:** Recognized complete-line patterns include `git-svn-id`, explicit `Signed-off` variants, `Co-authored-by`, `Reviewed-by`, `Change-Id`, and `Differential Revision`; selected standalone author/review boilerplate is also treated as non-prose. A human attribution is **not** globally removed based on words such as “patch by” or “reviewed by.”

### 3.3 Markdown, HTML images, PR templates, and normalization

| Area | Policy | Original message | Cleaned message |
|---|---|---|---|
| Inline Markdown image | Remove whole image expression, not its URL placeholder | `![Screenshot](image.png) Fix the rendering issue.` | `Fix the rendering issue.` |
| Markdown image with title | Remove optional image title too | `![Screenshot](image.png "Title") Fix the rendering issue.` | `Fix the rendering issue.` |
| Multiple images | Remove both while retaining surrounding language | `Before ![one](one.png) and ![two](two.png) after.` | `Before and after.` |
| Reference-style image | Remove image and its associated reference definition | `![Screenshot][image-ref]⏎[image-ref]: image.png` | `(empty)` |
| Image destination containing URL | Do not introduce `[URL]` for removed image | `![Screenshot](https://example.com/image.png) Fix the issue.` | `Fix the issue.` |
| Clickable image + ordinary link | Remove image-only click target, retain ordinary guide link | `Fix rendering. [![Screenshot](image.png)](https://example.com) See [guide](https://example.com/docs).` | `Fix rendering. See guide [URL].` |
| Embedded HTML image | Remove image tag; retain unrelated link | `Fix rendering. <IMG height=40 src="https://example.com/image.png"/> See https://example.com/docs` | `Fix rendering. See [URL]` |
| Literal technical HTML example | Preserve recognized backticked return-value example, replace URLs within it | `Calling `img("http://www.google.com")` returns `"<img src='http://www.google.com' />"`.` | `Calling img("[URL]") returns "<img src='[URL]' />".` |
| Markdown list placeholder | Remove normalized template instruction, keep meaningful answer | `Meaningful answer.⏎* Put link here, and add [ZEPPELIN-*Jira number*] in PR title, eg. [ZEPPELIN-533]⏎Keep this explanation.` | `Meaningful answer.⏎Keep this explanation.` |
| Ordinary brackets | Do not interpret every bracket as markup | `This is important! [brackets] remain ordinary text.` | `This is important! [brackets] remain ordinary text.` |

The literal technical HTML example is tied to commit `23922ae488fc63b50d87524421cd93c3dba3024c`. In the HTML-image investigation, **66** recognized tags occurred across **31** messages; **65** embedded tags were removed, while **one** meaningful literal tag was intentionally retained. These rules target observed Markdown/HTML constructs and are not a general parser. Empty screenshot headings or incidental separators may remain when deleting them more aggressively could lose context.

## 4. Why these decisions were made

### 4.1 URL preservation versus disappearance

**Question:** Why do most original URL-bearing messages not contain a final `[URL]` placeholder?

**Evidence:** The final stage-aware audit records **37,658 original URL-containing messages** and **40,951 original recognized URL matches**. Only **4,184 final messages** contain at least one `[URL]` placeholder (**4,792 occurrences**). **33,483 original URL-bearing messages** have no final placeholder.

**Interpretation:** An absent placeholder does **not** necessarily indicate failure. If a URL belongs to a removed Git-SVN trailer, code block, image, squashed history, or a message containing only a URL, it should disappear with that content. The audit traces the first disappearance stage for each such message instead of equating all disappearances with data loss.

**Decision:** Keep `[URL]` only when the reference survives in meaningful retained content. Validate disappearances using stage-aware replay rather than an isolated final-placeholder count.

### 4.2 Email deletion versus replacement

**Question:** Does removing an address leave a misleading or incomplete sentence?

**Historical investigation:** A scan observed **11,456 email occurrences across 7,472 original messages**. Most appeared in attribution-related contexts; a smaller set was embedded in prose describing contributors, configuration, or application behavior. Earlier deletion created awkward fragments such as “Send email to.” or “Applied patch reported by”.

**Decision:** Replace recognized surviving emails with `[EMAIL]` rather than deleting them. This retains the presence of an address, keeps attribution or communication sentences interpretable, and avoids retaining exact email identities. Emails inside removed trailers or blocks vanish with their containing text. This decision was supported by regression examples and did not require widening the email regex.

**Caution:** The historical scan numbers characterize the original data, not the final number of email placeholders.

### 4.3 Issue IDs: information-preserving placeholders and rare variants

Earlier iterations removed recognized issue IDs, at times leaving awkward sentence fragments or emptying issue-only descriptions. The final policy replaces recognized Jira-style identifiers with `[ISSUE]`. The implemented pattern is `\b[A-Z][A-Z0-9]+-\d+\b` (case insensitive).

A separate historical examination found a small number of plausible **single-letter** issue keys not matched by this pattern (including observed `H-5438`, `C-8789`, and `G-10964` instances). Widening the pattern could also capture unrelated tokens or URL-path fragments.

**Decision:** Retain the current tested pattern and document incomplete recall for rare variants. Issue-only messages can legitimately clean to `[ISSUE]`, whereas URL-only messages are emptied under a separate rule.

### 4.4 Attribution phrases: why ambiguity was intentionally preserved

The read-only attribution investigation searched the **original** commit messages for `patch by`, `reviewed by`, `reviewed-by`, and `contributed by`, returning:

| Measurement | Original dataset investigation |
|---|---:|
| Messages containing at least one investigated expression | 19,623 / 106,674 (18.40%) |
| Expression occurrences | 24,241 |
| Projects represented | 14 |
| `contributed by` | 11,086 occurrences |
| `reviewed by` | 7,804 occurrences |
| `patch by` | 5,329 occurrences |
| `reviewed-by` | 22 occurrences |

A **provisional heuristic** based on visible line structure classified **18,576 (76.63%)** occurrences as *ambiguous*, **5,236 (21.60%)** as *possible attribution*, and **429 (1.77%)** as *technical prose*. These are **not manually adjudicated truth labels** and do **not** count how many expressions remain after cleaning.

The underlying problem is semantic overlap. For example, `patch by Brett Snyder; reviewed by Benjamin Lerer for CASSANDRA-10888` is likely contributor metadata, while `Fix patch application failure when reviewed by multiple threads` may be central to the defect explanation.

**Decision:** Remove only explicit, structurally recognized metadata forms. Preserve general attribution-like phrases absent stronger evidence. This leaves some boilerplate but reduces the risk of silently discarding relevant defect information.

### 4.5 Source-code snippets and test descriptions

Not all backticked or code-like text is noise. Method names, configuration values, bug-triggering expressions, paths, comparisons, and failed commands can carry strong defect signals. Conversely, large pasted implementations, command-only instructions, stack traces, and copied diffs can dominate a message without representing the developer's intended summary.

**Decision:** Prefer conservative heuristics and use a separate function to decide whether a recognized inline span should be simplified/removed. Strip Markdown backticks from retained content; do not strip technical content merely because punctuation resembles code. Apply distinct rules to complete fenced blocks and identifiable unfenced non-prose sequences. Keep the ambiguous middle ground.

### 4.6 Image cleanup and the single technical exception

During targeted inspection, Markdown and HTML image links could leave spurious URLs, screenshot labels, or clickable-image wrappers even after general Markdown cleanup. The added image rules remove complete recognized image constructs before URL replacement.

One apparent HTML image tag occurred **inside a literal code example describing a function's return value**. Removing this tag would destroy part of the explanatory technical text.

**Decision:** Protect recognized single-backtick technical examples against HTML image removal; otherwise remove embedded image tags and image-only links. This keeps one known literal tag while removing 65 observed embedded tags. The protection is syntax-based and does not cover every possible quotation or code notation.

### 4.7 PR-template residues and line-boundary handling

Targeted regression checks identified **13 confirmed placeholder instructions** reappearing after a prior Markdown transformation and **six clickable-image residues across two commits**. Processing template instructions after Markdown list-marker removal and removing the image wrapper corrected these cases. Another targeted defect joined two meaningful lines when punctuation cleanup used a whitespace class matching newlines.

**Decision:** Re-run placeholder detection after Markdown presentation cleanup and restrict punctuation-adjacent whitespace cleanup to spaces and tabs (`[ \t]`). The line-boundary regression example now preserves distinct lines.

These are **confirmed targeted cases**, not estimates of all possible template or punctuation anomalies.

## 5. Accepted limitations, observed exposure, and rationale

| Limitation / residual | Observed evidence or exposure | Why it is accepted | Possible consequence |
|---|---|---|---|
| Ambiguous contributor/reviewer prose | 24,241 investigated occurrences in original messages; 18,576 provisionally ambiguous | A broad “patch/reviewed/contributed by” removal rule may erase technical intent | Some human-attribution boilerplate persists |
| Rare issue-key syntax | Historical examples of single-letter keys; no final comprehensive recall estimate | Generalizing the regex risks technical false positives | Some issue IDs may remain unstandardized |
| Unrecognized URL/email formats | Final URL audit reports **zero residual matches to its defined URL pattern**, not zero conceivable URLs | Do not widen patterns without evidence | Rare formats can survive |
| Markdown/HTML variants | Targeted structures; no general parser | A full parser can change semantics and add substantial complexity | Unusual nested, escaped, or reference syntax may remain |
| Protected literal HTML | One known technical `<img>` example retained | It conveys an output example | Not all quoted snippets may be recognized |
| Residual screenshot labels/separators/comments | Qualitative observations; no final population count | Removing all possible labels may delete useful nearby prose | Some low-information formatting survives |
| Inline-code heuristics | Specific rule-based checks rather than AST or semantic parsing | Language-independent and conservative | Some procedural material remains; some recognized snippets are simplified |
| PR-template variation | Targeted prompts/headings/placeholder patterns | Preserve user-written answers | Unseen templates may not be fully cleaned |
| No dedicated phone-number rule | Previous scan did not establish reliable genuine examples | Numerals often overlap with issue IDs, hashes, versions, and measurements | Rare real phone numbers could remain |
| Empty cleaned output | **72 of 106,674** final messages | Retaining rows preserves dataset and label integrity | Downstream encoders need an explicit empty-text policy |
| No grammatical rewriting or stop-word deletion | By design | Avoid altering negation, commands, and technical meaning | Imperfect but faithful language may persist |
| Predictive effect unmeasured | Model experiments not complete | Data-cleaning consistency is not a substitute for prediction evaluation | No claim that this version improves accuracy/F1/MCC |

The scope of the reported checks is important: **zero replay mismatches** means stage reconstruction agrees with the cleaner for the audited rows, not that every cleaned message is semantically ideal.

## 6. Final validation and dataset results

### 6.1 Structural integrity

| Check | Final recorded result |
|---|---:|
| Commit rows | **106,674** |
| Projects | **15** |
| Original/enriched columns | **34** |
| New cleaned column | **1** |
| Output columns | **35** |
| Missing `(project, commit_id)` keys | **0** |
| Duplicate `(project, commit_id)` keys | **0** |
| Source columns and original messages changed | **0** (validated comparison) |
| Empty cleaned messages | **72 (0.0675%)** |
| Nonempty cleaned messages | **106,602 (99.9325%)** |

A cleaned-empty output is a valid outcome for a message consisting solely of removed metadata, formatting, URLs, or recognized non-prose content. No corresponding dataset row is dropped.

### 6.2 Final URL audit

| Metric | Final |
|---|---:|
| Original messages with recognized URLs | 37,658 |
| Original recognized URL occurrences | 40,951 |
| Cleaned messages with recognized raw URLs | 0 |
| Cleaned recognized raw URL occurrences | 0 |
| Cleaned messages containing `[URL]` | 4,184 |
| `[URL]` occurrences after cleaning | 4,792 |
| Original URL-containing messages without a final `[URL]` | 33,483 |
| Original URL-only messages | 13 |
| Original URL-only messages correctly emptied | 13 |
| Stage replay differs from cleaner | 0 |
| Cleaner differs from saved dataset | 0 |
| Rows requiring manual review | 0 |
| Unexplained URL disappearance examples | 0 |

**Explanation of the 33,483 messages without a placeholder:**

| First disappearance category | Messages |
|---|---:|
| Metadata removal | 33,366 |
| Squashed commit-history removal | 13 |
| Fenced code-block removal | 2 |
| Markdown cleanup | 35 |
| Embedded HTML-image removal | 10 |
| URL-only message made empty after placeholder processing | 57 |
| **Total** | **33,483** |

**Denominators differ:** The 40,951 count is **URL-match occurrences**; the 33,483 classification is **messages** whose original text contained one or more URLs but whose final text has no `[URL]` placeholder. These are not interchangeable units.

### 6.3 Regression and quality checks

The final recorded development validation included **68/68 cleaner self-tests**, **44/44 focused tests**, and **67 passing tests in the full pytest suite** (the groups overlap; do not sum them). Other reported checks were schema validation, Python compilation, and `git diff --check`. One PEFT/Jina smoke-test warning was reported in the full suite; it was not a failing preprocessing test.

The stage-aware audit imported the production cleaner's stages, checked replay against `clean_commit_message()`, and checked the function against the saved cleaned dataset. The final report showed **zero inconsistencies** in both comparisons. Historical targeted checks also resolved 14 prior replay mismatches and all confirmed template/image residues described above.

### 6.4 Before-and-after length distributions: reporting protocol

**Status: numeric distribution analysis awaiting complete final terminal output.** The user-provided terminal excerpt includes only the tail of one frequency table (`90,1`, `508,1`, … `758,1`) and an “Analysis complete” message. This is **insufficient** to calculate valid before/after length statistics or draw empirical distribution curves. Earlier numbers from intermediate cleaner versions are intentionally **not copied** into this final record.

The final analysis should compute on the paired original/cleaned messages, for **both characters** (Unicode code-point length, consistent with Python `str.len()`) and **whitespace-separated words** (`str.split()`, **not tokenizer tokens**):

| Descriptive measure | Original characters | Cleaned characters | Original words | Cleaned words |
|---|---:|---:|---:|---:|
| Mean; standard deviation; median | Pending | Pending | Pending | Pending |
| Minimum; Q1; Q3; IQR; maximum | Pending | Pending | Pending | Pending |
| P90; P95; P99; P99.9 | Pending | Pending | Pending | Pending |
| Skewness; excess kurtosis | Pending | Pending | Pending | Pending |
| Total volume and net reduction | Pending | Pending | Pending | Pending |

**Recommended final figures** (generate only from the complete final data, without fabricating a Gaussian curve):

1. Paired original-versus-cleaned character-length histograms (consider a log-scaled x-axis or clipped main panel with long-tail inset).
2. Equivalent whitespace-word-count histogram.
3. Empirical cumulative distribution functions (ECDFs) for message lengths; useful for later encoder-window planning but **not equivalent to tokenizer token counts**.
4. Box plots with medians/IQR and separately disclosed high outliers.
5. Per-message reduction distribution and project-level comparisons; optionally stratify by `buggy` **as a descriptive diagnostic**, not a cleaning feature.

Message-length data are often strongly skewed; a normal distribution must **not** be assumed. If relevant, describe skewness and observed tails before selecting a plot scale or parametric summary. A predictive-class comparison should not be interpreted causally.

### 6.5 What validation does and does not establish

**Established:** dataset keys and source preservation; compliance with explicit replacement/removal rules in regression tests; zero recognized URL residuals under the audit regex; stage-aware reconciliation of all absent URL placeholders; agreement of cleaner and saved output for the audited rows.

**Not established:** semantic equivalence for every message, universal recognition of all noise formats, superior embeddings, optimal pretrained encoder, or improved software defect prediction performance. These remain experimental questions.

## 7. Reproducibility and traceability

### Production workflow

From the repository root:

~~~bash
uv run python experiment/preprocess_commit_messages.py
uv run python investigation/investigate_url_cleaning.py
uv run python investigation/attribution_metadata_investigation.py
uv run python -m pytest tests/test_preprocess_commit_messages.py tests/test_url_audit_classification.py -q
uv run python -m pytest -q
~~~

The preprocessing command regenerates the cleaned output files. The URL and attribution investigations are **read-only with respect to the production dataset and cleaner** (their own report files may be rewritten).

### Primary source files and audit artifacts

| Artifact | Purpose |
|---|---|
| `experiment/preprocess_commit_messages.py` | Production rule order, patterns, cleaning functions, built-in self-tests |
| `tests/test_preprocess_commit_messages.py` | Exact full-pipeline original/cleaned regression examples |
| `tests/test_url_audit_classification.py` | HTML-image URL-disappearance classification regression |
| `investigation/investigate_url_cleaning.py` | Stage-aware URL audit, stage replay, reconciliation with saved data |
| `investigation/attribution_metadata_investigation.py` | Read-only phrase frequency and provisional classification |
| `outputs/investigation/url_cleaning_audit_report.txt` | Final URL audit summary |
| `outputs/investigation/url_cleaning_disappearance_classification.csv` | Message-level explanation for absent placeholders |
| `outputs/investigation/url_cleaning_unexplained_examples.csv` | Any unresolved URL disappearances (final: none) |
| `outputs/investigation/url_cleaning_cleaner_mismatches.csv` | Replay/dataset discrepancies (final: none) |
| `outputs/investigation/attribution_metadata_investigation.csv` / `.txt` | Original/cleaned context and attribution analysis |
| `outputs/apachejit_commit_messages_preprocessed.parquet` | 35-column final dataset |

For reproducibility in a paper, record the exact cleaner and dataset revision, package versions, and encoder settings once the subsequent representation-learning experiment is configured. This document reflects the current repository cleaner and the **final audit report supplied for this documentation stage**; no new data-cleaning or model-training run was performed merely to write it.

## 8. Research-paper extraction plan (not a results claim)

Once the detailed record is approved and final distributions have been inserted, its condensed paper methodology can cover: (i) the provenance and scope of commit messages, (ii) conservative rule-based strategy with original-text retention, (iii) structural removal versus URL/email/issue placeholders, (iv) preservation of ambiguous technical and attribution language, (v) dataset integrity and key audit outcomes, and (vi) explicit limitations. The paper should avoid listing every regex or historical investigation count unless directly necessary to substantiate a methodological choice.

**Next experimental boundary:** Treat cleaning as a fixed transformation when comparing commit-message encoders. Use the same `commit_message_clean` input across encoder candidates; define tokenization, empty-text handling, embedding precision, and evaluation splits separately so changes in predictive results are not confounded with further cleaning revisions.

---

### Appendix A — Selected recognition patterns (implementation reference)

These are recorded to make decisions auditable; the **production script is authoritative**:

- Recognized Jira-style keys: `\b[A-Z][A-Z0-9]+-\d+\b` with `re.IGNORECASE`.
- Recognized emails: `\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b`.
- Recognized URLs: HTTP/HTTPS or `www.` prefixes followed by the bounded character sequence in `URL_PATTERN`.
- Punctuation-adjacent whitespace: `[ \t]+([,.;:!?])`; deliberately **not** `\s+`.
- The URL-parentheses helper iteratively unwraps `([URL])`.
- Fenced blocks and inline code have separate recognition paths; the cleaner also includes context-specific templates, metadata, and non-prose line patterns.

### Appendix B — Statistical definitions for the forthcoming distribution supplement

- **Original and cleaned character length:** length of the original or cleaned string after null-to-empty handling for the statistical calculation; **not** an embedding tokenizer's sequence length.
- **Word count:** number of whitespace-separated items in `text.split()`.
- **Net character reduction:** `sum(original_chars) - sum(cleaned_chars)`; this quantity can be compared with original total volume.
- **Per-message reduction ratio:** `(original_chars - cleaned_chars) / original_chars` for nonempty original messages; report exclusion of zero-length originals if any.
- **ECDF:** fraction of observed messages with length at or below a specified threshold.
- **Project-level summaries:** compute within each project; do not imply that projects have equal sample sizes.
- **Label-stratified summaries:** descriptive only; no transformation was conditioned on `buggy`.

**Revision policy:** Update this record when a verified dataset statistic, source-code revision, or experimental decision changes. Do not silently replace final figures with historical intermediate measurements.
