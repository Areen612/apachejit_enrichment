"""Read-only Phase 2 comparison. Run with uv run python investigation/compare_issue_id_cleaners.py."""

import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import unicodedata

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/investigation/issue_id_comparison"
REVISION = "b0d6bf735478027fd2573623e3c38ca63d0ba100"
SOURCE = "experiment/preprocess_commit_messages.py"
DATA = "outputs/apachejit_commit_messages_preprocessed.parquet"
ARTIFACTS = [DATA, DATA.replace(".parquet", ".csv"),
             "outputs/samples/apachejit_commit_messages_preprocessed_sample_150.csv"]
EXPECTED = {
    "previous": "8445e3b8ce57d9f25acbc14a7662f8fecfa90db41b2b55e41d822f45dc9dace2",
    "updated": "1c1e1daf765f4071605e2f8a4b68a2d7fc5b2757da5dc4bde5fb99ecb1688daf",
    DATA: "8ac79b57fd204a9240e3671370821bb9243344f8124457eb038f00e6b202361a",
}
KEY = ["project", "commit_id"]
FIELDS = KEY + ["buggy", "commit_message", "commit_message_clean"]
PLACEHOLDERS = ["ISSUE", "URL", "EMAIL"]
TRACKERS = set("TEZ CALCITE ARROW THRIFT SUBMARINE AVRO JDK JAVA BUG JIRA MR ZK".split())
# Review candidates only. These hints never participate in cleaning.
TRACKERS.update("ACTIVEMQ HCATALOG SLIDER ORC LIVY FLUME HTRACE PIG CXF KARAF "
                "AVATICA HIBERNATE JETTY GUAVA NETTY JUNIT MAVEN SPRING "
                "XBEAN QFJ PROTON SUREFIRE ENTMQ SWARM SWS SJC ARIES "
                "SMX4 GRIDGAIN JERSEY SSHD OSGI JDO ROCKSDB JDBC".split())
HINTS = {
    "encoding_or_standard": "UTF ASCII ISO SHA SHA1 SHA2 AES RSA RFC IEEE POSIX UCS GB CVE JSR JLS",
    "software_or_protocol": "AMQP CDH PRE POST SCALA JRE TLS SSL HTTP TCP UDP IPV JDK JAVA",
    "branch_or_release": "BRANCH SP RELEASE BETA RC",
    "sprint": "SPRINT",
    "proposal": "KIP FLIP IEP",
    "runtime": "THREAD POOL WORKER STREAMTHREAD",
    "other_technical": "PATCH ISSUECOMMENT PULLREQUESTREVIEW COMMITCOMMENT FIGURE PART",
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def snapshot():
    sources = {"previous": git("show", f"{REVISION}:{SOURCE}"),
               "updated": (ROOT / SOURCE).read_bytes()}
    hashes = {name: hashlib.sha256(value).hexdigest() for name, value in sources.items()}
    for name in ARTIFACTS:
        with (ROOT / name).open("rb") as file:
            hashes[name] = hashlib.file_digest(file, "sha256").hexdigest()
    for name, expected in EXPECTED.items():
        if hashes[name] != expected:
            raise SystemExit(f"Hash mismatch for {name}: {hashes[name]} != {expected}")
    return sources, hashes


def load(source, name, instrument=False):
    # The pinned sources import only pandas and standard library modules.
    # Separate globals isolate all functions, constants and compiled patterns.
    tree = ast.parse(source)
    module = {"__file__": str(ROOT / SOURCE), "__name__": name}
    if instrument:
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == "clean_commit_message")
        body = function.body
        target = ("replace_issue_ids(text)" if name == "updated"
                  else "ISSUE_PATTERN.sub(ISSUE_PLACEHOLDER, text)")
        end = next(i for i, node in enumerate(body) if isinstance(node, ast.Assign)
                   and ast.unparse(node.value) == target)
        start = end if name == "updated" else end - 1
        if name == "previous":
            # Recover the actual bracket pattern from the pinned source.
            call = body[start].value
            module["brackets"] = re.compile(ast.literal_eval(call.args[0]), re.IGNORECASE)
        body.insert(end + 1, ast.parse("stage['after'] = text").body[0])
        body.insert(start, ast.parse("stage['before'] = text").body[0])
        module["stage"] = {}
    exec(compile(ast.fix_missing_locations(tree), str(ROOT / SOURCE), "exec"), module)
    return module


class RecordedPattern:
    """Delegate to the actual pattern and callback, recording each decision."""

    def __init__(self, pattern):
        self.pattern = pattern
        self.decisions = {}

    def sub(self, callback, text):
        def record(match):
            result = callback(match)
            self.decisions[match.start("identifier")] = (match.group(), result)
            return result

        self.decisions.clear()
        return self.pattern.sub(record, text)


def previous_matches(text, old):
    # First pass consumes only complete bracketed IDs. The replacement
    # introduces no new candidates and leaves the other word boundaries intact.
    brackets = {old["ISSUE_PATTERN"].search(m.group()).start() + m.start(): m
                for m in old["brackets"].finditer(text)}
    for match in old["ISSUE_PATTERN"].finditer(text):
        yield match, brackets.get(match.start(), match)


def review_hint(prefix, reason, context):
    if reason == "dotted_version":
        return "ambiguous" if ".patch" in context.lower() else "software_or_protocol"
    if reason == "hadoop_shorthand":
        return "software_or_protocol"
    if re.search(r"\b(?:branch|release|merge|backport)\b", context, re.I) and prefix not in TRACKERS:
        return "branch_or_release"
    if prefix in TRACKERS and (prefix not in {"JAVA", "JDK"} or re.search(r"\b(?:JDK|JAVA)-\d{4,}", context, re.I)):
        return "potential_tracker"
    for category, names in HINTS.items():
        if prefix in names.split():
            return category
    return "ambiguous"


def audit(df, old, new):
    recorder = RecordedPattern(new["ISSUE_PATTERN"])
    new["ISSUE_PATTERN"] = recorder
    rows, issues, reasons = [], [], {}
    counts = Counter()
    for i, row in enumerate(df.itertuples(index=False)):
        for module in (old, new):
            module["stage"].clear()
        previous = old["clean_commit_message"](row.commit_message)
        updated = new["clean_commit_message"](row.commit_message)
        problems = []
        if previous != row.previous or updated != row.updated:
            problems.append("replay_mismatch")
        before = old["stage"].get("before", "")
        if before != new["stage"].get("before", ""):
            problems.append("pre_issue_difference")
        if row.changed and not before:
            problems.append("missing_stage")
        if row.url_delta or row.email_delta:
            problems.append("placeholder_difference")
        changes, retained, parts = [], [], []
        cursor = 0
        remaining = recorder.decisions.copy() if "before" in new["stage"] else {}
        for match, span in previous_matches(before, old):
            parts.extend([before[cursor:span.start()], "[ISSUE]"])
            cursor = span.end()
            identifier = match.group()
            prefix = identifier.rsplit("-", 1)[0].upper()
            decision = remaining.pop(match.start(), None)
            counts["previous_replacements"] += 1
            if decision and decision[1] == "[ISSUE]":
                counts["updated_replacements"] += 1
                if decision[0] != span.group():
                    problems.append("bracket_span_difference")
                if row.changed:
                    retained.append(identifier)
                continue
            if decision and decision[0] == decision[1] and identifier.upper() in {"HADOOP-1", "HADOOP-2"}:
                reason = "hadoop_shorthand"
            elif not decision and prefix not in new["ISSUE_PREFIXES"]:
                reason = "outside_allowlist"
            elif not decision and re.match(r"\.\d", before[match.end():]):
                reason = "dotted_version"
            else:
                reason = "unexpected"
                problems.append("untraceable_decision")
            context = before[max(0, match.start()-100):match.end()+100]
            changes.append(reason)
            rows.append(dict(row_index=i, project=row.project, commit_id=row.commit_id,
                             buggy=row.buggy, identifier=identifier, prefix=prefix,
                             stage_offset=match.start(), context=context, previous_span=span.group(),
                             bracketed=span.start() != match.start(), previous_decision="replace",
                             updated_decision="preserve", rule=reason,
                             review_hint=review_hint(prefix, reason, context)))
        parts.append(before[cursor:])
        if "".join(parts) != old["stage"].get("after", "") or remaining:
            problems.append("untraceable_decision")
        if bool(changes) != row.changed or row.issue_delta != -len(changes):
            problems.append("change_count_difference")
        if changes:
            reasons[i] = dict(change_reasons="|".join(sorted(set(changes))),
                              restored_count=len(changes), retained_references="|".join(retained))
            if retained:
                counts["mixed_messages"] += 1
                counts["retained_in_changed_messages"] += len(retained)
            for module, result in ((old, previous), (new, updated)):
                if module["stage"]["after"] != result:
                    counts["normalized_" + module["__name__"]] += 1
            if len(old["stage"]["after"]) - len(previous) != len(new["stage"]["after"]) - len(updated):
                counts["different_normalization_delta"] += 1
        if problems:
            issues.append(dict(row_index=i, problems="|".join(sorted(set(problems))),
                               previous_replay=previous, updated_replay=updated))
            counts.update(set(problems))
    return pd.DataFrame(rows), pd.DataFrame(issues, columns=[
        "row_index", "problems", "previous_replay", "updated_replay"]), reasons, counts


def measure(df):
    stats, placeholders = [], []
    for version, col in [("original", "commit_message"), ("previous", "previous"), ("updated", "updated")]:
        values = df[col]
        for metric, lengths in [("chars", values.str.len()), ("words", values.str.split().str.len())]:
            df[f"{version}_{metric}"] = lengths
            delta = lengths - df[f"original_{metric}"]
            stats.append(dict(version=version, metric=metric, total=int(lengths.sum()),
                              mean=lengths.mean(), median=lengths.median(), std=lengths.std(),
                              min=int(lengths.min()), max=int(lengths.max()),
                              **{f"p{q}": lengths.quantile(q/100) for q in (25, 75, 90, 95, 99, 99.9)},
                              shortened=int((delta < 0).sum()), same_length=int((delta == 0).sum()),
                              lengthened=int((delta > 0).sum())))
        for token in PLACEHOLDERS:
            series = values.str.count(re.escape(f"[{token}]"))
            df[f"{version}_{token.lower()}"] = series
            placeholders.append(dict(version=version, token=token, occurrences=int(series.sum()),
                                     messages=int(series.gt(0).sum())))
    for metric in ["chars", "words", "issue", "url", "email"]:
        df[f"{metric}_delta"] = df[f"updated_{metric}"] - df[f"previous_{metric}"]
    for metric in ["chars", "words"]:
        df[f"{metric}_vs_original"] = df[f"updated_{metric}"] - df[f"original_{metric}"]
    return pd.DataFrame(stats), pd.DataFrame(placeholders)


def groups(df, key):
    summary = df.groupby(key).agg(
        total=("changed", "size"), changed=("changed", "sum"),
        restored=("restored_count", "sum"), previous_chars=("previous_chars", "sum"),
        updated_chars=("updated_chars", "sum"), previous_words=("previous_words", "sum"),
        updated_words=("updated_words", "sum"), previous_issues=("previous_issue", "sum"),
        updated_issues=("updated_issue", "sum")).reset_index()
    summary["unchanged"] = summary.total - summary.changed
    summary["changed_percent"] = 100 * summary.changed / summary.total
    return summary


def prefix_review(df, occurrences, old, allowlist):
    raw, links, contexts = Counter(), {}, {}
    for text in df.commit_message:
        for match in old["ISSUE_PATTERN"].finditer(text):
            prefix = match.group().rsplit("-", 1)[0].upper()
            raw[prefix] += 1
            contexts.setdefault(prefix, text[max(0, match.start()-60):match.end()+60])
        for url in old["URL_PATTERN"].finditer(text):
            if not re.search(r"/browse/|/issues/|/jira/|/tickets/|/bug[s]?/", url.group(), re.I):
                continue
            for match in old["ISSUE_PATTERN"].finditer(url.group()):
                prefix = match.group().rsplit("-", 1)[0].upper()
                links.setdefault(prefix, set()).add(url.group())
    examples = occurrences.join(df[["commit_message", "previous", "updated"]], on="row_index")
    examples = examples.sort_values("row_index", kind="stable")
    examples = examples.drop_duplicates(["prefix", "row_index"]).groupby("prefix").head(5)
    rows = []
    for prefix, group in occurrences.groupby("prefix"):
        rows.append(dict(prefix=prefix, raw_occurrences=raw[prefix], restored=len(group),
                         messages=group.row_index.nunique(), projects="|".join(sorted(group.project.unique())),
                         bracketed=int(group.bracketed.sum()), rules="|".join(sorted(group.rule.unique())),
                         hints="|".join(sorted(group.review_hint.unique()))))
    summary = pd.DataFrame(rows).sort_values("restored", ascending=False)
    review = []
    for prefix in sorted((TRACKERS | set(links)) - set(allowlist)):
        group = occurrences[occurrences.prefix == prefix]
        if group.empty and prefix not in TRACKERS:
            continue
        sample = examples[examples.prefix == prefix]
        usage = "mixed" if prefix in {"JDK", "JAVA", "BUG", "MR", "ACTIVEMQ", "JETTY", "JIRA"} else (
            "apparently_issue_related" if prefix in {"TEZ", "CALCITE", "ARROW", "THRIFT", "SUBMARINE",
                                                    "AVRO", "ZK", "SLIDER", "ORC"} else "ambiguous")
        if not group.empty and group.review_hint.eq("software_or_protocol").all():
            usage = "version_context"
        if group.empty:
            usage = "link_only"
        if prefix == "TEZ":
            usage = "mixed: issue references and tez-0 versions"
        elif prefix == "MR":
            usage = "mixed: Camel issue-like titles and MapReduce branches"
        elif prefix in {"HCATALOG", "SSHD", "CXF", "SMX4", "ARIES"}:
            usage = "apparently_issue_related"
        review.append(dict(prefix=prefix, raw_occurrences=raw[prefix], restored=len(group),
                           messages=group.row_index.nunique(), projects="|".join(sorted(group.project.unique())),
                           usage_hint=usage, tracker_links="|".join(sorted(links.get(prefix, []))),
                           original_examples="\n---\n".join(sample.commit_message) or contexts.get(prefix, "")))
    return summary, examples, pd.DataFrame(review)


def increase_evidence(row):
    if row.words_vs_original > 0 and re.search(r"\]\(https?://", row.commit_message):
        return "Markdown link text and URL become separate words"
    if row.chars_vs_original == len(unicodedata.normalize("NFKC", row.commit_message)) - row.original_chars:
        return "NFKC expansion of Unicode punctuation"
    if row.chars_vs_original == 1 and re.search(r"\bHDDS-\d\b", row.commit_message):
        return "Six-character HDDS reference becomes seven-character [ISSUE]"
    return "Inspect original and updated message"


def main():
    status = git("status", "--short").decode()
    sources, before = snapshot()
    old, new = (load(sources[name], name) for name in ("previous", "updated"))
    df = pd.read_parquet(ROOT / DATA, columns=FIELDS).reset_index(drop=True)
    validation = dict(rows=len(df), projects=df.project.nunique(),
                      missing_keys=int(df[KEY].isna().any(axis=1).sum()),
                      blank_keys=int(df[KEY].apply(lambda s: s.str.strip().eq("")).any(axis=1).sum()),
                      duplicate_keys=int(df.duplicated(KEY).sum()),
                      missing_original=int(df.commit_message.isna().sum()),
                      missing_saved=int(df.commit_message_clean.isna().sum()),
                      empty_original=int(df.commit_message.eq("").sum()),
                      empty_saved=int(df.commit_message_clean.eq("").sum()))
    print("Input", validation, flush=True)
    if len(df) != 106674 or validation["projects"] != 15 or any(
        validation[k] for k in ("missing_keys", "blank_keys", "duplicate_keys", "missing_original", "missing_saved")
    ):
        raise SystemExit("Input validation failed")
    OUT.mkdir(parents=True, exist_ok=True)
    df["previous"] = df.commit_message.map(old["clean_commit_message"])
    mismatches = df[df.previous != df.commit_message_clean]
    mismatches.to_csv(OUT / "baseline_reproduction_mismatches.csv", index=False)
    baseline = dict(compared=len(df), exact=len(df)-len(mismatches), mismatches=len(mismatches),
                    mismatch_percent=100*len(mismatches)/len(df))
    print("Baseline", baseline, flush=True)
    if len(mismatches):
        raise SystemExit("Baseline mismatch. See baseline_reproduction_mismatches.csv")
    df["updated"] = df.commit_message.map(new["clean_commit_message"])
    df["changed"] = df.previous != df.updated
    stats, placeholders = measure(df)
    print("Changed", int(df.changed.sum()), flush=True)
    occurrences, unexpected, reasons, counts = audit(
        df, load(sources["previous"], "previous", True), load(sources["updated"], "updated", True))
    print("Audit", counts, flush=True)
    df = df.join(pd.DataFrame.from_dict(reasons, orient="index"))
    df["restored_count"] = df.restored_count.fillna(0).astype(int)
    df["row_index"] = df.index
    df["review_status"] = "pending"
    df["review_notes"] = "Review restored identifiers and context"
    df.loc[df.row_index.isin(unexpected.row_index), "review_notes"] = "See unexpected_changes.csv"
    changed = df[df.changed]
    prefix, examples, trackers = prefix_review(df, occurrences, old, new["ISSUE_PREFIXES"])
    by_reason = occurrences.groupby("rule").agg(
        occurrences=("identifier", "size"), messages=("row_index", "nunique"),
        bracketed=("bracketed", "sum")).reset_index()
    increases = df[(df.chars_vs_original > 0) | (df.words_vs_original > 0)].copy()
    increases["increase_evidence"] = increases.apply(increase_evidence, axis=1)
    for metric in ("chars", "words"):
        prior = df[f"previous_{metric}"] - df[f"original_{metric}"]
        increases[f"previous_{metric}_vs_original"] = prior
        for version, delta in [("original", -prior), ("previous", prior * 0),
                               ("updated", df[f"{metric}_delta"])]:
            target = (stats.metric == metric) & (stats.version == version)
            for name, mask in [("shortened", delta < 0), ("same_length", delta == 0),
                               ("lengthened", delta > 0)]:
                stats.loc[target, name + "_vs_previous"] = int(mask.sum())
    for metric in ("occurrences", "messages"):
        placeholders[metric + "_delta_vs_previous"] = placeholders.groupby("token")[metric].transform(
            lambda values: values - values.iloc[1])
    files = dict(changed_messages=changed, restored_identifier_occurrences=occurrences,
                 restored_prefix_summary=prefix, restored_prefix_review_examples=examples,
                 change_reason_summary=by_reason, project_comparison_summary=groups(df, "project"),
                 label_comparison_summary=groups(df, "buggy"), excluded_tracker_review=trackers,
                 unexpected_changes=unexpected.merge(df, on="row_index", how="left"),
                 length_increase_comparison=increases, descriptive_statistics=stats)
    for name, table in files.items():
        table.to_csv(OUT / f"{name}.csv", index=False)
    prior_increase = (df.previous_chars > df.original_chars) | (df.previous_words > df.original_words)
    summary = dict(command="uv run python investigation/compare_issue_id_cleaners.py",
                   revision=REVISION, head=git("rev-parse", "HEAD").decode().strip(),
                   status_before=status, hashes_before=before, input=validation, baseline=baseline,
                   comparison=dict(compared=len(df), changed=len(changed), unchanged=len(df)-len(changed),
                                   changed_percent=100*len(changed)/len(df),
                                   newly_empty=int((df.updated.eq("") & df.previous.ne("")).sum()),
                                   newly_nonempty=int((df.updated.ne("") & df.previous.eq("")).sum()),
                                   unchanged_empty=int((df.updated.eq("") & df.previous.eq("")).sum())),
                   decisions=dict(counts), restored=len(occurrences), restored_bracketed=int(occurrences.bracketed.sum()),
                   replayed_per_cleaner=len(df), replay_mismatches=counts["replay_mismatch"],
                   untraceable=counts["untraceable_decision"],
                   pre_issue_differences=counts["pre_issue_difference"],
                   url_count_differences=int(df.url_delta.ne(0).sum()),
                   email_count_differences=int(df.email_delta.ne(0).sum()),
                   restored_prefixes=len(prefix), raw_occurrences=sum(
                       len(old["ISSUE_PATTERN"].findall(text)) for text in df.commit_message),
                   review_hints=occurrences.review_hint.value_counts().to_dict(),
                   unexpected=len(unexpected), reasons=by_reason.to_dict("records"),
                   projects=files["project_comparison_summary"].to_dict("records"),
                   labels=files["label_comparison_summary"].to_dict("records"),
                   placeholders=placeholders.to_dict("records"), statistics=stats.to_dict("records"),
                   increases=dict(affected=len(increases), chars=int(increases.chars_vs_original.gt(0).sum()),
                                  previous_affected=int(prior_increase.sum()),
                                  previous_increases_resolved=int(prior_increase.sum() - prior_increase.loc[increases.index].sum()),
                                  causes=increases.increase_evidence.value_counts().to_dict(),
                                  words=int(increases.words_vs_original.gt(0).sum()),
                                  chars_vs_previous=int(df.chars_delta.gt(0).sum()),
                                  words_vs_previous=int(df.words_delta.gt(0).sum())),
                   hashes_after=snapshot()[1], status_after=git("status", "--short").decode())
    if summary["hashes_after"] != before:
        raise SystemExit("Input integrity check failed")
    (OUT / "comparison_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report = ["ApacheJIT Phase 2 comparison", json.dumps(summary, indent=2),
              "Counts by reason and prefix overlap when one message contains multiple identifiers.",
              "Review hints are provisional. Context offsets refer to text entering the issue stage.",
              "Lengths use Unicode characters and whitespace splitting. Standard deviations use n-1.",
              "Each cleaner ran independently. A second run captured the text before and after issue replacement.",
              "The original bracket and ordinary spans reconstruct the previous stage output. "
              "The updated callback records the actual replacement or preservation for each matching span.",
              "The URL and email counts were compared per message. The captured pre-issue text includes "
              "all earlier operations, including metadata, templates, Unicode, images and code removal.",
              "Restored prefixes", prefix.to_string(index=False),
              "Tracker review", trackers.drop(columns="original_examples").to_string(index=False)]
    for name, subset in [
        ("UTF", occurrences[occurrences.prefix == "UTF"]),
        ("Standard", occurrences[occurrences.prefix.isin(["ISO", "AES", "SHA"])]),
        ("Version", occurrences[occurrences.rule == "dotted_version"]),
        ("Hadoop", occurrences[occurrences.rule == "hadoop_shorthand"]),
        ("Sprint", occurrences[occurrences.prefix == "SPRINT"]),
        ("Branch", occurrences[occurrences.prefix == "BRANCH"]),
        ("Proposal", occurrences[occurrences.review_hint == "proposal"]),
        ("Potential tracker", occurrences[occurrences.prefix == "SLIDER"]),
        ("Multiple", occurrences[occurrences.row_index.isin(changed[changed.restored_count > 1].index)]),
        ("Mixed", occurrences[occurrences.row_index.isin(changed[changed.retained_references.ne("")].index)]),
    ]:
        if not subset.empty:
            row = df.loc[subset.row_index].sort_values("original_chars").iloc[0]
            report.extend([name, f"{row.project} {row.commit_id}", "Original", row.commit_message,
                           "Previous", row.previous, "Updated", row.updated])
    report.extend(["Length increases", increases[["commit_message", "previous", "updated",
                                                 "increase_evidence"]].to_string(index=False),
                   "Unexpected changes", unexpected.to_string(index=False) if len(unexpected) else "None"])
    for row in trackers.itertuples():
        if row.restored:
            report.extend([f"Original examples for {row.prefix}", row.original_examples])
    (OUT / "comparison_report.txt").write_text("\n\n".join(report), encoding="utf-8")
    print("Completed", OUT, flush=True)


if __name__ == "__main__":
    main()
