"""Read-only Phase 2.1 comparison. Run from the repository root with
uv run python investigation/compare_issue_id_cleaners_phase_2_1.py
"""

import hashlib
import json
import re

import pandas as pd

import compare_issue_id_cleaners as phase2


OUT = phase2.OUT.with_name("issue_id_comparison_phase_2_1")
V1_REVISION = "55b7ed7e51de15141388c127a09660613c61ce42"
V2_SHA = "09847da399b017ac3cc2d923bdbce21faf7ea95538cdd8b563aba2aca89d42c6"
ADDED = set("TEZ CALCITE ARROW THRIFT SUBMARINE AVRO ZK SLIDER ACTIVEMQ HCATALOG ARIES SMX4 CXF ORC SSHD".split())
EXCLUDED = set("JAVA BUG JIRA MR JDK".split())
LOCATION = ["row_index", "stage_offset"]
VERSIONS = ["original", "v0", "v1", "v2"]
TECHNICAL = [
    "UTF-8", "UTF-16", "UTF-7", "ISO-8601", "AES-256", "SHA-256", "AMQP-1.0",
    "hadoop-3.0", "ignite-2.1", "ignite-gg-8.0.2.ea2", "sprint-25-6.2.0",
    "sp-25", "branch-1", "KIP-443", "FLIP-6", "IEP-12",
]


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def snapshot():
    sources = {
        "v0": phase2.git("show", f"{phase2.REVISION}:{phase2.SOURCE}"),
        "v1": phase2.git("show", f"{V1_REVISION}:{phase2.SOURCE}"),
        "v2": (phase2.ROOT / phase2.SOURCE).read_bytes(),
    }
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in sources.items()}
    hashes.update({name: digest(phase2.ROOT / name) for name in phase2.ARTIFACTS})
    archive = {f.name: digest(f) for f in sorted(phase2.OUT.iterdir()) if f.is_file()}
    hashes["phase2"] = hashlib.sha256("".join(k + v for k, v in archive.items()).encode()).hexdigest()
    expected = {"v0": phase2.EXPECTED["previous"], "v1": phase2.EXPECTED["updated"],
                "v2": V2_SHA, phase2.DATA: phase2.EXPECTED[phase2.DATA],
                "phase2": "b2bd6689fcabc829f8a685deabec46cac1bb354349588126ce0e5771127a9006"}
    for name, value in expected.items():
        if hashes[name] != value:
            raise SystemExit(f"Unexpected hash for {name}: {hashes[name]}")
    return sources, hashes


def export(name, data):
    data.to_csv(OUT / f"{name}.csv", index=False)


def archived(name):
    return pd.read_csv(phase2.OUT / f"{name}.csv", keep_default_na=False)


def replay(df, sources, version):
    # Each pair has its own isolated V0 and candidate globals. Phase 2 records
    # the real callback and reconstructs the old bracket and ordinary spans.
    pair = df[phase2.FIELDS].copy()
    pair["previous"] = df.v0
    pair["updated"] = df[version]
    pair["changed"] = pair.previous != pair.updated
    stats, placeholders = phase2.measure(pair)
    occurrences, issues, _, counts = phase2.audit(
        pair, phase2.load(sources["v0"], "previous", True),
        phase2.load(sources[version], "updated", True),
    )
    issues["pair"] = "v0_" + version
    for table in (stats, placeholders):
        table["version"] = table.version.replace({"previous": "v0", "updated": version})
    return pair, occurrences, issues, counts, stats, placeholders


def check_baseline(df, version, expected):
    bad = df[version] != expected
    errors = df.loc[bad, phase2.FIELDS].copy()
    errors["version"] = version
    errors["expected"] = expected[bad]
    errors["actual"] = df.loc[bad, version]
    export("baseline_reproduction_mismatches", errors)
    if bad.any():
        raise SystemExit(f"{version} differs in {bad.sum()} rows")
    print(version, "exact matches", len(df), flush=True)


def reproduce_phase2(df, sources):
    df["v0"] = df.commit_message.map(phase2.load(sources["v0"], "previous")["clean_commit_message"])
    check_baseline(df, "v0", df.commit_message_clean)
    changes = archived("changed_messages").set_index("row_index")
    pd.testing.assert_frame_equal(df.loc[changes.index, phase2.FIELDS], changes[phase2.FIELDS],
                                  check_names=False)
    expected = df.v0.copy()
    expected.loc[changes.index] = changes.updated
    df["v1"] = df.commit_message.map(phase2.load(sources["v1"], "updated")["clean_commit_message"])
    check_baseline(df, "v1", expected)
    pair, occurrences, issues, counts, stats, tokens = replay(df, sources, "v1")
    export("unexpected_changes", issues)
    if len(issues):
        raise SystemExit("V0/V1 replay failed")
    prior = archived("restored_identifier_occurrences")
    if not occurrences.equals(prior):
        export("baseline_reproduction_mismatches", prior.merge(
            occurrences, how="outer", indicator=True).query("_merge != 'both'"))
        raise SystemExit("Phase 2 occurrence evidence differs")
    observed = [int(pair.changed.sum()), len(occurrences), int(pair.updated_issue.sum()),
                int(df.v1.eq("").sum()), int(pair.updated_chars.sum()), int(pair.updated_words.sum())]
    if observed != [1905, 2163, 77048, 72, 10798849, 1522345]:
        raise SystemExit(f"Phase 2 totals differ: {observed}")
    print("Phase 2 occurrence rows reproduced", len(prior), flush=True)
    return occurrences, counts, stats, tokens


def decisions(previous, current):
    # Align by the exact span in the common input to the issue stage. An ID
    # absent from a restoration table took the V0 replacement decision.
    fields = ["identifier", "prefix", "project", "commit_id", "buggy", "previous_span",
              "bracketed", "context", "previous_decision"]
    joined = previous[LOCATION + fields + ["rule"]].merge(
        current[LOCATION + fields + ["rule"]], on=LOCATION + fields, how="outer",
        suffixes=("_v1", "_v2"), validate="one_to_one")
    joined = joined.sort_values(LOCATION)
    for version in ("v1", "v2"):
        joined[version + "_decision"] = joined["rule_" + version].isna().map(
            {True: "replace", False: "preserve"})
    joined = joined.rename(columns={"previous_decision": "v0_decision"})
    changed = joined[joined.v1_decision != joined.v2_decision].copy()
    changed["reason"] = "approved_prefix"
    changed.loc[~changed.prefix.isin(ADDED) | changed.v2_decision.eq("preserve"), "reason"] = "unexpected"
    return joined, changed


def prefix_table(rows):
    return rows.groupby("prefix").agg(
        occurrences=("identifier", "size"), messages=("row_index", "nunique"),
        bracketed=("bracketed", "sum"), projects=("project", lambda x: "|".join(sorted(set(x))))
    ).reset_index().sort_values(["occurrences", "prefix"], ascending=[False, True])


def pair_summary(df, version, rows):
    changed = df[version] != df.v2
    result = dict(compared=len(df), changed=int(changed.sum()), unchanged=int((~changed).sum()),
                  changed_percent=100 * float(changed.mean()), occurrences=len(rows),
                  newly_empty=int((changed & df.v2.eq("")).sum()),
                  newly_nonempty=int((changed & df[version].eq("")).sum()),
                  both_empty=int((~changed & df.v2.eq("")).sum()))
    for metric in ("chars", "words", "url", "email", "issue"):
        delta = df["v2_" + metric] - df[version + "_" + metric]
        result[metric] = dict(delta=int(delta.sum()), increased=int(delta.gt(0).sum()),
                              decreased=int(delta.lt(0).sum()), equal=int(delta.eq(0).sum()))
    return result


def check_deltas(df, inc, cumulative, issues):
    problems = []
    for name, rows, version, sign in [("incremental", inc, "v1", 1), ("cumulative", cumulative, "v0", -1)]:
        df[name + "_changed"] = df.v2 != df[version]
        n = rows.groupby("row_index").size().reindex(df.index, fill_value=0)
        df[name + "_occurrences"] = n
        checks = {
            "message_change": df[name + "_changed"] != n.gt(0),
            "issue_delta": (df.v2_issue - df[version + "_issue"]) != sign * n,
            "url_delta": df.v2_url != df[version + "_url"],
            "email_delta": df.v2_email != df[version + "_email"],
            "empty_transition": df.v2.eq("") != df[version].eq(""),
        }
        for reason, mask in checks.items():
            problems.extend((i, name, reason) for i in df.index[mask])
    problems.extend((r.row_index, "incremental", r.identifier) for r in inc.itertuples()
                    if r.reason == "unexpected")
    extra = pd.DataFrame(problems, columns=["row_index", "pair", "problems"])
    if len(extra):
        issues = pd.concat([issues, extra], ignore_index=True)
    return issues.join(df[phase2.FIELDS + ["v0", "v1", "v2"]], on="row_index")


def technical_checks(df, cleaner):
    result = {}
    for expression in TECHNICAL:
        pattern = re.compile(r"\b" + re.escape(expression) + r"\b", re.I)
        one = df.v1.str.count(pattern)
        two = df.v2.str.count(pattern)
        result[expression] = dict(v1=int(one.sum()), v2=int(two.sum()),
                                  different_messages=int((one != two).sum()),
                                  standalone_preserved=cleaner(expression) == expression)
    return result


def main():
    status = phase2.git("status", "--short").decode()
    sources, before = snapshot()
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(phase2.ROOT / phase2.DATA, columns=phase2.FIELDS).reset_index(drop=True)
    if len(df) != 106674 or df.project.nunique() != 15 or df.duplicated(phase2.KEY).any() or df.isna().any().any():
        raise SystemExit("Invalid input")
    df["row_index"] = df.index
    previous, counts1, stats1, tokens1 = reproduce_phase2(df, sources)
    v1 = phase2.load(sources["v1"], "updated")
    v2 = phase2.load(sources["v2"], "updated")
    if set(v2["ISSUE_PREFIXES"]) != set(v1["ISSUE_PREFIXES"]) | ADDED or len(v2["ISSUE_PREFIXES"]) != 37:
        raise SystemExit("Unexpected allowlist")
    df["v2"] = df.commit_message.map(v2["clean_commit_message"])
    pair, current, issues, counts2, stats2, tokens2 = replay(df, sources, "v2")
    print("V2 replay", counts2, flush=True)
    stats = pd.concat([stats1, stats2[stats2.version == "v2"]], ignore_index=True)
    tokens = pd.concat([tokens1, tokens2[tokens2.version == "v2"]], ignore_index=True)
    for version in VERSIONS:
        values = df.commit_message if version == "original" else df[version]
        df[version + "_chars"] = values.str.len()
        df[version + "_words"] = values.str.split().str.len()
        for token in phase2.PLACEHOLDERS:
            df[version + "_" + token.lower()] = values.str.count(re.escape(f"[{token}]"))
    joined, inc = decisions(previous, current)
    problems = check_deltas(df, inc, current, issues)
    export("unexpected_changes", problems)
    export("incremental_replacement_occurrences", inc)
    export("cumulative_restored_occurrences", current)
    incremental = prefix_table(inc)
    cumulative = prefix_table(current)
    export("incremental_prefix_summary", incremental)
    export("cumulative_prefix_summary", cumulative)
    tez = joined[(joined.prefix == "TEZ") & (joined.v2_decision == "preserve")]
    ambiguous = joined[joined.prefix.isin(EXCLUDED)]
    for name, rows in [("tez_version_review", tez), ("ambiguous_prefix_validation", ambiguous)]:
        export(name, rows.join(df[["commit_message", "v0", "v1", "v2"]], on="row_index"))
    for name, rows in [("incremental", inc), ("cumulative", current)]:
        messages = df[df[name + "_changed"]].copy()
        messages["affected_identifiers"] = rows.groupby("row_index").identifier.agg("|".join)
        export(name + "_changed_messages", messages)
    totals = ["incremental_changed", "incremental_occurrences", "cumulative_changed",
              "cumulative_occurrences", "v0_issue", "v1_issue", "v2_issue",
              "v0_chars", "v1_chars", "v2_chars", "v0_words", "v1_words", "v2_words"]
    groups = {}
    for name, key in [("project", "project"), ("label", "buggy")]:
        table = df.groupby(key)[totals].sum()
        table.insert(0, "messages", df.groupby(key).size())
        groups[name] = table.reset_index()
        export(name + "_comparison_summary", groups[name])
    export("descriptive_statistics", stats)
    export("placeholder_statistics", tokens)
    increases = df[(pair.chars_vs_original > 0) | (pair.words_vs_original > 0)].copy()
    increases["chars_vs_original"] = pair.chars_vs_original
    increases["words_vs_original"] = pair.words_vs_original
    increases["cause"] = pair.loc[increases.index].apply(phase2.increase_evidence, axis=1)
    export("length_increase_comparison", increases)
    checked = pd.read_parquet(phase2.ROOT / phase2.DATA, columns=phase2.FIELDS).reset_index(drop=True)
    pd.testing.assert_frame_equal(df[phase2.FIELDS], checked)
    after = snapshot()[1]
    if before != after:
        raise SystemExit("Input hashes changed")
    report = dict(
        command="uv run python investigation/compare_issue_id_cleaners_phase_2_1.py",
        v0_revision=phase2.REVISION, v1_revision=V1_REVISION, head=phase2.git("rev-parse", "HEAD").decode().strip(),
        status_before_run=status, status_after_run=phase2.git("status", "--short").decode(),
        hashes_before=before, hashes_after=after, prefixes=v2["ISSUE_PREFIXES"],
        keys_and_values_verified=len(df), projects=df.project.nunique(),
        v0_exact=len(df), v1_exact=len(df), phase2_occurrences_exact=len(previous),
        phase2_changed=int(df.v0.ne(df.v1).sum()), v1_audit=dict(counts1), v2_audit=dict(counts2),
        replay_mismatches=counts1["replay_mismatch"] + counts2["replay_mismatch"],
        unexpected=len(problems), unexpected_restorations=int(inc.v2_decision.eq("preserve").sum()),
        previously_approved_changes=int(inc.prefix.isin(v1["ISSUE_PREFIXES"]).sum()),
        excluded_changes=int(inc.prefix.isin(EXCLUDED).sum()),
        incremental=pair_summary(df, "v1", inc), cumulative=pair_summary(df, "v0", current),
        rules=current.groupby("rule").agg(occurrences=("identifier", "size"),
                                          messages=("row_index", "nunique")).to_dict("index"),
        bracketed_restorations=int(current.bracketed.sum()), cumulative_prefix_count=len(cumulative),
        incremental_prefixes=incremental.to_dict("records"), tez_versions=tez.context.tolist(),
        ambiguous=prefix_table(ambiguous).to_dict("records"),
        technical=technical_checks(df, v2["clean_commit_message"]),
        empty={v: int(df[v].eq("").sum()) for v in VERSIONS[1:]},
        length_increases=increases.cause.value_counts().to_dict(),
        stats=stats.to_dict("records"), placeholders=tokens.to_dict("records"),
        **{name + "_summary": table.to_dict("records") for name, table in groups.items()},
    )
    (OUT / "comparison_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    sections = [
        "ApacheJIT Phase 2.1 preliminary comparison",
        "V0 is the saved unrestricted baseline. V1 uses 22 prefixes. V2 uses 37.",
        "Each cleaner ran independently. Phase 2 replay traces old bracket and ordinary spans "
        "and actual callbacks. Occurrences align on source row and stage offset. "
        "Reason and prefix message counts can overlap. Semantic interpretation requires human review.",
        "The prior estimate counted two Tez versions. Case-insensitive inspection also finds Tez-0.5 RC. "
        "All three have numeric suffixes covered by the existing dotted-version rule.",
        "Statistics use Unicode characters, whitespace-split words and sample standard deviations. "
        "Length comparisons in the descriptive table use original text.",
        json.dumps({k: v for k, v in report.items() if k not in
                    {"stats", "placeholders", "project_summary", "label_summary", "incremental_prefixes"}}, indent=2),
    ]
    for title, table in [("New replacements", incremental), ("Remaining restorations", cumulative),
                         ("Projects", groups["project"]), ("Labels", groups["label"]),
                         ("Lengths", stats), ("Placeholders", tokens)]:
        sections.extend([title, table.to_string(index=False)])
    examples = list(tez.row_index) + list(inc.drop_duplicates("prefix").row_index)
    examples += list(ambiguous.drop_duplicates("prefix").row_index)
    for i in dict.fromkeys(examples):
        row = df.loc[i]
        sections.extend([f"{i} {row.project} {row.commit_id}", "Original\n" + row.commit_message,
                         "V0\n" + row.v0, "V1\n" + row.v1, "V2\n" + row.v2])
    (OUT / "comparison_report.txt").write_text("\n\n".join(sections), encoding="utf-8")
    print(report["incremental"], report["cumulative"], "unexpected", len(problems), flush=True)


if __name__ == "__main__":
    main()
