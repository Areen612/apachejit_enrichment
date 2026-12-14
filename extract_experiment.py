#!/usr/bin/env python3
"""Standalone ApacheJIT Experiment 2 commit-diff extraction.

Reads the Experiment 1 enriched CSV and adds the six notebook-defined metrics
plus commit-level added/deleted textual line arrays. All generated artifacts
are isolated in outputs/experiment2; Experiment 1 files are never modified.

Requires Python 3.10+, pandas, numpy, and a Git executable. Parquet checkpoints
also require pyarrow or fastparquet (pandas' parquet engine).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


BASE_DIR = Path.home() / "software-defect-prediction"
DRIVE_ROOT = BASE_DIR / "ApacheJIT_enrichment"
ORIGINAL_REPO_DIR = BASE_DIR / "git_repos"
RECOVERED_REPO_DIR = BASE_DIR / "recovered_repos"
INPUT_DATASET = DRIVE_ROOT / "outputs" / "apachejit_total_enriched.csv"
OUTPUT_DIR = DRIVE_ROOT / "outputs" / "experiment2"

DIFF_OPTIONS = ["--no-ext-diff", "--no-color", "--unified=0", "--find-renames", "--no-textconv"]
SUCCESS_STATUSES = {"success", "no_text_changes"}
MAX_ATTEMPTS = 2
FULL_BATCH_SIZE = 100

FEATURES = [
    "total_lines_changed", "net_change", "change_ratio",
    "change_intensity", "files_per_directory", "changes_per_file",
]
TEXT_COLUMNS = ["added_lines", "deleted_lines"]
STATUS_COLUMNS = [
    "project", "github_repo", "commit_id", "extraction_status",
    "added_file_count", "deleted_file_count", "binary_file_count",
    "added_line_count", "deleted_line_count", "attempt_count",
    "last_attempt_utc", "failure_stage", "error_message",
]
FILE_COLUMNS = [
    "project", "github_repo", "commit_id", "comparison_base",
    "comparison_type", "old_file_path", "file_path", "added_lines",
    "deleted_lines", "extraction_status", "is_rename",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_git(git_dir: Path, *args: str, input_text: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", f"--git-dir={git_dir}", *args], input=input_text,
        capture_output=True, text=True, encoding="utf-8", errors="backslashreplace",
        check=True,
    )


def resolve_repo_dir(github_repo: str) -> Path:
    """Recovered Hadoop/Hive take precedence; all other repos use git_repos."""
    basename = github_repo.replace("/", "_") + ".git"
    if github_repo in {"apache/hadoop", "apache/hive"}:
        recovered = RECOVERED_REPO_DIR / basename
        if recovered.is_dir():
            return recovered
    return ORIGINAL_REPO_DIR / basename


def load_parquet(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=columns or [])
    try:
        return pd.read_parquet(path)
    except Exception as exc:
        raise RuntimeError(
            f"Could not read checkpoint {path}. Install pyarrow (`python3 -m pip install pyarrow`) "
            f"or restore a valid checkpoint. Original error: {exc}"
        ) from exc


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    temp = path.with_name(path.stem + ".temporary" + path.suffix)
    frame.to_parquet(temp, index=False)
    os.replace(temp, path)


def parse_commit_diff(diff: str) -> list[dict[str, Any]]:
    """Port of notebook parser: all text paths, no context/metadata, lossless lines."""
    files: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    inside_hunk = False
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            if current is not None:
                files.append(current)
            paths = shlex.split(line[len("diff --git "):])
            if len(paths) != 2:
                raise ValueError(f"Could not parse diff file header: {line!r}")
            current = {
                "old_file_path": paths[0], "file_path": paths[1],
                "added_lines": [], "deleted_lines": [],
                "extraction_status": "success", "is_rename": False,
            }
            inside_hunk = False
            continue
        if current is None:
            continue
        if line.startswith("rename from ") or line.startswith("rename to "):
            current["is_rename"] = True
            continue
        if line.startswith("Binary files ") or line.startswith("GIT binary patch"):
            current["extraction_status"] = "binary_change"
            inside_hunk = False
            continue
        if not inside_hunk:
            if line.startswith("--- "):
                current["old_file_path"] = shlex.split(line[4:])[0]
            elif line.startswith("+++ "):
                current["file_path"] = shlex.split(line[4:])[0]
            elif line.startswith("@@"):
                inside_hunk = True
            continue
        if line == r"\ No newline at end of file":
            continue
        if line.startswith("+"):
            current["added_lines"].append(line[1:])
        elif line.startswith("-"):
            current["deleted_lines"].append(line[1:])
        elif line.startswith("@@"):
            inside_hunk = True
    if current is not None:
        files.append(current)
    return files


def retrieve_commit_diff(github_repo: str, commit_id: str, repos: dict[str, Path]) -> dict[str, str]:
    repo_dir = repos[github_repo]
    parents_line = run_git(repo_dir, "rev-list", "--parents", "-n", "1", commit_id).stdout.strip()
    words = parents_line.split()
    if not words or words[0] != commit_id:
        raise ValueError(f"Commit object was not returned for {commit_id}: {parents_line!r}")
    if len(words) > 1:
        base, comparison_type = words[1], "first_parent"
    else:
        base = run_git(repo_dir, "hash-object", "-t", "tree", "-w", "--stdin", input_text="").stdout.strip()
        comparison_type = "empty_tree"
    diff = run_git(repo_dir, "diff", *DIFF_OPTIONS, base, commit_id).stdout
    return {"comparison_base": base, "comparison_type": comparison_type, "diff": diff}


def latest_by_key(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    return frame.drop_duplicates(["project", "commit_id"], keep="last")


def classify_git_error(exc: Exception) -> tuple[str, str]:
    message = getattr(exc, "stderr", None) or str(exc)
    lowered = message.lower()
    if any(x in lowered for x in ("missing blob", "unable to read", "bad object", "not a valid object", "missing commit")):
        return "unavailable_object", message.strip()
    return "diff_failed", message.strip()


def process_one(row: Any, repos: dict[str, Path], current_status: pd.DataFrame) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None]:
    project, github_repo, commit_id = row.project, row.github_repo, row.commit_id
    old = current_status[(current_status.project == project) & (current_status.commit_id == commit_id)]
    attempts = int(pd.to_numeric(old.attempt_count, errors="coerce").fillna(0).max()) + 1 if not old.empty else 1
    record: dict[str, Any] = {c: None for c in STATUS_COLUMNS}
    record.update(project=project, github_repo=github_repo, commit_id=commit_id,
                  added_file_count=0, deleted_file_count=0, binary_file_count=0,
                  added_line_count=0, deleted_line_count=0, attempt_count=attempts,
                  last_attempt_utc=utc_now())
    file_rows: list[dict[str, Any]] = []
    stage = "repository_validation"
    error_row = None
    try:
        repo = repos.get(github_repo)
        if repo is None or not repo.is_dir():
            raise FileNotFoundError(f"Repository directory unavailable for {github_repo}: {repo}")
        stage = "git_retrieval"
        result = retrieve_commit_diff(github_repo, commit_id, repos)
        stage = "diff_parsing"
        changes = parse_commit_diff(result["diff"])
        stage = "statistics"
        for change in changes:
            file_rows.append({
                "project": project, "github_repo": github_repo, "commit_id": commit_id,
                "comparison_base": result["comparison_base"],
                "comparison_type": result["comparison_type"], **change,
            })
        added = sum(len(x["added_lines"]) for x in changes)
        deleted = sum(len(x["deleted_lines"]) for x in changes)
        record.update(
            added_file_count=sum(bool(x["added_lines"]) for x in changes),
            deleted_file_count=sum(bool(x["deleted_lines"]) for x in changes),
            binary_file_count=sum(x["extraction_status"] == "binary_change" for x in changes),
            added_line_count=added, deleted_line_count=deleted,
        )
        problematic = [x for x in changes if x["extraction_status"] not in {"success", "binary_change"}]
        if problematic:
            record["extraction_status"] = "partial"
            record["failure_stage"] = "file_extraction"
            record["error_message"] = "File extraction issue(s): " + ", ".join(x["file_path"] for x in problematic)
        else:
            record["extraction_status"] = "success" if added or deleted else "no_text_changes"
    except FileNotFoundError as exc:
        record.update(extraction_status="unavailable_repository", failure_stage=stage,
                      error_message=f"{type(exc).__name__}: {exc}")
    except subprocess.CalledProcessError as exc:
        status, message = classify_git_error(exc)
        record.update(extraction_status=status, failure_stage=stage, error_message=message)
    except Exception as exc:
        status = "parse_failed" if stage == "diff_parsing" else "processing_failed"
        record.update(extraction_status=status, failure_stage=stage,
                      error_message=f"{type(exc).__name__}: {exc}")
    if record["extraction_status"] not in SUCCESS_STATUSES:
        error_row = {k: record[k] for k in ("project", "github_repo", "commit_id", "attempt_count", "failure_stage", "error_message", "last_attempt_utc")}
    return record, file_rows, error_row


def calculate_features(df: pd.DataFrame) -> pd.DataFrame:
    # Existing feature columns are accepted only if the full set is present and matches.
    existing = [name for name in FEATURES if name in df.columns]
    if existing and len(existing) != len(FEATURES):
        raise ValueError(f"Only some derived columns already exist: {existing}; inspect provenance before continuing.")
    sources = pd.DataFrame(index=df.index)
    for col in ("la", "ld", "nf", "nd"):
        sources[col] = pd.to_numeric(df[col], errors="coerce")
        if (df[col].notna() & sources[col].isna()).any():
            raise ValueError(f"Non-numeric values found in {col}.")
        if np.isinf(sources[col]).any() or (sources[col] < 0).any():
            raise ValueError(f"Infinite or negative count values found in {col}.")
    la, ld, nf, nd = (sources[c] for c in ("la", "ld", "nf", "nd"))
    total = la + ld
    expected = pd.DataFrame({
        "total_lines_changed": total,
        "net_change": la - ld,
        "change_ratio": la / (ld + 1),
        "change_intensity": np.log1p(total),
        "files_per_directory": nf / (nd + 1),
        "changes_per_file": total / nf.where(nf != 0),
    }, index=df.index)
    if existing:
        actual = df[FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        if not np.allclose(actual, expected.to_numpy(dtype=float), equal_nan=True):
            raise ValueError("Existing derived features do not match the notebook formulas.")
    else:
        for col in FEATURES:
            df[col] = expected[col]
    return df


def load_error_rows(path: Path, new_rows: list[dict[str, Any]]) -> None:
    if not new_rows:
        return
    pd.DataFrame(new_rows).to_csv(path, mode="a", header=not path.exists(), index=False)


def main() -> int:
    global BASE_DIR, DRIVE_ROOT, ORIGINAL_REPO_DIR, RECOVERED_REPO_DIR, INPUT_DATASET, OUTPUT_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true", help="Process only the first N eligible unique commits.")
    mode.add_argument("--run-full", action="store_true", help="Process all eligible commits, in batches of 100, with retries.")
    parser.add_argument("--limit", type=int, default=10, help="Maximum commits in --test mode (default: 10).")
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR, help="Folder containing ApacheJIT_enrichment, git_repos, recovered_repos.")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be at least 1")

    BASE_DIR = args.base_dir.expanduser().resolve()
    DRIVE_ROOT = BASE_DIR / "ApacheJIT_enrichment"
    ORIGINAL_REPO_DIR = BASE_DIR / "git_repos"
    RECOVERED_REPO_DIR = BASE_DIR / "recovered_repos"
    INPUT_DATASET = DRIVE_ROOT / "outputs" / "apachejit_total_enriched.csv"
    OUTPUT_DIR = DRIVE_ROOT / "outputs" / "experiment2"

    if not INPUT_DATASET.is_file():
        raise FileNotFoundError(
            f"Required Experiment 1 enriched CSV not found: {INPUT_DATASET}\n"
            "This script will not rebuild it from apachejit_total.csv."
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "status": OUTPUT_DIR / "commit_extraction_status.parquet",
        "files": OUTPUT_DIR / "commit_file_changes.parquet",
        "errors": OUTPUT_DIR / "commit_extraction_errors.csv",
        "final": OUTPUT_DIR / "apachejit_enriched_v2.csv",
        "coverage": OUTPUT_DIR / "extraction_coverage.csv",
        "unresolved": OUTPUT_DIR / "unresolved_commit_extraction.csv",
        "test_marker": OUTPUT_DIR / "small_batch_test_complete.json",
    }
    if args.test:
        paths["final"] = OUTPUT_DIR / "apachejit_enriched_v2_test.csv"
    if args.run_full and not paths["test_marker"].is_file():
        raise RuntimeError(
            "Run the safe small-batch test first: python3 extract_experiment2.py --test --limit 10"
        )
    print(f"Input (read only): {INPUT_DATASET}")
    print(f"Experiment 2 output directory: {OUTPUT_DIR}")
    print("Loading Experiment 1 enriched dataset...")
    df = pd.read_csv(INPUT_DATASET, low_memory=False)
    required = {"project", "lookup_repository", "commit_id", "la", "ld", "nf", "nd"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise KeyError(f"Required enriched-dataset columns are missing: {missing}")
    if any(col in df.columns for col in TEXT_COLUMNS):
        raise ValueError(f"Input already contains {TEXT_COLUMNS}; inspect provenance before updating them.")
    original_columns = df.columns.tolist()
    original_rows = len(df)
    df = calculate_features(df)

    work = df[["project", "lookup_repository", "commit_id"]].drop_duplicates(["project", "commit_id"]).copy()
    if work[["project", "lookup_repository", "commit_id"]].isna().any().any():
        raise ValueError("Null project, lookup_repository, or commit_id values exist; resolve before extraction.")
    work = work.rename(columns={"lookup_repository": "github_repo"}).reset_index(drop=True)
    work["project"] = work.project.astype(str)
    work["github_repo"] = work.github_repo.astype(str)
    work["commit_id"] = work.commit_id.astype(str)
    print(f"Unique (project, commit_id) pairs: {len(work):,}")

    repos = {repo: resolve_repo_dir(repo) for repo in work.github_repo.unique()}
    missing_repos = {repo: path for repo, path in repos.items() if not path.is_dir()}
    if missing_repos:
        details = "\n".join(f"  {repo}: {path}" for repo, path in sorted(missing_repos.items()))
        raise FileNotFoundError("Required bare repositories are missing; no repositories were cloned:\n" + details)
    for repo, path in repos.items():
        bare = run_git(path, "rev-parse", "--is-bare-repository").stdout.strip()
        if bare != "true":
            raise ValueError(f"Expected a bare repository for {repo}: {path}")
    print(f"Repositories available: {len(repos)} (Hadoop/Hive resolved from recovered_repos when present)")

    # Adopt notebook-era Experiment 2 checkpoints read-only when present, then
    # write subsequent checkpoints only into the isolated experiment2 folder.
    legacy_status = DRIVE_ROOT / "outputs" / "commit_extraction_status.parquet"
    legacy_files = DRIVE_ROOT / "outputs" / "commit_file_changes.parquet"
    status_source = paths["status"] if paths["status"].exists() else legacy_status
    files_source = paths["files"] if paths["files"].exists() else legacy_files
    if status_source.exists() and status_source != paths["status"]:
        print(f"Resuming from existing checkpoint (read-only source): {status_source}")
    status = load_parquet(status_source, STATUS_COLUMNS)
    for col in STATUS_COLUMNS:
        if col not in status:
            status[col] = None
    status = status[STATUS_COLUMNS]
    latest = latest_by_key(status)
    success_keys = set(zip(latest.loc[latest.extraction_status.isin(SUCCESS_STATUSES), "project"].astype(str),
                           latest.loc[latest.extraction_status.isin(SUCCESS_STATUSES), "commit_id"].astype(str))) if not latest.empty else set()
    attempts = {}
    if not latest.empty:
        for r in latest.itertuples(index=False):
            try:
                attempts[(str(r.project), str(r.commit_id))] = int(r.attempt_count or 0)
            except (TypeError, ValueError):
                attempts[(str(r.project), str(r.commit_id))] = 0
    eligible = work[[ (p, c) not in success_keys and (args.test or attempts.get((p, c), 0) < MAX_ATTEMPTS)
                      for p, c in zip(work.project, work.commit_id) ]].copy()
    eligible = eligible.assign(_attempt=[attempts.get((p, c), 0) for p, c in zip(eligible.project, eligible.commit_id)])
    eligible = eligible.sort_values("_attempt", kind="stable").drop(columns="_attempt").reset_index(drop=True)
    if args.test:
        eligible = eligible.head(args.limit)
        print(f"SAFE TEST MODE: at most {args.limit} commit(s); eligible selected: {len(eligible)}")
    else:
        print(f"FULL MODE: {len(eligible):,} eligible commit(s); batch size {FULL_BATCH_SIZE}; max attempts {MAX_ATTEMPTS}")
    test_batch_keys = set(zip(eligible.project.astype(str), eligible.commit_id.astype(str))) if args.test else set()

    all_errors: list[dict[str, Any]] = []
    batch_size = args.limit if args.test else FULL_BATCH_SIZE
    started = time.monotonic()
    processed = 0
    round_number = 0
    while True:
        round_number += 1
        round_size = len(eligible)
        for offset in range(0, round_size, batch_size):
            batch = eligible.iloc[offset:offset + batch_size]
            batch_status: list[dict[str, Any]] = []
            batch_files: list[dict[str, Any]] = []
            batch_errors: list[dict[str, Any]] = []
            for row in batch.itertuples(index=False):
                outcome, file_rows, error = process_one(row, repos, status)
                batch_status.append(outcome)
                batch_files.extend(file_rows)
                if error:
                    batch_errors.append(error)
                    all_errors.append(error)
                processed += 1
                print(f"[{processed}/{round_size}] {row.project} | {row.commit_id} | {outcome['extraction_status']}")
            updated = set((r["project"], r["commit_id"]) for r in batch_status)
            old_files = load_parquet(files_source, FILE_COLUMNS)
            if not old_files.empty:
                old_files = old_files[~old_files.apply(lambda r: (str(r.project), str(r.commit_id)) in updated, axis=1)]
            new_files = pd.DataFrame(batch_files, columns=FILE_COLUMNS)
            atomic_parquet(pd.concat([old_files, new_files], ignore_index=True), paths["files"])
            files_source = paths["files"]
            if not status.empty:
                status = status[~status.apply(lambda r: (str(r.project), str(r.commit_id)) in updated, axis=1)]
            status = pd.concat([status, pd.DataFrame(batch_status)], ignore_index=True).reindex(columns=STATUS_COLUMNS)
            atomic_parquet(status, paths["status"])
            load_error_rows(paths["errors"], batch_errors)
            elapsed = max(time.monotonic() - started, 1e-9)
            print(f"Checkpoint saved; rate {processed / elapsed:.2f} commits/s")
        if args.test:
            break
        latest = latest_by_key(status)
        successes = set(zip(latest.loc[latest.extraction_status.isin(SUCCESS_STATUSES), "project"].astype(str),
                             latest.loc[latest.extraction_status.isin(SUCCESS_STATUSES), "commit_id"].astype(str)))
        retry_counts = {(str(r.project), str(r.commit_id)): int(pd.to_numeric(pd.Series([r.attempt_count]), errors="coerce").fillna(0).iloc[0])
                        for r in latest.itertuples(index=False)}
        eligible = work[[(p, c) not in successes and retry_counts.get((p, c), 0) < MAX_ATTEMPTS
                         for p, c in zip(work.project, work.commit_id)]].copy()
        eligible = eligible.assign(_attempt=[retry_counts.get((p, c), 0) for p, c in zip(eligible.project, eligible.commit_id)])
        eligible = eligible.sort_values("_attempt", kind="stable").drop(columns="_attempt").reset_index(drop=True)
        if eligible.empty:
            break
        print(f"Retry round {round_number + 1}: {len(eligible):,} commit(s) still eligible.")

    # Build final unique-key table from verified successes only, keeping failures explicit in audit files.
    status = latest_by_key(status)
    file_changes = load_parquet(paths["files"], FILE_COLUMNS)
    successful_status = status[status.extraction_status.isin(SUCCESS_STATUSES)] if not status.empty else status
    text_by_key: dict[tuple[str, str], tuple[list[str], list[str]]] = {}
    if not file_changes.empty:
        for key, group in file_changes.groupby(["project", "commit_id"], sort=False):
            added: list[str] = []
            deleted: list[str] = []
            for r in group.itertuples(index=False):
                if isinstance(r.added_lines, list): added.extend(r.added_lines)
                if isinstance(r.deleted_lines, list): deleted.extend(r.deleted_lines)
            text_by_key[(str(key[0]), str(key[1]))] = (added, deleted)
    successful_keys = set(zip(successful_status.project.astype(str), successful_status.commit_id.astype(str))) if not successful_status.empty else set()
    df["_project_key"] = df.project.astype(str)
    df["_commit_key"] = df.commit_id.astype(str)
    df["added_lines"] = [json.dumps(text_by_key.get((p, c), ([], []))[0], ensure_ascii=False) if (p, c) in successful_keys else pd.NA
                         for p, c in zip(df._project_key, df._commit_key)]
    df["deleted_lines"] = [json.dumps(text_by_key.get((p, c), ([], []))[1], ensure_ascii=False) if (p, c) in successful_keys else pd.NA
                           for p, c in zip(df._project_key, df._commit_key)]
    df.drop(columns=["_project_key", "_commit_key"], inplace=True)
    if len(df) != original_rows or df[original_columns].columns.tolist() != original_columns:
        raise RuntimeError("Row count or original column order changed; output not written.")
    df.to_csv(paths["final"], index=False)

    # Coverage is against all distinct keys. Missing/failed diffs stay distinguishable from empty line arrays.
    expected = work[["project", "commit_id"]].copy()
    outcomes = status[["project", "commit_id", "extraction_status"]].copy() if not status.empty else pd.DataFrame(columns=["project", "commit_id", "extraction_status"])
    coverage = expected.merge(outcomes, how="left", on=["project", "commit_id"])
    coverage["extraction_status"] = coverage.extraction_status.fillna("missing_status")
    coverage.to_csv(paths["coverage"], index=False)
    unresolved = coverage[~coverage.extraction_status.isin(SUCCESS_STATUSES)]
    unresolved.to_csv(paths["unresolved"], index=False)
    if args.test:
        test_outcomes = coverage[
            coverage.apply(lambda r: (str(r.project), str(r.commit_id)) in test_batch_keys, axis=1)
        ]
        test_summary = {
            "completed_utc": utc_now(),
            "requested_limit": args.limit,
            "processed_this_run": processed,
            "successful_outcomes_in_test_worklist": int(test_outcomes.extraction_status.isin(SUCCESS_STATUSES).sum()),
            "test_worklist_size": len(test_batch_keys),
        }
        paths["test_marker"].write_text(json.dumps(test_summary, indent=2) + "\n", encoding="utf-8")
        print(f"Small-batch test recorded: {paths['test_marker']}")
    elapsed = max(time.monotonic() - started, 1e-9)
    print("\nRun complete.")
    print(f"Processed this run: {processed:,}; elapsed: {elapsed / 60:.1f} min; speed: {processed / elapsed:.2f} commits/s")
    print(f"Successful outcomes: {int(coverage.extraction_status.isin(SUCCESS_STATUSES).sum()):,}/{len(coverage):,}")
    print(f"Unresolved outcomes: {len(unresolved):,}")
    print(f"Experiment 2 enriched CSV: {paths['final']}")
    print(f"Experiment 1 input remains unchanged: {INPUT_DATASET}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted. Completed batch checkpoints remain available for resume.", file=sys.stderr)
        raise SystemExit(130)
