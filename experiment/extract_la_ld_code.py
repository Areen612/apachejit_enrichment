#!/usr/bin/env python3
"""ApacheJIT Experiment 2 extraction and safe finalization.

Default workflow for the current task:
    python3.12 experiment/extract_la_ld_code.py --finalize-only

Finalization reads the Experiment 1 CSV plus the existing commit-level and
file-level Parquet checkpoints. It does not invoke Git, inspect repositories,
or rerun extraction. It writes only missing output files and never overwrites
an existing output.

Investigation mode writes a formatted Excel report:
    python3.12 experiment/extract_la_ld_code.py --investigate

Extraction modes are retained for future use:
    python3.12 experiment/extract_la_ld_code.py --test --limit 10
    python3.12 experiment/extract_la_ld_code.py --run-full

Requires Python 3.10+, pandas, numpy, pyarrow, and openpyxl.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Project paths and experiment configuration
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

DRIVE_ROOT = BASE_DIR
ORIGINAL_REPO_DIR = BASE_DIR / "git_repos"

INPUT_DATASET = DRIVE_ROOT / "inputs" / "apachejit_total_enriched.csv"
OUTPUT_DIR = DRIVE_ROOT / "outputs"

DIFF_OPTIONS = [
    "--no-ext-diff",
    "--no-color",
    "--unified=0",
    "--find-renames",
    "--no-textconv",
]
SUCCESS_STATUSES = {"success", "no_text_changes"}
MAX_ATTEMPTS = 3
FULL_BATCH_SIZE = 100

FEATURES = [
    "total_lines_changed",
    "net_change",
    "change_ratio",
    "change_intensity",
    "files_per_directory",
    "changes_per_file",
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


def output_paths() -> dict[str, Path]:
    """Canonical output paths. Intermediate names remain unchanged."""
    return {
        "status": OUTPUT_DIR / "commit_extraction_status.parquet",
        "files": OUTPUT_DIR / "commit_file_changes.parquet",
        "errors": OUTPUT_DIR / "commit_extraction_errors.csv",
        "final": OUTPUT_DIR / "apachejit_enriched_v2.parquet",
        "coverage": OUTPUT_DIR / "extraction_coverage.csv",
        "unresolved": OUTPUT_DIR / "unresolved_commit_extraction.csv",
        "test_marker": OUTPUT_DIR / "small_batch_test_complete.json",
    }


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_parquet(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required checkpoint not found: {path}")
    try:
        return pd.read_parquet(path)
    except Exception as exc:
        raise RuntimeError(
            f"Could not read Parquet file {path}. Install pyarrow "
            f"(`python3.12 -m pip install pyarrow`). Original error: {exc}"
        ) from exc


def write_parquet_without_overwrite(frame: pd.DataFrame, destination: Path) -> bool:
    """Atomically publish a Parquet file only if destination does not exist."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        print(f"[SKIP] Existing output preserved: {destination}")
        return False

    temporary = destination.with_name(
        f".{destination.stem}.{os.getpid()}.temporary{destination.suffix}"
    )
    try:
        frame.to_parquet(temporary, index=False, engine="pyarrow", compression="zstd")
        # Validate the temporary artifact before publishing it.
        check = pd.read_parquet(temporary)
        if len(check) != len(frame) or check.columns.tolist() != frame.columns.tolist():
            raise RuntimeError(f"Temporary Parquet validation failed: {temporary}")

        # A hard link is an atomic create-if-absent operation on the same volume.
        # It avoids the check-then-replace race that could overwrite an existing file.
        try:
            os.link(temporary, destination)
        except FileExistsError:
            print(f"[SKIP] Output appeared during write; preserved: {destination}")
            return False
        print(f"[WRITE] {destination}")
        return True
    finally:
        if temporary.exists():
            temporary.unlink()


def write_csv_without_overwrite(frame: pd.DataFrame, destination: Path) -> bool:
    """Publish a CSV only if it does not already exist."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        print(f"[SKIP] Existing output preserved: {destination}")
        return False

    temporary = destination.with_name(
        f".{destination.stem}.{os.getpid()}.temporary{destination.suffix}"
    )
    try:
        frame.to_csv(temporary, index=False)
        try:
            os.link(temporary, destination)
        except FileExistsError:
            print(f"[SKIP] Output appeared during write; preserved: {destination}")
            return False
        print(f"[WRITE] {destination}")
        return True
    finally:
        if temporary.exists():
            temporary.unlink()


def latest_by_key(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    required = {"project", "commit_id"}
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(f"Checkpoint is missing key columns: {sorted(missing)}")
    return frame.drop_duplicates(["project", "commit_id"], keep="last").copy()


def normalize_lines(value: Any) -> list[str]:
    """Normalize Arrow/Pandas list representations without dropping blank lines."""
    if value is None or value is pd.NA:
        return []
    if isinstance(value, float) and np.isnan(value):
        return []
    if isinstance(value, np.ndarray):
        values = value.tolist()
    elif isinstance(value, (list, tuple, pd.Series)):
        values = list(value)
    else:
        raise TypeError(
            "Expected a list-like line array in the file-level checkpoint; "
            f"received {type(value).__name__}."
        )

    normalized: list[str] = []
    for item in values:
        if item is None or item is pd.NA:
            normalized.append("")
        elif isinstance(item, str):
            normalized.append(item)
        else:
            normalized.append(str(item))
    return normalized


def calculate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the six Experiment 2 metrics, or verify existing values."""
    existing = [name for name in FEATURES if name in df.columns]
    if existing and len(existing) != len(FEATURES):
        raise ValueError(
            f"Only some derived columns already exist: {existing}. "
            "Inspect the input dataset before continuing."
        )

    sources = pd.DataFrame(index=df.index)
    for col in ("la", "ld", "nf", "nd"):
        if col not in df.columns:
            raise KeyError(f"Required feature source column is missing: {col}")
        sources[col] = pd.to_numeric(df[col], errors="coerce")
        if (df[col].notna() & sources[col].isna()).any():
            raise ValueError(f"Non-numeric values found in {col}.")
        if np.isinf(sources[col]).any() or (sources[col] < 0).any():
            raise ValueError(f"Infinite or negative count values found in {col}.")

    la, ld, nf, nd = (sources[c] for c in ("la", "ld", "nf", "nd"))
    total = la + ld
    expected = pd.DataFrame(
        {
            "total_lines_changed": total,
            "net_change": la - ld,
            "change_ratio": la / (ld + 1),
            "change_intensity": np.log1p(total),
            "files_per_directory": nf / (nd + 1),
            "changes_per_file": total / nf.where(nf != 0),
        },
        index=df.index,
    )

    if existing:
        actual = df[FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        if not np.allclose(
            actual, expected.to_numpy(dtype=float), equal_nan=True
        ):
            raise ValueError(
                "Existing derived features do not match the notebook formulas."
            )
    else:
        for col in FEATURES:
            df[col] = expected[col]

    return df


# ---------------------------------------------------------------------------
# Git diff parsing and extraction helpers (used only in extraction modes)
# ---------------------------------------------------------------------------

def parse_git_diff_header_paths(header: str) -> tuple[str, str]:
    """Parse `diff --git` paths, including quoted and unquoted spaces.

    Git quotes paths containing unusual characters by default. For unquoted
    paths, the `b/` prefix marks the start of the second path.
    """
    try:
        parts = shlex.split(header)
    except ValueError:
        parts = header.split()

    if len(parts) == 2:
        return parts[0], parts[1]

    split_at = next(
        (i for i in range(1, len(parts)) if parts[i].startswith("b/")),
        None,
    )
    if split_at is None:
        raise ValueError(f"Could not parse diff file header: {header!r}")

    return " ".join(parts[:split_at]), " ".join(parts[split_at:])


def parse_diff_metadata_path(raw_path: str) -> str:
    """Parse a ---/+++ path while preserving unquoted spaces."""
    raw_path = raw_path.rstrip("\r")
    if raw_path == "/dev/null":
        return raw_path
    try:
        parsed = shlex.split(raw_path)
    except ValueError:
        return raw_path
    if len(parsed) == 1:
        return parsed[0]
    # Unquoted metadata paths can contain spaces; preserve the whole remainder.
    if raw_path.startswith('"'):
        raise ValueError(f"Could not parse quoted diff metadata path: {raw_path!r}")
    return raw_path


def parse_commit_diff(diff: str) -> list[dict[str, Any]]:
    """Parse zero-context Git diffs while preserving added/deleted text lines."""
    files: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    inside_hunk = False

    for line in diff.splitlines():
        if line.startswith("diff --git "):
            if current is not None:
                files.append(current)
            old_path, new_path = parse_git_diff_header_paths(
                line[len("diff --git "):]
            )
            current = {
                "old_file_path": old_path,
                "file_path": new_path,
                "added_lines": [],
                "deleted_lines": [],
                "extraction_status": "success",
                "is_rename": False,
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
                current["old_file_path"] = parse_diff_metadata_path(line[4:])
            elif line.startswith("+++ "):
                current["file_path"] = parse_diff_metadata_path(line[4:])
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


def run_git(
    git_dir: Path, *args: str, input_text: str | None = None
) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", f"--git-dir={git_dir}", *args],
        input=input_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="backslashreplace",
        check=True,
    )


def resolve_repo_dir(github_repo: str) -> Path:
    """Resolve every repository from the single git_repos directory."""
    basename = github_repo.replace("/", "_") + ".git"
    return ORIGINAL_REPO_DIR / basename


def retrieve_commit_diff(
    github_repo: str, commit_id: str, repos: dict[str, Path]
) -> dict[str, str]:
    repo_dir = repos[github_repo]
    parents_line = run_git(
        repo_dir, "rev-list", "--parents", "-n", "1", commit_id
    ).stdout.strip()
    words = parents_line.split()
    if not words or words[0] != commit_id:
        raise ValueError(
            f"Commit object was not returned for {commit_id}: {parents_line!r}"
        )

    if len(words) > 1:
        base, comparison_type = words[1], "first_parent"
    else:
        base = run_git(
            repo_dir, "hash-object", "-t", "tree", "-w", "--stdin", input_text=""
        ).stdout.strip()
        comparison_type = "empty_tree"

    diff = run_git(
        repo_dir, "diff", *DIFF_OPTIONS, base, commit_id
    ).stdout
    return {
        "comparison_base": base,
        "comparison_type": comparison_type,
        "diff": diff,
    }


# ---------------------------------------------------------------------------
# Finalization-only workflow: no Git access, no extraction, no checkpoint writes
# ---------------------------------------------------------------------------

def finalize_existing_checkpoints() -> int:
    paths = output_paths()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    required_paths = {
        "Experiment 1 input": INPUT_DATASET,
        "file-level checkpoint": paths["files"],
        "commit-level checkpoint": paths["status"],
    }
    missing = [f"{label}: {path}" for label, path in required_paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Finalization cannot proceed because required existing artifacts are missing:\n"
            + "\n".join(missing)
        )

    print("FINALIZATION-ONLY MODE")
    print("No Git commands will be run. Existing checkpoints are read-only.")
    print(f"Input dataset: {INPUT_DATASET}")
    print(f"File-level checkpoint: {paths['files']}")
    print(f"Commit-level checkpoint: {paths['status']}")
    print(f"Output directory: {OUTPUT_DIR}")

    df = pd.read_csv(INPUT_DATASET, low_memory=False)
    required = {
        "project", "lookup_repository", "commit_id", "la", "ld", "nf", "nd"
    }
    missing_columns = sorted(required - set(df.columns))
    if missing_columns:
        raise KeyError(f"Required input columns are missing: {missing_columns}")
    if any(col in df.columns for col in TEXT_COLUMNS):
        raise ValueError(
            f"Input already contains {TEXT_COLUMNS}; refusing to replace them."
        )

    original_columns = df.columns.tolist()
    original_rows = len(df)
    df = calculate_features(df)

    work = (
        df[["project", "lookup_repository", "commit_id"]]
        .drop_duplicates(["project", "commit_id"])
        .copy()
    )
    if work[["project", "lookup_repository", "commit_id"]].isna().any().any():
        raise ValueError(
            "Null project, lookup_repository, or commit_id values exist."
        )
    work = work.rename(columns={"lookup_repository": "github_repo"}).reset_index(drop=True)
    for col in ("project", "github_repo", "commit_id"):
        work[col] = work[col].astype(str)

    status = load_parquet(paths["status"])
    files = load_parquet(paths["files"])

    for col in STATUS_COLUMNS:
        if col not in status.columns:
            status[col] = pd.NA
    status = status[STATUS_COLUMNS].copy()
    for col in ("project", "commit_id"):
        status[col] = status[col].astype(str)
    status = latest_by_key(status)

    for col in FILE_COLUMNS:
        if col not in files.columns:
            files[col] = pd.NA
    files = files[FILE_COLUMNS].copy()
    for col in ("project", "commit_id"):
        files[col] = files[col].astype(str)

    # Only successful commit outcomes are eligible for final line arrays.
    successful_status = status[
        status["extraction_status"].isin(SUCCESS_STATUSES)
    ].copy()
    successful_status["added_line_count"] = pd.to_numeric(
        successful_status["added_line_count"], errors="coerce"
    ).fillna(0).astype(int)
    successful_status["deleted_line_count"] = pd.to_numeric(
        successful_status["deleted_line_count"], errors="coerce"
    ).fillna(0).astype(int)

    successful_keys = set(
        zip(successful_status["project"], successful_status["commit_id"])
    )

    # Aggregate file-level arrays. NumPy arrays from Parquet are explicitly supported.
    text_by_key: dict[tuple[str, str], tuple[list[str], list[str]]] = {}
    if not files.empty:
        for key, group in files.groupby(["project", "commit_id"], sort=False):
            added: list[str] = []
            deleted: list[str] = []
            for row in group.itertuples(index=False):
                added.extend(normalize_lines(row.added_lines))
                deleted.extend(normalize_lines(row.deleted_lines))
            text_by_key[(str(key[0]), str(key[1]))] = (added, deleted)

    # Verify aggregate counts against the commit-level checkpoint before publishing.
    status_count_map = {
        (str(row.project), str(row.commit_id)): (
            int(row.added_line_count), int(row.deleted_line_count)
        )
        for row in successful_status.itertuples(index=False)
    }
    mismatches: list[str] = []
    for key in successful_keys:
        aggregated = text_by_key.get(key, ([], []))
        expected_added, expected_deleted = status_count_map[key]
        actual_added, actual_deleted = len(aggregated[0]), len(aggregated[1])
        if (actual_added, actual_deleted) != (expected_added, expected_deleted):
            mismatches.append(
                f"{key}: status=({expected_added}, {expected_deleted}), "
                f"file-level=({actual_added}, {actual_deleted})"
            )
    if mismatches:
        preview = "\n".join(mismatches[:20])
        raise RuntimeError(
            "Line-count validation failed. No final dataset or reports were written.\n"
            + preview
            + (f"\n... and {len(mismatches) - 20} more mismatch(es)." if len(mismatches) > 20 else "")
        )

    # Ensure every expected worklist key has a status row; missing outcomes remain null.
    work_keys = set(zip(work["project"], work["commit_id"]))
    status_keys = set(zip(status["project"], status["commit_id"]))
    missing_status = work_keys - status_keys
    extra_status = status_keys - work_keys
    if extra_status:
        print(f"[WARNING] Checkpoint contains {len(extra_status):,} key(s) not in the input worklist.")

    df["_project_key"] = df["project"].astype(str)
    df["_commit_key"] = df["commit_id"].astype(str)

    added_values: list[Any] = []
    deleted_values: list[Any] = []
    for project, commit in zip(df["_project_key"], df["_commit_key"]):
        key = (project, commit)
        if key in successful_keys:
            added, deleted = text_by_key.get(key, ([], []))
            added_values.append(added)
            deleted_values.append(deleted)
        else:
            added_values.append(None)
            deleted_values.append(None)

    df["added_lines"] = added_values
    df["deleted_lines"] = deleted_values
    df.drop(columns=["_project_key", "_commit_key"], inplace=True)

    if len(df) != original_rows:
        raise RuntimeError("Row count changed during reconstruction; no outputs written.")
    if df[original_columns].columns.tolist() != original_columns:
        raise RuntimeError("Original column order changed; no outputs written.")

    # Build coverage reports in memory; they are published only if absent.
    expected = work[["project", "commit_id"]].copy()
    outcomes = status[["project", "commit_id", "extraction_status"]].copy()
    coverage = expected.merge(
        outcomes, how="left", on=["project", "commit_id"], validate="one_to_one"
    )
    coverage["extraction_status"] = coverage["extraction_status"].fillna("missing_status")
    unresolved = coverage[
        ~coverage["extraction_status"].isin(SUCCESS_STATUSES)
    ].copy()

    print("\nValidation summary")
    print(f"Input rows: {original_rows:,}")
    print(f"Unique (project, commit_id) pairs: {len(work):,}")
    print(f"Successful commit outcomes: {len(successful_keys):,}")
    print(f"Missing status outcomes: {len(missing_status):,}")
    print(f"Unresolved outcomes: {len(unresolved):,}")
    print(f"File-level records: {len(files):,}")
    print("Added/deleted line counts match the successful commit checkpoint.")

    # Each destination is independently protected: existing outputs are skipped.
    # The two source checkpoints and the Experiment 1 input are never written.
    write_parquet_without_overwrite(df, paths["final"])
    write_csv_without_overwrite(coverage, paths["coverage"])
    write_csv_without_overwrite(unresolved, paths["unresolved"])

    print("\nFinalization complete.")
    print(f"Final Parquet: {paths['final']}")
    print(f"Coverage report: {paths['coverage']}")
    print(f"Unresolved report: {paths['unresolved']}")
    print("Existing outputs, source CSV, and extraction checkpoints were not overwritten.")
    return 0


# ---------------------------------------------------------------------------
# Reproducible dataset and Git investigation
# ---------------------------------------------------------------------------

INVESTIGATION_COMMITS = [
    {
        "project": "apache/hive",
        "commit_id": "ef9ad18006aa94646330d5dbd1c802bd6f5b08f5",
        "apachejit_la": 4446,
        "apachejit_ld": 162,
        "previously_verified_git_added": 363,
        "previously_verified_git_deleted": 162,
        "previously_verified_binary_files": 2,
    },
    {
        "project": "apache/hive",
        "commit_id": "aad8f6e4da4ba72ee83f51ce2398ef5d6e2ee8d9",
        "apachejit_la": 1021,
        "apachejit_ld": 2671,
        "previously_verified_git_added": 799,
        "previously_verified_git_deleted": 1606,
        "previously_verified_binary_files": 4,
    },
]


def investigate_dataset() -> int:
    """Reproduce dataset checks and write a structured Excel investigation report.

    Reads the original input CSV, final enriched Parquet, and the relevant
    local Git repository. It does not modify the dataset or extraction
    checkpoints. It writes outputs/investigation/investigation_report.xlsx.
    """
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    paths = output_paths()
    final_path = paths["final"]
    if not INPUT_DATASET.is_file():
        raise FileNotFoundError(f"Experiment 1 input not found: {INPUT_DATASET}")
    if not final_path.is_file():
        raise FileNotFoundError(
            f"Final enriched Parquet not found: {final_path}. "
            "Run --finalize-only first."
        )

    print("=" * 78)
    print("REPRODUCIBLE APACHEJIT DATASET INVESTIGATION")
    print("=" * 78)
    print("Read-only mode: source dataset, final Parquet, and checkpoints are not modified.")
    print(f"Input CSV: {INPUT_DATASET}")
    print(f"Final Parquet: {final_path}")

    original = pd.read_csv(INPUT_DATASET, low_memory=False)
    enriched = pd.read_parquet(final_path)

    required_enriched = {
        "project", "commit_id", "la", "ld",
        "added_lines", "deleted_lines", *FEATURES,
    }
    missing = sorted(required_enriched - set(enriched.columns))
    if missing:
        raise KeyError(f"Final Parquet is missing investigation columns: {missing}")

    required_original = {"project", "commit_id", "la", "ld"}
    missing_original = sorted(required_original - set(original.columns))
    if missing_original:
        raise KeyError(f"Input CSV is missing comparison columns: {missing_original}")

    duplicate_count = int(enriched.duplicated(["project", "commit_id"]).sum())
    original_duplicate_count = int(
        original.duplicated(["project", "commit_id"]).sum()
    )
    if duplicate_count:
        raise ValueError(
            f"Cannot produce an unambiguous investigation report: found "
            f"{duplicate_count:,} duplicate enriched project/commit keys."
        )
    if original_duplicate_count:
        raise ValueError(
            f"Input CSV contains {original_duplicate_count:,} duplicate "
            "project/commit keys; audited source metrics cannot be matched uniquely."
        )

    project_counts = enriched["project"].value_counts().sort_index()
    missing_values = enriched.isna().sum()
    nonzero_missing = {
        str(column): int(count)
        for column, count in missing_values.items()
        if count
    }

    print("\n[1] DATASET OVERVIEW")
    print(f"Rows: {len(enriched):,}")
    print(f"Columns: {len(enriched.columns):,}")
    print(f"Duplicate (project, commit_id) pairs: {duplicate_count:,}")
    print(f"Projects: {project_counts.size}")
    print("\nRows per project:")
    for project, count in project_counts.items():
        print(f"  {project:<28} {count:>8,}")
    print(f"Columns with missing values: {nonzero_missing or 'None'}")

    def inspect_array_column(column: str) -> dict[str, int]:
        null_count = int(enriched[column].isna().sum())
        empty_count = 0
        total_items = 0
        maximum_length = 0
        non_string_items = 0

        for value in enriched[column]:
            if value is None or value is pd.NA:
                continue
            if isinstance(value, float) and np.isnan(value):
                continue
            lines = normalize_lines(value)
            if not lines:
                empty_count += 1
            total_items += len(lines)
            maximum_length = max(maximum_length, len(lines))
            non_string_items += sum(not isinstance(item, str) for item in lines)

        return {
            "null_arrays": null_count,
            "empty_arrays": empty_count,
            "total_lines": total_items,
            "maximum_array_length": maximum_length,
            "non_string_items": non_string_items,
        }

    added_stats = inspect_array_column("added_lines")
    deleted_stats = inspect_array_column("deleted_lines")

    print("\n[2] EXTRACTED LINE-ARRAY CHECKS")
    for label, stats in (("added_lines", added_stats), ("deleted_lines", deleted_stats)):
        print(f"{label}:")
        print(f"  Null arrays: {stats['null_arrays']:,}")
        print(f"  Empty arrays: {stats['empty_arrays']:,}")
        print(f"  Total extracted lines: {stats['total_lines']:,}")
        print(f"  Maximum lines in one commit: {stats['maximum_array_length']:,}")
        print(f"  Non-string items: {stats['non_string_items']:,}")

    print("\n[3] DERIVED FEATURE DISTRIBUTIONS")
    feature_summary = enriched[FEATURES].describe().round(3)
    print(feature_summary.to_string())

    # Compare the two audited commits against fresh Git first-parent diffs.
    repo_dir = resolve_repo_dir("apache/hive")
    if not repo_dir.is_dir():
        raise FileNotFoundError(f"Apache Hive bare repository not found: {repo_dir}")

    git_comparisons = []
    for case in INVESTIGATION_COMMITS:
        project = case["project"]
        commit_id = case["commit_id"]

        enriched_mask = (
            enriched["project"].astype(str).eq(project)
            & enriched["commit_id"].astype(str).eq(commit_id)
        )
        selected = enriched.loc[enriched_mask]
        if len(selected) != 1:
            raise ValueError(
                f"Expected exactly one enriched row for {project}/{commit_id}; "
                f"found {len(selected)}."
            )
        row = selected.iloc[0]

        original_mask = (
            original["project"].astype(str).eq(project)
            & original["commit_id"].astype(str).eq(commit_id)
        )
        original_selected = original.loc[original_mask]
        if len(original_selected) != 1:
            raise ValueError(
                f"Expected exactly one original CSV row for {project}/{commit_id}; "
                f"found {len(original_selected)}."
            )
        original_row = original_selected.iloc[0]

        input_la = int(pd.to_numeric(pd.Series([original_row["la"]]), errors="raise").iloc[0])
        input_ld = int(pd.to_numeric(pd.Series([original_row["ld"]]), errors="raise").iloc[0])
        parquet_la = int(pd.to_numeric(pd.Series([row["la"]]), errors="raise").iloc[0])
        parquet_ld = int(pd.to_numeric(pd.Series([row["ld"]]), errors="raise").iloc[0])

        if (input_la, input_ld) != (parquet_la, parquet_ld):
            raise RuntimeError(
                f"ApacheJIT la/ld values changed between input CSV and final Parquet "
                f"for {commit_id}: input=({input_la}, {input_ld}), "
                f"Parquet=({parquet_la}, {parquet_ld})."
            )

        parent_line = run_git(
            repo_dir, "rev-list", "--parents", "-n", "1", commit_id
        ).stdout.strip()
        parent_parts = parent_line.split()
        if not parent_parts or parent_parts[0] != commit_id:
            raise RuntimeError(
                f"Git did not return the expected commit object: {parent_line!r}"
            )
        if len(parent_parts) != 2:
            raise RuntimeError(
                "Expected a single-parent commit for this audit case; "
                f"found {max(0, len(parent_parts) - 1)} parents: {commit_id}"
            )
        parent_sha = parent_parts[1]

        git_diff = run_git(
            repo_dir, "diff", *DIFF_OPTIONS, parent_sha, commit_id
        ).stdout
        parsed_files = parse_commit_diff(git_diff)
        git_added = sum(len(item["added_lines"]) for item in parsed_files)
        git_deleted = sum(len(item["deleted_lines"]) for item in parsed_files)
        binary_files = sum(
            item["extraction_status"] == "binary_change"
            for item in parsed_files
        )
        git_file_count = len(parsed_files)
        text_file_count = git_file_count - binary_files

        extracted_added = len(normalize_lines(row["added_lines"]))
        extracted_deleted = len(normalize_lines(row["deleted_lines"]))

        if (extracted_added, extracted_deleted) != (git_added, git_deleted):
            raise RuntimeError(
                f"Final dataset arrays disagree with a fresh Git diff for {commit_id}: "
                f"dataset=({extracted_added}, {extracted_deleted}), "
                f"Git=({git_added}, {git_deleted})."
            )
        if text_file_count < 0:
            raise RuntimeError(f"Binary file count exceeds changed file count for {commit_id}.")
        if (
            git_added != case["previously_verified_git_added"]
            or git_deleted != case["previously_verified_git_deleted"]
            or binary_files != case["previously_verified_binary_files"]
        ):
            raise RuntimeError(
                f"Fresh Git result differs from the previously recorded manual "
                f"verification for {commit_id}."
            )

        git_comparisons.append({
            "project": project,
            "commit_id": commit_id,
            "parent_sha": parent_sha,
            "parent_count": len(parent_parts) - 1,
            "input_csv_la_received": input_la,
            "input_csv_ld_received": input_ld,
            "parquet_la": parquet_la,
            "parquet_ld": parquet_ld,
            "git_added_lines": git_added,
            "git_deleted_lines": git_deleted,
            "extracted_added_lines": extracted_added,
            "extracted_deleted_lines": extracted_deleted,
            "la_minus_git_added": input_la - git_added,
            "ld_minus_git_deleted": input_ld - git_deleted,
            "binary_file_count": binary_files,
            "git_file_count": git_file_count,
            "git_text_file_count": text_file_count,
            "input_and_parquet_metrics_match": True,
            "extracted_arrays_match_git": True,
        })

    print("\n[4] APACHEJIT METRICS VS. FRESH GIT FIRST-PARENT DIFF")
    print(
        f"{'Commit':<12} {'ApacheJIT LA':>13} {'Git +':>9} {'LA-Git':>9} "
        f"{'ApacheJIT LD':>13} {'Git -':>9} {'LD-Git':>9} {'Binary':>8}"
    )
    for item in git_comparisons:
        print(
            f"{item['commit_id'][:10]:<12} {item['input_csv_la_received']:>13,} "
            f"{item['git_added_lines']:>9,} {item['la_minus_git_added']:>9,} "
            f"{item['input_csv_ld_received']:>13,} {item['git_deleted_lines']:>9,} "
            f"{item['ld_minus_git_deleted']:>9,} {item['binary_file_count']:>8,}"
        )

    print("\nInterpretation:")
    print("  Original CSV LA/LD values are preserved in the final Parquet for both audited commits.")
    print("  Extracted arrays match fresh Git first-parent text-line counts for both commits.")
    print("  ApacheJIT LA/LD do not match those Git counts consistently in these two examples.")
    print("  The investigation does not infer how ApacheJIT originally calculated LA/LD.")
    print("  Binary files are counted separately and excluded from text-line totals.")
    print("  This is a two-commit manual audit, not validation of every dataset row.")

    # Prepare workbook tables.
    overview_df = pd.DataFrame(
        [
            ("Final dataset rows", int(len(enriched))),
            ("Final dataset columns", int(len(enriched.columns))),
            ("Unique projects", int(project_counts.size)),
            ("Duplicate (project, commit_id) pairs", duplicate_count),
            ("Original CSV rows", int(len(original))),
            ("Original CSV duplicate project/commit pairs", original_duplicate_count),
            ("Columns with missing values", len(nonzero_missing)),
            ("Git-audited commits", len(git_comparisons)),
        ],
        columns=["Metric", "Result"],
    )
    missing_df = pd.DataFrame(
        [(column, count) for column, count in nonzero_missing.items()],
        columns=["Column", "Missing values"],
    )
    if missing_df.empty:
        missing_df = pd.DataFrame([("None", 0)], columns=["Column", "Missing values"])

    project_df = project_counts.rename_axis("Project").reset_index(name="Commit Count")
    project_df.loc[len(project_df)] = ["TOTAL", int(project_counts.sum())]

    array_df = pd.DataFrame([
        {"Metric": "Null arrays", "Added Lines": added_stats["null_arrays"],
         "Deleted Lines": deleted_stats["null_arrays"]},
        {"Metric": "Empty arrays", "Added Lines": added_stats["empty_arrays"],
         "Deleted Lines": deleted_stats["empty_arrays"]},
        {"Metric": "Total extracted lines", "Added Lines": added_stats["total_lines"],
         "Deleted Lines": deleted_stats["total_lines"]},
        {"Metric": "Maximum lines in one commit",
         "Added Lines": added_stats["maximum_array_length"],
         "Deleted Lines": deleted_stats["maximum_array_length"]},
        {"Metric": "Non-string items", "Added Lines": added_stats["non_string_items"],
         "Deleted Lines": deleted_stats["non_string_items"]},
    ])
    feature_df = feature_summary.rename_axis("Statistic").reset_index()

    # Keep the four comparison groups as separate, compact tables on one sheet.
    commit_info_df = pd.DataFrame([
        {
            "Project": item["project"],
            "Commit SHA": item["commit_id"],
            "Parent SHA": item["parent_sha"],
            "Parent Count": item["parent_count"],
        }
        for item in git_comparisons
    ])
    added_df = pd.DataFrame([
        {
            "Commit SHA": item["commit_id"],
            "ApacheJIT LA (Input)": item["input_csv_la_received"],
            "LA (Final Parquet)": item["parquet_la"],
            "Git Added": item["git_added_lines"],
            "Extracted Added": item["extracted_added_lines"],
            "LA − Git Added": item["la_minus_git_added"],
        }
        for item in git_comparisons
    ])
    deleted_df = pd.DataFrame([
        {
            "Commit SHA": item["commit_id"],
            "ApacheJIT LD (Input)": item["input_csv_ld_received"],
            "LD (Final Parquet)": item["parquet_ld"],
            "Git Deleted": item["git_deleted_lines"],
            "Extracted Deleted": item["extracted_deleted_lines"],
            "LD − Git Deleted": item["ld_minus_git_deleted"],
        }
        for item in git_comparisons
    ])
    validation_df = pd.DataFrame([
        {
            "Commit SHA": item["commit_id"],
            "Git Changed Files": item["git_file_count"],
            "Binary Files": item["binary_file_count"],
            "Text Files": item["git_text_file_count"],
            "Input CSV = Parquet": "TRUE" if item["input_and_parquet_metrics_match"] else "FALSE",
            "Extracted Arrays = Git": "TRUE" if item["extracted_arrays_match_git"] else "FALSE",
        }
        for item in git_comparisons
    ])

    notes_df = pd.DataFrame([
        ("Purpose", "Reproducible dataset checks and comparison of two manually audited Apache Hive commits."),
        ("ApacheJIT values", "LA and LD are read from the original input CSV and checked against the final Parquet."),
        ("Git values", "Added/deleted counts are freshly recomputed from each commit's single parent using the configured Git diff options."),
        ("Extracted values", "Counts are the lengths of the final Parquet added_lines and deleted_lines arrays."),
        ("Binary files", "Counted separately; binary files do not contribute text-line additions or deletions."),
        ("Interpretation", "For these two examples, extracted arrays match fresh Git text-line counts, while ApacheJIT LA/LD differ."),
        ("Methodological limitation", "The investigation does not establish how ApacheJIT originally calculated LA/LD."),
        ("Scope limitation", "Only two manually selected Apache Hive commits were compared with Git. This is not validation of every dataset row."),
        ("Generated (UTC)", str(utc_now())),
        ("Input CSV", str(INPUT_DATASET)),
        ("Final Parquet", str(final_path)),
    ], columns=["Topic", "Explanation"])

    report_path = OUTPUT_DIR / "investigation" / "investigation_report.xlsx"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(report_path, engine="openpyxl") as writer:
        # Overview sheet: two explicitly titled tables.
        overview_df.to_excel(writer, sheet_name="Overview", index=False, startrow=2)
        missing_df.to_excel(writer, sheet_name="Overview", index=False, startrow=14)
        project_df.to_excel(writer, sheet_name="Project Distribution", index=False)
        array_df.to_excel(writer, sheet_name="Line Array Checks", index=False)
        feature_df.to_excel(writer, sheet_name="Feature Distributions", index=False)
        notes_df.to_excel(writer, sheet_name="Notes & Scope", index=False)

        # Commit Comparison: four distinct tables with space between sections.
        comparison_ws = writer.book.create_sheet("Commit Comparison")
        comparison_ws["A1"] = "COMMIT-LEVEL VALIDATION: APACHEJIT vs. GIT vs. EXTRACTED ARRAYS"
        comparison_ws.merge_cells("A1:F1")
        comparison_ws["A2"] = (
            "ApacheJIT values are preserved from the input CSV; Git counts are independently "
            "recomputed; extracted counts come from the final Parquet arrays."
        )
        comparison_ws.merge_cells("A2:F2")

        def write_section(ws, title, frame, title_row):
            ws.cell(title_row, 1, title)
            ws.merge_cells(
                start_row=title_row, start_column=1,
                end_row=title_row, end_column=len(frame.columns)
            )
            frame.to_excel(
                writer, sheet_name=ws.title, index=False, startrow=title_row
            )
            return title_row + len(frame) + 3

        next_row = write_section(comparison_ws, "1. COMMIT INFORMATION", commit_info_df, 3)
        next_row = write_section(comparison_ws, "2. ADDED LINES COMPARISON", added_df, next_row)
        next_row = write_section(comparison_ws, "3. DELETED LINES COMPARISON", deleted_df, next_row)
        write_section(comparison_ws, "4. VALIDATION & FILE INFORMATION", validation_df, next_row)

        workbook = writer.book
        title_fill = PatternFill("solid", fgColor="1F4E78")
        section_fill = PatternFill("solid", fgColor="4472C4")
        header_fill = PatternFill("solid", fgColor="D9EAF7")
        difference_fill = PatternFill("solid", fgColor="FCE4D6")
        success_fill = PatternFill("solid", fgColor="E2F0D9")
        alternating_fill = PatternFill("solid", fgColor="F7FAFC")
        thin_gray = Side(style="thin", color="D9E1F2")

        for ws in workbook.worksheets:
            ws.sheet_view.showGridLines = False
            ws.freeze_panes = "A2"
            for row_cells in ws.iter_rows():
                for cell in row_cells:
                    cell.alignment = Alignment(vertical="top", wrap_text=True)
                    if cell.row > 1 and cell.row % 2 == 0:
                        cell.fill = alternating_fill
                    cell.border = Border(bottom=thin_gray)

            # Style all DataFrame header rows, including tables below section titles.
            for row in range(1, ws.max_row + 1):
                values = [ws.cell(row, col).value for col in range(1, ws.max_column + 1)]
                if values and all(isinstance(value, str) for value in values if value is not None):
                    if any(value in {
                        "Metric", "Project", "Statistic", "Topic", "Column",
                        "Commit SHA", "Project", "Array column"
                    } for value in values):
                        for cell in ws[row]:
                            if cell.value is not None:
                                cell.font = Font(bold=True, color="1F1F1F")
                                cell.fill = header_fill
                                cell.alignment = Alignment(
                                    horizontal="center", vertical="center", wrap_text=True
                                )

            for column_cells in ws.columns:
                column_letter = get_column_letter(column_cells[0].column)
                nonempty = [
                    len(str(cell.value))
                    for cell in column_cells
                    if cell.value is not None
                ]
                width = min(max(max(nonempty, default=10) + 2, 12), 48)
                ws.column_dimensions[column_letter].width = width

        # Overview sheet titles and table headings.
        overview_ws = workbook["Overview"]
        overview_ws["A1"] = "APACHEJIT DATASET INVESTIGATION — OVERVIEW"
        overview_ws.merge_cells("A1:B1")
        overview_ws["A14"] = "MISSING VALUES BY COLUMN"
        for cell in ("A1", "B1"):
            overview_ws[cell].fill = title_fill
            overview_ws[cell].font = Font(bold=True, color="FFFFFF", size=14)
        for cell in ("A14", "B14"):
            overview_ws[cell].fill = section_fill
            overview_ws[cell].font = Font(bold=True, color="FFFFFF")
        overview_ws.freeze_panes = "A4"
        for row in (3, 15):
            for cell in overview_ws[row]:
                if cell.value is not None:
                    cell.fill = header_fill
                    cell.font = Font(bold=True)

        # Commit comparison sheet section bars, table headers, and discrepancy emphasis.
        comparison_ws = workbook["Commit Comparison"]
        comparison_ws.freeze_panes = "A5"
        comparison_ws.row_dimensions[1].height = 30
        comparison_ws["A1"].fill = title_fill
        comparison_ws["A1"].font = Font(bold=True, color="FFFFFF", size=13)
        comparison_ws["A1"].alignment = Alignment(vertical="center", wrap_text=True)
        comparison_ws["A2"].alignment = Alignment(wrap_text=True, vertical="top")
        comparison_ws.row_dimensions[2].height = 34

        for row in range(3, comparison_ws.max_row + 1):
            value = comparison_ws.cell(row, 1).value
            if isinstance(value, str) and value[:1].isdigit() and ". " in value:
                for cell in comparison_ws[row]:
                    cell.fill = section_fill
                    cell.font = Font(bold=True, color="FFFFFF")
                    cell.alignment = Alignment(vertical="center")
                comparison_ws.row_dimensions[row].height = 22

        # Locate discrepancy and validation columns by their header text.
        for row in range(1, comparison_ws.max_row + 1):
            headers = {
                comparison_ws.cell(row, col).value: col
                for col in range(1, comparison_ws.max_column + 1)
                if comparison_ws.cell(row, col).value is not None
            }
            for header in ("LA − Git Added", "LD − Git Deleted"):
                if header in headers:
                    col = headers[header]
                    for data_row in range(row + 1, min(row + 3, comparison_ws.max_row + 1)):
                        comparison_ws.cell(data_row, col).fill = difference_fill
            for header in ("Input CSV = Parquet", "Extracted Arrays = Git"):
                if header in headers:
                    col = headers[header]
                    for data_row in range(row + 1, min(row + 3, comparison_ws.max_row + 1)):
                        comparison_ws.cell(data_row, col).fill = success_fill

        comparison_ws.column_dimensions["A"].width = 22
        comparison_ws.column_dimensions["B"].width = 44
        comparison_ws.column_dimensions["C"].width = 44
        for col in ("D", "E", "F"):
            comparison_ws.column_dimensions[col].width = 23

        # Filters for the simple one-table sheets.
        for sheet_name in (
            "Project Distribution", "Line Array Checks",
            "Feature Distributions", "Notes & Scope"
        ):
            ws = workbook[sheet_name]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions

        # Consistent numeric formatting.
        for ws in workbook.worksheets:
            for row_cells in ws.iter_rows():
                for cell in row_cells:
                    if isinstance(cell.value, (int, float)) and not isinstance(cell.value, bool):
                        cell.number_format = "#,##0.###"

    print(f"\nExcel investigation report saved: {report_path}")
    print("Investigation completed. No dataset or extraction checkpoint was modified.")
    return 0



# ---------------------------------------------------------------------------
# CSV, stratified sample, and ZIP deliverables
# ---------------------------------------------------------------------------

def create_csv_deliverables(args: argparse.Namespace) -> int:
    """Create CSV deliverables from the final enriched Parquet without changing it.

    --create-csv creates the full CSV.
    --create-sample creates a deterministic 150-row sample (10 per project).
    --create-csv-zip creates the full CSV if needed, then packages it in a ZIP.
    Existing deliverables are preserved rather than overwritten.
    """
    paths = output_paths()
    parquet_path = paths["final"]
    if not parquet_path.is_file():
        raise FileNotFoundError(
            f"Final enriched Parquet not found: {parquet_path}. "
            "Run --finalize-only first."
        )

    full_csv_path = OUTPUT_DIR / "apachejit_enriched_v2.csv"
    sample_dir = OUTPUT_DIR / "samples"
    sample_path = sample_dir / "apachejit_enriched_v2_sample_150.csv"
    zip_path = OUTPUT_DIR / "apachejit_enriched_v2.zip"

    print("CSV DELIVERABLE CREATION")
    print(f"Source Parquet: {parquet_path}")

    # Read the authoritative enriched Parquet once. The source remains read-only.
    df = pd.read_parquet(parquet_path)

    required = {"project", "commit_id", "added_lines", "deleted_lines"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise KeyError(f"Final Parquet is missing required columns: {missing}")
    if df.empty:
        raise ValueError("Final Parquet contains no rows.")
    if df[["project", "commit_id"]].isna().any().any():
        raise ValueError("Null project or commit_id values found in final Parquet.")
    if df.duplicated(["project", "commit_id"]).any():
        raise ValueError("Duplicate (project, commit_id) keys found in final Parquet.")

    def csv_ready(frame: pd.DataFrame) -> pd.DataFrame:
        """Serialize line arrays as JSON strings while preserving null arrays."""
        result = frame.copy()
        for column in ("added_lines", "deleted_lines"):
            serialized = []
            for value in result[column]:
                is_null = (
                    value is None
                    or value is pd.NA
                    or (isinstance(value, float) and np.isnan(value))
                )
                serialized.append(
                    None if is_null else json.dumps(
                        normalize_lines(value), ensure_ascii=False
                    )
                )
            result[column] = serialized
        return result

    def write_csv_if_missing(frame: pd.DataFrame, destination: Path) -> bool:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            print(f"[SKIP] Existing output preserved: {destination}")
            return False
        temporary = destination.with_name(
            f".{destination.stem}.{os.getpid()}.temporary{destination.suffix}"
        )
        try:
            frame.to_csv(temporary, index=False, encoding="utf-8")
            try:
                os.link(temporary, destination)
            except FileExistsError:
                print(f"[SKIP] Output appeared during write; preserved: {destination}")
                return False
            print(f"[WRITE] {destination}")
            return True
        finally:
            if temporary.exists():
                temporary.unlink()

    def ensure_full_csv() -> None:
        if not full_csv_path.exists():
            write_csv_if_missing(csv_ready(df), full_csv_path)
        else:
            print(f"[SKIP] Existing full CSV preserved: {full_csv_path}")

    if args.create_csv:
        ensure_full_csv()
        print(f"Full CSV rows: {len(df):,}; columns: {len(df.columns):,}")

    if args.create_sample:
        project_counts = df["project"].value_counts()
        if (project_counts < 10).any():
            too_small = project_counts[project_counts < 10].to_dict()
            raise ValueError(
                "Cannot create a 10-per-project sample; projects with fewer "
                f"than 10 rows: {too_small}"
            )
        sample = (
            df.groupby("project", group_keys=False, sort=True)
            .sample(n=10, random_state=42)
            .sort_values(["project", "commit_id"], kind="stable")
            .reset_index(drop=True)
        )
        if len(sample) != 150 or sample["project"].nunique() != 15:
            raise RuntimeError(
                "Stratified sample validation failed: expected 150 rows "
                "from exactly 15 projects."
            )
        write_csv_if_missing(csv_ready(sample), sample_path)
        print(f"Sample rows: {len(sample):,}; projects: {sample['project'].nunique()}")

    if args.create_csv_zip:
        ensure_full_csv()
        if zip_path.exists():
            print(f"[SKIP] Existing ZIP preserved: {zip_path}")
        else:
            zip_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = zip_path.with_name(
                f".{zip_path.stem}.{os.getpid()}.temporary{zip_path.suffix}"
            )
            try:
                with zipfile.ZipFile(
                    temporary, mode="w", compression=zipfile.ZIP_DEFLATED
                ) as archive:
                    archive.write(full_csv_path, arcname=full_csv_path.name)
                try:
                    os.link(temporary, zip_path)
                except FileExistsError:
                    print(f"[SKIP] ZIP appeared during write; preserved: {zip_path}")
                else:
                    print(f"[WRITE] {zip_path}")
            finally:
                if temporary.exists():
                    temporary.unlink()

    print("CSV deliverable operation complete.")
    return 0


# ---------------------------------------------------------------------------
# Extraction workflow retained for future use
# ---------------------------------------------------------------------------

def classify_git_error(exc: Exception) -> tuple[str, str]:
    message = getattr(exc, "stderr", None) or str(exc)
    lowered = message.lower()
    if any(
        token in lowered
        for token in (
            "missing blob", "unable to read", "bad object",
            "not a valid object", "missing commit",
        )
    ):
        return "unavailable_object", message.strip()
    return "diff_failed", message.strip()


def process_one(
    row: Any,
    repos: dict[str, Path],
    current_status: pd.DataFrame,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None]:
    project, github_repo, commit_id = row.project, row.github_repo, row.commit_id
    old = current_status[
        (current_status.project == project)
        & (current_status.commit_id == commit_id)
    ]
    attempts = (
        int(pd.to_numeric(old.attempt_count, errors="coerce").fillna(0).max()) + 1
        if not old.empty else 1
    )

    record: dict[str, Any] = {column: None for column in STATUS_COLUMNS}
    record.update(
        project=project,
        github_repo=github_repo,
        commit_id=commit_id,
        added_file_count=0,
        deleted_file_count=0,
        binary_file_count=0,
        added_line_count=0,
        deleted_line_count=0,
        attempt_count=attempts,
        last_attempt_utc=utc_now(),
    )
    file_rows: list[dict[str, Any]] = []
    stage = "repository_validation"
    error_row = None

    try:
        repo = repos.get(github_repo)
        if repo is None or not repo.is_dir():
            raise FileNotFoundError(
                f"Repository directory unavailable for {github_repo}: {repo}"
            )
        stage = "git_retrieval"
        result = retrieve_commit_diff(github_repo, commit_id, repos)
        stage = "diff_parsing"
        changes = parse_commit_diff(result["diff"])
        stage = "statistics"

        for change in changes:
            file_rows.append(
                {
                    "project": project,
                    "github_repo": github_repo,
                    "commit_id": commit_id,
                    "comparison_base": result["comparison_base"],
                    "comparison_type": result["comparison_type"],
                    **change,
                }
            )

        added_count = sum(len(change["added_lines"]) for change in changes)
        deleted_count = sum(len(change["deleted_lines"]) for change in changes)
        record.update(
            added_file_count=sum(bool(change["added_lines"]) for change in changes),
            deleted_file_count=sum(bool(change["deleted_lines"]) for change in changes),
            binary_file_count=sum(
                change["extraction_status"] == "binary_change" for change in changes
            ),
            added_line_count=added_count,
            deleted_line_count=deleted_count,
        )

        problematic = [
            change for change in changes
            if change["extraction_status"] not in {"success", "binary_change"}
        ]
        if problematic:
            record["extraction_status"] = "partial"
            record["failure_stage"] = "file_extraction"
            record["error_message"] = "File extraction issue(s): " + ", ".join(
                change["file_path"] for change in problematic
            )
        else:
            record["extraction_status"] = (
                "success" if added_count or deleted_count else "no_text_changes"
            )

    except FileNotFoundError as exc:
        record.update(
            extraction_status="unavailable_repository",
            failure_stage=stage,
            error_message=f"{type(exc).__name__}: {exc}",
        )
    except subprocess.CalledProcessError as exc:
        status, message = classify_git_error(exc)
        record.update(
            extraction_status=status,
            failure_stage=stage,
            error_message=message,
        )
    except Exception as exc:
        status = "parse_failed" if stage == "diff_parsing" else "processing_failed"
        record.update(
            extraction_status=status,
            failure_stage=stage,
            error_message=f"{type(exc).__name__}: {exc}",
        )

    if record["extraction_status"] not in SUCCESS_STATUSES:
        error_row = {
            key: record[key]
            for key in (
                "project", "github_repo", "commit_id", "attempt_count",
                "failure_stage", "error_message", "last_attempt_utc",
            )
        }

    return record, file_rows, error_row


def append_error_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if rows:
        pd.DataFrame(rows).to_csv(
            path, mode="a", header=not path.exists(), index=False
        )


def run_extraction(args: argparse.Namespace) -> int:
    paths = output_paths()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_DATASET.is_file():
        raise FileNotFoundError(f"Required Experiment 1 CSV not found: {INPUT_DATASET}")

    df = pd.read_csv(INPUT_DATASET, low_memory=False)
    required = {
        "project", "lookup_repository", "commit_id", "la", "ld", "nf", "nd"
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise KeyError(f"Required enriched-dataset columns are missing: {missing}")
    if any(column in df.columns for column in TEXT_COLUMNS):
        raise ValueError(
            f"Input already contains {TEXT_COLUMNS}; refusing to replace them."
        )

    df = calculate_features(df)
    work = df[
        ["project", "lookup_repository", "commit_id"]
    ].drop_duplicates(["project", "commit_id"]).copy()

    if work[["project", "lookup_repository", "commit_id"]].isna().any().any():
        raise ValueError("Null project, lookup_repository, or commit_id values exist.")

    work = work.rename(columns={"lookup_repository": "github_repo"}).reset_index(drop=True)
    for column in ("project", "github_repo", "commit_id"):
        work[column] = work[column].astype(str)

    repos = {repo: resolve_repo_dir(repo) for repo in work.github_repo.unique()}
    missing_repos = {repo: path for repo, path in repos.items() if not path.is_dir()}
    if missing_repos:
        details = "\n".join(
            f"  {repo}: {path}" for repo, path in sorted(missing_repos.items())
        )
        raise FileNotFoundError(
            "Required bare repositories are missing; no repositories were cloned:\n"
            + details
        )

    for repo, path in repos.items():
        if run_git(path, "rev-parse", "--is-bare-repository").stdout.strip() != "true":
            raise ValueError(f"Expected a bare repository for {repo}: {path}")

    status = (
        load_parquet(paths["status"])
        if paths["status"].exists()
        else pd.DataFrame(columns=STATUS_COLUMNS)
    )
    files = (
        load_parquet(paths["files"])
        if paths["files"].exists()
        else pd.DataFrame(columns=FILE_COLUMNS)
    )

    for column in STATUS_COLUMNS:
        if column not in status:
            status[column] = pd.NA
    status = status[STATUS_COLUMNS].copy()
    latest = latest_by_key(status)

    success_keys = set(
        zip(
            latest.loc[
                latest.extraction_status.isin(SUCCESS_STATUSES), "project"
            ].astype(str),
            latest.loc[
                latest.extraction_status.isin(SUCCESS_STATUSES), "commit_id"
            ].astype(str),
        )
    ) if not latest.empty else set()

    attempts: dict[tuple[str, str], int] = {}
    if not latest.empty:
        for row in latest.itertuples(index=False):
            value = pd.to_numeric(pd.Series([row.attempt_count]), errors="coerce").iloc[0]
            attempts[(str(row.project), str(row.commit_id))] = (
                int(value) if pd.notna(value) else 0
            )

    eligible = work[
        [
            (project, commit) not in success_keys
            and (args.test or attempts.get((project, commit), 0) < MAX_ATTEMPTS)
            for project, commit in zip(work.project, work.commit_id)
        ]
    ].copy()
    eligible["_attempt"] = [
        attempts.get((project, commit), 0)
        for project, commit in zip(eligible.project, eligible.commit_id)
    ]
    eligible = (
        eligible.sort_values("_attempt", kind="stable")
        .drop(columns="_attempt")
        .reset_index(drop=True)
    )

    if args.test:
        eligible = eligible.head(args.limit)
        print(f"TEST MODE: at most {args.limit} commits; selected {len(eligible)}.")
    else:
        print(
            f"FULL EXTRACTION MODE: {len(eligible):,} eligible commits; "
            f"batch size {FULL_BATCH_SIZE}; max attempts {MAX_ATTEMPTS}."
        )

    processed = 0
    started = time.monotonic()
    batch_size = args.limit if args.test else FULL_BATCH_SIZE

    for offset in range(0, len(eligible), batch_size):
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
            processed += 1
            print(
                f"[{processed}/{len(eligible)}] {row.project} | "
                f"{row.commit_id} | {outcome['extraction_status']}"
            )

        updated_keys = {
            (record["project"], record["commit_id"])
            for record in batch_status
        }

        if not files.empty:
            files = files[
                ~files.apply(
                    lambda row: (str(row.project), str(row.commit_id)) in updated_keys,
                    axis=1,
                )
            ]
        new_files = pd.DataFrame(batch_files, columns=FILE_COLUMNS)
        files = pd.concat([files, new_files], ignore_index=True)
        write_parquet_without_overwrite(files, paths["files"]) if not paths["files"].exists() else _replace_checkpoint(files, paths["files"])

        if not status.empty:
            status = status[
                ~status.apply(
                    lambda row: (str(row.project), str(row.commit_id)) in updated_keys,
                    axis=1,
                )
            ]
        status = pd.concat(
            [status, pd.DataFrame(batch_status)], ignore_index=True
        ).reindex(columns=STATUS_COLUMNS)
        _replace_checkpoint(status, paths["status"])
        append_error_rows(paths["errors"], batch_errors)

    print(
        f"Extraction mode finished: processed {processed:,} commits in "
        f"{(time.monotonic() - started) / 60:.1f} minutes."
    )
    print("Run --finalize-only separately to build the final Parquet dataset.")
    return 0


def _replace_checkpoint(frame: pd.DataFrame, destination: Path) -> None:
    """Atomic replacement reserved for explicit extraction/checkpoint mode."""
    temporary = destination.with_name(
        f".{destination.stem}.{os.getpid()}.checkpoint{destination.suffix}"
    )
    try:
        frame.to_parquet(temporary, index=False, engine="pyarrow", compression="zstd")
        os.replace(temporary, destination)
        print(f"[CHECKPOINT] Updated {destination}")
    finally:
        if temporary.exists():
            temporary.unlink()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    global BASE_DIR, DRIVE_ROOT, ORIGINAL_REPO_DIR, INPUT_DATASET, OUTPUT_DIR

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--finalize-only",
        action="store_true",
        help="Build final Parquet and missing reports from existing checkpoints; never run Git."
    )
    mode.add_argument(
        "--investigate",
        action="store_true",
        help="Run read-only dataset checks and write a structured Excel report with separate comparison tables."
    )
    mode.add_argument(
        "--create-csv",
        action="store_true",
        help="Create the full CSV from the final enriched Parquet."
    )
    mode.add_argument(
        "--create-sample",
        action="store_true",
        help="Create a deterministic 150-row sample with 10 rows per project."
    )
    mode.add_argument(
        "--create-csv-zip",
        action="store_true",
        help="Create the full CSV if needed and package it in a ZIP."
    )
    mode.add_argument(
        "--test",
        action="store_true",
        help="Extract a small test batch (uses Git and updates checkpoints)."
    )
    mode.add_argument(
        "--run-full",
        action="store_true",
        help="Run extraction for all eligible commits (uses Git and updates checkpoints)."
    )
    parser.add_argument(
        "--limit", type=int, default=10,
        help="Maximum commits in --test mode (default: 10)."
    )
    parser.add_argument(
        "--base-dir", type=Path, default=BASE_DIR,
        help="Project directory containing inputs, outputs, and git_repos."
    )
    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit must be at least 1")

    BASE_DIR = args.base_dir.expanduser().resolve()

    DRIVE_ROOT = BASE_DIR
    ORIGINAL_REPO_DIR = BASE_DIR / "git_repos"

    INPUT_DATASET = DRIVE_ROOT / "inputs" / "apachejit_total_enriched.csv"
    OUTPUT_DIR = DRIVE_ROOT / "outputs"

    if args.finalize_only:
        return finalize_existing_checkpoints()
    if args.investigate:
        return investigate_dataset()
    if args.create_csv or args.create_sample or args.create_csv_zip:
        return create_csv_deliverables(args)
    return run_extraction(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted. Existing completed checkpoints remain available.", file=sys.stderr)
        raise SystemExit(130)
