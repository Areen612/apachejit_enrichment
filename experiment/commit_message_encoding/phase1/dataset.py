"""Read the original sample in file order and verify its provenance."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..config import FULL_ROWS, OUTPUTS, PER_PROJECT, PROJECTS, SAMPLE

KEYS = ["project", "commit_id"]
CLEAN = "commit_message_clean"
ORIGINAL = "commit_message"
REQUIRED = KEYS + ["buggy", ORIGINAL, CLEAN]
SOURCES = {
    "original": OUTPUTS / "apachejit_enriched_v2.parquet",
    "cleaned": OUTPUTS / "apachejit_commit_messages_preprocessed.parquet",
}
IDENTITIES = OUTPUTS / "samples/apachejit_enriched_v2_sample_150.csv"


@dataclass(frozen=True)
class Sample:
    keys: pa.Table
    texts: tuple[str, ...]
    validation: dict

    def identity(self, row):
        return {name: self.keys[name][row].as_py() for name in ["row", *KEYS]}


def validate_rows(table: pa.Table, expected_rows, projects):
    """Common identity, label and message checks, preserving Parquet row order."""
    missing = set(REQUIRED) - set(table.column_names)
    if missing:
        raise ValueError(f"Missing columns {sorted(missing)}")
    if len(table) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, got {len(table)}")
    keys = list(zip(*(table[column].to_pylist() for column in KEYS)))
    if any(not isinstance(value, str) or not value.strip() for key in keys for value in key):
        raise ValueError("Missing or invalid composite key")
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate composite key")
    counts = Counter(project for project, _ in keys)
    if len(counts) != projects:
        raise ValueError("Unexpected project distribution")
    labels = table["buggy"].to_pylist()
    if any(type(value) not in (int, bool) or value not in (0, 1) for value in labels):
        raise ValueError("buggy must contain binary labels")
    validation = {
        "rows": len(table), "projects": dict(counts), "positive_labels": sum(labels),
        "order": "Parquet file order",
        "messages": {},
    }
    for name in (ORIGINAL, CLEAN):
        values = table[name].to_pylist()
        if any(value is not None and not isinstance(value, str) for value in values):
            raise ValueError(f"Invalid message type in {name}")
        validation["messages"][name] = {
            "missing": values.count(None),
            "empty": values.count(""),
            "whitespace_only": sum(bool(value) and not value.strip() for value in values),
        }
    return validation


def validate_sample(table: pa.Table, projects=PROJECTS, per_project=PER_PROJECT):
    validation = validate_rows(table, projects * per_project, projects)
    if any(n != per_project for n in validation["projects"].values()):
        raise ValueError("Unexpected project distribution")
    keys = list(zip(*(table[column].to_pylist() for column in KEYS)))
    if keys != sorted(keys):
        raise ValueError("Sample order differs from the original project and commit_id ordering")
    validation["order"] = "project, commit_id ascending in the original sample"
    if table[CLEAN].null_count:
        raise ValueError(f"Missing cleaned messages ({table[CLEAN].null_count})")
    index = table.select(KEYS + ["buggy"]).replace_schema_metadata(None)
    index = index.add_column(0, "row", pa.array(range(len(table))))
    return Sample(index, tuple(table[CLEAN].to_pylist()), validation)


def verify_source(table, path, *, cleaned, expected_rows=FULL_ROWS):
    """Stream source rows, retaining only sample matches and native Arrow values."""
    source = pq.ParquetFile(path)
    if source.metadata.num_rows != expected_rows:
        raise ValueError(f"Unexpected full row count in {path}")
    columns = [name for name in table.column_names if cleaned or name != CLEAN]
    if set(columns) != set(source.schema_arrow.names):
        raise ValueError(f"Source columns differ in {path}")
    expected = {
        (row["project"], row["commit_id"]): row
        for row in table.select(columns).to_pylist()
    }
    found = set()
    projects = set()
    for batch in source.iter_batches(batch_size=512, columns=columns, use_threads=False):
        keys = zip(*(batch.column(name).to_pylist() for name in KEYS))
        for index, key in enumerate(keys):
            projects.add(key[0])
            if key not in expected:
                continue
            if key in found:
                raise ValueError(f"Duplicate sample key in {path}")
            found.add(key)
            for name in columns:
                if batch.column(name)[index].as_py() != expected[key][name]:
                    raise ValueError(f"Mismatch in {path} for {key}, column {name}")
    if found != expected.keys() or projects != {key[0] for key in expected}:
        raise ValueError(f"Missing sample keys or project mismatch in {path}")
    return {"status": "passed", "path": str(path), "source_rows": expected_rows,
            "matched_rows": len(found), "columns": columns}


def load_sample(path: Path = SAMPLE, *, verify_sources=True):
    data = path.read_bytes()
    table = pq.read_table(pa.BufferReader(data))
    sample = validate_sample(table)
    sample.validation.update(path=str(path), sha256=sha256(data).hexdigest(), status="passed")
    checks = sample.validation["source_checks"] = {}
    for name, source in [("identities", IDENTITIES), *SOURCES.items()]:
        if not verify_sources or not source.is_file():
            checks[name] = {"status": "skipped", "path": str(source),
                            "reason": "dry run" if not verify_sources else "file unavailable"}
        elif name == "identities":
            identities = pd.read_csv(source, usecols=KEYS, dtype=str, keep_default_na=False)
            if identities[KEYS].to_dict("records") != table.select(KEYS).to_pylist():
                raise ValueError("Sample identities or order differ from the original sample")
            checks[name] = {"status": "passed", "path": str(source)}
        else:
            checks[name] = verify_source(table, source, cleaned=name == "cleaned")
    return sample
