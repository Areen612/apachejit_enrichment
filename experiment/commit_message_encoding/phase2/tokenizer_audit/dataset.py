"""Validate the full message view in source order before opening any tokenizer."""

from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from ...config import FULL_ROWS, PROJECTS
from ...phase1.dataset import CLEAN, KEYS, REQUIRED, validate_rows

HISTORICAL_EMPTY = 72
HISTORICAL_FINGERPRINT = "2a97ce70f70a06037161d046accd0a1f3121dc8eb77662ee53e593450c927d01"


@dataclass(frozen=True)
class Dataset:
    rows: pd.DataFrame
    texts: list[str | None]
    validation: dict


def inspect_dataset(path: Path, expected_rows=FULL_ROWS):
    """Dry-run preflight reads only the Parquet footer."""
    with pq.ParquetFile(path) as source:
        missing = set(REQUIRED) - set(source.schema_arrow.names)
        if missing:
            raise ValueError(f"Missing columns {sorted(missing)}")
        if source.metadata.num_rows != expected_rows:
            raise ValueError(f"Expected {expected_rows} rows, got {source.metadata.num_rows}")
        return {"rows": expected_rows, "columns": REQUIRED, "row_groups": source.num_row_groups}


def load_dataset(path: Path, expected_rows=FULL_ROWS, projects=PROJECTS):
    metadata = inspect_dataset(path, expected_rows)
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    table = pq.read_table(path, columns=REQUIRED)
    validation = validate_rows(table, expected_rows, projects)
    texts = table[CLEAN].to_pylist()
    rows = table.select(KEYS + ["buggy"]).to_pandas().reset_index(names="source_row")
    rows["buggy"] = rows["buggy"].astype("int8")
    rows["missing"] = [text is None for text in texts]
    rows["empty"] = [text == "" for text in texts]
    rows["whitespace_only"] = [bool(text) and not text.strip() for text in texts]
    rows["characters"] = pd.array([len(text) if text is not None else None for text in texts], dtype="Int64")
    rows["words"] = pd.array([len(text.split()) if text is not None else None for text in texts], dtype="Int64")
    # Match the ordered compact JSON convention in investigation/analyze_commit_messages.py.
    message_hash = sha256()
    for project, commit_id, text in zip(rows.project, rows.commit_id, texts, strict=True):
        encoded = json.dumps([project, commit_id, text], ensure_ascii=False, separators=(",", ":"))
        message_hash.update((encoded + "\n").encode("utf-8"))
    observed = int(rows["empty"].sum())
    validation.update(metadata, path=str(path), sha256=digest, message_sha256=message_hash.hexdigest(),
                      class_counts={"buggy": int(rows.buggy.sum()), "non_buggy": int((rows.buggy == 0).sum())},
                      order="Original Parquet order, zero-based source_row", status="passed",
                      historical_empty=HISTORICAL_EMPTY, empty_difference=observed - HISTORICAL_EMPTY,
                      historical_message_sha256=HISTORICAL_FINGERPRINT)
    deviations = validation["deviations"] = []
    if observed != HISTORICAL_EMPTY:
        deviations.append(f"Observed {observed} exactly empty messages versus historical {HISTORICAL_EMPTY}")
    if message_hash.hexdigest() != HISTORICAL_FINGERPRINT:
        deviations.append("Ordered message fingerprint differs from preprocessing record")
    if rows["missing"].any():
        deviations.append("Missing cleaned messages retained with unavailable token counts")
    return Dataset(rows, texts, validation)
