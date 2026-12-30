"""Bind the original pilot and four complete audit tables to source positions."""

from dataclasses import dataclass
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ...config import ENCODERS, TOKENIZERS
from ...phase1.dataset import KEYS, Sample, load_sample
from ..tokenizer_audit.chunking_estimates import minimum_chunks
from ..tokenizer_audit.dataset import HISTORICAL_FINGERPRINT, load_dataset

SOURCE_SHA = "db06c8b0f2e39b87ba20b88ed544db0044280340dba6cea8bb4b1f818ac20438"
PILOT_SHA = "ff242e934a43d7a1f2a4d3547ff4e893075f164839726501298d9b3801a2478e"
# Frozen Phase 2.1 observations, used only as assertions against the supplied run.
REFERENCE = {
    "mpnet": ("e8c3b32edf5434bc2275fc9bab85f82640a19130", 384, 2, 1636, {2: 131, 3: 18, 4: 8, 5: 1}),
    "jina": ("d18862d9a48706220815554fac3ebb4dfa46fc28", 8192, 2, 1787, {}),
    "gtr_t5": ("51aab2cd10b205ba0f3f1ebaf1d4d5460bbf728d", 512, 1, 1863, {2: 79, 3: 15, 4: 4}),
    "commitbart": ("e252167a1a2009c2dee5d32e8976a26b10b82e11", 1024, 2, 1410, {2: 6}),
}
INDEX = ["source_row", *KEYS, "buggy"]


@dataclass
class Target:
    sample: Sample
    pilot: Sample
    pilot_indices: np.ndarray
    measurements: dict
    pipelines: dict
    history: dict | None


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_frame(frame, source, empty, metadata, reference):
    revision, limit, overhead, maximum, distribution = reference
    if (metadata["revision"], metadata["limit"], metadata["framing_tokens"]) != (revision, limit, overhead):
        raise ValueError("Audit revision, limit or framing changed")
    if frame.isna().any().any() or not frame[source.columns].equals(source):
        raise ValueError("Audit contains missing values or source alignment mismatch")
    if not frame.loc[frame["empty"]].reset_index(drop=True).equals(empty):
        raise ValueError("Empty identities or measurements differ from audit")
    over = frame.tokens > limit
    estimates = minimum_chunks(frame, limit - overhead)
    if (not frame.limit.eq(limit).all() or not frame.framing_tokens.eq(overhead).all()
            or not (frame.tokens == frame.content_tokens + overhead).all()
            or not (frame.exceeds_limit == over).all() or not (frame.minimum_chunks == estimates).all()
            or frame.tokens.max() != maximum or estimates[over].value_counts().to_dict() != distribution):
        raise ValueError("Inconsistent audit lengths, overflow or theoretical chunk counts")
    return set(frame.index[over])


def resolve_pilot(dataset, pilot):
    positions = pd.MultiIndex.from_frame(dataset.rows[KEYS]).get_indexer(
        pd.MultiIndex.from_frame(pilot.keys.select(KEYS).to_pandas()))
    if (positions < 0).any() or not np.array_equal(
            dataset.rows.buggy.to_numpy()[positions], pilot.keys["buggy"].to_numpy()):
        raise ValueError("Phase 1 identities or labels differ from source")
    if tuple(dataset.texts[i] for i in positions) != pilot.texts:
        raise ValueError("Phase 1 messages differ from source")
    return positions


def load_target(config):
    root = config.audit_dir
    audit = read_json(root / "experiment_config.json")
    summary = read_json(root / "audit_summary.json")
    previous = read_json(root / "dataset_validation.json")
    dataset = load_dataset(config.dataset)
    validation = dataset.validation
    if (summary["status"] != "complete" or summary["run_id"] != audit["run_id"]
            or previous["status"] != "passed" or validation["deviations"]
            or validation["sha256"] != SOURCE_SHA or audit["dataset_sha256"] != SOURCE_SHA
            or validation["message_sha256"] != HISTORICAL_FINGERPRINT
            or any(previous[k] != validation[k] for k in ("sha256", "message_sha256", "messages", "projects"))
            or any(v["missing"] or v["whitespace_only"] for v in validation["messages"].values())
            or validation["messages"]["commit_message"]["empty"]):
        raise ValueError("Incomplete audit or changed dataset, messages or fingerprints")

    pilot = load_sample(verify_sources=False)
    if pilot.validation["sha256"] != PILOT_SHA:
        raise ValueError("Changed Phase 1 sample")
    history_path = config.phase1_dir / "experiment_config.json"
    history = read_json(history_path) if history_path.exists() else None
    if history and history["sample_sha256"] != PILOT_SHA:
        raise ValueError("Historical embeddings refer to a different pilot")
    keys_path = config.phase1_dir / "embeddings/sample_keys.parquet"
    if keys_path.exists() and not pq.read_table(keys_path).equals(pilot.keys):
        raise ValueError("Phase 1 key or label mismatch")
    positions = resolve_pilot(dataset, pilot)
    source = dataset.rows
    blank = set(source.index[source["empty"]])
    columns = [*source.columns, "tokenizer", "limit", "tokens", "framing_tokens", "content_tokens",
               "usable_content_tokens", "minimum_chunks", "exceeds_limit"]
    tables = pd.read_parquet(root / "reports/token_lengths.parquet", columns=columns)
    empty = pd.read_parquet(root / "reports/empty_message_identities.parquet", columns=columns)
    expected = len(TOKENIZERS) * len(source)
    if len(tables) != expected or summary["records"] != expected or len(empty) != len(blank) * len(TOKENIZERS):
        raise ValueError("Incomplete or extraneous audit records")
    frames, overflow, routing = {}, {}, {}
    for name in TOKENIZERS:
        frame = tables.loc[tables.tokenizer == name].reset_index(drop=True)
        identities = empty.loc[empty.tokenizer == name].reset_index(drop=True)
        overflow[name] = check_frame(frame, source, identities, audit["pipelines"][name], REFERENCE[name])
        frames[name] = frame
    long = set.union(*overflow.values())
    if not overflow["commitbart"] <= overflow["gtr_t5"] <= overflow["mpnet"]:
        raise ValueError("Changed nesting of overflow identities")
    selected = sorted(long | blank | set(positions))
    if (len(long), len(blank), len(positions), len(selected)) != (158, 72, 150, 380):
        raise ValueError("Unexpected or overlapping target groups")
    measurements = {}
    for name, frame in frames.items():
        rows = frame.iloc[selected].reset_index(drop=True)
        measurements[name] = rows
        count = int(rows.exceeds_limit.sum())
        identifiers = [key for key in ENCODERS if key == name or key.startswith(name + "_")]
        if audit["pipelines"][name]["configurations"] != identifiers:
            raise ValueError(f"Changed configuration mapping for {name}")
        for identifier in identifiers:
            routing[identifier] = dict(standard=len(rows) - count - len(blank), chunked=count, zero=len(blank))
        if rows.tokens.max() != frame.tokens.max():
            raise ValueError(f"Validation set does not cover the actual maximum for {name}")
    totals = {k: sum(r[k] for r in routing.values()) for k in ("standard", "chunked", "zero")}
    if set(routing) != set(ENCODERS) or tuple(totals.values()) != (1278, 262, 360):
        raise ValueError("Unexpected configuration routing totals")
    validation.update(audit_run=audit["run_id"], pilot_sha256=PILOT_SHA, target_rows=len(selected),
                      overflow_union=len(long), empty_rows=len(blank), pilot_rows=len(positions),
                      routing=routing, totals=totals, theoretical_chunks={
                          k: int(f.loc[f.exceeds_limit, "minimum_chunks"].sum()) for k, f in frames.items()})
    keys = pa.Table.from_pandas(source.iloc[selected][INDEX], preserve_index=False)
    sample = Sample(keys, tuple(dataset.texts[i] for i in selected), validation)
    return Target(sample, pilot, np.searchsorted(selected, positions), measurements, audit["pipelines"], history)
