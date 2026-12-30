"""Compare full-data measurements with immutable Phase 1 sample artifacts by key."""

import json

import pandas as pd

from ...config import PER_PROJECT, PROJECTS
from ...phase1.dataset import KEYS

HISTORICAL_MAXIMA = {"mpnet": 270, "jina": 291, "gtr_t5": 293, "commitbart": 241}


def compare_reference(frame, metadata, directory, expected_rows=PROJECTS * PER_PROJECT):
    paths = {
        "lengths": directory / "reports/token_lengths.parquet",
        "keys": directory / "embeddings/sample_keys.parquet",
        "config": directory / "experiment_config.json",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    result = {"status": "skipped", "missing_files": missing, "checks": {}, "discrepancies": []}
    if not paths["lengths"].is_file():
        result["reason"] = "Phase 1 token lengths unavailable"
        return result

    reference = pd.read_parquet(paths["lengths"])
    keys = pd.read_parquet(paths["keys"]) if paths["keys"].is_file() else None
    models = json.loads(paths["config"].read_text())["models"] if paths["config"].is_file() else {}
    family = frame.tokenizer.iloc[0]
    discrepancies = result["discrepancies"]
    for name in metadata["configurations"]:
        pilot = reference.loc[reference.encoder == name].sort_values("row")
        check = result["checks"][name] = {"rows": len(pilot), "status": "passed"}
        if (len(pilot) != expected_rows or pilot.duplicated(KEYS).any()
                or pilot["row"].tolist() != list(range(expected_rows))):
            discrepancies.append(f"{name} has missing, duplicated or misindexed Phase 1 rows")
            check["status"] = "failed"
            continue
        if keys is not None:
            if keys[["row", *KEYS]].to_dict("records") != pilot[["row", *KEYS]].to_dict("records"):
                discrepancies.append(f"{name} pilot keys differ from sample_keys.parquet")
                check["status"] = "failed"
                continue
        current = pilot.merge(frame, on=KEYS, how="left", validate="one_to_one", suffixes=("_pilot", ""))
        mismatch = current.source_row.isna()
        for field in ("tokens", "limit", "exceeds_limit"):
            mismatch |= current[field].ne(current[f"{field}_pilot"]).fillna(True)
        if keys is not None:
            mismatch |= current.buggy.ne(keys.buggy.to_numpy()).fillna(True)
        fields = [*KEYS, "row", "source_row", "tokens_pilot", "tokens", "limit_pilot", "limit",
                  "exceeds_limit_pilot", "exceeds_limit"]
        bad = current.loc[mismatch, fields]
        check["mismatched_rows"] = json.loads(bad.to_json(orient="records"))
        if len(bad):
            discrepancies.append(f"{name} differs on {len(bad)} sample rows")
        check["sample_max"] = int(pilot.tokens.max())
        check["historical_max"] = HISTORICAL_MAXIMA[family]
        if check["sample_max"] != check["historical_max"]:
            discrepancies.append(f"{name} reference maximum differs from the documented Phase 1 run")
        if paths["config"].is_file():
            previous = models.get(name, {})
            for key in ("model_id", "tokenizer_type", "tokenizer", "formatting", "limit", "default_prompt"):
                current_key = {"tokenizer_type": "tokenizer_class", "tokenizer": "tokenizer_name"}.get(key, key)
                if previous.get(key) != metadata.get(current_key):
                    discrepancies.append(f"{name} differs in {key}")
            revision = previous.get("tokenizer_revision")
            if revision and revision != metadata["revision"]:
                discrepancies.append(f"{name} tokenizer revision differs from Phase 1")
        if any(item.startswith(name + " ") for item in discrepancies):
            check["status"] = "failed"
    result["status"] = "failed" if discrepancies else "partial" if missing else "passed"
    return result
