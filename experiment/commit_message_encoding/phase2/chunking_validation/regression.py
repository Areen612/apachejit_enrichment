"""Keep direct same-session regression separate from historical comparability."""

import numpy as np

from ...phase1.embedding_validation import compare, validate
from .production_readiness import measured


def compare_pilot(reference, current, settings):
    result = compare(reference, current, settings.repeat_atol, settings.repeat_rtol)
    result["exact"] = bool(np.array_equal(reference, current))
    return result


def historical(target, current, metadata, config, environment):
    name = metadata["identifier"]
    folder = config.phase1_dir / "embeddings"
    path = folder / f"{name}.npy"
    history = target.history
    missing = [str(p) for p in (path, folder / "sample_keys.parquet",
                                 config.phase1_dir / "experiment_config.json") if not p.is_file()]
    if missing or not history or name not in history.get("models", {}):
        return dict(status="unavailable", reason=f"Missing Phase 1 artifacts or model metadata {missing}")
    saved = np.load(path, allow_pickle=False)
    validation = validate(saved, target.pilot, target.pilot.keys, metadata["dimension"], config.inference.norm_atol)
    if validation["status"] != "passed":
        return dict(status="failed", reason=f"Invalid saved matrix {validation}")
    old = history["models"][name]
    settings = history["settings"]
    reasons = []
    fields = ["model_id", "model_revision", "tokenizer", "tokenizer_revision", "tokenizer_type",
              "parameters_by_dtype", "dimension", "limit", "pooling", "formatting", "output"]
    if metadata["adapter"]:
        fields.extend(["adapter", "adapter_revision"])
    for field in fields:
        if old.get(field) is None or old[field] != metadata.get(field):
            reasons.append(field)
    if old.get("adapter") != metadata["adapter"]:
        reasons.append("adapter selection")
    for key in ("processor", "platform", "machine"):
        if not environment.get(key) or history["environment"].get(key) != environment[key]:
            reasons.append(key)
    for key in ("torch", "transformers", "sentence-transformers", "peft", "tokenizers", "numpy"):
        if history["environment"]["packages"].get(key) != environment["packages"].get(key):
            reasons.append(key)
    if settings.get("device") != config.inference.device or settings.get("batch_sizes") != [config.validation_batch]:
        reasons.append("device or batch")
    result = compare_pilot(saved, current, config.inference)
    if reasons:
        result.update(status="incomparable", reason="Changed or unverified " + ", ".join(reasons))
    return result


def regression(encoder, target, plans, matrix, metadata, config, report):
    positions = target.pilot_indices
    if any(plans[i].route != "standard" for i in positions):
        raise ValueError("Pilot must use the standard path")
    direct, _ = measured(encoder, target.pilot.texts, [plans[i].tokens for i in positions],
                         config.validation_batch, config.inference, report, "direct_pilot", 1)
    current = matrix[positions]
    live = compare_pilot(direct, current, config.inference)
    report.add("regression_validation", dict(reference="direct", **live))
    previous = historical(target, current, metadata, config, report.environment)
    report.add("regression_validation", dict(reference="phase1", **previous))
    if "failed" in (live["status"], previous["status"]):
        raise ValueError("Ordinary-message regression failed")
    return {"direct": live["status"], "historical": previous["status"]}
