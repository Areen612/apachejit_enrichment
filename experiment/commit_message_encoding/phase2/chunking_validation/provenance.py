"""Record locally evidenced declarations and the explicitly requested snapshots."""

from pathlib import Path
import re

from huggingface_hub import try_to_load_from_cache

from ...config import ENCODERS
from .dataset import read_json


def declaration(model_id, revision, prefix=""):
    name = prefix + "README.md"
    path = try_to_load_from_cache(model_id, name, revision=revision)
    if isinstance(path, str):
        text = Path(path).read_text(encoding="utf-8")
        if text.startswith("---\n"):
            header = text.split("---", 2)[1]
            match = re.search(r"^license:[ \t]*([^\n]+)", header, re.MULTILINE)
            if match:
                return {"declaration": match[1].strip(), "source": f"{model_id}@{revision}/{name}"}
    return None


def cached_evidence(family, pipeline):
    """Inspect cache entries only. Their presence does not prove historical use."""
    model_id, revision = pipeline["model_id"], pipeline["revision"]
    names = ["config.json", "tokenizer_config.json", "model.safetensors", "pytorch_model.bin"]
    if family == "gtr_t5":
        names.append("2_Dense/model.safetensors")
    if family == "jina":
        names.extend(f"{task}/{file}" for task in ("classification", "text_matching")
                     for file in ("adapter_config.json", "adapter_model.safetensors"))
    present = [name for name in names if isinstance(
        try_to_load_from_cache(model_id, name, revision=revision), str)]
    return dict(repository=model_id, requested_revision=revision, cached_files=present,
                historical_weight_revision="unverified", license=declaration(model_id, revision))


def model_metadata(encoder, pipeline):
    spec = encoder.spec
    info = encoder.metadata()
    revision = pipeline.revision
    if (not revision or encoder.revision != revision or info["model_revision"] not in (revision, None)
            or info["tokenizer_revision"] not in (revision, None)
            or info["tokenizer"] != spec.model_id or info["tokenizer_type"] != type(pipeline.tokenizer).__name__
            or info.get("default_prompt") is not None):
        raise ValueError("Loaded configuration conflicts with requested snapshot or preprocessing")
    info.update(identifier=spec.identifier, reported_model_revision=info["model_revision"],
                reported_tokenizer_revision=info["tokenizer_revision"], model_revision=revision,
                tokenizer_revision=revision, revision_source="explicit cache-only loader pin",
                license=declaration(spec.model_id, revision))
    if spec.adapter:
        info.update(adapter_revision=revision,
                    adapter_license=declaration(spec.model_id, revision, spec.adapter + "/"))
    return info


def assess(config, target):
    """Join prior stage evidence. Never infer approval from an automatic metric."""
    results, pending = {}, []
    metadata = {}
    for stage, path in zip(("compare", "validate", "benchmark"), config.evidence, strict=True):
        run = read_json(path / "validation_summary.json")
        if (run["stage"] != stage or run["status"] != "complete" or run["errors"]
                or run["source"] != target.sample.validation["sha256"]
                or run["audit"] != target.sample.validation["audit_run"]
                or run["hierarchy"] != (None if stage == "compare" else config.hierarchy)):
            raise ValueError(f"Incompatible or incomplete {stage} evidence in {path}")
        data = read_json(path / "reports/reproducibility_metadata.json")
        if data["tokenizers"] != target.pipelines:
            raise ValueError(f"Missing or changed tokenizer metadata for {stage}")
        results[stage] = run["run_id"]
        metadata[stage] = data
        if stage == "compare":
            if any(set(run["completed"].get(k, [])) != {"default", "custom"} for k in target.pipelines):
                raise ValueError("Both hierarchies must have been compared for every family")
            continue
        for family in target.pipelines:
            reviewed = metadata["compare"]["partitions"][family][config.hierarchy]
            if not reviewed or data["partitions"][family][config.hierarchy] != reviewed:
                raise ValueError(f"{stage} partition differs from reviewed {family} comparison")
        for name in ENCODERS:
            check = run["completed"].get(name, {})
            model = data["models"].get(name, {})
            if not model.get("model_revision") or (name.startswith("jina") and not model.get("adapter_revision")):
                pending.append(f"{stage} {name} revision")
            if not model.get("license") or (name.startswith("jina") and not model.get("adapter_license")):
                pending.append(f"{stage} {name} license declarations")
            if stage == "validate":
                for field in ("embeddings", "direct", "historical"):
                    if check.get(field) != "passed":
                        pending.append(f"{name} {field} {check.get(field, 'unavailable')}")
            else:
                if not check.get("provisional_batch") or check.get("cross_batch") != "passed":
                    pending.append(f"{name} batch evidence")
                if check.get("stop"):
                    pending.append(f"{name} stopped escalation — {check['stop']}")
                results[name] = check.get("provisional_batch")
    if metadata["validate"]["models"] != metadata["benchmark"]["models"]:
        pending.append("model metadata differs between validation and benchmark")
    for key in ("git_commit", "processor", "platform", "lock_sha256", "packages", "python", "device"):
        values = [m["environment"].get(key) for stage, m in metadata.items()
                  if key != "device" or stage != "compare"]
        if not values[0] or any(v != values[0] for v in values[1:]):
            pending.append(f"unverified or changed {key}")
    if any(m["environment"].get("git_status") != "" for m in metadata.values()):
        pending.append("working-tree provenance")
    pending.append("researcher confirmation of hierarchy, safe batches and release criteria")
    return results, pending
