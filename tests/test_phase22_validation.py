"""Offline Phase 2.2 orchestration, provenance, guard and alignment checks."""

from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiment.commit_message_encoding import run
from experiment.commit_message_encoding.config import Config, ValidationConfig
from experiment.commit_message_encoding.phase1 import encoder_registry as registry
from experiment.commit_message_encoding.phase1.dataset import Sample
from experiment.commit_message_encoding.phase2.chunking_validation import (
    dataset, encoding_pipeline, production_readiness, provenance, regression, runner,
)
from experiment.commit_message_encoding.phase2.tokenizer_audit import tokenizer_registry


class TinyTokenizer:
    unk_token_id = 4

    def __call__(self, texts, *, add_special_tokens, truncation, **kwargs):
        assert not truncation
        if isinstance(texts, str):
            return {"input_ids": [1] + [3] * len(texts) + [2] if add_special_tokens else [3] * len(texts)}
        return {"input_ids": [[1] + [3] * len(s) + [2] for s in texts],
                "special_tokens_mask": [[1] + [0] * len(s) + [1] for s in texts]}


class FakeEncoder:
    calls = []

    def __init__(self, spec, device, *, revision):
        self.device = device
        self.spec = spec
        self.revision = revision

    def load(self):
        self.calls.append("load")

    def activate(self, spec):
        self.spec = spec

    def token_ids(self, text, truncate):
        assert not truncate
        return [1] + [3] * len(text) + [2]

    def metadata(self):
        return dict(model_revision=None, tokenizer_revision=None, tokenizer=self.spec.model_id,
                    tokenizer_type="TinyTokenizer", adapter=None, dimension=768)

    def encode(self, texts, size):
        assert all(texts)
        self.calls.append(tuple(texts))
        result = np.zeros((len(texts), 768), np.float32)
        result[np.arange(len(texts)), [ord(t[0]) for t in texts]] = 1
        return result

    def close(self):
        self.calls.append("close")


@pytest.fixture
def context(monkeypatch, tmp_path):
    spec = registry.REGISTRY["mpnet"]
    info = dict(revision="a" * 40, configurations=["mpnet"], model_id="mock/model")
    pipe = SimpleNamespace(tokenizer=TinyTokenizer(), spec=spec, overhead=2, marker_id=None,
                           revision=info["revision"], metadata=lambda: info)
    texts = ("hello", "", "x" * 390, "a", "test")
    keys = pa.table(dict(source_row=[1, 3, 7, 11, 15], project=["p"] * 5,
                         commit_id=list("abcde"), buggy=[1, 0, 1, 1, 0]))
    frame = keys.to_pandas()
    frame["empty"] = [not s for s in texts]
    frame["tokens"] = [len(s) + 2 for s in texts]
    frame["exceeds_limit"] = frame.tokens > 384
    frame["minimum_chunks"] = [1, 0, 2, 1, 1]
    sample = Sample(keys, texts, dict(sha256="data", audit_run="audit",
                                     routing={"mpnet": dict(standard=3, chunked=1, zero=1)}))
    pilot = Sample(keys.take([3, 0]), ("a", "hello"), {})
    target = dataset.Target(sample, pilot, np.array([3, 0]), {"mpnet": frame}, {"mpnet": info}, None)
    settings = Config(device="cpu", batch_sizes=(1, 2, 4), encoders=("mpnet",), warmups=1, repeats=2)
    config = ValidationConfig(output_dir=tmp_path, phase1_dir=tmp_path / "pilot", inference=settings)
    FakeEncoder.calls.clear()
    monkeypatch.setattr(registry, "Encoder", FakeEncoder)
    monkeypatch.setattr(tokenizer_registry, "load_pipeline", lambda specs, expected_revision: pipe)
    monkeypatch.setattr(provenance, "cached_evidence", lambda *args: {})
    monkeypatch.setattr(provenance, "declaration", lambda *args: None)
    monkeypatch.setattr(production_readiness, "snapshot",
                        lambda device: dict(available=8 * 1024**3, mps_driver=None, mps_recommended=None))
    monkeypatch.setattr(production_readiness, "timed_encode", fake_timed)
    return config, target


def fake_timed(encoder, texts, size, settings, report, stage, iteration):
    report.add("performance_results", dict(stage=stage, batch_size=size))
    report.add("memory_results", dict(sampled_min_available_bytes=8 * 1024**3,
                                      sampled_peak_mps_driver_bytes=None, mps_recommended_before_bytes=None))
    return encoder.encode(texts, size), 1 / size


def test_end_to_end_stages(context, tmp_path):
    config, target = context
    assert runner.run(config, target) == 0
    compare, = tmp_path.iterdir()
    assert not FakeEncoder.calls
    details = pd.read_parquet(compare / "reports/chunk_details.parquet")
    for choice in ("default", "custom"):
        assert "".join(details.loc[details.hierarchy == choice, "text"]) == "x" * 390
    selected = replace(config, hierarchy="custom", stage="validate")
    assert runner.run(selected, target) == 0
    validation, = set(tmp_path.iterdir()) - {compare}
    assert FakeEncoder.calls[-1] == "close"
    vectors = np.load(validation / "embeddings/mpnet.npy")
    assert vectors.shape == (5, 768) and vectors.dtype == np.float32
    assert not vectors[1].any()
    assert vectors[[3, 0], [97, 104]].tolist() == [1, 1]
    assert pq.read_table(validation / "reports/validation_keys.parquet").equals(target.sample.keys)
    results = pd.read_csv(validation / "reports/regression_validation.csv")
    assert list(results.status) == ["passed", "unavailable"]
    assert runner.run(replace(selected, stage="benchmark"), target) == 0
    bench, = set(tmp_path.iterdir()) - {compare, validation}
    batches = pd.read_csv(bench / "reports/batch_results.csv")
    assert list(batches.status) == ["passed", "passed", "skipped"]
    evidence = replace(selected, stage="readiness", evidence=(compare, validation, bench))
    outcomes, pending = provenance.assess(evidence, target)
    assert outcomes["mpnet"] == 2
    assert "mpnet historical unavailable" in pending
    with pytest.raises(ValueError, match="Incompatible"):
        provenance.assess(replace(evidence, hierarchy="default"), target)
    path = bench / "reports/reproducibility_metadata.json"
    meta = dataset.read_json(path)
    meta["partitions"]["mpnet"]["custom"] = "changed"
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="partition"):
        provenance.assess(evidence, target)


def test_reordered_and_wrong_zero(context):
    config, target = context
    vectors = np.eye(5, 768, dtype=np.float32)
    plans = [SimpleNamespace(route=r) for r in ("standard", "zero", "chunked", "standard", "standard")]

    def check(keys):
        return encoding_pipeline.validate_final(vectors, target.sample, keys, registry.REGISTRY["mpnet"], plans, config)

    keys = target.sample.keys
    assert check(keys)["status"] == "failed"
    vectors[1] = 0
    assert check(keys)["status"] == "passed"
    assert check(keys.take([1, 0, 2, 3, 4]))["status"] == "failed"
    vectors[4] = 0
    assert check(keys)["unexpected_zero_vectors"] == 1


def test_failed_guard_retains_reports(context, monkeypatch, tmp_path):
    config, target = context
    monkeypatch.setattr(production_readiness, "snapshot",
                        lambda device: dict(available=1, mps_driver=0, mps_recommended=None))
    assert runner.run(replace(config, stage="validate", hierarchy="default"), target) == 1
    folder, = tmp_path.iterdir()
    assert (folder / "reports/chunk_details.parquet").is_file()
    assert dataset.read_json(folder / "validation_summary.json")["status"] == "failed"
    assert FakeEncoder.calls == ["close"]


def test_regression_cannot_pass_on_unverified_revision(context):
    config, target = context
    folder = config.phase1_dir / "embeddings"
    folder.mkdir(parents=True)
    (config.phase1_dir / "experiment_config.json").write_text("{}")
    pq.write_table(target.pilot.keys, folder / "sample_keys.parquet")
    matrix = np.eye(2, 768, dtype=np.float32)
    np.save(folder / "mpnet.npy", matrix)
    info = dict(identifier="mpnet", dimension=768, adapter=None, model_revision=None)
    env = dict(packages={})
    target.history = dict(models={"mpnet": info}, settings={}, environment=env)
    result = regression.historical(target, matrix, info, config, env)
    assert result["exact"] and result["status"] == "incomparable"
    assert "model_revision" in result["reason"]
    assert regression.compare_pilot(matrix, matrix[::-1], config.inference)["status"] == "failed"


def test_data_consistency(context):
    _, target = context
    frame = target.measurements["mpnet"].copy()
    source = frame[dataset.INDEX + ["empty"]].copy()
    frame["limit"] = 384
    frame["content_tokens"] = frame.tokens - 2
    frame["framing_tokens"] = 2
    frame["missing"] = frame["whitespace_only"] = False
    empty = frame.loc[[1]].reset_index(drop=True)
    metadata = dict(limit=384, revision="rev", framing_tokens=2)
    reference = ("rev", 384, 2, 392, {2: 1})
    assert dataset.check_frame(frame, source, empty, metadata, reference) == {2}
    for broken in [frame.iloc[::-1], frame.assign(exceeds_limit=False), frame.assign(tokens=9)]:
        with pytest.raises(ValueError):
            dataset.check_frame(broken, source, empty, metadata, reference)
    with pytest.raises(ValueError, match="Empty identities"):
        dataset.check_frame(frame, source, empty.iloc[:0], metadata, reference)
    data = SimpleNamespace(rows=source, texts=target.sample.texts)
    assert dataset.resolve_pilot(data, target.pilot).tolist() == [3, 0]
    with pytest.raises(ValueError, match="messages"):
        dataset.resolve_pilot(data, replace(target.pilot, texts=("b", "hello")))


@pytest.mark.parametrize("args", [
    ["--stage", "validate"], ["--stage", "benchmark"], ["--batch-sizes", "1", "17"],
    ["--reserve-mib", "0"], ["--repeats", "20"], ["--hierarchy", "semantic"],
    ["--stage", "readiness", "--hierarchy", "default"],
])
def test_cli_rejects_invalid(args):
    with pytest.raises(SystemExit) as error:
        run.main(["--phase", "2.2", *args])
    assert error.value.code == 2


def test_dry_run(context, monkeypatch, tmp_path):
    _, target = context
    monkeypatch.setattr(runner, "load_target", lambda c: target)
    monkeypatch.setattr(runner, "run", lambda *a: pytest.fail("must not start"))
    assert run.main(["--phase", "2.2", "--dry-run", "--output-dir", str(tmp_path)]) == 0
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("family", ["mpnet", "gtr_t5", "commitbart", "jina"])
@pytest.mark.parametrize("revision", [None, "a" * 40])
def test_wrapper_pin_is_optional(monkeypatch, family, revision):
    spec = registry.REGISTRY["jina_classification" if family == "jina" else family]
    module = spec.module
    model = Mock()
    model.config.d_model = model.get_embedding_dimension.return_value = spec.dimension
    model.max_seq_length = spec.limit
    model.peft_config = {"classification": {}, "text_matching": {}}
    loader = Mock(return_value=model)
    options = dict(revision=revision, local_files_only=True) if revision else {}
    if family in ("mpnet", "gtr_t5"):
        monkeypatch.setattr(module, "SentenceTransformer", loader)
    else:
        monkeypatch.setattr(module, "AutoModel", SimpleNamespace(from_pretrained=loader))
        monkeypatch.setattr(module, "AutoTokenizer", Mock())
    module.load_model(device="cpu", revision=revision)
    for key in ("revision", "local_files_only"):
        assert loader.call_args.kwargs.get(key) == options.get(key)
        if family in ("commitbart", "jina"):
            assert module.AutoTokenizer.from_pretrained.call_args.kwargs.get(key) == options.get(key)
    if family == "jina":
        assert [call.kwargs["adapter_kwargs"] for call in model.load_adapter.call_args_list] == [
            dict(subfolder=task, **options) for task in module.TASKS]


def test_pin_cannot_resolve_to_different_tokenizer(monkeypatch, tmp_path):
    import transformers.utils

    def unexpected(model, file, **kwargs):
        assert kwargs == {"revision": "a" * 40, "local_files_only": True}
        return str(tmp_path / "snapshots" / ("b" * 40) / file)

    monkeypatch.setattr(transformers.utils, "cached_file", unexpected)
    with pytest.raises(ValueError, match="snapshot"):
        tokenizer_registry.load_pipeline([registry.REGISTRY["mpnet"]], expected_revision="a" * 40)


def test_cached_license_only(monkeypatch, tmp_path):
    card = tmp_path / "README.md"
    card.write_text("---\nlicense: example-license\n---\n")
    monkeypatch.setattr(provenance, "try_to_load_from_cache", lambda *a, **k: str(card))
    assert provenance.declaration("test/model", "abc", "adapter/") == {
        "declaration": "example-license", "source": "test/model@abc/adapter/README.md"}
    card.write_text("No front matter")
    assert provenance.declaration("test/model", "abc") is None


def test_no_larger_batch_after_failure(context, monkeypatch, tmp_path):
    config, target = context

    def fail_second(encoder, texts, size, *args):
        if size == 2:
            raise RuntimeError("simulated allocation failure")
        return fake_timed(encoder, texts, size, *args)

    monkeypatch.setattr(production_readiness, "timed_encode", fail_second)
    assert runner.run(replace(config, stage="benchmark", hierarchy="custom"), target) == 0
    folder, = tmp_path.iterdir()
    batches = pd.read_csv(folder / "reports/batch_results.csv")
    assert list(batches.status) == ["passed", "failed", "skipped"]
    outcome = dataset.read_json(folder / "validation_summary.json")["completed"]["mpnet"]
    assert outcome["provisional_batch"] == 1 and outcome["cross_batch"] == "unavailable"
