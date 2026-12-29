"""Lightweight encoder interface and diagnostic checks, with no model loading."""

from types import SimpleNamespace
import warnings

import numpy as np
import pyarrow as pa
import pytest

from experiment.commit_message_encoding.config import Config
from experiment.commit_message_encoding.phase1 import (
    empty_message_audit, encoder_registry, long_message_audit, memory_monitor, tokenizer_audit,
)
from experiment.commit_message_encoding.phase1.dataset import validate_sample
from experiment.commit_message_encoding.phase1.embedding_validation import compare, validate
from experiment.commit_message_encoding.phase1.encoder_registry import Encoder, REGISTRY, tokenizer_revision
from experiment.commit_message_encoding.phase1.performance_benchmark import summarize


@pytest.fixture
def sample():
    return validate_sample(pa.table({
        "project": ["a", "a"], "commit_id": ["1", "2"], "buggy": [1, 0],
        "commit_message": ["fix", "x"], "commit_message_clean": ["fix", ""],
    }), projects=1, per_project=2)


class Tokenizer:
    all_special_ids = [0, 1]

    def convert_tokens_to_ids(self, token):
        assert token == "[MSG]"
        return 2

    def __call__(self, text, *, truncation, max_length, padding):
        # Two tokens per word, plus the marker and boundary tokens.
        assert text.startswith("[MSG] ")
        tokens = [2] + [3, 4] * len(text.split()[1:])
        if truncation:
            tokens = tokens[:max_length - 2]
        return {"input_ids": [0, *tokens, 1]}


@pytest.fixture
def encoder(monkeypatch):
    from experiment.commit_message_encoding.models import commitbart

    monkeypatch.setattr(commitbart, "EXPECTED_DIMENSION", 2)
    monkeypatch.setattr(commitbart, "EXPECTED_MAX_SEQUENCE_LENGTH", 15)
    encoder = Encoder(REGISTRY["commitbart"], "cpu")
    encoder.tokenizer = Tokenizer()

    def encode(model, tokenizer, texts, batch_size, max_length):
        assert max_length == 15 and batch_size == 1
        return np.array([[1, 0] if text.strip() else [0, 0] for text in texts], dtype=np.float32)

    monkeypatch.setattr(commitbart, "encode_texts", encode)
    return encoder


def test_registry():
    assert [(spec.dimension, spec.limit) for spec in REGISTRY.values()] == [
        (768, 384), (1024, 8192), (1024, 8192), (768, 512), (768, 1024),
    ]
    for spec in REGISTRY.values():
        if spec.family == "jina":
            assert spec.adapter in spec.module.TASKS


def test_tokenizer_revision_from_snapshot():
    revision = "a" * 40
    tokenizer = SimpleNamespace(init_kwargs={"vocab_file": f"/cache/snapshots/{revision}/vocab.txt"})
    assert tokenizer_revision(tokenizer) == revision
    tokenizer.init_kwargs["tokenizer_file"] = f"/cache/snapshots/{'b' * 40}/tokenizer.json"
    assert tokenizer_revision(tokenizer) is None


@pytest.mark.parametrize("name", ["jina_classification", "jina_text_matching"])
def test_jina_dispatch(name, monkeypatch):
    spec = REGISTRY[name]
    encoder = Encoder(spec, "cpu")
    activated = []
    encoder.model = SimpleNamespace(set_adapter=activated.append)
    encoder.tokenizer = object()

    def encode(model, tokenizer, texts, task, batch_size, max_length):
        assert tokenizer is encoder.tokenizer
        assert task == spec.adapter and max_length == spec.limit
        assert batch_size == 2
        return texts

    monkeypatch.setattr(spec.module, "encode_texts", encode)
    encoder.activate(spec)
    assert activated == [spec.adapter]
    assert encoder.encode(("fix", "update"), 2) == ["fix", "update"]


@pytest.mark.parametrize("name", ["mpnet", "gtr_t5"])
def test_sentence_transformer_interface(name, monkeypatch):
    encoder = Encoder(REGISTRY[name], "cpu")

    def preprocess(texts, prompt, processing_kwargs):
        assert texts == [" fix "] and prompt == "prefix"
        assert processing_kwargs["text"] == {"truncation": False, "max_length": None}
        return {"input_ids": np.array([[0, 3, 1]])}

    encoder.model = SimpleNamespace(preprocess=preprocess, prompts={"default": "prefix"},
                                    default_prompt_name="default")
    assert encoder.token_ids(" fix ") == [0, 3, 1]
    monkeypatch.setattr(encoder.spec.module, "encode_texts", lambda model, texts, batch_size: texts)
    assert encoder.encode((" fix ",), 1) == [" fix "]


def test_truncation_statistics(encoder):
    rows = [tokenizer_audit.measure(encoder, "fix " * n) for n in (0, 6, 8)]
    assert [r["tokens"] for r in rows] == [3, 15, 19]
    assert rows[0]["non_special_tokens"] == 0
    assert rows[1]["exceeds_limit"] is False
    assert rows[2]["estimated_lost_tokens"] == 4
    stats = tokenizer_audit.statistics(rows)
    assert stats["median"] == 15 and stats["p75"] == 17
    assert stats["percentage_exceeding"] == pytest.approx(100 / 3)
    assert stats["estimated_lost_fraction"] == pytest.approx(4 / 37)


def test_empty_audit(encoder, sample):
    rows = list(empty_message_audit.audit(encoder, sample, Config()))
    assert len(rows) == 7
    assert all(row["status"] == "passed" for row in rows)
    assert rows[0]["zero_vector"] and rows[0]["encoded_tokens"] == 3
    assert rows[-1]["commit_id"] == "2"
    assert not rows[-2]["zero_vector"]


def test_ordinary_zero_is_a_failure(encoder, monkeypatch):
    monkeypatch.setattr(encoder, "encode", lambda *args, **kwargs: np.zeros((1, 2), dtype=np.float32))
    result = empty_message_audit.probe(encoder, "Fix parser", 1e-5)
    assert result["encoded"] and result["unexpected_zero"] and result["status"] == "failed"


def test_diagnostic_errors_and_warnings(encoder, monkeypatch):
    def fail(*args, **kwargs):
        warnings.warn("resource warning")
        raise RuntimeError("out of memory")

    monkeypatch.setattr(encoder, "encode", fail)
    result = empty_message_audit.probe(encoder, "", 1e-5)
    assert not result["encoded"] and result["status"] == "failed"
    assert "out of memory" in result["error"] and "resource warning" in result["warnings"]


def test_long_audit(encoder, sample, monkeypatch):
    # This tokenizer can reach odd token counts only.
    monkeypatch.setattr(long_message_audit, "snapshot", lambda device: {"available": 10**10})
    rows = list(long_message_audit.audit(encoder, sample, Config()))
    assert rows[0]["tokens"] == 7
    assert rows[1]["status"] == "failed"
    assert rows[2]["encoded_tokens"] == 15
    assert rows[3]["tokens"] == 47 and rows[3]["truncated"]
    assert rows[3]["encoded_tokens"] == 15
    assert rows[4]["commit_id"] == "1"
    limited = list(long_message_audit.audit(encoder, sample, Config(max_probe_tokens=15)))
    assert limited[3]["status"] == "skipped"
    monkeypatch.setattr(long_message_audit, "snapshot", lambda device: {"available": None})
    assert all(row["status"] == "skipped" for row in long_message_audit.audit(encoder, sample, Config()))


def test_embedding_alignment_and_empty_zeros(sample):
    matrix = np.array([[1, 0], [0, 0]], dtype=np.float32)
    result = validate(matrix, sample, sample.keys, 2, 1e-5)
    assert result["status"] == "passed" and result["empty_zero_vectors"] == 1
    assert validate(matrix[::-1], sample, sample.keys, 2, 1e-5)["unexpected_zero_vectors"] == 1
    for keys in (sample.keys.take([1, 0]), sample.keys.set_column(3, "buggy", [[0, 1]])):
        result = validate(matrix, sample, keys, 2, 1e-5)
        assert not result["aligned"] and result["status"] == "failed"


@pytest.mark.parametrize("matrix", [
    np.ones((2, 2), dtype=np.float32), np.eye(2, dtype=np.float64), np.eye(3, dtype=np.float32),
    np.array([[np.nan, np.inf], [0, 0]], dtype=np.float32), np.zeros((2, 2), dtype=np.float32),
])
def test_invalid_embeddings(sample, matrix):
    result = validate(matrix, sample, sample.keys, 2, 1e-5)
    assert result["status"] == "failed"
    assert result["nan_count"] == np.isnan(matrix).sum()
    assert result["infinity_count"] == np.isinf(matrix).sum()


def test_repeatability():
    first = np.array([[1, 0], [0, 0]], dtype=np.float32)
    second = first.copy()
    second[0, 1] = 1e-6
    result = compare(first, second, 1e-4, 1e-3)
    assert result["status"] == "passed" and result["cosine_rows"] == 1
    assert result["mean_cosine"] == pytest.approx(1)
    assert result["max_abs_diff"] == pytest.approx(1e-6)
    assert compare(first, second[::-1], 1e-4, 1e-3)["status"] == "failed"


def test_benchmark_calculations():
    results = summarize([2, 4], 150, 768)
    assert results["mean_seconds"] == 3 and results["std_seconds"] == 1
    assert results["commits_per_second"] == 50
    assert results["estimated_full_seconds"] == 106674 / 50
    assert results["estimated_full_float32_bytes"] == 106674 * 768 * 4


def test_monitor_stops_on_error(monkeypatch):
    monkeypatch.setattr(memory_monitor, "snapshot", lambda device: {"rss": 100, "mps_current": None})
    monitor = memory_monitor.MemoryMonitor("cpu", 0.001)
    with pytest.raises(RuntimeError), monitor:
        raise RuntimeError("failure")
    assert not monitor.thread.is_alive()
    result = monitor.results()
    assert result["samples"] >= 2 and result["sampled_peak_rss_bytes"] == 100
    assert result["mps_current_delta_bytes"] is None


@pytest.mark.parametrize("device", ["mps", "cuda"])
def test_device_synchronization_and_cleanup(device, monkeypatch):
    events = []
    backend = getattr(encoder_registry.torch, device)
    monkeypatch.setattr(backend, "synchronize", lambda: events.append("sync"))
    monkeypatch.setattr(backend, "empty_cache", lambda: events.append("clear"))
    encoder = Encoder(REGISTRY["mpnet"], device)
    encoder.model = encoder.tokenizer = object()
    encoder_registry.synchronize(device)
    encoder.close()
    assert encoder.model is encoder.tokenizer is None
    assert events == ["sync", "sync", "clear"]


def test_unavailable_mps_counters(monkeypatch):
    monkeypatch.setattr(memory_monitor.torch.mps, "current_allocated_memory", lambda: 40)

    def unavailable():
        raise RuntimeError("unsupported")

    monkeypatch.setattr(memory_monitor.torch.mps, "driver_allocated_memory", unavailable)
    snapshot = memory_monitor.snapshot("mps")
    assert snapshot["mps_current"] == 40 and snapshot["mps_driver"] is None
