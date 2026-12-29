"""Synthetic end-to-end orchestration, isolation and CLI checks."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiment.commit_message_encoding import run
from experiment.commit_message_encoding.config import Config
from experiment.commit_message_encoding.phase1 import dataset, runner


@pytest.fixture
def sample(monkeypatch):
    sample = dataset.validate_sample(pa.table({
        "project": ["x", "x"], "commit_id": ["1", "2"], "buggy": [True, False],
        "commit_message": ["Fix", "Change"], "commit_message_clean": ["Fix", "Change"],
    }), projects=1, per_project=2)
    sample.validation["sha256"] = "synthetic"
    monkeypatch.setattr(runner, "load_sample", lambda: sample)
    return sample


@pytest.fixture
def mocked_models(monkeypatch, sample):
    events = []

    class MockEncoder:
        def __init__(self, spec, device):
            self.spec = spec
            self.device = device
            self.tokenizer = type("Tokenizer", (), {"all_special_ids": [0]})()
            self.marker_id = None

        def load(self):
            events.append(("load", self.spec.family))
            if self.spec.family == "gtr_t5":
                raise RuntimeError("synthetic load failure")

        def activate(self, spec):
            self.spec = spec
            events.append(("activate", spec.identifier))

        def metadata(self):
            return {"adapter": self.spec.adapter, "dimension": self.spec.dimension}

        def close(self):
            events.append(("close", self.spec.family))

        def token_ids(self, text, truncate=False):
            ids = [0] + [1] * len(text.split())
            return ids[:self.spec.limit] if truncate else ids

        def encode(self, texts, batch_size):
            if self.spec.family == "commitbart" and batch_size == 2:
                raise MemoryError("synthetic resource limit")
            if len(texts) == len(sample.texts):
                assert tuple(texts) == sample.texts
            matrix = np.zeros((len(texts), self.spec.dimension), dtype=np.float32)
            matrix[:, 0] = 1
            return matrix

    monkeypatch.setattr(runner, "Encoder", MockEncoder)
    return events


def test_runner_partial_results_and_shared_load(tmp_path, mocked_models, sample):
    config = Config(device="cpu", output_dir=tmp_path, batch_sizes=(1, 2), repeats=2,
                    investigations=("tokenizer", "empty_messages", "benchmark", "embedding_validation"))
    assert runner.run(config) == 1
    assert mocked_models == [
        ("load", "mpnet"), ("activate", "mpnet"), ("close", "mpnet"),
        ("load", "jina"), ("activate", "jina_classification"), ("activate", "jina_text_matching"),
        ("close", "jina"), ("load", "gtr_t5"), ("close", "gtr_t5"),
        ("load", "commitbart"), ("activate", "commitbart"), ("close", "commitbart"),
    ]
    path, = tmp_path.iterdir()
    comparison = json.loads((path / "encoder_comparison.json").read_text())
    assert [row["status"] for row in comparison] == ["passed", "passed", "passed", "failed", "failed"]
    assert comparison[1]["shared_load"] and comparison[1]["load_seconds"] == comparison[2]["load_seconds"]
    assert comparison[-1]["saved_batch_size"] == 1
    assert comparison[-1]["feasibility"] == "conditionally feasible"
    assert pq.read_table(path / "embeddings/sample_keys.parquet").equals(sample.keys)
    assert np.load(path / "embeddings/mpnet.npy").shape == (2, 768)
    assert np.load(path / "embeddings/jina_text_matching.npy").shape == (2, 1024)
    assert not (path / "embeddings/gtr_t5.npy").exists()
    assert pq.read_table(path / "reports/token_lengths.parquet").num_rows == 8
    for table in ("memory_results", "embedding_validation", "performance_results",
                  "reproducibility_results", "tokenizer_statistics", "empty_message_results"):
        assert (path / "reports" / f"{table}.csv").is_file()
    assert "synthetic resource limit" in (path / "reports/performance_results.csv").read_text()
    assert "synthetic load failure" in (path / "reports/performance_results.csv").read_text()
    assert "Estimated full seconds" in (path / "experiment_report.md").read_text()
    metadata = json.loads((path / "experiment_config.json").read_text())
    assert metadata["models"]["jina_text_matching"]["adapter"] == "text_matching"
    assert metadata["settings"]["device"] == "cpu"

    previous = (path / "encoder_comparison.json").read_bytes()
    assert runner.run(Config(device="cpu", output_dir=tmp_path, encoders=("mpnet",),
                             investigations=("tokenizer",))) == 0
    assert len(list(tmp_path.iterdir())) == 2
    assert (path / "encoder_comparison.json").read_bytes() == previous


def test_complete_configuration(tmp_path, mocked_models, monkeypatch):
    monkeypatch.setattr(runner.long_message_audit, "snapshot", lambda device: {"available": 10**10})
    config = Config(device="cpu", output_dir=tmp_path, encoders=("mpnet",), repeats=2)
    assert runner.run(config) == 0
    path, = tmp_path.iterdir()
    result, = json.loads((path / "encoder_comparison.json").read_text())
    assert result["feasibility"] == "feasible"
    assert result["dimension"] == 768
    assert result["common_batch_size"] == 4
    assert result["sampled_peak_encoding_rss_bytes"] > 0
    assert (path / "reports/long_message_results.csv").is_file()
    assert (path / "dataset_validation.json").is_file()


def test_nonrepeatable_pass_is_rejected(tmp_path, mocked_models, monkeypatch):
    original = runner.Encoder.encode
    calls = 0

    def unstable(self, texts, size):
        nonlocal calls
        calls += 1
        return np.roll(original(self, texts, size), calls, axis=1)

    monkeypatch.setattr(runner.Encoder, "encode", unstable)
    config = Config(device="cpu", output_dir=tmp_path, encoders=("mpnet",),
                    investigations=("benchmark",), warmups=0, repeats=2)
    assert runner.run(config) == 1
    path, = tmp_path.iterdir()
    assert not (path / "embeddings/mpnet.npy").exists()
    assert "failed" in (path / "reports/reproducibility_results.csv").read_text()


@pytest.mark.parametrize("kwargs", [
    {"warmups": -1}, {"repeats": 0}, {"batch_sizes": (1, 1)}, {"batch_sizes": (0,)},
    {"memory_interval": float("nan")}, {"device": "auto"}, {"encoders": ()},
    {"investigations": ("embedding_validation",)}, {"encoders": ("mpnet", "mpnet")},
])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)


@pytest.mark.parametrize("args", [
    ["--encoder", "unknown"], ["--batch-sizes", "0"], ["--device", "auto"],
    ["--investigation", "embedding_validation"], ["--repeats", "-1"],
])
def test_invalid_cli(args):
    with pytest.raises(SystemExit) as error:
        run.main(args + ["--dry-run"])
    assert error.value.code == 2


def test_dry_run(tmp_path, sample, monkeypatch, capsys):
    def dry_load(*, verify_sources):
        assert verify_sources is False
        return sample

    monkeypatch.setattr(dataset, "load_sample", dry_load)
    monkeypatch.setattr(runner, "run", pytest.fail)
    assert run.main(["--dry-run", "--output-dir", str(tmp_path), "--encoder", "mpnet",
                     "--investigation", "tokenizer", "--batch-sizes", "2", "4"]) == 0
    assert "Dry run passed" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())
