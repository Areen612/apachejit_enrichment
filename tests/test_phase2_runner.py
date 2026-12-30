"""End-to-end synthetic audit and Phase 1 consistency checks."""

import json
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiment.commit_message_encoding import run
from experiment.commit_message_encoding.config import AuditConfig
from experiment.commit_message_encoding.phase2.tokenizer_audit import (
    consistency, dataset, runner, tokenizer_registry,
)


class Tokenizer:
    all_special_ids = [0, 1]
    unk_token_id = 1
    is_fast = True
    model_max_length = 8194
    truncation_side = "right"

    def __init__(self, model_id):
        self.name_or_path = model_id
        self.texts = []

    def num_special_tokens_to_add(self, pair):
        return 1

    def __call__(self, texts, **kwargs):
        self.texts.extend(texts)
        rows = [[2 if word == "[MSG]" else 3 for word in text.split()] + [0] for text in texts]
        return {"input_ids": rows, "special_tokens_mask": [[0] * (len(row) - 1) + [1] for row in rows]}


@pytest.fixture
def forbid_models(monkeypatch):
    from experiment.commit_message_encoding.models import commitbart, gtr_t5, jina, mpnet
    from transformers import AutoModel
    from sentence_transformers import SentenceTransformer

    def forbidden(*args, **kwargs):
        pytest.fail("Neural model loading or embedding generation invoked")

    monkeypatch.setattr(AutoModel, "from_pretrained", forbidden)
    monkeypatch.setattr(SentenceTransformer, "__init__", forbidden)
    for module in (commitbart, gtr_t5, jina, mpnet):
        monkeypatch.setattr(module, "load_model", forbidden)
        monkeypatch.setattr(module, "encode_texts", forbidden)


@pytest.fixture
def audit(tmp_path, monkeypatch, forbid_models):
    path = tmp_path / "source.parquet"
    pq.write_table(pa.table({
        "project": ["y", "x", "y", "x"], "commit_id": ["b", "b", "a", "a"], "buggy": [1, 0, 1, 0],
        "commit_message": ["original"] * 4, "commit_message_clean": ["one two", "", "one two", "one"],
    }), path)
    data = dataset.load_dataset(path, expected_rows=4, projects=2)
    monkeypatch.setattr(dataset, "load_dataset", lambda path: data)
    loaded = {}

    def load(specs):
        spec = specs[0]
        tokenizer = loaded[spec.family] = Tokenizer(spec.model_id)
        marker = 2 if spec.family == "commitbart" else None
        return tokenizer_registry.Pipeline(spec, tuple(s.identifier for s in specs), tokenizer, None, marker)

    monkeypatch.setattr(tokenizer_registry, "load_pipeline", load)
    config = AuditConfig(dataset=path, output_dir=tmp_path / "outputs", phase1_dir=tmp_path / "missing",
                         batch_size=2, longest=2)
    return config, loaded


def test_complete_run_and_isolation(audit):
    config, loaded = audit
    assert runner.run(config) == 0
    path, = config.output_dir.iterdir()
    reports = path / "reports"
    summary = json.loads((path / "audit_summary.json").read_text())
    assert summary["status"] == "complete" and summary["records"] == summary["expected_records"] == 16
    assert len(loaded) == 4 and len(loaded["jina"].texts) == 4
    assert loaded["commitbart"].texts[1] == "[MSG] "
    metadata = json.loads((path / "experiment_config.json").read_text())
    assert metadata["pipelines"]["jina"]["configurations"] == ["jina_classification", "jina_text_matching"]
    assert metadata["pipelines"]["jina"]["tokenizer_max_length"] == 8194
    assert metadata["pipelines"]["jina"]["limit"] == 8192
    lengths = pd.read_parquet(reports / "token_lengths.parquet")
    assert len(lengths) == 16 and not lengths.duplicated(["tokenizer", "project", "commit_id"]).any()
    assert lengths.groupby("tokenizer").source_row.apply(list).tolist() == [list(range(4))] * 4
    stats = pd.read_csv(reports / "tokenizer_statistics.csv")
    assert len(stats) == 8
    for name, rows in lengths.groupby("tokenizer"):
        assert stats.query("tokenizer == @name and metric == 'tokens'").total.item() == rows.tokens.sum()
    assert len(pd.read_csv(reports / "coverage_by_threshold.csv")) == 40
    assert len(pd.read_parquet(reports / "empty_message_identities.parquet")) == 4
    assert pd.read_csv(reports / "longest_messages_union.csv").source_row.tolist() == [0, 2]
    assert len(pd.read_csv(reports / "execution_statistics.csv")) == 4
    checks = json.loads((reports / "phase1_consistency.json").read_text())
    assert checks["jina"]["status"] == "skipped" and len(checks["jina"]["missing_files"]) == 3
    assert (path / "audit_report.md").is_file()
    prior = (path / "audit_summary.json").read_bytes()
    assert runner.run(config) == 0
    assert len(list(config.output_dir.iterdir())) == 2
    assert (path / "audit_summary.json").read_bytes() == prior


def test_failed_family_preserves_results(audit, monkeypatch):
    config, _ = audit
    original = tokenizer_registry.load_pipeline

    def fail(specs):
        if specs[0].family == "jina":
            raise RuntimeError("unavailable")
        return original(specs)

    monkeypatch.setattr(tokenizer_registry, "load_pipeline", fail)
    assert runner.run(config) == 1
    path, = config.output_dir.iterdir()
    summary = json.loads((path / "audit_summary.json").read_text())
    assert summary["status"] == "partial" and summary["records"] == 12
    assert summary["pipelines"]["jina"]["status"] == "failed"
    assert summary["pipelines"]["commitbart"]["status"] == "complete"
    assert len(pd.read_parquet(path / "reports/token_lengths.parquet")) == 12


def test_dataset_failure_precedes_tokenizers(audit, monkeypatch):
    config, loaded = audit

    def fail(path):
        raise ValueError("duplicate identity")

    monkeypatch.setattr(dataset, "load_dataset", fail)
    assert runner.run(config) == 1 and not loaded
    path, = config.output_dir.iterdir()
    assert json.loads((path / "dataset_validation.json").read_text())["status"] == "failed"
    assert not (path / "reports/token_lengths.parquet").exists()


def test_reference_comparison(tmp_path):
    names = ["jina_classification", "jina_text_matching"]
    keys = pd.DataFrame({"row": [0, 1], "project": ["a", "b"], "commit_id": ["1", "1"], "buggy": [0, 1]})
    current = keys.rename(columns={"row": "source_row"}).assign(tokenizer="jina", limit=8192,
                                                               tokens=[291, 4], exceeds_limit=False)
    pilot = pd.concat([keys.drop(columns="buggy").assign(encoder=name, tokens=[291, 4], limit=8192,
                                                        exceeds_limit=False) for name in names])
    (tmp_path / "reports").mkdir()
    (tmp_path / "embeddings").mkdir()
    keys.to_parquet(tmp_path / "embeddings/sample_keys.parquet")
    lengths = tmp_path / "reports/token_lengths.parquet"
    pilot.to_parquet(lengths)
    metadata = {"configurations": names, "formatting": "raw cleaned text", "limit": 8192,
                "tokenizer_name": "jina", "tokenizer_class": "mock", "model_id": "jina", "revision": None}
    model = {"formatting": "raw cleaned text", "limit": 8192, "tokenizer": "jina",
             "tokenizer_type": "mock", "model_id": "jina"}
    (tmp_path / "experiment_config.json").write_text(json.dumps({"models": {name: model for name in names}}))
    result = consistency.compare_reference(current.iloc[::-1], metadata, tmp_path, expected_rows=2)
    assert result["status"] == "passed" and set(result["checks"]) == set(names)
    pilot.iloc[-1, pilot.columns.get_loc("tokens")] = 5
    pilot.to_parquet(lengths)
    result = consistency.compare_reference(current, metadata, tmp_path, expected_rows=2)
    assert result["status"] == "failed" and result["checks"][names[0]]["status"] == "passed"
    assert result["checks"][names[1]]["mismatched_rows"][0]["commit_id"] == "1"
    pilot.iloc[-1, pilot.columns.get_loc("tokens")] = 4
    pilot.to_parquet(lengths)
    result = consistency.compare_reference(current, {**metadata, "formatting": "prefix"}, tmp_path, 2)
    assert result["status"] == "failed" and "formatting" in result["discrepancies"][0]
    result = consistency.compare_reference(current.iloc[:1], metadata, tmp_path, 2)
    assert result["status"] == "failed"
    assert result["checks"][names[0]]["mismatched_rows"][0]["source_row"] is None


def test_loader_uses_only_cached_processors(forbid_models, monkeypatch, tmp_path):
    import transformers
    from transformers import AutoProcessor, AutoTokenizer

    revision = "a" * 40
    snapshot = tmp_path / "snapshots" / revision
    snapshot.mkdir(parents=True)
    files = {
        "sentence_bert_config.json": {"max_seq_length": 384, "do_lower_case": False},
        "config_sentence_transformers.json": {},
        "modules.json": [{"path": "", "type": "sentence_transformers.models.Transformer"}],
        "1_Pooling/config.json": {"pooling_mode_mean_tokens": True},
        "tokenizer_config.json": {},
    }
    for name, data in files.items():
        (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
        (snapshot / name).write_text(json.dumps(data))

    def cached(model_id, name, **kwargs):
        assert kwargs["local_files_only"]
        return str(snapshot / name)

    monkeypatch.setattr(transformers.utils, "cached_file", cached)
    monkeypatch.setattr(transformers, "PreTrainedTokenizerBase", Tokenizer)
    calls = []

    def load(kind, model_id, **kwargs):
        calls.append((kind, model_id, kwargs))
        assert kwargs["local_files_only"] and kwargs["revision"] == revision
        family = next(group[0].family for group in tokenizer_registry.selected_pipelines(AuditConfig().tokenizers)
                      if group[0].model_id == model_id)
        cls = type(tokenizer_registry.TOKENIZER_CLASSES[family], (Tokenizer,), {})
        tokenizer = cls(model_id)
        tokenizer.init_kwargs = {}
        tokenizer.model_max_length = kwargs.get("model_max_length", 8194)
        tokenizer.is_fast = kwargs.get("use_fast", True)
        tokenizer.convert_tokens_to_ids = lambda marker: 2
        tokenizer.get_added_vocab = lambda: {"[MSG]": 2}
        return tokenizer

    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda *args, **kw: load("processor", *args, **kw))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kw: load("tokenizer", *args, **kw))
    for group in tokenizer_registry.selected_pipelines(("mpnet", "jina", "commitbart")):
        pipeline = tokenizer_registry.load_pipeline(group)
        assert pipeline.revision == revision
    assert [call[0] for call in calls] == ["processor", "tokenizer", "tokenizer"]
    assert calls[0][2]["model_max_length"] == 384
    assert "use_fast" not in calls[1][2] and calls[2][2]["use_fast"] is False
    files["config_sentence_transformers.json"] = {"default_prompt_name": "query"}
    (snapshot / "config_sentence_transformers.json").write_text(json.dumps(files["config_sentence_transformers.json"]))
    with pytest.raises(ValueError, match="preprocessing"):
        tokenizer_registry.load_pipeline(tokenizer_registry.selected_pipelines(("mpnet",))[0])


@pytest.mark.parametrize("args", [
    ["--tokenizer", "jina_classification"], ["--batch-size", "0"], ["--longest", "-1"],
    ["--thresholds", "128", "64"], ["--tokenizer", "jina", "--tokenizer", "jina"], ["--device", "mps"],
])
def test_invalid_arguments(args):
    with pytest.raises(SystemExit) as error:
        run.main(["--phase", "2.1", "--dry-run", *args])
    assert error.value.code == 2


def test_dry_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dataset, "inspect_dataset", lambda path: {"rows": 106674})
    monkeypatch.setattr(runner, "run", pytest.fail)
    monkeypatch.setattr(tokenizer_registry, "load_pipeline", pytest.fail)
    assert run.main(["--phase", "2.1", "--dry-run", "--output-dir", str(tmp_path)]) == 0
    assert "426,696" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_explicit_phase1(monkeypatch):
    from experiment.commit_message_encoding.phase1 import dataset as phase1_dataset

    monkeypatch.setattr(phase1_dataset, "load_sample", lambda **kw: SimpleNamespace(
        texts=["fix"], validation={"sha256": "synthetic"}))
    assert run.main(["--phase", "1", "--dry-run", "--encoder", "mpnet"]) == 0
