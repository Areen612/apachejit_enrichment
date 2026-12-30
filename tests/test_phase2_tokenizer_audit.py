"""Synthetic Phase 2.1 validation, token accounting and statistical contracts."""

from hashlib import sha256
import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiment.commit_message_encoding.config import AuditConfig, TOKENIZERS
from experiment.commit_message_encoding.phase2.tokenizer_audit import (
    chunking_estimates, coverage_analysis, dataset, token_lengths, tokenizer_registry,
)


@pytest.fixture
def table():
    return pa.table({
        "project": ["b", "a", "b", "a", "b", "a"],
        "commit_id": ["1", "1", "2", "2", "3", "3"],
        "buggy": [False, True, False, False, True, True],
        "commit_message": ["x"] * 6,
        "commit_message_clean": ["first", "", " \t", None, "one two", "one two three"],
        "added_lines": [["untouched"]] * 6,
    })


def test_projected_dataset_and_order(table, tmp_path, monkeypatch):
    path = tmp_path / "source.parquet"
    pq.write_table(table, path)
    original = pq.read_table

    def read(path, columns):
        assert "added_lines" not in columns
        return original(path, columns=columns)

    monkeypatch.setattr(pq, "read_table", read)
    data = dataset.load_dataset(path, expected_rows=6, projects=2)
    assert data.rows.source_row.tolist() == list(range(6))
    assert data.rows.project.tolist() == ["b", "a", "b", "a", "b", "a"]
    assert data.texts == table["commit_message_clean"].to_pylist()
    assert data.validation["sha256"] == sha256(path.read_bytes()).hexdigest()
    assert data.validation["class_counts"] == {"buggy": 3, "non_buggy": 3}
    assert data.validation["messages"]["commit_message_clean"] == {
        "empty": 1, "whitespace_only": 1, "missing": 1,
    }
    assert data.validation["empty_difference"] == -71
    assert any("historical 72" in note for note in data.validation["deviations"])


@pytest.mark.parametrize(("column", "values", "error"), [
    ("project", ["b", "a", "b", "a", "b", "b"], "Duplicate"),
    ("commit_id", [None, "1", "2", "2", "3", "3"], "key"),
    ("project", [" ", "a", "b", "a", "b", "a"], "key"),
    ("buggy", [0, 1, 2, 1, 1, 1], "binary"),
    ("commit_message", [1] * 6, "message type"),
    ("commit_message_clean", [1] * 6, "message type"),
])
def test_invalid_input(table, tmp_path, column, values, error):
    path = tmp_path / "invalid.parquet"
    pq.write_table(table.set_column(table.column_names.index(column), column, [values]), path)
    with pytest.raises(ValueError, match=error):
        dataset.load_dataset(path, expected_rows=6, projects=2)


def test_missing_column_and_shape(table, tmp_path):
    path = tmp_path / "invalid.parquet"
    pq.write_table(table.drop(["buggy"]), path)
    with pytest.raises(ValueError, match="Missing columns"):
        dataset.inspect_dataset(path, 6)
    pq.write_table(table, path)
    with pytest.raises(ValueError, match="Expected 7"):
        dataset.inspect_dataset(path, 7)
    with pytest.raises(ValueError, match="distribution"):
        dataset.load_dataset(path, expected_rows=6, projects=3)


class MockTokenizer:
    all_special_ids = [0, 1, 2]
    unk_token_id = 2

    def __init__(self):
        self.batches = []

    def num_special_tokens_to_add(self, pair):
        return 1

    def __call__(self, texts, **kwargs):
        assert kwargs["truncation"] is False and kwargs["padding"] is False
        assert kwargs["return_special_tokens_mask"] and kwargs["add_special_tokens"]
        self.batches.append(texts)
        vocabulary = {"[MSG]": 3, "unknown": 2, "special": 1}
        ids = [[vocabulary.get(word, 4) for word in text.split()] + [0] for text in texts]
        return {"input_ids": ids, "special_tokens_mask": [[0] * (len(row) - 1) + [1] for row in ids]}


def test_commitbart_mask_and_unknown():
    spec = tokenizer_registry.selected_pipelines(["commitbart"])[0][0]
    tokenizer = MockTokenizer()
    pipeline = tokenizer_registry.Pipeline(spec, ("commitbart",), tokenizer, None, 3)
    counts = token_lengths.tokenize_batch(pipeline, ["", "unknown", "[MSG] special", "ordinary"])
    assert tokenizer.batches == [["[MSG] ", "[MSG] unknown", "[MSG] [MSG] special", "[MSG] ordinary"]]
    assert counts == [(2, 2, 0, 0, 0, 0), (3, 2, 1, 1, 0, 0),
                      (4, 2, 2, 0, 0, 0), (3, 2, 1, 0, 1, 1)]
    with pytest.raises(ValueError, match="marker"):
        token_lengths.count_tokens(pipeline, [4, 0], [0, 1])


@pytest.fixture
def measured(tmp_path, table, monkeypatch):
    from experiment.commit_message_encoding.models import mpnet

    monkeypatch.setattr(mpnet, "EXPECTED_MAX_SEQUENCE_LENGTH", 3)
    path = tmp_path / "data.parquet"
    pq.write_table(table, path)
    data = dataset.load_dataset(path, expected_rows=6, projects=2)
    spec = tokenizer_registry.selected_pipelines(["mpnet"])[0][0]
    tokenizer = MockTokenizer()
    pipeline = tokenizer_registry.Pipeline(spec, ("mpnet",), tokenizer, None, None)
    frame = token_lengths.measure(pipeline, data, 2)
    assert tokenizer.batches == [["first", ""], [" \t"], ["one two", "one two three"]]
    return frame


def test_measurement_and_exposure(measured):
    frame = measured
    assert frame.tokens.tolist() == [2, 1, 1, pd.NA, 3, 4]
    assert frame.content_tokens.tolist() == [1, 0, 0, pd.NA, 2, 3]
    assert frame.exceeds_limit.tolist() == [False, False, False, pd.NA, False, True]
    assert frame.excess_tokens.tolist() == [0, 0, 0, pd.NA, 0, 1]
    assert frame.excess_fraction.iloc[-1] == 0.25
    assert frame.no_usable_content.iloc[1] and not frame.no_usable_tokens.iloc[1]
    assert frame.minimum_chunks.tolist() == [1, 0, 0, pd.NA, 1, 2]
    stats = coverage_analysis.exposure(frame)
    assert stats["exceeding_percent"] == 20 and stats["excess_token_percent"] == pytest.approx(100 / 11)
    assert stats["excess_fraction_max"] == 0.25
    assert stats["affected_mean_excess"] == stats["affected_median_excess"] == stats["affected_max_excess"] == 1


def test_stats_grouping_and_longest(measured):
    tables = coverage_analysis.analyze(measured, AuditConfig(longest=4, thresholds=(1, 3, 4)))
    stats = tables["tokenizer_statistics"]
    assert stats.valid.tolist() == [5, 5] and stats.total.tolist() == [11, 6]
    assert stats.p99_9.iloc[0] == pytest.approx(3.996)
    coverage = tables["coverage_by_threshold"]
    assert coverage.accommodated.tolist() == [2, 4, 5]
    assert coverage.excess_tokens.tolist() == [6, 1, 0]
    assert coverage.descriptive_only.tolist() == [False, False, True]
    assert tables["project_statistics"].exceeding_percent.tolist() == [50, 0]
    assert tables["label_statistics"].exceeding_percent.tolist() == pytest.approx([0, 100 / 3])
    assert len(tables["project_label_statistics"]) == 4
    assert tables["longest_messages"].source_row.tolist() == [5, 4, 0, 1]
    assert tables["empty_message_identities"].source_row.tolist() == [1, 2, 3]
    assert json.loads(tables["chunking_estimates"].distribution.iloc[0]) == {"0": 2, "1": 2, "2": 1}


def test_zero_denominators(measured):
    empty = measured.iloc[:0]
    assert coverage_analysis.exposure(empty)["exceeding_percent"] is None
    assert coverage_analysis.length_stats(empty.tokens)["p99_9"] is None
    assert coverage_analysis.empty_summary(empty)["empty_percent"] is None
    assert chunking_estimates.workload(empty)["increase_percent"] is None
    zero = measured.iloc[:1].copy()
    zero["tokens"] = 0
    assert coverage_analysis.exposure(zero)["excess_token_percent"] is None


@pytest.mark.parametrize("capacity", [None, 0, -1])
def test_unavailable_capacity(measured, capacity):
    measured["minimum_chunks"] = chunking_estimates.minimum_chunks(measured, capacity)
    assert measured.minimum_chunks.tolist() == [pd.NA, 0, 0, pd.NA, pd.NA, pd.NA]
    assert chunking_estimates.workload(measured)["estimated_additional"] is None


def test_workload(measured):
    stats = chunking_estimates.workload(measured)
    assert stats["nonempty_baseline"] == 3 and stats["estimated_minimum_total"] == 4
    assert stats["estimated_additional"] == 1 and stats["increase_percent"] == pytest.approx(100 / 3)
    assert stats["multiple_chunks"] == 1 and stats["affected_max"] == 2


def test_pipeline_groups():
    groups = tokenizer_registry.selected_pipelines(TOKENIZERS)
    assert [g[0].limit for g in groups] == [384, 8192, 512, 1024]
    assert [spec.identifier for spec in groups[1]] == ["jina_classification", "jina_text_matching"]
