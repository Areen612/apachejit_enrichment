"""Sample integrity and bounded, native Parquet comparison."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiment.commit_message_encoding.phase1 import dataset


@pytest.fixture
def table():
    return pa.table({
        "project": ["a", "a", "b", "b"], "commit_id": ["1", "2", "1", "2"],
        "buggy": [True, False, True, False], "commit_message": ["Fix", None, "foo", "bar"],
        "commit_message_clean": ["Fix", "", "   ", "bar"],
        "added_lines": [["a", "", "b"], [], ["code"], []],
        "deleted_lines": [[], [], ["x"], []],
    })


def validate(table):
    return dataset.validate_sample(table, projects=2, per_project=2)


def test_sample(table):
    sample = validate(table)
    assert sample.texts == ("Fix", "", "   ", "bar")
    assert sample.keys["buggy"].to_pylist() == [True, False, True, False]
    assert sample.identity(2) == {"row": 2, "project": "b", "commit_id": "1"}
    assert sample.validation["messages"]["commit_message"]["missing"] == 1
    assert sample.validation["messages"]["commit_message_clean"] == {
        "missing": 0, "empty": 1, "whitespace_only": 1,
    }


@pytest.mark.parametrize(("column", "values", "message"), [
    ("project", ["a", "a", "b", "c"], "distribution"),
    ("project", ["a", "a", None, "b"], "key"),
    ("commit_id", ["1", "1", "1", "2"], "Duplicate"),
    ("commit_id", ["1", "2", "1", " "], "key"),
    ("commit_id", ["2", "1", "1", "2"], "order"),
    ("buggy", [0, 1, 2, 0], "binary"),
    ("buggy", [0, 1, None, 0], "binary"),
    ("buggy", ["1", "0", "1", "0"], "binary"),
    ("commit_message", [1, 2, 3, 4], "type"),
    ("commit_message_clean", [None, "foo", "", "bar"], "Missing cleaned"),
    ("commit_message_clean", [1, 2, 3, 4], "type"),
])
def test_reject_invalid_sample(table, column, values, message):
    with pytest.raises(ValueError, match=message):
        validate(table.set_column(table.column_names.index(column), column, [values]))


def test_required_columns_and_count(table):
    with pytest.raises(ValueError, match="Missing columns"):
        validate(table.drop(["buggy"]))
    with pytest.raises(ValueError, match="Expected 4"):
        validate(table.slice(0, 3))


@pytest.mark.parametrize("cleaned", [False, True])
def test_keyed_source_verification(table, tmp_path, cleaned):
    source = table if cleaned else table.drop([dataset.CLEAN])
    path = tmp_path / "source.parquet"
    pq.write_table(source.take([3, 1, 0, 2]), path)
    result = dataset.verify_source(table, path, cleaned=cleaned, expected_rows=4)
    assert result["status"] == "passed"
    assert result["matched_rows"] == 4
    bad = source.set_column(source.column_names.index("added_lines"), "added_lines",
                            [[["a", "b"], [], ["code"], []]])
    pq.write_table(bad, path)
    with pytest.raises(ValueError, match="added_lines"):
        dataset.verify_source(table, path, cleaned=cleaned, expected_rows=4)


def test_source_duplicate(table, tmp_path):
    path = tmp_path / "source.parquet"
    pq.write_table(table.take([0, 0, 2, 3]), path)
    with pytest.raises(ValueError, match="Duplicate"):
        dataset.verify_source(table, path, cleaned=True, expected_rows=4)


def test_unavailable_sources_are_skipped(tmp_path, monkeypatch):
    path = tmp_path / "sample.parquet"
    pq.write_table(pa.table({
        "project": [f"p{i:02}" for i in range(15) for _ in range(10)],
        "commit_id": list("abcdefghij") * 15, "buggy": [0, 1] * 75,
        "commit_message": ["original"] * 150, "commit_message_clean": ["clean"] * 150,
    }), path)
    monkeypatch.setattr(dataset, "SOURCES", {"original": tmp_path / "missing.parquet"})
    monkeypatch.setattr(dataset, "IDENTITIES", tmp_path / "missing.csv")
    sample = dataset.load_sample(path)
    assert all(check["status"] == "skipped" for check in sample.validation["source_checks"].values())
    assert len(sample.validation["sha256"]) == 64
