"""Synthetic alignment and classifier compatibility checks for Phase 1."""

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiment.commit_message_encoding.phase1.dataset import KEYS, validate_sample
from experiment.commit_message_encoding.phase1.embedding_validation import validate


@pytest.mark.parametrize("dimension", [768, 1024])
@pytest.mark.parametrize("include_metrics", [False, True])
def test_classifier_pipeline(dimension, include_metrics):
    rng = np.random.default_rng(42)
    frame = pd.DataFrame({
        "project": np.repeat(["a", "b", "held_out"], 8),
        "commit_id": list("abcdefgh") * 3,
        "buggy": [0, 1] * 12,
        "commit_message": ["Fix parser"] * 24,
        "commit_message_clean": ["Fix parser"] * 24,
    })
    sample = validate_sample(pa.Table.from_pandas(frame), projects=3, per_project=8)
    vectors = rng.normal(size=(24, dimension)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    assert validate(vectors, sample, sample.keys, dimension, 1e-5)["status"] == "passed"

    keys = sample.keys.to_pandas().set_index(KEYS)
    features = pd.DataFrame(vectors, index=keys.index)
    labels = frame.set_index(KEYS)["buggy"].sample(frac=1, random_state=1)
    y = labels.loc[features.index].to_numpy()
    np.testing.assert_array_equal(y, keys["buggy"])
    if include_metrics:
        metrics = frame[KEYS].assign(la=np.arange(24), ld=rng.integers(0, 20, 24))
        metrics.loc[metrics.project == "held_out", "la"] += 1000
        metrics = metrics.set_index(KEYS).sample(frac=1, random_state=2)
        features = features.join(metrics, validate="one_to_one")
        np.testing.assert_array_equal(features["la"], metrics.loc[keys.index, "la"])

    train = features.index.get_level_values("project") != "held_out"
    x = features.to_numpy()
    assert x.shape == (24, dimension + (2 if include_metrics else 0))
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(random_state=42))
    pipeline.fit(x[train], y[train])
    scaler = pipeline.named_steps["standardscaler"]
    assert scaler.n_samples_seen_ == train.sum()
    np.testing.assert_allclose(scaler.mean_, x[train].mean(axis=0, dtype=np.float64))
    predicted = pipeline.predict(x[~train])
    assert predicted.shape == (8,)
    assert set(predicted) <= {0, 1}
