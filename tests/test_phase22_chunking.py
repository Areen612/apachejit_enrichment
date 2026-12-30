"""Exercise the installed recursive splitter with deterministic, tiny tokenizers."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiment.commit_message_encoding.phase2.chunking_validation.aggregation import aggregate
from experiment.commit_message_encoding.phase2.chunking_validation.chunking import (
    HIERARCHIES, plan_message, splitter,
)
from experiment.commit_message_encoding.phase2.chunking_validation.encoding_pipeline import (
    assemble, verified_units,
)


class Characters:
    unk_token_id = 3
    all_special_ids = [0, 3]

    def __call__(self, texts, *, add_special_tokens, truncation, **kwargs):
        assert truncation is False
        single = isinstance(texts, str)
        ids, masks = [], []
        for text in [texts] if single else texts:
            if add_special_tokens:
                assert text.startswith("[MSG] ")
                text = text[6:]
            tokens = [3 if c == "~" else ord(c) + 10 for c in text if not c.isspace()]
            if add_special_tokens:
                ids.append([5, *tokens, 0])
                masks.append([0] * (len(tokens) + 1) + [1])
            else:
                ids.append(tokens)
        return dict(input_ids=ids[0] if single else ids, special_tokens_mask=masks)


@pytest.fixture
def pipeline():
    spec = SimpleNamespace(limit=10, family="commitbart", format_input=lambda s: "[MSG] " + s)
    return SimpleNamespace(spec=spec, overhead=2, marker_id=5, tokenizer=Characters())


@pytest.mark.parametrize("choice", HIERARCHIES)
@pytest.mark.parametrize("text", [
    "a\n\nparagraph.\n\n\n\nsecond\n- third\n- fourth", "Repeat! Repeat! Repeat! Repeat! ",
    "  \tfoo.bar::HTTP_123? fix. yes; no!    ", "Ω\u0301⚡مرحبا. 数据库変更\n\t  ",
    "NoSeparators" * 30, "abc       \n\n     xyz longword1234", "x" * 9,
    "12345678          abcdefgh        j", "x\n" * 35, "a" * 8 + "~~~" * 4,
])
def test_exact_contiguous_partition(pipeline, text, choice):
    plan = plan_message(text, pipeline, splitter(pipeline, choice))
    assert plan.route == "chunked"
    assert plan == plan_message(text, pipeline, splitter(pipeline, choice))
    assert "".join(c.text for c in plan.chunks) == text
    start = 0
    for c in plan.chunks:
        assert c.start == start and c.end > c.start and c.text == text[start:c.end]
        assert c.tokens == c.content + 2 <= 10
        start = c.end
    assert start == len(text)


@pytest.mark.parametrize("text", ["", "a", "12345678"])
def test_unsplit(pipeline, text):
    plan = plan_message(text, pipeline, None)
    assert plan.route == ("zero" if not text else "standard")
    assert plan.tokens == len(text) + 2


@pytest.mark.parametrize("text", [None, 1, np.nan, "  ", "\t\n", "~~~"])
def test_reject_unapproved_inputs(pipeline, text):
    with pytest.raises((TypeError, ValueError)):
        plan_message(text, pipeline, None)


def test_boundary_preference(pipeline):
    text = "abc. defg hi jk."
    default = plan_message(text, pipeline, splitter(pipeline, "default"))
    custom = plan_message(text, pipeline, splitter(pipeline, "custom"))
    assert custom.chunks[0].text == "abc. "
    assert default.chunks[0].text != custom.chunks[0].text


def test_nonadditive_fallback_and_failure(pipeline):
    class Underestimate(Characters):
        def __call__(self, text, **kwargs):
            if not kwargs["add_special_tokens"]:
                return {"input_ids": [8]}
            return super().__call__(text, **kwargs)

    pipeline.tokenizer = Underestimate()
    text = "abcdefghijklmno " * 3
    plan = plan_message(text, pipeline, splitter(pipeline, "custom"))
    assert all(c.fallback_depth >= 2 and c.tokens <= 10 for c in plan.chunks)
    assert "".join(c.text for c in plan.chunks) == text
    with pytest.raises(ValueError, match="reconstruction"):
        plan_message(text, pipeline, SimpleNamespace(split_text=lambda s: [s, s]))
    pipeline.spec.limit = 2
    with pytest.raises(ValueError, match="Unsplittable"):
        plan_message("x", pipeline, SimpleNamespace(split_text=lambda s: [s]))


def test_skipped_fragments_and_alignment(pipeline):
    texts = ["a", "", "abcd~~~~~~~", "b"]
    recursive = SimpleNamespace(split_text=lambda s: ["abcd", "~~~~~~~"])
    plans = [plan_message(t, pipeline, recursive) for t in texts]

    def token_ids(text, truncate):
        assert text and "~" not in text
        return pipeline.tokenizer("[MSG] " + text, truncation=truncate, add_special_tokens=True)["input_ids"]

    encoder = SimpleNamespace(token_ids=token_ids, spec=pipeline.spec)
    units = verified_units(encoder, plans, pipeline)
    vectors = np.array([[1, 0], [0, 1], [-1, 0]], np.float32)
    report = SimpleNamespace(add=lambda *args: None)
    matrix = assemble(plans, units, vectors, texts, 2, 1e-5, report)
    np.testing.assert_array_equal(matrix, [[1, 0], [0, 0], [0, 1], [-1, 0]])
    assert matrix.dtype == np.float32
    with pytest.raises(ValueError, match="alignment"):
        assemble(plans, units[::-1], vectors, texts, 2, 1e-5, report)
    encoder.token_ids = lambda *args, **kwargs: [0]
    with pytest.raises(ValueError, match="mismatch"):
        verified_units(encoder, plans, pipeline)


def test_equal_mean_and_identity():
    vectors = np.eye(2, dtype=np.float32)
    assert np.array_equal(aggregate(vectors[:1], 2), vectors[0])
    assert np.array_equal(aggregate(vectors[[0, 0]], 2), vectors[0])
    result = aggregate(vectors, 2)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, [0.70710678] * 2, atol=1e-7)
    assert np.linalg.norm(result) == pytest.approx(1, abs=1e-6)
    np.testing.assert_allclose(aggregate(vectors[[0, 0, 1]], 2), np.array([2, 1]) / np.sqrt(5))


@pytest.mark.parametrize("values", [
    [[1, 0], [-1, 0]], [[1, 0], [-1, 1e-7]], [[0, 0]], [[2, 0]], [[1, np.nan]],
    [[1, np.inf]], [1, 0], [[[1, 0]]], [[1, 0, 0]], [], 1,
])
def test_invalid_or_cancelling_means(values):
    with pytest.raises(ValueError):
        aggregate(np.asarray(values, np.float32), 2)


def test_no_implicit_cast():
    with pytest.raises(ValueError, match="float32"):
        aggregate(np.eye(2), 2)
