"""Dispatch validated input strings and reassemble one native vector per source row."""

from collections import Counter

import numpy as np

from ...phase1.embedding_validation import validate
from .aggregation import aggregate, check_units


def verified_units(encoder, plans, pipeline):
    """Check the wrapper's own preprocessing before it can enable truncation."""
    units = []
    for row, plan in enumerate(plans):
        for index, chunk in enumerate(plan.chunks):
            if not chunk.usable:
                continue
            actual = encoder.token_ids(chunk.text, truncate=False)
            formatted = pipeline.spec.format_input(chunk.text)
            expected = pipeline.tokenizer(formatted, add_special_tokens=True, padding=False,
                                          truncation=False, verbose=False)["input_ids"]
            if actual != expected or len(actual) != chunk.tokens or len(actual) > encoder.spec.limit:
                raise ValueError(f"Production token mismatch or overflow at row {row}, part {index}")
            units.append((row, index, chunk))
    return units


def assemble(plans, units, vectors, texts, dimension, atol, report):
    empty = np.array([text == "" for text in texts], dtype=bool)
    output = np.zeros((len(texts), dimension), dtype=np.float32)
    offset = 0
    for row, (plan, text) in enumerate(zip(plans, texts, strict=True)):
        if not isinstance(text, str) or (text and not text.strip()):
            raise ValueError("Invalid cleaned input")
        if (plan.route == "zero") != empty[row] or "".join(c.text for c in plan.chunks) != text:
            raise ValueError(f"Message alignment or zero route mismatch at row {row}")
        if empty[row]:
            continue
        selected = [(row, i, c) for i, c in enumerate(plan.chunks) if c.usable]
        end = offset + len(selected)
        if units[offset:end] != selected:
            raise ValueError(f"Chunk alignment mismatch at row {row}")
        matrix = vectors[offset:end]
        norms = check_units(matrix, len(selected), dimension, atol)
        if plan.route == "standard" and len(selected) == 1:
            output[row] = matrix[0]
        elif plan.route == "chunked":
            try:
                output[row] = aggregate(matrix, dimension, atol)
            except ValueError as error:
                report.add("aggregation_validation", dict(row=row, status="failed", error=str(error)))
                raise
            report.add("aggregation_validation", dict(
                row=row, status="passed", encoded=len(selected), excluded=len(plan.chunks) - len(selected),
                min_norm=float(norms.min()), max_norm=float(norms.max()),
                mean_vector_norm=float(np.linalg.norm(matrix.mean(axis=0, dtype=np.float32))),
                final_norm=float(np.linalg.norm(output[row]))))
        else:
            raise ValueError(f"Invalid route at row {row}")
        offset = end
    if offset != len(vectors) or offset != len(units):
        raise ValueError("Unassigned embeddings")
    return output


def validate_final(matrix, sample, keys, spec, plans, config):
    result = validate(matrix, sample, keys, spec.dimension, config.inference.norm_atol)
    counts = Counter(p.route for p in plans)
    expected = sample.validation["routing"][spec.identifier]
    result.update(expected_zero=expected["zero"], standard=counts["standard"], chunked=counts["chunked"],
                  direct_zero=counts["zero"])
    if result["shape_valid"]:
        empty = np.array([t == "" for t in sample.texts])
        result["nonzero_empty"] = int(np.any(matrix[empty] != 0, axis=1).sum())
    if (counts != expected or result.get("nonzero_empty") != 0
            or result.get("zero_vectors") != expected["zero"] or result.get("unexpected_zero_vectors")):
        result["status"] = "failed"
    return result
