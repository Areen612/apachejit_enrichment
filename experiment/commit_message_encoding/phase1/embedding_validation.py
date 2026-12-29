"""Validate keyed embeddings and compare repeated passes for a fixed batch size."""

import numpy as np
import pyarrow as pa


def validate(matrix, sample, keys: pa.Table, dimension, norm_atol):
    array = isinstance(matrix, np.ndarray)
    shape = matrix.shape if array else ()
    expected = (len(sample.texts), dimension)
    aligned = keys.equals(sample.keys) and len(keys) == len(sample.texts)
    result = {
        "status": "failed", "shape": str(shape), "expected_shape": str(expected),
        "dtype": str(matrix.dtype) if array else type(matrix).__name__,
        "aligned": aligned, "shape_valid": shape == expected,
        "float32": array and matrix.dtype == np.float32,
    }
    if not array or matrix.dtype.kind not in "fiu":
        return result
    finite = bool(np.isfinite(matrix).all())
    result.update(finite=finite, nan_count=int(np.isnan(matrix).sum()),
                  infinity_count=int(np.isinf(matrix).sum()))
    if matrix.ndim != 2:
        return result
    zero = np.all(matrix == 0, axis=1)
    result["zero_vectors"] = int(zero.sum())
    if not finite:
        return result
    norms = np.linalg.norm(matrix.astype(np.float64), axis=1)
    result.update(norm_min=float(norms.min()) if norms.size else None,
                  norm_max=float(norms.max()) if norms.size else None,
                  norm_mean=float(norms.mean()) if norms.size else None,
                  norm_std=float(norms.std()) if norms.size else None)
    if shape != expected or not aligned:
        return result
    empty = np.array([not text.strip() for text in sample.texts])
    normalized = np.isclose(norms, 1.0, atol=norm_atol, rtol=0)
    invalid = ~(normalized | (empty & zero))
    result.update(empty_zero_vectors=int((empty & zero).sum()),
                  unexpected_zero_vectors=int((~empty & zero).sum()),
                  invalid_norms=int(invalid.sum()), norm_atol=norm_atol,
                  invalid_rows=" ".join(map(str, np.flatnonzero(invalid))))
    if result["float32"] and not invalid.any():
        result["status"] = "passed"
    return result


def compare(reference, current, atol, rtol):
    """Zero-vector pairs have undefined cosine. Require their positions to agree."""
    first, second = reference.astype(np.float64), current.astype(np.float64)
    delta = np.abs(first - second)
    a = np.linalg.norm(first, axis=1)
    b = np.linalg.norm(second, axis=1)
    valid = (a > 0) & (b > 0)
    cosine = (first[valid] * second[valid]).sum(axis=1) / (a[valid] * b[valid])
    same_zeros = np.array_equal(a == 0, b == 0)
    passed = same_zeros and np.allclose(second, first, atol=atol, rtol=rtol)
    return {
        "status": "passed" if passed else "failed", "atol": atol, "rtol": rtol,
        "max_abs_diff": float(delta.max()), "mean_abs_diff": float(delta.mean()),
        "cosine_rows": int(valid.sum()), "mean_cosine": float(cosine.mean()) if cosine.size else None,
        "min_cosine": float(cosine.min()) if cosine.size else None, "same_zero_positions": same_zeros,
    }
