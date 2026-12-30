"""Chunk aggregation is separate from each encoder's internal token pooling."""

import numpy as np

# Reject cancellation at the Phase 1 unit-norm validation tolerance.
MIN_MEAN_NORM = 1e-5


def check_units(matrix, rows, dimension, atol):
    if not isinstance(matrix, np.ndarray) or matrix.shape != (rows, dimension) or not rows:
        raise ValueError(f"Expected a nonempty ({rows}, {dimension}) matrix")
    if matrix.dtype != np.float32 or not np.isfinite(matrix).all():
        raise ValueError("Expected finite float32 embeddings")
    norms = np.linalg.norm(matrix.astype(np.float64), axis=1)
    if not np.allclose(norms, 1, atol=atol, rtol=0):
        raise ValueError("Expected unit embeddings")
    return norms


def aggregate(matrix, dimension, atol=1e-5):
    check_units(matrix, len(matrix) if isinstance(matrix, np.ndarray) and matrix.ndim else 0,
                dimension, atol)
    if len(matrix) == 1:
        return matrix[0]
    mean = np.mean(matrix, axis=0, dtype=np.float32)
    norm = np.linalg.norm(mean)
    if not np.isfinite(norm) or norm <= MIN_MEAN_NORM:
        raise ValueError(f"Invalid or cancelling chunk mean, norm {norm}")
    result = mean / norm
    check_units(result[None, :], 1, dimension, atol)
    return result
