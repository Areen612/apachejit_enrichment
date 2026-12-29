"""Isolate empty-input behavior from ordinary message failures."""

from time import perf_counter
import warnings

import numpy as np

from .encoder_registry import synchronize
from .tokenizer_audit import measure

DIAGNOSTICS = {
    "empty": "", "spaces": "   ", "tabs": "\t\t", "newlines": "\n\n",
    "mixed_whitespace": " \t\n ", "control": "Fix null pointer in parser.",
}


def probe(encoder, text, norm_atol, *, counts=None):
    """Run one input at a time so failures retain their individual identities."""
    result = {"status": "failed", "encoded": False, "empty_input": not text.strip()}
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        try:
            result.update(counts or measure(encoder, text))
            ids = encoder.token_ids(text, truncate=True)
            result.update(encoded_tokens=len(ids), truncated=len(ids) < result["tokens"])
            if len(ids) != min(result["tokens"], encoder.spec.limit):
                raise ValueError("Unexpected effective token count")
            synchronize(encoder.device)
            start = perf_counter()
            output = encoder.encode([text], batch_size=1)
            synchronize(encoder.device)
            result.update(encoded=True, seconds=perf_counter() - start,
                          shape=str(output.shape), dtype=str(output.dtype))
            finite = bool(np.isfinite(output).all())
            result["finite"] = finite
            if finite:
                norm = float(np.linalg.norm(output.astype(np.float64)))
                result.update(l2_norm=norm, zero_vector=norm == 0,
                              unexpected_zero=norm == 0 and bool(text.strip()))
                if (output.shape == (1, encoder.spec.dimension) and output.dtype == np.float32
                        and (abs(norm - 1) <= norm_atol or (not text.strip() and norm == 0))):
                    result["status"] = "passed"
            if result["status"] == "failed":
                result["error"] = "Invalid diagnostic embedding"
        except Exception as error:
            result["error"] = f"{type(error).__name__}: {error}"
    result["warnings"] = " | ".join(str(w.message) for w in captured)
    return result


def audit(encoder, sample, config):
    for case, text in DIAGNOSTICS.items():
        yield {"case": case, **probe(encoder, text, config.norm_atol)}
    for i, text in enumerate(sample.texts):
        if not text.strip():
            yield {"case": "sample", **sample.identity(i), **probe(encoder, text, config.norm_atol)}
