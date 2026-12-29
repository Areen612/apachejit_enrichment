
"""Audit the numerical precision of commit-message encoders."""

import gc
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from experiment.commit_message_encoding.models import (
    mpnet,
    jina,
    gtr_t5,
    commitbart,
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "investigation"

REPORT_PATH = OUTPUT_DIR / "encoder_precision_audit.json"

DEVICE = "mps"

TEST_MESSAGES = [
    "Fix null pointer exception in the authentication module.",
    "Update documentation and improve error handling.",
    "Refactor database connection management.",
]

BATCH_SIZE = 3


# ==================================================
# 2. GENERAL UTILITIES
# ==================================================

def print_header(title):
    """Display a formatted section heading."""

    print(f"\n{title}")
    print("=" * 75)


def clear_memory():
    """Release unused objects and cached device memory."""

    gc.collect()

    if DEVICE == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()

    elif DEVICE == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def inspect_tensor(name, tensor):
    """Report and return tensor metadata."""

    result = {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
    }

    print(f"\n{name}")
    print(f"  Shape:  {tuple(tensor.shape)}")
    print(f"  Dtype:  {tensor.dtype}")
    print(f"  Device: {tensor.device}")

    return result


def inspect_numpy_array(name, array):
    """Report and return NumPy array metadata."""

    array = np.asarray(array)

    result = {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "finite": bool(np.isfinite(array).all()),
    }

    print(f"\n{name}")
    print(f"  Shape:  {array.shape}")
    print(f"  Dtype:  {array.dtype}")
    print(f"  Finite: {result['finite']}")

    return result


def inspect_parameter_dtypes(model):
    """Inspect all registered model parameter tensors."""

    dtype_counts = Counter()
    dtype_bytes = Counter()
    tensor_counts = Counter()

    for parameter in model.parameters():

        dtype = str(parameter.dtype)

        dtype_counts[dtype] += parameter.numel()

        dtype_bytes[dtype] += (
            parameter.numel() * parameter.element_size()
        )

        tensor_counts[dtype] += 1

    total_parameters = sum(dtype_counts.values())
    total_bytes = sum(dtype_bytes.values())

    print_header("MODEL PARAMETER PRECISION")

    distribution = {}

    for dtype, count in dtype_counts.items():

        percentage = (
            count / total_parameters * 100
            if total_parameters
            else 0.0
        )

        distribution[dtype] = {
            "parameters": count,
            "parameter_tensors": tensor_counts[dtype],
            "percentage": percentage,
            "storage_bytes": dtype_bytes[dtype],
        }

        print(
            f"{dtype}: "
            f"{count:,} parameters "
            f"({percentage:.2f}%)"
        )

    print(f"Total parameters: {total_parameters:,}")

    print(
        f"Parameter storage: "
        f"{total_bytes / 1024**2:.2f} MiB"
    )

    return {
        "total_parameters": total_parameters,
        "parameter_storage_bytes": total_bytes,
        "parameter_storage_mib": total_bytes / 1024**2,
        "dtype_distribution": distribution,
    }


def inspect_final_embeddings(embeddings, expected_dimension):
    """Validate the standardized production embeddings."""

    result = inspect_numpy_array(
        "FINAL PRODUCTION EMBEDDINGS",
        embeddings,
    )

    norms = np.linalg.norm(embeddings, axis=1)

    expected_shape = (
        len(TEST_MESSAGES),
        expected_dimension,
    )

    result.update({
        "expected_shape": list(expected_shape),
        "shape_valid": embeddings.shape == expected_shape,
        "float32": embeddings.dtype == np.float32,
        "l2_norm_min": float(norms.min()),
        "l2_norm_max": float(norms.max()),
        "l2_normalized": bool(
            np.allclose(norms, 1.0, atol=1e-5)
        ),
    })

    print(f"  L2 norm minimum: {norms.min():.8f}")
    print(f"  L2 norm maximum: {norms.max():.8f}")

    assert result["shape_valid"], "Unexpected embedding shape."
    assert result["float32"], "Expected float32 embeddings."
    assert result["finite"], "Non-finite embeddings detected."
    assert result["l2_normalized"], "L2 normalization failed."

    print("  Validation: PASSED")

    return result


# ==================================================
# 3. SENTENCE TRANSFORMER AUDIT
# ==================================================

def audit_sentence_transformer(model_module, model_name):
    """
    Audit a Sentence Transformer encoder.

    Used for MPNet and GTR-T5-large.
    """

    print_header(f"{model_name} PRECISION AUDIT")

    model = model_module.load_model(device=DEVICE)
    model.eval()

    try:
        result = {
            "model_name": model_module.MODEL_NAME,
            "parameters": inspect_parameter_dtypes(model),
            "modules": [],
        }

        print_header("SENTENCE TRANSFORMER PIPELINE")

        # Tokenize the diagnostic messages.
        features = model.tokenize(TEST_MESSAGES)

        # Move tensors to the model's device.
        features = {
            key: value.to(model.device)
            if isinstance(value, torch.Tensor)
            else value
            for key, value in features.items()
        }

        result["input_ids"] = inspect_tensor(
            "Input token IDs",
            features["input_ids"],
        )

        result["attention_mask"] = inspect_tensor(
            "Attention mask",
            features["attention_mask"],
        )

        # Inspect the model's sequential processing modules.
        with torch.inference_mode():

            for name, module in model.named_children():

                module_type = module.__class__.__name__

                print_header(
                    f"MODULE {name}: {module_type}"
                )

                features = module(features)

                module_result = {
                    "name": name,
                    "type": module_type,
                }

                if "token_embeddings" in features:

                    module_result["token_embeddings"] = (
                        inspect_tensor(
                            "Token embeddings",
                            features["token_embeddings"],
                        )
                    )

                if "sentence_embedding" in features:

                    module_result["sentence_embedding"] = (
                        inspect_tensor(
                            "Sentence embeddings",
                            features["sentence_embedding"],
                        )
                    )

                result["modules"].append(module_result)

        # Inspect actual SentenceTransformer.encode() output.
        raw_tensor = model.encode(
            TEST_MESSAGES,
            batch_size=BATCH_SIZE,
            convert_to_tensor=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )

        result["raw_encode_tensor"] = inspect_tensor(
            "RAW ENCODE TENSOR",
            raw_tensor,
        )

        # Inspect the NumPy output before our postprocessing.
        raw_array = model.encode(
            TEST_MESSAGES,
            batch_size=BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )

        result["raw_encode_numpy"] = inspect_numpy_array(
            "RAW ENCODE NUMPY ARRAY",
            raw_array,
        )

        # Use the actual production encoder.
        embeddings = model_module.encode_texts(
            model,
            TEST_MESSAGES,
            batch_size=BATCH_SIZE,
        )

        result["final_embeddings"] = inspect_final_embeddings(
            embeddings,
            model_module.EXPECTED_DIMENSION,
        )

        return result

    finally:
        del model


# ==================================================
# 4. JINA AUDIT
# ==================================================

def audit_jina():
    """Audit Jina with both task-specific adapters."""

    print_header("JINA EMBEDDINGS V3 PRECISION AUDIT")

    model, tokenizer = jina.load_model(device=DEVICE)
    model.eval()

    try:
        result = {
            "model_name": jina.MODEL_NAME,
            "parameters": inspect_parameter_dtypes(model),
            "adapters": {},
        }

        print(
            "\nRegistered adapters:",
            list(model.peft_config.keys()),
        )

        device = next(model.parameters()).device

        for task in jina.TASKS:

            print_header(f"JINA ADAPTER: {task}")

            model.set_adapter(task)

            encoded = tokenizer(
                TEST_MESSAGES,
                padding=True,
                truncation=True,
                max_length=jina.EXPECTED_MAX_SEQUENCE_LENGTH,
                return_tensors="pt",
            )

            encoded = {
                key: value.to(device)
                for key, value in encoded.items()
            }

            task_result = {
                "input_ids": inspect_tensor(
                    "Input token IDs",
                    encoded["input_ids"],
                ),
                "attention_mask": inspect_tensor(
                    "Attention mask",
                    encoded["attention_mask"],
                ),
            }

            with torch.inference_mode():

                outputs = model(**encoded)

                token_embeddings = outputs.last_hidden_state

                task_result["token_embeddings"] = inspect_tensor(
                    "ENCODER TOKEN EMBEDDINGS",
                    token_embeddings,
                )

                # Reproduce the production mean pooling.
                attention_mask = (
                    encoded["attention_mask"].unsqueeze(-1)
                )

                summed_embeddings = (
                    token_embeddings * attention_mask
                ).sum(dim=1)

                token_counts = (
                    attention_mask.sum(dim=1).clamp(min=1)
                )

                pooled_embeddings = (
                    summed_embeddings / token_counts
                )

                task_result["pooled_embeddings"] = inspect_tensor(
                    "POOLED EMBEDDINGS",
                    pooled_embeddings,
                )

            # Use the actual production encoder.
            embeddings = jina.encode_texts(
                model,
                tokenizer,
                TEST_MESSAGES,
                task=task,
                batch_size=BATCH_SIZE,
            )

            task_result["final_embeddings"] = (
                inspect_final_embeddings(
                    embeddings,
                    jina.EXPECTED_DIMENSION,
                )
            )

            result["adapters"][task] = task_result

        return result

    finally:
        del model
        del tokenizer


# ==================================================
# 5. COMMITBART AUDIT
# ==================================================

def audit_commitbart():
    """Audit CommitBART's message-only encoder pipeline."""

    print_header("COMMITBART PRECISION AUDIT")

    model, tokenizer = commitbart.load_model(device=DEVICE)
    model.eval()

    try:
        result = {
            "model_name": commitbart.MODEL_NAME,
            "parameters": inspect_parameter_dtypes(model),
        }

        device = next(model.parameters()).device

        formatted_texts = [
            f"{commitbart.MESSAGE_MARKER} {text}"
            for text in TEST_MESSAGES
        ]

        encoded = tokenizer(
            formatted_texts,
            padding=True,
            truncation=True,
            max_length=commitbart.EXPECTED_MAX_SEQUENCE_LENGTH,
            return_tensors="pt",
        )

        encoded = {
            key: value.to(device)
            for key, value in encoded.items()
        }

        result["input_ids"] = inspect_tensor(
            "Input token IDs",
            encoded["input_ids"],
        )

        result["attention_mask"] = inspect_tensor(
            "Attention mask",
            encoded["attention_mask"],
        )

        with torch.inference_mode():

            outputs = model.get_encoder()(
                **encoded,
                return_dict=True,
            )

            token_embeddings = outputs.last_hidden_state

            result["token_embeddings"] = inspect_tensor(
                "ENCODER TOKEN EMBEDDINGS",
                token_embeddings,
            )

            # Reuse the production token masking function.
            valid_tokens = commitbart._build_valid_token_mask(
                encoded["input_ids"],
                encoded["attention_mask"],
                tokenizer,
            ).unsqueeze(-1)

            result["valid_token_mask"] = inspect_tensor(
                "VALID TOKEN MASK",
                valid_tokens,
            )

            # Reproduce the production mean pooling.
            summed_embeddings = (
                token_embeddings * valid_tokens
            ).sum(dim=1)

            token_counts = (
                valid_tokens.sum(dim=1).clamp(min=1)
            )

            pooled_embeddings = (
                summed_embeddings / token_counts
            )

            result["pooled_embeddings"] = inspect_tensor(
                "POOLED EMBEDDINGS",
                pooled_embeddings,
            )

        # Use the actual production encoder.
        embeddings = commitbart.encode_texts(
            model,
            tokenizer,
            TEST_MESSAGES,
            batch_size=BATCH_SIZE,
        )

        result["final_embeddings"] = inspect_final_embeddings(
            embeddings,
            commitbart.EXPECTED_DIMENSION,
        )

        return result

    finally:
        del model
        del tokenizer


# ==================================================
# 6. SUMMARY
# ==================================================

def print_summary(results):
    """Display a consolidated comparison."""

    print_header("FINAL PRECISION COMPARISON")

    for name, result in results.items():

        if result.get("status") == "failed":
            print(f"\n{name}: FAILED")
            print(result["error"])
            continue

        print(f"\n{name}")

        parameters = result["parameters"]

        print(
            f"  Parameters: "
            f"{parameters['total_parameters']:,}"
        )

        print(
            f"  Parameter storage: "
            f"{parameters['parameter_storage_mib']:.2f} MiB"
        )

        print(
            "  Parameter dtypes:",
            ", ".join(
                parameters["dtype_distribution"].keys()
            ),
        )

        # Jina adapter-specific results.
        if "adapters" in result:

            for task, adapter in result["adapters"].items():

                print(f"\n  Adapter: {task}")

                print(
                    "    Encoder output:",
                    adapter["token_embeddings"]["dtype"],
                )

                print(
                    "    Pooling output:",
                    adapter["pooled_embeddings"]["dtype"],
                )

                print(
                    "    Final embeddings:",
                    adapter["final_embeddings"]["dtype"],
                )

        # Sentence Transformer results.
        elif "modules" in result:

            for module in result["modules"]:

                module_type = module["type"]

                if "token_embeddings" in module:

                    print(
                        f"  {module_type} token embeddings:",
                        module["token_embeddings"]["dtype"],
                    )

                if "sentence_embedding" in module:

                    print(
                        f"  {module_type} sentence embeddings:",
                        module["sentence_embedding"]["dtype"],
                    )

            print(
                "  Raw encode tensor:",
                result["raw_encode_tensor"]["dtype"],
            )

            print(
                "  Raw NumPy output:",
                result["raw_encode_numpy"]["dtype"],
            )

            print(
                "  Final embeddings:",
                result["final_embeddings"]["dtype"],
            )

        # CommitBART results.
        else:

            print(
                "  Encoder output:",
                result["token_embeddings"]["dtype"],
            )

            print(
                "  Pooling output:",
                result["pooled_embeddings"]["dtype"],
            )

            print(
                "  Final embeddings:",
                result["final_embeddings"]["dtype"],
            )


# ==================================================
# 7. MAIN EXECUTION
# ==================================================

def main():

    if DEVICE == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available.")

    if DEVICE == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = {}

    audits = [
        (
            "MPNet",
            lambda: audit_sentence_transformer(
                mpnet,
                "MPNet",
            ),
        ),
        (
            "Jina Embeddings v3",
            audit_jina,
        ),
        (
            "GTR-T5-large",
            lambda: audit_sentence_transformer(
                gtr_t5,
                "GTR-T5-large",
            ),
        ),
        (
            "CommitBART",
            audit_commitbart,
        ),
    ]

    for name, audit_function in audits:

        try:

            result = audit_function()
            result["status"] = "passed"

            results[name] = result

        except Exception as error:

            print_header(f"{name} AUDIT FAILED")

            print(f"{type(error).__name__}: {error}")

            results[name] = {
                "status": "failed",
                "error": (
                    f"{type(error).__name__}: {error}"
                ),
            }

        finally:

            clear_memory()

            # Save progress after every encoder.
            with REPORT_PATH.open(
                "w",
                encoding="utf-8",
            ) as file:

                json.dump(
                    {
                        "device": DEVICE,
                        "torch_version": str(torch.__version__),
                        "numpy_version": np.__version__,
                        "test_messages": TEST_MESSAGES,
                        "results": results,
                    },
                    file,
                    indent=4,
                )

    print_summary(results)

    passed = sum(
        result["status"] == "passed"
        for result in results.values()
    )

    print_header("AUDIT STATUS")

    print(f"Completed successfully: {passed}/{len(audits)}")
    print(f"Report saved to: {REPORT_PATH}")

    if passed != len(audits):
        raise SystemExit(1)


if __name__ == "__main__":
    main()