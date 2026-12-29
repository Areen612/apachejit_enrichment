"""Investigate the numerical precision of commit message encoders."""

import gc
from collections import Counter

import numpy as np
import torch

from experiment.commit_message_encoding.models import (
    mpnet,
    jina,
    gtr_t5,
    commitbart,
)

DEVICE = "mps"

TEST_MESSAGES = [
    "Fix null pointer exception in the authentication module.",
    "Update documentation and improve error handling.",
    "Refactor database connection management.",
]


def inspect_parameter_dtypes(model):
    """Report the number of model parameters stored in each dtype."""

    dtype_counts = Counter()

    for parameter in model.parameters():
        dtype_counts[str(parameter.dtype)] += parameter.numel()

    total_parameters = sum(dtype_counts.values())

    print("\nMODEL PARAMETER PRECISION")
    print("=" * 65)

    for dtype, count in dtype_counts.items():
        percentage = count / total_parameters * 100

        print(
            f"{dtype}: "
            f"{count:,} parameters "
            f"({percentage:.2f}%)"
        )

    print(f"Total parameters: {total_parameters:,}")
    

def main():
    print("\nMPNET PRECISION AUDIT")
    print("=" * 65)

    model = mpnet.load_model(device=DEVICE)

    inspect_parameter_dtypes(model)


if __name__ == "__main__":
    main()