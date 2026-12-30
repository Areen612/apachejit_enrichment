"""Bind Phase 1 diagnostics to the production wrappers and their tokenizers."""

import gc
import re
from collections import Counter
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import torch

from ..config import ENCODERS


@dataclass(frozen=True)
class Spec:
    identifier: str
    family: str
    adapter: str | None = None

    @property
    def module(self):
        return import_module(f"..models.{self.family}", package=__package__)

    @property
    def dimension(self):
        return self.module.EXPECTED_DIMENSION

    @property
    def limit(self):
        return self.module.EXPECTED_MAX_SEQUENCE_LENGTH

    @property
    def model_id(self):
        return self.module.MODEL_NAME

    def format_input(self, text):
        if self.family == "commitbart":
            return f"{self.module.MESSAGE_MARKER} {text}"
        return text


REGISTRY = {
    name: Spec(name, "jina", name.removeprefix("jina_")) if name.startswith("jina_")
    else Spec(name, name)
    for name in ENCODERS
}


def families(selected):
    """Keep both Jina tasks together, even for interleaved CLI selections."""
    groups = {}
    for name in selected:
        spec = REGISTRY[name]
        groups.setdefault(spec.family, []).append(spec)
    return groups.values()


def synchronize(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def release(device):
    gc.collect()
    if device != "cpu":
        try:
            synchronize(device)
        finally:
            getattr(torch, device).empty_cache()


def tokenizer_revision(tokenizer):
    """Use a unique HF snapshot hash only when the loaded vocabulary exposes it."""
    hashes = set()
    for name, value in tokenizer.init_kwargs.items():
        if name.endswith("_file") and isinstance(value, str):
            parts = Path(value).parts
            if "snapshots" in parts:
                index = parts.index("snapshots") + 1
                if index < len(parts) and re.fullmatch(r"[a-f0-9]{40}", parts[index]):
                    hashes.add(parts[index])
    if len(hashes) == 1:
        return hashes.pop()
    if hashes:
        return None
    return tokenizer.init_kwargs.get("_commit_hash")


class Encoder:
    """One family at a time. Only the active configuration changes between adapters."""

    def __init__(self, spec, device, *, revision=None):
        self.revision = revision
        self.spec = spec
        self.device = device
        self.model = self.tokenizer = None

    def load(self):
        kwargs = {"revision": self.revision} if self.revision else {}
        loaded = self.spec.module.load_model(device=self.device, **kwargs)
        if self.spec.family in ("jina", "commitbart"):
            self.model, self.tokenizer = loaded
        else:
            self.model = loaded
            self.tokenizer = loaded.tokenizer
        if next(self.model.parameters()).device.type != self.device:
            raise RuntimeError(f"Model did not load on {self.device}")
        if self.spec.family == "jina":
            if self.model.config.hidden_size != self.spec.dimension:
                raise ValueError("Unexpected Jina hidden size")
            if self.tokenizer.model_max_length < self.spec.limit:
                raise ValueError("Jina tokenizer limit is below the configured limit")
        if self.spec.family == "commitbart":
            if self.model.config.max_position_embeddings < self.spec.limit:
                raise ValueError("CommitBART position limit is below the configured limit")
            if self.marker_id == self.tokenizer.unk_token_id:
                raise ValueError("Missing CommitBART message marker")

    def activate(self, spec):
        if self.spec.family != spec.family:
            raise ValueError("Cannot switch model families without reloading")
        self.spec = spec
        if spec.adapter:
            self.model.set_adapter(spec.adapter)

    def close(self):
        self.model = self.tokenizer = None
        release(self.device)

    @property
    def marker_id(self):
        if self.spec.family == "commitbart":
            return self.tokenizer.convert_tokens_to_ids(self.spec.module.MESSAGE_MARKER)
        return None

    def format_input(self, text):
        return self.spec.format_input(text)

    def token_ids(self, text, *, truncate=False):
        """Use the ST input module, including any default prompt, for ST checkpoints."""
        formatted = self.format_input(text)
        options = {"truncation": truncate, "max_length": self.spec.limit if truncate else None}
        if self.spec.family in ("mpnet", "gtr_t5"):
            prompt = self.model.prompts.get(self.model.default_prompt_name)
            features = self.model.preprocess([formatted], prompt=prompt, processing_kwargs={"text": options})
            return features["input_ids"][0].tolist()
        return self.tokenizer(formatted, padding=False, **options)["input_ids"]

    def encode(self, texts, batch_size):
        kwargs = {"texts": list(texts), "batch_size": batch_size}
        if self.spec.family in ("commitbart", "jina"):
            kwargs.update(tokenizer=self.tokenizer, max_length=self.spec.limit)
        if self.spec.adapter:
            kwargs["task"] = self.spec.adapter
        return self.spec.module.encode_texts(self.model, **kwargs)

    def metadata(self):
        spec = self.spec
        tokenizer = self.tokenizer
        params = Counter()
        for parameter in self.model.parameters():
            params[str(parameter.dtype)] += parameter.numel()
        config = self.model.config
        metadata = {
            "model_id": spec.model_id, "model_revision": getattr(config, "_commit_hash", None),
            "tokenizer": tokenizer.name_or_path, "tokenizer_type": type(tokenizer).__name__,
            "tokenizer_revision": tokenizer_revision(tokenizer),
            "tokenizer_max_length": tokenizer.model_max_length,
            "truncation_side": tokenizer.truncation_side,
            "dimension": spec.dimension, "limit": spec.limit, "adapter": spec.adapter,
            "parameters_by_dtype": dict(params), "output": "NumPy float32, L2 normalized in float32",
            "license": None,
        }
        if spec.adapter:
            metadata.update(
                adapters_loaded=list(self.model.peft_config), adapter_subfolder=spec.adapter,
                adapter_revision=None, pooling="attention-masked mean including special tokens",
                formatting="raw cleaned text",
            )
        elif spec.family == "commitbart":
            metadata.update(pooling="encoder mean excluding registered special IDs and message marker",
                            formatting=f"{spec.module.MESSAGE_MARKER} followed by space and cleaned text")
        else:
            metadata.update(pooling="SentenceTransformer pipeline",
                            modules=[type(module).__name__ for module in self.model.children()],
                            formatting="SentenceTransformer preprocessing",
                            default_prompt=self.model.prompts.get(self.model.default_prompt_name))
        return metadata
