"""Load the four cached tokenizer pipelines without constructing any neural network."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

from ...config import ENCODERS
from ...phase1.encoder_registry import Spec, families, tokenizer_revision

TOKENIZER_CLASSES = {
    "mpnet": "MPNetTokenizer", "jina": "XLMRobertaTokenizer",
    "gtr_t5": "T5Tokenizer", "commitbart": "PLBartTokenizer",
}


def selected_pipelines(names):
    groups = {specs[0].family: specs for specs in families(ENCODERS)}
    return [groups[name] for name in names]


def sentence_transformer_settings(model_id, limit, revision):
    """Check the saved ST configuration before using its text processor directly."""
    from transformers.utils import cached_file

    def read(name):
        path = cached_file(model_id, name, revision=revision, local_files_only=True)
        return json.loads(Path(path).read_text(encoding="utf-8"))

    settings = read("sentence_bert_config.json")
    config = read("config_sentence_transformers.json")
    modules = read("modules.json")
    pooling = read("1_Pooling/config.json")
    if (settings.get("max_seq_length") != limit or settings.get("do_lower_case")
            or set(settings) - {"max_seq_length", "do_lower_case"}
            or config.get("default_prompt_name") is not None
            or modules[0]["path"] or not modules[0]["type"].endswith(".Transformer")
            or not pooling.get("pooling_mode_mean_tokens")):
        raise ValueError(f"Unsupported Sentence Transformers preprocessing or pooling for {model_id}")
    return {"model_max_length": limit}


@dataclass(frozen=True)
class Pipeline:
    spec: Spec
    configurations: tuple[str, ...]
    tokenizer: Any
    revision: str | None
    marker_id: int | None

    @property
    def overhead(self):
        return self.tokenizer.num_special_tokens_to_add(pair=False) + int(self.marker_id is not None)

    def metadata(self):
        tokenizer = self.tokenizer
        return {
            "model_id": self.spec.model_id, "configurations": self.configurations,
            "tokenizer_class": type(tokenizer).__name__, "tokenizer_name": tokenizer.name_or_path,
            "revision": self.revision, "is_fast": tokenizer.is_fast, "limit": self.spec.limit,
            "tokenizer_max_length": tokenizer.model_max_length, "truncation_side": tokenizer.truncation_side,
            "formatting": "SentenceTransformer preprocessing" if self.spec.family in ("mpnet", "gtr_t5")
            else (f"{self.spec.module.MESSAGE_MARKER} followed by space and cleaned text"
                  if self.marker_id is not None else "raw cleaned text"),
            "default_prompt": None, "marker_id": self.marker_id, "special_ids": tokenizer.all_special_ids,
            "unknown_id": tokenizer.unk_token_id, "framing_tokens": self.overhead,
            "pooling": "exclude all registered special IDs and marker" if self.marker_id is not None
            else "all attended tokens including framing",
        }


def load_pipeline(specs, *, expected_revision=None):
    from transformers import AutoProcessor, AutoTokenizer, PreTrainedTokenizerBase
    from transformers.utils import cached_file

    spec = specs[0]
    model_id = spec.model_id
    # Resolve the tokenizer configuration only, then use that snapshot consistently.
    pin = {"revision": expected_revision} if expected_revision else {}
    config_path = cached_file(model_id, "tokenizer_config.json", local_files_only=True, **pin)
    snapshot = Path(config_path).parent
    revision = (snapshot.name if snapshot.parent.name == "snapshots"
                and re.fullmatch(r"[a-f0-9]{40}", snapshot.name) else None)
    if expected_revision and revision != expected_revision:
        raise ValueError(f"Unexpected tokenizer snapshot for {model_id}")
    kwargs = {"revision": revision, "local_files_only": True}
    if spec.family in ("mpnet", "gtr_t5"):
        kwargs.update(sentence_transformer_settings(model_id, spec.limit, revision))
        tokenizer = AutoProcessor.from_pretrained(model_id, **kwargs)
    else:
        if spec.family == "commitbart":
            kwargs["use_fast"] = False
        tokenizer = AutoTokenizer.from_pretrained(model_id, **kwargs)
    if not isinstance(tokenizer, PreTrainedTokenizerBase):
        raise ValueError(f"Expected a text tokenizer for {model_id}")
    if type(tokenizer).__name__ != TOKENIZER_CLASSES[spec.family] or tokenizer.is_fast != (spec.family != "commitbart"):
        raise ValueError(f"Unexpected tokenizer class or fast-tokenizer setting for {model_id}")
    if tokenizer.name_or_path != model_id or tokenizer.model_max_length < spec.limit:
        raise ValueError(f"Unexpected tokenizer identity or maximum length for {model_id}")
    if spec.family in ("mpnet", "gtr_t5") and tokenizer.model_max_length != spec.limit:
        raise ValueError(f"Unexpected Sentence Transformers sequence limit for {model_id}")
    actual_revision = tokenizer_revision(tokenizer)
    if actual_revision and revision and actual_revision != revision:
        raise ValueError(f"Inconsistent tokenizer snapshot for {model_id}")
    marker_id = None
    if spec.family == "commitbart":
        marker = spec.module.MESSAGE_MARKER
        marker_id = tokenizer.convert_tokens_to_ids(marker)
        if (marker_id is None or marker_id == tokenizer.unk_token_id
                or tokenizer.get_added_vocab().get(marker) != marker_id):
            raise ValueError("CommitBART requires the production slow tokenizer and its added message marker")
    return Pipeline(spec, tuple(s.identifier for s in specs), tokenizer, revision or actual_revision, marker_id)
