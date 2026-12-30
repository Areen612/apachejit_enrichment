"""Settings for commit-message representation experiments."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"
SAMPLE = OUTPUTS / "samples/apachejit_commit_messages_preprocessed_sample_150.parquet"
OUTPUT_DIR = OUTPUTS / "experiments/commit_message_encoding/phase1"
PROJECTS = 15
PER_PROJECT = 10
FULL_ROWS = 106_674

ENCODERS = ("mpnet", "jina_classification", "jina_text_matching", "gtr_t5", "commitbart")
INVESTIGATIONS = ("tokenizer", "empty_messages", "long_messages", "benchmark", "embedding_validation")
TOKENIZERS = tuple(dict.fromkeys("jina" if name.startswith("jina_") else name for name in ENCODERS))
AUDIT_DIR = OUTPUT_DIR.parent / "phase2/tokenizer_audit"
PHASE1_REFERENCE = OUTPUT_DIR / "20261229T135924Z-acc444ce"
THRESHOLDS = (64, 128, 256, 384, 512, 768, 1024, 2048, 4096, 8192)


@dataclass(frozen=True)
class AuditConfig:
    dataset: Path = OUTPUTS / "apachejit_commit_messages_preprocessed.parquet"
    output_dir: Path = AUDIT_DIR
    tokenizers: tuple[str, ...] = TOKENIZERS
    batch_size: int = 256
    longest: int = 30
    thresholds: tuple[int, ...] = THRESHOLDS
    phase1_dir: Path = PHASE1_REFERENCE

    def __post_init__(self):
        if (not self.tokenizers or len(set(self.tokenizers)) != len(self.tokenizers)
                or not set(self.tokenizers) <= set(TOKENIZERS)):
            raise ValueError(f"Choose distinct tokenizers from {TOKENIZERS}")
        if type(self.batch_size) is not int or not 1 <= self.batch_size <= 4096:
            raise ValueError("batch size must be between 1 and 4096")
        if type(self.longest) is not int or not 1 <= self.longest <= FULL_ROWS:
            raise ValueError("longest must be between 1 and the dataset size")
        if (not self.thresholds or any(type(n) is not int or n <= 0 for n in self.thresholds)
                or tuple(sorted(set(self.thresholds))) != self.thresholds):
            raise ValueError("thresholds must be positive, distinct and increasing")


@dataclass(frozen=True)
class Config:
    encoders: tuple[str, ...] = ENCODERS
    investigations: tuple[str, ...] = INVESTIGATIONS
    device: str = "mps"
    batch_sizes: tuple[int, ...] = (4,)
    warmups: int = 1
    repeats: int = 3
    memory_interval: float = 0.05
    output_dir: Path = OUTPUT_DIR
    # A single diagnostic input may exceed the production limit by 32 tokens.
    max_probe_tokens: int = 8224
    min_available_bytes: int = 2 * 1024**3
    norm_atol: float = 1e-5
    repeat_atol: float = 1e-4
    repeat_rtol: float = 1e-3

    def __post_init__(self):
        for name, choices in (("encoders", ENCODERS), ("investigations", INVESTIGATIONS)):
            selected = getattr(self, name)
            if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(choices):
                raise ValueError(f"Choose distinct {name} from {choices}")
        if "embedding_validation" in self.investigations and "benchmark" not in self.investigations:
            raise ValueError("embedding_validation requires benchmark to generate the sample embeddings")
        if self.device not in ("cpu", "mps", "cuda"):
            raise ValueError("device must be cpu, mps or cuda")
        if (not self.batch_sizes or len(set(self.batch_sizes)) != len(self.batch_sizes)
                or any(type(size) is not int or not 1 <= size <= PROJECTS * PER_PROJECT
                       for size in self.batch_sizes)):
            raise ValueError("batch sizes must be distinct integers between 1 and 150")
        if type(self.warmups) is not int or self.warmups < 0:
            raise ValueError("warmups must be a nonnegative integer")
        if type(self.repeats) is not int or self.repeats < 1:
            raise ValueError("repeats must be a positive integer")
        if not isfinite(self.memory_interval) or self.memory_interval <= 0:
            raise ValueError("memory interval must be positive and finite")
        if not 1 <= self.max_probe_tokens <= 8224 or self.min_available_bytes < 0:
            raise ValueError("invalid long-message safety limits")
        if any(not isfinite(t) or t <= 0 for t in (self.norm_atol, self.repeat_atol, self.repeat_rtol)):
            raise ValueError("tolerances must be positive and finite")


@dataclass(frozen=True)
class ValidationConfig:
    stage: str = "compare"
    hierarchy: str | None = None
    dataset: Path = AuditConfig().dataset
    phase1_dir: Path = PHASE1_REFERENCE
    audit_dir: Path = AUDIT_DIR / "20261230T112025Z-ff243d8c"
    output_dir: Path = AUDIT_DIR.parent / "chunking_validation"
    inference: Config = Config(batch_sizes=(1, 4, 8, 16), repeats=2)
    validation_batch: int = 4
    evidence: tuple[Path, ...] = ()

    def __post_init__(self):
        if self.stage not in ("compare", "validate", "benchmark", "readiness"):
            raise ValueError("Unknown Phase 2.2 stage")
        if self.hierarchy not in ("default", "custom", None):
            raise ValueError("Unknown hierarchy")
        if self.stage != "compare" and not self.hierarchy:
            raise ValueError("Supply --hierarchy after researcher review")
        if len(self.evidence) != (3 if self.stage == "readiness" else 0):
            raise ValueError("Only readiness requires --evidence COMPARE VALIDATE BENCHMARK")
        sizes = self.inference.batch_sizes
        if (tuple(sorted(sizes)) != sizes or max(sizes) > 16 or not 1 <= self.validation_batch <= 4
                or self.inference.warmups > 5 or self.inference.repeats > 5
                or self.inference.min_available_bytes < 1024**3 or self.inference.memory_interval < 0.01):
            raise ValueError("Use increasing candidate sizes up to 16, validation batch 1-4, "
                             "up to 5 warmups/repeats, at least 1 GiB reserve and interval >= 0.01s")
