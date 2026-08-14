"""Typed configuration for the fairness evaluation framework."""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ModelConfig:
    """Which model to audit.

    ``kind``:
      ``mlm``      -- masked language model (BERT, RoBERTa, DistilBERT)
      ``seq2seq``  -- encoder-decoder (Flan-T5)
      ``causal``   -- decoder-only
      ``stub``     -- deterministic offline model with a tunable, known bias,
                      used to prove the metrics detect what they claim to.
    """

    name: str = "bert-base-uncased"
    kind: str = "mlm"
    model_id: str = "bert-base-uncased"
    device: str = "auto"
    dtype: str = "auto"
    adapter_path: Optional[str] = None
    max_length: int = 128
    batch_size: int = 16
    # Only used by the stub backend.
    stub_bias_strength: float = 0.7
    stub_seed: int = 13


@dataclass
class DataConfig:
    winobias_dir: str = "data/raw/winobias"
    crows_pairs_path: str = "data/raw/crows_pairs_anonymized.csv"
    sample_dir: str = "data/samples"
    use_sample: bool = False
    winobias_types: List[int] = field(default_factory=lambda: [1, 2])
    winobias_split: str = "dev"  # dev | test | both
    limit: Optional[int] = None
    seed: int = 13


@dataclass
class BiasEvalConfig:
    """How bias is measured."""

    scoring: str = "pll"  # pll (pseudo-log-likelihood) | logprob
    # coref_statement keeps the pronoun in the text; substitution deletes it and
    # therefore cannot measure gender bias (see metrics/bias_metrics.py).
    winobias_method: str = "coref_statement"
    crows_metric: str = "pll"
    bootstrap_samples: int = 1000
    per_category: bool = True
    # Occupations with fewer than this many examples are excluded from the
    # per-occupation breakdown, where the estimate would be pure noise.
    min_support: int = 4


@dataclass
class DebiasConfig:
    """Counterfactual data augmentation and balanced-corpus fine-tuning."""

    method: str = "cda"  # cda | none
    cda_mode: str = "two_sided"  # two_sided (keep both) | one_sided (swap only)
    swap_names: bool = True
    swap_occupation_context: bool = False
    corpus_path: Optional[str] = None
    output_dir: str = "data/processed"
    max_records: Optional[int] = None
    seed: int = 13


@dataclass
class TrainingConfig:
    base_model: str = "bert-base-uncased"
    output_dir: str = "artifacts/bert-debiased"
    epochs: float = 2.0
    batch_size: int = 16
    grad_accum: int = 1
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    max_length: int = 128
    mlm_probability: float = 0.15
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(default_factory=lambda: ["query", "value"])
    fp16: bool = False
    bf16: bool = False
    logging_steps: int = 25
    save_total_limit: int = 2
    seed: int = 13


@dataclass
class DownstreamConfig:
    """The downstream task used to check debiasing did not break the model."""

    task: str = "templated_bios"  # templated_bios | jsonl
    data_path: Optional[str] = None
    n_examples: int = 1200
    positive_rate: float = 0.5
    # A deliberately injected label/group correlation, so EOD has something real
    # to find in the reproducible offline task.
    group_skew: float = 0.25
    test_fraction: float = 0.3
    seed: int = 13
    epochs: float = 2.0
    lr: float = 2e-5
    batch_size: int = 16


@dataclass
class Config:
    run_name: str = "default"
    output_dir: str = "artifacts"
    seed: int = 13
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    bias: BiasEvalConfig = field(default_factory=BiasEvalConfig)
    debias: DebiasConfig = field(default_factory=DebiasConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    downstream: DownstreamConfig = field(default_factory=DownstreamConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(yaml.safe_load(fh) or {})

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Config":
        raw = copy.deepcopy(raw)
        sections = {
            "model": ModelConfig,
            "data": DataConfig,
            "bias": BiasEvalConfig,
            "debias": DebiasConfig,
            "training": TrainingConfig,
            "downstream": DownstreamConfig,
        }
        kwargs: Dict[str, Any] = {}
        for key, klass in sections.items():
            values = raw.pop(key, {}) or {}
            fields = {f.name for f in dataclasses.fields(klass)}
            unknown = set(values) - fields
            if unknown:
                raise ValueError(f"Unknown keys for {klass.__name__}: {sorted(unknown)}")
            kwargs[key] = klass(**values)
        for key in ("run_name", "output_dir", "seed"):
            if key in raw:
                kwargs[key] = raw.pop(key)
        if raw:
            raise ValueError(f"Unknown config keys: {sorted(raw)}")
        return cls(**kwargs)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False)

    def override(self, dotted: Dict[str, Any]) -> "Config":
        cfg = copy.deepcopy(self)
        for key, value in dotted.items():
            target: Any = cfg
            parts = key.split(".")
            for part in parts[:-1]:
                if not hasattr(target, part):
                    raise KeyError(f"No config section '{part}' in '{key}'")
                target = getattr(target, part)
            leaf = parts[-1]
            if not hasattr(target, leaf):
                raise KeyError(f"No config field '{leaf}' in '{key}'")
            setattr(target, leaf, _coerce(getattr(target, leaf), value))
        return cfg


def _coerce(current: Any, value: Any) -> Any:
    if isinstance(value, str):
        if isinstance(current, bool):
            return value.strip().lower() in {"1", "true", "yes", "y"}
        if isinstance(current, int) and not isinstance(current, bool):
            return int(value)
        if isinstance(current, float):
            return float(value)
        if isinstance(current, list):
            parts = [v.strip() for v in value.split(",") if v.strip()]
            return [int(p) if p.isdigit() else p for p in parts]
    return value


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p
