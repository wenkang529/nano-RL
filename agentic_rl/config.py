"""Typed configuration for the whole framework.

Everything is a plain dataclass so that `dataclasses.asdict` is enough to
serialize a config, and every knob has a sensible default. YAML files only
need to override what they care about.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class ModelConfig:
    """Where the model comes from and how it is loaded."""

    name_or_path: str = "Qwen/Qwen3-0.6B"
    dtype: str = "bfloat16"
    device: str = "cuda"
    attn_implementation: str = "sdpa"


@dataclass
class SamplingConfig:
    """Decoding-time knobs. Shared by every generation path."""

    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 20
    greedy: bool = False

    def __post_init__(self) -> None:
        if self.max_new_tokens <= 0:
            raise ValueError("sampling.max_new_tokens must be positive")
        if self.temperature < 0:
            raise ValueError("sampling.temperature must be >= 0")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("sampling.top_p must be in (0, 1]")
        if self.top_k < -1:
            raise ValueError("sampling.top_k must be >= -1 (use -1/0 to disable)")


@dataclass
class RolloutConfig:
    """How many trajectories to sample and how to mark the loss."""

    group_size: int = 2
    # Qwen3 thinks by default; turn it off for short, cheap part-1 experiments.
    enable_thinking: bool = False
    # Whether the final EOS counts toward the loss mask.
    include_eos_in_loss: bool = True
    max_prompt_length: int = 2048
    # Optional demo prompts. If empty, `rollout/demo.py` falls back to builtins.
    prompts: List[str] = field(default_factory=list)


@dataclass
class Config:
    seed: int = 42
    log_level: str = "INFO"
    output_dir: str = "outputs/debug"
    model: ModelConfig = field(default_factory=ModelConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        path = Path(path)
        with path.open("r", encoding="utf-8") as f:
            raw: Dict[str, Any] = yaml.safe_load(f) or {}
        return cls.from_dict(raw, source=str(path))

    @classmethod
    def from_dict(cls, raw: Dict[str, Any], source: str = "<dict>") -> "Config":
        raw = dict(raw)
        section_types = {
            "model": ModelConfig,
            "sampling": SamplingConfig,
            "rollout": RolloutConfig,
        }
        sections = {}
        for name, klass in section_types.items():
            sub = raw.pop(name, {}) or {}
            sections[name] = _build_dataclass(klass, sub, f"{source}:{name}")
        return cls(**sections, **_check_unknown(cls, raw, source))

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)


def _build_dataclass(klass: type, values: Dict[str, Any], where: str) -> Any:
    return klass(**_check_unknown(klass, values, where))


def _check_unknown(klass: type, values: Dict[str, Any], where: str) -> Dict[str, Any]:
    """Fail loudly on typos instead of silently dropping config keys."""
    if not dataclasses.is_dataclass(klass):
        return values
    known = {f.name for f in dataclasses.fields(klass)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown config keys at {where}: {sorted(unknown)}")
    return values


def set_seed(seed: int) -> None:
    """Seed python/torch/numpy. Kept here so every entry point behaves the same."""
    import random

    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # numpy is optional for the core framework
        pass
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str | Path) -> Config:
    cfg = Config.from_yaml(path)
    set_seed(cfg.seed)
    return cfg
