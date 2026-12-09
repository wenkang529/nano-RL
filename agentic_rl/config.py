"""Typed configuration loaded from a YAML file."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    name_or_path: str = "models/Qwen3-0.6B"
    dtype: str = "bfloat16"
    device: str = "cuda"
    attn_implementation: str = "sdpa"


@dataclass
class SamplingConfig:
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 20
    greedy: bool = False


@dataclass
class RolloutConfig:
    group_size: int = 2
    enable_thinking: bool = False
    include_eos_in_loss: bool = True
    max_prompt_length: int = 2048
    prompts: list[str] = field(default_factory=list)


@dataclass
class Config:
    seed: int = 42
    model: ModelConfig = field(default_factory=ModelConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)


_SECTIONS = {
    "model": ModelConfig,
    "sampling": SamplingConfig,
    "rollout": RolloutConfig,
}


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    sections = {name: _SECTIONS[name](**raw.pop(name, {}) or {}) for name in _SECTIONS}
    # Dataclass constructors reject unknown keys, so typos fail loudly for free.
    cfg = Config(**sections, **raw)
    set_seed(cfg.seed)
    return cfg


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
