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


@dataclass
class AgentConfig:
    """Chapter 4: multi-turn tool-using rollout (default on)."""

    enabled: bool = True
    max_turns: int = 3
    max_new_tokens_per_turn: int = 64
    max_sequence_length: int = 1024
    tools: list[str] = field(default_factory=lambda: ["calculator"])


@dataclass
class TaskConfig:
    name: str = "countdown"
    num_numbers: int = 3
    max_number: int = 9
    count: int = 8        # how many solvable problems to generate when `puzzles` is empty
    # Hand-picked problems, each {"numbers": [...], "target": T}. Empty => generate.
    puzzles: list = field(default_factory=list)
    allow_reasoning: bool = False  # reward judges the last "Answer:" line after a scratchpad


@dataclass
class TrainConfig:
    advantage_eps: float = 1e-6
    max_seq_len: int = 4096
    logits_chunk_tokens: int = 1024
    # --- online training / optimizer (chapter 3) ---
    lr: float = 1e-6
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    param_dtype: str = "float32"   # master weights precision for training
    bf16_autocast: bool = True     # run the forward/backward under bf16 autocast
    gradient_checkpointing: bool = True  # trade compute for activation memory
    micro_batch_trajs: int = 0     # trajectories per micro-batch (0 = single batch)
    steps: int = 1                 # online mini-batches to run
    save_path: str = ""            # directory to write model.pt into; empty = skip
    load_path: str = ""            # directory containing model.pt to load; empty = skip
    save_every: int = 0            # also save every N steps (0 = only at end)
    metrics_path: str = ""         # directory to write metrics.jsonl into; empty = off


@dataclass
class WeightSyncConfig:
    """Chapter 3: how updated weights travel to the separate rollout worker."""

    rollout_device: str = "cuda:0"  # rollout/inference worker's device; "cuda:1" to split across GPUs
    startup_timeout_sec: float = 300.0  # model load can be slow
    step_timeout_sec: float = 600.0     # one rollout of group_size * prompts


@dataclass
class EvalConfig:
    """Periodic held-out evaluation for distributed runs (train_dist.py)."""

    enabled: bool = False
    count: int = 64        # fixed held-out problems (same set every evaluation)
    seed: int = 20261215
    every: int = 10        # evaluate every N training steps (plus step 0)
    group_size: int = 4
    greedy: bool = False
    temperature: float = 0.7


@dataclass
class DistConfig:
    """Multi-GPU full-parameter training (torchrun + FSDP2)."""

    cpu_offload: bool = True  # offload FSDP params/grads/Adam states to CPU RAM
    rollout_model_cpu_offload: bool = False  # park the bf16 rollout copy on CPU between rollouts


@dataclass
class Config:
    seed: int = 42
    model: ModelConfig = field(default_factory=ModelConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    weight_sync: WeightSyncConfig = field(default_factory=WeightSyncConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    dist: DistConfig = field(default_factory=DistConfig)


_SECTIONS = {
    "model": ModelConfig,
    "sampling": SamplingConfig,
    "rollout": RolloutConfig,
    "agent": AgentConfig,
    "task": TaskConfig,
    "train": TrainConfig,
    "weight_sync": WeightSyncConfig,
    "eval": EvalConfig,
    "dist": DistConfig,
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
