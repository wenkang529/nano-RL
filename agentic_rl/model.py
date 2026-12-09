"""Tokenizer, model loading and chat encoding."""

from __future__ import annotations

from pathlib import Path

import torch
import transformers
from packaging.version import parse as parse_version
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

from agentic_rl.config import ModelConfig

_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}

# transformers 5 renamed the keyword `torch_dtype` to `dtype`.
_DTYPE_KW = "dtype" if parse_version(transformers.__version__) >= parse_version("5.0.0") else "torch_dtype"


def load_tokenizer(name_or_path: str) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(
        name_or_path, local_files_only=Path(name_or_path).is_dir()
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Generation reads the last column, so padding must go on the left.
    tokenizer.padding_side = "left"
    return tokenizer


def load_model(cfg: ModelConfig) -> AutoModelForCausalLM:
    # Keep the console clean: the per-weight loading progress bar is pure noise.
    hf_logging.disable_progress_bar()
    model = AutoModelForCausalLM.from_pretrained(
        cfg.name_or_path,
        attn_implementation=cfg.attn_implementation,
        local_files_only=Path(cfg.name_or_path).is_dir(),
        **{_DTYPE_KW: _DTYPES[cfg.dtype]},
    )
    model.to(cfg.device)
    model.eval()
    model.requires_grad_(False)
    return model


def _render(tokenizer: AutoTokenizer, messages: list[dict], enable_thinking: bool) -> str:
    return tokenizer.apply_chat_template(
        list(messages),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def encode_chat(
    messages: list[dict],
    tokenizer: AutoTokenizer,
    max_length: int | None = None,
    enable_thinking: bool = False,
) -> tuple[dict, str]:
    text = _render(tokenizer, messages, enable_thinking)
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        truncation=max_length is not None,
        max_length=max_length,
        return_tensors="pt",
    )
    return dict(encoded), text


def encode_batch(
    batch_messages: list[list[dict]],
    tokenizer: AutoTokenizer,
    max_length: int | None = None,
    enable_thinking: bool = False,
) -> tuple[dict, list[str]]:
    texts = [_render(tokenizer, messages, enable_thinking) for messages in batch_messages]
    encoded = tokenizer(
        texts,
        add_special_tokens=False,
        padding=True,
        truncation=max_length is not None,
        max_length=max_length,
        return_tensors="pt",
    )
    return dict(encoded), texts
