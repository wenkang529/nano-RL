"""Chapters 4 and 5: two hand-written generation loops.

`generate_naive` re-runs the whole prefix at every step; it is deliberately
slow and easy to reason about. `generate_with_cache` keeps the KV cache and
feeds a single token per step. Both share sampling and stopping logic so the
comparison is honest.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Set

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from agentic_rl.config import SamplingConfig
from agentic_rl.model.forward import next_token_logits, sample_next_token


@dataclass
class GenerationOutput:
    """Per-row generated tokens, their logprobs, and why we stopped."""

    tokens: List[List[int]] = field(default_factory=list)
    logprobs: List[List[float]] = field(default_factory=list)
    finish_reasons: List[str] = field(default_factory=list)

    def texts(self, tokenizer: PreTrainedTokenizerBase, skip_special_tokens: bool = True) -> List[str]:
        return [tokenizer.decode(t, skip_special_tokens=skip_special_tokens) for t in self.tokens]


def _resolve_eos_ids(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase | None) -> Set[int]:
    ids: Set[int] = set()
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None and gen_cfg.eos_token_id is not None:
        value = gen_cfg.eos_token_id
        ids.update(value if isinstance(value, (list, tuple)) else [value])
    if tokenizer is not None and tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return ids


def _default_mask(input_ids: torch.Tensor) -> torch.Tensor:
    return torch.ones_like(input_ids, dtype=torch.long)


def _feed_token(
    token: torch.Tensor,
    finished: List[bool],
    pad_token_id: int,
) -> torch.Tensor:
    """Finished rows keep feeding pad so the cache stays legal; output is trimmed."""
    if not any(finished):
        return token
    finished_mask = torch.tensor(finished, device=token.device, dtype=torch.bool)
    return torch.where(finished_mask, torch.full_like(token, pad_token_id), token)


@torch.no_grad()
def generate_naive(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    sampling: SamplingConfig | None = None,
    eos_token_ids: Set[int] | None = None,
    tokenizer: PreTrainedTokenizerBase | None = None,
    generator: torch.Generator | None = None,
    pad_token_id: int = 0,
    verbose: bool = False,
) -> GenerationOutput:
    """Chapter 4: full re-forward every step. O(n^2) but maximally explicit."""
    sampling = sampling or SamplingConfig()
    eos_ids = eos_token_ids if eos_token_ids is not None else _resolve_eos_ids(model, tokenizer)
    attention_mask = _default_mask(input_ids) if attention_mask is None else attention_mask

    batch = input_ids.size(0)
    output = GenerationOutput(tokens=[[] for _ in range(batch)], logprobs=[[] for _ in range(batch)])
    finished = [False] * batch

    for step in range(sampling.max_new_tokens):
        logits = next_token_logits(model, input_ids, attention_mask)
        tokens, logprobs = sample_next_token(logits, sampling, generator)

        for b in range(batch):
            if finished[b]:
                continue
            token = int(tokens[b].item())
            output.tokens[b].append(token)
            output.logprobs[b].append(float(logprobs[b].item()))
            if verbose:
                if tokenizer is not None:
                    print(f"  step {step:>2}: {tokenizer.decode([token])!r} (id={token})")
            if token in eos_ids:
                finished[b] = True

        if all(finished):
            break
        feed = _feed_token(tokens, finished, pad_token_id).unsqueeze(-1)
        input_ids = torch.cat([input_ids, feed], dim=-1)
        attention_mask = torch.cat([attention_mask, torch.ones_like(feed)], dim=-1)

    output.finish_reasons = ["eos" if f else "length" for f in finished]
    return output


@torch.no_grad()
def generate_with_cache(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    sampling: SamplingConfig | None = None,
    eos_token_ids: Set[int] | None = None,
    tokenizer: PreTrainedTokenizerBase | None = None,
    generator: torch.Generator | None = None,
    pad_token_id: int = 0,
    verbose: bool = False,
) -> GenerationOutput:
    """Chapter 5: prefill once, then decode one token at a time with the KV cache."""
    sampling = sampling or SamplingConfig()
    eos_ids = eos_token_ids if eos_token_ids is not None else _resolve_eos_ids(model, tokenizer)
    attention_mask = _default_mask(input_ids) if attention_mask is None else attention_mask

    batch = input_ids.size(0)
    output = GenerationOutput(tokens=[[] for _ in range(batch)], logprobs=[[] for _ in range(batch)])
    finished = [False] * batch

    # Position ids count only real (unmasked) tokens, so left padding is harmless.
    position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0)
    past_key_values = None
    cur_ids, cur_mask, cur_pos = input_ids, attention_mask, position_ids

    for step in range(sampling.max_new_tokens):
        out = model(
            input_ids=cur_ids,
            attention_mask=cur_mask,
            position_ids=cur_pos,
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = out.past_key_values
        tokens, logprobs = sample_next_token(out.logits[:, -1, :], sampling, generator)

        for b in range(batch):
            if finished[b]:
                continue
            token = int(tokens[b].item())
            output.tokens[b].append(token)
            output.logprobs[b].append(float(logprobs[b].item()))
            if verbose:
                if tokenizer is not None:
                    print(f"  step {step:>2}: {tokenizer.decode([token])!r} (id={token})")
            if token in eos_ids:
                finished[b] = True

        if all(finished):
            break
        feed = _feed_token(tokens, finished, pad_token_id)
        cur_ids = feed.unsqueeze(-1)
        cur_mask = torch.cat([cur_mask, torch.ones_like(cur_ids)], dim=-1)
        cur_pos = (cur_mask.cumsum(dim=-1) - 1).clamp(min=0)[:, -1:]

    output.finish_reasons = ["eos" if f else "length" for f in finished]
    return output


def tokens_per_second(output: GenerationOutput, elapsed: float) -> float:
    num_tokens = sum(len(row) for row in output.tokens)
    return num_tokens / elapsed if elapsed > 0 else 0.0


def _demo() -> None:
    """`python -m agentic_rl.rollout.generate --config configs/debug.yaml`"""
    import argparse

    from agentic_rl.config import load_config
    from agentic_rl.model.loader import load_model, resolve_device
    from agentic_rl.model.tokenizer import encode_chat, load_tokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/debug.yaml")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()
    cfg = load_config(args.config)
    sampling = dataclasses.replace(cfg.sampling, max_new_tokens=args.max_new_tokens)

    tokenizer = load_tokenizer(cfg.model.name_or_path)
    model = load_model(cfg.model)
    device = resolve_device(cfg.model.device)

    messages = [{"role": "user", "content": cfg.rollout.prompts[0]}]
    encoded = encode_chat(
        messages,
        tokenizer,
        max_length=cfg.rollout.max_prompt_length,
        enable_thinking=cfg.rollout.enable_thinking,
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    print(f"prompt:\n{encoded['text']}\n")
    for name, fn in [("naive", generate_naive), ("cache", generate_with_cache)]:
        torch.manual_seed(cfg.seed)
        start = time.perf_counter()
        output = fn(
            model,
            input_ids,
            attention_mask,
            sampling=sampling,
            tokenizer=tokenizer,
            pad_token_id=tokenizer.pad_token_id,
        )
        elapsed = time.perf_counter() - start
        text = output.texts(tokenizer)[0]
        speed = tokens_per_second(output, elapsed)
        print(f"[{name}] {len(output.tokens[0])} tokens in {elapsed:.2f}s ({speed:.1f} tok/s)")
        print(f"[{name}] {text!r}\n")


if __name__ == "__main__":
    _demo()
