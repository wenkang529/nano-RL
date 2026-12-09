"""Turn batched generations into Trajectory objects for later training."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from agentic_rl.config import Config
from agentic_rl.generate import generate
from agentic_rl.model import encode_batch


@dataclass
class Trajectory:
    """One completion: ids + logprobs + a loss mask, all aligned to the response."""

    prompt: list[dict]
    prompt_text: str
    prompt_ids: list[int]
    response_ids: list[int]
    response_text: str
    logprobs: list[float]
    loss_mask: list[int]
    meta: dict = field(default_factory=dict)

    @property
    def mean_logprob(self) -> float:
        return sum(self.logprobs) / len(self.logprobs) if self.logprobs else 0.0


def rollout_batch(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    cfg: Config,
) -> list[Trajectory]:
    """Sample `group_size` completions per prompt in one batched pass."""
    device = next(model.parameters()).device
    group = cfg.rollout.group_size
    messages = [[{"role": "user", "content": p}] for p in prompts for _ in range(group)]

    encoded, texts = encode_batch(
        messages,
        tokenizer,
        max_length=cfg.rollout.max_prompt_length,
        enable_thinking=cfg.rollout.enable_thinking,
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    generator = torch.Generator(device=device)
    generator.manual_seed(cfg.seed)
    tokens, logprobs, reasons = generate(
        model, tokenizer, input_ids, attention_mask, cfg.sampling, generator
    )

    trajectories: list[Trajectory] = []
    for i, msgs in enumerate(messages):
        response_ids = tokens[i]
        loss_mask = [1] * len(response_ids)
        if (
            not cfg.rollout.include_eos_in_loss
            and response_ids
            and response_ids[-1] == tokenizer.eos_token_id
        ):
            loss_mask[-1] = 0
        # Drop left padding to store only the real prompt ids.
        prompt_ids = input_ids[i][attention_mask[i].bool()].tolist()
        trajectories.append(
            Trajectory(
                prompt=msgs,
                prompt_text=texts[i],
                prompt_ids=prompt_ids,
                response_ids=response_ids,
                response_text=tokenizer.decode(response_ids, skip_special_tokens=True),
                logprobs=logprobs[i],
                loss_mask=loss_mask,
                meta={
                    "prompt_index": i // group,
                    "group_index": i % group,
                    "finish_reason": reasons[i],
                },
            )
        )
    return trajectories
