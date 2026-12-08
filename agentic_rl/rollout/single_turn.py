"""Chapter 7: single-turn rollouts -> Trajectory objects.

This is the boundary between "text generation" and "RL data". After this
module, a completion is no longer a string: it is ids + logprobs + a loss mask
that later parts will feed into advantage estimation and GRPO.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Union

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from agentic_rl.config import Config
from agentic_rl.model.tokenizer import Messages, encode_chat
from agentic_rl.rollout.batch import batch_generate
from agentic_rl.rollout.generate import generate_with_cache
from agentic_rl.rollout.trajectory import Trajectory


def _build_trajectory(
    prompt: Messages,
    prompt_text: str,
    prompt_ids: List[int],
    sample: Dict,
    tokenizer: PreTrainedTokenizerBase,
    cfg: Config,
    extra_meta: Dict | None = None,
) -> Trajectory:
    response_ids: List[int] = sample["tokens"]
    loss_mask = [1] * len(response_ids)
    if (
        not cfg.rollout.include_eos_in_loss
        and response_ids
        and response_ids[-1] == tokenizer.eos_token_id
    ):
        loss_mask[-1] = 0

    meta = {"finish_reason": sample["finish_reason"], "model": cfg.model.name_or_path}
    if extra_meta:
        meta.update(extra_meta)

    return Trajectory(
        prompt=list(prompt),
        prompt_text=prompt_text,
        prompt_ids=list(prompt_ids),
        response_ids=response_ids,
        response_text=tokenizer.decode(response_ids, skip_special_tokens=True),
        logprobs=sample["logprobs"],
        loss_mask=loss_mask,
        meta=meta,
    )


@torch.no_grad()
def rollout(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt: Union[str, Messages],
    cfg: Config,
    seed: int | None = None,
) -> Trajectory:
    """Sample one trajectory for one prompt (no padding, batch size 1)."""
    messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else list(prompt)
    encoded = encode_chat(
        messages,
        tokenizer,
        max_length=cfg.rollout.max_prompt_length,
        enable_thinking=cfg.rollout.enable_thinking,
    )
    device = next(model.parameters()).device
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    generator = torch.Generator(device=device)
    generator.manual_seed(cfg.seed if seed is None else seed)

    output = generate_with_cache(
        model,
        input_ids,
        attention_mask,
        sampling=cfg.sampling,
        tokenizer=tokenizer,
        generator=generator,
        pad_token_id=tokenizer.pad_token_id,
    )
    sample = {
        "tokens": output.tokens[0],
        "logprobs": output.logprobs[0],
        "finish_reason": output.finish_reasons[0],
    }
    return _build_trajectory(
        messages,
        encoded["text"],
        encoded["input_ids"][0].tolist(),
        sample,
        tokenizer,
        cfg,
    )


@torch.no_grad()
def rollout_batch(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: Sequence[Union[str, Messages]],
    cfg: Config,
    seed: int | None = None,
) -> List[Trajectory]:
    """Sample `group_size` trajectories per prompt in one batched pass."""
    grouped = batch_generate(
        model,
        tokenizer,
        prompts,
        cfg.sampling,
        group_size=cfg.rollout.group_size,
        max_prompt_length=cfg.rollout.max_prompt_length,
        enable_thinking=cfg.rollout.enable_thinking,
        seed=cfg.seed if seed is None else seed,
    )

    trajectories: List[Trajectory] = []
    for prompt_idx, (prompt, samples) in enumerate(zip(prompts, grouped)):
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else list(prompt)
        encoded = encode_chat(
            messages,
            tokenizer,
            max_length=cfg.rollout.max_prompt_length,
            enable_thinking=cfg.rollout.enable_thinking,
        )
        prompt_ids = encoded["input_ids"][0].tolist()
        for sample_idx, sample in enumerate(samples):
            trajectories.append(
                _build_trajectory(
                    messages,
                    encoded["text"],
                    prompt_ids,
                    sample,
                    tokenizer,
                    cfg,
                    extra_meta={"prompt_index": prompt_idx, "group_index": sample_idx},
                )
            )
    return trajectories
