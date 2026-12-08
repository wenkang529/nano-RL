"""Chapter 6: batched generation and logprob bookkeeping.

Two things make batched rollout tricky and are handled here:

* left padding, because generation reads the last column;
* logprob alignment, because token `t` is scored by the logits at `t - 1`.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Set, Union

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from agentic_rl.config import SamplingConfig
from agentic_rl.model.tokenizer import Messages, encode_batch
from agentic_rl.rollout.generate import GenerationOutput, generate_with_cache


def _to_messages(prompt: Union[str, Messages]) -> Messages:
    if isinstance(prompt, str):
        return [{"role": "user", "content": prompt}]
    return list(prompt)


def batch_generate(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: Sequence[Union[str, Messages]],
    sampling: SamplingConfig,
    group_size: int = 1,
    max_prompt_length: int | None = None,
    enable_thinking: bool | None = None,
    seed: int | None = None,
) -> List[List[Dict]]:
    """Generate `group_size` samples per prompt, all in one batch.

    Returns `result[prompt_idx][sample_idx] = {"tokens", "logprobs", "text",
    "finish_reason"}`. Rows of the same prompt are contiguous in the batch;
    with left padding they do not influence each other's tokens.
    """
    if group_size < 1:
        raise ValueError("group_size must be >= 1")
    device = next(model.parameters()).device

    batch_messages = [_to_messages(p) for p in prompts for _ in range(group_size)]
    encoded = encode_batch(
        batch_messages,
        tokenizer,
        max_length=max_prompt_length,
        enable_thinking=enable_thinking,
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    generator = None
    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)

    output = generate_with_cache(
        model,
        input_ids,
        attention_mask,
        sampling=sampling,
        tokenizer=tokenizer,
        generator=generator,
        pad_token_id=tokenizer.pad_token_id,
    )
    return _group_outputs(output, tokenizer, len(prompts), group_size)


def _group_outputs(
    output: GenerationOutput,
    tokenizer: PreTrainedTokenizerBase,
    num_prompts: int,
    group_size: int,
) -> List[List[Dict]]:
    grouped: List[List[Dict]] = [[] for _ in range(num_prompts)]
    for row in range(num_prompts * group_size):
        prompt_idx = row // group_size
        grouped[prompt_idx].append(
            {
                "tokens": output.tokens[row],
                "logprobs": output.logprobs[row],
                "text": tokenizer.decode(output.tokens[row], skip_special_tokens=True),
                "finish_reason": output.finish_reasons[row],
            }
        )
    return grouped


def compute_logprobs(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Per-token logprobs of the *given* sequence: shape [B, T-1].

    `result[b, t]` is `log p(input_ids[b, t+1] | input_ids[b, :t+1])`, already
    temperature-scaled. No top-k/top-p filtering here: this is the raw policy
    distribution, which is what training wants. Keep the graph if gradients
    are needed; callers decide with `torch.no_grad()`.
    """
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = out.logits[:, :-1].float()
    if temperature != 1.0:
        if temperature <= 0:
            raise ValueError("temperature must be > 0 when computing logprobs")
        logits = logits / temperature
    log_probs = torch.log_softmax(logits, dim=-1)
    targets = input_ids[:, 1:].unsqueeze(-1)
    return log_probs.gather(-1, targets).squeeze(-1)


@torch.no_grad()
def recompute_response_logprobs(
    model: PreTrainedModel,
    prompt_ids: torch.Tensor,
    response_ids: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Re-score a prompt + response with one forward pass.

    Returns logprobs for every response token, shape [B or 1, len(response)].
    Useful as a consistency check against the logprobs recorded during sampling.
    """
    full_ids = torch.cat([prompt_ids, response_ids], dim=-1)
    logprobs = compute_logprobs(model, full_ids, temperature=temperature)
    return logprobs[:, prompt_ids.size(-1) - 1 :]


def _demo() -> None:
    """`python -m agentic_rl.rollout.batch --config configs/debug.yaml`"""
    import argparse
    import dataclasses

    from agentic_rl.config import load_config
    from agentic_rl.model.loader import load_model
    from agentic_rl.model.tokenizer import load_tokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/debug.yaml")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    args = parser.parse_args()
    cfg = load_config(args.config)
    sampling = dataclasses.replace(cfg.sampling, max_new_tokens=args.max_new_tokens)

    tokenizer = load_tokenizer(cfg.model.name_or_path)
    model = load_model(cfg.model)
    prompts = cfg.rollout.prompts[:4]

    grouped = batch_generate(
        model,
        tokenizer,
        prompts,
        sampling,
        group_size=cfg.rollout.group_size,
        max_prompt_length=cfg.rollout.max_prompt_length,
        enable_thinking=cfg.rollout.enable_thinking,
        seed=cfg.seed,
    )
    print(f"prompts: {len(prompts)} x group_size {cfg.rollout.group_size}")
    for prompt_idx, samples in enumerate(grouped):
        print(f"\nprompt {prompt_idx}: {prompts[prompt_idx]!r}")
        for sample_idx, sample in enumerate(samples):
            tokens = sample["tokens"]
            logprobs = sample["logprobs"]
            mean_lp = sum(logprobs) / len(logprobs) if logprobs else 0.0
            print(
                f"  sample {sample_idx}: {len(tokens)} tokens | mean logprob {mean_lp:.3f}"
                f" | finish={sample['finish_reason']} | {sample['text']!r}"
            )


if __name__ == "__main__":
    _demo()
