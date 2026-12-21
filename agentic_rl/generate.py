"""Token sampling and a KV-cache generation loop."""

from __future__ import annotations

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from agentic_rl.config import SamplingConfig


def sample_next_token(
    logits: torch.Tensor,
    cfg: SamplingConfig,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (token_ids [B], logprobs [B]) from next-token logits [B, V].

    The logprob is taken from the same truncated distribution we sampled from.
    """
    if cfg.greedy or cfg.temperature == 0.0:
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        tokens = logprobs.argmax(dim=-1)
        return tokens, logprobs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)

    scaled = logits.float() / cfg.temperature

    if cfg.top_k and cfg.top_k > 0:
        k = min(cfg.top_k, scaled.size(-1))
        kth = torch.topk(scaled, k, dim=-1).values[..., -1:]
        scaled = scaled.masked_fill(scaled < kth, float("-inf"))

    if cfg.top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, dim=-1, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        remove = sorted_probs.cumsum(dim=-1) - sorted_probs > cfg.top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        scaled = torch.full_like(scaled, float("-inf")).scatter(-1, sorted_idx, sorted_logits)

    logprobs = torch.log_softmax(scaled, dim=-1)
    tokens = torch.multinomial(logprobs.exp(), 1, generator=generator).squeeze(-1)
    return tokens, logprobs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)


def _eos_ids(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> set[int]:
    ids: set[int] = set()
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None and gen_cfg.eos_token_id is not None:
        value = gen_cfg.eos_token_id
        ids.update(value if isinstance(value, (list, tuple)) else [value])
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return ids


@torch.no_grad()
def generate(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    sampling: SamplingConfig,
    generator: torch.Generator | None = None,
) -> tuple[list[list[int]], list[list[float]], list[str]]:
    """Prefill once, then decode one token per step with the KV cache.

    Returns per-row (tokens, logprobs, finish_reasons).
    """
    eos_ids = _eos_ids(model, tokenizer)
    pad_id = tokenizer.pad_token_id
    batch = input_ids.size(0)
    tokens_out: list[list[int]] = [[] for _ in range(batch)]
    logprobs_out: list[list[float]] = [[] for _ in range(batch)]
    finished = [False] * batch

    # Position ids count only real tokens, so left padding is harmless.
    cur_ids, cur_mask = input_ids, attention_mask
    cur_pos = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0)
    past = None

    for _ in range(sampling.max_new_tokens):
        out = model(
            input_ids=cur_ids,
            attention_mask=cur_mask,
            position_ids=cur_pos,
            past_key_values=past,
            use_cache=True,
        )
        past = out.past_key_values
        tokens, logprobs = sample_next_token(out.logits[:, -1, :], sampling, generator)

        for b in range(batch):
            if finished[b]:
                continue
            t = int(tokens[b])
            tokens_out[b].append(t)
            logprobs_out[b].append(float(logprobs[b]))
            if t in eos_ids:
                finished[b] = True

        if all(finished):
            break
        feed = tokens
        if any(finished):
            # Finished rows keep feeding pad so the cache stays consistent.
            done = torch.tensor(finished, device=tokens.device)
            feed = torch.where(done, torch.full_like(tokens, pad_id), tokens)
        cur_ids = feed.unsqueeze(-1)
        cur_mask = torch.cat([cur_mask, torch.ones_like(cur_ids)], dim=-1)
        cur_pos = (cur_mask.cumsum(dim=-1) - 1).clamp(min=0)[:, -1:]

    reasons = ["eos" if f else "length" for f in finished]
    return tokens_out, logprobs_out, reasons
