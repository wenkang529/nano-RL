"""Chapter 3: from logits to a token, with temperature / top-k / top-p.

The rule that bites most people: when sequences are left-padded, the *last*
column is the next-token position, even for shorter rows. We make that
assumption explicit here and keep it everywhere.
"""

from __future__ import annotations

from typing import Tuple

import torch
from transformers import PreTrainedModel

from agentic_rl.config import SamplingConfig


def next_token_logits(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Forward the full sequence and return logits for the next token: [B, V].

    Requires left padding (see `load_tokenizer`), so the final column is a real
    token for every row.
    """
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    if attention_mask is not None:
        if not bool(attention_mask[:, -1].all()):
            raise ValueError("next_token_logits expects left-padded input; last column has padding")
    return out.logits[:, -1, :]


def sample_next_token(
    logits: torch.Tensor,
    cfg: SamplingConfig,
    generator: torch.Generator | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample one token per row. Returns (token_ids [B], logprobs [B]).

    The returned logprob is taken from the *same* distribution we sampled
    from (temperature and truncation applied). That matters later: in RL the
    stored logprob must match the policy that produced the token.
    """
    if cfg.greedy or cfg.temperature == 0.0:
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        tokens = logprobs.argmax(dim=-1)
        return tokens, logprobs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)

    scaled = logits.float() / cfg.temperature

    if cfg.top_k and cfg.top_k > 0:
        k = min(cfg.top_k, scaled.size(-1))
        kth_value = torch.topk(scaled, k, dim=-1).values[..., -1:]
        scaled = scaled.masked_fill(scaled < kth_value, float("-inf"))

    if cfg.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, dim=-1, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = sorted_probs.cumsum(dim=-1)
        # Keep the first token that crosses the threshold, drop the rest.
        remove = cumulative - sorted_probs > cfg.top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        scaled = torch.full_like(scaled, float("-inf")).scatter(-1, sorted_indices, sorted_logits)

    logprobs = torch.log_softmax(scaled, dim=-1)
    probs = logprobs.exp()
    tokens = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
    return tokens, logprobs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)


def _demo() -> None:
    """`python -m agentic_rl.model.forward --config configs/debug.yaml`"""
    import argparse

    from agentic_rl.config import load_config
    from agentic_rl.model.loader import load_model, resolve_device
    from agentic_rl.model.tokenizer import encode_chat, load_tokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/debug.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    tokenizer = load_tokenizer(cfg.model.name_or_path)
    model = load_model(cfg.model)
    messages = [{"role": "user", "content": "What is 17 * 24? Answer with the number only."}]
    encoded = encode_chat(
        messages,
        tokenizer,
        max_length=cfg.rollout.max_prompt_length,
        enable_thinking=cfg.rollout.enable_thinking,
    )
    input_ids = encoded["input_ids"].to(resolve_device(cfg.model.device))
    attention_mask = encoded["attention_mask"].to(input_ids.device)

    logits = next_token_logits(model, input_ids, attention_mask)
    probs = torch.softmax(logits.float(), dim=-1)
    top_probs, top_ids = probs.topk(5, dim=-1)

    print(f"logits shape: {tuple(logits.shape)}")
    print("top-5 next tokens:")
    for prob, token_id in zip(top_probs[0].tolist(), top_ids[0].tolist()):
        token = tokenizer.decode([token_id])
        print(f"  id={token_id:>6}  p={prob:.4f}  {token!r}")

    tokens, logprobs = sample_next_token(logits, cfg.sampling)
    print(f"sampled token: {tokenizer.decode([tokens.item()])!r} (logprob={logprobs.item():.4f})")


if __name__ == "__main__":
    _demo()
