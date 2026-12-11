"""Turn batched generations into Trajectory objects for later training."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from agentic_rl.config import Config
from agentic_rl.generate import _eos_ids, generate
from agentic_rl.model import encode_batch
from agentic_rl.tools import CalculatorTool, extract_calc_calls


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


# ---------------------------------------------------------------------------
# Chapter 4: multi-turn tool-using rollout
# ---------------------------------------------------------------------------
_THINK_BLOCK = "<think>\n\n</think>\n\n"


def _tool_continuation_ids(
    tokenizer: PreTrainedTokenizerBase,
    observation: str,
    enable_thinking: bool,
    assistant_ended_with_eos: bool,
) -> list[int]:
    """Tokens that turn an assistant turn + observation into the next prompt.

    Must reproduce exactly what the Qwen3 chat template renders after an
    (observation) user turn, including the empty think block when thinking is off.
    """
    text = ""
    if not assistant_ended_with_eos:
        text += "<|im_end|>"
    text += f"\n<|im_start|>user\n{observation}<|im_end|>\n<|im_start|>assistant\n"
    if not enable_thinking:
        text += _THINK_BLOCK
    encoded = tokenizer(text, add_special_tokens=False)
    return list(encoded["input_ids"])


@dataclass
class _RowState:
    prompt: list
    prompt_text: str
    prompt_ids: list
    conv_ids: list
    prompt_index: int
    group_index: int
    response_ids: list = field(default_factory=list)
    logprobs: list = field(default_factory=list)
    loss_mask: list = field(default_factory=list)
    tool_expressions: list = field(default_factory=list)
    finished: bool = False
    finish_reason: str = ""
    final_text: str = ""
    last_assistant_text: str = ""
    turns: int = 0
    tool_calls: int = 0


@torch.no_grad()
def rollout_batch_multi_turn(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    cfg: Config,
    system_prompt: str | None = None,
) -> list[Trajectory]:
    """Sample `group_size` multi-turn tool-using trajectories per prompt.

    Assistant tokens are scored (loss_mask=1); tool-observation / continuation
    tokens are context only (loss_mask=0, logprob=0.0). The flat
    response_ids/logprobs/loss_mask triple feeds the unchanged chapter-2 collate.
    """
    agent = cfg.agent
    if not agent.enabled:
        raise ValueError("rollout_batch_multi_turn requires agent.enabled=true")
    group_size = cfg.rollout.group_size
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id
    eos_ids = _eos_ids(model, tokenizer)
    calculator = CalculatorTool() if "calculator" in agent.tools else None

    rows: list[_RowState] = []
    for prompt_index, prompt in enumerate(prompts):
        messages = (
            [{"role": "system", "content": system_prompt}] if system_prompt else []
        ) + [{"role": "user", "content": prompt}]
        encoded, texts = encode_batch(
            [messages],
            tokenizer,
            max_length=cfg.rollout.max_prompt_length,
            enable_thinking=cfg.rollout.enable_thinking,
        )
        prompt_ids = encoded["input_ids"][0].tolist()
        for group_index in range(group_size):
            rows.append(
                _RowState(
                    prompt=list(messages),
                    prompt_text=texts[0],
                    prompt_ids=list(prompt_ids),
                    conv_ids=list(prompt_ids),
                    prompt_index=prompt_index,
                    group_index=group_index,
                )
            )

    for turn in range(agent.max_turns):
        active = []
        for row in rows:
            if row.finished:
                continue
            if len(row.conv_ids) >= agent.max_sequence_length:
                row.finished = True
                row.finish_reason = "length"
                row.final_text = row.last_assistant_text
                continue
            active.append(row)
        if not active:
            break

        max_len = max(len(row.conv_ids) for row in active)
        input_ids = torch.full((len(active), max_len), pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros_like(input_ids)
        for j, row in enumerate(active):
            seq = torch.tensor(row.conv_ids, dtype=torch.long, device=device)
            input_ids[j, -len(seq):] = seq
            attention_mask[j, -len(seq):] = 1

        sampling = replace(cfg.sampling, max_new_tokens=agent.max_new_tokens_per_turn)
        generator = torch.Generator(device=device)
        generator.manual_seed(cfg.seed + turn * 100_003)
        tokens_batch, logprobs_batch, reasons = generate(
            model, tokenizer, input_ids, attention_mask, sampling, generator
        )

        for j, row in enumerate(active):
            tokens = list(tokens_batch[j])
            logprobs = list(logprobs_batch[j])
            remaining = agent.max_sequence_length - len(row.conv_ids)
            if len(tokens) > remaining:
                tokens = tokens[:remaining]
                logprobs = logprobs[:remaining]
            if not tokens:
                row.finished = True
                row.finish_reason = "length"
                row.final_text = row.last_assistant_text
                continue

            row.turns += 1
            ended_with_eos = tokens[-1] in eos_ids
            row.response_ids.extend(tokens)
            row.logprobs.extend(logprobs)
            masks = [1] * len(tokens)
            if not cfg.rollout.include_eos_in_loss and ended_with_eos:
                masks[-1] = 0
            row.loss_mask.extend(masks)
            assistant_text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
            row.last_assistant_text = assistant_text
            row.conv_ids.extend(tokens)

            calls = extract_calc_calls(assistant_text) if calculator is not None else []
            if calls and row.turns < agent.max_turns:
                observation = f"Calculator result: {calculator.run(calls[0])}"
                continuation = _tool_continuation_ids(
                    tokenizer, observation, cfg.rollout.enable_thinking, ended_with_eos
                )
                row.response_ids.extend(continuation)
                row.logprobs.extend([0.0] * len(continuation))
                row.loss_mask.extend([0] * len(continuation))
                row.conv_ids.extend(continuation)
                row.tool_calls += 1
                row.tool_expressions.append(calls[0])
            else:
                row.finished = True
                row.finish_reason = reasons[j] if not calls else "turn_limit"
                row.final_text = assistant_text

    trajectories: list[Trajectory] = []
    for row in rows:
        if not row.finished:
            row.finished = True
            row.finish_reason = "turn_limit"
            row.final_text = row.last_assistant_text
        trajectories.append(
            Trajectory(
                prompt=row.prompt,
                prompt_text=row.prompt_text,
                prompt_ids=row.prompt_ids,
                response_ids=row.response_ids,
                response_text=tokenizer.decode(row.response_ids, skip_special_tokens=True),
                logprobs=row.logprobs,
                loss_mask=row.loss_mask,
                meta={
                    "prompt_index": row.prompt_index,
                    "group_index": row.group_index,
                    "finish_reason": row.finish_reason,
                    "final_text": row.final_text,
                    "turns": row.turns,
                    "tool_calls": row.tool_calls,
                    "tool_expressions": row.tool_expressions,
                },
            )
        )
    return trajectories
