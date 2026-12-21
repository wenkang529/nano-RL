"""Part 2 math: group advantages, aligned batches and the masked policy loss.

The whole chapter 2 pipeline is a handful of pure functions:

    rewards --group_advantages--> A
    trajectories + A --collate_trajectories--> a right-padded GRPOBatch
    GRPOBatch --select_loss_positions--> the exact (row, position) token slots
    slots --forward--> log pi(token) under the *current* weights
    log pi, A --policy_loss--> per-token loss

Nothing here knows about the rollout or the model; `main.py` wires it together.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import torch
from transformers import PreTrainedModel


@dataclass
class GRPOBatch:
    """Right-padded prompt+response sequences with everything the loss needs."""

    input_ids: torch.Tensor          # [N, T] long
    attention_mask: torch.Tensor     # [N, T] long
    position_ids: torch.Tensor       # [N, T] long, counts only real tokens
    loss_mask: torch.Tensor          # [N, T] bool, True at scored target positions
    old_logp_grid: torch.Tensor      # [N, T] float32, the sampled logprob at each slot
    advantages: torch.Tensor         # [N] float32


@dataclass
class LossSelection:
    """The flattened set of tokens that actually enter the loss."""

    rows: torch.Tensor              # [M] which sequence each token belongs to
    target_positions: torch.Tensor  # [M] full-sequence index k of the scored token
    pred_positions: torch.Tensor    # [M] index k-1 whose hidden state predicts it
    target_ids: torch.Tensor        # [M] the token to score
    old_logprobs: torch.Tensor      # [M] float32, sampled logprob
    advantages: torch.Tensor        # [M] float32, broadcast from the row

    @property
    def num_tokens(self) -> int:
        return self.rows.numel()


# ---------------------------------------------------------------------------
# Advantage
# ---------------------------------------------------------------------------
def group_advantages(
    rewards: Sequence[float] | torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """GRPO advantage: ``A_i = (R_i - mean_group) / (std_group + eps)``.

    A group whose rewards are all equal has zero variance; there is no signal
    about which sample was better, so every advantage in it is set to 0.
    """
    eps = float(eps)  # a YAML value like `1e-6` arrives as a str; coerce defensively
    values = torch.as_tensor(rewards, dtype=torch.float32)
    if values.numel() % group_size != 0:
        raise ValueError(
            f"{values.numel()} rewards is not divisible by group_size={group_size}"
        )
    grouped = values.view(-1, group_size)
    mean = grouped.mean(dim=1, keepdim=True)
    std = grouped.std(dim=1, unbiased=False, keepdim=True)
    advantage = torch.where(std > 0, (grouped - mean) / (std + eps), torch.zeros_like(grouped))
    return advantage.view(-1)


# ---------------------------------------------------------------------------
# Alignment: scatter response tokens onto the full prompt+response sequence
# ---------------------------------------------------------------------------
def collate_trajectories(
    trajectories: Sequence,
    group_size: int | None,
    pad_token_id: int,
    max_seq_len: int,
    advantages: torch.Tensor | None = None,
) -> GRPOBatch:
    """Right-pad ``prompt_ids + response_ids`` and place old logprobs at targets.

    For response token ``j`` of a trajectory, the scored position is
    ``k = len(prompt_ids) + j`` (predicted from ``k - 1``). ``loss_mask`` and
    ``old_logp_grid`` are written at ``k``; prompt and pad positions stay empty.

    ``group_size`` (optional) checks that trajectories are grouped in blocks of
    ``group_size`` sharing one ``meta['prompt_index']``; pass ``None`` for an
    arbitrary subset (e.g. a micro-batch split mid-group).
    """
    n = len(trajectories)
    if advantages is None:
        advantages = torch.zeros(n, dtype=torch.float32)
    elif advantages.numel() != n:
        raise ValueError(f"expected {n} advantages, got {advantages.numel()}")
    if group_size is not None and n % group_size != 0:
        raise ValueError(f"{n} trajectories is not divisible by group_size={group_size}")

    lengths = [len(t.prompt_ids) + len(t.response_ids) for t in trajectories]
    max_len = max(lengths)
    if max_len > max_seq_len:
        worst = lengths.index(max_len)
        raise ValueError(
            f"trajectory {worst} has {max_len} tokens, exceeds train.max_seq_len={max_seq_len}"
        )

    input_ids = torch.full((n, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((n, max_len), dtype=torch.long)
    loss_mask = torch.zeros((n, max_len), dtype=torch.bool)
    old_logp_grid = torch.zeros((n, max_len), dtype=torch.float32)

    for b, traj in enumerate(trajectories):
        if group_size is not None and group_size > 1:
            expected_prompt = b // group_size
            meta_prompt = traj.meta.get("prompt_index")
            if meta_prompt is not None and meta_prompt != expected_prompt:
                raise ValueError(
                    f"trajectory {b} has prompt_index={meta_prompt}, expected {expected_prompt}"
                )
        response = list(traj.response_ids)
        if len(traj.logprobs) != len(response) or len(traj.loss_mask) != len(response):
            raise ValueError(f"trajectory {b} has misaligned response/logprobs/loss_mask")

        prompt_len = len(traj.prompt_ids)
        total = prompt_len + len(response)
        input_ids[b, :total] = torch.tensor(list(traj.prompt_ids) + response, dtype=torch.long)
        attention_mask[b, :total] = 1
        for j, (logprob, keep) in enumerate(zip(traj.logprobs, traj.loss_mask)):
            if not keep:
                continue
            k = prompt_len + j
            loss_mask[b, k] = True
            old_logp_grid[b, k] = float(logprob)

    position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0)
    return GRPOBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        loss_mask=loss_mask,
        old_logp_grid=old_logp_grid,
        advantages=advantages.detach().float(),
    )


def select_loss_positions(
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    old_logp_grid: torch.Tensor,
    advantages: torch.Tensor,
) -> LossSelection:
    """Flatten a [N, T] mask into the [M] tokens that contribute to the loss."""
    rows, target_positions = loss_mask.nonzero(as_tuple=True)
    return LossSelection(
        rows=rows,
        target_positions=target_positions,
        pred_positions=target_positions - 1,
        target_ids=input_ids[rows, target_positions],
        old_logprobs=old_logp_grid[rows, target_positions],
        advantages=advantages[rows],
    )


# ---------------------------------------------------------------------------
# Current-model logprobs and the loss
# ---------------------------------------------------------------------------
def forward(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    selection: LossSelection,
    temperature: float,
    chunk_tokens: int = 1024,
) -> torch.Tensor:
    """Logprob of each selected token under ``model`` (shape [M], float32).

    We never materialize the ``[N, T, V]`` logits: run the decoder once, gather
    the hidden states that predict the scored tokens, then apply ``lm_head`` in
    chunks. Gradients flow unless the caller wraps this in ``torch.no_grad()``.
    """
    hidden_states = model.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=False,
    ).last_hidden_state
    selected = hidden_states[selection.rows, selection.pred_positions]

    pieces: List[torch.Tensor] = []
    total = selected.size(0)
    for start in range(0, total, chunk_tokens):
        chunk = selected[start : start + chunk_tokens]
        logits = model.lm_head(chunk).float()
        if temperature != 1.0:
            logits = logits / temperature
        log_probs = torch.log_softmax(logits, dim=-1)
        targets = selection.target_ids[start : start + chunk_tokens]
        pieces.append(log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1))
    return torch.cat(pieces, dim=0)


def policy_loss(
    new_logprobs: torch.Tensor,
    advantages: torch.Tensor,
) -> torch.Tensor:
    """Per-token policy-gradient loss, shape [M]: ``-A * log pi(token)``.

    This is the masked GRPO objective in its simplest form. Summing over the
    selected tokens and dividing by their count gives the scalar

        loss = -(sum_i A_i * log pi(token_i)) / M

    whose gradient (part 3) raises the logprob of tokens that came from
    above-average trajectories and lowers it for below-average ones. Prompt and
    padding tokens never enter, because they are not in the selection. A
    zero-advantage group contributes exactly nothing.
    """
    return -(new_logprobs * advantages)
