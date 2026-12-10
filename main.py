"""Minimal from-scratch agentic RL: one file, two usages.

    python main.py --config configs/train.yaml            # 第二/三章：在线 RL 训练
    python main.py --config configs/train.yaml --rollout  # 第一章：rollout 采样并打印

Training is one process, one model: each step rolls out a fresh mini-batch with
the current weights, scores it with the verifiable reward, turns rewards into
GRPO group advantages, forms the advantage-weighted policy loss, back-props,
takes one AdamW step. With ``--rollout`` it only runs a batched rollout and
prints the trajectories, without training.

Rollout lives in ``agentic_rl/rollout.py``; this file only wires model + task +
grpo together and runs the loop (``OnlineTrainer.step``).
"""

from __future__ import annotations

import argparse
import contextlib
import time
from dataclasses import replace

import torch
from torch.nn.utils import clip_grad_norm_

from agentic_rl.config import Config, load_config
from agentic_rl.grpo import (
    GRPOBatch,
    collate_trajectories,
    forward,
    group_advantages,
    policy_loss,
    select_loss_positions,
)
from agentic_rl.model import load_model, load_tokenizer
from agentic_rl.rollout import rollout_batch
from agentic_rl.task import build_problems, reward


def _to_device(batch: GRPOBatch, device: torch.device) -> GRPOBatch:
    return replace(
        batch,
        input_ids=batch.input_ids.to(device),
        attention_mask=batch.attention_mask.to(device),
        position_ids=batch.position_ids.to(device),
        loss_mask=batch.loss_mask.to(device),
        old_logp_grid=batch.old_logp_grid.to(device),
        advantages=batch.advantages.to(device),
    )


class OnlineTrainer:
    """Owns the policy and optimizer; every step is a full online RL iteration."""

    def __init__(self, cfg: Config, tokenizer) -> None:
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.device = torch.device(cfg.model.device)

        # Train in `param_dtype` (fp32 master weights by default); the rollout
        # samples from the same object, so one model is all we need.
        model_cfg = replace(cfg.model, dtype=cfg.train.param_dtype)
        self.model = load_model(model_cfg)
        self.model.train()
        self.model.requires_grad_(True)
        self.model.config.use_cache = False
        if cfg.train.gradient_checkpointing:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            self.params,
            lr=float(cfg.train.lr),
            weight_decay=float(cfg.train.weight_decay),
        )
        self.problems = build_problems(cfg)

    def step(self) -> None:
        """One online RL iteration: rollout -> loss -> backward -> optimiser step."""
        cfg = self.cfg
        group = cfg.rollout.group_size

        # 1) Online rollout with the current weights (no grad).
        self.model.eval()
        with torch.no_grad():
            prompts = [p.prompt for p in self.problems]
            trajectories = rollout_batch(self.model, self.tokenizer, prompts, cfg)

        # 2) Verifiable reward -> GRPO group advantages.
        rewards = [reward(self.problems[t.meta["prompt_index"]], t) for t in trajectories]
        advantages = group_advantages(rewards, group, eps=float(cfg.train.advantage_eps))

        # 3) Align tokens into one right-padded mini-batch.
        batch = _to_device(
            collate_trajectories(
                trajectories,
                group,
                self.tokenizer.pad_token_id,
                int(cfg.train.max_seq_len),
                advantages,
            ),
            self.device,
        )
        selection = select_loss_positions(
            batch.input_ids, batch.loss_mask, batch.old_logp_grid, batch.advantages
        )
        if selection.num_tokens == 0:
            return

        # 4) Forward (with grad) + advantage-weighted policy loss. bf16 autocast
        # auto-casts the heavy matmuls to bf16 (less memory, faster) while the
        # fp32 master weights stay intact; nullcontext means no casting.
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if cfg.train.bf16_autocast and self.device.type == "cuda"
            else contextlib.nullcontext()
        )
        with autocast_ctx:
            new_logprobs = forward(
                self.model,
                batch.input_ids,
                batch.attention_mask,
                batch.position_ids,
                selection,
                temperature=float(cfg.sampling.temperature),
                chunk_tokens=int(cfg.train.logits_chunk_tokens),
            )
        loss = policy_loss(new_logprobs, selection.advantages).sum() / selection.num_tokens

        # 5) Backward + clip + optimizer step.
        loss.backward()
        clip_grad_norm_(self.params, float(cfg.train.grad_clip))
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)  # free grads before the next rollout


def run_rollout(cfg: Config, tokenizer) -> None:
    """Part 1: rollout `cfg.rollout.prompts` and show the trajectories."""
    print(f"torch {torch.__version__} | cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"device: {torch.cuda.get_device_name(0)}")

    model = load_model(cfg.model)
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trajectories = rollout_batch(model, tokenizer, cfg.rollout.prompts, cfg)
    elapsed = time.perf_counter() - start

    num_tokens = sum(len(t.response_ids) for t in trajectories)
    print(
        f"{len(trajectories)} trajectories | {num_tokens} tokens | "
        f"{elapsed:.2f}s | {num_tokens / elapsed:.1f} tok/s"
    )
    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(f"peak memory: {peak:.2f} GB")

    for idx, traj in enumerate(trajectories):
        print("=" * 72)
        print(
            f"traj {idx} | prompt {traj.meta['prompt_index']} sample {traj.meta['group_index']}"
            f" | {traj.meta['finish_reason']} | mean logp {traj.mean_logprob:+.3f}"
        )
        print(f"response: {traj.response_text!r}")
        print(f"loss mask: {''.join(str(m) for m in traj.loss_mask)}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="nano-rl: minimal agentic RL")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--steps", type=int, default=None, help="override train.steps")
    parser.add_argument("--rollout", action="store_true", help="rollout and print instead of training")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    tokenizer = load_tokenizer(cfg.model.name_or_path)

    if args.rollout:
        run_rollout(cfg, tokenizer)
        return

    steps = args.steps if args.steps is not None else int(cfg.train.steps)
    trainer = OnlineTrainer(cfg, tokenizer)
    for _ in range(steps):
        trainer.step()

    print("done")


if __name__ == "__main__":
    main()
