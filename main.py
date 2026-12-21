"""Minimal from-scratch agentic RL: one file, two usages.

    python main.py --config configs/train.yaml            # 第二/三章：在线 RL 训练
    python main.py --config configs/train.yaml --rollout  # 第一章：rollout 采样并打印

Training is two processes (chapter 3): the trainer keeps fp32 master weights,
grads and the AdamW state; a spawned rollout worker holds its own bf16 inference
copy. Each step the trainer asks the worker to roll out at the current weight
version, scores the trajectories with the verifiable reward, turns rewards into
GRPO group advantages, forms the advantage-weighted policy loss, back-props,
takes one AdamW step, then packs the new fp32 weights into a shared-memory buffer
(in the inference dtype) so the worker can adopt them. With ``--rollout`` it
only runs a batched rollout and prints the trajectories, without training.

Rollout lives in ``agentic_rl/rollout.py``; the worker process in
``agentic_rl/worker.py``; weight transfer in ``agentic_rl/weight_sync.py``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from dataclasses import replace
from pathlib import Path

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
from agentic_rl.rollout import rollout_batch, rollout_batch_multi_turn
from agentic_rl.task import SYSTEM_PROMPT, build_problems, reward
from agentic_rl.weight_sync import SharedWeightBuffer, build_layout, model_params
from agentic_rl.worker import RolloutWorkerClient

CHECKPOINT_NAME = "model.pt"  # file written into train.save_path / read from train.load_path
METRICS_NAME = "metrics.jsonl"  # file written into train.metrics_path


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

        # Train in `param_dtype` (fp32 master weights by default). The rollout
        # happens in a separate worker process holding its own bf16 copy.
        model_cfg = replace(cfg.model, dtype=cfg.train.param_dtype)
        self.model = load_model(model_cfg)
        if cfg.train.load_path:
            path = Path(cfg.train.load_path) / CHECKPOINT_NAME
            self.model.load_state_dict(torch.load(path, map_location="cpu"))
            print(f"[train] loaded weights from {path}", flush=True)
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
        self.system_prompt = SYSTEM_PROMPT if cfg.agent.enabled else None

        # Per-step metrics: append one JSON object per step to <metrics_path>/metrics.jsonl.
        self._step_index = 0
        self._metrics_fp = None
        if cfg.train.metrics_path:
            metrics_dir = Path(cfg.train.metrics_path)
            metrics_dir.mkdir(parents=True, exist_ok=True)
            self._metrics_fp = open(metrics_dir / METRICS_NAME, "a", encoding="utf-8")

        # Chapter 3: spawn the rollout worker and push the initial weights (v0).
        self.weight_version = 0
        self.layout = build_layout(self.model, dtype=cfg.model.dtype)
        self.buffer = SharedWeightBuffer(self.layout)  # share_memory_ before spawn
        self.client = RolloutWorkerClient(cfg, self.buffer)
        ready = self.client.ready
        if (
            tuple(ready["param_names"]) != self.layout.names
            or int(ready["num_params"]) != self.layout.total_numel
        ):
            raise RuntimeError("worker parameter layout differs from the trainer")
        self._sync_weights()

    def step(self) -> None:
        """One online RL iteration: rollout -> loss -> backward -> optimiser step."""
        cfg = self.cfg
        group = cfg.rollout.group_size
        step_index = self._step_index
        self._step_index += 1
        started = time.perf_counter()

        # Fresh solvable problems each step (only when no curated puzzles are given).
        if not cfg.task.puzzles:
            self.problems = build_problems(cfg, seed=cfg.seed + 1_000_003 * (step_index + 1))

        # 1) Rollout in the worker process, at the version uploaded last step.
        prompts = [p.prompt for p in self.problems]
        trajectories = self.client.rollout(self.weight_version, prompts, self.system_prompt)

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

        # 6) Publish the updated weights to the rollout worker.
        self.weight_version += 1
        self._sync_weights()

        # 7) Append one JSON line of per-step metrics (for plotting) if configured.
        if self._metrics_fp is not None:
            n = len(trajectories)
            record = {
                "step": step_index,
                "reward_mean": sum(rewards) / n,
                "adv_absmean": float(advantages.detach().abs().mean()),
                "loss": float(loss.detach()),
                "tool_rate": sum(1 for t in trajectories if t.meta.get("tool_calls", 0) > 0) / n,
                "mean_turns": sum(t.meta.get("turns", 1) for t in trajectories) / n,
                "num_tokens": int(selection.num_tokens),
                "elapsed_sec": round(time.perf_counter() - started, 3),
                "weight_version": self.weight_version,
            }
            self._metrics_fp.write(json.dumps(record) + "\n")
            self._metrics_fp.flush()

    def _sync_weights(self) -> None:
        """Pack fp32 weights into the shared buffer and push to the worker."""
        self.buffer.pack(model_params(self.model))  # fp32 CUDA -> inference-dtype shared CPU
        ack = self.client.update(self.weight_version)
        if ack.get("version") != self.weight_version:
            raise RuntimeError(f"weight sync version mismatch: {ack}")

    def save(self, directory: str) -> None:
        """Persist the fp32 master weights into ``<directory>/model.pt``."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        path = out / CHECKPOINT_NAME
        torch.save(self.model.state_dict(), path)
        print(f"[save] wrote {path} ({path.stat().st_size / 2**30:.2f} GB)", flush=True)

    def close(self) -> None:
        if getattr(self, "_metrics_fp", None) is not None:
            self._metrics_fp.close()
            self._metrics_fp = None
        client = getattr(self, "client", None)
        if client is not None:
            client.shutdown()


def run_rollout(cfg: Config, tokenizer) -> None:
    """Rollout the countdown task's problems and show the trajectories."""
    print(f"torch {torch.__version__} | cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"device: {torch.cuda.get_device_name(0)}")

    model = load_model(cfg.model)
    if cfg.train.load_path:
        path = Path(cfg.train.load_path) / CHECKPOINT_NAME
        model.load_state_dict(torch.load(path, map_location="cpu"))
        print(f"loaded weights from {path}")
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    system_prompt = SYSTEM_PROMPT if cfg.agent.enabled else None
    prompts = [p.prompt for p in build_problems(cfg)]
    start = time.perf_counter()
    if cfg.agent.enabled:
        trajectories = rollout_batch_multi_turn(
            model, tokenizer, prompts, cfg, system_prompt=system_prompt
        )
    else:
        trajectories = rollout_batch(model, tokenizer, prompts, cfg)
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
        if cfg.agent.enabled:
            print(
                f"turns={traj.meta.get('turns')} tool_calls={traj.meta.get('tool_calls')}"
                f" exprs={traj.meta.get('tool_expressions')}"
            )
            print(f"final: {traj.meta.get('final_text')!r}")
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
    try:
        for _ in range(steps):
            trainer.step()
        if cfg.train.save_path:
            trainer.save(cfg.train.save_path)
    finally:
        trainer.close()

    print("done")


if __name__ == "__main__":
    main()
