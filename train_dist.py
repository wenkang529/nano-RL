"""Multi-GPU full-parameter RL: torchrun + FSDP2.

Each rank holds 1/world of the fp32 master weights, grads and Adam states
(offloaded to CPU) plus a full bf16 rollout copy on its GPU. Each step:
data-parallel rollout -> all_gather trajectories -> shared rewards/advantages
-> local micro-batches -> FSDP2 forward/backward -> AdamW -> broadcast weights.

Run:
    torchrun --standalone --nproc_per_node=4 train_dist.py --config configs/countdown_4b.yaml
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import (
    CPUOffloadPolicy,
    MixedPrecisionPolicy,
    OffloadPolicy,
    fully_shard,
)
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

CHECKPOINT_NAME = "model.pt"
METRICS_NAME = "metrics.jsonl"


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


def _untie_lm_head(model: nn.Module) -> None:
    # Untie lm_head from embed_tokens so both can be independent FSDP units.
    model.lm_head.weight = nn.Parameter(model.model.embed_tokens.weight.detach().clone())


class DistributedTrainer:
    def __init__(self, cfg: Config, rank: int, world: int, device: torch.device) -> None:
        self.cfg = cfg
        self.rank = rank
        self.world = world
        self.device = device
        self.tokenizer = load_tokenizer(cfg.model.name_or_path)

        model_cfg = replace(cfg.model, dtype=cfg.train.param_dtype, device=str(device))
        model = load_model(model_cfg)
        model.train()
        model.requires_grad_(True)
        model.config.use_cache = False
        if cfg.train.gradient_checkpointing:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        _untie_lm_head(model)
        if cfg.train.load_path:
            path = Path(cfg.train.load_path) / CHECKPOINT_NAME
            state = torch.load(path, map_location="cpu")
            missing, unexpected = model.load_state_dict(state, strict=False)
            if missing or unexpected:
                raise RuntimeError(
                    f"checkpoint mismatch: missing={missing[:4]} unexpected={unexpected[:4]}"
                )
            if rank == 0:
                print(f"[train] loaded weights from {path}", flush=True)

        mp_policy = (
            MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
            if cfg.train.bf16_autocast
            else MixedPrecisionPolicy()
        )
        offload_policy = (
            CPUOffloadPolicy(pin_memory=True) if cfg.dist.cpu_offload else OffloadPolicy()
        )
        for layer in model.model.layers:
            fully_shard(layer, mp_policy=mp_policy, offload_policy=offload_policy)
        fully_shard(model.model, mp_policy=mp_policy, offload_policy=offload_policy)
        fully_shard(model.lm_head, mp_policy=mp_policy, offload_policy=offload_policy)
        self.model = model
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            self.params, lr=float(cfg.train.lr), weight_decay=float(cfg.train.weight_decay)
        )
        torch.cuda.empty_cache()

        rollout_cfg = replace(cfg.model, dtype=cfg.model.dtype, device=str(device))
        self.rollout_model = load_model(rollout_cfg)
        self.rollout_model.config.use_cache = True
        _untie_lm_head(self.rollout_model)
        if cfg.dist.rollout_model_cpu_offload:
            self.rollout_model.to("cpu")
            torch.cuda.empty_cache()

        self.problems = build_problems(cfg) if cfg.task.puzzles else []
        self.system_prompt = SYSTEM_PROMPT if cfg.agent.enabled else None
        self.eval_problems = (
            build_problems(cfg, count=cfg.eval.count, seed=cfg.eval.seed)
            if cfg.eval.enabled
            else []
        )
        self.weight_version = 0
        self._sync_weights()

        self._metrics_fp = None
        if cfg.train.metrics_path and rank == 0:
            metrics_dir = Path(cfg.train.metrics_path)
            metrics_dir.mkdir(parents=True, exist_ok=True)
            self._metrics_fp = open(metrics_dir / METRICS_NAME, "a", encoding="utf-8")

    # ------------------------------------------------------------------ weights
    def _gather_full(self, param: torch.Tensor) -> torch.Tensor:
        gshape = tuple(param.shape)
        if not gshape or gshape[0] % self.world != 0:
            raise ValueError(f"cannot evenly shard param of shape {gshape} over {self.world} ranks")
        local = param.to_local().to(device=self.device, dtype=torch.bfloat16).contiguous()
        out = torch.empty((self.world, *local.shape), dtype=torch.bfloat16, device=self.device)
        dist.all_gather_into_tensor(out, local)
        return out.view(gshape)

    @torch.no_grad()
    def _sync_weights(self) -> None:
        rparams = dict(self.rollout_model.named_parameters())
        for name, param in self.model.named_parameters():
            rparams[name].copy_(self._gather_full(param))

    # ------------------------------------------------------------------ rollout
    def _rollout(self, prompts: list[str], rollout_cfg: Config) -> list:
        rmodel = self.rollout_model
        if self.cfg.dist.rollout_model_cpu_offload:
            rmodel.to(self.device)
        try:
            if self.cfg.agent.enabled:
                return rollout_batch_multi_turn(
                    rmodel,
                    self.tokenizer,
                    prompts,
                    rollout_cfg,
                    system_prompt=self.system_prompt,
                )
            return rollout_batch(rmodel, self.tokenizer, prompts, rollout_cfg)
        finally:
            if self.cfg.dist.rollout_model_cpu_offload:
                rmodel.to("cpu")
                torch.cuda.empty_cache()

    def _write_metrics(self, record: dict) -> None:
        if self._metrics_fp is not None:
            self._metrics_fp.write(json.dumps(record) + "\n")
            self._metrics_fp.flush()

    # ------------------------------------------------------------------ step
    def step(self, step_index: int) -> None:
        cfg = self.cfg
        group = cfg.rollout.group_size
        started = time.perf_counter()

        if cfg.task.puzzles:
            problems = self.problems
        else:
            problems = build_problems(cfg, seed=cfg.seed + 1_000_003 * (step_index + 1))

        # Data-parallel rollout: each rank samples its slice of prompts.
        my_indices = list(range(self.rank, len(problems), self.world))
        rollout_cfg = replace(
            cfg, seed=cfg.seed + 100_003 * self.rank + 7_919 * step_index
        )
        local_trajs = self._rollout([problems[i].prompt for i in my_indices], rollout_cfg)
        for t in local_trajs:
            t.meta["global_prompt_index"] = my_indices[t.meta["prompt_index"]]

        gathered: list = [None] * self.world
        dist.all_gather_object(gathered, local_trajs)
        all_trajs = sorted(
            [t for part in gathered for t in part],
            key=lambda t: (t.meta["global_prompt_index"], t.meta["group_index"]),
        )
        rewards = [reward(problems[t.meta["global_prompt_index"]], t) for t in all_trajs]
        advantages = group_advantages(rewards, group, eps=float(cfg.train.advantage_eps))

        # Keep this rank's local prompt groups, split into micro-batches.
        slot = {g: k for k, g in enumerate(my_indices)}
        train_trajs, positions = [], []
        for pos, t in enumerate(all_trajs):
            g = t.meta["global_prompt_index"]
            if g in slot:
                t.meta["prompt_index"] = slot[g]
                train_trajs.append(t)
                positions.append(pos)
        local_adv = advantages[torch.tensor(positions, dtype=torch.long)]

        mb_size = int(cfg.train.micro_batch_trajs)
        if mb_size <= 0 or mb_size >= len(train_trajs):
            splits = [list(range(len(train_trajs)))] if train_trajs else [[]]
        else:
            splits = [
                list(range(i, min(i + mb_size, len(train_trajs))))
                for i in range(0, len(train_trajs), mb_size)
            ]
        # FSDP2 requires every rank to make the same number of module calls.
        n_local = torch.tensor([len(splits)], dtype=torch.long)
        dist.all_reduce(n_local, op=dist.ReduceOp.MAX)
        n_micro = int(n_local)

        batches: list = []
        local_tokens = 0
        for idx in range(n_micro):
            ids = splits[idx] if idx < len(splits) else []
            if not ids:
                batches.append(None)
                continue
            micro_trajs = [train_trajs[j] for j in ids]
            micro_adv = local_adv[torch.tensor(ids, dtype=torch.long)]
            batch = _to_device(
                collate_trajectories(
                    micro_trajs,
                    None,
                    self.tokenizer.pad_token_id,
                    int(cfg.train.max_seq_len),
                    micro_adv,
                ),
                self.device,
            )
            selection = select_loss_positions(
                batch.input_ids, batch.loss_mask, batch.old_logp_grid, batch.advantages
            )
            local_tokens += selection.num_tokens
            batches.append((batch, selection))

        tok_count = torch.tensor([local_tokens], dtype=torch.long)
        dist.all_reduce(tok_count, op=dist.ReduceOp.SUM)
        total_tokens = int(tok_count)
        if total_tokens == 0:
            self._sync_weights()
            return

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if cfg.train.bf16_autocast and self.device.type == "cuda"
            else contextlib.nullcontext()
        )
        loss_value = 0.0
        for idx in range(n_micro):
            is_last = idx == n_micro - 1
            item = batches[idx]
            if item is None:
                pad_id = self.tokenizer.pad_token_id
                dummy_ids = torch.tensor([[pad_id, pad_id]], dtype=torch.long, device=self.device)
                batch = GRPOBatch(
                    input_ids=dummy_ids,
                    attention_mask=torch.ones_like(dummy_ids),
                    position_ids=torch.arange(2, device=self.device).unsqueeze(0),
                    loss_mask=torch.tensor([[False, True]], device=self.device),
                    old_logp_grid=torch.zeros(dummy_ids.shape, dtype=torch.float32, device=self.device),
                    advantages=torch.zeros(1, dtype=torch.float32, device=self.device),
                )
                selection = select_loss_positions(
                    batch.input_ids, batch.loss_mask, batch.old_logp_grid, batch.advantages
                )
            else:
                batch, selection = item

            # Pad the selection to the global max so the chunked lm_head loop
            # runs the same number of iterations on every rank.
            max_tokens = torch.tensor([selection.num_tokens], dtype=torch.long)
            dist.all_reduce(max_tokens, op=dist.ReduceOp.MAX)
            target_len = max(int(max_tokens), 1)
            pad = target_len - selection.num_tokens
            if pad > 0:
                def _pad(t: torch.Tensor, value: float = 0) -> torch.Tensor:
                    extra = torch.full((pad, *t.shape[1:]), value, dtype=t.dtype, device=t.device)
                    return torch.cat([t, extra], dim=0)

                def _first(t: torch.Tensor) -> int:
                    return int(t[0]) if t.numel() else 0

                selection = replace(
                    selection,
                    rows=_pad(selection.rows, _first(selection.rows)),
                    target_positions=_pad(selection.target_positions, _first(selection.target_positions)),
                    pred_positions=_pad(selection.pred_positions, _first(selection.pred_positions)),
                    target_ids=_pad(selection.target_ids, _first(selection.target_ids)),
                    old_logprobs=_pad(selection.old_logprobs, 0.0),
                    advantages=_pad(selection.advantages, 0.0),
                )

            # Keep FSDP gradient sync on every micro-batch: no_sync would park
            # a full fp32 grad on GPU instead of accumulating into CPU-offloaded grads.
            self.model.model.set_is_last_backward(is_last)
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
            loss = policy_loss(new_logprobs, selection.advantages).sum() * (self.world / total_tokens)
            loss_value += float(loss.detach())
            loss.backward()
            del new_logprobs, batch, selection

        clip_grad_norm_(self.params, float(cfg.train.grad_clip))
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

        self.weight_version += 1
        self._sync_weights()

        if self._metrics_fp is not None:
            n = len(all_trajs)
            by_group: dict[int, list[float]] = {}
            for t, r in zip(all_trajs, rewards):
                by_group.setdefault(t.meta["global_prompt_index"], []).append(r)
            mixed = sum(1 for rs in by_group.values() if 0 < sum(rs) < len(rs))
            record = {
                "step": step_index,
                "reward_mean": sum(rewards) / n,
                "mixed_group_frac": mixed / len(by_group),
                "adv_absmean": float(advantages.detach().abs().mean()),
                "loss": loss_value,
                "num_tokens": total_tokens,
                "resp_tokens_mean": sum(len(t.response_ids) for t in all_trajs) / n,
                "trunc_rate": sum(1 for t in all_trajs if t.meta.get("finish_reason") == "length") / n,
                "tool_rate": sum(1 for t in all_trajs if t.meta.get("tool_calls", 0) > 0) / n,
                "mean_turns": sum(t.meta.get("turns", 1) for t in all_trajs) / n,
                "elapsed_sec": round(time.perf_counter() - started, 3),
                "weight_version": self.weight_version,
            }
            self._write_metrics(record)
            print(
                f"[step {step_index}] reward={record['reward_mean']:.3f} "
                f"mixed={record['mixed_group_frac']:.2f} loss={record['loss']:.4f} "
                f"tokens={total_tokens} elapsed={record['elapsed_sec']:.1f}s",
                flush=True,
            )

    # ------------------------------------------------------------------ eval
    @torch.no_grad()
    def evaluate(self, step: int) -> None:
        cfg = self.cfg
        if not cfg.eval.enabled:
            return
        eval_cfg = replace(
            cfg,
            seed=cfg.eval.seed + 100_003 * self.rank,
            rollout=replace(cfg.rollout, group_size=cfg.eval.group_size),
            sampling=replace(
                cfg.sampling,
                greedy=bool(cfg.eval.greedy),
                temperature=0.0 if cfg.eval.greedy else float(cfg.eval.temperature),
            ),
        )
        my_indices = list(range(self.rank, len(self.eval_problems), self.world))
        prompts = [self.eval_problems[i].prompt for i in my_indices]
        trajs = self._rollout(prompts, eval_cfg)
        local_rewards = [
            reward(self.eval_problems[my_indices[t.meta["prompt_index"]]], t)
            for t in trajs
        ]
        gathered: list = [None] * self.world
        dist.all_gather_object(gathered, local_rewards)
        all_r = [r for part in gathered for r in part]
        mean = sum(all_r) / len(all_r) if all_r else 0.0
        if self._metrics_fp is not None:
            self._write_metrics({"step": step, "eval_reward": mean, "eval_samples": len(all_r)})
            print(f"[eval step {step}] reward={mean:.3f} samples={len(all_r)}", flush=True)

    # ------------------------------------------------------------------ save
    @torch.no_grad()
    def save(self, directory: str) -> None:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        state = {}
        for name, param in self.model.named_parameters():
            full = self._gather_full(param)
            if self.rank == 0:
                state[name] = full.cpu()
        if self.rank == 0:
            path = out / CHECKPOINT_NAME
            torch.save(state, path)
            print(f"[save] wrote {path} ({path.stat().st_size / 2**30:.2f} GB)", flush=True)

    def close(self) -> None:
        if self._metrics_fp is not None:
            self._metrics_fp.close()
            self._metrics_fp = None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="nano-rl: 4-GPU FSDP2 trainer")
    parser.add_argument("--config", default="configs/countdown_4b.yaml")
    parser.add_argument("--steps", type=int, default=None, help="override train.steps")
    args = parser.parse_args(argv)

    rank = int(os.environ.get("RANK", "-1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    world = int(os.environ.get("WORLD_SIZE", "-1"))
    if min(rank, local_rank, world) < 0:
        raise SystemExit(
            "launch with: torchrun --standalone --nproc_per_node=4 train_dist.py "
            "--config configs/countdown_4b.yaml"
        )
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "8")))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group("cpu:gloo,cuda:nccl")
    try:
        cfg = load_config(args.config)
        trainer = DistributedTrainer(cfg, rank, world, device)
        steps = args.steps if args.steps is not None else int(cfg.train.steps)
        if cfg.eval.enabled:
            trainer.evaluate(0)
        try:
            for step_index in range(steps):
                trainer.step(step_index)
                if cfg.eval.enabled and (step_index + 1) % int(cfg.eval.every) == 0:
                    trainer.evaluate(step_index + 1)
                if (
                    cfg.train.save_path
                    and int(cfg.train.save_every) > 0
                    and (step_index + 1) % int(cfg.train.save_every) == 0
                ):
                    trainer.save(cfg.train.save_path)
            if cfg.train.save_path:
                trainer.save(cfg.train.save_path)
        finally:
            trainer.close()
        if rank == 0:
            print("done", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
