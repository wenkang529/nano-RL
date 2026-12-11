"""Rollout worker process: owns a frozen bf16 inference copy of the policy.

Protocol (plain dicts over spawn queues):
    trainer -> worker: {"type": "update", "version"}
                       {"type": "rollout", "version", "prompts", "system_prompt"}
                       {"type": "shutdown"}
    worker -> trainer: {"type": "ready", "pid", "device", "num_params", "param_names"}
                       {"type": "update_ack", "version"}
                       {"type": "rollouts", "version", "trajectories"}
                       {"type": "error", "traceback"}

The only weight path between the two processes is the shared-memory buffer in
``weight_sync.py``; the queues carry small messages only (never CUDA tensors).
"""

from __future__ import annotations

import dataclasses
import os
import queue as queue_module
import time
import traceback

import torch
import torch.multiprocessing as mp

from agentic_rl.config import Config, set_seed
from agentic_rl.model import load_model, load_tokenizer
from agentic_rl.rollout import rollout_batch, rollout_batch_multi_turn
from agentic_rl.weight_sync import SharedWeightBuffer, model_params


def rollout_worker_main(cfg, command_queue, result_queue, buffer) -> None:
    try:
        set_seed(cfg.seed)
        # Its own inference model: same arch, dtype = cfg.model.dtype (usually bf16),
        # which is also the shared buffer dtype, so the copy is bf16 -> bf16.
        model_cfg = dataclasses.replace(cfg.model, device=cfg.weight_sync.rollout_device)
        tokenizer = load_tokenizer(cfg.model.name_or_path)
        model = load_model(model_cfg)
        model.config.use_cache = True
        params = model_params(model)

        if tuple(buffer.layout.names) != tuple(params):
            raise RuntimeError("worker parameter names differ from the trainer layout")
        num_params = int(sum(p.numel() for p in params.values()))
        print(
            f"[worker] ready pid={os.getpid()} device={model_cfg.device} "
            f"params={num_params / 1e6:.1f}M",
            flush=True,
        )
        result_queue.put(
            {
                "type": "ready",
                "pid": os.getpid(),
                "device": str(model_cfg.device),
                "num_params": num_params,
                "param_names": list(params),
            }
        )

        version = 0
        while True:
            try:
                command = command_queue.get(timeout=5)
            except queue_module.Empty:
                if os.getppid() == 1:  # parent died: do not linger as an orphan
                    break
                continue
            kind = command.get("type")
            if kind == "shutdown":
                break

            if kind == "update":
                buffer.unpack_into(params)  # shared buffer -> worker model
                if torch.device(model_cfg.device).type == "cuda":
                    torch.cuda.synchronize(model_cfg.device)
                version = int(command["version"])
                result_queue.put({"type": "update_ack", "version": version})
                print(f"[worker] applied v{version}", flush=True)
                continue

            if kind == "rollout":
                requested = int(command["version"])
                if requested != version:
                    raise RuntimeError(
                        f"version mismatch: worker at v{version}, "
                        f"rollout requested v{requested}"
                    )
                if cfg.agent.enabled:
                    trajectories = rollout_batch_multi_turn(
                        model,
                        tokenizer,
                        command["prompts"],
                        cfg,
                        system_prompt=command.get("system_prompt"),
                    )
                else:
                    trajectories = rollout_batch(model, tokenizer, command["prompts"], cfg)
                result_queue.put(
                    {"type": "rollouts", "version": version, "trajectories": trajectories}
                )
                continue

            raise ValueError(f"unknown command type: {kind!r}")
    except BaseException:
        try:
            result_queue.put({"type": "error", "traceback": traceback.format_exc()})
        except Exception:
            pass
        raise


class RolloutWorkerClient:
    """Trainer-side handle: spawn the worker, send commands, collect replies."""

    def __init__(self, cfg: Config, buffer: SharedWeightBuffer) -> None:
        self.cfg = cfg
        self.ctx = mp.get_context("spawn")
        self.command_queue = self.ctx.Queue()
        self.result_queue = self.ctx.Queue()
        self.process = self.ctx.Process(
            target=rollout_worker_main,
            args=(cfg, self.command_queue, self.result_queue, buffer),
            daemon=False,
        )
        self.closed = False
        self.process.start()
        try:
            self.ready = self._recv(self.cfg.weight_sync.startup_timeout_sec)
            if self.ready.get("type") != "ready":
                raise RuntimeError(f"unexpected startup message: {self.ready.get('type')}")
        except BaseException:
            self.shutdown()
            raise

    def _recv(self, timeout: float) -> dict:
        deadline = time.perf_counter() + float(timeout)
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise TimeoutError("timed out waiting for the rollout worker")
            try:
                message = self.result_queue.get(timeout=min(remaining, 1.0))
            except queue_module.Empty:
                if self.process.exitcode is not None:
                    raise RuntimeError(
                        f"rollout worker exited (code {self.process.exitcode})"
                    )
                continue
            if message.get("type") == "error":
                raise RuntimeError(f"rollout worker error:\n{message.get('traceback')}")
            return message

    def update(self, version: int) -> dict:
        self.command_queue.put({"type": "update", "version": version})
        return self._recv(self.cfg.weight_sync.step_timeout_sec)

    def rollout(self, version: int, prompts: list[str], system_prompt: str | None = None) -> list:
        self.command_queue.put(
            {
                "type": "rollout",
                "version": version,
                "prompts": prompts,
                "system_prompt": system_prompt,
            }
        )
        return self._recv(self.cfg.weight_sync.step_timeout_sec)["trajectories"]

    def shutdown(self) -> None:
        if getattr(self, "closed", False):
            return
        self.closed = True
        try:
            self.command_queue.put({"type": "shutdown"})
        except Exception:
            pass
        self.process.join(timeout=30)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=5)
        for q in (self.command_queue, self.result_queue):
            q.cancel_join_thread()
            q.close()
