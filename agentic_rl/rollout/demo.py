"""Acceptance demo for part 1.

One command:
    python -m agentic_rl.rollout.demo --config configs/debug.yaml

Outputs: N trajectories (prompt / response / per-token logprob / loss mask),
timing, tokens/s, peak GPU memory, plus a JSONL file you can reload.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from agentic_rl.config import Config, load_config
from agentic_rl.model.loader import load_model, model_summary
from agentic_rl.model.tokenizer import load_tokenizer
from agentic_rl.rollout.single_turn import rollout_batch
from agentic_rl.rollout.trajectory import Trajectory
from agentic_rl.utils.logging import get_logger, log_device_info, setup_logging

FALLBACK_PROMPTS = [
    "What is 17 * 24? Answer with the number only.",
    "What is (12 + 9) * 3? Answer with the number only.",
    "I have 5 apples, eat 2, then buy 3 more. How many apples do I have now?",
    "Which is larger: 2**10 or 10**3? Answer with the larger expression only.",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Part-1 rollout demo")
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=None, help="override sampling.max_new_tokens")
    parser.add_argument("--no-save", action="store_true", help="skip writing the JSONL file")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg: Config = load_config(args.config)
    if args.max_new_tokens is not None:
        cfg.sampling.max_new_tokens = args.max_new_tokens
    setup_logging(cfg.log_level)
    logger = get_logger()
    log_device_info(logger)

    tokenizer = load_tokenizer(cfg.model.name_or_path)
    model = load_model(cfg.model)
    model_summary(model)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    prompts = cfg.rollout.prompts or FALLBACK_PROMPTS
    logger.info("sampling %d prompts x %d trajectories", len(prompts), cfg.rollout.group_size)

    start = time.perf_counter()
    trajectories = rollout_batch(model, tokenizer, prompts, cfg)
    elapsed = time.perf_counter() - start

    total_tokens = sum(t.num_response_tokens for t in trajectories)
    tokens_per_sec = total_tokens / elapsed if elapsed > 0 else 0.0
    peak_gb = (
        torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    )

    logger.info("=" * 74)
    logger.info(
        "%d trajectories | %d response tokens | %.2fs | %.1f tok/s | peak %.2f GB",
        len(trajectories),
        total_tokens,
        elapsed,
        tokens_per_sec,
        peak_gb,
    )
    logger.info("=" * 74)
    for idx, traj in enumerate(trajectories):
        preview = traj.response_text.replace("\n", " ")[:70]
        logger.info(
            "traj %02d | prompt %d sample %d | %3d tok | mean logp %+.3f | %s | %r",
            idx,
            traj.meta.get("prompt_index", -1),
            traj.meta.get("group_index", -1),
            traj.num_response_tokens,
            traj.mean_logprob,
            traj.meta.get("finish_reason", "?"),
            preview,
        )

    print("\n--- loss mask for trajectory 0 ---")
    print(trajectories[0].visualize_loss_mask(tokenizer))

    if not args.no_save:
        out_dir = Path(cfg.output_dir)
        jsonl_path = Trajectory.save_jsonl(out_dir / "rollout.jsonl", trajectories)
        metrics = {
            "num_trajectories": len(trajectories),
            "num_response_tokens": total_tokens,
            "elapsed_sec": elapsed,
            "tokens_per_sec": tokens_per_sec,
            "peak_memory_gb": peak_gb,
            "config": cfg.to_dict(),
        }
        with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        logger.info("saved trajectories -> %s", jsonl_path)
        logger.info("saved metrics    -> %s", out_dir / "metrics.json")

        reloaded = Trajectory.load_jsonl(jsonl_path)
        assert len(reloaded) == len(trajectories), "JSONL round-trip lost trajectories"
        assert reloaded[0].token_ids == trajectories[0].token_ids, "JSONL round-trip changed tokens"
        logger.info("jsonl round-trip check passed (%d trajectories)", len(reloaded))


if __name__ == "__main__":
    main()
