"""Entry point: `python -m agentic_rl.cli --config configs/debug.yaml`.

Loads the model, samples G trajectories per prompt, then prints each response,
its mean logprob and its loss mask so you can eyeball that decoding is clean.
"""

from __future__ import annotations

import argparse
import time

import torch

from agentic_rl.config import load_config
from agentic_rl.model import load_model, load_tokenizer
from agentic_rl.rollout import rollout_batch


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="nano-rl part-1 demo")
    parser.add_argument("--config", default="configs/debug.yaml")
    parser.add_argument("--max-new-tokens", type=int, default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.max_new_tokens is not None:
        cfg.sampling.max_new_tokens = args.max_new_tokens

    print(f"torch {torch.__version__} | cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"device: {torch.cuda.get_device_name(0)}")

    tokenizer = load_tokenizer(cfg.model.name_or_path)
    model = load_model(cfg.model)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {num_params / 1e6:.1f}M")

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


if __name__ == "__main__":
    main()
