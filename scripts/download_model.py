"""Download Qwen3-0.6B (or any HF repo) through a mirror into ./models.

    HF_ENDPOINT=https://hf-mirror.com python scripts/download_model.py
    python scripts/download_model.py --repo Qwen/Qwen3-0.6B --local-dir models/Qwen3-0.6B

On machines that cannot reach huggingface.co, set HF_ENDPOINT to a mirror that
works for you; we default to hf-mirror.com because that is the common case for
users in mainland China.
"""

from __future__ import annotations

import argparse
import os


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--local-dir", default="models/Qwen3-0.6B")
    args = parser.parse_args()

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    from huggingface_hub import snapshot_download

    path = snapshot_download(
        repo_id=args.repo,
        local_dir=args.local_dir,
        ignore_patterns=["*.h5", "*.msgpack", "*.ot"],
    )
    print(f"downloaded {args.repo} -> {path}")


if __name__ == "__main__":
    main()
