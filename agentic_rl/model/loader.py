"""Chapter 2: load Qwen3-0.6B once, in the right dtype, frozen and on-device."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import torch
import transformers
from packaging.version import parse as parse_version
from transformers import AutoModelForCausalLM, PreTrainedModel

from agentic_rl.config import ModelConfig

_DTYPES: Dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

# transformers 5 renamed the keyword `torch_dtype` to `dtype`.
_DTYPE_KWARG = "dtype" if parse_version(transformers.__version__) >= parse_version("5.0.0") else "torch_dtype"


def resolve_dtype(name: str) -> torch.dtype:
    try:
        return _DTYPES[name]
    except KeyError:
        raise ValueError(f"Unsupported dtype {name!r}; choose from {sorted(_DTYPES)}") from None


def resolve_device(name: str) -> torch.device:
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' requested but CUDA is not available")
    return torch.device(name)


def load_model(cfg: ModelConfig) -> PreTrainedModel:
    """Load a causal LM for inference only.

    `bfloat16` keeps the 0.6B weights at ~1.2 GB, `sdpa` uses PyTorch's fused
    attention kernel, and freezing the parameters means no autograd graph is
    ever built during rollout.
    """
    dtype = resolve_dtype(cfg.dtype)
    device = resolve_device(cfg.device)

    model = AutoModelForCausalLM.from_pretrained(
        cfg.name_or_path,
        attn_implementation=cfg.attn_implementation,
        trust_remote_code=False,
        local_files_only=Path(cfg.name_or_path).is_dir(),
        **{_DTYPE_KWARG: dtype},
    )
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    return model


def eos_token_ids(model: PreTrainedModel) -> set[int]:
    """Collect every stop id: tokenizer EOS plus generation-config extras."""
    ids: set[int] = set()
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None and gen_cfg.eos_token_id is not None:
        value = gen_cfg.eos_token_id
        ids.update(value if isinstance(value, (list, tuple)) else [value])
    return ids


def model_summary(model: PreTrainedModel) -> Dict[str, float]:
    """Print parameter count and weight memory; return the numbers for logging."""
    num_params = sum(p.numel() for p in model.parameters())
    weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    info = {
        "num_params": float(num_params),
        "weight_gb": weight_bytes / 2**30,
    }
    print(f"parameters: {num_params / 1e6:.1f}M | weights: {info['weight_gb']:.2f} GB")
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 2**30
        print(f"cuda allocated: {allocated:.2f} GB")
    return info


def _demo() -> None:
    """`python -m agentic_rl.model.loader --config configs/debug.yaml`"""
    import argparse

    from agentic_rl.config import load_config

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/debug.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    model = load_model(cfg.model)
    model_summary(model)

    device = resolve_device(cfg.model.device)
    input_ids = torch.tensor([[151643, 100, 200, 300]], device=device)
    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=False)
    print(f"input shape: {tuple(input_ids.shape)}")
    print(f"logits shape: {tuple(out.logits.shape)}")


if __name__ == "__main__":
    _demo()
