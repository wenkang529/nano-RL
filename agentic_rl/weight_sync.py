"""One flat shared-memory bf16 buffer between trainer and rollout worker.

The trainer packs its fp32 parameters into a single CPU tensor whose storage is
shared with the spawned worker process; the worker copies the buffer into its
own inference model. The buffer dtype follows the inference dtype
(``model.dtype``, usually bf16).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Tuple

import torch
from torch import nn

_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


@dataclass(frozen=True)
class ParamSpec:
    name: str
    shape: Tuple[int, ...]
    numel: int
    offset: int


@dataclass(frozen=True)
class ParamLayout:
    specs: Tuple[ParamSpec, ...]
    total_numel: int
    dtype: str

    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(spec.name for spec in self.specs)


def build_layout(model: nn.Module, dtype: str = "bfloat16") -> ParamLayout:
    """Deterministic layout from `named_parameters` (tied weights deduplicated)."""
    specs = []
    offset = 0
    for name, param in model.named_parameters():
        if not param.is_floating_point():
            raise ValueError(f"parameter {name} is not floating point")
        if not param.is_contiguous():
            raise ValueError(f"parameter {name} is not contiguous")
        numel = param.numel()
        specs.append(ParamSpec(name=name, shape=tuple(param.shape), numel=numel, offset=offset))
        offset += numel
    return ParamLayout(specs=tuple(specs), total_numel=offset, dtype=dtype)


class SharedWeightBuffer:
    """A single CPU tensor whose storage is shared with the spawned worker."""

    def __init__(self, layout: ParamLayout, share: bool = True) -> None:
        self.layout = layout
        self.tensor = torch.empty(layout.total_numel, dtype=_DTYPES[layout.dtype])
        if share:
            self.tensor.share_memory_()

    def _views(self):
        for spec in self.layout.specs:
            yield spec, self.tensor.narrow(0, spec.offset, spec.numel).view(spec.shape)

    def pack(self, params: Mapping[str, torch.Tensor]) -> None:
        """Copy parameters (possibly fp32 CUDA tensors) into the bf16 buffer."""
        with torch.no_grad():
            for spec, view in self._views():
                view.copy_(params[spec.name].detach())

    def unpack_into(self, params: Mapping[str, torch.Tensor]) -> None:
        """Copy the buffer into parameters (CUDA copies are cast on the fly)."""
        with torch.no_grad():
            for spec, view in self._views():
                params[spec.name].data.copy_(view)


def model_params(model: nn.Module) -> Dict[str, torch.Tensor]:
    return dict(model.named_parameters())
