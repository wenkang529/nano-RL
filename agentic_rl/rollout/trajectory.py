"""Chapter 7: the unit of data the rest of the series will train on."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Sequence

from transformers import PreTrainedTokenizerBase


@dataclass
class Trajectory:
    """One sampled completion plus everything needed to compute a loss.

    `logprobs` and `loss_mask` are aligned with `response_ids`, not with the
    full sequence: `logprobs[i]` is the logprob of `response_ids[i]`, and
    `loss_mask[i]` says whether that token contributes to the loss.
    """

    prompt: List[Dict[str, str]]
    prompt_text: str
    prompt_ids: List[int]
    response_ids: List[int]
    response_text: str
    logprobs: List[float]
    loss_mask: List[int]
    reward: float = 0.0
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        for name in ("response_ids", "logprobs", "loss_mask"):
            value = getattr(self, name)
            if len(value) != len(self.response_ids):
                raise ValueError(
                    f"{name} has length {len(value)}, expected {len(self.response_ids)}"
                )

    @property
    def token_ids(self) -> List[int]:
        return list(self.prompt_ids) + list(self.response_ids)

    @property
    def num_response_tokens(self) -> int:
        return len(self.response_ids)

    @property
    def mean_logprob(self) -> float:
        return sum(self.logprobs) / len(self.logprobs) if self.logprobs else 0.0

    @property
    def num_loss_tokens(self) -> int:
        return sum(self.loss_mask)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Trajectory":
        return cls(**raw)

    # ---- JSONL persistence -------------------------------------------------

    @staticmethod
    def save_jsonl(path: str | Path, trajectories: Sequence["Trajectory"]) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for traj in trajectories:
                f.write(json.dumps(traj.to_dict(), ensure_ascii=False) + "\n")
        return path

    @staticmethod
    def load_jsonl(path: str | Path) -> List["Trajectory"]:
        with Path(path).open("r", encoding="utf-8") as f:
            return [Trajectory.from_dict(json.loads(line)) for line in f if line.strip()]

    # ---- loss-mask debugging ----------------------------------------------

    def visualize_loss_mask(
        self,
        tokenizer: PreTrainedTokenizerBase,
        response_preview: int = 48,
    ) -> str:
        """Print the response tokens and whether each one is trained on.

        `[L]` means the token participates in the loss; `[ ]` means it does not.
        """
        lines = [
            f"prompt tokens: {len(self.prompt_ids)} (all loss_mask=0)",
            f"response tokens: {len(self.response_ids)} | trained: {self.num_loss_tokens}",
            "",
        ]
        for i, (token_id, logprob, mask) in enumerate(
            zip(self.response_ids, self.logprobs, self.loss_mask)
        ):
            if i >= response_preview:
                lines.append(f"... {len(self.response_ids) - response_preview} more tokens")
                break
            marker = "[L]" if mask else "[ ]"
            text = tokenizer.decode([token_id], skip_special_tokens=False)
            lines.append(f"{marker} {i:>3} id={token_id:<6} logp={logprob:+.3f} {text!r}")
        if self.num_response_tokens and not any(self.loss_mask):
            lines.append("")
            lines.append("warning: no response token contributes to the loss")
        return "\n".join(lines)
