"""Plot per-step training metrics from a JSONL log (``train.metrics_path``).

Each line is one step's dict written by ``OnlineTrainer.step``.
Requires matplotlib (``pip install matplotlib``).

Usage:
    python scripts/plot_metrics.py outputs/metrics/metrics.jsonl outputs/metrics.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def load_rows(path: str) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def main() -> None:
    src = sys.argv[1] if len(sys.argv) > 1 else "outputs/metrics/metrics.jsonl"
    out = sys.argv[2] if len(sys.argv) > 2 else "outputs/metrics.png"
    rows = load_rows(src)
    if not rows:
        print("no metrics rows in", src)
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("需要 matplotlib：pip install matplotlib")

    steps = [r["step"] for r in rows]

    fig, (ax_rate, ax_loss) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    ax_rate.plot(steps, [r.get("reward_mean", 0.0) for r in rows], color="tab:blue", label="reward_mean")
    ax_rate.plot(steps, [r.get("tool_rate", 0.0) for r in rows], color="tab:orange", label="tool_rate")
    ax_rate.set_ylabel("rate")
    ax_rate.set_ylim(-0.02, 1.02)
    ax_rate.grid(True, alpha=0.3)
    ax_rate.legend(loc="best")

    ax_loss.plot(steps, [r.get("loss", float("nan")) for r in rows], color="tab:red", label="loss")
    ax_loss.set_ylabel("loss", color="tab:red")
    ax_loss.set_xlabel("step")
    ax_loss.grid(True, alpha=0.3)

    ax_adv = ax_loss.twinx()
    ax_adv.plot(steps, [r.get("adv_absmean", 0.0) for r in rows], color="tab:green", label="adv|.|")
    ax_adv.set_ylabel("adv|.|", color="tab:green")

    fig.suptitle("nano-rl training metrics")
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"saved {out} | {len(rows)} steps")


if __name__ == "__main__":
    main()
