"""nano-rl: a minimal from-scratch agentic RL framework for a single GPU.

Part 1 covers model loading and single-turn rollout:
tokenizer -> model -> forward -> generate -> logprob -> trajectory.

Part 2 adds the training math: a verifiable countdown reward -> GRPO group
advantages -> a masked, advantage-weighted policy loss.
"""

__version__ = "0.2.0"
