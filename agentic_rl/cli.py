"""Entry point: `python -m agentic_rl.cli --config configs/debug.yaml`.

Keep it boring on purpose. If this command works, the environment, config
loader and seed all work; everything else in part 1 builds on top of it.
"""

from __future__ import annotations

import argparse

from agentic_rl.config import load_config
from agentic_rl.utils.logging import get_logger, log_device_info, setup_logging


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="nano-rl entry point")
    parser.add_argument("--config", required=True, help="path to a YAML config")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config)
    setup_logging(cfg.log_level)
    logger = get_logger()

    logger.info("config loaded from %s (seed=%d)", args.config, cfg.seed)
    for line in cfg.to_yaml().splitlines():
        logger.info("  %s", line)
    log_device_info(logger)
    logger.info("smoke test passed: config + seed + device are fine")


if __name__ == "__main__":
    main()
