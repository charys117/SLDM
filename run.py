from __future__ import annotations

import argparse

import core.config as config
from core.runner import train_from_config


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train with a config file.")
    parser.add_argument(
        "--config",
        default="config/default.toml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="Override config key with KEY=VALUE (repeatable).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = config.load_config(args.config, args.overrides)
    summary = train_from_config(cfg)
    print(
        f"Training complete: step={summary['final_step']} "
        f"checkpoint={summary['final_checkpoint']}"
    )


if __name__ == "__main__":
    main()
