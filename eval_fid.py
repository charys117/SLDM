from __future__ import annotations

import argparse

from core.config import load_config
from core.eval_fid import evaluate_fid_from_checkpoint


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate FID from a checkpoint.")
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to checkpoint file.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional path to configuration file.",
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
    if args.config:
        cfg = load_config(args.config, args.overrides)
        result = evaluate_fid_from_checkpoint(args.checkpoint, cfg=cfg)
    else:
        result = evaluate_fid_from_checkpoint(
            args.checkpoint, cfg=None, overrides=args.overrides
        )
    print(f"fid={result['fid']} result_path={result['result_path']}")


if __name__ == "__main__":
    main()
