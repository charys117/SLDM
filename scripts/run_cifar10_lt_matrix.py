from __future__ import annotations

import argparse
import subprocess
import sys


BASE_CONFIG = "config/cifar10_lt/base.toml"

MATRIX = [
    {
        "id": "gaussian",
        "description": "Gaussian baseline on cifar10_lt.",
        "overrides": [
            "run.name=cifar10_lt-gaussian",
            "diffusion.noise_sampler='gaussian'",
        ],
    },
    {
        "id": "stable-a18-b00-elementwise_v",
        "description": "Alpha-stable baseline with alpha=1.8, beta=0.0, elementwise_v mode.",
        "overrides": [
            "run.name=cifar10_lt-stable-a18-b00-elementwise_v",
            "diffusion.noise_sampler='pvn'",
            "diffusion.pvn_alpha=1.8",
            "diffusion.pvn_beta=0.0",
            "diffusion.pvn_mode='elementwise_v'",
        ],
    },
    {
        "id": "stable-a18-b02-elementwise_v",
        "description": "Primary skewed stable run with alpha=1.8, beta=0.2, elementwise_v mode.",
        "overrides": [
            "run.name=cifar10_lt-stable-a18-b02-elementwise_v",
            "diffusion.noise_sampler='pvn'",
            "diffusion.pvn_alpha=1.8",
            "diffusion.pvn_beta=0.2",
            "diffusion.pvn_mode='elementwise_v'",
        ],
    },
    {
        "id": "stable-a18-b05-elementwise_v",
        "description": "Skewed stable run with alpha=1.8, beta=0.5, elementwise_v mode.",
        "overrides": [
            "run.name=cifar10_lt-stable-a18-b05-elementwise_v",
            "diffusion.noise_sampler='pvn'",
            "diffusion.pvn_alpha=1.8",
            "diffusion.pvn_beta=0.5",
            "diffusion.pvn_mode='elementwise_v'",
        ],
    },
    {
        "id": "stable-a18-b07-elementwise_v",
        "description": "Skewed stable run with alpha=1.8, beta=0.7, elementwise_v mode.",
        "overrides": [
            "run.name=cifar10_lt-stable-a18-b07-elementwise_v",
            "diffusion.noise_sampler='pvn'",
            "diffusion.pvn_alpha=1.8",
            "diffusion.pvn_beta=0.7",
            "diffusion.pvn_mode='elementwise_v'",
        ],
    },
    {
        "id": "stable-a15-b05-elementwise_v",
        "description": "Optional heavier-tail run with alpha=1.5, beta=0.5, elementwise_v mode.",
        "overrides": [
            "run.name=cifar10_lt-stable-a15-b05-elementwise_v",
            "diffusion.noise_sampler='pvn'",
            "diffusion.pvn_alpha=1.5",
            "diffusion.pvn_beta=0.5",
            "diffusion.pvn_mode='elementwise_v'",
        ],
    },
    {
        "id": "stable-a18-b02-isotropic",
        "description": "Ablation for the isotropic_mean analogue in this codebase (`pvn_mode='isotropic'`).",
        "overrides": [
            "run.name=cifar10_lt-stable-a18-b02-isotropic",
            "diffusion.noise_sampler='pvn'",
            "diffusion.pvn_alpha=1.8",
            "diffusion.pvn_beta=0.2",
            "diffusion.pvn_mode='isotropic'",
        ],
    },
]


def get_variant(variant_id: str) -> dict:
    for variant in MATRIX:
        if variant["id"] == variant_id:
            return variant
    raise KeyError(f"Unknown cifar10_lt matrix variant: {variant_id}")


def build_command(variant_id: str) -> list[str]:
    variant = get_variant(variant_id)
    command = [sys.executable, "run.py", "--config", BASE_CONFIG]
    for override in variant["overrides"]:
        command.extend(["--set", override])
    return command


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="List or launch the minimal cifar10_lt run matrix.",
    )
    parser.add_argument(
        "--variant",
        action="append",
        dest="variants",
        default=[],
        help="Variant id to run. Repeatable. Defaults to all variants when omitted.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List the available variants and exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved command(s) without executing them.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    selected = args.variants or [variant["id"] for variant in MATRIX]

    if args.list:
        for variant in MATRIX:
            print(f"{variant['id']}: {variant['description']}")
        return

    for variant_id in selected:
        command = build_command(variant_id)
        print(" ".join(command))
        if args.dry_run:
            continue
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
