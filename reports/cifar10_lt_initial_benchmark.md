# CIFAR10_LT Initial Benchmark

Date: 2026-03-10

## Manifest

- Path: `data/cifar10_lt/manifest_v1.json`
- SHA256: `aa8a375aa3879ae8f9fa865b4e03bf55661520dceecdde99dd10d0916cd81c74`

## Smoke Run

- Command: `uv run --extra cpu python run.py --config config/cifar10_lt-smoke.toml`
- Config: `config/cifar10_lt-smoke.toml`
- Run dir: `runs/cifar10_lt/cifar10_lt-smoke-c1d41e`
- Config snapshot: `runs/cifar10_lt/cifar10_lt-smoke-c1d41e/config.toml`
- Checkpoint: `runs/cifar10_lt/cifar10_lt-smoke-c1d41e/checkpoints/eval_epoch_1_step_2.pt`
- Sampler: `pvn`
- NFE: `8`
- FID: `2508.9144`
- Grid: `runs/cifar10_lt/cifar10_lt-smoke-c1d41e/eval/sample_grid_latest.png`
- Coverage: `runs/cifar10_lt/cifar10_lt-smoke-c1d41e/eval/coverage_latest.json`

## First Benchmark Compare

Backend: `uv run --extra cu130`

GPU: `NVIDIA GeForce RTX 5090`

Base config: `config/cifar10_lt/base.toml`

| Variant | Command | Sampler | Alpha | Beta | Mode | Train Steps | NFE | FID | Checkpoint | Grid | Coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gaussian | `uv run --extra cu130 python scripts/run_cifar10_lt_matrix.py --variant gaussian` | `gaussian` | `1.8` | `0.2` | `elementwise_v` | `20` | `25` | `530.1580` | `runs/cifar10_lt/cifar10_lt-gaussian-84e13b/checkpoints/eval_epoch_1_step_20.pt` | `runs/cifar10_lt/cifar10_lt-gaussian-84e13b/eval/sample_grid_latest.png` | `runs/cifar10_lt/cifar10_lt-gaussian-84e13b/eval/coverage_latest.json` |
| Stable | `uv run --extra cu130 python scripts/run_cifar10_lt_matrix.py --variant stable-a18-b02-elementwise_v` | `pvn` | `1.8` | `0.2` | `elementwise_v` | `20` | `25` | `536.0702` | `runs/cifar10_lt/cifar10_lt-stable-a18-b02-elementwise_v-7edec5/checkpoints/eval_epoch_1_step_20.pt` | `runs/cifar10_lt/cifar10_lt-stable-a18-b02-elementwise_v-7edec5/eval/sample_grid_latest.png` | `runs/cifar10_lt/cifar10_lt-stable-a18-b02-elementwise_v-7edec5/eval/coverage_latest.json` |

## Notes

- Fixed a runtime blocker before the Gaussian run: `GaussianNoiseSampler.sample_like()` now uses `torch.randn(shape, ...)` instead of `torch.randn_like(..., generator=...)`, which was rejected by the current CUDA torch build.
- Regression test for that blocker: `uv run --extra cpu pytest tests/test_noise_samplers.py`
- Verified smoke/Gaussian/stable artifact paths all exist locally, and the recorded `fid_latest.json` values match this report.
- No non-finite values were observed in the recorded `metrics.jsonl` files for the smoke, Gaussian, or stable runs.
- On this first 20-step benchmark, the Gaussian baseline beat the `(alpha=1.8, beta=0.2)` stable variant by `5.9122` FID points.
