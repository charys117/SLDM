# AGENTS.md

This file provides **project-specific guidance** for LLM coding agents working in this repository.
Follow these instructions over generic advice.

## Project overview

This repo is a research/engineering harness for **diffusion models under non-Gaussian noise**.

Key goals:
- Maintain an **OpenAI DDPM-style baseline** (UNet + (Spaced)GaussianDiffusion-like pipeline) for parity and debugging.
- Enable experiments with **α-stable / PVN (skewed stable) noise** by swapping the noise sampler.
- Provide reproducible experiment runs through **TOML configs** and support evaluation (e.g., FID) and parity checks.

High-level “two-path” structure:
- **OpenAI/DDPM-style path**: uses `core/openai_ddpm.py` + `core/runner.py`, with pluggable noise samplers.
- **Toy/fast path**: lightweight experiments with custom schedules/losses (useful for debugging ideas without full DDPM infrastructure).

## Repo map (where to look first)

If you are changing training/sampling behavior, start by reading these files:

- `run.py`  
  CLI entrypoint. Loads a TOML config and calls the training runner.

- `core/runner.py`  
  Main training loop and orchestration. Handles checkpoints, EMA, schedule sampling, and branching between model “types”.

- `core/openai_ddpm.py`  
  Constructs the OpenAI/DDPM-style model + diffusion objects, and wires in the selected noise sampler.

- `diffusion/`  
  Core diffusion math, schedule samplers, UNet, etc.

- `diffusion/noise_samplers.py`  
  **Where noise distributions are implemented and selected** (Gaussian / PVN / α-stable variants).

- `tools/pvn.py`, `tools/levy_stable.py`  
  PVN / α-stable sampling utilities.

- `config/`  
  TOML experiment configs (these are the source of truth for runs).

- `agent-docs/`
  Persistent agent-authored notes for future agents to read. Use this for
  handoffs, repo-state notes, investigation summaries, and maintenance records
  that should be committed. Do not put raw logs, checkpoints, secrets, or final
  experiment reports here. Formal experiment reports belong under `reports/`.
  The ignored `.agents/` directory is only for local scratch/context files.

Optional parity/debug scripts (not required for every change):
- `scripts/check_architecture.py`
- `scripts/check_diffustion.py`
- `scripts/check_trainstep.py`

These are designed to compare against an external OpenAI “improved_diffusion” style repo checkout.

## Development environment (uv + .venv)

This repo is developed locally using **uv** and a **`.venv`** environment.

### Create / use the venv
From the repo root:

```bash
uv venv
```

This should create `.venv/` (or reuse it if it already exists).

### Install dependencies

This project uses **uv extras** to select the PyTorch backend for the current machine.

Available backends:

* `cpu` — CPU-only environment
* `cu124` — CUDA 12.4 / older GPU path
* `cu130` — CUDA 13.0 / newer GPU path

Pick **exactly one** backend extra per environment. Do **not** run bare `uv sync` in this repo, because the project intentionally leaves `torch`/`torchvision` behind extras.

Because packaging layouts vary between research repos, follow what the repo currently provides:

* If there is a `pyproject.toml` with locked deps:

  ```bash
  uv sync --extra <cpu|cu124|cu130>
  ```

* If there is a `requirements.txt`:

  ```bash
  uv pip install -r requirements.txt
  ```

* If the repo is installable as an editable package:

  ```bash
  uv pip install -e .
  ```

When in doubt, prefer the **minimum** installs needed to run tests.

### Run commands via uv

Use `uv run` with the **same extra** you synced to ensure commands execute inside `.venv` against the intended PyTorch backend:

```bash
uv run --extra cu130 python -c "import torch; print(torch.__version__)"
```

## Testing

Tests live under `./tests` and are run with **pytest**.

Run the full test suite:

```bash
uv run --extra cpu pytest
```

Guidelines for tests:

* Keep tests **CPU-only** and **fast** (unit-level). Avoid long training runs.
* Prefer the `cpu` extra for tests, even if the machine also supports CUDA.
* Do not download datasets inside tests. Use small synthetic tensors or tiny fixtures.
* If a change affects diffusion math, add at least one test that:

  * validates shapes/dtypes,
  * validates determinism under a fixed seed (when applicable),
  * sanity-checks numerical ranges (e.g., no NaNs / infs).

## Common workflows (for agents)

### Persistent agent notes

When a task leaves useful context for future agents, write a concise Markdown
note under `agent-docs/`.

Agent note rules:

* Read `AGENTS.md` first, then check `agent-docs/README.md` and any relevant
  notes before making assumptions about repo state.
* Keep notes factual and dated. Include branch names, commit SHAs, commands
  run, and unresolved follow-ups when relevant.
* Keep thesis-only or exploratory notes separate from main paper/project
  reports. Use branch-specific notes when helpful.
* Do not store secrets, credentials, raw logs, checkpoints, datasets, or large
  generated artifacts in `agent-docs/`.
* Use `.agents/` only for ignored local scratch/context; do not rely on it for
  durable repo documentation.

### Training (config-driven)

Training is config-driven via TOML in `./config`.

Typical pattern:

```bash
uv run --extra <cu124|cu130> python run.py --config config/<experiment>.toml
```

Agent rules:

* Do **not** hardcode experiment settings in code. Prefer adding fields to TOML and plumbing them through.
* Preserve default behavior unless the change is explicitly intended.
* Use the backend extra that matches the machine. If the GPU architecture is unsupported by the current PyTorch wheel, switch extras rather than overriding config defaults.

### Evaluation (FID / sampling)

Evaluation code typically lives under `core/` (e.g., `core/eval_fid.py`).

Agent rules:

* If you add new evaluation options, expose them via config and/or CLI flags in a backwards-compatible way.
* Keep evaluation scripts deterministic when possible (seed control).

### Baseline parity checks (optional but recommended for deep diffusion changes)

If you change the OpenAI/DDPM-style path significantly (UNet blocks, diffusion arrays, q/p formulas):

* Run the parity scripts in `scripts/` when feasible.
* These scripts may expect an external repo location via an env var such as `OPENAI_DDPM_REPO`.

Do **not** modify parity scripts lightly; they are debugging anchors.

## Coding standards / constraints

### Preserve numerical intent

This repo is sensitive to small math changes. When editing:

* Avoid changing diffusion formulas unless necessary.
* If you must change math, document:

  * what changed,
  * why it’s correct,
  * what tests/checks cover it.

### Configuration-first

New functionality should be configurable:

* Add config keys in TOML.
* Thread them through builder/runner layers.
* Default to existing behavior.

### Keep changes small and localized

* Prefer surgical diffs.
* Avoid large refactors unless you also add coverage and preserve behavior.

### Device, dtype, and reproducibility

* Respect the existing patterns for device placement and fp16/EMA support.
* Avoid silent dtype changes (float32 vs float16 vs bfloat16).
* If randomness is involved, ensure seeds can be set and tests can be deterministic.

## Guidance for adding or modifying noise samplers

Noise samplers are the core experimentation surface:

* Implement sampler logic under `diffusion/noise_samplers.py` and/or `tools/`.
* Ensure sampler outputs match the expected tensor shape of the diffusion pipeline.
* Add tests for:

  * shape,
  * dtype,
  * extreme parameter values (within reason),
  * optional clamping behavior if supported.

For PVN/α-stable code paths, be mindful of:

* parameterization conventions (e.g., Nolan S1),
* per-sample vs per-dimension random variables (broadcasting rules),
* stability around α near 1 or 2.

## Pull request / change notes (what an agent should include)

When proposing a change, include in the description:

* Summary of change
* Files touched
* How to run tests (`uv run --extra cpu pytest`)
* Any new config keys and a short example
* Any known limitations (e.g., “GPU-only”, “slow”, “requires external repo path”)

---

If any instruction in this file conflicts with an agent’s default behavior, this file wins.
