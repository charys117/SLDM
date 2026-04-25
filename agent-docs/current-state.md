# Current Repo State

Date: 2026-04-25

This note records repo state after moving the next dataset direction onto a new
branch based on `origin/main`.

## Branches and Remotes

- Current branch: `codex/cifar10-heavy-tail-subset`
- Local `main` was reset back to `origin/main` at `6b56448`
  (`Merge branch 'benchmark-cifar10-lt'`)
- Remote `origin`: `git@github.com:charys117/SLDM.git`
- Remote branches currently observed: `origin/main`, `origin/datasets`

Recent maintenance outcome:

- local branch `ddpm` was deleted
- remote branch `origin/ddpm` was deleted
- temporary local texture-route commits that had lived only on `main` were
  intentionally abandoned before creating this branch

Local branches previously observed:

- `datasets`: tracks `origin/datasets`, ahead by 1 local commit
- `benchmark-cifar10-lt`: tracks `origin/main`, behind by 1
- `qk-norm`: local thesis/norm experiment branch, not merged into `main`
- `thesis/norm`: local branch based on `qk-norm`, with an additional adaLN/norm
  experiment commit
- `sldm-g1`, `sldm-g2`, `sldm-g3`: local branches checked out in sibling
  worktrees under `/root/sldm/`

## DDPM Mainline

The `main` branch already contains the OpenAI improved-diffusion style DDPM
baseline. Key files:

- `core/openai_ddpm.py`
- `core/runner.py`
- `diffusion/gaussian_diffusion.py`
- `diffusion/noise_samplers.py`
- `diffusion/respace.py`
- `diffusion/resample.py`
- `diffusion/unet.py`
- `diffusion/nn.py`
- `diffusion/fp16_util.py`
- `diffusion/losses.py`

The OpenAI import landed through commit `86c6e8e` (`replace with openai ddpm`),
which is now an ancestor of `main`.

Comparison against a temporary clone of `openai/improved-diffusion` showed:

- `diffusion/unet.py`, `diffusion/nn.py`, `diffusion/fp16_util.py`,
  `diffusion/losses.py`, and `diffusion/respace.py` were identical to the
  upstream files at the checked clone revision
- `diffusion/gaussian_diffusion.py` differs mainly by routing noise generation
  through the local sampler interface
- `diffusion/resample.py` differs mainly by allowing local, non-distributed
  loss-aware sampler updates and replacing deprecated `np.int`

## Thesis Norm Work

Norm-related thesis exploration should stay off `main` unless explicitly
requested.

Known thesis branch:

- `thesis/norm` at `7dd63a9` (`Add adaLN norm thesis experiments`)

It includes the previous `qk-norm` work plus adaLN/norm experiment files:

- `models/tiny_transformer_unet.py`
- `tools/adaln_proof.py`
- `scripts/prove_adaln_groupnorm.py`
- `scripts/run_adaln_alpha_sweep.py`
- `tests/test_adaln_proof.py`
- `tests/test_tiny_transformer_unet.py`
- `reports/adaln_proof_experiment.md`
- `reports/adaln_alpha_sweep_report.md`
- `reports/adaln_alpha_sweep_results.json`

Validation run on `thesis/norm`:

```bash
uv run --extra cpu pytest tests/test_adaln_proof.py tests/test_tiny_transformer_unet.py
```

Result: `3 passed`.

`main` was checked for thesis-only names such as `adaln`, `qk_norm`,
`tiny_transformer`, `SDiT`, and `stable_attention`; no tracked matches were
found. `use_scale_shift_norm` remains in `main` because it is part of the
OpenAI DDPM UNet baseline and related configs/tests, not a thesis-only file.

## Notion and Agent Docs

The repo has no Notion code integration. No Notion SDK dependency, token
environment variable, API call, or sync script was found. The only repo mention
is a comment in `config/cifar10-ddpm-pvn.toml` noting that a recorded run was
tracked in Notion/W&B.

The ignored `.agents/` directory contains local agent/oracle scratch inputs,
including Notion excerpts. It is not tracked by Git and should not be treated as
durable repo documentation.

Use `agent-docs/` for committed agent-readable records. Use `reports/` for
formal experiment reports that are meant to be cited or read as project outputs.

## Next Planned Dataset Work

The next intended project direction is a heavy-tail subset within meaningful
images, starting from CIFAR-10. The active repo note is:

- `agent-docs/cifar10-heavy-tail-subset.md`

Current working assumptions:

- Use a local high-pass residual statistic on CIFAR-10 instead of moving
  further into texture-only datasets
- Build class-balanced top-tail and low-tail manifests per CIFAR-10 class
  instead of using a global threshold that would confound the benchmark with
  class distribution
- Treat FID as the primary metric for the semantic-image benchmark and keep
  residual-tail diagnostics as secondary mechanism checks

Immediate next implementation target:

- add a reproducible CIFAR-10 tail-manifest builder and wire the resulting
  subset into the existing config-driven training/eval harness
