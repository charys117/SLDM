# CIFAR-10 Tail Subset Experiment Plan

Date: 2026-04-25

## Goal

Test whether PVN / alpha-stable noise is specifically more useful when the
image distribution has heavier local residual tails.

The key experimental question is not only whether PVN beats Gaussian on a
selected subset, but whether there is an interaction between sampler choice and
data tailness:

- PVN should help more on high-tail CIFAR-10 images than on low-tail images if
  the mechanism hypothesis is correct.
- Low-tail CIFAR-10 is the negative control. Without it, a high-tail result can
  be confounded by image difficulty, edge density, contrast, or class bias.

Primary estimand:

```text
interaction = (FID_PVN_high20 - FID_Gaussian_high20)
            - (FID_PVN_low20  - FID_Gaussian_low20)
```

Lower FID is better, so a negative interaction supports the hypothesis that PVN
helps more on high-tail data than on low-tail data. Report this difference in
differences rather than only reporting raw FID rankings.

## Dataset Definition

Build class-balanced CIFAR-10 subsets using a local high-pass residual tail
score.

Tail score:

```text
luminance = 0.299 R + 0.587 G + 0.114 B
residual = luminance - 5x5 reflect-padded local mean
z = (residual - median(residual)) / (IQR(residual) / 1.349)
tail score = count of pixels where |z| > 4
```

Computation rules:

- Compute scores before any training augmentation.
- Compute from raw CIFAR-10 image values converted to floating point in `[0, 1]`.
- Use a deterministic tie-break: `(tail_score, original_index)` ascending for
  low-tail and descending by score with ascending original index for high-tail.
- If `IQR == 0`, use a small epsilon denominator and record the event in the
  manifest summary.
- Store per-image metadata in manifests: split, original index, class id, class
  name, tail score, class rank, subset name, and builder parameters.

Use per-class ranking, not a global threshold.

First benchmark:

- `high20`: top 20% per CIFAR-10 class
- `low20`: bottom 20% per CIFAR-10 class
- Train size: 1000 images/class, 10000 images/subset
- Test size: apply the same top/bottom 20% per class rule to the CIFAR-10 test
  split, giving about 200 images/class and 2000 images/subset

Optional follow-up:

- `high10` / `low10` for stronger tail separation after the 20% pipeline is
  validated.
- `middle20` or `random20` per class to check whether results are caused by
  selecting extreme examples rather than residual tailness itself.

## Minimum Experiment Matrix

Start with the smallest matrix that can test the interaction.

| Dataset | Sampler | Purpose |
| --- | --- | --- |
| high20 | Gaussian | high-tail baseline |
| high20 | PVN | high-tail treatment |
| low20 | Gaussian | low-tail baseline |
| low20 | PVN | low-tail treatment |

Pre-register the first PVN treatment before looking at high20/low20 results:

```text
diffusion.noise_sampler = "pvn"
diffusion.pvn_alpha = 1.8
diffusion.pvn_beta = 0.2
diffusion.pvn_mode = "elementwise_v"
diffusion.pvn_clamp_p = 10.0
diffusion.pvn_clamp_v = 10.0
diffusion.pvn_clamp_eps = 100.0
```

Run the same training budget, model config, eval config, and seeds for all four
cells. Use at least 3 seeds for the first claim-bearing matrix. A one-seed run
is only a pipeline smoke or pilot.

Optional anchor after the first matrix:

| Dataset | Sampler | Purpose |
| --- | --- | --- |
| full CIFAR-10 | Gaussian | full-data baseline |
| full CIFAR-10 | PVN | full-data comparison |

Optional sampler controls after the primary matrix:

- `alpha=2.0, beta=0.0` sanity check, which should behave close to Gaussian.
- `alpha=1.8, beta=0.0` symmetric stable control to separate tail effects from
  skew effects.

Do not begin with a large alpha/beta sweep. First confirm the data path,
metrics, and high-vs-low interaction.

## Metrics

Primary metric:

- FID against the matching held-out test subset.

Secondary metrics:

- Train-subset FID for overfitting diagnostics.
- KID or bootstrap confidence intervals for FID/KID, because each held-out
  subset has only about 2000 real images.
- Class coverage diagnostics, since unconditional generation can shift class
  proportions and affect FID.

Real stats must be separate:

- high20 generated samples -> high20 test real stats for the primary report
- low20 generated samples -> low20 test real stats for the primary report
- train real stats may be cached separately for overfitting checks

Real stats cache paths must include:

- dataset name
- subset name, such as `high20` or `low20`
- split, such as `train` or `test`
- number of real images
- feature extractor
- manifest hash or manifest version

Mechanism diagnostics:

- generated residual tail score distribution
- high-pass `abs_p4` / `abs_p5`
- robust sigma
- skew balance
- gap between generated and real subset tail metrics
- nuisance covariates such as edge density, luminance mean/std, contrast, and
  class-conditioned tail-score quantiles

FID answers image distribution quality. Tail diagnostics check whether the
sampler matches the intended residual-tail mechanism.

Implementation note: residual-tail diagnostics are required for the final
mechanism report, but they can be a second milestone after manifest loading and
matching FID are correct.

## Implementation Plan

1. Add a reproducible manifest builder.
   - File: `tools/build_cifar10_tail_manifest.py`
   - Compute the documented luminance residual tail score.
   - Rank samples within each CIFAR-10 class.
   - Emit train/test manifests for `high20` and `low20`.
   - Emit optional `middle20` / `random20` only after the primary path is stable.
   - Record counts, class histograms, score quantiles, IQR-zero counts,
     manifest hashes, and builder parameters.

2. Add split-aware dataset support.
   - Extend `datasets/vision.py` with a `cifar10_tail` alias.
   - Generalize manifest loading so train and test manifests are both valid.
   - Add explicit config support for either `train_manifest_path` /
     `test_manifest_path` or `manifest_paths.train` / `manifest_paths.test`.
   - Preserve backward compatibility with existing `manifest_path` for
     `cifar10_lt`.
   - Ensure `eval.real_split = "test"` uses the test manifest, not full CIFAR-10.
   - Preserve default behavior for existing datasets.

3. Add benchmark/config support.
   - Extend `core/benchmark.py` for `benchmark.id = "cifar10_tail"`.
   - Avoid hardcoded `cifar10_lt` real-stats names for the new benchmark.
   - Add config files:
     - `config/cifar10_tail/base.toml`
     - `config/cifar10_tail/smoke-high20.toml`
     - `config/cifar10_tail/smoke-low20.toml`
   - Add `scripts/run_cifar10_tail_matrix.py`, modeled after
     `scripts/run_cifar10_lt_matrix.py`.
   - Keep sampler, subset, train/test manifest paths, seeds, and eval settings
     configurable.

4. Add smoke tests and unit tests.
   - File: `tests/test_cifar10_tail.py`
   - File: `tests/test_cifar10_tail_matrix.py`
   - Tail score computation is deterministic.
   - Per-class top/bottom selection is balanced.
   - Manifest schema is valid.
   - `cifar10_tail` dataset alias loads train and test manifests.
   - Benchmark config fills expected defaults.
   - Runner/eval receive the correct split-specific manifest.
   - `tests/test_eval_fid_pipeline.py` covers split manifest FID caching.
   - `tests/test_config.py` covers the new smoke/base configs.

5. Run the first validation commands.
   - CPU tests:
     `uv run --extra cpu pytest`
   - Smoke training:
     `uv run --extra cpu python run.py --config config/cifar10_tail/smoke-high20.toml`
   - Matching low-tail smoke:
     `uv run --extra cpu python run.py --config config/cifar10_tail/smoke-low20.toml`
   - Smoke evaluation should write FID summary, sample grid, and real stats.

6. Cache real FID stats.
   - high20 test real stats for the primary metric
   - low20 test real stats for the primary metric
   - high20 train real stats for overfitting diagnostics
   - low20 train real stats for overfitting diagnostics
   - Include subset, split, number of real images, extractor, and manifest hash
     in every cache path.
   - Use deterministic seeds and record paths in config.

7. Run the minimum training matrix.
   - high20 Gaussian, 3 seeds
   - high20 PVN, 3 seeds
   - low20 Gaussian, 3 seeds
   - low20 PVN, 3 seeds
   - For pilot runs, one seed is acceptable only to validate runtime and logs.

8. Decide next expansion from results.
   - If PVN helps mainly on high20, repeat with high10/low10 and add sampler
     controls before a broad alpha/beta sweep.
   - If PVN helps equally on high20 and low20, investigate whether the effect is
     general optimization or regularization.
   - If PVN does not help on high20, inspect generated tail diagnostics before
     expanding the sweep.

9. Add residual-tail diagnostics as a dedicated eval milestone.
   - Prefer a reusable module such as `metrics/texture_stats.py` or
     `metrics/tail_stats.py` rather than duplicating manifest-builder logic.
   - Use the same tail statistic for real and generated images.
   - Write diagnostics into eval JSON summaries and `metrics.jsonl`.
   - Add tests for shape, determinism, finite values, and real/generated parity.

## Success Criteria

Data readiness:

- Manifests are reproducible from CIFAR-10 and builder parameters.
- Every subset is class-balanced.
- high20 and low20 have clearly separated tail score distributions.
- Manifest summaries include counts, class histograms, score quantiles, and
  hashes.
- Train and test manifests both load through the same dataset path.

Training readiness:

- Smoke configs run on CPU without dataset downloads in tests.
- Existing CIFAR10_LT and DDPM behavior remains unchanged.
- FID real stats paths are split-aware, subset-aware, and manifest-hash-aware.

Experimental readiness:

- The four-cell matrix with repeated seeds can compare sampler x tailness
  interaction.
- Each claim-bearing run logs FID, class coverage, and enough metadata to
  compute the primary difference-in-differences estimate.
- Residual-tail diagnostics are available before making a mechanism claim.
- Results can distinguish image quality effects from residual-tail mechanism
  effects.

## Known Risks

- Tail score may correlate with semantic difficulty, object edges, contrast, or
  background structure. Low-tail control reduces this confound but does not
  remove it completely.
- Global thresholds would change class distribution and should not be used for
  the primary benchmark.
- The current probe artifacts under `.agents/` are local scratch files, not
  durable evidence. The manifest builder and committed summaries should become
  the reproducible source of truth.
- FID alone is insufficient for the mechanism claim; residual-tail diagnostics
  must be reported alongside it.
- The held-out test subsets have only about 2000 real images each, so FID may
  have high variance. Use repeated seeds and confidence intervals where
  possible.
- If split-aware manifest loading is not implemented, FID can silently evaluate
  against full CIFAR-10 instead of the selected subset.
