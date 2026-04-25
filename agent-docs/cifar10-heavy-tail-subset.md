# CIFAR-10 Heavy-Tail Subset Probe

Date: 2026-04-23

This note records a local probe for moving from texture-only heavy-tail
benchmarks to a heavy-tail subset within meaningful images.

## Goal

Find whether CIFAR-10 contains useful heavy-tail and low-tail subsets under the
same local high-pass residual statistic previously used for heavy-tail probing:

```text
luminance = RGB -> Y
residual = luminance - 5x5 local mean
z = (residual - median(residual)) / (IQR(residual) / 1.349)
tail score = count of pixels where |z| > 4
```

CIFAR-10 images are 32x32, so each pixel is `1 / 1024 = 0.0009765625` of the
image. Tail probabilities should therefore be interpreted as integer counts.

## Local Data

- Dataset root: `data/torchvision`
- Train split: 50,000 images
- Test split: 10,000 images
- Kernel: 5x5 reflect-padded local mean
- Scratch outputs:
  - `.agents/cifar10_tail_probe_summary.json`
  - `.agents/cifar10_tail_class_summary.json`
  - `.agents/cifar10_tail_examples.png`

## Train Split Result

`abs_count4 = number of pixels with |z| > 4`.

Quantiles:

```text
q00  = 0
q10  = 1
q25  = 5
q50  = 17
q75  = 49
q90  = 121
q95  = 176
q99  = 270
max  = 457
```

Counts:

```text
abs_count4 == 0: 3900
abs_count4 >= 2 : 43712
abs_count4 >= 6 : 36528
abs_count4 >= 16: 25808
abs_count4 >= 32: 17225
```

The test split is very similar:

```text
q10 = 1, q25 = 5, q50 = 17, q75 = 50, q90 = 123, q95 = 181
```

## Class Bias

Global tail thresholds are class-biased. In the train split, high tail counts
are especially common in `airplane` and `ship`; low tail counts are more common
in `automobile`, `frog`, and `truck`.

Per-class train summary:

```text
class       mean  median  zero  ge6   ge16  ge32  ge64  ge128
airplane   108.65 88      98    4660  4260  3739  2995  1824
automobile 23.40  9       574   3166  1856  1009  454   165
bird       61.85  31      214   4157  3325  2499  1625  856
cat        30.40  15      366   3655  2434  1451  686   216
deer       21.59  12      336   3463  2050  979   351   88
dog        28.90  17      269   3909  2599  1505  614   133
frog       18.18  7       745   2684  1500  785   319   110
horse      23.11  12      479   3359  2094  1090  396   113
ship       73.61  57      138   4521  3991  3304  2316  996
truck      19.30  8       681   2954  1699  864   360   99
```

## Recommended Subset Definition

Use per-class rank rather than a global absolute threshold.

Candidate balanced train subsets:

```text
N=250/class:  low 2500 images, max count4=4,  mean=0.19
              high 2500 images, min count4=76, mean=183.49

N=500/class:  low 5000 images, max count4=9,  mean=0.80
              high 5000 images, min count4=46, mean=149.25

N=1000/class: low 10000 images, max count4=23, mean=2.51
              high 10000 images, min count4=25, mean=115.36
```

Recommended first benchmark size:

```text
top 20% per class vs bottom 20% per class
N = 1000/class, 10000 train images per subset
```

This preserves CIFAR-10 semantic classes while creating a large separation in
tail score. A stricter top/bottom 10% split is cleaner statistically but only
gives 5000 train images per subset.

## Interpretation

CIFAR-10 does contain a heavy-tail subset within meaningful images under the
high-pass residual statistic. However, the tail score strongly reflects object
edges, contrast, and foreground/background structure. This is acceptable for a
semantic-image probe, but global thresholding would confound the experiment with
class distribution. Any training/eval manifest should therefore be class-balanced
by construction.

## Next Steps

- Add a reproducible `tools/build_cifar10_tail_manifest.py` builder.
- Support a `cifar10_tail` dataset alias with train/test manifests.
- Start with top/bottom 20% per class, then optionally repeat with top/bottom
  10% after the pipeline is validated.
- Use FID as the primary semantic-image metric, and keep residual tail matching
  as the mechanism metric.
