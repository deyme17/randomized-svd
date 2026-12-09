# RSVD vs deterministic SVD on real Mistral-7B attention weights

## Setup

Weights: `mistralai/Mistral-7B-Instruct-v0.2` (Instruct, not the base model), layers 0 / 16 / 31, projections `q`, `k`, `v`, `o`: 12 matrices.
Extracted by `scripts/load_mistral_weights.py` (bf16 -> float32 is exact), stored as C-ordered float32 `.npy` in `weights/mistral/`.
HF layout `(out, in)`: `q_proj`, `o_proj` are 4096x4096; `k_proj`, `v_proj` are 1024x4096 (GQA).

Optimal error: one full `gesdd` per matrix (values only, `scripts/weight_spectrum.py`), then the Eckart-Young error from the tail energy
(`sqrt(sum_{i>k} s_i^2 / sum s_i^2)`, computed in float64). Spectra are cached as `weights/mistral/spectrum_<name>.npy`.

Benchmark: `benchmark_rsvd.py` extended with a loader for real matrices (`optimal` comes from the cached spectrum instead of a known `s`).
float32, RSVD with `p = 10`, `q in {1, 2}`, `householder_qr` (nb=64), NumPy `@` on C-order `X`; baseline `DeterministicSVD` with `gesdd`.
Ranks 16 / 64 / 256 / 512 on all 12 matrices; k = 1024 additionally on the six 4096x4096 matrices
(on 1024x4096 matrices k = 1024 is full rank and `A @ B` is larger than `W`, so it was skipped).
162 rows in total.

Results: `results/application/mistral_L0.csv`, `mistral_L16.csv`, `mistral_L31.csv` (48 rows each, k <= 512),
`mistral_k1024.csv` (18 rows, k = 1024).

## Decision

| Component | Choice |
|---|---|
| Defaults for real weights | `p = 10`, `q = 1` (same as on synthetic data) |
| `q = 2` | when the last few percent matter: excess error over optimal is 2-3x smaller for about +30-50% time |
| Matrices worth compressing by low-rank SVD | only layer-0 `q_proj` and `k_proj`; the other 10 of 12 are not compressible in the useful range |
| dtype | float32: all optimal errors are >= 0.02, far above the float32 floor (~1e-5), so no `nan` ratios |
| Peak memory | RSVD adds less than the size of `X` up to k = 256 (4096x4096) and 5-46x less than `gesdd` there; at k = 512 on 1024x4096 it matches `gesdd` (see "Peak memory") |
| Inference of the low-rank layer (CPU) | `(x @ B_t) @ A_t` with contiguous factors; speedup follows `mn / (k(m+n))` for k >= 512 and departs from it for small k (see "Inference speedup") |

## Compressibility: the spectra are much flatter than expected

Prediction before measuring: `power1.0`-like spectrum, optimal error ~5e-2 at k = 256. Measured: that holds only for layer-0 `q`/`k`
(0.089 / 0.074). For the other 10 matrices the optimal error at k = 256 is 0.54-0.81, i.e. closer to `flat` and `power0.5`
than to `power1.0`. A rank-256 factorization of a 4096x4096 matrix discards a tail of 3840 singular values, and even if each
is small, together they carry most of the energy.

Optimal relative Frobenius error (`-` = not applicable, full rank at k = 1024 for 1024x4096; `s1/s256` = `s_1 / s_256`):

| matrix | shape | k=64 | k=256 | k=512 | k=1024 | s1/s256 |
|---|---|---:|---:|---:|---:|---:|
| L0 q | 4096x4096 | 0.239 | 0.089 | 0.048 | 0.020 | 64.3 |
| L0 k | 1024x4096 | 0.209 | 0.074 | 0.033 | - | 68.5 |
| L0 v | 1024x4096 | 0.843 | 0.545 | 0.286 | - | 3.0 |
| L0 o | 4096x4096 | 0.886 | 0.715 | 0.555 | 0.368 | 3.3 |
| L16 q | 4096x4096 | 0.891 | 0.725 | 0.589 | 0.410 | 3.8 |
| L16 k | 1024x4096 | 0.820 | 0.540 | 0.314 | - | 3.8 |
| L16 v | 1024x4096 | 0.930 | 0.742 | 0.513 | - | 1.3 |
| L16 o | 4096x4096 | 0.929 | 0.807 | 0.687 | 0.501 | 2.1 |
| L31 q | 4096x4096 | 0.889 | 0.748 | 0.629 | 0.455 | 5.9 |
| L31 k | 1024x4096 | 0.833 | 0.573 | 0.345 | - | 4.6 |
| L31 v | 1024x4096 | 0.882 | 0.670 | 0.452 | - | 2.2 |
| L31 o | 4096x4096 | 0.920 | 0.799 | 0.672 | 0.473 | 6.7 |

Parameter saving `mn / (k(m+n))`; break-even is k = 2048 for 4096x4096 and k = 819 for 1024x4096:

| k | 4096x4096 | 1024x4096 |
|---:|---:|---:|
| 16 | 128x | 51x |
| 64 | 32x | 12.8x |
| 256 | 8x | 3.2x |
| 512 | 4x | 1.6x |
| 1024 | 2x | 0.8x (larger than `W`) |

- **Error <= 0.3 inside the useful range** is reached only by L0 `q` (k = 64: error 0.24, 32x fewer parameters), L0 `k`
  (k = 64: 0.21, 12.8x) and, marginally, L0 `v` at k = 512 (0.286, only 1.6x). For the other 4096x4096 matrices the error is still
  0.37-0.50 at k = 1024 (2x saving); k above 1024 was not measured, but any crossing there gives less than 2x saving.
  The `k_proj`/`v_proj` matrices of L16/L31 are at 0.31-0.51 at k = 512 (1.6x).
- **Why layer 0 `q`/`k` are special is not established.** Hypothesis (not tested): layer 0 works directly on token embeddings,
  which may have low effective rank. Treat it as a guess in the report.
- **`v_proj` is the flattest** (`s_1 / s_256` as low as 1.3 in L16): a nearly isotropic matrix, with almost nothing to compress.
- **A near-optimal RSVD does not help here:** the optimal error itself is the limit. This confirms the synthetic finding
  (`flat` / `power0.5`) on real weights.
- The error is a weight-space (Frobenius) quantity. Its effect on model quality (perplexity) was not measured.

## Accuracy of RSVD: error / optimal error

`p = 10`, ratio over all 12 matrices (k = 1024 only on 4096x4096):

| k | q=1 | q=2 |
|---:|---:|---:|
| 16 | 1.00-1.01 | 1.00-1.01 |
| 64 | 1.01-1.03 | 1.00-1.01 |
| 256 | 1.04-1.08 | 1.02-1.03 |
| 512 | 1.06-1.10 | 1.02-1.05 |
| 1024 | 1.08-1.09 | 1.03 |

- The ratio grows with k, as on synthetic data: with a flat spectrum many singular values lie close to `sigma_k`, so the sketch separates them less well.
- The maximum is 1.10 at `q = 1` and 1.05 at `q = 2`, slightly above the synthetic maxima (1.06 / 1.02), though the synthetic grid stopped at k = 256
  and here k reaches 50% of the full rank on 1024x4096. At k = 256 the comparison is fair: 1.04-1.08 vs at most 1.06 (synthetic, 1024x4096), a small difference.
- The 1024x4096 matrices have a higher ratio than the 4096x4096 ones at the same k (1.06-1.08 vs 1.04-1.05 at k = 256), consistent with a larger k / min(m, n).
- `q = 2` cuts the excess error (ratio - 1) by about 2-3x, e.g. L16 `q`, k = 1024: 0.443 -> 0.422 against optimal 0.410.
- The absolute gap is small: at most about 0.04 above optimal at `q = 1` (L16 `v`, k = 512: 0.566 vs 0.513).

## Speed

4096x4096 float32. `gesdd` takes 16.2-19.0 s (independent of k). RSVD time in ms (`p = 10`, typical value over the six matrices):

| k | q=1 | q=2 | speedup vs `gesdd` at q=1 |
|---:|---:|---:|---:|
| 16 | ~40 | ~60 | ~410x |
| 64 | ~85 | ~120 | ~200x |
| 256 | ~318 | ~450 | ~53x |
| 512 | ~780-870 | ~1100-1500 | ~21x |
| 1024 | ~2500-2600 | ~3700-4000 | ~6.5x |

1024x4096 float32. `gesdd` takes 1.3-3.4 s; RSVD at `q = 1` takes ~15 / ~44 / ~185 / ~470-620 ms for k = 16 / 64 / 256 / 512,
giving speedups of about 90-120x / 30-40x / 7-11x / 3-4x.

- These speedups agree with the synthetic float32 results (~410x / ~180x / ~47x on 4096x4096; ~110x / ~35x / ~8x on 1024x4096).
- RSVD time does not depend on the matrix content (all 4096x4096 matrices give the same times within a few percent).
- `q = 2` costs about +30-50% over `q = 1` (noisier at k = 512).
- `gesvd` (closer to classical Golub-Kahan), measured once in the memory runs on L16 `q_proj` float32: 697 s vs 16.6 s for `gesdd` (42x slower), and 5.9 s vs 1.9 s on
  L16 `k_proj` (3.1x). Against RSVD (k = 64, `q = 1`, ~85 ms) that is about 8000x on 4096x4096.
- **The fast regime and the useful regime barely overlap.** RSVD is 200-400x faster at k <= 64, but at k = 64 the error is 0.82-0.93 on ten of the
  twelve matrices. Where compression is accurate (L0 `q`/`k`, k = 64), RSVD takes about 85 ms (4096x4096) or 44 ms (1024x4096) vs 17 s / 1.5 s for `gesdd`.

## Peak memory

`scripts/benchmark_memory.py` runs `scripts/benchmark_rss.py` in a fresh process per configuration (peak RSS cannot be reset inside a process).
float32, L16 `q_proj` (4096x4096, `X` = 64 MiB) and L16 `k_proj` (1024x4096, `X` = 16 MiB). RSVD with `p = 10`, `q = 1`, k = 16 / 64 / 256 / 512;
`gesdd` and `gesvd` once per matrix (k = 64; the full SVD does not depend on k). Metric: peak working set after `fit` minus RSS before `fit`
(after a warm-up `fit` on a 256x256 matrix), read before `reconstruction_error()`. 12 rows, all `ok`: `results/application/memory.csv`.

Peak delta in MiB (in brackets: multiple of the size of `X`):

| method | 4096x4096 | 1024x4096 |
|---|---:|---:|
| RSVD k = 16 | 10.6 (0.17) | 10.2 (0.64) |
| RSVD k = 64 | 18.8 (0.29) | 16.5 (1.03) |
| RSVD k = 256 | 51.7 (0.81) | 44.2 (2.76) |
| RSVD k = 512 | 89.2 (1.39) | 74.1 (4.63) |
| `gesdd` | 487.5 (7.6) | 78.2 (4.9) |
| `gesvd` | 324.6 (5.1) | 68.3 (4.3) |

- **RSVD memory grows about linearly with the sketch size `l = k + 10`:** roughly 0.16 MiB per sketch column on 4096x4096 and 0.13 MiB on 1024x4096.
  One `n x l` float32 array costs 0.0156 MiB per column, so about 8-10 such arrays are alive at the peak. Hypothesis, not verified: the sketches (`Omega`, `Y`,
  `X.T @ Q`, `B`) plus the work copies of `householder_qr` (padded buffers, panels, `V`, `T`) and the small SVD.
- **RSVD vs `gesdd`:** `gesdd` needs 46x / 26x / 9.4x / 5.5x more memory than RSVD at k = 16 / 64 / 256 / 512 on 4096x4096, and 7.7x / 4.7x / 1.8x / 1.06x on 1024x4096.
  On the smaller matrix at k = 512 (half of the full rank) RSVD needs as much as `gesdd`: the saving vanishes when `l` approaches `min(m, n)`.
- **`gesvd` uses less memory than `gesdd`** (325 vs 488 MiB on 4096x4096) but is 42x slower. Both need at least about 3x the size of `X`
  (copy of the input, `U`, `Vh`); the rest is LAPACK workspace, larger for `gesdd` (hypothesis, split not measured).
- **At the useful rank** (L0 `q`, k = 64 on 4096x4096) RSVD adds about 19 MiB, against 325-488 MiB for the full SVD. Allocations depend only on shape, dtype and `l`,
  not on the values, so the L16 figures apply to the other matrices of the same shape.
- **Warm-up spike ruled out** (open point of the synthetic study): the peak right after the warm-up exceeds RSS before `fit` by 0 MiB for RSVD
  and by at most 1.5 MiB for `gesdd`/`gesvd`, negligible against deltas of 10-490 MiB.
- Sanity checks: RSS before `fit` differs between the two matrix shapes by 48 MiB = 64 - 16 MiB (the loaded `X` is in the baseline, not in the delta);
  `gesvd` is 4.3x the size of `X` here vs 4.0x in the earlier float64 run.
- `fit_time_ms` in this table is one cold run (RSVD k = 16 on 4096x4096: 254 ms vs about 40 ms best-of-5 in the speed benchmark), so it must not be used for speed.

## Inference speedup of the compressed layer

`scripts/benchmark_inference.py`: `y = x @ W.T` vs `y = (x @ B_t) @ A_t`, with `B_t = V_T.T` (in x k) and `A_t = (U * S).T` (k x out),
both stored C-contiguous. CPU, float32, NumPy `@`, OpenBLAS with 8 threads, best of 50 runs, random Gaussian `x`.
Matrices: L0 `q_proj` ("easy") and L16 `q_proj` ("hard"), both 4096x4096, RSVD with `p = 10`, `q = 1`; batch sizes 1 / 8 / 64.
Results: `results/application/inference.csv` (30 rows). `out err` (relative error of `y` on random `x`) matches the weight error within about 0.03.

The original layer takes about 2.0 / 4.3 / 10 ms for batch 1 / 8 / 64 (the 64 MiB `W` is read from RAM on every call).
Speedup (original time / low-rank time), `L0 q` and `L16 q` at batch 1 / 8 / 64, next to the operation-count gain `mn / (k(m+n))`:

| k | ops gain | L0 q (error) | L16 q (error) |
|---:|---:|---|---|
| 16 | 128x | 153 / 53 / 19x (0.47) | 128 / 45 / 22x (0.97) |
| 64 | 32x | 50 / 20 / 16x (0.25) | 51 / 19 / 16x (0.91) |
| 256 | 8x | 9.3 / 6.3 / 6.3x (0.09) | 7.2 / 7.4 / 6.8x (0.76) |
| 512 | 4x | 4.2 / 4.2 / 4.0x (0.05) | 4.0 / 4.2 / 4.0x (0.62) |
| 1024 | 2x | 1.6 / 2.2 / 2.1x (0.02) | 1.8 / 2.1 / 2.1x (0.44) |

The error in brackets is the weight error `||W - AB||_F / ||W||_F` of the RSVD factorization.

- **For k >= 512 the speedup equals the operation-count gain** (about 4x at k = 512, about 2x at k = 1024) at every batch size. The gain is real but modest.
- **For small k the operation count is a poor predictor.** At batch 1 the speedup can exceed it (k = 64: 50x vs 32x; k = 16: 153x vs 128x).
  Hypothesis, not tested: the factors (0.5 MiB at k = 16, 2 MiB at k = 64) stay in cache between repeats, while the 64 MiB `W` is re-read from RAM.
  At k = 256 the factors are 8 MiB and the advantage is gone (9.3x vs 8x).
- **At batch 8 and 64 small k falls far below the operation-count gain** (k = 16: 19-22x vs 128x; k = 64: 16x vs 32x at batch 64). The original layer
  becomes more efficient per FLOP with a larger batch (10 ms for 2.1 GFLOP, about 200 GFLOP/s), while the two skinny products do not (k = 16, batch 64: 0.5 ms, about 30 GFLOP/s).
  Not investigated further.
- **Speedup together with error (the useful result).** L0 `q`, k = 64: 16-50x faster for 0.25 error, the only configuration on the grid that
  meets "error <= 0.3 with a large speedup". k = 256 gives 6-9x at 0.09 error. On L16 `q` there is no useful point: k = 1024 gives about 2x at 0.44 error,
  and the fast settings (k <= 256) have errors of 0.76-0.97.
- The measured gains confirm the planning estimate: for 4096x4096, k must be well below 2048 to win, and on real weights the weight error is
  the limiting factor, not the speed.

## Limitations

- One machine, one seed. The BLAS thread count was not recorded.
- `gesdd` is timed with very few repeats (`gesdd` is k-independent, yet its time on one 1024x4096 matrix varies between 1.3 and 3.4 s), so
  speedups on 1024x4096 are reliable to a factor of about 2 only. The 4096x4096 baseline is stable within ~15%.
- `q = 0`, other `p` values and float64 were not run on real weights (see the synthetic study for those).
- Only layers 0, 16 and 31 of one model (Instruct v0.2); the spectrum of other layers is unknown. k above 1024 is not measured.
- Perplexity was not measured in this step.
- Memory: one run per configuration, float32 only, `q = 1` only (the earlier synthetic float64 run used `q = 2`), no VRAM (CPU only).
  The metric is the peak working set from `psutil` (Windows), which includes memory freed and reused inside `fit`; it is not the sum of the live arrays.
- Inference: CPU only (no GPU, so no VRAM figures), one isolated layer, only `q_proj` of two layers (the 1024x4096 `k`/`v` were not timed).
  The layer is repeated 50 times in a row and the best run is kept, so the factors stay in cache; in a full model, 32 layers evict each other
  and the gain for small k and batch 1 is probably lower than measured here (closer to the operation-count gain).
- Inference error is measured on random Gaussian inputs. Real activations are not isotropic and may align differently with the top singular
  directions, so the output error on real data can differ from the weight error.
- The cache explanation for speedups above the operation-count gain is a hypothesis; no cache counters were measured.
- Per-stage times are in the CSV files (`ms_*` columns) but were not analysed here.