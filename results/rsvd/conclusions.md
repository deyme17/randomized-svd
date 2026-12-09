# RSVD vs deterministic SVD on synthetic spectra: decision

## Setup

`scripts/benchmark_rsvd.py` (time and error) and `scripts/benchmark_rss.py` (peak memory, one configuration per process). `W = U diag(s) V^T` with random orthonormal `U`, `V` (from the custom `householder_qr`), so the optimal rank-k relative error `sqrt(sum_{i>k} s_i^2) / ||s||` is known exactly. Matrices are generated in float64, cached, then cast to the target dtype.

Grid: shapes 4096x4096 and 1024x4096; spectra `exp` (`2^(-i/10)`), `power0.5`, `power1.0`, `power1.5`, `flat` (linear 1.0 -> 0.8); dtypes float64 and float32; k = 16 / 64 / 256; p = 5 / 10 / 20; q = 0 / 1 / 2; seed 0.
RSVD: best of 5 `fit` calls, QR solver is the custom `householder_qr` (nb=64), matmuls are NumPy `@` on C-order `X`.
Baseline: `DeterministicSVD` with `gesdd`, one timed run after one warm-up. 600 rows, no failures.

`gesvd` was run separately (float64, exp, k=64 only, p=10, q=1 as the reference point), because it is much slower.

Memory: peak RSS delta = peak RSS after `fit` minus RSS before `fit`, measured in a fresh process per configuration. The matrix is loaded already in the target dtype, a warm-up `fit` (same algorithm, parameters and dtype, 256x256 input) runs first, and the peak is read before `reconstruction_error()`. Only two configurations were measured so far (see "Peak memory").

Results: `results/rsvd/gesdd_benchmark.csv` (full grid), `results/rsvd/gesvd_benchmark.csv` (`gesvd`). Memory results are console output only, not saved to a CSV yet.

## Decision

| Component | Choice |
|---|---|
| Default `n_power_iterations` | `q = 1` |
| Default `oversampling` | `p = 10` |
| `q = 2` | only when the last few percent of error matter (about +40% time over `q = 1`) |
| `q = 0` | not recommended: error up to 1.8x optimal on power-law spectra at k = 256 |
| dtype | float32 is fine for target errors above about 1e-5; use float64 below that |

`q` matters far more than `p`: at `q >= 1` the oversampling barely changes the error, while `p` still costs time.

## Accuracy: error / optimal error

Measured in float64 (float32 gives the same ratios within 0.1% wherever the optimal error is above about 2e-3).
Ratio at p = 10, 4096x4096, worst k = 256:

| spectrum | optimal error (k=256) | q=0 | q=1 | q=2 |
|---|---:|---:|---:|---:|
| exp | 2.0e-8 | 3.26 | 1.00 | 1.00 |
| power1.5 | 2.5e-3 | 1.82 | 1.05 | 1.01 |
| power1.0 | 4.7e-2 | 1.55 | 1.04 | 1.01 |
| power0.5 | 0.56 | 1.23 | 1.03 | 1.01 |
| flat | 0.96 | 1.01 | 1.01 | 1.00 |

- At `q = 1` the ratio is at most 1.06 over the whole grid (both shapes, all spectra, all p); at `q = 2` it is at most 1.02.
- The ratio grows with k and with spectrum decay at `q = 0`, and a larger `p` only helps where the tail is steep:
  `exp`, k=64: 2.32 / 1.75 / 1.23 for p = 5 / 10 / 20 at `q = 0`, but 1.02 / 1.00 / 1.00 at `q = 1`.
  On `power1.0` and `power0.5` at `q = 0`, going from p = 5 to p = 20 changes the ratio by only 0.03-0.2.
- **A ratio near 1 does not mean the matrix is compressible.** On `flat` and `power0.5` RSVD is near-optimal, but the optimal error itself is 0.56-0.99 at k <= 256, so a rank-k factorization is useless there. Compressibility depends on the spectrum (check the real weights), not on RSVD quality.
- 1024x4096 gives the same picture as 4096x4096 (maximum ratio 1.06 at `q = 1`).

## Speed

Time in ms at p = 10, mean over spectra (RSVD time does not depend on the spectrum: median spread between spectra 6%, maximum 38%). `gesdd` is constant in k: 4096x4096 float64 ~30.8 s, float32 ~15.1 s; 1024x4096 float64 ~2.0 s, float32 ~1.5 s.

4096x4096, float64:

| k | q=0 | q=1 | q=2 | speedup vs `gesdd` at q=1 |
|---:|---:|---:|---:|---:|
| 16 | 32 | 65 | 105 | ~470x |
| 64 | 76 | 147 | 203 | ~210x |
| 256 | 333 | 588 | 827 | ~52x |

Speedup at `q = 1`, p = 10 for the other combinations:

| X | dtype | k=16 | k=64 | k=256 |
|---|---|---:|---:|---:|
| 4096x4096 | float64 | ~470x | ~210x | ~52x |
| 4096x4096 | float32 | ~410x | ~180x | ~47x |
| 1024x4096 | float64 | ~92x | ~32x | ~7x |
| 1024x4096 | float32 | ~110x | ~35x | ~8x |

- Speedup shrinks with k because RSVD cost grows with the sketch size `l = k + p` while `gesdd` does not depend on k.
  The gain is also much smaller on the 1024x4096 matrix, where `gesdd` is already cheap.
- Cost of `q`: about +40-100% from `q = 0` to `q = 1`, then about +30-40% to `q = 2`. A larger `p` is cheap:
  k=64, `q = 1`: 134 / 147 / 156 ms for p = 5 / 10 / 20.

## `gesvd` baseline (closer to Golub-Kahan)

float64, exp, k = 64, one timed run after warm-up:

| X | `gesvd` | `gesdd` | RSVD (p=10, q=1) | `gesvd` / `gesdd` | `gesvd` / RSVD |
|---|---:|---:|---:|---:|---:|
| 4096x4096 | 800.8 s | ~30 s | 142.8 ms | ~26x | ~5600x |
| 1024x4096 | 6.1 s | ~2.0 s | 66.1 ms | ~3x | ~93x |

Both drivers reach the optimal error (ratio 1.00). `gesvd` was not run in float32 or on other spectra and k:
the full SVD does not depend on k, and `gesdd` was already the same for every spectrum.

## Peak memory (two configurations only)

float64, exp, 1024x4096, k = 64. `X` itself is 32 MiB (1024 * 4096 * 8 bytes). Values in MiB, one run each:

| algorithm | peak RSS before `fit` | RSS before `fit` | peak RSS | peak delta | delta / size of `X` |
|---|---:|---:|---:|---:|---:|
| RSVD (p=10, q=2) | 140.4 | 141.1 | 166.4 | 25.2 | 0.79 |
| `gesvd` | 111.3 | 107.5 | 235.4 | 127.9 | 4.0 |

- RSVD needs about 5x less extra memory than `gesvd` (25 vs 128 MiB), and less than the size of `X` itself.
  Its delta is about the size of the sketches and QR/SVD temporaries, which scale with `l = k + p`, while the `gesvd` delta scales
  with the size of `X`.
- `gesvd` adds about 4 times the size of `X`. This is consistent with a copy of the input (LAPACK overwrites its input, and SciPy copies it
  unless told otherwise), the output factors `U` (1024x1024) and `Vh` (1024x4096) and the LAPACK workspace, but that split was not measured.
- RSS before `fit` differs by 34 MiB (141 vs 107) because the RSVD process has already loaded Numba and its compiled kernels during the
  warm-up. This is why the delta is reported, not the absolute peak. The absolute numbers include about 100 MiB of the Python, NumPy and SciPy baseline.
- The numbers for the `n x l` arrays are small here: `Omega`, `X.T @ Q` and `B` are about 2.3 MiB each at `l = 74`.
  Most of the 25 MiB would therefore be temporaries (QR work copies, the small SVD). Not verified.

## Per-stage time (exp, float64, 4096x4096, p = 10)

Stage columns come from the first partial run (27 RSVD rows). The stages sum to 0.96 of `ms` on median (0.77-1.30);
the missing part is mainly the generation of `Omega`, which is not timed. `qr` is the sum of all QR calls (1 + 2q).

| k | q | X@Omega | power matmuls | Q.T@X | qr | small SVD |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 0 | 10.4 | 0 | 10.3 | 2.9 | 5.5 |
| 64 | 0 | 16.7 | 0 | 19.2 | 11.5 | 23.3 |
| 256 | 0 | 59.4 | 0 | 63.6 | 62.2 | 126.1 |
| 256 | 2 | 59.6 | 246.0 | 63.1 | 330.6 | 126.7 |

- At `q = 0` the small SVD of the (l x n) matrix becomes the largest stage as k grows (19% of time at k=16, 40% at k=256).
- With power iterations the time moves to QR and the power matmuls: at k=256, `q = 2`, QR is ~40% and the power matmuls ~30%, while the small SVD falls to ~15%. The small SVD itself does not change with `q`.

## float32 vs float64

- Time: RSVD is 1.3-1.9x faster in float32 (median 1.45-1.8x per shape and k). `gesdd` gains 2.0x on 4096x4096 and only 1.3x on 1024x4096.
- Accuracy: float32 and float64 errors agree to 0.1% wherever the optimal error is above about 2e-3.
- **float32 error floor.** For `exp`, k = 256 (optimal 2.0e-8) the float32 error is 1.5e-6 - 1.6e-6, 75-83x above optimal, and `gesdd` in float32 sits at the same level (1.6e-6). So it is the precision of the data and of `sgesdd`, not a flaw of RSVD. The ratio is undefined there: `ratio = nan` is written for optimal error below 1e-5 (float32) or 1e-12 (float64). This affects 20 float32 rows (`exp`, k = 256); in float64 the same case gives a ratio (1.00 at `q >= 1`, 1.9-4.4 at `q = 0`).

## Limitations

- One machine and one seed (0) per matrix. The BLAS thread count was not recorded for this run.
- `gesdd` and `gesvd` are timed once after a warm-up, so their times are noisy: `gesdd` float64 4096x4096 varied between 28.1 s and 33.6 s over the matrices. Speedups are reliable to an order of magnitude, not to a few percent.
- Per-stage times only for one spectrum, dtype and shape; they cover about 96% of the time.
- Memory: two single runs (float64, 1024x4096, k = 64), so there is no dependence on k, shape, dtype, `p` or `q` yet. Peak RSS is a lifetime maximum, so the delta could in principle include a spike from the warm-up (Numba), not only from `fit`. It was not ruled out; logging the peak right after the warm-up would show it.
- Q orthogonality in float32 was not measured directly; only the final reconstruction error was checked.