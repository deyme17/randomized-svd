# Randomized SVD for LLM Weight Compression — Final Report

A computational kernel for low-rank factorization (Randomized SVD, RSVD) in Python/NumPy/Numba, benchmarked against deterministic LAPACK SVD (Golub–Kahan family) and applied to the attention weights of Mistral-7B-Instruct-v0.2.

*Report date: 2026-12-10. Task statement: [STATEMENT.md](STATEMENT.md). Work plan: [WORKPLAN.md](WORKPLAN.md).*

---

## Contents

1. [Summary](#1-summary)
2. [Task and coverage](#2-task-and-coverage)
3. [Implementation](#3-implementation)
4. [Experimental setup](#4-experimental-setup)
5. [Results](#5-results)
   - [5.1 Memory layout: C vs F](#51-memory-layout-c-vs-f)
   - [5.2 Householder QR kernel](#52-householder-qr-kernel)
   - [5.3 RSVD on synthetic spectra](#53-rsvd-on-synthetic-spectra)
   - [5.4 Real Mistral-7B weights: compressibility](#54-real-mistral-7b-weights-compressibility)
   - [5.5 Accuracy of RSVD on real weights](#55-accuracy-of-rsvd-on-real-weights)
   - [5.6 Speed](#56-speed)
   - [5.7 Peak memory](#57-peak-memory)
   - [5.8 Inference speedup of the compressed layer](#58-inference-speedup-of-the-compressed-layer)
6. [Conclusions and recommendations](#6-conclusions-and-recommendations)
7. [Limitations](#7-limitations)
8. [Reproducibility and file index](#8-reproducibility-and-file-index)

---

## 1. Summary

**What was built.** A `BaseSVD` interface with two implementations (`DeterministicSVD` on LAPACK `gesdd`/`gesvd`, `RandomizedSVD` with power iterations), a blocked Householder QR kernel (Numba panel kernels + compact-WY block updates), memory-layout helpers, and a full benchmark suite (accuracy, time, per-stage time, peak RSS, inference latency).

**Headline results** (float32, 12 attention matrices of Mistral-7B-Instruct-v0.2, layers 0/16/31):

| Question | Answer |
|---|---|
| How accurate is RSVD? | Error is **1.00–1.10×** the optimal (Eckart–Young) error at `p=10, q=1`, and **1.00–1.05×** at `q=2`. The ratio grows with `k`. |
| How fast is it? | On 4096×4096: **~410× / ~200× / ~53× / ~21× / ~6.5×** faster than `gesdd` at `k = 16 / 64 / 256 / 512 / 1024` (`q=1`). On 1024×4096: ~90–120× at `k=16`, ~3–4× at `k=512`. |
| How much memory? | RSVD adds **19 MiB** at `k=64` on a 64 MiB matrix, versus **325–488 MiB** for a full SVD (26× less than `gesdd`). The saving vanishes when the sketch size approaches `min(m, n)`. |
| Does the low-rank layer run faster? | For `k ≥ 512` the speedup equals the operation-count gain `mn/(k(m+n))` (≈4× at `k=512`, ≈2× at `k=1024`). For small `k` it is 15–150× depending on batch size. |
| Which weights can be compressed? | **Only layer-0 `q_proj` and `k_proj`.** Their optimal error at `k=64` is 0.24 / 0.21. The other 10 of 12 matrices have optimal error 0.54–0.81 at `k=256` and 0.37–0.50 at `k=1024`. |

**Bottom line.** The kernel does what it is meant to do: it is within a few percent of the optimal approximation and one to two orders of magnitude faster and leaner than a full SVD. But on real LLM weights the *limiting factor is the spectrum of the weights, not the algorithm*: the regime where RSVD is fastest (`k ≤ 64`) is exactly where most attention matrices have errors of 0.8–0.95, so the fast regime and the useful regime barely overlap.

---

## 2. Task and coverage

| Requirement from [STATEMENT.md](STATEMENT.md) | Status | Where |
|---|---|---|
| Vectorized RSVD with fast matrix multiplication (`dgemm` or Numba) | Done | §3.2, §5.1 |
| Fast QR via Householder transformations | Done (blocked, Numba panels) | §3.3, §5.2 |
| Memory/stride management for `Y = WΩ` (C- vs F-contiguity) | Done, benchmarked | §3.4, §5.1 |
| Application to a transformer weight matrix (Mistral-7B) | Done: 12 matrices, 3 layers | §5.4–5.8 |
| Time and peak RAM as a function of `k` | Done (CPU; no VRAM) | §5.6, §5.7 |
| Reconstruction error `‖W − AB‖_F / ‖W‖_F` | Done, against the optimal error | §5.4, §5.5 |
| Inference speedup of the compressed layer | Done (CPU, isolated layer) | §5.8 |

Deviations from the [work plan](WORKPLAN.md): peak memory is measured as the peak working set via `psutil` in a fresh process per configuration (not `memory_profiler`); there is no VRAM measurement because everything ran on CPU; results are stored as one CSV per experiment rather than a single `benchmark_summary.csv`; the accuracy sweep covers `k ∈ {16, 64, 256, 512, 1024}` rather than `{8, …, 256}`.

---

## 3. Implementation

### 3.1 Architecture

![Class diagram of the SVD kernel](architecture/svd_class_uml.png)

- `BaseSVD` (abstract) holds `rank`, an injected `matmul` callable, and the factors `U`, `S`, `V_T`. It provides `reconstruct()` and `reconstruction_error()`; subclasses implement `fit(X)`.
- `DeterministicSVD` wraps `scipy.linalg.svd` (`gesdd` by default, `gesvd` selectable) and truncates to `rank`.
- `RandomizedSVD` has `oversampling`, `n_power_iterations`, `seed`, and *composes* injectable `QRSolver` and `SVDSolver` callables instead of inheriting from `DeterministicSVD`, so the QR and the small SVD can be swapped for testing and benchmarking.
- `Matmul` is a callable protocol `(a, b, trans_a) -> ndarray`, with a NumPy implementation (`np_matmul`) and a SciPy BLAS `gemm` implementation.

### 3.2 Randomized SVD

For `X ∈ ℝ^{m×n}`, target rank `k`, oversampling `p`, sketch size `l = k + p`, and `q` power iterations:

1. `Ω ~ N(0,1)`, shape `n × l`; `Y = X Ω`; `Q = qr(Y)`.
2. Repeat `q` times: `Q_Z = qr(Xᵀ Q)`; `Q = qr(X Q_Z)` (re-orthogonalized after every product).
3. `B = Qᵀ X` (small, `l × n`); `U_small, S, Vᵀ = svd(B)`; `U = Q U_small`.
4. Truncate `U`, `S`, `Vᵀ` to `k`.

The class defaults are `oversampling=0, n_power_iterations=0` (the plain algorithm); the experiments below show that **`p = 10, q = 1`** is the setting to use, and that is what all real-weight benchmarks use.

### 3.3 Householder QR kernel (`src/qr/householder_qr.py`)

- **Blocked, compact-WY.** Panels of `nb` columns are factorized by Numba-JIT BLAS-2 kernels (`_panel_kernel`), each panel is accumulated as `H₀…H_{b−1} = I − V T Vᵀ`, and the trailing matrix and `Q` are updated with matrix products (BLAS-3).
- **Layout.** All work buffers are Fortran-ordered (columns contiguous), with a padded leading dimension to avoid cache-set conflicts from power-of-two column strides.
- **Numerics.** Column scaling before the norm, sign of `α` chosen to avoid cancellation; float32 input stays float32, anything else is computed in float64; the input is never modified.
- `src/qr/householder_qr_baseline.py` keeps the unblocked version as a baseline for §5.2.

### 3.4 Memory and stride management

`ensure_contiguous(A, order)` returns the requested layout and copies only when necessary. Which layout is best for each hot path was decided by measurement (§5.1), not assumed.

### 3.5 Tests

`tests/` contains unit tests for the SVD contract, deterministic and randomized SVD, Householder QR (orthogonality, agreement with `numpy.linalg.qr`) and the memory helper; run with `uv run pytest`. (The test run itself is not part of this report's data.)

---

## 4. Experimental setup

| Item | Value |
|---|---|
| Model | `mistralai/Mistral-7B-Instruct-v0.2` (the Instruct model, not the base) |
| Matrices | `q_proj, k_proj, v_proj, o_proj` of layers 0, 16, 31 → 12 matrices. `q`, `o`: 4096×4096; `k`, `v`: 1024×4096 (grouped-query attention) |
| Storage | bf16 → float32 (exact), C-ordered `.npy` |
| Optimal baseline | Eckart–Young error from one full `gesdd` per matrix (values only): `√(Σ_{i>k} sᵢ² / Σ sᵢ²)`, in float64 |
| RSVD | `p = 10`, `q ∈ {1, 2}` (`q = 0` and `p ∈ {5, 20}` only on synthetic data), `householder_qr` with `nb = 64`, NumPy `@` on C-order `X` |
| Deterministic baseline | `DeterministicSVD` with `gesdd` (and `gesvd` once for memory/time reference) |
| Ranks | 16, 64, 256, 512 on all 12 matrices; 1024 on the six 4096×4096 matrices (162 benchmark rows) |
| Synthetic study | `W = U diag(s) Vᵀ` with random orthonormal `U`, `V` (from the custom `householder_qr`), so the optimal error is exact. Spectra: `exp` (`2^(−i/10)`), `power0.5`, `power1.0`, `power1.5`, `flat` (linear 1.0 → 0.8). Shapes 4096×4096 and 1024×4096; float64 and float32; `k ∈ {16, 64, 256}`, `p ∈ {5, 10, 20}`, `q ∈ {0, 1, 2}`, seed 0; RSVD best of 5, `gesdd` one timed run after a warm-up; 600 rows, no failures |
| C vs F study | Best of 15; shapes 4096×4096 and 1024×4096; `l = 26 / 74 / 266`; `q = 2`; float64 and float32 |
| Platform | CPU only, Windows, OpenBLAS, one machine. Threads: 4 in the float64 C-vs-F run, 8 in the inference benchmark, not recorded elsewhere |

---

## 5. Results

### 5.1 Memory layout: C vs F

**Hot paths per `fit`:** `X @ Ω` (1+q calls), `Xᵀ @ Q` (q calls), `Qᵀ @ X` (1 call), plus the QR of the `m × l` sketch. The study compares layouts of both operands (`CC`, `CF`, `FC`, `FF`) for NumPy `@` and for the SciPy BLAS `gemm` wrapper, at `l = 26 / 74 / 266`.

![Matmul variants relative to NumPy on C-order](../results/figures/cvf_matmul_vs_numpy_C.png)

*Time relative to `numpy` on C-order inputs (1 = same). Marker: geometric mean; bar: min–max over operations and sketch sizes.*

Estimated matmul time per `fit` (ms; `q = 2`): `numpy, all C` was the fastest option in **all 12** configurations. The all-F alternatives pay for a full C→F copy of `X`.

| dtype | X | l | numpy, all C | best alternative |
|---|---|---:|---:|---:|
| float64 | 4096×4096 | 26 | 96.5 | 378.5 |
| float64 | 4096×4096 | 74 | 138.4 | 460.7 |
| float64 | 4096×4096 | 266 | 389.2 | 675.7 |
| float64 | 1024×4096 | 26 | 21.6 | 55.8 |
| float64 | 1024×4096 | 74 | 31.3 | 67.7 |
| float64 | 1024×4096 | 266 | 94.8 | 134.9 |
| float32 | 4096×4096 | 26 | 46.9 | 217.3 |
| float32 | 4096×4096 | 74 | 62.4 | 249.2 |
| float32 | 4096×4096 | 266 | 181.6 | 321.5 |
| float32 | 1024×4096 | 26 | 12.1 | 46.9 |
| float32 | 1024×4096 | 74 | 16.7 | 52.6 |
| float32 | 1024×4096 | 266 | 39.8 | 77.4 |

**Reading.**
- NumPy shows no consistent preference between layouts (occasional gaps of about 2×), so converting `X` is not justified.
- `gemm` with a C-order `X` makes a hidden copy and is **≈2.7–29× slower** than `gemm` on all-F operands. With all-F operands it is sometimes faster and sometimes slower than NumPy, which does not repay converting `X`.
- **Decision:** matmuls use NumPy `@` with `X` kept in C-order as loaded; `scipy.linalg.blas.gemm` is not used (it stays available as an alternative `Matmul` implementation); the default QR is the custom blocked `householder_qr` with `nb = 64`; `scipy.linalg.qr(mode="economic")` is the reference QR.
- float32 reduces the estimated matmul time per `fit` by ≈1.8–2.4×; the layout decision is the same for both dtypes.

### 5.2 Householder QR kernel

QR of the `m × l` sketch (`m = 4096` and `m = 1024`, `l = 26 / 74 / 266`), unblocked baseline vs blocked `nb = 64` vs the fastest LAPACK QR (SciPy/NumPy, either layout).

![QR blocked vs unblocked, float64](../results/figures/cvf_qr_blocked_vs_baseline.png)

| `m × l`, float64 | Unblocked (ms ≈) | Blocked `nb=64` (ms ≈) | Speedup (≈) | Best LAPACK (ms ≈) |
|---|---:|---:|---:|---:|
| 4096 × 26 | 12 | 2.8 | 4× | 2.4 |
| 4096 × 74 | 65 | 11 | 6× | 12.5 |
| 4096 × 266 | 1900 | 58 | 33× | 55 |
| 1024 × 26 | 1.3 | 0.43 | 3× | 1.0 |
| 1024 × 74 | 10 | 2.6 | 4× | 4.8 |
| 1024 × 266 | 115 | 14.5 | 8× | 20 |

Blocking is the whole story: the unblocked kernel does BLAS-2 work on the whole trailing matrix and falls up to 33× behind; moving the trailing update into matrix products closes the gap to LAPACK.

![Custom QR vs best LAPACK, and nb=32 vs nb=64](../results/figures/cvf_qr_vs_lapack.png)

*Left: time of custom `nb=64` divided by best LAPACK (below 1 = custom faster). Right: time of `nb=32` divided by `nb=64` (above 1 = `nb=64` faster).*

Custom `nb = 64` (F-order input) vs the best of SciPy/NumPy LAPACK QR in either order (ms):

| dtype | m | l | custom | best LAPACK | custom / LAPACK |
|---|---:|---:|---:|---:|---:|
| float64 | 4096 | 26 | 2.80 | 2.35 | 1.19× |
| float64 | 4096 | 74 | 10.95 | 12.75 | 0.86× |
| float64 | 4096 | 266 | 57.46 | 54.80 | 1.05× |
| float64 | 1024 | 26 | 0.42 | 1.02 | 0.41× |
| float64 | 1024 | 74 | 2.57 | 4.79 | 0.54× |
| float64 | 1024 | 266 | 14.34 | 19.79 | 0.72× |
| float32 | 4096 | 26 | 1.54 | 1.57 | 0.98× |
| float32 | 4096 | 74 | 7.11 | 8.23 | 0.86× |
| float32 | 4096 | 266 | 34.90 | 35.83 | 0.97× |
| float32 | 1024 | 26 | 0.33 | 0.78 | 0.42× |
| float32 | 1024 | 74 | 1.49 | 3.53 | 0.42× |
| float32 | 1024 | 266 | 9.03 | 14.90 | 0.61× |

- **Custom vs LAPACK:** the custom kernel is faster in **10 of 12** configurations (all 6 in float32) and at most 19% slower in the other two. Differences of a few percent are a tie.
- **`nb = 64`.** At `m = 4096, l = 266`, `nb = 32` is slower (≈20% in float64, 14% in float32). Elsewhere the two are close, with `nb = 32` ahead by up to ≈11% in some cases.
- **Input layout** needs no handling by the caller: the wrapper copies the input into its own F-ordered buffer. C- and F-order inputs differ by up to ≈22%, mostly much less.
- **Blocking (compact WY)** removed the main bottleneck of the earlier unblocked kernel: 1895 ms at `m = 4096, l = 266` (float64, F-order) before, 57 ms now.
- float32 cuts the custom QR time (`nb = 64`, F-order) by ≈1.3–1.9×.
- QR is not a side detail: at large `k` it is the largest single stage of RSVD (§5.6).

### 5.3 RSVD on synthetic spectra

Matrices with a known spectrum make the optimal error exact, which isolates the algorithm from the data. The synthetic spectra are drawn as grey lines in the real-weight figure in §5.4.

![RSVD error vs rank on synthetic spectra](../results/figures/syn_error_vs_rank.png)

*Relative Frobenius error vs `k` for `q = 0, 1, 2` against the optimal error (black), `p = 10`, float64. `exp` falls to 2·10⁻⁸ at `k=256`; `flat` stays at ≈1.*

Ratio `error / optimal`, `p = 10`, 4096×4096, float64, worst case `k = 256`:

| spectrum | optimal error | q=0 | q=1 | q=2 |
|---|---:|---:|---:|---:|
| `exp` | 2.0e-8 | 3.26 | 1.00 | 1.00 |
| `power1.5` | 2.5e-3 | 1.82 | 1.05 | 1.01 |
| `power1.0` | 4.7e-2 | 1.55 | 1.04 | 1.01 |
| `power0.5` | 0.56 | 1.23 | 1.03 | 1.01 |
| `flat` | 0.96 | 1.01 | 1.01 | 1.00 |

- **Over the whole grid** (both shapes, all spectra, all `p`) the ratio is at most **1.06 at `q = 1`** and at most **1.02 at `q = 2`**. 1024×4096 gives the same picture as 4096×4096.
- `q = 0` is clearly worse on decaying spectra (error up to 1.8× optimal on power-law spectra at `k = 256`) and is not recommended. One power iteration removes most of that gap.
- The ratio grows with `k` and, at `q = 0`, with spectrum decay. A larger `p` only helps where the tail is steep: `exp`, `k = 64`: 2.32 / 1.75 / 1.23 for `p = 5 / 10 / 20` at `q = 0`, but 1.02 / 1.00 / 1.00 at `q = 1`. On `power1.0` and `power0.5` at `q = 0`, going from `p = 5` to `p = 20` changes the ratio by only 0.03–0.2.
- **A ratio near 1 does not mean the matrix is compressible.** On `flat` and `power0.5` RSVD is near-optimal, but the optimal error itself is 0.56–0.99 at `k ≤ 256`, so a rank-`k` factorization is useless there. Compressibility depends on the spectrum (hence the real-weight check in §5.4), not on RSVD quality.

![Error ratio vs rank](../results/figures/syn_ratio_vs_rank.png)

![Error ratio vs oversampling](../results/figures/syn_ratio_vs_p.png)

Ratio `error / optimal`, `k = 256`, as a function of `p` (values read from the plot, ≈; these are for the shape shown in the figure):

| | `exp` | `power0.5` | `power1.0` | `power1.5` | `flat` |
|---|---:|---:|---:|---:|---:|
| `q=1, p=5` | 1.019 | 1.032 | 1.046 | 1.057 | 1.006 |
| `q=1, p=10` | 1.003 | 1.031 | 1.043 | 1.050 | 1.006 |
| `q=1, p=20` | 1.000 | 1.029 | 1.037 | 1.039 | 1.006 |
| `q=2, p=5` | 1.002 | 1.011 | 1.015 | 1.018 | 1.005 |
| `q=2, p=10` | 1.000 | 1.010 | 1.014 | 1.015 | 1.005 |
| `q=2, p=20` | 1.000 | 1.009 | 1.010 | 1.010 | 1.005 |

- **The ratio grows with `k`** (at `q=1, p=10`: ≈1.00–1.005 at `k=16`, ≈1.02 at `k=64`, 1.03–1.05 at `k=256` for the power-law spectra).
- **Power iterations matter far more than oversampling.** At `q ≥ 1` the oversampling barely changes the error while `p` still costs time. Going from `q=1` to `q=2` cuts the excess error by a factor of 2–3; going from `p=10` to `p=20` changes the ratio by 0.003–0.011.
- **Defaults chosen: `p = 10, q = 1`.** `q = 2` only when the last few percent of error matter (≈ +40% time over `q = 1`).
- **float32 error floor.** For `exp`, `k = 256` (optimal 2.0e-8) the float32 error is 1.5–1.6·10⁻⁶, 75–83× above optimal, and float32 `gesdd` sits at the same level (1.6·10⁻⁶): it is the precision of the data and of `sgesdd`, not a flaw of RSVD. Ratios are written as `nan` below an optimal error of 1e-5 (float32) or 1e-12 (float64); this affects 20 float32 rows. float32 is fine for target errors above ≈1e-5; use float64 below that. Orthogonality of `Q` in float32 was not measured directly, only the final reconstruction error.

![Time and speedup of RSVD vs gesdd](../results/figures/syn_time_speedup.png)

*Left: RSVD time on 4096×4096 for `q = 0, 1, 2` (solid float64, dashed float32); horizontal lines: `gesdd` (≈31 s float64, ≈15 s float32). Right: speedup vs `gesdd`, `p = 10, q = 1`.*

`gesdd` is constant in `k`: 4096×4096 float64 ~30.8 s, float32 ~15.1 s; 1024×4096 float64 ~2.0 s, float32 ~1.5 s. RSVD time (ms, `p = 10`, mean over spectra; it does not depend on the spectrum: median spread 6%, maximum 38%), 4096×4096 float64:

| k | q=0 | q=1 | q=2 | speedup vs `gesdd` at q=1 |
|---:|---:|---:|---:|---:|
| 16 | 32 | 65 | 105 | ~470× |
| 64 | 76 | 147 | 203 | ~210× |
| 256 | 333 | 588 | 827 | ~52× |

Speedup at `q = 1`, `p = 10`, other combinations:

| Shape / dtype | `k=16` | `k=64` | `k=256` |
|---|---:|---:|---:|
| 4096×4096 float64 | ~470× | ~210× | ~52× |
| 4096×4096 float32 | ~410× | ~180× | ~47× |
| 1024×4096 float64 | ~92× | ~32× | ~7× |
| 1024×4096 float32 | ~110× | ~35× | ~8× |

- The speedup falls with `k` because RSVD cost grows with the sketch size `l = k + p` while `gesdd` does not depend on `k`; it is much smaller on 1024×4096, where `gesdd` is already cheap.
- Cost of `q`: ≈ +40–100% from `q = 0` to `q = 1`, then ≈ +30–40% to `q = 2`. A larger `p` is cheap: `k = 64`, `q = 1`: 134 / 147 / 156 ms for `p = 5 / 10 / 20`.
- float32 vs float64: RSVD is 1.3–1.9× faster in float32; `gesdd` gains 2.0× on 4096×4096 and only 1.3× on 1024×4096. float32 and float64 errors agree to 0.1% wherever the optimal error is above ≈2·10⁻³.

**`gesvd` baseline** (closer to classical Golub–Kahan; float64, `exp`, `k = 64`, one timed run after warm-up):

| X | `gesvd` | `gesdd` | RSVD (`p=10, q=1`) | `gesvd` / `gesdd` | `gesvd` / RSVD |
|---|---:|---:|---:|---:|---:|
| 4096×4096 | 800.8 s | ~30 s | 142.8 ms | ~26× | ~5600× |
| 1024×4096 | 6.1 s | ~2.0 s | 66.1 ms | ~3× | ~93× |

Both drivers reach the optimal error (ratio 1.00).

![Singular spectra of real weights and synthetic spectra](../results/figures/spectra.png)

### 5.4 Real Mistral-7B weights: compressibility

Before measuring RSVD, the optimal error of each matrix was computed from its full spectrum. The prediction was a `power1.0`-like spectrum with error ≈5·10⁻² at `k = 256`. **That holds only for layer-0 `q`/`k`** (0.089 / 0.074). For the other 10 matrices the optimal error at `k = 256` is **0.54–0.81**, closer to `flat` and `power0.5` than to `power1.0`: a rank-256 factorization of a 4096×4096 matrix discards 3840 singular values, and even though each is small, together they carry most of the energy.

![Optimal error heatmap](../results/figures/optimal_error_heatmap.png)

Optimal relative Frobenius error (`-` = full rank at `k = 1024` for 1024×4096; `s₁/s₂₅₆` = `s₁ / s₂₅₆`):

| matrix | shape | k=64 | k=256 | k=512 | k=1024 | s₁/s₂₅₆ |
|---|---|---:|---:|---:|---:|---:|
| L0 q | 4096×4096 | 0.239 | 0.089 | 0.048 | 0.020 | 64.3 |
| L0 k | 1024×4096 | 0.209 | 0.074 | 0.033 | - | 68.5 |
| L0 v | 1024×4096 | 0.843 | 0.545 | 0.286 | - | 3.0 |
| L0 o | 4096×4096 | 0.886 | 0.715 | 0.555 | 0.368 | 3.3 |
| L16 q | 4096×4096 | 0.891 | 0.725 | 0.589 | 0.410 | 3.8 |
| L16 k | 1024×4096 | 0.820 | 0.540 | 0.314 | - | 3.8 |
| L16 v | 1024×4096 | 0.930 | 0.742 | 0.513 | - | 1.3 |
| L16 o | 4096×4096 | 0.929 | 0.807 | 0.687 | 0.501 | 2.1 |
| L31 q | 4096×4096 | 0.889 | 0.748 | 0.629 | 0.455 | 5.9 |
| L31 k | 1024×4096 | 0.833 | 0.573 | 0.345 | - | 4.6 |
| L31 v | 1024×4096 | 0.882 | 0.670 | 0.452 | - | 2.2 |
| L31 o | 4096×4096 | 0.920 | 0.799 | 0.672 | 0.473 | 6.7 |

Parameter saving `mn / (k(m+n))`; break-even is `k = 2048` for 4096×4096 and `k = 819` for 1024×4096:

| k | 4096×4096 | 1024×4096 |
|---:|---:|---:|
| 16 | 128× | 51× |
| 64 | 32× | 12.8× |
| 256 | 8× | 3.2× |
| 512 | 4× | 1.6× |
| 1024 | 2× | 0.8× (larger than `W`) |

- **Error ≤ 0.3 inside the useful range** is reached only by L0 `q` (`k=64`: 0.24, 32× fewer parameters), L0 `k` (`k=64`: 0.21, 12.8×) and, marginally, L0 `v` at `k=512` (0.286, only 1.6×). The other 4096×4096 matrices are still at 0.37–0.50 at `k = 1024` (2× saving); the `k_proj`/`v_proj` of L16/L31 are at 0.31–0.51 at `k = 512` (1.6×).
- **Why layer-0 `q`/`k` are special is not established.** A hypothesis, not tested: layer 0 acts directly on token embeddings, which may have low effective rank.
- **`v_proj` is the flattest** (`s₁/s₂₅₆` as low as 1.3 in L16): a nearly isotropic matrix with almost nothing to compress.
- A near-optimal RSVD cannot help here: the optimal error itself is the limit. This confirms the synthetic finding (`flat`/`power0.5`) on real weights.
- The error is a weight-space quantity; its effect on model quality (perplexity) was **not** measured.

### 5.5 Accuracy of RSVD on real weights

![Error vs rank, 12 matrices](../results/figures/accuracy_vs_rank.png)

*Relative error vs `k` for each matrix: `gesdd` (optimal) and RSVD `p=10`, `q=1, 2`. Dotted green line: error 0.3.*

![Error ratio vs rank on real weights](../results/figures/ratio_vs_rank.png)

*`error / optimal` for 4096×4096 (left) and 1024×4096 (right); thick lines are means, thin lines individual matrices.*

Ratio `error / optimal`, `p = 10`, all 12 matrices (`k = 1024` only on 4096×4096):

| k | q=1 | q=2 |
|---:|---:|---:|
| 16 | 1.00–1.01 | 1.00–1.01 |
| 64 | 1.01–1.03 | 1.00–1.01 |
| 256 | 1.04–1.08 | 1.02–1.03 |
| 512 | 1.06–1.10 | 1.02–1.05 |
| 1024 | 1.08–1.09 | 1.03 |

- The ratio grows with `k`, as on synthetic data: with a flat spectrum many singular values lie close to `σ_k`, so the sketch separates them less well.
- The 1024×4096 matrices have a higher ratio than the 4096×4096 ones at the same `k` (1.06–1.08 vs 1.04–1.05 at `k = 256`), consistent with a larger `k / min(m, n)`.
- The maxima (1.10 at `q=1`, 1.05 at `q=2`) are slightly above the synthetic maxima (1.06 / 1.02), but the synthetic grid stopped at `k = 256` and here `k` reaches half of the full rank on 1024×4096. At `k = 256` the comparison is fair (1.04–1.08 vs ≤ 1.06) and the difference is small.
- `q = 2` cuts the excess error (ratio − 1) by ≈2–3×, e.g. L16 `q`, `k = 1024`: 0.443 → 0.422 against an optimal 0.410.
- The absolute gap is small: at most ≈0.04 above optimal at `q = 1` (L16 `v`, `k = 512`: 0.566 vs 0.513).

### 5.6 Speed

![Time of fit and speedup vs gesdd](../results/figures/time_vs_rank.png)

*Left/middle: `fit` time for RSVD (`q=1, 2`, shaded: spread over matrices) and for `gesdd` (black dots, each run; dashed: mean). Right: speedup vs `gesdd`.*

4096×4096 float32: `gesdd` takes 16.2–19.0 s, independent of `k`. RSVD time in ms (`p = 10`, typical over the six matrices):

| k | q=1 | q=2 | speedup vs `gesdd` at q=1 |
|---:|---:|---:|---:|
| 16 | ~40 | ~60 | ~410× |
| 64 | ~85 | ~120 | ~200× |
| 256 | ~318 | ~450 | ~53× |
| 512 | ~780–870 | ~1100–1500 | ~21× |
| 1024 | ~2500–2600 | ~3700–4000 | ~6.5× |

1024×4096 float32: `gesdd` takes 1.3–3.4 s; RSVD at `q=1` takes ~15 / ~44 / ~185 / ~470–620 ms for `k = 16 / 64 / 256 / 512`, i.e. ~90–120× / 30–40× / 7–11× / 3–4×.

- These speedups agree with the synthetic float32 results (~410× / ~180× / ~47× on 4096×4096; ~110× / ~35× / ~8× on 1024×4096).
- RSVD time does not depend on the matrix content (all 4096×4096 matrices agree within a few percent).
- `q = 2` costs about +30–50% over `q = 1`.
- `gesvd` (closer to classical Golub–Kahan), measured once on L16 `q_proj` float32: **697 s vs 16.6 s for `gesdd`** (42× slower); on L16 `k_proj` 5.9 s vs 1.9 s (3.1×). Against RSVD (`k=64`, `q=1`, ~85 ms) that is ≈8000× on 4096×4096.
- **The fast regime and the useful regime barely overlap.** RSVD is 200–400× faster at `k ≤ 64`, but at `k = 64` the error is 0.82–0.93 on ten of the twelve matrices. Where compression is accurate (L0 `q`/`k`, `k = 64`), RSVD takes ≈85 ms (4096×4096) or ≈44 ms (1024×4096) against ≈17 s / ≈1.5 s for `gesdd`.

**Where the time goes.**

![Per-stage time of RSVD fit](../results/figures/stage_breakdown.png)

*Mean over the six 4096×4096 matrices; stages cover ≈96% of total time.*

At `k = 1024` (≈, read from the plot):

| | total | QR | small SVD of `B` | power-step matmuls | `QᵀX` | `XΩ` |
|---|---:|---:|---:|---:|---:|---:|
| `q=1` | ≈2.6 s | ≈1.2 s (≈47%) | ≈0.9 s (≈35%) | ≈0.2 s | ≈0.15 s | ≈0.1 s |
| `q=2` | ≈3.7 s | ≈2.1 s (≈57%) | ≈0.9 s (≈24%) | ≈0.45 s | ≈0.1 s | ≈0.1 s |

At large `k` the cost is dominated by QR and the small dense SVD, not by the products with `X`. The small SVD costs the same for `q=1` and `q=2` (it depends only on the `l × n` shape of `B`), while the QR cost grows with the number of power iterations (each adds two QRs; `qr` is the sum of all `1 + 2q` calls). This is why the QR kernel (§5.2) is worth optimizing, and why `q=2` becomes expensive at large `k`.

The earlier synthetic study (`exp`, float64, 4096×4096, `p = 10`; stage times in ms, summing to 0.96 of the total on median, the rest being the untimed generation of `Ω`) shows the same pattern at smaller `k`:

| k | q | X@Ω | power matmuls | QᵀX | qr | small SVD |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 0 | 10.4 | 0 | 10.3 | 2.9 | 5.5 |
| 64 | 0 | 16.7 | 0 | 19.2 | 11.5 | 23.3 |
| 256 | 0 | 59.4 | 0 | 63.6 | 62.2 | 126.1 |
| 256 | 2 | 59.6 | 246.0 | 63.1 | 330.6 | 126.7 |

At `q = 0` the small SVD becomes the largest stage as `k` grows (19% of time at `k=16`, 40% at `k=256`). With power iterations the time moves to QR and the power matmuls: at `k=256`, `q=2`, QR is ≈40% and the power matmuls ≈30%, while the small SVD falls to ≈15%.

### 5.7 Peak memory

`benchmark_memory.py` runs `benchmark_rss.py` in a fresh process per configuration (peak RSS cannot be reset inside a process). float32, L16 `q_proj` (4096×4096, `X` = 64 MiB) and L16 `k_proj` (1024×4096, `X` = 16 MiB). RSVD with `p = 10`, `q = 1`; `gesdd` and `gesvd` once per matrix. Metric: peak working set after `fit` minus RSS before `fit` (after a warm-up `fit` on a 256×256 matrix). 12 rows, all `ok`.

![Peak RSS delta vs rank](../results/figures/memory_vs_rank.png)

Peak delta in MiB (in brackets: multiple of the size of `X`):

| method | 4096×4096 | 1024×4096 |
|---|---:|---:|
| RSVD `k = 16` | 10.6 (0.17) | 10.2 (0.64) |
| RSVD `k = 64` | 18.8 (0.29) | 16.5 (1.03) |
| RSVD `k = 256` | 51.7 (0.81) | 44.2 (2.76) |
| RSVD `k = 512` | 89.2 (1.39) | 74.1 (4.63) |
| `gesdd` | 487.5 (7.6) | 78.2 (4.9) |
| `gesvd` | 324.6 (5.1) | 68.3 (4.3) |

- **RSVD memory grows roughly linearly with the sketch size `l = k + 10`:** ≈0.16 MiB per sketch column on 4096×4096 and 0.13 MiB on 1024×4096. One `n × l` float32 array costs 0.0156 MiB per column, so about 8–10 such arrays are alive at the peak (hypothesis, not verified: the sketches `Ω`, `Y`, `XᵀQ`, `B` plus the work copies inside `householder_qr` and the small SVD).
- **RSVD vs `gesdd`:** `gesdd` needs 46× / 26× / 9.4× / 5.5× more memory than RSVD at `k = 16 / 64 / 256 / 512` on 4096×4096, and 7.7× / 4.7× / 1.8× / 1.06× on 1024×4096. On the smaller matrix at `k = 512` (half of full rank) RSVD needs as much as `gesdd`: the saving vanishes when `l` approaches `min(m, n)`.
- **`gesvd` uses less memory than `gesdd`** (325 vs 488 MiB) but is 42× slower. Both need at least ≈3× the size of `X` (input copy, `U`, `Vh`).
- **At the useful rank** (L0 `q`, `k = 64`, 4096×4096) RSVD adds ≈19 MiB against 325–488 MiB for a full SVD. Allocations depend only on shape, dtype and `l`, not on values, so the L16 figures apply to the other matrices of the same shape.
- Checks: the warm-up spike is negligible (0 MiB for RSVD, ≤ 1.5 MiB for `gesdd`/`gesvd`); RSS before `fit` differs between the two shapes by 48 MiB = 64 − 16 MiB, i.e. the loaded `X` is in the baseline and not in the delta.
- **Earlier synthetic check** (float64, `exp`, 1024×4096, `k = 64`, `X` = 32 MiB, one run each): RSVD (`p=10, q=2`) added 25.2 MiB (0.79× `X`) vs 127.9 MiB (4.0× `X`) for `gesvd`, i.e. ≈5× less. This is consistent with the float32 results above.
- `fit_time_ms` in the memory CSV is one cold run (RSVD `k=16`: 254 ms vs ≈40 ms best-of-5 in the speed benchmark) and must not be used for speed.

### 5.8 Inference speedup of the compressed layer

`benchmark_inference.py`: `y = x @ Wᵀ` versus `y = (x @ B_t) @ A_t`, with `B_t = Vᵀᵀ` (in × k) and `A_t = (U·S)ᵀ` (k × out), both C-contiguous. CPU, float32, NumPy `@`, OpenBLAS with 8 threads, best of 50 runs, random Gaussian `x`. Matrices: L0 `q_proj` ("easy") and L16 `q_proj` ("hard"), both 4096×4096, RSVD `p = 10, q = 1`; batch sizes 1 / 8 / 64. The original layer takes ≈2.0 / 4.3 / 10 ms for batch 1 / 8 / 64.

![Inference speedup of the low-rank layer](../results/figures/inference_speedup.png)

Speedup (original time / low-rank time) at batch 1 / 8 / 64, next to the operation-count gain; in brackets: weight error `‖W − AB‖_F / ‖W‖_F`:

| k | ops gain | L0 q (error) | L16 q (error) |
|---:|---:|---|---|
| 16 | 128× | 153 / 53 / 19× (0.47) | 128 / 45 / 22× (0.97) |
| 64 | 32× | 50 / 20 / 16× (0.25) | 51 / 19 / 16× (0.91) |
| 256 | 8× | 9.3 / 6.3 / 6.3× (0.09) | 7.2 / 7.4 / 6.8× (0.76) |
| 512 | 4× | 4.2 / 4.2 / 4.0× (0.05) | 4.0 / 4.2 / 4.0× (0.62) |
| 1024 | 2× | 1.6 / 2.2 / 2.1× (0.02) | 1.8 / 2.1 / 2.1× (0.44) |

- **For `k ≥ 512` the speedup equals the operation-count gain** (≈4× at `k=512`, ≈2× at `k=1024`) at every batch size: real, but modest.
- **For small `k` the operation count is a poor predictor.** At batch 1 the speedup can exceed it (`k=64`: 50× vs 32×; `k=16`: 153× vs 128×). Hypothesis, not tested: the small factors (0.5 MiB at `k=16`, 2 MiB at `k=64`) stay in cache between repeats while the 64 MiB `W` is re-read from RAM. At `k=256` the factors are 8 MiB and the advantage is gone.
- **At batch 8 and 64, small `k` falls far below the operation-count gain** (`k=16`: 19–22× vs 128×; `k=64`: 16× vs 32× at batch 64). The original layer becomes more efficient per FLOP with a larger batch (10 ms for 2.1 GFLOP ≈ 200 GFLOP/s), while the two skinny products do not (`k=16`, batch 64: 0.5 ms ≈ 30 GFLOP/s). Not investigated further.
- The output error on random `x` matches the weight error within ≈0.03.

**Speedup together with error (the useful result).**

![Speedup vs accuracy of the compressed layer](../results/figures/speedup_vs_error.png)

*Inference speedup vs weight error; the green band marks error ≤ 0.3.*

On **L0 `q`, `k = 64`**: 16–50× faster for 0.25 error — the only configuration on the grid that meets "error ≤ 0.3 with a large speedup"; `k = 256` gives 6–9× at 0.09 error. On **L16 `q`** there is no useful point: `k = 1024` gives ≈2× at 0.44 error, and the fast settings (`k ≤ 256`) have errors of 0.76–0.97. The planning estimate is confirmed: for 4096×4096, `k` must be well below 2048 to win at all, and on real weights the weight error, not speed, is the limit.

---

## 6. Conclusions and recommendations

| Component | Choice | Evidence |
|---|---|---|
| Matmul | NumPy `@` on C-ordered `X`; SciPy `gemm` not used | §5.1: NumPy all-C fastest in 12/12 configurations; `gemm` on C data is 2.7–29× slower than on F data (hidden copies) |
| QR | Blocked Householder, `nb = 64` | §5.2: 1895 → 57 ms vs unblocked at 4096×266; faster than LAPACK in 10 of 12 configurations, at most 19% slower in the rest |
| Oversampling | `p = 10` | §5.3: `p = 20` changes the ratio by ≤ 0.011 |
| Power iterations | `q = 1` by default; `q = 2` for the last few percent; `q = 0` not recommended | §5.3, §5.5: `q=2` cuts excess error 2–3× for +30–50% time; `q=0` gives up to 1.8× optimal error |
| dtype | float32 | All real optimal errors ≥ 0.02, far above the float32 floor (≈10⁻⁵); ≈2× faster than float64 |
| What to compress | Layer-0 `q_proj` and `k_proj` only, at `k ≈ 64–256` | §5.4: other 10 of 12 matrices are not compressible in the useful range |

**Main conclusions.**

1. **RSVD is a near-optimal, very cheap replacement for a full SVD.** Error within 1.00–1.10× of optimal, 6–410× faster on 4096×4096 (depending on `k`), and 9–46× less peak memory than `gesdd` at `k ≤ 256` on 4096×4096 (1.8–7.7× on 1024×4096).
2. **The advantage shrinks monotonically with `k`**: in time (O(mn·l) vs O(mn·min(m,n))), in memory (vanishes when `l → min(m, n)`), and in accuracy (ratio grows with `k`).
3. **The weights, not the algorithm, are the bottleneck.** Pure low-rank SVD compression only pays off for the two matrices that are genuinely low-rank; for the rest, no algorithm — exact or randomized — gives a useful error at a rank that saves anything.
4. **Layout and blocking decisions are not cosmetic.** A wrong layout for the SciPy `gemm` wrapper costs up to an order of magnitude, and an unblocked QR costs up to 33× at large sketches.
5. **Operation count predicts the inference speedup only for large `k`.** For small `k` cache effects and batch size dominate.

**Suggested next steps** (not done here): measure perplexity for the L0 `q`/`k` compression to see how much weight-space error the model tolerates; investigate activation-aware factorization (weighting the error by the input statistics) since uniform Frobenius error is a poor proxy for model quality; run on GPU to obtain VRAM figures and GPU latency; sample more layers to see whether layer 0 is really exceptional.

---

## 7. Limitations

- One machine, one seed; the BLAS thread count was not recorded for the speed benchmarks.
- `gesdd` is timed with very few repeats and varies between 1.3 and 3.4 s on one 1024×4096 matrix, so speedups on 1024×4096 are reliable to a factor of ≈2 only; the 4096×4096 baseline is stable within ≈15%.
- `q = 0`, other `p` values and float64 were not run on real weights (see §5.3 for synthetic data).
- Only layers 0, 16, 31 of one model (Instruct v0.2); other layers are unknown. `k > 1024` was not measured.
- **Perplexity / downstream accuracy was not measured.** All error figures are weight-space (Frobenius) quantities.
- Memory: one run per configuration, float32, `q = 1` only, CPU only (no VRAM); the metric is the peak working set from `psutil` (Windows), which includes memory freed and reused inside `fit` and is not the sum of live arrays.
- Inference: CPU only, one isolated layer, only `q_proj` of two layers (1024×4096 `k`/`v` not timed). The layer is repeated 50 times and the best run is kept, so factors stay in cache; in a full 32-layer model the gain for small `k` and batch 1 is probably lower than measured. Output error is measured on random Gaussian inputs; real activations may align differently with the top singular directions.
- The cache explanation for speedups above the operation-count gain, the layer-0 low-rank explanation, and the memory-composition explanation (§5.7) are hypotheses; no cache counters or allocation traces were measured.
- Synthetic study: one seed (0) per matrix; `gesdd` and `gesvd` timed once after a warm-up (`gesdd` float64 4096×4096 varied between 28.1 s and 33.6 s), so speedups are reliable to an order of magnitude, not to a few percent. Per-stage times exist for one spectrum, dtype and shape only. Synthetic memory: two single runs only.
- C-vs-F study: results depend on the CPU, the BLAS builds and the thread count. Per-`fit` figures are estimates for matmuls only (plus the C→F conversion where applicable), without QR or the small SVD. The benchmark measures time only; reconstruction error and orthogonality in float32 must be checked separately.

---

## 8. Reproducibility and file index

```bash
uv sync                  # dependencies, CUDA 12.6 PyTorch build is pinned in pyproject.toml
uv run pytest            # unit tests
```

| Script (`scripts/`) | Purpose | Output (`results/`) |
|---|---|---|
| `load_mistral_weights.py` | Extract attention weights (bf16 → float32 `.npy`) into `weights/mistral/` | — |
| `weight_spectrum.py` | One full `gesdd` per matrix → cached spectrum, optimal error | `application/mistral_weight_spectrum.txt` |
| `benchmark_c_vs_f.py` | C vs F layouts for matmuls and QR | `c_vs_f/*.csv`, `*.txt` |
| `benchmark_rsvd.py` | Accuracy and time vs rank (synthetic and real matrices) | `rsvd/*.csv`, `application/mistral_*.csv` |
| `benchmark_memory.py`, `benchmark_rss.py` | Peak RSS, fresh process per configuration | `application/memory.csv` |
| `benchmark_inference.py` | Latency of `x @ Wᵀ` vs `(x @ B_t) @ A_t` | `application/inference.csv` |
| `common.py` | Shared timing, parsing and CSV helpers | — |

Run `--help` on each script for its arguments.

**Per-stage conclusions:** [`results/rsvd/conclusions.md`](../results/rsvd/conclusions.md) (synthetic study), [`results/c_vs_f/conclusions.md`](../results/c_vs_f/conclusions.md) (layouts and QR), [`results/application/conclusions.md`](../results/application/conclusions.md) (real weights, memory, inference).

**Figures** (`results/figures/`):

| Figure | Section |
|---|---|
| `cvf_matmul_vs_numpy_C.png` | 5.1 |
| `cvf_qr_blocked_vs_baseline.png`, `cvf_qr_vs_lapack.png` | 5.2 |
| `syn_error_vs_rank.png`, `syn_ratio_vs_rank.png`, `syn_ratio_vs_p.png`, `syn_time_speedup.png` | 5.3 |
| `spectra.png`, `optimal_error_heatmap.png` | 5.3, 5.4 |
| `accuracy_vs_rank.png`, `ratio_vs_rank.png` | 5.5 |
| `time_vs_rank.png`, `stage_breakdown.png` | 5.6 |
| `memory_vs_rank.png` | 5.7 |
| `inference_speedup.png`, `speedup_vs_error.png` | 5.8 |

Class diagram: `docs/architecture/svd_class_uml.png`.