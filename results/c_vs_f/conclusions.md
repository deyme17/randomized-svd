# C- vs F-order and QR solver: decision

## Setup

`scripts/benchmark_c_vs_f.py`, two runs: float64 and float32. Best of 15; X shapes 4096x4096 and 1024x4096;
l = 26 / 74 / 266; q = 2. The float64 run used `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4` on Windows.

Results: `results/c_vs_f/blocked_float64.csv` (float64), `results/c_vs_f/blocked_float32.csv` (float32).

## Decision

| Component | Choice |
|---|---|
| Matmuls | NumPy `@`, `X` kept in C-order as loaded |
| `scipy.linalg.blas.gemm` | not used |
| Default `qr_solver` | custom blocked `householder_qr` (Numba), `nb=64` |
| Reference QR | `scipy.linalg.qr(mode="economic")` |

## Matmuls: NumPy on C-order X, no conversion

`numpy, all C` had the lowest estimated matmul time per `fit` in all 12 configurations.

| dtype | X | l | numpy, all C (ms) | best alternative (ms) |
|---|---|---:|---:|---:|
| float64 | 4096x4096 | 26 | 96.5 | 378.5 |
| float64 | 4096x4096 | 74 | 138.4 | 460.7 |
| float64 | 4096x4096 | 266 | 389.2 | 675.7 |
| float64 | 1024x4096 | 26 | 21.6 | 55.8 |
| float64 | 1024x4096 | 74 | 31.3 | 67.7 |
| float64 | 1024x4096 | 266 | 94.8 | 134.9 |
| float32 | 4096x4096 | 26 | 46.9 | 217.3 |
| float32 | 4096x4096 | 74 | 62.4 | 249.2 |
| float32 | 4096x4096 | 266 | 181.6 | 321.5 |
| float32 | 1024x4096 | 26 | 12.1 | 46.9 |
| float32 | 1024x4096 | 74 | 16.7 | 52.6 |
| float32 | 1024x4096 | 266 | 39.8 | 77.4 |

- The all-F alternatives pay for a full C->F copy of `X`. NumPy shows no consistent preference between layouts
  (occasional gaps of about 2x), so the conversion is not justified.
- `gemm` with a C-order `X` makes a hidden copy and is about 2.7-29x slower than `gemm` on all-F operands.
  With all-F operands it is sometimes faster and sometimes slower than NumPy, which does not repay converting `X`.

## QR: custom blocked Householder is the default

Sketch of size m x l. Custom times are for F-order input; LAPACK is the best of SciPy/NumPy in either order.

| dtype | m | l | custom nb=64 (ms) | best LAPACK (ms) | custom / LAPACK |
|---|---:|---:|---:|---:|---:|
| float64 | 4096 | 26 | 2.80 | 2.35 | 1.19x |
| float64 | 4096 | 74 | 10.95 | 12.75 | 0.86x |
| float64 | 4096 | 266 | 57.46 | 54.80 | 1.05x |
| float64 | 1024 | 26 | 0.42 | 1.02 | 0.41x |
| float64 | 1024 | 74 | 2.57 | 4.79 | 0.54x |
| float64 | 1024 | 266 | 14.34 | 19.79 | 0.72x |
| float32 | 4096 | 26 | 1.54 | 1.57 | 0.98x |
| float32 | 4096 | 74 | 7.11 | 8.23 | 0.86x |
| float32 | 4096 | 266 | 34.90 | 35.83 | 0.97x |
| float32 | 1024 | 26 | 0.33 | 0.78 | 0.42x |
| float32 | 1024 | 74 | 1.49 | 3.53 | 0.42x |
| float32 | 1024 | 266 | 9.03 | 14.90 | 0.61x |

- The custom kernel is faster than LAPACK in 10 of 12 configurations (all 6 in float32) and at most 19% slower
  in the other two. Differences of a few percent should be treated as a tie.
- **Block size `nb=64`.** At m=4096, l=266, `nb=32` is slower (by about 20% in float64 and 14% in float32).
  Elsewhere the two are close, with `nb=32` ahead by up to about 11% in some cases.
- **Input layout** needs no handling by the caller: the wrapper copies the input into its own F-ordered buffer.
  C- and F-order inputs differ by up to about 22%, mostly much less.
- **Blocking (compact WY)** removed the main bottleneck of the earlier unblocked kernel: 1895 ms in a previous
  float64 run at m=4096, l=266 (F-order), 57 ms now.

## float32 vs float64

float32 reduces the estimated matmul time per `fit` by about 1.8-2.4x and the custom QR time (`nb=64`, F-order)
by about 1.3-1.9x. The layout and solver decisions are the same for both dtypes.

## Limitations

- One machine; results depend on the CPU, the BLAS builds and the thread count.
- Per-`fit` figures are estimates for matmuls only (plus the C->F conversion where applicable), without QR or the small SVD.
- This benchmark measures time only. Reconstruction error and orthogonality in float32 must be checked separately.