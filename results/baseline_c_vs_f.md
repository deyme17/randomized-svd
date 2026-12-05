**1. DECISION**

Benchmarked with `scripts/benchmark_c_vs_f.py` (float64, 4 threads, best of 15; X shapes 4096x4096 and 1024x4096, l = 26 / 74 / 266, q = 2).

- **Matmuls (`X @ Omega`, `X.T @ Q`, `Q.T @ X`): NumPy `@` on `X` as loaded (C-order). No layout conversion.**
  `numpy, all C` had the lowest estimated matmul time per `fit` in all 6 configurations:

  | X | l | numpy, all C | best alternative |
  |---|---|---|---|
  | 4096x4096 | 26 | 95.9 ms | 324.4 ms |
  | 4096x4096 | 74 | 132.1 ms | 372.6 ms |
  | 4096x4096 | 266 | 416.6 ms | 641.6 ms |
  | 1024x4096 | 26 | 27.4 ms | 65.8 ms |
  | 1024x4096 | 74 | 39.8 ms | 81.8 ms |
  | 1024x4096 | 266 | 93.4 ms | 133.7 ms |

  Converting `X` to F-order costs a full copy and buys nothing: NumPy's speed is insensitive to layout.

- **`scipy.linalg.blas.gemm` is not used.** It needs all operands in F-order; any C-order operand triggers a hidden copy
  (4-15x slower). Even with all-F inputs it was not consistently faster than NumPy.

- **QR: `scipy.linalg.qr(mode="economic")` (LAPACK) is the default `qr_solver`.** C- vs F-order input makes no
  measurable difference for it.

- **Custom Householder QR (Numba) is kept as a comparison implementation, not the default.**
  It must run on an F-ordered buffer (about 2x faster than C-order, e.g. 3800 ms -> 1895 ms at 4096x4096, l = 266),
  which the wrapper guarantees. It is still 3.6x-33x slower than LAPACK (the gap grows with l, since the kernel is
  unblocked). Blocked or parallel variants are out of scope.

**2. BENCHMARKING OUTPUT**

```bash
(rsvd) PS D:\university\IPT-university\deep-learning\randomized-svd> $env:OMP_NUM_THREADS = "4"
(rsvd) PS D:\university\IPT-university\deep-learning\randomized-svd> $env:OPENBLAS_NUM_THREADS="4"
(rsvd) PS D:\university\IPT-university\deep-learning\randomized-svd> python -m scripts.benchmark_c_vs_f --repeats 15           
                              
=== X 4096x4096 | l=26 | float64 ===
                                        CC        CF        FC        FF
  X @ Omega [numpy]                 16.33     14.89*    16.38     21.19 
  X @ Omega [gemm]                 273.88    263.12     14.96     12.34*
  X.T @ Q [numpy]                   15.46     17.15     12.95*    14.44 
  X.T @ Q [gemm]                   269.75    263.02     15.08*    15.47 
  Q.T @ X [numpy]                   15.98     13.81     11.40*    13.74 
  Q.T @ X [gemm]                   262.80     14.78    253.52     10.96*

  Estimated matmul time per fit (q=2):
    numpy, all C                        95.9 ms  <- fastest
    numpy, all F (+ convert X)         351.6 ms
    gemm,  all F (+ convert X)         324.4 ms
    gemm,  all C (hidden copies)      1623.9 ms

                                         C         F
  scipy.linalg.qr                    2.52*     2.74 
  householder_qr                     9.09*    11.83 
  _householder_qr_kernel            16.57      9.80*

=== X 4096x4096 | l=74 | float64 ===
                                        CC        CF        FC        FF
  X @ Omega [numpy]                 19.58*    19.91     24.44     23.67 
  X @ Omega [gemm]                 278.88    277.86     22.16     20.77*
  X.T @ Q [numpy]                   22.06     26.34     17.97*    20.34 
  X.T @ Q [gemm]                   275.84    296.63     22.82*    23.21 
  Q.T @ X [numpy]                   29.25     24.85     26.39     22.86*
  Q.T @ X [gemm]                   275.41     26.67    275.64     18.39*

  Estimated matmul time per fit (q=2):
    numpy, all C                       132.1 ms  <- fastest
    numpy, all F (+ convert X)         380.0 ms
    gemm,  all F (+ convert X)         372.6 ms
    gemm,  all C (hidden copies)      1663.7 ms

                                         C         F
  scipy.linalg.qr                   13.08     13.04*
  householder_qr                    69.84     66.30*
  _householder_qr_kernel           143.99     73.19*

=== X 4096x4096 | l=266 | float64 ===
                                        CC        CF        FC        FF
  X @ Omega [numpy]                 76.15     63.01*    73.60     82.26 
  X @ Omega [gemm]                 332.17    326.07     66.62     64.77*
  X.T @ Q [numpy]                   63.62     57.05     63.26     54.67*
  X.T @ Q [gemm]                   321.31    338.42     67.00*    71.27 
  Q.T @ X [numpy]                   60.88     64.47     59.11*    67.16 
  Q.T @ X [gemm]                   317.52     67.72    318.85     59.31*

  Estimated matmul time per fit (q=2):
    numpy, all C                       416.6 ms  <- fastest
    numpy, all F (+ convert X)         668.7 ms
    gemm,  all F (+ convert X)         641.6 ms
    gemm,  all C (hidden copies)      1956.6 ms

                                         C         F
  scipy.linalg.qr                   56.72*    60.52 
  householder_qr                  1889.54*  1893.41 
  _householder_qr_kernel          3799.60   1895.15*

=== X 1024x4096 | l=26 | float64 ===
                                        CC        CF        FC        FF
  X @ Omega [numpy]                  3.64      3.47*     4.09      4.31 
  X @ Omega [gemm]                  46.52     47.83      3.40*     4.31 
  X.T @ Q [numpy]                    6.76      7.17      3.78      3.65*
  X.T @ Q [gemm]                    44.83     47.01      3.54      3.16*
  Q.T @ X [numpy]                    2.96*     3.46      3.96      4.32 
  Q.T @ X [gemm]                    45.34      4.13     50.18      3.33*

  Estimated matmul time per fit (q=2):
    numpy, all C                        27.4 ms  <- fastest
    numpy, all F (+ convert X)          67.8 ms
    gemm,  all F (+ convert X)          65.8 ms
    gemm,  all C (hidden copies)       274.6 ms

                                         C         F
  scipy.linalg.qr                    0.98      0.91*
  householder_qr                     1.35      1.27*
  _householder_qr_kernel             2.60      1.32*

=== X 1024x4096 | l=74 | float64 ===
                                        CC        CF        FC        FF
  X @ Omega [numpy]                  4.38*     4.63      6.18      6.92 
  X @ Omega [gemm]                  52.25     51.99      5.72*     7.16 
  X.T @ Q [numpy]                    8.99      6.37      4.86*     4.94 
  X.T @ Q [gemm]                    52.33     48.81      9.13*     9.41 
  Q.T @ X [numpy]                    8.72      5.91      5.77*     7.97 
  Q.T @ X [gemm]                    54.84      7.10     48.64      5.01*

  Estimated matmul time per fit (q=2):
    numpy, all C                        39.8 ms  <- fastest
    numpy, all F (+ convert X)          81.8 ms
    gemm,  all F (+ convert X)          88.5 ms
    gemm,  all C (hidden copies)       316.2 ms

                                         C         F
  scipy.linalg.qr                    5.09      5.07*
  householder_qr                    10.16      9.98*
  _householder_qr_kernel            13.85     10.53*

=== X 1024x4096 | l=266 | float64 ===
                                        CC        CF        FC        FF
  X @ Omega [numpy]                 12.21*    13.71     13.41     12.73 
  X @ Omega [gemm]                  68.75     61.45     18.43     13.82*
  X.T @ Q [numpy]                   16.51     14.45*    19.22     14.83 
  X.T @ Q [gemm]                    69.31     60.46     16.31*    24.72 
  Q.T @ X [numpy]                   23.70     23.43     25.11     22.69*
  Q.T @ X [gemm]                    62.66     14.69     63.01     13.88*

  Estimated matmul time per fit (q=2):
    numpy, all C                        93.4 ms  <- fastest
    numpy, all F (+ convert X)         133.7 ms
    gemm,  all F (+ convert X)         148.0 ms
    gemm,  all C (hidden copies)       407.5 ms

                                         C         F
  scipy.linalg.qr                   20.45*    20.65 
  householder_qr                   120.12    117.68*
  _householder_qr_kernel           171.31    119.02*

saved 180 rows -> D:\university\IPT-university\deep-learning\randomized-svd\results\c_vs_f.csv
```