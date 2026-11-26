# Work Plan — Randomized SVD for LLM Weight Compression

## 1. Architecture

```
BaseSVD (ABC)
├── DeterministicSVD    # Golub-Kahan / LAPACK baseline
└── RandomizedSVD       # random projection + QR + small dense SVD (composes SmallSVDSolver)
```

- `BaseSVD` defines the shared contract (`fit`, `reconstruct`, `reconstruction_error`) so both algorithms can be benchmarked polymorphically.
- `RandomizedSVD` composes a small dense SVD solver rather than inheriting from `DeterministicSVD` (see design discussion above).

## 2. Implementation Steps

### 2.1 Core interface
- [✓] `BaseSVD.__init__`, `reconstruct()`, `reconstruction_error()`.
- [✓] Ensure `fit()` sets `self._X`, `self.rank`, `self.U`, `self.S`, `self.V_T` in every subclass.

### 2.2 `DeterministicSVD`
- [✓] Implement `fit()` via `scipy.linalg.svd` (LAPACK Golub-Kahan bidiagonalization), truncated to `rank`.
- [✓] Confirm output shapes: `U (m,k)`, `S (k,)`, `V_T (k,n)`.

### 2.3 `RandomizedSVD`
- [✓] Random sketch: `Omega ~ N(0,1)`, shape `(n, rank + oversampling)`.
- [✓] `Y = X @ Omega`, orthogonalize via Householder QR → `Q`.
- [✓] Power iterations (`n_power_iterations`, default 1–2): re-project through `X.T` and `X`, re-orthogonalize each pass, to sharpen the subspace for matrices with slowly decaying singular values.
- [✓] Project: `B = Q.T @ X` (small matrix, shape `(rank+oversampling, n)`).
- [✓] Small dense SVD on `B` (composed dependency, defaults to `np.linalg.svd`, swappable for testing).
- [✓] Recover `U = Q @ U_hat`, truncate `U`, `S`, `V_T` to `rank`.

### 2.4 Householder QR kernel
- [✓] Implement `householder_qr(A)` returning reduced `Q, R`.
- [✓] JIT with Numba (`@njit`), validate against `numpy.linalg.qr` on random matrices.

### 2.5 Memory / stride handling
- [ ] `ensure_contiguous(A, order="C"|"F")` helper.
- [ ] Confirm `X @ Omega` and QR inputs use the contiguity that minimizes cache misses (benchmark C vs F before finalizing default).

### 2.6 Practical application
- [ ] Load attention-layer weight matrices from Llama-3-8B or Mistral-7B (`safetensors` + `transformers`/`huggingface_hub`).
- [ ] Apply `RandomizedSVD` and `DeterministicSVD` to at least one real weight matrix, not just synthetic data.

## 3. Testing

| Test | What it checks |
|---|---|
| `test_reconstruct_identity` | `reconstruct()` exactly recovers a matrix of known rank ≤ `rank` |
| `test_randomized_matches_deterministic_low_rank` | On a synthetic exact-low-rank matrix, `RandomizedSVD` error ≈ `DeterministicSVD` error (both near 0) |
| `test_qr_orthogonality` | `Q.T @ Q ≈ I` for `householder_qr` output |
| `test_qr_matches_numpy` | `householder_qr` agrees with `np.linalg.qr` on random matrices (up to sign) |
| `test_reconstruction_error_before_fit_raises` | Calling `reconstruct()`/`reconstruction_error()` before `fit()` raises `RuntimeError` |
| `test_contiguity_helper` | `ensure_contiguous` returns correctly-flagged arrays without unnecessary copies |
| `test_power_iterations_improve_accuracy` | Error decreases (or stays flat) as `n_power_iterations` increases on a slow-decay matrix |

Run with `uv run pytest`.

## 4. Benchmarks

### 4.1 Accuracy
- Sweep `rank ∈ {8, 16, 32, 64, 128, 256}` on a real attention weight matrix.
- Plot relative Frobenius error (`RandomizedSVD` vs `DeterministicSVD`) vs. rank.

### 4.2 Speed
- Wall-clock time per rank, both algorithms, same matrix, averaged over N runs.
- Report speedup factor `time_deterministic / time_randomized`.

### 4.3 Memory
- Peak RAM via `memory_profiler`.
- Peak VRAM via `pynvml` if run on GPU.
- Report as a function of rank.

### 4.4 Inference impact
- Replace one linear layer's weight with its `A @ B` low-rank approximation.
- Measure forward-pass latency: original layer vs. compressed layer.
- Report speedup and any accuracy/perplexity delta if feasible.

### 4.5 Deliverables
- `results/accuracy_vs_rank.png`
- `results/time_vs_rank.png`
- `results/memory_vs_rank.png`
- `results/benchmark_summary.csv` (via `BenchmarkSuite.to_dataframe()`)

## 5. Milestones

1. **Week 1** — `BaseSVD`, `DeterministicSVD`, Householder QR implemented and unit-tested.
2. **Week 2** — `RandomizedSVD` implemented, matches `DeterministicSVD` on synthetic low-rank matrices.
3. **Week 3** — Applied to real transformer weights; contiguity/memory tuning.
4. **Week 4** — Full benchmark sweep, plots, write-up of findings.