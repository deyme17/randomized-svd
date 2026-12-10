# Randomized SVD for LLM Weight Compression

Computational kernel for low-rank factorization (Randomized SVD) applied to transformer weight matrix compression, benchmarked against deterministic SVD (Golub-Kahan).

**Final report: [docs/REPORT.md](docs/REPORT.md)** — implementation, all benchmark results with plots, conclusions and limitations.

## Key results

Float32, 12 attention matrices of Mistral-7B-Instruct-v0.2 (layers 0 / 16 / 31), RSVD with oversampling `p = 10`, `q = 1` power iteration:

| | Result |
|---|---|
| Accuracy | error is 1.00-1.10x the optimal (Eckart-Young) error (1.00-1.05x with `q = 2`) |
| Speed (4096x4096) | ~410x / ~200x / ~53x / ~21x / ~6.5x faster than LAPACK `gesdd` at `k = 16 / 64 / 256 / 512 / 1024` |
| Peak memory (4096x4096) | +19 MiB at `k = 64` vs 325-488 MiB for a full SVD |
| Inference (CPU) | speedup equals the operation-count gain `mn / (k(m+n))` for `k >= 512` (~4x at 512) |
| Compressibility | only layer-0 `q_proj` / `k_proj` compress well (error 0.24 / 0.21 at `k = 64`); the other 10 of 12 matrices do not |

See [docs/REPORT.md](docs/REPORT.md) for the details, caveats (perplexity was not measured) and figures.

## Documentation

| Document | Contents |
|---|---|
| [docs/REPORT.md](docs/REPORT.md) | **Final report**: results, figures, conclusions, limitations |
| [docs/STATEMENT.md](docs/STATEMENT.md) | Project task statement |
| [docs/WORKPLAN.md](docs/WORKPLAN.md) | Work plan: architecture, implementation steps, tests, benchmarks, milestones |
| [docs/architecture/](docs/architecture/) | Class diagram of the SVD kernel (`svd_class_uml.png`) |
| [results/rsvd/conclusions.md](results/rsvd/conclusions.md) | Synthetic-spectra study: accuracy, oversampling, power iterations, speed |
| [results/c_vs_f/conclusions.md](results/c_vs_f/conclusions.md) | C- vs F-contiguity and Householder QR benchmarks |
| [results/application/conclusions.md](results/application/conclusions.md) | Real Mistral-7B weights: compressibility, accuracy, speed, memory, inference |
| [results/figures/](results/figures/) | All plots used in the report |

## Setup

```bash
uv sync
```

This installs all dependencies, including the CUDA 12.6 build of PyTorch
from the pinned `pytorch-cu126` index in `pyproject.toml`.

Authenticate with Hugging Face before downloading gated model weights
(Llama-3-8B, Mistral-7B):

```bash
uv run huggingface-cli login
```

> **Note:** `uv run huggingface-cli login` / `uv run hf auth login` may fail on some Windows setups with a `uv trampoline failed to canonicalize script path` error. This Python-based login command avoids this issue:
```bash
uv run python -c "from huggingface_hub import interpreter_login; interpreter_login()"
```

Run the unit tests:

```bash
uv run pytest
```

## Project Structure

```
src/
  qr/                  Householder QR kernels (blocked Numba kernel + unblocked baseline)
  svd/                 BaseSVD, DeterministicSVD, RandomizedSVD
  utils/               BLAS matmul wrappers, memory-layout helpers
tests/                 Unit tests (pytest)
scripts/               Entry-point scripts (download weights, run benchmarks)
weights/               Downloaded/cached weight matrices (gitignored)
results/
  rsvd/                Synthetic-spectra benchmark (CSV, TXT, conclusions.md)
  c_vs_f/              C vs F layout and QR benchmarks (CSV, TXT, conclusions.md)
  application/         Real Mistral-7B weights, memory, inference (CSV, TXT, conclusions.md)
  figures/             Plots used in the report
docs/                  REPORT.md, STATEMENT.md, WORKPLAN.md, architecture/
exploration.ipynb      Exploratory notebook
```