"""
Inference speedup of a low-rank linear layer: y = x @ W.T vs y = (x @ B_t) @ A_t,
where W (out, in) ~ U diag(S) V_T, A = U * S (out, k), B = V_T (k, in).
CPU, float32, NumPy matmul. Times in ms, best of --repeats.
Example:
    python -m scripts.benchmark_inference --names mistral_L0_q_proj --ranks 64 256 --batches 1 8 64
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import numpy as np

from scripts.common import ROOT, measure_ms, write_csv
from src.qr.householder_qr import householder_qr
from src.svd import RandomizedSVD


def build_factors(model: RandomizedSVD) -> tuple[np.ndarray, np.ndarray]:
    """Return (B_t, A_t) such that (x @ B_t) @ A_t ~ x @ W.T. Shapes: B_t (in, k), A_t (k, out)."""
    U = model.U
    S = model.S
    V_T = model.V_T

    B_t = np.ascontiguousarray(V_T.T)
    A_t = np.ascontiguousarray((U * S[None, :]).T)
    return B_t, A_t


def bench_case(x: np.ndarray, W: np.ndarray, B_t: np.ndarray, A_t: np.ndarray, repeats: int) -> tuple[float, float]:
    """Return (original_ms, compressed_ms) for the same x. Original is x @ W.T, compressed is (x @ B_t) @ A_t."""
    def _calc_original() -> np.ndarray:
        return x @ W.T
    
    def _calc_compressed() -> np.ndarray:
        return (x @ B_t) @ A_t

    original_ms = measure_ms(_calc_original, repeats=repeats)
    compressed_ms = measure_ms(_calc_compressed, repeats=repeats)
    return original_ms, compressed_ms


def thread_info() -> str:
    try:
        from threadpoolctl import threadpool_info
        return ",".join(f"{d['internal_api']}:{d['num_threads']}" for d in threadpool_info())
    except ImportError:
        return f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'unset')}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inference speedup of x @ W.T vs (x @ B_t) @ A_t on real weights.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--names", nargs="+", default=["mistral_L0_q_proj", "mistral_L16_q_proj"])
    parser.add_argument("--ranks", nargs="+", type=int, default=[64, 256, 1024])
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 8, 64])
    parser.add_argument("--p", type=int, default=10)
    parser.add_argument("--q", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "weights" / "mistral")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "application" / "inference.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    threads = thread_info()
    print(f"BLAS threads: {threads}")
    rows: list[dict[str, Any]] = []

    for name in args.names:
        W = np.load(args.weights_dir / f"{name}.npy")
        out_f, in_f = W.shape
        print(f"\n=== {name} {out_f}x{in_f} ===")
        print(f"  {'k':>5}{'batch':>7}{'orig ms':>10}{'lowrank ms':>12}{'speedup':>9}{'ops gain':>10}{'out err':>10}{'W err':>10}")

        for k in args.ranks:
            model = RandomizedSVD(rank=k, oversampling=args.p, n_power_iterations=args.q,
                                  qr_solver=householder_qr, seed=args.seed).fit(W)
            B_t, A_t = build_factors(model)
            ops_gain = out_f * in_f / (k * (out_f + in_f))
            w_err = model.reconstruction_error()

            for b in args.batches:
                x = rng.standard_normal((b, in_f), dtype=np.float32)
                orig_ms, comp_ms = bench_case(x, W, B_t, A_t, args.repeats)
                y = x @ W.T
                out_err = float(np.linalg.norm(y - (x @ B_t) @ A_t) / np.linalg.norm(y))
                print(f"  {k:>5}{b:>7}{orig_ms:>10.3f}{comp_ms:>12.3f}{orig_ms / comp_ms:>9.2f}{ops_gain:>10.2f}{out_err:>10.3f}{w_err:>10.3f}")
                rows.append({
                    "matrix": name, "shape": f"{out_f}x{in_f}", "k": k, "batch": b,
                    "orig_ms": orig_ms, "lowrank_ms": comp_ms, "speedup": orig_ms / comp_ms,
                    "ops_gain": ops_gain, "output_error": out_err, "weight_error": w_err,
                    "blas_threads": threads,
                })
            write_csv(args.out, rows)

    print(f"\nsaved {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()