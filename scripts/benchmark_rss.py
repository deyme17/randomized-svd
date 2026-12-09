"""
One-configuration worker: measures the extra memory (peak RSS delta) and wall time of a single fit().
Run one configuration per process, because peak RSS can't be reset inside a process.
Prints exactly one JSON line as the last line of stdout. The orchestrator must parse that line only.
Example:
    python -m scripts.benchmark_rss --algorithm rsvd --matrix weights/cache/matrix.npy --rank 64 --p 10 --q 2
    python -m scripts.benchmark_rss --algorithm det --matrix weights/cache/matrix.npy --rank 64 --lapack-driver gesvd
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import psutil

from src.qr.householder_qr import householder_qr
from src.svd import BaseSVD, DeterministicSVD, RandomizedSVD

MB = 1024**2
WARMUP_SIZE = 256
WARMUP_RANK = 32


def current_rss_bytes() -> int:
    return psutil.Process().memory_info().rss


def peak_rss_bytes() -> int:
    """Peak RSS of this process so far (lifetime maximum)."""
    return psutil.Process().memory_info().peak_wset


def build_model(args: argparse.Namespace, rank: int) -> BaseSVD:
    if args.algorithm == "rsvd":
        return RandomizedSVD(
            rank=rank,
            oversampling=args.p,
            n_power_iterations=args.q,
            qr_solver=householder_qr,
            seed=args.seed,
        )
    return DeterministicSVD(rank=rank, lapack_driver=args.lapack_driver)


def warmup(args: argparse.Namespace, dtype: np.dtype) -> None:
    """Same algorithm, parameters and dtype on a tiny matrix: triggers Numba JIT and BLAS/LAPACK init."""
    X = np.random.default_rng(args.seed).standard_normal(size=(WARMUP_SIZE, WARMUP_SIZE), dtype=dtype)
    build_model(args, rank=WARMUP_RANK).fit(X)


def run(args: argparse.Namespace) -> dict[str, float | str]:
    X = np.load(args.matrix)
    warmup(args, X.dtype)
    gc.collect()

    peak_before = peak_rss_bytes()
    rss_before = current_rss_bytes()
    model = build_model(args, rank=args.rank)

    start_time = time.perf_counter()
    model.fit(X)
    fit_time = (time.perf_counter() - start_time) * 1000

    peak_rss = peak_rss_bytes()
    result = {
        "status": "ok",
        "fit_time_ms": fit_time,
        "peak_before_mb": peak_before / MB,
        "rss_before_mb": rss_before / MB,
        "peak_rss_mb": peak_rss / MB,
        "peak_delta_mb": max(peak_rss - rss_before, 0) / MB,
    }
    result["reconstruction_error"] = model.reconstruction_error()
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure peak RSS delta and time of one SVD fit (one configuration per process).",
    )
    parser.add_argument("--algorithm", choices=["rsvd", "det"], required=True)
    parser.add_argument("--matrix", type=Path, required=True, help=".npy file already in the target dtype")
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0, help="seed for Omega (rsvd only)")
    parser.add_argument("--p", type=int, help="oversampling (rsvd only)")
    parser.add_argument("--q", type=int, help="power iterations (rsvd only)")
    parser.add_argument("--lapack-driver", choices=["gesdd", "gesvd"], help="LAPACK driver (det only)")
    args = parser.parse_args()

    if args.algorithm == "rsvd" and (args.p is None or args.q is None):
        parser.error("--p and --q are required for --algorithm rsvd")
    if args.algorithm == "det" and args.lapack_driver is None:
        parser.error("--lapack-driver is required for --algorithm det")
    return args


def main() -> None:
    args = parse_args()
    try:
        result = run(args)
    except Exception as e:
        result = {"status": "error", "message": f"{type(e).__name__}: {e}"}
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()