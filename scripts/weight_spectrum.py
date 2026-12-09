"""
Full SVD spectrum of real weight matrices and optimal rank-k error (Eckart-Young).
Singular values are cached in weights/mistral/spectrum_<name>.npy.
Example:
    python -m scripts.weight_spectrum --names mistral_L16_q_proj mistral_L16_k_proj
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.linalg import svd

from scripts.common import ROOT


def singular_values(path: Path, cache: Path) -> np.ndarray:
    if cache.exists():
        return np.load(cache)
    W = np.load(path)
    start = time.perf_counter()
    s = svd(W, compute_uv=False, lapack_driver="gesdd")
    print(f"  gesdd (values only): {time.perf_counter() - start:.1f} s")
    np.save(cache, s)
    return s


def optimal_error_curve(s: np.ndarray) -> np.ndarray:
    """err[k-1] = optimal relative Frobenius error of rank k, k = 1..len(s)."""
    e = s.astype(np.float64)**2
    tail = np.cumsum(e[::-1])[::-1]
    total = tail[0]
    err = np.empty_like(s, dtype=np.float64)
    err[:-1] = np.sqrt(tail[1:] / total)
    err[-1] = 0
    return err


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Singular value spectra of real weight matrices.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--names", nargs="+", required=True, help="stems of .npy files in --cache-dir")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "weights" / "mistral")
    parser.add_argument("--ranks", nargs="+", type=int, default=[16, 64, 256, 1024])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for name in args.names:
        print(f"\n=== {name} ===")
        s = singular_values(args.cache_dir / f"{name}.npy", args.cache_dir / f"spectrum_{name}.npy")
        err = optimal_error_curve(s)
        print(f"  shape of s: {s.shape}, s_1 = {s[0]:.3f}, s_1 / s_k at k=256: {s[0] / s[255]:.1f}")
        for k in args.ranks:
            if k <= len(s):
                print(f"  k={k:>5}  optimal error = {err[k - 1]:.3e}")


if __name__ == "__main__":
    main()