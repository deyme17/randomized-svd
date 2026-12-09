"""
RandomizedSVD vs DeterministicSVD on synthetic matrices with a prescribed spectrum.
W = U diag(s) V^T, so the optimal rank-k relative error sqrt(sum_{i>k} s_i^2) / ||s|| is known exactly.
Times in ms, best of --repeats. Matrices are cached in weights/cache/*.npy (generated in float64).
Examples:
    python -m scripts.benchmark_rsvd --shapes 1024x4096 --ranks 16 64 --spectra exp --dtypes float64
    python -m scripts.benchmark_rsvd --matrices mistral_L16_q_proj mistral_L16_k_proj --ranks 16 64 --dtypes float32
"""
from __future__ import annotations

import argparse
import time
from itertools import product
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.linalg import svd

from src.utils.blas import np_matmul
from src.qr.householder_qr import householder_qr
from src.svd import BaseSVD, DeterministicSVD, RandomizedSVD
from scripts.common import ROOT, measure_ms, parse_shapes, write_csv

RATIO_MIN_OPTIMAL = {"float32": 1e-5, "float64": 1e-12}

SPECTRA: dict[str, Callable[[int], np.ndarray]] = {
    "exp": lambda k: 2.0**(-np.arange(1, k + 1) / 10),
    "power0.5": lambda k: np.arange(1, k + 1, dtype=np.float64)**-0.5,
    "power1.0": lambda k: np.arange(1, k + 1, dtype=np.float64)**-1.0,
    "power1.5": lambda k: np.arange(1, k + 1, dtype=np.float64)**-1.5,
    "flat": lambda k: np.linspace(1.0, 0.8, k),
}


def make_matrix(m: int, n: int, s: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """W = U diag(s) V^T in float64, C-ordered. U is (m, k), V is (n, k), k = min(m, n)."""
    k = min(m, n)
    if s.shape != (k,):
        raise ValueError(f"s.shape must be ({k},), got {s.shape}")

    A = rng.standard_normal((m, k), dtype=np.float64)
    B = rng.standard_normal((n, k), dtype=np.float64)
    QA, _ = householder_qr(A)
    QB, _ = householder_qr(B)

    W = (QA * s) @ QB.T
    return np.ascontiguousarray(W)


def optimal_error(s: np.ndarray, k: int) -> float:
    """Relative Frobenius error of the best rank-k approximation (Eckart-Young)."""
    s = s.astype(np.float64, copy=False)
    return float(np.sqrt(np.sum(s[k:]**2) / np.sum(s**2)))


def load_matrix(shape: tuple[int, int], spectrum: str, seed: int, cache_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (W float64, s). W is generated once and cached as .npy."""
    m, n = shape
    s = SPECTRA[spectrum](min(m, n))
    path = cache_dir / f"W_{m}x{n}_{spectrum}_seed{seed}.npy"
    if path.exists():
        return np.load(path), s
    cache_dir.mkdir(parents=True, exist_ok=True)
    W = make_matrix(m, n, s, np.random.default_rng(seed))
    np.save(path, W)
    return W, s


def load_real_matrix(name: str, weights_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (W, s float64) from <name>.npy and cached spectrum_<name>.npy."""
    w_path = weights_dir / f"{name}.npy"
    s_path = weights_dir / f"spectrum_{name}.npy"
    if not w_path.exists():
        raise FileNotFoundError(f"Weight file not found: {w_path}")
    if not s_path.exists():
        raise FileNotFoundError(f"Spectrum file not found: {s_path}")
    W = np.ascontiguousarray(np.load(w_path))
    s = np.load(s_path).astype(np.float64, copy=False)
    return W, s


def time_stages(W: np.ndarray, rank: int, oversampling: int, q: int, repeats: int, seed: int = 42) -> dict[str, float]:
    """
    Per-stage times in ms for one RandomizedSVD.fit.
    Stages: 'X@Omega', 'power' (matmuls of the power loop only), 'Q.T@X', 'Q@U_small', 'qr' (all calls), 'small_svd'.
    Relies on the matmul call order in fit: 1 + 2q + 1 + 1 calls in total.
    """
    stages = ("X@Omega", "power", "Q.T@X", "Q@U_small", "qr", "small_svd")

    def run_once() -> dict[str, float]:
        result = dict.fromkeys(stages, 0.0)
        matmul_cnt = 0

        def wrap_svd_solver(X):
            start = time.perf_counter()
            out = svd(X, full_matrices=False, lapack_driver="gesdd")
            result["small_svd"] += (time.perf_counter() - start) * 1000
            return out

        def wrap_qr_solver(X):
            start = time.perf_counter()
            out = householder_qr(X)
            result["qr"] += (time.perf_counter() - start) * 1000
            return out

        def wrap_matmul(a, b, trans_a=False):
            nonlocal matmul_cnt
            matmul_cnt += 1

            if matmul_cnt == 1:
                stage = "X@Omega"
            elif matmul_cnt <= 2 * q + 1:
                stage = "power"
            elif matmul_cnt == 2 * q + 2:
                stage = "Q.T@X"
            else:
                stage = "Q@U_small"

            start = time.perf_counter()
            out = np_matmul(a, b, trans_a=trans_a)
            result[stage] += (time.perf_counter() - start) * 1000
            return out

        RandomizedSVD(
            rank=rank,
            oversampling=oversampling,
            n_power_iterations=q,
            svd_solver=wrap_svd_solver,
            qr_solver=wrap_qr_solver,
            matmul=wrap_matmul,
            seed=seed,
        ).fit(W)

        expected = 2 * q + 3
        assert matmul_cnt == expected, (
            f"fit made {matmul_cnt} matmul calls, expected {expected}"
        )
        return result

    run_once()  # warm-up
    runs = [run_once() for _ in range(repeats)]
    best = min(runs, key=lambda run: sum(run.values()))
    return best


def fmt_err(x: float) -> str:
    return f"{x:.3e}"


def run_matrix(
    W: np.ndarray, s: np.ndarray, shape_label: str, matrix_name: str, dtype: str, args: argparse.Namespace,
    rows: list[dict[str, Any]],
) -> None:
    X = np.ascontiguousarray(W.astype(dtype))
    print(f"\n=== W {shape_label} | {matrix_name} | {dtype} ===")
    print(f"  {'method':<28}{'k':>5}{'p':>5}{'q':>5}{'time ms':>11}{'error':>12}{'optimal':>12}{'ratio':>8}")

    def record(method: str, k: int, p: int|str, q: int|str, model: BaseSVD, repeats: int, fit: Callable[[], BaseSVD]) -> None:
        ms = measure_ms(fit, repeats)
        err = model.reconstruction_error()
        opt = optimal_error(s, k)
        ratio = err / opt if opt > RATIO_MIN_OPTIMAL[dtype] else float("nan")
        print(f"  {method:<28}{k:>5}{p:>5}{q:>5}{ms:>11.1f}{fmt_err(err):>12}{fmt_err(opt):>12}{ratio:>8.2f}")
        row = {
            "shape": shape_label, "matrix": matrix_name, "dtype": dtype, "method": method,
            "k": k, "p": p, "q": q, "ms": ms, "error": err, "optimal": opt, "ratio": ratio,
        }
        if method == "rsvd":
            for stage, stage_ms in time_stages(X, k, p, q, repeats, args.seed).items():
                row[f"ms_{stage}"] = stage_ms
        rows.append(row)

    for k in args.ranks:
        if k > min(X.shape):
            continue
        for driver in args.baselines:
            model = DeterministicSVD(rank=k, lapack_driver=driver)
            record(f"det_{driver}", k, "-", "-", model, args.baseline_repeats, lambda m=model: m.fit(X))
        for p, q in product(args.oversampling, args.power_iters):
            model = RandomizedSVD(rank=k, oversampling=p, n_power_iterations=q,
                                  qr_solver=householder_qr, seed=args.seed)
            record("rsvd", k, p, q, model, args.repeats, lambda m=model: m.fit(X))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark RandomizedSVD vs DeterministicSVD on matrices with a known spectrum.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--matrices", nargs="+", default=None,
                        help="real matrix names in --weights-dir; uses cached spectrum_<name>.npy")
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "weights" / "mistral")
    parser.add_argument("--shapes", nargs="+", default=["4096x4096", "1024x4096"], metavar="MxN")
    parser.add_argument("--spectra", nargs="+", choices=list(SPECTRA), default=list(SPECTRA))
    parser.add_argument("--dtypes", nargs="+", choices=["float32", "float64"], default=["float64", "float32"])
    parser.add_argument("--ranks", nargs="+", type=int, default=[16, 64, 256], help="target ranks k")
    parser.add_argument("--power-iters", nargs="+", type=int, default=[0, 1, 2], help="q values")
    parser.add_argument("--oversampling", nargs="+", type=int, default=[5, 10, 20], help="p values")
    parser.add_argument("--baselines", nargs="*", choices=["gesdd", "gesvd"], default=["gesdd", "gesvd"],
                        help="LAPACK drivers for DeterministicSVD (empty = skip)")
    parser.add_argument("--repeats", type=int, default=5, help="timed runs per RSVD case (best is reported)")
    parser.add_argument("--baseline-repeats", type=int, default=1, help="timed runs per baseline (gesvd is slow)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "rsvd_benchmark.csv")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "weights" / "cache")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows: list[dict[str, Any]] = []

    if args.matrices:
        for name in args.matrices:
            W, s = load_real_matrix(name, args.weights_dir)
            shape_label = f"{W.shape[0]}x{W.shape[1]}"
            for dtype in args.dtypes:
                run_matrix(W, s, shape_label, name, dtype, args, rows)
                write_csv(args.out, rows)
    else:
        for shape in parse_shapes(args.shapes):
            for spectrum in args.spectra:
                W, s = load_matrix(shape, spectrum, args.seed, args.cache_dir)
                for dtype in args.dtypes:
                    run_matrix(W, s, f"{shape[0]}x{shape[1]}", spectrum, dtype, args, rows)
                    write_csv(args.out, rows)

    print(f"\nsaved {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()