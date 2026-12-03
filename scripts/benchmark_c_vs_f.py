"""
C- vs F-contiguous inputs for the Randomized SVD hot paths. Times in ms, best of --repeats.
Matmul columns are the layouts of the (first, second) operand, e.g. "CF" = first C-order, second F-order.
`*` marks the fastest layout in a row.
Example:
    python scripts/benchmark_c_vs_f.py --shapes 4096x4096 --ranks 16 64 --dtype float32
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from timeit import repeat
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.linalg import qr

from src.qr.householder_qr import _householder_qr_kernel, householder_qr
from src.utils.blas import gemm
from src.utils.memory import ensure_contiguous

COMBOS = ["CC", "CF", "FC", "FF"]
CALLS_PER_FIT = {
    "X @ Omega": lambda q: 1 + q,
    "X.T @ Q": lambda q: q,
    "Q.T @ X": lambda q: 1,
}


@dataclass(frozen=True)
class MatmulSpec:
    first: str
    second: str
    numpy_fn: Callable[[np.ndarray, np.ndarray], np.ndarray]
    gemm_fn: Callable[[np.ndarray, np.ndarray], np.ndarray]


OPERATIONS: dict[str, MatmulSpec] = {
    "X @ Omega": MatmulSpec(
        first="X",
        second="Omega",
        numpy_fn=lambda a, b: a @ b,
        gemm_fn=lambda a, b: gemm(a, b),
    ),
    "X.T @ Q": MatmulSpec(
        first="X",
        second="Q",
        numpy_fn=lambda a, b: a.T @ b,
        gemm_fn=lambda a, b: gemm(a, b, trans_a=True),
    ),
    "Q.T @ X": MatmulSpec(
        first="Q",
        second="X",
        numpy_fn=lambda a, b: a.T @ b,
        gemm_fn=lambda a, b: gemm(a, b, trans_a=True),
    ),
}


def measure_ms(fn: Callable[[], Any], repeats: int) -> float:
    """Warm up once, then return the fastest single-run time in milliseconds."""
    fn()
    best_sec = min(repeat(fn, number=1, repeat=repeats))
    return best_sec * 1e3


def print_row(label: str, times: dict[str, float]) -> None:
    best = min(times.values())
    cells = "".join(
        f"{t:>9.2f}{'*' if t == best else ' '}"
        for t in times.values()
    )
    print(f"  {label:<30}{cells}")


def record_times(
    rows: list[dict[str, Any]],
    *,
    section: str,
    shape: str,
    sketch_size: int,
    op: str,
    impl: str,
    label: str,
    times: dict[str, float],
) -> None:
    print_row(label, times)
    for layout, elapsed_ms in times.items():
        rows.append({
            "section": section,
            "shape": shape,
            "l": sketch_size,
            "op": op,
            "impl": impl,
            "layout": layout,
            "ms": elapsed_ms,
        })


def bench_matmul(
    arrays: dict[str, np.ndarray],
    shape: str,
    sketch_size: int,
    rows: list[dict[str, Any]],
    repeats: int,
    power_iters: int,
) -> dict[tuple[str, str], float]:
    """Benchmark matmul layouts; return total ms per RandomizedSVD.fit for (impl, "CC"/"FF")."""
    header = "".join(f"{c:>10}" for c in COMBOS)
    print(f"  {'':<30}{header}")

    fit_totals = {(impl, layout): 0.0 for impl in ("numpy", "gemm") for layout in ("CC", "FF")}

    for op, spec in OPERATIONS.items():
        implementations = (("numpy", spec.numpy_fn), ("gemm", spec.gemm_fn))
        fit_calls = CALLS_PER_FIT[op](power_iters)

        for impl, fn in implementations:
            times: dict[str, float] = {}
            for combo in COMBOS:
                a = ensure_contiguous(arrays[spec.first], combo[0])
                b = ensure_contiguous(arrays[spec.second], combo[1])
                times[combo] = measure_ms(lambda a=a, b=b, fn=fn: fn(a, b), repeats)

            record_times(
                rows,
                section="matmul",
                shape=shape,
                sketch_size=sketch_size,
                op=op,
                impl=impl,
                label=f"{op} [{impl}]",
                times=times,
            )
            for layout in ("CC", "FF"):
                fit_totals[(impl, layout)] += fit_calls * times[layout]

    return fit_totals


def print_fit_estimate(
    fit_totals: dict[tuple[str, str], float],
    convert_ms: float,
    power_iters: int,
) -> None:
    """Compare the realistic pipeline options. Only X pays the one-off C->F conversion."""
    options = {
        "numpy, all C": fit_totals[("numpy", "CC")],
        "numpy, all F (+ convert X)": fit_totals[("numpy", "FF")] + convert_ms,
        "gemm,  all F (+ convert X)": fit_totals[("gemm", "FF")] + convert_ms,
        "gemm,  all C (hidden copies)": fit_totals[("gemm", "CC")],
    }
    best = min(options.values())
    print(f"\n  Estimated matmul time per fit (q={power_iters}):")
    for name, total_ms in options.items():
        print(f"    {name:<30}{total_ms:>10.1f} ms{'  <- fastest' if total_ms == best else ''}")


def bench_qr(
    sketch: np.ndarray,
    shape: str,
    rows: list[dict[str, Any]],
    repeats: int,
) -> None:
    """Benchmark QR implementations across C- and F-contiguous layouts."""
    m, sketch_size = sketch.shape
    k = min(m, sketch_size)

    print(f"  {'':<30}{'C':>10}{'F':>10}")

    candidates: list[tuple[str, str, Callable[[np.ndarray], Any]]] = [
        ("scipy.linalg.qr", "scipy.linalg.qr", lambda a: qr(a, mode="economic")),
        ("householder_qr", "householder_qr", householder_qr),
    ]

    for label, impl, fn in candidates:
        times = {
            order: measure_ms(
                lambda a=ensure_contiguous(sketch, order), fn=fn: fn(a),
                repeats,
            )
            for order in "CF"
        }
        record_times(
            rows,
            section="qr",
            shape=shape,
            sketch_size=sketch_size,
            op="qr",
            impl=impl,
            label=label,
            times=times,
        )

    # raw numba kernel expects float64
    sketch_f64 = sketch.astype(np.float64)

    def run_kernel(order: str) -> Any:
        a = np.array(sketch_f64, order=order)
        out = np.zeros((m, k), order=order)
        return _householder_qr_kernel(a, out)

    kernel_times = {
        order: measure_ms(lambda order=order: run_kernel(order), repeats)
        for order in "CF"
    }
    record_times(
        rows,
        section="qr",
        shape=shape,
        sketch_size=sketch_size,
        op="qr",
        impl="kernel",
        label="_householder_qr_kernel",
        times=kernel_times,
    )


def parse_shapes(raw_shapes: list[str]) -> list[tuple[int, int]]:
    shapes: list[tuple[int, int]] = []
    for raw in raw_shapes:
        m_str, n_str = raw.lower().split("x", maxsplit=1)
        shapes.append((int(m_str), int(n_str)))
    return shapes


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark C- vs F-contiguous inputs for Randomized SVD matmuls and QR.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--shapes", nargs="+", default=["4096x4096", "1024x4096"], metavar="MxN", help="weight matrix shapes")
    parser.add_argument("--ranks", nargs="+", type=int, default=[16, 64, 256], help="target ranks k")
    parser.add_argument("--oversampling", type=int, default=10, help="sketch size is l = k + oversampling")
    parser.add_argument("--power-iters", type=int, default=2, help="q, used for the per-fit estimate")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--repeats", type=int, default=5, help="timed runs per case (best is reported)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "c_vs_f.csv", help="CSV with all measurements")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    shapes = parse_shapes(args.shapes)
    rng = np.random.default_rng(args.seed)
    rows: list[dict[str, Any]] = []

    for m, n in shapes:
        x = rng.standard_normal((m, n)).astype(args.dtype)
        convert_ms = measure_ms(lambda: np.asfortranarray(x), args.repeats)
        shape_label = f"{m}x{n}"

        for rank in args.ranks:
            sketch_size = min(rank + args.oversampling, m, n)
            arrays = {
                "X": x,
                "Omega": rng.standard_normal((n, sketch_size)).astype(args.dtype),
                "Q": rng.standard_normal((m, sketch_size)).astype(args.dtype),
            }

            print(f"\n=== X {shape_label} | l={sketch_size} | {args.dtype} ===")
            fit_totals = bench_matmul(
                arrays,
                shape=shape_label,
                sketch_size=sketch_size,
                rows=rows,
                repeats=args.repeats,
                power_iters=args.power_iters,
            )
            print_fit_estimate(fit_totals, convert_ms, args.power_iters)

            print()
            bench_qr(
                x @ arrays["Omega"],
                shape=shape_label,
                rows=rows,
                repeats=args.repeats,
            )

    write_csv(args.out, rows)
    print(f"\nsaved {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()