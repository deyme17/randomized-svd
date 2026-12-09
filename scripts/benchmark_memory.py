"""
Peak-memory sweep: one fresh process per configuration (scripts.benchmark_rss).
RSVD over ranks; gesdd/gesvd once per matrix (their cost does not depend on k).
Example:
    python -u -m scripts.benchmark_memory --matrices mistral_L16_q_proj --ranks 16 64 256 512 --drivers gesdd
"""
from __future__ import annotations

import argparse
import sys
import json
import subprocess
from pathlib import Path
from typing import Any

from scripts.common import ROOT, write_csv


def run_worker(cmd: list[str], timeout: int) -> dict[str, Any]:
    """
    Run one worker process and return its result dict.
    Requirements: capture stdout, enforce the timeout, parse ONLY the last stdout line as JSON,
    and never raise: a timeout, a non-zero exit code or unparsable output must come back as
    {"status": "timeout" | "crashed" | "bad_output", "message": ...}.
    """
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=ROOT)
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "message": f"no result within {timeout} s"}
    except Exception as e:
        return {"status": "crashed", "message": f"{type(e).__name__}: {e}"}

    if proc.returncode != 0:
        return {"status": "crashed", "message": f"exit code {proc.returncode}: {proc.stderr.strip()[-300:]}"}

    lines = proc.stdout.strip().splitlines()
    if not lines:
        return {"status": "bad_output", "message": "empty stdout"}
    try:
        result = json.loads(lines[-1])
    except json.JSONDecodeError as e:
        return {"status": "bad_output", "message": str(e)}
    if not isinstance(result, dict) or "status" not in result:
        return {"status": "bad_output", "message": f"unexpected last line: {lines[-1][:100]}"}
    return result


def worker_cmd(matrix: Path, algorithm: str, rank: int, args: argparse.Namespace, driver: str | None = None) -> list[str]:
    cmd = [sys.executable, "-m", "scripts.benchmark_rss", "--algorithm", algorithm,
           "--matrix", str(matrix), "--rank", str(rank), "--seed", str(args.seed)]
    if algorithm == "rsvd":
        cmd += ["--p", str(args.p), "--q", str(args.q)]
    else:
        cmd += ["--lapack-driver", driver]
    return cmd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Peak RSS sweep over RSVD ranks and LAPACK drivers, one process per configuration.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--matrices", nargs="+", default=["mistral_L16_q_proj", "mistral_L16_k_proj"])
    parser.add_argument("--ranks", nargs="+", type=int, default=[16, 64, 256, 512])
    parser.add_argument("--drivers", nargs="*", choices=["gesdd", "gesvd"], default=["gesdd", "gesvd"])
    parser.add_argument("--det-rank", type=int, default=64, help="rank used for the (k-independent) baselines")
    parser.add_argument("--p", type=int, default=10)
    parser.add_argument("--q", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=3600, help="seconds per worker (gesvd is slow)")
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "weights" / "mistral")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "application" / "memory.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows: list[dict[str, Any]] = []
    print(f"{'matrix':<22}{'method':<12}{'k':>5}{'status':>9}{'time ms':>12}{'delta MiB':>11}{'before':>9}{'peak0':>9}")

    for name in args.matrices:
        path = args.weights_dir / f"{name}.npy"
        configs = [("rsvd", k, "-") for k in args.ranks]
        configs += [("det", args.det_rank, d) for d in args.drivers]
        for algorithm, k, driver in configs:
            method = "rsvd" if algorithm == "rsvd" else f"det_{driver}"
            res = run_worker(worker_cmd(path, algorithm, k, args, driver if algorithm == "det" else None), args.timeout)
            rows.append({"matrix": name, "method": method, "k": k,
                         "p": args.p if algorithm == "rsvd" else "-",
                         "q": args.q if algorithm == "rsvd" else "-", **res})
            print(f"{name:<22}{method:<12}{k:>5}{res['status']:>9}{res.get('fit_time_ms', float('nan')):>12.1f}"
                  f"{res.get('peak_delta_mb', float('nan')):>11.1f}{res.get('rss_before_mb', float('nan')):>9.1f}"
                  f"{res.get('peak_before_mb', float('nan')):>9.1f}")
            write_csv(args.out, rows)

    print(f"\nsaved {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()