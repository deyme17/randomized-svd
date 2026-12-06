
from __future__ import annotations

import csv
import sys
from pathlib import Path
from timeit import repeat
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def measure_ms(fn: Callable[[], Any], repeats: int) -> float:
    """Warm up once, then return the fastest single-run time in milliseconds."""
    fn()
    return min(repeat(fn, number=1, repeat=repeats)) * 1e3


def parse_shapes(raw_shapes: list[str]) -> list[tuple[int, int]]:
    """Parse matrix shapes written as MxN."""
    shapes = []
    for raw in raw_shapes:
        m_str, n_str = raw.lower().split("x", maxsplit=1)
        shapes.append((int(m_str), int(n_str)))
    return shapes


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write benchmark rows to CSV, preserving the order of first-seen columns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)
