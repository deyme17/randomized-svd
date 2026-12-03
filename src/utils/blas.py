from typing import Protocol
import numpy as np
from scipy.linalg import get_blas_funcs


class Matmul(Protocol):
    def __call__(self, a: np.ndarray, b: np.ndarray, trans_a: bool = False) -> np.ndarray: ...


def np_matmul(a: np.ndarray, b: np.ndarray, trans_a: bool = False):
    return np.dot(a.T if trans_a else a, b)


def gemm(a: np.ndarray, b: np.ndarray, trans_a: bool = False):
    f = get_blas_funcs("gemm", (a, b))
    return f(1.0, a, b, trans_a=trans_a)