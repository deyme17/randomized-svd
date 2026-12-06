from typing import Literal
from scipy.linalg import svd
import numpy as np
from src.svd.base_svd import BaseSVD
from src.utils.blas import Matmul


class DeterministicSVD(BaseSVD):
    """Deterministic SVD implementation (scipy.linalg.svd)."""
    def __init__(
        self, 
        rank: int, 
        matmul: Matmul | None = None,
        lapack_driver: Literal["gesdd", "gesvd"] = "gesdd",
    ):
        """
        Compute a truncated deterministic SVD using SciPy's LAPACK-based solver.
        Args:
            rank: Target approximation rank.
            matmul: callable matrix multiplication protocol.
            lapack_driver: LAPACK SVD driver ('gesdd' or 'gesvd').
        """
        super().__init__(rank, matmul)
        self.lapack_driver = lapack_driver

    def fit(self, X: np.ndarray) -> 'DeterministicSVD':
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D, got {X.ndim}-D.")
        k = self.rank
        if k > min(X.shape):
            raise ValueError(f"rank={k} exceeds min(X.shape)={min(X.shape)}.")

        U, S, Vh = svd(X, full_matrices=False, lapack_driver=self.lapack_driver)

        self._X=X
        self.U=U[:, :k].copy()
        self.S=S[:k].copy()
        self.V_T=Vh[:k, :].copy()

        return self