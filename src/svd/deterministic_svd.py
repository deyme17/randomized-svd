from scipy.linalg import svd
import numpy as np
from src.svd.base_svd import BaseSVD
from src.utils.blas import Matmul


class DeterministicSVD(BaseSVD):
    """Deterministic SVD implementation (scipy.linalg.svd)."""
    def __init__(self, rank: int, matmul: Matmul | None = None):
        super().__init__(matmul)
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}.")
        self.rank = rank

    def fit(self, X: np.ndarray) -> 'DeterministicSVD':
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D, got {X.ndim}-D.")
        k = self.rank
        if k > min(X.shape):
            raise ValueError(f"rank={k} exceeds min(X.shape)={min(X.shape)}.")

        U, S, Vh = svd(X, full_matrices=False, lapack_driver="gesdd")

        self._X=X
        self.U=U[:, :k].copy()
        self.S=S[:k].copy()
        self.V_T=Vh[:k, :].copy()

        return self