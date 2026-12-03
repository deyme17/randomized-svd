from typing import Callable
from scipy.linalg import svd, qr
import numpy as np
from src.svd.base_svd import BaseSVD
from src.utils.blas import Matmul

SVDSolver = Callable[
    [np.ndarray], 
    tuple[np.ndarray, np.ndarray, np.ndarray]
]
QRSolver = Callable[
    [np.ndarray],
    tuple[np.ndarray, np.ndarray]
]


class RandomizedSVD(BaseSVD):
    """Randomized SVD implementation."""
    def __init__(
        self, 
        rank: int, 
        oversampling: int = 0, 
        n_power_iterations: int = 0, 
        svd_solver: SVDSolver | None = None,
        qr_solver: QRSolver | None = None,
        matmul: Matmul | None = None,
        seed: int | None = 42
    ):
        """
        Compute a low-rank approximation using randomized SVD.
        Args:
            rank: Target approximation rank.
            oversampling: Number of additional random vectors.
            n_power_iterations: Number of power iterations for improved accuracy.
            svd_solver: SVD solver for the reduced matrix.
            qr_solver: QR solver for the orthogonal matrix Q.
            matmul: callable matrix multiplication protocol.
            seed: Random seed for reproducibility.
        """
        super().__init__(matmul)
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}.")
        if oversampling < 0:
            raise ValueError(f"oversampling must be non-negative, got {oversampling}.")
        if n_power_iterations < 0:
            raise ValueError(f"n_power_iterations must be non-negative, got {n_power_iterations}.")
        
        self.rank = rank
        self.oversampling = oversampling
        self.n_power_iterations = n_power_iterations

        self.svd = svd_solver or (
            lambda X: svd(X, full_matrices=False, lapack_driver="gesdd")
        )
        self.qr = qr_solver or (
            lambda X: qr(X, mode="economic")
        )
        self.seed = seed

    def fit(self, X: np.ndarray) -> 'RandomizedSVD':
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D, got {X.ndim}-D.")
        k = self.rank
        if k > min(X.shape):
            raise ValueError(f"rank={k} exceeds min(X.shape)={min(X.shape)}.")

        rng = np.random.default_rng(seed=self.seed)

        n = X.shape[1]
        l = min(k + self.oversampling, min(X.shape))
        Omega = rng.normal(loc=0, scale=1, size=(n, l))

        Y = self.matmul(X, Omega)
        Q, _ = self.qr(Y)

        for _ in range(self.n_power_iterations):
            Q_Z, _ = self.qr(self.matmul(X, Q, trans_a=True))
            Q, _ = self.qr(self.matmul(X, Q_Z))

        B = self.matmul(Q, X, trans_a=True)
        U_small, S, Vh = self.svd(B)
        U = self.matmul(Q, U_small)

        self._X=X
        self.U=U[:, :k].copy()
        self.S=S[:k].copy()
        self.V_T=Vh[:k, :].copy()

        return self