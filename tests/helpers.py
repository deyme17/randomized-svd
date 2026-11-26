import numpy as np


def make_low_rank(m: int, n: int, r: int, seed: int = 0) -> np.ndarray:
    """Exact rank-r matrix of shape (m, n)."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((m, r)) @ rng.standard_normal((r, n))


def make_decaying(m: int, n: int, decay: float = 0.5, seed: int = 0):
    """
    Full-rank matrix with singular values s_i = (i+1)^-decay (slow decay for small `decay`).
    Returns (X, s).
    """
    rng = np.random.default_rng(seed)
    k = min(m, n)
    U, _ = np.linalg.qr(rng.standard_normal((m, k)))
    V, _ = np.linalg.qr(rng.standard_normal((n, k)))
    s = 1.0 / (np.arange(1, k + 1) ** decay)
    return (U * s) @ V.T, s


def optimal_relative_error(X: np.ndarray, rank: int) -> float:
    """Eckart-Young: the smallest achievable relative Frobenius error for a rank-`rank` approximation."""
    s = np.linalg.svd(X, compute_uv=False)
    return float(np.sqrt(np.sum(s[rank:]**2) / np.sum(s**2)))


def assert_orthonormal_columns(Q: np.ndarray, atol: float = 1e-8) -> None:
    np.testing.assert_allclose(Q.T @ Q, np.eye(Q.shape[1]), atol=atol)
