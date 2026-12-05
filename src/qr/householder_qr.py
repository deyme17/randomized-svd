#####################################################################################  
# HOUSEHOLDER QR KERNEL (Numba, blocked)                                            #
#                                                                                   #
# WHAT                                                                              #
#   Reduced QR factorization A = Q @ R computed with Householder reflections and    #
#   JIT-compiled with Numba. For A of shape (m, n) and k = min(m, n):               #
#   Q is (m, k) with orthonormal columns, R is (k, n) upper-triangular.             #
#                                                                                   #
# DESIGN NOTES                                                                      #
#   - Panels of nb columns are factorized by Numba kernels (BLAS-2).                #
#   - Each panel is accumulated using compact WY representation:                    #
#       H_0 ... H_{b-1} = I - V @ T @ V.T                                           #
#   - Block reflectors are applied to the trailing matrix using matrix products.    #
#   - All work buffers are Fortran-ordered, keeping columns contiguous.             #
#   - float32 input preserves float32; all other input is computed in float64.      #
#   - The caller's array is never modified.                                         #
#   - Input must contain real, finite values.                                       #
#                                                                                   #
#####################################################################################

import numpy as np
from numba import njit

FASTMATH = {"reassoc", "contract"}


@njit(cache=True, fastmath=FASTMATH)
def _dot(a: np.ndarray, b: np.ndarray) -> float:
    s = a.dtype.type(0)
    for i in range(a.size):
        s += a[i] * b[i]
    return s


@njit(cache=True, fastmath=FASTMATH)
def _reflect(v: np.ndarray, y: np.ndarray) -> None:
    """y <- (I - 2 v v^T) y"""
    d = 2.0 * _dot(v, y)
    for i in range(y.size):
        y[i] -= d * v[i]


@njit(cache=True, fastmath=FASTMATH)
def _panel_kernel(P: np.ndarray, V: np.ndarray, T: np.ndarray) -> None:
    """Factorize panel P inplace; fill reflectors V and triangular T (V, T zeroed)."""
    b = P.shape[1]

    for j in range(b):
        x = P[j:, j]
        v = V[j:, j]

        # calculate current column norm
        scale = 0.0
        for i in range(x.size):
            scale = max(scale, abs(x[i]))
        if scale == 0.0:
            continue
        for i in range(x.size):
            v[i] = x[i] / scale
        norm_x = np.sqrt(_dot(v, v))

        # select alpha sign that avoids catastrophic cancellation
        alpha = -norm_x if v[0] >= 0 else norm_x

        # build housholder vector
        v[0] -= alpha # v = x - alpha * e1
        # calculate v norm and normalize
        norm_v = np.sqrt(_dot(v, v))
        for i in range(v.size):
            v[i] /= norm_v

        # reflect panel (p <- (I - 2 v v^T) p)
        for c in range(j + 1, b):
            _reflect(v, P[j:, c])

        # write the result
        x[0] = alpha * scale
        for i in range(1, x.size):
            x[i] = 0.0

        # new column of T: T[:j, j] = -2 * T[:j, :j] @ (V[:, :j]^T v)
        for i in range(j):
            T[i, j] = _dot(V[j:, i], v)
        for r in range(j): # in-place triangular product
            s = 0.0
            for i in range(r, j):
                s += T[r, i] * T[i, j]
            T[r, j] = -2.0 * s
        T[j, j] = 2.0


# A column stride that is a multiple of 4096 bytes causes cache-set conflicts.
def _padded_zeros(m: int, n: int, dtype: np.dtype) -> np.ndarray:
    """F-ordered (m, n) zeros with a padded leading dimension."""
    ld = m + 8
    if (ld * np.dtype(dtype).itemsize) % 512 == 0:
        ld += 8
    return np.zeros((ld, n), dtype=dtype, order="F")[:m]


def householder_qr(A: np.ndarray, nb: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """
    Reduced QR decomposition using blocked Householder reflections.
    Args:
        A: Input matrix with shape of (m, n).
        nb: panel width.
    Returns:
        Q: Orthogonal matrix of shape (m, k) with orthonormal columns.
        R: Upper trapezoidal matrix of shape (k, n), where k = min(m, n).
    """
    A = np.asarray(A)
    if A.ndim != 2:
        raise ValueError(f"A must be 2-D, got {A.ndim}-D.")
    if np.iscomplexobj(A):
        raise TypeError("complex input is not supported.")
    if nb < 1:
        raise ValueError("nb must be >= 1.")

    dtype = np.float32 if A.dtype == np.float32 else np.float64
    m, n = A.shape
    W = _padded_zeros(m, n, dtype)
    W[:] = A
    k = min(m, n)
    blocks = []

    ### factorize ###
    for j in range(0, k, nb):
        b = min(nb, k - j)
        P = W[j:, j:j + b].copy(order="F")
        V = np.zeros((m - j, b), dtype=dtype, order="F")
        T = np.zeros((b, b), dtype=dtype, order="F")
        _panel_kernel(P, V, T)
        W[j:, j:j + b] = P
        
        # contiguous V for Numba, padded for BLAS
        Vp = _padded_zeros(m - j, b, dtype)
        Vp[:] = V
        V = Vp

        # trailing update: (I - V T^T V^T) C
        if j + b < n:
            C = W[j:, j + b:]
            C -= V @ (T.T @ (V.T @ C))
        blocks.append((j, V, T))

    ### build Q ###
    Q = _padded_zeros(m, k, dtype)
    np.fill_diagonal(Q, 1)
    for j, V, T in reversed(blocks): # (I - V T V^T) C
        C = Q[j:, j:]
        C -= V @ (T @ (V.T @ C))
    
    return Q.copy(order="F"), W[:k, :].copy()