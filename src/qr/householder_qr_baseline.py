#####################################################################################  
# HOUSEHOLDER QR KERNEL (Numba)                                                     #
#                                                                                   #
# WHAT                                                                              #
#   Reduced QR factorization A = Q @ R computed with Householder reflections and    #
#   JIT-compiled with Numba. For A of shape (m, n) and k = min(m, n):               #
#   Q is (m, k) with orthonormal columns, R is (k, n) upper-triangular.             #
#                                                                                   #
# DESIGN NOTES                                                                      #
#   - The input is copied into a private Fortran-ordered buffer, so the inner       #
#     loops walk down columns with stride 1 (cache-friendly; task 2).               #
#   - The caller's array is never modified.                                         #
#   - Argument validation lives in the Python wrapper; the @njit kernel only        #
#     receives float64 F-ordered arrays.                                            #
#                                                                                   #
#####################################################################################

import numpy as np
from numba import njit


@njit(cache=True, fastmath=True)
def _baseline_householder_qr_kernel(A: np.ndarray, Q: np.ndarray) -> None:
    """
    Compute the QR decomposition using Householder reflections in-place.
    Stores the upper trapezoidal R factor in A and constructs the reduced
    orthogonal Q matrix. Householder vectors are stored temporarily.
    """
    m, n = A.shape
    k = min(m, n)
    V = np.zeros((m, k)) # reflectors v_j in column j, rows j..m-1

    ### find housholder vectors ###
    for j in range(k):

        # calculate current column norm
        ss = 0.0
        for i in range(j, m):
            ss += A[i, j] * A[i, j]
        norm_x = np.sqrt(ss)

        if norm_x == 0.0: # zero column: H_j = I
            continue
        
        # select alpha sign that avoids catastrophic cancellation
        alpha = -norm_x if A[j, j] >= 0.0 else norm_x

        # build housholder vector
        for i in range(j, m):
            V[i, j] = A[i, j]
        V[j, j] -= alpha # v = x - alpha * e1

        # calculate V norm and normalize
        ss = 0.0
        for i in range(j, m):
            ss += V[i, j] * V[i, j]
        norm_v = np.sqrt(ss)

        if norm_v == 0.0:
            continue

        for i in range(j, m):
            V[i, j] /= norm_v

        # apply H_j to the trailing columns (A - 2*v_j(v_j^TA))
        for c in range(j, n):
            d = 0.0
            for i in range(j, m):
                d += V[i, j] * A[i, c]
            d *= 2.0
            for i in range(j, m):
                A[i, c] -= d * V[i, j]
        
        # clear rounding noise below the diagonal
        for i in range(j + 1, m):
            A[i, j] = 0.0

    ### build Q matrix ###
    for c in range(k):
        Q[c, c] = 1.0

    # apply reflectors (Q = H_0 ... H_{k-1} [I_k; 0])
    for j in range(k - 1, -1, -1):
        # apply H_j to the trailing columns (Q - 2*v_j(v_j^TQ))
        for c in range(j, k): # columns < j are untouched by H_j
            d = 0.0
            for i in range(j, m):
                d += V[i, j] * Q[i, c]
            d *= 2.0
            for i in range(j, m):
                Q[i, c] -= d * V[i, j]


def baseline_householder_qr(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the reduced QR decomposition using Householder reflections.
    Args:
        A: Input matrix with shape of (m, n).
    Returns:
        Q: Orthogonal matrix of shape (m, k) with orthonormal columns.
        R: Upper trapezoidal matrix of shape (k, n), where k = min(m, n).
    """
    A = np.asarray(A)
    if A.ndim != 2:
        raise ValueError(f"A must be 2-D, got {A.ndim}-D.")

    W = np.array(A, dtype=np.float64, order="F", copy=True)
    m, n = W.shape

    k = min(m, n)
    Q = np.zeros((m, k), order="F")
    
    _baseline_householder_qr_kernel(W, Q)
    return Q, W[:k, :].copy()