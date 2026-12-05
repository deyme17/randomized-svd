import numpy as np
import pytest

from src.qr import householder_qr
from helpers import assert_orthonormal_columns

TALL_SHAPES = [(8, 8), (20, 5), (100, 10), (500, 20), (64, 1)]


def _rand(m, n, seed=0):
    return np.random.default_rng(seed).standard_normal((m, n))


def _fix_signs(Q, R):
    """QR is unique up to column signs of Q / row signs of R; normalize so diag(R) >= 0."""
    d = np.sign(np.diag(R))
    d[d == 0] = 1.0
    k = len(d)
    return Q[:, :k] * d, d[:, None] * R[:k, :]


# shapes & core identities

@pytest.mark.parametrize("shape", TALL_SHAPES)
def test_reduced_shapes(shape):
    m, n = shape
    Q, R = householder_qr(_rand(m, n))
    assert Q.shape == (m, n)
    assert R.shape == (n, n)


@pytest.mark.parametrize("shape", TALL_SHAPES)
def test_qr_orthogonality(shape):
    Q, _ = householder_qr(_rand(*shape))
    assert_orthonormal_columns(Q, atol=1e-12)


@pytest.mark.parametrize("shape", TALL_SHAPES)
def test_qr_reproduces_input(shape):
    A = _rand(*shape, seed=1)
    Q, R = householder_qr(A)
    np.testing.assert_allclose(Q @ R, A, atol=1e-12)


@pytest.mark.parametrize("shape", TALL_SHAPES)
def test_r_is_upper_triangular(shape):
    _, R = householder_qr(_rand(*shape, seed=2))
    np.testing.assert_allclose(np.tril(R, k=-1), 0.0, atol=1e-12)


@pytest.mark.parametrize("shape", TALL_SHAPES)
def test_qr_matches_numpy(shape):
    A = _rand(*shape, seed=3)
    Q, R = _fix_signs(*householder_qr(A))
    Qn, Rn = _fix_signs(*np.linalg.qr(A, mode="reduced"))
    np.testing.assert_allclose(Q, Qn, atol=1e-10)
    np.testing.assert_allclose(R, Rn, atol=1e-10)


def test_wide_matrix_matches_numpy_shapes_and_identity():
    """Reduced QR of a wide matrix: Q (m, m), R (m, n). Drop this test if only m >= n is supported."""
    A = _rand(5, 12, seed=4)
    Q, R = householder_qr(A)
    Qn, Rn = np.linalg.qr(A, mode="reduced")
    assert Q.shape == Qn.shape and R.shape == Rn.shape
    assert_orthonormal_columns(Q, atol=1e-12)
    np.testing.assert_allclose(Q @ R, A, atol=1e-12)


# numerically hard / degenerate inputs

def test_orthogonality_on_ill_conditioned_matrix():
    """Householder keeps Q orthonormal to machine precision even when cond(A) is huge (Gram-Schmidt would not)."""
    x = np.linspace(0, 1, 60)
    A = np.vander(x, 12, increasing=True)
    assert np.linalg.cond(A) > 1e7
    Q, R = householder_qr(A)
    assert_orthonormal_columns(Q, atol=1e-12)
    np.testing.assert_allclose(Q @ R, A, atol=1e-10)


def test_rank_deficient_matrix():
    A = _rand(40, 6, seed=5)
    A[:, 3] = A[:, 0]  # duplicate column -> rank 5
    Q, R = householder_qr(A)
    assert np.all(np.isfinite(Q)) and np.all(np.isfinite(R))
    assert_orthonormal_columns(Q, atol=1e-12)
    np.testing.assert_allclose(Q @ R, A, atol=1e-12)


def test_zero_matrix_has_no_nans():
    A = np.zeros((10, 4))
    Q, R = householder_qr(A)
    assert np.all(np.isfinite(Q)) and np.all(np.isfinite(R))
    assert_orthonormal_columns(Q, atol=1e-12)
    np.testing.assert_allclose(R, 0.0, atol=1e-12)


def test_zero_column_in_the_middle():
    A = _rand(20, 5, seed=6)
    A[:, 2] = 0.0
    Q, R = householder_qr(A)
    assert np.all(np.isfinite(Q)) and np.all(np.isfinite(R))
    np.testing.assert_allclose(Q @ R, A, atol=1e-12)


def test_identity_input():
    Q, R = _fix_signs(*householder_qr(np.eye(6)))
    np.testing.assert_allclose(Q, np.eye(6), atol=1e-12)
    np.testing.assert_allclose(R, np.eye(6), atol=1e-12)


def test_already_upper_triangular_input():
    A = np.triu(_rand(7, 7, seed=7)) + 5 * np.eye(7)
    Q, R = householder_qr(A)
    np.testing.assert_allclose(Q @ R, A, atol=1e-12)
    assert_orthonormal_columns(Q, atol=1e-12)


def test_badly_scaled_columns():
    A = _rand(50, 5, seed=8) * np.array([1e-8, 1.0, 1e8, 1.0, 1e-4])
    Q, R = householder_qr(A)
    assert_orthonormal_columns(Q, atol=1e-12)
    np.testing.assert_allclose(Q @ R, A, rtol=1e-10, atol=0)


# hygiene

def test_does_not_mutate_input():
    A = _rand(30, 8, seed=9)
    A_copy = A.copy()
    householder_qr(A)
    np.testing.assert_array_equal(A, A_copy)


def test_c_and_f_order_give_same_result():
    A = _rand(40, 7, seed=10)
    Qc, Rc = householder_qr(np.ascontiguousarray(A))
    Qf, Rf = householder_qr(np.asfortranarray(A))
    np.testing.assert_allclose(Qc, Qf, atol=1e-12)
    np.testing.assert_allclose(Rc, Rf, atol=1e-12)


def test_non_contiguous_view_is_accepted():
    A = _rand(80, 14, seed=11)
    view = A[::2, ::2]  # strided, non-contiguous
    Q, R = householder_qr(view)
    np.testing.assert_allclose(Q @ R, view, atol=1e-12)


def test_deterministic_output():
    A = _rand(30, 6, seed=12)
    Q1, R1 = householder_qr(A)
    Q2, R2 = householder_qr(A)
    np.testing.assert_array_equal(Q1, Q2)
    np.testing.assert_array_equal(R1, R2)


@pytest.mark.parametrize("bad_shape", [(10,), (2, 3, 4)])
def test_non_2d_input_raises(bad_shape):
    with pytest.raises(ValueError):
        householder_qr(np.ones(bad_shape))


# blocked algorithm

@pytest.mark.parametrize("nb", [1, 7, 32, 64])
@pytest.mark.parametrize("shape", [(150, 130), (90, 200), (4096, 74)])
@pytest.mark.parametrize("dtype, atol", [(np.float32, 1e-4), (np.float64, 1e-12)])
def test_blocked_qr(shape, nb, dtype, atol):
    A = _rand(*shape, seed=13).astype(dtype)
    Q, R = householder_qr(A, nb=nb)
    assert Q.dtype == dtype and R.dtype == dtype
    assert Q.flags.f_contiguous
    assert_orthonormal_columns(Q, atol=atol)
    np.testing.assert_allclose(Q @ R, A, atol=10 * atol)
    np.testing.assert_array_equal(R, np.triu(R))


def test_invalid_block_size_raises():
    with pytest.raises(ValueError):
        householder_qr(np.ones((4, 3)), nb=0)


def test_complex_input_raises():
    with pytest.raises(TypeError):
        householder_qr(np.ones((4, 3), dtype=complex))