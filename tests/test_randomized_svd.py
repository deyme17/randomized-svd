import numpy as np
import pytest

from src.svd import RandomizedSVD, DeterministicSVD
from src.utils import np_matmul, gemm
from helpers import (
    assert_orthonormal_columns,
    make_decaying,
    make_low_rank,
    optimal_relative_error,
)


# shapes / basic structure

@pytest.mark.parametrize("shape", [(80, 50), (50, 80), (60, 60)], ids=["tall", "wide", "square"])
def test_output_shapes_are_truncated_to_rank(shape):
    m, n = shape
    k = 7
    model = RandomizedSVD(rank=k, oversampling=10, seed=0).fit(
        np.random.default_rng(0).standard_normal((m, n))
    )
    assert model.U.shape == (m, k)
    assert model.S.shape == (k,)
    assert model.V_T.shape == (k, n)


def test_hyperparameters_exposed_as_attributes():
    model = RandomizedSVD(rank=5, oversampling=7, n_power_iterations=3, seed=42)
    assert model.oversampling == 7
    assert model.n_power_iterations == 3
    assert model.seed == 42


def test_factors_orthonormal_and_sorted():
    X = np.random.default_rng(1).standard_normal((70, 50))
    model = RandomizedSVD(rank=12, seed=0).fit(X)
    assert_orthonormal_columns(model.U)
    assert_orthonormal_columns(model.V_T.T)
    assert np.all(model.S >= 0)
    assert np.all(np.diff(model.S) <= 1e-12)


# accuracy

def test_exact_low_rank_recovered():
    X = make_low_rank(120, 80, 8)
    model = RandomizedSVD(rank=8, oversampling=10, n_power_iterations=2, seed=0).fit(X)
    assert model.reconstruction_error() < 1e-10


def test_matches_deterministic_on_exact_low_rank():
    X = make_low_rank(100, 70, 10, seed=3)
    det = DeterministicSVD(rank=10).fit(X)
    rnd = RandomizedSVD(rank=10, oversampling=10, n_power_iterations=2, seed=0).fit(X)
    np.testing.assert_allclose(rnd.S, det.S, rtol=1e-8)
    assert rnd.reconstruction_error() == pytest.approx(det.reconstruction_error(), abs=1e-10)


@pytest.mark.parametrize("seed", range(5))
def test_never_beats_eckart_young_bound(seed):
    X, _ = make_decaying(100, 60, decay=0.5, seed=seed)
    k = 10
    err = RandomizedSVD(rank=k, oversampling=5, n_power_iterations=1, seed=seed).fit(X).reconstruction_error()
    assert err >= optimal_relative_error(X, k) - 1e-10


def test_power_iterations_improve_accuracy_on_slow_decay():
    X, _ = make_decaying(200, 120, decay=0.5)
    k = 10

    def mean_err(q):
        return np.mean([
            RandomizedSVD(rank=k, oversampling=5, n_power_iterations=q, seed=s).fit(X).reconstruction_error()
            for s in range(8)
        ])

    e0, e1, e2, e3 = (mean_err(q) for q in range(4))
    margin = 1e-4
    assert e1 < e0 - margin
    assert e2 < e1 - margin
    assert e3 < e2 - margin


def test_with_power_iterations_close_to_optimal():
    X, _ = make_decaying(200, 120, decay=0.5)
    k = 10
    err = RandomizedSVD(rank=k, oversampling=10, n_power_iterations=3, seed=0).fit(X).reconstruction_error()
    assert err <= 1.01 * optimal_relative_error(X, k)


def test_larger_oversampling_does_not_hurt_on_average():
    X, _ = make_decaying(150, 100, decay=0.5)
    k = 10

    def mean_err(p):
        return np.mean([
            RandomizedSVD(rank=k, oversampling=p, n_power_iterations=0, seed=s).fit(X).reconstruction_error()
            for s in range(8)
        ])

    assert mean_err(20) <= mean_err(2) + 1e-12


# randomness / reproducibility

def test_same_seed_is_reproducible():
    X = np.random.default_rng(0).standard_normal((60, 40))
    a = RandomizedSVD(rank=8, seed=123).fit(X)
    b = RandomizedSVD(rank=8, seed=123).fit(X)
    np.testing.assert_array_equal(a.S, b.S)
    np.testing.assert_array_equal(a.reconstruct(), b.reconstruct())


def test_different_seeds_give_different_sketches():
    X = np.random.default_rng(0).standard_normal((60, 40))  # no low-rank structure -> sketch matters
    a = RandomizedSVD(rank=8, oversampling=2, n_power_iterations=0, seed=1).fit(X)
    b = RandomizedSVD(rank=8, oversampling=2, n_power_iterations=0, seed=2).fit(X)
    assert not np.allclose(a.reconstruct(), b.reconstruct())


def test_seed_none_works():
    X = make_low_rank(40, 30, 4)
    assert RandomizedSVD(rank=4, seed=None).fit(X).reconstruction_error() < 1e-10


# composed small-SVD solver

def test_custom_svd_solver_is_called_once_with_sketch_sized_matrix():
    calls = []

    def solver(b):
        calls.append(b.shape)
        return np.linalg.svd(b, full_matrices=False)

    m, n, k, p = 80, 50, 6, 4
    X = make_low_rank(m, n, k)
    model = RandomizedSVD(rank=k, oversampling=p, n_power_iterations=2, seed=0, svd_solver=solver).fit(X)
    assert calls == [(k + p, n)]  # B = Q.T @ X has shape (rank + oversampling, n)
    assert model.reconstruction_error() < 1e-10


def test_custom_svd_solver_output_is_used():
    """A solver returning scaled singular values must propagate into the fitted S."""
    def doubled(b):
        U, S, Vt = np.linalg.svd(b, full_matrices=False)
        return U, 2 * S, Vt

    X = make_low_rank(60, 40, 5)
    base = RandomizedSVD(rank=5, seed=0).fit(X)
    scaled = RandomizedSVD(rank=5, seed=0, svd_solver=doubled).fit(X)
    np.testing.assert_allclose(scaled.S, 2 * base.S, rtol=1e-10)


# edge cases / validation / hygiene

def test_sketch_size_clipped_to_matrix_dimensions():
    """rank + oversampling > min(m, n) must not crash; sketch is capped at min(m, n)."""
    calls = []

    def solver(b):
        calls.append(b.shape)
        return np.linalg.svd(b, full_matrices=False)

    X = np.random.default_rng(0).standard_normal((30, 20))
    model = RandomizedSVD(rank=15, oversampling=50, seed=0, svd_solver=solver).fit(X)
    assert calls[0][0] <= 20
    assert model.U.shape == (30, 15) and model.V_T.shape == (15, 20)


def test_full_rank_request_is_near_exact():
    X = np.random.default_rng(0).standard_normal((30, 20))
    assert RandomizedSVD(rank=20, oversampling=10, seed=0).fit(X).reconstruction_error() < 1e-10


@pytest.mark.parametrize("kwargs", [
    {"rank": 0},
    {"rank": -1},
    {"rank": 5, "oversampling": -1},
    {"rank": 5, "n_power_iterations": -1},
])
def test_invalid_parameters_raise(kwargs):
    X = np.random.default_rng(0).standard_normal((40, 30))
    with pytest.raises(ValueError):
        RandomizedSVD(**kwargs).fit(X)  # may be rejected in __init__ or fit


def test_rank_larger_than_min_dim_raises():
    X = np.random.default_rng(0).standard_normal((40, 30))
    with pytest.raises(ValueError):
        RandomizedSVD(rank=31).fit(X)


@pytest.mark.parametrize("bad_shape", [(10,), (3, 4, 5)])
def test_non_2d_input_raises(bad_shape):
    with pytest.raises(ValueError):
        RandomizedSVD(rank=2).fit(np.ones(bad_shape))


def test_does_not_mutate_input():
    X = np.random.default_rng(6).standard_normal((40, 30))
    X_copy = X.copy()
    RandomizedSVD(rank=5, seed=0).fit(X)
    np.testing.assert_array_equal(X, X_copy)


def test_fortran_and_c_order_give_same_result():
    X = np.random.default_rng(7).standard_normal((50, 40))
    c = RandomizedSVD(rank=8, seed=5).fit(np.ascontiguousarray(X))
    f = RandomizedSVD(rank=8, seed=5).fit(np.asfortranarray(X))
    np.testing.assert_allclose(c.S, f.S, rtol=1e-8)
    np.testing.assert_allclose(c.reconstruct(), f.reconstruct(), atol=1e-8)


# composed QR solver

def _counting_qr(calls):
    def solver(A):
        calls.append(A.shape)
        return np.linalg.qr(A, mode="reduced")
    return solver


@pytest.mark.parametrize("q", [0, 1, 3])
def test_custom_qr_solver_call_count_and_shapes(q):
    """1 QR for the initial sketch + 2 per power iteration: (n, l) for X.T @ Q, then (m, l) for X @ Q_Z."""
    m, n, k, p = 80, 50, 6, 4
    l = k + p
    calls = []
    RandomizedSVD(rank=k, oversampling=p, n_power_iterations=q, seed=0, qr_solver=_counting_qr(calls)).fit(
        make_low_rank(m, n, k)
    )
    assert calls == [(m, l)] + [(n, l), (m, l)] * q


def test_custom_qr_solver_output_is_used():
    """Plugging in numpy's QR instead of SciPy's must give an equally accurate approximation."""
    X = make_low_rank(70, 50, 6)
    model = RandomizedSVD(rank=6, oversampling=4, n_power_iterations=1, seed=0,
                          qr_solver=lambda A: np.linalg.qr(A, mode="reduced")).fit(X)
    assert model.reconstruction_error() < 1e-10
    assert_orthonormal_columns(model.U)


def test_default_and_custom_qr_agree_on_same_seed():
    X, _ = make_decaying(90, 60, decay=0.5)
    kw = dict(rank=8, oversampling=6, n_power_iterations=2, seed=3)
    a = RandomizedSVD(**kw).fit(X)
    b = RandomizedSVD(**kw, qr_solver=lambda A: np.linalg.qr(A, mode="reduced")).fit(X)
    np.testing.assert_allclose(a.S, b.S, rtol=1e-8)


# composed matmul

@pytest.mark.parametrize("matmul", [np_matmul, gemm], ids=["numpy", "blas"])
def test_custom_matmul_solver_gives_accurate_result(matmul):
    X = make_low_rank(80, 50, 6)
    model = RandomizedSVD(
        rank=6,
        oversampling=4,
        n_power_iterations=2,
        seed=0,
        matmul=matmul,
    ).fit(X)

    assert model.reconstruction_error() < 1e-10
    assert_orthonormal_columns(model.U)
    assert_orthonormal_columns(model.V_T.T)


@pytest.mark.parametrize("matmul", [np_matmul, gemm], ids=["numpy", "blas"])
def test_matmul_transpose_flag(matmul):
    A = np.random.default_rng(0).standard_normal((30, 20))
    B = np.random.default_rng(1).standard_normal((30, 10))

    actual = matmul(A, B, trans_a=True)
    expected = A.T @ B

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("matmul", [np_matmul, gemm], ids=["numpy", "blas"])
def test_matmul_without_transpose_flag(matmul):
    A = np.random.default_rng(0).standard_normal((30, 20))
    B = np.random.default_rng(1).standard_normal((20, 10))

    actual = matmul(A, B)
    expected = A @ B

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)



def test_custom_matmul_call_count_and_shapes():
    calls = []

    def solver(a, b, trans_a=False):
        calls.append((a.shape, b.shape, trans_a))
        return np_matmul(a, b, trans_a)

    m, n, k, p, q = 80, 50, 6, 4, 2
    l = k + p

    X = make_low_rank(m, n, k)

    RandomizedSVD(
        rank=k,
        oversampling=p,
        n_power_iterations=q,
        seed=0,
        matmul=solver,
    ).fit(X)

    expected = [
        ((m, n), (n, l), False),
        *[
            ((m, n), (m, l), True),
            ((m, n), (n, l), False),
        ] * q,
        ((m, l), (m, n), True),
        ((m, l), (l, l), False),
    ]

    assert calls == expected


def test_default_and_custom_matmul_agree():
    X, _ = make_decaying(100, 60, decay=0.5)

    kw = dict(
        rank=10,
        oversampling=8,
        n_power_iterations=2,
        seed=42,
    )

    default = RandomizedSVD(**kw).fit(X)
    numpy = RandomizedSVD(**kw, matmul=np_matmul).fit(X)
    blas = RandomizedSVD(**kw, matmul=gemm).fit(X)

    np.testing.assert_allclose(default.S, numpy.S, rtol=1e-10)
    np.testing.assert_allclose(default.S, blas.S, rtol=1e-10)

    np.testing.assert_allclose(default.reconstruct(), numpy.reconstruct(), atol=1e-10)
    np.testing.assert_allclose(default.reconstruct(), blas.reconstruct(), atol=1e-10)


def test_matmul_solver_is_called_once_per_matrix_product():
    calls = []

    def solver(a, b, trans_a=False):
        calls.append(1)
        return np_matmul(a, b, trans_a)

    q = 3
    RandomizedSVD(
        rank=8,
        oversampling=4,
        n_power_iterations=q,
        seed=0,
        matmul=solver,
    ).fit(np.random.default_rng(0).standard_normal((60, 40)))

    assert len(calls) == 3 + 2 * q
