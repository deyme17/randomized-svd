import numpy as np
import pytest

from src.svd import DeterministicSVD
from helpers import (
    assert_orthonormal_columns,
    make_decaying,
    make_low_rank,
    optimal_relative_error,
)


@pytest.mark.parametrize("shape", [(80, 50), (50, 80), (60, 60)], ids=["tall", "wide", "square"])
def test_output_shapes(shape):
    m, n = shape
    k = 7
    model = DeterministicSVD(rank=k).fit(np.random.default_rng(0).standard_normal((m, n)))
    assert model.U.shape == (m, k)
    assert model.S.shape == (k,)
    assert model.V_T.shape == (k, n)


def test_singular_values_match_numpy_top_k():
    X, _ = make_decaying(70, 50, decay=0.7)
    k = 10
    model = DeterministicSVD(rank=k).fit(X)
    np.testing.assert_allclose(model.S, np.linalg.svd(X, compute_uv=False)[:k], rtol=1e-10)


def test_singular_values_sorted_and_nonnegative():
    X = np.random.default_rng(3).standard_normal((60, 40))
    S = DeterministicSVD(rank=15).fit(X).S
    assert np.all(S >= 0)
    assert np.all(np.diff(S) <= 0)


def test_factors_are_orthonormal():
    X = np.random.default_rng(4).standard_normal((60, 40))
    model = DeterministicSVD(rank=12).fit(X)
    assert_orthonormal_columns(model.U)
    assert_orthonormal_columns(model.V_T.T)


def test_error_equals_eckart_young_optimum():
    X, _ = make_decaying(90, 60, decay=0.6)
    for k in (5, 20, 40):
        model = DeterministicSVD(rank=k).fit(X)
        assert model.reconstruction_error() == pytest.approx(optimal_relative_error(X, k), rel=1e-8)


def test_error_non_increasing_in_rank():
    X, _ = make_decaying(80, 60, decay=0.5)
    errors = [DeterministicSVD(rank=k).fit(X).reconstruction_error() for k in (4, 8, 16, 32, 60)]
    assert all(a >= b - 1e-12 for a, b in zip(errors, errors[1:]))
    assert errors[-1] < 1e-10  # full rank -> exact


def test_full_rank_is_exact():
    X = np.random.default_rng(5).standard_normal((30, 20))
    assert DeterministicSVD(rank=20).fit(X).reconstruction_error() < 1e-12


def test_exact_low_rank_recovered():
    X = make_low_rank(70, 50, 5)
    assert DeterministicSVD(rank=5).fit(X).reconstruction_error() < 1e-12


def test_does_not_mutate_input():
    X = np.random.default_rng(6).standard_normal((40, 30))
    X_copy = X.copy()
    DeterministicSVD(rank=5).fit(X)
    np.testing.assert_array_equal(X, X_copy)


def test_fortran_and_c_order_give_same_result():
    X = np.random.default_rng(7).standard_normal((50, 40))
    c = DeterministicSVD(rank=8).fit(np.ascontiguousarray(X))
    f = DeterministicSVD(rank=8).fit(np.asfortranarray(X))
    np.testing.assert_allclose(c.S, f.S, rtol=1e-10)
    np.testing.assert_allclose(c.reconstruct(), f.reconstruct(), atol=1e-10)


@pytest.mark.parametrize("bad_rank", [0, -3, 51])
def test_invalid_rank_raises(bad_rank):
    X = np.random.default_rng(8).standard_normal((60, 50))  # min(m, n) == 50
    with pytest.raises(ValueError):
        DeterministicSVD(rank=bad_rank).fit(X)  # may be rejected in __init__ or fit


@pytest.mark.parametrize("bad_shape", [(10,), (3, 4, 5)])
def test_non_2d_input_raises(bad_shape):
    with pytest.raises(ValueError):
        DeterministicSVD(rank=2).fit(np.ones(bad_shape))


@pytest.mark.parametrize("lapack_driver", ["gesdd", "gesvd"])
def test_lapack_drivers(lapack_driver):
    X = np.random.default_rng(3).standard_normal((60, 40))
    DeterministicSVD(rank=2, lapack_driver=lapack_driver).fit(X)