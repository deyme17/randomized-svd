import numpy as np
import pytest

from src.svd.base_svd import BaseSVD, ModelNotFittedException
from src.svd import RandomizedSVD, DeterministicSVD
from src.utils import np_matmul, gemm
from helpers import make_low_rank

FACTORIES = {
    "deterministic": lambda rank, matmul=None: DeterministicSVD(rank=rank, matmul=matmul),
    "randomized": lambda rank, matmul=None: RandomizedSVD(rank=rank, seed=0, matmul=matmul),
}


@pytest.fixture(params=list(FACTORIES))
def make_model(request):
    return FACTORIES[request.param]


def test_is_base_svd_subclass(make_model):
    assert isinstance(make_model(5), BaseSVD)


def test_attributes_none_before_fit(make_model):
    model = make_model(5)
    assert model.U is None and model.S is None and model.V_T is None


def test_reconstruct_before_fit_raises(make_model):
    with pytest.raises(ModelNotFittedException):
        make_model(5).reconstruct()


def test_reconstruction_error_before_fit_raises(make_model):
    # BaseSVD.reconstruction_error raises RuntimeError when `_X` is missing.
    with pytest.raises(RuntimeError):
        make_model(5).reconstruction_error()


def test_fit_returns_self(make_model):
    model = make_model(5)
    assert model.fit(make_low_rank(40, 30, 5)) is model


def test_fit_sets_state(make_model):
    X = make_low_rank(40, 30, 5)
    model = make_model(5).fit(X)
    assert model.rank == 5
    assert model._X is not None and model._X.shape == X.shape
    assert all(a is not None for a in (model.U, model.S, model.V_T))


def test_reconstruct_shape_matches_input(make_model):
    X = make_low_rank(40, 30, 5)
    assert make_model(5).fit(X).reconstruct().shape == X.shape


def test_reconstruct_identity_on_exact_low_rank(make_model):
    X = make_low_rank(60, 45, 6)
    model = make_model(6).fit(X)
    np.testing.assert_allclose(model.reconstruct(), X, atol=1e-8)
    assert model.reconstruction_error() < 1e-10


def test_reconstruction_error_matches_manual_formula(make_model):
    rng = np.random.default_rng(1)
    X = rng.standard_normal((50, 40))
    model = make_model(8).fit(X)
    expected = np.linalg.norm(X - model.reconstruct()) / np.linalg.norm(X)
    assert model.reconstruction_error() == pytest.approx(expected)


def test_refit_on_new_matrix_replaces_state(make_model):
    model = make_model(4)
    model.fit(make_low_rank(30, 20, 4, seed=1))
    X2 = make_low_rank(25, 35, 4, seed=2)
    model.fit(X2)
    assert model.U.shape == (25, 4) and model.V_T.shape == (4, 35)
    assert model.reconstruction_error() < 1e-10


def test_composed_np_matmul(make_model):
    model = make_model(4, np_matmul)
    model.fit(make_low_rank(30, 20, 4, seed=1))
    assert model.reconstruction_error() < 1e-10


def test_composed_gemm(make_model):
    model = make_model(4, matmul=gemm)
    model.fit(make_low_rank(30, 20, 4, seed=1))
    assert model.reconstruction_error() < 1e-10


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fit_preserves_dtype(make_model, dtype):
    X = make_low_rank(40, 30, 5).astype(dtype)
    model = make_model(5).fit(X)
    assert model._X.dtype == dtype
    assert model.U.dtype == dtype
    assert model.S.dtype == dtype
    assert model.V_T.dtype == dtype
    reconstructed = model.reconstruct()
    assert reconstructed.dtype == dtype