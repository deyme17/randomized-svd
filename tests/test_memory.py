import numpy as np
import pytest

from src.utils.memory import ensure_contiguous


def _mat(order, shape=(6, 4), dtype=np.float64):
    return np.array(np.arange(np.prod(shape)).reshape(shape), dtype=dtype, order=order)


# layout conversion

def test_f_input_to_c():
    A = _mat("F")
    out = ensure_contiguous(A, order="C")
    assert out.flags.c_contiguous
    np.testing.assert_array_equal(out, A)


def test_c_input_to_f():
    A = _mat("C")
    out = ensure_contiguous(A, order="F")
    assert out.flags.f_contiguous
    np.testing.assert_array_equal(out, A)


def test_default_order_is_c():
    assert ensure_contiguous(_mat("F")).flags.c_contiguous


def test_non_contiguous_slice_becomes_contiguous():
    base = np.arange(100.0).reshape(10, 10)
    view = base[::2, ::3]
    assert not view.flags.c_contiguous and not view.flags.f_contiguous
    for order, flag in (("C", "c_contiguous"), ("F", "f_contiguous")):
        out = ensure_contiguous(view, order=order)
        assert getattr(out.flags, flag)
        np.testing.assert_array_equal(out, view)


def test_transposed_view_to_c():
    A = _mat("C")
    out = ensure_contiguous(A.T, order="C")  # A.T is F-contiguous
    assert out.flags.c_contiguous
    np.testing.assert_array_equal(out, A.T)


# no unnecessary copies

@pytest.mark.parametrize("order", ["C", "F"])
def test_no_copy_when_already_in_requested_layout(order):
    A = _mat(order)
    out = ensure_contiguous(A, order=order)
    assert np.shares_memory(out, A)


@pytest.mark.parametrize("order", ["C", "F"])
def test_copy_is_made_when_layout_differs(order):
    other = "F" if order == "C" else "C"
    A = _mat(other)
    out = ensure_contiguous(A, order=order)
    assert not np.shares_memory(out, A)


@pytest.mark.parametrize("order", ["C", "F"])
def test_one_dimensional_array_needs_no_copy(order):
    a = np.arange(10.0)
    assert np.shares_memory(ensure_contiguous(a, order=order), a)


# hygiene

def test_input_layout_and_values_not_mutated():
    A = _mat("C")
    A_copy = A.copy()
    ensure_contiguous(A, order="F")
    assert A.flags.c_contiguous
    np.testing.assert_array_equal(A, A_copy)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32])
def test_dtype_preserved(dtype):
    out = ensure_contiguous(_mat("F", dtype=dtype), order="C")
    assert out.dtype == dtype


def test_shape_preserved():
    out = ensure_contiguous(_mat("F", shape=(7, 3)), order="C")
    assert out.shape == (7, 3)


@pytest.mark.parametrize("bad_order", ["X", "K", "A", ""])
def test_invalid_order_raises(bad_order):
    with pytest.raises(ValueError):
        ensure_contiguous(_mat("C"), order=bad_order)
