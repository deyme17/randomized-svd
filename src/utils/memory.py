import numpy as np

def ensure_contiguous(A: np.ndarray, order: str = "C") -> np.ndarray:
    """Return `A` in the requested memory layout, copying only if necessary."""
    if order not in ("C", "F"):
        raise ValueError(f"order must be 'C' or 'F', got {order!r}.")
    return np.require(A, requirements=[order])