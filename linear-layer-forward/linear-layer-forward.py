import numpy as np

def linear_layer_forward(X: list, W: list, b: list) -> list:
    """
    Returns the affine transformation for every input row.
    """
    X_arr = np.asarray(X, dtype=float)
    W_arr = np.asarray(W, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    return (X_arr @ W_arr + b_arr).tolist()