import numpy as np

def ridge_regression(X: list, y: list, lam: float) -> list:
    """
    Returns the ridge-regression weight vector.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)

    X_T = X_arr.T
    d = X_arr.shape[1]
    reg_matrix = X_T @ X_arr + lam * np.eye(d, dtype=np.float64)
    w = np.linalg.inv(reg_matrix) @ (X_T @ y_arr)
    return w.tolist()