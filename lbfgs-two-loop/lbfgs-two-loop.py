import numpy as np

def lbfgs_direction(grad: list, s_list: list, y_list: list) -> list:
    """
    Returns the L-BFGS descent direction from the stored history.
    """
    q = np.array(grad, dtype=float)
    s_arr = np.array(s_list, dtype=float)
    y_arr = np.array(y_list, dtype=float)

    m = len(s_arr)
    if m == 0:
        return (-q).tolist()

    rhos = np.zeros(m, dtype=float)
    alphas = np.zeros(m, dtype=float)

    # Backward pass: newest to oldest
    for i in range(m - 1, -1, -1):
        rhos[i] = 1.0 / np.dot(y_arr[i], s_arr[i])
        alphas[i] = rhos[i] * np.dot(s_arr[i], q)
        q -= alphas[i] * y_arr[i]

    # Initial inverse-Hessian scaling from the newest history pair
    gamma = np.dot(s_arr[-1], y_arr[-1]) / np.dot(y_arr[-1], y_arr[-1])
    r = gamma * q

    # Forward pass: oldest to newest
    for i in range(m):
        beta = rhos[i] * np.dot(y_arr[i], r)
        r += s_arr[i] * (alphas[i] - beta)

    return (-r).tolist()