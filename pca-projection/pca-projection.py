import numpy as np

def pca_projection(X: list, k: int) -> list:
    """
    Returns the centered data projected onto the top components.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    X_centered = X_arr - np.mean(X_arr, axis=0)

    cov = (X_centered.T @ X_centered) / (X_arr.shape[0] - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)

    top_k_indices = np.argsort(eigenvalues)[::-1][:k]
    W = eigenvectors[:, top_k_indices]

    projected = X_centered @ W
    return projected.tolist()