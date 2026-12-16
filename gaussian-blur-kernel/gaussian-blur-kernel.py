import numpy as np

def gaussian_kernel(size: int, sigma: float) -> list[list[float]]:
    """
    Returns a normalized 2D Gaussian blur kernel as a 2D list of floats.
    """
    center = size // 2
    ax = np.arange(size, dtype=float) - center
    xx, yy = np.meshgrid(ax, ax)
    
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    normalized = kernel / np.sum(kernel)
    return normalized.tolist()