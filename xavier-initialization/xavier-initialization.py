import numpy as np

def xavier_initialization(W: list, fan_in: int, fan_out: int) -> list:
    """
    Scales raw uniform [0, 1] weights to the Xavier uniform range [-L, L].
    """
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    scaled = np.asarray(W, dtype=float) * (2.0 * limit) - limit
    return scaled.tolist()