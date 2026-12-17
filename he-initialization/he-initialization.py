import math

def he_initialization(W: list, fan_in: int) -> list:
    """
    Returns the weights mapped to the He uniform range.
    """
    limit = math.sqrt(6.0 / fan_in)
    scale = 2.0 * limit
    return [[val * scale - limit for val in row] for row in W]