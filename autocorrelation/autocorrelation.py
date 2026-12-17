from itertools import islice
from operator import mul

def autocorrelation(series: list, max_lag: int) -> list:
    """
    Returns normalized autocorrelation from lag zero through max_lag.
    """
    n = len(series)
    if all(x == series[0] for x in series):
        return [1.0] + [0.0] * max_lag

    mean = sum(series) / n
    centered = [x - mean for x in series]
    gamma_0 = sum(x * x for x in centered)

    if gamma_0 == 0.0:
        return [1.0] + [0.0] * max_lag

    result = [1.0]
    for k in range(1, max_lag + 1):
        cov = sum(map(mul, centered, islice(centered, k, None)))
        result.append(cov / gamma_0)

    return result