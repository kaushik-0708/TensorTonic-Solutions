def exponential_moving_average(values: list, alpha: float) -> list:
    """
    Returns the exponential moving average at every position.
    """
    prev = values[0]
    result = [prev]
    decay = 1.0 - alpha

    for i in range(1, len(values)):
        prev = alpha * values[i] + decay * prev
        result.append(prev)

    return result