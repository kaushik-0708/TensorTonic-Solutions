def rating_normalization(matrix: list) -> list:
    """
    Returns the mean-centered user-item matrix.
    """
    normalized = []
    for row in matrix:
        rated_sum = 0.0
        rated_count = 0
        for val in row:
            if val != 0:
                rated_sum += val
                rated_count += 1

        if rated_count == 0:
            normalized.append([0.0] * len(row))
        else:
            mean = rated_sum / rated_count
            normalized.append([val - mean if val != 0 else 0.0 for val in row])

    return normalized