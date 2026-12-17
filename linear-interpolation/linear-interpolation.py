def linear_interpolation(values: list) -> list:
    """
    Returns a copy with every missing value interpolated.
    """
    result = list(values)
    n = len(result)
    i = 0

    while i < n:
        if result[i] is None:
            left = i - 1
            right = i + 1
            while result[right] is None:
                right += 1

            v_left = result[left]
            diff = result[right] - v_left
            span = right - left

            for j in range(left + 1, right):
                result[j] = v_left + (j - left) * diff / span

            i = right + 1
        else:
            i += 1

    return result