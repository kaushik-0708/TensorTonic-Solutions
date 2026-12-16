def histogram_equalize(image: list) -> list:
    """
    Returns the histogram-equalized grayscale image.
    """
    hist = [0] * 256
    total_pixels = 0
    for row in image:
        total_pixels += len(row)
        for val in row:
            hist[val] += 1

    cdf = [0] * 256
    running = 0
    cdf_min = 0
    for i in range(256):
        running += hist[i]
        cdf[i] = running
        if cdf_min == 0 and running > 0:
            cdf_min = running

    denom = total_pixels - cdf_min
    if denom == 0:
        return [[0] * len(row) for row in image]

    lut = [
        round(((cdf[v] - cdf_min) / denom) * 255) if hist[v] > 0 else 0
        for v in range(256)
    ]

    return [[lut[val] for val in row] for row in image]