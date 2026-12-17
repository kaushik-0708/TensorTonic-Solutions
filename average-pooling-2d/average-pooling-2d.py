def average_pooling_2d(X: list, pool_size: int) -> list:
    """
    Returns non-overlapping average-pooled windows.
    """
    H = len(X)
    W = len(X[0])
    out_h = H // pool_size
    out_w = W // pool_size
    area = float(pool_size * pool_size)

    output = []
    for i in range(out_h):
        r0 = i * pool_size
        window_rows = X[r0 : r0 + pool_size]
        out_row = []
        for j in range(out_w):
            c0 = j * pool_size
            c1 = c0 + pool_size
            window_sum = sum(sum(row[c0:c1]) for row in window_rows)
            out_row.append(window_sum / area)
        output.append(out_row)

    return output