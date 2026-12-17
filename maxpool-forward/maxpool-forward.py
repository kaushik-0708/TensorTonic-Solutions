def maxpool_forward(X: list, pool_size: int, stride: int) -> list:
    """
    Returns the maximum value from every pooling window.
    """
    H = len(X)
    W = len(X[0])
    out_h = (H - pool_size) // stride + 1
    out_w = (W - pool_size) // stride + 1

    output = []
    for i in range(out_h):
        r0 = i * stride
        window_rows = X[r0 : r0 + pool_size]
        out_row = []
        for j in range(out_w):
            c0 = j * stride
            c1 = c0 + pool_size
            out_row.append(max(max(row[c0:c1]) for row in window_rows))
        output.append(out_row)

    return output