import math

def sobel_edges(image: list) -> list:
    """
    Returns the zero-padded Sobel gradient magnitude at every pixel.
    """
    rows = len(image)
    cols = len(image[0])

    # Pad the image with a 1-pixel border of zeros on all sides
    padded = [[0.0] * (cols + 2)]
    for row in image:
        padded.append([0.0, *row, 0.0])
    padded.append([0.0] * (cols + 2))

    result = []
    for i in range(rows):
        r0 = padded[i]
        r1 = padded[i + 1]
        r2 = padded[i + 2]
        out_row = []
        for j in range(cols):
            gx = (
                -r0[j] + r0[j + 2]
                - 2.0 * r1[j] + 2.0 * r1[j + 2]
                - r2[j] + r2[j + 2]
            )
            gy = (
                -r0[j] - 2.0 * r0[j + 1] - r0[j + 2]
                + r2[j] + 2.0 * r2[j + 1] + r2[j + 2]
            )
            out_row.append(math.hypot(gx, gy))
        result.append(out_row)

    return result