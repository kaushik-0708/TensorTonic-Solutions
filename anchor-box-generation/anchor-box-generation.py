import math

def generate_anchors(
    feature_size: int,
    image_size: float,
    scales: list[float],
    aspect_ratios: list[float]
) -> list[list[float]]:
    """
    Returns a list of [x1, y1, x2, y2] anchor boxes.
    """
    stride = image_size / feature_size
    
    # Precompute half-widths and half-heights for all (scale, aspect_ratio) pairs
    half_dims = []
    for s in scales:
        for r in aspect_ratios:
            sqrt_r = math.sqrt(r)
            half_w = (s * sqrt_r) / 2.0
            half_h = (s / sqrt_r) / 2.0
            half_dims.append((half_w, half_h))
            
    anchors = []
    # Iterate in row-major order: i (row/y) then j (col/x)
    for i in range(feature_size):
        cy = (i + 0.5) * stride
        for j in range(feature_size):
            cx = (j + 0.5) * stride
            for half_w, half_h in half_dims:
                anchors.append([
                    cx - half_w,
                    cy - half_h,
                    cx + half_w,
                    cy + half_h
                ])
                
    return anchors