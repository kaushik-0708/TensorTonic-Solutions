import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    T_arr = np.asarray(T, dtype=float)
    pts = np.asarray(points, dtype=float)
    
    # Extract the 3x3 linear transform R and 3D translation t
    R = T_arr[:3, :3]
    t = T_arr[:3, 3]
    
    # Compute p' = R @ p + t (using row vectors: p @ R.T + t)
    return pts @ R.T + t