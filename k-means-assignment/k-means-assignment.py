def k_means_assignment(points: list, centroids: list) -> list:
    """
    Returns the nearest-centroid index for every point.
    """
    assignments = []
    for point in points:
        best_idx = 0
        best_dist = float("inf")
        for idx, centroid in enumerate(centroids):
            dist = sum((p - c) ** 2 for p, c in zip(point, centroid))
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        assignments.append(best_idx)

    return assignments