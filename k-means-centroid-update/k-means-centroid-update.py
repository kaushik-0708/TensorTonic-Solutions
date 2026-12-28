def k_means_centroid_update(points: list, assignments: list, k: int) -> list:
    """
    Returns one updated centroid for each cluster.
    """
    if not points:
        return [[] for _ in range(k)]

    dim = len(points[0])
    sums = [[0.0] * dim for _ in range(k)]
    counts = [0] * k

    for point, cluster in zip(points, assignments):
        counts[cluster] += 1
        cluster_sum = sums[cluster]
        for d, val in enumerate(point):
            cluster_sum[d] += val

    return [
        [s / count for s in cluster_sum] if count > 0 else cluster_sum
        for cluster_sum, count in zip(sums, counts)
    ]