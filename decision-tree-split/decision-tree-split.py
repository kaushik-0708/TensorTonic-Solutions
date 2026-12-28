from collections import Counter
from operator import itemgetter

def decision_tree_split(X: list, y: list) -> list:
    """
    Returns [feature_index, threshold] maximizing Gini information gain.
    """
    n = len(X)
    n_features = len(X[0])
    total_counts = Counter(y)
    total_sq = sum(c * c for c in total_counts.values())

    best_num = -1
    best_den = 1
    best_feature = 0
    best_threshold = 0.0

    for f in range(n_features):
        pairs = sorted(((row[f], label) for row, label in zip(X, y)), key=itemgetter(0))
        left_counts = {}
        right_counts = dict(total_counts)
        left_sq = 0
        right_sq = total_sq

        for i in range(n - 1):
            val, label = pairs[i]

            lc = left_counts.get(label, 0)
            left_sq += 2 * lc + 1
            left_counts[label] = lc + 1

            rc = right_counts[label]
            right_sq -= 2 * rc - 1
            right_counts[label] = rc - 1

            next_val = pairs[i + 1][0]
            if val != next_val:
                n_left = i + 1
                n_right = n - n_left
                num = left_sq * n_right + right_sq * n_left
                den = n_left * n_right

                if num * best_den > best_num * den:
                    best_num = num
                    best_den = den
                    best_feature = f
                    best_threshold = (val + next_val) / 2.0

    return [best_feature, best_threshold]