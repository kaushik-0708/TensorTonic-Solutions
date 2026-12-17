import math
from collections import defaultdict

def gaussian_naive_bayes(X_train: list, y_train: list, X_test: list) -> list:
    """
    Returns a predicted class label for every test sample.
    """
    n_samples = len(X_train)
    n_features = len(X_train[0])
    eps = 1e-9
    two_pi = 2.0 * math.pi

    # Group training samples by class label
    class_rows = defaultdict(list)
    for row, label in zip(X_train, y_train):
        class_rows[label].append(row)

    # Precompute log prior + Gaussian normalization constants, means, and 2 * variance per class
    class_stats = []
    for label in sorted(class_rows):
        rows = class_rows[label]
        n_c = len(rows)
        log_prior = math.log(n_c / n_samples)

        means = [sum(row[j] for row in rows) / n_c for j in range(n_features)]
        variances = [
            sum((row[j] - means[j]) ** 2 for row in rows) / n_c + eps
            for j in range(n_features)
        ]

        base_score = log_prior - 0.5 * sum(math.log(two_pi * v) for v in variances)
        two_vars = [2.0 * v for v in variances]
        class_stats.append((int(label), base_score, means, two_vars))

    # Assign each test sample to the class with the highest log posterior
    predictions = []
    for x in X_test:
        best_label = None
        best_score = -math.inf
        for label, base_score, means, two_vars in class_stats:
            score = base_score - sum(
                ((xj - mu) ** 2) / two_v
                for xj, mu, two_v in zip(x, means, two_vars)
            )
            if score > best_score:
                best_score = score
                best_label = label
        predictions.append(best_label)

    return predictions