def priority_replay_sample(priorities: list, alpha: float, beta: float) -> list:
    """
    Returns sampling probabilities and normalized importance weights.
    """
    n = len(priorities)
    powered = [p ** alpha for p in priorities]
    total = sum(powered)
    probs = [p / total for p in powered]

    raw_weights = [(n * prob) ** (-beta) for prob in probs]
    max_weight = max(raw_weights)
    weights = [w / max_weight for w in raw_weights]

    return [probs, weights]