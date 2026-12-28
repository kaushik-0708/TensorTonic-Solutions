from collections import Counter

def random_forest_vote(predictions: list) -> list:
    """
    Returns the majority-vote label for every sample.
    """
    return [
        min(counts, key=lambda label: (-counts[label], label))
        for counts in (Counter(votes) for votes in zip(*predictions))
    ]