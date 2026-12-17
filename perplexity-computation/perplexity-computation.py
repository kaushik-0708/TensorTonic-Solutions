import math

def perplexity(prob_distributions: list, actual_tokens: list) -> float:
    """
    Returns the sequence perplexity.
    """
    n = len(actual_tokens)
    cross_entropy = -sum(
        math.log(dist[token])
        for dist, token in zip(prob_distributions, actual_tokens)
    ) / n
    return math.exp(cross_entropy)