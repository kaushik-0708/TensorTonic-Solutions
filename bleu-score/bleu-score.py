import math
from collections import Counter

def bleu_score(candidate: list, reference: list, max_n: int) -> float:
    """
    Returns the unsmoothed BLEU score.
    """
    c = len(candidate)
    r = len(reference)
    if c == 0 or r == 0 or c < max_n or r < max_n:
        return 0.0

    log_precision_sum = 0.0
    for n in range(1, max_n + 1):
        cand_counts = Counter(tuple(candidate[i : i + n]) for i in range(c - n + 1))
        ref_counts = Counter(tuple(reference[i : i + n]) for i in range(r - n + 1))

        clipped = sum(min(count, ref_counts[ng]) for ng, count in cand_counts.items())
        if clipped == 0:
            return 0.0

        total = c - n + 1
        log_precision_sum += math.log(clipped / total)

    bp = 1.0 if c >= r else math.exp(1.0 - r / c)
    return float(bp * math.exp(log_precision_sum / max_n))