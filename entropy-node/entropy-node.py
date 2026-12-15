import numpy as np

def entropy_node(y: list[int]) -> float:
    """
    Returns the Shannon entropy as a Python float.
    """
    if len(y) == 0:
        return 0.0
    
    _, counts = np.unique(y, return_counts=True)
    probs = counts / len(y)
    
    # np.unique only returns present classes (counts > 0), avoiding log2(0)
    entropy = -np.sum(probs * np.log2(probs))
    
    # Adding 0.0 avoids returning -0.0 for pure nodes
    return float(entropy + 0.0)