import numpy as np

def initialize_mcts_edges(policy_logits: np.ndarray, legal_mask: np.ndarray) -> dict:
    """
    Initializes MCTS edge statistics {N, W, Q, P} aligned with all actions.
    """
    n_actions = len(policy_logits)

    N = np.zeros(n_actions, dtype=np.int64)
    W = np.zeros(n_actions, dtype=np.float64)
    Q = np.zeros(n_actions, dtype=np.float64)
    P = np.zeros(n_actions, dtype=np.float64)

    legal_idx = np.flatnonzero(legal_mask)
    legal_logits = policy_logits[legal_idx].astype(np.float64)

    # Numerically stable softmax over legal actions only
    shifted = legal_logits - np.max(legal_logits)
    exp_logits = np.exp(shifted)
    P[legal_idx] = exp_logits / np.sum(exp_logits)

    return {"N": N, "W": W, "Q": Q, "P": P}