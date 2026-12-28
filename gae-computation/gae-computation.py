def gae(rewards: list, values: list, gamma: float, lam: float) -> list:
    """
    Returns the generalized advantage estimate at every timestep.
    """
    n = len(rewards)
    advantages = [0.0] * n
    decay = float(gamma * lam)
    running_gae = 0.0

    for t in range(n - 1, -1, -1):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        running_gae = delta + decay * running_gae
        advantages[t] = running_gae

    return advantages