def edit_distance(s1: str, s2: str) -> int:
    """
    Returns the minimum number of edits between the strings.
    """
    if s1 == s2:
        return 0
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    if not s2:
        return len(s1)

    n = len(s2)
    prev = list(range(n + 1))
    curr = [0] * (n + 1)

    for i, c1 in enumerate(s1, 1):
        curr[0] = i
        left = i
        diag = i - 1
        for j, c2 in enumerate(s2, 1):
            up = prev[j]
            if c1 == c2:
                val = diag
            else:
                val = diag
                if up < val:
                    val = up
                if left < val:
                    val = left
                val += 1
            curr[j] = val
            left = val
            diag = up
        prev, curr = curr, prev

    return prev[n]