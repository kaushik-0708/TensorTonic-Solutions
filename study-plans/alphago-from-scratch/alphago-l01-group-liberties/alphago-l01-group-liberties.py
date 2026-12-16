import numpy as np

def go_group_liberties(board: list, row: int, col: int) -> tuple:
    """
    Returns: a tuple of two sorted coordinate lists: group and liberties.
    """
    grid = np.array(board, dtype=int)
    n_rows, n_cols = grid.shape
    color = grid[row, col]

    group = {(row, col)}
    liberties = set()
    stack = [(row, col)]

    while stack:
        r, c = stack.pop()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < n_rows and 0 <= nc < n_cols:
                val = grid[nr, nc]
                if val == color and (nr, nc) not in group:
                    group.add((nr, nc))
                    stack.append((nr, nc))
                elif val == 0:
                    liberties.add((nr, nc))

    sorted_group = [[r, c] for r, c in sorted(group)]
    sorted_liberties = [[r, c] for r, c in sorted(liberties)]
    return sorted_group, sorted_liberties