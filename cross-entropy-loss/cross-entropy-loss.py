import numpy as np

def cross_entropy_loss(y_true: list[int], y_pred: list[list[float]]) -> float:
    """
    Returns the mean multiclass cross-entropy loss as a Python float.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    
    row_indices = np.arange(len(y_true_arr))
    correct_probs = y_pred_arr[row_indices, y_true_arr]
    
    return float(-np.mean(np.log(correct_probs)))