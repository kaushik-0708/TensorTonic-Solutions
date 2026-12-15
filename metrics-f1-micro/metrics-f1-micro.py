def f1_micro(y_true: list[int], y_pred: list[int]) -> float:
    """
    Returns the micro-averaged F1 score as a Python float.
    Rounding to four decimals is optional.
    """
    tp = sum(actual == predicted for actual, predicted in zip(y_true, y_pred))
    return float(tp / len(y_true))