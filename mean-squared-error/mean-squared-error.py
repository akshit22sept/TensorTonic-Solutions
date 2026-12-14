import numpy as np

def mean_squared_error(y_pred: list, y_true: list) -> float:
    """
    Returns the error as a float.
    """
    return ((np.array(y_true)-y_pred)**2).mean()
    pass