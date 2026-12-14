import numpy as np

def tanh(x: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """
    x=np.exp(np.array(x))
    return (x-1/x)/(x+1/x)
    pass