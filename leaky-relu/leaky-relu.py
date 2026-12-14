import numpy as np

def leaky_relu(x: list | float, alpha: float = 0.01) -> np.ndarray:
    """
    Returns elementwise Leaky ReLU values as a NumPy array matching the input shape.
    """
    a=[]
    for i in x:
        if i<0:
            a.append(i*alpha)
        else:
            a.append(i)
    return a
    pass