import numpy as np
import random
def dropout(
    x: list,
    p: float = 0.5,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (output, dropout_pattern) as NumPy arrays matching the shape of x.
    """
    x=np.array(x)*1/(1-p)
    y=np.full(x.shape,1/(1-p))
    mask = rng.random(x.shape) < (1.0 - p)
    return x*mask,y*mask
    pass