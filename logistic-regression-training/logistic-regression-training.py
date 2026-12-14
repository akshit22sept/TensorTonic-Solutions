import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    z = np.asarray(z, dtype=float)
    return np.where(
        z >= 0,
        1.0 / (1.0 + np.exp(-z)),
        np.exp(z) / (1.0 + np.exp(z)),
    )

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    w=np.zeros(len(X[0]))
    b=0
    for i in range(steps):
        p = _sigmoid(X@w + b)
        L = (p-y)
        w -= lr*(X * L[:, None]).mean(axis=0)
        b -= lr*L.mean()
    return (w,b)
    pass