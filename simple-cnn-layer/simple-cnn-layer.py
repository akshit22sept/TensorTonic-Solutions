import numpy as np

def conv2d(x: list, W: list, b: list) -> np.ndarray:
    """
    Returns the convolved batch as a floating-point NumPy array.
    """
    x = np.array(x, dtype=np.float64)
    W = np.array(W, dtype=np.float64)
    b = np.array(b, dtype=np.float64)

    N, C_in, H, W_in = x.shape
    C_out, _, kH, kW = W.shape

    H_out = H - kH + 1
    W_out = W_in - kW + 1
    out = np.zeros((N, C_out, H_out, W_out), dtype=np.float64)

    for n in range(N):
        for c_out in range(C_out):
            for i in range(H_out):
                for j in range(W_out):
                    patch = x[n, :, i:i+kH, j:j+kW]
                    out[n, c_out, i, j] = np.sum(patch * W[c_out]) + b[c_out]

    return out