import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    a,b= len(A),len(A[0])
    B = np.empty((b,a))
    for i in range(a):
        for j in range(b):
            B[j][i] = A[i][j]
    return B
    pass
