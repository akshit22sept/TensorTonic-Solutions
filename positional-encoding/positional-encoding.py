import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    a=[]
    for j in range(seq_len):
        b=[]
        for i in range(d_model):
            b.append(np.sin(j/base**(i/d_model)) if i%2==0 else np.cos(j/base**((i-1)/d_model)))
        a.append(b)
    return np.array(a)
    pass