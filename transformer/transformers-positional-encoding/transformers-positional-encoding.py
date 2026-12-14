import torch
import numpy as np
def positional_encoding(seq_length: int, d_model: int) -> torch.Tensor:
    """
    Returns the sinusoidal position matrix as a tensor with shape (seq_length, d_model) and dtype float32 or float64.
    """
    a=[]
    for j in range(seq_length):
        b=[]
        for i in range(d_model):
            b.append(np.sin(j/10000**(i/d_model)) if i%2==0 else np.cos(j/10000**((i-1)/d_model)))
        a.append(b)
    return torch.tensor(a)
    pass