import torch
import numpy as np
def layer_norm(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Returns x normalized over the last dimension, then scaled by gamma and shifted by beta, with the shape and dtype of x.
    """
    m = x.mean(dim=-1, keepdim=True)
    v = x.var(dim=-1, keepdim=True,unbiased=False)
    y = gamma * (x-m) / (v + eps)**(1/2) + beta

    return y
