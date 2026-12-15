import torch

def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Returns the scaled dot-product attention output.
    """
    S = torch.matmul(Q,K.mT)
    d = K[0].shape[1]
    S/=d**(1/2)
    Z = torch.softmax(S,dim=-1)
    O = torch.matmul(Z,V)
    return O
    