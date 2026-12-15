import torch

def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Returns the scaled dot-product attention output.
    """
    return torch.matmul(torch.softmax(torch.matmul(Q,K.mT)/K[0].shape[1]**(1/2),dim=-1),V)
    