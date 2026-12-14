import torch

def feed_forward(x: torch.Tensor, W1: torch.Tensor, b1: torch.Tensor,
                 W2: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    """
    Returns the position-wise feed-forward output with the shape and dtype of x.
    """
    y1 = torch.matmul(x,W1)+b1
    z1 = torch.maximum(y1,torch.tensor(0))
    y2 = torch.matmul(z1,W2)+b2
    #z2 = torch.maximum(y2,0)

    return y2
    pass
