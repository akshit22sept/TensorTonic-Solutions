import torch

def tanh_forward_backward(x: torch.Tensor, upstream_gradient: torch.Tensor) -> tuple:
    """
    Returns a tuple of scalar tensors: tanh output and input gradient.
    """

    return (torch.tanh(x),upstream_gradient*(1-torch.tanh(x)**2))
    pass
