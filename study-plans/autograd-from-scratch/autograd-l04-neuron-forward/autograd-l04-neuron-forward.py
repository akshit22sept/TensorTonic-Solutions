import torch

def neuron_forward(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor) -> tuple:
    """
    Returns a tuple of scalar tensors: preactivation and tanh output.
    """
    p=torch.matmul(inputs,weights)+bias
    return p,torch.tanh(p)
    pass
