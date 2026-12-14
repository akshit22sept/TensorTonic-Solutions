import torch

def dense_layer_forward(inputs: torch.Tensor, weight_matrix: torch.Tensor, biases: torch.Tensor, nonlinear: bool) -> torch.Tensor:
    """
    Returns an output vector in neuron order, preserving input dtype and device.
    """
    outputs = torch.matmul(weight_matrix,inputs)+biases
    if nonlinear:
        outputs = torch.tanh(outputs)

    return outputs
    '''
    outputs = []
    if len(biases) == 0:
        return torch.tensor([])
    for i in range(len(biases)):
        o = sum(inputs*weight_matrix[i])+biases[i]
        if nonlinear==True:
            o=torch.tanh(o)
        outputs.append(torch.tensor(o))
    return torch.stack(outputs,dim = 0)
    pass'''
