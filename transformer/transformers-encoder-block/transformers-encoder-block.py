import torch

def layer_norm(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Returns x normalized over the last dimension, then scaled by gamma and shifted by beta, with the shape and dtype of x.
    """
    mean = x.mean(dim=-1, keepdim=True)
    variance = x.var(dim=-1, keepdim=True,unbiased=False)    
    y = gamma * (x-mean) / (variance + eps)**(1/2) + beta

    return y
    pass

def multi_head_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                         W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor,
                         W_o: torch.Tensor, num_heads: int) -> torch.Tensor:
    """
    Returns the multi-head attention output with shape (batch, query_length, d_model) and the dtype of Q.
    """
    Qe = torch.matmul(Q,W_q)
    Ke = torch.matmul(K,W_k)
    Ve = torch.matmul(V,W_v)
    d = K.shape[-1]//num_heads
    heads=[]
    for i in range(num_heads):
        start = i*d
        end = start + d
        q = Qe[:, :, start:end]
        k = Ke[:,:,start:end]
        v = Ve[:,:,start:end]
        S = torch.matmul(q,k.mT)/d**(1/2)
        Z = torch.softmax(S,dim=-1)
        O = torch.matmul(Z,v)
        heads.append(O)

    return torch.matmul(torch.concat(heads,dim=-1),W_o)
    pass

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

def encoder_block(x: torch.Tensor, W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor,
                  W_o: torch.Tensor, W1: torch.Tensor, b1: torch.Tensor,
                  W2: torch.Tensor, b2: torch.Tensor, gamma1: torch.Tensor,
                  beta1: torch.Tensor, gamma2: torch.Tensor, beta2: torch.Tensor,
                  num_heads: int) -> torch.Tensor:
    """
    Returns the post-normalized Transformer encoder states with the shape and dtype of x.
    """
    eps: float = 1e-6
    a = multi_head_attention(x,x,x,W_q, W_k, W_v, W_o, num_heads)
    z = layer_norm(x+a,gamma1, beta1, eps)
    b = feed_forward(z, W1, b1,W2, b2)
    y = layer_norm(z+b,gamma2, beta2, eps)
    return y
    pass
