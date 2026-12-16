import torch

def multi_head_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                         W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor,
                         W_o: torch.Tensor, num_heads: int) -> torch.Tensor:
    """
    Returns the multi-head attention output with shape (batch, query_length, d_model) and the dtype of Q.
    """
    '''S = torch.matmul(Q,K.mT)
    d = K[0].shape[1]
    S/=d**(1/2)
    Z = torch.softmax(S,dim=-1)
    O = torch.matmul(Z,V)'''
    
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
