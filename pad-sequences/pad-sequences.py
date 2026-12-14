import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = max_len if provided else max(len(seq) for seq in seqs) or 0
    """
    if not seqs:
        return np.empty((0, 0), dtype=int) 
    len1 = max(len(i) for i in seqs)
    len1 = max_len if max_len else len1
    a=[]
    for i in seqs:
        b=len1-len(i)
        if b<=0:
            a.append(i[:len1])
        else:
            i.extend([pad_value]*b)
            a.append(i)
    return np.array(a)
    pass