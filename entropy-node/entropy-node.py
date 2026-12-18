import numpy as np

def entropy_node(y: list[int]) -> float:
    """
    Returns the Shannon entropy as a Python float.
    """
    x = [y.count(i)/len(y) for i in list(set(y))]
    return -sum(i*np.log2(i) if i!=0 else 0 for i in x)
    pass