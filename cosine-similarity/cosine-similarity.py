import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity as a Python float.
    """
    a = np.array(a)
    b = np.array(b)
    if (a==0).all() or (b==0).all():
        return 0
    return np.dot(a,b)/(np.sqrt(a.dot(a))*np.sqrt(b.dot(b)))
    pass