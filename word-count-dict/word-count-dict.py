import numpy as np
def word_count_dict(sentences: list) -> dict:
    """
    Returns a dictionary of token counts.
    """
    if len(sentences)==0:return {}
    c = np.concatenate(sentences).tolist()
    if len(c)==0:return {}
    a = [i for i in list(set(c))]
    b = [c.count(i) for i in a]
    return dict(zip(a,b))
    pass