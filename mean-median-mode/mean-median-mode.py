from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """
    X = np.array(x)
    v,c = np.unique(X,return_counts=True)
    return {"mean":X.mean(),"median":np.median(X),"mode":v[np.argmax(c)]}
    pass