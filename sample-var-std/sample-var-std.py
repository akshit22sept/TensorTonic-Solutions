import numpy as np

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    l = len(x)
    m = sum(x)/l
    v = 1/(l-1) * sum([(i-m)**2 for i in x])
    d = np.sqrt(v)
    return {"variance":v,"standard_deviation":d}
    pass