
def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    l = len(x)
    m = sum(x)/l
    v = 1/(l-1) * sum([(i-m)**2 for i in x])
    return {"variance":v,"standard_deviation":v**(1/2)}
    pass