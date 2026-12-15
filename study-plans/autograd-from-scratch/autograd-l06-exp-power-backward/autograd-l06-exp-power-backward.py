import numpy as np

def exp_power_backward(x: float, exponent: float, upstream_gradient: float) -> tuple:
    """
    Returns a tuple of exp output, exp gradient, power output, and power gradient.
    """
    e = np.exp(x)
    de = e*upstream_gradient
    n = x**exponent
    dn = upstream_gradient * exponent * x ** (exponent-1) if exponent !=0 else 0
    return e,de,n,dn
    pass
