import math

def elu(x: list, alpha: float = 1.0) -> list:
    """
    Returns ELU applied elementwise to the input values.
    """
    z=[]
    for i in x:
        if i<0:
            z.append(alpha*(math.exp(i)-1))
        else:
            z.append(i)
    return z
    pass