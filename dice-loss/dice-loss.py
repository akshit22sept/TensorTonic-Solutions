import numpy as np

def dice_loss(p: list, y: list, eps: float = 1e-8) -> float:
    """
    Returns the loss as a float.
    """
    p=np.array(p)
    y=np.array(y)
    if np.nansum(p+y)==0:
        return 0
    return 1-2*np.nansum(p*y)/np.nansum(p+y)
    pass