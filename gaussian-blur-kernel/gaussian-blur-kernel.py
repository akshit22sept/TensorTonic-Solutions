import math

def gaussian_kernel(size: int, sigma: float) -> list:
    """
    Returns a square two-dimensional list.
    """
    a=[]
    b=0
    for i in range(size):
        a.append([])
        for j in range(size):
            x=math.ceil(size/2)-i-1
            y=math.ceil(size/2)-j-1
            G = math.exp(-(x**2+y**2)/(2*sigma**2))
            b+=G
            print(math.ceil(size/2),x,y,G)
            a[i].append(G)
    
    return [[i/b for i in j] for j in a]
    pass