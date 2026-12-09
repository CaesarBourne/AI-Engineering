import pandas as pd
import numpy as np

def exer () -> None:
    arr = [1000, 2000, 3000, 4000]
    nparr = np.array(arr)
    print(f"'1 : this is theshape ': {nparr.shape} ");

    mat = [[123, 46724,12],
           [3945,24454,23],
           [4325,44454,83],
           [3945,24454,20],
           [84,24454,72]]
    print(f" transactions {np.array(mat)}")

    amounts = np.array([10000, 20000, 5000])
    weights = np.array([0.001, 0.2, 0.5])
    dotproduct = np.dot(amounts, weights)
    mutdp = amounts @ weights
    print("Dot product:", dotproduct)
    print("Matrix multiplication:", mutdp)
    X = np.array([
    [10000, 14, 5],
    [20000, 10, 3],
    [5000, 18, 8]
    ])
    print(f"multiply matrices by weights {X @ weights}")
    print(f"multiply wrights by matries { weights @ X}")

if __name__ == "__main__":
    exer()