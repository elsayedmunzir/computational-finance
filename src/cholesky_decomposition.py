import math 
import numpy as np
from src.linear_system_solver import forward_substitution
from src.linear_system_solver import backwards_substitution

def cholesky_decomposition(A):
    """Factorize a matrix A into LL^T such that A = LL^T where L is a lower triangular matrix"""      
    m = len(A)                                               ##Number of rows
    try: 
        n = len(A[0])                                        ##Number of columns
    except TypeError:                                        ##'int' object is not subscriptable
        raise ValueError("Invalid input")                 
    
    if m != n:                                               ##Verify square matrix
        raise ValueError("Non-square matrix") 

    L = np.zeros((m,n), dtype=float)                         ##Initialize L
    A = np.array(A, dtype=float)     
    try: 
        np.testing.assert_allclose(A, A.T)                   ##Verify symmetric matrix       
    except AssertionError: 
        raise ValueError("Asymmetric matrix")               

    eigenvalues = np.linalg.eigvalsh(A)                      ##Verify positive definite matrix
    for i in range(len(eigenvalues)): 
        if eigenvalues[i] < 0: 
            raise ValueError("Matrix is not positive-definite") 
        if eigenvalues[i] == 0: 
            raise ValueError("Singular matrix")

    for j in range(n):                                        ##Column pointer = j                  
        total = 0               
        for k in range(j):                                    ##Summation 
            total += L[j, k] ** 2 
        L[j, j] = math.sqrt(A[j, j] - total)                  ##For each diagonal entry
        for i in range(j+1, m):                               ##Row pointer = i
            total = 0
            for k in range(j): 
                total += L[i, k] * L[j, k]
            L[i, j] = (A[i, j] - total) / L[j, j]             ##For each entry below the diagnoal
    return (L, L.T)

def cholesky_solve(A, b):
    """Solve Ax = b using A = LL^T, forward, and backward substitution"""
    if len(b) != len(A):                                      ##Verify compatible dimensions
        raise ValueError("Incompatible dimensions")
    L, L_T = cholesky_decomposition(A)
    y = forward_substitution(L, b)
    x = backwards_substitution(L_T, y)
    return x 