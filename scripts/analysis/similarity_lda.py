import numpy as np
import matplotlib.pyplot as plt

def metric_frobenius(mat1 : np.ndarray, mat2 : np.ndarray) -> float:
    # Extension of the classical euclidean metric to vectors/matrices
    return np.linalg.norm(mat1 - mat2, ord='fro')

def metric_chebyshev(mat1 : np.ndarray, mat2 : np.ndarray) -> float:
    # Chebyshev distance
    return np.linalg.norm(mat1 - mat2, ord=inf)

def metric_nuclear(mat1 : np.ndarray, mat2 : np.ndarray) -> float:
    # Induced metric based on the nuclear norm
    return np.linalg.norm(mat1 - mat2, ord='nuc')

def metric_95(mat1 : np.ndarray, mat2 : np.ndarray) -> float:
    # Metric based on the 95% mask, counting 
    # the pixels that overlap (after binary AND operator)
    return sum(mat1 & mat2)

def metric_ordering():
    # Metric based on the ordering of the dimensions
    # when sorted by the coefficients
    pass

def metric_mutual_information():
    pass

def main():
    pass