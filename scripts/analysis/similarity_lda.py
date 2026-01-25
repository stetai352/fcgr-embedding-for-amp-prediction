import numpy as np
from sklearn.metrics import mutual_info_score
#import matplotlib.pyplot as plt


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

def metric_ordering(mat1 : np.ndarray, mat2 : np.ndarray) -> float:
    # Metric based on the ordering of the dimensions
    # when sorted by the coefficients
    pass

def metric_mutual_information(mat1 : np.ndarray, mat2 : np.ndarray, bins = 32) -> float:
    """
    Compute mutual information between two matrices using histogram binning.

    Parameters
    ----------
    mat1, mat2 : ndarray
        Input matrices of identical shape
    bins : int
        Number of bins for discretization

    Returns
    -------
    mi : float
        Mutual information score
    """

    normalize = False

    if mat1.shape != mat2.shape:
        raise ValueError("A and B must have the same shape")

    # Flatten
    mat1_flat = mat1.ravel()
    mat2_flat = mat2.ravel()

    # Discretize
    mat1_bins = np.digitize(mat1_flat, np.histogram_bin_edges(mat1_flat, bins=bins))
    mat2_bins = np.digitize(mat2_flat, np.histogram_bin_edges(mat2_flat, bins=bins))

    # Mutual Information
    mi = mutual_info_score(mat1_bins, mat2_bins)

    if not normalize:
        return mi

    # Normalized Mutual Information (NMI)
    h_mat1 = mutual_info_score(mat1_bins, mat1_bins)
    h_mat2 = mutual_info_score(mat2_bins, mat2_bins)

    return mi / np.sqrt(h_mat1 * h_mat2)

def main():
    pass