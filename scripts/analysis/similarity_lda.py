import numpy as np
from sklearn.metrics import mutual_info_score
from pathlib import Path
#import matplotlib.pyplot as plt
from ..helpers.helpers import printv

def top_mass_mask(A, frac=0.95):
    # Emulate LDA-based masking
    flat = np.abs(A.ravel())

    sorted_idx = np.argsort(flat)[::-1]
    cum_sum = np.cumsum(flat[sorted_idx])
    total_sum = cum_sum[-1]

    keep = cum_sum / total_sum <= frac

    mask_flat = np.zeros_like(flat, dtype=bool)
    mask_flat[sorted_idx[keep]] = True

    return mask_flat

def normalize_arr(arr : np.ndarray) -> np.ndarray:

    c = np.linalg.norm(arr)
    if c < 1/1e8:
        raise ValueError("Matrix too small, can't safely normalize.")

    normalized = arr / c
    return normalized

def metric_euclid(mat1 : np.ndarray, mat2 : np.ndarray) -> float:
    # Extension of the classical euclidean metric to vectors/matrices

    nmat1 = normalize_arr(mat1)
    nmat2 = normalize_arr(mat2)

    return np.linalg.norm(nmat1 - nmat2, ord=2)

def metric_chebyshev(mat1 : np.ndarray, mat2 : np.ndarray) -> float:
    # Chebyshev distance

    nmat1 = normalize_arr(mat1)
    nmat2 = normalize_arr(mat2)

    return np.linalg.norm(nmat1 - nmat2, ord=np.inf)

def metric_nuclear(mat1 : np.ndarray, mat2 : np.ndarray) -> float:
    # Induced metric based on the nuclear norm
    
    nmat1 = normalize_arr(mat1)
    nmat2 = normalize_arr(mat2)

    return np.linalg.norm(nmat1 - nmat2, ord=1)

def metric_95(mat1 : np.ndarray, mat2 : np.ndarray) -> float:
    # Metric based on the 95% mask, counting 
    # the pixels that overlap (after binary AND operator)

    mask = .95

    masked_mat1 = top_mass_mask(mat1, mask)
    masked_mat2 = top_mass_mask(mat2, mask)

    return sum(np.logical_not(np.logical_xor(masked_mat1, masked_mat2))) # count of overlapping pixels

def metric_ordering(mat1 : np.ndarray, mat2 : np.ndarray) -> float:
    # Metric based on the ordering of the dimensions
    # when sorted by the coefficients
    raise NotImplementedError("Ordering-based metric not yet implemented.")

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

def get_lda_files() -> list:
    # Find all LDA files in outputs/peptidereactor/analysis subfolders
    analysis_base = Path("outputs/peptidereactor/analysis")
    
    # Find all lda_coef.npy files
    lda_files = list(analysis_base.glob("*/*/lda_coef.npy"))
    
    #files = [name.parent / f"{name.stem}" for name in lda_files]
    files = lda_files

    return files

def similar_lda(problem : np.ndarray, metric) -> Path:
    # Go through LDA of all available problems and compare them with 
    # the input problem to determine which problem is most similar.
    
    lda_files = get_lda_files()
    
    max_sim = 0
    max_pth = Path("")
    for lda_file in lda_files:
        
        lda_in = np.load(lda_file)

        if np.array_equal(lda_in, problem):
            continue

        mat2 = lda_in

        # Calculate metric
        similarity = metric(problem, mat2)

        if similarity > max_sim: 
            max_sim = similarity
            max_pth = lda_file
    
    if max_pth == "":
        raise ValueError("Need to provide more problems than the original one.")
    
    lda_similar = max_pth.parent.parent
    return lda_similar, max_sim

def main():
    #pth_base    = Path("outputs/peptidereactor/analysis/")
    #pth_problem = pth_base / "acp_iacp"
    #pth_model   = pth_problem / "lda_fcgr_nnpu_qn50"
    #pth_file    = pth_model / "lda_coef.npy"

    lda_files = get_lda_files()

    metrics = {
        "Euclidean": metric_euclid,
        "Chebyshev": metric_chebyshev,
        "Nuclear": metric_nuclear,
        "Mask95": metric_95,
        #"Ordering": metric_ordering,
        "Mutual Information": metric_mutual_information,
    }

    output_file = "outputs/peptidereactor/analysis/similarity_lda.txt"
    with open(output_file, "w") as output:
        output .write(f"") # clear file

    for k in metrics:

        with open(output_file, "a") as output:
            output.write(f"\nCalculating similarity using {k} Metric:\n")

        for pth_file in lda_files:

            lda_matrix = np.load(pth_file)

            slda, sim = similar_lda(lda_matrix, metrics[k])
            pblm_name = pth_file.parent.parent.stem
            
            with open(output_file, "a") as output:
                output.write(f"The problem that is most similar to {pblm_name} is {slda.stem} with a similarity of {sim}\n")


if __name__ == "__main__":
    main()