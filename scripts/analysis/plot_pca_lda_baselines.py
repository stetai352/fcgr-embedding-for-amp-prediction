#!/usr/bin/env python3
import h5py
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.decomposition import PCA

# ============================================================
# Configuration
# ============================================================
DATA_ROOT = Path("data/peptidereactor")
OUT_DIR = Path("outputs/peptidereactor/analysis/pca_analysis")

FCGR_RESOLUTIONS = [5, 8, 16, 64, 128, 256, 512]
COMPARE_NON_FCGR = [("X_kmer_2", "X_ohe")]

def extract_and_flatten(hf: h5py.File, dataset_name: str) -> np.ndarray:
    """Reads a dataset from the H5 file and flattens it for PCA."""
    if dataset_name not in hf:
        return None
    X = hf[dataset_name][:]
    # Flatten everything except the batch dimension (N, ...) -> (N, features)
    return X.reshape(X.shape[0], -1).astype(np.float32)

def run_pca(X: np.ndarray, n_components: int = 2):
    """Runs standard PCA and returns the PCA object and transformed coordinates."""
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X)
    return pca, X_pca

def plot_side_by_side(
    pca_left, X_pca_left, title_left: str,
    pca_right, X_pca_right, title_right: str,
    y: np.ndarray,
    out_path: Path,
    main_title: str
):
    """Generates a 1x2 side-by-side scatter plot for two PCA results."""
    labels = np.array(["AMP (Positive)" if val == 1 else "Non-AMP (Negative)" for val in y])
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    pcas = [pca_left, pca_right]
    X_pcas = [X_pca_left, X_pca_right]
    titles = [title_left, title_right]
    
    for ax, pca_obj, X_pca, title in zip(axes, pcas, X_pcas, titles):
        if X_pca is None or pca_obj is None:
            ax.text(0.5, 0.5, "Dataset missing", ha='center', va='center')
            ax.set_title(title)
            continue
            
        sns.scatterplot(
            x=X_pca[:, 0], 
            y=X_pca[:, 1], 
            hue=labels, 
            style=labels,
            palette={"AMP (Positive)": "#e74c3c", "Non-AMP (Negative)": "#34495e"},
            alpha=0.6,
            s=20,
            ax=ax
        )
        ax.set_title(title)
        
        # Here we extract the "eigenvalues" as percentage of explained variance
        var_pc1 = pca_obj.explained_variance_ratio_[0] * 100
        var_pc2 = pca_obj.explained_variance_ratio_[1] * 100
        
        ax.set_xlabel(f"PC1 ({var_pc1:.1f}% variance)")
        ax.set_ylabel(f"PC2 ({var_pc2:.1f}% variance)")
        ax.grid(True, alpha=0.3)
    
    fig.suptitle(main_title, fontsize=16, y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)

def plot_fcgr_loadings(
    pca_left, title_left: str,
    pca_right, title_right: str,
    res: int,
    out_path: Path,
    main_title: str
):
    """
    Reshapes the PCA eigenvectors back into FCGR grids and plots them as heatmaps.
    Shows exactly which k-mers are driving PC1 and PC2.
    """
    if pca_left is None and pca_right is None:
        return

    # We plot a 2x2 grid: Top row = Left Dataset (PC1, PC2), Bottom row = Right Dataset (PC1, PC2)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    pcas = [pca_left, pca_right]
    titles = [title_left, title_right]
    
    for row, (pca_obj, title) in enumerate(zip(pcas, titles)):
        for col in range(2): # col 0 = PC1, col 1 = PC2
            ax = axes[row, col]
            if pca_obj is None:
                ax.text(0.5, 0.5, "Missing", ha='center', va='center')
                ax.axis('off')
                continue
                
            # Extract the eigenvector for PC1 or PC2
            component_weights = pca_obj.components_[col]
            
            # The magic: Reshape the flat array back into the 2D FCGR matrix
            fcgr_heatmap = component_weights.reshape(res, res)
            
            # Plot the heatmap. Center the colormap at 0.
            # Red = pushes sample right/up, Blue = pushes sample left/down
            vmax = np.max(np.abs(fcgr_heatmap))
            sns.heatmap(
                fcgr_heatmap, 
                cmap="RdBu_r", 
                center=0, 
                vmax=vmax, vmin=-vmax,
                cbar_kws={"label": "Feature Weight"},
                xticklabels=False, yticklabels=False,
                ax=ax
            )
            ax.set_title(f"{title} - PC{col+1} Loadings")

    fig.suptitle(main_title, fontsize=16, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)

def plot_non_fcgr_loadings(
    pca_left, title_left: str,
    pca_right, title_right: str,
    out_path: Path,
    main_title: str
):
    """
    Intelligently reshapes and plots PCA loadings for OHE and K-mer encodings.
    """
    if pca_left is None and pca_right is None:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    pcas = [pca_left, pca_right]
    titles = [title_left, title_right]
    
    for row, (pca_obj, title) in enumerate(zip(pcas, titles)):
        for col in range(2): # col 0 = PC1, col 1 = PC2
            ax = axes[row, col]
            if pca_obj is None:
                ax.text(0.5, 0.5, "Missing", ha='center', va='center')
                ax.axis('off')
                continue
                
            weights = pca_obj.components_[col]
            n_features = len(weights)
            
            # --- The Magic Reshaping Logic ---
            heatmap_data = None
            ylabel = ""
            xlabel = ""
            
            if "ohe" in title.lower() and n_features % 20 == 0:
                # OHE: Reshape to (20 Amino Acids, Sequence Length)
                seq_len = n_features // 20
                heatmap_data = weights.reshape(seq_len, 20).T
                ylabel = "Amino Acid (Alphabet Index)"
                xlabel = "Sequence Position"
            
            elif "kmer_2" in title.lower() and n_features == 400:
                # KMER_2: Reshape to 20x20 grid
                heatmap_data = weights.reshape(20, 20)
                ylabel = "First Amino Acid"
                xlabel = "Second Amino Acid"
                
            else:
                # Fallback for weird sizes (like kmer_3 = 8000) -> 1D strip
                heatmap_data = weights.reshape(1, -1)
                ylabel = "1D Vector"
                xlabel = "Feature Index"

            # Plotting
            vmax = np.max(np.abs(heatmap_data))
            sns.heatmap(
                heatmap_data, 
                cmap="RdBu_r", 
                center=0, 
                vmax=vmax, vmin=-vmax,
                cbar_kws={"label": "Feature Weight"},
                xticklabels=False if "1D" in ylabel else True, 
                yticklabels=False if "1D" in ylabel else True,
                ax=ax
            )
            ax.set_title(f"{title} - PC{col+1} Loadings")
            ax.set_ylabel(ylabel)
            ax.set_xlabel(xlabel)

    fig.suptitle(main_title, fontsize=16, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

def plot_lda_density(
    X: np.ndarray, 
    y: np.ndarray, 
    title: str, 
    out_path: Path
):
    """
    Runs a 2-class LDA (which outputs a 1D projection) and plots the density 
    distributions of the two classes to show linear separability.
    """
    if X is None:
        return
        
    # LDA fit and transform (Reduces X to a single 1D array)
    lda = LinearDiscriminantAnalysis()
    X_lda = lda.fit_transform(X, y).ravel() # .ravel() flattens it to 1D
    
    # Calculate how well the LDA separates the classes (accuracy on its own training data)
    score = lda.score(X, y)
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # Split the 1D projections back into Positive and Negative classes for plotting
    X_pos = X_lda[y == 1]
    X_neg = X_lda[y == 0]
    
    # Plot overlapping density curves
    sns.kdeplot(X_pos, fill=True, color="#e74c3c", label="AMP (Positive)", alpha=0.5, ax=ax)
    sns.kdeplot(X_neg, fill=True, color="#34495e", label="Non-AMP (Negative)", alpha=0.5, ax=ax)
    
    ax.set_title(f"{title}\n(LDA Training Accuracy: {score*100:.1f}%)")
    ax.set_xlabel("LDA Discriminant Axis (1D Projection)")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"[ok] Saved LDA plot: {out_path.name}")

def main():
    if not DATA_ROOT.exists():
        print(f"Error: {DATA_ROOT} not found.")
        return

    problem_dirs = [p for p in DATA_ROOT.iterdir() if p.is_dir()]
    
    for p_dir in problem_dirs:
        problem = p_dir.name
        h5_path = p_dir / f"{problem}.h5"
        
        if not h5_path.exists():
            continue
            
        print(f"--- Processing {problem} ---")
        out_problem_dir = OUT_DIR / problem
        
        with h5py.File(h5_path, "r") as hf:
            if "y" not in hf:
                print(f"[warn] No labels 'y' found in {problem}. Skipping.")
                continue
            y = hf["y"][:]
            
            # 1. Plot FCGR Raw vs Norm for specified resolutions
            for res in FCGR_RESOLUTIONS:
                name_raw = f"X_fcgr_{res}"
                name_norm = f"X_fcgr_{res}_norm"
                
                X_raw = extract_and_flatten(hf, name_raw)
                X_norm = extract_and_flatten(hf, name_norm)
                
                if X_raw is None and X_norm is None:
                    print(f"[skip] FCGR resolution {res} missing for {problem}.")
                    continue
                
                # 1. Run PCA (catch the objects)
                pca_raw, X_pca_raw = run_pca(X_raw) if X_raw is not None else (None, None)
                pca_norm, X_pca_norm = run_pca(X_norm) if X_norm is not None else (None, None)
                
                # 2. Plot the standard scatter
                plot_side_by_side(
                    pca_raw, X_pca_raw, f"FCGR {res}x{res} (Raw)",
                    pca_norm, X_pca_norm, f"FCGR {res}x{res} (Normalized)",
                    y,
                    out_problem_dir / f"PCA_{problem}_FCGR_{res}.png",
                    f"PCA: Raw vs Normalized FCGR ({res}x{res}) for {problem}"
                )
                
                # 3. Plot the feature weights (Loadings) as a heatmap
                plot_fcgr_loadings(
                    pca_raw, "Raw",
                    pca_norm, "Normalized",
                    res,
                    out_problem_dir / f"HEATMAP_{problem}_FCGR_{res}.png",
                    f"PCA Loadings (Eigenvectors): What drives the variance? ({res}x{res})"
                )
                plot_lda_density(
                    X_raw, y, 
                    f"LDA: Raw FCGR ({res}x{res}) for {problem}", 
                    out_problem_dir / f"LDA_{problem}_FCGR_{res}_raw.png"
                )
                
                plot_lda_density(
                    X_norm, y, 
                    f"LDA: Normalized FCGR ({res}x{res}) for {problem}", 
                    out_problem_dir / f"LDA_{problem}_FCGR_{res}_norm.png"
                )
                
            # 2. Plot OHE vs Kmer
            for name_left, name_right in COMPARE_NON_FCGR:
                X_l = extract_and_flatten(hf, name_left)
                X_r = extract_and_flatten(hf, name_right)
                
                if X_l is None and X_r is None:
                    print(f"[skip] {name_left} and {name_right} missing for {problem}.")
                    continue
                
                pca_l, X_pca_l = run_pca(X_l) if X_l is not None else (None, None)
                pca_r, X_pca_r = run_pca(X_r) if X_r is not None else (None, None)
                    
                # The Scatter Plot
                plot_side_by_side(
                    pca_l, X_pca_l, name_left,
                    pca_r, X_pca_r, name_right,
                    y,
                    out_problem_dir / f"PCA_{problem}_{name_left}_vs_{name_right}.png",
                    f"PCA: {name_left} vs {name_right} for {problem}"
                )
                
                # The Heatmap (Your brilliant idea)
                plot_non_fcgr_loadings(
                    pca_l, name_left,
                    pca_r, name_right,
                    out_problem_dir / f"HEATMAP_{problem}_{name_left}_vs_{name_right}.png",
                    f"PCA Loadings: Feature importance for {name_left} and {name_right}"
                )
                

if __name__ == "__main__":
    main()