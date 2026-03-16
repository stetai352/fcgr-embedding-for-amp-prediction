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

FCGR_RESOLUTIONS = [5, 8, 16, 64]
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
                
            # 2. Plot OHE vs Kmer
            for name_left, name_right in COMPARE_NON_FCGR:
                X_l = extract_and_flatten(hf, name_left)
                X_r = extract_and_flatten(hf, name_right)
                
                if X_l is None and X_r is None:
                    print(f"[skip] {name_left} and {name_right} missing for {problem}.")
                    continue
                
                # Unpack the tuple to get both the PCA object and the coordinates
                pca_l, X_pca_l = run_pca(X_l) if X_l is not None else (None, None)
                pca_r, X_pca_r = run_pca(X_r) if X_r is not None else (None, None)
                    
                plot_side_by_side(
                    pca_l, X_pca_l, name_left,
                    pca_r, X_pca_r, name_right,
                    y,
                    out_problem_dir / f"PCA_{problem}_{name_left}_vs_{name_right}.png",
                    f"PCA: {name_left} vs {name_right} for {problem}"
                )

if __name__ == "__main__":
    main()