#!/usr/bin/env python3
import argparse
from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from ..helpers.helpers import printv
from ..training.nnpu_fcgr import MLP, predict_proba


# ------------------------- CLI & main ------------------------- #

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="LDA analysis of nnPU results: discriminative pixel importance in FCGR."
    )
    p.add_argument("--h5_in", default="outputs/fcgr/fcgr_kaos.h5",
                   help="Original HDF5 with X (N,res,res), y (N,), seqs (P=1, U=0)")
    p.add_argument("--model", default="outputs/model/nnpu_fcgr.pt", 
                   help="Trained nnPU model checkpoint (.pt)")
    p.add_argument("--q_rn", type=float, default=0.05,
                   help="Quantile on unlabeled scores to select RN (lower tail)")
    p.add_argument("--rn_min", type=int, default=50,
                   help="Minimum number of RN to pick")
    p.add_argument("--out_dir", default="outputs/analysis/nnpu/lda", 
                   help="Directory for saved LDA plots/arrays")
    p.add_argument("--device", default=None,
                   help="Device: 'cuda', 'cpu', or None (auto)")
    p.add_argument("--seed", type=int, default=123,
                   help="Random seed for subsampling etc.")
    p.add_argument("--standardize", action="store_true",
                   help="Standardize features before LDA (recommended).")
    return p.parse_args(argv)


def main():
    
    # Find all qn50.h5 and qn50.pt files in outputs/peptidereactor subfolders
    output_base = Path("outputs/peptidereactor")
    analysis_base = output_base / "analysis"
    
    # Find all qn50.h5 files
    h5_files = list(output_base.glob("*/\*qn50.h5"))
    
    for h5_in in h5_files:
        # Extract base name without extension
        h5_name = h5_in.stem  # e.g., "acp_anticp_fcgr_nnpu_qn50"
        #h5_name_no_qn = "_".join(h5_name.split("_")[:-1])  # remove qn50 suffix for optional use later
        
        # Look for corresponding .nnpu.pt file with same base name
        model_path = h5_in.parent / f"{h5_name}.nnpu.pt"
        
        if not model_path.exists():
            printv(f"Warning: Model file not found for {h5_in.name}, skipping.")
            continue
        
        # Determine output directory based on subfolder and feature type
        subfolder = h5_in.parent.name  # e.g., "acp_anticp"
        
        # Determine embedding from filename
        if "fcgr" in h5_name:
            feature_type = "fcgr"
        elif "ohe" in h5_name:
            feature_type = "ohe"
        else:
            feature_type = "unknown"
        
        # Determine algorithm/sampling type
        if "nnpu" in h5_name:
            algo = "nnpu"
        else:
            algo = "other"
        
        out_dir = analysis_base / subfolder / f"lda_{feature_type}_{algo}_{h5_name.split('_')[-1]}"
        
        args = parse_args([
            "--h5_in", str(h5_in),
            "--model", str(model_path),
            "--out_dir", str(out_dir),
        ])
        
        printv(f"Processing: {h5_in.name}")
        lda(args)

def lda(args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # choose device
    if args.device is not None:
        device = args.device
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    printv(f"Using device: {device}")

    # load h5
    h5_path = Path(args.h5_in)
    if not h5_path.exists():
        raise FileNotFoundError(f"H5 file not found: {h5_path}")

    printv(f"Opening HDF5: {h5_path}")
    with h5py.File(h5_path, "r") as hf:
        X = hf["X"][:]   # (N, res, res)
        y = hf["y"][:]   # (N,)

    # ensure suitable format 
    N, res, res2 = X.shape
    assert res == res2, "X is not square"
    printv(f"N = {N}, res = {res}")
    printv(f"Label counts: P={int((y == 1).sum())}, U={int((y == 0).sum())}")

    idx_P = np.where(y == 1)[0]
    idx_U = np.where(y == 0)[0]
    if len(idx_P) == 0 or len(idx_U) == 0:
        raise RuntimeError("Need both positives (1) and unlabeled (0) in y.")

    # flatten FCGR matrices
    printv("Flattening FCGR matrices...")
    X_flat = X.reshape(N, res * res).astype(np.float32)

    # ---------------------- Load nnPU model ---------------------- #
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    printv(f"Loading nnPU model from: {model_path}")
    ckpt = torch.load(model_path, map_location=device)

    # Debug: print available keys
    printv(f"Checkpoint keys: {list(ckpt.keys())}")

    input_dim = ckpt.get("input_dim", X_flat.shape[1])
    pi = ckpt.get("pi", None)
    if pi is not None:
        printv(f"Loaded class prior pi = {pi:.4f} from checkpoint")

    # Fix: determine the correct key for model state
    if "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        # Assume the entire checkpoint IS the state dict
        state_dict = ckpt

    model = MLP(input_dim=input_dim)
    model.load_state_dict(state_dict)
    model.to(device)

    # ---------------------- Score all samples -------------------- #
    printv("Scoring all samples with nnPU model...")
    s_all = predict_proba(model, X_flat, device=device)

    # ---------------------- Determine RN set --------------------- #
    sU = s_all[idx_U]
    k_q = int(np.ceil(args.q_rn * len(idx_U)))
    k = max(k_q, args.rn_min, 1)
    k = min(k, len(idx_U))

    order_U = np.argsort(sU)  # ascending probability (most negative-like first)
    rn_local = order_U[:k]
    idx_RN = idx_U[rn_local]

    thr = sU[order_U[k - 1]]  # approx threshold
    printv(f"Selected RN: {len(idx_RN)} (q={args.q_rn}, rn_min={args.rn_min}, "
          f"prob_thr≈{thr:.5f})")

    # ---------------------- Prepare data for LDA ----------------- #
    # We'll do supervised LDA on P vs RN only.
    idx_P = np.array(idx_P)
    idx_RN = np.array(idx_RN)

    # Stack positives and RN
    idx_lda = np.concatenate([idx_P, idx_RN])
    X_lda = X_flat[idx_lda]    # shape (N_P + N_RN, D)
    y_lda = np.concatenate([
        np.ones(len(idx_P), dtype=np.int32),      # label 1 = positives
        np.zeros(len(idx_RN), dtype=np.int32)     # label 0 = RN
    ])

    printv(f"LDA dataset: P={len(idx_P)}, RN={len(idx_RN)}, total={len(idx_lda)}")

    # Optional: standardize features (recommended for interpreting coefficients)
    if args.standardize:
        printv("Standardizing features before LDA...")
        scaler = StandardScaler(with_mean=True, with_std=True)
        X_lda_scaled = scaler.fit_transform(X_lda)
    else:
        X_lda_scaled = X_lda

    # ---------------------- Fit LDA ------------------------------ #
    printv("Fitting Linear Discriminant Analysis (P vs RN)...")
    lda = LinearDiscriminantAnalysis(n_components=1, solver="svd")
    X_lda_proj = lda.fit_transform(X_lda_scaled, y_lda)  # shape (N, 1)

    # For binary LDA, lda.coef_ has shape (1, D)
    coef = lda.coef_[0]  # (D,)
    printv("LDA fitted. Coefficient vector shape:", coef.shape)

    # ---------------------- Prepare output dir ------------------- #
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save raw arrays for later inspection
    np.save(out_dir / "lda_coef.npy", coef)
    np.save(out_dir / "lda_projection.npy", X_lda_proj)
    np.save(out_dir / "lda_indices.npy", idx_lda)
    printv(f"Saved LDA coef and projections to: {out_dir}")

    pixel_importance_maps(out_dir, coef, res)

    printv("Saved LDA pixel importance heatmaps.")

    importance_mask(out_dir, coef, res)

    printv("Saved 95% importance mask.")

    histogram_lda(out_dir, X_lda_proj, y_lda)

    printv("Saved LDA projection histogram.")
    printv("Done.")

def pixel_importance_maps(out_dir, coef, res):
    # ---------------------- Pixel importance maps ---------------- #
    # Reshape coefficients back to 32x32

    coef_map = coef.reshape(res, res)
    abs_coef_map = np.abs(coef_map)

    # 1) Signed coefficient heatmap
    plt.figure(figsize=(5, 5))
    plt.imshow(coef_map, cmap="coolwarm")
    plt.colorbar(label="LDA coefficient (signed)")
    plt.title("LDA pixel coefficients (P vs RN)")
    plt.tight_layout()
    plt.savefig(out_dir / "lda_coef_signed.png", dpi=300)
    plt.close()

    # 2) Absolute coefficient heatmap
    plt.figure(figsize=(5, 5))
    plt.imshow(abs_coef_map, cmap="viridis")
    plt.colorbar(label="|LDA coefficient|")
    plt.title("LDA pixel importance (|coef|)")
    plt.tight_layout()
    plt.savefig(out_dir / "lda_coef_abs.png", dpi=300)
    plt.close()

def importance_mask(out_dir, coef, res):
    # ---------------------- 95% importance mask ------------------ #
    # Use absolute coefficients as importance measure

    flat_abs = np.abs(coef).ravel()
    sorted_idx = np.argsort(flat_abs)[::-1]  # descending importance

    cum_importance = np.cumsum(flat_abs[sorted_idx])
    total_importance = cum_importance[-1]
    frac_importance = cum_importance / total_importance

    # indices that contribute up to 95% of total |coef| mass
    mask_1d = np.zeros_like(flat_abs, dtype=bool)
    mask_1d[sorted_idx[frac_importance <= 0.95]] = True
    mask_95 = mask_1d.reshape(res, res)

    np.save(out_dir / "lda_mask95.npy", mask_95)

    plt.figure(figsize=(5, 5))
    plt.imshow(mask_95, cmap="gray_r")
    plt.title("Pixels contributing ~95% of |LDA coef|")
    plt.tight_layout()
    plt.savefig(out_dir / "lda_mask95.png", dpi=300)
    plt.close()

def histogram_lda(out_dir, X_lda_proj, y_lda):
    # ---------------------- 1D projection plot ------------------- #
    # Histogram of LDA projection for P vs RN

    proj_P = X_lda_proj[y_lda == 1]
    proj_RN = X_lda_proj[y_lda == 0]

    plt.figure(figsize=(6, 4))
    plt.hist(proj_P, bins=50, alpha=0.6, density=True, label="P (positives)")
    plt.hist(proj_RN, bins=50, alpha=0.6, density=True, label="RN (negatives)")
    plt.xlabel("LDA projection")
    plt.ylabel("Density")
    plt.title("LDA projection: P vs RN")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "lda_projection_hist.png", dpi=300)
    plt.close()

if __name__ == "__main__":
    main()
