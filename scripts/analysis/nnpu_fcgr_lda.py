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


# ------------------------- Model definition ------------------------- #

class MLP(nn.Module):
    """Must match the architecture used in nnpu_fcgr.py."""
    def __init__(self, input_dim, hidden_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, 1)  # logits
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def predict_proba(model, X, device="cpu", batch_size=4096):
    """
    Predict P(y=1|x) using sigmoid(model(x)).
    X: numpy array (N, D)
    """
    model.eval()
    N = X.shape[0]
    X_t = torch.from_numpy(X).float()
    probs = np.zeros(N, dtype=np.float32)

    with torch.no_grad():
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            xb = X_t[start:end].to(device)
            logits = model(xb)
            pb = torch.sigmoid(logits).cpu().numpy()
            probs[start:end] = pb

    return probs


# ------------------------- CLI & main ------------------------- #

def parse_args():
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
    return p.parse_args()


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # choose device
    if args.device is not None:
        device = args.device
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    h5_path = Path(args.h5_in)
    if not h5_path.exists():
        raise FileNotFoundError(f"H5 file not found: {h5_path}")

    print(f"Opening HDF5: {h5_path}")
    with h5py.File(h5_path, "r") as hf:
        X = hf["X"][:]   # (N, res, res)
        y = hf["y"][:]   # (N,)

    N, res, res2 = X.shape
    assert res == res2, "X is not square"
    print(f"N = {N}, res = {res}")
    print(f"Label counts: P={int((y == 1).sum())}, U={int((y == 0).sum())}")

    idx_P = np.where(y == 1)[0]
    idx_U = np.where(y == 0)[0]
    if len(idx_P) == 0 or len(idx_U) == 0:
        raise RuntimeError("Need both positives (1) and unlabeled (0) in y.")

    # flatten FCGR matrices
    print("Flattening FCGR matrices...")
    X_flat = X.reshape(N, res * res).astype(np.float32)

    # ---------------------- Load nnPU model ---------------------- #
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    print(f"Loading nnPU model from: {model_path}")
    ckpt = torch.load(model_path, map_location=device)

    input_dim = ckpt.get("input_dim", X_flat.shape[1])
    pi = ckpt.get("pi", None)
    if pi is not None:
        print(f"Loaded class prior pi = {pi:.4f} from checkpoint")

    model = MLP(input_dim=input_dim)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    # ---------------------- Score all samples -------------------- #
    print("Scoring all samples with nnPU model...")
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
    print(f"Selected RN: {len(idx_RN)} (q={args.q_rn}, rn_min={args.rn_min}, "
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

    print(f"LDA dataset: P={len(idx_P)}, RN={len(idx_RN)}, total={len(idx_lda)}")

    # Optional: standardize features (recommended for interpreting coefficients)
    if args.standardize:
        print("Standardizing features before LDA...")
        scaler = StandardScaler(with_mean=True, with_std=True)
        X_lda_scaled = scaler.fit_transform(X_lda)
    else:
        X_lda_scaled = X_lda

    # ---------------------- Fit LDA ------------------------------ #
    print("Fitting Linear Discriminant Analysis (P vs RN)...")
    lda = LinearDiscriminantAnalysis(n_components=1, solver="svd")
    X_lda_proj = lda.fit_transform(X_lda_scaled, y_lda)  # shape (N, 1)

    # For binary LDA, lda.coef_ has shape (1, D)
    coef = lda.coef_[0]  # (D,)
    print("LDA fitted. Coefficient vector shape:", coef.shape)

    # ---------------------- Prepare output dir ------------------- #
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save raw arrays for later inspection
    np.save(out_dir / "lda_coef.npy", coef)
    np.save(out_dir / "lda_projection.npy", X_lda_proj)
    np.save(out_dir / "lda_indices.npy", idx_lda)
    print(f"Saved LDA coef and projections to: {out_dir}")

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

    print("Saved LDA pixel importance heatmaps.")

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

    print("Saved 95% importance mask.")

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

    print("Saved LDA projection histogram.")
    print("Done.")


if __name__ == "__main__":
    main()
