#!/usr/bin/env python3
import argparse
from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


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
        description="PCA visualization of nnPU results: P vs RN vs rest-U on FCGR features."
    )
    p.add_argument("--h5_in", default="outputs/fcgr/fcgr_kaos.h5",
                   help="Original HDF5 with X (N,res,res), y (N,), seqs (P=1, U=0)")
    p.add_argument("--model", default="outputs/model/nnpu_fcgr.pt",
                   help="Trained nnPU model checkpoint (.pt)")
    p.add_argument("--max_points", type=int, default=10000,
                   help="Max number of points to plot (subsample for speed/visibility)")
    p.add_argument("--q_rn", type=float, default=0.05,
                   help="Quantile on unlabeled scores to select RN (lower tail)")
    p.add_argument("--rn_min", type=int, default=50,
                   help="Minimum number of RN to pick")
    p.add_argument("--out_prefix", default="outputs/nnPU/pca_nnpu_fcgr",
                   help="Prefix for saved PCA plots (PNG/PDF)")
    p.add_argument("--device", default=None,
                   help="Device: 'cuda', 'cpu', or None (auto)")
    p.add_argument("--seed", type=int, default=123,
                   help="Random seed for subsampling etc.")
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

    # flatten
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

    order_U = np.argsort(sU)  # ascending probability
    rn_local = order_U[:k]
    idx_RN = idx_U[rn_local]

    thr = sU[order_U[k - 1]]  # approx threshold
    print(f"Selected RN: {len(idx_RN)} (q={args.q_rn}, rn_min={args.rn_min}, "
          f"prob_thr≈{thr:.5f})")

    # boolean mask over all N for RN
    rn_mask_all = np.zeros(N, dtype=bool)
    rn_mask_all[idx_RN] = True

    # ---------------------- Subsample for PCA -------------------- #
    if N > args.max_points:
        idx_sub = np.random.choice(N, size=args.max_points, replace=False)
        print(f"Subsampled to {len(idx_sub)} points for PCA/plotting")
    else:
        idx_sub = np.arange(N)

    X_sub = X_flat[idx_sub]
    y_sub = y[idx_sub]
    s_sub = s_all[idx_sub]
    rn_sub = rn_mask_all[idx_sub]

    # masks in subsample
    pos_mask = (y_sub == 1)
    u_mask = (y_sub == 0)
    rn_mask = rn_sub & u_mask       # RN innerhalb U
    u_rest_mask = u_mask & (~rn_sub)  # U, die nicht RN sind

    print(f"In subsample: P={pos_mask.sum()}, RN={rn_mask.sum()}, U_rest={u_rest_mask.sum()}")

    # ---------------------- PCA ---------------------- #
    scaler = StandardScaler(with_mean=True, with_std=True)
    X_scaled = scaler.fit_transform(X_sub)

    pca = PCA(n_components=2, random_state=args.seed)
    X_pca = pca.fit_transform(X_scaled)

    # Eigenvalues (λ) of the covariance matrix along each PC
    eigvals = pca.explained_variance_
    expl_var_ratio = pca.explained_variance_ratio_

    print("Eigenvalues (PC1..PCk):", eigvals)
    print("Explained variance ratio:", expl_var_ratio)
    print("Cumulative explained variance:", expl_var_ratio.sum())

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    # ---------------------- Plot 1: P vs RN vs rest-U ------------ #
    plt.figure(figsize=(8, 7))

    # rest-U im Hintergrund
    plt.scatter(
        X_pca[u_rest_mask, 0], X_pca[u_rest_mask, 1],
        s=5, alpha=0.2, label="U (non-RN)", color="lightgray"
    )
    # RN
    plt.scatter(
        X_pca[rn_mask, 0], X_pca[rn_mask, 1],
        s=8, alpha=0.7, label="RN (nnPU negatives)", color="tab:blue"
    )
    # P
    plt.scatter(
        X_pca[pos_mask, 0], X_pca[pos_mask, 1],
        s=8, alpha=0.7, label="P (positives)", color="tab:orange"
    )

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("PCA of FCGR (nnPU): P vs RN vs rest-U")
    plt.legend(markerscale=2)
    plt.tight_layout()

    png_path1 = out_prefix.with_suffix(".png")
    pdf_path1 = out_prefix.with_suffix(".pdf")
    plt.savefig(png_path1, dpi=300)
    plt.savefig(pdf_path1)
    print(f"Saved PCA P/RN/U plot to: {png_path1} and {pdf_path1}")
    plt.close()

    # ---------------------- Plot 2: colored by nnPU score -------- #
    plt.figure(figsize=(8, 7))
    sc = plt.scatter(
        X_pca[:, 0], X_pca[:, 1],
        c=s_sub, s=5, alpha=0.7, cmap="viridis"
    )
    plt.colorbar(sc, label="nnPU predicted P(y=1 | x)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("PCA of FCGR (nnPU scores as color)")
    plt.tight_layout()

    png_path2 = out_prefix.with_name(out_prefix.stem + "_scores").with_suffix(".png")
    pdf_path2 = out_prefix.with_name(out_prefix.stem + "_scores").with_suffix(".pdf")
    plt.savefig(png_path2, dpi=300)
    plt.savefig(pdf_path2)
    print(f"Saved PCA score-color plot to: {png_path2} and {pdf_path2}")
    plt.close()

    print("Done.")


if __name__ == "__main__":
    main()
