#!/usr/bin/env python3
import argparse
from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def parse_args():
    p = argparse.ArgumentParser(
        description="PCA visualization of P vs RN separation on FCGR features from HDF5"
    )
    p.add_argument("--h5", default="outputs/pu/fcgr_pu.h5",
                   help="HDF5 with X (N,res,res), y (N,), seqs")
    p.add_argument("--max_points", type=int, default=10000,
                   help="Max number of points to plot (subsample for speed/visibility)")
    p.add_argument("--out_prefix", default="outputs/pu/pca_fcgr",
                   help="Prefix for saved PCA plots")
    p.add_argument("--seed", type=int, default=123,
                   help="Random seed for subsampling")
    return p.parse_args()


def main():
    args = parse_args()
    np.random.seed(args.seed)

    h5_path = Path(args.h5)
    if not h5_path.exists():
        raise FileNotFoundError(f"H5 file not found: {h5_path}")

    print(f"Opening HDF5: {h5_path}")
    with h5py.File(h5_path, "r") as hf:
        X = hf["X"][:]   # (N, res, res)
        y = hf["y"][:]   # (N,)

    N, res, res2 = X.shape
    assert res == res2, "X is not square"
    print(f"N = {N}, res = {res}")
    print(f"Label counts: pos={int((y==1).sum())}, neg={int((y==0).sum())}")

    # flatten
    X_flat = X.reshape(N, res * res).astype(np.float32)

    # subsample for visualization
    if N > args.max_points:
        idx = np.random.choice(N, size=args.max_points, replace=False)
        X_flat = X_flat[idx]
        y = y[idx]
        print(f"Subsampled to {len(y)} points for PCA/plotting")
    else:
        idx = np.arange(N)

    # standardize features (important for PCA)
    scaler = StandardScaler(with_mean=True, with_std=True)
    X_scaled = scaler.fit_transform(X_flat)

    # PCA to 2D (you can change n_components to 3 if needed)
    pca = PCA(n_components=2, random_state=args.seed)
    X_pca = pca.fit_transform(X_scaled)

    print("Explained variance ratio:", pca.explained_variance_ratio_)
    print("Cumulative explained variance:", pca.explained_variance_ratio_.sum())

    # scatter plot
    pos_mask = (y == 1)
    neg_mask = (y == 0)

    plt.figure(figsize=(8, 7))
    plt.scatter(
        X_pca[neg_mask, 0], X_pca[neg_mask, 1],
        s=5, alpha=0.4, label="RN (negatives)"
    )
    plt.scatter(
        X_pca[pos_mask, 0], X_pca[pos_mask, 1],
        s=5, alpha=0.6, label="P (positives)"
    )
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("PCA of FCGR features (P vs RN)")
    plt.legend(markerscale=3)
    plt.tight_layout()

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_prefix.with_suffix(".png")
    pdf_path = out_prefix.with_suffix(".pdf")
    plt.savefig(png_path, dpi=300)
    plt.savefig(pdf_path)
    print(f"Saved PCA plot to: {png_path} and {pdf_path}")

    # optionally: show interactively
    # plt.show()


if __name__ == "__main__":
    main()
