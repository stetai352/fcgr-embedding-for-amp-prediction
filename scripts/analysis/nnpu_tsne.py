#!/usr/bin/env python3
import argparse
from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.manifold import TSNE


# ------------------------- Model definition ------------------------- #

class MLP(nn.Module):
    """Must match the architecture used during nnPU training."""
    def __init__(self, input_dim, hidden_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def predict_proba(model, X, device="cpu", batch_size=4096):
    """Predict P(y=1|x) using sigmoid(model(x))."""
    model.eval()
    X_t = torch.from_numpy(X).float()
    probs = np.zeros(len(X), dtype=np.float32)

    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = X_t[i:i + batch_size].to(device)
            probs[i:i + batch_size] = torch.sigmoid(model(xb)).cpu().numpy()

    return probs


# ------------------------- CLI ------------------------- #

def parse_args():
    p = argparse.ArgumentParser(
        description="UMAP visualization of nnPU results on FCGR features."
    )
    p.add_argument("--h5_in", default="data/amp/fcgr_kaos.h5")
    p.add_argument("--model", default="outputs/amp/model/nnPU/nnpu_fcgr.pt")
    p.add_argument("--max_points", type=int, default=5000,
                   help="Lower default: t-SNE is O(N^2)")
    p.add_argument("--q_rn", type=float, default=0.05)
    p.add_argument("--rn_min", type=int, default=50)
    p.add_argument("--out_prefix", default="outputs/amp/analysis/nnpu/tsne/tsne_nnpu_fcgr")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=123)
    return p.parse_args()


# ------------------------- Main workflow ------------------------- #

def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ---------------------- Load data ---------------------- #
    with h5py.File(args.h5_in, "r") as hf:
        X = hf["X"][:]    # (N, res, res)
        y = hf["y"][:]    # (N,)

    N, res, _ = X.shape
    X_flat = X.reshape(N, -1).astype(np.float32)

    idx_P = np.where(y == 1)[0]
    idx_U = np.where(y == 0)[0]

    # ---------------------- Load nnPU model ---------------------- #
    print(f"Loading nnPU model from: {args.model}")
    ckpt = torch.load(args.model, map_location=device)
    model = MLP(input_dim=X_flat.shape[1])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    # ---------------------- Score samples ---------------------- #
    scores = predict_proba(model, X_flat, device=device)

    # ---------------------- Select reliable negatives (RN) ------ #
    sU = scores[idx_U]
    k = max(int(np.ceil(args.q_rn * len(idx_U))), args.rn_min)
    k = min(k, len(idx_U))

    rn_idx = idx_U[np.argsort(sU)[:k]]
    rn_mask_all = np.zeros(N, dtype=bool)
    rn_mask_all[rn_idx] = True

    print(f"Selected {k} reliable negatives")

    # ---------------------- Subsample for visualization --------- #
    if N > args.max_points:
        sub_idx = np.random.choice(N, args.max_points, replace=False)
    else:
        sub_idx = np.arange(N)

    X_sub = X_flat[sub_idx]
    y_sub = y[sub_idx]
    s_sub = scores[sub_idx]
    rn_sub = rn_mask_all[sub_idx]

    pos_mask = (y_sub == 1)
    u_mask = (y_sub == 0)
    rn_mask = rn_sub & u_mask
    u_rest_mask = u_mask & ~rn_sub

    print(f"In subsample: P={pos_mask.sum()}, RN={rn_mask.sum()}, U_rest={u_rest_mask.sum()}")

    # ---------------------- t-SNE embedding ---------------------- #
    tsne = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate="auto",
        init="pca",
        random_state=args.seed,
        n_iter=1000,
    )
    X_tsne = tsne.fit_transform(X_sub)

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    # ---------------------- Plot 1: P vs RN vs U ----------------- #
    plt.figure(figsize=(8, 7))
    plt.scatter(X_tsne[u_rest_mask, 0], X_tsne[u_rest_mask, 1],
                s=5, alpha=0.2, color="lightgray", label="U (non-RN)")
    plt.scatter(X_tsne[rn_mask, 0], X_tsne[rn_mask, 1],
                s=8, alpha=0.7, color="tab:blue", label="RN")
    plt.scatter(X_tsne[pos_mask, 0], X_tsne[pos_mask, 1],
                s=8, alpha=0.7, color="tab:orange", label="P")

    plt.title("t-SNE of FCGR (nnPU): P vs RN vs U")
    plt.xlabel("t-SNE-1")
    plt.ylabel("t-SNE-2")
    plt.legend(markerscale=2)
    plt.tight_layout()
    plt.savefig(out_prefix.with_suffix(".png"), dpi=300)
    plt.savefig(out_prefix.with_suffix(".pdf"))
    plt.close()

    # ---------------------- Plot 2: colored by score ------------- #
    plt.figure(figsize=(8, 7))
    sc = plt.scatter(X_tsne[:, 0], X_tsne[:, 1],
                     c=s_sub, s=5, cmap="viridis", alpha=0.7)
    plt.colorbar(sc, label="nnPU P(y=1 | x)")
    plt.title("t-SNE of FCGR (nnPU scores)")
    plt.xlabel("t-SNE-1")
    plt.ylabel("t-SNE-2")
    plt.tight_layout()
    plt.savefig(out_prefix.with_name(out_prefix.stem + "_scores.png"), dpi=300)
    plt.savefig(out_prefix.with_name(out_prefix.stem + "_scores.pdf"))
    plt.close()

    print("Done.")


if __name__ == "__main__":
    main()
