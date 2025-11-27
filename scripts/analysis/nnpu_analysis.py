#!/usr/bin/env python3
import argparse
from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn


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
        description="Analysis of nnPU classifier: score distributions for P, U, and RN."
    )
    p.add_argument("--h5_in", default="outputs/fcgr/fcgr_kaos.h5",
                   help="Original HDF5 with X (N,res,res), y (N,), seqs (P=1, U=0)")
    p.add_argument("--model", default="outputs/model/nnpu_fcgr.pt",
                   help="Trained nnPU model checkpoint (.pt)")
    p.add_argument("--q_rn", type=float, default=0.05,
                   help="Quantile on unlabeled scores to select RN (lower tail)")
    p.add_argument("--rn_min", type=int, default=50,
                   help="Minimum number of RN to pick")
    p.add_argument("--out_prefix", default="outputs/nnPU/nnpu_scores",
                   help="Prefix for saved plots (PNG/PDF)")
    p.add_argument("--device", default=None,
                   help="Device: 'cuda', 'cpu', or None (auto)")
    p.add_argument("--seed", type=int, default=123,
                   help="Random seed (for reproducibility of any subsampling/etc)")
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
    sP = s_all[idx_P]
    sU = s_all[idx_U]

    print(f"Score stats:")
    print(f"  P: mean={sP.mean():.4f}, std={sP.std():.4f}")
    print(f"  U: mean={sU.mean():.4f}, std={sU.std():.4f}")

    # ---------------------- Determine RN set --------------------- #
    k_q = int(np.ceil(args.q_rn * len(idx_U)))
    k = max(k_q, args.rn_min, 1)
    k = min(k, len(idx_U))

    order_U = np.argsort(sU)  # ascending probability
    rn_local = order_U[:k]
    idx_RN = idx_U[rn_local]

    thr = sU[order_U[k - 1]]  # approximate threshold
    print(f"Selected RN: {len(idx_RN)} (q={args.q_rn}, rn_min={args.rn_min}, "
          f"prob_thr≈{thr:.5f})")

    # RN vs other U
    rn_mask_U = np.zeros_like(sU, dtype=bool)
    rn_mask_U[rn_local] = True
    sU_RN = sU[rn_mask_U]
    sU_rest = sU[~rn_mask_U]

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    # ---------------------- Plot 1: P vs U ----------------------- #
    print("Plotting score distributions (P vs U)...")
    plt.figure(figsize=(8, 7))
    bins = np.linspace(0.0, 1.0, 50)

    plt.hist(sU, bins=bins, alpha=0.5, density=True, label="U (all)")
    plt.hist(sP, bins=bins, alpha=0.5, density=True, label="P (positives)")
    plt.axvline(thr, color="k", linestyle="--",
                label=f"RN threshold ≈ {thr:.3f}")
    plt.xlabel("nnPU predicted P(y=1 | x)")
    plt.ylabel("Density")
    plt.title("nnPU score distributions: P vs U")
    plt.legend()
    plt.tight_layout()

    png_path = out_prefix.with_suffix(".png")
    pdf_path = out_prefix.with_suffix(".pdf")
    plt.savefig(png_path, dpi=300)
    plt.savefig(pdf_path)
    print(f"Saved P vs U score plot to: {png_path} and {pdf_path}")
    plt.close()

    # ---------------------- Plot 2: RN vs other U ---------------- #
    print("Plotting score distributions (RN vs other U)...")
    plt.figure(figsize=(8, 7))
    bins = np.linspace(0.0, 1.0, 50)

    plt.hist(sU_RN, bins=bins, alpha=0.6, density=True, label="RN (selected negatives)")
    plt.hist(sU_rest, bins=bins, alpha=0.4, density=True, label="U (non-RN)")
    plt.axvline(thr, color="k", linestyle="--",
                label=f"RN threshold ≈ {thr:.3f}")
    plt.xlabel("nnPU predicted P(y=1 | x)")
    plt.ylabel("Density")
    plt.title("nnPU score distributions: RN vs remaining U")
    plt.legend()
    plt.tight_layout()

    png_path2 = out_prefix.with_name(out_prefix.stem + "_rn").with_suffix(".png")
    pdf_path2 = out_prefix.with_name(out_prefix.stem + "_rn").with_suffix(".pdf")
    plt.savefig(png_path2, dpi=300)
    plt.savefig(pdf_path2)
    print(f"Saved RN vs U score plot to: {png_path2} and {pdf_path2}")
    plt.close()

    print("Done.")


if __name__ == "__main__":
    main()
