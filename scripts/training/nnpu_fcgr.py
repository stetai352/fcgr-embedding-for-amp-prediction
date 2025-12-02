#!/usr/bin/env python3
import argparse
import math
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim


# ------------------------- Model definition ------------------------- #

class MLP(nn.Module):
    """Simple MLP classifier for flattened FCGR."""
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
        return self.net(x).squeeze(-1)  # (B,)


# ------------------------- Utility: predict_proba ------------------------- #

def predict_proba(model, X, device="cpu", batch_size=4096):
    """
    Predict P(y=1|x) for X using sigmoid(model(x)).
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


# ------------------------- Elkan–Noto π estimation ------------------------- #

def estimate_pi_elkan_noto(
    X_P,
    X_U,
    device="cpu",
    epochs=10,
    batch_size=256,
    lr=1e-3,
):
    """
    Estimate class prior pi using Elkan–Noto method.

    Train a classifier to distinguish:
      s = 1  for labeled positives (P)
      s = 0  for unlabeled samples (U)

    Then:
      c  = E_P[ P(s=1 | x) ]
      mu = E_U[ P(s=1 | x) ]
      pi = mu / c
    """
    nP, D = X_P.shape
    nU = X_U.shape[0]

    print("Estimating class prior pi with Elkan–Noto...")
    print(f"  P samples: {nP}, U samples: {nU}")

    # classifier for s = 1 (labeled positive) vs s = 0 (unlabeled)
    model = MLP(input_dim=D).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss()

    X_P_t = torch.from_numpy(X_P).float().to(device)
    X_U_t = torch.from_numpy(X_U).float().to(device)

    steps_per_epoch = max(nP, nU) // batch_size + 1
    half_bs = max(batch_size // 2, 1)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for _ in range(steps_per_epoch):
            idx_p = torch.randint(0, nP, (half_bs,), device=device)
            idx_u = torch.randint(0, nU, (half_bs,), device=device)

            x_p = X_P_t[idx_p]
            x_u = X_U_t[idx_u]

            x = torch.cat([x_p, x_u], dim=0)
            y = torch.cat([
                torch.ones(half_bs, device=device),
                torch.zeros(half_bs, device=device),
            ], dim=0)

            opt.zero_grad()
            logits = model(x)
            loss = bce(logits, y)
            loss.backward()
            opt.step()

            running_loss += loss.item()

        avg_loss = running_loss / steps_per_epoch
        print(f"[Elkan–Noto Epoch {epoch:03d}] loss = {avg_loss:.4f}")

    # After training, estimate c and mu
    print("Computing probabilities for Elkan–Noto π estimation...")
    prob_P = predict_proba(model, X_P, device=device, batch_size=batch_size)
    prob_U = predict_proba(model, X_U, device=device, batch_size=batch_size)

    c_hat = prob_P.mean()   # E_P[P(s=1|x)]
    mu_hat = prob_U.mean()  # E_U[P(s=1|x)]

    eps = 1e-8
    pi_hat = mu_hat / max(c_hat, eps)
    pi_hat = float(np.clip(pi_hat, 1e-6, 1.0 - 1e-6))

    print(f"Elkan–Noto estimates: c ≈ {c_hat:.6f}, mu ≈ {mu_hat:.6f}")
    print(f"Estimated class prior pi ≈ {pi_hat:.6f}")

    return pi_hat


# ------------------------- nnPU training ------------------------- #

def train_nnpu(
    X_P,
    X_U,
    pi,
    epochs=30,
    batch_size=256,
    lr=1e-3,
    device="cpu",
    print_every=1,
):
    """
    X_P: numpy array (nP, D), positives
    X_U: numpy array (nU, D), unlabeled
    pi: positive class prior (float in (0,1])
    """

    nP, D = X_P.shape
    nU = X_U.shape[0]

    model = MLP(input_dim=D).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    X_P_t = torch.from_numpy(X_P).float().to(device)
    X_U_t = torch.from_numpy(X_U).float().to(device)

    steps_per_epoch = max(nP, nU) // batch_size + 1

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for _ in range(steps_per_epoch):
            # sample with replacement from P and U
            idx_p = torch.randint(0, nP, (batch_size,), device=device)
            idx_u = torch.randint(0, nU, (batch_size,), device=device)

            x_p = X_P_t[idx_p]
            x_u = X_U_t[idx_u]

            opt.zero_grad()

            logits_p = model(x_p)  # (B,)
            logits_u = model(x_u)  # (B,)

            # labels
            y_p1 = torch.ones_like(logits_p)
            y_p0 = torch.zeros_like(logits_p)
            y_u0 = torch.zeros_like(logits_u)

            # positive risk
            loss_pos = pi * bce(logits_p, y_p1).mean()

            # unbiased negative risk estimate
            loss_u = bce(logits_u, y_u0).mean()
            loss_p_as_neg = bce(logits_p, y_p0).mean()
            loss_neg = loss_u - pi * loss_p_as_neg

            # nnPU clamp: if negative risk < 0, ignore it
            if loss_neg.item() < 0:
                loss = loss_pos
            else:
                loss = loss_pos + loss_neg

            loss.backward()
            opt.step()

            running_loss += loss.item()

        if (epoch % print_every) == 0:
            avg_loss = running_loss / steps_per_epoch
            print(f"[Epoch {epoch:03d}] nnPU loss = {avg_loss:.4f}")

    return model


# ------------------------- CLI & main ------------------------- #

def parse_args():
    p = argparse.ArgumentParser(
        description="nnPU classifier on FCGR HDF5: y=1 positives, y=0 unlabeled. "
                    "Select reliable negatives (RN) from U and write new HDF5."
    )
    p.add_argument("--h5_in", default="outputs/fcgr/fcgr_kaos.h5",
                   help="Input HDF5 with datasets X (N,res,res), y (N,), seqs (N,)")
    p.add_argument("--out_dir", default="outputs/nnPU",
                   help="Directory to store nnPU output HDF5/CSV")
    p.add_argument("--model_dir", default="outputs/model",
                   help="Directory to store trained nnPU model (.pt)")
    p.add_argument("--q_rn", type=float, default=0.05,
                   help="Quantile on unlabeled nnPU scores to select RN (lower tail)")
    p.add_argument("--rn_min", type=int, default=50,
                   help="Minimum number of RN to pick")
    p.add_argument("--pi", type=float, default=None,
                   help="Positive class prior. If None, estimated via Elkan–Noto.")
    p.add_argument("--epochs", type=int, default=30,
                   help="Number of nnPU training epochs")
    p.add_argument("--batch_size", type=int, default=256,
                   help="Batch size for nnPU training")
    p.add_argument("--lr", type=float, default=1e-3,
                   help="Learning rate for nnPU training")
    p.add_argument("--pi_est_epochs", type=int, default=10,
                   help="Epochs for Elkan–Noto π estimation classifier")
    p.add_argument("--pi_est_batch_size", type=int, default=256,
                   help="Batch size for Elkan–Noto π estimation classifier")
    p.add_argument("--seed", type=int, default=123,
                   help="Random seed")
    p.add_argument("--device", default=None,
                   help="Device: 'cuda', 'cpu', or None (auto)")
    return p.parse_args()


def main():
    args = parse_args()

    # set seeds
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

    h5_in = Path(args.h5_in)
    out_dir = Path(args.out_dir)
    model_dir = Path(args.model_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    print(f"Opening HDF5: {h5_in}")
    with h5py.File(h5_in, "r") as hf_in:
        X_h5 = hf_in["X"]          # (N, res, res)
        y = hf_in["y"][:]          # (N,)
        seqs_raw = hf_in["seqs"][:]

        # decode seqs to Python strings
        seqs = [
            s.decode("utf-8") if isinstance(s, (bytes, bytearray)) else str(s)
            for s in seqs_raw
        ]

        N, res, res2 = X_h5.shape
        assert res == res2, "X is not square (res,res)"

        print(f"N = {N}, res = {res}")
        print(f"Label counts: {(y == 1).sum()} positives, {(y == 0).sum()} unlabeled")

        idx_P = np.where(y == 1)[0]
        idx_U = np.where(y == 0)[0]

        if len(idx_P) == 0:
            raise RuntimeError("No positives (y==1) found in HDF5.")
        if len(idx_U) == 0:
            raise RuntimeError("No unlabeled (y==0) found in HDF5.")

        print(f"P: {len(idx_P)}   U: {len(idx_U)}")

        # Flatten FCGR
        print("Flattening FCGR matrices...")
        X_flat = X_h5[:].reshape(N, res * res).astype(np.float32)

        X_P = X_flat[idx_P]
        X_U = X_flat[idx_U]

        # ---------------------- Class prior π ---------------------- #
        if args.pi is None:
            pi = estimate_pi_elkan_noto(
                X_P=X_P,
                X_U=X_U,
                device=device,
                epochs=args.pi_est_epochs,
                batch_size=args.pi_est_batch_size,
                lr=args.lr,
            )
            print(f"pi not provided; using Elkan–Noto estimate pi ≈ {pi:.6f}")
        else:
            pi = float(args.pi)
            print(f"Using provided pi = {pi:.4f}")

        if not (0.0 < pi <= 1.0):
            raise ValueError(f"pi must be in (0,1], got {pi}")

        # ---------------------- Train nnPU model ---------------------- #
        print("Training nnPU classifier...")
        model = train_nnpu(
            X_P=X_P,
            X_U=X_U,
            pi=pi,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=device,
            print_every=1,
        )

        # Save model
        model_path = model_dir / "nnpu_fcgr.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "input_dim": X_flat.shape[1],
                "pi": pi,
            },
            model_path,
        )
        print(f"Saved nnPU model to: {model_path}")

        # ---------------------- Score unlabeled U --------------------- #
        print(f"Scoring unlabeled U: {len(idx_U)}")
        sU = predict_proba(model, X_U, device=device)  # higher = more positive-like

        # lower tail → reliable negatives (RN)
        k_q = math.ceil(args.q_rn * len(idx_U))
        k = max(k_q, args.rn_min, 1)
        k = min(k, len(idx_U))

        order = np.argsort(sU)  # ascending probability
        rn_local = order[:k]
        idx_RN = idx_U[rn_local]

        thr_approx = np.quantile(sU, args.q_rn)
        print(
            f"Selected RN: {len(idx_RN)} "
            f"(q={args.q_rn}, rn_min={args.rn_min}, prob_thr≈{thr_approx:.5f})"
        )

        # ---------------------- Build new dataset --------------------- #
        idx_keep = np.concatenate([idx_P, idx_RN])
        y_keep = np.concatenate([
            np.ones(len(idx_P), dtype=np.int8),
            np.zeros(len(idx_RN), dtype=np.int8)
        ])

        # sort indices for h5py
        order_keep = np.argsort(idx_keep)
        idx_keep_sorted = idx_keep[order_keep]
        y_new = y_keep[order_keep]
        seqs_new = [seqs[i] for i in idx_keep_sorted]

        X_new = X_h5[idx_keep_sorted]  # (M, res, res)

        print(f"New dataset: M = {len(idx_keep_sorted)} "
              f"({(y_new == 1).sum()} positives, {(y_new == 0).sum()} negatives)")

        # ---------------------- Save new HDF5/CSV --------------------- #
        base_name = h5_in.stem + "_nnpu"
        h5_out = out_dir / f"{base_name}.h5"
        csv_out = out_dir / f"{base_name}.csv"

        print(f"Writing new HDF5: {h5_out}")
        with h5py.File(h5_out, "w") as hf_out:
            hf_out.create_dataset("X", data=X_new, dtype=np.float32)
            hf_out.create_dataset("y", data=y_new, dtype=np.int8)
            hf_out.create_dataset("seqs", data=np.array(seqs_new, dtype=h5py.string_dtype()))
            hf_out.create_dataset("orig_idx", data=idx_keep_sorted, dtype=np.int64)

        df_meta = pd.DataFrame({
            "orig_idx": idx_keep_sorted,
            "seq": seqs_new,
            "label": y_new.astype(int)
        })
        df_meta.to_csv(csv_out, index=False)
        print(f"Wrote metadata CSV: {csv_out}")

    print("Done.")


if __name__ == "__main__":
    main()
