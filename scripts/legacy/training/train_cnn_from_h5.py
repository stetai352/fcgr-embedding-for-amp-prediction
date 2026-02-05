#!/usr/bin/env python3
import argparse
from pathlib import Path
import json
import math
import random

import h5py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score, roc_curve

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader


# ------------- Repro ------------- #

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ------------- Dataset ------------- #

class FCGRAmpDataset(Dataset):
    def __init__(self, X, y, seqs):
        """
        X: numpy array (N, H, W)
        y: numpy array (N,)
        seqs: list of sequences (for reference / debugging)
        """
        self.X = X
        self.y = y
        self.seqs = seqs

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        x = self.X[idx]          # (H, W)
        x = torch.from_numpy(x).unsqueeze(0).float()  # (1, H, W)
        y = float(self.y[idx])
        y = torch.tensor(y, dtype=torch.float32)
        seq = self.seqs[idx]
        return x, y, seq


# ------------- Model ------------- #

class SmallCNN(nn.Module):
    def __init__(self, in_channels=1, num_classes=1):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),      # 32x32 -> 16x16

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),      # 16x16 -> 8x8

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),  # 8x8 -> 1x1
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x)      # (B, 128, 1, 1)
        x = x.view(x.size(0), -1) # (B, 128)
        logits = self.classifier(x)  # (B, 1)
        return logits.squeeze(1)     # (B,)


# ------------- Metrics helpers ------------- #

def safe_roc_auc(y_true, y_prob):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))

def safe_pr_auc(y_true, y_prob):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    try:
        return float(average_precision_score(y_true, y_prob))
    except Exception:
        return float("nan")

def best_thresh_youden(y_true, y_prob):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    if len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    j = tpr - fpr
    idx = int(np.argmax(j))
    v = thr[idx]
    if not np.isfinite(v):
        return 0.5
    return float(v)

def compute_metrics(y_true, y_prob, thr):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob)
    y_pred05 = (y_prob >= 0.5).astype(int)
    y_predT = (y_prob >= thr).astype(int)
    return {
        "roc_auc": safe_roc_auc(y_true, y_prob),
        "pr_auc": safe_pr_auc(y_true, y_prob),
        "acc@0.5": float(accuracy_score(y_true, y_pred05)),
        "acc@thr": float(accuracy_score(y_true, y_predT)),
        "f1@thr": float(f1_score(y_true, y_predT, zero_division=0)),
        "thr": float(thr),
    }


# ------------- Training loop ------------- #

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    all_probs = []
    all_labels = []

    for x, y, _ in loader:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)

        with torch.no_grad():
            probs = torch.sigmoid(logits)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(y.cpu().numpy())

    total_loss /= len(loader.dataset)
    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    return total_loss, all_labels, all_probs


@torch.no_grad()
def eval_one_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_probs = []
    all_labels = []

    for x, y, _ in loader:
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * x.size(0)

        probs = torch.sigmoid(logits)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(y.cpu().numpy())

    total_loss /= len(loader.dataset)
    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    return total_loss, all_labels, all_probs


# ------------- Main ------------- #

def parse_args():
    p = argparse.ArgumentParser(description="Train PyTorch CNN on FCGR P vs RN from HDF5")
    p.add_argument("--h5", default="outputs/pu/fcgr_pu.h5",
                   help="HDF5 with X (N,res,res), y (N,), seqs")
    p.add_argument("--out", default="models/cnn_pu",
                   help="Output directory for model & reports")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val_frac", type=float, default=0.15)
    p.add_argument("--test_frac", type=float, default=0.15)
    p.add_argument("--patience", type=int, default=7, help="early-stopping patience (epochs)")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Load data from H5 ---
    h5_path = Path(args.h5)
    if not h5_path.exists():
        raise FileNotFoundError(f"H5 file not found: {h5_path}")

    print(f"Opening HDF5: {h5_path}")
    with h5py.File(h5_path, "r") as hf:
        X = hf["X"][:]        # (N, res, res)
        y = hf["y"][:]        # (N,)
        seqs_raw = hf["seqs"][:]

    N, res, res2 = X.shape
    assert res == res2, "X is not square"
    print(f"N = {N}, res = {res}")
    print(f"Label counts: {(y==1).sum()} positives, {(y==0).sum()} negatives")

    seqs = [
        s.decode("utf-8") if isinstance(s, (bytes, bytearray)) else str(s)
        for s in seqs_raw
    ]

    # --- Split into train/val/test ---
    val_frac = args.val_frac
    test_frac = args.test_frac
    if val_frac + test_frac >= 1.0:
        raise ValueError("val_frac + test_frac must be < 1.0")

    # test split
    X_tmp, X_te, y_tmp, y_te, seqs_tmp, seqs_te = train_test_split(
        X, y, seqs, test_size=test_frac, random_state=args.seed, stratify=y
    )

    # val split from tmp
    val_rel = val_frac / (1.0 - test_frac)
    X_tr, X_va, y_tr, y_va, seqs_tr, seqs_va = train_test_split(
        X_tmp, y_tmp, seqs_tmp, test_size=val_rel, random_state=args.seed, stratify=y_tmp
    )

    print(f"Split sizes: train={len(y_tr)}, val={len(y_va)}, test={len(y_te)}")

    # --- Datasets / Loaders ---
    train_ds = FCGRAmpDataset(X_tr, y_tr, seqs_tr)
    val_ds   = FCGRAmpDataset(X_va, y_va, seqs_va)
    test_ds  = FCGRAmpDataset(X_te, y_te, seqs_te)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # --- Model / Loss / Optimizer ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    model = SmallCNN(in_channels=1, num_classes=1).to(device)

    # compute pos_weight for BCEWithLogitsLoss
    pos_count = float((y_tr == 1).sum())
    neg_count = float((y_tr == 0).sum())
    pos_weight = torch.tensor(neg_count / max(pos_count, 1.0), dtype=torch.float32, device=device)
    print(f"pos_weight for BCEWithLogitsLoss: {pos_weight.item():.3f}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # --- Training loop with early stopping ---
    best_val_auc = -np.inf
    best_state = None
    epochs_no_improve = 0

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_roc_auc": [],
        "val_pr_auc": [],
    }

    for epoch in range(1, args.epochs + 1):
        train_loss, ytr_all, ptr_all = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, yva_all, pva_all = eval_one_epoch(model, val_loader, criterion, device)

        val_roc = safe_roc_auc(yva_all, pva_all)
        val_pr = safe_pr_auc(yva_all, pva_all)

        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["val_roc_auc"].append(float(val_roc))
        history["val_pr_auc"].append(float(val_pr))

        print(f"Epoch {epoch:03d} | "
              f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
              f"val_roc={val_roc:.4f} | val_pr={val_pr:.4f}")

        # early stopping on ROC AUC
        if val_roc > best_val_auc + 1e-4:
            best_val_auc = val_roc
            best_state = model.state_dict()
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

    # load best weights
    if best_state is not None:
        model.load_state_dict(best_state)

    # --- Final evaluation on train/val/test ---
    train_loss, ytr_all, ptr_all = eval_one_epoch(model, train_loader, criterion, device)
    val_loss, yva_all, pva_all = eval_one_epoch(model, val_loader, criterion, device)
    test_loss, yte_all, pte_all = eval_one_epoch(model, test_loader, criterion, device)

    thr = best_thresh_youden(yva_all, pva_all)

    metrics = {
        "train": compute_metrics(ytr_all, ptr_all, thr) | {"loss": float(train_loss)},
        "val":   compute_metrics(yva_all, pva_all, thr) | {"loss": float(val_loss)},
        "test":  compute_metrics(yte_all, pte_all, thr) | {"loss": float(test_loss)},
        "threshold": thr,
        "seed": args.seed,
        "val_frac": args.val_frac,
        "test_frac": args.test_frac,
    }

    # --- Save artifacts ---
    model_path = out_dir / "cnn_model.pt"
    torch.save(model.state_dict(), model_path)

    # predictions CSV
    df_tr = pd.DataFrame({"set": "train", "label": ytr_all, "prob": ptr_all})
    df_va = pd.DataFrame({"set": "val", "label": yva_all, "prob": pva_all})
    df_te = pd.DataFrame({"set": "test", "label": yte_all, "prob": pte_all})
    preds = pd.concat([df_tr, df_va, df_te], ignore_index=True)
    preds["pred@thr"] = (preds["prob"] >= thr).astype(int)
    preds.to_csv(out_dir / "predictions.csv", index=False)

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    print("\n=== Training done ===")
    print("Val metrics:", metrics["val"])
    print("Test metrics:", metrics["test"])
    print(f"Saved model: {model_path}")
    print(f"Saved predictions: {out_dir/'predictions.csv'}")
    print(f"Saved metrics: {out_dir/'metrics.json'}")
    print(f"Saved history: {out_dir/'history.json'}")


if __name__ == "__main__":
    main()
