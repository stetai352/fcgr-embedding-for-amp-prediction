#!/usr/bin/env python3
import argparse, json, re
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import pyreadr
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    roc_curve, accuracy_score, f1_score
)

# ------------------------ Args ------------------------ #
def parse_args():
    p = argparse.ArgumentParser(description="Train final XGBoost model on PU splits (P vs RN)")
    p.add_argument("--manifest", required=True, help="FCGR manifest CSV (must contain mat_path)")
    p.add_argument("--splits_dir", required=True, help="Directory with train_ids.csv / val_ids.csv / test_ids.csv")
    p.add_argument("--res", type=int, default=32, help="FCGR resolution (res x res)")
    p.add_argument("--out", default="outputs/model", help="Output directory for model & reports")
    p.add_argument("--seed", type=int, default=123, help="Random seed")
    # XGB params
    p.add_argument("--max_depth", type=int, default=4)
    p.add_argument("--eta", type=float, default=0.1)
    p.add_argument("--subsample", type=float, default=0.8)
    p.add_argument("--colsample_bytree", type=float, default=0.8)
    p.add_argument("--nrounds", type=int, default=2000, help="Max boosting rounds (with early stopping)")
    p.add_argument("--early_stopping_rounds", type=int, default=50)
    # Fallback-Val
    p.add_argument("--val_size_from_train", type=float, default=0.15,
                   help="if provided val is single-class, create a stratified pseudo-val of this size from train")
    return p.parse_args()

# ------------------------ IO helpers ------------------------ #
def load_manifest(manifest_csv: str) -> pd.DataFrame:
    man = pd.read_csv(manifest_csv)
    if "mat_path" not in man.columns:
        raise ValueError("manifest must contain a 'mat_path' column")
    ids = man["mat_path"].apply(lambda p: re.sub(r"\.rds$", "", Path(p).name))
    man = man.assign(id=ids.astype(str))
    return man[["id", "mat_path"]]

def load_split_csv(path: Path, name: str) -> pd.DataFrame:
    f = path / f"{name}_ids.csv"
    df = pd.read_csv(f)
    if not {"id", "label"} <= set(df.columns):
        raise ValueError(f"{f} must have columns: id,label")
    df["id"] = df["id"].astype(str)
    df["label"] = df["label"].astype(int)
    df["set"] = name
    return df[["id", "label", "set"]]

def load_fcgr_vec_rds(rds_path: str, res: int) -> np.ndarray:
    obj = pyreadr.read_r(rds_path)
    df = next(iter(obj.values()))
    arr = df.to_numpy()
    if arr.ndim != 2:
        arr = np.atleast_2d(arr)
    if arr.shape != (res, res):
        if arr.size == res * res:
            arr = arr.reshape(res, res)
        else:
            raise ValueError(f"Incompatible shape {arr.shape} for res={res} at {rds_path}")
    return arr.ravel().astype(np.float32)

def build_feature_matrix(paths: list[str], res: int, desc: str) -> np.ndarray:
    X = np.empty((len(paths), res * res), dtype=np.float32)
    for i, p in enumerate(tqdm(paths, desc=desc)):
        X[i, :] = load_fcgr_vec_rds(p, res)
    return X

# ------------------------ Metrics & Thresholding ------------------------ #
def safe_roc_auc(y_true, y_prob):
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))

def safe_pr_auc(y_true, y_prob):
    try:
        return float(average_precision_score(y_true, y_prob))
    except Exception:
        return float("nan")

def best_thresh_youden(y_true: np.ndarray, y_prob: np.ndarray):
    if len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    j = tpr - fpr
    i = int(np.argmax(j))
    v = thr[i]
    if not np.isfinite(v):
        return 0.5
    return float(v)

def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, thr: float):
    y_pred05 = (y_prob >= 0.5).astype(int)
    y_predT  = (y_prob >= thr).astype(int)
    return {
        "roc_auc": safe_roc_auc(y_true, y_prob),
        "pr_auc": safe_pr_auc(y_true, y_prob),
        "acc@0.5": float(accuracy_score(y_true, y_pred05)),
        "acc@thr": float(accuracy_score(y_true, y_predT)),
        "f1@thr": float(f1_score(y_true, y_predT, zero_division=0)),
        "thr": float(thr),
    }

# ------------------------ Main ------------------------ #
def main():
    args = parse_args()
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Load manifest & splits
    man = load_manifest(args.manifest)
    sd = Path(args.splits_dir)
    tr = load_split_csv(sd, "train")
    va = load_split_csv(sd, "val")
    te = load_split_csv(sd, "test")

    all_splits = pd.concat([tr, va, te], ignore_index=True)
    all_splits = all_splits.merge(man, on="id", how="left")
    if all_splits["mat_path"].isna().any():
        missing = all_splits[all_splits["mat_path"].isna()]["id"].tolist()
        raise FileNotFoundError(f"{len(missing)} ids not found in manifest (e.g. {missing[:5]})")

    uniq = all_splits[["id", "mat_path"]].drop_duplicates().reset_index(drop=True)
    id2row = {i: r for r, i in enumerate(uniq["id"].tolist())}

    X_all = build_feature_matrix(uniq["mat_path"].tolist(), args.res, desc=f"FCGR ({len(uniq)} unique)")
    def rows_for(df): return np.array([id2row[i] for i in df["id"]], dtype=int)

    X_tr, y_tr = X_all[rows_for(tr)], tr["label"].to_numpy()
    X_va, y_va = X_all[rows_for(va)], va["label"].to_numpy()
    X_te, y_te = X_all[rows_for(te)], te["label"].to_numpy()

    # 2) Ensure val has both classes; otherwise create pseudo-val from train (stratified)
    use_fallback_val = len(np.unique(y_va)) < 2
    if use_fallback_val:
        print("[warn] Provided val-set is single-class or empty; creating a stratified pseudo-val from train.")
        X_tr, X_va, y_tr, y_va = train_test_split(
            X_tr, y_tr, test_size=args.val_size_from_train, random_state=args.seed, stratify=y_tr
        )

    # Optional: scale_pos_weight for imbalance in TRAIN
    n_pos = int((y_tr == 1).sum()); n_neg = int((y_tr == 0).sum())
    spw = n_neg / max(n_pos, 1) if n_pos > 0 else 1.0

    # 3) Train XGB with early stopping on Val
    dtr = xgb.DMatrix(X_tr, label=y_tr)
    dva = xgb.DMatrix(X_va, label=y_va)

    params = dict(
        objective="binary:logistic",
        eval_metric=["auc", "aucpr"],
        max_depth=args.max_depth,
        eta=args.eta,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        tree_method="hist",
        scale_pos_weight=spw,
        seed=args.seed,
    )
    evals = [(dtr, "train"), (dva, "val")]
    booster = xgb.train(
        params=params,
        dtrain=dtr,
        num_boost_round=args.nrounds,
        evals=evals,
        early_stopping_rounds=args.early_stopping_rounds,
        verbose_eval=50
    )

    # 4) Robust ntree_limit via best_iteration fallback
    best_iter = getattr(booster, "best_iteration", None)
    if best_iter is not None:
        best_ntree = int(best_iter + 1)
    else:
        best_ntree = booster.num_boosted_rounds()

    # 5) Predict (use iteration_range)
    ytr_prob = booster.predict(dtr, iteration_range=(0, best_ntree))
    yva_prob = booster.predict(dva, iteration_range=(0, best_ntree))
    yte_prob = booster.predict(xgb.DMatrix(X_te), iteration_range=(0, best_ntree))

    # 6) Threshold on Val (Youden J)
    thr = best_thresh_youden(y_va, yva_prob)

    # 7) Metrics
    metrics = {
        "train": compute_metrics(y_tr, ytr_prob, thr),
        "val":   compute_metrics(y_va, yva_prob, thr),
        "test":  compute_metrics(y_te, yte_prob, thr),
        "best_ntree_limit": best_ntree,
        "scale_pos_weight": spw,
        "params": params
    }

    # 8) Save artifacts
    model_path = out_dir / "xgb_model.json"
    booster.save_model(model_path.as_posix())

    preds = pd.concat([
        pd.DataFrame({"id": tr["id"], "set": "train", "label": y_tr, "prob": ytr_prob}),
        pd.DataFrame({"id": va["id"] if not use_fallback_val else ["<pseudo>"] * len(y_va),
                      "set": "val", "label": y_va, "prob": yva_prob}),
        pd.DataFrame({"id": te["id"], "set": "test", "label": y_te, "prob": yte_prob}),
    ], ignore_index=True)
    preds["pred@thr"] = (preds["prob"] >= thr).astype(int)
    preds.to_csv(out_dir / "predictions.csv", index=False)

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    fi = booster.get_score(importance_type="gain")
    pd.DataFrame(sorted(fi.items(), key=lambda x: x[1], reverse=True),
                 columns=["feature", "gain"]).to_csv(out_dir / "feature_importance_gain.csv", index=False)

    print("\n=== Training done ===")
    print(f"Best ntree_limit: {best_ntree}")
    print("Val metrics:", metrics["val"])
    print("Test metrics:", metrics["test"])
    print(f"Saved: {model_path}")
    print(f"Saved: {out_dir/'predictions.csv'}")
    print(f"Saved: {out_dir/'metrics.json'}")
    print(f"Saved: {out_dir/'feature_importance_gain.csv'}")

if __name__ == "__main__":
    main()
