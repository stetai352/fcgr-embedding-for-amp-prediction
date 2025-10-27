#!/usr/bin/env python3
import argparse, json, os, re, sys, math
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

# pip install xgboost pyreadr pandas numpy tqdm
import xgboost as xgb
import pyreadr


def parse_args():
    p = argparse.ArgumentParser(description="PU selection (P vs RN) on FCGR features")
    p.add_argument("--json", default="data/compass_data.json",
                   help="COMPASS JSON path")
    p.add_argument("--manifest", default="outputs/fcgr/manifest_res32_sfdefault.csv",
                   help="FCGR manifest CSV (contains mat_path)")
    p.add_argument("--out", default="outputs/pu", help="output directory")
    p.add_argument("--res", type=int, default=32, help="FCGR resolution (res x res)")
    p.add_argument("--q_rn", type=float, default=0.05, help="quantile for RN (lower tail on U)")
    p.add_argument("--rn_min", type=int, default=50, help="minimum number of RN to pick")
    p.add_argument("--seed", type=int, default=123, help="random seed")
    return p.parse_args()


def load_json_labels(json_path: str) -> pd.DataFrame:
    with open(json_path, "r", encoding="utf-8") as f:
        jo = json.load(f)
    if "data" not in jo:
        raise ValueError("JSON has no 'data' key")
    df = pd.DataFrame(jo["data"])

    def norm_activity(x):
        if x is None:
            return ""
        if isinstance(x, list):
            x = ";".join(str(xx) for xx in x)
        return str(x).lower()

    pos_keywords = ["antibacterial", "antimicrobial", "antibiotic", "bacteriocin", "lantibiotic"]

    act = df.get("activity", pd.Series([None] * len(df)))
    act_norm = act.apply(norm_activity)
    is_pos = act_norm.apply(lambda s: any(k in s for k in pos_keywords)).astype(int)
    # 1 = sicher positiv, NA = unlabeled
    label_init = is_pos.replace({0: pd.NA})

    labels = pd.DataFrame({
        "id": df["sequence_id"].astype(str),
        "label_init": label_init
    })
    return labels


def load_manifest(manifest_csv: str) -> pd.DataFrame:
    man = pd.read_csv(manifest_csv)
    # id aus Dateiname extrahieren (…/COM00001.rds -> COM00001)
    ids = man["mat_path"].apply(lambda p: re.sub(r"\.rds$", "", Path(p).name))
    man = man.assign(id=ids)
    return man


def load_fcgr_vec(rds_path: str, res: int) -> np.ndarray:
    # pyreadr returns a dict-like: {None: DataFrame} for single object
    try:
        obj = pyreadr.read_r(rds_path)
    except Exception as e:
        raise RuntimeError(f"Failed to read RDS: {rds_path} :: {e}")
    # take first (only) object
    df = next(iter(obj.values()))
    arr = df.to_numpy()
    # safety: ensure shape is (res,res)
    if arr.ndim != 2:
        arr = np.atleast_2d(arr)
    if arr.shape != (res, res):
        # fallback: try reshape if sizes match, else raise
        if arr.size == res * res:
            arr = arr.reshape(res, res)
        else:
            raise ValueError(f"Matrix shape {arr.shape} incompatible with res={res} at {rds_path}")
    return arr.ravel().astype(np.float32)


def make_feature_matrix(paths: list[str], res: int, desc: str) -> np.ndarray:
    X = np.empty((len(paths), res * res), dtype=np.float32)
    for i, p in enumerate(tqdm(paths, desc=desc)):
        X[i, :] = load_fcgr_vec(p, res)
    return X


def main():
    args = parse_args()
    np.random.seed(args.seed)

    os.makedirs(args.out, exist_ok=True)

    print(f"Reading JSON: {args.json}")
    labels = load_json_labels(args.json)

    print(f"Reading manifest: {args.manifest}")
    man = load_manifest(args.manifest)

    # join labels into manifest
    man = man.merge(labels, on="id", how="left")

    n_all = len(man)
    n_pos = int((man["label_init"] == 1).fillna(False).sum())
    n_unl = int(man["label_init"].isna().sum())
    print(f"Found {n_all} entries in manifest ({n_pos} positive, {n_unl} unlabeled)")

    if n_pos == 0:
        print("No positives found from JSON 'activity' — adjust keywords.", file=sys.stderr)
        sys.exit(1)
    if n_unl == 0:
        print("No unlabeled entries — PU not meaningful.", file=sys.stderr)
        sys.exit(1)

    # Split into P and U (by id)
    P = man[man["label_init"] == 1].copy()
    U = man[man["label_init"].isna()].copy()

    # ---- (1) Initial scoring model: P vs subsample of U (Decoy) ----
    n_decoy = min(len(P) * 2, len(U))
    Decoy = U.sample(n=n_decoy, random_state=args.seed).copy()
    Decoy["y"] = 0
    P_ = P.copy()
    P_["y"] = 1

    X0_paths = pd.concat([P_, Decoy], ignore_index=True)["mat_path"].tolist()
    y0 = pd.concat([P_, Decoy], ignore_index=True)["y"].to_numpy(dtype=np.int32)

    print(f"Loading features for initial scoring (P + Decoy U): {len(X0_paths)}")
    X0 = make_feature_matrix(X0_paths, args.res, desc="FCGR (init)")

    d0 = xgb.DMatrix(X0, label=y0)
    params = dict(
        objective="binary:logistic",
        eval_metric="auc",
        max_depth=4,
        eta=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        seed=args.seed,
        nthread=0
    )
    m0 = xgb.train(params=params, dtrain=d0, num_boost_round=300, verbose_eval=False)

    # ---- (2) Score all U and pick Reliable Negatives (RN) ----
    print(f"Scoring U: {len(U)}")
    XU = make_feature_matrix(U["mat_path"].tolist(), args.res, desc="FCGR (U)")
    sU = m0.predict(xgb.DMatrix(XU))
    q = args.q_rn
    # choose k = max(quantile, rn_min, 1)
    k_q = math.ceil(q * len(U))
    k = max(k_q, args.rn_min, 1)
    order = np.argsort(sU)  # ascending: lowest scores first
    k = min(k, len(U))
    rn_idx = order[:k]
    RN = U.iloc[rn_idx].copy()

    # Save RN ids
    rn_ids = RN["id"].tolist()
    rn_file = Path(args.out) / "RN_ids.txt"
    with open(rn_file, "w", encoding="utf-8") as f:
        f.write("\n".join(rn_ids))
    thr = np.quantile(sU, q) if len(U) > 0 else float("nan")
    print(f"Selected RN: {len(RN)} (q={q}, min={args.rn_min}, thresh≈{thr:.5f})")

    # ---- (3) Build splits on P vs RN ----
    all_ids = np.concatenate([P_["id"].to_numpy(), RN["id"].to_numpy()])
    all_lab = np.concatenate([np.ones(len(P_), dtype=np.int32),
                              np.zeros(len(RN), dtype=np.int32)])
    idx = np.random.permutation(len(all_ids))
    n = len(idx)
    n_test = round(0.20 * n)
    n_val = round(0.15 * n)
    i_test = idx[:n_test]
    i_val = idx[n_test:n_test + n_val]
    i_train = idx[n_test + n_val:]

    def mk_split(i):
        return pd.DataFrame({"id": all_ids[i], "label": all_lab[i].astype(int)})

    out_dir = Path(args.out)
    mk_split(i_train).to_csv(out_dir / "train_ids.csv", index=False)
    mk_split(i_val).to_csv(out_dir / "val_ids.csv", index=False)
    mk_split(i_test).to_csv(out_dir / "test_ids.csv", index=False)

    # ---- (4) Save scores for monitoring (optional: on all examples using m0) ----
    # Only for transparency; these are init-scores (not final).
    all_df = man[["id", "label_init", "mat_path"]].copy()
    print(f"Scoring ALL with init model: {len(all_df)}")
    Xall = make_feature_matrix(all_df["mat_path"].tolist(), args.res, desc="FCGR (ALL)")
    sall = m0.predict(xgb.DMatrix(Xall))
    out_scores = all_df[["id", "label_init"]].copy()
    out_scores["score_init"] = sall
    out_scores.to_csv(out_dir / "pu_scores.csv", index=False)

    print("Done. Wrote:")
    print(f"  {rn_file}")
    print(f"  {out_dir/'train_ids.csv'}")
    print(f"  {out_dir/'val_ids.csv'}")
    print(f"  {out_dir/'test_ids.csv'}")
    print(f"  {out_dir/'pu_scores.csv'}")


if __name__ == "__main__":
    main()
