#!/usr/bin/env python3
import argparse
import math
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import xgboost as xgb


def parse_args():
    p = argparse.ArgumentParser(
        description="PU selection on FCGR HDF5: y=1 positives, y=0 unlabeled. "
                    "Produces new H5 with P vs RN (negatives)."
    )
    p.add_argument("--h5_in", default="outputs/fcgr/fcgr_kaos.h5",
                   help="Input HDF5 with datasets X (N,res,res), y (N,), seqs (N,)")
    p.add_argument("--h5_out", default="outputs/fcgr/fcgr_pu.h5",
                   help="Output HDF5 with only P and RN, labels 1/0 = pos/neg")
    p.add_argument("--q_rn", type=float, default=0.05,
                   help="quantile on unlabeled scores to select RN (lower tail)")
    p.add_argument("--rn_min", type=int, default=50,
                   help="minimum number of RN to pick")
    p.add_argument("--seed", type=int, default=123,
                   help="random seed")
    p.add_argument("--num_round", type=int, default=300,
                   help="XGBoost boosting rounds")
    return p.parse_args()


def main():
    args = parse_args()
    np.random.seed(args.seed)

    h5_in = Path(args.h5_in)
    h5_out = Path(args.h5_out)
    h5_out.parent.mkdir(parents=True, exist_ok=True)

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

        # P = positives, U = unlabeled (for PU)
        idx_P = np.where(y == 1)[0]
        idx_U = np.where(y == 0)[0]

        if len(idx_P) == 0:
            raise RuntimeError("No positives (y==1) found in HDF5.")
        if len(idx_U) == 0:
            raise RuntimeError("No unlabeled (y==0) found in HDF5.")

        print(f"P: {len(idx_P)}   U: {len(idx_U)}")

        # Flatten entire X once (simple; may be memory-heavy but OK for res=32)
        print("Flattening FCGR matrices...")
        X_flat = X_h5[:].reshape(N, res * res).astype(np.float32)

        # ---------- (1) Train initial model: P vs random subset of U as decoy ----------
        n_decoy = min(len(idx_P) * 2, len(idx_U))
        decoy_idx = np.random.choice(idx_U, size=n_decoy, replace=False)

        idx_train = np.concatenate([idx_P, decoy_idx])
        y_train = np.concatenate([
            np.ones(len(idx_P), dtype=np.int32),
            np.zeros(len(decoy_idx), dtype=np.int32)
        ])

        X0 = X_flat[idx_train]
        print(f"Training XGBoost on P({len(idx_P)}) + DecoyU({len(decoy_idx)}) = {len(X0)}")

        d0 = xgb.DMatrix(X0, label=y_train)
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
        m0 = xgb.train(params=params, dtrain=d0,
                       num_boost_round=args.num_round, verbose_eval=False)

        # ---------- (2) Score all unlabeled U ----------
        print(f"Scoring unlabeled U: {len(idx_U)}")
        XU = X_flat[idx_U]
        sU = m0.predict(xgb.DMatrix(XU))  # probabilities (higher = more positive-like)

        # lower tail → reliable negatives (RN)
        k_q = math.ceil(args.q_rn * len(idx_U))
        k = max(k_q, args.rn_min, 1)
        k = min(k, len(idx_U))
        order = np.argsort(sU)  # ascending score
        rn_local = order[:k]
        idx_RN = idx_U[rn_local]

        print(f"Selected RN: {len(idx_RN)} "
              f"(q={args.q_rn}, rn_min={args.rn_min}, score_thr≈{np.quantile(sU, args.q_rn):.5f})")

        # ---------- (3) Build new dataset with only P and RN ----------
        idx_keep = np.concatenate([idx_P, idx_RN])

        # labels in the same order as idx_keep
        y_keep = np.concatenate([
            np.ones(len(idx_P), dtype=np.int8),
            np.zeros(len(idx_RN), dtype=np.int8)
        ])

        # h5py requires indices in increasing order for fancy indexing
        order = np.argsort(idx_keep)
        idx_keep_sorted = idx_keep[order]
        y_new = y_keep[order]
        seqs_new = [seqs[i] for i in idx_keep_sorted]

        X_new = X_h5[idx_keep_sorted]  # (M, res, res)

        print(f"New dataset: M = {len(idx_keep_sorted)} "
              f"({(y_new == 1).sum()} positives, {(y_new == 0).sum()} negatives)")

        # ---------- (4) Save new HDF5 ----------
        print(f"Writing new HDF5: {h5_out}")
        with h5py.File(h5_out, "w") as hf_out:
            hf_out.create_dataset("X", data=X_new, dtype=np.float32)
            hf_out.create_dataset("y", data=y_new, dtype=np.int8)
            hf_out.create_dataset("seqs", data=np.array(seqs_new, dtype=h5py.string_dtype()))
            # optional: store original indices (for traceability)
            hf_out.create_dataset("orig_idx", data=idx_keep_sorted, dtype=np.int64)

        # ---------- (5) Also write simple CSV with IDs and labels ----------
        meta_csv = h5_out.with_suffix(".csv")
        df_meta = pd.DataFrame({
            "orig_idx": idx_keep_sorted,
            "seq": seqs_new,
            "label": y_new.astype(int)
        })
        df_meta.to_csv(meta_csv, index=False)
        print(f"Wrote metadata CSV: {meta_csv}")

    print("Done.")


if __name__ == "__main__":
    main()
