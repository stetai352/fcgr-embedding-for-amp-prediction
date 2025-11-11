#!/usr/bin/env python3
import argparse, json, os, re, sys, math, unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

# pip install xgboost pyreadr pandas numpy tqdm
import xgboost as xgb
import pyreadr


def parse_args():
    p = argparse.ArgumentParser(description="PU selection (P vs RN) on FCGR features")
    p.add_argument("--json", default="data/compass_data.json", help="COMPASS JSON path")
    p.add_argument("--manifest", default="outputs/fcgr/manifest_res32_sfdefault.csv",
                   help="FCGR manifest CSV (contains mat_path)")
    p.add_argument("--out", default="outputs/pu", help="output directory (a subfolder per task is created)")
    p.add_argument("--task", choices=["antibacterial", "antifungal"], required=True,
                   help="which activity to label as Positive (others become Unlabeled)")
    p.add_argument("--res", type=int, default=32, help="FCGR resolution (res x res)")
    p.add_argument("--q_rn", type=float, default=0.05, help="quantile for RN (lower tail on U)")
    p.add_argument("--rn_min", type=int, default=50, help="minimum number of RN to pick")
    p.add_argument("--seed", type=int, default=123, help="random seed")
    return p.parse_args()


# ---------------- Labeling helpers ----------------

BACTERIA_TERMS = [
    "listeria","staphylococcus","escherichia","pseudomonas","salmonella","bacillus",
    "lactobacillus","lactococcus","enterococcus","corynebacterium","streptococcus",
    "klebsiella","acinetobacter","proteus","serratia","shigella","campylobacter",
    "vibrio","yersinia","clostridium","mycobacterium","helicobacter","neisseria"
]

FUNGI_TERMS = [
    "candida","aspergillus","cryptococcus","fusarium","trichophyton","malassezia",
    "saccharomyces","trichosporon","penicillium","rhizopus","mucor","histoplasma"
]

# keys that indicate AMP *generically*, but are UNSPECIFIC alone
GENERIC_AMP = [
    r"\bantimicrobial\b", r"\bantibiotic\b", r"\bdefen[cs]e?n?\b"
]

# explicit antibacterial
AB_KW = [
    r"\bantibacterial\b", r"\bbacteriocin\b", r"\blantibiotic\b",
    r"\banti[-\s]?gram\b", r"\bgram[-\s]?(positive|negative)\b", r"\bbacteria(l)?\b"
]

# explicit antifungal
AF_KW = [
    r"\bantifungal\b", r"\bfungicid(al|e)?\b", r"\byeast(s)?\b", r"\bfungi(c|)\b"
]

GRAM_PAT = re.compile(r"gram[-\s]?(positive|negative)", re.IGNORECASE)
ANTI_GRAM_PAT = re.compile(r"anti[-\s]?gram", re.IGNORECASE)


def to_text(x) -> str:
    """Join list/None to a single lowercase string; normalize unicode; fix common 'Gram' corruption."""
    if x is None:
        s = ""
    elif isinstance(x, list):
        s = ";".join(str(xx) for xx in x)
    else:
        s = str(x)
    # unicode normalize and lowercase
    s = unicodedata.normalize("NFKD", s).lower()

    # fix common corruptions like "grµm", "gr�m"
    s = re.sub(r"gr[\W_]*m", "gram", s)  # turns grµm / gr m → gram
    s = s.replace("anti-gram", "anti gram")  # unify
    return s


def contains_any(patterns, s: str) -> bool:
    return any(re.search(p, s, flags=re.IGNORECASE) for p in patterns)


def contains_taxa(names, s: str) -> bool:
    return any(re.search(rf"\b{re.escape(n)}\b", s) for n in names)


def is_antibacterial_evidence(activity_txt: str, target_txt: str) -> bool:
    a, t = activity_txt, target_txt
    return (
        contains_any(AB_KW, a) or
        contains_any([r"\bbacteri", r"\bgram\b"], t) or
        bool(GRAM_PAT.search(t) or ANTI_GRAM_PAT.search(a) or ANTI_GRAM_PAT.search(t)) or
        contains_taxa(BACTERIA_TERMS, t)
    )


def is_antifungal_evidence(activity_txt: str, target_txt: str) -> bool:
    a, t = activity_txt, target_txt
    return (
        contains_any(AF_KW, a) or
        contains_any([r"\bfung", r"\byeast"], t) or
        contains_taxa(FUNGI_TERMS, t)
    )


def is_generic_amp_only(activity_txt: str, target_txt: str) -> bool:
    a, t = activity_txt, target_txt
    # generic AMP words but no class-specific evidence in activity/target
    generic = contains_any(GENERIC_AMP, a) or contains_any(GENERIC_AMP, t)
    ab = is_antibacterial_evidence(a, t)
    af = is_antifungal_evidence(a, t)
    return generic and not (ab or af)


def load_json_labels(json_path: str, task: str) -> pd.DataFrame:
    with open(json_path, "r", encoding="utf-8") as f:
        jo = json.load(f)
    if "data" not in jo:
        raise ValueError("JSON has no 'data' key")
    df = pd.DataFrame(jo["data"])

    act = df.get("activity", pd.Series([None] * len(df)))
    tgt = df.get("target", pd.Series([None] * len(df)))

    act_norm = act.apply(to_text)
    tgt_norm = tgt.apply(to_text)

    if task == "antibacterial":
        is_pos = [is_antibacterial_evidence(a, t) for a, t in zip(act_norm, tgt_norm)]
    elif task == "antifungal":
        is_pos = [is_antifungal_evidence(a, t) for a, t in zip(act_norm, tgt_norm)]
    else:
        raise ValueError(f"Unsupported task: {task}")

    # antimicrobial-only becomes Unlabeled (NA); explicit positives become 1; everything else NA
    is_generic = [is_generic_amp_only(a, t) for a, t in zip(act_norm, tgt_norm)]
    label = []
    for pos, gen in zip(is_pos, is_generic):
        if pos:
            label.append(1)
        else:
            # unlabeled whether generic or not (keine belastbaren Negativen)
            label.append(pd.NA)

    labels = pd.DataFrame({
        "id": df["sequence_id"].astype(str),
        "label_init": pd.Series(label, dtype="Int64"),
        "activity_norm": act_norm,
        "target_norm": tgt_norm,
        "is_generic_amp_only": pd.Series(is_generic, dtype=bool)
    })
    return labels


# ---------------- IO helpers ----------------

def load_manifest(manifest_csv: str) -> pd.DataFrame:
    man = pd.read_csv(manifest_csv)
    ids = man["mat_path"].apply(lambda p: re.sub(r"\.rds$", "", Path(p).name))
    man = man.assign(id=ids)
    return man


def load_fcgr_vec(rds_path: str, res: int) -> np.ndarray:
    try:
        obj = pyreadr.read_r(rds_path)
    except Exception as e:
        raise RuntimeError(f"Failed to read RDS: {rds_path} :: {e}")
    df = next(iter(obj.values()))
    arr = df.to_numpy()
    if arr.ndim != 2:
        arr = np.atleast_2d(arr)
    if arr.shape != (res, res):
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


# ---------------- Main ----------------

def main():
    args = parse_args()
    np.random.seed(args.seed)

    out_dir = Path(args.out) / args.task
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Task] {args.task}")
    print(f"Reading JSON: {args.json}")
    labels = load_json_labels(args.json, task=args.task)

    print(f"Reading manifest: {args.manifest}")
    man = load_manifest(args.manifest)
    man = man.merge(labels.drop(columns=["activity_norm", "target_norm"]), on="id", how="left")

    n_all = len(man)
    n_pos = int((man["label_init"] == 1).fillna(False).sum())
    n_unl = int(man["label_init"].isna().sum())
    print(f"Found {n_all} entries in manifest ({n_pos} positive, {n_unl} unlabeled)")

    if n_pos == 0:
        print("No positives found from JSON — check labeling rules/keywords.", file=sys.stderr)
        sys.exit(1)
    if n_unl == 0:
        print("No unlabeled entries — PU not meaningful.", file=sys.stderr)
        sys.exit(1)

    P = man[man["label_init"] == 1].copy()
    U = man[man["label_init"].isna()].copy()

    # (1) Initial scoring P vs. Decoy(U)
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

    # (2) Score U → select RN
    print(f"Scoring U: {len(U)}")
    XU = make_feature_matrix(U["mat_path"].tolist(), args.res, desc="FCGR (U)")
    sU = m0.predict(xgb.DMatrix(XU))
    k_q = math.ceil(args.q_rn * len(U))
    k = max(k_q, args.rn_min, 1)
    k = min(k, len(U))
    order = np.argsort(sU)  # lowest scores first
    rn_idx = order[:k]
    RN = U.iloc[rn_idx].copy()

    rn_ids = RN["id"].tolist()
    rn_file = out_dir / "RN_ids.txt"
    with open(rn_file, "w", encoding="utf-8") as f:
        f.write("\n".join(rn_ids))
    thr = float(np.quantile(sU, args.q_rn)) if len(U) > 0 else float("nan")
    print(f"Selected RN: {len(RN)} (q={args.q_rn}, min={args.rn_min}, thresh≈{thr:.5f})")

    # (3) Splits on P vs RN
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

    mk_split(i_train).to_csv(out_dir / "train_ids.csv", index=False)
    mk_split(i_val).to_csv(out_dir / "val_ids.csv", index=False)
    mk_split(i_test).to_csv(out_dir / "test_ids.csv", index=False)

    # (4) Scores on ALL for monitoring (init model)
    all_df = man[["id", "label_init", "mat_path"]].copy()
    print(f"Scoring ALL with init model: {len(all_df)}")
    Xall = make_feature_matrix(all_df["mat_path"].tolist(), args.res, desc="FCGR (ALL)")
    sall = m0.predict(xgb.DMatrix(Xall))
    out_scores = all_df[["id", "label_init"]].copy()
    out_scores["score_init"] = sall
    out_scores["task"] = args.task
    out_scores["q_rn"] = args.q_rn
    out_scores["seed"] = args.seed
    out_scores.to_csv(out_dir / "pu_scores.csv", index=False)

    # (5) Minimal manifest drop (for provenance)
    pd.DataFrame({
        "task": [args.task],
        "res": [args.res],
        "q_rn": [args.q_rn],
        "rn_min": [args.rn_min],
        "seed": [args.seed],
        "json": [args.json],
        "manifest": [args.manifest]
    }).to_csv(out_dir / "pu_runmeta.csv", index=False)

    print("Done. Wrote:")
    print(f"  {rn_file}")
    print(f"  {out_dir/'train_ids.csv'}")
    print(f"  {out_dir/'val_ids.csv'}")
    print(f"  {out_dir/'test_ids.csv'}")
    print(f"  {out_dir/'pu_scores.csv'}")
    print(f"  {out_dir/'pu_runmeta.csv'}")


if __name__ == "__main__":
    main()
