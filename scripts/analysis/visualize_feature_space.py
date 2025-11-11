#!/usr/bin/env python3
import argparse, re
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

# plotting
import matplotlib.pyplot as plt

# embeddings (use UMAP if available; else t-SNE; else PCA)
try:
    import umap
    HAVE_UMAP = True
except Exception:
    HAVE_UMAP = False

from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# read RDS FCGR
import pyreadr


def parse_args():
    p = argparse.ArgumentParser(description="Visualize FCGR feature space (P vs RN vs U)")
    p.add_argument("--pu_dir", required=True,
                   help="PU output dir containing pu_scores.csv and RN_ids.txt (e.g. outputs/pu/antibacterial)")
    p.add_argument("--manifest", required=True,
                   help="FCGR manifest CSV (with mat_path; id inferred from filename)")
    p.add_argument("--res", type=int, default=32, help="FCGR resolution (res x res)")
    p.add_argument("--out", default=None, help="Output directory for plots & embeddings (default: <pu_dir>/viz)")
    p.add_argument("--sample", type=int, default=0,
                   help="Optional: randomly subsample N points for speed (0 = all)")
    p.add_argument("--seed", type=int, default=123, help="Random seed")
    return p.parse_args()


def load_manifest(manifest_csv: str) -> pd.DataFrame:
    man = pd.read_csv(manifest_csv)
    if "mat_path" not in man.columns:
        raise ValueError("manifest must contain a 'mat_path' column")
    ids = man["mat_path"].apply(lambda p: re.sub(r"\.rds$", "", Path(p).name))
    man = man.assign(id=ids.astype(str))
    return man[["id", "mat_path"]]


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


def build_feature_matrix(paths: list[str], res: int, desc: str, seed: int, sample_n: int = 0):
    rng = np.random.RandomState(seed)
    idx = np.arange(len(paths))
    if sample_n and sample_n < len(paths):
        idx = rng.choice(idx, size=sample_n, replace=False)
        paths = [paths[i] for i in idx]
    X = np.empty((len(paths), res * res), dtype=np.float32)
    for i, p in enumerate(tqdm(paths, desc=desc)):
        X[i, :] = load_fcgr_vec_rds(p, res)
    return X, idx


def choose_embedder(n_samples: int):
    """Return a callable: fit_transform(X) -> (n,2) using UMAP if available, else t-SNE, else PCA."""
    if HAVE_UMAP:
        reducer = umap.UMAP(n_neighbors=min(30, max(5, n_samples // 100)),
                            min_dist=0.1, n_components=2, random_state=42)
        return reducer.fit_transform, "umap"
    # Fallbacks:
    if n_samples > 2000:
        reducer = PCA(n_components=2, random_state=42)
        return reducer.fit_transform, "pca"
    reducer = TSNE(n_components=2, perplexity=min(30, max(5, n_samples // 50)), random_state=42, init="pca")
    return reducer.fit_transform, "tsne"


def main():
    args = parse_args()
    pu_dir = Path(args.pu_dir)
    out_dir = Path(args.out) if args.out else pu_dir / "viz"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Load PU scores and RN IDs
    scores_path = pu_dir / "pu_scores.csv"
    rn_path = pu_dir / "RN_ids.txt"

    if not scores_path.exists():
        raise FileNotFoundError(f"pu_scores.csv not found at {scores_path}")
    if not rn_path.exists():
        raise FileNotFoundError(f"RN_ids.txt not found at {rn_path}")

    df_scores = pd.read_csv(scores_path)
    df_scores["id"] = df_scores["id"].astype(str)

    rn_ids = [line.strip() for line in rn_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rn_set = set(rn_ids)

    # 2) Merge with manifest to get mat_path
    man = load_manifest(args.manifest)
    df = df_scores.merge(man, on="id", how="left")
    if df["mat_path"].isna().any():
        miss = df[df["mat_path"].isna()]["id"].tolist()[:10]
        raise FileNotFoundError(f"{df['mat_path'].isna().sum()} ids missing in manifest, e.g. {miss}")

    # 3) Build label for visualization: P / RN / U
    # label_init: 1 = positive, NA = unlabeled
    lbl = []
    for _id, li in zip(df["id"], df["label_init"]):
        if pd.notna(li) and int(li) == 1:
            lbl.append("P")
        elif _id in rn_set:
            lbl.append("RN")
        else:
            lbl.append("U")
    df["PU_label"] = lbl

    # 4) Optional subsample to speed up
    # We need to keep mapping from selected indices -> df rows
    all_paths = df["mat_path"].tolist()
    X, keep_idx = build_feature_matrix(all_paths, args.res, desc=f"Load FCGR (res={args.res})", seed=args.seed, sample_n=args.sample)
    df_sub = df.iloc[keep_idx].reset_index(drop=True)

    # 5) Standardize, embed
    scaler = StandardScaler()
    Xz = scaler.fit_transform(X)
    embed_fn, method = choose_embedder(len(df_sub))
    emb = embed_fn(Xz)  # shape (n,2)
    emb = np.asarray(emb)
    df_emb = df_sub.copy()
    df_emb["emb_x"] = emb[:, 0]
    df_emb["emb_y"] = emb[:, 1]

    # 6) Save embedding table
    df_emb[["id", "PU_label", "label_init", "score_init", "emb_x", "emb_y"]].to_csv(out_dir / f"embedding_{method}.csv", index=False)

    # 7) Plot A: color by PU label (P / RN / U)
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = {"P": "#d62728", "RN": "#1f77b4", "U": "#7f7f7f"}  # red, blue, gray
    alphas = {"P": 0.9, "RN": 0.9, "U": 0.25}

    for k in ["U", "RN", "P"]:  # plot U first so P/RN are on top
        m = df_emb["PU_label"] == k
        ax.scatter(df_emb.loc[m, "emb_x"], df_emb.loc[m, "emb_y"],
                   s=12 if k == "U" else 22, alpha=alphas[k], label=k, edgecolor="none",
                   c=colors[k])
    ax.set_title(f"FCGR {method.upper()} embedding — colored by PU label")
    ax.set_xlabel("dim 1"); ax.set_ylabel("dim 2")
    ax.legend(title="Label")
    plt.tight_layout()
    fig.savefig(out_dir / f"embedding_{method}_by_label.png", dpi=180)
    plt.close(fig)

    # 8) Plot B: color by score_init (continuous)
    fig, ax = plt.subplots(figsize=(9, 7))
    sc = ax.scatter(df_emb["emb_x"], df_emb["emb_y"],
                    s=14, c=df_emb["score_init"], cmap="coolwarm", alpha=0.9, edgecolor="none")
    ax.set_title(f"FCGR {method.upper()} embedding — colored by score_init")
    ax.set_xlabel("dim 1"); ax.set_ylabel("dim 2")
    cb = plt.colorbar(sc, ax=ax)
    cb.set_label("score_init")
    plt.tight_layout()
    fig.savefig(out_dir / f"embedding_{method}_by_score.png", dpi=180)
    plt.close(fig)

    # 9) Tiny text report
    counts = df["PU_label"].value_counts().to_dict()
    print(f"[ok] Embedding method: {method}")
    print(f"[ok] Points visualized: {len(df_sub)} (sample={args.sample or 'all'})")
    print(f"[ok] Label counts (full set): {counts}")
    print(f"[ok] Wrote: {out_dir / f'embedding_{method}.csv'}")
    print(f"[ok] Wrote: {out_dir / f'embedding_{method}_by_label.png'}")
    print(f"[ok] Wrote: {out_dir / f'embedding_{method}_by_score.png'}")


if __name__ == "__main__":
    main()
