#!/usr/bin/env python3
import argparse, re
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import matplotlib.pyplot as plt
import pyreadr


# ---------------- CLI ----------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Vergleiche mittlere FCGR-Bilder: P vs RN (optional U)"
    )
    p.add_argument("--pu_dir", required=True,
                   help="PU-Output-Ordner mit pu_scores.csv & RN_ids.txt (z.B. outputs/pu/antibacterial)")
    p.add_argument("--manifest", required=True,
                   help="FCGR-Manifest CSV (Spalte: mat_path; id wird aus Dateiname extrahiert)")
    p.add_argument("--res", type=int, default=32, help="FCGR-Auflösung (res x res)")
    p.add_argument("--out", default=None, help="Ausgabeordner (default: <pu_dir>/fcgr_avg)")
    p.add_argument("--include_u", action="store_true",
                   help="auch Durchschnitt für U (unlabeled) berechnen")
    p.add_argument("--per_image_norm", action="store_true",
                   help="jedes FCGR-Bild vor dem Mittelwert auf Summe=1 normalisieren (neutralisiert Längeneffekt)")
    p.add_argument("--sample_per_group", type=int, default=0,
                   help="optional: zufälliges Subsample pro Gruppe für Speed (0=alle)")
    p.add_argument("--seed", type=int, default=123)
    return p.parse_args()


# -------------- IO helpers --------------
def load_manifest(manifest_csv: str) -> pd.DataFrame:
    man = pd.read_csv(manifest_csv)
    if "mat_path" not in man.columns:
        raise ValueError("manifest must contain column 'mat_path'")
    ids = man["mat_path"].apply(lambda p: re.sub(r"\.rds$", "", Path(p).name))
    man = man.assign(id=ids.astype(str))
    return man[["id", "mat_path"]]


def load_fcgr_matrix_rds(path: str, res: int) -> np.ndarray:
    obj = pyreadr.read_r(path)
    df = next(iter(obj.values()))
    arr = df.to_numpy()
    if arr.ndim != 2:
        arr = np.atleast_2d(arr)
    if arr.shape != (res, res):
        if arr.size == res * res:
            arr = arr.reshape(res, res)
        else:
            raise ValueError(f"Incompatible shape {arr.shape} for res={res} at {path}")
    return arr.astype(np.float32)


def stack_average(paths: list[str], res: int, per_image_norm: bool, desc: str) -> tuple[np.ndarray, int]:
    """returns (mean_matrix, n_used)"""
    mats = []
    for p in tqdm(paths, desc=desc):
        M = load_fcgr_matrix_rds(p, res)
        if per_image_norm:
            s = float(M.sum())
            if s > 0:
                M = M / s
        mats.append(M)
    if not mats:
        return np.zeros((res, res), dtype=np.float32), 0
    X = np.stack(mats, axis=0)  # (n,res,res)
    return X.mean(axis=0), X.shape[0]


# -------------- Plot helpers --------------
def save_heatmap(M: np.ndarray, out_path: Path, title: str, cmap: str = "magma",
                 vmin=None, vmax=None, center_zero=False):
    plt.figure(figsize=(5.2, 4.6))
    if center_zero:
        # diverging colormap around zero
        vmax = np.max(np.abs(M)) if vmax is None else vmax
        vmin = -vmax if vmin is None else vmin
        cmap = "coolwarm"
    im = plt.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax)
    plt.title(title)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.xticks([]);
    plt.yticks([])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# -------------- Main --------------
def main():
    args = parse_args()
    pu_dir = Path(args.pu_dir)
    out_dir = Path(args.out) if args.out else pu_dir / "fcgr_avg"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) PU-Daten laden
    scores_path = pu_dir / "pu_scores.csv"
    rn_path = pu_dir / "RN_ids.txt"
    if not scores_path.exists() or not rn_path.exists():
        raise FileNotFoundError("pu_scores.csv oder RN_ids.txt nicht gefunden in --pu_dir")

    df_scores = pd.read_csv(scores_path)
    df_scores["id"] = df_scores["id"].astype(str)
    rn_ids = [line.strip() for line in rn_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rn_set = set(rn_ids)

    # 2) Manifest joinen (mat_path)
    man = load_manifest(args.manifest)
    df = df_scores.merge(man, on="id", how="left")
    if df["mat_path"].isna().any():
        missing = df[df["mat_path"].isna()]["id"].tolist()[:8]
        raise FileNotFoundError(f"{df['mat_path'].isna().sum()} ids fehlen im Manifest, Beispiele: {missing}")

    # 3) Gruppen labeln
    # label_init: 1 = positive, NA = unlabeled
    def label_row(row):
        if pd.notna(row["label_init"]) and int(row["label_init"]) == 1:
            return "P"
        if row["id"] in rn_set:
            return "RN"
        return "U"

    df["group"] = df.apply(label_row, axis=1)

    # 4) Optional: pro Gruppe subsamplen
    rng = np.random.default_rng(args.seed)

    def maybe_sample(group_df: pd.DataFrame) -> pd.DataFrame:
        if args.sample_per_group and len(group_df) > args.sample_per_group:
            idx = rng.choice(group_df.index.to_numpy(), size=args.sample_per_group, replace=False)
            return group_df.loc[idx]
        return group_df

    dfP = maybe_sample(df[df["group"] == "P"].copy())
    dfRN = maybe_sample(df[df["group"] == "RN"].copy())
    dfU = maybe_sample(df[df["group"] == "U"].copy()) if args.include_u else None

    # 5) Mittelbilder bauen
    res = args.res
    mean_P, nP = stack_average(dfP["mat_path"].tolist(), res, args.per_image_norm, "Avg P")
    mean_RN, nRN = stack_average(dfRN["mat_path"].tolist(), res, args.per_image_norm, "Avg RN")
    if args.include_u:
        mean_U, nU = stack_average(dfU["mat_path"].tolist(), res, args.per_image_norm, "Avg U")
    else:
        mean_U, nU = None, 0

    # 6) Skalen für vergleichbare Farben
    all_mats = [mean_P, mean_RN] + ([mean_U] if mean_U is not None else [])
    vmax_shared = max(float(np.max(m)) for m in all_mats)
    vmin_shared = min(float(np.min(m)) for m in all_mats)

    # 7) Plots & CSVs
    tag = "norm1" if args.per_image_norm else "raw"
    save_heatmap(mean_P, out_dir / f"avg_P_{tag}.png", f"Average FCGR — P ({nP})", vmin=vmin_shared, vmax=vmax_shared)
    save_heatmap(mean_RN, out_dir / f"avg_RN_{tag}.png", f"Average FCGR — RN ({nRN})", vmin=vmin_shared,
                 vmax=vmax_shared)
    if mean_U is not None:
        save_heatmap(mean_U, out_dir / f"avg_U_{tag}.png", f"Average FCGR — U ({nU})", vmin=vmin_shared,
                     vmax=vmax_shared)

    diff_PRN = mean_P - mean_RN
    save_heatmap(diff_PRN, out_dir / f"diff_P_minus_RN_{tag}.png",
                 "Difference FCGR — (P - RN)", center_zero=True)

    # Rohdaten für weitere Analysen ablegen
    np.save(out_dir / f"avg_P_{tag}.npy", mean_P)
    np.save(out_dir / f"avg_RN_{tag}.npy", mean_RN)
    if mean_U is not None:
        np.save(out_dir / f"avg_U_{tag}.npy", mean_U)
    np.save(out_dir / f"diff_P_minus_RN_{tag}.npy", diff_PRN)

    meta = {
        "n_P": int(nP),
        "n_RN": int(nRN),
        "n_U": int(nU),
        "res": int(res),
        "per_image_norm": bool(args.per_image_norm),
        "sample_per_group": int(args.sample_per_group)
    }
    pd.DataFrame([meta]).to_csv(out_dir / f"summary_{tag}.csv", index=False)

    print(f"[ok] wrote {out_dir}/avg_P_{tag}.png")
    print(f"[ok] wrote {out_dir}/avg_RN_{tag}.png")
    if mean_U is not None:
        print(f"[ok] wrote {out_dir}/avg_U_{tag}.png")
    print(f"[ok] wrote {out_dir}/diff_P_minus_RN_{tag}.png")
    print(f"[ok] summary: {out_dir}/summary_{tag}.csv")
    print("[hint] Vergleiche RAW vs. NORM1: wenn Unterschiede in RAW verschwinden bei NORM1 ⇒ Länge war Treiber.")


if __name__ == "__main__":
    main()
