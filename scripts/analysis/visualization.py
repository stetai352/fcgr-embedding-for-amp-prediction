#!/usr/bin/env python3
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA


# ============================================================
# HARDCODED PATHS (matching main.py)
# ============================================================
EMBEDDINGS_ROOT = Path("data/peptidereactor")
SAMPLING_ROOT = Path("outputs/peptidereactor/sampling")
OUT_ROOT = Path("outputs/peptidereactor/umap")

# preferred embedding config
EMBEDDING_METHOD = "umap"   # "umap" or "pca"
FALLBACK_ENCODING = "fcgr_raw"
FALLBACK_FCGR_RES = 128

# dimensionality reduction config
N_NEIGHBORS = 30
MIN_DIST = 0.1
METRIC = "euclidean"
PCA_DIM = 50
RANDOM_STATE = 42

# behavior
SKIP_EXISTING = True


# ============================================================
# Helpers
# ============================================================
def mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def flatten_X(X: np.ndarray) -> np.ndarray:
    return X.reshape(X.shape[0], -1).astype(np.float32, copy=False)


def list_fcgr_variants(hf: h5py.File) -> List[Tuple[int, str, str]]:
    out: List[Tuple[int, str, str]] = []

    # AMP-style compatibility, harmless if absent
    if "X" in hf:
        X = hf["X"]
        res = int(X.shape[1]) if X.ndim == 3 else int(round(math.sqrt(X.shape[1])))
        out.append((res, "X", "raw"))

    if "X_norm" in hf:
        Xn = hf["X_norm"]
        res = int(Xn.shape[1]) if Xn.ndim == 3 else int(round(math.sqrt(Xn.shape[1])))
        out.append((res, "X_norm", "norm"))

    # Peptidereactor style
    for k in hf.keys():
        if not isinstance(k, str):
            continue

        m_raw = re.fullmatch(r"X_fcgr_(\d+)", k)
        if m_raw:
            out.append((int(m_raw.group(1)), k, "raw"))
            continue

        m_norm = re.fullmatch(r"X_fcgr_(\d+)_norm", k)
        if m_norm:
            out.append((int(m_norm.group(1)), k, "norm"))
            continue

    out.sort(key=lambda t: (t[0], t[2]))
    return out


def find_problem_h5(problem_name: str) -> Optional[Path]:
    preferred = EMBEDDINGS_ROOT / problem_name / f"{problem_name}.h5"
    if preferred.exists():
        return preferred

    problem_dir = EMBEDDINGS_ROOT / problem_name
    if not problem_dir.exists():
        return None

    cands = sorted(
        [
            p for p in problem_dir.glob("*.h5")
            if not p.name.startswith("sampling_")
        ]
    )
    return cands[0] if cands else None


def find_sampling_problem_dirs() -> List[Path]:
    if not SAMPLING_ROOT.exists():
        return []
    return sorted([d for d in SAMPLING_ROOT.iterdir() if d.is_dir()])


def find_sampling_files(problem_dir: Path) -> List[Path]:
    return sorted(problem_dir.glob("sampling_*.h5"))


def infer_sampler_name(sampling_h5: Path) -> str:
    m = re.fullmatch(r"sampling_(.+)\.h5", sampling_h5.name)
    return m.group(1) if m else sampling_h5.stem


# ============================================================
# Mapping sampling groups -> original feature datasets
# ============================================================
def choose_problem_dataset(
    hf: h5py.File,
    encoding: str = "fcgr_raw",
    fcgr_res: int = 128,
) -> Tuple[str, str]:
    if encoding == "ohe":
        if "X_ohe" not in hf:
            raise KeyError("Requested encoding=ohe but X_ohe not found")
        return "X_ohe", "ohe"

    if encoding.startswith("kmer_"):
        ds = f"X_{encoding}"
        if ds not in hf:
            raise KeyError(f"Requested encoding={encoding} but {ds} not found")
        return ds, encoding

    if encoding in ("fcgr", "fcgr_raw", "fcgr_norm"):
        variant = "raw" if encoding in ("fcgr", "fcgr_raw") else "norm"
        fcgr = [(r, ds, v) for (r, ds, v) in list_fcgr_variants(hf) if v == variant]
        if not fcgr:
            raise KeyError(f"No FCGR datasets found for encoding={encoding}")

        exact = [t for t in fcgr if t[0] == fcgr_res]
        chosen = exact[0] if exact else sorted(fcgr, key=lambda t: abs(t[0] - fcgr_res))[0]
        res, ds, var = chosen
        return ds, f"fcgr_{res}_{var}"

    raise ValueError(f"Unknown encoding={encoding}")


def sampling_group_to_problem_dataset(group_name: str, hf_problem: h5py.File) -> Optional[Tuple[str, str]]:
    if group_name == "ohe":
        ds = "X_ohe"
        return (ds, "ohe") if ds in hf_problem else None

    if group_name.startswith("kmer_"):
        ds = f"X_{group_name}"
        return (ds, group_name) if ds in hf_problem else None

    m = re.fullmatch(r"res_(\d+)_(raw|norm)", group_name)
    if m:
        res = int(m.group(1))
        var = m.group(2)
        ds = f"X_fcgr_{res}" if var == "raw" else f"X_fcgr_{res}_norm"
        return (ds, f"fcgr_{res}_{var}") if ds in hf_problem else None

    return None


def list_sampling_leaf_groups(hf_sampling: h5py.File) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for ph_tag in sorted(hf_sampling.keys()):
        if not ph_tag.startswith("ph_"):
            continue
        if not isinstance(hf_sampling[ph_tag], h5py.Group):
            continue

        gph = hf_sampling[ph_tag]
        for enc_name in sorted(gph.keys()):
            if isinstance(gph[enc_name], h5py.Group):
                out.append((ph_tag, enc_name))
    return out


# ============================================================
# Embedding cache
# ============================================================
class EmbeddingCache:
    def __init__(
        self,
        method: str = "umap",
        n_neighbors: int = 30,
        min_dist: float = 0.1,
        metric: str = "euclidean",
        pca_dim: int = 50,
        random_state: int = 42,
    ):
        self.method = method
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.metric = metric
        self.pca_dim = pca_dim
        self.random_state = random_state
        self._cache: Dict[Tuple[str, str], Tuple[np.ndarray, str]] = {}

    def _compute_embedding(self, X: np.ndarray) -> Tuple[np.ndarray, str]:
        X_in = np.asarray(X, dtype=np.float32)

        if X_in.ndim != 2:
            X_in = X_in.reshape(X_in.shape[0], -1).astype(np.float32, copy=False)

        n_samples, n_features = X_in.shape

        if n_samples == 0:
            return np.zeros((0, 2), dtype=np.float32), "empty"

        if n_samples == 1:
            return np.zeros((1, 2), dtype=np.float32), "singleton"

        # optional dimensionality compression before final embedding
        if n_features > self.pca_dim:
            n_pre = min(self.pca_dim, n_samples, n_features)
            if n_pre >= 2:
                X_in = PCA(n_components=n_pre, random_state=self.random_state).fit_transform(X_in)
            elif n_pre == 1:
                x1 = PCA(n_components=1, random_state=self.random_state).fit_transform(X_in)
                X_in = np.concatenate(
                    [x1.astype(np.float32), np.zeros((n_samples, 1), dtype=np.float32)],
                    axis=1,
                )

        # if effectively 1D, pad to 2D so plotting never crashes
        if X_in.shape[1] == 1:
            emb = np.concatenate(
                [X_in.astype(np.float32), np.zeros((X_in.shape[0], 1), dtype=np.float32)],
                axis=1,
            )
            return emb, "padded_1d"

        if self.method == "pca":
            n_comp = min(2, X_in.shape[0], X_in.shape[1])
            emb = PCA(n_components=n_comp, random_state=self.random_state).fit_transform(X_in)
            if emb.shape[1] == 1:
                emb = np.concatenate(
                    [emb.astype(np.float32), np.zeros((emb.shape[0], 1), dtype=np.float32)],
                    axis=1,
                )
            return emb.astype(np.float32), "pca"

        try:
            import umap  # lazy import to avoid top-level import crash

            reducer = umap.UMAP(
                n_neighbors=min(self.n_neighbors, max(2, n_samples - 1)),
                min_dist=self.min_dist,
                metric=self.metric,
                n_components=2,
                random_state=self.random_state,
            )
            emb = reducer.fit_transform(X_in)
            return emb.astype(np.float32), "umap"

        except Exception as e:
            print(f"[warn] UMAP unavailable ({type(e).__name__}: {e}) -> falling back to PCA")
            n_comp = min(2, X_in.shape[0], X_in.shape[1])
            emb = PCA(n_components=n_comp, random_state=self.random_state).fit_transform(X_in)
            if emb.shape[1] == 1:
                emb = np.concatenate(
                    [emb.astype(np.float32), np.zeros((emb.shape[0], 1), dtype=np.float32)],
                    axis=1,
                )
            return emb.astype(np.float32), "pca"

    def get_embedding(self, problem_h5: Path, dataset_name: str) -> Tuple[np.ndarray, str]:
        key = (str(problem_h5), dataset_name)
        if key in self._cache:
            return self._cache[key]

        with h5py.File(problem_h5, "r") as hf:
            X = flatten_X(hf[dataset_name][:])

        emb, used_method = self._compute_embedding(X)
        self._cache[key] = (emb, used_method)
        return emb, used_method


# ============================================================
# Plotting
# ============================================================
def plot_sampling_overlay(
    emb: np.ndarray,
    y_true: np.ndarray,
    orig_idx_selected: np.ndarray,
    y_selected: np.ndarray,
    title: str,
    out_png: Path,
) -> None:
    mkdir(out_png.parent)

    fig, ax = plt.subplots(figsize=(8, 7), dpi=180)

    idx_pos = np.where(y_true == 1)[0]
    idx_neg = np.where(y_true == 0)[0]

    ax.scatter(
        emb[idx_neg, 0],
        emb[idx_neg, 1],
        s=8,
        alpha=0.20,
        c="#BDBDBD",
        linewidths=0,
        label=f"all negatives ({len(idx_neg)})",
    )
    ax.scatter(
        emb[idx_pos, 0],
        emb[idx_pos, 1],
        s=8,
        alpha=0.20,
        c="#F2A3A3",
        linewidths=0,
        label=f"all positives ({len(idx_pos)})",
    )

    sel_neg = orig_idx_selected[y_selected == 0]
    sel_pos = orig_idx_selected[y_selected == 1]

    if len(sel_neg):
        ax.scatter(
            emb[sel_neg, 0],
            emb[sel_neg, 1],
            s=22,
            alpha=0.95,
            c="#1f77b4",
            edgecolors="black",
            linewidths=0.25,
            label=f"selected negatives ({len(sel_neg)})",
        )

    if len(sel_pos):
        ax.scatter(
            emb[sel_pos, 0],
            emb[sel_pos, 1],
            s=22,
            alpha=0.95,
            c="#d62728",
            edgecolors="black",
            linewidths=0.25,
            label=f"selected positives ({len(sel_pos)})",
        )

    ax.set_title(title)
    ax.set_xlabel("dim-1")
    ax.set_ylabel("dim-2")
    ax.legend(loc="best", fontsize=8, frameon=True)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# Main logic
# ============================================================
def process_problem(problem_sampling_dir: Path, emb_cache: EmbeddingCache) -> None:
    problem_name = problem_sampling_dir.name
    problem_h5 = find_problem_h5(problem_name)

    if problem_h5 is None:
        print(f"[skip] missing input H5 for problem {problem_name}: expected under {EMBEDDINGS_ROOT}")
        return

    sampling_files = find_sampling_files(problem_sampling_dir)
    if not sampling_files:
        print(f"[skip] no sampling files for {problem_name}")
        return

    with h5py.File(problem_h5, "r") as hf_problem:
        y_true = hf_problem["y"][:].astype(np.int8)
        fallback_ds_name, fallback_ds_tag = choose_problem_dataset(
            hf_problem,
            encoding=FALLBACK_ENCODING,
            fcgr_res=FALLBACK_FCGR_RES,
        )

    print(f"[problem] {problem_name}")

    for sampling_h5 in sampling_files:
        sampler_name = infer_sampler_name(sampling_h5)
        sampler_out_dir = OUT_ROOT / problem_name / sampler_name
        mkdir(sampler_out_dir)

        print(f"  [sampler] {sampler_name}")

        try:
            with h5py.File(problem_h5, "r") as hf_problem, h5py.File(sampling_h5, "r") as hf_sampling:
                leaf_groups = list_sampling_leaf_groups(hf_sampling)
                if not leaf_groups:
                    print(f"    [skip] no ph groups in {sampling_h5}")
                    continue

                for ph_tag, enc_group_name in leaf_groups:
                    try:
                        g = hf_sampling[ph_tag][enc_group_name]

                        if "orig_idx" not in g or "y" not in g:
                            print(f"    [skip] missing orig_idx/y in {sampling_h5.name}:{ph_tag}/{enc_group_name}")
                            continue

                        out_png = sampler_out_dir / f"{ph_tag}__{enc_group_name}.png"
                        if SKIP_EXISTING and out_png.exists():
                            continue

                        mapped = sampling_group_to_problem_dataset(enc_group_name, hf_problem)
                        if mapped is None:
                            ds_name, ds_tag = fallback_ds_name, fallback_ds_tag
                            print(f"    [warn] unmapped group {enc_group_name}, using fallback {ds_name}")
                        else:
                            ds_name, ds_tag = mapped

                        emb, used_method = emb_cache.get_embedding(problem_h5, ds_name)
                        orig_idx = g["orig_idx"][:].astype(np.int64)
                        y_sel = g["y"][:].astype(np.int8)

                        title = (
                            f"{problem_name} | {sampler_name} | {ph_tag} | {enc_group_name}\n"
                            f"base={ds_tag} | method={used_method} | n_selected={len(orig_idx)}"
                        )

                        plot_sampling_overlay(
                            emb=emb,
                            y_true=y_true,
                            orig_idx_selected=orig_idx,
                            y_selected=y_sel,
                            title=title,
                            out_png=out_png,
                        )

                        print(f"    [saved] {out_png}")

                    except Exception as e:
                        print(
                            f"    [error] {problem_name} | {sampler_name} | "
                            f"{ph_tag} | {enc_group_name}: {type(e).__name__}: {e}"
                        )

        except Exception as e:
            print(f"  [error] sampler {sampler_name}: {type(e).__name__}: {e}")


def main() -> None:
    if not EMBEDDINGS_ROOT.exists():
        raise FileNotFoundError(f"Missing embeddings root: {EMBEDDINGS_ROOT}")

    if not SAMPLING_ROOT.exists():
        raise FileNotFoundError(f"Missing sampling root: {SAMPLING_ROOT}")

    mkdir(OUT_ROOT)

    problem_dirs = find_sampling_problem_dirs()
    if not problem_dirs:
        raise RuntimeError(f"No problem dirs found under {SAMPLING_ROOT}")

    print(f"[info] embeddings root: {EMBEDDINGS_ROOT}")
    print(f"[info] sampling root:   {SAMPLING_ROOT}")
    print(f"[info] output root:     {OUT_ROOT}")
    print(f"[info] found {len(problem_dirs)} problem(s)")

    emb_cache = EmbeddingCache(
        method=EMBEDDING_METHOD,
        n_neighbors=N_NEIGHBORS,
        min_dist=MIN_DIST,
        metric=METRIC,
        pca_dim=PCA_DIM,
        random_state=RANDOM_STATE,
    )

    for problem_dir in problem_dirs:
        try:
            process_problem(problem_dir, emb_cache)
        except Exception as e:
            print(f"[error] {problem_dir.name}: {type(e).__name__}: {e}")

    print(f"[done] saved plots to {OUT_ROOT}")


if __name__ == "__main__":
    main()