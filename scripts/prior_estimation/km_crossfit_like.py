#!/usr/bin/env python3
from __future__ import annotations

"""
KM (Kernel Mean / mixture proportion) prior estimation for PU learning.
Minimal + more robust than the previous version.

Key changes vs your current KM script (to avoid the "pi_hat ~ 0.95 everywhere" collapse):
  1) Normalize features (z-score + L2) before kernels. This often fixes RBF "everything looks same".
  2) Better epsilon/noise-floor estimation:
       - split U into two halves and measure the same convex-hull distance between them.
       - use that as baseline eps (data-driven), instead of "small pi median".
  3) Add a knee (elbow) fallback selection when epsilon-threshold is uninformative.
  4) Extend pi grid up to 0.99 (still safe) and use a slightly denser grid by default.

Still keeps the SAME outer structure as Elkan–Noto:
  - peptidereactor: supervised y -> synthetic PU by hiding qn fraction of positives
  - repeats_per_qn (different hiding draws)
  - outputs JSON with mean/std + per-repeat pi_hat in runs_by_qn per problem

Usage:
  python3 scripts/prior_estimation/km_crossfit_like_minimal.py --config sample_config.yaml
"""

# --- make scripts/ importable so "helpers" resolves to scripts/helpers ---
import sys
from pathlib import Path

SCRIPTS_ROOT = Path(__file__).resolve().parents[1]          # .../scripts
PROJECT_ROOT = Path(__file__).resolve().parents[2]          # .../<repo root>
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

import argparse
import json
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any, List

import h5py
import numpy as np

from helpers.config_loader import load_config, get_config
from helpers.helpers import printv


# ------------------------- small utils ------------------------- #

def _resolve_config_path(user_path: Optional[str]) -> Path:
    if user_path:
        p = Path(user_path)
        if not p.exists():
            raise FileNotFoundError(f"Config not found: {p}")
        return p.resolve()
    candidate = PROJECT_ROOT / "sample_config.yaml"
    if candidate.exists():
        return candidate.resolve()
    raise FileNotFoundError(f"Could not find sample_config.yaml at {candidate}. Use --config.")

def _find_h5_recursive(root: Path, filename: str) -> Optional[Path]:
    if not root.exists():
        return None
    hits = list(root.rglob(filename))
    if not hits:
        return None
    hits.sort()
    return hits[0]

def discover_peptidereactor_h5_files(root: Path, pattern: str) -> List[Path]:
    if not root.exists():
        return []
    hits = sorted(root.rglob(pattern))
    exclude = {"problems.h5", "fcgr_kaos.h5"}
    return [p for p in hits if p.is_file() and p.suffix == ".h5" and p.name not in exclude]

def make_synthetic_pu_labels(y_supervised: np.ndarray, qn: float, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, int]]:
    y = np.asarray(y_supervised).astype(np.int64)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    if len(pos) == 0 or len(neg) == 0:
        raise RuntimeError(f"Need both positives and negatives to build PU. Got P={len(pos)} N={len(neg)}")

    n_qn = int(round(float(qn) * len(pos)))
    n_qn = min(max(n_qn, 0), len(pos) - 1)  # keep at least 1 labeled positive
    qn_idx = rng.choice(pos, size=n_qn, replace=False) if n_qn > 0 else np.array([], dtype=np.int64)

    y_pu = np.zeros_like(y, dtype=np.int8)
    y_pu[pos] = 1
    y_pu[qn_idx] = 0

    stats = {
        "n_total": int(len(y)),
        "n_pos_total": int(len(pos)),
        "n_neg_total": int(len(neg)),
        "n_qn_pos": int(len(qn_idx)),
        "n_labeled_pos": int(len(pos) - len(qn_idx)),
        "n_unlabeled": int(len(neg) + len(qn_idx)),
    }
    return y_pu, stats

def _stable_repeat_seed(base_seed: int, label: str, qn: float, rep: int) -> int:
    h = 0
    for ch in label:
        h = (h * 131 + ord(ch)) % 1_000_000_007
    qn_key = int(round(qn * 1_000_000))
    return int((base_seed + 1009 * rep + 9176 * qn_key + h) % 2_147_483_647)


# ------------------------- feature normalization (important) ------------------------- #

def normalize_features(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Robust-ish normalization that often prevents RBF kernel collapse:
      - per-feature z-score
      - then per-sample L2 normalization
    """
    X = X.astype(np.float32, copy=False)
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    X = (X - mu) / (sd + eps)
    nrm = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / (nrm + eps)
    return X


# ------------------------- KM core (RBF RKHS convex-hull) ------------------------- #

def _pairwise_sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    a2 = np.sum(A * A, axis=1, keepdims=True)
    b2 = np.sum(B * B, axis=1, keepdims=True).T
    return a2 + b2 - 2.0 * (A @ B.T)

def _rbf_kernel(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    D2 = _pairwise_sq_dists(A, B)
    return np.exp(-gamma * np.maximum(D2, 0.0))

def _median_gamma(X: np.ndarray, rng: np.random.Generator, max_pairs: int = 20000) -> float:
    n = X.shape[0]
    if n < 2:
        return 1.0
    m = min(max_pairs, n * (n - 1) // 2)
    i = rng.integers(0, n, size=m)
    j = rng.integers(0, n, size=m)
    mask = i != j
    i, j = i[mask], j[mask]
    if i.size == 0:
        return 1.0
    d2 = np.sum((X[i] - X[j]) ** 2, axis=1)
    d2 = d2[np.isfinite(d2)]
    if d2.size == 0:
        return 1.0
    med = float(np.median(d2[d2 > 0])) if np.any(d2 > 0) else float(np.median(d2))
    if not np.isfinite(med) or med <= 1e-12:
        return 1.0
    return 1.0 / max(med, 1e-12)

def _proj_simplex(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.float64, copy=False)
    n = v.size
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, n + 1) > (cssv - 1.0))[0]
    if rho.size == 0:
        return np.full_like(v, 1.0 / n)
    rho = rho[-1]
    theta = (cssv[rho] - 1.0) / float(rho + 1)
    w = np.maximum(v - theta, 0.0)
    s = w.sum()
    return (w / s) if s > 0 else np.full_like(v, 1.0 / n)

def _min_dist_to_convex_hull(K_UU: np.ndarray, b: np.ndarray, pgd_iter: int = 300, tol: float = 1e-7) -> float:
    """
    Solve: min_{w in simplex} w^T K w - 2 b^T w
    Returns sqrt(obj_clipped) as a monotone distance proxy.
    """
    m = K_UU.shape[0]
    w = np.full((m,), 1.0 / m, dtype=np.float64)

    # stable step using trace bound
    L = float(np.trace(K_UU)) / max(m, 1)
    step = 1.0 / max(2.0 * L, 1e-6)

    prev = None
    for _ in range(int(pgd_iter)):
        grad = 2.0 * (K_UU @ w) - 2.0 * b
        w_new = _proj_simplex(w - step * grad)
        obj = float(w_new @ (K_UU @ w_new) - 2.0 * (b @ w_new))
        if prev is not None and abs(prev - obj) < tol:
            w = w_new
            break
        w, prev = w_new, obj

    return float(np.sqrt(max(obj, 0.0)))

def _knee_pick(pis: np.ndarray, d: np.ndarray) -> float:
    """
    Simple knee (elbow) heuristic:
      normalize pi to [0,1], distance to [0,1], pick max(d_norm - pi_norm).
    """
    ok = np.isfinite(d)
    if ok.sum() < 3:
        return float(pis[int(np.nanargmin(d))])
    p = pis[ok]
    y = d[ok]
    p = (p - p.min()) / max(p.max() - p.min(), 1e-12)
    y = (y - y.min()) / max(y.max() - y.min(), 1e-12)
    score = y - p
    return float(pis[ok][int(np.argmax(score))])

def estimate_pi_km_rbf(
    X_P: np.ndarray,
    X_U: np.ndarray,
    seed: int = 123,
    max_P: int = 2000,
    max_U: int = 2500,
    grid_size: int = 61,
    pi_max: float = 0.99,
    eps_scale: float = 2.0,
    pgd_iter: int = 300,
) -> Tuple[float, Dict[str, Any]]:
    """
    Returns (pi_hat, debug_dict).

    More robust selection:
      - eps is computed from U split-half baseline (data-driven noise floor)
      - if eps selects nothing (or everything), fallback to knee heuristic
    """
    rng = np.random.default_rng(seed)

    # subsample
    if X_P.shape[0] > max_P:
        X_P = X_P[rng.choice(X_P.shape[0], size=max_P, replace=False)]
    if X_U.shape[0] > max_U:
        X_U = X_U[rng.choice(X_U.shape[0], size=max_U, replace=False)]

    nP, nU = X_P.shape[0], X_U.shape[0]
    if nP < 5 or nU < 20:
        raise RuntimeError(f"KM needs more data. Got P={nP}, U={nU}")

    # normalize (this is a big deal for RBF)
    X_Pn = normalize_features(X_P)
    X_Un = normalize_features(X_U)

    # gamma from mixed
    gamma = _median_gamma(np.vstack([X_Pn, X_Un]), rng=rng)

    # kernels
    K_UU = _rbf_kernel(X_Un, X_Un, gamma=gamma).astype(np.float64)
    muU_dot_u = K_UU.mean(axis=0)
    muP_dot_u = _rbf_kernel(X_Pn, X_Un, gamma=gamma).astype(np.float64).mean(axis=0)

    # distance curve
    pis = np.linspace(0.0, float(pi_max), int(grid_size))
    dists = np.zeros_like(pis, dtype=np.float64)

    for t, pi in enumerate(pis):
        denom = max(1.0 - float(pi), 1e-6)
        b = (muU_dot_u - float(pi) * muP_dot_u) / denom
        dists[t] = _min_dist_to_convex_hull(K_UU, b=b, pgd_iter=pgd_iter)

    # eps from U split-half (baseline variability)
    # We create v = mu_U1 and check distance to conv(U2) (and vice versa), then take median.
    idx = np.arange(nU)
    rng.shuffle(idx)
    half = nU // 2
    U1 = X_Un[idx[:half]]
    U2 = X_Un[idx[half:]]

    # build K on U2
    K_22 = _rbf_kernel(U2, U2, gamma=gamma).astype(np.float64)
    mu2_dot_u2 = K_22.mean(axis=0)
    # target v = mu of U1, evaluated on U2 points
    mu1_dot_u2 = _rbf_kernel(U1, U2, gamma=gamma).astype(np.float64).mean(axis=0)

    # distance of mu1 to conv(U2): b = <mu1,phi(u2_i)> = mu1_dot_u2
    d_split = _min_dist_to_convex_hull(K_22, b=mu1_dot_u2, pgd_iter=pgd_iter)
    eps = float(eps_scale * max(d_split, 1e-9))

    # choose largest pi under eps
    ok = np.where(dists <= eps)[0]

    # fallback knee if eps is unhelpful
    if ok.size == 0 or ok.size == dists.size:
        pi_hat = _knee_pick(pis, dists)
        method = "knee"
    else:
        pi_hat = float(pis[int(ok.max())])
        method = "eps"

    pi_hat = float(np.clip(pi_hat, 1e-6, 1.0 - 1e-6))
    dbg = {
        "gamma": float(gamma),
        "eps": float(eps),
        "d_split": float(d_split),
        "pick_method": method,
        "pi_grid_max": float(pi_max),
        "grid_size": int(grid_size),
        "dist_min": float(np.nanmin(dists)),
        "dist_max": float(np.nanmax(dists)),
    }
    return pi_hat, dbg


# ------------------------- config ------------------------- #

@dataclass
class KMConfig:
    dataset: str
    h5_in: Optional[Path]
    pept_root: Optional[Path]
    out_dir: Path
    out_json: Path
    pept_h5_glob: str
    qns: List[float]
    seed: int
    repeats_per_qn: int
    max_P: int
    max_U: int
    grid_size: int
    pi_max: float
    eps_scale: float
    pgd_iter: int

def load_km_config(config_path: Path) -> KMConfig:
    load_config(str(config_path))
    cfg = get_config()

    dataset = (cfg.get("dataset") or "peptidereactor").strip()
    paths_cfg = cfg.get("paths", {}) or {}
    ds_paths = paths_cfg.get(dataset, {}) or {}

    in_root = Path(ds_paths.get("data", paths_cfg.get("data_dir", "./data")))
    out_root = Path(ds_paths.get("out", paths_cfg.get("out_dir", "./outputs")))

    pe = cfg.get("prior_estimation", {}) or {}
    en = pe.get("paramElkanNoto", {}) or {}  # reuse for qns/seed

    out_subdir = pe.get("out_subdir", "prior_estimation")
    out_dir = out_root / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "pi_km.json"

    # AMP file
    h5_in: Optional[Path] = None
    if dataset.lower() != "peptidereactor":
        h5_name = (
            pe.get("h5_name")
            or (cfg.get("runtime", {}) or {}).get("h5_name")
            or (cfg.get("preprocessing", {}) or {}).get("out_h5")
            or "fcgr_kaos.h5"
        )
        h5_in = in_root / h5_name
        if not h5_in.exists():
            alt = _find_h5_recursive(in_root, h5_name)
            if alt is not None:
                h5_in = alt
        if not h5_in.exists():
            raise FileNotFoundError(f"Could not find input H5 '{h5_name}' under {in_root}")

    pept_root = in_root if dataset.lower() == "peptidereactor" else None
    pept_h5_glob = str(en.get("pept_h5_glob", "*.h5"))

    qns_list = en.get("unlabeled_qns", None)
    qn_default = en.get("unlabeled_qn", 0.03)
    if qns_list is None:
        qns = [float(qn_default)]
    else:
        qns = [float(x) for x in (qns_list if isinstance(qns_list, (list, tuple)) else [qns_list])]
    qns = [float(np.clip(q, 0.0, 0.999)) for q in qns] or [0.03]

    seed = int(en.get("seed", 123))
    repeats = int(en.get("repeats_per_qn", en.get("repeats_per_hide", 10)))

    km_cfg = (pe.get("paramKM", {}) or {})
    max_P = int(km_cfg.get("max_P", 2000))
    max_U = int(km_cfg.get("max_U", 2500))
    grid_size = int(km_cfg.get("grid_size", 61))
    pi_max = float(km_cfg.get("pi_max", 0.99))
    eps_scale = float(km_cfg.get("eps_scale", 2.0))
    pgd_iter = int(km_cfg.get("pgd_iter", 300))

    return KMConfig(
        dataset=dataset,
        h5_in=h5_in,
        pept_root=pept_root,
        out_dir=out_dir,
        out_json=out_json,
        pept_h5_glob=pept_h5_glob,
        qns=qns,
        seed=seed,
        repeats_per_qn=repeats,
        max_P=max_P,
        max_U=max_U,
        grid_size=grid_size,
        pi_max=pi_max,
        eps_scale=eps_scale,
        pgd_iter=pgd_iter,
    )


# ------------------------- repeated per-(problem,qn) ------------------------- #

def estimate_from_h5_file_repeated(h5_path: Path, km_cfg: KMConfig, label: str, qn: float) -> Dict[str, Any]:
    with h5py.File(h5_path, "r") as hf:
        if "X" not in hf or "y" not in hf:
            raise RuntimeError(f"[{label}] Expected datasets 'X' and 'y' at root of {h5_path}")
        X = hf["X"][:]     # (N,res,res)
        y_sup = hf["y"][:] # supervised 1/0

    N, r1, r2 = X.shape
    if r1 != r2:
        raise RuntimeError(f"[{label}] X must be square. Got {X.shape}")

    X_flat = X.reshape(N, r1 * r1).astype(np.float32)
    n_pos_total = int((np.asarray(y_sup).astype(np.int64) == 1).sum())
    pi_true = float(n_pos_total / float(max(N, 1)))

    repeats = []
    first_stats: Optional[Dict[str, int]] = None
    dbg0: Optional[Dict[str, Any]] = None

    R = max(int(km_cfg.repeats_per_qn), 1)
    for rep in range(R):
        rep_seed = _stable_repeat_seed(km_cfg.seed, label, float(qn), rep)
        rng = np.random.default_rng(rep_seed)

        y_pu, stats = make_synthetic_pu_labels(y_sup, qn, rng)
        if first_stats is None:
            first_stats = stats

        idx_P = np.where(y_pu == 1)[0]
        idx_U = np.where(y_pu == 0)[0]

        X_P = X_flat[idx_P]
        X_U = X_flat[idx_U]

        printv(
            f"[{label}] qn={qn:.3f} rep={rep+1}/{R} "
            f"qnP={stats['n_qn_pos']} labeledP={stats['n_labeled_pos']} U={stats['n_unlabeled']}",
            "info",
        )

        pi_hat, dbg = estimate_pi_km_rbf(
            X_P=X_P,
            X_U=X_U,
            seed=rep_seed,
            max_P=km_cfg.max_P,
            max_U=km_cfg.max_U,
            grid_size=km_cfg.grid_size,
            pi_max=km_cfg.pi_max,
            eps_scale=km_cfg.eps_scale,
            pgd_iter=km_cfg.pgd_iter,
        )
        if dbg0 is None:
            dbg0 = dbg

        repeats.append({"rep": rep, "seed": int(rep_seed), "pi_hat": float(pi_hat)})

    pi_vals = np.array([r["pi_hat"] for r in repeats], dtype=np.float64)
    pi_mean = float(pi_vals.mean())
    pi_std = float(pi_vals.std(ddof=1)) if pi_vals.size >= 2 else 0.0

    return {
        "problem": label,
        "qn": float(qn),
        "input_h5": str(h5_path),
        "res": int(r1),
        "pi_true_supervised": float(pi_true),

        **(first_stats or {}),

        "pi_hat": float(pi_mean),
        "pi_hat_std": float(pi_std),
        "repeats": repeats,
        "n_repeats": int(R),

        # keep just one debug block (from first repeat) to keep JSON small but informative
        "km_debug": dbg0 or {},
        "km_params": {
            "max_P": int(km_cfg.max_P),
            "max_U": int(km_cfg.max_U),
            "grid_size": int(km_cfg.grid_size),
            "pi_max": float(km_cfg.pi_max),
            "eps_scale": float(km_cfg.eps_scale),
            "pgd_iter": int(km_cfg.pgd_iter),
        },
    }


# ------------------------- CLI + main ------------------------- #

def parse_args():
    p = argparse.ArgumentParser(
        description="Estimate PU class prior pi via KM (kernel mean / mixture proportion). "
                    "peptidereactor: synthetic PU by moving qn fraction of positives into unlabeled."
    )
    p.add_argument("--config", default=None, help="Path to YAML config (optional).")
    p.add_argument("--only", default=None, help="(peptidereactor only) Run only problems containing substring.")
    return p.parse_args()

def main():
    args = parse_args()
    config_path = _resolve_config_path(args.config)

    printv(f"Using config: {config_path}", "info")
    km_cfg = load_km_config(config_path)

    printv(f"Dataset: {km_cfg.dataset}", "info")
    printv(f"Output dir: {km_cfg.out_dir}", "info")
    printv(f"Output JSON: {km_cfg.out_json}", "info")
    printv(f"qns: {km_cfg.qns}", "info")
    printv(f"repeats_per_qn: {km_cfg.repeats_per_qn}", "info")
    printv(
        f"KM params: max_P={km_cfg.max_P} max_U={km_cfg.max_U} grid_size={km_cfg.grid_size} "
        f"pi_max={km_cfg.pi_max} eps_scale={km_cfg.eps_scale} pgd_iter={km_cfg.pgd_iter}",
        "info",
    )

    results: Dict[str, Any] = {
        "method": "km_rbf_convex_hull_split_eps_or_knee",
        "dataset": km_cfg.dataset,
        "params": {
            "seed": km_cfg.seed,
            "repeats_per_qn": km_cfg.repeats_per_qn,
            "max_P": km_cfg.max_P,
            "max_U": km_cfg.max_U,
            "grid_size": km_cfg.grid_size,
            "pi_max": km_cfg.pi_max,
            "eps_scale": km_cfg.eps_scale,
            "pgd_iter": km_cfg.pgd_iter,
        },
        "runs": [],
    }

    # AMP mode
    if (km_cfg.dataset or "").lower() != "peptidereactor":
        assert km_cfg.h5_in is not None
        printv(f"Input H5: {km_cfg.h5_in}", "info")

        with h5py.File(km_cfg.h5_in, "r") as hf:
            X = hf["X"][:]  # (N,res,res)
            y = hf["y"][:]  # PU: 1=pos labeled, 0=unlabeled

        idx_P = np.where(y == 1)[0]
        idx_U = np.where(y == 0)[0]
        if len(idx_P) == 0 or len(idx_U) == 0:
            raise RuntimeError(f"Need both positives and unlabeled. Got P={len(idx_P)}, U={len(idx_U)}")

        N, r1, r2 = X.shape
        if r1 != r2:
            raise RuntimeError("X must be square (res,res)")

        X_flat = X.reshape(N, r1 * r1).astype(np.float32)
        pi_hat, dbg = estimate_pi_km_rbf(
            X_P=X_flat[idx_P],
            X_U=X_flat[idx_U],
            seed=km_cfg.seed,
            max_P=km_cfg.max_P,
            max_U=km_cfg.max_U,
            grid_size=km_cfg.grid_size,
            pi_max=km_cfg.pi_max,
            eps_scale=km_cfg.eps_scale,
            pgd_iter=km_cfg.pgd_iter,
        )

        results["input_h5"] = str(km_cfg.h5_in)
        results["runs"].append({
            "problem": "global",
            "N": int(N),
            "nP": int(len(idx_P)),
            "nU": int(len(idx_U)),
            "res": int(r1),
            "pi_hat": float(pi_hat),
            "km_debug": dbg,
        })

    # peptidereactor mode
    else:
        assert km_cfg.pept_root is not None
        root = km_cfg.pept_root
        printv(f"Peptidereactor root: {root}", "info")
        printv(f"Discover H5 with glob: {km_cfg.pept_h5_glob}", "info")

        files = discover_peptidereactor_h5_files(root, km_cfg.pept_h5_glob)
        if args.only:
            files = [p for p in files if args.only in str(p)]
        if not files:
            raise RuntimeError(f"No problem H5 files found under {root} (pattern={km_cfg.pept_h5_glob})")

        results["input_root"] = str(root)
        results["discovered_files"] = [str(p) for p in files]

        for p in files:
            label = p.parent.name
            printv(f"[problem] {label} -> {p}", "info")

            problem_entry: Dict[str, Any] = {
                "problem": label,
                "input_h5": str(p),
                "qns": list(km_cfg.qns),
                "runs_by_qn": [],
            }

            for qn in km_cfg.qns:
                run = estimate_from_h5_file_repeated(p, km_cfg, label=label, qn=float(qn))
                problem_entry["runs_by_qn"].append(run)

            results["runs"].append(problem_entry)

    km_cfg.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    printv(f"Wrote: {km_cfg.out_json}", "info")


if __name__ == "__main__":
    main()
