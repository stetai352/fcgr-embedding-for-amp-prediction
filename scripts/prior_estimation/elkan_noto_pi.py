#!/usr/bin/env python3
from __future__ import annotations

"""
Elkan–Noto (cross-fitted) prior estimation for PU learning with minimal robustness upgrades.

Adjusted to work with NEW multi-resolution H5 generation:
- Legacy single-res H5: uses dataset "X" (shape N,res,res)
- New multi-res H5 (peptidereactor): uses "X_fcgr_<res>" datasets
  - You pick a resolution via config: preprocessing.fcgr_resolution (e.g. 32, 64, 128)
  - If not set (or not found), it falls back to the largest available X_fcgr_<res>

Everything else is unchanged.

Example:
  python3 scripts/prior_estimation/elkan_noto_crossfit.py --config sample_config.yaml
"""

# --- make scripts/ importable so "helpers" resolves to scripts/helpers ---
import sys
import re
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
import torch
import torch.nn as nn
import torch.optim as optim

from helpers.config_loader import load_config, get_config
from helpers.helpers import printv


# ------------------------- Simple S-classifier ------------------------- #

class MLP(nn.Module):
    """Small MLP for flattened FCGR -> logits for S (labeled vs unlabeled)."""
    def __init__(self, input_dim: int, hidden_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),  # logits
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@torch.no_grad()
def predict_logits(model: nn.Module, X_np: np.ndarray, device: str = "cpu", batch_size: int = 8192) -> np.ndarray:
    """Return raw logits (not sigmoid) for stability / temperature scaling."""
    model.eval()
    X_t = torch.from_numpy(X_np).float()
    out = np.empty((X_np.shape[0],), dtype=np.float32)

    for i in range(0, X_np.shape[0], batch_size):
        xb = X_t[i:i + batch_size].to(device)
        logits = model(xb)
        out[i:i + batch_size] = logits.detach().cpu().numpy()

    return out


def _split_train_cal(
    n: int,
    rng: np.random.Generator,
    calib_frac: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return train_idx, calib_idx within [0..n-1]."""
    idx = np.arange(n)
    rng.shuffle(idx)
    n_cal = int(round(calib_frac * n))
    n_cal = max(1, min(n_cal, n - 1))  # keep at least 1 train + 1 cal when possible
    cal_idx = idx[:n_cal]
    tr_idx = idx[n_cal:]
    return tr_idx, cal_idx


def _fit_temperature_scaling(
    logits_cal: torch.Tensor,
    y_cal: torch.Tensor,
    device: str,
    max_iter: int = 100,
) -> float:
    """
    Fit scalar temperature T > 0 to minimize NLL on calibration data.
    Uses LBFGS on log(T) for stability.

    Returns T as python float.
    """
    logT = torch.zeros((), device=device, requires_grad=True)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.LBFGS([logT], lr=0.5, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        T = torch.exp(logT)
        scaled_logits = logits_cal / T
        loss = criterion(scaled_logits, y_cal)
        loss.backward()
        return loss

    optimizer.step(closure)

    T = float(torch.exp(logT).detach().cpu().item())
    T = float(np.clip(T, 0.05, 20.0))
    return T


def train_s_classifier(
    X_train: np.ndarray,
    s_train: np.ndarray,
    device: str = "cpu",
    epochs: int = 8,
    batch_size: int = 512,
    lr: float = 1e-3,
    hidden_dim: int = 256,
    dropout: float = 0.3,
    use_temperature_scaling: bool = True,
    calib_frac: float = 0.10,
    seed: int = 123,
) -> Tuple[nn.Module, float]:
    """
    Train an S-classifier to distinguish labeled positives (S=1) vs unlabeled (S=0),
    with:
      - pos_weight to address imbalance
      - optional temperature scaling (calibration) on held-out calibration subset

    Returns: (model, temperature_T)
      where T=1.0 if temperature scaling is disabled.
    """
    n, d = X_train.shape
    model = MLP(d, hidden_dim=hidden_dim, dropout=dropout).to(device)

    # ---- pos_weight for imbalance ----
    s_train_np = np.asarray(s_train).astype(np.float32)
    n_pos = float((s_train_np == 1).sum())
    n_neg = float((s_train_np == 0).sum())
    pos_weight_val = (n_neg / max(n_pos, 1.0))
    pos_weight = torch.tensor([pos_weight_val], device=device)

    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = optim.Adam(model.parameters(), lr=lr)

    # tensorize
    X_t_all = torch.from_numpy(X_train).float().to(device)
    s_t_all = torch.from_numpy(s_train_np).float().to(device)

    # ---- calibration split (inside this fold's training data) ----
    T = 1.0
    if use_temperature_scaling and n >= 20:
        rng = np.random.default_rng(seed)
        tr_idx, cal_idx = _split_train_cal(n, rng, calib_frac=float(calib_frac))
        X_t = X_t_all[tr_idx]
        s_t = s_t_all[tr_idx]
        X_cal = X_t_all[cal_idx]
        s_cal = s_t_all[cal_idx]
    else:
        X_t = X_t_all
        s_t = s_t_all
        X_cal = None
        s_cal = None

    # ---- train ----
    n_tr = X_t.shape[0]
    for _ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        X_ep = X_t[perm]
        y_ep = s_t[perm]

        for i in range(0, n_tr, batch_size):
            xb = X_ep[i:i + batch_size]
            yb = y_ep[i:i + batch_size]

            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

    # ---- temperature scaling fit ----
    if use_temperature_scaling and (X_cal is not None) and (s_cal is not None) and X_cal.shape[0] >= 10:
        model.eval()
        with torch.no_grad():
            logits_cal = model(X_cal)
        T = _fit_temperature_scaling(
            logits_cal=logits_cal.detach(),
            y_cal=s_cal.detach(),
            device=device,
            max_iter=80,
        )

    return model, float(T)


def predict_proba_with_temperature(
    model: nn.Module,
    X_np: np.ndarray,
    device: str = "cpu",
    batch_size: int = 8192,
    temperature_T: float = 1.0,
) -> np.ndarray:
    """
    Predict calibrated probabilities:
      p = sigmoid(logits / T)
    """
    logits = predict_logits(model, X_np, device=device, batch_size=batch_size)
    logits = logits / max(float(temperature_T), 1e-6)
    return 1.0 / (1.0 + np.exp(-logits))


# ------------------------- Elkan–Noto with separate-fold cross-fitting ------------------------- #

def _make_k_folds_indices(n: int, k: int, rng: np.random.Generator) -> List[np.ndarray]:
    idx = np.arange(n)
    rng.shuffle(idx)
    folds = np.array_split(idx, k)
    return [f.astype(np.int64) for f in folds]


def estimate_pi_elkan_noto_crossfit_separate_folds(
    X_P: np.ndarray,
    X_U: np.ndarray,
    k_folds: int = 5,
    device: str = "cpu",
    epochs: int = 8,
    batch_size: int = 512,
    lr: float = 1e-3,
    hidden_dim: int = 256,
    dropout: float = 0.3,
    seed: int = 123,
    use_temperature_scaling: bool = True,
    calib_frac: float = 0.10,
) -> Tuple[float, float, float]:
    """
    Separate-fold cross-fitting Elkan–Noto:

    - Build k folds for P and k folds for U independently.
    - For fold i:
        train on P\\fold_i and U\\fold_i
        predict on P_fold_i and U_fold_i (OOF)
    - Compute:
        c_hat  = mean_{P} p(s=1|x)
        mu_hat = mean_{U} p(s=1|x)
        pi_hat = mu_hat / c_hat

    Returns: (pi_hat, c_hat, mu_hat)
    """
    if k_folds < 2:
        raise ValueError("k_folds must be >= 2 for cross-fitting.")

    rng = np.random.default_rng(seed)
    nP = X_P.shape[0]
    nU = X_U.shape[0]
    d = X_P.shape[1]
    printv(f"P={nP}, U={nU}, D={d}, folds={k_folds}", "info")

    folds_P = _make_k_folds_indices(nP, k_folds, rng)
    folds_U = _make_k_folds_indices(nU, k_folds, rng)

    proba_P_oof = np.empty((nP,), dtype=np.float32)
    proba_U_oof = np.empty((nU,), dtype=np.float32)

    sP = np.ones((nP,), dtype=np.float32)
    sU = np.zeros((nU,), dtype=np.float32)

    for i in range(k_folds):
        teP = folds_P[i]
        teU = folds_U[i]
        trP = np.concatenate([folds_P[j] for j in range(k_folds) if j != i])
        trU = np.concatenate([folds_U[j] for j in range(k_folds) if j != i])

        X_tr = np.vstack([X_P[trP], X_U[trU]]).astype(np.float32)
        s_tr = np.concatenate([sP[trP], sU[trU]]).astype(np.float32)

        model, T = train_s_classifier(
            X_train=X_tr,
            s_train=s_tr,
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            hidden_dim=hidden_dim,
            dropout=dropout,
            use_temperature_scaling=use_temperature_scaling,
            calib_frac=calib_frac,
            seed=seed + 10_000 * i + 7,  # fold-specific seed
        )

        proba_P_oof[teP] = predict_proba_with_temperature(
            model, X_P[teP], device=device,
            batch_size=max(batch_size, 2048),
            temperature_T=T,
        ).astype(np.float32)

        proba_U_oof[teU] = predict_proba_with_temperature(
            model, X_U[teU], device=device,
            batch_size=max(batch_size, 2048),
            temperature_T=T,
        ).astype(np.float32)

    c_hat = float(proba_P_oof.mean())
    mu_hat = float(proba_U_oof.mean())

    eps = 1e-8
    pi_hat = mu_hat / max(c_hat, eps)
    pi_hat = float(np.clip(pi_hat, 1e-6, 1.0 - 1e-6))

    printv("Elkan–Noto (separate-fold cross-fit) estimates", "debug")
    printv(f"  c_hat  = {c_hat:.6f}", "debug")
    printv(f"  mu_hat = {mu_hat:.6f}", "debug")
    printv(f"  pi_hat = {pi_hat:.6f}", "debug")

    return pi_hat, c_hat, mu_hat


# ------------------------- H5 dataset selection (NEW) ------------------------- #

def pick_x_dataset(hf: h5py.File, preferred_res: Optional[int]) -> Tuple[str, int]:
    """
    Pick the FCGR dataset in an H5 file.

    Priority:
      1) If 'X' exists: use it (legacy single-resolution files)
      2) If preferred_res is provided and 'X_fcgr_<preferred_res>' exists: use it
      3) Otherwise: use the largest available 'X_fcgr_<res>' dataset

    Returns: (dataset_name, res)
    """
    if "X" in hf:
        X = hf["X"]
        if X.ndim != 3:
            raise RuntimeError(f"Dataset 'X' must be (N,res,res). Got shape {X.shape}.")
        res = int(X.shape[1])
        return "X", res

    hits: List[Tuple[int, str]] = []
    for k in hf.keys():
        m = re.fullmatch(r"X_fcgr_(\d+)", k)
        if m:
            hits.append((int(m.group(1)), k))

    if not hits:
        raise RuntimeError("No FCGR dataset found. Expected 'X' or 'X_fcgr_<res>'.")

    hits.sort()  # ascending

    if preferred_res is not None:
        want = f"X_fcgr_{int(preferred_res)}"
        for r, name in hits:
            if name == want:
                return name, int(r)
        # If preferred not found, fall through to largest
        printv(f"Preferred resolution {preferred_res} not found in H5; falling back to largest available.", "warn")

    r, name = hits[-1]  # largest res
    return name, int(r)


# ------------------------- Config + path resolution ------------------------- #

@dataclass
class ENConfig:
    dataset: str
    h5_in: Optional[Path]      # amp style single file
    pept_root: Optional[Path]  # peptidereactor data root
    out_dir: Path
    out_json: Path

    # elkan noto params
    k_folds: int
    epochs: int
    batch_size: int
    lr: float
    hidden_dim: int
    seed: int
    device: str

    # robustness params
    dropout: float
    use_temperature_scaling: bool
    calib_frac: float
    repeats_per_qn: int

    # peptidereactor discovery + synthetic PU
    pept_h5_glob: str
    qns: List[float]

    # NEW: which FCGR resolution to read (for multi-res H5)
    fcgr_resolution: Optional[int]


def _resolve_config_path(user_path: Optional[str]) -> Path:
    if user_path:
        p = Path(user_path)
        if not p.exists():
            raise FileNotFoundError(f"Config not found: {p}")
        return p.resolve()

    candidate = PROJECT_ROOT / "sample_config.yaml"
    if candidate.exists():
        return candidate.resolve()

    raise FileNotFoundError(
        f"Could not find sample_config.yaml at {candidate}. Use --config to specify it explicitly."
    )


def _find_h5_recursive(root: Path, filename: str) -> Optional[Path]:
    if not root.exists():
        return None
    hits = list(root.rglob(filename))
    if not hits:
        return None
    hits.sort()
    return hits[0]


def load_en_config(config_path: Path) -> ENConfig:
    load_config(str(config_path))
    cfg = get_config()

    dataset = (cfg.get("dataset") or "peptidereactor").strip()
    paths_cfg = cfg.get("paths", {}) or {}
    ds_paths = paths_cfg.get(dataset, {}) or {}

    in_root = Path(ds_paths.get("data", paths_cfg.get("data_dir", "./data")))
    out_root = Path(ds_paths.get("out", paths_cfg.get("out_dir", "./outputs")))

    pe = cfg.get("prior_estimation", {}) or {}
    en = pe.get("paramElkanNoto", {}) or {}

    out_subdir = pe.get("out_subdir", "prior_estimation")
    out_dir = out_root / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = en.get("device", None)
    if dev is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = str(dev)

    out_json = out_dir / "pi_elkan_noto.json"

    # AMP: single H5 name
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

    # Peptidereactor: many per-problem H5 files under its data root
    pept_root = in_root if dataset.lower() == "peptidereactor" else None
    pept_h5_glob = str(en.get("pept_h5_glob", "*.h5"))

    # qn fraction(s)
    qn_default = float(en.get("unlabeled_qn", 0.03))
    qns_list = en.get("unlabeled_qns", None)

    if qns_list is None:
        qns = [qn_default]
    else:
        if isinstance(qns_list, (list, tuple)):
            qns = [float(x) for x in qns_list]
        else:
            qns = [float(qns_list)]
        if not qns:
            qns = [qn_default]

    qns = [float(np.clip(q, 0.0, 0.999)) for q in qns]

    # robustness params
    dropout = float(en.get("dropout", 0.3))
    use_ts = bool(en.get("use_temperature_scaling", True))
    calib_frac = float(en.get("calib_frac", 0.10))
    repeats = int(en.get("repeats_per_qn", 10))

    # NEW: resolution selection (used for peptidereactor multi-res H5)
    pre = cfg.get("preprocessing", {}) or {}
    fcgr_res = pre.get("fcgr_resolution", None)
    fcgr_res = int(fcgr_res) if fcgr_res is not None else None

    return ENConfig(
        dataset=dataset,
        h5_in=h5_in,
        pept_root=pept_root,
        out_dir=out_dir,
        out_json=out_json,
        k_folds=int(en.get("k_folds", 5)),
        epochs=int(en.get("epochs", 8)),
        batch_size=int(en.get("batch_size", 512)),
        lr=float(en.get("lr", 1e-3)),
        hidden_dim=int(en.get("hidden_dim", 256)),
        seed=int(en.get("seed", 123)),
        device=device,
        dropout=dropout,
        use_temperature_scaling=use_ts,
        calib_frac=calib_frac,
        repeats_per_qn=repeats,
        pept_h5_glob=pept_h5_glob,
        qns=qns,
        fcgr_resolution=fcgr_res,
    )


# ------------------------- Peptidereactor helpers ------------------------- #

def discover_peptidereactor_h5_files(root: Path, pattern: str) -> List[Path]:
    """
    Discover per-problem H5 files like:
      data/peptidereactor/acp_anticp/acp_anticp.h5
    """
    if not root.exists():
        return []

    hits = sorted(root.rglob(pattern))
    exclude_names = {"problems.h5", "fcgr_kaos.h5"}
    hits = [p for p in hits if p.is_file() and p.suffix == ".h5" and p.name not in exclude_names]
    return hits


def make_synthetic_pu_labels(
    y_supervised: np.ndarray,
    qn: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Convert supervised y (1=pos, 0=neg) into PU-style y_pu:
      - keep most positives labeled (y_pu=1)
      - qn fraction of positives into unlabeled pool (y_pu=0)
      - all negatives are unlabeled (y_pu=0)
    """
    y = np.asarray(y_supervised).astype(np.int64)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]

    if len(pos) == 0 or len(neg) == 0:
        raise RuntimeError(f"Need both positives and negatives to build PU. Got P={len(pos)} N={len(neg)}")

    n_qn = int(round(float(qn) * len(pos)))
    n_qn = min(max(n_qn, 0), len(pos) - 1)  # ensure >=1 labeled positive remains

    qn_idx = rng.choice(pos, size=n_qn, replace=False) if n_qn > 0 else np.array([], dtype=np.int64)

    y_pu = np.zeros_like(y, dtype=np.int8)
    y_pu[pos] = 1
    y_pu[qn_idx] = 0  # hidden positives become unlabeled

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
    """
    Generate a stable, distinct seed per (problem, qn, rep).
    """
    h = 0
    for ch in label:
        h = (h * 131 + ord(ch)) % 1_000_000_007
    qn_key = int(round(qn * 1_000_000))
    return int((base_seed + 1009 * rep + 9176 * qn_key + h) % 2_147_483_647)


def estimate_from_h5_file_repeated(
    h5_path: Path,
    en_cfg: ENConfig,
    label: str,
    qn: float,
) -> Dict[str, Any]:
    """
    For a single (problem, qn):
      - repeat synthetic hiding R times with different seeds
      - estimate pi_hat per repeat
      - return mean + std (and per-repeat list)

    NEW: supports multi-resolution H5 by picking X or X_fcgr_<res>.
    """
    with h5py.File(h5_path, "r") as hf:
        if "y" not in hf:
            raise RuntimeError(f"[{label}] Expected dataset 'y' at root of {h5_path}")

        x_name, picked_res = pick_x_dataset(hf, preferred_res=en_cfg.fcgr_resolution)
        X = hf[x_name][:]     # (N,res,res)
        y_sup = hf["y"][:]    # supervised pos/neg

    if X.ndim != 3:
        raise RuntimeError(f"[{label}] {x_name} must be (N,res,res). Got {X.shape}.")

    N, r1, r2 = X.shape
    if r1 != r2:
        raise RuntimeError(f"[{label}] X must be square (res,res). Got {X.shape}.")

    X_flat = X.reshape(N, r1 * r1).astype(np.float32)

    # supervised true prior
    y_sup_int = np.asarray(y_sup).astype(np.int64)
    n_pos_total = int((y_sup_int == 1).sum())
    pi_true = float(n_pos_total / float(max(N, 1)))

    repeats = []
    first_pu_stats: Optional[Dict[str, int]] = None

    R = max(int(en_cfg.repeats_per_qn), 1)

    for rep in range(R):
        rep_seed = _stable_repeat_seed(en_cfg.seed, label, float(qn), rep)
        rng = np.random.default_rng(rep_seed)

        y_pu, pu_stats = make_synthetic_pu_labels(y_sup, qn, rng)
        if first_pu_stats is None:
            first_pu_stats = pu_stats

        idx_P = np.where(y_pu == 1)[0]
        idx_U = np.where(y_pu == 0)[0]

        X_P = X_flat[idx_P]
        X_U = X_flat[idx_U]

        printv(
            f"[{label}] X={x_name} res={r1} qn={qn:.3f} rep={rep+1}/{R} "
            f"qnP={pu_stats['n_qn_pos']} labeledP={pu_stats['n_labeled_pos']} U={pu_stats['n_unlabeled']}",
            "info",
        )

        pi_hat, c_hat, mu_hat = estimate_pi_elkan_noto_crossfit_separate_folds(
            X_P=X_P,
            X_U=X_U,
            k_folds=en_cfg.k_folds,
            device=en_cfg.device,
            epochs=en_cfg.epochs,
            batch_size=en_cfg.batch_size,
            lr=en_cfg.lr,
            hidden_dim=en_cfg.hidden_dim,
            dropout=en_cfg.dropout,
            seed=rep_seed,  # vary seed per repeat
            use_temperature_scaling=en_cfg.use_temperature_scaling,
            calib_frac=en_cfg.calib_frac,
        )

        repeats.append({
            "rep": rep,
            "seed": int(rep_seed),
            "pi_hat": float(pi_hat),
            "c_hat": float(c_hat),
            "mu_hat": float(mu_hat),
        })

    pi_vals = np.array([r["pi_hat"] for r in repeats], dtype=np.float64)
    c_vals = np.array([r["c_hat"] for r in repeats], dtype=np.float64)
    mu_vals = np.array([r["mu_hat"] for r in repeats], dtype=np.float64)

    pi_mean = float(pi_vals.mean())
    c_mean = float(c_vals.mean())
    mu_mean = float(mu_vals.mean())

    pi_std = float(pi_vals.std(ddof=1)) if len(pi_vals) >= 2 else 0.0
    c_std = float(c_vals.std(ddof=1)) if len(c_vals) >= 2 else 0.0
    mu_std = float(mu_vals.std(ddof=1)) if len(mu_vals) >= 2 else 0.0

    out: Dict[str, Any] = {
        "problem": label,
        "qn": float(qn),
        "input_h5": str(h5_path),

        # NEW: which X dataset we used
        "x_dataset": str(x_name),
        "res": int(r1),

        "pi_true_supervised": float(pi_true),

        # reference PU stats (from rep 0)
        **(first_pu_stats or {}),

        # aggregated estimates
        "pi_hat": float(pi_mean),
        "c_hat": float(c_mean),
        "mu_hat": float(mu_mean),
        "pi_hat_std": float(pi_std),
        "c_hat_std": float(c_std),
        "mu_hat_std": float(mu_std),

        # per-repeat details
        "repeats": repeats,
        "n_repeats": int(R),
        "use_temperature_scaling": bool(en_cfg.use_temperature_scaling),
        "calib_frac": float(en_cfg.calib_frac),
    }
    return out


# ------------------------- CLI ------------------------- #

def parse_args():
    p = argparse.ArgumentParser(
        description="Estimate PU class prior pi via Elkan–Noto (cross-fitted). "
                    "For peptidereactor: build synthetic PU by moving qn fraction of positives into unlabeled."
    )
    p.add_argument("--config", default=None, help="Path to YAML config (optional).")
    p.add_argument(
        "--only",
        default=None,
        help="(peptidereactor only) Run only problems whose path contains this substring (e.g. 'acp_anticp').",
    )
    return p.parse_args()


def main():
    args = parse_args()
    config_path = _resolve_config_path(args.config)

    printv(f"Using config: {config_path}", "info")
    en_cfg = load_en_config(config_path)

    printv(f"Dataset: {en_cfg.dataset}", "info")
    printv(f"Output dir: {en_cfg.out_dir}", "info")
    printv(f"Output JSON: {en_cfg.out_json}", "info")
    printv(
        f"Params: k_folds={en_cfg.k_folds} epochs={en_cfg.epochs} "
        f"batch_size={en_cfg.batch_size} lr={en_cfg.lr} hidden_dim={en_cfg.hidden_dim} "
        f"seed={en_cfg.seed} device={en_cfg.device}",
        "info",
    )
    printv(
        f"Robustness: dropout={en_cfg.dropout} temp_scaling={en_cfg.use_temperature_scaling} "
        f"calib_frac={en_cfg.calib_frac} repeats_per_qn={en_cfg.repeats_per_qn}",
        "info",
    )
    if (en_cfg.dataset or "").lower() == "peptidereactor":
        printv(f"FCGR resolution (preferred): {en_cfg.fcgr_resolution}", "info")

    # seeds
    np.random.seed(en_cfg.seed)
    torch.manual_seed(en_cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(en_cfg.seed)

    results: Dict[str, Any] = {
        "method": "elkan_noto_crossfit_separate_folds",
        "dataset": en_cfg.dataset,
        "params": {
            "k_folds": en_cfg.k_folds,
            "epochs": en_cfg.epochs,
            "batch_size": en_cfg.batch_size,
            "lr": en_cfg.lr,
            "hidden_dim": en_cfg.hidden_dim,
            "seed": en_cfg.seed,
            "device": en_cfg.device,
            "dropout": en_cfg.dropout,
            "use_temperature_scaling": en_cfg.use_temperature_scaling,
            "calib_frac": en_cfg.calib_frac,
            "repeats_per_qn": en_cfg.repeats_per_qn,
            "fcgr_resolution": en_cfg.fcgr_resolution,  # NEW
        },
        "runs": [],
    }

    # ---------------- AMP: single H5 ----------------
    if (en_cfg.dataset or "").lower() != "peptidereactor":
        assert en_cfg.h5_in is not None
        printv(f"Input H5: {en_cfg.h5_in}", "info")

        with h5py.File(en_cfg.h5_in, "r") as hf:
            if "X" not in hf or "y" not in hf:
                raise RuntimeError(f"AMP expects datasets 'X' and 'y'. Missing in {en_cfg.h5_in}")
            X = hf["X"][:]  # (N,res,res)
            y = hf["y"][:]  # PU: 1=pos labeled, 0=unlabeled

        idx_P = np.where(y == 1)[0]
        idx_U = np.where(y == 0)[0]
        if len(idx_P) == 0 or len(idx_U) == 0:
            raise RuntimeError(f"Need both positives (y==1) and unlabeled (y==0). Got P={len(idx_P)}, U={len(idx_U)}.")

        if X.ndim != 3:
            raise RuntimeError(f"X must be (N,res,res). Got {X.shape}.")
        N, r1, r2 = X.shape
        if r1 != r2:
            raise RuntimeError("X must be square (res,res).")

        X_flat = X.reshape(N, r1 * r1).astype(np.float32)
        X_P = X_flat[idx_P]
        X_U = X_flat[idx_U]

        pi_hat, c_hat, mu_hat = estimate_pi_elkan_noto_crossfit_separate_folds(
            X_P=X_P,
            X_U=X_U,
            k_folds=en_cfg.k_folds,
            device=en_cfg.device,
            epochs=en_cfg.epochs,
            batch_size=en_cfg.batch_size,
            lr=en_cfg.lr,
            hidden_dim=en_cfg.hidden_dim,
            dropout=en_cfg.dropout,
            seed=en_cfg.seed,
            use_temperature_scaling=en_cfg.use_temperature_scaling,
            calib_frac=en_cfg.calib_frac,
        )

        results["input_h5"] = str(en_cfg.h5_in)
        results["runs"].append({
            "problem": "global",
            "N": int(N),
            "nP": int(len(idx_P)),
            "nU": int(len(idx_U)),
            "res": int(r1),
            "pi_hat": float(pi_hat),
            "c_hat": float(c_hat),
            "mu_hat": float(mu_hat),
        })

    # --------- Peptidereactor: many per-problem H5 ---------
    else:
        assert en_cfg.pept_root is not None
        root = en_cfg.pept_root
        printv(f"Peptidereactor root: {root}", "info")
        printv(f"Discover H5 with glob: {en_cfg.pept_h5_glob}", "info")
        printv(f"qns: {en_cfg.qns}", "info")

        files = discover_peptidereactor_h5_files(root, en_cfg.pept_h5_glob)
        if args.only:
            files = [p for p in files if args.only in str(p)]
        if not files:
            raise RuntimeError(f"No problem H5 files found under {root} (pattern={en_cfg.pept_h5_glob}).")

        results["input_root"] = str(root)
        results["discovered_files"] = [str(p) for p in files]

        for p in files:
            label = p.parent.name
            printv(f"[problem] {label} -> {p}", "info")

            problem_entry: Dict[str, Any] = {
                "problem": label,
                "input_h5": str(p),
                "qns": list(en_cfg.qns),
                "runs_by_qn": [],
            }

            for qn in en_cfg.qns:
                printv(f"[problem={label}] qn={qn:.3f}", "info")
                run = estimate_from_h5_file_repeated(p, en_cfg, label=label, qn=float(qn))
                problem_entry["runs_by_qn"].append(run)

            results["runs"].append(problem_entry)

    # save JSON
    en_cfg.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    printv(f"Wrote: {en_cfg.out_json}", "info")

    # summary
    pis: List[float] = []
    if (en_cfg.dataset or "").lower() == "peptidereactor":
        for pr in results["runs"]:
            for rr in pr.get("runs_by_qn", []):
                if "pi_hat" in rr:
                    pis.append(float(rr["pi_hat"]))
    else:
        for rr in results["runs"]:
            if "pi_hat" in rr:
                pis.append(float(rr["pi_hat"]))

    if pis:
        printv(f"Done. pi_hat(mean): min={min(pis):.6f} max={max(pis):.6f} (n={len(pis)})", "info")


if __name__ == "__main__":
    main()