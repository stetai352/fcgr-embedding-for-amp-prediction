#!/usr/bin/env python3
from __future__ import annotations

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
def predict_proba(model: nn.Module, X_np: np.ndarray, device: str = "cpu", batch_size: int = 8192) -> np.ndarray:
    model.eval()
    X_t = torch.from_numpy(X_np).float()
    out = np.empty((X_np.shape[0],), dtype=np.float32)

    for i in range(0, X_np.shape[0], batch_size):
        xb = X_t[i:i + batch_size].to(device)
        logits = model(xb)
        out[i:i + batch_size] = torch.sigmoid(logits).cpu().numpy()

    return out


def train_s_classifier(
    X_train: np.ndarray,
    s_train: np.ndarray,
    device: str = "cpu",
    epochs: int = 8,
    batch_size: int = 512,
    lr: float = 1e-3,
    hidden_dim: int = 256,
) -> nn.Module:
    """
    Train an S-classifier to distinguish labeled positives (S=1) vs unlabeled (S=0).
    """
    n, d = X_train.shape
    model = MLP(d, hidden_dim=hidden_dim).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    X_t = torch.from_numpy(X_train).float().to(device)
    s_t = torch.from_numpy(s_train).float().to(device)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        X_t_ep = X_t[perm]
        s_t_ep = s_t[perm]

        total = 0.0
        steps = 0
        for i in range(0, n, batch_size):
            xb = X_t_ep[i:i + batch_size]
            yb = s_t_ep[i:i + batch_size]

            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

            total += float(loss.item())
            steps += 1

        if ep == 1 or ep == epochs:
            #printv(f"  [train] epoch {ep:02d}/{epochs}  loss={total/max(steps,1):.4f}", "debug")
            pass

    return model


# ------------------------- Elkan–Noto with cross-fitting ------------------------- #

def kfold_indices(n: int, k: int, rng: np.random.Generator):
    idx = np.arange(n)
    rng.shuffle(idx)
    folds = np.array_split(idx, k)
    for i in range(k):
        test_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        yield train_idx, test_idx


def estimate_pi_elkan_noto_crossfit(
    X_P: np.ndarray,
    X_U: np.ndarray,
    k_folds: int = 5,
    device: str = "cpu",
    epochs: int = 8,
    batch_size: int = 512,
    lr: float = 1e-3,
    hidden_dim: int = 256,
    seed: int = 123,
) -> Tuple[float, float, float]:
    """
    Cross-fitted Elkan–Noto:
      - train S-classifier on (P vs U)
      - get out-of-fold P(S=1|x)
      - compute:
          c_hat  = E_P[ P(S=1|X) ]
          mu_hat = E_U[ P(S=1|X) ]
          pi_hat = mu_hat / c_hat
    Returns: (pi_hat, c_hat, mu_hat)
    """
    if k_folds < 2:
        raise ValueError("k_folds must be >= 2 for cross-fitting.")

    rng = np.random.default_rng(seed)

    nP, d = X_P.shape
    nU = X_U.shape[0]
    printv(f"P={nP}, U={nU}, D={d}, folds={k_folds}", "info")

    X_all = np.vstack([X_P, X_U]).astype(np.float32)
    s_all = np.concatenate([np.ones(nP, dtype=np.float32), np.zeros(nU, dtype=np.float32)])
    is_pos = np.concatenate([np.ones(nP, dtype=bool), np.zeros(nU, dtype=bool)])

    proba_oof = np.empty((nP + nU,), dtype=np.float32)

    for fold, (tr, te) in enumerate(kfold_indices(nP + nU, k_folds, rng), start=1):
        #printv(f"[fold {fold}/{k_folds}] train={len(tr)} test={len(te)}", "debug")

        model = train_s_classifier(
            X_train=X_all[tr],
            s_train=s_all[tr],
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            hidden_dim=hidden_dim,
        )
        proba_oof[te] = predict_proba(model, X_all[te], device=device, batch_size=max(batch_size, 2048))

    prob_P = proba_oof[is_pos]
    prob_U = proba_oof[~is_pos]

    c_hat = float(prob_P.mean())
    mu_hat = float(prob_U.mean())

    eps = 1e-8
    pi_hat = mu_hat / max(c_hat, eps)
    pi_hat = float(np.clip(pi_hat, 1e-6, 1.0 - 1e-6))

    printv("Elkan–Noto (cross-fit) estimates", "debug")
    printv(f"  c_hat  = {c_hat:.6f}", "debug")
    printv(f"  mu_hat = {mu_hat:.6f}", "debug")
    printv(f"  pi_hat = {pi_hat:.6f}", "debug")

    return pi_hat, c_hat, mu_hat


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

    # peptidereactor discovery + synthetic PU
    pept_h5_glob: str
    hide_pos_fracs: List[float]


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

    # Hide fraction(s)
    hide_pos_frac_default = float(en.get("hide_pos_frac", 0.03))
    hpf = en.get("hide_pos_fracs", None)
    if hpf is None:
        hide_pos_fracs = [hide_pos_frac_default]
    else:
        if isinstance(hpf, (list, tuple)):
            hide_pos_fracs = [float(x) for x in hpf]
        else:
            hide_pos_fracs = [float(hpf)]
        if not hide_pos_fracs:
            hide_pos_fracs = [hide_pos_frac_default]

    # sanity clamp
    hide_pos_fracs = [float(np.clip(h, 0.0, 0.999)) for h in hide_pos_fracs]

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
        pept_h5_glob=pept_h5_glob,
        hide_pos_fracs=hide_pos_fracs,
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
    hide_pos_frac: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Convert supervised y (1=pos, 0=neg) into PU-style y_pu:
      - keep most positives labeled (y_pu=1)
      - hide a fraction of positives into unlabeled pool (y_pu=0)
      - all negatives are unlabeled (y_pu=0)
    """
    y = np.asarray(y_supervised).astype(np.int64)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]

    if len(pos) == 0 or len(neg) == 0:
        raise RuntimeError(f"Need both positives and negatives to build PU. Got P={len(pos)} N={len(neg)}")

    n_hide = int(round(float(hide_pos_frac) * len(pos)))
    # ensure at least 1 labeled positive remains
    n_hide = min(max(n_hide, 0), len(pos) - 1)

    hide_idx = rng.choice(pos, size=n_hide, replace=False) if n_hide > 0 else np.array([], dtype=np.int64)

    y_pu = np.zeros_like(y, dtype=np.int8)
    y_pu[pos] = 1
    y_pu[hide_idx] = 0  # hidden positives become unlabeled

    stats = {
        "n_total": int(len(y)),
        "n_pos_total": int(len(pos)),
        "n_neg_total": int(len(neg)),
        "n_hide_pos": int(len(hide_idx)),
        "n_labeled_pos": int(len(pos) - len(hide_idx)),
        "n_unlabeled": int(len(neg) + len(hide_idx)),
    }
    return y_pu, stats


def estimate_from_h5_file(
    h5_path: Path,
    en_cfg: ENConfig,
    label: str,
    hide_pos_frac: float,
) -> Dict[str, Any]:
    with h5py.File(h5_path, "r") as hf:
        if "X" not in hf or "y" not in hf:
            raise RuntimeError(f"[{label}] Expected datasets 'X' and 'y' at root of {h5_path}")
        X = hf["X"][:]          # (N,res,res)
        y_sup = hf["y"][:]      # supervised pos/neg

    rng = np.random.default_rng(en_cfg.seed)
    y_pu, pu_stats = make_synthetic_pu_labels(y_sup, hide_pos_frac, rng)

    idx_P = np.where(y_pu == 1)[0]
    idx_U = np.where(y_pu == 0)[0]

    N, r1, r2 = X.shape
    if r1 != r2:
        raise RuntimeError(f"[{label}] X must be square (res,res). Got {X.shape}.")

    X_flat = X.reshape(N, r1 * r1).astype(np.float32)
    X_P = X_flat[idx_P]
    X_U = X_flat[idx_U]

    pi_true = float(pu_stats["n_pos_total"] / float(max(pu_stats["n_total"], 1)))

    printv(
        f"[{label}] synthetic PU: hide_pos_frac={hide_pos_frac:.4f} "
        f"hide={pu_stats['n_hide_pos']} | labeledP={pu_stats['n_labeled_pos']} | U={pu_stats['n_unlabeled']}",
        "info",
    )

    pi_hat, c_hat, mu_hat = estimate_pi_elkan_noto_crossfit(
        X_P=X_P,
        X_U=X_U,
        k_folds=en_cfg.k_folds,
        device=en_cfg.device,
        epochs=en_cfg.epochs,
        batch_size=en_cfg.batch_size,
        lr=en_cfg.lr,
        hidden_dim=en_cfg.hidden_dim,
        seed=en_cfg.seed,
    )

    return {
        "problem": label,
        "hide_pos_frac": float(hide_pos_frac),
        "input_h5": str(h5_path),
        "res": int(r1),
        "pi_true_supervised": float(pi_true),
        **pu_stats,
        "pi_hat": float(pi_hat),
        "c_hat": float(c_hat),
        "mu_hat": float(mu_hat),
    }


# ------------------------- CLI ------------------------- #

def parse_args():
    p = argparse.ArgumentParser(
        description="Estimate PU class prior pi via Elkan–Noto (cross-fitted). "
                    "For peptidereactor: build synthetic PU by hiding a fraction of positives."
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

    # seeds
    np.random.seed(en_cfg.seed)
    torch.manual_seed(en_cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(en_cfg.seed)

    results: Dict[str, Any] = {
        "method": "elkan_noto_crossfit",
        "dataset": en_cfg.dataset,
        "params": {
            "k_folds": en_cfg.k_folds,
            "epochs": en_cfg.epochs,
            "batch_size": en_cfg.batch_size,
            "lr": en_cfg.lr,
            "hidden_dim": en_cfg.hidden_dim,
            "seed": en_cfg.seed,
            "device": en_cfg.device,
        },
        "runs": [],
    }

    # ---------------- AMP: single H5 ----------------
    if (en_cfg.dataset or "").lower() != "peptidereactor":
        assert en_cfg.h5_in is not None
        printv(f"Input H5: {en_cfg.h5_in}", "info")

        with h5py.File(en_cfg.h5_in, "r") as hf:
            X = hf["X"][:]  # (N,res,res)
            y = hf["y"][:]  # PU: 1=pos labeled, 0=unlabeled

        idx_P = np.where(y == 1)[0]
        idx_U = np.where(y == 0)[0]
        if len(idx_P) == 0 or len(idx_U) == 0:
            raise RuntimeError(f"Need both positives (y==1) and unlabeled (y==0). Got P={len(idx_P)}, U={len(idx_U)}.")

        N, r1, r2 = X.shape
        if r1 != r2:
            raise RuntimeError("X must be square (res,res).")

        X_flat = X.reshape(N, r1 * r1).astype(np.float32)
        X_P = X_flat[idx_P]
        X_U = X_flat[idx_U]

        pi_hat, c_hat, mu_hat = estimate_pi_elkan_noto_crossfit(
            X_P=X_P,
            X_U=X_U,
            k_folds=en_cfg.k_folds,
            device=en_cfg.device,
            epochs=en_cfg.epochs,
            batch_size=en_cfg.batch_size,
            lr=en_cfg.lr,
            hidden_dim=en_cfg.hidden_dim,
            seed=en_cfg.seed,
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
        printv(f"Hide fractions: {en_cfg.hide_pos_fracs}", "info")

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
                "hide_pos_fracs": list(en_cfg.hide_pos_fracs),
                "runs_by_hide": [],
            }

            for h in en_cfg.hide_pos_fracs:
                printv(f"[problem={label}] hide_pos_frac={h:.3f}", "info")
                run = estimate_from_h5_file(p, en_cfg, label=label, hide_pos_frac=float(h))
                problem_entry["runs_by_hide"].append(run)

            results["runs"].append(problem_entry)

    # save JSON
    en_cfg.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    printv(f"Wrote: {en_cfg.out_json}", "info")

    # summary (handles nested runs for peptidereactor)
    pis: List[float] = []
    if (en_cfg.dataset or "").lower() == "peptidereactor":
        for pr in results["runs"]:
            for rr in pr.get("runs_by_hide", []):
                if "pi_hat" in rr:
                    pis.append(float(rr["pi_hat"]))
    else:
        for rr in results["runs"]:
            if "pi_hat" in rr:
                pis.append(float(rr["pi_hat"]))

    if pis:
        printv(f"Done. pi_hat: min={min(pis):.6f} max={max(pis):.6f} (n={len(pis)})", "info")


if __name__ == "__main__":
    main()
