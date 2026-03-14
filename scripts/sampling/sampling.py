# sampling.py
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import os

os.environ["OPTUNA_EXECUTOR"] = "ThreadPoolExecutor"

import re
import math
import random
import json
from datetime import datetime

import h5py
import numpy as np
import xgboost as xgb

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression

from helpers.helpers import printv


# -------------------------------
# defaults
# -------------------------------
Q_MIN, Q_MAX, Q_STEP = 0.5, 1.00, 0.05

POS_HIDDEN_MIN, POS_HIDDEN_MAX = 0.0, 0.15
POS_HIDDEN_STEPS = 11  # 0.00 .. 0.10

# HARD POLICY: optimize only on 128 (if available)
FCGR_OPTIMIZE_RES = 128


# -------------------------------
# Utilities
# -------------------------------
def clamp(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))


def pick_k(q: float, nU: int, rn_min: int) -> int:
    return min(max(int(math.ceil(q * nU)), rn_min, 1), nU)


def group_done(g: h5py.Group) -> bool:
    try:
        return bool(g.attrs.get("done", False))
    except Exception:
        return False


def ensure_group(parent: h5py.Group, name: str) -> h5py.Group:
    if name in parent:
        return parent[name]
    return parent.create_group(name)


# -------------------------------
# H5 encoding discovery
# -------------------------------
def list_fcgr_variants(hf: h5py.File) -> List[Tuple[int, str, str]]:
    """
    Returns sorted list of (res, dataset_name, variant) where variant in {"raw","norm"}.

    Supports:
      - Peptidereactor: X_fcgr_<res>, X_fcgr_<res>_norm
      - AMP: X, X_norm   (res inferred from shape)
    """
    out: List[Tuple[int, str, str]] = []

    # AMP style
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


# -------------------------------
# Best-params store (JSON)
# -------------------------------
def _params_key(
    sampler_name: str,
    h5_in: Path,
    encoding: str,
    pos_hidden: float,
    tag: str,
) -> str:
    # tag should include resolution+variant (e.g. "fcgr_128_raw", "kmer_2", "ohe")
    return f"{sampler_name}|{h5_in.name}|{encoding}|{tag}|ph={pos_hidden:.3f}"


def load_best_params(store_path: Path) -> Dict[str, Any]:
    if not store_path.exists():
        return {}
    with open(store_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_best_params(store_path: Path, data: Dict[str, Any]) -> None:
    store_path.parent.mkdir(parents=True, exist_ok=True)
    with open(store_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)

def exact_random_q_from_counts(n_pos: int, n_neg: int, pos_hidden: float) -> float:
    """
    Exact negative fraction inside U under the same corruption logic used in
    _run_one_dataset, including integer rounding and clipping.
    """
    min_pos_in_P = max(20, int(round(0.10 * n_pos)))

    if pos_hidden == 0.0:
        n_pos_to_move = 0
    else:
        n_pos_to_move = int(round((pos_hidden / max(1.0 - pos_hidden, 1e-12)) * n_neg))
        n_pos_to_move = max(1, n_pos_to_move)

    n_pos_to_move = min(n_pos_to_move, max(0, n_pos - min_pos_in_P))

    u_size = n_neg + n_pos_to_move
    if u_size <= 0:
        return 1.0

    return float(n_neg / u_size)
# -------------------------------
# NEW: average params per sampler from best_params_store
# -------------------------------
def average_params_from_store(
    store_path: Path,
    sampler_name: str,
    encoding: str,
    tag_regex: str,
) -> Dict[str, Any]:
    """
    Compute averaged params for a sampler from best_params_store.

    We average keys that exist:
      - q_rn (float) -> mean
      - rn_min (int) -> rounded mean

    Filters records by:
      rec["sampler"] == sampler_name
      rec["encoding"] == encoding
      re.fullmatch(tag_regex, rec["tag"])
    """
    if store_path is None or (not store_path.exists()):
        return {}

    store = load_best_params(store_path)

    q_vals: List[float] = []
    rn_vals: List[int] = []

    for rec in store.values():
        if not isinstance(rec, dict):
            continue
        if str(rec.get("sampler", "")).strip().lower() != str(sampler_name).strip().lower():
            continue
        if str(rec.get("encoding", "")).strip() != str(encoding).strip():
            continue

        tag = str(rec.get("tag", "")).strip()
        if not re.fullmatch(tag_regex, tag):
            continue

        params = rec.get("params", None)
        if not isinstance(params, dict):
            continue

        if "q_rn" in params:
            try:
                q_vals.append(float(params["q_rn"]))
            except Exception:
                pass
        if "rn_min" in params:
            try:
                rn_vals.append(int(params["rn_min"]))
            except Exception:
                pass

    out: Dict[str, Any] = {}
    if q_vals:
        out["q_rn"] = float(np.mean(q_vals))
    if rn_vals:
        out["rn_min"] = int(round(float(np.mean(rn_vals))))
    return out


# -------------------------------------------------
# Run sampler over pos_hidden levels into ONE output H5
# OUTPUT POLICY: one file per problem + sampler method.
# Inside that file, you can write multiple encodings.
# -------------------------------------------------
def run_sampler_over_hide_levels(
    sampler_ctor,
    h5_in: Path,
    h5_out: Path,
    hide_levels: Optional[List[float]] = None,
    optimize: bool = True,
    encoding: Union[str, List[str]] = "fcgr_raw",
    best_params_store: Optional[Path] = None,
    reuse_best_params: bool = True,
    optimize_fcgr_res: Optional[int] = None,
    optimize_each_fcgr_resolution: bool = False,
    seeds: Optional[List[int]] = None,
    # output
    store_X: bool = False,
    compress_X: bool = True,
    compression: str = "gzip",
    compression_opts: int = 4,
    # Optuna caps (optional)
    optuna_n_trials_max: int = 60,
    optuna_n_jobs: int = 4,
) -> None:
    """
    Writes ONE H5 file per (problem, sampler method).

    Structure:
      /seed_123/ph_00/<encoding_group>/...
      /seed_456/ph_00/<encoding_group>/...
      /seed_789/ph_00/<encoding_group>/...

    For FCGR encodings:
      encoding="fcgr_raw" or "fcgr_norm"
      groups: res_<res>_<raw|norm>
    """
    h5_out.parent.mkdir(parents=True, exist_ok=True)

    if hide_levels is None or len(hide_levels) == 0:
        hide_levels = list(np.linspace(POS_HIDDEN_MIN, POS_HIDDEN_MAX, POS_HIDDEN_STEPS))

    if seeds is None or len(seeds) == 0:
        seeds = [123, 456, 789]

    enc_list = [encoding] if isinstance(encoding, str) else list(encoding)

    with h5py.File(h5_out, "a") as hf_out:
        sampler_name = sampler_ctor().name
        hf_out.attrs["source_h5"] = str(h5_in)
        hf_out.attrs["sampler"] = sampler_name
        hf_out.attrs["pos_hidden_min"] = POS_HIDDEN_MIN
        hf_out.attrs["pos_hidden_max"] = POS_HIDDEN_MAX
        hf_out.attrs["created_at"] = datetime.utcnow().isoformat() + "Z"
        hf_out.attrs["store_X"] = bool(store_X)
        hf_out.attrs["seeds"] = ",".join(str(int(s)) for s in seeds)

        touched = set()
        if "encodings" in hf_out.attrs:
            try:
                touched = set(str(hf_out.attrs["encodings"]).split(","))
            except Exception:
                touched = set()

        avg_params_by_encoding: Dict[str, Dict[str, Any]] = {}
        if best_params_store is not None and best_params_store.exists():
            avg_params_by_encoding["fcgr_raw"] = average_params_from_store(
                best_params_store,
                sampler_name=sampler_name,
                encoding="fcgr_raw",
                tag_regex=r"fcgr_128_raw",
            )
            avg_params_by_encoding["fcgr_norm"] = average_params_from_store(
                best_params_store,
                sampler_name=sampler_name,
                encoding="fcgr_norm",
                tag_regex=r"fcgr_128_norm",
            )

            if avg_params_by_encoding.get("fcgr_raw"):
                printv(f"[avg-params] {sampler_name} fcgr_raw -> {avg_params_by_encoding['fcgr_raw']}", "info")
            if avg_params_by_encoding.get("fcgr_norm"):
                printv(f"[avg-params] {sampler_name} fcgr_norm -> {avg_params_by_encoding['fcgr_norm']}", "info")

        for seed in seeds:
            seed_tag = f"seed_{int(seed)}"
            grp_seed = ensure_group(hf_out, seed_tag)
            grp_seed.attrs["seed"] = int(seed)

            for h in hide_levels:
                ph_tag = f"ph_{int(round(100 * h)):02d}"
                grp_ph = ensure_group(grp_seed, ph_tag)
                grp_ph.attrs["pos_hidden_target"] = float(h)

                sampler = sampler_ctor(seed=int(seed))
                sampler.unlabeled_pos_hidden = float(h)

                for enc in enc_list:
                    enc_str = str(enc)

                    printv(
                        f"[run] sampler={sampler.name} seed={seed} pos_hidden={h:.2f} encoding={enc_str} -> /{seed_tag}/{ph_tag}",
                        "info",
                    )

                    # Only use averaged params when we are NOT optimizing each FCGR resolution.
                    force_global = None
                    if not optimize_each_fcgr_resolution:
                        force_global = avg_params_by_encoding.get(enc_str, {})
                        force_global = force_global if isinstance(force_global, dict) and force_global else None

                    sampler.run_on_file(
                        h5_in=h5_in,
                        hf_out=grp_ph,
                        optimize=optimize,
                        encoding=enc_str,
                        best_params_store=best_params_store,
                        reuse_best_params=reuse_best_params,
                        optimize_fcgr_res=(
                            int(optimize_fcgr_res)
                            if optimize_fcgr_res is not None
                            else int(FCGR_OPTIMIZE_RES)
                        ),
                        optimize_each_fcgr_resolution=bool(optimize_each_fcgr_resolution),
                        force_params_global=force_global,
                        store_X=store_X,
                        compress_X=compress_X,
                        compression=compression,
                        compression_opts=compression_opts,
                        optuna_n_trials_max=int(optuna_n_trials_max),
                        optuna_n_jobs=int(optuna_n_jobs),
                    )
                    touched.add(enc_str)

                grp_ph.attrs["done"] = True
                grp_ph.attrs["done_at"] = datetime.utcnow().isoformat() + "Z"

        hf_out.attrs["encodings"] = ",".join(sorted(touched))

# -------------------------------
# Base sampler
# -------------------------------
@dataclass
class Sampler:
    name: str
    seed: int = 123
    unlabeled_pos_hidden: float = 0.0

    true_pos: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    true_neg: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    idx_U: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    idx_pos_keep: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    idx_neg_keep: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))

    last_best_params: Dict[str, Any] = field(default_factory=dict)

    def confusion_u(self) -> Tuple[int, int, int, int]:
        """
        Binary evaluation on U only.

        Prediction convention:
          - idx_neg_keep           => predicted negative (reliable negative)
          - idx_U \\ idx_neg_keep  => predicted positive / not-negative

        Ground truth inside U:
          - true_neg ∩ idx_U => actual negative
          - true_pos ∩ idx_U => actual positive
        """
        if self.idx_U.size == 0:
            return 0, 0, 0, 0

        pred_neg = np.unique(self.idx_neg_keep)
        pred_pos = np.setdiff1d(self.idx_U, pred_neg)

        true_neg_u = np.intersect1d(self.idx_U, self.true_neg)
        true_pos_u = np.intersect1d(self.idx_U, self.true_pos)

        tn = int(len(np.intersect1d(pred_neg, true_neg_u)))
        fn = int(len(np.intersect1d(pred_neg, true_pos_u)))
        tp = int(len(np.intersect1d(pred_pos, true_pos_u)))
        fp = int(len(np.intersect1d(pred_pos, true_neg_u)))

        return tp, tn, fp, fn

    def mcc_u(self) -> float:
        tp, tn, fp, fn = self.confusion_u()
        denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        if denom <= 0.0:
            return 0.0
        return float((tp * tn - fp * fn) / denom)

    def metric(self) -> float:
        # Optuna minimizes, so minimize negative MCC
        return float(-self.mcc_u())

    def neg_precision_fnrate_negrecall(self) -> Tuple[float, float, float]:
        tp, tn, fp, fn = self.confusion_u()

        neg_precision = tn / float(tn + fn) if (tn + fn) > 0 else 0.0
        fn_rate = fn / float(fn + tp) if (fn + tp) > 0 else 0.0
        neg_recall = tn / float(tn + fp) if (tn + fp) > 0 else 0.0

        return float(neg_precision), float(fn_rate), float(neg_recall)

    def run_on_file(
        self,
        h5_in: Path,
        hf_out: h5py.Group,
        optimize: bool = False,
        encoding: str = "fcgr_raw",
        best_params_store: Optional[Path] = None,
        reuse_best_params: bool = True,
        optimize_fcgr_res: int = 64,
        optimize_each_fcgr_resolution: bool = False,
        force_params_global: Optional[Dict[str, Any]] = None,
        store_X: bool = False,
        compress_X: bool = True,
        compression: str = "gzip",
        compression_opts: int = 4,
        optuna_n_trials_max: int = 60,
        optuna_n_jobs: int = 4,
        max_features_global: Optional[int] = None,
    ) -> Dict[str, Any]:
        random.seed(self.seed)
        np.random.seed(self.seed)

        with h5py.File(h5_in, "r") as hf:
            y = hf["y"][:]
            seqs_raw = hf["seqs"][:]
            seqs = [s.decode() if isinstance(s, (bytes, bytearray)) else str(s) for s in seqs_raw]

            X_cache: Dict[str, np.ndarray] = {}

            def get_X_flat(dsname: str) -> np.ndarray:
                if dsname in X_cache:
                    return X_cache[dsname]
                X = hf[dsname][:]
                Xf = X.reshape(X.shape[0], -1).astype(np.float32, copy=False)
                if max_features_global is not None and Xf.shape[1] > int(max_features_global):
                    rs = np.random.RandomState(self.seed)
                    feat_idx = rs.choice(Xf.shape[1], size=int(max_features_global), replace=False)
                    Xf = Xf[:, feat_idx].astype(np.float32, copy=False)
                X_cache[dsname] = Xf
                return Xf

            def _maybe_load_best(tag: str) -> Optional[Dict[str, Any]]:
                if best_params_store is None or not reuse_best_params:
                    return None
                store = load_best_params(best_params_store)
                key = _params_key(self.name, h5_in, encoding, float(self.unlabeled_pos_hidden), tag=tag)
                rec = store.get(key, None)
                if isinstance(rec, dict):
                    lp = rec.get("params", None)
                    if isinstance(lp, dict) and lp:
                        return lp
                return None

            def _maybe_save_best(tag: str, params: Dict[str, Any]) -> None:
                if best_params_store is None:
                    return
                store = load_best_params(best_params_store)
                key = _params_key(self.name, h5_in, encoding, float(self.unlabeled_pos_hidden), tag=tag)
                store[key] = {
                    "params": params,
                    "saved_at": datetime.utcnow().isoformat() + "Z",
                    "sampler": self.name,
                    "h5_in": str(h5_in),
                    "encoding": encoding,
                    "tag": tag,
                    "pos_hidden": float(self.unlabeled_pos_hidden),
                }
                save_best_params(best_params_store, store)

            def _run_one_dataset(
                ds_name: str,
                out_group: h5py.Group,
                extra_tag: str,
                do_optimize: bool,
                force_params: Optional[Dict[str, Any]] = None,
            ) -> Dict[str, Any]:
                N = int(hf[ds_name].shape[0])
                pos = np.where(y == 1)[0]
                neg = np.where(y == 0)[0]
                if len(pos) == 0 or len(neg) == 0:
                    raise RuntimeError("Need at least one pos and one neg in the input H5.")

                self.true_pos = pos.copy()
                self.true_neg = neg.copy()

                pos_hidden = float(self.unlabeled_pos_hidden)
                if pos_hidden < POS_HIDDEN_MIN - 1e-12 or pos_hidden > POS_HIDDEN_MAX + 1e-12:
                    raise RuntimeError(
                        f"pos_hidden (unlabeled_pos_hidden) must be in [{POS_HIDDEN_MIN}, {POS_HIDDEN_MAX}], got {pos_hidden}."
                    )

                min_pos_in_P = max(20, int(round(0.10 * len(pos))))

                if pos_hidden == 0.0:
                    n_pos_to_move = 0
                else:
                    n_pos_to_move = int(round((pos_hidden / max(1.0 - pos_hidden, 1e-12)) * len(neg)))
                    n_pos_to_move = max(1, n_pos_to_move)

                n_pos_to_move = min(n_pos_to_move, max(0, len(pos) - min_pos_in_P))

                if n_pos_to_move > 0:
                    pos_selected = np.random.choice(len(pos), size=n_pos_to_move, replace=False)
                    self.pos_moved = pos[pos_selected]
                    idx_P = np.setdiff1d(pos, self.pos_moved)
                    self.idx_U = np.concatenate([neg, self.pos_moved])
                else:
                    idx_P = pos
                    self.idx_U = neg

                rs = np.random.RandomState(self.seed)
                self.idx_U = rs.permutation(self.idx_U)

                if len(idx_P) < min_pos_in_P:
                    raise RuntimeError(
                        f"After PU corruption, only {len(idx_P)} positives in P, but need at least {min_pos_in_P}."
                    )

                positives_in_U = np.intersect1d(self.idx_U, self.true_pos)
                real_pos_hidden = len(positives_in_U) / float(len(self.idx_U)) if len(self.idx_U) else 0.0
                printv(f"real pos_hidden in U = {real_pos_hidden:.4f}", "debug")

                X_flat = get_X_flat(ds_name)
                if X_flat.shape[0] != N:
                    raise RuntimeError(f"Feature rows mismatch for {ds_name}: {X_flat.shape[0]} vs {N}")

                extra_kwargs: Dict[str, Any] = {}
                if isinstance(self, NNPUSampler):
                    out_dir = Path(hf_out.file.filename).parent
                    ph_tag = f"ph_{int(round(self.unlabeled_pos_hidden * 100)):02d}"
                    model_name = f"{h5_in.stem}_nnpu_{extra_tag}_{ph_tag}.pt"

                    extra_kwargs = {
                        "model_path_hint": (out_dir / model_name) if self.save_model else None,
                        "cache_key": ("nnpu", str(h5_in), extra_tag, len(idx_P), len(self.idx_U), X_flat.shape[1]),
                    }

                best: Dict[str, Any] = {}

                # Random baseline: do NOT optimize q.
                # Use the exact negative fraction in U implied by the actual corruption logic.
                if isinstance(self, RandomSampler):
                    q_exact = exact_random_q_from_counts(
                        n_pos=len(pos),
                        n_neg=len(neg),
                        pos_hidden=pos_hidden,
                    )
                    params_random = {
                        "q_rn": q_exact,
                        "rn_min": int(self.rn_min),
                    }
                    self.last_best_params = dict(params_random)
                    self.sample(X_flat, idx_P, self.idx_U, **params_random, **extra_kwargs)

                elif force_params_global is not None and isinstance(force_params_global, dict) and force_params_global:
                    self.last_best_params = dict(force_params_global)
                    self.sample(X_flat, idx_P, self.idx_U, **force_params_global, **extra_kwargs)

                elif force_params is not None and isinstance(force_params, dict) and force_params:
                    self.last_best_params = dict(force_params)
                    self.sample(X_flat, idx_P, self.idx_U, **force_params, **extra_kwargs)

                else:
                    loaded = _maybe_load_best(extra_tag)
                    if loaded is not None:
                        self.last_best_params = dict(loaded)
                        self.sample(X_flat, idx_P, self.idx_U, **loaded, **extra_kwargs)
                    else:
                        if do_optimize and hasattr(self, "param_space"):
                            best = self.optimize_bayesian(
                                X_flat,
                                idx_P,
                                self.idx_U,
                                extra_sample_kwargs=extra_kwargs,
                                n_trials_max=int(optuna_n_trials_max),
                                n_jobs=int(optuna_n_jobs),
                            )
                            self.last_best_params = dict(best)
                            self.sample(X_flat, idx_P, self.idx_U, **best, **extra_kwargs)
                            _maybe_save_best(extra_tag, best)
                        else:
                            self.last_best_params = {}
                            self.sample(X_flat, idx_P, self.idx_U, **extra_kwargs)

                self._write_subset(
                    out_group=out_group,
                    X_h5=hf[ds_name],
                    seqs=seqs,
                    idx_P_labeled=idx_P,
                    encoding=encoding,
                    extra_tag=extra_tag,
                    store_X=store_X,
                    compress_X=compress_X,
                    compression=compression,
                    compression_opts=compression_opts,
                )
                return best

            printv(f"Encoding: {encoding}", "info")

            if encoding == "ohe":
                grp_name = "ohe"
                if grp_name in hf_out and group_done(hf_out[grp_name]):
                    printv(f"[resume-skip] /{grp_name} already done", "info")
                    return {}
                g = ensure_group(hf_out, grp_name)
                best = _run_one_dataset("X_ohe", g, extra_tag="ohe", do_optimize=optimize)
                g.attrs["done"] = True
                return best

            if encoding.startswith("kmer_"):
                grp_name = encoding
                if grp_name in hf_out and group_done(hf_out[grp_name]):
                    printv(f"[resume-skip] /{grp_name} already done", "info")
                    return {}
                ds_name = f"X_{encoding}"
                if ds_name not in hf:
                    raise KeyError(f"Missing dataset '{ds_name}' in {h5_in}")
                g = ensure_group(hf_out, grp_name)
                best = _run_one_dataset(ds_name, g, extra_tag=encoding, do_optimize=optimize)
                g.attrs["done"] = True
                return best

            if encoding in ("fcgr", "fcgr_raw", "fcgr_norm"):
                fcgr_variant = "raw" if encoding in ("fcgr", "fcgr_raw") else "norm"

                fcgr_all = list_fcgr_variants(hf)
                fcgr_sets = [(res, key, var) for (res, key, var) in fcgr_all if var == fcgr_variant]

                if not fcgr_sets:
                    raise KeyError(
                        f"No FCGR '{fcgr_variant}' datasets found in {h5_in}. Available={fcgr_all}"
                    )

                fcgr_sets.sort(key=lambda t: t[0])
                res_list = [r for r, _, _ in fcgr_sets]
                target_res = int(optimize_fcgr_res)

                # Every resolution optimizes its own quantile/params
                if bool(optimize_each_fcgr_resolution):
                    all_best: Dict[str, Any] = {}
                    for res, key, var in fcgr_sets:
                        grp_name = f"res_{res}_{var}"
                        tag_res = f"fcgr_{res}_{var}"

                        if grp_name in hf_out and group_done(hf_out[grp_name]):
                            printv(f"[resume-skip] FCGR {var} res={res} already done", "info")
                            loaded = _maybe_load_best(tag_res)
                            all_best[str(res)] = loaded if isinstance(loaded, dict) else {}
                            continue

                        g = ensure_group(hf_out, grp_name)
                        printv(f"[{self.name}] FCGR {var}: optimizing res={res}", "info")
                        best = _run_one_dataset(
                            key,
                            g,
                            extra_tag=tag_res,
                            do_optimize=bool(optimize),
                        )
                        g.attrs["done"] = True
                        all_best[str(res)] = dict(best) if isinstance(best, dict) else {}

                    return all_best

                # Single optimization resolution; others reuse its params
                do_any_opt = bool(optimize) and (target_res in res_list)

                if len(fcgr_sets) == 1:
                    res, key, var = fcgr_sets[0]
                    grp_name = f"res_{res}_{var}"
                    if grp_name in hf_out and group_done(hf_out[grp_name]):
                        printv(f"[resume-skip] /{grp_name} already done", "info")
                        return {}
                    g = ensure_group(hf_out, grp_name)
                    do_opt_here = do_any_opt and (res == target_res)
                    best = _run_one_dataset(key, g, extra_tag=f"fcgr_{res}_{var}", do_optimize=do_opt_here)
                    g.attrs["done"] = True
                    return best

                all_best: Dict[str, Any] = {}
                best_opt: Dict[str, Any] = {}

                if target_res in res_list:
                    grp_opt = f"res_{target_res}_{fcgr_variant}"
                    tag_opt = f"fcgr_{target_res}_{fcgr_variant}"
                    key_opt = next(k for (r, k, v) in fcgr_sets if r == target_res and v == fcgr_variant)

                    if grp_opt in hf_out and group_done(hf_out[grp_opt]):
                        printv(f"[resume-skip] FCGR {fcgr_variant} res={target_res} already done", "info")
                        loaded = _maybe_load_best(tag_opt)
                        if loaded is not None:
                            best_opt = loaded
                    else:
                        gopt = ensure_group(hf_out, grp_opt)
                        printv(
                            f"[{self.name}] FCGR {fcgr_variant}: optimizing ONLY on res={target_res}",
                            "info",
                        )
                        best_opt = _run_one_dataset(
                            key_opt,
                            gopt,
                            extra_tag=tag_opt,
                            do_optimize=bool(do_any_opt),
                        )
                        gopt.attrs["done"] = True

                    all_best[str(target_res)] = dict(best_opt) if isinstance(best_opt, dict) else {}
                else:
                    printv(
                        f"[{self.name}] FCGR {fcgr_variant}: res={target_res} not available; running without optimization.",
                        "info",
                    )

                for res, key, var in fcgr_sets:
                    grp_res = f"res_{res}_{var}"
                    tag_res = f"fcgr_{res}_{var}"

                    if grp_res in hf_out and group_done(hf_out[grp_res]):
                        printv(f"[resume-skip] FCGR {var} res={res} already done", "info")
                        all_best[str(res)] = {}
                        continue

                    if res == target_res and (target_res in res_list):
                        continue

                    g = ensure_group(hf_out, grp_res)
                    printv(
                        f"[{self.name}] FCGR {var}: res={res} reuse-params-from-{target_res} (no optimize)",
                        "info",
                    )
                    best = _run_one_dataset(
                        key,
                        g,
                        extra_tag=tag_res,
                        do_optimize=False,
                        force_params=(best_opt if best_opt else None),
                    )
                    g.attrs["done"] = True
                    all_best[str(res)] = best

                return all_best

            raise ValueError(f"Unknown encoding: {encoding}")

    def optimize_bayesian(
        self,
        X_flat: np.ndarray,
        idx_P: np.ndarray,
        idx_U: np.ndarray,
        extra_sample_kwargs: Optional[Dict[str, Any]] = None,
        n_trials_max: int = 60,
        n_jobs: int = 4,
    ) -> Dict[str, Any]:
        import optuna
        import warnings
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        from optuna.exceptions import ExperimentalWarning

        warnings.filterwarnings("ignore", category=ExperimentalWarning)

        space = self.param_space()
        sk = extra_sample_kwargs or {}
        dec_precision = 4

        def objective(trial: optuna.Trial) -> float:
            params = {}
            for k, (lo, hi, step, default, typ) in space.items():
                if typ == int:
                    params[k] = trial.suggest_int(k, int(lo), int(hi), step=1)
                else:
                    if step is not None:
                        params[k] = trial.suggest_float(k, float(lo), float(hi), step=float(step))
                    else:
                        params[k] = trial.suggest_float(k, float(lo), float(hi), step=10 ** (-dec_precision))
            try:
                self.sample(X_flat, idx_P, idx_U, **params, **sk)
                return self.metric()
            except Exception:
                return float("inf")

        sampler = optuna.samplers.TPESampler(seed=self.seed, multivariate=True, group=True)
        study = optuna.create_study(direction="minimize", sampler=sampler)

        trial0 = {}
        for k, (lo, hi, step, default, typ) in space.items():
            if typ == int:
                trial0[k] = int(max(int(lo), min(int(hi), int(default))))
            else:
                trial0[k] = float(max(float(lo), min(float(hi), float(default))))
        study.enqueue_trial(trial0)

        cpu = os.cpu_count() or 4
        n_jobs_eff = max(1, min(int(n_jobs), int(cpu)))

        study.optimize(objective, n_jobs=n_jobs_eff, n_trials=int(n_trials_max))

        best_params = study.best_params
        best_score = study.best_value
        best_params_rounded = {
            k: round(v, dec_precision) if isinstance(v, float) else v
            for k, v in best_params.items()
        }
        printv(f"[{self.name}] best={best_params_rounded} score={best_score:6f}", "info")
        return best_params_rounded

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kw) -> None:
        raise NotImplementedError

    def _write_subset(
        self,
        out_group: h5py.Group,
        X_h5,
        seqs: List[str],
        idx_P_labeled: np.ndarray,
        encoding: str = "fcgr_raw",
        extra_tag: str = "",
        store_X: bool = False,
        compress_X: bool = True,
        compression: str = "gzip",
        compression_opts: int = 4,
    ) -> None:
        if self.idx_pos_keep.size == 0:
            self.idx_pos_keep = idx_P_labeled.copy()
        if self.idx_neg_keep.size == 0:
            raise RuntimeError(f"[{self.name}] No negatives selected.")

        keep = np.concatenate([self.idx_pos_keep, self.idx_neg_keep])
        y_new = np.concatenate(
            [np.ones(len(self.idx_pos_keep), np.int8), np.zeros(len(self.idx_neg_keep), np.int8)]
        )

        order = np.argsort(keep)
        keep = keep[order]
        y_new = y_new[order]
        seqs_new = [seqs[i] for i in keep]

        for k in list(out_group.keys()):
            del out_group[k]

        out_group.create_dataset("y", data=y_new, dtype=np.int8)
        out_group.create_dataset("seqs", data=np.array(seqs_new, dtype=h5py.string_dtype()))
        out_group.create_dataset("orig_idx", data=keep, dtype=np.int64)

        if store_X:
            X_new = X_h5[keep]
            ds_kwargs = {}
            if compress_X:
                ds_kwargs = dict(
                    chunks=True,
                    compression=str(compression),
                    compression_opts=int(compression_opts),
                    shuffle=True,
                )
            out_group.create_dataset(
                "X",
                data=X_new.astype(np.float32, copy=False),
                dtype=np.float32,
                **ds_kwargs,
            )

        out_group.attrs["sampler"] = self.name
        out_group.attrs["pos_hidden"] = float(self.unlabeled_pos_hidden)

        neg_precision, fn_rate, neg_recall = self.neg_precision_fnrate_negrecall()
        out_group.attrs["encoding"] = encoding
        out_group.attrs["neg_precision"] = float(neg_precision)
        out_group.attrs["fn_rate"] = float(fn_rate)
        out_group.attrs["neg_recall"] = float(neg_recall)

        # Backward-compatible aliases if downstream code expects old names
        out_group.attrs["tn_rate"] = float(neg_precision)
        out_group.attrs["tn_recall"] = float(neg_recall)

        out_group.attrs["best_params"] = str(self.last_best_params)
        out_group.attrs["tag"] = extra_tag
        out_group.attrs["store_X"] = bool(store_X)

        out_group.attrs["done"] = True
        out_group.attrs["done_at"] = datetime.utcnow().isoformat() + "Z"

        if hasattr(self, "q_rn"):
            try:
                out_group.attrs["q_rn"] = float(getattr(self, "q_rn"))
            except Exception:
                pass
        if hasattr(self, "rn_min"):
            try:
                out_group.attrs["rn_min"] = int(getattr(self, "rn_min"))
            except Exception:
                pass

        tp, tn, fp, fn = self.confusion_u()
        out_group.attrs["tp_u"] = int(tp)
        out_group.attrs["tn_u"] = int(tn)
        out_group.attrs["fp_u"] = int(fp)
        out_group.attrs["fn_u"] = int(fn)
        out_group.attrs["mcc_u"] = float(self.mcc_u())


# -------------------------------
# Shared “q_rn selects lowest scores” base
# -------------------------------
@dataclass
class QRNSampler(Sampler):
    q_rn: float = 0.90
    rn_min: int = 10

    def param_space(self) -> Dict[str, Tuple[float, float, Optional[float], Any, type]]:
        return {"q_rn": (Q_MIN, Q_MAX, Q_STEP, float(self.q_rn), float)}

    def score_U(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kw) -> np.ndarray:
        raise NotImplementedError

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kw) -> None:
        self.q_rn = float(kw.get("q_rn", self.q_rn))
        self.rn_min = int(kw.get("rn_min", self.rn_min))
        self.idx_pos_keep = idx_P.copy()

        scores = self.score_U(X_flat, idx_P, idx_U, **kw)
        k = pick_k(self.q_rn, len(idx_U), self.rn_min)

        random_tie_breakers = np.random.rand(len(scores))
        indices = np.lexsort((random_tie_breakers, scores))
        top_k_indices = indices[:k]
        self.idx_neg_keep = np.sort(idx_U[top_k_indices])


# -------------------------------
# Implementations
# -------------------------------
@dataclass
class RandomSampler(Sampler):
    name: str = "random"
    q_rn: float = 0.90
    rn_min: int = 10

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kw) -> None:
        """
        Random baseline.

        IMPORTANT:
        - deterministic per (seed, pos_hidden)
        - identical RN subset across FCGR resolutions
        - still varies across seeds
        """
        self.q_rn = float(kw.get("q_rn", self.q_rn))
        self.rn_min = int(kw.get("rn_min", self.rn_min))
        self.idx_pos_keep = idx_P.copy()

        k = pick_k(self.q_rn, len(idx_U), self.rn_min)

        # deterministic RNG for fairness
        seed_eff = int(self.seed + round(self.unlabeled_pos_hidden * 1000))
        rs = np.random.RandomState(seed_eff)

        self.idx_neg_keep = np.sort(rs.choice(idx_U, size=k, replace=False))
@dataclass
class CentroidSampler(QRNSampler):
    name: str = "centroid"

    def score_U(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kw) -> np.ndarray:
        c = X_flat[idx_P].mean(axis=0)
        d = X_flat[idx_U] - c
        dist2 = np.einsum("ij,ij->i", d, d)
        return -dist2


@dataclass
class OCSVMSampler(QRNSampler):
    name: str = "ocsvm"
    kernel: str = "linear"
    nu: float = 0.1
    gamma: float = 0.1
    max_train_P: int = 5000

    def _subsample_idx(self, idx: np.ndarray, max_n: int) -> np.ndarray:
        if max_n <= 0 or len(idx) <= max_n:
            return idx
        pick = np.random.choice(len(idx), size=max_n, replace=False)
        return idx[pick]

    def score_U(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kw) -> np.ndarray:
        idxP = self._subsample_idx(idx_P, int(self.max_train_P))
        oc = OneClassSVM(kernel=self.kernel, nu=self.nu, gamma=self.gamma)
        oc.fit(X_flat[idxP])
        return oc.decision_function(X_flat[idx_U]).ravel()


@dataclass
class IsolationForestSampler(QRNSampler):
    name: str = "iforest"
    n_estimators: int = 100
    max_samples: Any = "auto"
    max_train_P: int = 20000

    def _subsample_idx(self, idx: np.ndarray, max_n: int) -> np.ndarray:
        if max_n <= 0 or len(idx) <= max_n:
            return idx
        pick = np.random.choice(len(idx), size=max_n, replace=False)
        return idx[pick]

    def score_U(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kw) -> np.ndarray:
        idxP = self._subsample_idx(idx_P, int(self.max_train_P))
        iso = IsolationForest(
            n_estimators=int(self.n_estimators),
            max_samples=self.max_samples,
            contamination="auto",
            random_state=self.seed,
            n_jobs=1,
        )
        iso.fit(X_flat[idxP])
        return iso.decision_function(X_flat[idx_U]).ravel()


@dataclass
class DecoySampler(QRNSampler):
    name: str = "decoy"
    num_round: int = 150
    eval_frac: float = 0.0
    early_stopping_rounds: int = 25
    max_train_U: int = 50000
    max_train_P: int = 10000
    max_features: Optional[int] = None

    _cached_key: Optional[Tuple[Any, ...]] = None
    _cached_scores: Optional[np.ndarray] = None
    _cached_order: Optional[np.ndarray] = None

    def param_space(self):
        return {
            "q_rn": (Q_MIN, Q_MAX, Q_STEP, float(self.q_rn), float),
            "rn_min": (10, 200, 10, int(self.rn_min), int),
        }

    def _subsample_idx(self, idx: np.ndarray, max_n: int) -> np.ndarray:
        if max_n <= 0 or len(idx) <= max_n:
            return idx
        pick = np.random.choice(len(idx), size=max_n, replace=False)
        return idx[pick]

    def _ensure_cached(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray) -> None:
        key = (
            len(idx_P),
            len(idx_U),
            X_flat.shape[1],
            self.num_round,
            self.seed,
            self.max_train_U,
            self.max_train_P,
            self.max_features,
        )
        if self._cached_key == key and self._cached_scores is not None and self._cached_order is not None:
            return

        np.random.seed(self.seed)
        random.seed(self.seed)

        idx_P_tr = self._subsample_idx(idx_P, int(self.max_train_P))
        idx_U_pool = self._subsample_idx(idx_U, int(self.max_train_U))

        n_decoy = min(len(idx_P_tr) * 2, len(idx_U_pool))
        decoy = np.random.choice(idx_U_pool, size=n_decoy, replace=False)

        train_idx = np.concatenate([idx_P_tr, decoy])
        y = np.concatenate([np.ones(len(idx_P_tr)), np.zeros(len(decoy))]).astype(np.int32)

        Xtr = X_flat[train_idx]

        feat_idx = None
        if self.max_features is not None and 0 < self.max_features < Xtr.shape[1]:
            feat_idx = np.random.choice(Xtr.shape[1], size=int(self.max_features), replace=False)
            Xtr = Xtr[:, feat_idx]

        dtrain = xgb.DMatrix(Xtr, label=y)

        cpu = os.cpu_count() or 4
        nthread = max(1, cpu // 2)

        params = dict(
            objective="binary:logistic",
            eval_metric="auc",
            max_depth=4,
            eta=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            seed=self.seed,
            nthread=int(nthread),
            tree_method="hist",
        )

        if self.eval_frac and self.eval_frac > 0.0:
            n = len(train_idx)
            n_val = max(1, int(self.eval_frac * n))
            perm = np.random.permutation(n)
            va = perm[:n_val]
            tr = perm[n_val:]

            dtr = xgb.DMatrix(Xtr[tr], label=y[tr])
            dva = xgb.DMatrix(Xtr[va], label=y[va])
            model = xgb.train(
                params,
                dtr,
                num_boost_round=int(self.num_round),
                evals=[(dtr, "train"), (dva, "valid")],
                early_stopping_rounds=int(self.early_stopping_rounds),
                verbose_eval=False,
            )
        else:
            model = xgb.train(params, dtrain, num_boost_round=int(self.num_round), verbose_eval=False)

        XU = X_flat[idx_U]
        if feat_idx is not None:
            XU = XU[:, feat_idx]

        sU = model.predict(xgb.DMatrix(XU))
        order = np.argsort(sU)

        self._cached_key = key
        self._cached_scores = sU
        self._cached_order = order

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kw) -> None:
        self.q_rn = float(kw.get("q_rn", self.q_rn))
        self.rn_min = int(kw.get("rn_min", self.rn_min))
        self.idx_pos_keep = idx_P.copy()

        self._ensure_cached(X_flat, idx_P, idx_U)
        k = pick_k(self.q_rn, len(idx_U), self.rn_min)
        self.idx_neg_keep = np.sort(idx_U[self._cached_order[:k]])  # type: ignore[index]


@dataclass
class SpySampler(QRNSampler):
    name: str = "spy"
    spy_ratio: float = 0.15
    num_round: int = 300
    max_train_U: int = 50000
    max_train_P: int = 10000

    _cached_key: Optional[Tuple[Any, ...]] = None
    _cached_scores: Optional[np.ndarray] = None
    _cached_order: Optional[np.ndarray] = None

    def param_space(self):
        return {
            "q_rn": (Q_MIN, Q_MAX, Q_STEP, float(self.q_rn), float),
            "rn_min": (10, 200, 10, int(self.rn_min), int),
        }

    def _subsample_idx(self, idx: np.ndarray, max_n: int) -> np.ndarray:
        if max_n <= 0 or len(idx) <= max_n:
            return idx
        pick = np.random.choice(len(idx), size=max_n, replace=False)
        return idx[pick]

    def _ensure_cached(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray) -> None:
        key = (
            len(idx_P),
            len(idx_U),
            X_flat.shape[1],
            float(self.spy_ratio),
            int(self.num_round),
            int(self.max_train_P),
            int(self.max_train_U),
            int(self.seed),
        )
        if self._cached_key == key and self._cached_scores is not None and self._cached_order is not None:
            return

        np.random.seed(self.seed)
        random.seed(self.seed)

        if len(idx_P) < 2:
            raise RuntimeError("[spy] Need at least 2 positives.")

        idx_P_tr = self._subsample_idx(idx_P, int(self.max_train_P))
        idx_U_pool = self._subsample_idx(idx_U, int(self.max_train_U))

        if len(idx_P_tr) < 2:
            raise RuntimeError("[spy] After subsampling, need at least 2 positives.")

        n_spy = max(1, int(self.spy_ratio * len(idx_P_tr)))
        n_spy = min(n_spy, len(idx_P_tr) - 1)

        spy_local = np.random.choice(len(idx_P_tr), size=n_spy, replace=False)
        spy_idx = idx_P_tr[spy_local]
        real_P = np.setdiff1d(idx_P_tr, spy_idx)

        neg_pool = np.concatenate([idx_U_pool, spy_idx])
        train_idx = np.concatenate([real_P, neg_pool])
        y_train = np.concatenate(
            [np.ones(len(real_P), dtype=np.int32), np.zeros(len(neg_pool), dtype=np.int32)]
        )

        Xtr = X_flat[train_idx]
        dtrain = xgb.DMatrix(Xtr, label=y_train)

        cpu = os.cpu_count() or 4
        nthread = max(1, cpu // 2)

        params = dict(
            objective="binary:logistic",
            eval_metric="auc",
            max_depth=4,
            eta=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            seed=self.seed,
            nthread=int(nthread),
            tree_method="hist",
        )

        model = xgb.train(params=params, dtrain=dtrain, num_boost_round=int(self.num_round), verbose_eval=False)

        scores_U = model.predict(xgb.DMatrix(X_flat[idx_U])).astype(np.float32)
        order = np.argsort(scores_U)

        self._cached_key = key
        self._cached_scores = scores_U
        self._cached_order = order

    def score_U(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kw) -> np.ndarray:
        self._ensure_cached(X_flat, idx_P, idx_U)
        return self._cached_scores  # type: ignore


@dataclass
class ClassPosteriorSampler(QRNSampler):
    name: str = "class_posterior"

    C: float = 1.0
    solver: str = "lbfgs"
    max_iter: int = 80
    tol: float = 1e-2

    hold_out_ratio: float = 0.1
    max_train_P: int = 3000
    max_train_U: int = 10000

    _cached_key: Optional[Tuple[Any, ...]] = None
    _cached_scores: Optional[np.ndarray] = None
    _cached_order: Optional[np.ndarray] = None

    def param_space(self):
        return {
            "q_rn": (Q_MIN, Q_MAX, Q_STEP, float(self.q_rn), float),
            "rn_min": (10, 200, 10, int(self.rn_min), int),
        }

    def _subsample_idx(self, idx: np.ndarray, max_n: int) -> np.ndarray:
        if max_n <= 0 or len(idx) <= max_n:
            return idx
        pick = np.random.choice(len(idx), size=max_n, replace=False)
        return idx[pick]

    def _fit_elkan_noto_lr(self, Xp: np.ndarray, Xu: np.ndarray) -> Tuple[LogisticRegression, float]:
        rs = np.random.RandomState(self.seed)

        nP = len(Xp)
        if nP < 2:
            raise RuntimeError("[class_posterior] Need at least 2 positives to estimate c_hat.")

        ho = int(round(float(self.hold_out_ratio) * nP))
        ho = max(1, min(ho, nP - 1))
        perm = rs.permutation(nP)
        idx_ho = perm[:ho]
        idx_tr = perm[ho:]

        Xp_tr = Xp[idx_tr]
        Xp_ho = Xp[idx_ho]

        X_train = np.vstack([Xp_tr, Xu]).astype(np.float32, copy=False)
        y_train = np.concatenate(
            [np.ones(len(Xp_tr), dtype=np.int32), np.zeros(len(Xu), dtype=np.int32)]
        )

        clf = LogisticRegression(
            C=float(self.C),
            solver=str(self.solver),
            max_iter=int(self.max_iter),
            tol=float(self.tol),
        )
        clf.fit(X_train, y_train)

        p_ho = clf.predict_proba(Xp_ho)[:, 1]
        c_hat = float(np.mean(p_ho))
        c_hat = max(c_hat, 1e-6)
        return clf, c_hat

    def _ensure_cached(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray) -> None:
        key = (
            len(idx_P),
            len(idx_U),
            X_flat.shape[1],
            float(self.C),
            str(self.solver),
            int(self.max_iter),
            float(self.tol),
            float(self.hold_out_ratio),
            int(self.max_train_P),
            int(self.max_train_U),
            int(self.seed),
        )
        if self._cached_key == key and self._cached_scores is not None and self._cached_order is not None:
            return

        np.random.seed(self.seed)
        random.seed(self.seed)

        idx_P_tr = self._subsample_idx(idx_P, int(self.max_train_P))
        idx_U_tr = self._subsample_idx(idx_U, int(self.max_train_U))

        Xp = X_flat[idx_P_tr]
        Xu = X_flat[idx_U_tr]

        clf, c_hat = self._fit_elkan_noto_lr(Xp=Xp, Xu=Xu)

        p_s = clf.predict_proba(X_flat[idx_U])[:, 1].astype(np.float32)
        p_y = (p_s / c_hat).astype(np.float32)
        np.clip(p_y, 0.0, 1.0, out=p_y)

        self._cached_key = key
        self._cached_scores = p_y
        self._cached_order = np.argsort(p_y)

    def score_U(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kw) -> np.ndarray:
        self._ensure_cached(X_flat, idx_P, idx_U)
        return self._cached_scores  # type: ignore


# -------------------------------
# nnPU
# -------------------------------
class MLP(nn.Module):
    def __init__(self, D: int, H: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(D, H),
            nn.ReLU(True),
            nn.Dropout(0.5),
            nn.Linear(H, H),
            nn.ReLU(True),
            nn.Dropout(0.5),
            nn.Linear(H, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def nnpu_predict_proba(model: nn.Module, X: np.ndarray, device: str, bs: int = 4096) -> np.ndarray:
    model.eval()
    out = np.zeros(len(X), np.float32)
    Xt = torch.from_numpy(X).float()
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = Xt[i : i + bs].to(device)
            out[i : i + bs] = torch.sigmoid(model(xb)).cpu().numpy()
    return out


def estimate_pi_elkan_noto(
    X_P: np.ndarray,
    X_U: np.ndarray,
    device: str,
    epochs: int = 3,
    batch_size: int = 512,
    lr: float = 5e-4,
    hidden_dim: int = 128,
    max_steps_per_epoch: int = 200,
) -> float:
    nP, D = X_P.shape
    nU = X_U.shape[0]
    model = MLP(D, hidden_dim).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss()

    XP = torch.from_numpy(X_P).float().to(device)
    XU = torch.from_numpy(X_U).float().to(device)

    steps = max(nP, nU) // batch_size + 1
    steps = min(steps, max_steps_per_epoch)
    half = max(batch_size // 2, 1)

    for _ in range(epochs):
        model.train()
        for _ in range(steps):
            ip = torch.randint(0, nP, (half,), device=device)
            iu = torch.randint(0, nU, (half,), device=device)
            x = torch.cat([XP[ip], XU[iu]], dim=0)
            y = torch.cat([torch.ones(half, device=device), torch.zeros(half, device=device)], dim=0)

            opt.zero_grad()
            loss = bce(model(x), y)
            loss.backward()
            opt.step()

    prob_P = nnpu_predict_proba(model, X_P, device=device)
    prob_U = nnpu_predict_proba(model, X_U, device=device)

    c_hat = float(prob_P.mean())
    mu_hat = float(prob_U.mean())
    pi_hat = mu_hat / max(c_hat, 1e-8)
    return float(np.clip(pi_hat, 1e-6, 1.0 - 1e-6))


def train_nnpu(
    X_P: np.ndarray,
    X_U: np.ndarray,
    pi: float,
    device: str,
    epochs: int = 3,
    batch_size: int = 1024,
    lr: float = 5e-4,
    hidden_dim: int = 128,
    max_steps_per_epoch: int = 200,
) -> nn.Module:
    model = MLP(X_P.shape[1], hidden_dim).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    n_p = X_P.shape[0]
    n_u = X_U.shape[0]

    rs = np.random.RandomState(42)
    idx_p = rs.permutation(n_p)
    idx_u = rs.permutation(n_u)

    XP = torch.from_numpy(X_P[idx_p]).float().to(device)
    XU = torch.from_numpy(X_U[idx_u]).float().to(device)

    steps = max(len(XP), len(XU)) // batch_size + 1
    steps = min(steps, max_steps_per_epoch)

    for _ in range(epochs):
        model.train()
        for _ in range(steps):
            ip = torch.randint(0, len(XP), (batch_size,), device=device)
            iu = torch.randint(0, len(XU), (batch_size,), device=device)

            lp = model(XP[ip])
            lu = model(XU[iu])

            loss_pos = pi * bce(lp, torch.ones_like(lp)).mean()
            loss_u = bce(lu, torch.zeros_like(lu)).mean()
            loss_p_as_neg = bce(lp, torch.zeros_like(lp)).mean()

            loss_neg = loss_u - pi * loss_p_as_neg
            loss = loss_pos if loss_neg.item() < 0 else (loss_pos + loss_neg)

            opt.zero_grad()
            loss.backward()
            opt.step()

    return model


@dataclass
class NNPUSampler(QRNSampler):
    name: str = "nnpu"
    hidden_dim: int = 128
    lr: float = 5e-4
    epochs: int = 3
    batch_size: int = 1024

    pi: Optional[float] = None
    pi_est_epochs: int = 3
    pi_est_batch_size: int = 512

    max_steps_per_epoch: int = 200
    max_train_P: int = 5000
    max_train_U: int = 50000

    save_model: bool = True
    last_model_path: Optional[str] = None

    _cached_key: Optional[Tuple[Any, ...]] = None
    _cached_scores: Optional[np.ndarray] = None
    _cached_order: Optional[np.ndarray] = None

    def _device(self) -> str:
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _subsample(self, X: np.ndarray, max_n: int) -> np.ndarray:
        if max_n <= 0 or len(X) <= max_n:
            return X
        idx = np.random.choice(len(X), size=max_n, replace=False)
        return X[idx]

    def _ensure_cached(
        self,
        X_flat: np.ndarray,
        idx_P: np.ndarray,
        idx_U: np.ndarray,
        model_path_hint: Optional[Path] = None,
        cache_key: Optional[Tuple[Any, ...]] = None,
    ) -> None:
        key = cache_key if cache_key is not None else (
            len(idx_P),
            len(idx_U),
            X_flat.shape[1],
            self.hidden_dim,
            self.epochs,
            self.batch_size,
            self.lr,
            self.max_steps_per_epoch,
            self.max_train_P,
            self.max_train_U,
        )
        if self._cached_key == key and self._cached_scores is not None and self._cached_order is not None:
            return

        device = self._device()
        X_P_full, X_U_full = X_flat[idx_P], X_flat[idx_U]

        X_P = self._subsample(X_P_full, int(self.max_train_P))
        X_U = self._subsample(X_U_full, int(self.max_train_U))

        pi = float(self.pi) if self.pi is not None else estimate_pi_elkan_noto(
            X_P=X_P,
            X_U=X_U,
            device=device,
            epochs=int(self.pi_est_epochs),
            batch_size=int(self.pi_est_batch_size),
            lr=float(self.lr),
            hidden_dim=int(self.hidden_dim),
            max_steps_per_epoch=int(self.max_steps_per_epoch),
        )

        model = train_nnpu(
            X_P=X_P,
            X_U=X_U,
            pi=pi,
            device=device,
            epochs=int(self.epochs),
            batch_size=int(self.batch_size),
            lr=float(self.lr),
            hidden_dim=int(self.hidden_dim),
            max_steps_per_epoch=int(self.max_steps_per_epoch),
        )

        if self.save_model and model_path_hint is not None:
            model_path_hint.parent.mkdir(parents=True, exist_ok=True)

            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "input_dim": int(X_flat.shape[1]),
                    "hidden_dim": int(self.hidden_dim),
                    "pi": float(pi),
                    "epochs": int(self.epochs),
                    "batch_size": int(self.batch_size),
                    "lr": float(self.lr),
                    "seed": int(self.seed),
                },
                model_path_hint,
            )

            self.last_model_path = str(model_path_hint)
        else:
            self.last_model_path = None

        scores_fullU = nnpu_predict_proba(model, X_U_full, device=device)
        self._cached_key = key
        self._cached_scores = scores_fullU
        self._cached_order = np.argsort(scores_fullU)

    def score_U(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kw) -> np.ndarray:
        self._ensure_cached(
            X_flat,
            idx_P,
            idx_U,
            model_path_hint=kw.get("model_path_hint"),
            cache_key=kw.get("cache_key"),
        )
        return self._cached_scores  # type: ignore


# -------------------------------
# Registry
# -------------------------------
SAMPLERS = {
    "random": RandomSampler,
    "centroid": CentroidSampler,
    "ocsvm": OCSVMSampler,
    "iforest": IsolationForestSampler,
    "decoy": DecoySampler,
    "spy": SpySampler,
    "class_posterior": ClassPosteriorSampler,
    "nnpu": NNPUSampler,
}


# -------------------------------
# Convenience: enforce "one file per problem and sampling method"
# -------------------------------
def default_output_path(problem_h5: Path, out_dir: Optional[Path], sampler_name: str) -> Path:
    """
    problem_h5: .../<problem>/<problem>.h5
    output:     <out_dir or problem_h5.parent>/sampling_<sampler>.h5
    """
    base = out_dir if out_dir is not None else problem_h5.parent
    base.mkdir(parents=True, exist_ok=True)
    return base / f"sampling_{sampler_name}.h5"


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--h5_in", type=str, required=True, help="Input problem H5 (e.g. <problem>/<problem>.h5)")
    ap.add_argument("--sampler", type=str, required=True, choices=sorted(SAMPLERS.keys()))
    ap.add_argument("--out_dir", type=str, default="", help="Optional output dir; defaults to input folder")
    ap.add_argument(
        "--encoding",
        type=str,
        default="fcgr_raw",
        help="Comma-separated list: fcgr_raw,fcgr_norm,ohe,kmer_2,kmer_3",
    )
    ap.add_argument("--optimize", action="store_true", help="Enable Optuna (ONLY runs on FCGR res=128).")
    ap.add_argument("--best_params_store", type=str, default="", help="JSON path for best params cache")
    ap.add_argument("--reuse_best_params", action="store_true", help="Reuse cached params if available")
    ap.add_argument("--store_X", action="store_true", help="Store selected X subset into output")
    ap.add_argument("--optuna_trials", type=int, default=60)
    ap.add_argument("--optuna_jobs", type=int, default=4)
    ap.add_argument(
        "--seeds",
        type=str,
        default="123,456,789",
        help="Comma-separated seeds (default: 123,456,789)",
    )
    args = ap.parse_args()

    h5_in = Path(args.h5_in)
    if not h5_in.exists():
        raise FileNotFoundError(h5_in)

    out_dir = Path(args.out_dir) if args.out_dir else None
    sampler_ctor = SAMPLERS[args.sampler]

    h5_out = default_output_path(h5_in, out_dir, args.sampler)

    encs = [e.strip() for e in str(args.encoding).split(",") if e.strip()]
    best_store = Path(args.best_params_store) if args.best_params_store else None
    seeds = [int(s.strip()) for s in str(args.seeds).split(",") if s.strip()]

    run_sampler_over_hide_levels(
        sampler_ctor=sampler_ctor,
        h5_in=h5_in,
        h5_out=h5_out,
        hide_levels=None,
        optimize=bool(args.optimize),
        encoding=encs,
        best_params_store=best_store,
        reuse_best_params=bool(args.reuse_best_params),
        seeds=seeds,
        store_X=bool(args.store_X),
        compress_X=True,
        compression="gzip",
        compression_opts=4,
        optuna_n_trials_max=int(args.optuna_trials),
        optuna_n_jobs=int(args.optuna_jobs),
    )

    printv(f"Saved sampling output: {h5_out}", "info")
