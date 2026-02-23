# sampling.py
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import os
os.environ["OPTUNA_EXECUTOR"] = "ThreadPoolExecutor"

import itertools
import math
import random
import json
from datetime import datetime

import h5py
import numpy as np
import xgboost as xgb
import pulearn

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.svm import SVC, OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression


from helpers.helpers import printv


# -------------------------------
# defaults (UPDATED)
# -------------------------------
# q_rn search: 0.90 .. 1.00
Q_MIN, Q_MAX, Q_STEP = 0.90, 1.00, 0.01

# positives-hidden range for PU corruption in U (0% .. 10%)
POS_HIDDEN_MIN, POS_HIDDEN_MAX = 0.0, 0.10
POS_HIDDEN_STEPS = 11  # 0.00, 0.01, ..., 0.10

# FCGR optimization resolution target
FCGR_OPTIMIZE_RES = 128


# -------------------------------
# Utilities
# -------------------------------
def clamp(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))


def pick_k(q: float, nU: int, rn_min: int) -> int:
    return min(max(int(math.ceil(q * nU)), rn_min, 1), nU)


def list_fcgr_datasets(hf: h5py.File) -> List[Tuple[int, str]]:
    """Returns sorted list of (resolution, dataset_name) for datasets named 'X_fcgr_<res>'."""
    out: List[Tuple[int, str]] = []
    for k in hf.keys():
        if not isinstance(k, str):
            continue
        if k.startswith("X_fcgr_"):
            try:
                res = int(k.split("_")[-1])
                out.append((res, k))
            except Exception:
                continue
    out.sort(key=lambda t: t[0])
    return out


def group_done(g: h5py.Group) -> bool:
    """Resume helper: a group is considered complete if attrs['done'] is truthy."""
    try:
        return bool(g.attrs.get("done", False))
    except Exception:
        return False


def ensure_group(parent: h5py.Group, name: str) -> h5py.Group:
    """
    Resume helper:
      - If group exists and done=True -> return it (caller may skip).
      - If group exists and not done -> return it (caller may continue filling it).
      - If missing -> create.
    """
    if name in parent:
        return parent[name]
    return parent.create_group(name)


# -------------------------------
# Best-params store (JSON)
# -------------------------------
def _params_key(
    sampler_name: str,
    h5_in: Path,
    encoding: str,
    pos_hidden: float,
) -> str:
    return f"{sampler_name}|{h5_in.name}|{encoding}|ph={pos_hidden:.3f}"


def load_best_params(store_path: Path) -> Dict[str, Any]:
    if not store_path.exists():
        return {}
    with open(store_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_best_params(store_path: Path, data: Dict[str, Any]) -> None:
    store_path.parent.mkdir(parents=True, exist_ok=True)
    with open(store_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)


# -------------------------------------------------
# Run sampler for multiple "positives hidden in U" values
# BUT: write everything into ONE H5 output
# -------------------------------------------------
def run_sampler_over_qn_levels(
    sampler_ctor,
    h5_in: Path,
    h5_out: Path,
    qn_levels: List[float],
    optimize: bool = True,
    encoding: str = "fcgr",
    best_params_store: Optional[Path] = None,
    reuse_best_params: bool = True,
    # OUTPUT SIZE/SPEED IMPROVEMENTS
    store_X: bool = False,
    compress_X: bool = True,
    compression: str = "gzip",
    compression_opts: int = 4,
    # Optuna caps (optional)
    optuna_n_trials_max: int = 60,
    optuna_n_jobs: int = 4,
) -> None:
    """
    Writes ONE H5 file with groups:
      /ph_00/res_128, /ph_00/res_64, ...
      /ph_01/...

    RESUME BEHAVIOR:
      - Does NOT delete ph groups anymore.
      - Skips ph groups with attrs['done']=True.
      - Resumes unfinished ph groups by filling missing res_* groups.
    """
    h5_out.parent.mkdir(parents=True, exist_ok=True)

    if not qn_levels:
        qn_levels = list(np.linspace(POS_HIDDEN_MIN, POS_HIDDEN_MAX, POS_HIDDEN_STEPS))

    with h5py.File(h5_out, "a") as hf_out:
        # file-level metadata (safe to overwrite)
        hf_out.attrs["source_h5"] = str(h5_in)
        hf_out.attrs["sampler"] = sampler_ctor().name
        hf_out.attrs["encoding"] = encoding
        hf_out.attrs["pos_hidden_min"] = POS_HIDDEN_MIN
        hf_out.attrs["pos_hidden_max"] = POS_HIDDEN_MAX
        hf_out.attrs["created_at"] = datetime.utcnow().isoformat() + "Z"
        hf_out.attrs["store_X"] = bool(store_X)

        for h in qn_levels:
            sampler = sampler_ctor()
            sampler.unlabeled_qn = float(h)
            ph_tag = f"ph_{int(round(100*h)):02d}"

            # resume: if ph exists and is done, skip
            if ph_tag in hf_out and group_done(hf_out[ph_tag]):
                printv(f"[resume-skip] {h5_out.name} /{ph_tag} already done", "info")
                continue

            printv(
                f"[run] sampler={sampler.name} pos_hidden={h:.2f} -> group=/{ph_tag}",
                "info",
            )

            # resume: reuse existing group if present
            grp_ph = ensure_group(hf_out, ph_tag)

            sampler.run_on_file(
                h5_in=h5_in,
                hf_out=grp_ph,
                optimize=optimize,
                encoding=encoding,
                best_params_store=best_params_store,
                reuse_best_params=reuse_best_params,
                optimize_fcgr_res=FCGR_OPTIMIZE_RES,
                store_X=store_X,
                compress_X=compress_X,
                compression=compression,
                compression_opts=compression_opts,
                optuna_n_trials_max=int(optuna_n_trials_max),
                optuna_n_jobs=int(optuna_n_jobs),
            )

            # mark this ph group done after successful completion
            grp_ph.attrs["done"] = True
            grp_ph.attrs["done_at"] = datetime.utcnow().isoformat() + "Z"


# -------------------------------
# Base sampler
# -------------------------------
@dataclass
class Sampler:
    name: str
    seed: int = 123
    unlabeled_qn: float = 0.0

    true_pos: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    true_neg: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    idx_pos_keep: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    idx_neg_keep: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))

    last_best_params: Dict[str, Any] = field(default_factory=dict)

    def run_on_file(
        self,
        h5_in: Path,
        hf_out: h5py.Group,
        optimize: bool = False,
        encoding: str = "fcgr",
        best_params_store: Optional[Path] = None,
        reuse_best_params: bool = True,
        optimize_fcgr_res: int = 128,
        store_X: bool = False,
        compress_X: bool = True,
        compression: str = "gzip",
        compression_opts: int = 4,
        optuna_n_trials_max: int = 60,
        optuna_n_jobs: int = 4,
    ) -> Dict[str, Any]:
        random.seed(self.seed)
        np.random.seed(self.seed)

        def _run_one_dataset(
            X_h5,
            y: np.ndarray,
            seqs: List[str],
            out_group: h5py.Group,
            extra_tag: str = "",
            do_optimize: bool = False,
        ) -> Dict[str, Any]:
            N = X_h5.shape[0]
            pos = np.where(y == 1)[0]
            neg = np.where(y == 0)[0]
            if len(pos) == 0 or len(neg) == 0:
                raise RuntimeError("Need at least one pos and one neg in the input H5.")

            self.true_pos = pos.copy()
            self.true_neg = neg.copy()

            pos_hidden = float(self.unlabeled_qn)
            if pos_hidden < POS_HIDDEN_MIN - 1e-12 or pos_hidden > POS_HIDDEN_MAX + 1e-12:
                raise RuntimeError(
                    f"pos_hidden (unlabeled_qn) must be in [{POS_HIDDEN_MIN}, {POS_HIDDEN_MAX}], got {pos_hidden}."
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
                pos_moved = pos[pos_selected]
                idx_P = np.setdiff1d(pos, pos_moved)
                idx_U = np.concatenate([neg, pos_moved])
            else:
                idx_P = pos
                idx_U = neg

            if len(idx_P) < min_pos_in_P:
                raise RuntimeError(
                    f"After PU corruption, only {len(idx_P)} positives in P, but need at least {min_pos_in_P}."
                )

            positives_in_U = np.intersect1d(idx_U, self.true_pos)
            real_pos_hidden = len(positives_in_U) / float(len(idx_U)) if len(idx_U) else 0.0
            printv(f"real pos_hidden in U = {real_pos_hidden:.4f}", "debug")

            # speed: avoid extra copies if already float32
            X_arr = X_h5[:]
            X_flat = X_arr.reshape(N, -1)
            if X_flat.dtype != np.float32:
                X_flat = X_flat.astype(np.float32)

            extra_kwargs: Dict[str, Any] = {}
            if isinstance(self, NNPUSampler):
                extra_kwargs = {
                    "model_path_hint": None,
                    "cache_key": ("nnpu", str(h5_in), extra_tag, len(idx_P), len(idx_U), X_flat.shape[1]),
                }

            best: Dict[str, Any] = {}
            loaded_params: Optional[Dict[str, Any]] = None

            if best_params_store is not None and reuse_best_params:
                store = load_best_params(best_params_store)
                key = _params_key(self.name, h5_in, encoding, float(self.unlabeled_qn))
                rec = store.get(key, None)
                if isinstance(rec, dict):
                    lp = rec.get("params", None)
                    if isinstance(lp, dict) and lp:
                        loaded_params = lp

            if loaded_params is not None:
                self.last_best_params = dict(loaded_params)
                self.sample(X_flat, idx_P, idx_U, **loaded_params, **extra_kwargs)
            else:
                if do_optimize and hasattr(self, "param_space"):
                    best = self.optimize_bayesian(
                        X_flat,
                        idx_P,
                        idx_U,
                        extra_sample_kwargs=extra_kwargs,
                        n_trials_max=int(optuna_n_trials_max),
                        n_jobs=int(optuna_n_jobs),
                    )
                    self.last_best_params = dict(best)
                    self.sample(X_flat, idx_P, idx_U, **best, **extra_kwargs)

                    if best_params_store is not None:
                        store = load_best_params(best_params_store)
                        key = _params_key(self.name, h5_in, encoding, float(self.unlabeled_qn))
                        store[key] = {
                            "params": best,
                            "saved_at": datetime.utcnow().isoformat() + "Z",
                            "sampler": self.name,
                            "h5_in": str(h5_in),
                            "encoding": encoding,
                            "pos_hidden": float(self.unlabeled_qn),
                        }
                        save_best_params(best_params_store, store)
                else:
                    self.sample(X_flat, idx_P, idx_U, **extra_kwargs)

            self._write_subset(
                out_group,
                X_h5,
                seqs,
                idx_P,
                encoding=encoding,
                extra_tag=extra_tag,
                store_X=store_X,
                compress_X=compress_X,
                compression=compression,
                compression_opts=compression_opts,
            )

            return best

        with h5py.File(h5_in, "r") as hf:
            y = hf["y"][:]
            seqs_raw = hf["seqs"][:]
            seqs = [s.decode() if isinstance(s, (bytes, bytearray)) else str(s) for s in seqs_raw]

            # ---- OHE ----
            if encoding == "ohe":
                grp_name = "ohe"
                if grp_name in hf_out and group_done(hf_out[grp_name]):
                    printv(f"[resume-skip] /{grp_name} already done", "debug")
                    return {}
                g = ensure_group(hf_out, grp_name)
                best = _run_one_dataset(hf["X_ohe"], y, seqs, g, extra_tag="ohe", do_optimize=optimize)
                g.attrs["done"] = True
                return best

            # ---- KMER ----
            if "kmer" in encoding:
                grp_name = encoding
                if grp_name in hf_out and group_done(hf_out[grp_name]):
                    printv(f"[resume-skip] /{grp_name} already done", "debug")
                    return {}
                g = ensure_group(hf_out, grp_name)
                best = _run_one_dataset(hf[f"X_{encoding}"], y, seqs, g, extra_tag=encoding, do_optimize=optimize)
                g.attrs["done"] = True
                return best

            # ---- FCGR ----
            fcgr_sets = list_fcgr_datasets(hf)
            if not fcgr_sets:
                raise KeyError(f"No FCGR datasets found in {h5_in} (expected keys like X_fcgr_32).")

            # Single resolution
            if len(fcgr_sets) == 1:
                res, key = fcgr_sets[0]
                grp_name = f"res_{res}"
                if grp_name in hf_out and group_done(hf_out[grp_name]):
                    printv(f"[resume-skip] /{grp_name} already done", "debug")
                    return {}
                g = ensure_group(hf_out, grp_name)
                best = _run_one_dataset(hf[key], y, seqs, g, extra_tag=f"fcgr_{res}", do_optimize=optimize)
                g.attrs["done"] = True
                return best

            # Multi-res:
            res_list = [r for r, _ in fcgr_sets]
            opt_res = optimize_fcgr_res if optimize_fcgr_res in res_list else max(res_list)

            all_best: Dict[str, Any] = {}

            # 1) run OPT resolution first (unless already done)
            grp_opt = f"res_{opt_res}"
            printv(f"Available groups in hf_out: {list(hf_out.keys())}", "info")
            printv(group_done(hf_out[grp_opt]) if grp_opt in hf_out else "N/A", "info")
            if grp_opt in hf_out and group_done(hf_out[grp_opt]):
                printv(f"[resume-skip] FCGR optimize-once res={opt_res} already done", "info")
                best_opt = {}
            else:
                key_opt = f"X_fcgr_{opt_res}"
                gopt = ensure_group(hf_out, grp_opt)
                printv(f"[{self.name}] FCGR optimize-once: optimizing on res={opt_res}", "info")
                best_opt = _run_one_dataset(
                    hf[key_opt], y, seqs, gopt, extra_tag=f"fcgr_{opt_res}", do_optimize=optimize
                )
                gopt.attrs["done"] = True

            all_best[str(opt_res)] = best_opt

            # 2) run remaining resolutions (skip those already done)
            for res, key in fcgr_sets:
                if res == opt_res:
                    continue
                grp_res = f"res_{res}"
                if grp_res in hf_out and group_done(hf_out[grp_res]):
                    printv(f"[resume-skip] FCGR res={res} already done", "info")
                    all_best[str(res)] = {}
                    continue

                g = ensure_group(hf_out, grp_res)
                printv(f"[{self.name}] FCGR reuse-best: res={res} (no optimize)", "info")
                best = _run_one_dataset(hf[key], y, seqs, g, extra_tag=f"fcgr_{res}", do_optimize=False)
                g.attrs["done"] = True
                all_best[str(res)] = best

            return all_best

    def metric(self) -> float:
        tn_rate, fn_rate, tn_recall = self.tn_fn_tnrecall()
        dx = fn_rate
        dy = 1.0 - tn_recall
        return float(math.sqrt(dx * dx + dy * dy))

    def tn_fn_tnrecall(self) -> Tuple[float, float, float]:
        neg_sel = self.idx_neg_keep
        if neg_sel.size == 0:
            return 0.0, 0.0, 0.0
        tn = np.intersect1d(neg_sel, self.true_neg)
        fn = np.intersect1d(neg_sel, self.true_pos)
        tn_rate = len(tn) / float(len(neg_sel))
        fn_rate = len(fn) / float(len(neg_sel))
        tn_recall = len(tn) / float(len(self.true_neg)) if len(self.true_neg) else 0.0
        return float(tn_rate), float(fn_rate), float(tn_recall)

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
                    params[k] = trial.suggest_int(k, lo, hi, step=1)
                else:
                    if step is not None:
                        params[k] = trial.suggest_float(k, lo, hi, step=float(step))
                    else:
                        params[k] = trial.suggest_float(k, lo, hi, step=10 ** (-dec_precision))
            try:
                self.sample(X_flat, idx_P, idx_U, **params, **sk)
                return self.metric()
            except Exception:
                return float("inf")

        sampler = optuna.samplers.TPESampler(seed=self.seed, multivariate=True, group=True)
        study = optuna.create_study(direction="minimize", sampler=sampler)

        # enqueue clamped defaults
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
        encoding: str = "fcgr",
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

        # overwrite datasets inside the group (safe even on resume when redoing incomplete groups)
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
        out_group.attrs["pos_hidden"] = float(self.unlabeled_qn)
        tn_rate, fn_rate, tn_recall = self.tn_fn_tnrecall()
        out_group.attrs["encoding"] = encoding
        out_group.attrs["tn_rate"] = float(tn_rate)
        out_group.attrs["fn_rate"] = float(fn_rate)
        out_group.attrs["tn_recall"] = float(tn_recall)
        out_group.attrs["best_params"] = str(self.last_best_params)
        out_group.attrs["tag"] = extra_tag
        out_group.attrs["store_X"] = bool(store_X)

        # mark this res group done (used for resume)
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
        self.idx_pos_keep = idx_P.copy()
        scores = self.score_U(X_flat, idx_P, idx_U, **kw)
        k = pick_k(self.q_rn, len(idx_U), self.rn_min)
        self.idx_neg_keep = np.sort(idx_U[np.argsort(scores)[:k]])


# -------------------------------
# Implementations
# -------------------------------
@dataclass
class RandomSampler(Sampler):
    name: str = "random"
    ratio_unlabeled: float = 0.5

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kw) -> None:
        self.idx_pos_keep = idx_P.copy()
        ru = clamp(float(self.ratio_unlabeled), 0.0, 1.0)
        k = max(1, min(int(ru * len(idx_U)), len(idx_U)))
        self.idx_neg_keep = np.sort(np.random.choice(idx_U, size=k, replace=False))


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
    kernel: str = "rbf"
    nu: float = 0.1
    gamma: float = 0.1

    def score_U(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kw) -> np.ndarray:
        oc = OneClassSVM(kernel=self.kernel, nu=self.nu, gamma=self.gamma)
        oc.fit(X_flat[idx_P])
        return oc.decision_function(X_flat[idx_U]).ravel()


@dataclass
class IsolationForestSampler(QRNSampler):
    name: str = "iforest"
    n_estimators: int = 100
    max_samples: Any = "auto"

    def score_U(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kw) -> np.ndarray:
        iso = IsolationForest(
            n_estimators=int(self.n_estimators),
            max_samples=self.max_samples,
            contamination="auto",
            random_state=self.seed,
        )
        iso.fit(X_flat[idx_P])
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

        params = dict(
            objective="binary:logistic",
            eval_metric="auc",
            max_depth=4,
            eta=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            seed=self.seed,
            nthread=0,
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
            evals = [(dtr, "train"), (dva, "valid")]
            model = xgb.train(
                params,
                dtr,
                num_boost_round=int(self.num_round),
                evals=evals,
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
        self.idx_neg_keep = np.sort(idx_U[self._cached_order[:k]])


@dataclass
class SpySampler(QRNSampler):
    name: str = "spy"
    spy_ratio: float = 0.15
    num_round: int = 300
    max_train_U: int = 50000
    max_train_P: int = 10000
    eval_frac: float = 0.0
    early_stopping_rounds: int = 25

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
            float(self.eval_frac),
            int(self.early_stopping_rounds),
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

        params = dict(
            objective="binary:logistic",
            eval_metric="auc",
            max_depth=4,
            eta=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            seed=self.seed,
            nthread=0,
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


# -------------------------------
# Class posterior (FAST Elkan–Noto, drop-in)
# -------------------------------
@dataclass
class ClassPosteriorSampler(QRNSampler):
    """
    Fast Elkan–Noto style PU scoring:
      1) Train a probabilistic classifier to separate P (labeled positives) vs U (treated as negative)
      2) Estimate c = E[p(s=1|x) | x in P_holdout]
      3) Score U with p(y=1|x) ≈ p(s=1|x) / c
      4) QRNSampler picks the lowest scores as reliable negatives
    """
    name: str = "class_posterior"

    # Logistic Regression hyperparams (speed-oriented)
    C: float = 1.0
    solver: str = "lbfgs"      # good default for dense features
    max_iter: int = 80         # keep small; ranking doesn't need full convergence
    tol: float = 1e-2          # larger tol => faster

    # Elkan–Noto holdout fraction for c-hat
    hold_out_ratio: float = 0.1

    # training caps (IMPORTANT for speed)
    max_train_P: int = 3000
    max_train_U: int = 10000

    # cache
    _cached_key: Optional[Tuple[Any, ...]] = None
    _cached_scores: Optional[np.ndarray] = None
    _cached_order: Optional[np.ndarray] = None

    def param_space(self):
        # keep optimization focused on selection params only (if used)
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
        """
        Fit LR on (P_train vs U) and estimate c_hat on P_holdout.
        Returns (clf, c_hat).
        """
        rs = np.random.RandomState(self.seed)

        nP = len(Xp)
        if nP < 2:
            raise RuntimeError("[class_posterior] Need at least 2 positives to estimate c_hat.")

        # holdout split on positives only
        ho = int(round(float(self.hold_out_ratio) * nP))
        ho = max(1, min(ho, nP - 1))  # at least 1 holdout, at least 1 train
        perm = rs.permutation(nP)
        idx_ho = perm[:ho]
        idx_tr = perm[ho:]

        Xp_tr = Xp[idx_tr]
        Xp_ho = Xp[idx_ho]

        # Train P vs U (U treated as negative)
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

        # If sklearn warns about non-convergence, that's OK for ranking; we keep max_iter small by design.
        clf.fit(X_train, y_train)

        # c_hat = E[ p(s=1|x) | x in positives ]
        p_ho = clf.predict_proba(Xp_ho)[:, 1]
        c_hat = float(np.mean(p_ho))
        c_hat = max(c_hat, 1e-6)
        return clf, c_hat

    def _ensure_cached(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray) -> None:
        key = (
            len(idx_P), len(idx_U), X_flat.shape[1],
            float(self.C), str(self.solver), int(self.max_iter), float(self.tol),
            float(self.hold_out_ratio),
            int(self.max_train_P), int(self.max_train_U),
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

        # Score full U
        p_s = clf.predict_proba(X_flat[idx_U])[:, 1].astype(np.float32)  # selection prob
        p_y = (p_s / c_hat).astype(np.float32)                            # class posterior approx
        np.clip(p_y, 0.0, 1.0, out=p_y)

        self._cached_key = key
        self._cached_scores = p_y
        self._cached_order = np.argsort(p_y)

    def score_U(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kw) -> np.ndarray:
        self._ensure_cached(X_flat, idx_P, idx_U)
        return self._cached_scores  # type: ignore

@dataclass
class SelfTrainingSampler(QRNSampler):
    name: str = "self_training"

    # self-training loop
    max_iter: int = 5
    num_round: int = 200

    # seeding RN
    init_sampler: str = "decoy"
    init_q_rn: float = 0.2
    init_rn_min: int = 10
    seed_num_round: int = 150

    # --- Best-practice RN refresh schedule (NEW) ---
    # Margin below (1 - pos_hidden). If pos_hidden=0.10 and margin=0.15 => cap=0.75.
    refresh_margin: float = 0.15
    # RN fraction floor and ceiling to keep behavior sane
    q_refresh_floor: float = 0.20
    q_refresh_ceiling: float = 0.90
    # Start conservative: q_start_frac * q_cap, then ramp to q_cap by last iteration
    q_start_frac: float = 0.50  # start at 50% of cap

    rn_min_refresh: int = 10

    # --- Speedups that do not change the algorithm (NEW) ---
    eval_frac: float = 0.10
    early_stopping_rounds: int = 20

    _cached_key: Optional[Tuple[Any, ...]] = None
    _cached_scores: Optional[np.ndarray] = None
    _cached_order: Optional[np.ndarray] = None

    def param_space(self):
        return {
            "q_rn": (Q_MIN, Q_MAX, Q_STEP, float(self.q_rn), float),
            "rn_min": (10, 200, 10, int(self.rn_min), int),
        }

    def _q_refresh_cap(self) -> float:
        """
        Contamination-aware cap: q <= 1 - pos_hidden - margin, clamped to [floor, ceiling].
        pos_hidden is self.unlabeled_qn (synthetic corruption target).
        """
        pos_hidden = float(getattr(self, "unlabeled_qn", 0.0))
        q_cap = 1.0 - pos_hidden - float(self.refresh_margin)
        q_cap = clamp(q_cap, float(self.q_refresh_floor), float(self.q_refresh_ceiling))
        return float(q_cap)

    def _q_refresh_at_iter(self, it: int) -> float:
        """
        Conservative-to-cap ramp:
          q0 = q_start_frac * q_cap
          qT -> q_cap over max_iter-1 steps (linear ramp)
        """
        q_cap = self._q_refresh_cap()
        q0 = clamp(float(self.q_start_frac) * q_cap, float(self.q_refresh_floor), q_cap)

        if int(self.max_iter) <= 1:
            return float(q_cap)

        t = float(it) / float(int(self.max_iter) - 1)  # 0..1
        q = q0 + t * (q_cap - q0)
        return float(clamp(q, q0, q_cap))

    def _ensure_cached_scores(self, X_flat, idx_P, idx_U):
        key = (
            len(idx_P), len(idx_U), X_flat.shape[1],
            int(self.max_iter), int(self.num_round),
            str(self.init_sampler), float(self.init_q_rn), int(self.init_rn_min), int(self.seed_num_round),
            float(self.refresh_margin), float(self.q_refresh_floor), float(self.q_refresh_ceiling), float(self.q_start_frac),
            int(self.rn_min_refresh),
            float(self.eval_frac), int(self.early_stopping_rounds),
            float(getattr(self, "unlabeled_qn", 0.0)),
            int(self.seed),
        )
        if self._cached_key == key and self._cached_scores is not None and self._cached_order is not None:
            return

        np.random.seed(self.seed)
        random.seed(self.seed)

        # Seed RN using the chosen init sampler
        rn_current = np.sort(self._seed_rn(X_flat, idx_P, idx_U))

        # Make sure we start with at least the floor-k based on initial q_refresh (iter 0)
        q0 = self._q_refresh_at_iter(0)
        k0 = pick_k(q0, len(idx_U), self.rn_min_refresh)
        if rn_current.size < k0:
            rn_current = np.sort(np.random.choice(idx_U, size=k0, replace=False))

        # --- SAFE speedup: build DMatrix for all U once ---
        XU = X_flat[idx_U]
        dU = xgb.DMatrix(XU)

        scores = None

        params = dict(
            objective="binary:logistic",
            eval_metric="auc",
            max_depth=4,
            eta=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            seed=self.seed,
            nthread=0,
            tree_method="hist",
        )

        for it in range(int(self.max_iter)):
            # Use scheduled q_refresh for this iteration
            q_it = self._q_refresh_at_iter(it)

            idx_train = np.concatenate([idx_P, rn_current])
            y_train = np.concatenate(
                [np.ones(len(idx_P)), np.zeros(len(rn_current))]
            ).astype(np.int32)

            Xtr = X_flat[idx_train]

            # --- SAFE speedup: early stopping ---
            if self.eval_frac and self.eval_frac > 0.0 and len(idx_train) >= 20:
                n = len(idx_train)
                n_val = max(1, int(self.eval_frac * n))
                perm = np.random.permutation(n)
                va = perm[:n_val]
                tr = perm[n_val:]

                dtr = xgb.DMatrix(Xtr[tr], label=y_train[tr])
                dva = xgb.DMatrix(Xtr[va], label=y_train[va])
                model = xgb.train(
                    params=params,
                    dtrain=dtr,
                    num_boost_round=int(self.num_round),
                    evals=[(dtr, "train"), (dva, "valid")],
                    early_stopping_rounds=int(self.early_stopping_rounds),
                    verbose_eval=False,
                )
            else:
                dtrain = xgb.DMatrix(Xtr, label=y_train)
                model = xgb.train(
                    params=params,
                    dtrain=dtrain,
                    num_boost_round=int(self.num_round),
                    verbose_eval=False,
                )

            # score U (reuse dU)
            scores = model.predict(dU).astype(np.float32)

            # refresh RN using q_it
            k = pick_k(q_it, len(idx_U), self.rn_min_refresh)
            rn_new = np.sort(idx_U[np.argsort(scores)[:k]])

            if rn_new.shape == rn_current.shape and np.array_equal(rn_new, rn_current):
                rn_current = rn_new
                break
            rn_current = rn_new

        self._cached_key = key
        self._cached_scores = scores
        self._cached_order = np.argsort(scores)

    def score_U(self, X_flat, idx_P, idx_U, **kw):
        self._ensure_cached_scores(X_flat, idx_P, idx_U)
        return self._cached_scores

    def _seed_rn(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray) -> np.ndarray:
        if self.init_sampler == "decoy":
            s = DecoySampler(seed=self.seed, unlabeled_qn=self.unlabeled_qn)
            s.num_round = int(getattr(self, "seed_num_round", 150))
            s.sample(X_flat, idx_P, idx_U, q_rn=float(self.init_q_rn), rn_min=int(self.init_rn_min))
            return s.idx_neg_keep

        if self.init_sampler == "centroid":
            s = CentroidSampler(seed=self.seed, unlabeled_qn=self.unlabeled_qn)
            s.sample(X_flat, idx_P, idx_U, q_rn=float(self.init_q_rn))
            return s.idx_neg_keep

        if self.init_sampler == "iforest":
            s = IsolationForestSampler(seed=self.seed, unlabeled_qn=self.unlabeled_qn)
            s.sample(X_flat, idx_P, idx_U, q_rn=float(self.init_q_rn))
            return s.idx_neg_keep

        if self.init_sampler == "ocsvm":
            s = OCSVMSampler(seed=self.seed, unlabeled_qn=self.unlabeled_qn)
            s.sample(X_flat, idx_P, idx_U, q_rn=float(self.init_q_rn))
            return s.idx_neg_keep

        if self.init_sampler == "nnpu":
            s = NNPUSampler(seed=self.seed, unlabeled_qn=self.unlabeled_qn)
            s.sample(X_flat, idx_P, idx_U, q_rn=float(self.init_q_rn), model_path_hint=None, cache_key=None)
            return s.idx_neg_keep

        raise ValueError(f"Unknown init_sampler='{self.init_sampler}'")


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

    XP = torch.from_numpy(X_P).float().to(device)
    XU = torch.from_numpy(X_U).float().to(device)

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
            len(idx_P), len(idx_U), X_flat.shape[1],
            self.hidden_dim, self.epochs, self.batch_size, self.lr,
            self.max_steps_per_epoch, self.max_train_P, self.max_train_U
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

        scores_fullU = nnpu_predict_proba(model, X_U_full, device=device)
        self._cached_key = key
        self._cached_scores = scores_fullU
        self._cached_order = np.argsort(scores_fullU)

    def score_U(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kw) -> np.ndarray:
        self._ensure_cached(X_flat, idx_P, idx_U, model_path_hint=kw.get("model_path_hint"), cache_key=kw.get("cache_key"))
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
    "self_training": SelfTrainingSampler,
    "nnpu": NNPUSampler,
}
