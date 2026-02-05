# sampling.py
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import os
os.environ['OPTUNA_EXECUTOR'] = 'ThreadPoolExecutor'

import itertools
import math
import random
import time

import h5py
import numpy as np
import xgboost as xgb
import pulearn

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.svm import SVC, OneClassSVM
from sklearn.ensemble import IsolationForest

from helpers.helpers import printv


# -------------------------------
# Small defaults
# -------------------------------
Q_MIN, Q_MAX, Q_STEP = 0.05, 0.95, 0.05



# -------------------------------
# Utilities
# -------------------------------
def clamp(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))


def pick_k(q: float, nU: int, rn_min: int) -> int:
    return min(max(int(math.ceil(q * nU)), rn_min, 1), nU)

# -------------------------------------------------
# Run sampler for multiple unlabeled_qn values
# -------------------------------------------------
def run_sampler_over_qn_levels(
    sampler_ctor,
    h5_in: Path,
    out_dir: Path,
    qn_levels: List[float],
    optimize: bool = True,
    encoding: str = "fcgr"
) -> None:
    """
    For each unlabeled_qn in qn_levels:
      - runs sampler
      - optimizes q_rn (if optimize=True)
      - writes ONE H5 file per qn level
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    for h in qn_levels:
        sampler = sampler_ctor()
        sampler.unlabeled_qn = float(h)

        out_path = out_dir / f"{sampler.name}_{encoding}_qn{int(100*h):02d}.h5"

        printv(
            f"[run] sampler={sampler.name} unlabeled_qn={h:.2f} -> {out_path}",
            "info",
        )

        sampler.run_on_file(
            h5_in=h5_in,
            h5_out=out_path,
            optimize=optimize,
            encoding = encoding
        )

# -------------------------------
# Base sampler
# -------------------------------
@dataclass
class Sampler:
    name: str
    seed: int = 123
    unlabeled_qn: float = 0.5

    # set during run
    true_pos: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    true_neg: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    idx_pos_keep: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    idx_neg_keep: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))

    last_best_params: Dict[str, Any] = field(default_factory=dict)

    def run_on_file(self, h5_in: Path, h5_out: Path, optimize: bool = False, encoding: str = "fcgr") -> Dict[str, Any]:
        random.seed(self.seed)
        np.random.seed(self.seed)

        with h5py.File(h5_in, "r") as hf:
            if encoding == "ohe":
                X_h5 = hf["X_ohe"]
            elif "kmer" in encoding:
                X_h5 = hf[f"X_{encoding}"]
            else:
                try: 
                    X_h5 = hf["X_fcgr_"+str(hf.attrs.get("fcgr_resolution", 32))]
                except KeyError:
                    printv(f"Error: No dataset found for FCGR with resolution {hf.attrs.get('fcgr_resolution', 64)} in {h5_in}.", "error")
                    raise
            y = hf["y"][:]
            seqs_raw = hf["seqs"][:]
            seqs = [s.decode() if isinstance(s, (bytes, bytearray)) else str(s) for s in seqs_raw]

            shape = X_h5.shape
            N = shape[0]
            pos = np.where(y == 1)[0]
            neg = np.where(y == 0)[0]
            if len(pos) == 0 or len(neg) == 0:
                raise RuntimeError("Need at least one pos and one neg in the input H5.")

            # Store original ground truth for diagnostics only
            self.true_pos = pos.copy()
            self.true_neg = neg.copy()

            # PU corruption: unlabeled_qn controls fraction of negatives in U
            min_pos_in_P = max(20, int(round(0.10 * len(pos))))
            
            if self.unlabeled_qn > 0.5 and self.unlabeled_qn < 1.0:
                n_pos_in_U = max(1, int(round((len(neg) * (1.0 - self.unlabeled_qn)) / max(self.unlabeled_qn, 1e-12))))
                
                n_pos_to_move = n_pos_in_U

                pos_selected = np.random.choice(len(pos), size=n_pos_to_move, replace=False)
                pos_moved = pos[pos_selected]
                
                idx_P = np.setdiff1d(pos, pos_moved)
                idx_U = np.concatenate([neg, pos_moved])
                
                # Store for evaluation: what we labeled as pos and what we labeled as neg
                
            elif self.unlabeled_qn == 1.0:
                idx_P = pos
                idx_U = neg

            else:
                raise RuntimeError(f"unlabeled_qn must be in (0.5, 1.0], got {self.unlabeled_qn}.")
                
            
            if len(idx_P) < min_pos_in_P:
                raise RuntimeError(f"After PU corruption, only {len(idx_P)} positives in P, but need at least {min_pos_in_P}.")

            # Diagnostic: check composition using GROUND TRUTH, not labeled sets
            negatives_in_P = np.intersect1d(idx_P, self.true_neg)
            positives_in_U = np.intersect1d(idx_U, self.true_pos)
            #printv(f"[PU Setup] idx_P={len(idx_P)} (labeled pos), idx_U={len(idx_U)} ({len(self.true_neg)} labeled neg + {len(positives_in_U)} unlabeled pos)", "debug")
            printv("real qn = "+str(len(neg) / (len(neg) + len(positives_in_U))), "debug")
            X_flat = X_h5[:].reshape(N, -1).astype(np.float32)

            # nnPU: pass stable hints so optimization doesn't retrain and can load/save a model
            extra_kwargs: Dict[str, Any] = {}
            if isinstance(self, NNPUSampler):
                extra_kwargs = {
                    "model_path_hint": self._model_path(h5_out),
                    "cache_key": ("nnpu", str(h5_in), len(idx_P), len(idx_U), X_flat.shape[1]),
                }

            best = {}
            if optimize and hasattr(self, "param_space"):
                best = self.optimize_bayesian(X_flat, idx_P, idx_U, extra_sample_kwargs=extra_kwargs)
                self.last_best_params = dict(best)
                self.sample(X_flat, idx_P, idx_U, **best, **extra_kwargs)
            else:
                self.sample(X_flat, idx_P, idx_U, **extra_kwargs)

            self._write_subset(h5_out, X_h5, seqs, idx_P, encoding=encoding)
            return best

    # ---- scoring metric used by optimize (lower is better)
    def metric(self) -> float:
        tn_rate, fn_rate, tn_recall = self.tn_fn_tnrecall()
        dx = fn_rate
        dy = 1.0 - tn_recall
        score = math.sqrt(dx * dx + dy * dy)
        #print(f"DEBUG: tn_rate={tn_rate:.4f}, fn_rate={fn_rate:.4f}, tn_recall={tn_recall:.4f} -> score={score:.6f}")
        return score

    def tn_fn_tnrecall(self) -> Tuple[float, float, float]:
        neg_sel = self.idx_neg_keep
        if neg_sel.size == 0:
            return 0.0, 0.0, 0.0
        tn = np.intersect1d(neg_sel, self.true_neg)
        fn = np.intersect1d(neg_sel, self.true_pos)
        tn_rate = len(tn) / float(len(neg_sel))
        fn_rate = len(fn) / float(len(neg_sel))  # Changed: divide by selected negatives, not all true positives
        tn_recall = len(tn) / float(len(self.true_neg)) if len(self.true_neg) else 0.0
        return float(tn_rate), float(fn_rate), float(tn_recall)

    # ---- small grid optimizer
    def optimize(
        self,
        X_flat: np.ndarray,
        idx_P: np.ndarray,
        idx_U: np.ndarray,
        extra_sample_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        space = self.param_space()  # {name: (min,max,step,default,type)}
        keys = list(space.keys())

        def grid_for(k: str) -> List[Any]:
            lo, hi, step, default, typ = space[k]
            if k == "q_rn":
                vals = np.linspace(lo, hi, 7)
            elif step is not None:
                vals = np.arange(lo, hi + 1e-12, step)
            else:
                vals = np.linspace(lo, hi, 11)
            if typ == int:
                return sorted({int(round(v)) for v in vals})
            return sorted({round(float(v), 3) for v in vals})

        grids = [grid_for(k) for k in keys]
        best_params = {k: space[k][3] for k in keys}

        sk = extra_sample_kwargs or {}
        self.sample(X_flat, idx_P, idx_U, **best_params, **sk)
        best_score = self.metric()

        for combo in itertools.product(*grids):
            cand = dict(zip(keys, combo))
            if cand == best_params:
                continue
            try:
                self.sample(X_flat, idx_P, idx_U, **cand, **sk)
                score = self.metric()
                if score < best_score - 1e-12:
                    best_score, best_params = score, cand
            except Exception:
                pass

        printv(f"[{self.name}] best={best_params} score={best_score:.6f}", "info")
        return best_params
    
    def optimize_bayesian(
        self,
        X_flat: np.ndarray,
        idx_P: np.ndarray,
        idx_U: np.ndarray,
        extra_sample_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        import optuna
        import warnings
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        from optuna.trial import TrialState
        from optuna.exceptions import ExperimentalWarning
        
        warnings.filterwarnings(
            "ignore",
            category=ExperimentalWarning,
        )
        space = self.param_space()  # {name: (min,max,step,default,type)}
        sk = extra_sample_kwargs or {}
        # parameters for early stopping and max trials
        dec_precision = 4  # decimal precision to which floating params get optimized
        n_trials_max = 40+40 * len(space) 
        
        # defining how the sampling and scoring is done for a given trial 
        def objective(trial: optuna.Trial) -> float:
            params = {}

            for k, (lo, hi,step, default, typ) in space.items():
                if typ == int:
                        params[k] = trial.suggest_int(k, lo, hi, step=1)
                else:
                        params[k] = trial.suggest_float(k, lo, hi, step=10**(-dec_precision))

            try:
                self.sample(X_flat, idx_P, idx_U, **params, **sk)
                score = self.metric()
                #printv(f"[{self.name}] trial params={params} score={score:.6f}", "debug")
            except Exception:
                # in case of failure, highest score so this parameter set is not chosen
                return float("inf")

            return score  # minimization
        
        # Variance Stopper which early stops the optimization if the variance of the last 'window' trials is below 'max_std'
        class VarianceStopper:
            def __init__(self, window=50, max_std=1e-3):
                self.window = window
                self.max_std = max_std

            def __call__(self, study, trial):
                recent = [
                    t.value for t in study.trials[-self.window:]
                    if t.value is not None
                ]

                if len(recent) < self.window:
                    return

                if np.std(recent) < self.max_std:
                    printv(f"Low variance detected :{recent}— stopping optimization")
                    study.stop()

        # the method used, here TPE is a bayesian optimization method
        sampler = optuna.samplers.TPESampler(
            seed=self.seed,
            multivariate=True,
            group=True,
        )

        study = optuna.create_study(
            direction="minimize",
            sampler=sampler
        )

        study.enqueue_trial({k: v[3] for k, v in space.items()})
        
        study.optimize(
            objective,
            n_jobs=8,  # run 4 trials in parallel
            n_trials=n_trials_max,
            callbacks=[
                #ConvergenceStopper(patience=30, min_delta=1e-4),  # if needed a stopper for convergence of the best (and worst) value can be added, although not beeing meaningfull on its own 
                VarianceStopper(window=30, max_std=5e-4)
        ]
)
        best_params = study.best_params
        best_score = study.best_value
        # rounding params to desired precision to which they were optimized to elminate floating point artifacts
        best_params_rounded = {
            k: round(v, dec_precision) if isinstance(v, float) else v
            for k, v in best_params.items()
        }
        # giving the rounded params back
        printv(
            f"[{self.name}] best={best_params_rounded} score={best_score:6f}",
            "info",
        )


        return best_params
        
    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kw) -> None:
        raise NotImplementedError

    def _write_subset(self, h5_out: Path, X_h5, seqs: List[str], idx_P_labeled: np.ndarray, encoding: str = "fcgr") -> None:
        if self.idx_pos_keep.size == 0:
            self.idx_pos_keep = idx_P_labeled.copy()
        if self.idx_neg_keep.size == 0:
            raise RuntimeError(f"[{self.name}] No negatives selected.")

        keep = np.concatenate([self.idx_pos_keep, self.idx_neg_keep])
        y_new = np.concatenate([np.ones(len(self.idx_pos_keep), np.int8), np.zeros(len(self.idx_neg_keep), np.int8)])

        order = np.argsort(keep)
        keep = keep[order]
        y_new = y_new[order]
        X_new = X_h5[keep]
        seqs_new = [seqs[i] for i in keep]

        h5_out.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(h5_out, "w") as hf:
            hf.create_dataset("X", data=X_new, dtype=np.float32)
            hf.create_dataset("y", data=y_new, dtype=np.int8)
            hf.create_dataset("seqs", data=np.array(seqs_new, dtype=h5py.string_dtype()))
            hf.create_dataset("orig_idx", data=keep, dtype=np.int64)
            hf.attrs["sampler"] = self.name
            hf.attrs["unlabeled_qn"] = float(self.unlabeled_qn) if hasattr(self, "unlabeled_qn") else 0.
            tn_rate, fn_rate, tn_recall = self.tn_fn_tnrecall()
            hf.attrs["encoding"] = encoding
            hf.attrs["tn_rate"] = float(tn_rate)
            hf.attrs["fn_rate"] = float(fn_rate)
            hf.attrs["tn_recall"] = float(tn_recall)
            #storing the parameters used for sampling in the output file
            hf.attrs["best_params"] = str(self.last_best_params)

            # compatibility attrs (the long version wrote these explicitly)
            if hasattr(self, "q_rn"):
                try:
                    hf.attrs["q_rn"] = float(getattr(self, "q_rn"))
                except Exception:
                    pass
            if hasattr(self, "rn_min"):
                try:
                    hf.attrs["rn_min"] = int(getattr(self, "rn_min"))
                except Exception:
                    pass

            if self.last_best_params:
                hf.attrs["best_params"] = str(self.last_best_params)


# -------------------------------
# Shared “q_rn selects lowest scores” base
# -------------------------------
@dataclass
class QRNSampler(Sampler):
    q_rn: float = 0.2
    rn_min: int = 10

    def param_space(self) -> Dict[str, Tuple[float, float, Optional[float], Any, type]]:
        return {"q_rn": (Q_MIN, Q_MAX, Q_STEP, float(self.q_rn), float)}

    def score_U(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kw) -> np.ndarray:
        raise NotImplementedError # TODO: implement or remove 

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kw) -> None:
        self.q_rn = float(kw.get("q_rn", self.q_rn))
        self.idx_pos_keep = idx_P.copy()

        scores = self.score_U(X_flat, idx_P, idx_U, **kw)  # lower = more negative-like
        k = pick_k(self.q_rn, len(idx_U), self.rn_min)
        self.idx_neg_keep = np.sort(idx_U[np.argsort(scores)[:k]])



# Implementations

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
    def score_U(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kw) -> np.ndarray:  # TODO: just one score_U since they are all the same
        c = X_flat[idx_P].mean(axis=0)
        d = X_flat[idx_U] - c
        dist2 = np.einsum("ij,ij->i", d, d)
        return -dist2  # farthest => most negative-like => lowest score


@dataclass
class OCSVMSampler(QRNSampler):
    name: str = "ocsvm"
    kernel: str = "rbf"
    nu: float = 0.1
    gamma: float = 0.1

    def score_U(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kw) -> np.ndarray: # TODO: just one score_U since they are all the same
        oc = OneClassSVM(kernel=self.kernel, nu=self.nu, gamma=self.gamma)
        oc.fit(X_flat[idx_P])
        # decision_function: higher=inlier; we want outliers => low values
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
    num_round: int = 150          # reduced default (was 300)
    eval_frac: float = 0.0        # optional early stopping split fraction
    early_stopping_rounds: int = 25
    max_train_U: int = 50000      # cap decoy training pool
    max_train_P: int = 10000      # cap positives for training
    max_features: Optional[int] = None  # optional feature subsample for speed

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

    def _ensure_cached(
        self,
        X_flat: np.ndarray,
        idx_P: np.ndarray,
        idx_U: np.ndarray,
    ) -> None:
        # Cache depends on dataset sizes + important hyperparams
        key = (len(idx_P), len(idx_U), X_flat.shape[1], self.num_round, self.seed, self.max_train_U, self.max_train_P, self.max_features)
        if self._cached_key == key and self._cached_scores is not None and self._cached_order is not None:
            return

        np.random.seed(self.seed)
        random.seed(self.seed)

        # --- training subsampling (bounds compute) ---
        idx_P_tr = self._subsample_idx(idx_P, int(self.max_train_P))
        idx_U_pool = self._subsample_idx(idx_U, int(self.max_train_U))

        n_decoy = min(len(idx_P_tr) * 2, len(idx_U_pool))
        decoy = np.random.choice(idx_U_pool, size=n_decoy, replace=False)

        train_idx = np.concatenate([idx_P_tr, decoy])
        y = np.concatenate([np.ones(len(idx_P_tr)), np.zeros(len(decoy))]).astype(np.int32)

        Xtr = X_flat[train_idx]

        # optional feature subsample (big speedup if D is large)
        feat_idx = None
        if self.max_features is not None and self.max_features > 0 and self.max_features < Xtr.shape[1]:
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
            tree_method="hist",   # HUGE speedup on CPU
        )

        # Early stopping optional (only if you set eval_frac > 0)
        evals = []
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
                params, dtr,
                num_boost_round=int(self.num_round),
                evals=evals,
                early_stopping_rounds=int(self.early_stopping_rounds),
                verbose_eval=False,
            )
        else:
            model = xgb.train(params, dtrain, num_boost_round=int(self.num_round), verbose_eval=False)

        # Score FULL U (not subsampled) so selection still covers entire pool
        XU = X_flat[idx_U]
        if feat_idx is not None:
            XU = XU[:, feat_idx]

        sU = model.predict(xgb.DMatrix(XU))  # lower => more negative-like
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
    """
    Spy scoring model + QRN selection with caching:
      - score_U trains once and caches full-U scores + rank order
      - grid search over q_rn/rn_min becomes cheap (no retraining)
    """
    name: str = "spy"

    # spy behavior (affects scoring model)
    spy_ratio: float = 0.15
    num_round: int = 300

    # optional caps for speed
    max_train_U: int = 50000
    max_train_P: int = 10000

    # optional early stopping
    eval_frac: float = 0.0
    early_stopping_rounds: int = 25

    # caching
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
        # Cache depends on dataset sizes + key hyperparams that affect scoring model
        key = (
            len(idx_P), len(idx_U), X_flat.shape[1],
            float(self.spy_ratio), int(self.num_round),
            int(self.max_train_P), int(self.max_train_U),
            float(self.eval_frac), int(self.early_stopping_rounds),
            int(self.seed),
        )
        if self._cached_key == key and self._cached_scores is not None and self._cached_order is not None:
            return

        np.random.seed(self.seed)
        random.seed(self.seed)

        if len(idx_P) < 2:
            raise RuntimeError("[spy] Need at least 2 positives.")

        # --- subsample to bound training cost (scoring is still done on FULL U) ---
        idx_P_tr = self._subsample_idx(idx_P, int(self.max_train_P))
        idx_U_pool = self._subsample_idx(idx_U, int(self.max_train_U))

        if len(idx_P_tr) < 2:
            raise RuntimeError("[spy] After subsampling, need at least 2 positives.")

        # --- choose spies from TRAIN positives ---
        n_spy = max(1, int(self.spy_ratio * len(idx_P_tr)))
        n_spy = min(n_spy, len(idx_P_tr) - 1)

        spy_local = np.random.choice(len(idx_P_tr), size=n_spy, replace=False)
        spy_idx = idx_P_tr[spy_local]
        real_P = np.setdiff1d(idx_P_tr, spy_idx)

        # Train: real_P as positive, (U_pool + spies) as negative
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
            tree_method="hist",  # big CPU speedup
        )

        # --- optional early stopping ---
        if self.eval_frac and self.eval_frac > 0.0:
            n = len(train_idx)
            n_val = max(1, int(self.eval_frac * n))
            perm = np.random.permutation(n)
            va = perm[:n_val]
            tr = perm[n_val:]

            dtr = xgb.DMatrix(Xtr[tr], label=y_train[tr])
            dva = xgb.DMatrix(Xtr[va], label=y_train[va])
            evals = [(dtr, "train"), (dva, "valid")]

            model = xgb.train(
                params=params,
                dtrain=dtr,
                num_boost_round=int(self.num_round),
                evals=evals,
                early_stopping_rounds=int(self.early_stopping_rounds),
                verbose_eval=False,
            )
        else:
            model = xgb.train(
                params=params,
                dtrain=dtrain,
                num_boost_round=int(self.num_round),
                verbose_eval=False,
            )

        # IMPORTANT: score FULL U so RN selection covers entire pool
        scores_U = model.predict(xgb.DMatrix(X_flat[idx_U])).astype(np.float32)

        # lower score => more negative-like (QRN convention)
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

    C: float = 10.0
    kernel: str = "rbf"
    gamma: float = 0.4
    probability: bool = True
    hold_out_ratio: float = 0.2

    # optional caps for speed (training only; scoring still on FULL U)
    max_train_P: int = 10000
    max_train_U: int = 50000

    _cached_key: Optional[Tuple[Any, ...]] = None
    _cached_scores: Optional[np.ndarray] = None  # p_pos for full U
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
            len(idx_P), len(idx_U), X_flat.shape[1],
            float(self.C), str(self.kernel), float(self.gamma), bool(self.probability),
            float(self.hold_out_ratio),
            int(self.max_train_P), int(self.max_train_U),
            int(self.seed),
        )
        if self._cached_key == key and self._cached_scores is not None and self._cached_order is not None:
            return

        np.random.seed(self.seed)
        random.seed(self.seed)

        # subsample for training cost
        idx_P_tr = self._subsample_idx(idx_P, int(self.max_train_P))
        idx_U_tr = self._subsample_idx(idx_U, int(self.max_train_U))

        # Fit PU model on (P + U_train)
        X_train = np.vstack([X_flat[idx_P_tr], X_flat[idx_U_tr]])
        y_train = np.array([1] * len(idx_P_tr) + [-1] * len(idx_U_tr), dtype=np.int32)

        svc = SVC(
            C=float(self.C),
            kernel=str(self.kernel),
            gamma=float(self.gamma),
            probability=bool(self.probability),
        )
        pu = pulearn.WeightedElkanotoPuClassifier(
            estimator=svc,
            labeled=len(idx_P_tr),
            unlabeled=len(idx_U_tr),
            hold_out_ratio=float(self.hold_out_ratio),
        )
        pu.fit(X_train, y_train)

        # Score FULL U
        p = np.asarray(pu.predict_proba(X_flat[idx_U]))
        p_pos = (p[:, 1] if p.ndim == 2 and p.shape[1] == 2 else p.ravel()).astype(np.float32)

        # lower p_pos => more negative-like
        order = np.argsort(p_pos)

        self._cached_key = key
        self._cached_scores = p_pos
        self._cached_order = order

    def score_U(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kw) -> np.ndarray:
        self._ensure_cached(X_flat, idx_P, idx_U)
        return self._cached_scores  # type: ignore


@dataclass
class SelfTrainingSampler(QRNSampler):
    name: str = "self_training"
    max_iter: int = 5
    num_round: int = 200

    init_sampler: str = "decoy"
    init_q_rn: float = 0.2
    init_rn_min: int = 10
    seed_num_round: int = 150

    # NEW: fixed refresh behavior (so q_rn can vary cheaply)
    q_refresh: float = 0.2
    rn_min_refresh: int = 10

    _cached_key: Optional[Tuple[Any, ...]] = None
    _cached_scores: Optional[np.ndarray] = None
    _cached_order: Optional[np.ndarray] = None

    def param_space(self):
        # Optimize only final selection params (cheap once scores cached)
        return {
            "q_rn": (Q_MIN, Q_MAX, Q_STEP, float(self.q_rn), float),
            "rn_min": (10, 200, 10, int(self.rn_min), int),
        }

    def _ensure_cached_scores(self, X_flat, idx_P, idx_U):
        key = (
            len(idx_P), len(idx_U), X_flat.shape[1],
            self.max_iter, self.num_round,
            self.init_sampler, self.init_q_rn, self.init_rn_min, self.seed_num_round,
            self.q_refresh, self.rn_min_refresh,
            self.seed
        )
        if self._cached_key == key and self._cached_scores is not None and self._cached_order is not None:
            return

        np.random.seed(self.seed); random.seed(self.seed)

        rn_current = np.sort(self._seed_rn(X_flat, idx_P, idx_U))
        k0 = pick_k(self.q_refresh, len(idx_U), self.rn_min_refresh)
        if rn_current.size < k0:
            rn_current = np.sort(np.random.choice(idx_U, size=k0, replace=False))

        XU = X_flat[idx_U]
        scores = None

        for _ in range(int(self.max_iter)):
            idx_train = np.concatenate([idx_P, rn_current])
            y_train = np.concatenate([np.ones(len(idx_P)), np.zeros(len(rn_current))]).astype(np.int32)

            dtrain = xgb.DMatrix(X_flat[idx_train], label=y_train)
            model = xgb.train(
                params=dict(
                    objective="binary:logistic",
                    eval_metric="auc",
                    max_depth=4, eta=0.1, subsample=0.8, colsample_bytree=0.8,
                    seed=self.seed, nthread=0, tree_method="hist",
                ),
                dtrain=dtrain,
                num_boost_round=int(self.num_round),
                verbose_eval=False,
            )

            scores = model.predict(xgb.DMatrix(XU)).astype(np.float32)

            k = pick_k(self.q_refresh, len(idx_U), self.rn_min_refresh)
            rn_new = np.sort(idx_U[np.argsort(scores)[:k]])
            if rn_new.shape == rn_current.shape and np.array_equal(rn_new, rn_current):
                rn_current = rn_new
                break
            rn_current = rn_new

        order = np.argsort(scores)
        self._cached_key = key
        self._cached_scores = scores
        self._cached_order = order

    def score_U(self, X_flat, idx_P, idx_U, **kw):
        self._ensure_cached_scores(X_flat, idx_P, idx_U)
        return self._cached_scores

    def _seed_rn(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray) -> np.ndarray:
        if self.init_sampler == "decoy":
            s = DecoySampler(seed=self.seed, unlabeled_qn=self.unlabeled_qn)
            s.num_round = int(getattr(self, "seed_num_round", 150))
            s.sample(
                X_flat, idx_P, idx_U,
                q_rn=float(self.init_q_rn),
                rn_min=int(self.init_rn_min),
            )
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
# nnPU (minimized compute + progress logging + model save/load)
# -------------------------------
import time

class MLP(nn.Module):
    def __init__(self, D: int, H: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(D, H), nn.ReLU(True), nn.Dropout(0.5),
            nn.Linear(H, H), nn.ReLU(True), nn.Dropout(0.5),
            nn.Linear(H, 1),
        )

    def forward(self, x):  # (N,D) -> (N,)
        return self.net(x).squeeze(-1)


def nnpu_predict_proba(model: nn.Module, X: np.ndarray, device: str, bs: int = 4096) -> np.ndarray:
    model.eval()
    out = np.zeros(len(X), np.float32)
    Xt = torch.from_numpy(X).float()
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = Xt[i:i + bs].to(device)
            out[i:i + bs] = torch.sigmoid(model(xb)).cpu().numpy()
    return out


def estimate_pi_elkan_noto(
    X_P: np.ndarray,
    X_U: np.ndarray,
    device: str,
    epochs: int = 3,               # minimized
    batch_size: int = 512,         # minimized
    lr: float = 5e-4,
    hidden_dim: int = 128,
    max_steps_per_epoch: int = 200,
    log_every: int = 50,
) -> float:
    """
    Lightweight Elkan–Noto-ish pi estimator (minimized compute).
    If you set pi explicitly in YAML, this is skipped entirely.
    """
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

    for ep in range(epochs):
        model.train()
        t0 = time.time()
        for st in range(steps):
            ip = torch.randint(0, nP, (half,), device=device)
            iu = torch.randint(0, nU, (half,), device=device)
            x = torch.cat([XP[ip], XU[iu]], dim=0)
            y = torch.cat([torch.ones(half, device=device), torch.zeros(half, device=device)], dim=0)

            opt.zero_grad()
            loss = bce(model(x), y)
            loss.backward()
            opt.step()

            if (st + 1) % log_every == 0 or (st + 1) == steps:
                # printv(f"[nnpu/pi] ep {ep+1}/{epochs} step {st+1}/{steps} loss={loss.item():.4f}", "info")
                pass

        # printv(f"[nnpu/pi] ep {ep+1}/{epochs} done in {time.time()-t0:.1f}s", "debug")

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
    epochs: int = 3,                # minimized default
    batch_size: int = 1024,         # minimized default (bigger batch => fewer steps)
    lr: float = 5e-4,
    hidden_dim: int = 128,
    max_steps_per_epoch: int = 200, # HARD CAP to prevent “hang”
    log_every: int = 25,            # progress logging
) -> nn.Module:
    """
    Minimized nnPU training: caps steps/epoch and logs progress.
    """
    nP, D = X_P.shape
    nU = X_U.shape[0]

    model = MLP(D, hidden_dim).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    XP = torch.from_numpy(X_P).float().to(device)
    XU = torch.from_numpy(X_U).float().to(device)

    steps = max(nP, nU) // batch_size + 1
    steps = min(steps, max_steps_per_epoch)

    for ep in range(epochs):
        model.train()
        t0 = time.time()
        for st in range(steps):
            ip = torch.randint(0, nP, (batch_size,), device=device)
            iu = torch.randint(0, nU, (batch_size,), device=device)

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

            if (st + 1) % log_every == 0 or (st + 1) == steps:
                # printv(
                #     f"[nnpu] ep {ep+1}/{epochs} step {st+1}/{steps} "
                #     f"loss={loss.item():.4f} loss_pos={loss_pos.item():.4f} loss_neg={loss_neg.item():.4f}",
                #     "debug",
                # )
                pass
        #printv(f"[nnpu] ep {ep+1}/{epochs} done in {time.time()-t0:.1f}s (pi={pi:.4f})", "debug")

    return model


@dataclass
class NNPUSampler(QRNSampler):
    # (minimized) defaults
    name: str = "nnpu"
    hidden_dim: int = 128
    lr: float = 5e-4
    epochs: int = 3
    batch_size: int = 1024

    # If pi is set, pi estimation is skipped (recommended for speed)
    pi: Optional[float] = None
    pi_est_epochs: int = 3
    pi_est_batch_size: int = 512

    # compute caps + logging
    max_steps_per_epoch: int = 200
    log_every: int = 25

    # optional: subsample for training to bound memory/compute
    max_train_P: int = 5000
    max_train_U: int = 50000

    _cached_key: Optional[Tuple[Any, ...]] = None
    _cached_scores: Optional[np.ndarray] = None
    _cached_order: Optional[np.ndarray] = None

    def _device(self) -> str:
        # Mac acceleration first
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _model_path(self, h5_out: Path) -> Path:
        return Path(str(h5_out).replace(".h5", ".nnpu.pt"))

    def _save_model(self, model: nn.Module, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "hidden_dim": int(self.hidden_dim)}, path)
        printv(f"[nnpu] Saved model: {path}", "debug")

    def _try_load_model(self, input_dim: int, path: Path, device: str) -> Optional[nn.Module]:
        if not path.exists():
            return None
        try:
            ckpt = torch.load(path, map_location=device)
            H = int(ckpt.get("hidden_dim", self.hidden_dim))
            model = MLP(input_dim, H).to(device)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            #printv(f"[nnpu] Loaded model: {path}", "debug")
            return model
        except Exception as e:
            #printv(f"[nnpu] Failed to load model {path}: {e}", "warning")
            return None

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
        D = X_P_full.shape[1]

        # subsample to bound compute
        X_P = self._subsample(X_P_full, int(self.max_train_P))
        X_U = self._subsample(X_U_full, int(self.max_train_U))

        model: Optional[nn.Module] = None
        if model_path_hint is not None:
            model = self._try_load_model(input_dim=D, path=model_path_hint, device=device)

        if model is None:
            # estimate pi if not given
            if self.pi is None:
                pi = estimate_pi_elkan_noto(
                    X_P=X_P,
                    X_U=X_U,
                    device=device,
                    epochs=int(self.pi_est_epochs),
                    batch_size=int(self.pi_est_batch_size),
                    lr=float(self.lr),
                    hidden_dim=int(self.hidden_dim),
                    max_steps_per_epoch=int(self.max_steps_per_epoch),
                    log_every=max(10, int(self.log_every)),
                )
            else:
                pi = float(self.pi)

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
                log_every=int(self.log_every),
            )
            if model_path_hint is not None:
                self._save_model(model, model_path_hint)

        # IMPORTANT: score on FULL U (selection should reflect entire U)
        scores_fullU = nnpu_predict_proba(model, X_U_full, device=device)  # prob positive
        order = np.argsort(scores_fullU)  # lowest prob positive => most negative-like

        self._cached_key = key
        self._cached_scores = scores_fullU
        self._cached_order = order

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kw) -> None:
        self.q_rn = float(kw.get("q_rn", self.q_rn))
        self.idx_pos_keep = idx_P.copy()

        model_path_hint = kw.get("model_path_hint", None)
        cache_key = kw.get("cache_key", None)

        # printv(
        #     f"[nnpu] start (device={self._device()}) | "
        #     f"P={len(idx_P)} U={len(idx_U)} | "
        #     f"train_cap P={self.max_train_P} U={self.max_train_U} | "
        #     f"epochs={self.epochs} bs={self.batch_size} max_steps/ep={self.max_steps_per_epoch}",
        #     "debug",
        # )

        self._ensure_cached(X_flat, idx_P, idx_U, model_path_hint=model_path_hint, cache_key=cache_key)

        #printv(f"[nnpu] done: selected k={len(self.idx_neg_keep)} RN (q_rn={self.q_rn}, rn_min={self.rn_min})", "debug")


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
