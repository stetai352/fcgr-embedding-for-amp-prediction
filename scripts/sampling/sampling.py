# sampling.py
from __future__ import annotations

from typing import List, Dict, Tuple, Optional, Any
import math
from pathlib import Path
import random
import string
import itertools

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


# -----------------------------------------------------------------------------
# Small global defaults (tune here if you want faster optimization)
# -----------------------------------------------------------------------------
# You said the optimal q_rn is usually high (~0.7..1.0), so default the optimizer there.
DEFAULT_Q_RN_MIN = 0.70
DEFAULT_Q_RN_MAX = 0.99
DEFAULT_Q_RN_STEP = 0.05


# -----------------------------------------------------------------------------
# Base class for samplers
# -----------------------------------------------------------------------------
class Sampler:
    """
    Base class for sampling strategies.

    - Reads HDF5 (X,y,seqs)
    - y is treated as TRUE labels (1 pos, 0 neg)
    - Internally corrupts to PU by hiding hide_pos_frac positives into U
    - sample(...) selects:
        * idx_pos_keep : labeled positives to keep
        * idx_neg_keep : "reliable negatives" chosen from U
    - Writes an H5 subset with y_new in {1,0} and orig_idx

    Optimization:
      - If optimize=True and subclass overrides optimize(), it runs a small
        hyperparameter search (usually on q_rn) to minimize metric_func().
      - If optimize=True but sampler has no optimizable params, it will skip
        optimization cleanly (no warning spam).
    """

    def __init__(
        self,
        name: str,
        seed: int = 123,
        hide_pos_frac: float = 0.0,
        percentage_negatives: float = 0.5,
    ):
        self.name = name
        self.seed = seed
        self.hide_pos_frac = float(hide_pos_frac)
        self.percentage_negatives_overall = float(percentage_negatives)

        self.true_negatives = np.array([], dtype=np.int64)
        self.true_postives = np.array([], dtype=np.int64)  # legacy typo
        self.true_positives = np.array([], dtype=np.int64)

        self.idx_pos_keep: np.ndarray = np.array([], dtype=np.int64)
        self.idx_neg_keep: np.ndarray = np.array([], dtype=np.int64)

        # optimization bookkeeping
        self.last_best_params: Dict[str, Any] = {}

    @staticmethod
    def _is_optimizable_instance(sampler: "Sampler") -> bool:
        # optimizable if subclass overrides optimize()
        return sampler.__class__.optimize is not Sampler.optimize

    def run_on_file(self, h5_in: Path, h5_out: Path, optimize: bool = False) -> Dict:
        random.seed(self.seed)
        np.random.seed(self.seed)

        printv(f"[{self.name}] Input HDF5: {h5_in}", "info")

        with h5py.File(h5_in, "r") as hf_in:
            X_h5 = hf_in["X"]
            y_true = hf_in["y"][:]
            seqs_raw = hf_in["seqs"][:]

            seqs = [
                s.decode("utf-8") if isinstance(s, (bytes, bytearray)) else str(s)
                for s in seqs_raw
            ]

            N, res, res2 = X_h5.shape
            if res != res2:
                raise ValueError("X is not square (res,res)")

            idx_pos_true = np.where(y_true == 1)[0]
            idx_neg_true = np.where(y_true == 0)[0]

            self.true_negatives = idx_neg_true.copy()
            self.true_positives = idx_pos_true.copy()

            if len(idx_pos_true) == 0:
                raise RuntimeError(f"[{self.name}] No positives (y==1) in {h5_in}.")
            if len(idx_neg_true) == 0:
                raise RuntimeError(f"[{self.name}] No negatives (y==0) in {h5_in}.")

            # --------------------------------------------------------------
            # PU corruption
            # --------------------------------------------------------------
            idx_P = idx_pos_true
            idx_U = idx_neg_true

            if self.hide_pos_frac > 0.0:
                n_pos = len(idx_pos_true)
                n_hide = int(round(self.hide_pos_frac * n_pos))
                n_hide = min(n_hide, n_pos - 1)
                n_hide = max(n_hide, 0)

                if n_hide > 0:
                    hide_idx = np.random.choice(idx_pos_true, size=n_hide, replace=False)
                    idx_P = np.setdiff1d(idx_pos_true, hide_idx)
                    idx_U = np.concatenate([idx_neg_true, hide_idx])

            if len(idx_P) == 0:
                raise RuntimeError(f"[{self.name}] After hiding positives, no labeled P left.")
            if len(idx_U) == 0:
                raise RuntimeError(f"[{self.name}] No unlabeled pool U left (unexpected).")

            X_flat = X_h5[:].reshape(N, res * res).astype(np.float32)

            best_params: Dict[str, Any] = {}

            # --------------------------------------------------------------
            # Optimization (FULL DATASET)
            # --------------------------------------------------------------
            if optimize and self._is_optimizable_instance(self):
                printv(f"[{self.name}] Optimizing hyperparameters (FULL dataset)...", "info")

                def metric_cb(sampler: "Sampler") -> float:
                    return sampler.metric_func()

                best_params = self.optimize(
                    X_flat=X_flat,
                    idx_P=idx_P,
                    idx_U=idx_U,
                    params={},
                    metric_func=metric_cb,
                    X_h5=X_h5,
                    seqs=seqs,
                    h5_in=h5_in,
                    h5_out=h5_out,
                    n_rounds=2,
                    early_stop_threshold=0.0,
                    verbose=True,
                ) or {}

                self.last_best_params = dict(best_params)
                self.sample(X_flat=X_flat, idx_P=idx_P, idx_U=idx_U, **best_params)
            else:
                if optimize:
                    printv(f"[{self.name}] optimize=True but no optimizable params; skipping.", "info")
                self.sample(X_flat=X_flat, idx_P=idx_P, idx_U=idx_U)

            self.check_and_write(h5_in, h5_out, X_h5, seqs, idx_P)
            return best_params

    def check_and_write(self, h5_in: Path, h5_out: Path, X_h5: np.ndarray, seqs: List[str], idx_P: np.ndarray):
        if self.idx_pos_keep.size == 0:
            printv(
                f"[{self.name}] WARNING: no labeled positives selected; defaulting to all P_labeled.",
                "warning",
            )
            self.idx_pos_keep = idx_P.copy()

        if self.idx_neg_keep.size == 0:
            raise RuntimeError(f"[{self.name}] No negatives (RN) selected in {h5_in}; check parameters.")

        idx_keep = np.concatenate([self.idx_pos_keep, self.idx_neg_keep])
        y_keep = np.concatenate(
            [
                np.ones(len(self.idx_pos_keep), dtype=np.int8),
                np.zeros(len(self.idx_neg_keep), dtype=np.int8),
            ]
        )

        order = np.argsort(idx_keep)
        idx_keep_sorted = idx_keep[order]
        y_new = y_keep[order]
        seqs_new = [seqs[i] for i in idx_keep_sorted]
        X_new = X_h5[idx_keep_sorted]

        printv(
            f"[{self.name}] New dataset for {h5_in.name}: M={len(idx_keep_sorted)} "
            f"({int((y_new == 1).sum())} pos, {int((y_new == 0).sum())} neg)",
            "info",
        )

        self._write_h5(h5_out, X_new, y_new, seqs_new, idx_keep_sorted)

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kwargs):
        raise NotImplementedError

    # -------------------------------------------------------------------------
    # Generic optimizer (robust candidate generation)
    # -------------------------------------------------------------------------
    def optimize(
            self,
            X_flat: np.ndarray,
            idx_P: np.ndarray,
            idx_U: np.ndarray,
            params: Dict,
            metric_func,
            X_h5: np.ndarray,
            seqs: List[str],
            h5_in: Path,
            h5_out: Path,
            n_rounds: int = 2,
            early_stop_threshold: float = 0.0,
            verbose: bool = False,
            sample_kwargs: Optional[Dict[str, Any]] = None,  # <-- ADD THIS
    ) -> Dict:

        """
        Full-dataset hyperparameter optimization.
        """

        if not params:
            printv("No parameters provided for optimization.", "warning")
            return {}

        # ---- FULL DATASET ----
        subset_idx_P = idx_P
        subset_idx_U = idx_U

        def is_int_spec(spec: Dict[str, Any]) -> bool:
            return spec.get("type") == "int" or isinstance(
                spec.get("default", None), (int, np.integer)
            )

        def clamp(v: float, lo: float, hi: float) -> float:
            return float(max(lo, min(hi, v)))

        # initialize best params from defaults (CLAMPED into [min,max])
        best_params: Dict[str, Any] = {}
        for k, spec in params.items():
            pmin = float(spec.get("min", -float("inf")))
            pmax = float(spec.get("max", float("inf")))

            if "default" in spec:
                v = spec["default"]
            else:
                v = spec.get("min", 0.0)

            # numeric clamp when possible
            if isinstance(v, (int, float, np.integer, np.floating)):
                vv = float(v)
                if math.isfinite(pmin) and math.isfinite(pmax):
                    vv = max(pmin, min(pmax, vv))
                v = int(round(vv)) if spec.get("type") == "int" else vv

            best_params[k] = v

        # baseline score
        sk = sample_kwargs or {}
        self.sample(X_flat=X_flat, idx_P=subset_idx_P, idx_U=subset_idx_U, **best_params, **sk)

        best_score = metric_func(self)

        if verbose:
            printv(f"Initial score: {best_score:.6f}", "warning")

        for round_num in range(n_rounds):
            if verbose:
                printv(f"Round {round_num + 1}/{n_rounds}", "info")

            param_names = list(params.keys())
            candidates_per_param = []

            for k in param_names:
                spec = params[k]
                pmin = float(spec.get("min", 0.0))
                pmax = float(spec.get("max", 1.0))
                center = float(best_params[k])

                width = pmax - pmin
                new_min = clamp(center - width / 4.0, pmin, pmax)
                new_max = clamp(center + width / 4.0, pmin, pmax)

                if k == "q_rn":
                    raw = list(np.linspace(pmin, pmax, 7))
                else:
                    step = spec.get("step")
                    if step:
                        raw = list(np.arange(new_min, new_max + 1e-12, step))
                    else:
                        raw = list(np.linspace(new_min, new_max, 11))

                if is_int_spec(spec):
                    vals = sorted({int(round(v)) for v in raw})
                    vals = [v for v in vals if pmin <= v <= pmax] or [int(center)]
                else:
                    vals = sorted({round(float(v), 3) for v in raw})
                    vals = [v for v in vals if pmin <= v <= pmax] or [round(center, 3)]

                candidates_per_param.append(vals)

            round_best_score = best_score
            round_best_params = dict(best_params)

            for combo in itertools.product(*candidates_per_param):
                candidate = dict(zip(param_names, combo))
                if candidate == best_params:
                    continue

                try:
                    sk = sample_kwargs or {}
                    self.sample(
                        X_flat=X_flat,
                        idx_P=subset_idx_P,
                        idx_U=subset_idx_U,
                        **candidate,
                        **sk,
                    )
                    score = metric_func(self)

                    tn_rate, fn_rate = self.get_tn_fn()

                    tn_cnt = len(np.intersect1d(self.idx_neg_keep, self.true_negatives))
                    fn_cnt = len(np.intersect1d(self.idx_neg_keep, self.true_positives))
                    k = len(self.idx_neg_keep)

                    printv(
                        f"cand={candidate} k={k} tn_cnt={tn_cnt} fn_cnt={fn_cnt} "
                        f"tn_rate={tn_rate:.6f} fn_rate={fn_rate:.6f} score={score:.12f}",
                        "info",
                    )

                    better = score < round_best_score
                    if not better and abs(score - round_best_score) < 1e-12:
                        if "q_rn" in candidate:
                            better = candidate["q_rn"] < round_best_params.get("q_rn", 1.0)

                    if better:
                        round_best_score = score
                        round_best_params = candidate
                        if verbose:
                            printv(f"New best: {candidate} → {score:.6f}", "warning")

                except Exception as e:
                    if verbose:
                        printv(f"Skipping {candidate}: {e}", "debug")

            improvement = best_score - round_best_score
            if verbose:
                printv(
                    f"Round {round_num + 1} best: {round_best_score:.6f} "
                    f"(improvement {improvement:.6f})",
                    "info",
                )

            if improvement < early_stop_threshold:
                break

            best_score = round_best_score
            best_params = round_best_params

        if verbose:
            printv(f"Final best params: {best_params} (score {best_score:.6f})", "info")

        return best_params

    # -------------------------------------------------------------------------
    # Writer (stores chosen params as H5 attrs)
    # -------------------------------------------------------------------------
    def _write_h5(
        self,
        out_path: Path,
        X_new: np.ndarray,
        y_new: np.ndarray,
        seqs_new: List[str],
        idx_keep_sorted: np.ndarray,
    ):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        printv(f"[{self.name}] Writing HDF5: {out_path}", "info")
        with h5py.File(out_path, "w") as hf_out:
            hf_out.create_dataset("X", data=X_new, dtype=np.float32)
            hf_out.create_dataset("y", data=y_new, dtype=np.int8)
            hf_out.create_dataset("seqs", data=np.array(seqs_new, dtype=h5py.string_dtype()))
            hf_out.create_dataset("orig_idx", data=idx_keep_sorted, dtype=np.int64)

            # store key params for later inspection/plots
            hf_out.attrs["sampler"] = str(self.name)
            hf_out.attrs["hide_pos_frac"] = float(self.hide_pos_frac)
            if hasattr(self, "q_rn"):
                try:
                    hf_out.attrs["q_rn"] = float(getattr(self, "q_rn"))
                except Exception:
                    pass
            if hasattr(self, "rn_min"):
                try:
                    hf_out.attrs["rn_min"] = int(getattr(self, "rn_min"))
                except Exception:
                    pass
            if isinstance(self.last_best_params, dict) and len(self.last_best_params) > 0:
                # store as a string for convenience (HDF5 attrs are limited)
                hf_out.attrs["best_params"] = str(self.last_best_params)

        printv(f"[{self.name}] Done writing {out_path}", "debug")

    def metric_func(self, w_purity: float = 0.5, w_cover: float = 0.5, w_fn: float = 4.0) -> float:
        """
        Lower is better.
        - (1 - tn_rate): want RN purity high
        - (1 - tn_recall): want *more* TNs captured (coverage)
        - fn_rate^2: punish selecting positives as negatives hard
        """
        tn_rate, fn_rate, tn_recall = self.get_tn_fn_tnrecall()

        purity_term = (1.0 - tn_rate)
        cover_term = (1.0 - tn_recall)
        fn_term = (fn_rate ** 2)

        return (w_purity * purity_term) + (w_cover * cover_term) + (w_fn * fn_term)

    def get_tn_fn(self) -> Tuple[float, float]:
        true_positives = self.true_positives
        true_negatives = self.true_negatives
        sampling_negatives = self.idx_neg_keep

        # true_neg_rate: fraction of selected negatives that are truly negative
        if sampling_negatives.size == 0:
            true_neg_rate = 0.0
        else:
            tn_in_sample = np.intersect1d(sampling_negatives, true_negatives)
            true_neg_rate = len(tn_in_sample) / float(len(sampling_negatives))

        # false_neg_rate: fraction of true positives mis-selected as negatives
        if true_positives.size == 0:
            false_neg_rate = 0.0
        else:
            fn_in_sample = np.intersect1d(sampling_negatives, true_positives)
            false_neg_rate = len(fn_in_sample) / float(len(true_positives))

        true_neg_rate = float(np.clip(true_neg_rate, 0.0, 1.0))
        false_neg_rate = float(np.clip(false_neg_rate, 0.0, 1.0))
        return true_neg_rate, false_neg_rate

    def get_tn_fn_tnrecall(self) -> Tuple[float, float, float]:
        true_pos = self.true_positives
        true_neg = self.true_negatives
        sampled_neg = self.idx_neg_keep

        if sampled_neg.size == 0:
            return 0.0, 0.0, 0.0

        tn_in_sample = np.intersect1d(sampled_neg, true_neg)
        fn_in_sample = np.intersect1d(sampled_neg, true_pos)

        tn_rate = len(tn_in_sample) / float(len(sampled_neg)) if len(sampled_neg) else 0.0
        fn_rate = len(fn_in_sample) / float(len(true_pos)) if len(true_pos) else 0.0
        tn_recall = len(tn_in_sample) / float(len(true_neg)) if len(true_neg) else 0.0

        tn_rate = float(np.clip(tn_rate, 0.0, 1.0))
        fn_rate = float(np.clip(fn_rate, 0.0, 1.0))
        tn_recall = float(np.clip(tn_recall, 0.0, 1.0))
        return tn_rate, fn_rate, tn_recall


# -----------------------------------------------------------------------------
# Random sampler
# -----------------------------------------------------------------------------
class RandomSampler(Sampler):
    def __init__(
        self,
        ratio_labeled: float = 0.0,
        ratio_unlabeled: float = 0.5,
        seed: int = 123,
        hide_pos_frac: float = 0.0,
    ):
        super().__init__("random", seed=seed, hide_pos_frac=hide_pos_frac)
        self.ratio_labeled = ratio_labeled or 0.0
        self.ratio_unlabeled = ratio_unlabeled or 0.5

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kwargs):
        self.idx_pos_keep = idx_P.copy()

        if self.ratio_labeled > 0.0:
            number_neg = int(self.ratio_labeled * len(idx_P))
            if number_neg > len(idx_U):
                self.idx_neg_keep = np.sort(idx_U.copy())
                return
        else:
            ru = float(self.ratio_unlabeled)
            ru = min(max(ru, 0.0), 1.0)
            number_neg = int(ru * len(idx_U))

        number_neg = max(1, min(number_neg, len(idx_U)))
        chosen = np.random.choice(idx_U, size=number_neg, replace=False)
        self.idx_neg_keep = np.sort(chosen)


# -----------------------------------------------------------------------------
# Decoy sampler (XGBoost)
# -----------------------------------------------------------------------------
class DecoySampler(Sampler):
    def __init__(
        self,
        q_rn: float = 0.2,
        rn_min: int = 10,
        num_round: int = 300,
        seed: int = 123,
        hide_pos_frac: float = 0.0,
    ):
        super().__init__("decoy", seed=seed, hide_pos_frac=hide_pos_frac)
        self.q_rn = float(q_rn)
        self.rn_min = int(rn_min)
        self.num_round = int(num_round)

    def sample(
        self,
        X_flat: np.ndarray,
        idx_P: np.ndarray,
        idx_U: np.ndarray,
        q_rn: float | None = None,
        rn_min: int | None = None,
        **kwargs,
    ):
        if q_rn is not None:
            self.q_rn = float(q_rn)
        if rn_min is not None:
            self.rn_min = int(rn_min)

        np.random.seed(self.seed)
        random.seed(self.seed)

        self.idx_pos_keep = idx_P.copy()

        n_decoy = min(len(idx_P) * 2, len(idx_U))
        decoy_idx = np.random.choice(idx_U, size=n_decoy, replace=False)

        idx_train = np.concatenate([idx_P, decoy_idx])
        y_train = np.concatenate(
            [np.ones(len(idx_P), dtype=np.int32), np.zeros(len(decoy_idx), dtype=np.int32)]
        )

        d0 = xgb.DMatrix(X_flat[idx_train], label=y_train)
        params = dict(
            objective="binary:logistic",
            eval_metric="auc",
            max_depth=4,
            eta=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            seed=self.seed,
            nthread=0,
        )
        model = xgb.train(params=params, dtrain=d0, num_boost_round=self.num_round, verbose_eval=False)

        sU = model.predict(xgb.DMatrix(X_flat[idx_U]))

        k_q = int(math.ceil(self.q_rn * len(idx_U)))
        k = max(k_q, self.rn_min, 1)
        k = min(k, len(idx_U))

        rn_local = np.argsort(sU)[:k]
        self.idx_neg_keep = np.sort(idx_U[rn_local])

    def optimize(self, **kwargs):
        params = {
            "q_rn": {
                "min": DEFAULT_Q_RN_MIN,
                "max": DEFAULT_Q_RN_MAX,
                "step": DEFAULT_Q_RN_STEP,
                "default": float(self.q_rn),
            },
            "rn_min": {"min": 10, "max": 200, "step": 10, "default": int(self.rn_min), "type": "int"},
        }
        kwargs["params"] = params
        return super().optimize(**kwargs)


# -----------------------------------------------------------------------------
# Spy sampler (no q_rn; not optimized by default)
# -----------------------------------------------------------------------------
class SpySampler(Sampler):
    def __init__(
        self,
        spy_ratio: float = 0.15,
        spy_quantile: float = 0.10,
        rn_min: int = 10,
        num_round: int = 300,
        seed: int = 123,
        hide_pos_frac: float = 0.0,
    ):
        super().__init__("spy", seed=seed, hide_pos_frac=hide_pos_frac)
        self.spy_ratio = float(spy_ratio)
        self.spy_quantile = float(spy_quantile)
        self.rn_min = int(rn_min)
        self.num_round = int(num_round)

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kwargs):
        np.random.seed(self.seed)
        random.seed(self.seed)

        self.idx_pos_keep = idx_P.copy()
        if len(idx_P) < 2:
            raise RuntimeError("[spy] Need at least 2 positives.")

        n_spy = max(1, int(self.spy_ratio * len(idx_P)))
        n_spy = min(n_spy, len(idx_P) - 1)

        spy_local_idx = np.random.choice(len(idx_P), size=n_spy, replace=False)
        spy_idx = idx_P[spy_local_idx]
        real_P = np.setdiff1d(idx_P, spy_idx)

        neg_pool = np.concatenate([idx_U, spy_idx])
        X_train = np.vstack([X_flat[real_P], X_flat[neg_pool]])
        y_train = np.concatenate(
            [np.ones(len(real_P), dtype=np.int32), np.zeros(len(neg_pool), dtype=np.int32)]
        )

        dtrain = xgb.DMatrix(X_train, label=y_train)
        params = dict(
            objective="binary:logistic",
            eval_metric="auc",
            max_depth=4,
            eta=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            seed=self.seed,
            nthread=0,
        )
        model = xgb.train(params=params, dtrain=dtrain, num_boost_round=self.num_round, verbose_eval=False)

        scores = model.predict(xgb.DMatrix(X_flat[neg_pool]))

        is_spy = np.isin(neg_pool, spy_idx)
        spy_scores = scores[is_spy]
        u_scores = scores[~is_spy]
        u_idx = neg_pool[~is_spy]

        thr = np.quantile(spy_scores, self.spy_quantile) if len(spy_scores) else np.quantile(u_scores, self.spy_quantile)
        idx_RN = u_idx[u_scores < thr]

        if len(idx_RN) < self.rn_min:
            order = np.argsort(u_scores)
            k = min(max(self.rn_min, 1), len(u_idx))
            idx_RN = u_idx[order[:k]]

        self.idx_neg_keep = np.sort(idx_RN)


# -----------------------------------------------------------------------------
# Class-posterior sampler (no q_rn; not optimized by default)
# -----------------------------------------------------------------------------
class ClassPosteriorSampler(Sampler):
    def __init__(
        self,
        C: float = 10.0,
        kernel: str = "rbf",
        gamma: float = 0.4,
        probability: bool = True,
        hold_out_ratio: float = 0.2,
        neg_threshold: float = 0.5,
        seed: int = 123,
        hide_pos_frac: float = 0.0,
    ):
        super().__init__("class_posterior", seed=seed, hide_pos_frac=hide_pos_frac)
        self.C = float(C)
        self.kernel = str(kernel)
        self.gamma = float(gamma)
        self.probability = bool(probability)
        self.hold_out_ratio = float(hold_out_ratio)
        self.neg_threshold = float(neg_threshold)

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kwargs):
        self.idx_pos_keep = idx_P.copy()

        X = np.vstack([X_flat[idx_P], X_flat[idx_U]])
        y = np.array([1] * len(idx_P) + [-1] * len(idx_U), dtype=np.int32)

        svc = SVC(C=self.C, kernel=self.kernel, gamma=self.gamma, probability=self.probability)

        pu = pulearn.WeightedElkanotoPuClassifier(
            estimator=svc,
            labeled=len(idx_P),
            unlabeled=len(idx_U),
            hold_out_ratio=self.hold_out_ratio,
        )
        pu.fit(X, y)

        p = np.asarray(pu.predict_proba(X_flat[idx_U]))
        p_pos = p[:, 1] if p.ndim == 2 and p.shape[1] == 2 else p.ravel()

        idx_RN = idx_U[p_pos < self.neg_threshold]
        if len(idx_RN) == 0:
            k = max(1, int(math.ceil(0.05 * len(idx_U))))
            idx_RN = idx_U[np.argsort(p_pos)[:k]]

        self.idx_neg_keep = np.sort(idx_RN)


# -----------------------------------------------------------------------------
# Centroid sampler (uses q_rn)
# -----------------------------------------------------------------------------
class CentroidSampler(Sampler):
    def __init__(
        self,
        q_rn: float = 0.2,
        rn_min: int = 10,
        seed: int = 123,
        hide_pos_frac: float = 0.0,
    ):
        super().__init__("centroid", seed=seed, hide_pos_frac=hide_pos_frac)
        self.q_rn = float(q_rn)
        self.rn_min = int(rn_min)

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, q_rn: float | None = None, **kwargs):
        self.idx_pos_keep = idx_P.copy()
        if q_rn is not None:
            self.q_rn = float(q_rn)

        X_P = X_flat[idx_P]
        X_U = X_flat[idx_U]
        centroid = X_P.mean(axis=0)
        diff = X_U - centroid
        dist2 = np.einsum("ij,ij->i", diff, diff)

        k_q = int(math.ceil(self.q_rn * len(idx_U)))
        k = max(k_q, self.rn_min, 1)
        k = min(k, len(idx_U))

        # farthest are most negative-like
        rn_local = np.argsort(dist2)[::-1][:k]
        self.idx_neg_keep = np.sort(idx_U[rn_local])

    def optimize(self, **kwargs):
        params = {
            "q_rn": {
                "min": DEFAULT_Q_RN_MIN,
                "max": DEFAULT_Q_RN_MAX,
                "step": DEFAULT_Q_RN_STEP,
                "default": float(self.q_rn),
            }
        }
        kwargs["params"] = params
        return super().optimize(**kwargs)


# -----------------------------------------------------------------------------
# One-class SVM sampler (uses q_rn)
# -----------------------------------------------------------------------------
class OCSVMSampler(Sampler):
    def __init__(
        self,
        kernel: str = "rbf",
        nu: float = 0.1,
        gamma: float = 0.1,
        q_rn: float = 0.2,
        rn_min: int = 10,
        seed: int = 123,
        hide_pos_frac: float = 0.0,
    ):
        super().__init__("ocsvm", seed=seed, hide_pos_frac=hide_pos_frac)
        self.kernel = str(kernel)
        self.nu = float(nu)
        self.gamma = float(gamma)
        self.q_rn = float(q_rn)
        self.rn_min = int(rn_min)

    def sample(
        self,
        X_flat: np.ndarray,
        idx_P: np.ndarray,
        idx_U: np.ndarray,
        q_rn: float | None = None,
        rn_min: int | None = None,
        **kwargs,
    ):
        if q_rn is not None:
            self.q_rn = float(q_rn)
        if rn_min is not None:
            self.rn_min = int(rn_min)

        self.idx_pos_keep = idx_P.copy()

        oc = OneClassSVM(kernel=self.kernel, nu=self.nu, gamma=self.gamma)
        oc.fit(X_flat[idx_P])

        scores = oc.decision_function(X_flat[idx_U]).ravel()  # higher = inlier, lower = outlier
        k_q = int(math.ceil(self.q_rn * len(idx_U)))
        k = max(k_q, self.rn_min, 1)
        k = min(k, len(idx_U))

        rn_local = np.argsort(scores)[:k]
        self.idx_neg_keep = np.sort(idx_U[rn_local])

    def optimize(self, **kwargs):
        params = {
            "q_rn": {
                "min": DEFAULT_Q_RN_MIN,
                "max": DEFAULT_Q_RN_MAX,
                "step": DEFAULT_Q_RN_STEP,
                "default": float(self.q_rn),
            }
        }
        kwargs["params"] = params
        return super().optimize(**kwargs)


# -----------------------------------------------------------------------------
# Isolation Forest sampler (uses q_rn)
# -----------------------------------------------------------------------------
class IsolationForestSampler(Sampler):
    def __init__(
        self,
        n_estimators: int = 100,
        max_samples: int | float = "auto",
        q_rn: float = 0.2,
        rn_min: int = 10,
        seed: int = 123,
        hide_pos_frac: float = 0.0,
    ):
        super().__init__("iforest", seed=seed, hide_pos_frac=hide_pos_frac)
        self.n_estimators = int(n_estimators)
        self.max_samples = max_samples
        self.q_rn = float(q_rn)
        self.rn_min = int(rn_min)

    def sample(
        self,
        X_flat: np.ndarray,
        idx_P: np.ndarray,
        idx_U: np.ndarray,
        q_rn: float | None = None,
        rn_min: int | None = None,
        **kwargs,
    ):
        if q_rn is not None:
            self.q_rn = float(q_rn)
        if rn_min is not None:
            self.rn_min = int(rn_min)

        self.idx_pos_keep = idx_P.copy()

        iso = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            contamination="auto",
            random_state=self.seed,
        )
        iso.fit(X_flat[idx_P])

        scores = iso.decision_function(X_flat[idx_U]).ravel()  # higher = normal, lower = anomaly
        k_q = int(math.ceil(self.q_rn * len(idx_U)))
        k = max(k_q, self.rn_min, 1)
        k = min(k, len(idx_U))

        rn_local = np.argsort(scores)[:k]
        self.idx_neg_keep = np.sort(idx_U[rn_local])

    def optimize(self, **kwargs):
        params = {
            "q_rn": {
                "min": DEFAULT_Q_RN_MIN,
                "max": DEFAULT_Q_RN_MAX,
                "step": DEFAULT_Q_RN_STEP,
                "default": float(self.q_rn),
            }
        }
        kwargs["params"] = params
        return super().optimize(**kwargs)


# -----------------------------------------------------------------------------
# Self-training sampler (no q_rn; not optimized by default)
# -----------------------------------------------------------------------------
class SelfTrainingSampler(Sampler):
    def __init__(
        self,
        init_rn_frac: float = 0.2,
        neg_threshold: float = 0.1,
        rn_min: int = 10,
        max_iter: int = 5,
        num_round: int = 200,
        seed: int = 123,
        hide_pos_frac: float = 0.0,
    ):
        super().__init__("self_training", seed=seed, hide_pos_frac=hide_pos_frac)
        self.init_rn_frac = float(init_rn_frac)
        self.neg_threshold = float(neg_threshold)
        self.rn_min = int(rn_min)
        self.max_iter = int(max_iter)
        self.num_round = int(num_round)

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, **kwargs):
        np.random.seed(self.seed)
        random.seed(self.seed)

        self.idx_pos_keep = idx_P.copy()

        n_init = max(1, int(self.init_rn_frac * len(idx_U)))
        n_init = min(n_init, len(idx_U))
        rn_current = np.sort(np.random.choice(idx_U, size=n_init, replace=False))

        X_U = X_flat[idx_U]

        for _ in range(self.max_iter):
            idx_train = np.concatenate([idx_P, rn_current])
            y_train = np.concatenate(
                [np.ones(len(idx_P), dtype=np.int32), np.zeros(len(rn_current), dtype=np.int32)]
            )

            dtrain = xgb.DMatrix(X_flat[idx_train], label=y_train)
            params = dict(
                objective="binary:logistic",
                eval_metric="auc",
                max_depth=4,
                eta=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                seed=self.seed,
                nthread=0,
            )
            model = xgb.train(params=params, dtrain=dtrain, num_boost_round=self.num_round, verbose_eval=False)

            scores = model.predict(xgb.DMatrix(X_U))
            cand_idx = idx_U[scores < self.neg_threshold]

            if len(cand_idx) < self.rn_min:
                k = min(max(self.rn_min, 1), len(idx_U))
                cand_idx = idx_U[np.argsort(scores)[:k]]

            rn_new = np.sort(cand_idx)
            if rn_new.shape == rn_current.shape and np.array_equal(rn_new, rn_current):
                rn_current = rn_new
                break
            rn_current = rn_new

        self.idx_neg_keep = rn_current


# -----------------------------------------------------------------------------
# nnPU helpers
# -----------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def nnpu_predict_proba(model: nn.Module, X: np.ndarray, device: str = "cpu", batch_size: int = 4096) -> np.ndarray:
    model.eval()
    N = X.shape[0]
    X_t = torch.from_numpy(X).float()
    probs = np.zeros(N, dtype=np.float32)

    with torch.no_grad():
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            xb = X_t[start:end].to(device)
            logits = model(xb)
            pb = torch.sigmoid(logits).cpu().numpy()
            probs[start:end] = pb

    return probs


def estimate_pi_elkan_noto(
    X_P: np.ndarray,
    X_U: np.ndarray,
    device: str = "cpu",
    epochs: int = 10,
    batch_size: int = 256,
    lr: float = 1e-3,
    hidden_dim: int = 512,
) -> float:
    nP, D = X_P.shape
    nU = X_U.shape[0]

    model = MLP(input_dim=D, hidden_dim=hidden_dim).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss()

    X_P_t = torch.from_numpy(X_P).float().to(device)
    X_U_t = torch.from_numpy(X_U).float().to(device)

    steps_per_epoch = max(nP, nU) // batch_size + 1
    half_bs = max(batch_size // 2, 1)

    for _ in range(epochs):
        model.train()
        for __ in range(steps_per_epoch):
            idx_p = torch.randint(0, nP, (half_bs,), device=device)
            idx_u = torch.randint(0, nU, (half_bs,), device=device)

            x = torch.cat([X_P_t[idx_p], X_U_t[idx_u]], dim=0)
            y = torch.cat([torch.ones(half_bs, device=device), torch.zeros(half_bs, device=device)], dim=0)

            opt.zero_grad()
            loss = bce(model(x), y)
            loss.backward()
            opt.step()

    prob_P = nnpu_predict_proba(model, X_P, device=device, batch_size=batch_size)
    prob_U = nnpu_predict_proba(model, X_U, device=device, batch_size=batch_size)

    c_hat = float(prob_P.mean())
    mu_hat = float(prob_U.mean())
    pi_hat = mu_hat / max(c_hat, 1e-8)
    return float(np.clip(pi_hat, 1e-6, 1.0 - 1e-6))


def train_nnpu(
    X_P: np.ndarray,
    X_U: np.ndarray,
    pi: float,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 1e-3,
    hidden_dim: int = 512,
    device: str = "cpu",
) -> nn.Module:
    nP, D = X_P.shape
    nU = X_U.shape[0]

    model = MLP(input_dim=D, hidden_dim=hidden_dim).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    X_P_t = torch.from_numpy(X_P).float().to(device)
    X_U_t = torch.from_numpy(X_U).float().to(device)

    steps_per_epoch = max(nP, nU) // batch_size + 1

    for _ in range(epochs):
        model.train()
        for __ in range(steps_per_epoch):
            idx_p = torch.randint(0, nP, (batch_size,), device=device)
            idx_u = torch.randint(0, nU, (batch_size,), device=device)

            x_p = X_P_t[idx_p]
            x_u = X_U_t[idx_u]

            opt.zero_grad()
            logits_p = model(x_p)
            logits_u = model(x_u)

            loss_pos = pi * bce(logits_p, torch.ones_like(logits_p)).mean()
            loss_u = bce(logits_u, torch.zeros_like(logits_u)).mean()
            loss_p_as_neg = bce(logits_p, torch.zeros_like(logits_p)).mean()

            loss_neg = loss_u - pi * loss_p_as_neg
            loss = loss_pos if loss_neg.item() < 0 else (loss_pos + loss_neg)

            loss.backward()
            opt.step()

    return model


# -----------------------------------------------------------------------------
# nnPU sampler (uses q_rn, and caches/saves model)
# -----------------------------------------------------------------------------
class NNPUSampler(Sampler):
    def __init__(
        self,
        hidden_dim: int = 128,
        lr: float = 5e-4,
        epochs: int = 15,
        batch_size: int = 256,
        pi: float | None = None,
        pi_est_epochs: int = 10,
        pi_est_batch_size: int = 256,
        q_rn: float = 0.2,
        rn_min: int = 10,
        device: str | None = None,
        seed: int = 123,
        hide_pos_frac: float = 0.0,
    ):
        super().__init__("nnpu", seed=seed, hide_pos_frac=hide_pos_frac)
        self.hidden_dim = int(hidden_dim)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.pi = pi if pi is None else float(pi)
        self.pi_est_epochs = int(pi_est_epochs)
        self.pi_est_batch_size = int(pi_est_batch_size)

        self.q_rn = float(q_rn)
        self.rn_min = int(rn_min)
        self.device = device

        # cache (so optimizing q_rn only changes cutoff)
        self._cache_key: Optional[Tuple[int, int, int]] = None
        self._cached_order: Optional[np.ndarray] = None
        self._cached_scores: Optional[np.ndarray] = None

    def _get_device(self) -> str:
        if self.device is not None:
            return self.device
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _model_path(self, h5_out: Path) -> Path:
        # store alongside output h5, with same stem
        return Path(str(h5_out).replace(".h5", ".nnpu.pt"))

    def _save_model(self, model: nn.Module, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "hidden_dim": self.hidden_dim,
            },
            path,
        )
        printv(f"[nnpu] Saved model: {path}", "info")

    def _try_load_model(self, input_dim: int, path: Path) -> Optional[nn.Module]:
        if not path.exists():
            return None
        try:
            device = self._get_device()
            ckpt = torch.load(path, map_location=device)
            hidden_dim = int(ckpt.get("hidden_dim", self.hidden_dim))
            model = MLP(input_dim=input_dim, hidden_dim=hidden_dim).to(device)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            printv(f"[nnpu] Loaded model: {path}", "info")
            return model
        except Exception as e:
            printv(f"[nnpu] Failed to load model {path}: {e}", "warning")
            return None

    def _ensure_scores_cached(
            self,
            X_flat: np.ndarray,
            idx_P: np.ndarray,
            idx_U: np.ndarray,
            model_path_hint: Optional[Path],
            cache_key: Optional[Tuple[Any, ...]] = None,
    ):
        # Use a stable key so optimization doesn't retrain.
        # If not provided, fall back to something still stable-ish.
        key = cache_key if cache_key is not None else (len(idx_P), len(idx_U), X_flat.shape[1])

        if self._cache_key == key and self._cached_order is not None and self._cached_scores is not None:
            return

        self._cache_key = key
        self._cached_order = None
        self._cached_scores = None

        device = self._get_device()
        X_P = X_flat[idx_P]
        X_U = X_flat[idx_U]
        _, D = X_P.shape

        model: Optional[nn.Module] = None
        if model_path_hint is not None:
            model = self._try_load_model(input_dim=D, path=model_path_hint)

        if model is None:
            # estimate pi if needed
            if self.pi is None:
                pi = estimate_pi_elkan_noto(
                    X_P=X_P,
                    X_U=X_U,
                    device=device,
                    epochs=self.pi_est_epochs,
                    batch_size=self.pi_est_batch_size,
                    lr=self.lr,
                    hidden_dim=self.hidden_dim,
                )
            else:
                pi = float(self.pi)

            model = train_nnpu(
                X_P=X_P,
                X_U=X_U,
                pi=pi,
                epochs=self.epochs,
                batch_size=self.batch_size,
                lr=self.lr,
                hidden_dim=self.hidden_dim,
                device=device,
            )
            if model_path_hint is not None:
                self._save_model(model, model_path_hint)

        scores = nnpu_predict_proba(model, X_U, device=device)
        order = np.argsort(scores)  # ascending = most negative-like first

        self._cached_scores = scores
        self._cached_order = order

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray, q_rn: float | None = None, **kwargs):
        if q_rn is not None:
            self.q_rn = float(q_rn)

        self.idx_pos_keep = idx_P.copy()

        # If run_on_file provided h5_out, it isn't passed here. So use kwargs hint if present.
        # (We pass model_path_hint during optimization via kwargs in this file's run_on_file? Not needed;
        #  simplest: no hint -> no disk caching during subset eval.)
        cache_key = kwargs.get("cache_key", None)
        model_path_hint = kwargs.get("model_path_hint", None)

        self._ensure_scores_cached(X_flat, idx_P, idx_U, model_path_hint, cache_key=cache_key)

        assert self._cached_order is not None
        assert self._cached_scores is not None

        k_q = int(math.ceil(self.q_rn * len(idx_U)))
        k = max(k_q, self.rn_min, 1)
        k = min(k, len(idx_U))

        idx_RN = idx_U[self._cached_order[:k]]
        self.idx_neg_keep = np.sort(idx_RN)

    def optimize(self, **kwargs):
        params = {
            "q_rn": {
                "min": DEFAULT_Q_RN_MIN,
                "max": DEFAULT_Q_RN_MAX,
                "step": DEFAULT_Q_RN_STEP,
                "default": float(self.q_rn),
            }
        }
        kwargs["params"] = params
        return super().optimize(**kwargs)


# -----------------------------------------------------------------------------
# Registry & helper
# -----------------------------------------------------------------------------
SAMPLING_STRATEGIES = {
    "random": RandomSampler,
    "decoy": DecoySampler,
    "spy": SpySampler,
    "class_posterior": ClassPosteriorSampler,
    "centroid": CentroidSampler,
    "ocsvm": OCSVMSampler,
    "iforest": IsolationForestSampler,
    "self_training": SelfTrainingSampler,
    "nnpu": NNPUSampler,
}


def get_samplers(strategy_names: str, sampling_cfg: Dict) -> List[Tuple[str, Sampler]]:
    printv("Requested sampling strategies: " + str(strategy_names), "info")

    default_seed = sampling_cfg.get("seed", 123)
    hide_pos_frac = float(sampling_cfg.get("hide_pos_frac", 0.0))

    prm_random = sampling_cfg.get("paramRandom", {}) or {}
    prm_spy = sampling_cfg.get("paramSpy", {}) or {}
    prm_cp = sampling_cfg.get("paramClassPosterior", {}) or {}
    prm_centroid = sampling_cfg.get("paramCentroid", {}) or {}
    prm_ocsvm = sampling_cfg.get("paramOCSVM", {}) or {}
    prm_iforest = sampling_cfg.get("paramIsolationForest", {}) or {}
    prm_self = sampling_cfg.get("paramSelfTraining", {}) or {}
    prm_decoy = sampling_cfg.get("paramDecoy", {}) or {}
    prm_nnpu = sampling_cfg.get("paramNNPU", {}) or {}

    if strategy_names == "all":
        names = list(SAMPLING_STRATEGIES.keys())
    elif strategy_names == "none" or strategy_names.strip() == "":
        names = []
    else:
        names = strategy_names.translate({ord(c): None for c in string.whitespace}).lower().split(",")

    strategies: List[Tuple[str, Sampler]] = []
    for strategy_name in names:
        if strategy_name not in SAMPLING_STRATEGIES:
            raise ValueError(f"Unknown sampling strategy: {strategy_name}")

        if strategy_name == "random":
            sampler = RandomSampler(
                ratio_labeled=prm_random.get("ratio_labeled", 0.0),
                ratio_unlabeled=prm_random.get("ratio_unlabeled", 1.0),
                seed=default_seed,
                hide_pos_frac=hide_pos_frac,
            )
        elif strategy_name == "decoy":
            sampler = DecoySampler(
                q_rn=prm_decoy.get("q_rn", 0.2),
                rn_min=prm_decoy.get("rn_min", 10),
                num_round=prm_decoy.get("num_round", 300),
                seed=prm_decoy.get("seed", default_seed),
                hide_pos_frac=hide_pos_frac,
            )
        elif strategy_name == "spy":
            sampler = SpySampler(
                spy_ratio=prm_spy.get("spy_ratio", 0.15),
                spy_quantile=prm_spy.get("spy_quantile", 0.10),
                rn_min=prm_spy.get("rn_min", 10),
                num_round=prm_spy.get("num_round", 300),
                seed=prm_spy.get("seed", default_seed),
                hide_pos_frac=hide_pos_frac,
            )
        elif strategy_name == "class_posterior":
            sampler = ClassPosteriorSampler(
                C=prm_cp.get("C", 10),
                kernel=prm_cp.get("kernel", "rbf"),
                gamma=prm_cp.get("gamma", 0.4),
                probability=prm_cp.get("probability", True),
                hold_out_ratio=prm_cp.get("hold_out_ratio", 0.2),
                neg_threshold=prm_cp.get("neg_threshold", 0.5),
                seed=default_seed,
                hide_pos_frac=hide_pos_frac,
            )
        elif strategy_name == "centroid":
            sampler = CentroidSampler(
                q_rn=prm_centroid.get("q_rn", 0.2),
                rn_min=prm_centroid.get("rn_min", 10),
                seed=default_seed,
                hide_pos_frac=hide_pos_frac,
            )
        elif strategy_name == "ocsvm":
            sampler = OCSVMSampler(
                kernel=prm_ocsvm.get("kernel", "rbf"),
                nu=prm_ocsvm.get("nu", 0.1),
                gamma=prm_ocsvm.get("gamma", 0.1),
                q_rn=prm_ocsvm.get("q_rn", 0.2),
                rn_min=prm_ocsvm.get("rn_min", 10),
                seed=default_seed,
                hide_pos_frac=hide_pos_frac,
            )
        elif strategy_name == "iforest":
            sampler = IsolationForestSampler(
                n_estimators=prm_iforest.get("n_estimators", 100),
                max_samples=prm_iforest.get("max_samples", "auto"),
                q_rn=prm_iforest.get("q_rn", 0.2),
                rn_min=prm_iforest.get("rn_min", 10),
                seed=default_seed,
                hide_pos_frac=hide_pos_frac,
            )
        elif strategy_name == "self_training":
            sampler = SelfTrainingSampler(
                init_rn_frac=prm_self.get("init_rn_frac", 0.2),
                neg_threshold=prm_self.get("neg_threshold", 0.1),
                rn_min=prm_self.get("rn_min", 10),
                max_iter=prm_self.get("max_iter", 5),
                num_round=prm_self.get("num_round", 200),
                seed=default_seed,
                hide_pos_frac=hide_pos_frac,
            )
        elif strategy_name == "nnpu":
            prm = prm_nnpu
            sampler = NNPUSampler(
                hidden_dim=prm.get("hidden_dim", 128),
                lr=prm.get("lr", 5e-4),
                epochs=prm.get("epochs", 15),
                batch_size=prm.get("batch_size", 256),
                pi=prm.get("pi", None),
                pi_est_epochs=prm.get("pi_est_epochs", 10),
                pi_est_batch_size=prm.get("pi_est_batch_size", 256),
                q_rn=prm.get("q_rn", 0.2),
                rn_min=prm.get("rn_min", 10),
                device=prm.get("device", None),
                seed=prm.get("seed", default_seed),
                hide_pos_frac=hide_pos_frac,
            )
        else:
            sampler_cls = SAMPLING_STRATEGIES[strategy_name]
            sampler = sampler_cls(seed=default_seed, hide_pos_frac=hide_pos_frac)

        strategies.append((strategy_name, sampler))

    return strategies
