from typing import List, Dict, Tuple
import math
from pathlib import Path
import random
import string
import torch
import torch.nn as nn
import torch.optim as optim

import h5py
import numpy as np
import xgboost as xgb
import pulearn
from sklearn.svm import SVC, OneClassSVM
from sklearn.ensemble import IsolationForest

from helpers.helpers import printv
import itertools


# ---------------------------------------------------------------------------
# Base class for samplers
# ---------------------------------------------------------------------------

class Sampler:
    """
    Base class for sampling strategies.

    Workflow per file:
      - read HDF5 (X, y, seqs)
      - interpret y as *true labels* (1 = true positive, 0 = true negative)
      - internally corrupt labels into PU format for the sampler:
          * keep some positives as labeled P
          * hide a fraction of positives into the unlabeled pool U together
            with all true negatives
      - flatten X (for ML methods)
      - sample(...) runs strategy-specific selection on (P, U)
      - write a new HDF5 with:
          * X: subset of examples
          * y: 1 = positive (from P), 0 = used as negative (RN from U)
          * seqs
          * orig_idx: indices into the original file

    Note:
      hide_pos_frac controls how many true positives are hidden into U.
      This allows us to later evaluate how often samplers mislabel positives
      as negatives (RN) by comparing against the original H5.
    """

    def __init__(self, name: str, seed: int = 123, hide_pos_frac: float = 0.0, percentage_negatives: float = 0.5):
        self.name = name
        self.seed = seed
        # fraction of true positives to hide into the unlabeled pool
        self.hide_pos_frac = float(hide_pos_frac)
        self.percentage_negatives_overall = float(percentage_negatives)
        # set by sample(...)
        self.idx_pos_keep: np.ndarray = np.array([], dtype=np.int64)
        self.idx_neg_keep: np.ndarray = np.array([], dtype=np.int64)

    def run_on_file(self, h5_in: Path, h5_out: Path, optimize=False):
        """
        Complete pipeline for a single input HDF5 file.
        h5_in  : path to input file
        h5_out : path to output HDF5 file
        """
        random.seed(self.seed)
        np.random.seed(self.seed)

        printv(f"[{self.name}] Input HDF5: {h5_in}", "info")

        with h5py.File(h5_in, "r") as hf_in:
            # X: (N, res, res), y: (N,), seqs: (N,)
            X_h5 = hf_in["X"]
            y_true = hf_in["y"][:]  # true labels: 1 = pos, 0 = neg
            seqs_raw = hf_in["seqs"][:]

            # bytes -> strings
            seqs = [
                s.decode("utf-8") if isinstance(s, (bytes, bytearray)) else str(s)
                for s in seqs_raw
            ]

            N, res, res2 = X_h5.shape
            assert res == res2, "X is not square (res,res)"

            idx_pos_true = np.where(y_true == 1)[0]
            idx_neg_true = np.where(y_true == 0)[0]

            if len(idx_pos_true) == 0:
                raise RuntimeError(f"[{self.name}] No positives (y==1) in {h5_in}.")
            if len(idx_neg_true) == 0:
                raise RuntimeError(f"[{self.name}] No negatives (y==0) in {h5_in}.")

            printv(f"[{self.name}] N = {N}, res = {res}", "debug")
            printv(
                f"[{self.name}] True labels: P={len(idx_pos_true)}   N={len(idx_neg_true)}",
                "info"
            )

            # ------------------------------------------------------------------
            # Corrupt true labels into PU for the sampler:
            #   - P_labeled: remaining positives that stay labeled as P
            #   - U_pu: all true negatives + a fraction of positives that we hide
            # ------------------------------------------------------------------
            idx_P = idx_pos_true
            idx_U = idx_neg_true

            if self.hide_pos_frac > 0.0:
                # how many positives to hide
                n_pos = len(idx_pos_true)
                n_hide = int(round(self.hide_pos_frac * n_pos))
                # ensure we don't hide all positives
                if n_hide >= n_pos:
                    n_hide = n_pos - 1
                if n_hide < 0:
                    n_hide = 0

                if n_hide > 0:
                    hide_idx = np.random.choice(idx_pos_true, size=n_hide, replace=False)
                    idx_P = np.setdiff1d(idx_pos_true, hide_idx)
                    idx_U = np.concatenate([idx_neg_true, hide_idx])

                    printv(
                        f"[{self.name}] PU corruption: hiding {n_hide}/{n_pos} "
                        f"positives into unlabeled pool U (hide_pos_frac={self.hide_pos_frac})",
                        "info",
                    )
                else:
                    printv(
                        f"[{self.name}] hide_pos_frac={self.hide_pos_frac} "
                        f"→ no positives hidden.",
                        "debug",
                    )
            else:
                printv(
                    f"[{self.name}] hide_pos_frac=0.0 → no positives hidden; "
                    f"sampler sees all negatives as unlabeled and all positives labeled.",
                    "debug",
                )

            if len(idx_P) == 0:
                raise RuntimeError(
                    f"[{self.name}] After hiding positives, no labeled positives left. "
                    f"Consider lowering hide_pos_frac."
                )
            if len(idx_U) == 0:
                raise RuntimeError(
                    f"[{self.name}] No unlabeled pool (U) after corruption. "
                    f"This should not happen."
                )

            printv(
                f"[{self.name}] PU view: P_labeled={len(idx_P)}  U={len(idx_U)} "
                f"(U includes all true negatives and {len(idx_U) - len(idx_neg_true)} hidden positives)",
                "info",
            )

            printv(f"[{self.name}] Flattening FCGR matrices...", "debug")
            X_flat = X_h5[:].reshape(N, res * res).astype(np.float32)

            # strategy-specific selection on PU (P, U)
            if optimize:
                printv(f"[{self.name}] Starting hyperparameter optimization...", "info")
                # subclasses that implement optimize will define their own param grids
                self.optimize(
                    X_flat=X_flat,
                    idx_P=idx_P,
                    idx_U=idx_U,
                    params={},
                    metric_func=lambda p: 0.0,
                    X_h5=X_h5,
                    seqs=seqs,
                    h5_in=h5_in,
                    h5_out=h5_out,
                    n_rounds=1,
                    percentage_dataset=0.1,
                    verbose=True,
                )
            self.sample(X_flat, idx_P, idx_U)
            # write new HDF5 with sampled data
            self.check_and_write(h5_in, h5_out, X_h5, seqs, idx_P)

    def check_and_write(self, h5_in: Path, h5_out: Path, X_h5: np.ndarray, seqs: List[str], idx_P: np.ndarray):
        if self.idx_pos_keep.size == 0:
            printv(
                f"[{self.name}] WARNING: no labeled positives selected; "
                f"defaulting to all P_labeled.",
                "warning"
            )
            self.idx_pos_keep = idx_P.copy()
        if self.idx_neg_keep.size == 0:
            raise RuntimeError(
                f"[{self.name}] No negatives (RN) selected in {h5_in}; "
                f"check parameters."
            )

        # idx_pos_keep and idx_neg_keep are always in terms of original indices
        idx_keep = np.concatenate([self.idx_pos_keep, self.idx_neg_keep])
        y_keep = np.concatenate([
            np.ones(len(self.idx_pos_keep), dtype=np.int8),  # labeled positives
            np.zeros(len(self.idx_neg_keep), dtype=np.int8),  # RN (from U)
        ])

        order = np.argsort(idx_keep)
        idx_keep_sorted = idx_keep[order]
        y_new = y_keep[order]
        seqs_new = [seqs[i] for i in idx_keep_sorted]
        X_new = X_h5[idx_keep_sorted]

        printv(
            f"[{self.name}] New dataset for {h5_in.name}: M = {len(idx_keep_sorted)} "
            f"({int((y_new == 1).sum())} positives, {int((y_new == 0).sum())} negatives)",
            "info"
        )

        # write HDF5
        self._write_h5(h5_out, X_new, y_new, seqs_new, idx_keep_sorted)

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray):
        """
        Must be overridden by subclasses.
        Sets self.idx_pos_keep and self.idx_neg_keep.
        """
        raise NotImplementedError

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
            n_rounds: int = 3,
            early_stop_threshold: float = 0.01,
            percentage_dataset: float = 0.1,
            verbose: bool = False
    ) -> Dict:
        """
        Generic hyperparameter optimization by nested intervals + grid search.

        Subclasses that want to re-use the logic but avoid re-training their
        underlying model for every parameter combination should override this
        method and implement a more efficient variant that reuses precomputed
        scores.
        """
        write_all = True  # debug: write all combinations

        if params is None or len(params) == 0:
            printv("No parameters provided for optimization.", "warning")
            return {}

        # subset of dataset for speed
        n_P = max(1, int(len(idx_P) * percentage_dataset))
        n_U = max(1, int(len(idx_U) * percentage_dataset))

        subset_idx_P = np.random.choice(idx_P, size=n_P, replace=False)
        subset_idx_U = np.random.choice(idx_U, size=n_U, replace=False)

        def round_to_m_decimals(val: float, m: int = 2) -> float:
            return round(val, m)

        best_params = {
            k: round_to_m_decimals(v.get("default", v["min"]))
            for k, v in params.items()
        }
        best_score = metric_func(best_params)

        if verbose:
            printv(f"Initial score: {best_score:.6f}", "warning")

        for round_num in range(n_rounds):
            if verbose:
                printv(f"Round {round_num + 1}/{n_rounds}", "info")

            # create search ranges
            ranges = {}
            for k, v in params.items():
                pmin = v.get("min", 0.0)
                pmax = v.get("max", 1.0)

                width = pmax - pmin
                center = best_params[k]
                new_min = max(pmin, center - width / 4)
                new_max = min(pmax, center + width / 4)

                step = max(0.01, (new_max - new_min) / 10)
                ranges[k] = {"min": new_min, "max": new_max, "step": step}

            # generate all combinations
            param_names = list(ranges.keys())
            param_values = [
                [
                    round_to_m_decimals(v)
                    for v in np.arange(
                    ranges[k]["min"],
                    ranges[k]["max"] + ranges[k]["step"],
                    ranges[k]["step"],
                )
                ]
                for k in param_names
            ]

            round_best_score = best_score
            round_best_params = best_params.copy()

            for combo in itertools.product(*param_values):
                candidate = {k: v for k, v in zip(param_names, combo)}

                # call the strategy-specific sampling with this candidate
                printv(f"Testing combination: {candidate}", "warning")
                self.sample(
                    X_flat=X_flat,
                    idx_P=subset_idx_P,
                    idx_U=subset_idx_U,
                    **candidate,
                )

                if write_all:
                    out_path = (
                            str(h5_out).split(".h5")[0]
                            + "_"
                            + "_".join([f"{k}:{v}" for k, v in candidate.items()])
                            + ".h5"
                    )
                    self.check_and_write(
                        h5_in=h5_in,
                        h5_out=Path(out_path),
                        idx_P=subset_idx_P,
                        X_h5=X_h5,
                        seqs=seqs,
                    )

                try:
                    score = metric_func(candidate)
                    if score > round_best_score:
                        round_best_score = score
                        round_best_params = candidate.copy()
                        if verbose:
                            printv(
                                f"New best: {candidate} → {score:.6f}",
                                "debug",
                            )
                except Exception as e:
                    if verbose:
                        printv(
                            f"Skipping {candidate}: {str(e)}",
                            "debug",
                        )
                    continue

            improvement = round_best_score - best_score
            if verbose:
                printv(
                    f"Round {round_num + 1} best: {round_best_score:.6f} "
                    f"(improvement: {improvement:.6f})",
                    "info",
                )

            if improvement < early_stop_threshold:
                if verbose:
                    printv(
                        f"Early stop: improvement ({improvement:.6f}) "
                        f"< threshold ({early_stop_threshold:.6f})",
                        "info",
                    )
                break

            best_score = round_best_score
            best_params = round_best_params

        if verbose:
            printv(
                f"Final best params: {best_params} (score: {best_score:.6f})",
                "info",
            )

        return best_params

    def _write_h5(self, out_path: Path, X_new: np.ndarray, y_new: np.ndarray,
                  seqs_new: List[str], idx_keep_sorted: np.ndarray):
        """
        HDF5 structure:
          - X: (M,res,res)
          - y: (M,)
          - seqs: (M,)
          - orig_idx: (M,) original indices in input file
        """
        out_path.parent.mkdir(parents=True, exist_ok=True)
        printv(f"[{self.name}] Writing HDF5: {out_path}", "info")
        with h5py.File(out_path, "w") as hf_out:
            hf_out.create_dataset("X", data=X_new, dtype=np.float32)
            hf_out.create_dataset("y", data=y_new, dtype=np.int8)
            hf_out.create_dataset(
                "seqs",
                data=np.array(seqs_new, dtype=h5py.string_dtype())
            )
            hf_out.create_dataset("orig_idx", data=idx_keep_sorted, dtype=np.int64)
        printv(f"[{self.name}] Done writing {out_path}", "debug")


# ---------------------------------------------------------------------------
# Random Sampler
# ---------------------------------------------------------------------------

class RandomSampler(Sampler):
    """
    Simple baseline random sampler:

      - keep all labeled positives P
      - from the unlabeled set U (mixture of true negatives and hidden positives),
        draw a random subset as negatives (RN)

    Two ways to control the amount of negatives:

      * ratio_labeled > 0.0:
          number_neg ≈ ratio_labeled * |P|
      * otherwise (ratio_labeled == 0.0):
          number_neg ≈ ratio_unlabeled * |U|

    In all cases, the negatives are sampled uniformly at random from U without replacement.
    """

    def __init__(
            self,
            ratio_labeled: float = 0.0,
            ratio_unlabeled: float = 0.5,  # classic: use a subset, not all U
            seed: int = 123,
            hide_pos_frac: float = 0.0,
    ):
        super().__init__("random", seed=seed, hide_pos_frac=hide_pos_frac)
        self.ratio_labeled = ratio_labeled or 0.0
        self.ratio_unlabeled = ratio_unlabeled or 0.5

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray):
        # keep all labeled positives
        self.idx_pos_keep = idx_P.copy()

        # decide how many negatives from the unlabeled set U
        if self.ratio_labeled > 0.0:
            number_neg = int(self.ratio_labeled * len(idx_P))
            printv(
                f"[random] ratio_labeled={self.ratio_labeled} → target RN={number_neg}",
                "info"
            )
            if number_neg > len(idx_U):
                printv(
                    "[random] Not enough unlabeled. Using all U as negatives.",
                    "warning"
                )
                self.idx_neg_keep = np.sort(idx_U.copy())
                return
        else:
            if self.ratio_unlabeled > 1.0:
                printv("[random] ratio_unlabeled > 1. Clamping to 1.", "warning")
                self.ratio_unlabeled = 1.0
            elif self.ratio_unlabeled <= 0.0:
                printv(
                    "[random] ratio_unlabeled <= 0. Using a default of 0.5.",
                    "warning"
                )
                self.ratio_unlabeled = 0.5

            number_neg = int(self.ratio_unlabeled * len(idx_U))
            printv(
                f"[random] ratio_unlabeled={self.ratio_unlabeled} → target RN={number_neg}",
                "info"
            )

        # clamp and sample
        number_neg = max(1, min(number_neg, len(idx_U)))
        chosen = np.random.choice(idx_U, size=number_neg, replace=False)

        # we sort for reproducibility and consistency later
        self.idx_neg_keep = np.sort(chosen)


# ---------------------------------------------------------------------------
# Decoy Sampler (XGBoost)
# ---------------------------------------------------------------------------

class DecoySampler(Sampler):
    """
    PU decoy method:
      - train XGBoost on P (label=1) vs random U decoys (label=0)
      - score all U
      - select "reliable negatives" as the lowest-scoring quantile of U
    """

    def __init__(
            self,
            q_rn: float = 0.05,
            rn_min: int = 50,
            num_round: int = 300,
            seed: int = 123,
            hide_pos_frac: float = 0.0,
    ):
        super().__init__("decoy", seed=seed, hide_pos_frac=hide_pos_frac)
        self.q_rn = q_rn
        self.rn_min = rn_min
        self.num_round = num_round

    def sample(
            self,
            X_flat: np.ndarray,
            idx_P: np.ndarray,
            idx_U: np.ndarray,
            q_rn: float | None = None,
            rn_min: int | None = None,
    ):
        if q_rn is not None:
            self.q_rn = q_rn
        if rn_min is not None:
            self.rn_min = rn_min
        printv(f"[decoy] Using q_rn={self.q_rn}, rn_min={self.rn_min}", "info")

        np.random.seed(self.seed)
        random.seed(self.seed)

        self.idx_pos_keep = idx_P.copy()

        # (1) P vs random decoy U
        n_decoy = min(len(idx_P) * 2, len(idx_U))
        decoy_idx = np.random.choice(idx_U, size=n_decoy, replace=False)

        idx_train = np.concatenate([idx_P, decoy_idx])
        y_train = np.concatenate([
            np.ones(len(idx_P), dtype=np.int32),
            np.zeros(len(decoy_idx), dtype=np.int32),
        ])

        X0 = X_flat[idx_train]
        printv(
            f"[decoy] Training XGBoost on P({len(idx_P)}) + DecoyU({len(decoy_idx)}) "
            f"= {len(X0)}",
            "info"
        )

        d0 = xgb.DMatrix(X0, label=y_train)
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
        m0 = xgb.train(
            params=params,
            dtrain=d0,
            num_boost_round=self.num_round,
            verbose_eval=False,
        )

        # (2) score all U
        printv(f"[decoy] Scoring unlabeled U: {len(idx_U)}", "info")
        XU = X_flat[idx_U]
        sU = m0.predict(xgb.DMatrix(XU))

        k_q = math.ceil(self.q_rn * len(idx_U))
        k = max(k_q, self.rn_min, 1)
        k = min(k, len(idx_U))

        order = np.argsort(sU)
        rn_local = order[:k]
        idx_RN = idx_U[rn_local]

        thr = float(np.quantile(sU, self.q_rn)) if len(sU) > 0 else float("nan")
        printv(
            f"[decoy] Selected RN: {len(idx_RN)} "
            f"(q={self.q_rn}, rn_min={self.rn_min}, score_thr≈{thr:.5f})",
            "info"
        )

        self.idx_neg_keep = np.sort(idx_RN)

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
            n_rounds: int = 1,
            early_stop_threshold: float = 0.01,
            percentage_dataset: float = 1.0,
            verbose: bool = False,
    ) -> Dict:
        """
        Optimise q_rn for DecoySampler using a fixed grid of 10 values
        from 0.01 to 0.5, using the FULL P and U sets. rn_min is kept fixed.
        """
        write_all = True  # write an H5 for every q_rn tried

        if verbose:
            printv("[decoy] Starting optimize() over q_rn (fixed rn_min, full dataset)", "info")

        if len(idx_P) == 0 or len(idx_U) == 0:
            printv("[decoy] Not enough data for optimization.", "warning")
            return {}

        # Use FULL P and U
        subset_idx_P = idx_P
        subset_idx_U = idx_U

        # Train a single model on P + random decoy U
        np.random.seed(self.seed)
        random.seed(self.seed)

        n_decoy = min(len(subset_idx_P) * 2, len(subset_idx_U))
        decoy_idx = np.random.choice(subset_idx_U, size=n_decoy, replace=False)

        idx_train = np.concatenate([subset_idx_P, decoy_idx])
        y_train = np.concatenate(
            [
                np.ones(len(subset_idx_P), dtype=np.int32),
                np.zeros(len(decoy_idx), dtype=np.int32),
            ]
        )
        X0 = X_flat[idx_train]

        d0 = xgb.DMatrix(X0, label=y_train)
        xgb_params = dict(
            objective="binary:logistic",
            eval_metric="auc",
            max_depth=4,
            eta=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            seed=self.seed,
            nthread=0,
        )
        model = xgb.train(
            params=xgb_params,
            dtrain=d0,
            num_boost_round=self.num_round,
            verbose_eval=False,
        )

        # Score ALL U once
        XU = X_flat[subset_idx_U]
        sU = model.predict(xgb.DMatrix(XU))

        q_values = np.linspace(0.0, 0.9, 20)
        best_score = -float("inf")
        best_params = {"q_rn": self.q_rn, "rn_min": self.rn_min}

        for q in q_values:
            q = float(q)

            k_q = math.ceil(q * len(subset_idx_U))
            k = max(k_q, self.rn_min, 1)
            k = min(k, len(subset_idx_U))

            order = np.argsort(sU)
            rn_local = order[:k]
            idx_RN = subset_idx_U[rn_local]

            # keep indices for this candidate
            self.idx_pos_keep = subset_idx_P.copy()
            self.idx_neg_keep = np.sort(idx_RN)

            candidate = {"q_rn": q, "rn_min": self.rn_min}

            if write_all:
                out_path = (
                        str(h5_out).split(".h5")[0]
                        + "_"
                        + "_".join([f"{k}:{v}" for k, v in candidate.items()])
                        + ".h5"
                )
                self.check_and_write(
                    h5_in=h5_in,
                    h5_out=Path(out_path),
                    idx_P=subset_idx_P,
                    X_h5=X_h5,
                    seqs=seqs,
                )

            try:
                score = metric_func(candidate)
                if verbose:
                    printv(f"[decoy] q_rn={q:.4f} → score={score:.6f}", "debug")
                if score > best_score:
                    best_score = score
                    best_params = candidate.copy()
            except Exception as e:
                if verbose:
                    printv(f"[decoy] Skipping q_rn={q:.4f}: {str(e)}", "debug")
                continue

        # store best q_rn
        self.q_rn = float(best_params["q_rn"])

        if verbose:
            printv(
                f"[decoy] Final best params: {best_params} (score: {best_score:.6f})",
                "info",
            )

        return best_params


# ---------------------------------------------------------------------------
# Spy Sampler (PU Spy Method)
# ---------------------------------------------------------------------------

class SpySampler(Sampler):
    """
    PU Spy method (Liu et al. style):
      - pick a random subset of positives as "spies" and inject them into U
      - train classifier on real positives (label=1) vs (U + spies) (label=0)
      - use score distribution of spies to set a threshold
      - select RN as U with score below the spy-based threshold
    """

    def __init__(
            self,
            spy_ratio: float = 0.15,
            spy_quantile: float = 0.10,
            rn_min: int = 50,
            num_round: int = 300,
            seed: int = 123,
            hide_pos_frac: float = 0.0,
    ):
        super().__init__("spy", seed=seed, hide_pos_frac=hide_pos_frac)
        self.spy_ratio = spy_ratio
        self.spy_quantile = spy_quantile
        self.rn_min = rn_min
        self.num_round = num_round

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray):
        np.random.seed(self.seed)
        random.seed(self.seed)

        # we keep all P as positives in the final dataset
        self.idx_pos_keep = idx_P.copy()

        if len(idx_P) < 2:
            raise RuntimeError("[spy] Need at least 2 positives for spy method.")

        # (1) draw spies from P
        n_spy = max(1, int(self.spy_ratio * len(idx_P)))
        n_spy = min(n_spy, len(idx_P) - 1)
        spy_local_idx = np.random.choice(len(idx_P), size=n_spy, replace=False)
        spy_idx = idx_P[spy_local_idx]
        real_P = np.setdiff1d(idx_P, spy_idx)

        printv(
            f"[spy] Using {len(spy_idx)} spies out of {len(idx_P)} positives "
            f"(spy_ratio={self.spy_ratio})",
            "info"
        )

        # (2) training data: real P vs (U + spies)
        neg_pool = np.concatenate([idx_U, spy_idx])
        X_train = np.vstack([X_flat[real_P], X_flat[neg_pool]])
        y_train = np.concatenate([
            np.ones(len(real_P), dtype=np.int32),
            np.zeros(len(neg_pool), dtype=np.int32),
        ])

        printv(
            f"[spy] Training XGBoost on realP({len(real_P)}) "
            f"vs (U+Spies)({len(neg_pool)})",
            "info"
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
        model = xgb.train(
            params=params,
            dtrain=dtrain,
            num_boost_round=self.num_round,
            verbose_eval=False,
        )

        # (3) scores for neg_pool
        scores = model.predict(xgb.DMatrix(X_flat[neg_pool]))

        # split spies vs true U
        is_spy = np.isin(neg_pool, spy_idx)
        spy_scores = scores[is_spy]
        u_scores = scores[~is_spy]
        u_idx = neg_pool[~is_spy]

        if len(spy_scores) == 0:
            printv(
                "[spy] No spy scores (unexpected). Falling back to quantile on U.",
                "warning"
            )
            spy_based_thr = (
                np.quantile(u_scores, self.spy_quantile)
                if len(u_scores) > 0
                else float("inf")
            )
        else:
            spy_based_thr = np.quantile(spy_scores, self.spy_quantile)

        printv(
            f"[spy] Spy-based score threshold (quantile={self.spy_quantile}): "
            f"{spy_based_thr:.5f}",
            "info"
        )

        rn_mask = u_scores < spy_based_thr
        idx_RN = u_idx[rn_mask]

        # minimum count / fallback
        if len(idx_RN) < self.rn_min:
            printv(
                f"[spy] Only {len(idx_RN)} RN found at spy threshold; "
                f"fallback to lowest scores to reach rn_min={self.rn_min}.",
                "warning"
            )
            k = max(self.rn_min, 1)
            k = min(k, len(u_idx))
            order = np.argsort(u_scores)
            idx_RN = u_idx[order[:k]]

        printv(
            f"[spy] Selected RN: {len(idx_RN)} "
            f"(spy_ratio={self.spy_ratio}, rn_min={self.rn_min})",
            "info"
        )

        self.idx_neg_keep = np.sort(idx_RN)


# ---------------------------------------------------------------------------
# Class Posterior Sampler (Elkan & Noto)
# ---------------------------------------------------------------------------

class ClassPosteriorSampler(Sampler):
    """
    Elkan & Noto / pulearn:
      - train PU estimator on P (1) and U (-1)
      - use posterior P(y=1|x); select U with small posterior as RN
    """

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
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.probability = probability
        self.hold_out_ratio = hold_out_ratio
        self.neg_threshold = neg_threshold

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray):
        self.idx_pos_keep = idx_P.copy()

        X_P = X_flat[idx_P]
        X_U = X_flat[idx_U]
        X = np.vstack([X_P, X_U])
        y = np.array([1] * len(idx_P) + [-1] * len(idx_U), dtype=np.int32)

        printv(
            f"[class_posterior] Training PU estimator on P({len(idx_P)}) "
            f"+ U({len(idx_U)})",
            "info"
        )

        svc = SVC(
            C=self.C,
            kernel=self.kernel,
            gamma=self.gamma,
            probability=self.probability,
        )

        pu_estimator = pulearn.WeightedElkanotoPuClassifier(
            estimator=svc,
            labeled=len(idx_P),
            unlabeled=len(idx_U),
            hold_out_ratio=self.hold_out_ratio,
        )

        pu_estimator.fit(X, y)

        # posterior P(y=1|x) for U
        p = pu_estimator.predict_proba(X_U)
        p = np.asarray(p)
        if p.ndim == 2 and p.shape[1] == 2:
            p_pos = p[:, 1]
        else:
            p_pos = p.ravel()

        rn_mask = p_pos < self.neg_threshold
        idx_RN = idx_U[rn_mask]

        printv(
            f"[class_posterior] Selected RN: {len(idx_RN)} "
            f"(threshold={self.neg_threshold})",
            "info"
        )

        if len(idx_RN) == 0:
            printv(
                "[class_posterior] No RN at threshold; fallback to lowest 5% of U.",
                "warning"
            )
            k_q = max(1, math.ceil(0.05 * len(idx_U)))
            order = np.argsort(p_pos)
            idx_RN = idx_U[order[:k_q]]

        self.idx_neg_keep = np.sort(idx_RN)


# ---------------------------------------------------------------------------
# Centroid / RO-style Sampler (distance to positive centroid)
# ---------------------------------------------------------------------------

class CentroidSampler(Sampler):
    """
    Rank-based outlier / centroid sampler:
      - compute centroid of positive examples in feature space
      - compute distance of each U to the centroid
      - treat farthest U as reliable negatives (RN)
    """

    def __init__(
            self,
            q_rn: float = 0.05,
            rn_min: int = 50,
            seed: int = 123,
            hide_pos_frac: float = 0.0,
    ):
        super().__init__("centroid", seed=seed, hide_pos_frac=hide_pos_frac)
        self.q_rn = q_rn
        self.rn_min = rn_min

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray):
        self.idx_pos_keep = idx_P.copy()

        X_P = X_flat[idx_P]
        X_U = X_flat[idx_U]

        printv(
            f"[centroid] Computing centroid from P({len(idx_P)}) and distances for U({len(idx_U)})",
            "info"
        )

        centroid = X_P.mean(axis=0)
        diff = X_U - centroid
        # squared Euclidean distances
        dist2 = np.einsum("ij,ij->i", diff, diff)

        k_q = math.ceil(self.q_rn * len(idx_U))
        k = max(k_q, self.rn_min, 1)
        k = min(k, len(idx_U))

        # farthest points = largest distance
        order = np.argsort(dist2)[::-1]
        rn_local = order[:k]
        idx_RN = idx_U[rn_local]

        thr = float(np.quantile(dist2, 1.0 - self.q_rn)) if len(dist2) > 0 else float("nan")
        printv(
            f"[centroid] Selected RN: {len(idx_RN)} "
            f"(q={self.q_rn}, rn_min={self.rn_min}, dist_thr≈{thr:.5f})",
            "info"
        )

        self.idx_neg_keep = np.sort(idx_RN)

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
            n_rounds: int = 1,
            early_stop_threshold: float = 0.01,
            percentage_dataset: float = 1.0,
            verbose: bool = False,
    ) -> Dict:
        """
        Optimise q_rn for CentroidSampler using a fixed grid of 10 values
        from 0.01 to 0.5, using FULL P and U. rn_min is fixed.
        """
        write_all = True

        if verbose:
            printv("[centroid] Starting optimize() over q_rn (fixed rn_min, full dataset)", "info")

        if len(idx_P) == 0 or len(idx_U) == 0:
            printv("[centroid] Not enough data for optimization.", "warning")
            return {}

        # FULL P and U
        subset_idx_P = idx_P
        subset_idx_U = idx_U

        X_P = X_flat[subset_idx_P]
        X_U = X_flat[subset_idx_U]
        centroid = X_P.mean(axis=0)
        diff = X_U - centroid
        dist2 = np.einsum("ij,ij->i", diff, diff)

        q_values = np.linspace(0.0, 0.9, 20)
        best_score = -float("inf")
        best_params = {"q_rn": self.q_rn, "rn_min": self.rn_min}

        for q in q_values:
            q = float(q)
            rn_min_param = self.rn_min

            k_q = math.ceil(q * len(subset_idx_U))
            k = max(k_q, rn_min_param, 1)
            k = min(k, len(subset_idx_U))

            order = np.argsort(dist2)[::-1]
            rn_local = order[:k]
            idx_RN = subset_idx_U[rn_local]

            self.idx_pos_keep = subset_idx_P.copy()
            self.idx_neg_keep = np.sort(idx_RN)

            candidate = {"q_rn": q, "rn_min": rn_min_param}

            if write_all:
                out_path = (
                        str(h5_out).split(".h5")[0]
                        + "_"
                        + "_".join([f"{k}:{v}" for k, v in candidate.items()])
                        + ".h5"
                )
                self.check_and_write(
                    h5_in=h5_in,
                    h5_out=Path(out_path),
                    idx_P=subset_idx_P,
                    X_h5=X_h5,
                    seqs=seqs,
                )

            try:
                score = metric_func(candidate)
                if verbose:
                    printv(f"[centroid] q_rn={q:.4f} → score={score:.6f}", "debug")
                if score > best_score:
                    best_score = score
                    best_params = candidate.copy()
            except Exception as e:
                if verbose:
                    printv(f"[centroid] Skipping q_rn={q:.4f}: {str(e)}", "debug")
                continue

        self.q_rn = float(best_params["q_rn"])
        self.rn_min = int(best_params["rn_min"])

        if verbose:
            printv(
                f"[centroid] Final best params: {best_params} (score: {best_score:.6f})",
                "info",
            )

        return best_params


# ---------------------------------------------------------------------------
# One-Class SVM Sampler
# ---------------------------------------------------------------------------

class OCSVMSampler(Sampler):
    """
    One-Class SVM sampler:
      - train a one-class SVM on positives P (treating them as "normal")
      - apply decision_function to U
      - lowest scores (most outlier-like) are selected as RN
    """

    def __init__(
            self,
            kernel: str = "rbf",
            nu: float = 0.1,
            gamma: float = 0.1,
            q_rn: float = 0.05,
            rn_min: int = 50,
            seed: int = 123,
            hide_pos_frac: float = 0.0,
    ):
        super().__init__("ocsvm", seed=seed, hide_pos_frac=hide_pos_frac)
        self.kernel = kernel
        self.nu = nu
        self.gamma = gamma
        self.q_rn = q_rn
        self.rn_min = rn_min

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray):
        self.idx_pos_keep = idx_P.copy()

        X_P = X_flat[idx_P]
        X_U = X_flat[idx_U]

        printv(
            f"[ocsvm] Training One-Class SVM on P({len(idx_P)}) and scoring U({len(idx_U)})",
            "info"
        )

        oc = OneClassSVM(
            kernel=self.kernel,
            nu=self.nu,
            gamma=self.gamma,
        )
        oc.fit(X_P)

        # decision_function: positive for inliers, negative for outliers
        scores = oc.decision_function(X_U).ravel()

        k_q = math.ceil(self.q_rn * len(idx_U))
        k = max(k_q, self.rn_min, 1)
        k = min(k, len(idx_U))

        # lowest scores = most outlier-like = RN
        order = np.argsort(scores)
        rn_local = order[:k]
        idx_RN = idx_U[rn_local]

        thr = float(np.quantile(scores, self.q_rn)) if len(scores) > 0 else float("nan")
        printv(
            f"[ocsvm] Selected RN: {len(idx_RN)} "
            f"(q={self.q_rn}, rn_min={self.rn_min}, score_thr≈{thr:.5f})",
            "info"
        )

        self.idx_neg_keep = np.sort(idx_RN)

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
            n_rounds: int = 1,
            early_stop_threshold: float = 0.01,
            percentage_dataset: float = 1.0,
            verbose: bool = False,
    ) -> Dict:
        """
        Optimise q_rn for OCSVMSampler using a fixed grid of 10 values
        from 0.01 to 0.5, using FULL P and U. rn_min is fixed.
        """
        write_all = True

        if verbose:
            printv("[ocsvm] Starting optimize() over q_rn (fixed rn_min, full dataset)", "info")

        if len(idx_P) == 0 or len(idx_U) == 0:
            printv("[ocsvm] Not enough data for optimization.", "warning")
            return {}

        # FULL P and U
        subset_idx_P = idx_P
        subset_idx_U = idx_U

        X_P = X_flat[subset_idx_P]
        X_U = X_flat[subset_idx_U]

        oc = OneClassSVM(
            kernel=self.kernel,
            nu=self.nu,
            gamma=self.gamma,
        )
        oc.fit(X_P)
        scores = oc.decision_function(X_U).ravel()

        q_values = np.linspace(0.0, 0.9, 20)
        best_score = -float("inf")
        best_params = {"q_rn": self.q_rn, "rn_min": self.rn_min}

        for q in q_values:
            q = float(q)
            rn_min_param = self.rn_min

            k_q = math.ceil(q * len(subset_idx_U))
            k = max(k_q, rn_min_param, 1)
            k = min(k, len(subset_idx_U))

            order = np.argsort(scores)
            rn_local = order[:k]
            idx_RN = subset_idx_U[rn_local]

            self.idx_pos_keep = subset_idx_P.copy()
            self.idx_neg_keep = np.sort(idx_RN)

            candidate = {"q_rn": q, "rn_min": rn_min_param}

            if write_all:
                out_path = (
                        str(h5_out).split(".h5")[0]
                        + "_"
                        + "_".join([f"{k}:{v}" for k, v in candidate.items()])
                        + ".h5"
                )
                self.check_and_write(
                    h5_in=h5_in,
                    h5_out=Path(out_path),
                    idx_P=subset_idx_P,
                    X_h5=X_h5,
                    seqs=seqs,
                )

            try:
                score = metric_func(candidate)
                if verbose:
                    printv(f"[ocsvm] q_rn={q:.4f} → score={score:.6f}", "debug")
                if score > best_score:
                    best_score = score
                    best_params = candidate.copy()
            except Exception as e:
                if verbose:
                    printv(f"[ocsvm] Skipping q_rn={q:.4f}: {str(e)}", "debug")
                continue

        self.q_rn = float(best_params["q_rn"])
        self.rn_min = int(best_params["rn_min"])

        if verbose:
            printv(
                f"[ocsvm] Final best params: {best_params} (score: {best_score:.6f})",
                "info",
            )

        return best_params


# ---------------------------------------------------------------------------
# Isolation Forest Sampler
# ---------------------------------------------------------------------------

class IsolationForestSampler(Sampler):
    """
    Isolation Forest sampler:
      - fit IsolationForest on positives P (treated as the "normal" region)
      - apply decision_function to U
      - lowest scores (most isolated / anomalous) are selected as RN
    """

    def __init__(
            self,
            n_estimators: int = 100,
            max_samples: int | float = "auto",
            q_rn: float = 0.05,
            rn_min: int = 50,
            seed: int = 123,
            hide_pos_frac: float = 0.0,
    ):
        super().__init__("iforest", seed=seed, hide_pos_frac=hide_pos_frac)
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.q_rn = q_rn
        self.rn_min = rn_min

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray):
        self.idx_pos_keep = idx_P.copy()

        X_P = X_flat[idx_P]
        X_U = X_flat[idx_U]

        printv(
            f"[iforest] Training IsolationForest on P({len(idx_P)}) and scoring U({len(idx_U)})",
            "info"
        )

        iso = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            contamination="auto",
            random_state=self.seed,
        )
        iso.fit(X_P)

        # decision_function: higher = more normal, lower = more abnormal
        scores = iso.decision_function(X_U).ravel()

        k_q = math.ceil(self.q_rn * len(idx_U))
        k = max(k_q, self.rn_min, 1)
        k = min(k, len(idx_U))

        # lowest scores = most isolated / anomalous = RN
        order = np.argsort(scores)
        rn_local = order[:k]
        idx_RN = idx_U[rn_local]

        thr = float(np.quantile(scores, self.q_rn)) if len(scores) > 0 else float("nan")
        printv(
            f"[iforest] Selected RN: {len(idx_RN)} "
            f"(q={self.q_rn}, rn_min={self.rn_min}, score_thr≈{thr:.5f})",
            "info"
        )

        self.idx_neg_keep = np.sort(idx_RN)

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
            n_rounds: int = 1,
            early_stop_threshold: float = 0.01,
            percentage_dataset: float = 1.0,
            verbose: bool = False,
    ) -> Dict:
        """
        Optimise q_rn for IsolationForestSampler using a fixed grid of 10 values
        from 0.01 to 0.5, using FULL P and U. rn_min is fixed.
        """
        write_all = True

        if verbose:
            printv("[iforest] Starting optimize() over q_rn (fixed rn_min, full dataset)", "info")

        if len(idx_P) == 0 or len(idx_U) == 0:
            printv("[iforest] Not enough data for optimization.", "warning")
            return {}

        # FULL P and U
        subset_idx_P = idx_P
        subset_idx_U = idx_U

        X_P = X_flat[subset_idx_P]
        X_U = X_flat[subset_idx_U]

        iso = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            contamination="auto",
            random_state=self.seed,
        )
        iso.fit(X_P)
        scores = iso.decision_function(X_U).ravel()

        q_values = np.linspace(0.0, 0.9, 20)
        best_score = -float("inf")
        best_params = {"q_rn": self.q_rn, "rn_min": self.rn_min}

        for q in q_values:
            q = float(q)
            rn_min_param = self.rn_min

            k_q = math.ceil(q * len(subset_idx_U))
            k = max(k_q, rn_min_param, 1)
            k = min(k, len(subset_idx_U))

            order = np.argsort(scores)
            rn_local = order[:k]
            idx_RN = subset_idx_U[rn_local]

            self.idx_pos_keep = subset_idx_P.copy()
            self.idx_neg_keep = np.sort(idx_RN)

            candidate = {"q_rn": q, "rn_min": rn_min_param}

            if write_all:
                out_path = (
                        str(h5_out).split(".h5")[0]
                        + "_"
                        + "_".join([f"{k}:{v}" for k, v in candidate.items()])
                        + ".h5"
                )
                self.check_and_write(
                    h5_in=h5_in,
                    h5_out=Path(out_path),
                    idx_P=subset_idx_P,
                    X_h5=X_h5,
                    seqs=seqs,
                )

            try:
                score = metric_func(candidate)
                if verbose:
                    printv(f"[iforest] q_rn={q:.4f} → score={score:.6f}", "debug")
                if score > best_score:
                    best_score = score
                    best_params = candidate.copy()
            except Exception as e:
                if verbose:
                    printv(f"[iforest] Skipping q_rn={q:.4f}: {str(e)}", "debug")
                continue

        self.q_rn = float(best_params["q_rn"])
        self.rn_min = int(best_params["rn_min"])

        if verbose:
            printv(
                f"[iforest] Final best params: {best_params} (score: {best_score:.6f})",
                "info",
            )

        return best_params


# ---------------------------------------------------------------------------
# Self-Training PU Sampler
# ---------------------------------------------------------------------------

class SelfTrainingSampler(Sampler):
    """
    Iterative self-training PU sampler:
      - start with a small random RN set from U
      - iterate:
          * train classifier on P (1) vs RN (0)
          * score all U
          * update RN as U with low predicted P(y=1|x)
      - stop when RN set stabilizes or max_iter reached
    """

    def __init__(
            self,
            init_rn_frac: float = 0.05,
            neg_threshold: float = 0.1,
            rn_min: int = 50,
            max_iter: int = 5,
            num_round: int = 200,
            seed: int = 123,
            hide_pos_frac: float = 0.0,
    ):
        super().__init__("self_training", seed=seed, hide_pos_frac=hide_pos_frac)
        self.init_rn_frac = init_rn_frac
        self.neg_threshold = neg_threshold
        self.rn_min = rn_min
        self.max_iter = max_iter
        self.num_round = num_round

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray):
        np.random.seed(self.seed)
        random.seed(self.seed)

        self.idx_pos_keep = idx_P.copy()

        if len(idx_U) == 0:
            raise RuntimeError("[self_training] No unlabeled samples.")

        # (1) initial RN = small random subset of U
        n_init = max(1, int(self.init_rn_frac * len(idx_U)))
        n_init = min(n_init, len(idx_U))
        init_idx = np.random.choice(idx_U, size=n_init, replace=False)
        rn_current = np.sort(init_idx)

        printv(
            f"[self_training] Initial RN from U: {len(rn_current)} "
            f"(init_rn_frac={self.init_rn_frac})",
            "info"
        )

        X_P = X_flat[idx_P]
        X_U = X_flat[idx_U]

        for it in range(self.max_iter):
            printv(
                f"[self_training] Iteration {it + 1}/{self.max_iter} with RN={len(rn_current)}",
                "info"
            )

            # train on P (1) vs current RN (0)
            idx_train = np.concatenate([idx_P, rn_current])
            y_train = np.concatenate([
                np.ones(len(idx_P), dtype=np.int32),
                np.zeros(len(rn_current), dtype=np.int32),
            ])
            X_train = X_flat[idx_train]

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
            model = xgb.train(
                params=params,
                dtrain=dtrain,
                num_boost_round=self.num_round,
                verbose_eval=False,
            )

            # score all U
            scores = model.predict(xgb.DMatrix(X_U))

            # low predicted P(y=1|x) → candidate RN
            cand_mask = scores < self.neg_threshold
            cand_idx = idx_U[cand_mask]

            if len(cand_idx) < self.rn_min:
                printv(
                    f"[self_training] Only {len(cand_idx)} RN below threshold; "
                    f"falling back to lowest scores to reach rn_min={self.rn_min}.",
                    "warning"
                )
                k = max(self.rn_min, 1)
                k = min(k, len(idx_U))
                order = np.argsort(scores)
                cand_idx = idx_U[order[:k]]

            rn_new = np.sort(cand_idx)

            # check convergence
            if rn_new.shape == rn_current.shape and np.array_equal(rn_new, rn_current):
                printv(
                    f"[self_training] RN set converged after {it + 1} iterations "
                    f"with size={len(rn_new)}.",
                    "info"
                )
                rn_current = rn_new
                break

            printv(
                f"[self_training] Updated RN size: old={len(rn_current)}, new={len(rn_new)}",
                "info"
            )
            rn_current = rn_new

        printv(
            f"[self_training] Final RN size: {len(rn_current)} "
            f"(neg_threshold={self.neg_threshold}, rn_min={self.rn_min})",
            "info"
        )

        self.idx_neg_keep = rn_current


# ---------------------------------------------------------------------------
# nnPU helpers (MLP, predict_proba, Elkan–Noto pi, training)
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    """Simple MLP classifier for flattened FCGR."""

    def __init__(self, input_dim: int, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, 1)  # logits
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)  # (B,)


def nnpu_predict_proba(
        model: nn.Module,
        X: np.ndarray,
        device: str = "cpu",
        batch_size: int = 4096,
) -> np.ndarray:
    """
    Predict P(y=1|x) for X using sigmoid(model(x)).
    X: numpy array (N, D)
    """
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
    """
    Estimate class prior pi using Elkan–Noto method.

    Train a classifier to distinguish:
      s = 1  for labeled positives (P)
      s = 0  for unlabeled samples (U)

    Then:
      c  = E_P[ P(s=1 | x) ]
      mu = E_U[ P(s=1 | x) ]
      pi = mu / c
    """
    nP, D = X_P.shape
    nU = X_U.shape[0]

    printv(
        f"[nnpu] Estimating class prior pi (Elkan–Noto): P={nP}, U={nU}",
        "info"
    )

    model = MLP(input_dim=D, hidden_dim=hidden_dim).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss()

    X_P_t = torch.from_numpy(X_P).float().to(device)
    X_U_t = torch.from_numpy(X_U).float().to(device)

    steps_per_epoch = max(nP, nU) // batch_size + 1
    half_bs = max(batch_size // 2, 1)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for _ in range(steps_per_epoch):
            idx_p = torch.randint(0, nP, (half_bs,), device=device)
            idx_u = torch.randint(0, nU, (half_bs,), device=device)

            x_p = X_P_t[idx_p]
            x_u = X_U_t[idx_u]

            x = torch.cat([x_p, x_u], dim=0)
            y = torch.cat(
                [
                    torch.ones(half_bs, device=device),
                    torch.zeros(half_bs, device=device),
                ],
                dim=0,
            )

            opt.zero_grad()
            logits = model(x)
            loss = bce(logits, y)
            loss.backward()
            opt.step()

            running_loss += loss.item()

        avg_loss = running_loss / max(steps_per_epoch, 1)
        printv(
            f"[nnpu] [Elkan–Noto Epoch {epoch:03d}] loss={avg_loss:.4f}",
            "debug",
        )

    printv("[nnpu] Computing probabilities for Elkan–Noto π estimation...", "debug")
    prob_P = nnpu_predict_proba(model, X_P, device=device, batch_size=batch_size)
    prob_U = nnpu_predict_proba(model, X_U, device=device, batch_size=batch_size)

    c_hat = float(prob_P.mean())  # E_P[P(s=1|x)]
    mu_hat = float(prob_U.mean())  # E_U[P(s=1|x)]

    eps = 1e-8
    pi_hat = mu_hat / max(c_hat, eps)
    pi_hat = float(np.clip(pi_hat, 1e-6, 1.0 - 1e-6))

    printv(
        f"[nnpu] Elkan–Noto estimates: c≈{c_hat:.6f}, mu≈{mu_hat:.6f}, pi≈{pi_hat:.6f}",
        "info",
    )

    return pi_hat


def train_nnpu(
        X_P: np.ndarray,
        X_U: np.ndarray,
        pi: float,
        epochs: int = 30,
        batch_size: int = 256,
        lr: float = 1e-3,
        hidden_dim: int = 512,
        device: str = "cpu",
        print_every: int = 1,
) -> nn.Module:
    """
    nnPU training as in the CLI script, adapted for library use.
    X_P: (nP, D), positives
    X_U: (nU, D), unlabeled
    pi: positive class prior
    """
    nP, D = X_P.shape
    nU = X_U.shape[0]

    model = MLP(input_dim=D, hidden_dim=hidden_dim).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    X_P_t = torch.from_numpy(X_P).float().to(device)
    X_U_t = torch.from_numpy(X_U).float().to(device)

    steps_per_epoch = max(nP, nU) // batch_size + 1

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for _ in range(steps_per_epoch):
            idx_p = torch.randint(0, nP, (batch_size,), device=device)
            idx_u = torch.randint(0, nU, (batch_size,), device=device)

            x_p = X_P_t[idx_p]
            x_u = X_U_t[idx_u]

            opt.zero_grad()

            logits_p = model(x_p)  # (B,)
            logits_u = model(x_u)  # (B,)

            # labels
            y_p1 = torch.ones_like(logits_p)
            y_p0 = torch.zeros_like(logits_p)
            y_u0 = torch.zeros_like(logits_u)

            # positive risk
            loss_pos = pi * bce(logits_p, y_p1).mean()

            # unbiased negative risk estimate
            loss_u = bce(logits_u, y_u0).mean()
            loss_p_as_neg = bce(logits_p, y_p0).mean()
            loss_neg = loss_u - pi * loss_p_as_neg

            # nnPU clamp: if negative risk < 0, ignore it
            if loss_neg.item() < 0:
                loss = loss_pos
            else:
                loss = loss_pos + loss_neg

            loss.backward()
            opt.step()

            running_loss += loss.item()

        if (epoch % print_every) == 0:
            avg_loss = running_loss / max(steps_per_epoch, 1)
            printv(
                f"[nnpu] [Epoch {epoch:03d}] nnPU loss={avg_loss:.4f}",
                "info",
            )

    return model


# ---------------------------------------------------------------------------
# nnPU Sampler (PyTorch MLP + Elkan–Noto + nnPU risk)
# ---------------------------------------------------------------------------

class NNPUSampler(Sampler):
    """
    nnPU sampler:

      - optionally estimate class prior pi via Elkan–Noto
      - train an MLP-based nnPU classifier on P vs U
      - score U with P(y=1|x)
      - select reliable negatives (RN) as lowest-scoring quantile of U
    """

    def __init__(
            self,
            hidden_dim: int = 512,
            lr: float = 1e-3,
            epochs: int = 30,
            batch_size: int = 256,
            pi: float | None = None,
            pi_est_epochs: int = 10,
            pi_est_batch_size: int = 256,
            q_rn: float = 0.05,
            rn_min: int = 50,
            device: str | None = None,
            seed: int = 123,
            hide_pos_frac: float = 0.0,
    ):
        super().__init__("nnpu", seed=seed, hide_pos_frac=hide_pos_frac)
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size

        self.pi = pi
        self.pi_est_epochs = pi_est_epochs
        self.pi_est_batch_size = pi_est_batch_size

        self.q_rn = q_rn
        self.rn_min = rn_min

        self.device = device  # if None, auto-select in sample()

    def _get_device(self) -> str:
        if self.device is not None:
            return self.device
        return "cuda" if torch.cuda.is_available() else "cpu"

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray):
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        self.idx_pos_keep = idx_P.copy()

        if len(idx_P) == 0:
            raise RuntimeError("[nnpu] No positives P.")
        if len(idx_U) == 0:
            raise RuntimeError("[nnpu] No unlabeled U.")

        X_P = X_flat[idx_P]
        X_U = X_flat[idx_U]

        device = self._get_device()
        printv(
            f"[nnpu] Using device '{device}' with P={len(idx_P)} U={len(idx_U)}",
            "info",
        )

        # ----- Class prior pi -----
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
            printv(f"[nnpu] pi not provided; using Elkan–Noto estimate pi≈{pi:.6f}", "info")
        else:
            pi = float(self.pi)
            printv(f"[nnpu] Using provided pi={pi:.6f}", "info")

        if not (0.0 < pi <= 1.0):
            raise ValueError(f"[nnpu] pi must be in (0,1], got {pi}")

        # ----- Train nnPU classifier -----
        printv(
            f"[nnpu] Training nnPU classifier (epochs={self.epochs}, "
            f"batch_size={self.batch_size}, lr={self.lr}, hidden_dim={self.hidden_dim})",
            "info",
        )

        device = self._get_device()
        model = train_nnpu(
            X_P=X_P,
            X_U=X_U,
            pi=pi,
            epochs=self.epochs,
            batch_size=self.batch_size,
            lr=self.lr,
            hidden_dim=self.hidden_dim,
            device=device,
            print_every=1,
        )

        # ----- Score unlabeled U -----
        printv(f"[nnpu] Scoring unlabeled U={len(idx_U)}", "info")
        sU = nnpu_predict_proba(model, X_U, device=device)  # higher = more positive-like

        k_q = math.ceil(self.q_rn * len(idx_U))
        k = max(k_q, self.rn_min, 1)
        k = min(k, len(idx_U))

        order = np.argsort(sU)  # ascending → most negative-like first
        rn_local = order[:k]
        idx_RN = idx_U[rn_local]

        thr_approx = float(np.quantile(sU, self.q_rn)) if len(sU) > 0 else float("nan")
        printv(
            f"[nnpu] Selected RN={len(idx_RN)} "
            f"(q={self.q_rn}, rn_min={self.rn_min}, prob_thr≈{thr_approx:.5f})",
            "info",
        )

        self.idx_neg_keep = np.sort(idx_RN)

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
            n_rounds: int = 1,
            early_stop_threshold: float = 0.01,
            percentage_dataset: float = 1.0,
            verbose: bool = False,
    ) -> Dict:
        """
        Optimise q_rn for NNPUSampler by training a single nnPU
        model on FULL P and U and reusing its scores on U for all
        q_rn values (10 fixed values from 0.01 to 0.5). rn_min is fixed.
        """
        write_all = True

        if verbose:
            printv("[nnpu] Starting optimize() over q_rn (fixed rn_min, full dataset)", "info")

        if len(idx_P) == 0 or len(idx_U) == 0:
            printv("[nnpu] Not enough data for optimization.", "warning")
            return {}

        # FULL P and U
        subset_idx_P = idx_P
        subset_idx_U = idx_U

        X_P = X_flat[subset_idx_P]
        X_U = X_flat[subset_idx_U]

        device = self._get_device()
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        # class prior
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

        if not (0.0 < pi <= 1.0):
            raise ValueError(f"[nnpu] pi must be in (0,1], got {pi}")

        # train single nnPU model on FULL subset
        model = train_nnpu(
            X_P=X_P,
            X_U=X_U,
            pi=pi,
            epochs=self.epochs,
            batch_size=self.batch_size,
            lr=self.lr,
            hidden_dim=self.hidden_dim,
            device=device,
            print_every=1 if verbose else max(self.epochs + 1, 1),
        )

        # compute probabilities once
        sU = nnpu_predict_proba(model, X_U, device=device)

        q_values = np.linspace(0.0, 0.9, 20)
        best_score = -float("inf")
        best_params = {"q_rn": self.q_rn, "rn_min": self.rn_min}

        for q in q_values:
            q = float(q)
            rn_min_param = self.rn_min

            k_q = math.ceil(q * len(subset_idx_U))
            k = max(k_q, rn_min_param, 1)
            k = min(k, len(subset_idx_U))

            order = np.argsort(sU)
            rn_local = order[:k]
            idx_RN = subset_idx_U[rn_local]

            self.idx_pos_keep = subset_idx_P.copy()
            self.idx_neg_keep = np.sort(idx_RN)

            candidate = {"q_rn": q, "rn_min": rn_min_param}

            if write_all:
                out_path = (
                        str(h5_out).split(".h5")[0]
                        + "_"
                        + "_".join([f"{k}:{v}" for k, v in candidate.items()])
                        + ".h5"
                )
                self.check_and_write(
                    h5_in=h5_in,
                    h5_out=Path(out_path),
                    idx_P=subset_idx_P,
                    X_h5=X_h5,
                    seqs=seqs,
                )

            try:
                score = metric_func(candidate)
                if verbose:
                    printv(f"[nnpu] q_rn={q:.4f} → score={score:.6f}", "debug")
                if score > best_score:
                    best_score = score
                    best_params = candidate.copy()
            except Exception as e:
                if verbose:
                    printv(f"[nnpu] Skipping q_rn={q:.4f}: {str(e)}", "debug")
                continue

        self.q_rn = float(best_params["q_rn"])
        self.rn_min = int(best_params["rn_min"])

        if verbose:
            printv(
                f"[nnpu] Final best params: {best_params} (score: {best_score:.6f})",
                "info",
            )

        return best_params


# ---------------------------------------------------------------------------
# Registry & helper
# ---------------------------------------------------------------------------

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
    """
    Takes e.g. "all" or "random,decoy" and returns a list of
    (name, sampler_instance), based on sampling_cfg from the config.

    New config key:
      sampling.hide_pos_frac : float in [0,1)
        fraction of true positives to hide into the unlabeled pool U
        for all samplers.
    """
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
        names = strategy_names.translate(
            {ord(c): None for c in string.whitespace}
        ).lower().split(",")

    strategies: List[Tuple[str, Sampler]] = []
    for strategy_name in names:
        if strategy_name not in SAMPLING_STRATEGIES:
            raise ValueError(f"Unknown sampling strategy: {strategy_name}")
        printv(f"Sampling strategy: {strategy_name}", "info")

        if strategy_name == "random":
            sampler = RandomSampler(
                ratio_labeled=prm_random.get("ratio_labeled", 0.0),
                ratio_unlabeled=prm_random.get("ratio_unlabeled", 1.0),
                seed=default_seed,
                hide_pos_frac=hide_pos_frac,
            )
        elif strategy_name == "decoy":
            sampler = DecoySampler(
                q_rn=prm_decoy.get("q_rn", 0.05),
                rn_min=prm_decoy.get("rn_min", 50),
                num_round=prm_decoy.get("num_round", 300),
                seed=prm_decoy.get("seed", default_seed),
                hide_pos_frac=hide_pos_frac,
            )
        elif strategy_name == "spy":
            sampler = SpySampler(
                spy_ratio=prm_spy.get("spy_ratio", 0.15),
                spy_quantile=prm_spy.get("spy_quantile", 0.10),
                rn_min=prm_spy.get("rn_min", 50),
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
                q_rn=prm_centroid.get("q_rn", 0.05),
                rn_min=prm_centroid.get("rn_min", 50),
                seed=default_seed,
                hide_pos_frac=hide_pos_frac,
            )
        elif strategy_name == "ocsvm":
            sampler = OCSVMSampler(
                kernel=prm_ocsvm.get("kernel", "rbf"),
                nu=prm_ocsvm.get("nu", 0.1),
                gamma=prm_ocsvm.get("gamma", 0.1),
                q_rn=prm_ocsvm.get("q_rn", 0.05),
                rn_min=prm_ocsvm.get("rn_min", 50),
                seed=default_seed,
                hide_pos_frac=hide_pos_frac,
            )
        elif strategy_name == "iforest":
            sampler = IsolationForestSampler(
                n_estimators=prm_iforest.get("n_estimators", 100),
                max_samples=prm_iforest.get("max_samples", "auto"),
                q_rn=prm_iforest.get("q_rn", 0.05),
                rn_min=prm_iforest.get("rn_min", 50),
                seed=default_seed,
                hide_pos_frac=hide_pos_frac,
            )
        elif strategy_name == "self_training":
            sampler = SelfTrainingSampler(
                init_rn_frac=prm_self.get("init_rn_frac", 0.05),
                neg_threshold=prm_self.get("neg_threshold", 0.1),
                rn_min=prm_self.get("rn_min", 50),
                max_iter=prm_self.get("max_iter", 5),
                num_round=prm_self.get("num_round", 200),
                seed=default_seed,
                hide_pos_frac=hide_pos_frac,
            )
        elif strategy_name == "nnpu":
            prm = prm_nnpu
            sampler = NNPUSampler(
                hidden_dim=prm.get("hidden_dim", 512),
                lr=prm.get("lr", 1e-3),
                epochs=prm.get("epochs", 30),
                batch_size=prm.get("batch_size", 256),
                pi=prm.get("pi", None),
                pi_est_epochs=prm.get("pi_est_epochs", 10),
                pi_est_batch_size=prm.get("pi_est_batch_size", 256),
                q_rn=prm.get("q_rn", 0.05),
                rn_min=prm.get("rn_min", 50),
                device=prm.get("device", None),
                seed=prm.get("seed", default_seed),
                hide_pos_frac=hide_pos_frac,
            )
        else:
            # fallback if you add more strategies later without a config block
            sampler_cls = SAMPLING_STRATEGIES[strategy_name]
            sampler = sampler_cls(seed=default_seed, hide_pos_frac=hide_pos_frac)

        strategies.append((strategy_name, sampler))

    return strategies
