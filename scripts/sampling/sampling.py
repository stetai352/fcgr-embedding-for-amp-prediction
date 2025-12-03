from typing import List, Dict, Tuple
import math
from pathlib import Path
import random
import string

import h5py
import numpy as np
import xgboost as xgb
import pulearn
from sklearn.svm import SVC, OneClassSVM
from sklearn.ensemble import IsolationForest

from helpers.helpers import printv


# ---------------------------------------------------------------------------
# Base class for samplers
# ---------------------------------------------------------------------------

class Sampler:
    """
    Base class for sampling strategies.

    Workflow per file:
      - read HDF5 (X, y, seqs)
      - determine indices of positives (P: y==1) and unlabeled (U: y==0)
      - flatten X (for ML methods)
      - sample(...) runs strategy-specific selection
      - write a new HDF5 with same structure (X, y, seqs, orig_idx)
    """

    def __init__(self, name: str, seed: int = 123):
        self.name = name
        self.seed = seed

        # set by sample(...)
        self.idx_pos_keep: np.ndarray = np.array([], dtype=np.int64)
        self.idx_neg_keep: np.ndarray = np.array([], dtype=np.int64)

    def run_on_file(self, h5_in: Path, h5_out: Path):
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
            y = hf_in["y"][:]
            seqs_raw = hf_in["seqs"][:]

            # bytes -> strings
            seqs = [
                s.decode("utf-8") if isinstance(s, (bytes, bytearray)) else str(s)
                for s in seqs_raw
            ]

            N, res, res2 = X_h5.shape
            assert res == res2, "X is not square (res,res)"

            idx_P = np.where(y == 1)[0]
            idx_U = np.where(y == 0)[0]

            if len(idx_P) == 0:
                raise RuntimeError(f"[{self.name}] No positives (y==1) in {h5_in}.")
            if len(idx_U) == 0:
                raise RuntimeError(f"[{self.name}] No unlabeled (y==0) in {h5_in}.")

            printv(f"[{self.name}] N = {N}, res = {res}", "debug")
            printv(f"[{self.name}] P: {len(idx_P)}   U: {len(idx_U)}", "info")

            printv(f"[{self.name}] Flattening FCGR matrices...", "debug")
            X_flat = X_h5[:].reshape(N, res * res).astype(np.float32)

            # strategy-specific selection
            self.sample(X_flat, idx_P, idx_U)

            if self.idx_pos_keep.size == 0:
                printv(
                    f"[{self.name}] WARNING: no positives selected; defaulting to all P.",
                    "warning"
                )
                self.idx_pos_keep = idx_P.copy()
            if self.idx_neg_keep.size == 0:
                raise RuntimeError(
                    f"[{self.name}] No negatives selected in {h5_in}; "
                    f"check parameters."
                )

            idx_keep = np.concatenate([self.idx_pos_keep, self.idx_neg_keep])
            y_keep = np.concatenate([
                np.ones(len(self.idx_pos_keep), dtype=np.int8),
                np.zeros(len(self.idx_neg_keep), dtype=np.int8),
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
    Simple baseline:
      - keep all positives P
      - draw a random subset of U as negatives
    """

    def __init__(
        self,
        ratio_labeled: float = 0.0,
        ratio_unlabeled: float = 1.0,
        seed: int = 123,
    ):
        super().__init__("random", seed=seed)
        self.ratio_labeled = ratio_labeled or 0.0
        self.ratio_unlabeled = ratio_unlabeled or 1.0

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray):
        self.idx_pos_keep = idx_P.copy()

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
                self.idx_neg_keep = idx_U.copy()
                return
        else:
            if self.ratio_unlabeled > 1.0:
                printv("[random] ratio_unlabeled > 1. Clamping to 1.", "warning")
                self.ratio_unlabeled = 1.0
            number_neg = int(self.ratio_unlabeled * len(idx_U))
            printv(
                f"[random] ratio_unlabeled={self.ratio_unlabeled} → target RN={number_neg}",
                "info"
            )

        number_neg = max(1, min(number_neg, len(idx_U)))
        chosen = np.random.choice(idx_U, size=number_neg, replace=False)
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
    ):
        super().__init__("decoy", seed=seed)
        self.q_rn = q_rn
        self.rn_min = rn_min
        self.num_round = num_round

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray):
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
    ):
        super().__init__("spy", seed=seed)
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
    ):
        super().__init__("class_posterior", seed=seed)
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
# Sequential Sampler (deterministic baseline)
# ---------------------------------------------------------------------------

class SequentialSampler(Sampler):
    """
    Deterministic baseline:
      - keep all positives P
      - select unlabeled indices in a deterministic sequential way:
          * optional stride 'step' through U (default 1)
          * optional 'max_negatives' cap
    This does NOT use X_flat and is mainly for debugging / ablation.
    """

    def __init__(
        self,
        max_negatives: int | None = None,
        step: int = 1,
        seed: int = 123,
    ):
        super().__init__("sequential", seed=seed)
        self.max_negatives = max_negatives
        self.step = max(1, int(step))

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray):
        self.idx_pos_keep = idx_P.copy()

        # select U in index order with given stride
        if self.max_negatives is None or self.max_negatives <= 0:
            chosen = idx_U[::self.step]
            printv(
                f"[sequential] Selecting U sequentially with step={self.step}, "
                f"count={len(chosen)}",
                "info"
            )
        else:
            chosen = idx_U[::self.step][: self.max_negatives]
            printv(
                f"[sequential] Selecting up to max_negatives={self.max_negatives} "
                f"with step={self.step}, actual count={len(chosen)}",
                "info"
            )

        if chosen.size == 0:
            printv(
                "[sequential] No unlabeled selected; using last unlabeled as a fallback.",
                "warning"
            )
            chosen = np.array([idx_U[-1]], dtype=np.int64)

        self.idx_neg_keep = np.sort(chosen)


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
    ):
        super().__init__("centroid", seed=seed)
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
    ):
        super().__init__("ocsvm", seed=seed)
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
    ):
        super().__init__("iforest", seed=seed)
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
    ):
        super().__init__("self_training", seed=seed)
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
                f"[self_training] Iteration {it+1}/{self.max_iter} with RN={len(rn_current)}",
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
                    f"[self_training] RN set converged after {it+1} iterations "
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
# Registry & helper
# ---------------------------------------------------------------------------

SAMPLING_STRATEGIES = {
    "random": RandomSampler,
    "decoy": DecoySampler,
    "spy": SpySampler,
    "class_posterior": ClassPosteriorSampler,
    "sequential": SequentialSampler,
    "centroid": CentroidSampler,
    "ocsvm": OCSVMSampler,
    "iforest": IsolationForestSampler,
    "self_training": SelfTrainingSampler,
}


def get_samplers(strategy_names: str, sampling_cfg: Dict) -> List[Tuple[str, Sampler]]:
    """
    Takes e.g. "all" or "random,decoy" and returns a list of
    (name, sampler_instance), based on sampling_cfg from the config.
    """
    printv("Requested sampling strategies: " + str(strategy_names), "info")

    default_seed = sampling_cfg.get("seed", 123)
    prm_random = sampling_cfg.get("paramRandom", {}) or {}
    prm_spy = sampling_cfg.get("paramSpy", {}) or {}
    prm_cp = sampling_cfg.get("paramClassPosterior", {}) or {}
    prm_seq = sampling_cfg.get("paramSequential", {}) or {}
    prm_centroid = sampling_cfg.get("paramCentroid", {}) or {}
    prm_ocsvm = sampling_cfg.get("paramOCSVM", {}) or {}
    prm_iforest = sampling_cfg.get("paramIsolationForest", {}) or {}
    prm_self = sampling_cfg.get("paramSelfTraining", {}) or {}

    if strategy_names == "all":
        names = list(SAMPLING_STRATEGIES.keys())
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
            )
        elif strategy_name == "decoy":
            sampler = DecoySampler(
                q_rn=prm_spy.get("q_rn", 0.05),
                rn_min=prm_spy.get("rn_min", 50),
                num_round=prm_spy.get("num_round", 300),
                seed=prm_spy.get("seed", default_seed),
            )
        elif strategy_name == "spy":
            sampler = SpySampler(
                spy_ratio=prm_spy.get("spy_ratio", 0.15),
                spy_quantile=prm_spy.get("spy_quantile", 0.10),
                rn_min=prm_spy.get("rn_min", 50),
                num_round=prm_spy.get("num_round", 300),
                seed=prm_spy.get("seed", default_seed),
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
            )
        elif strategy_name == "sequential":
            sampler = SequentialSampler(
                max_negatives=prm_seq.get("max_negatives", None),
                step=prm_seq.get("step", 1),
                seed=default_seed,
            )
        elif strategy_name == "centroid":
            sampler = CentroidSampler(
                q_rn=prm_centroid.get("q_rn", 0.05),
                rn_min=prm_centroid.get("rn_min", 50),
                seed=default_seed,
            )
        elif strategy_name == "ocsvm":
            sampler = OCSVMSampler(
                kernel=prm_ocsvm.get("kernel", "rbf"),
                nu=prm_ocsvm.get("nu", 0.1),
                gamma=prm_ocsvm.get("gamma", 0.1),
                q_rn=prm_ocsvm.get("q_rn", 0.05),
                rn_min=prm_ocsvm.get("rn_min", 50),
                seed=default_seed,
            )
        elif strategy_name == "iforest":
            sampler = IsolationForestSampler(
                n_estimators=prm_iforest.get("n_estimators", 100),
                max_samples=prm_iforest.get("max_samples", "auto"),
                q_rn=prm_iforest.get("q_rn", 0.05),
                rn_min=prm_iforest.get("rn_min", 50),
                seed=default_seed,
            )
        elif strategy_name == "self_training":
            sampler = SelfTrainingSampler(
                init_rn_frac=prm_self.get("init_rn_frac", 0.05),
                neg_threshold=prm_self.get("neg_threshold", 0.1),
                rn_min=prm_self.get("rn_min", 50),
                max_iter=prm_self.get("max_iter", 5),
                num_round=prm_self.get("num_round", 200),
                seed=default_seed,
            )
        else:
            # fallback if you add more strategies later without a config block
            sampler_cls = SAMPLING_STRATEGIES[strategy_name]
            sampler = sampler_cls(seed=default_seed)

        strategies.append((strategy_name, sampler))

    return strategies
