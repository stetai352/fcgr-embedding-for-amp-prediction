# sampling/sampling.py

from typing import List, Dict, Tuple
import math
from pathlib import Path
import random
import string

import h5py
import numpy as np
import xgboost as xgb
import pulearn
from sklearn.svm import SVC

from helpers.helpers import printv  # du hast printv schon zentral


# ---------------------------------------------------------------------------
# Basisklasse für Sampler
# ---------------------------------------------------------------------------

class Sampler:
    """
    Basisklasse für Sampling-Strategien.

    Workflow pro Datei:
      - H5 einlesen (X, y, seqs)
      - P- und U-Indizes bestimmen (y==1 bzw. y==0)
      - X flatten (für ML-Methoden)
      - sample(...) ruft Strategie-spezifische Auswahl auf
      - neues H5 mit gleicher Struktur schreiben (X, y, seqs, orig_idx)
    """

    def __init__(self, name: str, seed: int = 123):
        self.name = name
        self.seed = seed

        # werden von sample(...) gesetzt
        self.idx_pos_keep: np.ndarray = np.array([], dtype=np.int64)
        self.idx_neg_keep: np.ndarray = np.array([], dtype=np.int64)

    def run_on_file(self, h5_in: Path, h5_out: Path):
        """
        Komplett-Pipeline für genau eine Eingabe-HDF5-Datei.
        h5_in  : Pfad zur Eingabedatei
        h5_out : Pfad zur Ausgabe-HDF5-Datei
        """
        random.seed(self.seed)
        np.random.seed(self.seed)

        printv(f"[{self.name}] Input HDF5: {h5_in}", "info")

        with h5py.File(h5_in, "r") as hf_in:
            # X: (N, res, res), y: (N,), seqs: (N,)
            X_h5 = hf_in["X"]
            y = hf_in["y"][:]
            seqs_raw = hf_in["seqs"][:]

            # Bytes -> Strings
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

            # Strategie-spezifische Auswahl
            self.sample(X_flat, idx_P, idx_U)

            if self.idx_pos_keep.size == 0:
                printv(f"[{self.name}] WARNING: no positives selected; defaulting to all P.", "warning")
                self.idx_pos_keep = idx_P.copy()
            if self.idx_neg_keep.size == 0:
                raise RuntimeError(f"[{self.name}] No negatives selected in {h5_in}; check parameters.")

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

            # HDF5 schreiben
            self._write_h5(h5_out, X_new, y_new, seqs_new, idx_keep_sorted)

    def sample(self, X_flat: np.ndarray, idx_P: np.ndarray, idx_U: np.ndarray):
        """
        Muss von Unterklassen überschrieben werden.
        Setzt self.idx_pos_keep und self.idx_neg_keep.
        """
        raise NotImplementedError

    def _write_h5(self, out_path: Path, X_new: np.ndarray, y_new: np.ndarray,
                  seqs_new: List[str], idx_keep_sorted: np.ndarray):
        """
        HDF5 mit Struktur:
          - X: (M,res,res)
          - y: (M,)
          - seqs: (M,)
          - orig_idx: (M,) ursprüngliche Indizes in der Eingabedatei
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
      - alle P bleiben positiv
      - zufällige Teilmenge von U wird als negative genommen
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
    PU-Decoy-Methode:
      - trainiere XGBoost auf P (Label=1) vs zufällige U-Decoys (Label=0)
      - score alle U
      - wähle "reliable negatives" als niedrigste Scores (unteres Quantil)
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

        # (1) P vs zufällige U-Decoys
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

        # (2) alle U scoren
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
# Class Posterior Sampler (Elkan & Noto)
# ---------------------------------------------------------------------------

class ClassPosteriorSampler(Sampler):
    """
    Elkan & Noto / pulearn:
      - trainiere PU-Estimator auf P (1) und U (-1)
      - nutze P(y=1|x), wähle U mit kleiner Posterior-Prob als RN.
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
            f"[class_posterior] Training PU estimator on P({len(idx_P)}) + U({len(idx_U)})",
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

        # Posterior P(y=1|x) für U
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
# Registry & Helper
# ---------------------------------------------------------------------------

SAMPLING_STRATEGIES = {
    "random": RandomSampler,
    "decoy": DecoySampler,
    "class_posterior": ClassPosteriorSampler,
}


def get_samplers(strategy_names: str, sampling_cfg: Dict) -> List[Tuple[str, Sampler]]:
    """
    Nimmt z.B. "all" oder "random,decoy" und liefert Liste von
    (name, sampler_instance), basierend auf sampling_cfg aus der Config.
    """
    printv("Angeforderte Sampling Strategien: " + str(strategy_names), "info")

    default_seed = sampling_cfg.get("seed", 123)
    prm_random = sampling_cfg.get("paramRandom", {}) or {}
    prm_spy = sampling_cfg.get("paramSpy", {}) or {}
    prm_cp = sampling_cfg.get("paramClassPosterior", {}) or {}

    if strategy_names == "all":
        names = list(SAMPLING_STRATEGIES.keys())
    else:
        names = strategy_names.translate(
            {ord(c): None for c in string.whitespace}
        ).lower().split(",")

    strategies: List[Tuple[str, Sampler]] = []
    for strategy_name in names:
        if strategy_name not in SAMPLING_STRATEGIES:
            raise ValueError(f"Unbekannte Sampling-Strategie: {strategy_name}")
        printv(f"Sampling Strategie: {strategy_name}", "info")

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
        else:
            # Falls du später mehr Strategien hinzufügst
            sampler_cls = SAMPLING_STRATEGIES[strategy_name]
            sampler = sampler_cls(seed=default_seed)

        strategies.append((strategy_name, sampler))

    return strategies
