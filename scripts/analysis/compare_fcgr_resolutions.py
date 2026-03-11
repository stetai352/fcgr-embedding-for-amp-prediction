#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple, Optional, Iterable, Any

import h5py
import numpy as np
import matplotlib.pyplot as plt
import math

try:
    import pandas as pd
except ImportError:
    pd = None


# ============================================================
# IO helpers
# ============================================================
def load_original_y(h5_in: Path) -> np.ndarray:
    with h5py.File(h5_in, "r") as hf:
        if "y" not in hf:
            raise KeyError(f"{h5_in} missing dataset 'y'")
        y = np.asarray(hf["y"][:]).astype(np.int8)

    bad = set(np.unique(y)) - {0, 1}
    if bad:
        raise ValueError(f"Original y must be 0/1, got unique: {np.unique(y)}")
    return y


def iter_ph_groups(hf: h5py.File) -> Iterable[Tuple[int, h5py.Group]]:
    # /ph_00, /ph_01, ...
    for k in hf.keys():
        if isinstance(k, str) and k.startswith("ph_") and isinstance(hf[k], h5py.Group):
            try:
                ph = int(k.split("_", 1)[1])
            except Exception:
                continue
            yield ph, hf[k]
            
def calculate_mcc(tp, tn, fp, fn):
    # Zähler: Die Differenz der Kreuzprodukte
    numerator = (tp * tn) - (fp * fn)
    
    # Nenner: Die Wurzel aus den Summen der Zeilen und Spalten
    # Wir addieren 1e-12 (Epsilon), um eine Division durch Null zu verhindern
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    
    if denominator == 0:
        return 0.0
        
    return numerator / denominator


def load_indices(g: h5py.Group) -> Tuple[np.ndarray, np.ndarray]:
    """
    New sampling output subgroups contain:
      - orig_idx: indices in original file
      - y:       new labels (1 for kept positives, 0 for kept RN subset)
    """
    if "orig_idx" not in g or "y" not in g:
        raise KeyError("Group missing 'orig_idx' and/or 'y'")
    orig_idx = np.asarray(g["orig_idx"][:]).astype(np.int64)
    y_assigned = np.asarray(g["y"][:]).astype(np.int8)
    if len(orig_idx) != len(y_assigned):
        raise ValueError("orig_idx and y length mismatch")
    return orig_idx, y_assigned


# ============================================================
# Metrics
# ============================================================
def compute_metrics(y_true_full: np.ndarray, orig_idx: np.ndarray, y_assigned: np.ndarray) -> Dict[str, float]:
    """
    Evaluate RN subset (y_assigned==0) against original ground truth y (0/1).
    """
    
    positives = np.sum(y_true_full == 1) # number of positives in the full original dataset
    negatives = np.sum(y_true_full == 0) # number of negatives in the full original dataset
    pos_in_unlabelded = np.sum(y_true_full[orig_idx] == 1) # number of positives in the unlabeled subset (orig_idx)
    neg_remaining_in_unlabelded = np.sum(y_true_full[orig_idx] == 0) # number of negatives in the unlabeled subset (orig_idx)
    negatives_selected = np.sum(y_assigned == 0) # number of samples assigned to the RN subset (y_assigned==0)
    positives_selected = np.sum(y_assigned == 1) # number of samples assigned to the positive subset (y_assigned==1)
    ulabled_size = negatives + pos_in_unlabelded
    
    tn = np.sum((y_assigned == 0) & (y_true_full[orig_idx] == 0)) 
    fn = np.sum((y_assigned == 0) & (y_true_full[orig_idx] == 1))
    tp = np.sum((y_assigned == 1) & (y_true_full[orig_idx] == 1))
    fp = negatives - tn  # or np.sum((y_assigned == 1) & (y_true_full[orig_idx] == 0))
    print(f"Computed confusion matrix: TP={tp}, TN={tn}, FP={fp}, FN={fn}")

    if negatives_selected == 0:
        return dict(
            n_total=int(len(orig_idx)),
            positives_selected=positives_selected,
            negatives_selected=0,
            tn=0,
            fn=0,
            tn_rate=0.0,
            fn_rate=0.0,
            neg_recall=0.0,
            mcc=0.0,
            purity_gain=0.0,
            f1_score=0.0,
        )
    else :

        tn_rate = tn / (tn+fp)  # RN purity
        fn_rate = fn / (fn+tp)  # RN contamination
        tp_rate = tp / (tp+fn)
        fp_rate = fp / (fp+tn)
        neg_precision = tn / (tn + fn) if (tn + fn) > 0 else 0.0 
        # How many of the total negatives did we find?
        neg_recall = tn / (tn + fp)    

        # 3. Advanced Metrics
        mcc = calculate_mcc(tp, tn, fp, fn)
        informedness = tn_rate + tp_rate - 1  # Also known as Youden's J statistic

        # 4. Purity Gain (Assumes (tn+fp)/unlabeled_size is the baseline prevalence)
        baseline_neg_prevalence = (tn + fp) / ulabled_size
        purity_gain = (tn_rate / baseline_neg_prevalence) - 1 if baseline_neg_prevalence > 0 else 0.0

        # 5. F1-Score (Standard version for the Positive class)
        # If you want F1 for the negative class, use neg_precision and neg_recall
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1_score = 2 * (precision * tp_rate) / (precision + tp_rate) if (precision + tp_rate) > 0 else 0.0
        if False:
            print("y assigned: ",y_assigned.size)
            print(f"Total samples in original dataset: {len(y_true_full)}")
            print(f"origIdx size: {len(orig_idx)}  ")
            print("Purity gain calculation details:")
            print(f"  TN rate: {tn_rate}")
            print(f"  FN rate: {fn_rate}")
            print(f"  TP rate: {tp_rate}")
            print(f"  FP rate: {fp_rate}")
            print(f"  Neg recall: {neg_recall}")
            print(f"  Purity gain: {purity_gain}")
            print(f"  MCC: {mcc}")
            print(f"  F1 score: {f1_score}")
            print("----------------------------------")

    return dict(
        n_total=int(len(orig_idx)),
        positives_selected=positives_selected,
        negatives_selected=negatives_selected,
        tn=tn,
        fn=fn,
        tn_rate=float(tn_rate),
        fn_rate=float(fn_rate),
        neg_recall=float(neg_recall),
        mcc=float(mcc),
        purity_gain=float(purity_gain),
        f1_score=float(f1_score),
        informedness=float(informedness)
    )


# ============================================================
# Discovery (updated for NEW structure)
# ============================================================
def find_problem_dirs(out_root: Path, data_root: Path) -> List[Path]:
    """
    Only treat folders as "problems" if:
      data_root/peptidereactor/<problem>/<problem>.h5 exists
    """
    data_pr = data_root / "peptidereactor"
    if not data_pr.exists():
        raise FileNotFoundError(f"Expected originals under {data_pr}")

    out_dirs = [p for p in out_root.iterdir() if p.is_dir()]
    good: List[Path] = []
    for p in sorted(out_dirs):
        prob = p.name
        orig = data_pr / prob / f"{prob}.h5"
        if orig.exists():
            good.append(p)
    return good


def original_path_for_problem(data_root: Path, problem: str) -> Path:
    orig = data_root / "peptidereactor" / problem / f"{problem}.h5"
    if not orig.exists():
        raise FileNotFoundError(f"Missing original: {orig}")
    return orig


def find_sampler_outputs(problem_dir: Path) -> List[Path]:
    """
    New policy: one file per problem + sampler: sampling_<sampler>.h5
    We accept any H5 with that pattern.
    """
    return sorted(problem_dir.glob("sampling_*.h5"))


def sampler_from_file(h5_path: Path) -> str:
    """
    Prefer file attrs['sampler'], fallback to filename.
    """
    try:
        with h5py.File(h5_path, "r") as hf:
            s = str(hf.attrs.get("sampler", "")).strip()
            if s:
                return s
    except Exception:
        pass

    name = h5_path.stem  # sampling_centroid
    if name.startswith("sampling_"):
        return name[len("sampling_") :]
    return name


def parse_fcgr_res_variant(group_name: str) -> Optional[Tuple[int, str]]:
    """
    Expect: res_<res>_<raw|norm>
    """
    if not group_name.startswith("res_"):
        return None
    parts = group_name.split("_")
    if len(parts) < 3:
        return None
    try:
        res = int(parts[1])
    except Exception:
        return None
    var = parts[2].lower()
    if var not in ("raw", "norm"):
        return None
    return res, var


def iter_encoding_subgroups(ph_group: h5py.Group) -> Iterable[Tuple[str, Optional[int], str, h5py.Group]]:
    """
    Yields tuples:
      (encoding_family, res, encoding_label, subgroup)

    encoding_family:
      - "fcgr_raw" / "fcgr_norm"
      - "ohe"
      - "kmer" (with label "kmer_2", "kmer_3", ...)

    res:
      - int for FCGR
      - None for ohe/kmer

    encoding_label:
      - for FCGR: "fcgr_raw" / "fcgr_norm"
      - for ohe:  "ohe"
      - for kmer: "kmer_2" etc
    """
    for k in ph_group.keys():
        if not isinstance(k, str):
            continue
        if not isinstance(ph_group[k], h5py.Group):
            continue

        # ohe/kmer groups are directly under /ph_XX/<encoding>
        if k == "ohe":
            yield ("ohe", None, "ohe", ph_group[k])
            continue

        if k.startswith("kmer_"):
            yield ("kmer", None, k, ph_group[k])
            continue

        # fcgr groups are /ph_XX/res_<res>_<raw|norm>
        parsed = parse_fcgr_res_variant(k)
        if parsed is not None:
            res, var = parsed
            fam = f"fcgr_{var}"
            yield (fam, res, fam, ph_group[k])
            continue

        # ignore unknown groups
        continue


# ============================================================
# CSV + plotting
# ============================================================
def save_csv(rows: List[Dict[str, Any]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("No rows to write")

    if pd is not None:
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        return

    import csv
    with open(out_csv, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _legend_once(fig) -> None:
    handles, labels = None, None
    for ax in fig.axes:
        h, l = ax.get_legend_handles_labels()
        if h:
            handles, labels = h, l
            break
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(10, len(labels)), frameon=False)


def plot_fcgr_variant(rows: List[Dict[str, Any]], out_png: Path, title: str, variant: str) -> None:
    """
    Separate image per FCGR variant ("raw" or "norm"):
      Columns = samplers
      Rows    = metrics
      Lines   = ph
      X axis  = resolution ticks
    """
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fam = f"fcgr_{variant}"

    rows_v = [r for r in rows if r.get("encoding_family") == fam and r.get("res") is not None]
    if not rows_v:
        return

    samplers = sorted({r["sampler"] for r in rows_v})
    ph_levels = sorted({int(r["ph"]) for r in rows_v})
    res_levels = sorted({int(r["res"]) for r in rows_v})

    x_pos = {res: i for i, res in enumerate(res_levels)}
    x_ticks = list(range(len(res_levels)))
    x_ticklabels = [str(r) for r in res_levels]

    metrics = [
        ("tn_rate", "RN purity (tn_rate)"),
        ("fn_rate", "RN contamination (fn_rate)"),
        ("neg_recall", "Negative recall (neg_recall)"),
        ("mcc", "MCC (mcc)"),
        ("purity_gain", "Purity gain over random (purity_gain)"),
        ("f1_score", "F1 score (f1_score)"),
        ("informedness", "Informedness (informedness)"),
    ]

    n_rows = len(metrics)
    n_cols = max(1, len(samplers))

    fig_w = max(10, 3.2 * n_cols)
    fig_h = max(8, 2.8 * n_rows)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)

    bucket: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for r in rows_v:
        bucket.setdefault((r["sampler"], int(r["ph"])), []).append(r)
    for k in list(bucket.keys()):
        bucket[k] = sorted(bucket[k], key=lambda x: int(x["res"]))

    for col, sampler in enumerate(samplers):
        for row_i, (metric_key, metric_label) in enumerate(metrics):
            ax = axes[row_i][col]

            for ph in ph_levels:
                rr = bucket.get((sampler, ph), [])
                if not rr:
                    continue
                xs = [x_pos[int(x["res"])] for x in rr]
                ys = [float(x[metric_key]) for x in rr]
                ax.plot(xs, ys, marker="o", label=f"ph{ph:02d}")

            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3)
            ax.set_xticks(x_ticks)
            ax.set_xticklabels(x_ticklabels, rotation=0)

            if row_i == 0:
                ax.set_title(sampler)
            if col == 0:
                ax.set_ylabel(metric_label)
            if row_i == n_rows - 1:
                ax.set_xlabel("FCGR resolution")

    _legend_once(fig)
    fig.suptitle(title, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def plot_ohe_kmer(rows: List[Dict[str, Any]], out_png: Path, title: str) -> None:
    """
    One image containing OHE + KMER together:
      X axis  = categorical encoding labels (ohe, kmer_2, kmer_3, ...)
      Columns = samplers
      Rows    = metrics
      Lines   = ph
    """
    out_png.parent.mkdir(parents=True, exist_ok=True)

    rows_e = [r for r in rows if r.get("encoding_family") in ("ohe", "kmer")]
    if not rows_e:
        return

    samplers = sorted({r["sampler"] for r in rows_e})
    ph_levels = sorted({int(r["ph"]) for r in rows_e})

    # order encodings: ohe first, then kmer_* by k
    enc_labels = sorted({r["encoding_label"] for r in rows_e})
    kmers = []
    for e in enc_labels:
        if e.startswith("kmer_"):
            try:
                kmers.append((int(e.split("_", 1)[1]), e))
            except Exception:
                kmers.append((10**9, e))
    kmers.sort(key=lambda t: t[0])
    ordered_enc = []
    if "ohe" in enc_labels:
        ordered_enc.append("ohe")
    ordered_enc.extend([e for _, e in kmers])
    # include any weird encodings at the end
    for e in enc_labels:
        if e not in ordered_enc:
            ordered_enc.append(e)

    x_pos = {lab: i for i, lab in enumerate(ordered_enc)}
    x_ticks = list(range(len(ordered_enc)))
    x_ticklabels = ordered_enc

    metrics = [
        ("tn_rate", "RN purity (tn_rate)"),
        ("fn_rate", "RN contamination (fn_rate)"),
        ("tn_recall", "TN recall (tn_recall)"),
    ]

    n_rows = len(metrics)
    n_cols = max(1, len(samplers))

    fig_w = max(10, 3.2 * n_cols)
    fig_h = max(8, 2.8 * n_rows)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)

    # bucket by (sampler, ph), sorted by encoding order
    bucket: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for r in rows_e:
        bucket.setdefault((r["sampler"], int(r["ph"])), []).append(r)
    for k in list(bucket.keys()):
        bucket[k] = sorted(bucket[k], key=lambda x: x_pos.get(x["encoding_label"], 10**9))

    for col, sampler in enumerate(samplers):
        for row_i, (metric_key, metric_label) in enumerate(metrics):
            ax = axes[row_i][col]

            for ph in ph_levels:
                rr = bucket.get((sampler, ph), [])
                if not rr:
                    continue
                xs = [x_pos[str(x["encoding_label"])] for x in rr]
                ys = [float(x[metric_key]) for x in rr]
                ax.plot(xs, ys, marker="o", label=f"ph{ph:02d}")

            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3)
            ax.set_xticks(x_ticks)
            ax.set_xticklabels(x_ticklabels, rotation=0)

            if row_i == 0:
                ax.set_title(sampler)
            if col == 0:
                ax.set_ylabel(metric_label)
            if row_i == n_rows - 1:
                ax.set_xlabel("Encoding (OHE / KMER)")

    _legend_once(fig)
    fig.suptitle(title, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


# ============================================================
# Main
# ============================================================
def main() -> None:
    # ----------------------------
    # DEFAULT CONFIG (edit here)
    # ----------------------------
    OUT_ROOT = Path("outputs/peptidereactor/sampling")  # contains per-problem folders
    DATA_ROOT = Path("data")
    OUT_DIR = Path("outputs/peptidereactor/analysis")

    PH_FILTER: Optional[set[int]] = None      # e.g. {0, 1, 5, 10} (these are ph_00..ph_10)
    RES_FILTER: Optional[set[int]] = None     # only applies to FCGR (e.g. {16, 32, 64, 128})

    # ----------------------------
    # Setup
    # ----------------------------
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    problem_dirs = find_problem_dirs(OUT_ROOT, DATA_ROOT)
    if not problem_dirs:
        raise SystemExit(
            f"No valid problem folders found under {OUT_ROOT} with originals in "
            f"{DATA_ROOT}/peptidereactor/<problem>/<problem>.h5"
        )

    all_rows: List[Dict[str, Any]] = []

    for problem_dir in problem_dirs:
        problem = problem_dir.name
        orig_h5 = original_path_for_problem(DATA_ROOT, problem)

        # Load GT
        y_true_full = load_original_y(orig_h5)

        sampler_files = find_sampler_outputs(problem_dir)
        if not sampler_files:
            print(f"[skip] {problem}: no sampler outputs (sampling_*.h5) found")
            continue

        rows_problem: List[Dict[str, Any]] = []

        for h5_out in sampler_files:
            sampler_name = sampler_from_file(h5_out)

            try:
                with h5py.File(h5_out, "r") as hf:
                    for ph, ph_group in iter_ph_groups(hf):
                        if PH_FILTER is not None and ph not in PH_FILTER:
                            continue

                        for enc_fam, res, enc_label, subg in iter_encoding_subgroups(ph_group):
                            if res is not None and RES_FILTER is not None and int(res) not in RES_FILTER:
                                continue

                            orig_idx, y_assigned = load_indices(subg)
                            m = compute_metrics(y_true_full, orig_idx, y_assigned)

                            rows_problem.append(
                                {
                                    "problem": problem,
                                    "orig_file": str(orig_h5),
                                    "file": h5_out.name,
                                    "sampler": sampler_name,
                                    "ph": int(ph),
                                    "encoding_family": enc_fam,   # fcgr_raw / fcgr_norm / ohe / kmer
                                    "encoding_label": enc_label,  # fcgr_raw / fcgr_norm / ohe / kmer_2 / ...
                                    "res": (int(res) if res is not None else None),
                                    **m,
                                }
                            )
            except Exception as e:
                print(f"[warn] {problem}: failed reading {h5_out.name}: {e}")
                continue

        if not rows_problem:
            print(f"[skip] {problem}: no rows produced")
            continue

        # CSV per problem
        out_csv = OUT_DIR / f"{problem}_sampling_report.csv"
        save_csv(rows_problem, out_csv)
        print(f"[ok] {problem}: wrote {out_csv}")

        # Images (requested split)
        plot_fcgr_variant(
            rows_problem,
            OUT_DIR / f"{problem}_fcgr_raw_metrics.png",
            title=f"{problem} — FCGR RAW sampling quality vs resolution",
            variant="raw",
        )
        plot_fcgr_variant(
            rows_problem,
            OUT_DIR / f"{problem}_fcgr_norm_metrics.png",
            title=f"{problem} — FCGR NORM sampling quality vs resolution",
            variant="norm",
        )
        plot_ohe_kmer(
            rows_problem,
            OUT_DIR / f"{problem}_ohe_kmer_metrics.png",
            title=f"{problem} — OHE + KMER sampling quality",
        )

        # helpful logs (only if those plots exist)
        if any(r.get("encoding_family") == "fcgr_raw" for r in rows_problem):
            print(f"[ok] {problem}: wrote {OUT_DIR / f'{problem}_fcgr_raw_metrics.png'}")
        if any(r.get("encoding_family") == "fcgr_norm" for r in rows_problem):
            print(f"[ok] {problem}: wrote {OUT_DIR / f'{problem}_fcgr_norm_metrics.png'}")
        if any(r.get("encoding_family") in ("ohe", "kmer") for r in rows_problem):
            print(f"[ok] {problem}: wrote {OUT_DIR / f'{problem}_ohe_kmer_metrics.png'}")

        all_rows.extend(rows_problem)

    if not all_rows:
        raise SystemExit("No results produced for any problem.")

    out_csv_all = OUT_DIR / "ALLPROBLEMS_sampling_report.csv"
    save_csv(all_rows, out_csv_all)
    print(f"[ok] wrote {out_csv_all}")


if __name__ == "__main__":
    main()