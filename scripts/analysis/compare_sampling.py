#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import re
import csv
import ast

import numpy as np
import h5py
import pandas as pd
import matplotlib.pyplot as plt
import sys
_project_root = Path(__file__).resolve().parents[2]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))
from scripts.helpers.config_loader import load_config, get_config
from scripts.helpers.helpers import printv, log_time

try:
    from sampling import SAMPLERS as _SAMPLERS
except Exception:
    _SAMPLERS = None


# -------------------------------
# H5 attribute readers
# -------------------------------
def _read_sampler_attr(p: Path) -> str | None:
    try:
        with h5py.File(p, "r") as hf:
            s = hf.attrs.get("sampler", None)
            if isinstance(s, (bytes, bytearray)):
                s = s.decode()
            return str(s) if s is not None else None
    except Exception:
        return None


def _read_hide_frac(p: Path) -> float | None:
    try:
        with h5py.File(p, "r") as hf:
            h = hf.attrs.get("hide_pos_frac", None)
            return float(h) if h is not None else None
    except Exception:
        return None


def _read_float_attr(p: Path, key: str) -> float | None:
    try:
        with h5py.File(p, "r") as hf:
            v = hf.attrs.get(key, None)
            return float(v) if v is not None else None
    except Exception:
        return None


def _read_int_attr(p: Path, key: str) -> int | None:
    try:
        with h5py.File(p, "r") as hf:
            v = hf.attrs.get(key, None)
            return int(v) if v is not None else None
    except Exception:
        return None


def _read_best_params(p: Path) -> dict | None:
    """
    best_params is stored as str(self.last_best_params). Try to parse it back.
    Example: "{'q_rn': 0.35, 'rn_min': 20}"
    """
    try:
        with h5py.File(p, "r") as hf:
            s = hf.attrs.get("best_params", None)
            if s is None:
                return None
            if isinstance(s, (bytes, bytearray)):
                s = s.decode()
            s = str(s).strip()
            if not s:
                return None
            return ast.literal_eval(s)
    except Exception:
        return None


# -------------------------------
# Filename base inference
# -------------------------------
def _infer_base_from_stem(
    stem: str,
    sampler: str | None,
    known: list[str],
) -> str | None:
    """
    Expected sampled filename patterns:
      <base>_<sampler>_hideXX
      <base>_<sampler>

    Returns <base>
    """
    
    embedding = "unknown"
    if "_ohe" in stem:
        embedding = "ohe"
        stem = stem.replace("_ohe", "")
    if "_fcgr" in stem:
        embedding = "fcgr"
        stem = stem.replace("_fcgr", "")
    stem_no_hide = re.sub(r"_hide\d{2}$", "", stem)
    if sampler:
        suf = "_" + sampler
        if stem_no_hide.endswith(suf):
            return stem_no_hide[: -len(suf)], embedding

    for s in sorted(known, key=len, reverse=True):
        suf = "_" + s
        if stem_no_hide.endswith(suf):
            return stem_no_hide[: -len(suf)], embedding

    return stem_no_hide, embedding


# -------------------------------
# Metrics
# -------------------------------
def _compute_counts(y_orig: np.ndarray, y_samp: np.ndarray, orig_idx: np.ndarray) -> dict:
    y_true = y_orig[orig_idx].astype(int)
    y_pred = y_samp.astype(int)
    rn = y_pred == 0
    pos = y_pred == 1
    return dict(
        tn_rn=int(np.sum((y_true == 0) & rn)),
        fn_rn=int(np.sum((y_true == 1) & rn)),
        tp_pos=int(np.sum((y_true == 1) & pos)),
        fp_pos=int(np.sum((y_true == 0) & pos)),
    )


# -------------------------------
# Plotting
# -------------------------------
def _box(
    frame: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    out_path: Path,
    strategies_for_plot: list[str],
    label_fs: int = 8,
    ylim: tuple[float, float] | None = (0.0, 1.05),
):
    fig, ax = plt.subplots(figsize=(8, 4))
    data = [frame[frame["strategy"] == s][metric].dropna().values for s in strategies_for_plot]
    ax.boxplot(data, labels=strategies_for_plot, showfliers=True)
    ax.set_xticklabels(strategies_for_plot, rotation=45, ha="right", fontsize=label_fs)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel, fontsize=label_fs)
    ax.set_title(title, fontsize=label_fs + 2)
    ax.tick_params(axis="y", labelsize=label_fs)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    printv(f"Plot saved: {out_path}", "info")


def _summary_by_strategy(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strategy-level summary. Includes q_rn / rn_min when present.
    (Random sampler typically won't have q_rn; it will be NaN.)
    """
    return df.groupby("strategy").agg(
        q_rn_mean=("q_rn", "mean"),
        q_rn_std=("q_rn", "std"),
        q_rn_median=("q_rn", "median"),
        rn_min_mean=("rn_min", "mean"),
        rn_min_std=("rn_min", "std"),
        rn_min_median=("rn_min", "median"),
        RN_neg_recall_mean=("RN_neg_recall", "mean"),
        RN_neg_recall_std=("RN_neg_recall", "std"),
        dropped_neg_frac_mean=("dropped_neg_frac", "mean"),
        dropped_neg_frac_std=("dropped_neg_frac", "std"),
        RN_precision_mean=("RN_precision", "mean"),
        RN_precision_std=("RN_precision", "std"),
        TN_RN_frac_true_neg_mean=("TN_RN_frac_true_neg", "mean"),
        TN_RN_frac_true_neg_std=("TN_RN_frac_true_neg", "std"),
        FN_RN_frac_true_pos_mean=("FN_RN_frac_true_pos", "mean"),
        FN_RN_frac_true_pos_std=("FN_RN_frac_true_pos", "std"),
        FP_pos_frac_true_neg_mean=("FP_pos_frac_true_neg", "mean"),
        FP_pos_frac_true_neg_std=("FP_pos_frac_true_neg", "std"),
        TP_pos_frac_true_pos_mean=("TP_pos_frac_true_pos", "mean"),
        TP_pos_frac_true_pos_std=("TP_pos_frac_true_pos", "std"),
    ).reset_index()


@log_time("compare_sampling_and_plot")
def compare_sampling_and_plot():
    load_config("sample_config.yaml")
    cfg = get_config()
    prep_cfg = cfg.get("preprocessing", {})
    samp_cfg = cfg.get("sampling", {})
    analysis_cfg = cfg.get("analysis", {})

    plot_mode = analysis_cfg.get("plot_mode", "average")
    separate_dirname = analysis_cfg.get("separate_dirname", "plots_by_problem")

    in_root = Path(prep_cfg.get("peptidereactor_path", "./data/peptidereactor/"))
    out_root = Path(samp_cfg.get("peptidereactor_out_path", "./outputs/peptidereactor"))
    analysis_base = Path(
        analysis_cfg.get("out_path", samp_cfg.get("analysis_out_path", "./outputs/peptidereactor/analysis"))
    )
    analysis_dir = (analysis_base / plot_mode)
    analysis_dir.mkdir(parents=True, exist_ok=True)

    if not in_root.exists():
        raise FileNotFoundError(f"Input root does not exist: {in_root}")
    if not out_root.exists():
        raise FileNotFoundError(f"Output root does not exist: {out_root}")

    strategies = sorted(list(_SAMPLERS.keys())) if _SAMPLERS is not None else [
        "random", "centroid", "ocsvm", "iforest", "decoy", "spy", "class_posterior", "self_training", "nnpu"
    ]

    printv(f"Original H5 root: {in_root}", "info")
    printv(f"Sampled  H5 root: {out_root}", "info")
    printv(f"Analysis output: {analysis_dir}", "info")
    printv(f"Plot mode: {plot_mode}", "info")
    printv("NOTE: Using sampler name from sampled H5 attrs when available.", "info")

    sampled_files = sorted(out_root.rglob("*.h5"))
    if not sampled_files:
        printv(f"No sampled H5 files found under {out_root}.", "warning")
        return

    totals = dict(
        true_pos=0, true_neg=0, sampled_pos=0, sampled_neg=0,
        tn_rn=0, fn_rn=0, tp_pos=0, fp_pos=0,
        dropped_neg=0, dropped_pos=0
    )
    rows = []

    # -------------------------------
    # Pair sampled H5s to original H5s
    # -------------------------------
    for h5_sample in sampled_files:
        rel_path = h5_sample.relative_to(out_root)
        rel_dir = rel_path.parent
        stem = rel_path.stem

        sampler = _read_sampler_attr(h5_sample)
        hide_frac = _read_hide_frac(h5_sample)
        if hide_frac is None:
            printv(f"[SKIP] Missing hide_pos_frac attr: {h5_sample}", "warning")
            continue

        if sampler is None:
            printv(f"[SKIP] Missing hf.attrs['sampler']: {h5_sample}", "debug")
            continue
        if sampler not in strategies:
            printv(f"[SKIP] Unknown sampler '{sampler}': {h5_sample}", "warning")
            continue

        # Read chosen q_rn / rn_min (from attrs written by sampler)
        q_rn = _read_float_attr(h5_sample, "q_rn")
        rn_min = _read_int_attr(h5_sample, "rn_min")
        best_params = _read_best_params(h5_sample)

        # Fallback to best_params if direct attrs missing
        if q_rn is None and isinstance(best_params, dict) and "q_rn" in best_params:
            try:
                q_rn = float(best_params["q_rn"])
            except Exception:
                pass
        if rn_min is None and isinstance(best_params, dict) and "rn_min" in best_params:
            try:
                rn_min = int(best_params["rn_min"])
            except Exception:
                pass

        base, embedding = _infer_base_from_stem(stem, sampler, strategies)
        if base is None:
            printv(f"[SKIP] Could not infer base name: {h5_sample}", "debug")
            continue

        orig_h5 = in_root / rel_dir / f"{base}.h5"
        if not orig_h5.exists():
            printv(f"[SKIP] Original H5 not found: {orig_h5} (for {h5_sample})", "warning")
            continue

        with h5py.File(orig_h5, "r") as hf_o, h5py.File(h5_sample, "r") as hf_s:
            y_orig = hf_o["y"][:]
            y_samp = hf_s["y"][:]
            orig_idx = hf_s["orig_idx"][:]

        true_pos = int((y_orig == 1).sum())
        true_neg = int((y_orig == 0).sum())
        sampled_pos = int((y_samp == 1).sum())
        sampled_neg = int((y_samp == 0).sum())

        for k, v in (
            ("true_pos", true_pos), ("true_neg", true_neg),
            ("sampled_pos", sampled_pos), ("sampled_neg", sampled_neg)
        ):
            totals[k] += v

        c = _compute_counts(y_orig, y_samp, orig_idx)
        tn_rn, fn_rn, tp_pos, fp_pos = c["tn_rn"], c["fn_rn"], c["tp_pos"], c["fp_pos"]
        totals["tn_rn"] += tn_rn
        totals["fn_rn"] += fn_rn
        totals["tp_pos"] += tp_pos
        totals["fp_pos"] += fp_pos

        kept = np.zeros(len(y_orig), dtype=bool)
        kept[orig_idx] = True
        dropped_neg = int(np.sum((y_orig == 0) & (~kept)))
        dropped_pos = int(np.sum((y_orig == 1) & (~kept)))
        totals["dropped_neg"] += dropped_neg
        totals["dropped_pos"] += dropped_pos

        rn_precision = tn_rn / (tn_rn + fn_rn) if (tn_rn + fn_rn) else 1.0
        rn_neg_recall = tn_rn / true_neg if true_neg else 0.0
        dropped_neg_frac = dropped_neg / true_neg if true_neg else 0.0

        tn_rn_frac_true_neg = tn_rn / true_neg if true_neg else 0.0
        fn_rn_frac_true_pos = fn_rn / true_pos if true_pos else 0.0
        fp_pos_frac_true_neg = fp_pos / true_neg if true_neg else 0.0
        tp_pos_frac_true_pos = tp_pos / true_pos if true_pos else 0.0

        rows.append([
            str(rel_dir), base, sampler, float(hide_frac),
            q_rn, rn_min,
            len(y_orig), true_pos, true_neg,
            len(y_samp), sampled_pos, sampled_neg,
            tn_rn, fn_rn, tp_pos, fp_pos,
            rn_precision, rn_neg_recall,
            dropped_neg, dropped_pos, dropped_neg_frac,
            tn_rn_frac_true_neg, fn_rn_frac_true_pos,
            fp_pos_frac_true_neg, tp_pos_frac_true_pos,
        ])

    printv("\n===== Global summary =====", "info")
    printv(f"Total true: Pos={totals['true_pos']}, Neg={totals['true_neg']}", "info")
    printv(f"Total sampled: Pos={totals['sampled_pos']}, Neg/RN={totals['sampled_neg']}", "info")
    g_prec = totals["tn_rn"] / (totals["tn_rn"] + totals["fn_rn"]) if (totals["tn_rn"] + totals["fn_rn"]) else 1.0
    g_rec = totals["tn_rn"] / totals["true_neg"] if totals["true_neg"] else 0.0
    printv(f"Global RN precision: {g_prec:.4f}", "info")
    printv(f"Global RN recall   : {g_rec:.4f}", "info")
    printv(f"Not used total: true_neg={totals['dropped_neg']}, true_pos={totals['dropped_pos']}", "info")

    if not rows:
        printv("No file pairs compared. No CSV/plots generated.", "warning")
        return

    # -------------------------------
    # Save raw comparison CSV
    # -------------------------------
    csv_path = analysis_dir / "sampling_true_label_comparison.csv"
    header = [
        "dataset_dir", "base_name", "strategy", "hide_pos_frac",
        "q_rn", "rn_min",
        "N_orig", "true_pos", "true_neg",
        "N_sampled", "sampled_pos", "sampled_neg",
        "RN_TN", "RN_FN", "TP_pos", "FP_pos",
        "RN_precision", "RN_neg_recall",
        "dropped_true_neg", "dropped_true_pos", "dropped_neg_frac",
        "TN_RN_frac_true_neg", "FN_RN_frac_true_pos",
        "FP_pos_frac_true_neg", "TP_pos_frac_true_pos",
    ]
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    printv(f"CSV report saved to: {csv_path}", "info")

    df = pd.read_csv(csv_path)
    df["hide_label"] = df["hide_pos_frac"].apply(lambda h: f"hide{int(round(h * 100)):02d}")

    # Summary across ALL hides
    summary_all = _summary_by_strategy(df)
    summary_csv_all = analysis_dir / "sampling_strategy_summary_ALL_hides.csv"
    summary_all.to_csv(summary_csv_all, index=False)
    printv(f"Summary (ALL hides) saved to: {summary_csv_all}", "info")

    label_fs = 8
    plot_specs = [
        ("TN_RN_frac_true_neg", "TN_RN / true_neg", "Fraction of true negatives recovered as RN", "sampling_TN_RN_frac_true_neg"),
        ("FN_RN_frac_true_pos", "FN_RN / true_pos", "Fraction of true positives misclassified as RN", "sampling_FN_RN_frac_true_pos"),
        ("FP_pos_frac_true_neg", "FP_pos / true_neg", "Fraction of true negatives misclassified as positive", "sampling_FP_pos_frac_true_neg"),
        ("TP_pos_frac_true_pos", "TP_pos / true_pos", "Fraction of true positives kept as positive", "sampling_TP_pos_frac_true_pos"),
    ]

    #  plot q_rn itself
    q_plot_spec = ("q_rn", "q_rn (chosen by optimize)", "Chosen q_rn per strategy", "sampling_q_rn")

    # -------------------------------------------------
    # Create separate plots per hide level
    # -------------------------------------------------
    hide_labels = sorted(df["hide_label"].unique())
    for hide_label in hide_labels:
        df_h = df[df["hide_label"] == hide_label].copy()
        if df_h.empty:
            continue

        hide_dir = analysis_dir / hide_label
        hide_dir.mkdir(parents=True, exist_ok=True)

        strategies_for_plot = sorted(df_h["strategy"].unique())

        # Save summary per hide
        summary_h = _summary_by_strategy(df_h)
        summary_csv_h = hide_dir / f"sampling_strategy_summary_{hide_label}.csv"
        summary_h.to_csv(summary_csv_h, index=False)
        printv(f"Summary ({hide_label}) saved to: {summary_csv_h}", "info")

        # q_rn boxplot per hide (raw, across all problems)
        _box(
            frame=df_h,
            metric=q_plot_spec[0],
            ylabel=q_plot_spec[1],
            title=f"{q_plot_spec[2]} ({hide_label})",
            out_path=hide_dir / f"{q_plot_spec[3]}_boxplot_{hide_label}.png",
            strategies_for_plot=strategies_for_plot,
            label_fs=label_fs,
            ylim=(0.0, 1.0),
        )

        if plot_mode == "average":
            metric_cols = [m for (m, _, _, _) in plot_specs]

            # include q_rn too in averaging table (handy if you want to compare with avg metrics)
            group_cols = ["dataset_dir", "strategy"]
            df_plot = df_h.groupby(group_cols, as_index=False)[metric_cols + ["q_rn"]].mean()

            for metric, ylabel, title, prefix in plot_specs:
                _box(
                    df_plot,
                    metric,
                    ylabel,
                    f"{title} ({hide_label}, avg over problems)",
                    hide_dir / f"{prefix}_boxplot_{hide_label}_AVG_over_problems.png",
                    strategies_for_plot=strategies_for_plot,
                    label_fs=label_fs,
                    ylim=(0.0, 1.05),
                )

            # also q_rn averaged over problems per dataset_dir (usually same as raw if 1 run per file)
            _box(
                frame=df_plot,
                metric="q_rn",
                ylabel="q_rn (avg over problems)",
                title=f"Chosen q_rn ({hide_label}, avg over problems)",
                out_path=hide_dir / f"{q_plot_spec[3]}_boxplot_{hide_label}_AVG_over_problems.png",
                strategies_for_plot=strategies_for_plot,
                label_fs=label_fs,
                ylim=(0.0, 1.0),
            )

        elif plot_mode == "separate":
            per_problem_dir = hide_dir / separate_dirname
            per_problem_dir.mkdir(parents=True, exist_ok=True)

            for prob in sorted(df_h["base_name"].unique()):
                df_prob = df_h[df_h["base_name"] == prob]
                if df_prob.empty:
                    continue

                safe = "".join(c if (c.isalnum() or c in "-_") else "_" for c in str(prob))

                # metric plots per problem
                for metric, ylabel, title, prefix in plot_specs:
                    _box(
                        df_prob,
                        metric,
                        ylabel,
                        f"{title} ({hide_label}, problem: {prob})",
                        per_problem_dir / f"{prefix}_boxplot_{hide_label}_problem_{safe}.png",
                        strategies_for_plot=strategies_for_plot,
                        label_fs=label_fs,
                        ylim=(0.0, 1.05),
                    )

                # q_rn plot per problem
                _box(
                    frame=df_prob,
                    metric="q_rn",
                    ylabel="q_rn (chosen by optimize)",
                    title=f"Chosen q_rn ({hide_label}, problem: {prob})",
                    out_path=per_problem_dir / f"{q_plot_spec[3]}_boxplot_{hide_label}_problem_{safe}.png",
                    strategies_for_plot=strategies_for_plot,
                    label_fs=label_fs,
                    ylim=(0.0, 1.0),
                )
        else:
            raise ValueError(f"Unknown plot_mode='{plot_mode}'. Use 'average' or 'separate'.")


if __name__ == "__main__":
    compare_sampling_and_plot()
