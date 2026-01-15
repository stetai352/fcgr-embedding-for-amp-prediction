#!/usr/bin/env python3
"""
Compare sampling results against the true distribution (original H5)
and produce CSV reports and a "negative ROC" plot.

Assumptions:
- Original HDF5: y ∈ {0,1}, 1 = true positive, 0 = true negative.
- Sampling:
    - Samplers treat all 0s as unlabeled during selection.
    - Sampled H5 files contain:
        - X: subset of examples
        - y: 1 = positive, 0 = used as negative (RN)
        - orig_idx: indices into the original file

Goal:
- For each sampling method (strategy) and q_rn variant:
    - Compare sampling on a *per-problem* basis.
    - For the FIRST problem that has q_rn information:
        - For each strategy and its q_rn values:
            x = FN_RN_frac_true_pos
              = (true positives misclassified as RN) / (all true positives)
            y = TN_RN_frac_true_neg
              = (true negatives correctly selected as RN) / (all true negatives)
        - Plot these into a "negative ROC" style plot with different
          strategies in different curves/markers on the same axes.

The old per-config global aggregation is omitted.
"""

from pathlib import Path
import numpy as np
import h5py
import csv
import pandas as pd
import matplotlib.pyplot as plt

import sys
# Make package-style imports work when running this file as a script.
# Project layout: <project_root>/scripts/{analysis,helpers,...}
# Add the project root (two levels up from this file) to sys.path so that
# "scripts.helpers" can be imported when executing the script directly.
_project_root = Path(__file__).resolve().parents[2]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from scripts.helpers.config_loader import load_config, get_config
from scripts.helpers.helpers import printv, log_time

encoding = "ohe"
def _parse_strategy_and_params(stem: str, strategies):
    """
    Robustly detect strategy and parameter suffix in the filename stem.

    Examples:
      stem = 'acp_anticp_decoy'                         ->
              base_stem='acp_anticp', strategy='decoy', param_suffix=''
      stem = 'acp_anticp_decoy_q_rn:0.1_rn_min:10'      ->
              base_stem='acp_anticp', strategy='decoy', param_suffix='q_rn:0.1_rn_min:10'
      stem = 'acp_anticp_decoy_optimized_q_rn:0.1'      ->
              base_stem='acp_anticp', strategy='decoy',
              param_suffix='optimized_q_rn:0.1'
    """
    for strat in strategies:
        token = "_" + strat
        embedding = "unknown"
        if "_ohe" in stem:
            embedding = "ohe"
            stem = stem.replace("_ohe", "")
        if "_fcgr" in stem:
            embedding = "fcgr"
            stem = stem.replace("_fcgr", "")
        if token in stem:
            prefix, rest = stem.split(token, 1)
            base_stem = prefix
            # Strip leading underscores from the remaining part to get parameter descriptor
            param_suffix = rest.lstrip("_")
            return base_stem, strat, param_suffix, embedding
    return None, None, None, None


def _extract_q_rn(param_config: str):
    """
    Extract numeric q_rn from a param_config string.

    Examples:
      'q_rn:0.1_rn_min:10'          -> 0.1
      'optimized_q_rn:0.05'         -> 0.05
      'something_else'              -> None
      'default'                     -> None

    Strategy:
      - Find 'q_rn:' substring.
      - Take characters until next '_' or end.
      - Try to float() them; return None on failure.
    """
    marker = "q_rn:"
    idx = param_config.find(marker)
    if idx == -1:
        return None

    start = idx + len(marker)
    # read until next '_' or end
    end = param_config.find("_", start)
    if end == -1:
        end = len(param_config)

    raw = param_config[start:end]
    try:
        return float(raw)
    except ValueError:
        return None


def _compute_counts(y_orig, y_samp, orig_idx):
    """
    y_orig: true labels from original H5 (0 = true negative, 1 = true positive)
    y_samp: labels in sampled H5 (1 = positive, 0 = RN-negative)
    orig_idx: indices into y_orig for each sampled example

    Returns a dict with:
      - tn_rn:   true negatives that were selected as RN
      - fn_rn:   true positives that were incorrectly selected as RN (errors)
      - tp_pos:  true positives that appear as positive in the sample
      - fp_pos:  true negatives that appear as positive in the sample (should be ~0)
    """
    y_true = y_orig[orig_idx].astype(int)
    y_pred = y_samp.astype(int)

    assert y_true.shape == y_pred.shape

    rn_mask = y_pred == 0   # RN
    pos_mask = y_pred == 1  # positive in sample

    tn_rn = int(np.sum((y_true == 0) & rn_mask))
    fn_rn = int(np.sum((y_true == 1) & rn_mask))

    tp_pos = int(np.sum((y_true == 1) & pos_mask))
    fp_pos = int(np.sum((y_true == 0) & pos_mask))

    return {
        "tn_rn": tn_rn,
        "fn_rn": fn_rn,
        "tp_pos": tp_pos,
        "fp_pos": fp_pos,
    }


@log_time("compare_sampling_and_plot")
def compare_sampling_and_plot():
    # Load config
    load_config("sample_config.yaml")
    cfg = get_config()
    prep_cfg = cfg.get("preprocessing", {})
    samp_cfg = cfg.get("sampling", {})

    in_root = Path(prep_cfg.get("peptidereactor_path", "./data/peptidereactor/"))
    out_root = Path(samp_cfg.get("peptidereactor_out_path", "./outputs/peptidereactor"))
    analysis_dir = Path(
        samp_cfg.get("analysis_out_path", "./outputs/peptidereactor/analysis")
    )
    analysis_dir.mkdir(parents=True, exist_ok=True)

    if not in_root.exists():
        raise FileNotFoundError(f"Input root (original H5) does not exist: {in_root}")
    if not out_root.exists():
        raise FileNotFoundError(f"Output root (sampled H5) does not exist: {out_root}")

    printv(f"Original H5 root: {in_root}", "info")
    printv(f"Sampled  H5 root: {out_root}", "info")
    printv(f"Analysis output: {analysis_dir}", "info")

    sampled_files = sorted(out_root.rglob("*.h5"))
    if not sampled_files:
        printv(f"No sampled H5 files found under {out_root}.", "warning")
        return

    # Strategy names as they appear in filenames
    strategies = [
        "random",
        "decoy",
        "spy",
        "class_posterior",
        "centroid",
        "ocsvm",
        "iforest",
        "self_training",
        "nnpu",
    ]

    # Global aggregates (over EVERYTHING; kept for logging/debug purposes)
    total_true_pos_global = 0
    total_true_neg_global = 0
    total_sampled_pos_global = 0
    total_sampled_neg_global = 0

    # Per-file rows for detailed CSV
    rows = []

    printv("\n===== Comparing sampling vs. true labels =====\n", "info")

    for h5_sample in sampled_files:
        rel_path = h5_sample.relative_to(out_root)
        rel_dir = rel_path.parent
        stem = rel_path.stem

        base_stem, strategy, param_suffix, embedding = _parse_strategy_and_params(stem, strategies)
        if base_stem is None:
            printv(f"[SKIP] Could not parse strategy from filename: {h5_sample}", "debug")
            continue

        # Use an explicit param_config string; empty => "default"
        param_config = param_suffix if param_suffix else "default"

        orig_h5 = in_root / rel_dir / f"{base_stem}.h5"
        if not orig_h5.exists():
            printv(
                f"[SKIP] Original H5 not found for {h5_sample} → expected: {orig_h5}",
                "warning",
            )
            continue

        printv(f"\n--- File pair ---", "info")
        printv(f"Original: {orig_h5}", "info")
        printv(f"Sampled : {h5_sample}  (strategy: {strategy}, config: {param_config})", "info")

        with h5py.File(orig_h5, "r") as hf_orig, h5py.File(h5_sample, "r") as hf_samp:
            y_orig = hf_orig["y"][:]           # true labels
            y_samp = hf_samp["y"][:]           # sampled P/RN
            orig_idx = hf_samp["orig_idx"][:]  # mapping into original

        N_orig = len(y_orig)
        true_pos = int((y_orig == 1).sum())
        true_neg = int((y_orig == 0).sum())

        N_samp = len(y_samp)
        sampled_pos = int((y_samp == 1).sum())
        sampled_neg = int((y_samp == 0).sum())

        total_true_pos_global += true_pos
        total_true_neg_global += true_neg
        total_sampled_pos_global += sampled_pos
        total_sampled_neg_global += sampled_neg

        printv(f"Original (true): N={N_orig}, Pos={true_pos}, Neg={true_neg}", "info")
        printv(f"Sampled        : N={N_samp}, Pos={sampled_pos}, Neg/RN={sampled_neg}", "info")

        counts = _compute_counts(y_orig, y_samp, orig_idx)
        tn_rn = counts["tn_rn"]
        fn_rn = counts["fn_rn"]
        tp_pos = counts["tp_pos"]
        fp_pos = counts["fp_pos"]

        printv("Quality of RN selection:", "info")
        printv(f"  RN true negatives (TN_RN): {tn_rn}", "info")
        printv(f"  RN false negatives (FN_RN, true positives used as RN): {fn_rn}", "info")
        printv(f"  Positives in sample: TP={tp_pos}, FP={fp_pos}", "info")

        # Which original indices were never used at all?
        all_idx = np.arange(len(y_orig))
        mask_kept = np.zeros_like(all_idx, dtype=bool)
        mask_kept[orig_idx] = True

        dropped_neg = int(np.sum((y_orig == 0) & (~mask_kept)))
        dropped_pos = int(np.sum((y_orig == 1) & (~mask_kept)))

        # Per-file metrics
        rn_precision = tn_rn / (tn_rn + fn_rn) if (tn_rn + fn_rn) > 0 else 1.0
        rn_neg_recall = tn_rn / true_neg if true_neg > 0 else 0.0
        dropped_neg_frac = dropped_neg / true_neg if true_neg > 0 else 0.0

        # Confusion-matrix–style fractions (per file)
        tn_rn_frac_true_neg = tn_rn / true_neg if true_neg > 0 else 0.0
        fn_rn_frac_true_pos = fn_rn / true_pos if true_pos > 0 else 0.0
        fp_pos_frac_true_neg = fp_pos / true_neg if true_neg > 0 else 0.0
        tp_pos_frac_true_pos = tp_pos / true_pos if true_pos > 0 else 0.0

        printv(f"  RN precision (fraction of true negatives among RN): {rn_precision:.4f}", "info")
        printv(f"  RN recall   (fraction of all true negatives chosen as RN): {rn_neg_recall:.4f}", "info")
        printv(f"  Not used in sample: true_neg={dropped_neg}, true_pos={dropped_pos}", "info")

        # Store per-file row
        rows.append([
            str(rel_dir),
            base_stem,
            strategy,
            param_config,
            N_orig,
            true_pos,
            true_neg,
            N_samp,
            sampled_pos,
            sampled_neg,
            tn_rn,
            fn_rn,
            tp_pos,
            fp_pos,
            rn_precision,
            rn_neg_recall,
            dropped_neg,
            dropped_pos,
            dropped_neg_frac,
            tn_rn_frac_true_neg,
            fn_rn_frac_true_pos,
            fp_pos_frac_true_neg,
            tp_pos_frac_true_pos,
        ])

    # Global summary (over EVERYTHING, not per config)
    printv("\n===== Global summary over all files & strategies =====", "info")
    printv(f"Total true: Pos={total_true_pos_global}, Neg={total_true_neg_global}", "info")
    printv(f"Total sampled: Pos={total_sampled_pos_global}, Neg/RN={total_sampled_neg_global}", "info")

    # CSV report (per file, per strategy, per param_config)
    if not rows:
        printv("No file pairs compared, no CSV/plots generated.", "warning")
        return

    csv_path = analysis_dir / "sampling_true_label_comparison_per_file.csv"
    header = [
        "dataset_dir",
        "base_name",
        "strategy",
        "param_config",
        "N_orig",
        "true_pos",
        "true_neg",
        "N_sampled",
        "sampled_pos",
        "sampled_neg",
        "RN_TN",
        "RN_FN",
        "TP_pos",
        "FP_pos",
        "RN_precision",
        "RN_neg_recall",
        "dropped_true_neg",
        "dropped_true_pos",
        "dropped_neg_frac",
        "TN_RN_frac_true_neg",
        "FN_RN_frac_true_pos",
        "FP_pos_frac_true_neg",
        "TP_pos_frac_true_pos",
    ]

    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    printv(f"Per-file CSV report saved to: {csv_path}", "info")

    # ------------------------------------------------------------------
    # Build ROC plots:
    #   - Use ALL problems (no "first problem" restriction)
    #   - Average metrics over all problems for each (strategy, q_rn)
    #   - Save ONE PNG per strategy
    # ------------------------------------------------------------------
    df = pd.read_csv(csv_path)

    # Extract q_rn from param_config strings
    df["q_rn"] = df["param_config"].apply(_extract_q_rn)

    # Keep only rows where q_rn could be parsed
    df_q = df.dropna(subset=["q_rn"]).copy()
    if df_q.empty:
        printv("No q_rn variants found in per-file CSV; no ROC plots generated.", "warning")
        return

    # Average the relevant fractions over all problems for each (strategy, q_rn)
    grouped = (
        df_q.groupby(["strategy", "q_rn"], as_index=False)
        .agg({
            "FN_RN_frac_true_pos": "mean",
            "TN_RN_frac_true_neg": "mean",
        })
    )

    # For convenience, list strategies that actually have q_rn values
    strategies_for_plot = sorted(grouped["strategy"].unique())

    printv(
        "Generating negative ROC plots averaged over all problems, "
        "one PNG per strategy.",
        "info",
    )

    for strat in strategies_for_plot:
        df_s = grouped[grouped["strategy"] == strat].copy()
        if df_s.empty:
            continue

        # Sort by q_rn for nicer ordering / connecting lines
        df_s.sort_values("q_rn", inplace=True)

        xs = df_s["FN_RN_frac_true_pos"].values
        ys = df_s["TN_RN_frac_true_neg"].values
        q_vals = df_s["q_rn"].values

        fig, ax = plt.subplots(figsize=(6, 6))

        # Plot the averaged curve for this strategy
        ax.plot(xs, ys, marker="o", linestyle="-", label=strat)

        # Annotate each point with q_rn
        for x, y, q in zip(xs, ys, q_vals):
            ax.annotate(
                f"q={q:.3f}",
                (x, y),
                textcoords="offset points",
                xytext=(3, 3),
                fontsize=7,
            )

        ax.set_xlabel(
            "FN_RN_frac_true_pos\n"
            "(fraction of true positives incorrectly used as RN, averaged)"
        )
        ax.set_ylabel(
            "TN_RN_frac_true_neg\n"
            "(fraction of true negatives correctly recovered as RN, averaged)"
        )
        ax.set_title(
            "Negative ROC (averaged over all problems)\n"
            f"Strategy: {strat}"
        )
        ax.grid(True, linestyle="--", linewidth=0.5)
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.legend(title="Strategy", fontsize=8)

        fig.tight_layout()
        roc_path = analysis_dir / f"sampling_negative_ROC_{strat}_avg.png"
        fig.savefig(roc_path, dpi=200)
        plt.close(fig)

        printv(f"Negative ROC plot (averaged, strategy={strat}) saved: {roc_path}", "info")


if __name__ == "__main__":
    # Direct script call
    compare_sampling_and_plot()
