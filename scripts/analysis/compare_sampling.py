#!/usr/bin/env python3
"""
Compare sampling results against the true distribution (original H5)
and produce both CSV reports and plots.

Assumptions:
- Original HDF5: y ∈ {0,1}, 1 = true positive, 0 = true negative.
- Sampling:
    - Samplers treat all 0s as unlabeled during selection.
    - Sampled H5 files contain:
        - X: subset of examples
        - y: 1 = positive, 0 = used as negative (RN)
        - orig_idx: indices into the original file

Goal:
- Measure how well the sampling methods recover true negatives.
- Metrics per file & strategy + aggregated:
    - RN_precision: fraction of true negatives among RN
    - RN_neg_recall: fraction of all true negatives chosen as RN
    - dropped_true_neg: how many true negatives are not used at all
    - Confusion-matrix–style fractions:
        - TN_RN_frac_true_neg = RN_TN / true_neg
        - FN_RN_frac_true_pos = RN_FN / true_pos
        - FP_pos_frac_true_neg = FP_pos / true_neg
        - TP_pos_frac_true_pos = TP_pos / true_pos
- Additionally: plots comparing performance across datasets and strategies.
"""

from pathlib import Path
import numpy as np
import h5py
import csv
import pandas as pd
import matplotlib.pyplot as plt

from scripts.helpers.config_loader import load_config, get_config
from scripts.helpers.helpers import printv, log_time


def _suffix_match(stem: str, strategies):
    """
    Robustly detect strategy as a suffix in the filename stem.
    Examples:
      stem = 'acp_anticp_decoy'            -> ('acp_anticp', 'decoy')
      stem = 'acp_anticp_class_posterior'  -> ('acp_anticp', 'class_posterior')
    """
    for strat in strategies:
        suf = "_" + strat
        if stem.endswith(suf):
            base = stem[: -len(suf)]
            return base, strat
    return None, None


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

    # Strategy names as they appear as suffixes in filenames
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

    # Global aggregates
    total_true_pos = 0
    total_true_neg = 0
    total_sampled_pos = 0
    total_sampled_neg = 0

    total_tn_rn = 0
    total_fn_rn = 0
    total_tp_pos = 0
    total_fp_pos = 0
    total_dropped_neg = 0
    total_dropped_pos = 0

    rows = []

    printv("\n===== Comparing sampling vs. true labels =====\n", "info")

    for h5_sample in sampled_files:
        rel_path = h5_sample.relative_to(out_root)
        rel_dir = rel_path.parent
        stem = rel_path.stem

        base_stem, strategy = _suffix_match(stem, strategies)
        if base_stem is None:
            printv(f"[SKIP] Could not parse strategy from filename: {h5_sample}", "debug")
            continue

        orig_h5 = in_root / rel_dir / f"{base_stem}.h5"
        if not orig_h5.exists():
            printv(
                f"[SKIP] Original H5 not found for {h5_sample} → expected: {orig_h5}",
                "warning",
            )
            continue

        printv(f"\n--- File pair ---", "info")
        printv(f"Original: {orig_h5}", "info")
        printv(f"Sampled : {h5_sample}  (strategy: {strategy})", "info")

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

        total_true_pos += true_pos
        total_true_neg += true_neg
        total_sampled_pos += sampled_pos
        total_sampled_neg += sampled_neg

        printv(f"Original (true): N={N_orig}, Pos={true_pos}, Neg={true_neg}", "info")
        printv(f"Sampled        : N={N_samp}, Pos={sampled_pos}, Neg/RN={sampled_neg}", "info")

        counts = _compute_counts(y_orig, y_samp, orig_idx)
        tn_rn = counts["tn_rn"]
        fn_rn = counts["fn_rn"]
        tp_pos = counts["tp_pos"]
        fp_pos = counts["fp_pos"]

        total_tn_rn += tn_rn
        total_fn_rn += fn_rn
        total_tp_pos += tp_pos
        total_fp_pos += fp_pos

        # Which original indices were never used at all?
        all_idx = np.arange(len(y_orig))
        mask_kept = np.zeros_like(all_idx, dtype=bool)
        mask_kept[orig_idx] = True

        dropped_neg = int(np.sum((y_orig == 0) & (~mask_kept)))
        dropped_pos = int(np.sum((y_orig == 1) & (~mask_kept)))

        total_dropped_neg += dropped_neg
        total_dropped_pos += dropped_pos

        # Per-file metrics
        rn_precision = tn_rn / (tn_rn + fn_rn) if (tn_rn + fn_rn) > 0 else 1.0
        rn_neg_recall = tn_rn / true_neg if true_neg > 0 else 0.0
        dropped_neg_frac = dropped_neg / true_neg if true_neg > 0 else 0.0

        # Confusion-matrix–style fractions
        tn_rn_frac_true_neg = tn_rn / true_neg if true_neg > 0 else 0.0
        fn_rn_frac_true_pos = fn_rn / true_pos if true_pos > 0 else 0.0
        fp_pos_frac_true_neg = fp_pos / true_neg if true_neg > 0 else 0.0
        tp_pos_frac_true_pos = tp_pos / true_pos if true_pos > 0 else 0.0

        printv("Quality of RN selection:", "info")
        printv(f"  RN true negatives (TN_RN): {tn_rn}", "info")
        printv(f"  RN false negatives (FN_RN, true positives used as RN): {fn_rn}", "info")
        printv(f"  Positives in sample: TP={tp_pos}, FP={fp_pos}", "info")
        printv(f"  RN precision (fraction of true negatives among RN): {rn_precision:.4f}", "info")
        printv(f"  RN recall   (fraction of all true negatives chosen as RN): {rn_neg_recall:.4f}", "info")
        printv(f"  Not used in sample: true_neg={dropped_neg}, true_pos={dropped_pos}", "info")

        rows.append([
            str(rel_dir),
            base_stem,
            strategy,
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

    # Global summary
    printv("\n===== Global summary over all files & strategies =====", "info")
    printv(f"Total true: Pos={total_true_pos}, Neg={total_true_neg}", "info")
    printv(f"Total sampled: Pos={total_sampled_pos}, Neg/RN={total_sampled_neg}", "info")

    global_rn_precision = total_tn_rn / (total_tn_rn + total_fn_rn) if (total_tn_rn + total_fn_rn) > 0 else 1.0
    global_rn_neg_recall = total_tn_rn / total_true_neg if total_true_neg > 0 else 0.0

    printv("Global RN quality:", "info")
    printv(f"  TN_RN total (true negatives used as RN): {total_tn_rn}", "info")
    printv(f"  FN_RN total (true positives used as RN): {total_fn_rn}", "info")
    printv(f"  RN precision global: {global_rn_precision:.4f}", "info")
    printv(f"  RN recall   global: {global_rn_neg_recall:.4f}", "info")
    printv(f"  Not used in sample total: true_neg={total_dropped_neg}, true_pos={total_dropped_pos}", "info")

    # CSV report
    if not rows:
        printv("No file pairs compared, no CSV/plots generated.", "warning")
        return

    csv_path = analysis_dir / "sampling_true_label_comparison.csv"
    header = [
        "dataset_dir",
        "base_name",
        "strategy",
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

    printv(f"CSV report saved to: {csv_path}", "info")

    # Further aggregation using pandas
    df = pd.read_csv(csv_path)

    # Group by strategy and compute mean + std over datasets
    grouped = df.groupby("strategy").agg(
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

    printv("Aggregated statistics per strategy:", "info")
    printv(grouped.to_string(index=False), "info")

    # Save summary
    summary_csv = analysis_dir / "sampling_strategy_summary.csv"
    grouped.to_csv(summary_csv, index=False)
    printv(f"Summary saved to: {summary_csv}", "info")

    # ============= PLOTS =============

    # Common settings for label size so everything fits nicely
    label_fontsize = 8

    # Use only strategies actually present in the dataframe
    strategies_for_plot = sorted(df["strategy"].unique())

    # Helper for making boxplots for a given metric
    def _make_boxplot(metric_col, ylabel, title, filename):
        fig, ax = plt.subplots(figsize=(8, 4))

        data = [
            df[df["strategy"] == s][metric_col].values
            for s in strategies_for_plot
        ]

        ax.boxplot(
            data,
            labels=strategies_for_plot,
            showfliers=True,
        )

        ax.set_xticklabels(
            strategies_for_plot,
            rotation=45,
            ha="right",
            fontsize=label_fontsize,
        )
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(ylabel, fontsize=label_fontsize)
        ax.set_title(title, fontsize=label_fontsize + 2)
        ax.tick_params(axis="y", labelsize=label_fontsize)

        fig.tight_layout()
        out_path = analysis_dir / filename
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        printv(f"Plot saved: {out_path}", "info")

    # Confusion-matrix–style fractions: per-strategy boxplots
    _make_boxplot(
        metric_col="TN_RN_frac_true_neg",
        ylabel="TN_RN / true_neg",
        title="Fraction of true negatives recovered as RN",
        filename="sampling_TN_RN_frac_true_neg_boxplot.png",
    )

    _make_boxplot(
        metric_col="FN_RN_frac_true_pos",
        ylabel="FN_RN / true_pos",
        title="Fraction of true positives misclassified as RN",
        filename="sampling_FN_RN_frac_true_pos_boxplot.png",
    )

    _make_boxplot(
        metric_col="FP_pos_frac_true_neg",
        ylabel="FP_pos / true_neg",
        title="Fraction of true negatives misclassified as positive",
        filename="sampling_FP_pos_frac_true_neg_boxplot.png",
    )

    _make_boxplot(
        metric_col="TP_pos_frac_true_pos",
        ylabel="TP_pos / true_pos",
        title="Fraction of true positives kept as positive",
        filename="sampling_TP_pos_frac_true_pos_boxplot.png",
    )


if __name__ == "__main__":
    # Direct script call
    compare_sampling_and_plot()
