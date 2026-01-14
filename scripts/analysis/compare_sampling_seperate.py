from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
import pandas as pd

import sys

_project_root = Path(__file__).resolve().parents[2]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))
from scripts.helpers.config_loader import load_config, get_config
from scripts.helpers.helpers import printv, log_time
import re
import h5py
import math
import matplotlib

#!/usr/bin/env python3

# New helper block: read all sampled H5 files, extract hide factor, tn_recall and fn_rate,
# and produce two sets of boxplots:
#  1) For each hide value: boxplot per strategy where each box shows distribution across problems
#     (each problem value is the mean over runs / files for that problem/strategy at that hide).
#  2) For each problem: boxplot per strategy where each box shows distribution across hide values
#     (values are the metric observed for that problem/strategy at different hides).
#
# This block runs when executed as a script and exits afterwards to avoid running the original
# bottom "__main__" code that was present in the file.

matplotlib.use("Agg")  # non-interactive backend for scripts
import matplotlib.pyplot as plt

def _parse_strategy_and_params(stem: str, strategies):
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
            base_stem = prefix.rstrip("_")
            param_suffix = rest.lstrip("_")
            return base_stem, strat, param_suffix, embedding
    return None, None, None

def _compute_counts(y_orig, y_samp, orig_idx):
    y_true = y_orig[orig_idx].astype(int)
    y_pred = y_samp.astype(int)
    rn_mask = y_pred == 0   # RN
    pos_mask = y_pred == 1  # positive in sample
    tn_rn = int(np.sum((y_true == 0) & rn_mask))
    fn_rn = int(np.sum((y_true == 1) & rn_mask))
    tp_pos = int(np.sum((y_true == 1) & pos_mask))
    fp_pos = int(np.sum((y_true == 0) & pos_mask))
    return {"tn_rn": tn_rn, "fn_rn": fn_rn, "tp_pos": tp_pos, "fp_pos": fp_pos}

def _parse_hide_from_stem(stem: str):
    m = re.search(r"hide(?P<v>\d+(?:\.\d+)?)", stem)
    if not m:
        return None
    raw = m.group("v")
    try:
        if "." in raw:
            return float(raw)
        if len(raw) == 2 and raw[0] == "0":
            return float("0." + raw[1])
        ival = int(raw)
        if 1 <= ival <= 100:
            return ival / 100.0 if ival > 1 else float(ival)
        return float(ival)
    except Exception:
        return None

def _boxplot_strategies(data_by_strategy: dict, out_path: Path, ylabel: str, title: str, label_fs: int = 8):
    strategies = list(data_by_strategy.keys())
    data = [np.array(data_by_strategy[s], dtype=float) for s in strategies]
    # replace empty arrays with nan to avoid matplotlib complaining
    data = [d if d.size else np.array([np.nan]) for d in data]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot(data,tick_labels=strategies, showfliers=True)
    ax.set_xticklabels(strategies, rotation=45, ha="right", fontsize=label_fs)
    ax.set_ylabel(ylabel, fontsize=label_fs)
    ax.set_title(title, fontsize=label_fs + 2)
    ax.tick_params(axis="y", labelsize=label_fs)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    printv(f"Plot saved: {out_path}", "info")


if __name__ == "__main__":
    # load config (best-effort) to find in/out roots
    try:
        load_config("sample_config.yaml")
        cfg = get_config()
    except Exception:
        cfg = {}

    prep_cfg = cfg.get("preprocessing", {}) if isinstance(cfg, dict) else {}
    samp_cfg = cfg.get("sampling", {}) if isinstance(cfg, dict) else {}

    in_root = Path(prep_cfg.get("peptidereactor_path", "./data/peptidereactor/"))
    out_root = Path(samp_cfg.get("peptidereactor_out_path", "./outputs/peptidereactor"))
    perf_dir = out_root / "analysis_boxplots_reworked"
    perf_dir.mkdir(parents=True, exist_ok=True)

    if not out_root.exists():
        printv(f"No sampled H5 files found at {out_root}", "warning")
        sys.exit(0)

    sampled_files = sorted(out_root.rglob("*.h5"))
    if not sampled_files:
        printv(f"No sampled H5 files found under {out_root}.", "warning")
        sys.exit(0)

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

    rows = []
    for h5_sample in sampled_files:
        try:
            rel_path = h5_sample.relative_to(out_root)
        except Exception:
            rel_path = h5_sample
        rel_dir = rel_path.parent
        stem = rel_path.stem

        base_stem, strategy, param_suffix, embedding = _parse_strategy_and_params(stem, strategies)
        if base_stem is None:
            strategy = "unknown"
            base_stem = stem

        hide = _parse_hide_from_stem(stem)
        if hide is None:
            printv(f"[SKIP] Could not parse hide value from: {h5_sample}", "debug")
            continue

        orig_h5 = in_root / rel_dir / f"{base_stem}.h5"
        if not orig_h5.exists():
            printv(f"[SKIP] Original H5 not found for {h5_sample} -> expected {orig_h5}", "warning")
            continue

        try:
            with h5py.File(orig_h5, "r") as hf_orig, h5py.File(h5_sample, "r") as hf_samp:
                y_orig = hf_orig["y"][:]
                y_samp = hf_samp["y"][:]
                orig_idx = hf_samp["orig_idx"][:]
                fn_rate = hf_samp.attrs.get("fn_rate", None)
                tn_recall = hf_samp.attrs.get("tn_recall", None)
        except Exception as e:
            printv(f"[SKIP] Error reading H5 pair {orig_h5} / {h5_sample}: {e}", "warning")
            continue

        # Prefer using metrics stored in the sampled H5: tn_recall and fn_rate.
        # These may be scalars or arrays (per-run); take the mean when array-like.
        try:
            fn_rate_val = float(np.mean(fn_rate)) if np.size(fn_rate) else float("nan")
        except Exception:
            fn_rate_val = float("nan")
        try:
            tn_recall_val = float(np.mean(tn_recall)) if np.size(tn_recall) else float("nan")
        except Exception:
            tn_recall_val = float("nan")

        rows.append({
            "dataset_dir": str(rel_dir),
            "base_name": base_stem,
            "strategy": strategy,
            "hide": hide,
            "tn_recall": tn_recall_val,
            "fn_rate": fn_rate_val,
        })

    if not rows:
        printv("No valid H5 comparisons found; no plots generated.", "warning")
        sys.exit(0)

    df = pd.DataFrame(rows)
    # normalized hide label for folder names (e.g. hide0.050)
    df["hide_label"] = df["hide"].apply(lambda v: f"hide{v:.3f}".rstrip("0").rstrip("."))

    # 1) For each hide value: per-strategy boxplots across problems (use per-problem averages)
    hide_values = sorted(df["hide_label"].unique())
    for hide_label in hide_values:
        df_h = df[df["hide_label"] == hide_label].copy()
        if df_h.empty:
            continue
        out_sub = perf_dir / hide_label
        out_sub.mkdir(parents=True, exist_ok=True)

        # average per problem & strategy (use tn_recall and fn_rate)
        grp = df_h.groupby(["dataset_dir", "strategy"], as_index=False).agg({
            "tn_recall": "mean",
            "fn_rate": "mean",
        })

        strategies_for_plot = sorted(grp["strategy"].unique())

        # build dict strategy -> list of per-problem values
        tn_by_strategy = {s: grp[grp["strategy"] == s]["tn_recall"].tolist() for s in strategies_for_plot}
        fn_by_strategy = {s: grp[grp["strategy"] == s]["fn_rate"].tolist() for s in strategies_for_plot}

        _boxplot_strategies(
            tn_by_strategy,
            out_sub / f"tn_recall_box_by_strategy_avg_over_problems_{hide_label}.png",
            ylabel="tn_recall",
            title=f"tn_recall — {hide_label}",
        )
        _boxplot_strategies(
            fn_by_strategy,
            out_sub / f"fn_rate_box_by_strategy_avg_over_problems_{hide_label}.png",
            ylabel="fn_rate",
            title=f"fn_rate — {hide_label}",
        )

    # 2) For each problem: per-strategy boxplots across hide values (distribution over hides)
    problems = sorted(df["base_name"].unique())
    per_problem_dir = perf_dir / "by_problem"
    per_problem_dir.mkdir(parents=True, exist_ok=True)

    for problem in problems:
        df_p = df[df["base_name"] == problem].copy()
        if df_p.empty:
            continue
        out_sub = per_problem_dir / problem
        out_sub.mkdir(parents=True, exist_ok=True)

        strategies_for_plot = sorted(df_p["strategy"].unique())

        # For each strategy, collect values across different hide labels (may be multiple files per hide)
        tn_by_strategy = {}
        fn_by_strategy = {}
        for s in strategies_for_plot:
            vals_tn = df_p[df_p["strategy"] == s].groupby("hide_label")["tn_recall"].mean().tolist()
            vals_fn = df_p[df_p["strategy"] == s].groupby("hide_label")["fn_rate"].mean().tolist()
            tn_by_strategy[s] = vals_tn
            fn_by_strategy[s] = vals_fn

        _boxplot_strategies(
            tn_by_strategy,
            out_sub / f"tn_recall_box_by_strategy_across_hides_{problem}.png",
            ylabel="tn_recall",
            title=f"{problem} — tn_recall (across hides)",
        )
        _boxplot_strategies(
            fn_by_strategy,
            out_sub / f"fn_rate_box_by_strategy_across_hides_{problem}.png",
            ylabel="fn_rate",
            title=f"{problem} — fn_rate (across hides)",
        )

    printv(f"Boxplots saved to: {perf_dir}", "info")
    # stop further execution of the original script body
    sys.exit(0)

