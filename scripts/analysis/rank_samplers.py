#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd


# ----------------------------
# CONFIG (edit if you want)
# ----------------------------
DEFAULT_ALLPROBLEMS_CSV = Path("combined_reports/ALLPROBLEMS_fcgr_any_report.csv")
OUT_DIR = Path("combined_reports")

# Robust score weights (change freely)
# Higher is better:
#   + worst tn_rate
#   + worst tn_recall
#   - worst fn_rate
#   - instability (std of worst tn_rate across problems)
W_TN = 1.00
W_RECALL = 0.20
W_FN = 0.20
W_STD = 0.50


def rank_samplers(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Ranking logic:
      1) For each (sampler, problem, ph): average metrics over resolutions.
      2) For each (sampler, problem): take worst-case over ph
            worst_tn_rate   = min over ph
            worst_tn_recall = min over ph
            worst_fn_rate   = max over ph
      3) Summarize across problems per sampler (mean + std).
      4) Compute robust_score for sorting.
    """
    required = {"sampler", "problem", "ph", "res", "tn_rate", "fn_rate", "tn_recall"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")

    # Step 1: collapse over resolutions
    agg = (
        df.groupby(["sampler", "problem", "ph"], as_index=False)
        .agg(
            tn_rate_mean=("tn_rate", "mean"),
            fn_rate_mean=("fn_rate", "mean"),
            tn_recall_mean=("tn_recall", "mean"),
            n_neg_sel_mean=("n_neg_sel", "mean"),
        )
    )

    # Step 2: worst-case over ph per problem
    worst_by_problem = (
        agg.groupby(["sampler", "problem"], as_index=False)
        .agg(
            worst_tn_rate=("tn_rate_mean", "min"),
            worst_tn_recall=("tn_recall_mean", "min"),
            worst_fn_rate=("fn_rate_mean", "max"),
            mean_n_neg_sel=("n_neg_sel_mean", "mean"),
        )
    )

    # Step 3: summarize across problems
    summary = (
        worst_by_problem.groupby("sampler", as_index=False)
        .agg(
            problems=("problem", "nunique"),
            mean_worst_tn_rate=("worst_tn_rate", "mean"),
            std_worst_tn_rate=("worst_tn_rate", "std"),
            mean_worst_fn_rate=("worst_fn_rate", "mean"),
            std_worst_fn_rate=("worst_fn_rate", "std"),
            mean_worst_tn_recall=("worst_tn_recall", "mean"),
            std_worst_tn_recall=("worst_tn_recall", "std"),
            mean_n_neg_sel=("mean_n_neg_sel", "mean"),
        )
    )

    # Also add overall averages (not worst-case) for context
    overall = (
        df.groupby("sampler", as_index=False)
        .agg(
            overall_tn_rate=("tn_rate", "mean"),
            overall_fn_rate=("fn_rate", "mean"),
            overall_tn_recall=("tn_recall", "mean"),
            overall_n_neg_sel=("n_neg_sel", "mean"),
        )
    )
    summary = summary.merge(overall, on="sampler", how="left")

    # Step 4: robust score
    summary["std_worst_tn_rate"] = summary["std_worst_tn_rate"].fillna(0.0)
    summary["robust_score"] = (
        W_TN * summary["mean_worst_tn_rate"]
        + W_RECALL * summary["mean_worst_tn_recall"]
        - W_FN * summary["mean_worst_fn_rate"]
        - W_STD * summary["std_worst_tn_rate"]
    )

    summary = summary.sort_values(["robust_score", "mean_worst_tn_rate"], ascending=False).reset_index(drop=True)
    summary.insert(0, "rank", np.arange(1, len(summary) + 1))

    return summary, worst_by_problem


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = DEFAULT_ALLPROBLEMS_CSV
    if not csv_path.exists():
        raise SystemExit(
            f"Cannot find {csv_path}. "
            f"Run compare_fcgr_resolutions.py first, or edit DEFAULT_ALLPROBLEMS_CSV."
        )

    df = pd.read_csv(csv_path)
    ranking, worst_by_problem = rank_samplers(df)

    out_rank = OUT_DIR / "sampler_ranking.csv"
    out_worst = OUT_DIR / "sampler_worstcase_by_problem.csv"
    ranking.to_csv(out_rank, index=False)
    worst_by_problem.to_csv(out_worst, index=False)

    # Print a compact view
    cols = [
        "rank", "sampler", "robust_score",
        "mean_worst_tn_rate", "mean_worst_fn_rate", "mean_worst_tn_recall",
        "std_worst_tn_rate", "problems"
    ]
    print("\n=== Sampler ranking (robust to unknown hide factor) ===")
    print(ranking[cols].to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(f"\n[ok] wrote {out_rank}")
    print(f"[ok] wrote {out_worst}")


if __name__ == "__main__":
    main()
