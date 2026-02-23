#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys
import re
import numpy as np
import pandas as pd
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import seaborn as sns


# -----------------------------
# Plot helpers (Seaborn violin)
# -----------------------------
def _save_violinplot(
    df_long: pd.DataFrame,
    out_path: Path,
    x: str,
    y: str,
    ylabel: str,
    title: str,
    label_fs: int = 8,
) -> None:
    """
    Expects df_long to have at least columns [x, y].
    Produces a violin plot with a small box (inner="box") for readability.
    """
    if df_long.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 4))

    # Violin with an embedded mini-boxplot
    sns.violinplot(
        data=df_long,
        x=x,
        y=y,
        ax=ax,
        inner="box",
        cut=0,          # don't extend beyond observed range
        scale="width",  # comparable widths
        linewidth=1,
    )

    ax.set_xlabel("")
    ax.set_ylabel(ylabel, fontsize=label_fs)
    ax.set_title(title, fontsize=label_fs + 2)
    ax.tick_params(axis="y", labelsize=label_fs)

    # Rotate x labels for readability
    for tick in ax.get_xticklabels():
        tick.set_rotation(45)
        tick.set_ha("right")
        tick.set_fontsize(label_fs)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _parse_ph_tag_to_float(ph_tag: str) -> float | None:
    # ph_00 -> 0.00, ph_10 -> 0.10
    m = re.fullmatch(r"ph_(\d{2})", ph_tag)
    if not m:
        return None
    return int(m.group(1)) / 100.0


# -----------------------------
# Collection
# -----------------------------
def collect_rows_res64(out_root: Path) -> pd.DataFrame:
    """
    Walks all .h5 files under out_root and extracts metrics ONLY from:
      /ph_xx/res_64

    Produces a row per (problem, sampler, ph_tag, file) with metrics from attrs.
    """
    h5_files = sorted(out_root.rglob("*.h5"))
    if not h5_files:
        return pd.DataFrame()

    rows: list[dict] = []

    for h5_path in h5_files:
        try:
            with h5py.File(h5_path, "r") as hf:
                sampler = str(hf.attrs.get("sampler", "unknown"))
                encoding = str(hf.attrs.get("encoding", "unknown"))

                source_h5 = hf.attrs.get("source_h5", "")
                try:
                    problem = Path(str(source_h5)).name if source_h5 else h5_path.stem
                except Exception:
                    problem = h5_path.stem

                for ph_tag in hf.keys():
                    if not isinstance(ph_tag, str) or not ph_tag.startswith("ph_"):
                        continue

                    ph_val = _parse_ph_tag_to_float(ph_tag)
                    if ph_val is None:
                        continue

                    grp_ph = hf[ph_tag]
                    if not isinstance(grp_ph, h5py.Group):
                        continue

                    # only res_64
                    if "res_64" not in grp_ph:
                        continue

                    leaf = grp_ph["res_64"]
                    if not isinstance(leaf, h5py.Group):
                        continue

                    def _get_float_attr(name: str) -> float:
                        v = leaf.attrs.get(name, np.nan)
                        try:
                            return float(np.mean(v)) if np.size(v) else float("nan")
                        except Exception:
                            return float("nan")

                    rows.append(
                        {
                            "out_h5": str(h5_path),
                            "problem": problem,
                            "sampler": sampler,
                            "encoding": encoding,
                            "leaf": "res_64",
                            "pos_hidden": float(ph_val),
                            "ph_tag": ph_tag,
                            "tn_recall": _get_float_attr("tn_recall"),
                            "fn_rate": _get_float_attr("fn_rate"),
                            "tn_rate": _get_float_attr("tn_rate"),
                        }
                    )

        except Exception as e:
            print(f"[SKIP] {h5_path}: {e}", file=sys.stderr)
            continue

    df = pd.DataFrame(rows)

    # If you want *only* FCGR runs, enforce it here:
    if not df.empty:
        df = df[df["encoding"] == "fcgr"].copy()

    return df


# -----------------------------
# Plotting (Seaborn violin)
# -----------------------------
def make_plots(df: pd.DataFrame, perf_dir: Path) -> None:
    if df.empty:
        print("[warn] No rows collected; nothing to plot.")
        return

    perf_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------
    # (1) For each ph: violin across problems per sampler
    # values = per-problem mean (if duplicates exist)
    # -------------------------
    for ph_tag in sorted(df["ph_tag"].unique()):
        df_h = df[df["ph_tag"] == ph_tag].copy()
        if df_h.empty:
            continue

        # average per (problem, sampler) in case multiple files/runs exist
        grp = (
            df_h.groupby(["problem", "sampler"], as_index=False)
            .agg({"tn_recall": "mean", "fn_rate": "mean"})
        )

        out_sub = perf_dir / "by_ph" / ph_tag

        # tn_recall violin by sampler
        _save_violinplot(
            df_long=grp.dropna(subset=["tn_recall"]),
            out_path=out_sub / f"tn_recall_violin_by_sampler_across_problems_{ph_tag}_res64.png",
            x="sampler",
            y="tn_recall",
            ylabel="tn_recall",
            title=f"res_64 — tn_recall — {ph_tag} (across problems)",
        )

        # fn_rate violin by sampler
        _save_violinplot(
            df_long=grp.dropna(subset=["fn_rate"]),
            out_path=out_sub / f"fn_rate_violin_by_sampler_across_problems_{ph_tag}_res64.png",
            x="sampler",
            y="fn_rate",
            ylabel="fn_rate",
            title=f"res_64 — fn_rate — {ph_tag} (across problems)",
        )

    # -------------------------
    # (2) For each problem: violin across ph values per sampler
    # values = per-ph mean (if duplicates exist)
    # -------------------------
    by_problem_dir = perf_dir / "by_problem"
    for problem in sorted(df["problem"].unique()):
        df_p = df[df["problem"] == problem].copy()
        if df_p.empty:
            continue

        # mean per (sampler, ph_tag) then distribution across ph levels per sampler
        grp = (
            df_p.groupby(["sampler", "ph_tag"], as_index=False)
            .agg({"tn_recall": "mean", "fn_rate": "mean"})
        )

        out_sub = by_problem_dir / problem

        _save_violinplot(
            df_long=grp.dropna(subset=["tn_recall"]),
            out_path=out_sub / f"tn_recall_violin_by_sampler_across_ph_{problem}_res64.png",
            x="sampler",
            y="tn_recall",
            ylabel="tn_recall",
            title=f"res_64 — {problem} — tn_recall (across ph)",
        )

        _save_violinplot(
            df_long=grp.dropna(subset=["fn_rate"]),
            out_path=out_sub / f"fn_rate_violin_by_sampler_across_ph_{problem}_res64.png",
            x="sampler",
            y="fn_rate",
            ylabel="fn_rate",
            title=f"res_64 — {problem} — fn_rate (across ph)",
        )


if __name__ == "__main__":
    # where the NEW sampler H5 outputs live
    out_root = Path("./outputs/peptidereactor")
    perf_dir = out_root / "analysis_violinplots_res64_only"

    df = collect_rows_res64(out_root)
    if df.empty:
        print(f"[warn] No valid res_64 groups found under: {out_root}")
        sys.exit(0)

    # Save extracted metrics for debugging / sanity checks
    perf_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(perf_dir / "extracted_metrics_res64.csv", index=False)

    make_plots(df, perf_dir)
    print(f"[info] Violin plots saved to: {perf_dir}")