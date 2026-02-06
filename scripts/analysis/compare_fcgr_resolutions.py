#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Iterable

import h5py
import numpy as np
import matplotlib.pyplot as plt

try:
    import pandas as pd
except ImportError:
    pd = None


# ----------------------------
# IO helpers
# ----------------------------
def load_original_y(h5_in: Path, retries: int = 3, sleep_s: float = 1.0) -> np.ndarray:
    """
    Loads ground-truth y from the ORIGINAL H5.
    Includes a small retry loop to handle transient filesystem hiccups.
    """
    last_err: Optional[Exception] = None
    for i in range(retries):
        try:
            with h5py.File(h5_in, "r") as hf:
                if "y" not in hf:
                    raise KeyError(f"{h5_in} missing dataset 'y'")
                y = np.asarray(hf["y"][:]).astype(np.int8)
            bad = set(np.unique(y)) - {0, 1}
            if bad:
                raise ValueError(f"Original y must be 0/1, got unique: {np.unique(y)}")
            return y
        except Exception as e:
            last_err = e
            if i < retries - 1:
                time.sleep(sleep_s * (2 ** i))
            else:
                raise
    raise last_err  # pragma: no cover


def iter_ph_groups(hf: h5py.File) -> Iterable[Tuple[str, h5py.Group]]:
    """
    New structure (sampling.py):
      /ph_00/res_128/{orig_idx,y,seqs,(X optional)}
      /ph_01/res_128/...
    """
    for k in hf.keys():
        if isinstance(k, str) and k.startswith("ph_") and isinstance(hf[k], h5py.Group):
            yield k, hf[k]


def iter_res_groups(ph_group: h5py.Group) -> Iterable[Tuple[int, h5py.Group]]:
    """
    Inside ph group:
      res_16, res_32, ...
    """
    for k in ph_group.keys():
        if not isinstance(k, str):
            continue
        if k.startswith("res_") and isinstance(ph_group[k], h5py.Group):
            try:
                res = int(k.split("_", 1)[1])
            except Exception:
                continue
            yield res, ph_group[k]


def load_sampled_indices_from_group(res_group: h5py.Group) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reads (orig_idx, y) from one group (/ph_XX/res_RES).
    Works whether or not X was stored.
    """
    if "orig_idx" not in res_group or "y" not in res_group:
        raise KeyError("Group missing 'orig_idx' and/or 'y'")
    orig_idx = np.asarray(res_group["orig_idx"][:]).astype(np.int64)
    y_assigned = np.asarray(res_group["y"][:]).astype(np.int8)
    if len(orig_idx) != len(y_assigned):
        raise ValueError("orig_idx and y length mismatch")
    return orig_idx, y_assigned


# ----------------------------
# Metrics
# ----------------------------
def compute_metrics(y_true_full: np.ndarray, orig_idx: np.ndarray, y_assigned: np.ndarray) -> Dict[str, float]:
    """
    Evaluate RN subset (y_assigned==0) against original ground truth y (0/1).
    """
    y_true_selected = y_true_full[orig_idx]
    sel_pos = (y_assigned == 1)
    sel_neg = (y_assigned == 0)

    n_true_neg_full = float(np.sum(y_true_full == 0))
    n_neg_sel = int(np.sum(sel_neg))
    n_pos_sel = int(np.sum(sel_pos))

    if n_neg_sel == 0:
        return dict(
            n_total=int(len(orig_idx)),
            n_pos_sel=n_pos_sel,
            n_neg_sel=0,
            tn=0,
            fn=0,
            tn_rate=0.0,
            fn_rate=0.0,
            tn_recall=0.0,
        )

    neg_true = y_true_selected[sel_neg]
    tn = int(np.sum(neg_true == 0))
    fn = int(np.sum(neg_true == 1))

    tn_rate = tn / float(n_neg_sel)                               # RN purity
    fn_rate = fn / float(n_neg_sel)                               # RN contamination
    tn_recall = tn / n_true_neg_full if n_true_neg_full else 0.0   # TN coverage

    return dict(
        n_total=int(len(orig_idx)),
        n_pos_sel=n_pos_sel,
        n_neg_sel=n_neg_sel,
        tn=tn,
        fn=fn,
        tn_rate=float(tn_rate),
        fn_rate=float(fn_rate),
        tn_recall=float(tn_recall),
    )


# ----------------------------
# File discovery for "one problem at a time"
# ----------------------------
def discover_combined_outputs(
    out_dir: Path,
    problem_stem: str,
    encoding: str,
    mode: str,  # "opt" | "nonopt" | "any"
) -> List[Path]:
    """
    New filenames from main.py are like:
      <stem>_<encoding>_<sampler>_ALLPH_ALLRES[_IDXONLY].h5
      <stem>_<encoding>_<sampler>_OPT_ALLPH_ALLRES[_IDXONLY].h5

    We select only those matching the requested problem stem + encoding.
    """
    out: List[Path] = []
    enc_l = encoding.lower()
    stem_l = problem_stem.lower()

    for p in sorted(out_dir.glob("*.h5")):
        name_l = p.name.lower()
        if not name_l.startswith(stem_l + "_"):
            continue
        if f"_{enc_l}_" not in name_l:
            continue

        is_opt = "_opt_allph_allres" in name_l
        is_nonopt = "_allph_allres" in name_l and not is_opt

        if mode == "opt" and not is_opt:
            continue
        if mode == "nonopt" and not is_nonopt:
            continue

        out.append(p)
    return out


# ----------------------------
# CSV + plotting
# ----------------------------
def save_csv(rows: List[Dict], out_csv: Path) -> None:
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


def plot_combined(rows: List[Dict], out_png: Path, title: str) -> None:
    """
    Same combined view as before, but now:
      samplers = columns
      metrics = rows (tn_rate, fn_rate, tn_recall)
      lines = ph level (0..10) over resolution
    """
    out_png.parent.mkdir(parents=True, exist_ok=True)

    samplers = sorted({r["sampler"] for r in rows})
    ph_levels = sorted({r["ph"] for r in rows})  # integer percent (00..10)
    metrics = [
        ("tn_rate", "RN purity (tn_rate)"),
        ("fn_rate", "RN contamination (fn_rate)"),
        ("tn_recall", "TN recall (tn_recall)"),
    ]

    n_rows = len(metrics)
    n_cols = len(samplers)

    fig_w = max(10, 3.2 * n_cols)
    fig_h = max(8, 2.8 * n_rows)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)

    bucket: Dict[Tuple[str, int], List[Dict]] = {}
    for r in rows:
        bucket.setdefault((r["sampler"], r["ph"]), []).append(r)
    for k in list(bucket.keys()):
        bucket[k] = sorted(bucket[k], key=lambda x: x["res"])

    for col, sampler in enumerate(samplers):
        for row_i, (metric_key, metric_label) in enumerate(metrics):
            ax = axes[row_i][col]
            for ph in ph_levels:
                rr = bucket.get((sampler, ph), [])
                if not rr:
                    continue
                xs = [x["res"] for x in rr]
                ys = [x[metric_key] for x in rr]
                ax.plot(xs, ys, marker="o", label=f"ph{ph:02d}")

            ax.set_xscale("log")
            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3)
            if row_i == 0:
                ax.set_title(sampler)
            if col == 0:
                ax.set_ylabel(metric_label)
            if row_i == n_rows - 1:
                ax.set_xlabel("FCGR resolution (log)")

    handles, labels = None, None
    for ax in fig.axes:
        h, l = ax.get_legend_handles_labels()
        if h:
            handles, labels = h, l
            break
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(10, len(ph_levels)), frameon=False)

    fig.suptitle(title, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Analyze combined sampler outputs from the NEW H5 structure (/ph_XX/res_RES)."
    )
    ap.add_argument("--orig", required=True, type=Path, help="Original input H5 with ground-truth y (0/1).")
    ap.add_argument(
        "--out-dir",
        required=True,
        type=Path,
        help="Directory containing combined outputs for ONE problem (one stem) across samplers.",
    )
    ap.add_argument(
        "--stem",
        required=True,
        help="Problem stem (same as original file stem used in output names). Example: acp_anticp",
    )
    ap.add_argument("--encoding", default="fcgr", help="Encoding token in filenames (default: fcgr).")
    ap.add_argument(
        "--mode",
        choices=["opt", "nonopt", "any"],
        default="any",
        help="Which combined outputs to include (default: any).",
    )
    ap.add_argument(
        "--ph",
        default=None,
        help="Comma-separated pos-hidden levels to include (percent integers). Example: 0,1,5,10. Default: all found.",
    )
    ap.add_argument(
        "--res",
        default=None,
        help="Comma-separated resolutions to include. Example: 16,32,64,128. Default: all found.",
    )
    ap.add_argument("--out", default=Path("combined_out"), type=Path, help="Output directory (csv/png).")
    args = ap.parse_args()

    y_true_full = load_original_y(args.orig)

    # Filters
    ph_filter: Optional[set[int]] = None
    res_filter: Optional[set[int]] = None
    if args.ph is not None:
        ph_filter = {int(x.strip()) for x in args.ph.split(",") if x.strip()}
    if args.res is not None:
        res_filter = {int(x.strip()) for x in args.res.split(",") if x.strip()}

    combined_files = discover_combined_outputs(
        out_dir=args.out_dir,
        problem_stem=args.stem,
        encoding=args.encoding,
        mode=args.mode,
    )
    if not combined_files:
        raise SystemExit(
            f"No combined outputs found in {args.out_dir} for stem='{args.stem}', encoding='{args.encoding}', mode='{args.mode}'."
        )

    rows: List[Dict] = []
    for h5_out in combined_files:
        with h5py.File(h5_out, "r") as hf:
            sampler_name = str(hf.attrs.get("sampler", "unknown"))
            enc_name = str(hf.attrs.get("encoding", args.encoding))

            for ph_name, ph_group in iter_ph_groups(hf):
                # Prefer attribute pos_hidden if present; else parse ph_XX
                try:
                    ph_pct = int(ph_name.split("_", 1)[1])
                except Exception:
                    continue

                if ph_filter is not None and ph_pct not in ph_filter:
                    continue

                for res, res_group in iter_res_groups(ph_group):
                    if res_filter is not None and res not in res_filter:
                        continue

                    orig_idx, y_assigned = load_sampled_indices_from_group(res_group)
                    m = compute_metrics(y_true_full, orig_idx, y_assigned)

                    # nice to have: attrs tn_rate etc (if present)
                    tn_rate_attr = res_group.attrs.get("tn_rate", None)
                    fn_rate_attr = res_group.attrs.get("fn_rate", None)
                    tn_recall_attr = res_group.attrs.get("tn_recall", None)

                    rows.append(
                        {
                            "file": h5_out.name,
                            "sampler": sampler_name,
                            "encoding": enc_name,
                            "ph": ph_pct,
                            "res": int(res),
                            # computed
                            **m,
                            # attrs (optional)
                            "tn_rate_attr": float(tn_rate_attr) if tn_rate_attr is not None else np.nan,
                            "fn_rate_attr": float(fn_rate_attr) if fn_rate_attr is not None else np.nan,
                            "tn_recall_attr": float(tn_recall_attr) if tn_recall_attr is not None else np.nan,
                        }
                    )

    if not rows:
        raise SystemExit("No rows produced (filters too strict or files malformed).")

    args.out.mkdir(parents=True, exist_ok=True)
    out_csv = args.out / f"{args.stem}_{args.encoding}_{args.mode}_combined_report.csv"
    out_png = args.out / f"{args.stem}_{args.encoding}_{args.mode}_combined_metrics.png"

    save_csv(rows, out_csv)

    title = (
        f"Sampling quality vs FCGR resolution — stem={args.stem}, mode={args.mode} "
        f"(orig={args.orig.name})"
    )
    plot_combined(rows, out_png, title=title)

    print(f"[ok] wrote {out_csv}")
    print(f"[ok] wrote {out_png}")


if __name__ == "__main__":
    main()
