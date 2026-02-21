#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Iterable, Any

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


def iter_res_groups(ph_group: h5py.Group) -> Iterable[Tuple[int, h5py.Group]]:
    # /ph_XX/res_16, /ph_XX/res_32, ...
    for k in ph_group.keys():
        if not isinstance(k, str):
            continue
        if k.startswith("res_") and isinstance(ph_group[k], h5py.Group):
            try:
                res = int(k.split("_", 1)[1])
            except Exception:
                continue
            yield res, ph_group[k]


def load_indices(res_group: h5py.Group) -> Tuple[np.ndarray, np.ndarray]:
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
    sel_neg = (y_assigned == 0)

    n_true_neg_full = float(np.sum(y_true_full == 0))
    n_neg_sel = int(np.sum(sel_neg))
    n_pos_sel = int(np.sum(y_assigned == 1))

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
# Discovery (your exact layout)
# ----------------------------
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


def find_combined_outputs(problem_dir: Path, encoding: str, mode: str) -> List[Path]:
    """
    Example:
      aip_aippred_fcgr_centroid_OPT_ALLPH_ALLRES_IDXONLY.h5
    So we match:
      *_{encoding}_*_ALLPH_ALLRES*.h5   (and OPT filter if requested)
    """
    enc_l = encoding.lower()
    out: List[Path] = []

    for p in sorted(problem_dir.glob("*.h5")):
        name_l = p.name.lower()

        if "allph_allres" not in name_l:
            continue
        if f"_{enc_l}_" not in name_l:
            continue

        is_opt = "_opt_allph_allres" in name_l
        is_nonopt = ("_allph_allres" in name_l) and (not is_opt)

        if mode == "opt" and not is_opt:
            continue
        if mode == "nonopt" and not is_nonopt:
            continue

        out.append(p)

    return out


def sampler_from_filename(filename: str, encoding: str) -> str:
    """
    Parse sampler token from:
      <problem>_<encoding>_<sampler>_ALLPH_ALLRES...
      <problem>_<encoding>_<sampler>_OPT_ALLPH_ALLRES...
    We return a nice label, fallback to attrs if present elsewhere.
    """
    name = filename
    name_l = name.lower()
    enc_l = encoding.lower()

    # Split by _{encoding}_ to get remainder
    key = f"_{enc_l}_"
    if key not in name_l:
        return "unknown"

    # Keep original casing by using indices on original string
    i = name_l.index(key) + len(key)
    remainder = name[i:]  # starts at sampler...

    # sampler ends before _OPT_ALLPH... or _ALLPH...
    cut = None
    for marker in ["_OPT_ALLPH_ALLRES", "_ALLPH_ALLRES"]:
        j = remainder.upper().find(marker)
        if j != -1:
            cut = j
            break
    if cut is None:
        return remainder.replace(".h5", "")

    sampler = remainder[:cut]
    return sampler


# ----------------------------
# CSV + plotting
# ----------------------------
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


def plot_problem(rows: List[Dict[str, Any]], out_png: Path, title: str) -> None:
    """
    Columns = samplers
    Rows    = metrics
    Lines   = ph
    X axis  = categorical resolution ticks (exact labels)
    """
    out_png.parent.mkdir(parents=True, exist_ok=True)

    samplers = sorted({r["sampler"] for r in rows})
    ph_levels = sorted({int(r["ph"]) for r in rows})
    res_levels = sorted({int(r["res"]) for r in rows})

    x_pos = {res: i for i, res in enumerate(res_levels)}
    x_ticks = list(range(len(res_levels)))
    x_ticklabels = [str(r) for r in res_levels]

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

    bucket: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for r in rows:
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

    # legend once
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


def main() -> None:
    # ----------------------------
    # DEFAULT CONFIG (edit here)
    # ----------------------------
    OUT_ROOT = Path("outputs/peptidereactor/sampling")
    DATA_ROOT = Path("data")
    ENCODING = "fcgr"
    MODE = "any"          # "opt" | "nonopt" | "any"
    OUT_DIR = Path("combined_reports")

    PH_FILTER = None      # e.g. {0, 1, 5, 10}
    RES_FILTER = None     # e.g. {16, 32, 64, 128}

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

        # Find outputs
        combined_files = find_combined_outputs(problem_dir, ENCODING, MODE)
        if not combined_files:
            print(f"[skip] {problem}: no combined sampler outputs found")
            continue

        rows_problem: List[Dict[str, Any]] = []

        for h5_out in combined_files:
            try:
                with h5py.File(h5_out, "r") as hf:
                    sampler_name = str(hf.attrs.get("sampler", "")).strip()
                    if not sampler_name or sampler_name == "unknown":
                        sampler_name = sampler_from_filename(h5_out.name, ENCODING)

                    enc_name = str(hf.attrs.get("encoding", ENCODING))

                    for ph, ph_group in iter_ph_groups(hf):
                        if PH_FILTER is not None and ph not in PH_FILTER:
                            continue

                        for res, res_group in iter_res_groups(ph_group):
                            if RES_FILTER is not None and res not in RES_FILTER:
                                continue

                            orig_idx, y_assigned = load_indices(res_group)
                            m = compute_metrics(y_true_full, orig_idx, y_assigned)

                            rows_problem.append(
                                {
                                    "problem": problem,
                                    "orig_file": str(orig_h5),
                                    "file": h5_out.name,
                                    "sampler": sampler_name,
                                    "encoding": enc_name,
                                    "ph": int(ph),
                                    "res": int(res),
                                    **m,
                                }
                            )
            except Exception as e:
                print(f"[warn] {problem}: failed reading {h5_out.name}: {e}")
                continue

        if not rows_problem:
            print(f"[skip] {problem}: no rows produced")
            continue

        out_csv = OUT_DIR / f"{problem}_{ENCODING}_{MODE}_report.csv"
        out_png = OUT_DIR / f"{problem}_{ENCODING}_{MODE}_metrics.png"

        save_csv(rows_problem, out_csv)
        plot_problem(
            rows_problem,
            out_png,
            title=f"{problem} — sampling quality vs resolution (mode={MODE}, encoding={ENCODING})",
        )

        print(f"[ok] {problem}: wrote {out_csv}")
        print(f"[ok] {problem}: wrote {out_png}")

        all_rows.extend(rows_problem)

    if not all_rows:
        raise SystemExit("No results produced for any problem.")

    out_csv_all = OUT_DIR / f"ALLPROBLEMS_{ENCODING}_{MODE}_report.csv"
    save_csv(all_rows, out_csv_all)
    print(f"[ok] wrote {out_csv_all}")


if __name__ == "__main__":
    main()
