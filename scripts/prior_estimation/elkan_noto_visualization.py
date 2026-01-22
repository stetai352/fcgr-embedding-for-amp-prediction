#!/usr/bin/env python3
from __future__ import annotations

"""
Minimal Elkan–Noto visualization for the NEW qn-based JSON format (no pandas).

Expected peptidereactor JSON structure:
  runs -> [{problem, runs_by_qn:[{qn, pi_true_supervised, pi_hat, pi_hat_std, n_repeats, repeats:[...]}]}]

Plots saved into outdir (default: alongside JSON):
  1) mean_abs_error_vs_qn.png
  2) mean_bias_vs_qn.png
  3) mean_pi_std_vs_qn.png
  4) scatter_pi_hat_vs_pi_true_with_std.png

Usage:
  python3 scripts/prior_estimation/elkan_noto_visualization_qn.py --json outputs/peptidereactor/prior_estimation/pi_elkan_noto.json
  python3 ... --debug --safe-mpl
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# safe mpl mode must be set BEFORE importing matplotlib
def _maybe_enable_safe_mpl(safe_mpl: bool, debug: bool) -> None:
    if not safe_mpl:
        return
    here = Path(__file__).resolve().parent
    mplconfig = here / ".mplconfig"
    mplconfig.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(mplconfig))
    if debug:
        print(f"[safe-mpl] MPLBACKEND=Agg", flush=True)
        print(f"[safe-mpl] MPLCONFIGDIR={mplconfig}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Minimal Elkan–Noto plots for qn-based JSON (no pandas).")
    p.add_argument("--json", type=str, default=None, help="Path to pi_elkan_noto.json.")
    p.add_argument("--outdir", type=str, default=None, help="Output directory (default: alongside JSON).")
    p.add_argument("--dpi", type=int, default=160, help="DPI for saved figures.")
    p.add_argument("--debug", action="store_true", help="Verbose logs.")
    p.add_argument("--safe-mpl", action="store_true", help="Force Agg backend + local MPLCONFIGDIR.")
    return p.parse_args()


def default_json_path() -> Path:
    """
    Auto-locate:
      outputs/prior_estimation/pi_elkan_noto.json
      outputs/<dataset>/prior_estimation/pi_elkan_noto.json
    """
    here = Path(__file__).resolve().parent
    roots = [Path.cwd(), here] + list(here.parents)

    for root in roots:
        out = root / "outputs"
        if not out.exists():
            continue

        p1 = out / "prior_estimation" / "pi_elkan_noto.json"
        if p1.exists():
            return p1

        for ds in out.iterdir():
            if not ds.is_dir():
                continue
            p2 = ds / "prior_estimation" / "pi_elkan_noto.json"
            if p2.exists():
                return p2

    return Path.cwd() / "outputs" / "peptidereactor" / "prior_estimation" / "pi_elkan_noto.json"


def load_json(p: Path) -> Dict[str, Any]:
    if not p.exists():
        raise FileNotFoundError(f"JSON not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


# Mean record per (problem, qn):
# (problem, qn, pi_true, pi_hat_mean, pi_hat_std, n_repeats)
MeanRec = Tuple[str, float, float, float, float, int]


def flatten_qn_json(data: Dict[str, Any], debug: bool = False) -> List[MeanRec]:
    """
    Supports peptidereactor-style:
      runs -> [{problem, runs_by_qn:[{qn, pi_true_supervised, pi_hat, pi_hat_std, n_repeats}]}]
    """
    mean_recs: List[MeanRec] = []
    runs = data.get("runs", [])
    if debug:
        print(f"[debug] top-level runs: {len(runs)}", flush=True)

    for pr_i, pr in enumerate(runs):
        if not isinstance(pr, dict):
            continue
        if "runs_by_qn" not in pr:
            continue

        problem = str(pr.get("problem", f"problem_{pr_i}"))
        rb = pr.get("runs_by_qn", [])
        if debug:
            print(f"[debug] {problem}: runs_by_qn={len(rb)}", flush=True)

        for run in rb:
            if not isinstance(run, dict):
                continue
            qn = float(run.get("qn", np.nan))
            pi_true = float(run.get("pi_true_supervised", np.nan))
            pi_hat = float(run.get("pi_hat", np.nan))
            pi_hat_std = float(run.get("pi_hat_std", np.nan))
            n_repeats = int(run.get("n_repeats", 0) or 0)

            if np.isfinite(qn) and np.isfinite(pi_true) and np.isfinite(pi_hat):
                mean_recs.append((problem, qn, pi_true, pi_hat, pi_hat_std, n_repeats))

    if not mean_recs:
        raise RuntimeError("No (problem, qn) records found. Does your JSON contain runs_by_qn with qn/pi_hat fields?")
    return mean_recs


def unique_sorted(xs: List[float]) -> List[float]:
    return sorted(set(xs))


def mean_ci95(vals: np.ndarray) -> Tuple[float, float]:
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.nan, np.nan
    m = float(vals.mean())
    s = float(vals.std(ddof=1)) if vals.size >= 2 else 0.0
    ci = 1.96 * (s / np.sqrt(max(vals.size, 1)))
    return m, float(ci)


def group_by_qn(mean_recs: List[MeanRec]) -> Dict[float, List[MeanRec]]:
    out: Dict[float, List[MeanRec]] = {}
    for r in mean_recs:
        out.setdefault(r[1], []).append(r)
    return out


def savefig(fig, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


def plot_mean_abs_error_vs_qn(mean_recs: List[MeanRec], outpath: Path, dpi: int) -> None:
    import matplotlib.pyplot as plt
    by_qn = group_by_qn(mean_recs)
    qns = unique_sorted(list(by_qn.keys()))

    ys, yerr = [], []
    for qn in qns:
        vals = np.array([abs(r[3] - r[2]) for r in by_qn[qn]], dtype=float)
        m, ci = mean_ci95(vals)
        ys.append(m)
        yerr.append(ci)

    fig = plt.figure()
    plt.errorbar(qns, ys, yerr=yerr, marker="o")
    plt.xlabel("qn (fraction of positives moved to unlabeled)")
    plt.ylabel("Mean |π̂ − π_true| across problems")
    plt.title("Elkan–Noto: mean absolute error vs qn (CI95 across problems)")
    plt.grid(True, alpha=0.3)
    savefig(fig, outpath, dpi)


def plot_mean_bias_vs_qn(mean_recs: List[MeanRec], outpath: Path, dpi: int) -> None:
    import matplotlib.pyplot as plt
    by_qn = group_by_qn(mean_recs)
    qns = unique_sorted(list(by_qn.keys()))

    ys, yerr = [], []
    for qn in qns:
        vals = np.array([(r[3] - r[2]) for r in by_qn[qn]], dtype=float)
        m, ci = mean_ci95(vals)
        ys.append(m)
        yerr.append(ci)

    fig = plt.figure()
    plt.errorbar(qns, ys, yerr=yerr, marker="o")
    plt.axhline(0.0)
    plt.xlabel("qn (fraction of positives moved to unlabeled)")
    plt.ylabel("Mean bias (π̂ − π_true) across problems")
    plt.title("Elkan–Noto: mean bias vs qn (CI95 across problems)")
    plt.grid(True, alpha=0.3)
    savefig(fig, outpath, dpi)


def plot_mean_pi_std_vs_qn(mean_recs: List[MeanRec], outpath: Path, dpi: int) -> None:
    import matplotlib.pyplot as plt
    by_qn = group_by_qn(mean_recs)
    qns = unique_sorted(list(by_qn.keys()))

    ys, yerr = [], []
    for qn in qns:
        vals = np.array([r[4] for r in by_qn[qn]], dtype=float)  # pi_hat_std
        m, ci = mean_ci95(vals)
        ys.append(m)
        yerr.append(ci)

    fig = plt.figure()
    plt.errorbar(qns, ys, yerr=yerr, marker="o")
    plt.xlabel("qn (fraction of positives moved to unlabeled)")
    plt.ylabel("Mean std(π̂) across repeats (averaged over problems)")
    plt.title("Elkan–Noto: repeat uncertainty (π̂ std) vs qn (CI95 across problems)")
    plt.grid(True, alpha=0.3)
    savefig(fig, outpath, dpi)


def plot_scatter_pi_hat_vs_pi_true(mean_recs: List[MeanRec], outpath: Path, dpi: int, max_points: int = 4000) -> None:
    import matplotlib.pyplot as plt
    rs = mean_recs
    if len(rs) > max_points:
        step = max(1, len(rs) // max_points)
        rs = rs[::step]

    x = np.array([r[2] for r in rs], dtype=float)  # pi_true
    y = np.array([r[3] for r in rs], dtype=float)  # pi_hat_mean
    yerr = np.array([r[4] for r in rs], dtype=float)  # pi_hat_std

    fig = plt.figure()
    plt.errorbar(x, y, yerr=yerr, fmt="o", alpha=0.35, markersize=3, linewidth=0.7)
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("π_true")
    plt.ylabel("π̂ mean (± std across repeats)")
    plt.title("Elkan–Noto: π̂ vs π_true with repeat uncertainty")
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.05)
    plt.grid(True, alpha=0.3)
    savefig(fig, outpath, dpi)


def main() -> None:
    args = parse_args()
    _maybe_enable_safe_mpl(args.safe_mpl, args.debug)

    # import matplotlib only after safe-mpl env vars
    import matplotlib  # noqa: F401

    json_path = Path(args.json).resolve() if args.json else default_json_path().resolve()
    data = load_json(json_path)

    mean_recs = flatten_qn_json(data, debug=bool(args.debug))

    outdir = Path(args.outdir).resolve() if args.outdir else json_path.parent.resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    # plots
    plot_mean_abs_error_vs_qn(mean_recs, outdir / "mean_abs_error_vs_qn.png", dpi=args.dpi)
    plot_mean_bias_vs_qn(mean_recs, outdir / "mean_bias_vs_qn.png", dpi=args.dpi)
    plot_mean_pi_std_vs_qn(mean_recs, outdir / "mean_pi_std_vs_qn.png", dpi=args.dpi)
    plot_scatter_pi_hat_vs_pi_true(mean_recs, outdir / "scatter_pi_hat_vs_pi_true_with_std.png", dpi=args.dpi)

    print("\n[done] Saved plots:")
    for name in [
        "mean_abs_error_vs_qn.png",
        "mean_bias_vs_qn.png",
        "mean_pi_std_vs_qn.png",
        "scatter_pi_hat_vs_pi_true_with_std.png",
    ]:
        print(f"  - {outdir / name}")


if __name__ == "__main__":
    main()
