#!/usr/bin/env python3
from __future__ import annotations

"""
Elkan–Noto visualization for the *new JSON* format (repeats + std + calibration info).
No pandas (stdlib + numpy + matplotlib).

What it plots (saved into outdir):
  1) mean_abs_error_vs_hide.png
  2) mean_bias_vs_hide.png
  3) mean_pi_std_vs_hide.png                 (uncertainty across repeats)
  4) coverage_pi_true_vs_hide.png            (fraction where pi_true within mean ± 1.96*std)
  5) scatter_pi_hat_vs_pi_true_with_std.png  (per problem/hide, error bars in y)
  6) heatmap_abs_error.png                   (problem x hide using mean pi_hat)
  7) heatmap_pi_hat_std.png                  (problem x hide using pi_hat_std)

Usage:
  python3 scripts/prior_estimation/elkan_noto_visualization_newjson.py --debug --safe-mpl
  python3 ... --json outputs/peptidereactor/prior_estimation/pi_elkan_noto.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

START_T = time.perf_counter()


def ts() -> str:
    return f"{(time.perf_counter() - START_T):8.2f}s"


def log(msg: str, enabled: bool) -> None:
    if enabled:
        print(f"[{ts()}] {msg}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualize Elkan–Noto new JSON (repeats/std) without pandas.")
    p.add_argument("--json", type=str, default=None, help="Path to pi_elkan_noto.json.")
    p.add_argument("--outdir", type=str, default=None, help="Output directory (default: alongside JSON).")
    p.add_argument("--dpi", type=int, default=160, help="DPI for saved figures.")
    p.add_argument("--debug", action="store_true", help="Verbose checkpoints.")
    p.add_argument(
        "--safe-mpl",
        action="store_true",
        help="Force Agg backend + local MPLCONFIGDIR (avoids slow font cache on macOS/iCloud).",
    )
    return p.parse_args()


args = parse_args()
DEBUG = bool(args.debug)

log("Script start", DEBUG)
log(f"Python: {sys.version}", DEBUG)
log(f"CWD: {Path.cwd()}", DEBUG)
log(f"Script: {Path(__file__).resolve()}", DEBUG)

# safe mpl mode must be set BEFORE importing matplotlib
if args.safe_mpl:
    here = Path(__file__).resolve().parent
    mplconfig = here / ".mplconfig"
    mplconfig.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(mplconfig))
    log(f"[safe-mpl] MPLBACKEND=Agg", DEBUG)
    log(f"[safe-mpl] MPLCONFIGDIR={mplconfig}", DEBUG)

log("Importing numpy...", DEBUG)
import numpy as np

log("Importing matplotlib...", DEBUG)
t0 = time.perf_counter()
import matplotlib
import matplotlib.pyplot as plt
log(f"Imported matplotlib in {(time.perf_counter() - t0):.2f}s", DEBUG)

try:
    log(f"Matplotlib backend: {matplotlib.get_backend()}", DEBUG)
    log(f"Matplotlib config dir: {matplotlib.get_configdir()}", DEBUG)
    log(f"Matplotlib cache dir:  {matplotlib.get_cachedir()}", DEBUG)
except Exception as e:
    log(f"Could not query matplotlib dirs: {e}", DEBUG)


# ----------------------------- path helpers ----------------------------- #

def default_json_path() -> Path:
    """
    Auto-locate:
      outputs/prior_estimation/pi_elkan_noto.json
      outputs/<dataset>/prior_estimation/pi_elkan_noto.json  (e.g. peptidereactor)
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

    # helpful default error path
    return Path.cwd() / "outputs" / "peptidereactor" / "prior_estimation" / "pi_elkan_noto.json"


def load_json(p: Path) -> Dict[str, Any]:
    log(f"Loading JSON: {p}", DEBUG)
    if not p.exists():
        raise FileNotFoundError(f"JSON not found: {p}")
    t0 = time.perf_counter()
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    log(f"Loaded JSON in {(time.perf_counter() - t0):.2f}s", DEBUG)
    return data


# ----------------------------- new-format flatten ----------------------------- #
# We'll keep BOTH:
#  - mean record per (problem, hide) (uses pi_hat mean and pi_hat_std)
#  - repeat-level records (uses each repeat pi_hat)
MeanRec = Tuple[str, float, float, float, float, float]  # (problem, hide, pi_true, pi_hat_mean, pi_hat_std, n_repeats)
RepRec  = Tuple[str, float, float, float, int]           # (problem, hide, pi_true, pi_hat_rep, rep_idx)


def flatten_new_json(data: Dict[str, Any]) -> Tuple[List[MeanRec], List[RepRec]]:
    """
    Supports peptidereactor-style:
      runs -> [{problem, runs_by_hide:[{hide_pos_frac, pi_true_supervised, pi_hat, pi_hat_std, repeats:[...]}]}]
    """
    log("Flattening new-format records...", DEBUG)
    t0 = time.perf_counter()

    mean_recs: List[MeanRec] = []
    rep_recs: List[RepRec] = []

    runs = data.get("runs", [])
    log(f"Top-level runs: {len(runs)}", DEBUG)

    for pr_i, pr in enumerate(runs):
        if not (isinstance(pr, dict) and "runs_by_hide" in pr):
            continue

        problem = str(pr.get("problem", f"problem_{pr_i}"))
        rb = pr.get("runs_by_hide", [])
        log(f"  {problem}: runs_by_hide={len(rb)}", DEBUG)

        for run in rb:
            hide = float(run.get("hide_pos_frac", np.nan))
            pi_true = float(run.get("pi_true_supervised", np.nan))
            pi_hat = float(run.get("pi_hat", np.nan))

            # new fields may be missing for older files
            pi_hat_std = float(run.get("pi_hat_std", np.nan))
            n_repeats = int(run.get("n_repeats", 0) or 0)

            if np.isfinite(hide):
                mean_recs.append((problem, hide, pi_true, pi_hat, pi_hat_std, float(n_repeats)))

            reps = run.get("repeats", [])
            if isinstance(reps, list) and reps:
                for rr in reps:
                    rep_idx = int(rr.get("rep", -1))
                    pi_hat_rep = float(rr.get("pi_hat", np.nan))
                    if np.isfinite(hide) and np.isfinite(pi_hat_rep):
                        rep_recs.append((problem, hide, pi_true, pi_hat_rep, rep_idx))

    mean_recs = [r for r in mean_recs if np.isfinite(r[1])]
    rep_recs = [r for r in rep_recs if np.isfinite(r[1])]

    log(f"Mean records: {len(mean_recs)} | Rep records: {len(rep_recs)}", DEBUG)
    log(f"Flattened in {(time.perf_counter() - t0):.2f}s", DEBUG)
    return mean_recs, rep_recs


# ----------------------------- utils ----------------------------- #

def unique_sorted(xs: List[float]) -> List[float]:
    return sorted(set(xs))


def savefig(fig: plt.Figure, path: Path, dpi: int) -> None:
    log(f"Saving -> {path}", DEBUG)
    t0 = time.perf_counter()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    log(f"Saved in {(time.perf_counter() - t0):.2f}s", DEBUG)


def group_by_hide_mean(mean_recs: List[MeanRec]) -> Dict[float, List[MeanRec]]:
    out: Dict[float, List[MeanRec]] = {}
    for r in mean_recs:
        out.setdefault(r[1], []).append(r)
    return out


def mean_and_ci95(values: np.ndarray) -> Tuple[float, float]:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan, np.nan
    m = float(values.mean())
    s = float(values.std(ddof=1)) if values.size >= 2 else 0.0
    ci = 1.96 * (s / np.sqrt(max(values.size, 1)))
    return m, float(ci)


# ----------------------------- plots ----------------------------- #

def plot_mean_abs_error_vs_hide(mean_recs: List[MeanRec], outpath: Path, dpi: int) -> None:
    by_hide = group_by_hide_mean(mean_recs)
    hides = unique_sorted(list(by_hide.keys()))

    ys, yerr = [], []
    for h in hides:
        vals = np.array([abs(r[3] - r[2]) for r in by_hide[h]], dtype=float)  # |pi_hat_mean - pi_true|
        m, ci = mean_and_ci95(vals)
        ys.append(m)
        yerr.append(ci)

    fig = plt.figure()
    plt.errorbar(hides, ys, yerr=yerr, marker="o")
    plt.xlabel("Fraction of positives hidden")
    plt.ylabel("Mean |π̂ − π_true| across problems")
    plt.title("Elkan–Noto: mean absolute error vs hide (CI95 across problems)")
    plt.grid(True, alpha=0.3)
    savefig(fig, outpath, dpi)


def plot_mean_bias_vs_hide(mean_recs: List[MeanRec], outpath: Path, dpi: int) -> None:
    by_hide = group_by_hide_mean(mean_recs)
    hides = unique_sorted(list(by_hide.keys()))

    ys, yerr = [], []
    for h in hides:
        vals = np.array([(r[3] - r[2]) for r in by_hide[h]], dtype=float)  # bias
        m, ci = mean_and_ci95(vals)
        ys.append(m)
        yerr.append(ci)

    fig = plt.figure()
    plt.errorbar(hides, ys, yerr=yerr, marker="o")
    plt.axhline(0.0)
    plt.xlabel("Fraction of positives hidden")
    plt.ylabel("Mean bias (π̂ − π_true) across problems")
    plt.title("Elkan–Noto: mean bias vs hide (CI95 across problems)")
    plt.grid(True, alpha=0.3)
    savefig(fig, outpath, dpi)


def plot_mean_pi_std_vs_hide(mean_recs: List[MeanRec], outpath: Path, dpi: int) -> None:
    """
    Uses the per-(problem,hide) pi_hat_std that you now store (std across repeats),
    then averages that uncertainty across problems at each hide.
    """
    by_hide = group_by_hide_mean(mean_recs)
    hides = unique_sorted(list(by_hide.keys()))

    ys, yerr = [], []
    for h in hides:
        vals = np.array([r[4] for r in by_hide[h]], dtype=float)  # pi_hat_std
        m, ci = mean_and_ci95(vals)
        ys.append(m)
        yerr.append(ci)

    fig = plt.figure()
    plt.errorbar(hides, ys, yerr=yerr, marker="o")
    plt.xlabel("Fraction of positives hidden")
    plt.ylabel("Mean std(π̂) across repeats (averaged over problems)")
    plt.title("Elkan–Noto: uncertainty (π̂ std across repeats) vs hide (CI95 across problems)")
    plt.grid(True, alpha=0.3)
    savefig(fig, outpath, dpi)


def plot_coverage_vs_hide(mean_recs: List[MeanRec], outpath: Path, dpi: int) -> None:
    """
    Approximate coverage: fraction of problems where pi_true is within mean ± 1.96*std.
    (This assumes repeats give something approximately normal-ish; still a useful diagnostic.)
    """
    by_hide = group_by_hide_mean(mean_recs)
    hides = unique_sorted(list(by_hide.keys()))

    cov = []
    for h in hides:
        ok = 0
        tot = 0
        for (problem, hide, pi_true, pi_mean, pi_std, nrep) in by_hide[h]:
            if not np.isfinite(pi_std) or pi_std <= 0:
                continue
            tot += 1
            lo = pi_mean - 1.96 * pi_std
            hi = pi_mean + 1.96 * pi_std
            if (pi_true >= lo) and (pi_true <= hi):
                ok += 1
        cov.append(ok / tot if tot > 0 else np.nan)

    fig = plt.figure()
    plt.plot(hides, cov, marker="o")
    plt.ylim(0.0, 1.05)
    plt.xlabel("Fraction of positives hidden")
    plt.ylabel("Coverage: π_true in mean ± 1.96·std")
    plt.title("Elkan–Noto: approximate coverage vs hide")
    plt.grid(True, alpha=0.3)
    savefig(fig, outpath, dpi)


def plot_scatter_with_std(mean_recs: List[MeanRec], outpath: Path, dpi: int, max_points: int = 4000) -> None:
    """
    Scatter of pi_hat_mean vs pi_true with y-error bars = pi_hat_std.
    """
    # downsample if huge
    rs = mean_recs
    if len(rs) > max_points:
        step = max(1, len(rs) // max_points)
        rs = rs[::step]

    x = np.array([r[2] for r in rs], dtype=float)
    y = np.array([r[3] for r in rs], dtype=float)
    yerr = np.array([r[4] for r in rs], dtype=float)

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


def plot_heatmap(mean_recs: List[MeanRec], outpath: Path, value: str, dpi: int) -> None:
    """
    Heatmap across problems x hides.
    value:
      - "abs_error" uses |pi_hat_mean - pi_true|
      - "pi_std"    uses pi_hat_std
    """
    problems = sorted(set(r[0] for r in mean_recs))
    hides = unique_sorted([r[1] for r in mean_recs])

    mat = np.full((len(problems), len(hides)), np.nan, dtype=float)
    idx_p = {p: i for i, p in enumerate(problems)}
    idx_h = {h: j for j, h in enumerate(hides)}

    for (p, h, pi_true, pi_mean, pi_std, nrep) in mean_recs:
        i = idx_p[p]
        j = idx_h[h]
        if value == "abs_error":
            v = abs(pi_mean - pi_true)
        elif value == "pi_std":
            v = pi_std
        else:
            raise ValueError("value must be 'abs_error' or 'pi_std'")
        mat[i, j] = v

    fig = plt.figure()
    plt.imshow(mat, aspect="auto")
    plt.colorbar(label=value)
    plt.xticks(range(len(hides)), [f"{h:.2f}" for h in hides], rotation=45, ha="right")
    plt.yticks(range(len(problems)), problems)
    title = "Heatmap: |π̂−π_true|" if value == "abs_error" else "Heatmap: std(π̂) across repeats"
    plt.title(f"Elkan–Noto {title} (problem × hide)")
    savefig(fig, outpath, dpi)


# ----------------------------- main ----------------------------- #

def main() -> None:
    json_path = Path(args.json).resolve() if args.json else default_json_path().resolve()
    log(f"JSON path: {json_path}", DEBUG)
    data = load_json(json_path)

    # method banner
    method = str(data.get("method", "unknown"))
    dataset = str(data.get("dataset", "unknown"))
    log(f"method={method} dataset={dataset}", DEBUG)

    mean_recs, rep_recs = flatten_new_json(data)
    if not mean_recs:
        raise RuntimeError("No mean records found. Are you using the new peptidereactor JSON format?")

    outdir = Path(args.outdir).resolve() if args.outdir else json_path.parent.resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    hides = unique_sorted([r[1] for r in mean_recs])
    problems = sorted(set(r[0] for r in mean_recs))
    log(f"Problems={len(problems)} Hides={hides}", DEBUG)
    log(f"Outdir={outdir}", DEBUG)

    # Main “makes sense now” plots
    plot_mean_abs_error_vs_hide(mean_recs, outdir / "mean_abs_error_vs_hide.png", dpi=args.dpi)
    plot_mean_bias_vs_hide(mean_recs, outdir / "mean_bias_vs_hide.png", dpi=args.dpi)
    plot_mean_pi_std_vs_hide(mean_recs, outdir / "mean_pi_std_vs_hide.png", dpi=args.dpi)
    plot_coverage_vs_hide(mean_recs, outdir / "coverage_pi_true_vs_hide.png", dpi=args.dpi)
    plot_scatter_with_std(mean_recs, outdir / "scatter_pi_hat_vs_pi_true_with_std.png", dpi=args.dpi)

    # Heatmaps
    plot_heatmap(mean_recs, outdir / "heatmap_abs_error.png", value="abs_error", dpi=args.dpi)
    plot_heatmap(mean_recs, outdir / "heatmap_pi_hat_std.png", value="pi_std", dpi=args.dpi)

    print("\n[done] Saved plots:")
    for name in [
        "mean_abs_error_vs_hide.png",
        "mean_bias_vs_hide.png",
        "mean_pi_std_vs_hide.png",
        "coverage_pi_true_vs_hide.png",
        "scatter_pi_hat_vs_pi_true_with_std.png",
        "heatmap_abs_error.png",
        "heatmap_pi_hat_std.png",
    ]:
        print(f"  - {outdir / name}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[stop] KeyboardInterrupt", flush=True)
        raise
