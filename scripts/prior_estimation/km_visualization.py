#!/usr/bin/env python3
from __future__ import annotations

"""
Minimal visualization for KM (new JSON format, similar to Elkan–Noto viz).

Reads:
  outputs/.../prior_estimation/pi_km.json

Expects peptidereactor-style JSON:
  runs -> [{problem, runs_by_qn:[{qn, pi_true_supervised, pi_hat, pi_hat_std, ...}]}]

Plots (saved into outdir):
  1) km_mean_abs_error_vs_qn.png     (mean |pi_hat - pi_true| across problems; CI95)
  2) km_mean_bias_vs_qn.png          (mean (pi_hat - pi_true) across problems; CI95)
  3) km_scatter_pi_hat_vs_pi_true.png (per (problem,qn) with yerr=pi_hat_std)

Usage:
  python3 scripts/prior_estimation/km_visualization.py --json outputs/peptidereactor/prior_estimation/pi_km.json
  python3 scripts/prior_estimation/km_visualization.py --safe-mpl --debug
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

START_T = time.perf_counter()


def ts() -> str:
    return f"{(time.perf_counter() - START_T):7.2f}s"


def log(msg: str, enabled: bool) -> None:
    if enabled:
        print(f"[{ts()}] {msg}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualize KM prior estimation JSON (minimal).")
    p.add_argument("--json", type=str, default=None, help="Path to pi_km.json.")
    p.add_argument("--outdir", type=str, default=None, help="Output directory (default: alongside JSON).")
    p.add_argument("--dpi", type=int, default=160, help="DPI for saved figures.")
    p.add_argument("--debug", action="store_true", help="Verbose checkpoints.")
    p.add_argument(
        "--safe-mpl",
        action="store_true",
        help="Force Agg backend + local MPLCONFIGDIR (avoids slow font cache on macOS/iCloud).",
    )
    return p.parse_args()


def default_json_path() -> Path:
    """
    Auto-locate:
      outputs/prior_estimation/pi_km.json
      outputs/<dataset>/prior_estimation/pi_km.json
    """
    here = Path(__file__).resolve().parent
    roots = [Path.cwd(), here] + list(here.parents)

    for root in roots:
        out = root / "outputs"
        if not out.exists():
            continue

        p1 = out / "prior_estimation" / "pi_km.json"
        if p1.exists():
            return p1

        for ds in out.iterdir():
            if not ds.is_dir():
                continue
            p2 = ds / "prior_estimation" / "pi_km.json"
            if p2.exists():
                return p2

    return Path.cwd() / "outputs" / "peptidereactor" / "prior_estimation" / "pi_km.json"


def load_json(p: Path, debug: bool) -> Dict[str, Any]:
    log(f"Loading JSON: {p}", debug)
    if not p.exists():
        raise FileNotFoundError(f"JSON not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


# (problem, qn, pi_true, pi_hat_mean, pi_hat_std, n_repeats)
MeanRec = Tuple[str, float, float, float, float, int]


def flatten_km_json(data: Dict[str, Any], debug: bool) -> List[MeanRec]:
    """
    Supports:
      - peptidereactor: runs -> [{problem, runs_by_qn:[...]}]
      - amp: runs -> [{problem:"global", pi_hat:..., ...}]  (no pi_true)
    """
    recs: List[MeanRec] = []

    runs = data.get("runs", [])
    log(f"Top-level runs: {len(runs)}", debug)

    for pr_i, pr in enumerate(runs):
        if not isinstance(pr, dict):
            continue

        # peptidereactor format
        if "runs_by_qn" in pr:
            problem = str(pr.get("problem", f"problem_{pr_i}"))
            rb = pr.get("runs_by_qn", [])
            for run in rb:
                qn = float(run.get("qn", float("nan")))
                pi_true = float(run.get("pi_true_supervised", float("nan")))
                pi_hat = float(run.get("pi_hat", float("nan")))
                pi_hat_std = float(run.get("pi_hat_std", float("nan")))
                n_rep = int(run.get("n_repeats", 0) or 0)
                if all(map(lambda x: x == x, [qn, pi_true, pi_hat])):  # NaN check
                    recs.append((problem, qn, pi_true, pi_hat, pi_hat_std, n_rep))

        # amp/global format (no pi_true => skip error/bias plots; still allow scatter if pi_true exists)
        else:
            # If you ever add pi_true there, this will pick it up.
            problem = str(pr.get("problem", f"problem_{pr_i}"))
            qn = float(pr.get("qn", float("nan")))
            pi_true = float(pr.get("pi_true_supervised", float("nan")))
            pi_hat = float(pr.get("pi_hat", float("nan")))
            pi_hat_std = float(pr.get("pi_hat_std", float("nan")))
            n_rep = int(pr.get("n_repeats", 0) or 0)
            if all(map(lambda x: x == x, [qn, pi_true, pi_hat])):
                recs.append((problem, qn, pi_true, pi_hat, pi_hat_std, n_rep))

    # drop NaNs
    recs = [r for r in recs if (r[1] == r[1]) and (r[2] == r[2]) and (r[3] == r[3])]
    log(f"Flattened mean records: {len(recs)}", debug)
    return recs


def unique_sorted(xs: List[float]) -> List[float]:
    return sorted(set(xs))


def mean_and_ci95(vals: List[float]) -> Tuple[float, float]:
    import numpy as np
    a = np.asarray(vals, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan"), float("nan")
    m = float(a.mean())
    s = float(a.std(ddof=1)) if a.size >= 2 else 0.0
    ci = 1.96 * (s / (a.size ** 0.5))
    return m, float(ci)


def group_by_qn(recs: List[MeanRec]) -> Dict[float, List[MeanRec]]:
    out: Dict[float, List[MeanRec]] = {}
    for r in recs:
        out.setdefault(r[1], []).append(r)
    return out


def savefig(fig, path: Path, dpi: int, debug: bool) -> None:
    log(f"Saving -> {path}", debug)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


def plot_mean_abs_error_vs_qn(recs: List[MeanRec], outpath: Path, dpi: int, debug: bool) -> None:
    import matplotlib.pyplot as plt
    by = group_by_qn(recs)
    qns = unique_sorted(list(by.keys()))

    ys, yerr = [], []
    for qn in qns:
        vals = [abs(r[3] - r[2]) for r in by[qn]]
        m, ci = mean_and_ci95(vals)
        ys.append(m)
        yerr.append(ci)

    fig = plt.figure()
    plt.errorbar(qns, ys, yerr=yerr, marker="o")
    plt.xlabel("qn (fraction of positives moved to unlabeled)")
    plt.ylabel("Mean |π̂ − π_true| across problems")
    plt.title("KM: mean absolute error vs qn (CI95 across problems)")
    plt.grid(True, alpha=0.3)
    savefig(fig, outpath, dpi, debug)


def plot_mean_bias_vs_qn(recs: List[MeanRec], outpath: Path, dpi: int, debug: bool) -> None:
    import matplotlib.pyplot as plt
    by = group_by_qn(recs)
    qns = unique_sorted(list(by.keys()))

    ys, yerr = [], []
    for qn in qns:
        vals = [(r[3] - r[2]) for r in by[qn]]
        m, ci = mean_and_ci95(vals)
        ys.append(m)
        yerr.append(ci)

    fig = plt.figure()
    plt.errorbar(qns, ys, yerr=yerr, marker="o")
    plt.axhline(0.0)
    plt.xlabel("qn (fraction of positives moved to unlabeled)")
    plt.ylabel("Mean bias (π̂ − π_true) across problems")
    plt.title("KM: mean bias vs qn (CI95 across problems)")
    plt.grid(True, alpha=0.3)
    savefig(fig, outpath, dpi, debug)


def plot_scatter_pi_hat_vs_pi_true(recs: List[MeanRec], outpath: Path, dpi: int, debug: bool, max_points: int = 5000) -> None:
    import numpy as np
    import matplotlib.pyplot as plt

    rs = recs
    if len(rs) > max_points:
        step = max(1, len(rs) // max_points)
        rs = rs[::step]

    x = np.array([r[2] for r in rs], dtype=float)  # pi_true
    y = np.array([r[3] for r in rs], dtype=float)  # pi_hat
    yerr = np.array([r[4] for r in rs], dtype=float)  # std across repeats

    fig = plt.figure()
    plt.errorbar(x, y, yerr=yerr, fmt="o", alpha=0.35, markersize=3, linewidth=0.7)
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("π_true")
    plt.ylabel("π̂ (mean ± std across repeats)")
    plt.title("KM: π̂ vs π_true (with repeat uncertainty)")
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.05)
    plt.grid(True, alpha=0.3)
    savefig(fig, outpath, dpi, debug)


def main() -> None:
    args = parse_args()
    debug = bool(args.debug)

    log("Script start", debug)
    log(f"Python: {sys.version}", debug)
    log(f"CWD: {Path.cwd()}", debug)

    # safe mpl mode BEFORE importing matplotlib
    if args.safe_mpl:
        here = Path(__file__).resolve().parent
        mplconfig = here / ".mplconfig"
        mplconfig.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLBACKEND", "Agg")
        os.environ.setdefault("MPLCONFIGDIR", str(mplconfig))
        log(f"[safe-mpl] MPLBACKEND=Agg", debug)
        log(f"[safe-mpl] MPLCONFIGDIR={mplconfig}", debug)

    import matplotlib
    import matplotlib.pyplot as plt  # noqa: F401

    log(f"Matplotlib backend: {matplotlib.get_backend()}", debug)

    json_path = Path(args.json).resolve() if args.json else default_json_path().resolve()
    data = load_json(json_path, debug=debug)

    method = str(data.get("method", "unknown"))
    dataset = str(data.get("dataset", "unknown"))
    log(f"method={method} dataset={dataset}", debug)

    recs = flatten_km_json(data, debug=debug)
    if not recs:
        raise RuntimeError("No usable records found (need peptidereactor-style runs_by_qn with pi_true_supervised).")

    outdir = Path(args.outdir).resolve() if args.outdir else json_path.parent.resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    qns = unique_sorted([r[1] for r in recs])
    problems = sorted(set(r[0] for r in recs))
    log(f"Problems={len(problems)} qns={qns}", debug)
    log(f"Outdir={outdir}", debug)

    plot_mean_abs_error_vs_qn(recs, outdir / "km_mean_abs_error_vs_qn.png", dpi=args.dpi, debug=debug)
    plot_mean_bias_vs_qn(recs, outdir / "km_mean_bias_vs_qn.png", dpi=args.dpi, debug=debug)
    plot_scatter_pi_hat_vs_pi_true(recs, outdir / "km_scatter_pi_hat_vs_pi_true.png", dpi=args.dpi, debug=debug)

    print("\n[done] Saved plots:")
    for name in [
        "km_mean_abs_error_vs_qn.png",
        "km_mean_bias_vs_qn.png",
        "km_scatter_pi_hat_vs_pi_true.png",
    ]:
        print(f"  - {outdir / name}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[stop] KeyboardInterrupt", flush=True)
        raise
