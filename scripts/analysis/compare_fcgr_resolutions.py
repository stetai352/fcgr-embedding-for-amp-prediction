#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple, Optional, Iterable, Any

import h5py
import numpy as np
import matplotlib.pyplot as plt
import math

try:
    import pandas as pd
except ImportError:
    pd = None


# ============================================================
# IO helpers
# ============================================================
def iter_seed_ph_groups(hf: h5py.File) -> Iterable[Tuple[int, int, h5py.Group]]:
    """
    New layout:
      /seed_123/ph_00/...
      /seed_456/ph_00/...
      /seed_789/ph_00/...

    Yields:
      (seed, ph, ph_group)
    """
    for seed_key in hf.keys():
        if not isinstance(seed_key, str):
            continue
        if not seed_key.startswith("seed_"):
            continue
        if not isinstance(hf[seed_key], h5py.Group):
            continue

        try:
            seed = int(seed_key.split("_", 1)[1])
        except Exception:
            continue

        seed_group = hf[seed_key]
        for ph_key in seed_group.keys():
            if not isinstance(ph_key, str):
                continue
            if not ph_key.startswith("ph_"):
                continue
            if not isinstance(seed_group[ph_key], h5py.Group):
                continue

            try:
                ph = int(ph_key.split("_", 1)[1])
            except Exception:
                continue

            yield seed, ph, seed_group[ph_key]

# Average rows across problems AND ph levels to create a single summary row per: (sampler, encoding_family, encoding_label, res)
def aggregate_over_problems(
    rows: List[Dict[str, Any]],
    problem_filter: Optional[callable] = None,
) -> List[Dict[str, Any]]:
    """"
    Final grouping:
      sampler, encoding_family, encoding_label, res
    """

    if problem_filter is not None:
        rows = [r for r in rows if problem_filter(r["problem"])]

    if not rows:
        return []

    key_fields = [
        "sampler",
        "encoding_family",
        "encoding_label",
        "res",
    ]

    numeric_fields = [
        "n_total",
        "positives_selected",
        "negatives_selected",
        "tp",
        "tn",
        "fp",
        "fn",
        "neg_precision",
        "fn_rate",
        "neg_recall",
        "tn_rate",
        "mcc",
        "purity_gain",
        "f1_score",
        "informedness",
    ]

    buckets = {}
    for r in rows:
        key = tuple(r.get(k) for k in key_fields)
        buckets.setdefault(key, []).append(r)

    out = []
    for key, rr in buckets.items():
        row_out = {k: v for k, v in zip(key_fields, key)}

        row_out["n_problems"] = len({x["problem"] for x in rr})
        row_out["n_ph"] = len({x["ph"] for x in rr})

        for nf in numeric_fields:
            vals = [float(x[nf]) for x in rr if x.get(nf) is not None]
            row_out[nf] = float(np.mean(vals)) if vals else None

        # dummy ph so plotting code doesn't break
        row_out["ph"] = None 

        out.append(row_out)

    return out

# Average rows across problems but keep ph levels separate
def aggregate_over_problems_keep_ph(
    rows: List[Dict[str, Any]],
    problem_filter=None,
):

    if problem_filter is not None:
        rows = [r for r in rows if problem_filter(r["problem"])]

    key_fields = [
        "sampler",
        "ph",
        "encoding_family",
        "encoding_label",
        "res",
    ]

    numeric_fields = [
        "n_total",
        "positives_selected",
        "negatives_selected",
        "tp",
        "tn",
        "fp",
        "fn",
        "neg_precision",
        "fn_rate",
        "neg_recall",
        "tn_rate",
        "mcc",
        "purity_gain",
        "f1_score",
        "informedness",
    ]

    buckets = {}
    for r in rows:
        key = tuple(r.get(k) for k in key_fields)
        buckets.setdefault(key, []).append(r)

    out = []
    for key, rr in buckets.items():
        row_out = {k: v for k, v in zip(key_fields, key)}

        row_out["n_problems"] = len({x["problem"] for x in rr})

        for nf in numeric_fields:
            vals = [float(x[nf]) for x in rr if x.get(nf) is not None]
            row_out[nf] = float(np.mean(vals)) if vals else None

        out.append(row_out)

    return out

def plot_global_comparison_fcgr(all_sets, out_png: Path, title: str, variant: str):
    """
    Plot ALL vs HIV vs NON_HIV in one figure.
    """
    out_png.parent.mkdir(parents=True, exist_ok=True)

    fam = f"fcgr_{variant}"

    rows = []
    for name, rr in all_sets.items():
        for r in rr:
            if r.get("encoding_family") == fam and r.get("res") is not None:
                rows.append({**r, "group": name})

    if not rows:
        return

    samplers = sorted({r["sampler"] for r in rows})
    ph_levels = sorted({int(r["ph"]) for r in rows})
    res_levels = sorted({int(r["res"]) for r in rows})
    groups = ["ALL", "HIV", "NON_HIV"]

    x_pos = {res: i for i, res in enumerate(res_levels)}
    x_ticks = list(range(len(res_levels)))
    x_ticklabels = [str(r) for r in res_levels]

    metrics = [
        ("neg_precision", "RN purity (neg_precision)"),
        ("fn_rate", "RN contamination (fn_rate)"),
        ("neg_recall", "Negative recall (neg_recall)"),
        ("mcc", "MCC (mcc)"),
        ("purity_gain", "Purity gain over baseline"),
        ("f1_score", "F1 score"),
        ("informedness", "Informedness"),
    ]

    n_rows = len(metrics)
    n_cols = len(samplers)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3 * n_rows), squeeze=False)

    for col, sampler in enumerate(samplers):
        for row_i, (metric_key, metric_label) in enumerate(metrics):
            ax = axes[row_i][col]

            for group in groups:
                rr = [
                    r for r in rows
                    if r["sampler"] == sampler and r["group"] == group
                ]

                for ph in ph_levels:
                    rr_ph = [r for r in rr if r["ph"] == ph]
                    rr_ph = sorted(rr_ph, key=lambda x: x["res"])

                    if not rr_ph:
                        continue

                    xs = [x_pos[int(x["res"])] for x in rr_ph]
                    ys = [float(x[metric_key]) for x in rr_ph]
                    if ph is None:
                        label_str = f"{group} (avg ph)"
                    else:
                        label_str = f"{group} ph{int(ph):02d}"

                    ax.plot(xs, ys, marker="o", label=label_str)

            ax.set_xticks(x_ticks)
            ax.set_xticklabels(x_ticklabels)
            ax.grid(True, alpha=0.3)

            if row_i == 0:
                ax.set_title(sampler)
            if col == 0:
                ax.set_ylabel(metric_label)

    _legend_once(fig)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

def calculate_mcc(tp: int, tn: int, fp: int, fn: int) -> float:
    numerator = (tp * tn) - (fp * fn)
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denominator == 0:
        return 0.0
    return numerator / denominator

def plot_global_trends_faceted_by_ph(rows: List[Dict[str, Any]], out_dir: Path, metric: str = "mcc") -> None:
    """
    Erstellt pro Purity-Level (ph) ein eigenes Bild.
    In jedem Bild bekommt jeder Sampler seinen GANZ EIGENEN Subplot.
    So überlappen sich die Konfidenz-Schatten nicht und die Varianz wird brutal ehrlich sichtbar.
    """
    if pd is None:
        return
    try:
        import seaborn as sns
    except ImportError:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    
    df = pd.DataFrame(rows)
    df_fcgr = df.dropna(subset=["res"]).copy()
    if df_fcgr.empty:
        return

    df_fcgr["res"] = df_fcgr["res"].astype(int)
    
    # Finde alle einzigartigen Hide-Levels (ph)
    ph_levels = sorted(df_fcgr["ph"].unique())
    
    for ph in ph_levels:
        df_ph = df_fcgr[df_fcgr["ph"] == ph].copy()
        
        # relplot baut uns automatisch ein Gitter: pro Sampler ein Graph (col="sampler")
        # col_wrap=4 bedeutet: nach 4 Graphen bricht er in die nächste Zeile um.
        g = sns.relplot(
            data=df_ph,
            x="res",
            y=metric,
            col="sampler",
            col_wrap=4,
            kind="line",
            marker="o",
            errorbar="sd",   # Der Schatten: Standardabweichung über die Probleme
            height=3.5,      # Höhe jedes einzelnen kleinen Graphen
            aspect=1.2,      # Breite/Höhe-Verhältnis
            facet_kws={'sharey': True} # Gleiche Y-Achse für alle, damit man fair vergleichen kann!
        )
        
        g.fig.suptitle(f"Global {metric.upper()} Trends & Variance at Label Noise (ph={ph:02d})\n(Shaded area = SD across datasets)", y=1.05)
        g.set_axis_labels("FCGR Resolution", metric.upper())
        g.set_titles("{col_name}") # Macht den Titel der kleinen Graphen sauber (nur den Sampler-Namen)
        
        # Ein bisschen Kosmetik: Grid in jedem kleinen Graphen anmachen
        for ax in g.axes.flatten():
            ax.grid(True, alpha=0.3)
            # Falls wir MCC plotten, fixieren wir die y-Achse, damit es nicht springt
            if metric == "mcc":
                ax.set_ylim(-0.1, 1.05)
            elif metric == "fn_rate":
                ax.set_ylim(-0.05, 1.05)
                
        # Speichern: Für jedes ph-Level eine eigene Datei!
        out_png = out_dir / f"ALLPROBLEMS_{metric}_trend_ph{ph:02d}.png"
        g.savefig(out_png, dpi=200, bbox_inches='tight')
        plt.close(g.fig)
        print(f"[ok] Wrote faceted trend plot for ph={ph:02d} -> {out_png.name}")


def plot_global_variance_box(rows: List[Dict[str, Any]], out_png: Path, metric: str = "fn_rate") -> None:
    """
    Boxplot: Zeigt die brutale Wahrheit der Verteilung einer Metrik über alle Probleme.
    Wir fokussieren uns hier auf das härteste Rauschen (maximales ph-Level), um die 
    Robustheit der Sampler unter realen Bedingungen zu testen.
    """
    if pd is None:
        return
    try:
        import seaborn as sns
    except ImportError:
        return

    out_png.parent.mkdir(parents=True, exist_ok=True)
    
    df = pd.DataFrame(rows)
    if df.empty:
        return

    # Wir suchen uns das härteste Level (maximales pos_hidden) für den Stresstest aus
    max_ph = df["ph"].max()
    df_hard = df[df["ph"] == max_ph].copy()

    # Um nicht Äpfel (FCGR 1x1) mit Birnen (FCGR 64x64) zu mischen, 
    # nehmen wir für diesen Plot nur die beste/höchste Auflösung, die jeder Datensatz hat.
    # Alternativ kannst du auch 'res' ignorieren, wenn du den generellen Sampler-Vergleich willst.
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Der Boxplot zeigt Median, Quartile und Ausreißer (Punkte)
    sns.boxplot(
        data=df_hard, 
        x="sampler", 
        y=metric, 
        hue="sampler",
        legend=False,
        ax=ax
    )
    
    ax.set_title(f"Global Robustness Stresstest: {metric.upper()} across all datasets\n(Evaluated at maximum label noise ph={max_ph:02d})")
    ax.set_xlabel("Sampling Strategy")
    ax.set_ylabel(metric.upper())
    ax.grid(True, axis='y', alpha=0.3)
    plt.xticks(rotation=45)
    
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

def plot_global_variance_violin_by_ph(rows: List[Dict[str, Any]], out_dir: Path, metric: str = "mcc") -> None:
    """
    Violinplot pro Purity-Level (ph): Zeigt die Dichte und Verteilung der Metrik über alle Probleme.
    Hier treten alle Sampler im direkten Vergleich gegeneinander an.
    """
    if pd is None:
        return
    try:
        import seaborn as sns
    except ImportError:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    
    df = pd.DataFrame(rows)
    df_fcgr = df.dropna(subset=["res"]).copy()
    if df_fcgr.empty:
        return

    df_fcgr["res"] = df_fcgr["res"].astype(int)
    ph_levels = sorted(df_fcgr["ph"].unique())
    
    for ph in ph_levels:
        df_ph = df_fcgr[df_fcgr["ph"] == ph].copy()
        
        # METHODISCHER SCHUTZSCHILD: 
        # Wir wollen nur die Varianz ZWISCHEN den Datensätzen sehen.
        # Wenn wir 1x1 und 64x64 mischen, wird die Violine durch die schlechten 
        # Auflösungen künstlich verzerrt. Daher nehmen wir pro Problem & Sampler 
        # nur die höchste verfügbare Auflösung (Stärkster vs. Stärkster).
        idx = df_ph.groupby(['problem', 'sampler'])['res'].idxmax()
        df_ph_best_res = df_ph.loc[idx]
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # cut=0 verhindert, dass Seaborn die Violine über die echten Datenpunkte hinaus 
        # ins Unmögliche (z.B. < 0 oder > 1) extrapoliert.
        sns.violinplot(
            data=df_ph_best_res, 
            x="sampler", 
            y=metric, 
            hue="sampler",
            inner="box",  # Zeigt einen Mini-Boxplot im Bauch der Violine
            cut=0,
            density_norm="width", # Alle Violinen gleich breit machen
            legend=False,
            ax=ax
        )
        
        ax.set_title(f"Global Density Distribution: {metric.upper()} across datasets at Label Noise (ph={ph:02d})\n(Evaluated on the highest available FCGR resolution per problem)")
        ax.set_xlabel("Sampling Strategy")
        ax.set_ylabel(metric.upper())
        ax.grid(True, axis='y', alpha=0.3)
        plt.xticks(rotation=45)
        
        # Y-Achse fixieren, damit man nicht beim Durchklicken der Bilder seekrank wird
        if metric == "mcc":
            ax.set_ylim(-0.1, 1.05)
        elif metric in ("fn_rate", "tn_rate"):
            ax.set_ylim(-0.05, 1.05)
            
        fig.tight_layout()
        out_png = out_dir / f"ALLPROBLEMS_{metric}_violin_ph{ph:02d}.png"
        fig.savefig(out_png, dpi=200)
        plt.close(fig)
        print(f"[ok] Wrote violin plot for ph={ph:02d} -> {out_png.name}")

def plot_master_encoding_comparison(rows: List[Dict[str, Any]], out_dir: Path, metric: str = "mcc", target_ph: int = 4) -> None:
    """
    Generates the 'Master Comparison' grouped bar chart for a specific noise level.
    It automatically averages across all datasets (problems) and displays the variance.
    """
    if pd is None:
        return
    try:
        import seaborn as sns
    except ImportError:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if df.empty:
        return

    # Filter for the specific noise level (ph=4 corresponds to ph_04)
    df_ph = df[df["ph"] == target_ph].copy()

    # We need to map the different encoding variants into a single "Unified_Encoding" column
    # so that seaborn can group them as adjacent bars.
    def get_unified_encoding(row):
        if row["encoding_family"] == "fcgr_raw" and row["res"] == 64:
            return "fcgr_raw (64x64)"
        elif row["encoding_family"] == "fcgr_norm" and row["res"] == 64:
            return "fcgr_norm (64x64)"
        elif row["encoding_family"] == "ohe":
            return "OHE"
        elif row["encoding_family"] == "kmer" and row["encoding_label"] == "kmer_2":
            return "2-mer"
        return None

    df_ph["Unified_Encoding"] = df_ph.apply(get_unified_encoding, axis=1)
    
    # Drop rows that aren't part of our 4 target encodings
    df_plot = df_ph.dropna(subset=["Unified_Encoding"]).copy()

    # Sort the samplers so the plot tells a logical story (supervised to unsupervised to baseline)
    sampler_order = ['nnpu', 'decoy', 'spy', 'class_posterior', 'iforest', 'ocsvm', 'centroid', 'random']
    sampler_order = [s for s in sampler_order if s in df_plot["sampler"].unique()]
    
    encoding_order = ["fcgr_raw (64x64)", "fcgr_norm (64x64)", "2-mer", "OHE"]
    palette = {
        "fcgr_raw (64x64)": "#1f77b4", # Blue
        "fcgr_norm (64x64)": "#d62728", # Red
        "2-mer": "#7f7f7f",             # Grey
        "OHE": "#2ca02c"                # Green
    }

    

    fig, ax = plt.subplots(figsize=(14, 7))
    
    # Seaborn barplot automatically calculates the mean across all 'problem' rows 
    # and generates the error bar (standard deviation)
    sns.barplot(
        data=df_plot,
        x="sampler",
        y=metric,
        hue="Unified_Encoding",
        order=sampler_order,
        hue_order=encoding_order,
        palette=palette,
        errorbar="sd", # Use standard deviation for error bars to match your other plots
        capsize=0.05,
        err_kws={'linewidth': 1.5},
        ax=ax,
        edgecolor='black',
        linewidth=1
    )

    ax.set_title(f"Encoding Efficacy Across Sampling Strategies ($p_h = 0.{target_ph:02d}$)\n(Averaged across all datasets)", 
                 fontsize=16, fontweight='bold', pad=15)
    ax.set_xlabel("Sampling Strategy", fontsize=14, fontweight='bold')
    ax.set_ylabel(f"Average {metric.upper()}", fontsize=14, fontweight='bold')
    
    # Force y-axis limit for MCC so it is easily readable
    if metric == "mcc":
        ax.set_ylim(-0.05, 1.0)
    elif metric == "fn_rate":
        ax.set_ylim(-0.05, 1.0)

    # Move legend outside the plot area
    plt.legend(title="Feature Encoding", bbox_to_anchor=(1.02, 1), loc='upper left', frameon=False)
    sns.despine()

    fig.tight_layout()
    out_png = out_dir / f"ALLPROBLEMS_master_comparison_{metric}_ph{target_ph:02d}.png"
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"[ok] Wrote master comparison plot -> {out_png.name}")


def plot_resolution_trajectories(rows: List[Dict[str, Any]], out_dir: Path, metric: str = "mcc", target_ph: int = 4) -> None:
    """
    Generates an individual resolution trajectory plot for each sampler.
    Compares fcgr_raw vs fcgr_norm with Resolution on the X-axis.
    """
    if pd is None:
        return
    try:
        import seaborn as sns
        import matplotlib.pyplot as plt
    except ImportError:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if df.empty:
        return

    # 1. Filter for the specific noise level (e.g., ph_04)
    df_ph = df[df["ph"] == target_ph].copy()

    # 2. Kick out OHE and K-mer immediately. We only want FCGRs.
    df_fcgr = df_ph[df_ph["encoding_family"].isin(["fcgr_raw", "fcgr_norm"])].copy()
    
    if df_fcgr.empty:
        print("[warn] No FCGR data found for trajectory plots.")
        return

    # Ensure resolutions are integers for proper sorting on the X-axis
    df_fcgr["res"] = df_fcgr["res"].astype(int)
    
    # Define color palette: Blue for Raw, Red for Norm
    palette = {"fcgr_raw": "#1f77b4", "fcgr_norm": "#d62728"}
    
    samplers = df_fcgr["sampler"].unique()

    # 3. Loop through each sampler and create its own plot
    for sampler in samplers:
        df_sampler = df_fcgr[df_fcgr["sampler"] == sampler]
        
        # Set academic theme
        sns.set_theme(style="whitegrid", context="paper", font_scale=1.5)
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Draw the line plot. 
        # errorbar="sd" draws the shaded standard deviation band!
        sns.lineplot(
            data=df_sampler,
            x="res",
            y=metric,
            hue="encoding_family",
            palette=palette,
            marker="o", # Puts a dot at every resolution point
            markersize=8,
            linewidth=2.5,
            errorbar="sd", 
            ax=ax
        )
        
        # Formatting
        ax.set_title(f"Resolution Trajectory: {sampler.upper()} ($p_h = 0.{target_ph:02d}$)", 
                     fontsize=16, fontweight='bold', pad=15)
        ax.set_xlabel("FCGR Resolution ($N \\times N$)", fontsize=14, fontweight='bold')
        ax.set_ylabel(f"Average {metric.upper()}", fontsize=14, fontweight='bold')
        
        # Make the X-axis treat resolutions as categorical so they space out evenly 
        # (Otherwise 256 and 512 squish the lower resolutions together)
        ax.set_xscale('log', base=2)
        res_values = sorted(df_sampler["res"].unique())
        ax.set_xticks(res_values)
        ax.set_xticklabels([str(r) for r in res_values])
        
        if metric == "mcc":
            ax.set_ylim(-0.05, 1.05)
        elif metric == "fn_rate":
            ax.set_ylim(-0.05, 1.05)

        handles, labels = ax.get_legend_handles_labels()
        
        # Wir bauen ein Mapping, damit die Namen IMMER zu den echten Labels passen,
        # egal in welcher Reihenfolge Seaborn sie ausspuckt.
        label_map = {"fcgr_raw": "Raw Counts", "fcgr_norm": "Normalized Frequencies"}
        new_labels = [label_map.get(l, l) for l in labels]
        
        ax.legend(handles=handles, labels=new_labels, 
                  title="FCGR Type", loc='best', frameon=True)
        
        sns.despine()
        fig.tight_layout()
        
        # Save the plot
        out_png = out_dir / f"trajectory_{sampler}_{metric}_ph{target_ph:02d}.png"
        fig.savefig(out_png, dpi=300)
        plt.close(fig)
        
    print(f"[ok] Wrote {len(samplers)} resolution trajectory plots for metric '{metric}'.")

def plot_combined_resolution_trajectories(rows: List[Dict[str, Any]], out_dir: Path, metric: str = "mcc", target_ph: int = 4) -> None:
    """
    Generates a single 2x4 grid image containing the resolution trajectories 
    for all samplers, comparing fcgr_raw vs fcgr_norm.
    """
    if pd is None:
        return
    try:
        import seaborn as sns
        import matplotlib.pyplot as plt
    except ImportError:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if df.empty:
        return

    # 1. Filter for the specific noise level (e.g., ph_04)
    df_ph = df[df["ph"] == target_ph].copy()

    # 2. Keep only FCGRs
    df_fcgr = df_ph[df_ph["encoding_family"].isin(["fcgr_raw", "fcgr_norm"])].copy()
    
    if df_fcgr.empty:
        print("[warn] No FCGR data found for combined trajectory plot.")
        return

    # 3. Treat resolution as categorical string to space out X-axis evenly
    # (Otherwise 128, 256, 512 squish all the lower numbers together)
    df_fcgr["res"] = df_fcgr["res"].astype(int)
    df_fcgr = df_fcgr.sort_values(by="res")
    df_fcgr["res_str"] = df_fcgr["res"].astype(str)
    
    # 4. Set academic theme and colors
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    palette = {"fcgr_raw": "#1f77b4", "fcgr_norm": "#d62728"} # Blue = Raw, Red = Norm

    # 5. Draw the FacetGrid
    # col_wrap=4 ensures a 2x4 grid for our 8 samplers
    g = sns.relplot(
        data=df_fcgr,
        x="res_str",
        y=metric,
        hue="encoding_family",
        col="sampler",
        col_wrap=4,
        kind="line",
        marker="o",
        markersize=6,
        linewidth=2,
        errorbar="sd", # Shaded standard deviation area across datasets
        palette=palette,
        height=3.5,
        aspect=1.2,
        facet_kws={'sharey': True, 'sharex': True} # Lock axes for fair comparison!
    )

    # 6. Formatting
    g.fig.suptitle(f"Resolution Trajectories: FCGR Raw vs. Norm ($p_h = 0.{target_ph:02d}$)\n(Shaded area = SD across datasets)", 
                   y=1.05, fontsize=16, fontweight='bold')
    g.set_axis_labels("FCGR Resolution", metric.upper())
    g.set_titles("{col_name}") # Clean subplot titles

    # Force standard Y-axis limits for specific metrics
    if metric in ["mcc", "fn_rate", "f1_score"]:
        for ax in g.axes.flatten():
            ax.set_ylim(-0.05, 1.05)
            # Add a slight grid to each subplot
            ax.grid(True, alpha=0.4)

    # Clean up the legend
    if g._legend:
            g._legend.set_title("FCGR Type")
            # Wir mappen die echten Labels basierend auf ihren tatsächlichen Namen!
            for text in g._legend.texts:
                if text.get_text() == "fcgr_raw":
                    text.set_text("Raw Counts")
                elif text.get_text() == "fcgr_norm":
                    text.set_text("Normalized Frequencies")

    # Save it
    out_png = out_dir / f"ALLPROBLEMS_combined_trajectory_{metric}_ph{target_ph:02d}.png"
    g.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close(g.fig)
    print(f"[ok] Wrote combined trajectory plot -> {out_png.name}")


def load_indices(g: h5py.Group) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sampling output subgroups contain:
      - orig_idx: indices in original file
      - y:       new labels (1 for kept positives, 0 for kept RN subset)
    """
    if "orig_idx" not in g or "y" not in g:
        raise KeyError("Group missing 'orig_idx' and/or 'y'")
    orig_idx = np.asarray(g["orig_idx"][:]).astype(np.int64)
    y_assigned = np.asarray(g["y"][:]).astype(np.int8)
    if len(orig_idx) != len(y_assigned):
        raise ValueError("orig_idx and y length mismatch")
    return orig_idx, y_assigned


# ============================================================
# Metrics
# ============================================================
def compute_metrics_from_group(g: h5py.Group, orig_idx: np.ndarray, y_assigned: np.ndarray) -> Dict[str, float]:
    """
    Read evaluation metrics directly from sampler output attrs.
    Falls back to recomputing MCC from stored confusion counts.
    """
    tp = int(g.attrs.get("tp_u", 0))
    tn = int(g.attrs.get("tn_u", 0))
    fp = int(g.attrs.get("fp_u", 0))
    fn = int(g.attrs.get("fn_u", 0))

    neg_precision = float(g.attrs.get("neg_precision", g.attrs.get("tn_rate", 0.0)))
    fn_rate = float(g.attrs.get("fn_rate", 0.0))
    neg_recall = float(g.attrs.get("neg_recall", g.attrs.get("tn_recall", 0.0)))

    mcc = float(g.attrs.get("mcc_u", calculate_mcc(tp, tn, fp, fn)))

    tp_rate = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tn_rate = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    informedness = tn_rate + tp_rate - 1.0

    baseline_neg_prevalence = (tn + fp) / float(tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
    purity_gain = (neg_precision / baseline_neg_prevalence) - 1.0 if baseline_neg_prevalence > 0 else 0.0

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1_score = 2.0 * (precision * tp_rate) / (precision + tp_rate) if (precision + tp_rate) > 0 else 0.0

    positives_selected = int(np.sum(y_assigned == 1))
    negatives_selected = int(np.sum(y_assigned == 0))

    return dict(
        n_total=int(len(orig_idx)),
        positives_selected=positives_selected,
        negatives_selected=negatives_selected,
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        neg_precision=float(neg_precision),
        fn_rate=float(fn_rate),
        neg_recall=float(neg_recall),
        tn_rate=float(tn_rate),   # compatibility alias
        mcc=float(mcc),
        purity_gain=float(purity_gain),
        f1_score=float(f1_score),
        informedness=float(informedness),
    )


# ============================================================
# Discovery
# ============================================================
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


def find_sampler_outputs(problem_dir: Path) -> List[Path]:
    """
    New policy: one file per problem + sampler: sampling_<sampler>.h5
    """
    return sorted(problem_dir.glob("sampling_*.h5"))


def sampler_from_file(h5_path: Path) -> str:
    """
    Prefer file attrs['sampler'], fallback to filename.
    """
    try:
        with h5py.File(h5_path, "r") as hf:
            s = str(hf.attrs.get("sampler", "")).strip()
            if s:
                return s
    except Exception:
        pass

    name = h5_path.stem  # sampling_centroid
    if name.startswith("sampling_"):
        return name[len("sampling_"):]
    return name


def parse_fcgr_res_variant(group_name: str) -> Optional[Tuple[int, str]]:
    """
    Expect: res_<res>_<raw|norm>
    """
    if not group_name.startswith("res_"):
        return None
    parts = group_name.split("_")
    if len(parts) < 3:
        return None
    try:
        res = int(parts[1])
    except Exception:
        return None
    var = parts[2].lower()
    if var not in ("raw", "norm"):
        return None
    return res, var


def iter_encoding_subgroups(ph_group: h5py.Group) -> Iterable[Tuple[str, Optional[int], str, h5py.Group]]:
    """
    Yields tuples:
      (encoding_family, res, encoding_label, subgroup)

    encoding_family:
      - "fcgr_raw" / "fcgr_norm"
      - "ohe"
      - "kmer" (with label "kmer_2", "kmer_3", ...)

    res:
      - int for FCGR
      - None for ohe/kmer

    encoding_label:
      - for FCGR: "fcgr_raw" / "fcgr_norm"
      - for ohe:  "ohe"
      - for kmer: "kmer_2" etc
    """
    for k in ph_group.keys():
        if not isinstance(k, str):
            continue
        if not isinstance(ph_group[k], h5py.Group):
            continue

        if k == "ohe":
            yield ("ohe", None, "ohe", ph_group[k])
            continue

        if k.startswith("kmer_"):
            yield ("kmer", None, k, ph_group[k])
            continue

        parsed = parse_fcgr_res_variant(k)
        if parsed is not None:
            res, var = parsed
            fam = f"fcgr_{var}"
            yield (fam, res, fam, ph_group[k])
            continue


# ============================================================
# Aggregation over seeds
# ============================================================
def aggregate_rows_over_seeds(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    
    #Average all numeric fields across seeds for each: (problem, orig_file, file, sampler, ph, encoding_family, encoding_label, res)

    if not rows:
        return []

    key_fields = [
        "problem",
        "orig_file",
        "file",
        "sampler",
        "ph",
        "encoding_family",
        "encoding_label",
        "res",
    ]

    numeric_fields = [
        "n_total",
        "positives_selected",
        "negatives_selected",
        "tp",
        "tn",
        "fp",
        "fn",
        "neg_precision",
        "fn_rate",
        "neg_recall",
        "tn_rate",
        "mcc",
        "purity_gain",
        "f1_score",
        "informedness",
    ]

    buckets: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for r in rows:
        key = tuple(r.get(k) for k in key_fields)
        buckets.setdefault(key, []).append(r)

    out: List[Dict[str, Any]] = []
    for key, rr in buckets.items():
        base = {k: v for k, v in zip(key_fields, key)}

        seeds = sorted(
            int(x["seed"])
            for x in rr
            if "seed" in x and x["seed"] is not None
        )

        row_out: Dict[str, Any] = dict(base)
        row_out["n_seeds"] = len(rr)
        row_out["seeds"] = ",".join(str(s) for s in seeds)

        for nf in numeric_fields:
            vals = [float(x[nf]) for x in rr if x.get(nf) is not None]
            row_out[nf] = float(np.mean(vals)) if vals else None

        out.append(row_out)

    out.sort(
        key=lambda r: (
            str(r["problem"]),
            str(r["sampler"]),
            int(r["ph"]),
            str(r["encoding_family"]),
            -1 if r["res"] is None else int(r["res"]),
        )
    )
    return out


# ============================================================
# CSV + plotting
# ============================================================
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


def _legend_once(fig) -> None:
    handles, labels = None, None
    for ax in fig.axes:
        h, l = ax.get_legend_handles_labels()
        if h:
            handles, labels = h, l
            break
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(10, len(labels)), frameon=False)


def _metric_ylim(
    rows: List[Dict[str, Any]],
    metric_key: str,
    pad_frac: float = 0.05,
) -> Optional[Tuple[float, float]]:
    """
    Compute a shared y-limit for one metric across all rows in a figure.
    Adds a small padding so lines don't sit on the border.

    This is used so metrics like MCC have the same scale between samplers,
    making visual comparison fair.
    """
    vals = []
    for r in rows:
        v = r.get(metric_key)
        if v is None:
            continue
        try:
            vf = float(v)
        except Exception:
            continue
        if np.isfinite(vf):
            vals.append(vf)

    if not vals:
        return None

    vmin = min(vals)
    vmax = max(vals)

    if vmin == vmax:
        delta = 0.05 if vmin == 0 else abs(vmin) * 0.1
        return (vmin - delta, vmax + delta)

    pad = (vmax - vmin) * pad_frac
    return (vmin - pad, vmax + pad)


def plot_fcgr_variant(rows: List[Dict[str, Any]], out_png: Path, title: str, variant: str) -> None:
    """
    Separate image per FCGR variant ("raw" or "norm"):
      Columns = samplers
      Rows    = metrics
      Lines   = ph
      X axis  = resolution ticks

    Input rows are already averaged across seeds.

    Important:
      MCC now uses the same y-scale across all sampler columns in the figure.
    """
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fam = f"fcgr_{variant}"

    rows_v = [r for r in rows if r.get("encoding_family") == fam and r.get("res") is not None]
    if not rows_v:
        return

    samplers = sorted({r["sampler"] for r in rows_v})
    ph_levels = sorted({int(r["ph"]) for r in rows_v})
    res_levels = sorted({int(r["res"]) for r in rows_v})

    x_pos = {res: i for i, res in enumerate(res_levels)}
    x_ticks = list(range(len(res_levels)))
    x_ticklabels = [str(r) for r in res_levels]

    metrics = [
        ("neg_precision", "RN purity (neg_precision)"),
        ("fn_rate", "RN contamination (fn_rate)"),
        ("neg_recall", "Negative recall (neg_recall)"),
        ("mcc", "MCC (mcc)"),
        ("purity_gain", "Purity gain over baseline"),
        ("f1_score", "F1 score"),
        ("informedness", "Informedness"),
    ]

    # Shared limits across samplers for each metric in this figure.
    # The important one for your use case is MCC.
    shared_ylims: Dict[str, Optional[Tuple[float, float]]] = {}
    for metric_key, _ in metrics:
        if metric_key in ("neg_precision", "fn_rate", "neg_recall", "f1_score"):
            shared_ylims[metric_key] = (0.0, 1.0)
        else:
            shared_ylims[metric_key] = _metric_ylim(rows_v, metric_key)

    n_rows = len(metrics)
    n_cols = max(1, len(samplers))

    fig_w = max(10, 3.2 * n_cols)
    fig_h = max(8, 2.8 * n_rows)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)

    bucket: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for r in rows_v:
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

            ylim = shared_ylims.get(metric_key)
            if ylim is not None:
                ax.set_ylim(*ylim)

            ax.grid(True, alpha=0.3)
            ax.set_xticks(x_ticks)
            ax.set_xticklabels(x_ticklabels, rotation=0)

            if row_i == 0:
                ax.set_title(sampler)
            if col == 0:
                ax.set_ylabel(metric_label)
            if row_i == n_rows - 1:
                ax.set_xlabel("FCGR resolution")

    _legend_once(fig)
    fig.suptitle(title, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def plot_ohe_kmer(rows: List[Dict[str, Any]], out_png: Path, title: str) -> None:
    """
    One image containing OHE + KMER together:
      X axis  = categorical encoding labels (ohe, kmer_2, kmer_3, ...)
      Columns = samplers
      Rows    = metrics
      Lines   = ph

    Input rows are already averaged across seeds.

    Important:
      MCC now uses the same y-scale across all sampler columns in the figure.
    """
    out_png.parent.mkdir(parents=True, exist_ok=True)

    rows_e = [r for r in rows if r.get("encoding_family") in ("ohe", "kmer")]
    if not rows_e:
        return

    samplers = sorted({r["sampler"] for r in rows_e})
    ph_levels = sorted({int(r["ph"]) for r in rows_e})

    enc_labels = sorted({r["encoding_label"] for r in rows_e})
    kmers = []
    for e in enc_labels:
        if e.startswith("kmer_"):
            try:
                kmers.append((int(e.split("_", 1)[1]), e))
            except Exception:
                kmers.append((10**9, e))
    kmers.sort(key=lambda t: t[0])

    ordered_enc = []
    if "ohe" in enc_labels:
        ordered_enc.append("ohe")
    ordered_enc.extend([e for _, e in kmers])
    for e in enc_labels:
        if e not in ordered_enc:
            ordered_enc.append(e)

    x_pos = {lab: i for i, lab in enumerate(ordered_enc)}
    x_ticks = list(range(len(ordered_enc)))
    x_ticklabels = ordered_enc

    metrics = [
        ("neg_precision", "RN purity (neg_precision)"),
        ("fn_rate", "RN contamination (fn_rate)"),
        ("neg_recall", "Negative recall (neg_recall)"),
        ("mcc", "MCC (mcc)"),
        ("purity_gain", "Purity gain"),
        ("f1_score", "F1 score"),
        ("informedness", "Informedness"),
    ]

    # Shared limits across samplers for each metric in this figure.
    # The important one for your use case is MCC.
    shared_ylims: Dict[str, Optional[Tuple[float, float]]] = {}
    for metric_key, _ in metrics:
        if metric_key in ("neg_precision", "fn_rate", "neg_recall", "f1_score"):
            shared_ylims[metric_key] = (0.0, 1.0)
        else:
            shared_ylims[metric_key] = _metric_ylim(rows_e, metric_key)

    n_rows = len(metrics)
    n_cols = max(1, len(samplers))

    fig_w = max(10, 3.2 * n_cols)
    fig_h = max(8, 2.8 * n_rows)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)

    bucket: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for r in rows_e:
        bucket.setdefault((r["sampler"], int(r["ph"])), []).append(r)
    for k in list(bucket.keys()):
        bucket[k] = sorted(bucket[k], key=lambda x: x_pos.get(x["encoding_label"], 10**9))

    for col, sampler in enumerate(samplers):
        for row_i, (metric_key, metric_label) in enumerate(metrics):
            ax = axes[row_i][col]

            for ph in ph_levels:
                rr = bucket.get((sampler, ph), [])
                if not rr:
                    continue
                xs = [x_pos[str(x["encoding_label"])] for x in rr]
                ys = [float(x[metric_key]) for x in rr]
                ax.plot(xs, ys, marker="o", label=f"ph{ph:02d}")

            ylim = shared_ylims.get(metric_key)
            if ylim is not None:
                ax.set_ylim(*ylim)

            ax.grid(True, alpha=0.3)
            ax.set_xticks(x_ticks)
            ax.set_xticklabels(x_ticklabels, rotation=0)

            if row_i == 0:
                ax.set_title(sampler)
            if col == 0:
                ax.set_ylabel(metric_label)
            if row_i == n_rows - 1:
                ax.set_xlabel("Encoding (OHE / KMER)")

    _legend_once(fig)
    fig.suptitle(title, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


# ============================================================
# Main
# ============================================================
def main() -> None:
    # ----------------------------
    # DEFAULT CONFIG (edit here)
    # ----------------------------
    
    OUT_ROOT = Path("outputs/peptidereactor/sampling")
    DATA_ROOT = Path("data")
    OUT_DIR = Path("outputs/peptidereactor/analysis")

    PH_FILTER: Optional[set[int]] = None
    RES_FILTER: Optional[set[int]] = None

    # ----------------------------
    # Setup
    # ----------------------------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    def is_hiv_problem(problem_name: str) -> bool:
        return "hiv" in problem_name.lower()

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

        sampler_files = find_sampler_outputs(problem_dir)
        if not sampler_files:
            print(f"[skip] {problem}: no sampler outputs (sampling_*.h5) found")
            continue

        rows_problem_per_seed: List[Dict[str, Any]] = []

        for h5_out in sampler_files:
            sampler_name = sampler_from_file(h5_out)

            try:
                with h5py.File(h5_out, "r") as hf:
                    for seed, ph, ph_group in iter_seed_ph_groups(hf):
                        if PH_FILTER is not None and ph not in PH_FILTER:
                            continue

                        for enc_fam, res, enc_label, subg in iter_encoding_subgroups(ph_group):
                            if res is not None and RES_FILTER is not None and int(res) not in RES_FILTER:
                                continue

                            orig_idx, y_assigned = load_indices(subg)
                            m = compute_metrics_from_group(subg, orig_idx, y_assigned)

                            rows_problem_per_seed.append(
                                {
                                    "problem": problem,
                                    "orig_file": str(orig_h5),
                                    "file": h5_out.name,
                                    "sampler": sampler_name,
                                    "seed": int(seed),
                                    "ph": int(ph),
                                    "encoding_family": enc_fam,
                                    "encoding_label": enc_label,
                                    "res": (int(res) if res is not None else None),
                                    **m,
                                }
                            )
            except Exception as e:
                print(f"[warn] {problem}: failed reading {h5_out.name}: {e}")
                continue

        if not rows_problem_per_seed:
            print(f"[skip] {problem}: no rows produced")
            continue

        rows_problem = aggregate_rows_over_seeds(rows_problem_per_seed)

        out_csv = OUT_DIR / f"detailed/{problem}/{problem}_sampling_report.csv"
        save_csv(rows_problem, out_csv)
        print(f"[ok] {problem}: wrote {out_csv}")

        plot_fcgr_variant(
            rows_problem,
            OUT_DIR / f"detailed/{problem}/{problem}_fcgr_raw_metrics.png",
            title=f"{problem} — FCGR RAW sampling quality vs resolution (avg over seeds)",
            variant="raw",
        )
        plot_fcgr_variant(
            rows_problem,
            OUT_DIR / f"detailed/{problem}/{problem}_fcgr_norm_metrics.png",
            title=f"{problem} — FCGR NORM sampling quality vs resolution (avg over seeds)",
            variant="norm",
        )
        plot_ohe_kmer(
            rows_problem,
            OUT_DIR / f"detailed/{problem}/{problem}_ohe_kmer_metrics.png",
            title=f"{problem} — OHE + KMER sampling quality (avg over seeds)",
        )

        if any(r.get("encoding_family") == "fcgr_raw" for r in rows_problem):
            print(f"[ok] {problem}: wrote {OUT_DIR / f'{problem}_fcgr_raw_metrics.png'}")
        if any(r.get("encoding_family") == "fcgr_norm" for r in rows_problem):
            print(f"[ok] {problem}: wrote {OUT_DIR / f'{problem}_fcgr_norm_metrics.png'}")
        if any(r.get("encoding_family") in ("ohe", "kmer") for r in rows_problem):
            print(f"[ok] {problem}: wrote {OUT_DIR / f'{problem}_ohe_kmer_metrics.png'}")

        all_rows.extend(rows_problem)

    if not all_rows:
        raise SystemExit("No results produced for any problem.")

    out_csv_all = OUT_DIR / "ALLPROBLEMS_sampling_report.csv"
    save_csv(all_rows, out_csv_all)
    hiv_rows = [row for row in all_rows if "hiv" in str(row.get("problem", "")).lower()]
    nonhiv_rows = [row for row in all_rows if "hiv" not in str(row.get("problem", "")).lower()]
    print(f"[ok] wrote {out_csv_all}")
    print("Generating global variance and trend plots...")
    
    plot_global_trends_faceted_by_ph(all_rows, OUT_DIR / "global", metric="mcc")
    plot_global_trends_faceted_by_ph(all_rows, OUT_DIR / "global", metric="fn_rate")
    
    plot_global_variance_box(all_rows, OUT_DIR / "global/ALLPROBLEMS_mcc_boxplot.png", metric="mcc")
    plot_global_variance_box(all_rows, OUT_DIR / "global/ALLPROBLEMS_fn_rate_boxplot.png", metric="fn_rate")

    plot_global_variance_violin_by_ph(all_rows, OUT_DIR / "global", "mcc")
    plot_global_variance_violin_by_ph(all_rows, OUT_DIR / "global", "fn_rate")

    print("Generating Master Encoding Comparison plots...")
    plot_master_encoding_comparison(all_rows, OUT_DIR, metric="mcc", target_ph=4)
    plot_master_encoding_comparison(all_rows, OUT_DIR, metric="fn_rate", target_ph=4)

    print("Generating Resolution Trajectory plots...")
    plot_resolution_trajectories(all_rows, OUT_DIR / "detailed", metric="mcc", target_ph=4)
    plot_resolution_trajectories(all_rows, OUT_DIR / "detailed", metric="fn_rate", target_ph=4)

    print("Generating Combined Resolution Trajectory plots...")
    plot_combined_resolution_trajectories(all_rows, OUT_DIR, metric="mcc", target_ph=4)
    plot_combined_resolution_trajectories(all_rows, OUT_DIR, metric="fn_rate", target_ph=4)
    plot_combined_resolution_trajectories(hiv_rows, OUT_DIR/"hiv_only", metric="mcc", target_ph=4)
    plot_combined_resolution_trajectories(nonhiv_rows, OUT_DIR/"nonhiv_only", metric="mcc", target_ph=4)
    
    print("[ok] Global plots finished.")

    # creating global reports comparing HIV vs NON_HIV problems, averaged across all seeds and problems in each category
    global_sets = {
        "ALL": lambda p: True,
        "HIV": lambda p: is_hiv_problem(p),
        "NON_HIV": lambda p: not is_hiv_problem(p),
    }
    rows_all = aggregate_over_problems(all_rows, lambda p: True)
    rows_hiv = aggregate_over_problems(all_rows, is_hiv_problem)
    rows_non = aggregate_over_problems(all_rows, lambda p: not is_hiv_problem(p))

    all_sets = {
        "ALL": rows_all,
        "HIV": rows_hiv,
        "NON_HIV": rows_non,
    }

    plot_global_comparison_fcgr(
        all_sets,
        OUT_DIR / "GLOBAL_COMPARISON_fcgr_raw.png",
        "Global comparison — FCGR RAW",
        "raw",
    )

    plot_global_comparison_fcgr(
        all_sets,
        OUT_DIR / "GLOBAL_COMPARISON_fcgr_norm.png",
        "Global comparison — FCGR NORM",
        "norm",
    )
    
    # now also comparing ph levels 

    rows_all_ph = aggregate_over_problems_keep_ph(all_rows, lambda p: True)
    rows_hiv_ph = aggregate_over_problems_keep_ph(all_rows, is_hiv_problem)
    rows_non_ph = aggregate_over_problems_keep_ph(all_rows, lambda p: not is_hiv_problem(p))

    plot_fcgr_variant(
        rows_all_ph,
        OUT_DIR / "ALL_PROBLEMS_PH_fcgr_raw.png",
        "All problems — FCGR RAW (avg over problems, PH comparison)",
        "raw",
    )

    plot_fcgr_variant(
        rows_hiv_ph,
        OUT_DIR / "HIV_PROBLEMS_PH_fcgr_raw.png",
        "HIV problems — FCGR RAW (avg over problems, PH comparison)",
        "raw",
    )

    plot_fcgr_variant(
        rows_non_ph,
        OUT_DIR / "NON_HIV_PROBLEMS_PH_fcgr_raw.png",
        "Non-HIV problems — FCGR RAW (avg over problems, PH comparison)",
        "raw",
    )

    plot_fcgr_variant(
        rows_all_ph,
        OUT_DIR / "ALL_PROBLEMS_PH_fcgr_norm.png",
        "All problems — FCGR NORM (avg over problems, PH comparison)",
        "norm",
    )

    plot_fcgr_variant(
        rows_hiv_ph,
        OUT_DIR / "HIV_PROBLEMS_PH_fcgr_norm.png",
        "HIV problems — FCGR NORM (avg over problems, PH comparison)",
        "norm",
    )

    plot_fcgr_variant(
        rows_non_ph,
        OUT_DIR / "NON_HIV_PROBLEMS_PH_fcgr_norm.png",
        "Non-HIV problems — FCGR NORM (avg over problems, PH comparison)",
        "norm",
    )
    

    print(f"[ok] wrote global report")


if __name__ == "__main__":
    main()