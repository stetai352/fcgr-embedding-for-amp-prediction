#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path
import re
import numpy as np
import h5py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Project Root Fix
_project_root = Path(__file__).resolve().parents[2]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from scripts.helpers.config_loader import load_config, get_config
from scripts.helpers.helpers import printv, log_time

# ---------------------------------------------------------
# Parsing Logic
# ---------------------------------------------------------
def _parse_info_from_stem(stem: str):
    # 1. Encoding
    encoding = "fcgr" # Default / Fallback
    if "_ohe" in stem:
        encoding = "ohe"
    elif "_fcgr" in stem:
        encoding = "fcgr"
    elif "_kmer" in stem:
        match = re.search(r"kmer_?(\d+)?", stem)
        if match:
            encoding = f"kmer_{match.group(1)}" if match.group(1) else "kmer"
    
    # 2. Ratio / QN
    ratio_val = 0.0 # Default
    
    qn_match = re.search(r"_qn(\d+)", stem)
    ratio_match = re.search(r"ratio([0-9\.]+)", stem)

    if ratio_match:
        try: ratio_val = float(ratio_match.group(1))
        except: pass
    elif qn_match:
        try: ratio_val = int(qn_match.group(1)) / 100.0
        except: pass

    return encoding, ratio_val

def _read_attr(hf, keys, type_func=str):
    if isinstance(keys, str): keys = [keys]
    for key in keys:
        if key in hf.attrs:
            try:
                v = hf.attrs[key]
                if isinstance(v, (bytes, bytearray)): v = v.decode()
                return type_func(v)
            except: continue
    return None

# ---------------------------------------------------------
# Main Visualization
# ---------------------------------------------------------
@log_time("compare_encodings")
def main():
    load_config("sample_config.yaml")
    cfg = get_config()
    
    samp_cfg = cfg.get("sampling", {})
    out_root = Path(samp_cfg.get("peptidereactor_out_path", "./outputs/peptidereactor"))
    analysis_dir = Path(samp_cfg.get("analysis_out_path", "./outputs/peptidereactor/analysis"))
    
    comp_dir = analysis_dir / "comparison"
    comp_dir.mkdir(parents=True, exist_ok=True)
    
    files = sorted(out_root.rglob("*.h5"))
    printv(f"Scanning {len(files)} files for comparison...", "info")
    
    data = []
    
    # 1. Daten laden
    for f in files:
        if "balanced_bins" in f.name: continue 

        try:
            with h5py.File(f, "r") as hf:
                sampler = _read_attr(hf, "sampler")
                fn_rate = _read_attr(hf, ["fn_rate", "FN_rate"], float)
                tn_recall = _read_attr(hf, ["tn_recall", "TN_recall"], float)
                
                if not sampler:
                    for s in ["spy", "decoy", "random", "nnpu", "centroid", "ocsvm", "iforest", "self_training", "class_posterior"]:
                        if f"_{s}" in f.stem: sampler = s; break
                
                if not sampler or fn_rate is None: continue

                enc, ratio_val = _parse_info_from_stem(f.stem)
                
                attr_qn = _read_attr(hf, ["unlabeled_qn", "hide_pos_frac"], float)
                if attr_qn is not None:
                    if attr_qn > 1.0: attr_qn /= 100.0
                    ratio_val = attr_qn

                data.append({
                    "Strategy": sampler,
                    "Encoding": enc,
                    "Difficulty": ratio_val, 
                    "FN_Rate": fn_rate,
                    "TN_Recall": tn_recall
                })
        except: pass

    if not data:
        printv("Keine Daten gefunden.", "error"); return

    df = pd.DataFrame(data)
    
    # Wir erstellen eine schöne Label-Spalte für die Legende und sortieren danach
    df.sort_values(by=["Encoding", "Difficulty"], inplace=True)
    df["Hidden Fraction"] = df["Difficulty"].apply(lambda x: f"{x:.2f}")
    
    printv(f"Daten geladen. Encodings: {df['Encoding'].unique()}", "info")
    df.to_csv(comp_dir / "encoding_comparison_data.csv", index=False)

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.3)

    # ---------------------------------------------------------
    # PLOT 1: Globaler Vergleich (Boxplots mit Hue = Difficulty)
    # ---------------------------------------------------------
    # Jetzt aufgeschlüsselt nach Hidden Fraction
    plt.figure(figsize=(14, 8))
    
    sns.boxplot(
        data=df, 
        x="Encoding", 
        y="FN_Rate", 
        hue="Hidden Fraction", # <--- Das ist neu!
        palette="viridis",     # Verlauf von dunkel (leicht) zu hell (schwer)
        showfliers=False
    )
    
    # Optional: Stripplot weglassen, da es sonst zu voll wird mit dem Hue
    # Oder ganz dezent:
    # sns.stripplot(data=df, x="Encoding", y="FN_Rate", hue="Hidden Fraction", dodge=True, color="black", alpha=0.1, size=2, legend=False)

    plt.title("FNrate auf Encodings mit Quantilen 0.1-0.9")
    plt.ylabel("FN Rate")
    plt.xlabel("Encoding Method")
    plt.ylim(-0.02, 0.6)
    plt.legend(title="Hidden Fraction (QN)", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(comp_dir / "comp_global_boxplot_fn.png", dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # PLOT 2: Pareto Front (Scatter) - Encoding als Farbe
    # ---------------------------------------------------------
    df_avg = df.groupby(["Strategy", "Encoding"]).mean(numeric_only=True).reset_index()
    
    plt.figure(figsize=(11, 9))
    sns.scatterplot(
        data=df_avg, 
        x="FN_Rate", 
        y="TN_Recall", 
        hue="Encoding",    
        style="Strategy",  
        s=200, 
        alpha=0.8,
        palette="bright"
    )
    plt.title("Encoding Avg over qn's")
    plt.xlabel("FN Rate")
    plt.ylabel("TN Recall")
    plt.xlim(-0.02, 0.6)
    plt.ylim(0, 1.05)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title="Legende")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(comp_dir / "comp_scatter_pareto.png", dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # PLOT 3: Der "Stress-Test" (Lineplots pro Sampler)
    # ---------------------------------------------------------
    unique_samplers = df["Strategy"].unique()
    
    for samp in unique_samplers:
        df_samp = df[df["Strategy"] == samp]
        if df_samp.empty: continue
        
        plt.figure(figsize=(8, 6))
        sns.lineplot(
            data=df_samp,
            x="Difficulty",
            y="FN_Rate",
            hue="Encoding",
            style="Encoding",
            markers=True,
            dashes=False,
            linewidth=2.5,
            palette="tab10"
        )
        plt.title(f"HideLvl Performance: {samp.upper()} (Reinheit)")
        plt.xlabel("Hidden Fraction")
        plt.ylabel("FN Rate")
        plt.ylim(-0.05, 0.6)
        plt.legend(title="Encoding")
        plt.grid(True, linestyle=":")
        plt.tight_layout()
        plt.savefig(comp_dir / f"stress_test_fn_{samp}.png", dpi=300)
        plt.close()

    printv(f"Fertig! Alle Vergleichsplots in: {comp_dir}", "info")

if __name__ == "__main__":
    main()
