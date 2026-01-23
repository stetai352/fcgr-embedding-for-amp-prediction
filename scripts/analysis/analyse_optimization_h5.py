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
# Helper: Metadaten aus Dateinamen extrahieren
# ---------------------------------------------------------
def _parse_info_from_stem(stem: str):
    """
    Versucht Encoding und Ratio/QN aus dem Dateinamen zu lesen.
    Unterstützt jetzt auch: _qn85 (für 0.85)
    """
    # 1. Encoding
    encoding = "fcgr" # Default
    if "_ohe" in stem:
        encoding = "ohe"
    elif "_fcgr" in stem:
        encoding = "fcgr"
    elif "_kmer" in stem:
        # Extrahiere kmer_2, kmer_3 etc.
        match = re.search(r"kmer_?(\d+)?", stem)
        if match:
            encoding = f"kmer_{match.group(1)}" if match.group(1) else "kmer"
    
    # 2. Ratio / QN (Imbalance Level)
    # Wir suchen nach Patterns im Dateinamen
    ratio_label = "original"
    sort_val = 0.0

    # Pattern A: _ratio0.9
    ratio_match = re.search(r"ratio([0-9\.]+)", stem)
    
    # Pattern B: _qn85 (bedeutet 0.85 hidden) -> Das nutzt dein Optimizer Code!
    qn_match = re.search(r"_qn(\d+)", stem)

    if ratio_match:
        try:
            val = float(ratio_match.group(1))
            ratio_label = f"Ratio {val}"
            sort_val = val
        except ValueError:
            pass
    elif qn_match:
        try:
            val = int(qn_match.group(1))
            # qn85 -> 85% hidden -> "QN 0.85"
            ratio_label = f"QN {val/100:.2f}"
            sort_val = val / 100.0
        except ValueError:
            pass

    return encoding, ratio_label, sort_val

# ---------------------------------------------------------
# Helper: Attribute sicher lesen
# ---------------------------------------------------------
def _read_attr(hf, keys, type_func=str):
    """Liest das erste gefundene Attribut aus einer Liste von Keys."""
    if isinstance(keys, str):
        keys = [keys]
    
    for key in keys:
        if key in hf.attrs:
            try:
                v = hf.attrs[key]
                if isinstance(v, (bytes, bytearray)):
                    v = v.decode()
                return type_func(v)
            except:
                continue
    return None

# ---------------------------------------------------------
# Hauptlogik
# ---------------------------------------------------------
@log_time("visualize_boxplots")
def main():
    # 1. Config laden
    load_config("sample_config.yaml")
    cfg = get_config()
    
    samp_cfg = cfg.get("sampling", {})
    out_root = Path(samp_cfg.get("peptidereactor_out_path", "./outputs/peptidereactor"))
    analysis_dir = Path(samp_cfg.get("analysis_out_path", "./outputs/peptidereactor/analysis"))
    
    # Ordner für Plots erstellen
    plot_dir = analysis_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    
    input_filename = samp_cfg.get("input_file", "balanced_bins_dataset.h5")

    if not out_root.exists():
        printv(f"Ordner nicht gefunden: {out_root}", "error")
        return

    # 2. Daten sammeln
    files = sorted(out_root.rglob("*.h5"))
    printv(f"Scanne {len(files)} Dateien...", "info")
    
    data = []

    for f in files:
        if f.name == input_filename: continue

        try:
            with h5py.File(f, "r") as hf:
                # Metadaten lesen
                sampler = _read_attr(hf, "sampler")
                
                # Performance Metriken
                fn_rate = _read_attr(hf, ["fn_rate", "FN_rate"], float)
                tn_recall = _read_attr(hf, ["tn_recall", "TN_recall"], float)
                
                # Fallback Sampler Name
                if not sampler:
                    for s in ["spy", "decoy", "random", "nnpu", "centroid", "ocsvm", "iforest", "self_training", "class_posterior"]:
                        if f"_{s}" in f.stem:
                            sampler = s
                            break
                
                if not sampler: continue 
                
                # Encoding & Ratio aus Namen holen
                enc, ratio_label, ratio_sort = _parse_info_from_stem(f.stem)
                
                # Wenn Attribut 'unlabeled_qn' existiert, können wir das auch nutzen
                attr_qn = _read_attr(hf, ["unlabeled_qn", "hide_pos_frac"], float)
                if attr_qn is not None and ratio_label == "original":
                    ratio_label = f"QN {attr_qn:.2f}"
                    ratio_sort = attr_qn

                # Check ob Metriken da sind
                if fn_rate is not None and tn_recall is not None:
                    data.append({
                        "Problem": f.parent.name,
                        "Strategy": sampler,
                        "Encoding": enc,
                        "Ratio_Label": ratio_label,
                        "Ratio_Sort": ratio_sort,
                        "FN_Rate": fn_rate,      # Contamination
                        "TN_Recall": tn_recall   # Yield
                    })
                    
        except Exception as e:
            printv(f"Fehler bei {f.name}: {e}", "warning")

    if not data:
        printv("Keine validen Daten gefunden.", "error")
        return

    df = pd.DataFrame(data)
    printv(f"Daten geladen: {len(df)} Einträge.", "info")
    
    # Sortieren nach Ratio
    df.sort_values(by=["Encoding", "Ratio_Sort", "Strategy"], inplace=True)
    
    df.to_csv(analysis_dir / "visualization_data.csv", index=False)

    # ---------------------------------------------------------
    # 3. Visualisierung
    # ---------------------------------------------------------
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    
    encodings = df["Encoding"].unique()
    
    for enc in encodings:
        printv(f"--- Plots für Encoding: {enc} ---", "info")
        df_enc = df[df["Encoding"] == enc].copy()
        
        # Ratios für korrekte Legenden-Reihenfolge
        ratios = sorted(df_enc["Ratio_Label"].unique(), key=lambda x: df_enc[df_enc["Ratio_Label"]==x]["Ratio_Sort"].iloc[0])

        # --- PLOT A: FN Rate (Reinheit) ---
        plt.figure(figsize=(14, 7))
        sns.boxplot(
            data=df_enc,
            x="Strategy",
            y="FN_Rate",
            hue="Ratio_Label",
            hue_order=ratios,
            palette="viridis",
            showfliers=False
        )
        # Streuung anzeigen
        sns.stripplot(
            data=df_enc,
            x="Strategy",
            y="FN_Rate",
            hue="Ratio_Label",
            hue_order=ratios,
            dodge=True,
            color="black",
            alpha=0.2,
            size=3,
            legend=False
        )
        plt.title(f"FN Rate (Reinheit) - {enc}")
        plt.ylim(-0.02, 0.5) # Zoom auf relevante Bereich
        plt.legend(title="Hidden Fraction", bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(plot_dir / f"boxplot_fn_rate_{enc}_det.png", dpi=300)
        plt.close()

        # --- PLOT B: Trade-off (Scatter) ---
        plt.figure(figsize=(10, 8))
        # Mittelwerte pro Strategie und Ratio
        df_avg = df_enc.groupby(["Strategy", "Ratio_Label"]).mean(numeric_only=True).reset_index()
        
        sns.scatterplot(
            data=df_avg,
            x="FN_Rate",
            y="TN_Recall",
            hue="Strategy",
            style="Ratio_Label", # Verschiedene Symbole für Ratios
            s=150,
            alpha=0.8,
            palette="deep"
        )
        plt.title(f"Trade-off: Reinheit vs Menge - {enc}")
        plt.xlabel("FN Rate (Fehler) ↓")
        plt.ylabel("TN Recall (Ausbeute) ↑")
        plt.xlim(-0.02, 0.6)
        plt.ylim(0, 1.05)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(plot_dir / f"scatter_tradeoff_{enc}_det.png", dpi=300)
        plt.close()

    printv(f"Fertig! Plots in: {plot_dir}", "info")

if __name__ == "__main__":
    main()
