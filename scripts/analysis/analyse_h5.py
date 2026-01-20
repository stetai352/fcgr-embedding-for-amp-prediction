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
    Versucht Encoding und Ratio aus dem Dateinamen zu lesen.
    Beispiel: acp_anticp_spy_ohe_ratio0.9_optimized
    """
    # 1. Encoding
    encoding = "unknown" # Default
    if "_ohe" in stem:
        encoding = "ohe"
    elif "_fcgr" in stem:
        encoding = "fcgr"
    elif "_kmer_" in stem:
        match = re.search(r'_kmer_(\d+)', stem)
        if match:
            encoding = f"kmer_{int(match.group(1))}"
    
    # 2. Ratio
    ratio = "original"
    # Sucht nach pattern "ratio" gefolgt von Zahlen und Punkten
    ratio_match = re.search(r"ratio([0-9\.]+)", stem)
    if ratio_match:
        try:
            ratio = float(ratio_match.group(1))
        except ValueError:
            pass

    return encoding, ratio

# ---------------------------------------------------------
# Helper: Attribute sicher lesen
# ---------------------------------------------------------
def _read_attr(hf, key, type_func=str):
    try:
        if key not in hf.attrs:
            return None
        v = hf.attrs[key]
        if isinstance(v, (bytes, bytearray)):
            v = v.decode()
        return type_func(v)
    except Exception:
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
                fn_rate = _read_attr(hf, "fn_rate", float)
                tn_recall = _read_attr(hf, "tn_recall", float)
                
                # Wenn kein Sampler im Attribut steht, versuchen wir es aus dem Namen
                if not sampler:
                    for s in ["spy", "decoy", "random", "nnpu", "centroid", "ocsvm", "iforest", "self_training"]:
                        if f"_{s}" in f.stem:
                            sampler = s
                            break
                
                if not sampler: continue # Datei überspringen
                
                # Encoding & Ratio aus Namen holen
                enc, ratio = _parse_info_from_stem(f.stem)
                
                # Check ob Metriken da sind
                if fn_rate is not None and tn_recall is not None:
                    data.append({
                        "Problem": f.parent.name, # z.B. acp, amp
                        "Strategy": sampler,
                        "Encoding": enc,
                        "Ratio": ratio,
                        "FN_Rate": fn_rate,      # Gift (Contamination)
                        "TN_Recall": tn_recall   # Ausbeute (Yield)
                    })
                    
        except Exception as e:
            printv(f"Fehler bei {f.name}: {e}", "warning")

    if not data:
        printv("Keine validen Daten gefunden. Haben die H5-Dateien Attribute?", "error")
        return

    df = pd.DataFrame(data)
    printv(f"Daten geladen: {len(df)} Einträge.", "info")
    
    # CSV Backup speichern
    df.to_csv(analysis_dir / "visualization_data.csv", index=False)

    # ---------------------------------------------------------
    # 3. Visualisierung
    # ---------------------------------------------------------
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    
    # Wir erstellen Plots GETRENNT für jedes Encoding (FCGR vs OHE)
    encodings = df["Encoding"].unique()
    
    for enc in encodings:
        printv(f"--- Erstelle Plots für Encoding: {enc} ---", "info")
        df_enc = df[df["Encoding"] == enc].copy()
        
        # Sortierung der Ratio für saubere Legenden
        if "Ratio" in df_enc.columns:
            try:
                # Versuch, Ratio numerisch zu sortieren
                df_enc["Ratio"] = df_enc["Ratio"].astype(str) # Erstmal String für Plotting
                ratios = sorted(df_enc["Ratio"].unique(), key=lambda x: float(x) if x.replace('.', '', 1).isdigit() else -1)
            except:
                ratios = df_enc["Ratio"].unique()
        
        # --- PLOT A: Boxplots Contamination (FN Rate) ---
        plt.figure(figsize=(12, 6))
        sns.boxplot(
            data=df_enc,
            x="Strategy",
            y="FN_Rate",
            hue="Ratio",
            hue_order=ratios,
            palette="viridis",
            showfliers=False # Outlier ausblenden für bessere Lesbarkeit
        )
        sns.stripplot( # Punkte darüber legen
            data=df_enc,
            x="Strategy",
            y="FN_Rate",
            hue="Ratio",
            hue_order=ratios,
            dodge=True,
            color="black",
            alpha=0.3,
            size=3,
            legend=False
        )
        plt.title(f"Wie 'schmutzig' sind die Negative? (FN Rate) - {enc.upper()}")
        plt.ylabel("False Negative Rate (Niedriger ist besser)")
        plt.xlabel("Sampling Strategie")
        plt.ylim(-0.02, 0.4) # Zoom auf den wichtigen Bereich (0-40%)
        plt.legend(title="Imbalance Ratio", bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(plot_dir / f"boxplot_fn_rate_{enc}.png", dpi=300)
        plt.close()

        # --- PLOT B: Boxplots Yield (TN Recall) ---
        plt.figure(figsize=(12, 6))
        sns.boxplot(
            data=df_enc,
            x="Strategy",
            y="TN_Recall",
            hue="Ratio",
            hue_order=ratios,
            palette="magma",
            showfliers=False
        )
        plt.title(f"Wie viele Daten bleiben übrig? (TN Recall) - {enc.upper()}")
        plt.ylabel("True Negative Recall (Höher ist besser)")
        plt.xlabel("Sampling Strategie")
        plt.ylim(0, 1.05)
        plt.legend(title="Imbalance Ratio", bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(plot_dir / f"boxplot_tn_recall_{enc}.png", dpi=300)
        plt.close()

        # --- PLOT C: Der "Negative ROC" Trade-off (Scatter) ---
        # Dies ist der wichtigste Plot für die wissenschaftliche Diskussion
        plt.figure(figsize=(10, 8))
        
        # Wir mitteln über die Probleme, um EINEN Punkt pro Strategie/Ratio zu haben
        df_avg = df_enc.groupby(["Strategy", "Ratio"]).mean(numeric_only=True).reset_index()
        
        sns.scatterplot(
            data=df_avg,
            x="FN_Rate",
            y="TN_Recall",
            hue="Strategy",
            style="Ratio", # Unterschiedliche Symbole für Ratios
            s=150, # Größe der Punkte
            alpha=0.8,
            palette="deep"
        )
        
        plt.title(f"Trade-off: Reinheit vs. Menge - {enc.upper()}")
        plt.xlabel("Fehler: False Negative Rate (← Besser)")
        plt.ylabel("Menge: True Negative Recall (↑ Besser)")
        plt.xlim(-0.02, 0.5) # Fokus auf linken Bereich
        plt.ylim(0, 1.05)
        plt.axvline(0, color='gray', linestyle='--', alpha=0.3)
        plt.axhline(1, color='gray', linestyle='--', alpha=0.3)
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(plot_dir / f"scatter_tradeoff_{enc}.png", dpi=300)
        plt.close()

    printv(f"Fertig! Plots gespeichert in: {plot_dir}", "info")

if __name__ == "__main__":
    main()