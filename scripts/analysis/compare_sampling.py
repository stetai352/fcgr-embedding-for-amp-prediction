#!/usr/bin/env python3
"""
Vergleicht Sampling-Ergebnisse mit der wahren Verteilung (Original-H5)
und erzeugt sowohl CSV-Reports als auch Plots.

Annahme:
- Original-HDF5: y ∈ {0,1}, 1 = wahr positiv, 0 = wahr negativ.
- Sampling:
    - Sampler tun so, als wären alle 0er unlabeled.
    - Gesampelte H5-Dateien enthalten:
        - X: Subset der Beispiele
        - y: 1 = positiv, 0 = als negativ (RN) verwendet
        - orig_idx: Index in der Originaldatei

Ziel:
- Messen, wie gut die Sampling-Methoden die wahren Negativen wiederfinden.
- Metriken pro Datei & Strategie + aggregiert:
    - RN_precision: Anteil echte Negative unter RN
    - RN_neg_recall: Anteil aller wahren Negativen, die als RN gewählt wurden
    - dropped_true_neg: wie viele echte Negative überhaupt nicht benutzt werden
- Zusätzlich: Plots, die die Performance über den Durchschnitt der Datensätze vergleichen.
"""

from pathlib import Path
import numpy as np
import h5py
import csv
import pandas as pd
import matplotlib.pyplot as plt

from scripts.helpers.config_loader import load_config, get_config
from scripts.helpers.helpers import printv, log_time


def _suffix_match(stem: str, strategies):
    """
    Robust: erkennt Strategien als Suffix im Dateinamen.
    Beispiele:
      stem = 'acp_anticp_decoy'            -> ('acp_anticp', 'decoy')
      stem = 'acp_anticp_class_posterior'  -> ('acp_anticp', 'class_posterior')
    """
    for strat in strategies:
        suf = "_" + strat
        if stem.endswith(suf):
            base = stem[: -len(suf)]
            return base, strat
    return None, None


def _compute_counts(y_orig, y_samp, orig_idx):
    """
    y_orig: true labels from original H5 (0 = true negative, 1 = true positive)
    y_samp: labels in sampled H5 (1 = positive, 0 = RN-negativ)
    orig_idx: indices into y_orig for each sampled example

    Gibt ein Dict zurück mit:
      - tn_rn:   echte Negative, die als RN gewählt wurden
      - fn_rn:   echte Positive, die fälschlich als RN gewählt wurden (Fehler)
      - tp_pos:  echte Positive, die im Sample positiv sind
      - fp_pos:  echte Negative, die im Sample positiv sind (sollte 0 sein)
    """
    y_true = y_orig[orig_idx].astype(int)
    y_pred = y_samp.astype(int)

    assert y_true.shape == y_pred.shape

    rn_mask = y_pred == 0   # RN
    pos_mask = y_pred == 1  # als positiv im Sample

    tn_rn = int(np.sum((y_true == 0) & rn_mask))
    fn_rn = int(np.sum((y_true == 1) & rn_mask))

    tp_pos = int(np.sum((y_true == 1) & pos_mask))
    fp_pos = int(np.sum((y_true == 0) & pos_mask))

    return {
        "tn_rn": tn_rn,
        "fn_rn": fn_rn,
        "tp_pos": tp_pos,
        "fp_pos": fp_pos,
    }


@log_time("compare_sampling_and_plot")
def compare_sampling_and_plot():
    # Config laden
    load_config("sample_config.yaml")
    cfg = get_config()
    prep_cfg = cfg.get("preprocessing", {})
    samp_cfg = cfg.get("sampling", {})

    in_root = Path(prep_cfg.get("peptidereactor_path", "./data/peptidereactor/"))
    out_root = Path(samp_cfg.get("peptidereactor_out_path", "./outputs/peptidereactor"))
    analysis_dir = Path(
        samp_cfg.get("analysis_out_path", "./outputs/peptidereactor/analysis")
    )
    analysis_dir.mkdir(parents=True, exist_ok=True)

    if not in_root.exists():
        raise FileNotFoundError(f"Eingabe-Root (original H5) existiert nicht: {in_root}")
    if not out_root.exists():
        raise FileNotFoundError(f"Output-Root (gesampelte H5) existiert nicht: {out_root}")

    printv(f"Original H5 Root: {in_root}", "info")
    printv(f"Sampled  H5 Root: {out_root}", "info")
    printv(f"Analyse-Output: {analysis_dir}", "info")

    sampled_files = sorted(out_root.rglob("*.h5"))
    if not sampled_files:
        printv(f"Keine gesampelten H5-Dateien unter {out_root} gefunden.", "warning")
        return

    # Strategienamen, wie sie in Dateinamen vorkommen
    # jetzt alle implementierten Sampler:
    strategies = ["random", "decoy", "spy", "class_posterior", "sequential"]

    # Aggregierte Summen
    total_true_pos = 0
    total_true_neg = 0
    total_sampled_pos = 0
    total_sampled_neg = 0

    total_tn_rn = 0
    total_fn_rn = 0
    total_tp_pos = 0
    total_fp_pos = 0
    total_dropped_neg = 0
    total_dropped_pos = 0

    rows = []

    printv("\n===== Vergleich Sampling vs. wahre Labels =====\n", "info")

    for h5_sample in sampled_files:
        rel_path = h5_sample.relative_to(out_root)
        rel_dir = rel_path.parent
        stem = rel_path.stem

        base_stem, strategy = _suffix_match(stem, strategies)
        if base_stem is None:
            printv(f"[SKIP] Kann Strategie aus Dateinamen nicht parsen: {h5_sample}", "debug")
            continue

        orig_h5 = in_root / rel_dir / f"{base_stem}.h5"
        if not orig_h5.exists():
            printv(
                f"[SKIP] Original-H5 nicht gefunden für {h5_sample} → erwartet: {orig_h5}",
                "warning",
            )
            continue

        printv(f"\n--- Datei-Paar ---", "info")
        printv(f"Original: {orig_h5}", "info")
        printv(f"Sampled : {h5_sample}  (Strategie: {strategy})", "info")

        with h5py.File(orig_h5, "r") as hf_orig, h5py.File(h5_sample, "r") as hf_samp:
            y_orig = hf_orig["y"][:]           # true labels
            y_samp = hf_samp["y"][:]           # sampled P/RN
            orig_idx = hf_samp["orig_idx"][:]  # mapping in Original

        N_orig = len(y_orig)
        true_pos = int((y_orig == 1).sum())
        true_neg = int((y_orig == 0).sum())

        N_samp = len(y_samp)
        sampled_pos = int((y_samp == 1).sum())
        sampled_neg = int((y_samp == 0).sum())

        total_true_pos += true_pos
        total_true_neg += true_neg
        total_sampled_pos += sampled_pos
        total_sampled_neg += sampled_neg

        printv(f"Original (true): N={N_orig}, Pos={true_pos}, Neg={true_neg}", "info")
        printv(f"Sampled        : N={N_samp}, Pos={sampled_pos}, Neg/RN={sampled_neg}", "info")

        counts = _compute_counts(y_orig, y_samp, orig_idx)
        tn_rn = counts["tn_rn"]
        fn_rn = counts["fn_rn"]
        tp_pos = counts["tp_pos"]
        fp_pos = counts["fp_pos"]

        total_tn_rn += tn_rn
        total_fn_rn += fn_rn
        total_tp_pos += tp_pos
        total_fp_pos += fp_pos

        # Welche Original-Indizes wurden überhaupt nicht benutzt?
        all_idx = np.arange(len(y_orig))
        mask_kept = np.zeros_like(all_idx, dtype=bool)
        mask_kept[orig_idx] = True

        dropped_neg = int(np.sum((y_orig == 0) & (~mask_kept)))
        dropped_pos = int(np.sum((y_orig == 1) & (~mask_kept)))

        total_dropped_neg += dropped_neg
        total_dropped_pos += dropped_pos

        # Metriken pro Datei
        rn_precision = tn_rn / (tn_rn + fn_rn) if (tn_rn + fn_rn) > 0 else 1.0
        rn_neg_recall = tn_rn / true_neg if true_neg > 0 else 0.0
        dropped_neg_frac = dropped_neg / true_neg if true_neg > 0 else 0.0

        printv("Qualität der RN-Auswahl:", "info")
        printv(f"  RN true negatives (TN_RN): {tn_rn}", "info")
        printv(f"  RN false negatives (FN_RN, eig. Pos als RN): {fn_rn}", "info")
        printv(f"  Positives im Sample: TP={tp_pos}, FP={fp_pos}", "info")
        printv(f"  RN-Precision (Anteil echte Negative unter RN): {rn_precision:.4f}", "info")
        printv(f"  RN-Recall   (Anteil aller wahren Negative, die als RN gewählt wurden): {rn_neg_recall:.44f}", "info")
        printv(f"  Nicht im Sample: true_neg={dropped_neg}, true_pos={dropped_pos}", "info")

        rows.append([
            str(rel_dir),
            base_stem,
            strategy,
            N_orig,
            true_pos,
            true_neg,
            N_samp,
            sampled_pos,
            sampled_neg,
            tn_rn,
            fn_rn,
            tp_pos,
            fp_pos,
            rn_precision,
            rn_neg_recall,
            dropped_neg,
            dropped_pos,
            dropped_neg_frac,
        ])

    # Gesamtauswertung
    printv("\n===== Gesamtauswertung über alle Dateien & Strategien =====", "info")
    printv(f"True gesamt: Pos={total_true_pos}, Neg={total_true_neg}", "info")
    printv(f"Sampled gesamt: Pos={total_sampled_pos}, Neg/RN={total_sampled_neg}", "info")

    global_rn_precision = total_tn_rn / (total_tn_rn + total_fn_rn) if (total_tn_rn + total_fn_rn) > 0 else 1.0
    global_rn_neg_recall = total_tn_rn / total_true_neg if total_true_neg > 0 else 0.0

    printv("Globale RN-Qualität:", "info")
    printv(f"  TN_RN gesamt (echte Negative als RN): {total_tn_rn}", "info")
    printv(f"  FN_RN gesamt (echte Positive als RN): {total_fn_rn}", "info")
    printv(f"  RN-Precision global: {global_rn_precision:.4f}", "info")
    printv(f"  RN-Recall   global: {global_rn_neg_recall:.4f}", "info")
    printv(f"  Nicht im Sample gesamt: true_neg={total_dropped_neg}, true_pos={total_dropped_pos}", "info")

    # CSV-Report schreiben
    if not rows:
        printv("Keine Datei-Paare verglichen, kein CSV/Plot erzeugt.", "warning")
        return

    csv_path = analysis_dir / "sampling_true_label_comparison.csv"
    header = [
        "dataset_dir",
        "base_name",
        "strategy",
        "N_orig",
        "true_pos",
        "true_neg",
        "N_sampled",
        "sampled_pos",
        "sampled_neg",
        "RN_TN",
        "RN_FN",
        "TP_pos",
        "FP_pos",
        "RN_precision",
        "RN_neg_recall",
        "dropped_true_neg",
        "dropped_true_pos",
        "dropped_neg_frac",
    ]

    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    printv(f"CSV-Report gespeichert unter: {csv_path}", "info")

    # Für die weitere Aggregation Pandas nutzen
    df = pd.read_csv(csv_path)

    # Gruppiere nach strategy und berechne Mittel + Std über Datensätze
    grouped = df.groupby("strategy").agg(
        RN_neg_recall_mean=("RN_neg_recall", "mean"),
        RN_neg_recall_std=("RN_neg_recall", "std"),
        dropped_neg_frac_mean=("dropped_neg_frac", "mean"),
        dropped_neg_frac_std=("dropped_neg_frac", "std"),
        RN_precision_mean=("RN_precision", "mean"),
        RN_precision_std=("RN_precision", "std"),
    ).reset_index()

    printv("Aggregierte Statistik pro Strategie:", "info")
    printv(grouped.to_string(index=False), "info")

    # Zusammenfassung speichern
    summary_csv = analysis_dir / "sampling_strategy_summary.csv"
    grouped.to_csv(summary_csv, index=False)
    printv(f"Zusammenfassung gespeichert: {summary_csv}", "info")

    # ============= PLOTS =============

    # 1) RN_neg_recall (Recall der wahren Negativen)
    fig1, ax1 = plt.subplots()
    x = np.arange(len(grouped))
    width = 0.6

    ax1.bar(
        x,
        grouped["RN_neg_recall_mean"],
        yerr=grouped["RN_neg_recall_std"],
        width=width,
        capsize=5,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(grouped["strategy"])
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("RN_neg_recall (mean ± std)")
    ax1.set_title("Recall der wahren Negativen pro Sampling-Strategie")

    fig1.tight_layout()
    out_plot1 = analysis_dir / "sampling_RN_neg_recall.png"
    fig1.savefig(out_plot1, dpi=200)
    plt.close(fig1)
    printv(f"Plot gespeichert: {out_plot1}", "info")

    # 2) Anteil der gedroppten Negativen
    fig2, ax2 = plt.subplots()
    ax2.bar(
        x,
        grouped["dropped_neg_frac_mean"],
        yerr=grouped["dropped_neg_frac_std"],
        width=width,
        capsize=5,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(grouped["strategy"])
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Fraktion gedroppter Negativer (mean ± std)")
    ax2.set_title("Wie viele wahre Negative verwirft jede Strategie?")

    fig2.tight_layout()
    out_plot2 = analysis_dir / "sampling_dropped_negatives_fraction.png"
    fig2.savefig(out_plot2, dpi=200)
    plt.close(fig2)
    printv(f"Plot gespeichert: {out_plot2}", "info")


if __name__ == "__main__":
    # Direkter Aufruf als Skript
    compare_sampling_and_plot()
