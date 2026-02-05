#!/usr/bin/env python3
import argparse
import json
import re
import sys
from math import sin, floor, pi, ceil
from pathlib import Path

# Add the parent directory to the system path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import h5py

from helpers.config_loader import get_config, load_config
from helpers.helpers import printv

# TODO: Translate Comments to English

# ==============================================================
#  LABELING HELPERS
# ==============================================================

BACTERIA_TERMS = [
    "listeria", "staphylococcus", "escherichia", "pseudomonas", "salmonella", "bacillus",
    "lactobacillus", "lactococcus", "enterococcus", "corynebacterium", "streptococcus",
    "klebsiella", "acinetobacter", "proteus", "serratia", "shigella", "campylobacter",
    "vibrio", "yersinia", "clostridium", "mycobacterium", "helicobacter", "neisseria"
]

GENERIC_AMP = [
    r"\bantimicrobial\b", r"\bantibiotic\b", r"\bdefen[cs]e?n?\b"
]

AB_KW = [
    r"\bantibacterial\b", r"\bbacteriocin\b", r"\blantibiotic\b",
    r"\banti[-\s]?gram\b", r"\bgram[-\s]?(positive|negative)\b", r"\bbacteria(l)?\b"
]

AF_KW = [
    r"\bantifungal\b", r"\bfungicid(al|e)?\b", r"\byeast(s)?\b", r"\bfungi(c|)\b"
]


def is_antibacterial_from_compass(entry):
    text = " ".join([
        entry.get("activity", ""),
        " ".join(entry.get("target", []) or []),
        entry.get("gram", ""),
        entry.get("name", "")
    ]).lower()

    if any(re.search(p, text) for p in AB_KW):
        return True
    if any(t in text for t in BACTERIA_TERMS):
        return True
    if any(re.search(p, text) for p in AF_KW):
        return False
    if any(re.search(p, text) for p in GENERIC_AMP):
        return False
    return False


# ==============================================================
# FASTA LOADER
# ==============================================================

def parse_fasta(path: Path):
    if not path.exists():
        return []
    records, header, seq = [], None, []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                records.append({"header": header, "seq": "".join(seq)})
            header = line[1:]
            seq = []
        else:
            seq.append(line)
    if header is not None:
        records.append({"header": header, "seq": "".join(seq)})
    return records


# ==============================================================
# CLEANING (strict drop for invalid)
# ==============================================================

AMINO = list("ACDEFGHIKLMNPQRSTVWY")


def clean_sequence(seq: str) -> str:
    """
    Strict cleaning: uppercase, and if any char is not in AMINO -> drop sequence.
    """
    seq = seq.upper()
    return seq if all(ch in AMINO for ch in seq) else ""


# ==============================================================
# KAOS polygon (EXACT R orientation)
# ==============================================================

def kaos_polygon_vertices(n: int, r: float = 1.0):
    """
    Exact port of R kaos::distr.pts:
        x[i] = r * sin(pi*(2*i+1)/n)
        y[i] = r * cos(pi*(2*i+1)/n)
    with i from 1..n
    """
    i = np.arange(1, n + 1, dtype=np.float64)
    x = r * np.sin(np.pi * (2 * i + 1) / n)
    y = r * np.cos(np.pi * (2 * i + 1) / n)
    return np.vstack([x, y]).T


def kaos_default_scaling_factor(base_num: int) -> float:
    return 1 - (
        sin(pi / base_num)
        / (sin(pi / base_num) + sin(pi / base_num + 2 * (floor(base_num / 4) / base_num)))
    )


# ==============================================================
# FCGR (NumPy / CPU version only)
# ==============================================================

def fcgr_numpy(seq: str, res: int = 32) -> np.ndarray:
    if not seq:
        raise ValueError("Empty sequence")

    base_num = len(AMINO)
    r = 1.0

    coords = kaos_polygon_vertices(base_num, r=r)
    base_coord = {aa: coords[i] for i, aa in enumerate(AMINO)}
    sf = kaos_default_scaling_factor(base_num)

    pt = np.array([0.0, 0.0], dtype=np.float64)
    A = np.zeros((res, res), dtype=np.float32)

    for ch in seq:
        tgt = base_coord[ch]
        pt = pt + (tgt - pt) * sf

        x, y = pt
        xm = ceil((x + r) * res / (2 * r)) - 1
        ym = ceil((y + r) * res / (2 * r)) - 1

        xm = max(0, min(res - 1, xm))
        ym = max(0, min(res - 1, ym))

        A[xm, ym] += 1.0

    return A.astype(np.float32)


def compute_fcgrs(sequences, res: int) -> np.ndarray:
    """
    Compute FCGRs for all sequences on CPU using NumPy.
    """
    X = np.zeros((len(sequences), res, res), dtype=np.float32)

    for i, seq in enumerate(sequences):
        X[i] = fcgr_numpy(seq, res=res)

        if (i + 1) % 200 == 0:
            print(f"Processed {i + 1}/{len(sequences)}", end="\r", flush=True)

    printv("\nFCGR generation complete.")
    return X


# ==============================================================
# AMP → H5
# ==============================================================

def amp_to_h5():
    """
    Erzeugt ein HDF5-Dataset für den AMP-Datensatz (Compass + unlabeled FASTA).

    Erwartet in der Config u.a.:

    paths:
      data_dir: "./data"

    preprocessing:
      compass_json: "compass_data.json"
      unlabeled_fasta: "unlabeled.fasta"
      out_h5: "fcgr_kaos.h5"
      fcgr_resolution: 32
      source: "amp"   # wird genutzt, um Unterordner zu bestimmen (./data/amp)
    """
    cfg = get_config()

    # Basisverzeichnisse
    base_dir = Path(cfg["paths"].get("data_dir", "data"))
    src = cfg["preprocessing"].get("source", "amp")
    if src != "amp":
        printv(f"Warnung: amp_to_h5() aufgerufen, aber preprocessing.source='{src}'")
    data_dir = base_dir / "amp"      # explizit "amp", damit es klar ist
    output_dir = data_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Dateinamen aus Config
    compass_json_path = data_dir / cfg["preprocessing"].get("compass_json", "compass_data.json")
    unlabeled_fasta_path = data_dir / cfg["preprocessing"].get("unlabeled_fasta", "unlabeled.fasta")
    out_h5_path = output_dir / cfg["preprocessing"].get("out_h5", "fcgr_kaos.h5")
    res = cfg["preprocessing"].get("fcgr_resolution", 32)

    printv(f"Erzeuge AMP-HDF5 in: {out_h5_path}")
    printv(f"  Compass JSON:     {compass_json_path}")
    printv(f"  Unlabeled FASTA:  {unlabeled_fasta_path}")
    printv(f"  FCGR-Auflösung:   {res}")

    # --------------------------
    # Load Compass
    # --------------------------
    data = json.loads(compass_json_path.read_text())
    entries = data.get("data", [])
    seq_labels = {}

    compass_total = 0
    compass_kept = 0
    compass_dropped = 0

    for entry in entries:
        raw_seq = entry.get("sequence", "") or ""
        compass_total += 1

        seq = clean_sequence(raw_seq)
        if not seq:
            compass_dropped += 1
            continue

        compass_kept += 1
        label = 1 if is_antibacterial_from_compass(entry) else 0

        # wenn es dieselbe Sequenz mehrfach gibt, gewinnt das "positivere" Label
        if seq not in seq_labels or label > seq_labels[seq]:
            seq_labels[seq] = label

    # --------------------------
    # Load unlabeled FASTA
    # --------------------------
    fasta_total = 0
    fasta_kept = 0
    fasta_dropped = 0

    for rec in parse_fasta(unlabeled_fasta_path):
        raw_seq = rec["seq"]
        fasta_total += 1

        seq = clean_sequence(raw_seq)
        if not seq:
            fasta_dropped += 1
            continue

        fasta_kept += 1
        # nur neue Sequenzen hinzufügen; existierende (beschriftete) nicht überschreiben
        if seq not in seq_labels:
            seq_labels[seq] = 0

    # --------------------------
    # Final stats
    # --------------------------
    sequences = list(seq_labels.keys())
    labels = np.array([seq_labels[s] for s in sequences], dtype=np.int8)

    printv("=== AMP Sequence Cleaning Summary ===")
    printv(f"Compass sequences: {compass_total}")
    printv(f"  kept:    {compass_kept}")
    printv(f"  dropped: {compass_dropped}")
    printv(f"FASTA sequences:   {fasta_total}")
    printv(f"  kept:    {fasta_kept}")
    printv(f"  dropped: {fasta_dropped}")
    printv("-------------------------------------")
    printv(f"Total unique cleaned sequences kept: {len(sequences)}")
    printv(f"Positives (Label 1): {labels.sum()}")
    printv("=====================================\n")

    # FCGR-Bilder berechnen
    X = compute_fcgrs(sequences, res)

    # --------------------------
    # Save HDF5
    # --------------------------
    with h5py.File(out_h5_path, "w") as hf:
        hf.create_dataset("X", data=X, dtype=np.float32)
        hf.create_dataset("y", data=labels, dtype=np.int8)
        hf.create_dataset("seqs", data=np.array(sequences, dtype=h5py.string_dtype()))

    print(f"Saved AMP dataset to {out_h5_path}")


# ==============================================================
# PEPTIDEREACTOR → H5
# ==============================================================

def peptidereactor_to_h5():
    cfg = get_config()

    peptidereactor_path = cfg["paths"].get("peptidereactor", None).get("data",None)
    if peptidereactor_path is None:
        raise ValueError("Peptidereactor Pfad ist nicht in der Konfigurationsdatei angegeben.")

    peptidereactor_path = Path(peptidereactor_path)
    printv(f"Konvertiere Peptidereactor Daten zu H5: {peptidereactor_path}")

    res = cfg["preprocessing"].get("fcgr_resolution", 32)

    # ---------------------------------------------------
    # 1) Unterordner pro Problem sicherstellen
    # ---------------------------------------------------
    problem_name = cfg.get("sampling", {}).get("problem", None)
    if problem_name is not None:
        problem_dir = peptidereactor_path / problem_name
        if not problem_dir.exists():
            printv(f"Problem-Unterordner '{problem_name}' noch nicht vorhanden → erstelle {problem_dir}")
            problem_dir.mkdir(parents=True, exist_ok=True)

            root_fasta = peptidereactor_path / "seqs.fasta"
            root_classes = peptidereactor_path / "classes.txt"

            if root_fasta.exists():
                target = problem_dir / "seqs.fasta"
                printv(f"Verschiebe {root_fasta} → {target}")
                root_fasta.rename(target)

            if root_classes.exists():
                target = problem_dir / "classes.txt"
                printv(f"Verschiebe {root_classes} → {target}")
                root_classes.rename(target)

    # ---------------------------------------------------
    # Hilfsfunktion: einen Ordner mit seqs.fasta + classes.txt nach .h5 konvertieren
    # ---------------------------------------------------
    def process_folder(folder: Path):
        printv(f"Verarbeite Ordner: {folder.name}")

        fasta_path = folder / "seqs.fasta"
        classes_path = folder / "classes.txt"

        if not fasta_path.exists() or not classes_path.exists():
            printv(f"FASTA oder classes.txt nicht gefunden in {folder.name}, überspringe Ordner.")
            return

        # Lade Labels
        class_lines = classes_path.read_text().strip().splitlines()

        # Lade FASTA und sammle nur Sequenzzeilen (keine Header)
        fasta_lines = fasta_path.read_text().splitlines()
        sequences = []

        for line in fasta_lines:
            line = line.strip()
            if not line or line.startswith(">"):
                continue  # Header oder leere Zeile überspringen
            sequences.append(line)

        n_seq = len(sequences)
        n_labels = len(class_lines)

        printv(f"{folder.name}: Rohdaten – #Sequenzen={n_seq}, #Labels={n_labels}")

        # Robustheit: aneinander anpassen
        if n_seq > n_labels:
            printv(
                f"Warnung: Mehr Sequenzen ({n_seq}) als Labels ({n_labels}) in {folder.name}. "
                f"Schneide die letzten {n_seq - n_labels} Sequenzen ab."
            )
            sequences = sequences[:n_labels]
            n_seq = n_labels

        elif n_labels > n_seq:
            printv(
                f"Warnung: Mehr Labels ({n_labels}) als Sequenzen ({n_seq}) in {folder.name}. "
                f"Verwende nur die ersten {n_seq} Labels."
            )
            class_lines = class_lines[:n_seq]
            n_labels = n_seq

        # Jetzt: n_seq == n_labels
        labels = [int(cl) for cl in class_lines]

        printv(
            f"{folder.name}: Angepasste Daten – #Sequenzen={n_seq}, #Labels={n_labels}"
        )

        X = compute_fcgrs(sequences=sequences, res=res)
        out_h5 = folder / f"{folder.name}.h5"
        dataset_name = f"X_fcgr_{res}"

        # Neue Encodings zu existierender H5 hinzufügen oder neue H5 erstellen
        if out_h5.exists():
            printv(f"{out_h5} exists, adding a new dataset '{dataset_name}' ...")
            with h5py.File(out_h5, "r+") as hf:
                # Prüfe zuerst, ob das Dataset existiert
                if dataset_name in hf:
                    existing_X = hf[dataset_name][:]
                else:
                    existing_X = np.empty((0, res, res), dtype=np.float32)  # Initialize an empty array if dataset does not exist
                
                # Prüfe, ob Größe passt
                if existing_X.shape[0] != X.shape[0] and existing_X.shape[0] > 0:
                    printv(f"Error: size mismatch when adding new dataset to {out_h5}. Existing has {existing_X.shape[0]} samples, new has {X.shape[0]} samples.", "error")
                    return
                
                # Füge neue Encodings als zusätzliche Kanäle hinzu
                if existing_X.ndim == 3 and X.ndim == 4:
                    X_combined = np.concatenate([existing_X, X[0]], axis=0)  # Use the first slice of X
                else:
                    X_combined = np.concatenate([existing_X, X], axis=0)
                
                # Lösche das alte Dataset und erstelle ein neues mit den kombinierten Daten
                if dataset_name in hf:
                    del hf[dataset_name]
                hf.create_dataset(dataset_name, data=X_combined, dtype=np.float32)
        else:
            print(f"adding new h5 for {folder.name} ...")
            with h5py.File(out_h5, "w") as hf:
                hf.create_dataset(dataset_name, data=X, dtype=np.float32)
                hf.create_dataset("y", data=np.array(labels, dtype=np.int8), dtype=np.int8)
                hf.create_dataset("seqs", data=np.array(sequences, dtype=h5py.string_dtype()))

        print(f"Saved/updated dataset to {out_h5}")

    # ---------------------------------------------------
    # 2) Alle Unterordner verarbeiten
    # ---------------------------------------------------
    for folder in peptidereactor_path.iterdir():
        if folder.is_dir():
            process_folder(folder)


# ==============================================================
# MAIN
# ==============================================================

if __name__ == "__main__":
    load_config("sample_config.yaml")
    cfg = get_config()

    src = cfg["preprocessing"].get("source", "amp")

    if src == "amp":
        amp_to_h5()
    elif src == "peptidereactor":
        peptidereactor_to_h5()
    else:
        raise ValueError(f"Unknown preprocessing.source: {src}")
