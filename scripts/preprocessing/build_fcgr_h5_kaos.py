#!/usr/bin/env python3
import argparse
import json
import re
import sys
from math import sin, floor, pi, ceil
from pathlib import Path

import numpy as np
import h5py

from helpers.config_loader import get_config, load_config
from helpers.helpers import printv

# Optional: PyTorch for MPS (Mac GPU) support
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ==============================================================
#  LABELING HELPERS
# ==============================================================

BACTERIA_TERMS = [
    "listeria","staphylococcus","escherichia","pseudomonas","salmonella","bacillus",
    "lactobacillus","lactococcus","enterococcus","corynebacterium","streptococcus",
    "klebsiella","acinetobacter","proteus","serratia","shigella","campylobacter",
    "vibrio","yersinia","clostridium","mycobacterium","helicobacter","neisseria"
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
# FCGR (NumPy version)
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

    if A.max() > 0:
        A /= A.max()

    return A.astype(np.float32)


# ==============================================================
# FCGR (Torch / MPS version)
# ==============================================================

def fcgr_torch(seq: str, res: int, device: str) -> np.ndarray:
    if not HAS_TORCH:
        raise RuntimeError("PyTorch not installed, cannot use GPU/MPS.")
    if not seq:
        raise ValueError("Empty sequence")

    base_num = len(AMINO)
    r = 1.0

    coords_np = kaos_polygon_vertices(base_num, r=r)
    coords = torch.tensor(coords_np, dtype=torch.float32, device=device)
    aa_to_idx = {aa: i for i, aa in enumerate(AMINO)}

    sf_val = kaos_default_scaling_factor(base_num)
    sf = torch.tensor(sf_val, dtype=torch.float32, device=device)

    pt = torch.zeros(2, dtype=torch.float32, device=device)
    A = torch.zeros((res, res), dtype=torch.float32, device=device)

    for ch in seq:
        idx = aa_to_idx[ch]
        tgt = coords[idx]
        pt = pt + (tgt - pt) * sf

        x = float(pt[0].item())
        y = float(pt[1].item())

        xm = ceil((x + r) * res / (2 * r)) - 1
        ym = ceil((y + r) * res / (2 * r)) - 1

        xm = max(0, min(res - 1, xm))
        ym = max(0, min(res - 1, ym))

        A[xm, ym] += 1.0

    A_max = A.max()
    if A_max.item() > 0:
        A = A / A_max

    return A.cpu().numpy().astype(np.float32)


# ==============================================================
# DEVICE SELECTION
# ==============================================================

def select_device(arg: str) -> str:
    if arg == "cpu":
        return "cpu"

    if not HAS_TORCH:
        print("PyTorch not detected → using CPU.", file=sys.stderr)
        return "cpu"

    if arg == "mps":
        if torch.backends.mps.is_available():
            return "mps"
        else:
            print("MPS requested but not available → using CPU.", file=sys.stderr)
            return "cpu"

    # auto
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def compute_fcgrs(sequences, res: int) -> np.ndarray:
    # Config erst hier holen – zu diesem Zeitpunkt hat main schon load_config() aufgerufen
    cfg = get_config()
    device = cfg["preprocessing"].get("device", "cpu")
    device = select_device(device)

    X = np.zeros((len(sequences), res, res), dtype=np.float32)

    for i, seq in enumerate(sequences):
        if device != "cpu":
            X[i] = fcgr_torch(seq, res=res, device=device)
        else:
            X[i] = fcgr_numpy(seq, res=res)

        if (i + 1) % 200 == 0:
            print(f"Processed {i + 1}/{len(sequences)}", end="\r", flush=True)

    printv("\nFCGR generation complete.")
    return X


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


def peptidereactor_to_h5():
    cfg = get_config()
    peptidereactor_path = cfg["preprocessing"].get("peptidereactor_path", None)
    if peptidereactor_path is None:
        raise ValueError("Peptidereactor Pfad ist nicht in der Konfigurationsdatei angegeben.")

    peptidereactor_path = Path(peptidereactor_path)
    printv(f"Konvertiere Peptidereactor Daten zu H5: {peptidereactor_path}")

    res = cfg["preprocessing"].get("fcgr_resolution", 32)

    for folder in peptidereactor_path.iterdir():
        if not folder.is_dir():
            continue

        printv(f"Verarbeite Ordner: {folder.name}")
        h5_files = list(folder.glob("*.h5"))
        if h5_files:
            printv(f".h5 Datei bereits vorhanden in {folder.name}, überspringe Konvertierung.")
            continue

        print(f"Erstelle .h5 Datei für {folder.name} ...")

        sequences = []
        labels = []

        fasta_path = folder / "seqs.fasta"
        classes_path = folder / "classes.txt"

        if not fasta_path.exists() or not classes_path.exists():
            printv(f"FASTA oder classes.txt nicht gefunden in {folder.name}, überspringe Ordner.")
            continue

        class_lines = classes_path.read_text().strip().splitlines()

        for i, line in enumerate(fasta_path.read_text().splitlines()):
            if line.startswith(">"):
                continue
            sequences.append(line)
            # dein ursprünglicher Index-Trick: int(i//2)-1 – ich gehe davon aus, dass das so gewollt ist:
            labels.append(int(class_lines[int(i // 2)]))

        X = compute_fcgrs(sequences=sequences, res=res)
        out_h5 = folder / f"{folder.name}.h5"
        with h5py.File(out_h5, "w") as hf:
            hf.create_dataset("X", data=X, dtype=np.float32)
            hf.create_dataset("y", data=labels, dtype=np.int8)
            hf.create_dataset("seqs", data=np.array(sequences, dtype=h5py.string_dtype()))

        print(f"Saved dataset to {out_h5}")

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
