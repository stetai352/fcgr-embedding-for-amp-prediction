#!/usr/bin/env python3
import argparse
import json
import re
import sys
from math import sin, floor, pi, ceil
from pathlib import Path
import helpers.helpers

import numpy as np
import h5py
from helpers.helpers import printv
from helpers.config_loader import get_config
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

config = get_config()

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


# FCGR (NumPy version)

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


# FCGR (Torch / MPS version)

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


# DEVICE SELECTION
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
    # --------------------------
    # Compute FCGRs
    # --------------------------
    device = config["preprocessing"].get("device", "cpu")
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

# ==============================================================
# MAIN DATASET BUILDER
# ==============================================================

def build_dataset(data_dir, output_dir,
                  compass_json, unlabeled_fasta,
                  out_h5, res=32, device="auto"): # TODO: res aus config laden

    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    compass_json = data_dir / compass_json
    unlabeled_fasta = data_dir / unlabeled_fasta
    out_h5 = output_dir / out_h5

    

    print(f"Using device: {device}")

    # --------------------------
    # Load Compass
    # --------------------------
    data = json.loads(compass_json.read_text())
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

        if seq not in seq_labels or label > seq_labels[seq]:
            seq_labels[seq] = label

    # --------------------------
    # Load unlabeled FASTA
    # --------------------------
    fasta_total = 0
    fasta_kept = 0
    fasta_dropped = 0

    for rec in parse_fasta(unlabeled_fasta):
        raw_seq = rec["seq"]
        fasta_total += 1

        seq = clean_sequence(raw_seq)
        if not seq:
            fasta_dropped += 1
            continue

        fasta_kept += 1
        if seq not in seq_labels:
            seq_labels[seq] = 0

    # --------------------------
    # Final stats
    # --------------------------
    sequences = list(seq_labels.keys())
    labels = np.array([seq_labels[s] for s in sequences], dtype=np.int8)
    

    printv("=== Sequence Cleaning Summary ===")
    printv(f"Compass sequences: {compass_total}")
    printv(f"  kept:    {compass_kept}")
    printv(f"  dropped: {compass_dropped}")
    printv()
    printv(f"FASTA sequences:   {fasta_total}")
    printv(f"  kept:    {fasta_kept}")
    printv(f"  dropped: {fasta_dropped}")
    printv("---------------------------------")
    printv(f"Total unique cleaned sequences kept: {len(sequences)}")
    printv(f"Positives: {labels.sum()}")
    printv("=================================\n")

    X = compute_fcgrs(sequences, res )
    

    # --------------------------
    # Save HDF5
    # --------------------------
    with h5py.File(out_h5, "w") as hf:
        hf.create_dataset("X", data=X, dtype=np.float32)
        hf.create_dataset("y", data=labels, dtype=np.int8)
        hf.create_dataset("seqs", data=np.array(sequences, dtype=h5py.string_dtype()))

    print(f"Saved dataset to {out_h5}")

def peptidereactor_to_h5():
    config = get_config()
    peptidereactor_path = config["preprocessing"].get("peptidereactor_path", None)
    if peptidereactor_path is None:
        raise ValueError("Peptidereactor Pfad ist nicht in der Konfigurationsdatei angegeben.")
    printv(f"Konvertiere Peptidereactor Daten zu H5: {peptidereactor_path}")
    # for each folder in the path
    for folder in Path(peptidereactor_path).iterdir():
        if folder.is_dir():
            printv(f"Verarbeite Ordner: {folder.name}")
            # checken ob es schon eine .h5 Datei in dem Ordner gibt
            h5_files = list(folder.glob("*.h5"))
            if h5_files:
                printv(f".h5 Datei bereits vorhanden in {folder.name}, überspringe Konvertierung.")
                continue
            else: 
                print(f"Erstelle .h5 Datei für {folder.name} ...")
                
                
                sequences = []  # Liste der Sequenzen
                labels = []     # Liste der Labels
                fasta_path = folder / "seqs.fasta"
                #f"{peptidereactor_path}/{folder.name}/seqs.fasta"
                if fasta_path.exists() is False:
                    #printv(f"FASTA Datei nicht gefunden in {folder.name}, überspringe Ordner.")
                    continue
                else: 
                    #printv(f"Lade FASTA Datei aus {fasta_path}")
                    pass
                for i, line in enumerate(fasta_path.read_text().splitlines(), start=-1):
                    if not line.startswith(">"):
                        #print(f"Line {i}: {line}")  # i is the line number
                        sequences.append(line)
                        labels.append((folder/"classes.txt").read_text().strip().splitlines()[int(i//2)-1])  # integer label from classes.txt
                X = compute_fcgrs(sequences=sequences, res=config["preprocessing"].get("fcgr_resolution", 32))
                out_h5 = folder / f"{folder.name}.h5"
                with h5py.File(out_h5, "w") as hf:
                    hf.create_dataset("X", data=X, dtype=np.float32)
                    hf.create_dataset("y", data=labels, dtype=np.int8)
                    hf.create_dataset("seqs", data=np.array(sequences, dtype=h5py.string_dtype()))

                print(f"Saved dataset to {out_h5}")
                
                
                
            

# ==============================================================
# ARGPARSE
# ==============================================================
# TODO: Argparse durch Config ablösen
if __name__ == "__main__":
    ap = argparse.ArgumentParser()

    ap.add_argument("--data_dir", default="data",
                    help="Directory containing compass_json and unlabeled_fasta.")
    ap.add_argument("--output_dir", default="outputs/fcgr",
                    help="Directory to store output HDF5 file.")

    ap.add_argument("--compass_json", required=True,
                    help="Compass JSON filename (inside data_dir).")
    ap.add_argument("--unlabeled_fasta", required=True,
                    help="Unlabeled FASTA filename (inside data_dir).")
    ap.add_argument("--out_h5", default="fcgr_kaos.h5",
                    help="Output HDF5 filename (inside output_dir).")

    ap.add_argument("--res", type=int, default=32,
                    help="Resolution of FCGR (res x res).")
    ap.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto",
                    help="Computation device: auto, cpu, or mps (Mac GPU).")

    args = ap.parse_args()

    build_dataset(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        compass_json=args.compass_json,
        unlabeled_fasta=args.unlabeled_fasta,
        out_h5=args.out_h5,
        res=args.res,
        device=args.device,
    )
                