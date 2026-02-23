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
import itertools

from helpers.config_loader import get_config, load_config
from helpers.helpers import printv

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
def compute_ohe(sequences, max_len=100) -> np.ndarray:
    """
    Erstellt One-Hot-Encoding (N, 21, max_len).
    20 Aminosäuren + 1 Padding-Charakter (Index 20).
    """
    vocab = {aa: i for i, aa in enumerate(AMINO)}
    vocab_size = len(AMINO) + 1 # +1 für Padding
    pad_idx = len(AMINO)
    
    # Shape: (Anzahl Sequenzen, Kanäle (Vocab), Länge)
    X = np.zeros((len(sequences), vocab_size, max_len), dtype=np.float32)
    X[:, pad_idx, :] = 1.0 # Init mit Padding

    for i, seq in enumerate(sequences):
        seq = seq[:max_len] # Abschneiden falls zu lang
        for j, ch in enumerate(seq):
            if ch in vocab:
                idx = vocab[ch]
                X[i, pad_idx, j] = 0.0 # Padding entfernen
                X[i, idx, j] = 1.0     # AA setzen
                
        if (i + 1) % 1000 == 0:
            print(f"OHE Processed {i + 1}/{len(sequences)}", end="\r", flush=True)

    printv("\nOHE generation complete.")
    return X
# K-mer
def compute_kmer(sequences, k=2, normalize=True) -> np.ndarray:
    """
    Erstellt k-mer Frequenzen. Shape: (N, 20^k)
    """
    kmers = ["".join(p) for p in itertools.product(AMINO, repeat=k)]
    kmer_to_idx = {kmer: i for i, kmer in enumerate(kmers)}
    feature_dim = len(kmers)
    
    X = np.zeros((len(sequences), feature_dim), dtype=np.float32)
    
    for i, seq in enumerate(sequences):
        valid_kmers = 0
        for j in range(len(seq) - k + 1):
            sub = seq[j:j+k]
            if sub in kmer_to_idx:
                X[i, kmer_to_idx[sub]] += 1.0
                valid_kmers += 1
                
        if normalize and valid_kmers > 0:
            X[i] /= valid_kmers
            
        if (i + 1) % 1000 == 0:
            print(f"K-mer (k={k}) Processed {i + 1}/{len(sequences)}", end="\r", flush=True)
            
    printv(f"\nK-mer (k={k}) generation complete.")
    return X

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
# CONFIG HELPERS (dataset-aware paths)
# ==============================================================

def get_active_dataset(cfg) -> str:
    # preferred: cfg["dataset"], fallback: old cfg["preprocessing"]["source"]
    return cfg.get("dataset", cfg.get("preprocessing", {}).get("source", "amp"))


def get_dataset_roots(cfg, dataset: str):
    """
    Reads:
      paths:
        data_dir, out_dir (defaults)
        <dataset>:
          data: ...
          out: ...
    Returns (data_root: Path, out_root: Path)
    """
    paths = cfg.get("paths", {})
    ds = paths.get(dataset, {}) or {}

    data_root = ds.get("data", None)
    out_root = ds.get("out", None)

    if data_root is None:
        # fallback to legacy layout: <data_dir>/<dataset>
        base = Path(paths.get("data_dir", "data"))
        data_root = str(base / dataset)

    if out_root is None:
        # fallback to legacy layout: <out_dir>/<dataset>
        base = Path(paths.get("out_dir", "outputs"))
        out_root = str(base / dataset)

    return Path(data_root), Path(out_root)


# ==============================================================
# AMP → H5
# ==============================================================

def amp_to_h5():
    """
    Creates an HDF5 dataset for AMP (Compass + unlabeled FASTA).

    Uses new config layout:
      dataset: "amp"
      paths:
        amp:
          data: "./data/amp"
          out: "./outputs/amp"
          compass_json: "compass_data.json"
          unlabeled_fasta: "unlabeled.fasta"
      runtime:
        h5_name: "fcgr_kaos.h5"   # optional
      preprocessing:
        fcgr_resolution: 32
        out_h5: "fcgr_enc.h5"     # fallback name
    """
    cfg = get_config()
    data_dir, out_dir = get_dataset_roots(cfg, "amp")
    out_dir.mkdir(parents=True, exist_ok=True)

    # file names
    compass_json_name = cfg.get("paths", {}).get("amp", {}).get("compass_json", "compass_data.json")
    unlabeled_fasta_name = cfg.get("paths", {}).get("amp", {}).get("unlabeled_fasta", "unlabeled.fasta")

    compass_json_path = data_dir / compass_json_name
    unlabeled_fasta_path = data_dir / unlabeled_fasta_name

    out_h5_name = cfg.get("runtime", {}).get("h5_name", cfg.get("preprocessing", {}).get("out_h5", "fcgr_kaos.h5"))
    out_h5_path = out_dir / out_h5_name

    res = int(cfg.get("preprocessing", {}).get("fcgr_resolution", 32))

    printv(f"Creating AMP HDF5: {out_h5_path}")
    printv(f"  Compass JSON:     {compass_json_path}")
    printv(f"  Unlabeled FASTA:  {unlabeled_fasta_path}")
    printv(f"  FCGR resolution:  {res}")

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

        # if same sequence exists multiple times, keep the "more positive" label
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
        # only add new sequences; do not overwrite labeled ones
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

    X = compute_fcgrs(sequences, res)

    with h5py.File(out_h5_path, "w") as hf:
        hf.create_dataset("X", data=X, dtype=np.float32)
        hf.create_dataset("y", data=labels, dtype=np.int8)
        hf.create_dataset("seqs", data=np.array(sequences, dtype=h5py.string_dtype()))

    print(f"Saved AMP dataset to {out_h5_path}")


# ==============================================================
# PEPTIDEREACTOR → H5 (multi-resolution)
# ==============================================================

def peptidereactor_to_h5():
    """
    For each problem subfolder in paths.peptidereactor.data, generate (or update) an .h5 file
    and store FCGR encodings for multiple resolutions as separate datasets:
        X_fcgr_<res>
    Controlled via config:
      preprocessing:
        fcgr_resolutions: [16,32,64,100,128,256]
        fcgr_resolution: 32   # fallback if list missing
    """
    cfg = get_config()

    peptidereactor_path = cfg.get("paths", {}).get("peptidereactor", {}).get("data", None)
    if peptidereactor_path is None:
        raise ValueError("Peptidereactor path is not specified in the config (paths.peptidereactor.data).")

    peptidereactor_path = Path(peptidereactor_path)
    printv(f"Converting Peptidereactor data to H5: {peptidereactor_path}")

    res_list = cfg.get("preprocessing", {}).get("fcgr_resolutions", None)
    if not res_list:
        res_list = [int(cfg.get("preprocessing", {}).get("fcgr_resolution", 32))]
    res_list = [int(r) for r in res_list]

    printv(f"FCGR resolutions to generate: {res_list}")

    # ---------------------------------------------------
    # 1) Ensure problem subfolder exists (move root files if needed)
    # ---------------------------------------------------
    problem_name = cfg.get("sampling", {}).get("problem", None)
    if problem_name is not None:
        problem_dir = peptidereactor_path / problem_name
        if not problem_dir.exists():
            printv(f"Problem subfolder '{problem_name}' missing → creating {problem_dir}")
            problem_dir.mkdir(parents=True, exist_ok=True)

            root_fasta = peptidereactor_path / "seqs.fasta"
            root_classes = peptidereactor_path / "classes.txt"

            if root_fasta.exists():
                target = problem_dir / "seqs.fasta"
                printv(f"Moving {root_fasta} → {target}")
                root_fasta.rename(target)

            if root_classes.exists():
                target = problem_dir / "classes.txt"
                printv(f"Moving {root_classes} → {target}")
                root_classes.rename(target)

    # ---------------------------------------------------
    # Helper: load sequences+labels from a folder, aligned
    # ---------------------------------------------------
    def load_folder_data(folder: Path):
        fasta_path = folder / "seqs.fasta"
        classes_path = folder / "classes.txt"

        if not fasta_path.exists() or not classes_path.exists():
            return None, None

        class_lines = classes_path.read_text().strip().splitlines()

        sequences = []
        for line in fasta_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith(">"):
                continue
            sequences.append(line)

        n_seq = len(sequences)
        n_labels = len(class_lines)

        printv(f"{folder.name}: raw – #seq={n_seq}, #labels={n_labels}")

        if n_seq > n_labels:
            printv(
                f"Warning: more sequences ({n_seq}) than labels ({n_labels}) in {folder.name}. "
                f"Truncating last {n_seq - n_labels} sequences."
            )
            sequences = sequences[:n_labels]
        elif n_labels > n_seq:
            printv(
                f"Warning: more labels ({n_labels}) than sequences ({n_seq}) in {folder.name}. "
                f"Using first {n_seq} labels."
            )
            class_lines = class_lines[:n_seq]

        labels = np.array([int(cl) for cl in class_lines], dtype=np.int8)
        printv(f"{folder.name}: aligned – #seq={len(sequences)}, #labels={len(labels)}")

        return sequences, labels

    # ---------------------------------------------------
    # Helper: compute & store one resolution dataset in existing/new H5
    # ---------------------------------------------------
    def write_encoding_dataset(h5_path: Path, sequences, labels, encoding_type: str, param: int):
        """
        encoding_type: 'fcgr', 'ohe', oder 'kmer'
        param: res für fcgr, max_len für ohe, k für kmer
        """
        # 1. Berechnen und Dataset-Namen festlegen
        if encoding_type == "fcgr":
            dataset_name = f"X_fcgr_{param}"
            printv(f"  -> Berechne {dataset_name}...")
            X = compute_fcgrs(sequences, res=param)
            
        elif encoding_type == "ohe":
            dataset_name = "X_ohe" # Meist nur eine Länge nötig
            printv(f"  -> Berechne {dataset_name} (max_len={param})...")
            X = compute_ohe(sequences, max_len=param)
            
        elif encoding_type == "kmer":
            dataset_name = f"X_kmer_{param}"
            printv(f"  -> Berechne {dataset_name} (k={param})...")
            X = compute_kmer(sequences, k=param)
            
        else:
            printv(f"Unknown encoding: {encoding_type}", "error")
            return

        # 2. In die H5 Datei schreiben
        mode = "r+" if h5_path.exists() else "w"
        
        with h5py.File(h5_path, mode) as hf:
            # Check/Create base datasets (y, seqs)
            if "y" not in hf:
                hf.create_dataset("y", data=labels, dtype=np.int8)
            elif hf["y"].shape[0] != labels.shape[0]:
                printv(f"Error: label count mismatch in {h5_path}", "error")
                return
                
            if "seqs" not in hf:
                hf.create_dataset("seqs", data=np.array(sequences, dtype=h5py.string_dtype()))

            # Create or Overwrite Encoding Dataset
            if dataset_name in hf:
                printv(f"  Überschreibe existierendes Dataset '{dataset_name}'")
                del hf[dataset_name]
            
            # GZIP Compression ist super wichtig für OHE und FCGR, da sie extrem sparse sind!
            hf.create_dataset(dataset_name, data=X, dtype=np.float32, compression="gzip")
            
        printv(f"  Gespeichert: {dataset_name} in {h5_path.name}")
        
    # ---------------------------------------------------
    # 2) Process all problem subfolders, all resolutions
    # ---------------------------------------------------
    for folder in peptidereactor_path.iterdir():
        if not folder.is_dir():
            continue

        printv(f"Processing folder: {folder.name}")

        sequences, labels = load_folder_data(folder)
        if sequences is None:
            printv(f"Missing seqs.fasta or classes.txt in {folder.name}, skipping.")
            continue

        out_h5 = folder / f"{folder.name}.h5"
        for res in res_list:
            write_encoding_dataset(out_h5, sequences, labels, encoding_type="fcgr", param=res)
        
        write_encoding_dataset(out_h5, sequences, labels, encoding_type="ohe", param=100)
        write_encoding_dataset(out_h5, sequences, labels, encoding_type="kmer", param=2)
        write_encoding_dataset(out_h5, sequences, labels, encoding_type="kmer", param=3)


# ==============================================================
# MAIN
# ==============================================================

if __name__ == "__main__":
    load_config("sample_config.yaml")
    cfg = get_config()

    dataset = get_active_dataset(cfg)

    if dataset == "amp":
        amp_to_h5()
    elif dataset == "peptidereactor":
        peptidereactor_to_h5()
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
