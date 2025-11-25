#!/usr/bin/env python3
import argparse
import json
import re
import numpy as np
from math import sin, floor, pi, ceil
from pathlib import Path
import h5py

# ===========================
# Labeling helpers (same as before)
# ===========================

BACTERIA_TERMS = [
    "listeria","staphylococcus","escherichia","pseudomonas","salmonella","bacillus",
    "lactobacillus","lactococcus","enterococcus","corynebacterium","streptococcus",
    "klebsiella","acinetobacter","proteus","serratia","shigella","campylobacter",
    "vibrio","yersinia","clostridium","mycobacterium","helicobacter","neisseria"
]

FUNGI_TERMS = [
    "candida","aspergillus","cryptococcus","fusarium","trichophyton","malassezia",
    "saccharomyces","trichosporon","penicillium","rhizopus","mucor","histoplasma"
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


# ===========================
# FASTA Loader
# ===========================

def parse_fasta(path: Path):
    if not path.exists():
        return []
    recs, header, seq = [], None, []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                recs.append({"header": header, "seq": "".join(seq)})
            header = line[1:]
            seq = []
        else:
            seq.append(line)
    if header is not None:
        recs.append({"header": header, "seq": "".join(seq)})
    return recs


# ===========================
# CLEAN 20 AA sequence
# ===========================

AMINO = list("ACDEFGHIKLMNPQRSTVWY")  # exact R order :contentReference[oaicite:1]{index=1}

def clean_sequence(seq: str) -> str:
    seq = seq.upper()
    return re.sub(f"[^{''.join(AMINO)}]", "", seq)


# ===========================
# EXACT R kaos::cgr() REIMPLEMENTATION
# ===========================

def regular_polygon_vertices(n, r=1.0):
    """Equivalent to distr.pts(base.num, r): regular n-gon around circle radius r."""
    angles = np.linspace(0, 2*np.pi, n, endpoint=False)
    x = r * np.cos(angles)
    y = r * np.sin(angles)
    return np.vstack([x, y]).T  # shape (n,2)

def kaos_default_scaling_factor(base_num):
    """Direct translation of R formula."""
    return 1 - (
        sin(pi/base_num)
        / ( sin(pi/base_num) + sin(pi/base_num + 2 * (floor(base_num/4)/base_num)) )
    )

def fcgr_kaos(seq: str, res: int = 32):
    """
    EXACT numeric replication of R kaos::cgr() for AMINO sequences.
    Uses:
      - base.coord from regular n-gon (n=20)
      - scaling factor from R formula
      - same update rule pt += (target - pt) * sf
      - same indexing for FCGR matrix
    """
    if not seq:
        raise ValueError("Empty sequence")

    base = AMINO
    base_num = len(base)
    r = 1.0

    # 1) Build polygon vertices
    coords = regular_polygon_vertices(base_num, r=r)
    base_coord = {aa: coords[i] for i, aa in enumerate(base)}

    # 2) scaling factor
    sf = kaos_default_scaling_factor(base_num)

    # 3) Initialize
    pt = np.array([0.0, 0.0], dtype=np.float64)
    A = np.zeros((res, res), dtype=np.float32)

    # 4) Iterate sequence
    for ch in seq:
        tgt = base_coord[ch]
        pt = pt + (tgt - pt) * sf

        # identical index calculation to R:
        # x.matrix = ceiling((x+r) * res / (2*r))
        x, y = pt
        xm = ceil((x + r) * res / (2*r)) - 1  # -1 to convert to 0-based index
        ym = ceil((y + r) * res / (2*r)) - 1

        # clamp indices
        xm = max(0, min(res-1, xm))
        ym = max(0, min(res-1, ym))

        A[xm, ym] += 1  # R uses A[x,y] in this order

    # normalize (optional, but typically used)
    if A.max() > 0:
        A /= A.max()

    return A.astype(np.float32)


# ===========================
# MAIN DATASET BUILDER
# ===========================

def build_dataset(compass_json, unlabeled_fasta, out_h5, res=32):
    # ---- Load Compass
    data = json.loads(Path(compass_json).read_text())
    entries = data.get("data", [])

    seq_labels = {}

    for entry in entries:
        seq = clean_sequence(entry.get("sequence", "") or "")
        if not seq:
            continue
        label = 1 if is_antibacterial_from_compass(entry) else 0
        if seq not in seq_labels or label > seq_labels[seq]:
            seq_labels[seq] = label

    # ---- Load unlabeled FASTA
    for rec in parse_fasta(Path(unlabeled_fasta)):
        seq = clean_sequence(rec["seq"])
        if seq and seq not in seq_labels:
            seq_labels[seq] = 0

    # ---- Convert to lists
    sequences = list(seq_labels.keys())
    labels = np.array([seq_labels[s] for s in sequences], dtype=np.int8)

    print(f"Total unique sequences: {len(sequences)} | positives: {labels.sum()}")

    # ---- Compute FCGR
    X = np.zeros((len(sequences), res, res), dtype=np.float32)
    for i, seq in enumerate(sequences):
        X[i] = fcgr_kaos(seq, res=res)
        if (i+1) % 200 == 0:
            print(f"  {i+1}/{len(sequences)} FCGR done", end="\r")

    # ---- Save HDF5
    out = Path(out_h5)
    out.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(out, "w") as hf:
        hf.create_dataset("X", data=X, dtype=np.float32)
        hf.create_dataset("y", data=labels, dtype=np.int8)
        hf.create_dataset("seqs", data=np.array(sequences, dtype=h5py.string_dtype()))

    print(f"\nSaved to {out}")


# ===========================
# ARGPARSE
# ===========================

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--compass_json", required=True)
    ap.add_argument("--unlabeled_fasta", required=True)
    ap.add_argument("--out_h5", default="fcgr_kaos.h5")
    ap.add_argument("--res", type=int, default=32)

    args = ap.parse_args()

    build_dataset(
        compass_json=args.compass_json,
        unlabeled_fasta=args.unlabeled_fasta,
        out_h5=args.out_h5,
        res=args.res
    )
