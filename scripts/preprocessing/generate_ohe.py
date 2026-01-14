import h5py
import numpy as np
import os
from tqdm import tqdm
from pathlib import Path
from helpers.config_loader import get_config
from helpers.helpers import printv

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}

def convert_h5_to_ohe(input_path: str, output_path: str):
    """
    Liest eine H5 mit Sequenzen, bestimmt die max. Länge automatisch
    und speichert One-Hot-Encoded Matrizen.
    
    Output Shape: (N, 21, MaxLength)
    """
    
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"File not found: {input_path}")

    print(f"--- Starte OHE Konvertierung ---")
    print(f"Input:  {input_path}")
    
    with h5py.File(input_path, 'r') as f_in:
        seqs_raw = f_in['seqs'][:]
        y = f_in['y'][:]
        
        # Falls seqs als Bytes gespeichert sind (H5 Standard), decodieren
        seqs = [s.decode('utf-8') if isinstance(s, (bytes, bytearray)) else str(s) for s in seqs_raw]
        
    N = len(seqs)
    
    #maxlen
    max_len = 0
    for s in seqs:
        if len(s) > max_len:
            max_len = len(s)
            
    print(f"Max length: {max_len} AA")
    print(f"#Samples: {N}")
    
    #20 AA + Special channel
    n_channels = 21
    
    # Float32 ist wichtig für PyTorch später
    encoding = np.zeros((N, n_channels, max_len), dtype=np.float32)
    
    
    print("Encoding seqs...")
    for i, seq in enumerate(tqdm(seqs)):
        seq = seq.upper()
        for pos, aa in enumerate(seq):
            if pos >= max_len: 
                break 
            
            if aa in AA_TO_IDX:
                idx = AA_TO_IDX[aa]
                encoding[i, idx, pos] = 1.0
            else:
                
                encoding[i, 20, pos] = 1.0

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    print(f"Output: {output_path}")
    
    with h5py.File(output_path, 'w') as f_out:
        # Encodings speichern
        f_out.create_dataset("encoding", data=encoding, compression="gzip")
        # Labels 1:1 kopieren
        f_out.create_dataset("y", data=y)
        # Original-Sequenzen auch behalten (gut fürs Debugging)
        dt = h5py.string_dtype(encoding='utf-8')
        f_out.create_dataset("seqs", data=np.array(seqs, dtype=object), dtype=dt)
        
        # Metadaten speichern
        f_out.attrs["max_len"] = max_len
        f_out.attrs["channels"] = n_channels
        f_out.attrs["encoding_type"] = "one_hot_channels_first"

    print("Fertig!")
    
def peptidereactor_to_ohe_all():
    """
    Iteriert durch alle Unterordner im Peptidereactor-Pfad und
    konvertiert die balancierten H5-Dateien zu One-Hot-Encoding H5s.
    """
    cfg = get_config()

    # 1. Pfad holen
    peptidereactor_path = cfg["paths"]["peptidereactor"].get("data", None)
    if peptidereactor_path is None:
        raise ValueError("Peptidereactor Pfad ist nicht in der Konfigurationsdatei angegeben.")

    peptidereactor_path = Path(peptidereactor_path)
    printv(f"Starte Batch-Konvertierung (OHE) in: {peptidereactor_path}")

    if not peptidereactor_path.exists():
        raise FileNotFoundError(f"Ordner nicht gefunden: {peptidereactor_path}")

    # 2. Durch alle Unterordner iterieren (jedes Problem: ACP, AMP, etc.)
    # Wir filtern, sodass wir nur echte Ordner haben
    subdirs = [d for d in peptidereactor_path.iterdir() if d.is_dir()]

    if not subdirs:
        printv("Keine Unterordner gefunden. Ist der Pfad korrekt?", "warning")
        return

    printv(f"Gefundene Probleme (Ordner): {len(subdirs)}")

    # 3. Loop über Probleme
    for problem_dir in subdirs:
        problem_name = problem_dir.name
        printv(f"--- Verarbeite Problem: {problem_name} ---", "info")

        # DEFINIERE HIER DEINE DATEINAMEN
        # Input: Die Datei, die aus dem Balancing-Schritt kam
        # (Passen Sie den Namen an, falls er anders heißt, z.B. "balanced_dataset.h5")
        input_h5 = problem_dir / f"{problem_name}.h5" 
        
        # Output: Die Zieldatei für das One-Hot Encoding
        output_h5 = problem_dir / f"{problem_name}_ohe.h5"

        # Check ob Input da ist
        if not input_h5.exists():
            printv(f"Überspringe {problem_name}: Input-Datei fehlt ({input_h5.name})", "warning")
            continue
        
        # Check ob Output schon da ist (optional, spart Zeit)
        if output_h5.exists():
            printv(f"Überspringe {problem_name}: Output existiert bereits.", "debug")
            # Falls du Überschreiben erzwingen willst, kommentiere die nächsten 2 Zeilen aus
            continue 

        try:
            # Hier rufen wir DEINE Methode auf
            convert_h5_to_ohe(str(input_h5), str(output_h5))
            printv(f"Erfolg: {output_h5.name} erstellt.", "info")
            
        except Exception as e:
            printv(f"Fehler bei {problem_name}: {e}", "error")

    printv("Batch-Verarbeitung abgeschlossen.")


