import h5py
import numpy as np
import os
from tqdm import tqdm
from pathlib import Path
from helpers.config_loader import get_config
from helpers.helpers import printv

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}

def append_ohe_to_h5(h5_path: str):
    """
    Öffnet eine existierende H5-Datei im Update-Modus ('r+'),
    berechnet das One-Hot Encoding basierend auf den vorhandenen 'seqs'
    und speichert es als neues Dataset 'X_ohe' in dieselbe Datei.
    
    Optional: Benennt das alte 'X' zu 'X_fcgr' um, damit Ordnung herrscht.
    """
    
    if not os.path.exists(h5_path):
        print(f"FEHLER: Datei nicht gefunden: {h5_path}")
        return

    print(f"Current: {h5_path}")
    with h5py.File(h5_path, 'r+') as f:
        
        
        
        
        if "X_ohe" in f:
            print("  'X_ohe' existiert bereits. Überspringe Berechnung.")
            return

        if "seqs" not in f:
            print("  FEHLER: Keine 'seqs' in der H5 gefunden.")
            return
            
        seqs_raw = f["seqs"][:]
        # Bytes zu String decodieren
        seqs = [s.decode('utf-8') if isinstance(s, (bytes, bytearray)) else str(s) for s in seqs_raw]
        N = len(seqs)
        
        max_len = max([len(s) for s in seqs])
        print(f"  Berechne OHE (N={N}, MaxLen={max_len})...")
        
        
        X_ohe = np.zeros((N, 21, max_len), dtype=np.float32)
        
        for i, seq in enumerate(tqdm(seqs, leave=False)):
            seq = seq.upper()
            for pos, aa in enumerate(seq):
                if aa in AA_TO_IDX:
                    idx = AA_TO_IDX[aa]
                    X_ohe[i, idx, pos] = 1.0
                else:
                    # Unbekannte AA auf Kanal 20
                    X_ohe[i, 20, pos] = 1.0
        
        print("  Speichere 'X_ohe'...")
        f.create_dataset("X_ohe", data=X_ohe, compression="gzip")
        
        f.attrs["max_len_ohe"] = max_len
        f.attrs["channels_ohe"] = 21

    print("  Done.")
    
def peptidereactor_to_ohe_all():
    """
    Iteriert durch alle Unterordner im Peptidereactor-Pfad und
    konvertiert die balancierten H5-Dateien zu One-Hot-Encoding H5s.
    """
    cfg = get_config()

    peptidereactor_path = cfg["paths"]["peptidereactor"].get("data", None)
    if peptidereactor_path is None:
        raise ValueError("Peptidereactor Pfad ist nicht in der Konfigurationsdatei angegeben.")

    peptidereactor_path = Path(peptidereactor_path)
    printv(f"Starte Batch-Konvertierung (OHE) in: {peptidereactor_path}")

    if not peptidereactor_path.exists():
        raise FileNotFoundError(f"Ordner nicht gefunden: {peptidereactor_path}")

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
        

        # Check ob Input da ist
        if not input_h5.exists():
            printv(f"Überspringe {problem_name}: Input-Datei fehlt ({input_h5.name})", "warning")
            continue

        try:
            # Hier rufen wir DEINE Methode auf
            append_ohe_to_h5(str(input_h5))
            
        except Exception as e:
            printv(f"Fehler bei {problem_name}: {e}", "error")

    printv("All Done.")


