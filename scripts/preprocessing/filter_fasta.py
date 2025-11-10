import sys
import os
import re
from Bio import SeqIO
from utils import load_config

# Definiere die 20 Standard-Aminosäuren
config_path = "sample_config.yaml"   
config = load_config(config_path)
VALID_AA_PATTERN = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$", re.IGNORECASE)

def filter_fasta_sequences(config):
    try:
        # --- 1. Lade Parameter aus der Config ---
        # Annahme: Input ist der Output des vorherigen Schritts (oder eine Rohdatei)
        # Passe 'input_fasta_key' an, je nachdem, welche Datei du filtern willst.
        # Hier filtern wir die CD-HIT-Ausgabe:
        input_path = os.path.join(config['paths']['data_raw'], config['filter']['key'] + ".fasta")
        output_file = os.path.join(config['filter']['output'], config['filter']['key'] + "_filtered.fasta")
        min_len = config['filter']['min']
        max_len = config['filter']['max']
    
    except KeyError as e:
        print(f"FEHLER: Fehlender Schlüssel in der config.yaml: {e}", file=sys.stderr)
        return
    except TypeError:
        return

    print("--- Starte FASTA-Filterung & Bereinigung ---")
    print(f"Lade Eingabedatei: {input_path}")
    print(f"Filtere auf Länge: {min_len} <= Länge <= {max_len}")
    print("Filtere ungültige Aminosäuren (z.B. X, Z, B, U)...")
    print("Wandle alle Sequenzen in GROSSBUCHSTABEN um...")

    def filter_generator():
        # Counter
        count_total = 0
        count_kept = 0
        count_invalid_char = 0
        count_short = 0
        count_long = 0

        for record in SeqIO.parse(input_path, "fasta"):
            count_total += 1
            seq_str = str(record.seq)
            seq_len = len(seq_str)

            # Check 1: Ungültige Zeichen
            if not VALID_AA_PATTERN.match(seq_str):
                count_invalid_char += 1
                continue

            # Check 2: Zu kurz
            if seq_len < min_len:
                count_short += 1
                continue

            # Check 3: Zu lang
            if seq_len > max_len:
                count_long += 1
                continue

            count_kept += 1
            record.seq = record.seq.upper()
            
            record.description = record.name  # record.name ist nur die ID

            yield record 

        print("\n--- Filterungs-Bericht ---")
        print(f"Total Sequenzen gelesen: \t{count_total}")
        print(f"Verworfen (Ungültige Zeichen): \t{count_invalid_char}")
        print(f"Verworfen (zu kurz, <{min_len} AA): \t{count_short}")
        print(f"Verworfen (zu lang, >{max_len} AA): \t{count_long}")
        print("---------------------------------")
        print(f"Sequenzen behalten (GESPEICHERT): \t{count_kept}")

    try:
        # SeqIO.write nimmt den Generator und schreibt jeden Eintrag,
        # den er "yielded", in die neue Datei.
        SeqIO.write(filter_generator(), output_file, "fasta")
        print(f"\nBereinigte FASTA-Datei gespeichert unter: {output_file}")
    except FileNotFoundError:
        print(f"FEHLER: Eingabedatei nicht gefunden: {input_path}", file=sys.stderr)
    except Exception as e:
        print(f"FEHLER beim Schreiben der Ausgabedatei: {e}", file=sys.stderr)





if config:
    filter_fasta_sequences(config)
else:
    print("Skript wird beendet, da die Konfiguration nicht geladen werden konnte.", file=sys.stderr)
    sys.exit(1)