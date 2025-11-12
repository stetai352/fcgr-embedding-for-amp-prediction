import sys
import os
from Bio import SeqIO
from utils import load_config

def deduplicate_fasta_files(config):
    try:
        pos_fasta_path = config['redundancy']['input_pos']
        unl_fasta_path = config['redundancy']['input_unl']
        output_fasta_path = config['redundancy']['output']
        
    except KeyError as e:
        print(f"FEHLER: Fehlender Schlüssel in der config.yaml: {e}", file=sys.stderr)
        return
    except TypeError:
        return 

    print("--- Starte erweiterte Deduplizierung (100% String-Vergleich) ---")
    
    print(f"Lese 'Positiv'-Set in den Speicher: {pos_fasta_path}")
    positive_sequences = set()
    try:
        for record in SeqIO.parse(pos_fasta_path, "fasta"):
            positive_sequences.add(str(record.seq).upper())
    except FileNotFoundError:
        print(f"FEHLER: 'Positiv'-Datei nicht gefunden: {pos_fasta_path}", file=sys.stderr)
        return

    print(f"{len(positive_sequences)} einzigartige 'Positiv'-Sequenzen geladen.")

    print(f"Filtere 'Unlabeled'-Set: {unl_fasta_path}")
    
    seen_unlabeled_sequences = set()
    
    count_total_unlabeled = 0
    count_duplicates_in_P = 0
    count_duplicates_in_U = 0
    count_kept = 0
    
    try:
        with open(output_fasta_path, 'w') as f_out:
            for record in SeqIO.parse(unl_fasta_path, "fasta"):
                count_total_unlabeled += 1
                seq_str = str(record.seq).upper()

                if seq_str in positive_sequences:
                    count_duplicates_in_P += 1
                    continue 
                if seq_str in seen_unlabeled_sequences:
                    count_duplicates_in_U += 1
                    print("Redundant seq: ",seq_str)
                    continue 
                count_kept += 1
                SeqIO.write(record, f_out, "fasta")
                
                seen_unlabeled_sequences.add(seq_str)

    except FileNotFoundError:
        print(f"FEHLER: 'Unlabeled'-Datei nicht gefunden: {unl_fasta_path}", file=sys.stderr)
        return
    except Exception as e:
        print(f"FEHLER beim Schreiben der Datei: {e}", file=sys.stderr)
        return
    
    print("\n--- Deduplizierungs-Bericht ---")
    print(f"Total 'Unlabeled' Sequenzen gelesen: \t{count_total_unlabeled}")
    print(f"Duplikate (in Positiv-Set gefunden): \t{count_duplicates_in_P} (VERWORFEN)")
    print(f"Duplikate (intern im Unlabeled-Set): \t{count_duplicates_in_U} (VERWORFEN)")
    print("------------------------------------------")
    print(f"Übrige 'Unlabeled' Sequenzen: \t\t{count_kept} (GESPEICHERT)")
    print(f"\nBereinigte 'Unlabeled'-Datei gespeichert unter: {output_fasta_path}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        config_path = sys.argv[1]
    else:
        config_path = "config.yaml"
        
    config = load_config(config_path)
    
    if config:
        deduplicate_fasta_files(config)
    else:
        print("Skript wird beendet, da die Konfiguration nicht geladen werden konnte.", file=sys.stderr)
        sys.exit(1)