from Bio import SeqIO
import os

# --- 1. Konfiguration ---
# BITTE ANPASSEN:
input_fasta = "data/combined_all_seq.fasta"  # Die Datei, die du filtern willst
output_fasta = "data/cleaned_data_length_filtered.fasta" # Die neue, gefilterte Datei

# Setze hier deine gewünschten Längengrenzen
MIN_LENGTH = 5
MAX_LENGTH = 200  # z.B. der Cutoff, den wir aus dem Graphen abgeleitet haben

# --- 2. Filter-Prozess ---
print(f"Starte Filterung der Datei: {input_fasta}")
print(f"Behalte Sequenzen mit Länge zwischen {MIN_LENGTH} und {MAX_LENGTH} AA.")

# Wir verwenden einen "Generator", das ist speichereffizient
# Es lädt nicht alle Sequenzen auf einmal in den Speicher.
def filter_sequences():
    count_total = 0
    count_kept = 0
    
    # Öffne die große FASTA-Datei zum Lesen
    for record in SeqIO.parse(input_fasta, "fasta"):
        count_total += 1
        seq_len = len(record.seq)
        
        # Prüfe, ob die Länge im gewünschten Bereich liegt
        if MIN_LENGTH <= seq_len <= MAX_LENGTH:
            count_kept += 1
            yield record # "yield" gibt die Sequenz an den Schreiber weiter
            
    print(f"\nVerarbeitung abgeschlossen.")
    print(f"Insgesamt analysierte Sequenzen: {count_total}")
    print(f"Sequenzen im Längenbereich behalten: {count_kept}")

# --- 3. Speichern der gefilterten Datei ---
# 'filtered_records' ist der Generator, den wir oben definiert haben
filtered_records = filter_sequences()

# SeqIO.write nimmt den Generator und schreibt alle Sequenzen,
# die er "yielded", in die neue Datei.
try:
    SeqIO.write(filtered_records, output_fasta, "fasta")
    print(f"Gefilterte FASTA-Datei gespeichert unter: {output_fasta}")
except Exception as e:
    print(f"FEHLER beim Schreiben der Datei: {e}")