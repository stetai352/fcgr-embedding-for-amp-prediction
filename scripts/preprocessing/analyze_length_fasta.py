import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
from Bio import SeqIO 
import re 
import os
from utils import load_config

config_path = "sample_config.yaml"
laengen_cutoff_max = 200 
laengen_cutoff_min = 0
 
config = load_config(config_path)
fasta_file = config['paths']['data_raw']
output_file_path = config['paths']['output_dir_viz']
keyword = config['preprocessing']['keyword']
output_file = os.path.join(output_file_path, keyword + ".png")

# Findet alles, was NICHT (^) eine der 20 Standard-AAs ist (A, C, D...)
invalid_char_pattern = re.compile(r"[^ACDEFGHIKLMNPQRSTVWY]", re.IGNORECASE)

# --- 2. Daten laden und Längen extrahieren/filtern ---
print(f"Lade FASTA-Datei: {fasta_file}")

laengen = []
total_sequenzen = 0
sequenzen_mit_invalid_chars = 0
sequenzen_ueber_cutoff = 0
sequenzen_unter_cutoff = 0

try:
    # SeqIO.parse öffnet die FASTA-Datei und liest sie Sequenz für Sequenz
    for record in SeqIO.parse(fasta_file, "fasta"):
        total_sequenzen += 1
        seq_laenge = len(record.seq)
        
        # (Optional) Prüfe auf ungültige Zeichen (z.B. X, B, Z, U)
        if invalid_char_pattern.search(str(record.seq)):
            sequenzen_mit_invalid_chars += 1
            continue  # Überspringe diese Sequenz

        # Filtere die Längen basierend auf dem Cutoff
        if seq_laenge > laengen_cutoff_max:
            sequenzen_ueber_cutoff += 1
            continue  # Überspringe diese Sequenz

        if seq_laenge < laengen_cutoff_min:
            sequenzen_unter_cutoff += 1
            continue

        laengen.append(seq_laenge)

    print(f"\n--- Verarbeitungs-Zusammenfassung ---")
    print(f"Insgesamt {total_sequenzen} Sequenzen in der Datei gefunden.")
    print(f"{sequenzen_mit_invalid_chars} Sequenzen wegen ungültiger Zeichen ignoriert (z.B. X, B, Z).")
    print(f"{sequenzen_ueber_cutoff} Sequenzen (> {laengen_cutoff_max} AA) ignoriert.")
    print(f"{sequenzen_unter_cutoff} Sequenzen (< {laengen_cutoff_min} AA) ignoriert.")
    print(f"{len(laengen)} saubere Sequenzen {laengen_cutoff_min} <= && <= {laengen_cutoff_max} AA werden analysiert.")

except Exception as e:
    print(f"FEHLER: Konnte FASTA-Datei nicht laden oder verarbeiten: {e}")
    exit()

# --- 3. In Pandas DataFrame laden & Statistiken anzeigen ---
if not laengen:
    print("Keine gültigen Sequenzen gefunden, die dem Kriterium entsprechen. Stoppe.")
    exit()

df = pd.DataFrame({'laenge': laengen})

print("\n--- Statistische Zusammenfassung der GEFILTERTEN Längen (Unlabeled-Set) ---")
print(df['laenge'].describe())

# --- 4. Graphische Darstellung (Histogramm) ---
print(f"\nErstelle Histogramm und speichere es als {output_file}...")

sns.set_style("whitegrid")
plt.figure(figsize=(12, 7))

max_laenge = df['laenge'].max()
bins = min(int(max_laenge), 40) # Maximal 100 Balken

hist_plot = sns.histplot(data=df, x='laenge', bins=bins, kde=True, color='green') # Farbe geändert

plt.title(f'Längenverteilung der {keyword} Peptide (Länge 1 ab {laengen_cutoff_min} AA bis {laengen_cutoff_max} AA)', fontsize=16)
plt.xlabel('Sequenzlänge (Anzahl Aminosäuren)', fontsize=12)
plt.ylabel('Anzahl (Frequenz)', fontsize=12)
plt.xlim(laengen_cutoff_min, laengen_cutoff_max)

plt.savefig(output_file, dpi=150)
print("Plot erfolgreich gespeichert.")