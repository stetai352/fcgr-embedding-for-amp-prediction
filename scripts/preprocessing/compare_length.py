import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from Bio import SeqIO
import re
import os
import sys
from utils import load_config

def load_and_filter_fasta(filepath, min_len, max_len, invalid_pattern):
    laengen = []
    total_sequenzen = 0
    sequenzen_mit_invalid_chars = 0
    sequenzen_ausserhalb_cutoff = 0
    
    if not os.path.exists(filepath):
        print(f"WARNUNG: Datei nicht gefunden: {filepath}")
        return []

    for record in SeqIO.parse(filepath, "fasta"):
        total_sequenzen += 1
        seq_laenge = len(record.seq)
        
        # 1. Auf ungültige Zeichen prüfen
        if invalid_pattern.search(str(record.seq)):
            sequenzen_mit_invalid_chars += 1
            continue

        # 2. Längenfilter anwenden
        if not (min_len <= seq_laenge <= max_len):
            sequenzen_ausserhalb_cutoff += 1
            continue
            
        laengen.append(seq_laenge)
    
    print(f"\nVerarbeitung für: {os.path.basename(filepath)}")
    print(f"  Insgesamt Sequenzen: {total_sequenzen}")
    print(f"  Ignoriert (ungültige Zeichen): {sequenzen_mit_invalid_chars}")
    print(f"  Ignoriert (außerhalb {min_len}-{max_len} AA): {sequenzen_ausserhalb_cutoff}")
    print(f"  Gültige Sequenzen behalten: {len(laengen)}")
    
    return laengen

config = load_config("sample_config.yaml") # oder sample_config.yaml
if config is None:
    sys.exit(1)

# Lade Pfade aus der Config
pos_fasta_path = config['paths']['data_positive']
unl_fasta_path = config['paths']['data_unlabled']
output_dir = config['paths']['output_dir_viz']

# Lade Filter-Einstellungen
MIN_LENGTH = 2
MAX_LENGTH = 200
output_filename = f"comparison_length-{MAX_LENGTH}AA.png"

# Erstelle Regex für ungültige Zeichen
invalid_char_pattern = re.compile(r"[^ACDEFGHIKLMNPQRSTVWY]", re.IGNORECASE)

full_output_path = os.path.join(output_dir, output_filename)

print("Starte Längenanalyse für beide Datensätze...")
pos_laengen = load_and_filter_fasta(pos_fasta_path, MIN_LENGTH, MAX_LENGTH, invalid_char_pattern)
unl_laengen = load_and_filter_fasta(unl_fasta_path, MIN_LENGTH, MAX_LENGTH, invalid_char_pattern)

if not pos_laengen or not unl_laengen:
    print("FEHLER: Einer der Datensätze ist leer. Plot kann nicht erstellt werden.")
    sys.exit(1)

df_pos = pd.DataFrame({'laenge': pos_laengen, 'Datentyp': 'Positiv (AMP)'})
df_unl = pd.DataFrame({'laenge': unl_laengen, 'Datentyp': 'Unlabeled (UniProt)'})

df_combined = pd.concat([df_pos, df_unl])

print(f"\nKombinierte Statistik (gefiltert, {MIN_LENGTH}-{MAX_LENGTH} AA):")
print(df_combined.groupby('Datentyp')['laenge'].describe())

# --- 4. Graphische Darstellung (Vergleichs-Histogramm) ---
print(f"\nErstelle Vergleichs-Histogramm und speichere es als {full_output_path}...")

sns.set_style("whitegrid")
plt.figure(figsize=(12, 7))

# Bestimme Bins
bins = min(int(MAX_LENGTH), 40)

# Erstelle den Plot
# WICHTIG: stat="density" normalisiert jeden Graphen, sodass die Fläche 1 ist.
#          Das macht sie vergleichbar, unabhängig von der Sample-Größe.
# common_norm=False stellt sicher, dass jeder für sich normalisiert wird.
sns.histplot(
    data=df_combined, 
    x="laenge", 
    hue="Datentyp",     # Erstellt zwei Graphen (Positiv vs. Unlabeled)
    bins=bins,
    kde=True,           # Fügt die geglättete Linie hinzu
    #stat="density",     # Normalisiert beide Graphen!
    common_norm=False,  # Wichtig für 'stat="density"'
    element="step",     # Ästhetik: Zeigt Linien statt Balken (alternativ: "bars")
    fill=True,          # Füllt die Flächen
    alpha=0.4           # Setzt die Transparenz
)

plt.title(f'Vergleich der Längenverteilung (Gefiltert {MIN_LENGTH}-{MAX_LENGTH} AA)', fontsize=16)
plt.xlabel('Sequenzlänge (Anzahl Aminosäuren)', fontsize=12)
plt.ylabel('Normalisierte Dichte (Density)', fontsize=12)
plt.xlim(MIN_LENGTH, MAX_LENGTH)

plt.savefig(full_output_path, dpi=150)
print("Plot erfolgreich gespeichert.")