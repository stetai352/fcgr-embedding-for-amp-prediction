import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from Bio import SeqIO
import os
import sys

def load_and_filter_fasta(filepath):
    laengen = []
    total_sequenzen = 0
    
    if not os.path.exists(filepath):
        print(f"WARNUNG: Datei nicht gefunden: {filepath}")
        return []

    for record in SeqIO.parse(filepath, "fasta"):
        total_sequenzen += 1
        seq_laenge = len(record.seq)   
        laengen.append(seq_laenge)
    
    print(f"\nVerarbeitung für: {os.path.basename(filepath)}")
    print(f"  Insgesamt Sequenzen: {total_sequenzen}")
    print(f"  Gültige Sequenzen behalten: {len(laengen)}")
    
    return laengen

pos_fasta_path = "data/amp/positive.fasta"
unl_fasta_path = "data/amp/unlabeled.fasta"
output_dir = "outputs/amp/analysis"

MIN_LENGTH = 0
MAX_LENGTH = 200
output_filename = f"comparison_length-{MAX_LENGTH}AA.png"
full_output_path = os.path.join(output_dir, output_filename)

print("Starte Längenanalyse für beide Datensätze...")
pos_laengen = load_and_filter_fasta(pos_fasta_path)
unl_laengen = load_and_filter_fasta(unl_fasta_path)

if not pos_laengen or not unl_laengen:
    print("FEHLER: Einer der Datensätze ist leer. Plot kann nicht erstellt werden.")
    sys.exit(1)

df_pos = pd.DataFrame({'laenge': pos_laengen, 'Datentyp': 'Positiv (AMP)'})
df_unl = pd.DataFrame({'laenge': unl_laengen, 'Datentyp': 'Unlabeled (UniProt)'})

df_combined = pd.concat([df_pos, df_unl])

print(f"\nKombinierte Statistik (gefiltert, {MIN_LENGTH}-{MAX_LENGTH} AA):")
print(df_combined.groupby('Datentyp')['laenge'].describe())

#Histogramm
print(f"\nErstelle Vergleichs-Histogramm und speichere es als {full_output_path}...")

sns.set_style("whitegrid")

df_plot = df_combined[df_combined['laenge'] <= MAX_LENGTH].copy()

plt.figure(figsize=(12, 7))

# Erstelle den Plot
# WICHTIG: stat="density" normalisiert jeden Graphen, sodass die Fläche 1 ist.
#          Das macht sie vergleichbar, unabhängig von der Sample-Größe.
# common_norm=False stellt sicher, dass jeder für sich normalisiert wird.
sns.histplot(
    data=df_plot, 
    x="laenge", 
    hue="Datentyp",
    bins=range(MIN_LENGTH, MAX_LENGTH + 2), # Exact bins for every integer
    kde=True,
    kde_kws={'bw_adjust': 0.5},             # Makes the line follow the data more closely
    stat="count",                         # Normalizes the Y-axis
    common_norm=False,
    element="step",
    fill=True,
    alpha=0.4
)

plt.title(f'Vergleich der Längenverteilung (Gefiltert {MIN_LENGTH}-{MAX_LENGTH} AA)', fontsize=16)
plt.xlabel('Sequenzlänge (Anzahl Aminosäuren)', fontsize=12)
plt.ylabel('Anzahl Peptide', fontsize=12)
plt.xlim(MIN_LENGTH, MAX_LENGTH)
os.makedirs("outputs/amp/analysis", exist_ok=True)
plt.savefig(full_output_path, dpi=150)
print("Plot erfolgreich gespeichert.")