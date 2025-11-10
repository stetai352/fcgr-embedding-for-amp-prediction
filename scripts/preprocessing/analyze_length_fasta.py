import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
from Bio import SeqIO 
import re 
import os
from utils import load_config

config_path = "sample_config.yaml"

 
config = load_config(config_path)
_max = config['viz']['max']
_min = config['viz']['min']
fasta_file = os.path.join(config['filter']['output'],config['viz']['key'] +".fasta")
output_file = os.path.join(config['viz']['output'], config['viz']['key'] + ".png")

print(f"Lade FASTA-Datei: {fasta_file}")

laengen = []
total_sequenzen = 0
try:
    for record in SeqIO.parse(fasta_file, "fasta"):
        total_sequenzen += 1
        seq_laenge = len(record.seq)
        laengen.append(seq_laenge)

    print(f"\n--- Verarbeitungs-Zusammenfassung ---")
    print(f"Insgesamt {total_sequenzen} Sequenzen in der Datei gefunden.")
    print(f"{len(laengen)} saubere Sequenzen {_min} <= && <= {_max} AA werden analysiert.")

except Exception as e:
    print(f"FEHLER: Konnte FASTA-Datei nicht laden oder verarbeiten: {e}")
    exit()

#Pandas
if not laengen:
    print("Keine gültigen Sequenzen gefunden, die dem Kriterium entsprechen. Stoppe.")
    exit()

df = pd.DataFrame({'laenge': laengen})

print("\n--- Statistische Zusammenfassung der GEFILTERTEN Längen (Unlabeled-Set) ---")
print(df['laenge'].describe())

# Histogramm mit mathplotlib
print(f"\nErstelle Histogramm und speichere es als {output_file}...")

sns.set_style("whitegrid")
plt.figure(figsize=(12, 7))

max_laenge = df['laenge'].max()
bins = min(int(max_laenge), 40) # Amount bins

hist_plot = sns.histplot(data=df, x='laenge', bins=bins, kde=True, color='green') 

plt.title(f'Längenverteilung der {config['viz']['key']} Peptide (Länge 1 ab {_min} AA bis {_max} AA)', fontsize=16)
plt.xlabel('Sequenzlänge (Anzahl Aminosäuren)', fontsize=12)
plt.ylabel('Anzahl (Frequenz)', fontsize=12)
plt.xlim(_min, _max)

plt.savefig(output_file, dpi=150)
print("Plot erfolgreich gespeichert.")