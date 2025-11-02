import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from Bio import SeqIO  # NEU: Die Bibliothek zum Parsen von FASTA-Dateien
import re # NEU: Um nach ungültigen Zeichen zu suchen

# --- 1. Konfiguration ---
# BITTE ANPASSEN: Der Pfad zu deiner neuen FASTA-Datei
fasta_file_path = "data/uniprotkb_cat_len.fasta"
output_image_path = "outputs/analysis/length_unlabeled_uniprot_filterd.png"
laengen_cutoff = 400  # Wir behalten den gleichen Cutoff bei

# NEU: Regex, um ungültige Aminosäuren zu finden
# Findet alles, was NICHT (^) eine der 20 Standard-AAs ist (A, C, D...)
invalid_char_pattern = re.compile(r"[^ACDEFGHIKLMNPQRSTVWY]", re.IGNORECASE)

# --- 2. Daten laden und Längen extrahieren/filtern ---
print(f"Lade FASTA-Datei: {fasta_file_path}")

laengen = []
total_sequenzen = 0
sequenzen_mit_invalid_chars = 0
sequenzen_ueber_cutoff = 0

try:
    # SeqIO.parse öffnet die FASTA-Datei und liest sie Sequenz für Sequenz
    for record in SeqIO.parse(fasta_file_path, "fasta"):
        total_sequenzen += 1
        seq_laenge = len(record.seq)
        
        # (Optional) Prüfe auf ungültige Zeichen (z.B. X, B, Z, U)
        if invalid_char_pattern.search(str(record.seq)):
            sequenzen_mit_invalid_chars += 1
            continue  # Überspringe diese Sequenz

        # Filtere die Längen basierend auf dem Cutoff
        if seq_laenge > laengen_cutoff:
            sequenzen_ueber_cutoff += 1
            continue  # Überspringe diese Sequenz
            
        laengen.append(seq_laenge)

    print(f"\n--- Verarbeitungs-Zusammenfassung ---")
    print(f"Insgesamt {total_sequenzen} Sequenzen in der Datei gefunden.")
    print(f"{sequenzen_mit_invalid_chars} Sequenzen wegen ungültiger Zeichen ignoriert (z.B. X, B, Z).")
    print(f"{sequenzen_ueber_cutoff} Sequenzen (> {laengen_cutoff} AA) ignoriert.")
    print(f"{len(laengen)} saubere Sequenzen <= {laengen_cutoff} AA werden analysiert.")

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
print(f"\nErstelle Histogramm und speichere es als {output_image_path}...")

sns.set_style("whitegrid")
plt.figure(figsize=(12, 7))

max_laenge = df['laenge'].max()
bins = min(int(max_laenge), 100) # Maximal 100 Balken

hist_plot = sns.histplot(data=df, x='laenge', bins=bins, kde=True, color='green') # Farbe geändert

plt.title(f'Längenverteilung der "Unlabeled" Peptide (Länge 1 bis {laengen_cutoff} AA)', fontsize=16)
plt.xlabel('Sequenzlänge (Anzahl Aminosäuren)', fontsize=12)
plt.ylabel('Anzahl (Frequenz)', fontsize=12)
plt.xlim(0, laengen_cutoff)

plt.savefig(output_image_path, dpi=150)
print("Plot erfolgreich gespeichert.")