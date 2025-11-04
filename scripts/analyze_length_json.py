import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1. Konfiguration ---
json_file_path = "data/compass_data.json"
output_image_path = "outputs/analysis/length_peptides_filterd.png"
laengen_cutoff = 800  

# --- 2. Daten laden und Längen extrahieren/filtern ---
print(f"Lade JSON-Datei: {json_file_path}")
try:
    with open(json_file_path, 'r') as f:
        data = json.load(f)
        peptid_eintraege = data['data']
        
        # Extrahiere die Länge von JEDEM Eintrag
        alle_laengen = [len(eintrag['sequence']) for eintrag in peptid_eintraege]
        print(f"Insgesamt {len(alle_laengen)} Einträge in der JSON gefunden.")
        
        laengen = [l for l in alle_laengen if l <= laengen_cutoff]
        
        anzahl_verworfen = len(alle_laengen) - len(laengen)
        print(f"{anzahl_verworfen} Sequenzen (> {laengen_cutoff} AA) werden ignoriert.")
        print(f"{len(laengen)} Sequenzen <= {laengen_cutoff} AA werden analysiert.")

except Exception as e:
    print(f"FEHLER: Konnte JSON-Datei nicht laden oder verarbeiten: {e}")
    exit()

# --- 3. In Pandas DataFrame laden & Statistiken anzeigen ---
df = pd.DataFrame({'laenge': laengen})

print("\n--- Statistische Zusammenfassung der GEFILTERTEN Längen ---")
print(df['laenge'].describe())

# --- 4. Graphische Darstellung (Histogramm) ---
print(f"\nErstelle Histogramm und speichere es als {output_image_path}...")

sns.set_style("whitegrid")
plt.figure(figsize=(12, 7))


max_laenge = df['laenge'].max()
if pd.isna(max_laenge) or max_laenge == 0:
    bins = 10
else:
    bins = min(int(max_laenge), 150) # Maximal 100 Balken

hist_plot = sns.histplot(data=df, x='laenge', bins=bins, kde=True, color='blue')

plt.title(f'Längenverteilung der Peptide (Länge 1 bis {laengen_cutoff} AA)', fontsize=16)
plt.xlabel('Sequenzlänge (Anzahl Aminosäuren)', fontsize=12)
plt.ylabel('Anzahl (Frequenz)', fontsize=12)
plt.xlim(0, laengen_cutoff) # Setzt die X-Achse

plt.savefig(output_image_path, dpi=150)
print("Plot erfolgreich gespeichert.")