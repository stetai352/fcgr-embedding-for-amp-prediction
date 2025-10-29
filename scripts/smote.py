import numpy as np
import pandas as pd
import pyreadr
from imblearn.over_sampling import SMOTE
import os
from collections import Counter
import matplotlib.pyplot as plt # NEU: Für die Visualisierung

# --- (A) Hilfsfunktion zum Laden der .rds-Dateien ---
def load_fcgr_from_rds(filepath):
    """
    Lädt eine einzelne .rds-Datei, die eine FCGR-Matrix enthält.
    """
    try:
        result = pyreadr.read_r(filepath)
        matrix = result[None] 
        return np.array(matrix)
    except Exception as e:
        print(f"Fehler beim Laden von {filepath}: {e}")
        return None

# --- (B) Pfade definieren ---
csv_file_path = "outputs/pu/antibacterial/train_ids.csv"
rds_folder_path = "outputs/fcgr/mat_res32_sfdefault/"


# Pfade für den Output
output_csv_path = "outputs/smote/resampled_train_data.csv"
output_data_dir = "outputs/smote/resampled_npy_files/"

#Ordner für die Visualisierungen
output_viz_dir = "outputs/smote/synthetic_viz/"

# --- 1. Master-CSV-Datei laden ---
print(f"Lade Master-CSV: {csv_file_path}")
master_df = pd.read_csv(csv_file_path)
print(f"Master-Datei geladen. {len(master_df)} Einträge gefunden.")

# --- 2. Daten laden ---
all_matrices = []
all_labels = []
all_original_ids = [] 

print("Beginne mit dem Laden der .rds-Dateien...")
for index, row in master_df.iterrows():
    current_id = str(row['id'])
    current_label = int(row['label'])
    current_rds_path = os.path.join(rds_folder_path, f"{current_id}.rds")
    
    matrix = load_fcgr_from_rds(current_rds_path)
    
    if matrix is not None:
        all_matrices.append(matrix)
        all_labels.append(current_label)
        all_original_ids.append(current_id) 

X_train_data = np.array(all_matrices)
y_train_data = np.array(all_labels)
print("\nAlle Trainings-Daten geladen.")
print(f"Form von X_train_data: {X_train_data.shape}")
print(f"Verteilung (vor SMOTE): {pd.Series(y_train_data).value_counts()}")

matrix_shape = (X_train_data.shape[1], X_train_data.shape[2])
num_samples = X_train_data.shape[0]

# --- 4. Daten flatten für SMOTE ---
X_train_flat = X_train_data.reshape(num_samples, -1)
print(f"\nDaten für SMOTE geflattet. Form: {X_train_flat.shape}")


# --- 6. SMOTE ---
class_counts = Counter(y_train_data)
n_minority_samples = min(class_counts.values())
print(f"\nMinderheitsklasse hat {n_minority_samples} Samples.")

X_train_resampled = None
y_train_resampled = None
ids_resampled = []

if n_minority_samples < 2:
    print("WARNUNG: Minderheitsklasse hat < 2 Samples. SMOTE kann nicht ausgeführt werden.")
    print("Verwende stattdessen die unausgewogenen Originaldaten.")
    X_train_resampled = X_train_flat
    y_train_resampled = y_train_data
    ids_resampled = all_original_ids
    
else:
    k_val = min(n_minority_samples - 1, 5) 
    print(f"Starte SMOTE mit k_neighbors={k_val}...")
    
    smote = SMOTE(sampling_strategy='auto', random_state=42, k_neighbors=k_val)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_flat, y_train_data)
    
    synthetic_index = 1
    for i in range(len(y_train_resampled)):
        if i < len(all_original_ids):
            ids_resampled.append(all_original_ids[i])
        else:
            ids_resampled.append(f"synthetic_rn_{synthetic_index}")
            synthetic_index += 1

print("SMOTE abgeschlossen.")
print(f"Verteilung y_train (nach SMOTE): {pd.Series(y_train_resampled).value_counts()}")

# --- 7. Daten zurückformen ---
X_train_cnn = X_train_resampled.reshape(-1, matrix_shape[0], matrix_shape[1])
print(f"\nDaten zurückgeformt für CNN. Finale Form: {X_train_cnn.shape}")

# --- 8. Daten als .npy speichern ---
print("\nStarte Speichervorgang für resampelte Daten als .npy und CSV...")
os.makedirs(output_data_dir, exist_ok=True)
new_csv_data = []

for i in range(len(y_train_resampled)):
    matrix = X_train_cnn[i]
    label = y_train_resampled[i]
    current_id = ids_resampled[i] 
    
    new_csv_data.append({'id': current_id, 'label': int(label)})
    
    file_path = os.path.join(output_data_dir, f"{current_id}.npy")
    np.save(file_path, matrix)

print(f"Speichern von {len(y_train_resampled)} .npy-Dateien abgeschlossen.")

new_df = pd.DataFrame(new_csv_data)
new_df.to_csv(output_csv_path, index=False)
print(f"Neue Master-CSV gespeichert unter: {output_csv_path}")


# --- 9. Synthetische Samples visualisieren ---
print("\nStarte Visualisierung der synthetischen Samples...")
os.makedirs(output_viz_dir, exist_ok=True) # Ordner für Bilder erstellen

# Zähler für gespeicherte Bilder
saved_viz_count = 0
max_viz_samples = 5 

for i in range(len(y_train_resampled)):
    current_id = ids_resampled[i]
    current_label = y_train_resampled[i]
    
    # Wir sind nur an den synthetischen Samples der Minderheitsklasse interessiert
    # IDs der synthetischen Samples beginnen mit 'synthetic_rn_' und Label muss 0 sein
    if current_id.startswith("synthetic_rn_") and current_label == 0:
        if saved_viz_count >= max_viz_samples:
            break
            
        matrix = X_train_cnn[i]
        
        fig, ax = plt.subplots(figsize=(4, 4)) # Erstelle ein Bild von 4x4 Zoll
        
        # 'imshow' zeigt die Matrix als Bild an. 'cmap' ist die Farbpalette ('gray' oder 'viridis' sind gut)
        # 'interpolation=nearest' sorgt für scharfe Pixel
        im = ax.imshow(matrix, cmap='gray', interpolation='nearest')
        
        ax.set_title(f"Synthetisch RN: {current_id}")
        ax.axis('off') # Achsenbeschriftungen ausblenden
        
        # Farbbar hinzufügen (optional, aber hilfreich für Intensitätswerte)
        # plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        # Bild speichern
        viz_path = os.path.join(output_viz_dir, f"{current_id}.png")
        plt.savefig(viz_path, bbox_inches='tight', dpi=150) # Speichern als PNG, hohe DPI
        plt.close(fig) # Bild wieder schließen, um Speicher zu sparen
        
        saved_viz_count += 1

print(f"Visualisierung von {saved_viz_count} synthetischen Samples abgeschlossen. Gespeichert in: {output_viz_dir}")