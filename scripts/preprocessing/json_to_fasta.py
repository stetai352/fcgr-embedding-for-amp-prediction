import json
import textwrap # Hilft uns, lange Sequenzen sauber umzubrechen

# --- 1. Konfiguration ---
# BITTE ANPASSEN:
json_file_path = "data/compass_data.json"
output_fasta_path = "data/compass_data.fasta"

# --- 2. JSON laden ---
print(f"Lade JSON-Datei: {json_file_path}")
try:
    with open(json_file_path, 'r') as f:
        data = json.load(f)
        # Basierend auf deinem Bsp: {"data": [{"sequence_id": ...}, ...]}
        peptid_eintraege = data['data']
    print(f"{len(peptid_eintraege)} Peptid-Einträge gefunden.")

except Exception as e:
    print(f"FEHLER: Konnte JSON-Datei nicht laden oder verarbeiten: {e}")
    exit()

# --- 3. In FASTA-Datei schreiben ---
print(f"Schreibe FASTA-Datei nach: {output_fasta_path}")
count = 0

try:
    with open(output_fasta_path, 'w') as f_out:
        for peptid in peptid_eintraege:
            # Hole die ID und die Sequenz
            seq_id = peptid.get("sequence_id", f"peptid_{count+1}")
            sequence = peptid.get("sequence", "").upper() # .upper() stellt sicher, dass alles Großbuchstaben sind

            # Überspringe Einträge ohne Sequenz
            if not sequence:
                continue
                
            # Erstelle die Header-Zeile (beginnt mit '>')
            # Wir nehmen die ID und fügen den Namen hinzu, falls vorhanden
            name = peptid.get("name", "")
            header = f">{seq_id} | {name}\n"
            
            # Schreibe den Header
            f_out.write(header)
            
            # Schreibe die Sequenz, umgebrochen alle 70 Zeichen
            # textwrap.fill teilt einen langen String in Zeilen auf
            wrapped_sequence = textwrap.fill(sequence, width=70)
            f_out.write(wrapped_sequence + "\n")
            
            count += 1
            
    print(f"Erfolgreich {count} Sequenzen in {output_fasta_path} geschrieben.")

except Exception as e:
    print(f"FEHLER: Beim Schreiben der FASTA-Datei ist ein Fehler aufgetreten: {e}")