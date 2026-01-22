import subprocess
import os
import sys

# --- 1. Konfiguration ---
# Passe diese Pfade an deine Dateien an

# Die große, kombinierte FASTA-Datei (P + U-Set)
input_fasta = "data/cleaned_data_length_filtered.fasta" 

# Wo die saubere, nicht-redundante Datei gespeichert werden soll
output_fasta = "data/cleaned_data_c99.fasta"

# Der Ähnlichkeits-Schwellenwert (Identity Threshold)
c_threshold = 0.99

# (NEU) Der Name deiner Conda-Umgebung, in der cd-hit installiert ist
conda_env_name = "bio-tools"

# --- 2. Überprüfen, ob die Eingabedatei existiert ---
if not os.path.exists(input_fasta):
    print(f"FEHLER: Eingabedatei nicht gefunden: {input_fasta}")
    sys.exit(1) # Beendet das Skript mit einem Fehlercode

# --- 3. (GEÄNDERT) Den conda run-Befehl zusammenbauen ---
# Wir weisen conda an, den Befehl 'cd-hit' in der Umgebung 'bio-tools' auszuführen.
# conda run -n bio-tools cd-hit -i input.fasta -o output.fasta -c 0.90
command = [
    "conda", "run",
    "-n", conda_env_name,
    "cd-hit",
    "-i", input_fasta,
    "-o", output_fasta,
    "-c", str(c_threshold)
]

print("--- Führe CD-HIT via conda run aus ---")
print(f"Befehl: {' '.join(command)}")

# --- 4. Den Befehl ausführen ---
try:
    # Führt den Befehl aus und wartet, bis er fertig ist.
    result = subprocess.run(
        command, 
        capture_output=True, 
        text=True, 
        check=True
    )
    
    # Zeige die Standardausgabe von cd-hit (seinen Log)
    print("\n--- CD-HIT Log (stdout) ---")
    print(result.stdout)
    
    # Zeige eventuelle Warnungen
    if result.stderr:
        print("\n--- CD-HIT Warnungen (stderr) ---")
        print(result.stderr)
        
    print(f"\nErfolgreich abgeschlossen. Bereinigte Datei gespeichert unter: {output_fasta}")

except FileNotFoundError:
    print(f"FEHLER: 'conda' nicht gefunden.")
    print("Bitte stelle sicher, dass conda in deinem System-PATH ist.")
    print("(Normalerweise sollte 'conda init' das bereits erledigt haben).")
except subprocess.CalledProcessError as e:
    # Dieser Fehler tritt auf, wenn cd-hit einen Fehlercode zurückgibt
    print(f"FEHLER: Der Befehl ist mit einem Fehler fehlgeschlagen (Return Code {e.returncode}).")
    print("\n--- stdout (Log) ---")
    print(e.stdout)
    print("\n--- stderr (Fehlermeldung) ---")
    print(e.stderr)
except Exception as e:
    print(f"Ein unerwarteter Fehler ist aufgetreten: {e}")