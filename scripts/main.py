
# Einige statische variablen und Funktionen für das Sampling-Skript
import os
import yaml
from sampling import get_sampler
config_file_path = "config.yaml"
# initialisiere ein leeres config dictionary, dass dann mit den Werten aus der config Datei gefüllt wird
config ={}

# Trainingsfunktion, die das Modell trainiert
def train_model():
    epochs = config["training"].get("epochs", 10)  # Standardwert 10, falls nicht gesetzt
    learning_rate = config["training"].get("learning_rate", 0.001)
    pass

# hier wird sich das Anfangsset gesucht und dann die Sampling Methode aufgerufen
def sample_data():
    sampling_method=config["sampling"]["method"] 
    sampler = get_sampler(sampling_method)
    sampler.sample([])  # Beispielaufruf mit leerer Liste
       
# Mit region Tags wie hier kann man in VSCode Codeblöcke einklappen ( dann ist der Code übersichtlicher)
# region Hilfsfunktionen

# Methode, um Print Nachrichten je nach verbosity Level auszugeben
def printv(message: str, level="debug", **kwargs):
    # Hierarchie: debug < info < warning < error
    levels = {"debug": 10, "info": 20, "warning": 30, "error": 40}

    # Sicher aus der config lesen (falls noch nicht gesetzt oder fehlerhaft)
    try:
        conf_level = ""
        if isinstance(config, dict):
            conf_level = config.get("logging", {}).get("verbosity", "") or ""
    except Exception:
        conf_level = ""
    
    conf_level = conf_level.lower() if isinstance(conf_level, str) else ""
    # Kein Konfig-Wert gesetzt: alle Nachrichten ausgeben
    if conf_level == "" or conf_level is None:
        print(message, **kwargs)
        return

    conf_val = levels.get(conf_level)
    if isinstance(level, int):
        msg_val = level
    else: 
        msg_val = levels.get(level.lower(), 10)  # Standard auf debug, falls Level unbekannt
    

    # Nachricht nur ausgeben, wenn ihre Priorität >= konfigurierter Verbosity-Level ist
    if msg_val >= conf_val:
        print(message, **kwargs)
        
# Hilfsfunktion für Fortschrittsanzeige
def progress_bar(current, total, bar_length=20):
    fraction = current / total

    arrow = int(fraction * bar_length - 1) * '-' + '>'
    padding = int(bar_length - len(arrow)) * ' '

    ending = '\n' if current == total else '\r'

    printv(f'Progress: [{arrow}{padding}] {int(fraction*100)}%', end=ending)

# Adapter der Funktion aus data_to_fcgr.R ausruft und die Bilder mit dessen Hilfe generiert
def convert_to_fcgr():
    pass
        
          
# endregion        

def main(): 
    printv("Sampling test Script wurde gestartet")
    # Checken, ob die config Datei existiert
    if(not os.path.exists(config_file_path)):
        printv(f"Fehler: Die Konfigurationsdatei '{config_file_path}' wurde nicht gefunden. Bitte die README.md durchlesen um eine solche Datei zu erstellen oder den Dateipfad überprüfen.")
        return
    else:
        printv(f"Die Konfigurationsdatei '{config_file_path}' wird gelesen.")
        with open("config.yaml", "r") as f:
            config = yaml.load(f)
    # Wenn der Trainingsmodus in der config aktiviert ist, wird das Training gestartet
    if(config["training"]["train"]== True):
        train_model()
    printv("Programm erfolgreich beendet.")

# Aufrufen der Main-Funktion, wenn das Skript direkt ausgeführt wird ( verhindert, dass die main-Funktion beim Importieren des Moduls ausgeführt wird oder bei mulithreading-Prozessen doppelt aufgerufen wird)
if __name__ == "__main__":
    main()