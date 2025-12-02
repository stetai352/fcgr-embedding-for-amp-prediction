


from helpers.config_loader import load_config, get_config
# Einlesen der Konfigurationsdatei über ConfigLoader Singleton
config_file_path = "sample_config.yaml"
load_config(config_file_path)
config = get_config()

from helpers.helpers import log_time, printv
# benötigte Importe
from sampling.sampling import get_samplers
#from helpers.config_loader import ConfigLoader

from preprocessing.build_fcgr_h5_kaos import peptidereactor_to_h5


# Trainingsfunktion, die das Modell trainiert
def train_model():
    epochs = config["training"].get("epochs", 10)  # Standardwert 10, falls nicht gesetzt
    learning_rate = config["training"].get("learning_rate", 0.001)
    pass

# hier wird sich das Anfangsset gesucht und dann die Sampling Methode aufgerufen
log_time("sample_data")
def sample_data():
    sampling_method=config["sampling"]["method"]
    if sampling_method is None:
        raise ValueError("Sampling Methode ist nicht in der Konfigurationsdatei angegeben.")
    else:
        printv(f"Verwende Sampling Methode: {sampling_method}")
        sampler = get_samplers(sampling_method)
        for name, sampler_class in sampler:  # Falls "all" ausgewählt wurde
            printv(f"Starte Sampling mit Strategie: {name}")
            sampler_instance = sampler_class()
            sampler_instance.sample([])  # Beispielaufruf mit leerer Liste

        
       

# Adapter der Funktion aus data_to_fcgr.R ausruft und die Bilder mit dessen Hilfe generiert
def convert_to_fcgr():
    resolution = config["preprocessing"].get("fcgr_resolution", 32)  # Standardwert 32, falls nicht gesetzt
    printv(f"Konvertiere Daten zu FCGR mit Auflösung: {resolution}x{resolution}")
    peptidereactor_to_h5()
    
        
          
# endregion        

@log_time("main") # Laufzeit der main funktion wird geloggt
def main(): 
    if(config["preprocessing"]["preprocess"]== True):
        printv("Starte Preprocessing Prozess...")
        convert_to_fcgr()
    #training_config = config.get("training", {})
    if(config["sampling"]["sample"]== True):
        printv("Starte Sampling Prozess...")
        sample_data()
    
    # Wenn der Trainingsmodus in der config aktiviert ist, wird das Training gestartet
    if(config["training"]["train"]== True):
        train_model()
    printv("Programm erfolgreich beendet.")

# Aufrufen der Main-Funktion, wenn das Skript direkt ausgeführt wird ( verhindert, dass die main-Funktion beim Importieren des Moduls ausgeführt wird oder bei mulithreading-Prozessen doppelt aufgerufen wird)
if __name__ == "__main__":
    main()