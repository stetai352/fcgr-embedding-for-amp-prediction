# config_loader.py
import yaml
import threading
import os 
class ConfigLoader:
    _instance = None
    _lock = threading.Lock()  # Optional, falls Multi-Threading

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._loaded = False
        return cls._instance

    def load(self, path):
        if not self._loaded:
            if(not os.path.exists(path)):
                print(f"Fehler: Die Konfigurationsdatei '{path}' wurde nicht gefunden. Bitte die README.md durchlesen um eine solche Datei zu erstellen oder den Dateipfad überprüfen.")
                return
            else:
                #print(f"Die Konfigurationsdatei '{path}' wird gelesen.")
                with open(path, "r") as f:
                    self.config = yaml.safe_load(f)
                self._loaded = True
            
        # Checken, ob die config Datei existiert
    

    def get(self, key, default=None):
        if not self._loaded:
            raise RuntimeError("Config not loaded yet!")
        return self.config.get(key, default)
