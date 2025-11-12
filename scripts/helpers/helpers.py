import time
import logging
from functools import wraps
from .config_loader import ConfigLoader

logger = logging.getLogger(__name__) # Genutzt um automatisch Logs zu erzeugen 

# Um diesen Logger zu nutzen einfach for eine Methode oder Funktion den Dekorator @log_time("Name der im Log stehen soll") verwenden
def log_time(stage_name: str): # Dekorator um die Laufzeit einer Funktion zu messen und zu loggen
    def decorator(func):
        @wraps(func) 
        def wrapper(*args, **kwargs):
            
            logger.info(f"[{stage_name}] Starting.")
            start = time.perf_counter()
            result = func(*args, **kwargs)
            end = time.perf_counter()
            elapsed = end - start
            logger.info(f"[{stage_name}] Done. Took {elapsed:.4f} seconds.")
            return result
        return wrapper
    return decorator




# Methode, um Print Nachrichten je nach verbosity Level auszugeben
def printv(message: str, level="debug", **kwargs):
    # Hierarchie: debug < info < warning < error
    levels = {"debug": 10, "info": 20, "warning": 30, "error": 40}

    # Sicher aus der config lesen (falls noch nicht gesetzt oder fehlerhaft)
    config = ConfigLoader()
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

