import time
import logging
import inspect
from functools import wraps
from .config_loader import get_config

# Lese Konfigurations-Level
levels = {"debug": logging.DEBUG, "info": logging.INFO, "warning": logging.WARNING, "error": logging.ERROR}
config = get_config()  # globale Variable für die Konfiguration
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
            logger.info(f"[{stage_name}] Done. Took {elapsed:.4f} seconds.",stacklevel=2)
            return result
        return wrapper
    return decorator



def printv(message: str, level="debug", **kwargs):

    log_level = levels.get(level.lower(), logging.DEBUG)

    if config is not None:
        
        conf_val = levels.get(config["logging"]["verbosity"].lower(), logging.DEBUG)
        logging.basicConfig( 
            level=conf_val,  # zeigt alle Info-Logs und darüber an
            format="%(asctime)s [%(levelname)s] %(filename)s:%(lineno)d %(funcName)s: %(message)s",
            handlers=[
                logging.FileHandler("app.log"),  # schreibt in Datei
                logging.StreamHandler()          # zusätzlich auf die Konsole
            ]
        )
        logger = logging.getLogger(__name__) # Genutzt um automatisch Logs zu erzeugen 

    # Nur loggen, wenn Nachricht-Level >= konfigurierter Level
    if log_level >= conf_val:
        logger.log(log_level, message,stacklevel=2, **kwargs)
        
        
# Hilfsfunktion für Fortschrittsanzeige
def progress_bar(current, total, bar_length=20):
    fraction = current / total

    arrow = int(fraction * bar_length - 1) * '-' + '>'
    padding = int(bar_length - len(arrow)) * ' '

    ending = '\n' if current == total else '\r'

    printv(f'Progress: [{arrow}{padding}] {int(fraction*100)}%', end=ending)

