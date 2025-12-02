import time
import logging
from functools import wraps

from .config_loader import get_config

# Mapping von String-Loglevel zu logging-Level
levels = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
}

logger = logging.getLogger(__name__)  # Modul-Logger
_logging_initialized = False          # Flag, ob basicConfig schon gesetzt wurde


def _ensure_logging_configured():
    """Sorgt dafür, dass logging.basicConfig genau einmal sinnvoll gesetzt wird."""
    global _logging_initialized

    if _logging_initialized:
        return

    # Versuche, Config zu laden – falls noch nicht geladen, nimm Standardwerte
    try:
        cfg = get_config()
        verbosity = cfg.get("logging", {}).get("verbosity", "debug").lower()
        conf_val = levels.get(verbosity, logging.DEBUG)
    except RuntimeError:
        # Config noch nicht geladen → Default Debug
        conf_val = logging.DEBUG

    logging.basicConfig(
        level=conf_val,
        format="%(asctime)s [%(levelname)s] %(filename)s:%(lineno)d %(funcName)s: %(message)s",
        handlers=[
            logging.FileHandler("app.log"),
            logging.StreamHandler(),
        ],
    )
    _logging_initialized = True


# ------------------------------------------------------------
# Dekorator: Laufzeit messen
# ------------------------------------------------------------

def log_time(stage_name: str):
    """Dekorator, um die Laufzeit einer Funktion zu messen und zu loggen."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            _ensure_logging_configured()
            logger.info(f"[{stage_name}] Starting.")
            start = time.perf_counter()
            result = func(*args, **kwargs)
            end = time.perf_counter()
            elapsed = end - start
            logger.info(f"[{stage_name}] Done. Took {elapsed:.4f} seconds.", stacklevel=2)
            return result
        return wrapper
    return decorator


# ------------------------------------------------------------
# Verbose-Print / Logging-Helfer
# ------------------------------------------------------------

def printv(message: str, level: str = "debug", **kwargs):
    """
    Loggt eine Nachricht entsprechend des in der Config gesetzten Loglevels.
    Fällt auf DEBUG zurück, wenn noch keine Config geladen ist.
    """
    _ensure_logging_configured()

    log_level = levels.get(level.lower(), logging.DEBUG)

    # Versuche, die aktuelle Verbosity aus der Config zu lesen
    try:
        cfg = get_config()
        conf_val = levels.get(
            cfg.get("logging", {}).get("verbosity", "debug").lower(),
            logging.DEBUG,
        )
    except RuntimeError:
        # Config noch nicht geladen → Debug als Default
        conf_val = logging.DEBUG

    # Nur loggen, wenn Nachricht-Level >= konfigurierter Level
    if log_level >= conf_val:
        logger.log(log_level, message, stacklevel=2, **kwargs)


# ------------------------------------------------------------
# Fortschrittsanzeige
# ------------------------------------------------------------

def progress_bar(current: int, total: int, bar_length: int = 20):
    fraction = current / total if total > 0 else 0.0

    arrow = int(fraction * bar_length - 1) * '-' + '>' if total > 0 else '>'
    padding = int(bar_length - len(arrow)) * ' '

    ending = '\n' if current == total else '\r'

    printv(f'Progress: [{arrow}{padding}] {int(fraction*100)}%', end=ending)
