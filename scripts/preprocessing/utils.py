import yaml
import sys

def load_config(config_path):
    print(f"Lade Konfiguration von: {config_path}")
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except FileNotFoundError:
        print(f"FEHLER: Konfigurationsdatei nicht gefunden: {config_path}", file=sys.stderr)
        return None
    except yaml.YAMLError as e:
        print(f"FEHLER: Beim Parsen der YAML-Datei: {e}", file=sys.stderr)
        return None
    except Exception as e:
        print(f"FEHLER: Ein unerwarteter Fehler ist aufgetreten: {e}", file=sys.stderr)
        return None
