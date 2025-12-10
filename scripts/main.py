# main.py

from pathlib import Path

from helpers.config_loader import load_config, get_config
from helpers.helpers import log_time, printv

from sampling.sampling import get_samplers
from preprocessing.build_fcgr_h5_kaos import peptidereactor_to_h5

# ---------------------------------------------------------------------------
# Config laden
# ---------------------------------------------------------------------------

config_file_path = "sample_config.yaml"
load_config(config_file_path)
config = get_config()


# Trainingsfunktion, die das Modell trainiert
def train_model():
    epochs = config["training"].get("epochs", 10)
    learning_rate = config["training"].get("learning_rate", 0.001)
    # TODO: Trainingslogik implementieren
    pass


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def sample_data():
    sampling_cfg = config.get("sampling", {})
    sampling_method = sampling_cfg.get("method")
    if not sampling_method:
        raise ValueError("Sampling Methode ist nicht in der Konfigurationsdatei angegeben.")

    printv(f"Verwende Sampling Methode(n): {sampling_method}")
    # string, e.g. "decoy,centroid" or "none" or ""
    sampling_method_optimization = sampling_cfg.get("method_opt", "")
    printv(f"Verwende Sampling Optimierung Methode(n): {sampling_method_optimization}")

    # Eingabewurzel & Ausgabewurzel aus Config
    in_root = Path(config["preprocessing"].get("peptidereactor_path", "./data/peptidereactor/"))
    out_root = Path(sampling_cfg.get("peptidereactor_out_path", "./outputs/peptidereactor"))

    if not in_root.exists():
        raise FileNotFoundError(f"Eingabepfad existiert nicht: {in_root}")

    # Alle HDF5-Dateien rekursiv sammeln
    h5_files = sorted(in_root.rglob("*.h5"))
    if not h5_files:
        printv(f"Keine HDF5-Dateien unter {in_root} gefunden.", "warning")
        return

    # Sampler aus sampling_cfg erstellen
    samplers = get_samplers(sampling_method, sampling_cfg)  # gibt (name, sampler_instance)
    samplers_to_optimize = get_samplers(sampling_method_optimization, sampling_cfg)
    for h5_in in h5_files:
        rel_path = h5_in.relative_to(in_root)  # z.B. 'sub1/sub2/file.h5'
        rel_dir = rel_path.parent
        stem = rel_path.stem

        out_dir = out_root / rel_dir
        for name, sampler in samplers:
            printv(f"Starte Sampling mit Strategie '{name}' auf Datei: {h5_in}")
            h5_out = out_dir / f"{stem}_{name}.h5"
            sampler.run_on_file(h5_in, h5_out)
        for name, sampler in samplers_to_optimize:
            printv(f"Starte Sampling-Optimierung mit Strategie '{name}' auf Datei: {h5_in}")
            h5_out = out_dir / f"{stem}_{name}_optimized.h5"
            sampler.run_on_file(h5_in, h5_out, optimize=True)


# ---------------------------------------------------------------------------
# Preprocessing: FCGR
# ---------------------------------------------------------------------------

def convert_to_fcgr():
    resolution = config["preprocessing"].get("fcgr_resolution", 32)
    printv(f"Konvertiere Daten zu FCGR mit Auflösung: {resolution}x{resolution}")
    peptidereactor_to_h5()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@log_time("main")  # Laufzeit der main Funktion wird geloggt
def main():
    if config["preprocessing"].get("preprocess", False):
        printv("Starte Preprocessing Prozess...")
        convert_to_fcgr()

    if config["sampling"].get("sample", False):
        printv("Starte Sampling Prozess...")
        sample_data()

    if config["training"].get("train", False):
        printv("Starte Training...")
        train_model()

    printv("Programm erfolgreich beendet.")


if __name__ == "__main__":
    main()
