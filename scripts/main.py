# main.py
from pathlib import Path

from helpers.config_loader import load_config, get_config
from helpers.helpers import log_time, printv, progress_bar

from preprocessing.build_fcgr_h5_kaos import peptidereactor_to_h5
from preprocessing.generate_enc import peptidereactor_to_enc_all

# Sampler registry (from sampling.py)
from sampling.sampling import SAMPLERS


# ---------------------------------------------------------------------------
# Config laden
# ---------------------------------------------------------------------------
config_file_path = "sample_config.yaml"
load_config(config_file_path)
config = get_config()


# ---------------------------------------------------------------------------
# Trainingsfunktion (placeholder)
# ---------------------------------------------------------------------------
def train_model():
    epochs = config.get("training", {}).get("epochs", 10)
    learning_rate = config.get("training", {}).get("learning_rate", 0.001)
    # TODO: Trainingslogik implementieren
    _ = (epochs, learning_rate)
    pass


# ---------------------------------------------------------------------------
# Sampler builder
# ---------------------------------------------------------------------------
def build_samplers(methods: str, sampling_cfg: dict):
    methods = (methods or "").strip().lower()
    if not methods or methods == "none":
        return []

    if methods == "all":
        names = list(SAMPLERS.keys())
    else:
        names = [m.strip() for m in methods.split(",") if m.strip()]

    seed = int(sampling_cfg.get("seed", 123))
    qn = float(sampling_cfg.get("unlabeled_qn", 0.0)) # quantile of negatives in the unlabeled set

    # YAML → sampler params mapping
    per_method_params = {
        "random": sampling_cfg.get("paramRandom", {}) or {},
        "decoy": sampling_cfg.get("paramDecoy", {}) or {},
        "centroid": sampling_cfg.get("paramCentroid", {}) or {},
        "ocsvm": sampling_cfg.get("paramOCSVM", {}) or {},
        "iforest": sampling_cfg.get("paramIsolationForest", {}) or {},
        "nnpu": sampling_cfg.get("paramNNPU", {}) or {},
        "spy": sampling_cfg.get("paramSpy", {}) or {},
        "class_posterior": sampling_cfg.get("paramClassPosterior", {}) or {},
        "self_training": sampling_cfg.get("paramSelfTraining", {}) or {},
    }

    samplers = []
    for name in names:
        if not name or name == "none":
            continue
        if name not in SAMPLERS:
            raise ValueError(f"Unknown sampling strategy: {name}")

        params = dict(per_method_params.get(name, {}))

        # defaults applied to all samplers
        params.setdefault("seed", seed)
        params.setdefault("unlabeled_qn", qn)

        sampler = SAMPLERS[name](**params)
        samplers.append((name, sampler))

    return samplers


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
@log_time("sampling")
def sample_data():
    sampling_cfg = config.get("sampling", {}) or {}
    sampling_method = (sampling_cfg.get("method") or "").strip()
    optimization_method = (sampling_cfg.get("opt_method") or "").strip()

    if not sampling_method:
        raise ValueError("Sampling Methode ist nicht in der Konfigurationsdatei angegeben.")

    printv(f"Verwende Sampling Methode(n): {sampling_method}", "info")
    if optimization_method and optimization_method.lower() != "none":
        printv(f"Verwende Optimierungs-Methode(n): {optimization_method}", "info")

    # ---- NEW CONFIG PATH RESOLUTION ----
    dataset = (config.get("dataset") or "peptidereactor").strip()
    paths_cfg = config.get("paths", {}) or {}
    ds_paths = paths_cfg.get(dataset, {}) or {}
    samp_encoding = config['sampling'].get('encoding', "fcgr")
    in_root = Path(ds_paths.get("data", paths_cfg.get("data_dir", "./data")))
    out_root = Path(ds_paths.get("out", paths_cfg.get("out_dir", "./outputs")))

    if not in_root.exists():
        raise FileNotFoundError(f"Eingabepfad existiert nicht: {in_root}")

    h5_files = sorted(in_root.rglob("*.h5"))
    if not h5_files:
        printv(f"Keine HDF5-Dateien unter {in_root} gefunden.", "warning")
        return

    # ---- qn levels ----
    qn_levels = sampling_cfg.get("unlabeled_qns", None)
    if qn_levels is None:
        qn_levels = [sampling_cfg.get("unlabeled_qns", 0.0)]
    qn_levels = [float(h) for h in qn_levels]
    i=0
    for h5_in in h5_files:
        rel_path = h5_in.relative_to(in_root)
        out_dir = out_root / rel_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = rel_path.stem
        
        
        
        for qn in qn_levels:
            sampling_cfg_local = dict(sampling_cfg)
            sampling_cfg_local["unlabeled_qn"] = qn
            # ---- non-optimized runs ----
            for name, sampler in build_samplers(sampling_method, sampling_cfg_local):
                printv(
                    f"Starte Sampling '{name}' qn={qn:.2f} mit Encoding '{samp_encoding}' auf Datei: {h5_in}",
                    "debug",
                )
                h5_out = out_dir / f"{stem}_{config['sampling']['encoding']}_{name}_qn{int(round(qn * 100)):02d}.h5"
                sampler.run_on_file(h5_in, h5_out, optimize=False, encoding = samp_encoding) #TODO replace "encoding" with "embedding"

            # ---- optimized runs (optional) ----
            if optimization_method and optimization_method.lower() != "none":
                samplers=build_samplers(optimization_method, sampling_cfg_local)
                for name, sampler in samplers:
                    progress_bar(i, len(h5_files)*len(qn_levels)*len(samplers)-1)
                    printv(
                        f"Starte Sampling (OPTIMIZED) '{name}' qn={qn:.2f} mit Encoding {samp_encoding} auf Datei: {h5_in}",
                        "debug",
                    )
                    h5_out = out_dir / f"{stem}_{config['sampling']['encoding']}_{name}_qn{int(round(qn * 100)):02d}.h5"
                    sampler.run_on_file(h5_in, h5_out, optimize=True, encoding = samp_encoding)
                    i+=1


# ---------------------------------------------------------------------------
# Preprocessing: FCGR
# ---------------------------------------------------------------------------
def convert_to_fcgr(resolution=32):
    if resolution == None:
        resolution = config.get("preprocessing", {}).get("fcgr_resolution", 32)
    
    printv(f"Konvertiere Daten zu FCGR mit Auflösung: {resolution}x{resolution}", "info")
    peptidereactor_to_h5()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
@log_time("main")
def main():
    if config.get("preprocessing", {}).get("preprocess", False):
        printv("Starte Preprocessing Prozess...", "info")
        enc = config.get("preprocessing", {}).get("embedding", "fcgr")
        if "kmer" in enc or enc == "ohe":
            peptidereactor_to_enc_all()
        else:
            convert_to_fcgr()

    if config.get("sampling", {}).get("sample", False):
        printv("Starte Sampling Prozess...", "info")
        sample_data()

    if config.get("training", {}).get("train", False):
        printv("Starte Training...", "info")
        train_model()

    printv("Programm erfolgreich beendet.", "info")


if __name__ == "__main__":
    main()
