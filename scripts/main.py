# main.py
from pathlib import Path

from helpers.config_loader import load_config, get_config
from helpers.helpers import log_time, printv, progress_bar

from preprocessing.generate_h5 import peptidereactor_to_h5
from preprocessing.generate_enc import peptidereactor_to_enc_all

from sampling.sampling import SAMPLERS, run_sampler_over_qn_levels


config_file_path = "sample_config.yaml"
load_config(config_file_path)
config = get_config()


def train_model():
    epochs = config.get("training", {}).get("epochs", 10)
    learning_rate = config.get("training", {}).get("learning_rate", 0.001)
    _ = (epochs, learning_rate)
    pass


def method_to_names(methods: str) -> list[str]:
    methods = (methods or "").strip().lower()
    if not methods or methods == "none":
        return []
    if methods == "all":
        return list(SAMPLERS.keys())
    return [m.strip() for m in methods.split(",") if m.strip()]


@log_time("sampling")
def sample_data():
    sampling_cfg = config.get("sampling", {}) or {}

    sampling_method = (sampling_cfg.get("method") or "").strip()
    optimization_method = (sampling_cfg.get("opt_method") or "").strip()
    samp_encoding = sampling_cfg.get("encoding", "fcgr")

    dataset = (config.get("dataset") or config.get("preprocessing", {}).get("source") or "peptidereactor").strip()
    paths_cfg = config.get("paths", {}) or {}
    ds_paths = paths_cfg.get(dataset, {}) or {}

    dataset_out_root = Path(ds_paths.get("out", paths_cfg.get("out_dir", "./outputs")))
    in_root = Path(ds_paths.get("data", paths_cfg.get("data_dir", "./data")))
    out_root = dataset_out_root / "sampling"
    out_root.mkdir(parents=True, exist_ok=True)

    if not in_root.exists():
        raise FileNotFoundError(f"Input path does not exist: {in_root}")

    h5_files = sorted(in_root.rglob("*.h5"))
    if not h5_files:
        printv(f"No HDF5 files found under {in_root}.", "warning")
        return

    # ---- qn levels (pos-hidden levels) ----
    qn_levels = sampling_cfg.get("unlabeled_qns", None)
    if qn_levels is None:
        qn_levels = [sampling_cfg.get("unlabeled_qn", 0.0)]
    qn_levels = [float(h) for h in qn_levels]

    run_non_opt = bool(sampling_method and sampling_method.lower() not in ("none", ""))
    run_opt = bool(optimization_method and optimization_method.lower() not in ("none", ""))

    nonopt_names = method_to_names(sampling_method) if run_non_opt else []
    opt_names = method_to_names(optimization_method) if run_opt else []

    if not nonopt_names and not opt_names:
        printv("Sampling disabled (method=none and opt_method=none).", "warning")
        return

    printv(f"Sampling encoding: {samp_encoding}", "info")
    if nonopt_names:
        printv(f"Non-optimized samplers: {', '.join(nonopt_names)}", "info")
    if opt_names:
        printv(f"Optimized samplers: {', '.join(opt_names)}", "info")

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

    params_store = out_root / "best_params.json"

    # output+speed knobs
    store_X = bool(sampling_cfg.get("store_X", False))
    compress_X = bool(sampling_cfg.get("compress_X", True))
    compression = str(sampling_cfg.get("compression", "gzip"))
    compression_opts = int(sampling_cfg.get("compression_opts", 4))
    optuna_trials = int(sampling_cfg.get("optuna_trials", 60))
    optuna_jobs = int(sampling_cfg.get("optuna_jobs", 4))

    total_opt = len(h5_files) * len(opt_names) if opt_names else 0
    opt_i = 0

    for h5_in in h5_files:
        rel_path = h5_in.relative_to(in_root)
        out_dir = out_root / rel_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = rel_path.stem

        # -------------------------
        # RESUME: skip completed problems
        # -------------------------
        done_marker = out_dir / f"{stem}.DONE"
        # if done_marker.exists():
        #     printv(f"[resume-skip] problem {stem} already completed (.DONE exists)", "info")
        #     continue

        # NON-OPT
        for name in nonopt_names:
            if name not in SAMPLERS:
                raise ValueError(f"Unknown sampling strategy: {name}")

            params = dict(per_method_params.get(name, {}))
            params.setdefault("seed", int(sampling_cfg.get("seed", 123)))
            params.setdefault("unlabeled_qn", float(sampling_cfg.get("unlabeled_qn", 0.0)))

            sampler_ctor = lambda p=params, n=name: SAMPLERS[n](**p)

            suffix = "ALLPH_ALLRES"
            if not store_X:
                suffix += "_IDXONLY"
            h5_out = out_dir / f"{stem}_{samp_encoding}_{name}_{suffix}.h5"
            printv(f"[NON-OPT] {name} -> {h5_out}", "info")

            run_sampler_over_qn_levels(
                sampler_ctor=sampler_ctor,
                h5_in=h5_in,
                h5_out=h5_out,
                qn_levels=qn_levels,
                optimize=False,
                encoding=samp_encoding,
                best_params_store=params_store,
                reuse_best_params=True,
                store_X=store_X,
                compress_X=compress_X,
                compression=compression,
                compression_opts=compression_opts,
                optuna_n_trials_max=optuna_trials,
                optuna_n_jobs=optuna_jobs,
            )

        # OPT
        for name in opt_names:
            if name not in SAMPLERS:
                raise ValueError(f"Unknown sampling strategy: {name}")

            params = dict(per_method_params.get(name, {}))
            params.setdefault("seed", int(sampling_cfg.get("seed", 123)))
            params.setdefault("unlabeled_qn", float(sampling_cfg.get("unlabeled_qn", 0.0)))

            sampler_ctor = lambda p=params, n=name: SAMPLERS[n](**p)

            suffix = "OPT_ALLPH_ALLRES"
            if not store_X:
                suffix += "_IDXONLY"
            h5_out = out_dir / f"{stem}_{samp_encoding}_{name}_{suffix}.h5"

            progress_bar(opt_i, max(total_opt - 1, 0) if total_opt > 0 else 0)
            printv(f"[OPT] {name} -> {h5_out}", "info")

            run_sampler_over_qn_levels(
                sampler_ctor=sampler_ctor,
                h5_in=h5_in,
                h5_out=h5_out,
                qn_levels=qn_levels,
                optimize=True,
                encoding=samp_encoding,
                best_params_store=params_store,
                reuse_best_params=True,
                store_X=store_X,
                compress_X=compress_X,
                compression=compression,
                compression_opts=compression_opts,
                optuna_n_trials_max=optuna_trials,
                optuna_n_jobs=optuna_jobs,
            )
            opt_i += 1

        # mark done only if EVERYTHING for this stem completed
        done_marker.write_text("ok\n")


def convert_to_fcgr():
    res_list = config.get("preprocessing", {}).get("fcgr_resolutions", None)
    if not res_list:
        res_list = [config.get("preprocessing", {}).get("fcgr_resolution", 32)]
    res_list = [int(r) for r in res_list]

    printv(f"Converting data to FCGR for resolutions: {res_list}", "info")
    peptidereactor_to_h5()


@log_time("main")
def main():
    if config.get("preprocessing", {}).get("preprocess", False):
        printv("Starting preprocessing...", "info")
        enc = config.get("preprocessing", {}).get("embedding", "fcgr")
        if "kmer" in enc or enc == "ohe":
            peptidereactor_to_enc_all()
        if enc == "all":
            convert_to_fcgr()
        else:
            convert_to_fcgr()

    if config.get("sampling", {}).get("sample", False):
        printv("Starting sampling...", "info")
        sample_data()

    if config.get("training", {}).get("train", False):
        printv("Starting training...", "info")
        train_model()

    printv("Program finished successfully.", "info")


if __name__ == "__main__":
    main()
