# main.py
# - AMP: samplers read input H5 from data/amp/<runtime.h5_name>
# - Peptidereactor: samplers read input H5s from data/peptidereactor/<problem>/<problem>.h5
# - All sampler outputs go to outputs/<dataset>/<out_subdir>/...
#
# CHANGE in this version:
#   - When dataset == "amp", we DO NOT create/use an AMP best_params.json for averaging.
#     Instead we point best_params_store to the PEPTIDEREACTOR best_params.json so the
#     sampler code can compute "one average per sampler" from those runs.
#   - AMP sampling defaults to ONE run only (hide_levels=[0.0]) unless your yaml explicitly sets unlabeled_qns.

from pathlib import Path
from typing import Any, Dict, List

from helpers.config_loader import load_config, get_config
from helpers.helpers import log_time, printv, progress_bar

from preprocessing.generate_h5 import peptidereactor_to_h5, amp_to_h5
from preprocessing.generate_enc import peptidereactor_to_enc_all

from sampling.sampling import SAMPLERS, run_sampler_over_hide_levels


# -----------------------------
# config bootstrap
# -----------------------------
config_file_path = "sample_config.yaml"
load_config(config_file_path)
config = get_config()


def train_model():
    epochs = config.get("training", {}).get("epochs", 10)
    learning_rate = config.get("training", {}).get("learning_rate", 0.001)
    _ = (epochs, learning_rate)
    pass


# -----------------------------
# helpers
# -----------------------------
def method_to_names(methods: Any) -> List[str]:
    """
    Backward compatible:
      - "none" / "" -> []
      - "all" -> all samplers
      - "decoy,spy" -> list
      - ["decoy","spy"] -> list
    """
    if methods is None:
        return []
    if isinstance(methods, list):
        return [str(m).strip().lower() for m in methods if str(m).strip()]
    s = str(methods).strip().lower()
    if not s or s == "none":
        return []
    if s == "all":
        return list(SAMPLERS.keys())
    return [m.strip() for m in s.split(",") if m.strip()]


def enc_to_list(enc: Any) -> List[str]:
    """
    Backward compatible:
      - encodings: ["fcgr_raw","fcgr_norm",...]
      - encoding: "fcgr_raw" or "fcgr_raw,fcgr_norm"
      - legacy: "fcgr" -> treat as ["fcgr_raw"]
    """
    if enc is None:
        return ["fcgr_raw"]

    if isinstance(enc, list):
        out = [str(e).strip() for e in enc if str(e).strip()]
        return out if out else ["fcgr_raw"]

    s = str(enc).strip()
    if not s:
        return ["fcgr_raw"]

    parts = [p.strip() for p in s.split(",") if p.strip()]
    if len(parts) > 1:
        return parts

    if parts[0].lower() == "fcgr":
        return ["fcgr_raw"]
    return [parts[0]]


def find_problem_h5_files(in_root: Path) -> List[Path]:
    """
    Peptidereactor inputs live here:
      data/peptidereactor/<problem>/<problem>.h5

    We:
      - search for *.h5 under in_root
      - prefer <folder>/<folder>.h5
      - skip sampling outputs if someone accidentally stored them under data/
    """
    if not in_root.exists():
        return []

    h5_files: List[Path] = []
    for p in in_root.rglob("*.h5"):
        if p.name.startswith("sampling_"):
            continue
        h5_files.append(p)

    preferred: List[Path] = []
    others: List[Path] = []
    for p in h5_files:
        if p.parent.name and p.name == f"{p.parent.name}.h5":
            preferred.append(p)
        else:
            others.append(p)

    preferred.sort()
    others.sort()
    return preferred + others


def get_dataset_name(cfg: Dict[str, Any]) -> str:
    return (cfg.get("dataset") or cfg.get("preprocessing", {}).get("source") or "peptidereactor").strip().lower()


def get_dataset_paths(cfg: Dict[str, Any], dataset: str) -> Dict[str, Any]:
    paths_cfg = cfg.get("paths", {}) or {}
    return paths_cfg.get(dataset, {}) or {}


def resolve_best_params_store_for_sampling(cfg: Dict[str, Any], dataset: str, out_subdir: str) -> Path:
    """
    CHANGE:
      - If dataset == "amp": use PEPTIDEREACTOR best_params.json (so "average per sampler"
        is computed from peptidereactor tuning runs).
      - Else: use this dataset's own best_params.json.
    """
    paths_cfg = cfg.get("paths", {}) or {}

    def _out_root_for(ds: str) -> Path:
        ds_paths = get_dataset_paths(cfg, ds)
        return Path(ds_paths.get("out", paths_cfg.get("out_dir", "./outputs")))

    if dataset == "amp":
        pr_out_root = _out_root_for("peptidereactor")
        return pr_out_root / out_subdir / "best_params.json"

    ds_out_root = _out_root_for(dataset)
    return ds_out_root / out_subdir / "best_params.json"


# -----------------------------
# sampling
# -----------------------------
@log_time("sampling")
def sample_data():
    sampling_cfg: Dict[str, Any] = config.get("sampling", {}) or {}

    dataset = get_dataset_name(config)
    ds_paths = get_dataset_paths(config, dataset)
    paths_cfg = config.get("paths", {}) or {}

    # INPUT ROOT
    in_root = Path(ds_paths.get("data", paths_cfg.get("data_dir", "./data")))
    if not in_root.exists():
        raise FileNotFoundError(f"Input root does not exist: {in_root}")

    # OUTPUT ROOT (sampler outputs)
    dataset_out_root = Path(ds_paths.get("out", paths_cfg.get("out_dir", "./outputs")))
    dataset_out_root.mkdir(parents=True, exist_ok=True)

    out_subdir = str(sampling_cfg.get("out_subdir", "sampling")).strip() or "sampling"

    # encodings
    encodings = enc_to_list(sampling_cfg.get("encodings", sampling_cfg.get("encoding", "fcgr_raw")))

    # qn levels
    # CHANGE: AMP defaults to ONE run only unless YAML explicitly provides unlabeled_qns.
    hide_levels = sampling_cfg.get("unlabeled_qns", None)
    if hide_levels is None:
        if dataset == "amp":
            hide_levels = [0.0]  # single run for AMP
        else:
            hide_levels = [sampling_cfg.get("unlabeled_qn", 0.0)]
    hide_levels = [float(h) for h in hide_levels]

    # methods
    methods = method_to_names(sampling_cfg.get("methods", None))
    if not methods:
        methods = method_to_names(sampling_cfg.get("method", "none"))

    # which ones to optimize
    opt_methods = method_to_names(sampling_cfg.get("opt_methods", None))
    if not opt_methods:
        opt_methods = method_to_names(sampling_cfg.get("opt_method", "none"))
    opt_set = set(opt_methods)

    if not methods:
        printv("Sampling disabled (no methods selected).", "warning")
        return

    # discover input H5(s)
    if dataset == "amp":
        h5_name = config.get("runtime", {}).get("h5_name", "fcgr_kaos.h5")
        h5_in = in_root / h5_name
        if not h5_in.exists():
            raise FileNotFoundError(f"AMP input H5 not found: {h5_in}")
        h5_files = [h5_in]
    else:
        h5_files = find_problem_h5_files(in_root)

    if not h5_files:
        printv(f"No input HDF5 files found under {in_root}.", "warning")
        return

    printv(f"Dataset:     {dataset}", "info")
    printv(f"Input root:  {in_root}", "info")
    printv(f"Output root: {dataset_out_root}", "info")
    printv(f"Found {len(h5_files)} input H5 file(s).", "info")
    printv(f"Encodings: {', '.join(encodings)}", "info")
    printv(f"Methods: {', '.join(methods)}", "info")
    if opt_set:
        printv(f"Optimized methods: {', '.join(sorted(opt_set))}", "info")
    else:
        printv("Optimized methods: none", "info")

    # per-method params from config
    per_method_params: Dict[str, Dict[str, Any]] = {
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

    # output/speed knobs
    store_X = bool(sampling_cfg.get("store_X", False))
    compress_X = bool(sampling_cfg.get("compress_X", True))
    compression = str(sampling_cfg.get("compression", "gzip"))
    compression_opts = int(sampling_cfg.get("compression_opts", 4))
    optuna_trials = int(sampling_cfg.get("optuna_trials", 60))
    optuna_jobs = int(sampling_cfg.get("optuna_jobs", 4))

    # CHANGE: best-params store path
    # - For AMP -> peptidereactor best_params.json
    # - For peptidereactor -> peptidereactor best_params.json
    params_store = resolve_best_params_store_for_sampling(config, dataset, out_subdir)
    printv(f"Best-params store (for averaging/reuse): {params_store}", "info")

    total_runs = len(h5_files) * len(methods)
    run_i = 0

    for h5_in in h5_files:
        # problem name + output directory
        if dataset == "amp":
            problem_name = "amp"
        else:
            try:
                rel = h5_in.relative_to(in_root)
                problem_name = rel.parts[0] if len(rel.parts) > 0 else h5_in.stem
            except Exception:
                problem_name = h5_in.parent.name or h5_in.stem

        out_dir = dataset_out_root / out_subdir / problem_name
        out_dir.mkdir(parents=True, exist_ok=True)

        for name in methods:
            if name not in SAMPLERS:
                raise ValueError(f"Unknown sampling strategy: {name}")

            run_i += 1
            progress_bar(run_i - 1, max(total_runs - 1, 0))

            # CHANGE: for AMP you typically DO NOT optimize (no ground truth for corruption sweep use-case).
            optimize_flag = bool(name in opt_set) and (dataset != "amp")

            # ONE OUTPUT FILE PER (problem, method)
            h5_out = out_dir / f"sampling_{name}.h5"
            done_marker = out_dir / f"sampling_{name}.DONE"

            if done_marker.exists():
                printv(f"[resume-skip] {problem_name} / {name} already done (.DONE exists)", "info")
                continue

            params = dict(per_method_params.get(name, {}))
            params.setdefault("seed", int(sampling_cfg.get("seed", 123)))
            params.setdefault("unlabeled_pos_hidden", float(hide_levels[0] if hide_levels else 0.0))

            sampler_ctor = (lambda p=params, n=name: SAMPLERS[n](**p))

            printv(
                f"[{problem_name}] -> {name}  optimize={optimize_flag}  hide_levels={hide_levels}  encodings={encodings}  out={h5_out}",
                "info",
            )

            run_sampler_over_hide_levels(
                sampler_ctor=sampler_ctor,
                h5_in=h5_in,
                h5_out=h5_out,
                hide_levels=hide_levels,
                optimize=optimize_flag,
                encoding=encodings,  # list supported
                best_params_store=params_store,  # <--- key change for AMP
                reuse_best_params=True,
                store_X=store_X,
                compress_X=compress_X,
                compression=compression,
                compression_opts=compression_opts,
                optuna_n_trials_max=optuna_trials,
                optuna_n_jobs=optuna_jobs,
            )

            done_marker.write_text("ok\n")

    printv("Sampling complete.", "info")


# -----------------------------
# preprocessing
# -----------------------------
def convert_to_fcgr():
    dataset = get_dataset_name(config)

    # AMP: build a single H5
    if dataset == "amp":
        printv("Building AMP H5...", "info")
        amp_to_h5()
        return

    # peptidereactor: build per-problem H5s with multi-res datasets
    res_list = config.get("preprocessing", {}).get("fcgr_resolutions", None)
    if not res_list:
        res_list = [config.get("preprocessing", {}).get("fcgr_resolution", 32)]
    res_list = [int(r) for r in res_list]

    printv(f"Converting data to FCGR for resolutions: {res_list}", "info")
    peptidereactor_to_h5()


@log_time("main")
def main():
    dataset = get_dataset_name(config)

    if config.get("preprocessing", {}).get("preprocess", False):
        printv("Starting preprocessing...", "info")
        enc = config.get("preprocessing", {}).get("embedding", "fcgr")

        # Only peptidereactor has the extra OHE/KMER builder in your codebase
        if dataset == "peptidereactor":
            if "kmer" in str(enc) or str(enc) == "ohe" or str(enc) == "all":
                peptidereactor_to_enc_all()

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