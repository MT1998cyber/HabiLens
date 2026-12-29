"""Maps pipeline_config.py onto the module-level variables of every script.

Each script calls   apply_config("<section>", globals())   right after its own defaults.
  * no config file found  -> nothing changes (script uses its hard-coded defaults)
  * config found          -> the section's values overwrite those variables
Per-center sections (step0/1/2) need a center, per-split sections (step5/6) a split value:
given by run_pipeline.py, or on the command line:  --center HE_First_nii  /  --split test
Another config file:  --config path\\to\\my_config.py   (or env var HE_PIPELINE_CONFIG)
"""
import argparse
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_CTX = {}
_CFG = None


_CTX_KEYS = ("center", "split", "source", "held_out")


def set_context(**kw):
    """Called by run_pipeline.py. Also exported as env vars so worker processes inherit it."""
    _CTX.clear()
    _CTX.update({k: v for k, v in kw.items() if v is not None})
    for k in _CTX_KEYS:
        if k in _CTX:
            os.environ[f"HE_CTX_{k.upper()}"] = str(_CTX[k])
        else:
            os.environ.pop(f"HE_CTX_{k.upper()}", None)


def _cli():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--config")
    p.add_argument("--center")
    p.add_argument("--split")
    p.add_argument("--source")
    p.add_argument("--held-out")
    args, _ = p.parse_known_args(sys.argv[1:])
    return args


def load_config():
    global _CFG
    if _CFG is not None:
        return _CFG or None
    args = _cli()
    path = args.config or os.environ.get("HE_PIPELINE_CONFIG") or str(HERE / "pipeline_config.py")
    if not Path(path).exists():
        _CFG = False
        return None
    spec = importlib.util.spec_from_file_location("pipeline_config_loaded", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.__file_path__ = str(Path(path).resolve())
    _CFG = mod
    return mod


# ----------------------------------------------------------------------------- paths
def run_root(c):
    return Path(c.WORK_ROOT) / c.RUN_NAME


def prediction_analysis_root(c):
    root = run_root(c) / "analysis"
    if getattr(c, "LOCO_STABILITY_SCREEN", None) is not None:
        if not getattr(c, "LOCO_HABITAT", False) or len(c.CENTERS) != 4:
            raise ValueError("The stability sensitivity analysis requires the four LOCO habitat folds.")
        root = root / "stability_sensitivity"
    return root


def center_dir(c, center, what):
    return str(run_root(c) / "centers" / center / what)


def split_dir(c, *parts):
    return str(run_root(c).joinpath(*parts))


def yaml_path(c, name):
    v = getattr(c, name)
    return str(v) if v else str(HERE / ("voxel_radiomics.yaml" if name == "VOXEL_YAML" else "regional_radiomics.yaml"))


def habitat_root(c, held_out):
    if held_out is None:
        return run_root(c)
    if held_out not in c.CENTERS:
        raise ValueError(f"Unknown held-out center: {held_out}")
    return run_root(c) / "loco" / f"held_out_{held_out}"


def habitat_splits(c, held_out):
    if held_out is not None:
        return ("train", "test")
    return getattr(c, "SPLIT_VALUES", ("train", "test"))


def regional_csvs(c, held_out=None):
    root = habitat_root(c, held_out)
    return [str(root / "regional_features" / split / "regional_features_all.csv")
            for split in habitat_splits(c, held_out)]


def _need(ctx, key, section, choices):
    v = ctx.get(key)
    if v is None:
        raise SystemExit(f"[config] {section} runs once per {key}: pass --{key} <{'|'.join(map(str, choices))}> "
                         f"or use run_pipeline.py")
    if v not in choices:
        raise SystemExit(f"[config] unknown {key} {v!r}; configured: {list(choices)}")
    return v


# ----------------------------------------------------------------------------- sections
def build_section(c, section, ctx):
    if section == "utils":
        return {"RIM_THICKNESS_MM": c.RIM_THICKNESS_MM, "EXPECTED_SPACING_MM": c.EXPECTED_SPACING_MM,
                "VOXEL_FEATURE_SET": c.VOXEL_FEATURE_SET, "PCA_VARIANCE": c.PCA_VARIANCE,
                "MAX_TRAIN_VOXELS_PER_PATIENT": c.MAX_TRAIN_VOXELS_PER_PATIENT}
    if section in ("step0", "step1", "step2"):
        ctr = _need(ctx, "center", section, c.CENTERS)
        part = center_dir(c, ctr, "partition")
        if section == "step0":
            return {"mask_dir": c.CENTERS[ctr]["mask"], "image_dir": c.CENTERS[ctr]["image"],
                    "PARTITION_MODE": c.PARTITION_MODE, "output_dir": part,
                    "core_dir": os.path.join(part, "core"), "rim_dir": os.path.join(part, "rim"),
                    "RIM_HU_RANGE": c.RIM_HU_RANGE, "CORE_HU_RANGE": getattr(c, "CORE_HU_RANGE", None)}
        if section == "step1":
            return {"image_dir": c.CENTERS[ctr]["image"], "mask_dir": part,
                    "output_dir": center_dir(c, ctr, "feature_maps"), "params_file": yaml_path(c, "VOXEL_YAML"),
                    "MAX_CORE_NAN_FRACTION": c.MAX_CORE_NAN_FRACTION, "MAX_RIM_NAN_FRACTION": c.MAX_RIM_NAN_FRACTION,
                    "N_WORKERS": c.N_WORKERS, "SKIP_EXISTING": c.SKIP_EXISTING}
        return {"CENTER_NAME": ctr, "mask_dir": part, "feature_root": center_dir(c, ctr, "feature_maps"),
                "output_dir": center_dir(c, ctr, "voxel_tables")}
    if section in ("sort", "step3", "step4", "step5", "step6", "inspect"):
        return habitat_section(c, section, ctx)
    if section == "step7":
        return {"image_dirs": {k: v["image"] for k, v in c.CENTERS.items()},
                "mask_dirs": {k: v["mask"] for k, v in c.CENTERS.items()},
                "output_dir": split_dir(c, "whole_roi_features"),
                "params_file": Path(yaml_path(c, "REGIONAL_YAML")), "WRITE_EXCEL": c.WRITE_EXCEL}
    common = {"CLINICAL_CSV": c.CLINICAL_CSV, "ID_COL": c.ID_COL,
              "SPLIT_COL": getattr(c, "SPLIT_COL", "group"),
              "TRAIN_VALUES": list(getattr(c, "TRAIN_VALUES", ("train",))), "LABEL_COL": c.LABEL_COL}
    if section == "step8":
        return {**common, "REGIONAL_FEATURE_CSVS": regional_csvs(c),
                "OUT_DIR": split_dir(c, "habitat_selected"), **c.SELECTION}
    if section == "ecosnet_data":       # clinical-table settings shared by e2 / e3
        return {**common, "HABITAT_CSV": split_dir(c, "habitat_selected", "habitat_features_selected.csv"),
                "DEEP_CSV": "", "OUT_DIR": split_dir(c, "analysis"), "AUX_COL": getattr(c, "AUX_COL", None),
                "CLINICAL_FEATURES": list(c.CLINICAL_FEATURES), "LOG_FEATURES": list(c.LOG_FEATURES)}
    if section == "e2":
        return {**c.E2, "REGIONAL_FEATURE_CSVS": regional_csvs(c),
                "OUT": Path(split_dir(c, "analysis", "e2_diagnostics"))}
    if section == "e3":
        return {**c.E3, "SIGNS": list(c.SIGNS), "OUT": prediction_analysis_root(c) / "e3_final"}
    if section == "e4":
        return {**getattr(c, "E4", {}), "OUT": prediction_analysis_root(c) / "e4_shap_ml"}
    raise KeyError(f"unknown config section {section!r}")


def habitat_section(c, section, ctx):
    held_out = ctx.get("held_out")
    root = habitat_root(c, held_out)
    fit_dir = str(root / "splits" / ("train" if held_out is not None else "_fit"))
    n_clusters = getattr(c, "LOCO_N_CLUSTERS", {}).get(held_out, c.N_CLUSTERS)
    model_path = str(root / "models" / f"joint_kmeans_k{n_clusters}.pkl")
    if section == "sort":
        options = {"CLINICAL_CSV": c.CLINICAL_CSV, "ID_COL": c.ID_COL,
                   "VOXEL_TABLE_DIRS": [center_dir(c, k, "voxel_tables") for k in c.CENTERS],
                   "OUT_ROOT": str(root / "splits"), "HELD_OUT_CENTER": held_out,
                   "EXPECTED_CENTERS": tuple(c.CENTERS)}
        if held_out is None:
            options.update(SPLIT_COL=getattr(c, "SPLIT_COL", "group"),
                           FIT_VALUES=list(getattr(c, "TRAIN_VALUES", ("train",))), FIT_DIR=fit_dir)
        return options
    if section == "step3":
        return {"data_dir": fit_dir, "output_dir": str(root / "models"),
                "K_RANGE": list(c.K_RANGE), "SHOW_PLOTS": False}
    if section == "step4":
        return {"train_dir": fit_dir, "model_dir": str(root / "models"), "N_CLUSTERS": n_clusters}
    if section == "inspect":
        return {"model_path": model_path, "REGIONAL_FEATURE_CSVS": regional_csvs(c, held_out)}
    split = _need(ctx, "split", section, habitat_splits(c, held_out))
    if section == "step5":
        return {"input_dir": str(root / "splits" / split), "model_path": model_path,
                "output_dir": str(root / "habitat_maps" / split)}
    return {"image_dirs": {k: v["image"] for k, v in c.CENTERS.items()},
            "habitat_dir": str(root / "habitat_maps" / split),
            "output_dir": str(root / "regional_features" / split),
            "params_file": yaml_path(c, "REGIONAL_YAML"), "WRITE_EXCEL": c.WRITE_EXCEL,
            "EXPECTED_N_CLUSTERS": n_clusters}


def apply_config(section, g):
    """Overwrite module globals g with the configured values of `section`."""
    c = load_config()
    if c is None:
        return
    args = _cli()
    ctx = {k: os.environ.get(f"HE_CTX_{k.upper()}") for k in _CTX_KEYS}       # inherited (workers)
    ctx.update({k: v for k, v in vars(args).items() if k in _CTX_KEYS and v})  # command line
    ctx.update(_CTX)                                                          # run_pipeline.py
    values = build_section(c, section, ctx)
    unknown = [k for k in values if k not in g]
    if unknown:
        print(f"[config] note: {section} sets new names {unknown}")
    g.update(values)


def check_inputs(*, loco_habitat_only=False, center_split=False):
    """Light sanity check of the configured inputs (used by run_pipeline.py)."""
    c = load_config()
    if c is None:
        raise SystemExit("pipeline_config.py not found")
    problems = []
    for k, v in c.CENTERS.items():
        for kind in ("image", "mask"):
            if not Path(v[kind]).is_dir():
                problems.append(f"{k} {kind} folder not found: {v[kind]}")
    if not Path(c.CLINICAL_CSV).is_file():
        problems.append(f"clinical csv not found: {c.CLINICAL_CSV}")
    required = [c.ID_COL]
    if not loco_habitat_only:
        if not center_split:
            if not set(getattr(c, "TRAIN_VALUES", ("train",))) <= set(habitat_splits(c, None)):
                problems.append("TRAIN_VALUES must be a subset of SPLIT_VALUES")
            required.append(getattr(c, "SPLIT_COL", "group"))
        missing_signs = [s for s in c.SIGNS if s not in c.CLINICAL_FEATURES]
        if missing_signs:
            problems.append(f"SIGNS not in CLINICAL_FEATURES: {missing_signs}")
        required.extend([c.LABEL_COL] + list(c.CLINICAL_FEATURES))
    if Path(c.CLINICAL_CSV).is_file():
        import pandas as pd
        cols = set(pd.read_csv(c.CLINICAL_CSV, nrows=1, encoding="utf-8-sig").columns)
        miss = [x for x in required if x not in cols]
        if miss:
            problems.append(f"columns missing in clinical csv: {miss}")
    for y in ("VOXEL_YAML", "REGIONAL_YAML"):
        p = Path(yaml_path(c, y))
        if not p.is_file():
            problems.append(f"{y} not found: {p}")
        elif any(b > 127 for b in p.read_bytes()):
            problems.append(f"{p.name} contains non-ASCII characters (PyRadiomics reads it as GBK on Chinese Windows)")
    return c, problems
