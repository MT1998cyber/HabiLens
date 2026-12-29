"""Numerical inference for the frozen habiLens demonstration model."""
import json
import math
import struct
from pathlib import Path

MODEL = "C_noSigns+H"
CENTER = "HE_Guiqian_nii"
BUNDLE_VERSION = "habitlens-research-1"
NOTICE = ("Research demonstration. The model estimates the risk of subsequent hematoma expansion after a "
          "baseline CT. The demonstration uses a fixed unlabeled GIH reference batch and has not been "
          "evaluated as a clinical workflow or for patients from an unadapted center.")

CLINICAL_LABELS = {
    "first": "Onset-to-baseline CT time (hours)",
    "sex": "Sex",
    "hemato_location": "Hematoma location",
    "stroke": "Prior stroke",
    "diabetes": "Diabetes",
    "smoking": "Smoking history",
    "SBP": "Systolic blood pressure (mmHg)",
    "DBP": "Diastolic blood pressure (mmHg)",
    "GCS_score": "Glasgow Coma Scale score",
    "IVH": "Intraventricular hemorrhage",
    "V_Baseline_Hematoma_mL": "Baseline hematoma volume (mL, ABC/2)",
}

CLINICAL_CATEGORY_LABELS = {
    "sex": {0: "Female", 1: "Male"},
    "hemato_location": {0: "Deep", 1: "Lobar"},
    "stroke": {0: "No", 1: "Yes"},
    "diabetes": {0: "No", 1: "Yes"},
    "smoking": {0: "No", 1: "Yes"},
    "IVH": {0: "No", 1: "Yes"},
}


def finite(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def load_bundle(path):
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    if (spec.get("bundle_version"), spec.get("model_name"), spec.get("held_out_center")) != (
        BUNDLE_VERSION, MODEL, CENTER
    ):
        raise ValueError("Expected the habiLens GIH C_noSigns+H research bundle.")
    return spec


def predict(spec, clinical, habitat):
    """Apply the frozen train transform and GIH reference, then the saved logistic weights."""
    observed, z, imputed = {}, {}, []
    for block, raw in (("clinical", clinical), ("habitat", habitat)):
        for name, p in spec[block].items():
            value = finite(raw.get(name))
            observed[name] = value
            if value is None:
                value = p["median"]
                imputed.append(name)
            elif p.get("log1p"):
                value = math.log1p(max(0.0, value))
            if "center_mean" in p:
                value = (value - p["center_mean"]) / p["center_sd"] * p["pooled_sd"] + p["pooled_mean"]
            value = (value - p["mean"]) / p["sd"]
            if block == "clinical":
                # FoldPreprocessor emits float32 before the two design blocks are stacked.
                value = struct.unpack("f", struct.pack("f", value))[0]
            z[name] = value

    linear = spec["logistic"]
    logit = linear["intercept"] + math.fsum(linear["coefficients"][f] * z[f] for f in spec["feature_order"])
    if not math.isfinite(logit):
        raise ValueError("Model inputs produced a non-finite score.")
    if logit >= 0:
        probability = 1 / (1 + math.exp(-logit))
    else:
        odds = math.exp(logit)
        probability = odds / (1 + odds)
    shap = {f: linear["coefficients"][f] * (z[f] - linear["background_mean"][f])
            for f in spec["feature_order"]}
    return {"probability": probability, "logit": logit, "base_value": linear["base_value"],
            "shap": shap, "z": z, "values": observed, "imputed": imputed}
