"""Run the HabitLens research workflow on an approved de-identified baseline NCCT."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from habitlens_model import CLINICAL_LABELS, NOTICE, load_bundle, predict
import predict_case as imaging


def segmentation_device(python):
    command = "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')"
    if python and os.path.normcase(os.path.abspath(python)) != os.path.normcase(sys.executable):
        try:
            check = subprocess.run([python, "-c", command], check=True, capture_output=True,
                                   encoding="utf-8", errors="replace", timeout=60)
        except (OSError, subprocess.SubprocessError) as exc:
            details = getattr(exc, "stderr", None) or str(exc)
            raise RuntimeError(f"Cannot start PyTorch in the configured nnU-Net environment ({python}): {details}") from exc
        return "cuda" if check.stdout.strip().endswith("cuda") else "cpu"
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def extract_values(image_path, habitat_path, features, regional):
    from radiomics import featureextractor

    # Use the actual step-6 extractor and QC on the same YAML.
    extractor = featureextractor.RadiomicsFeatureExtractor(str(regional.params_file))
    extractor.addProvenance(False)
    extracted, qc, _ = regional.extract_patient(image_path, habitat_path, extractor)
    volumes = {f.split("_", 1)[0]: v for f, v in extracted.items()
               if f.startswith("Hab") and f.endswith("_original_shape_VoxelVolume") and np.isfinite(v)}
    total = sum(volumes.values())
    # Match the LOCO regional-table definition (missing habitat counts as zero).
    values = {}
    for name in features:
        if name.startswith("FRAC_"):
            values[name] = volumes.get(name[len("FRAC_"):], 0.0) / total if total > 0 else None
        else:
            values[name] = extracted.get(name)
    if not any(v is not None and np.isfinite(v) for v in values.values()):
        raise ValueError("No selected habitat features were extracted. Review the input and segmentation.")
    return values, qc


def run(image, mask, clinical, bundle, out):
    import SimpleITK as sitk

    spec = load_bundle(bundle)
    mods = imaging.study_modules()
    geometry = mods["C"]
    imaging.log("Reading baseline CT")
    original, warnings = imaging.load_ct(image)
    grid = np.asarray(geometry.EXPECTED_SPACING_MM, float)
    ct, resampled = imaging.to_grid(original, grid, strict=False)
    if resampled:
        warnings.append(f"CT was resampled to the study grid {tuple(grid)} mm.")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="habitlens_image_") as workdir:
        work = Path(workdir)
        if mask is not None:
            supplied = sitk.ReadImage(str(mask))
            if not any(geometry.same_geometry(supplied, image) for image in (original, ct)):
                raise ValueError("The supplied mask must share the original CT or study-grid geometry.")
            segmented = imaging.align_mask(supplied, ct, original, geometry)
            segmentation = "User-supplied mask"
        else:
            folds = spec["segmentation_folds"]
            python = imaging.NNUNET_PYTHON
            device = segmentation_device(python)
            segmented = imaging.align_mask(imaging.run_nnunet(ct, work, folds, device, tta=True, py=python),
                                            ct, original, geometry)
            segmentation = f"nnU-Net folds {folds}"
        segmented = sitk.Cast(segmented > 0, sitk.sitkUInt8)
        ct_array = sitk.GetArrayFromImage(ct)
        mask_array = sitk.GetArrayFromImage(segmented)
        qc = imaging.mask_qc(mask_array, ct_array, ct.GetSpacing())
        warnings.extend(qc["warnings"])
        habitat, counts, _, image_path, habitat_path = imaging.build_habitat(ct, segmented, work, mods)
        imaging.log("Extracting regional radiomic features")
        values, regional_qc = extract_values(image_path, habitat_path, spec["habitat"], mods["S6"])
        result = predict(spec, clinical, values)
        result["warnings"] = warnings
        if result["imputed"]:
            warnings.append("Training-median imputation was used for " + ", ".join(result["imputed"]) + ".")
        result.update(model=spec["model_name"], held_out_center=spec["held_out_center"], reference=spec["reference"],
                      segmentation=segmentation, segmentation_qc=qc, habitat_voxels=counts,
                      regional_qc=regional_qc, notice=NOTICE)
        imaging.qc_overlay(ct_array, mask_array, sitk.GetArrayFromImage(habitat), out / "overlay.png")
        imaging.shap_figure(result, lambda f: CLINICAL_LABELS.get(f, f), out / "contributions.png")
        sitk.WriteImage(segmented, str(out / "segmentation.nii.gz"), True)
        sitk.WriteImage(habitat, str(out / "habitat_map.nrrd"), True)
        (out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    imaging.log("Research demonstration complete")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", required=True, type=Path)
    ap.add_argument("--mask", type=Path)
    ap.add_argument("--clinical", required=True, type=Path)
    ap.add_argument("--bundle", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    # Use the packaged configuration and model for both the mask and automatic workflows.
    assets = args.bundle.resolve().parent
    imaging.KMEANS_PKL = str(assets / "joint_kmeans.pkl")
    imaging.NNUNET_RESULTS = str(assets / "nnUNet_results")
    os.environ["HE_PIPELINE_CONFIG"] = str(Path(__file__).resolve().with_name("pipeline_config.py"))
    clinical = json.loads(args.clinical.read_text(encoding="utf-8"))
    run(args.image, args.mask, clinical, args.bundle, args.out)


if __name__ == "__main__":
    main()
