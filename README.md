<p align="center">
  <img src="Figure.png" width="150%" alt="HabiLens">
</p>

# HabiLens

HabiLens is a locally run research demonstration of the clinical and habitat radiomics model for predicting subsequent hematoma expansion (HE) from baseline noncontrast CT (NCCT) and recorded patient data. It uses the saved primary-analysis `C_noSigns+H` model, together with the voxel preprocessing and K-means model from the same fold.

The workflow combines hematoma segmentation, habitat assignment, regional radiomic feature extraction, probability estimation and visual review. It uses recorded clinical and conventional CT predictors and omits the seven visual-sign ratings evaluated in the study.

> **For research demonstration only.** Review the segmentation and habitat overlay before interpreting an estimate. Clinical use, prospective performance and performance at a new, unadapted center require separate evaluation.

- [Source code](https://github.com/MT1998cyber/HabiLens)
- [Zenodo record](https://zenodo.org/records/24546478)

## 1. Get the files

Use the deployment package documented as the C_noSigns+H` demo. If code and assets come as separate archives, extract the matching assets into the same directory as `app.py`. The package layout is:

```text
app.py
code/
    habitlens_predict.py
    habitlens_model.py
    ...
requirements.txt
Dockerfile
assets/
    model.json
    joint_kmeans.pkl
    nnUNet_results/
        Dataset501_*/
            nnUNetTrainer__nnUNetPlans__3d_fullres/
                dataset.json
                plans.json
                fold_0/checkpoint_final.pth
                ... fold_1 through fold_4
    SHA256SUMS
```

The three model assets must match the same release. To check a file in PowerShell, run `Get-FileHash -Algorithm SHA256 .\assets\model.json` and compare it with `assets/SHA256SUMS`. Only use the K-means pickle and segmentation weights provided by a trusted source.

## 2. Install and start on Windows

The package was built in a Python 3.9 PyRadiomics environment. For a two-environment installation, use the release's `requirements.txt` for the application environment, omitting its `nnunetv2` entry from the copy passed to pip. Install the nnU-Net and PyTorch versions used for the checkpoints in a separate environment with a compatible Python version. The application environment runs Gradio and radiomics. The second environment runs automatic segmentation.

From the deployment directory in the application environment, point to the segmentation interpreter and launch the app:

```powershell
conda activate env
$env:HAB_NNUNET_PYTHON = 'D:\Anaconda3\envs\nnunet\python.exe'
& $env:HAB_NNUNET_PYTHON -c "import nnunetv2, torch; print('CUDA:', torch.cuda.is_available())"
python .\app.py
```

Replace the example interpreter path with your own. Open [the local interface](http://127.0.0.1:7860). Repeat the environment-variable assignment in each new terminal. You can set `HAB_PORT` if 7860 is occupied. Automatic segmentation can run on a CPU and may take longer than on a compatible GPU.

### Docker

When the package's Python and pinned dependencies are compatible in one Linux environment, the supplied Dockerfile can be used to build a local container:

```powershell
docker build -t habilens-research .
docker run --rm -p 127.0.0.1:7860:7860 habilens-research
```

Use the Windows instructions above to run a Windows-based two-environment setup. The Docker image uses its own Python and dependencies.

## 3. Run a demonstration

1. Upload an approved de-identified **baseline NCCT** in NIfTI format (`.nii` or `.nii.gz`). Remove patient information from the NIfTI header.
2. Optionally supply a hematoma mask that matches the geometry of the uploaded CT or the study grid. The study mask convention includes IVH, and positive voxels are treated as the hematoma region. With an uploaded mask, HabiLens skips automatic segmentation. Otherwise, it runs the packaged five-fold nnU-Net ensemble with test-time mirroring.
3. Enter the recorded clinical and conventional CT variables using the study's definitions, units and category codes. These include blood pressure, Glasgow Coma Scale score, onset-to-CT time, hematoma location, IVH and baseline hematoma volume. Enter the recorded baseline volume independently of the automatic mask volume. Missing entries use the saved training medians and are listed in the results.
4. Confirm that the CT is approved for de-identified research demonstration and select **Run demonstration**.
5. Review the **segmentation and habitat overlay** before interpreting the estimated HE probability. If a supplied mask needs editing, make the correction against a CT with matching geometry and rerun the demonstration.

The interface reports the segmentation source, mask volume, applicable warnings and model probability. The feature table shows the recorded or extracted value, model z-score and each predictor's linear contribution on the log-odds scale. The contributions use the mean processed training predictors as the reference.

| File in the results ZIP            | Content                                                                                        |
| ---------------------------------- | ---------------------------------------------------------------------------------------------- |
| `results.json`                     | Probability, input values, model z-scores, contributions, quality-control metrics and warnings |
| `segmentation.nii.gz`              | Hematoma mask on the study grid                                                                |
| `habitat_map.nrrd`                 | Habitat labels                                                                                 |
| `overlay.png`, `contributions.png` | Segmentation and habitat overlay, and feature contributions                                    |

## 4. Command-line use

From the deployment directory and the application environment, prepare a JSON object containing the study column names and recorded values for the clinical and conventional CT variables. Use the field names in `assets/model.json` under `clinical`. The command-line entry point uses the same packaged assets and optional segmentation interpreter:

```powershell
python .\code\habitlens_predict.py --image .\baseline_ct.nii.gz --clinical .\clinical.json --bundle .\assets\model.json --out .\result
```

Pass `--mask .\hematoma_mask.nii.gz` to use a supplied mask.

## 5. Model and evaluation

- The application uses the saved penalized logistic regression coefficients, selected habitat features and training preprocessing of the primary GIH holdout. Model fitting and voxel clustering used the other three centers.
- The demo uses fixed location–scale parameters estimated from the unlabeled imaging features of the 111 GIH study cases. These parameters apply to the eligible first-order habitat features. The submitted case does not re-estimate the reference.
- At export, the model reproduced all 111 archived GIH `self` probabilities on the originally extracted study features. The maximum absolute difference was `1.67e-16`. This is a numerical reproducibility check under the study's batch-adaptation conditions. Performance of the interface with automatic segmentation and performance at other centers require separate evaluation.

## 6. Troubleshooting

| Symptom                                              | Check                                                                                                                                                     |
| ---------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Build reports `nnunetv2` was left unpinned           | The package may already have been written. For local execution, verify the dedicated interpreter with the import check above and set `HAB_NNUNET_PYTHON`. |
| nnU-Net or PyTorch fails to import                   | Check the configured interpreter and install the needed dependencies in that environment.                                                                 |
| Segmentation is empty or does not match the hematoma | Review the baseline CT and resubmit with a verified, geometry-matched mask if needed.                                                                     |
| CT spacing or attenuation warning                    | Verify the source scan is NCCT in Hounsfield units. Resampling to the study grid can change the extracted feature values.                                 |
| Port already in use                                  | Set `HAB_PORT` before starting the app.                                                                                                                   |

## 7. Privacy and citation

Run the application on localhost and use only approved de-identified research inputs. Uploaded files and outputs are processed locally. Results can still contain image overlays and case-level clinical or radiomic values, so handle downloads accordingly. The deployment package contains model assets and reference summaries. It omits the study's patient records and CT files.

For academic reuse, cite the associated manuscript, *Non-contrast CT habitat features complement or replace visual signs for predicting hematoma expansion in intracerebral hemorrhage*, and the release used, subject to its license. See the [Zenodo record](https://zenodo.org/records/24546478).
