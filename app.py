"""HabiLens local research interface. Run from a built deployment package."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE / "code"
ASSETS = HERE / "assets"
RUNS = Path(tempfile.gettempdir()) / "habitlens_demo_runs"
BUNDLE = ASSETS / "model.json"
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
if CODE.is_dir():
    sys.path.insert(0, str(CODE))

import gradio as gr
from habitlens_model import CLINICAL_CATEGORY_LABELS, CLINICAL_LABELS, NOTICE, finite, load_bundle

def clinical_choices(spec, field):
    if field in CLINICAL_CATEGORY_LABELS:
        return [(label, code) for code, label in CLINICAL_CATEGORY_LABELS[field].items()]
    return [(option["label"], option["code"]) for option in spec.get("clinical_codes", {}).get(field, [])]


def run_case(spec, image, mask, confirmed, *inputs):
    if not confirmed:
        raise gr.Error("Confirm that the CT is approved for de-identified research demonstration.")
    if not image:
        raise gr.Error("Upload a baseline non-contrast CT in NIfTI format.")
    for path in (image, mask):
        if path and not str(path).lower().endswith((".nii", ".nii.gz")):
            raise gr.Error("CT and mask files must use the .nii or .nii.gz format.")
    clinical = {f: finite(value) for f, value in zip(spec["clinical"], inputs)}
    if all(v is None for v in clinical.values()):
        raise gr.Error("Enter the clinical inputs for the combined clinical and habitat model.")
    for field, value in clinical.items():
        choices = clinical_choices(spec, field)
        if value is not None and choices and value not in {code for _, code in choices}:
            raise gr.Error(f"Select a valid option for {CLINICAL_LABELS.get(field, field)}.")

    RUNS.mkdir(parents=True, exist_ok=True)
    for old in RUNS.glob("run_*"):
        if old.is_dir() and time.time() - old.stat().st_mtime > 3600:
            shutil.rmtree(old, ignore_errors=True)
    work = Path(tempfile.mkdtemp(prefix="run_", dir=RUNS))
    out = work / "result"
    case_data = work / "clinical.json"
    case_data.write_text(json.dumps(clinical, allow_nan=False), encoding="utf-8")
    cmd = [sys.executable, "-u", str(CODE / "habitlens_predict.py"), "--bundle", str(BUNDLE),
           "--image", str(image), "--clinical", str(case_data), "--out", str(out)]
    if mask:
        cmd += ["--mask", str(mask)]
    log = ["Running the frozen GIH model."]
    keep = gr.update()
    yield log[0], "Processing…", None, None, None, None
    try:
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        with subprocess.Popen(cmd, cwd=str(CODE), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              env=env, text=True, encoding="utf-8", errors="replace") as process:
            for line in process.stdout:
                log.append(line.rstrip())
                yield "\n".join(log[-40:]), keep, keep, keep, keep, keep
            if process.wait() != 0 or not (out / "results.json").is_file():
                raise gr.Error("The demonstration stopped. Review the processing log.")
    finally:
        if case_data.is_file():
            case_data.unlink()

    result = json.loads((out / "results.json").read_text(encoding="utf-8"))
    w = "\n".join(f"- {msg}" for msg in result["warnings"])
    summary = (f"### Estimated probability of subsequent hematoma expansion · {result['probability']:.1%}\n\n"
               f"{result['segmentation']} · mask volume {result['segmentation_qc']['volume_ml']:.1f} mL. "
               "Review the overlay before interpreting the demonstration output.")
    if w:
        summary += f"\n\n{w}"
    rows = [[CLINICAL_LABELS.get(f, f), CLINICAL_CATEGORY_LABELS.get(f, {}).get(value, value),
             result["z"][f], result["shap"][f]]
            for f, value in result["values"].items()]
    archive = shutil.make_archive(str(work / "HabiLens_result"), "zip", root_dir=out)
    yield ("\n".join(log[-40:]), summary, str(out / "overlay.png"), str(out / "contributions.png"), rows, archive)


def build_ui(spec):
    def process_case(*fields):
        yield from run_case(spec, *fields)

    css = ".habitlens-intro { max-width: 900px; } footer { display: none !important; }"
    with gr.Blocks(title="HabiLens", theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"), css=css) as app:
        gr.Markdown("# HabiLens\n\n" + NOTICE, elem_classes=["Habitlens-intro"])
        gr.Markdown(f"`{spec['model_name']}` · GIH holdout · {len(spec['habitat'])} habitat features · "
                    f"Fixed GIH reference batch (n = {spec['reference']['n']})")
        with gr.Row():
            with gr.Column(scale=5):
                image = gr.File(label="Baseline non-contrast head CT (.nii or .nii.gz)",
                                file_types=[".nii", ".gz"], type="filepath")
                mask = gr.File(label="Optional hematoma mask · skips automatic segmentation",
                               file_types=[".nii", ".gz"], type="filepath")
                gr.Markdown("### Recorded clinical and conventional CT inputs\n"
                            "Blank values use the saved training medians. Enter the recorded baseline hematoma volume "
                            "in mL as calculated by the study's ABC/2 method, independently of the automatic mask volume.")
                inputs = []
                for f in spec["clinical"]:
                    label = CLINICAL_LABELS.get(f, f)
                    choices = clinical_choices(spec, f)
                    if choices:
                        inputs.append(gr.Dropdown(choices=choices, label=label, value=None))
                    else:
                        inputs.append(gr.Number(label=label, value=None))
                confirmed = gr.Checkbox(label="I am using an approved de-identified CT for research demonstration.")
                go = gr.Button("Run demonstration", variant="primary")
                log = gr.Textbox(label="Processing log", lines=6, interactive=False)
            with gr.Column(scale=7):
                summary = gr.Markdown()
                overlay = gr.Image(label="Segmentation and habitat overlay", interactive=False)
                with gr.Accordion("Feature contributions", open=False):
                    plot = gr.Image(label="Linear contributions (log-odds)", interactive=False)
                    table = gr.Dataframe(headers=["Predictor", "Recorded or extracted value", "Model z-score",
                                                  "Contribution to log-odds"], interactive=False)
                archive = gr.File(label="Download result, masks and figures", interactive=False)
        go.click(process_case, [image, mask, confirmed, *inputs],
                 [log, summary, overlay, plot, table, archive], api_name=False)
    return app


if __name__ == "__main__":
    if not BUNDLE.is_file():
        raise SystemExit("Build the deployment package and run the copy of app.py inside it.")
    app = build_ui(load_bundle(BUNDLE))
    app.queue(max_size=4, default_concurrency_limit=1)
    app.launch(server_name=os.environ.get("HAB_HOST", "127.0.0.1"),
               server_port=int(os.environ.get("HAB_PORT", "7860")), share=False, show_api=False)
