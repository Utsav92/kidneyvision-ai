# KidneyVision AI — renal CT research prototype

> Research and education only. Not a diagnostic device. See documentation/SAFETY.md.

## Setup (Apple Silicon, no Xcode or Simulator)
```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
git clone --depth 1 https://github.com/neheller/kits23 datasets/kits23_repo
export PYTHONPATH="$PWD"
export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/torch/lib"   # libomp for xgboost
```
Settings and paths: `configs/default.yaml`. Model settings: `models/zoo.py`.

## Commands
| task | command |
|---|---|
| patient-level split | `python -m preprocessing.split` |
| download + validate + preprocess KiTS23 (resumable) | `python scripts/acquire.py` |
| external test set | `python scripts/acquire_rccaid.py` |
| duplicate / overlap check | `python scripts/check_duplicates.py` |
| DICOM series to NIfTI | `python -m preprocessing.ingest DIR --out scan.nii.gz` |
| train (2D / 2.5D / 3D) | `python -m training.train unet2d` / `unet25d_3` / `unet3d` (`--resume`) |
| evaluate | `python -m evaluation.evaluate unet2d --split test` (`val`, `external`) |
| two-stage evaluate | `python -m evaluation.evaluate unet3d_roi --localizer unet2d` |
| calibration / uncertainty | `python -m evaluation.calibrate unet3d` |
| Core ML export | `python -m coreml.conversion.export unet2d --precision fp16` |
| Core ML benchmark | `python -m coreml.benchmarks.bench unet2d` |
| Core ML batch inference | `python -m backend.pipeline scan.nii.gz --model unet2d --backend coreml` |
| meshes (STL/OBJ/GLB) | `python -m reconstruction.mesh seg.nii.gz --out outputs/meshes/x` |
| volumes / diameters | `python -m reconstruction.measure seg.nii.gz --source "model prediction"` |
| radiomics + classifiers | `python -m radiomics_analysis.extract && python -m radiomics_analysis.classify` |
| CNN mass classifiers | `python -m training.train_classifier` |
| everything, sequentially | `./scripts/run_experiments.sh` |
| report | `python scripts/make_report.py` → documentation/RESULTS.md |
| workstation | `streamlit run dashboard/app.py` |
| tests | `python -m pytest` |

Histopathology training is not implemented (documentation/LIMITATIONS.md).

## Demo videos and results (2026-12-12)

- `demo/KidneyVision_demo.mp4`: 8 held-out KiTS23 patients, one by one (detection, 3D reconstruction, report), then all 8 on one screen. Model: unet3d.
- `demo/KidneyVision_benign_malignant_demo.mp4`: 4 malignant + 4 benign test patients, with the dataset pathology and the benign-vs-malignant classifier output.
- Build them with `python scripts/make_demo_video.py --model unet3d` (add `--pathology` for the second). Patients are the first in the split's fixed order, not chosen by score.

Held-out results (full tables and confidence intervals in `documentation/RESULTS.md`):

| model | KiTS23 test tumor Dice (24 patients) | RCC-AID external tumor Dice (129) |
|---|---|---|
| unet2d | 0.43 | 0.46 |
| unet25d_3 | 0.47 | 0.47 |
| unet3d | 0.50 | 0.47 |
| resnet34_unet2d | 0.49 | not run |

Kidney outlines are good (Dice about 0.92); tumors are moderate; cysts are poor, especially for unet3d. Benign vs malignant classifiers are near chance (28 test patients, 6 benign) and must not be relied on. SwinUNETR could not train on Apple MPS (ConvTranspose3d is unsupported). Research prototype, not a medical device.

Data licences: KiTS23 is CC BY-NC-SA (non-commercial, share-alike); RCC-AID annotations CC BY 4.0 with TCIA images under CC BY 3.0. The demo videos contain KiTS23 CT images, so keep this repository non-commercial and keep the attribution. No scans, checkpoints or caches are committed.
