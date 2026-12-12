#!/bin/bash
# Sequential, resumable experiment queue (one GPU job at a time). Re-run after any interruption.
cd "$(dirname "$0")/.." && source .venv/bin/activate
export PYTHONUNBUFFERED=1 PYTHONPATH="$PWD" PYTHONWARNINGS=ignore
export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/torch/lib"   # libomp for xgboost
mkdir -p experiments/logs
# Hard cap on GPU memory (~7 GB): an over-sized job errors out instead of swapping the machine.
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.4 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.35

wait_for_resources() {  # shared machine: wait for free memory and disk before each step
  local free disk
  while :; do
    free=$(memory_pressure 2>/dev/null | awk '/free percentage/ {gsub("%","",$NF); print $NF}')
    disk=$(df -g . | awk 'NR==2 {print $4}')
    [ "${free:-0}" -ge 35 ] && [ "${disk:-0}" -ge 5 ] && return 0
    echo "$(date +%H:%M) waiting: ${free}% memory free, ${disk} GB disk"
    /bin/sleep 120
  done
}

step() {  # step <marker> <log> <command...>   (up to 3 attempts; training resumes from its checkpoint)
  local marker=$1 log=experiments/logs/$2 try; shift 2
  [ -f "$marker" ] && return 0
  for try in 1 2 3; do
    wait_for_resources
    echo "$(date +%H:%M) start ($try): $*"
    if "$@" >>"$log" 2>&1; then echo "$(date +%H:%M) done: $*"; return 0; fi
    echo "$(date +%H:%M) FAILED: $* (see $log)"
    /bin/sleep 180
  done
  return 1
}
train_eval() {
  local n=$1
  step experiments/$n/done train_$n.log python -m training.train $n --resume || return 1
  step experiments/$n/eval_val.json eval_$n.log python -m evaluation.evaluate $n --split val || return 1
  step experiments/$n/eval_test.json eval_$n.log python -m evaluation.evaluate $n --split test
}
coreml() {
  local n=$1 pkg=$2
  [ -f experiments/$n/done ] || return 0
  step coreml/packages/$pkg.mlpackage/Manifest.json coreml_$n.log python -m coreml.conversion.export $n --precision fp16
  step coreml/packages/${pkg}_fp32.mlpackage/Manifest.json coreml_$n.log python -m coreml.conversion.export $n --precision fp32
  step experiments/$n/coreml_benchmark.json coreml_$n.log python -m coreml.benchmarks.bench $n
}

# wait for data acquisition to finish
while pgrep -f "scripts/acquire.py" >/dev/null; do /bin/sleep 30; done

# external test set downloads and preprocesses alongside training (network/CPU only)
pgrep -f scripts/acquire_rccaid.py >/dev/null || nohup python scripts/acquire_rccaid.py >>experiments/logs/rccaid.log 2>&1 &

external() {
  [ -f experiments/$1/done ] || return 0
  # retries the download here if it was skipped earlier for lack of disk
  step datasets/external/rccaid_cache/done rccaid.log python scripts/acquire_rccaid.py || return 0
  step experiments/$1/eval_external.json eval_$1.log python -m evaluation.evaluate $1 --split external
  return 0
}

train_eval unet2d;      coreml unet2d KidneySegmenter2D
train_eval unet25d_3;   coreml unet25d_3 KidneySegmenter25D
train_eval unet3d;      coreml unet3d KidneyTumorSegmenter3D
step experiments/unet25d_3/calibration.json calib.log python -m evaluation.calibrate unet25d_3
step experiments/unet3d/calibration.json calib.log python -m evaluation.calibrate unet3d

# benign vs malignant: cache the remaining benign patients first (never used for segmentation training)
step experiments/logs/benign.done acquire_benign.log bash -c 'python scripts/acquire.py --workers 3 --keep-raw-test 0 --cases $(python -c "import pandas as pd; d=pd.read_csv(\"manifests/split.csv\"); print(*d[(d.stratum==\"benign\")&~d.cohort].case_id)") && touch experiments/logs/benign.done'
step outputs/radiomics/features_reference.csv radiomics.log python -m radiomics_analysis.extract
step outputs/radiomics/features_unet3d.csv radiomics.log python -m radiomics_analysis.extract --pred-model unet3d
step experiments/mass_classification/radiomics.json radiomics.log python -m radiomics_analysis.classify
step experiments/mass_classification/cnn.json massclf.log python -m training.train_classifier

external unet2d; external unet25d_3; external unet3d
step manifests/duplicates.json duplicates.log python scripts/check_duplicates.py

train_eval unet25d_5
train_eval attn_unet2d
train_eval resnet34_unet2d
train_eval unet3d_roi
step experiments/unet3d_roi/eval_test_two_stage.json eval_unet3d_roi.log python -m evaluation.evaluate unet3d_roi --localizer unet2d
train_eval unet2d_diceonly
train_eval unet2d_uniform
train_eval swinunetr
for n in unet2d unet25d_3 unet3d; do external $n; done
step documentation/.report_stamp report.log python scripts/make_report.py
echo "$(date +%H:%M) queue finished"
