"""Scan -> quality gate -> preprocessing -> segmentation -> measurements.
Backends never fall back to one another."""
import argparse, json, time
from pathlib import Path

import nibabel as nib
import numpy as np

from backend.inference import sliding_window
from models.uncertainty import entropy
from preprocessing.common import ROOT, path
from preprocessing.ct import labels_at_original_resolution, normalize, preprocess, to_original
from preprocessing.ingest import quality_check
from reconstruction.measure import measurements

PACKAGES = {"unet2d": "KidneySegmenter2D", "unet25d_3": "KidneySegmenter25D", "unet25d_5": "KidneySegmenter25D_5slice",
            "attn_unet2d": "KidneySegmenter2D_Attention", "resnet34_unet2d": "KidneySegmenter2D_ResNet34",
            "unet3d": "KidneyTumorSegmenter3D"}


def available(backend):
    if backend == "coreml":
        return [k for k, v in PACKAGES.items() if (ROOT / "coreml/packages" / f"{v}.mlpackage").exists()]
    return sorted(p.parent.name for p in path("checkpoints").glob("*/best.pt") if not p.parent.name.startswith("mass_"))


class Segmenter:
    def __init__(self, name, backend="torch", compute_units="ALL"):
        self.name, self.backend = name, backend
        if backend == "coreml":
            from coreml.inference.engine import CoreMLSegmenter
            engine = CoreMLSegmenter(ROOT / "coreml/packages" / f"{PACKAGES[name]}.mlpackage", compute_units)
            self.predict, self.patch, self.dim = engine.predict_patch, engine.info["patch"], engine.info["dim"]
            self.stats, self.version = engine.info["norm"], f"{PACKAGES[name]} step {engine.info['checkpoint_step']}"
        elif backend == "torch":
            import torch
            from evaluation.evaluate import load_model
            from models.zoo import EXPERIMENTS
            from training.data import norm_stats
            from training.train import torch_predictor
            device = "mps" if torch.backends.mps.is_available() else "cpu"
            model, state = load_model(name, device)
            self.predict = torch_predictor(model, device)
            self.patch, self.dim = EXPERIMENTS[name]["patch"], EXPERIMENTS[name]["dim"]
            self.stats, self.version = norm_stats(), f"{name} step {state['step']} (PyTorch {device})"
        else:
            raise ValueError(backend)

    def probabilities(self, hu, overlap=0.5):
        return sliding_window(normalize(hu, self.stats), self.predict, self.patch, self.dim, overlap=overlap)


def analyse(nifti_path, segmenter, tumor_threshold=None, overlap=0.5):
    qc = quality_check(nifti_path)
    t = time.time()
    arrays, meta = preprocess(nifti_path)
    probs = segmenter.probabilities(arrays["image"], overlap)
    infer = time.time() - t
    labels = labels_at_original_resolution(probs, meta)
    if tumor_threshold is not None:   # user-selected operating point for the tumor class
        low = apply_threshold(probs, tumor_threshold)
        labels = labels_at_original_resolution(np.stack([(low == c).astype(np.float16) for c in range(4)]), meta)
    img = nib.as_closest_canonical(nib.load(str(nifti_path)))
    spacing = img.header.get_zooms()[:3][::-1]
    cache_lab = probs.argmax(0).astype(np.uint8) if tumor_threshold is None else apply_threshold(probs, tumor_threshold)
    return dict(hu=arrays["image"], labels=cache_lab, probs=probs, uncertainty=entropy(probs), meta=meta, qc=qc,
                labels_full=labels, spacing_full=[float(s) for s in spacing],
                measurements=measurements(labels, spacing, f"model prediction: {segmenter.version}"),
                inference_seconds=infer, model=segmenter.version)


def apply_threshold(probs, t):
    lab = probs.argmax(0).astype(np.uint8)
    other = np.where(probs[0] >= np.maximum(probs[1], probs[3]), 0, np.where(probs[1] >= probs[3], 1, 3))
    lab = np.where(lab == 2, other, lab)
    lab[probs[2] >= t] = 2
    return lab.astype(np.uint8)


def save_prediction(result, nifti_path, out):
    orig = nib.load(str(nifti_path))
    arr = to_original(result["labels_full"], orig)
    nib.save(nib.Nifti1Image(np.ascontiguousarray(arr).astype(np.uint8), orig.affine), str(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Batch CT processing (research use only)")
    ap.add_argument("scans", nargs="+")
    ap.add_argument("--model", default="unet25d_3")
    ap.add_argument("--backend", default="coreml", choices=["coreml", "torch"])
    ap.add_argument("--compute-units", default="ALL")
    ap.add_argument("--out", default=str(path("outputs") / "batch"))
    a = ap.parse_args()
    seg = Segmenter(a.model, a.backend, a.compute_units)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for f in a.scans:
        stem = Path(f).name.split(".")[0]
        try:
            r = analyse(f, seg)
        except ValueError as e:
            print(f"{f}: REJECTED - {e}")
            continue
        save_prediction(r, f, out / f"{stem}_seg.nii.gz")
        (out / f"{stem}.json").write_text(json.dumps(dict(measurements=r["measurements"], qc=r["qc"],
                                          model=r["model"], seconds=r["inference_seconds"]), indent=1))
        print(f"{f}: tumor {r['measurements']['total_tumor_ml']:.1f} mL, {r['inference_seconds']:.1f} s")
