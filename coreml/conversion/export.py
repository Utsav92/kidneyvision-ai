"""PyTorch -> Core ML ML Program with a fixed input patch.
  python -m coreml.conversion.export unet2d --precision fp16
"""
import argparse, json

import coremltools as ct
import numpy as np
import torch

from evaluation.evaluate import load_model
from models.zoo import EXPERIMENTS
from preprocessing.common import ROOT
from training.data import norm_stats

PACKAGES = {"unet2d": "KidneySegmenter2D", "attn_unet2d": "KidneySegmenter2D_Attention",
            "resnet34_unet2d": "KidneySegmenter2D_ResNet34", "unet25d_3": "KidneySegmenter25D",
            "unet25d_5": "KidneySegmenter25D_5slice", "unet3d": "KidneyTumorSegmenter3D",
            "swinunetr": "KidneyTumorSegmenterSwin"}


def input_shape(cfg):
    return (1, *cfg["patch"]) if cfg["dim"] == 2 else (1, 1, *cfg["patch"])


def export(name, precision):
    cfg = EXPERIMENTS[name]
    model, state = load_model(name, "cpu")
    shape = input_shape(cfg)
    with torch.no_grad():
        traced = torch.jit.trace(model, torch.zeros(shape))
    ml = ct.convert(traced, inputs=[ct.TensorType(name="ct_patch", shape=shape, dtype=np.float32)],
                    outputs=[ct.TensorType(name="logits", dtype=np.float32)], convert_to="mlprogram",
                    minimum_deployment_target=ct.target.macOS14,
                    compute_precision=ct.precision.FLOAT16 if precision == "fp16" else ct.precision.FLOAT32)
    ml.short_description = ("RESEARCH PROTOTYPE - not for diagnosis. Kidney/tumor/cyst segmentation of a "
                            "preprocessed CT patch. Trained on KiTS23 (CC BY-NC-SA).")
    ml.user_defined_metadata["kidneyvision"] = json.dumps(dict(
        experiment=name, dim=cfg["dim"], patch=list(cfg["patch"]), checkpoint_step=state["step"],
        norm=norm_stats(), classes=["background", "kidney", "tumor", "cyst"]))
    suffix = "" if precision == "fp16" else "_fp32"
    out = ROOT / "coreml/packages" / f"{PACKAGES[name]}{suffix}.mlpackage"
    out.parent.mkdir(exist_ok=True)
    ml.save(str(out))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=list(PACKAGES))
    ap.add_argument("--precision", default="fp16", choices=["fp16", "fp32"])
    a = ap.parse_args()
    print("saved", export(a.name, a.precision))
