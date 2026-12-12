"""Fit temperature on VAL, report calibration on TEST, and evaluate abstention-style
flags: does mean predicted-mass entropy track segmentation error?
  python -m evaluation.calibrate unet25d_3
"""
import argparse, json

import numpy as np
import torch
from scipy.stats import spearmanr

from backend.inference import sliding_window
from evaluation.evaluate import load_model
from models.uncertainty import apply_temperature, calibration_stats, entropy, fit_temperature
from models.zoo import EXPERIMENTS
from preprocessing.common import path
from preprocessing.ct import normalize
from training.data import cached_cases, norm_stats
from training.train import torch_predictor


def collect(model, cfg, device, split, per_case=20000):
    rng = np.random.default_rng(0)
    P, L, per = [], [], []
    for c in cached_cases(split):
        d = path("cache") / c
        hu = np.load(d / "image.npy")
        lab = np.load(d / "label.npy")
        probs = sliding_window(normalize(hu, norm_stats()), torch_predictor(model, device), cfg["patch"], cfg["dim"],
                               overlap=0.25, batch=8 if cfg["dim"] == 2 else 2)
        # voxels near anatomy of interest: reference or predicted foreground, plus soft-tissue sample
        pred = probs.argmax(0)
        roi = np.flatnonzero(((lab > 0) | (pred > 0)).ravel())
        body = np.flatnonzero((hu > -200).ravel())
        idx = np.concatenate([rng.choice(roi, min(per_case // 2, len(roi)), replace=False),
                              rng.choice(body, per_case // 2, replace=False)])
        P.append(probs.reshape(4, -1)[:, idx].T.astype(np.float32))
        L.append(lab.ravel()[idx])
        mass = pred >= 2
        h = entropy(probs)
        ref = lab == 2
        if ref.any():
            p = pred == 2
            per.append(dict(case_id=c, tumor_dice=float(2 * (p & ref).sum() / (p.sum() + ref.sum())),
                            mass_entropy=float(h[mass].mean()) if mass.any() else 1.0))
    return np.concatenate(P), np.concatenate(L).astype(int), per


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=list(EXPERIMENTS))
    a = ap.parse_args()
    cfg = EXPERIMENTS[a.name]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, _ = load_model(a.name, device)
    pv, lv, per_v = collect(model, cfg, device, "val")
    t = fit_temperature(pv, lv)
    pt, lt, per_t = collect(model, cfg, device, "test")
    # abstention threshold chosen on validation: flag the most uncertain quartile of cases
    thr = float(np.quantile([x["mass_entropy"] for x in per_v], 0.75))
    flagged = [x["tumor_dice"] for x in per_t if x["mass_entropy"] > thr]
    kept = [x["tumor_dice"] for x in per_t if x["mass_entropy"] <= thr]
    out = dict(model=a.name, temperature=t, fitted_on="val", sampling="foreground-enriched voxels",
               test_uncalibrated=calibration_stats(pt, lt), test_calibrated=calibration_stats(apply_temperature(pt, t), lt),
               uncertainty_vs_dice=dict(spearman=float(spearmanr([x["mass_entropy"] for x in per_t],
                                        [x["tumor_dice"] for x in per_t]).statistic), entropy_threshold_from_val=thr,
                                        tumor_dice_all=float(np.mean(flagged + kept)),
                                        tumor_dice_retained=float(np.mean(kept)) if kept else None,
                                        tumor_dice_flagged=float(np.mean(flagged)) if flagged else None,
                                        n_flagged=len(flagged), n_total=len(per_t), cases=per_t))
    (path("experiments") / a.name / "calibration.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("temperature",)}), out["test_uncalibrated"]["ece"], out["test_calibrated"]["ece"])
