"""Score a checkpoint on whole held-out patients at ORIGINAL scan resolution.
  python -m evaluation.evaluate unet2d --split val
"""
import argparse, json, time

import numpy as np
import torch

from backend.inference import sliding_window
from evaluation.metrics import REGIONS, bootstrap_ci, components, match_lesions, max_diameter_mm, region_metrics
from models.zoo import EXPERIMENTS, build
from preprocessing.common import ROOT, path
from preprocessing.ct import labels_at_original_resolution, load_canonical, normalize
from training.data import cached_cases, norm_stats
from training.train import torch_predictor

FROC_THRESHOLDS = [0.1, 0.25, 0.5, 0.75, 0.9, 0.97]


def load_model(name, device):
    m = build(name)
    s = torch.load(path("checkpoints") / name / "best.pt", map_location="cpu", weights_only=False)
    m.load_state_dict(s["model"])
    return m.to(device).eval(), s


def kidney_rois(mask, spacing, margin_mm=20.0, min_ml=20.0):
    """Boxes around predicted kidney-sized components (never the reference mask)."""
    _, comps = components(mask, spacing, min_ml)
    comps = sorted(comps, key=lambda c: -c["volume_ml"])[:3]
    return [tuple(slice(max(0, a - int(margin_mm / s)), min(n, b + int(margin_mm / s)))
                  for (a, b), s, n in zip(c["bbox_zyx"], spacing, mask.shape)) for c in comps]


def segment(vol, predict, cfg, rois=None):
    kw = dict(overlap=0.5, batch=8 if cfg["dim"] == 2 else 2)
    if rois is None:
        return sliding_window(vol, predict, cfg["patch"], cfg["dim"], **kw)
    probs = np.zeros((4, *vol.shape), np.float16)
    probs[0] = 1
    pad = float(vol.min())
    for r in rois:
        probs[(slice(None), *r)] = sliding_window(vol[r], predict, cfg["patch"], cfg["dim"], pad_value=pad, **kw)
    return probs


def summarize(cases):
    out = dict(n_patients=len(cases), regions={})
    for r in REGIONS:
        ms = [c["regions"][r] for c in cases]
        s = {k: bootstrap_ci([x.get(k) for x in ms]) for k in
             ("dice", "iou", "precision", "recall", "hd95", "assd", "surface_dice")}
        have = [x for x in ms if not x["ref_empty"]]
        err = np.array([x["pred_ml"] - x["ref_ml"] for x in have])
        s["volume"] = dict(
            mae_ml=bootstrap_ci(np.abs(err)), rmse_ml=float(np.sqrt((err ** 2).mean())) if len(err) else None,
            relative_error=bootstrap_ci([abs(x["pred_ml"] - x["ref_ml"]) / x["ref_ml"] for x in have]),
            bland_altman=dict(bias_ml=float(err.mean()), loa_ml=[float(err.mean() - 1.96 * err.std(ddof=1)),
                              float(err.mean() + 1.96 * err.std(ddof=1))]) if len(err) > 1 else None)
        empty = [x for x in ms if x["ref_empty"]]
        s["empty_reference"] = dict(n=len(empty), n_false_positive=sum(not x["pred_empty"] for x in empty))
        s["missed_entirely"] = sum(x["pred_empty"] for x in have)
        out["regions"][r] = s
    refs = [l for c in cases for l in c["lesions"]["refs"]]
    preds = [l for c in cases for l in c["lesions"]["preds"]]
    tp = sum(l["detected"] for l in refs)
    fp = sum(not l["matched"] for l in preds)
    sens = tp / len(refs) if refs else None
    prec = tp / (tp + fp) if tp + fp else None
    small = [l for l in refs if l["diameter_mm"] < 40]
    large = [l for l in refs if l["diameter_mm"] >= 40]
    out["lesion_detection"] = dict(
        n_reference_lesions=len(refs), sensitivity=sens, precision=prec,
        f1=2 * sens * prec / (sens + prec) if sens and prec else 0.0, false_positives_per_scan=fp / len(cases),
        sensitivity_small_lt40mm=[sum(l["detected"] for l in small), len(small)],
        sensitivity_large_ge40mm=[sum(l["detected"] for l in large), len(large)],
        froc=[dict(threshold=t,
                   sensitivity=sum(c["froc"][i]["tp"] for c in cases) / max(1, sum(c["froc"][i]["n_ref"] for c in cases)),
                   fp_per_scan=sum(c["froc"][i]["fp"] for c in cases) / len(cases))
              for i, t in enumerate(FROC_THRESHOLDS)])
    d = [abs(c["diameter_pred_mm"] - c["diameter_ref_mm"]) for c in cases if c["diameter_ref_mm"] > 0]
    out["tumor_diameter_mae_mm"] = bootstrap_ci(d)
    out["seconds_per_volume"] = bootstrap_ci([c["inference_seconds"] for c in cases])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=list(EXPERIMENTS))
    ap.add_argument("--split", default="test", choices=["val", "test", "external"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--localizer", help="two-stage: this model finds the kidneys, `name` segments inside them")
    a = ap.parse_args()
    cfg = EXPERIMENTS[a.name]
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, state = load_model(a.name, device)
    stats = norm_stats()
    tag = a.name + (f"_in_{a.localizer}_roi" if a.localizer else "")
    pred_dir = path("outputs") / "predictions" / tag
    cache_dir = path("outputs") / "cache_predictions" / tag
    pred_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    localizer = load_model(a.localizer, device)[0] if a.localizer else None
    cases = []
    external = a.split == "external"
    root = ROOT / "datasets/external/rccaid_cache" if external else path("cache")
    ids = sorted(p.parent.name for p in root.glob("*/meta.json")) if external else cached_cases(a.split)
    for c in ids[: a.limit]:
        m = json.loads((root / c / "meta.json").read_text())
        vol = normalize(np.load(root / c / "image.npy"), stats)
        t = time.time()
        rois = None
        if localizer is not None:
            first = segment(vol, torch_predictor(localizer, device), EXPERIMENTS[a.localizer])
            rois = kidney_rois(first.argmax(0) > 0, m["spacing"])
        probs = segment(vol, torch_predictor(model, device), cfg, rois)
        infer_s = time.time() - t
        pred = labels_at_original_resolution(probs, m)
        if external:
            z = np.load(root / c / "reference_full.npz")
            ref, spacing = z["label"], z["spacing"]
        else:
            ref, spacing, _ = load_canonical(path("labels") / c / "segmentation.nii.gz")
            ref = np.round(ref).astype(np.uint8)
        np.savez_compressed(pred_dir / f"{c}.npz", label=pred, spacing=spacing)
        np.save(cache_dir / f"{c}.npy", probs.argmax(0).astype(np.uint8))
        froc = []
        cache_ref = np.load(root / c / "label.npy") == 2
        for th in FROC_THRESHOLDS:
            r = match_lesions(probs[2] > th, cache_ref, m["spacing"])
            froc.append(dict(tp=sum(x["detected"] for x in r["refs"]), n_ref=len(r["refs"]),
                             fp=sum(not x["matched"] for x in r["preds"])))
        lesions = match_lesions(pred == 2, ref == 2, spacing)
        row = dict(case_id=c, patient_id=m.get("patient_id", c), inference_seconds=infer_s, regions=region_metrics(pred, ref, spacing),
                   lesions=lesions, froc=froc, diameter_ref_mm=max_diameter_mm(ref == 2, spacing),
                   diameter_pred_mm=max_diameter_mm(pred == 2, spacing))
        cases.append(row)
        r = row["regions"]
        print(c, " ".join(f"{k}={r[k].get('dice', float('nan')):.3f}" for k in REGIONS), f"{infer_s:.1f}s", flush=True)
    summary = summarize(cases)
    summary["n_scans"], summary["n_patients"] = len(cases), len({c["patient_id"] for c in cases})
    # patient-level means (a patient may contribute several scans/contrast phases)
    summary["patient_level_dice"] = {}
    for r in REGIONS:
        by = {}
        for c in cases:
            if "dice" in c["regions"][r]:
                by.setdefault(c["patient_id"], []).append(c["regions"][r]["dice"])
        summary["patient_level_dice"][r] = bootstrap_ci([np.mean(v) for v in by.values()])
    out = dict(model=tag, localizer=a.localizer, split=a.split, checkpoint_step=state["step"], mask_source="model prediction",
               reference="RCC-AID annotation" if external else "KiTS23 expert annotation", summary=summary, cases=cases)
    f = path("experiments") / a.name / f"eval_{a.split}{'_two_stage' if a.localizer else ''}.json"
    f.write_text(json.dumps(out, indent=1))
    s = out["summary"]
    print({r: s["regions"][r]["dice"]["mean"] for r in REGIONS}, s["lesion_detection"]["sensitivity"])


if __name__ == "__main__":
    main()
