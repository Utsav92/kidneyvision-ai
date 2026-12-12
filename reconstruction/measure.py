"""Physical measurements from a label volume (model prediction or expert annotation).
These are NOT cancer staging.
  python -m reconstruction.measure segmentation.nii.gz --source "expert annotation"
"""
import argparse, json

import numpy as np
from skimage import measure

from evaluation.metrics import components, volume_ml


def surface_area_cm2(mask, spacing):
    if mask.sum() < 8:
        return 0.0
    v, f, _, _ = measure.marching_cubes(np.pad(mask, 1).astype(np.float32), 0.5, spacing=tuple(spacing))
    return float(measure.mesh_surface_area(v, f) / 100)


def measurements(label, spacing, source, prob=None, min_ml=0.1):
    kidney_lab, kidneys = components(np.isin(label, (1, 2, 3)), spacing, min_ml=20)
    out = dict(mask_source=source, kidneys=[], masses=[],
               total_tumor_ml=volume_ml(label == 2, spacing), total_cyst_ml=volume_ml(label == 3, spacing),
               total_kidney_ml=volume_ml(label == 1, spacing))
    # RAS canonical: x increases towards the patient's right
    mid_x = label.shape[2] / 2
    for k in kidneys:
        out["kidneys"].append(dict(component=k["id"], side="right" if k["centroid_zyx"][2] > mid_x else "left",
                                   parenchyma_plus_masses_ml=k["volume_ml"]))
    sides = {k["component"]: k for k in out["kidneys"]}
    for value, kind in ((2, "tumor"), (3, "cyst")):
        _, comps = components(label == value, spacing, min_ml, None if prob is None else prob[value])
        for c in comps:
            ids = kidney_lab[c["slices"]][c["mask"]]
            ids = ids[np.isin(ids, list(sides))]
            host = sides[int(np.bincount(ids).argmax())] if len(ids) else None
            out["masses"].append(dict(
                id=f"{kind}-{c['id']}", kind=kind, volume_ml=c["volume_ml"], max_diameter_mm=c["diameter_mm"],
                surface_area_cm2=surface_area_cm2(c["mask"], spacing), centroid_zyx=c["centroid_zyx"],
                bbox_zyx=c["bbox_zyx"], mean_probability=c.get("confidence"),
                kidney=host["side"] if host else "not associated",
                fraction_of_kidney=c["volume_ml"] / host["parenchyma_plus_masses_ml"] if host else None))
    return out


if __name__ == "__main__":
    from preprocessing.ct import load_canonical
    ap = argparse.ArgumentParser()
    ap.add_argument("segmentation")
    ap.add_argument("--source", required=True, help="e.g. 'model prediction' or 'expert annotation'")
    a = ap.parse_args()
    lab, sp, _ = load_canonical(a.segmentation)
    print(json.dumps(measurements(np.round(lab).astype(np.uint8), sp, a.source), indent=1))
