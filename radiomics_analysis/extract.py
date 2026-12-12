"""PyRadiomics features of the tumor label.
  python -m radiomics_analysis.extract                      # expert annotation, all cached patients
  python -m radiomics_analysis.extract --pred-model unet3d  # model-predicted masks, test patients
"""
import argparse, logging

import numpy as np
import pandas as pd
import SimpleITK as sitk
from radiomics import featureextractor

from preprocessing.common import clinical, path
from training.data import meta

logging.getLogger("radiomics").setLevel(logging.ERROR)


def extractor():
    e = featureextractor.RadiomicsFeatureExtractor(binWidth=25, resampledPixelSpacing=None, force2D=False)
    e.disableAllFeatures()
    for c in ("shape", "firstorder", "glcm", "glrlm", "glszm"):
        e.enableFeatureClassByName(c)
    return e


def features(hu, mask, spacing, ex):
    img, m = sitk.GetImageFromArray(hu.astype(np.float32)), sitk.GetImageFromArray(mask.astype(np.uint8))
    for o in (img, m):
        o.SetSpacing([float(s) for s in spacing[::-1]])
    r = ex.execute(img, m, label=1)
    return {k.replace("original_", ""): float(v) for k, v in r.items() if k.startswith("original_")}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-model")
    a = ap.parse_args()
    split = pd.read_csv(path("manifest").parent / "split.csv").set_index("case_id")
    info, ex, rows = clinical(), extractor(), []
    for d in sorted(path("cache").glob("case_*")):
        c = d.name
        if not (d / "meta.json").exists():
            continue
        if a.pred_model:
            f = path("outputs") / "cache_predictions" / a.pred_model / f"{c}.npy"
            if not f.exists():
                continue
            lab = np.load(f)
        else:
            lab = np.load(d / "label.npy")
        mask = lab == 2
        if mask.sum() < 20:
            continue
        sl = tuple(slice(max(0, i.min() - 2), i.max() + 3) for i in np.nonzero(mask))
        hu = np.load(d / "image.npy", mmap_mode="r")[sl]
        row = features(np.asarray(hu), mask[sl], meta(c)["spacing"], ex)
        i = info[c]
        row.update(case_id=c, split=split.loc[c, "split"], malignant=i.get("malignant"),
                   subtype=i.get("tumor_histologic_subtype"), age=i.get("age_at_nephrectomy"),
                   sex_male=int(i.get("gender") == "male"), bmi=i.get("bmi"))
        rows.append(row)
        if len(rows) % 25 == 0:
            print(len(rows), flush=True)
    out = path("outputs") / "radiomics"
    out.mkdir(parents=True, exist_ok=True)
    name = f"features_{a.pred_model}.csv" if a.pred_model else "features_reference.csv"
    pd.DataFrame(rows).to_csv(out / name, index=False)
    print("wrote", out / name, len(rows))
