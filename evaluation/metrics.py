"""Patient-level segmentation, measurement and lesion-detection metrics."""
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist

REGIONS = {"kidney": (1,), "tumor": (2,), "cyst": (3,),
           "kidney_and_masses": (1, 2, 3), "masses": (2, 3)}
CONN = np.ones((3, 3, 3))


def volume_ml(mask, spacing):
    return float(mask.sum() * np.prod(spacing) / 1000.0)


def _bbox(mask, margin=3):
    return tuple(slice(max(0, s.start - margin), s.stop + margin) for s in ndimage.find_objects(mask.astype(np.uint8))[0])


def max_diameter_mm(mask, spacing):
    """Largest distance between boundary voxel centres (3D, physical units)."""
    if not mask.any():
        return 0.0
    m = mask[_bbox(mask, 1)]
    pts = np.argwhere(m & ~ndimage.binary_erosion(m)) * np.asarray(spacing)
    if len(pts) > 4:
        try:
            pts = pts[ConvexHull(pts).vertices]
        except QhullError:
            pass
    return float(pdist(pts).max()) if len(pts) > 1 else 0.0


def surface_metrics(pred, ref, spacing, tol=2.0):
    """HD95, mean symmetric surface distance, surface Dice at `tol` mm. Both non-empty."""
    box = _bbox(pred | ref)
    p, r = pred[box], ref[box]
    sp, sr = p & ~ndimage.binary_erosion(p), r & ~ndimage.binary_erosion(r)
    d_pr = ndimage.distance_transform_edt(~sr, sampling=spacing)[sp]
    d_rp = ndimage.distance_transform_edt(~sp, sampling=spacing)[sr]
    return dict(hd95=float(max(np.percentile(d_pr, 95), np.percentile(d_rp, 95))),
                assd=float((d_pr.sum() + d_rp.sum()) / (len(d_pr) + len(d_rp))),
                surface_dice=float(((d_pr <= tol).sum() + (d_rp <= tol).sum()) / (len(d_pr) + len(d_rp))))


def region_metrics(pred_lab, ref_lab, spacing, surface=True):
    out = {}
    for name, labs in REGIONS.items():
        p, r = np.isin(pred_lab, labs), np.isin(ref_lab, labs)
        vp, vr = volume_ml(p, spacing), volume_ml(r, spacing)
        m = dict(ref_ml=vr, pred_ml=vp, ref_empty=bool(vr == 0), pred_empty=bool(vp == 0))
        if vr > 0:   # empty references are excluded from overlap means and reported separately
            tp = int((p & r).sum())
            fp, fn = int(p.sum()) - tp, int(r.sum()) - tp
            m.update(dice=2 * tp / (2 * tp + fp + fn), iou=tp / (tp + fp + fn), recall=tp / (tp + fn),
                     precision=tp / (tp + fp) if tp + fp else 0.0)
            if surface and vp > 0:
                m.update(surface_metrics(p, r, spacing))
        out[name] = m
    return out


def components(mask, spacing, min_ml=0.0, prob=None):
    lab, n = ndimage.label(mask, structure=CONN)
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        m = lab[sl] == i
        ml = volume_ml(m, spacing)
        if ml < min_ml:
            continue
        idx = np.argwhere(m) + [s.start for s in sl]
        c = dict(id=i, slices=sl, mask=m, volume_ml=ml,
                 centroid_zyx=[float(v) for v in idx.mean(0)],
                 bbox_zyx=[[int(s.start), int(s.stop)] for s in sl],
                 diameter_mm=max_diameter_mm(m, spacing))
        if prob is not None:
            c["confidence"] = float(prob[sl][m].mean())
        out.append(c)
    return lab, out


def match_lesions(pred_mask, ref_mask, spacing, min_pred_ml=0.1, min_ref_ml=0.01, min_dice=0.1, prob=None):
    """One-to-one greedy matching by component Dice (>= min_dice)."""
    plab, preds = components(pred_mask, spacing, min_pred_ml, prob)
    rlab, refs = components(ref_mask, spacing, min_ref_ml)
    pairs = []
    for ri, r in enumerate(refs):
        hit = plab[r["slices"]][r["mask"]]
        for pi, p in enumerate(preds):
            inter = int((hit == p["id"]).sum())
            if inter:
                d = 2 * inter / (r["mask"].sum() + p["mask"].sum())
                if d >= min_dice:
                    pairs.append((d, ri, pi))
    used_r, used_p, matches = set(), set(), []
    for d, ri, pi in sorted(pairs, reverse=True):
        if ri not in used_r and pi not in used_p:
            used_r.add(ri); used_p.add(pi); matches.append((ri, pi, d))
    return dict(
        refs=[dict(volume_ml=r["volume_ml"], diameter_mm=r["diameter_mm"], detected=i in used_r) for i, r in enumerate(refs)],
        preds=[dict(volume_ml=p["volume_ml"], matched=i in used_p, confidence=p.get("confidence")) for i, p in enumerate(preds)],
        matches=matches)


def bootstrap_ci(values, n=2000, seed=0):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    if not len(v):
        return dict(mean=None, ci95=None, median=None, n=0)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return dict(mean=float(v.mean()), ci95=[float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
                median=float(np.median(v)), n=int(len(v)))
