"""CT loading, orientation/spacing normalisation, and the inverse mapping.
Cache arrays are ordered (z, y, x) in RAS orientation."""
import nibabel as nib
import numpy as np
from scipy import ndimage

from preprocessing.common import CFG


def load_canonical(img_path):
    """Return (array zyx, spacing zyx, original nibabel image)."""
    orig = nib.load(str(img_path))
    can = nib.as_closest_canonical(orig)
    arr = np.asarray(can.dataobj, dtype=np.float32)
    spacing = can.header.get_zooms()[:3]
    return arr.transpose(2, 1, 0), np.array(spacing[::-1], float), orig


def resize(arr, shape, order):
    if tuple(arr.shape) == tuple(shape):
        return arr
    factors = [t / s for s, t in zip(arr.shape, shape)]
    out = ndimage.zoom(arr, factors, order=order, mode="nearest", grid_mode=True, prefilter=False)
    assert out.shape == tuple(shape), (out.shape, shape)
    return out


def body_bbox(hu, margin=4):
    """Bounding box of the largest connected region above -500 HU (patient, not table)."""
    small = hu[:, ::4, ::4] > -500
    small = ndimage.binary_opening(small, structure=np.ones((1, 3, 3)))
    lab, n = ndimage.label(small)
    if n == 0:
        return [(0, s) for s in hu.shape]
    big = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    box = []
    for ax, scale in zip(range(3), (1, 4, 4)):
        idx = np.where(big.any(axis=tuple(i for i in range(3) if i != ax)))[0]
        box.append((max(0, idx[0] * scale - margin), min(hu.shape[ax], (idx[-1] + 1) * scale + margin)))
    return box


def preprocess(img_path, seg_path=None, spacing=None):
    spacing = np.array(spacing or CFG["spacing_zyx"], float)
    hu, sp, orig = load_canonical(img_path)
    if not np.isfinite(hu).all():
        raise ValueError("non-finite voxels")
    full = tuple(int(round(s * a / b)) for s, a, b in zip(hu.shape, sp, spacing))
    img = resize(hu, full, order=1)
    box = body_bbox(img)
    sl = tuple(slice(a, b) for a, b in box)
    out = dict(image=np.clip(np.round(img[sl]), -1024, 3071).astype(np.int16))
    meta = dict(canonical_shape=list(hu.shape), canonical_spacing=sp.tolist(),
                resampled_shape=list(full), crop=[[int(a), int(b)] for a, b in box],
                spacing=spacing.tolist(), original_axcodes="".join(nib.aff2axcodes(orig.affine)))
    if seg_path is not None:
        seg, _, _ = load_canonical(seg_path)
        if seg.shape != hu.shape:
            raise ValueError(f"image/mask shape mismatch {hu.shape} vs {seg.shape}")
        seg = np.round(seg).astype(np.uint8)
        if seg.max() > 3:
            raise ValueError("unexpected label value")
        out["label"] = resize(seg, full, order=0)[sl]
    return out, meta


def to_canonical(pred, meta, order=0):
    """Map a cache-space array back to the canonical (z, y, x) grid of the scan."""
    full = np.zeros(meta["resampled_shape"], pred.dtype)
    full[tuple(slice(a, b) for a, b in meta["crop"])] = pred
    return resize(full, tuple(meta["canonical_shape"]), order)


def to_original(canonical_zyx, orig):
    """Canonical (z, y, x) array -> the original file's voxel order."""
    ornt = nib.orientations.ornt_transform(
        nib.orientations.axcodes2ornt("RAS"), nib.orientations.io_orientation(orig.affine))
    return nib.orientations.apply_orientation(canonical_zyx.transpose(2, 1, 0), ornt)


def normalize(img, stats):
    lo, hi = CFG["hu_window"]
    return (np.clip(img.astype(np.float32), lo, hi) - stats["mean"]) / stats["std"]


def labels_at_original_resolution(probs, m):
    """Linear-resample each class probability back to the scan grid, then argmax."""
    best = lab = None
    for c in range(4):
        full = np.full(m["resampled_shape"], 1.0 if c == 0 else 0.0, np.float32)
        full[tuple(slice(a, b) for a, b in m["crop"])] = probs[c]
        up = resize(full, tuple(m["canonical_shape"]), order=1)
        if best is None:
            best, lab = up.copy(), np.zeros(up.shape, np.uint8)
        else:
            better = up > best
            lab[better] = c
            best[better] = up[better]
    return lab
