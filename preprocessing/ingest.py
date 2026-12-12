"""DICOM series -> NIfTI, and rejection of unsuitable volumes.
  python -m preprocessing.ingest path/to/dicom_dir --out scan.nii.gz
"""
import argparse, zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
import SimpleITK as sitk


class UnsuitableVolume(ValueError):
    pass


def dicom_to_nifti(folder, out):
    reader = sitk.ImageSeriesReader()
    ids = []
    for d in [Path(folder)] + [p for p in Path(folder).rglob("*") if p.is_dir()]:
        for sid in reader.GetGDCMSeriesIDs(str(d)) or []:
            ids.append((len(reader.GetGDCMSeriesFileNames(str(d), sid)), str(d), sid))
    if not ids:
        raise UnsuitableVolume("no DICOM series found")
    _, d, sid = max(ids)
    files = reader.GetGDCMSeriesFileNames(d, sid)
    heads = [pydicom.dcmread(f, stop_before_pixels=True) for f in files]
    modality = getattr(heads[0], "Modality", "unknown")
    if modality != "CT":
        raise UnsuitableVolume(f"unsupported modality '{modality}': only CT is supported")
    pos = np.array([h.ImagePositionPatient for h in heads], float)
    normal = np.cross(*np.array(heads[0].ImageOrientationPatient, float).reshape(2, 3))
    gaps = np.diff(np.sort(pos @ normal))
    if len(gaps) and (gaps.max() > 1.5 * np.median(gaps) or gaps.min() < 1e-3):
        raise UnsuitableVolume(f"missing or duplicated slices (spacing {gaps.min():.2f}-{gaps.max():.2f} mm)")
    reader.SetFileNames(files)
    sitk.WriteImage(reader.Execute(), str(out))   # applies rescale slope/intercept (HU)
    return dict(modality=modality, slices=len(files), series_description=str(getattr(heads[0], "SeriesDescription", "")),
                contrast_agent=str(getattr(heads[0], "ContrastBolusAgent", "")) or None,
                manufacturer=str(getattr(heads[0], "Manufacturer", "")))


def extract_zip(zpath, dest):
    dest = Path(dest).resolve()
    with zipfile.ZipFile(zpath) as z:
        for m in z.infolist():
            if not (dest / m.filename).resolve().is_relative_to(dest):
                raise UnsuitableVolume("archive contains unsafe paths")
        if sum(m.file_size for m in z.infolist()) > 3e9:
            raise UnsuitableVolume("archive too large")
        z.extractall(dest)
    return dest


def quality_check(nifti_path):
    """Heuristic gate (no trained quality classifier). Raises UnsuitableVolume."""
    img = nib.load(str(nifti_path))
    if img.ndim != 3:
        raise UnsuitableVolume(f"expected a 3D volume, got {img.ndim}D")
    sp = np.array(img.header.get_zooms()[:3], float)
    if min(img.shape) < 16:
        raise UnsuitableVolume(f"too few slices/voxels: {img.shape}")
    if sp.min() <= 0.2 or sp.max() > 8:
        raise UnsuitableVolume(f"voxel spacing {sp.round(2)} mm outside the supported 0.2-8 mm")
    a = np.asarray(img.dataobj[::2, ::2, ::2], dtype=np.float32)
    if not np.isfinite(a).all():
        raise UnsuitableVolume("volume contains NaN or infinite values")
    air, soft = float((a < -500).mean()), float(((a > -150) & (a < 250)).mean())
    if air < 0.02 or soft < 0.05 or a.min() > -700:
        raise UnsuitableVolume("intensities are not CT Hounsfield units (MRI, PET or a rescaled image?)")
    warnings = []
    if sp.max() > 5:
        warnings.append("thick slices: small lesions may be missed")
    ext = np.array(img.shape) * sp
    if ext.min() < 100:
        warnings.append("field of view under 100 mm on one axis: abdomen may be incomplete")
    return dict(shape=list(img.shape), spacing_mm=sp.round(3).tolist(), orientation="".join(nib.aff2axcodes(img.affine)),
                warnings=warnings)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dicom_dir")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(dicom_to_nifti(a.dicom_dir, a.out))
    print(quality_check(a.out))
