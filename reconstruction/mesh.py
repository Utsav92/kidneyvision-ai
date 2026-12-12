"""Surface meshes from segmentation masks, in the scan's world (RAS, mm) coordinates.
Only voxels present in the mask are meshed; nothing is inferred or completed.
  python -m reconstruction.mesh path/to/segmentation.nii.gz --out outputs/meshes/x
"""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import trimesh
from scipy import ndimage
from skimage import measure

NAMES = {1: "kidney", 2: "tumor", 3: "cyst"}
COLORS = {"kidney": (196, 160, 140, 110), "tumor": (235, 90, 40, 255), "cyst": (60, 130, 235, 255),
          "uncertain": (240, 210, 40, 200)}


def mask_to_mesh(mask, affine_zyx, step=1, smooth=5):
    """mask (z, y, x); affine_zyx maps (z, y, x, 1) voxel indices to world mm."""
    if mask.sum() < 8:
        return None
    sl = ndimage.find_objects(mask.astype(np.uint8))[0]
    sub = np.pad(mask[sl], 1).astype(np.float32)
    verts, faces, _, _ = measure.marching_cubes(sub, 0.5, step_size=step)
    verts = verts + [s.start - 1 for s in sl]
    verts = verts @ affine_zyx[:3, :3].T + affine_zyx[:3, 3]
    mesh = trimesh.Trimesh(verts, faces, process=True)
    if smooth:
        trimesh.smoothing.filter_taubin(mesh, iterations=smooth)
    mesh.fix_normals()
    return mesh


def affine_zyx_from_canonical(img_or_path):
    img = nib.as_closest_canonical(nib.load(str(img_or_path)) if not hasattr(img_or_path, "affine") else img_or_path)
    return img.affine @ np.eye(4)[:, [2, 1, 0, 3]]


def meshes_from_labels(label_zyx, affine_zyx, step=1):
    out = {}
    for v, n in NAMES.items():
        m = mask_to_mesh(label_zyx == v, affine_zyx, step)
        if m is not None:
            m.visual.face_colors = COLORS[n]
            out[n] = m
    return out


def export(meshes, out_dir, formats=("stl", "obj", "glb")):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for n, m in meshes.items():
        for f in formats:
            if f != "glb":
                m.export(out_dir / f"{n}.{f}")
                files.append(out_dir / f"{n}.{f}")
    if "glb" in formats and meshes:
        trimesh.Scene(meshes).export(out_dir / "scene.glb")
        files.append(out_dir / "scene.glb")
    return files


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("segmentation")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    img = nib.as_closest_canonical(nib.load(a.segmentation))
    lab = np.round(np.asarray(img.dataobj)).astype(np.uint8).transpose(2, 1, 0)
    for f in export(meshes_from_labels(lab, affine_zyx_from_canonical(img)), a.out):
        print(f)
