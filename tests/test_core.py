import numpy as np
import nibabel as nib
import pytest

from backend.inference import sliding_window
from evaluation.metrics import match_lesions, max_diameter_mm, region_metrics, volume_ml
from preprocessing.common import path
from preprocessing.ct import preprocess, to_canonical, to_original
from preprocessing.ingest import UnsuitableVolume, quality_check
from preprocessing.split import make_split
from reconstruction.mesh import mask_to_mesh


def ball(shape, centre, r, spacing=(1, 1, 1)):
    g = np.ogrid[tuple(slice(0, s) for s in shape)]
    return sum(((a - c) * sp) ** 2 for a, c, sp in zip(g, centre, spacing)) <= r ** 2


def test_split_is_patient_level_and_deterministic():
    a, b = make_split(), make_split()
    assert a.equals(b)
    assert a.case_id.is_unique
    assert set(a.split) == {"train", "val", "test"}


def test_cached_split_matches_manifest():
    import json
    df = make_split().set_index("case_id")
    for m in path("cache").glob("case_*/meta.json"):
        assert json.loads(m.read_text())["split"] == df.loc[m.parent.name, "split"]


def test_volume_diameter_mesh_units():
    sp = (3.0, 1.5, 1.5)
    m = ball((40, 80, 80), (20, 40, 40), 30, sp)
    assert volume_ml(m, sp) == pytest.approx(4 / 3 * np.pi * 30 ** 3 / 1000, rel=0.03)
    assert max_diameter_mm(m, sp) == pytest.approx(60, abs=4)
    mesh = mask_to_mesh(m, np.diag([*sp, 1.0]))
    assert abs(mesh.volume) / 1000 == pytest.approx(volume_ml(m, sp), rel=0.05)


def test_metrics_empty_reference_and_perfect():
    ref = np.zeros((20, 20, 20), np.uint8)
    ref[5:10, 5:10, 5:10] = 2
    r = region_metrics(ref, ref, (1, 1, 1))
    assert r["tumor"]["dice"] == 1 and r["tumor"]["hd95"] == 0
    assert r["cyst"]["ref_empty"] and "dice" not in r["cyst"]


def test_lesion_matching_counts_false_positives():
    ref, pred = np.zeros((40, 40, 40), bool), np.zeros((40, 40, 40), bool)
    ref[2:12, 2:12, 2:12] = True
    pred[3:12, 3:12, 3:12] = True
    pred[25:32, 25:32, 25:32] = True
    r = match_lesions(pred, ref, (1, 1, 1), min_pred_ml=0.0)
    assert sum(x["detected"] for x in r["refs"]) == 1
    assert sum(not x["matched"] for x in r["preds"]) == 1


@pytest.mark.parametrize("dim,patch", [(2, (1, 32, 32)), (2, (3, 32, 32)), (3, (16, 32, 32))])
def test_sliding_window_reconstructs_identity(dim, patch):
    rng = np.random.default_rng(0)
    vol = rng.integers(0, 4, (23, 50, 41)).astype(np.float32)

    def predict(x):
        c = x[:, x.shape[1] // 2] if dim == 2 else x[:, 0]
        return np.stack([np.where(c == k, 20.0, 0.0) for k in range(4)], 1)
    p = sliding_window(vol, predict, patch, dim, pad_value=0.0)
    assert (p.argmax(0) == vol).all()


def test_orientation_roundtrip(tmp_path):
    lab = np.zeros((60, 50, 40), np.uint8)
    lab[10:30, 15:35, 8:20] = 2
    hu = np.where(lab > 0, 40, 0).astype(np.int16)
    hu[:5] = -1000
    affine = np.array([[0, 0, -1.5, 0], [0, -1.5, 0, 0], [-3.0, 0, 0, 0], [0, 0, 0, 1]], float)
    nib.save(nib.Nifti1Image(hu, affine), tmp_path / "i.nii.gz")
    nib.save(nib.Nifti1Image(lab, affine), tmp_path / "s.nii.gz")
    arrays, meta = preprocess(tmp_path / "i.nii.gz", tmp_path / "s.nii.gz")
    back = to_original(to_canonical(arrays["label"], meta), nib.load(tmp_path / "i.nii.gz"))
    assert back.shape == lab.shape
    inter = ((back == 2) & (lab == 2)).sum()
    assert 2 * inter / ((back == 2).sum() + (lab == 2).sum()) > 0.9


def test_quality_gate_rejects_non_hu(tmp_path):
    a = np.random.default_rng(0).integers(0, 900, (32, 32, 32)).astype(np.int16)
    nib.save(nib.Nifti1Image(a, np.eye(4)), tmp_path / "mri.nii.gz")
    with pytest.raises(UnsuitableVolume):
        quality_check(tmp_path / "mri.nii.gz")


def test_coreml_path_works_with_torch_blocked():
    import subprocess, sys
    from preprocessing.common import ROOT
    code = "import sys; sys.modules['torch'] = None; import backend.pipeline, coreml.inference.engine"
    p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-500:]
