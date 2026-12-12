"""Demo video: 8 held-out KiTS23 patients one by one (detection, 3D, report), then all 8 together.
  python scripts/make_demo_video.py --model unet2d
--layout-test renders from the expert annotation (watermarked) to check the layout without a model.
Patients are the first 8 cached test cases in the split's fixed order, whatever the scores."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyvista as pv
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocessing.common import CFG, clinical, path  # noqa: E402
from reconstruction.measure import measurements  # noqa: E402
from reconstruction.mesh import mask_to_mesh  # noqa: E402
from training.train import hec_dice  # noqa: E402

W, H, FPS = 1920, 1080, 24
BG, FG, DIM, ACC, WARN = (11, 15, 20), (225, 232, 240), (130, 150, 170), (57, 208, 192), (244, 196, 70)
COL = {1: (200, 165, 140), 2: (240, 90, 40), 3: (60, 140, 240)}
GREEN = (80, 255, 110)
SPACING = np.array(CFG["spacing_zyx"], float)
FOOT = ("Research prototype. Not a medical device or a diagnosis.  Data: KiTS23 (CC BY-NC-SA), "
        "held-out patients from a local split, not the official challenge test set.")


def font(size, bold=False):
    f = "/System/Library/Fonts/Supplemental/Arial%s.ttf" % (" Bold" if bold else "")
    return ImageFont.truetype(f, size)


def canvas(title, sub, layout_test):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((40, 24), title, font=font(40, True), fill=FG)
    d.text((40, 78), sub, font=font(24), fill=DIM)
    d.text((40, H - 40), FOOT, font=font(18), fill=DIM)
    if layout_test:
        d.text((W - 40, 30), "LAYOUT TEST: expert annotation, NOT model output", font=font(28, True), fill=WARN, anchor="ra")
    return im, d


def slice_image(c, z, size):
    """Axial slice with predicted masks, tumor boxes and the expert tumor outline."""
    hu, lab, ref = c["hu"][z], c["pred"][z], c["ref"][z]
    g = np.clip((hu.astype(np.float32) + 150) / 400 * 255, 0, 255)
    rgb = np.repeat(g[..., None], 3, -1)
    for v, col in COL.items():
        m = lab == v
        rgb[m] = 0.55 * rgb[m] + 0.45 * np.array(col)
    r = ref == 2
    rgb[r & ~ndimage.binary_erosion(r)] = GREEN
    rgb = rgb[::-1, ::-1].astype(np.uint8)   # radiological view: anterior up, patient right on screen left
    h, w = hu.shape
    s = size / max(h, w)
    im = Image.fromarray(rgb).resize((int(w * s), int(h * s)), Image.BILINEAR)
    d = ImageDraw.Draw(im)
    comp, _ = ndimage.label(lab[::-1, ::-1] == 2)
    for ys, xs in ndimage.find_objects(comp):
        if (ys.stop - ys.start) * (xs.stop - xs.start) < 6:
            continue
        box = [xs.start * s - 5, ys.start * s - 5, xs.stop * s + 5, ys.stop * s + 5]
        d.rectangle(box, outline=(255, 235, 60), width=3)
        d.text((box[0], box[1] - 4), "tumor", font=font(max(14, size // 45), True), fill=(255, 235, 60), anchor="ld")
    out = Image.new("RGB", (size, size), (0, 0, 0))
    out.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return out


def renders(lab, size, n):
    """n frames of a full turn around the head-foot axis."""
    lab = lab.copy()
    for v, vox in ((1, 20000), (2, 100), (3, 100)):   # drop fragments under 20 mL (kidney) / 0.1 mL (masses)
        cc, ncomp = ndimage.label(lab == v)
        if ncomp:
            small = np.isin(cc, [i + 1 for i, k in enumerate(np.bincount(cc.ravel())[1:]) if k * np.prod(SPACING) < vox])
            lab[small] = 0
    pl = pv.Plotter(off_screen=True, window_size=(size, size))
    pl.set_background([x / 255 for x in BG])
    empty = True
    for v, col in COL.items():
        m = mask_to_mesh(lab == v, np.diag([*SPACING, 1.0]))
        if m is None:
            continue
        empty = False
        verts = m.vertices[:, ::-1]   # (z, y, x) -> (x, y, z)
        faces = np.c_[np.full(len(m.faces), 3), m.faces].ravel()
        pl.add_mesh(pv.PolyData(np.ascontiguousarray(verts), faces), color=col, smooth_shading=True,
                    opacity=0.3 if v == 1 else 1.0)
    if empty:
        pl.close()
        return [Image.new("RGB", (size, size), BG)] * n
    pl.camera_position = "xz"   # coronal view
    pl.camera.up = (0, 0, 1)
    pl.reset_camera()
    pl.camera.zoom(1.25)
    pl.camera.azimuth = 180   # view from the front
    frames = []
    for _ in range(n):
        frames.append(Image.fromarray(pl.screenshot(return_img=True)))
        pl.camera.azimuth += 360 / n
    pl.close()
    return frames


STRATA = {"benign": "Benign", "clear_cell_rcc": "Malignant: clear cell RCC", "papillary_rcc": "Malignant: papillary RCC",
          "chromophobe_rcc": "Malignant: chromophobe RCC", "other": "Malignant: other"}


class MassClassifier:
    """Benign vs malignant CNN on a tumor-centred crop (crop located with the expert tumor outline, as evaluated).
    Architecture chosen by validation AUROC only, never by test score."""
    def __init__(self):
        import torch
        from training.train_classifier import build
        self.torch = torch
        self.report = json.loads((path("experiments") / "mass_classification/cnn.json").read_text())["models"]
        have = [k for k in self.report if (path("checkpoints") / f"mass_{k}/best.pt").exists()]
        self.arch = max(have, key=lambda k: self.report[k]["val"]["auroc"])
        ck = torch.load(path("checkpoints") / f"mass_{self.arch}/best.pt", map_location="cpu", weights_only=False)
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = build(self.arch, pretrained=False)
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()
        self.thr = float(ck["threshold"])

    def p_malignant(self, case):
        from training.train_classifier import crop
        x = crop(case)
        if x is None:
            return None
        with self.torch.no_grad():
            v = self.torch.from_numpy(x).float()[None, None].to(self.device)
            return float(self.torch.sigmoid(self.model(v))[0, 0])


def pathology_cases(n_each):
    """First n_each benign and n_each malignant patients of the classifier's test set, in the split's fixed order,
    interleaved malignant/benign."""
    from training.train_classifier import crop
    info = clinical()
    df = pd.read_csv("manifests/split.csv")
    df = df[df.split == "test"].sort_values("order")
    ok = [r for r in df.itertuples() if (path("cache") / r.case_id / "label.npy").exists()
          and info[r.case_id].get("malignant") is not None and crop(r.case_id) is not None]
    ben = [r.case_id for r in ok if r.stratum == "benign"][:n_each]
    mal = [r.case_id for r in ok if r.stratum != "benign"][:n_each]
    return [c for pair in zip(mal, ben) for c in pair]


def load_case(case, seg, clf=None):
    d = path("cache") / case
    hu, ref = np.load(d / "image.npy"), np.load(d / "label.npy")
    pred = ref if seg is None else seg.probabilities(hu).argmax(0).astype(np.uint8)
    source = "expert annotation" if seg is None else f"model prediction: {seg.version}"
    m = measurements(pred, SPACING, source)
    mref = measurements(ref, SPACING, "expert annotation")
    tumors = [x for x in m["masses"] if x["kind"] == "tumor"]
    ref_comp, n_ref = ndimage.label(ref == 2)
    pred_comp, n_pred = ndimage.label(pred == 2)
    min_vox = 100 / np.prod(SPACING)   # ignore specks under 0.1 mL
    refs = [i for i in range(1, n_ref + 1) if (ref_comp == i).sum() >= min_vox]
    preds = [i for i in range(1, n_pred + 1) if (pred_comp == i).sum() >= min_vox]
    found = sum(bool((pred[ref_comp == i] == 2).any()) for i in refs)
    false = sum(not (ref[pred_comp == i] == 2).any() for i in preds)
    area = ((pred == 2) | (ref == 2)).sum((1, 2))
    best = int(area.argmax()) if area.any() else hu.shape[0] // 2
    kid = np.flatnonzero(((pred == 1) | (ref > 0)).any((1, 2)))   # kidney extent; stray tumor specks excluded
    lo, hi = (int(kid[0]), int(kid[-1])) if len(kid) else (0, hu.shape[0] - 1)
    out = dict(case=case, hu=hu, ref=ref, pred=pred, m=m, mref=mref, tumors=tumors, dice=hec_dice(pred, ref),
               found=found, n_ref=len(refs), false=false, best=best, lo=lo, hi=hi)
    if clf is not None:
        stratum = pd.read_csv("manifests/split.csv").set_index("case_id").loc[case, "stratum"]
        out.update(truth=STRATA[stratum], is_mal=stratum != "benign", p_mal=clf.p_malignant(case))
        out["says_mal"] = out["p_mal"] >= clf.thr
        out["right"] = out["says_mal"] == out["is_mal"]
    return out


def fmt(v):
    return "n/a" if v is None else f"{v:.2f}"


def verdict(c):
    if not c["n_ref"]:
        return ("No tumor annotated; none predicted", ACC) if not c["false"] else ("False alarm: no tumor annotated", WARN)
    if c["found"] == 0:
        return "MISSED: annotated tumor not detected", (240, 90, 90)
    text = f"Detected {c['found']} of {c['n_ref']} annotated tumor(s)"
    if c["false"]:
        text += f", {c['false']} false positive(s)"
    return text, ACC if c["found"] == c["n_ref"] and not c["false"] else WARN


def report(d, c, x, y):
    text, col = verdict(c)
    d.text((x, y), "RESULT", font=font(22, True), fill=DIM)
    for i, part in enumerate(text.split(", ", 1)):   # two lines so the headline never leaves the frame
        d.text((x, y + 34 + i * 32), part, font=font(26, True), fill=col)
    rows = [("", "Model", "Expert"),
            ("Tumor volume (mL)", f"{c['m']['total_tumor_ml']:.1f}", f"{c['mref']['total_tumor_ml']:.1f}"),
            ("Cyst volume (mL)", f"{c['m']['total_cyst_ml']:.1f}", f"{c['mref']['total_cyst_ml']:.1f}"),
            ("Kidney volume (mL)", f"{c['m']['total_kidney_ml']:.1f}", f"{c['mref']['total_kidney_ml']:.1f}")]
    for i, r in enumerate(rows):
        yy = y + 100 + i * 44
        for dx, t in zip((0, 330, 480), r):
            d.text((x + dx, yy), t, font=font(26, i == 0), fill=DIM if i == 0 else FG)
        d.line((x, yy + 36, x + 600, yy + 36), fill=(35, 48, 62))
    yy = y + 310
    d.text((x, yy), "Overlap with expert (Dice, 1.00 = identical)", font=font(22, True), fill=DIM)
    for i, (k, n) in enumerate((("tumor", "Tumor"), ("kidney_and_masses", "Kidney + masses"), ("cyst", "Cyst"))):
        d.text((x, yy + 38 + i * 38), n, font=font(26), fill=FG)
        d.text((x + 330, yy + 38 + i * 38), fmt(c["dice"][k]), font=font(26), fill=FG)
    yy += 180
    d.text((x, yy), "Predicted tumor components", font=font(22, True), fill=DIM)
    if not c["tumors"]:
        d.text((x, yy + 36), "none of 0.1 mL or more (does not rule out disease)", font=font(24), fill=FG)
    for i, t in enumerate(c["tumors"][:4]):
        d.text((x, yy + 36 + i * 34), f"{t['kidney']} kidney:  {t['volume_ml']:.1f} mL,  "
               f"max diameter {t['max_diameter_mm']:.0f} mm", font=font(24), fill=FG)


def pathology_panel(d, c, clf, x, y):
    d.text((x, y), "PATHOLOGY AND CLASSIFIER", font=font(22, True), fill=DIM)
    d.text((x, y + 34), f"Pathology (dataset record): {c['truth']}", font=font(28, True), fill=FG)
    verdict_col = ACC if c["right"] else (240, 90, 90)
    says = "malignant" if c["says_mal"] else "benign"
    d.text((x, y + 80), f"Classifier ({clf.arch}): P(malignant) = {c['p_mal']:.2f}  (threshold {clf.thr:.2f})  says {says}: "
           f"{'correct' if c['right'] else 'WRONG'}", font=font(26, True), fill=verdict_col)
    t = clf.report[clf.arch]["test"]
    lo, hi = t["auroc_ci95"]
    d.text((x, y + 124), f"On all {t['n']} test patients ({t['n_benign']} benign) this classifier scores AUROC {t['auroc']:.2f} "
           f"(95% CI {lo:.2f} to {hi:.2f}); 0.50 is a coin flip. Do not rely on it.", font=font(21), fill=WARN)


def legend(d, x, y):
    for t, col in (("kidney", COL[1]), ("tumor", COL[2]), ("cyst", COL[3]), ("expert tumor outline", GREEN)):
        d.rectangle((x, y + 4, x + 18, y + 22), fill=col)
        d.text((x + 28, y), t, font=font(22), fill=DIM)
        x += 60 + d.textlength(t, font=font(22))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unet2d")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default=str(Path.home() / "Desktop/KidneyVision_demo.mp4"))
    ap.add_argument("--layout-test", action="store_true")
    ap.add_argument("--pathology", action="store_true", help="4 benign + 4 malignant test patients with pathology and classifier")
    a = ap.parse_args()
    lt = a.layout_test
    seg = None
    if not lt:
        from backend.pipeline import Segmenter
        seg = Segmenter(a.model, "torch")
    df = pd.read_csv("manifests/split.csv")
    df = df[(df.split == "test") & df.cohort].sort_values("order")
    clf = MassClassifier() if a.pathology else None
    ids = pathology_cases(a.n // 2) if a.pathology else [c for c in df.case_id if (path("cache") / c / "label.npy").exists()][: a.n]
    model_name = "expert annotation" if lt else seg.version

    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                           "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)

    def put(im, seconds=1 / FPS):
        raw = im.tobytes()
        for _ in range(max(1, round(seconds * FPS))):
            ff.stdin.write(raw)

    im, d = canvas("KidneyVision AI", "Kidney and tumor segmentation on CT" + (", with benign vs malignant" if clf else "") + ": research demo", lt)
    d.text((W // 2, 450), f"{len(ids)} held-out patients", font=font(72, True), fill=FG, anchor="mm")
    d.text((W // 2, 550), f"Model: {model_name}", font=font(34), fill=ACC, anchor="mm")
    d.text((W // 2, 610), ("First 4 malignant and first 4 benign patients of the test split, not selected by score" if clf else
                           "First cases in the fixed test split, not selected by score"), font=font(28), fill=DIM, anchor="mm")
    put(im, 3)

    tiles = []
    for i, case in enumerate(ids, 1):
        print(f"[{i}/{len(ids)}] {case}", flush=True)
        c = load_case(case, seg, clf)
        title = f"Scan {i} of {len(ids)}: {case}"
        spin = renders(c["pred"], 900, 96)

        zs = np.linspace(c["lo"], c["hi"], 3 * FPS).round().astype(int)
        for z in list(zs) + [c["best"]] * int(1.5 * FPS):
            im, d = canvas(title, "1. Detection: axial CT slices with predicted masks", lt)
            im.paste(slice_image(c, z, 880), (520, 125))
            d.text((540, 140), f"slice {z + 1}/{c['hu'].shape[0]}", font=font(22), fill=FG)
            legend(d, 600, 1008)
            put(im)

        for f in spin:
            im, d = canvas(title, "2. 3D reconstruction from the predicted masks", lt)
            im.paste(f, (510, 120))
            put(im)

        im, d = canvas(title, "3. Result and report", lt)
        im.paste(slice_image(c, c["best"], 560), (40, 140))
        im.paste(spin[0].resize((560, 560)), (620, 140))
        legend(d, 40, 720)
        report(d, c, 1260, 150)
        if clf:
            pathology_panel(d, c, clf, 40, 800)
        put(im, 5)
        tiles.append(dict(c, spin=spin[::2]))   # 48 views at half rate

    cols = 4
    for k in range(10 * FPS):
        im, d = canvas(f"All {len(ids)} scans together", "Largest tumor slice and rotating 3D model for each patient", lt)
        for i, c in enumerate(tiles):
            x, y = 24 + (i % cols) * 474, 125 + (i // cols) * 455
            im.paste(slice_image(c, c["best"], 300), (x, y))
            im.paste(c["spin"][(k // 4) % len(c["spin"])].resize((150, 150)), (x + 305, y + 75))
            d.text((x, y + 310), f"{i + 1}. {c['case']}", font=font(24, True), fill=FG)
            text, col = verdict(c)
            d.text((x, y + 342), text.replace(" annotated", ""), font=font(19), fill=col)
            d.text((x, y + 370), f"tumor {c['m']['total_tumor_ml']:.1f} mL (expert {c['mref']['total_tumor_ml']:.1f})"
                   f"   Dice {fmt(c['dice']['tumor'])}", font=font(19), fill=DIM)
            if clf:
                d.text((x, y + 398), f"{c['truth']}", font=font(19, True), fill=FG)
                d.text((x, y + 424), f"classifier P(mal) {c['p_mal']:.2f}: {'correct' if c['right'] else 'WRONG'}",
                       font=font(19), fill=ACC if c["right"] else (240, 90, 90))
        legend(d, 1150, 80)
        put(im)

    im, d = canvas("Summary", f"These {len(ids)} patients only. Model: {model_name}", lt)
    head = ("Patient", "Tumor mL", "Expert mL", "Tumor Dice", "Kidney+masses Dice", "Result")
    xs = (60, 330, 500, 680, 870, 1170)
    if clf:
        head = ("Patient", "Pathology (dataset)", "Tumor Dice", "P(malignant)", "Classifier", "Segmentation result")
        xs = (60, 270, 620, 790, 960, 1230)
    for x, t in zip(xs, head):
        d.text((x, 160), t, font=font(24, True), fill=DIM)
    for i, c in enumerate(tiles):
        y = 215 + i * 60
        text, col = verdict(c)
        vals = (c["case"], f"{c['m']['total_tumor_ml']:.1f}", f"{c['mref']['total_tumor_ml']:.1f}",
                fmt(c["dice"]["tumor"]), fmt(c["dice"]["kidney_and_masses"]), text)
        if clf:
            vals = (c["case"], c["truth"], fmt(c["dice"]["tumor"]), f"{c['p_mal']:.2f}",
                    ("malignant" if c["says_mal"] else "benign") + (" (correct)" if c["right"] else " (WRONG)"),
                    text.replace(" annotated", "").replace("tumor(s)", "tumor"))
        for j, (x, t) in enumerate(zip(xs, vals)):
            ok = clf and j == 4
            d.text((x, y), t, font=font(24 if not (clf and j == 5) else 20),
                   fill=(ACC if c["right"] else (240, 90, 90)) if ok else (col if j == 5 else FG))
        d.line((60, y + 44, W - 60, y + 44), fill=(35, 48, 62))
    mean = [np.mean([c["dice"][k] for c in tiles if c["dice"][k] is not None] or [0]) for k in ("tumor", "kidney_and_masses")]
    d.text((60, 215 + len(tiles) * 60 + 20), f"Mean tumor Dice {mean[0]:.2f}   Mean kidney+masses Dice {mean[1]:.2f}",
           font=font(30, True), fill=ACC)
    if clf:
        right = sum(c["right"] for c in tiles)
        d.text((60, 215 + len(tiles) * 60 + 70), f"Classifier correct on {right} of {len(tiles)} of these patients "
               f"(4 benign, 4 malignant).", font=font(30, True), fill=ACC)
    put(im, 6)
    if clf:
        im, d = canvas("Benign vs malignant: how reliable is it?",
                       f"All {clf.report[clf.arch]['test']['n']} test patients with a tumor, "
                       f"{clf.report[clf.arch]['test']['n_benign']} of them benign", lt)
        cols_x = (60, 520, 760, 1060, 1360)
        for x, t in zip(cols_x, ("Classifier", "Val AUROC", "Test AUROC", "95% CI", "Used here")):
            d.text((x, 170), t, font=font(26, True), fill=DIM)
        for i, (k, v) in enumerate(clf.report.items()):
            y = 225 + i * 62
            lo, hi = v["test"]["auroc_ci95"]
            row = (k, f"{v['val']['auroc']:.2f}", f"{v['test']['auroc']:.2f}", f"{lo:.2f} to {hi:.2f}",
                   "yes (best validation score)" if k == clf.arch else "")
            for x, t in zip(cols_x, row):
                d.text((x, y), t, font=font(26), fill=ACC if k == clf.arch else FG)
            d.line((60, y + 46, W - 60, y + 46), fill=(35, 48, 62))
        notes = ["AUROC 0.50 is a coin flip; below 0.50 is worse than guessing.",
                 "Only 28 test patients, 6 benign: the confidence intervals are wide and the scores are noisy.",
                 "Shown: the classifier with the best validation AUROC (a fixed rule), not the best test score.",
                 "Segmentation cannot tell benign from malignant. Only pathology can. This is research, not a diagnosis."]
        for i, t in enumerate(notes):
            d.text((60, 600 + i * 56), t, font=font(28), fill=WARN if i == 0 or i == 3 else FG)
        put(im, 9)
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg failed")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
