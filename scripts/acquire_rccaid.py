"""External test set: RCC-AID v2 (Zenodo 20719257; annotations CC BY 4.0, images derived
from TCIA TCGA-KIRC/KIRP/KICH under CC BY 3.0). Used for final evaluation only.
Reads volumes straight out of the zip, one at a time; resumable."""
import hashlib, json, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocessing.common import ROOT
from preprocessing.ct import load_canonical, preprocess

BASE = "https://zenodo.org/records/20719257/files/{}?download=1"
FILES = {"metadata.csv": "7297e5ea8201eddb0c3aae55c1068952", "labels.zip": "6d453071037640a79042033723442c1a",
         "images.zip": "727a216d02a3fa10e0c8d852945d32fb"}
DL = ROOT / "datasets/external/rccaid_download"
CACHE = ROOT / "datasets/external/rccaid_cache"


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def download():
    DL.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        f = DL / name
        if f.exists() and md5(f) == digest:
            continue
        if shutil.disk_usage(DL).free < 9e9:
            raise SystemExit("less than 9 GB free: not downloading RCC-AID")
        subprocess.run(["curl", "-sSfL", "--retry", "8", "--retry-delay", "10", "-C", "-", "-o", str(f), BASE.format(name)], check=True)
        if md5(f) != digest:
            f.unlink()
            raise SystemExit(f"checksum mismatch for {name}; deleted, re-run to download again")
        print("verified", name, flush=True)


def main():
    if not (CACHE / "done").exists():
        download()
    CACHE.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(DL / "images.zip") as zi, zipfile.ZipFile(DL / "labels.zip") as zl:
        images = {Path(n).name: n for n in zi.namelist() if n.endswith(".nii.gz")}
        # labels are named <case>_seg.nii.gz, images <case>.nii.gz
        labels = {Path(n).name.replace("_seg.nii.gz", ".nii.gz"): n for n in zl.namelist() if n.endswith(".nii.gz")}
        names = {k.replace("_0000.nii.gz", ".nii.gz"): v for k, v in images.items()}
        common = sorted(set(names) & set(labels))
        print(f"{len(images)} images, {len(labels)} labels, {len(common)} matched by file name", flush=True)
        if not common:
            raise SystemExit(f"cannot match files, e.g. {list(images)[:3]} vs {list(labels)[:3]}")
        failures = []
        for i, name in enumerate(common, 1):
            case = name[:-7]
            out = CACHE / case
            if (out / "meta.json").exists():
                continue
            with tempfile.TemporaryDirectory() as tmp:
                img, seg = Path(tmp) / "img.nii.gz", Path(tmp) / "seg.nii.gz"
                img.write_bytes(zi.read(names[name]))
                seg.write_bytes(zl.read(labels[name]))
                try:
                    arrays, meta = preprocess(img, seg)
                    ref, sp, _ = load_canonical(seg)
                except Exception as e:
                    failures.append([case, f"{type(e).__name__}: {e}"])
                    print("FAILED", case, e, flush=True)
                    continue
            out.mkdir(parents=True, exist_ok=True)
            np.save(out / "image.npy", arrays["image"])
            np.save(out / "label.npy", arrays["label"])
            np.savez_compressed(out / "reference_full.npz", label=np.round(ref).astype(np.uint8), spacing=sp)
            pid = case[:12] if case.startswith("TCGA") else case
            meta.update(patient_id=pid, split="external", source="RCC-AID v2")
            (out / "meta.json").write_text(json.dumps(meta))
            print(f"[{i}/{len(common)}] {case}", flush=True)
    (CACHE / "failures.json").write_text(json.dumps(failures))
    (CACHE / "done").write_text("ok")


if __name__ == "__main__":
    main()
