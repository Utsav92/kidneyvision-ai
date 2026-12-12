"""Resumable KiTS23 acquisition: download -> validate -> preprocess -> cache.
Raw CT is deleted after caching, except for the first few test patients
(--keep-raw-test) used to demonstrate the workstation on original files. Scoring
in original coordinates only needs the reference masks."""
import argparse, hashlib, json, shutil, subprocess, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocessing.common import CFG, path
from preprocessing.ct import preprocess


def one(case, split, keep_raw):
    out = path("cache") / case
    done = out / "meta.json"
    if done.exists():
        return case, "cached"
    if shutil.disk_usage(path("cache")).free < 6e9:
        raise RuntimeError("less than 6 GB free disk; stopping")
    raw = path("raw") / f"{case}.nii.gz"
    if not raw.exists():
        tmp = raw.with_suffix(".partial")
        subprocess.run(["curl", "-sSfL", "--retry", "5", "--retry-delay", "5", "-C", "-", "-o", str(tmp),
                        CFG["imaging_url"].format(case=case)], check=True)
        tmp.rename(raw)
    digest = hashlib.sha256(raw.read_bytes()).hexdigest()
    arrays, meta = preprocess(raw, path("labels") / case / "segmentation.nii.gz")
    out.mkdir(parents=True, exist_ok=True)
    for k, v in arrays.items():
        np.save(out / f"{k}.npy", v)
    lab = arrays["label"]
    rng = np.random.default_rng(int(case.split("_")[1]))
    fg = {}
    for c in (1, 2, 3):
        idx = np.argwhere(lab == c)
        if len(idx) > 4000:
            idx = idx[rng.choice(len(idx), 4000, replace=False)]
        fg[str(c)] = idx.astype(np.int16)
    np.savez(out / "fg.npz", **fg)
    meta.update(sha256=digest, split=split, raw_bytes=raw.stat().st_size,
                voxels={str(c): int((lab == c).sum()) for c in range(4)})
    done.write_text(json.dumps(meta))
    if not keep_raw:
        raw.unlink()
    return case, "ok"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--keep-raw-test", type=int, default=4)
    ap.add_argument("--cases", nargs="*", help="explicit case ids (default: split.csv cohort)")
    a = ap.parse_args()
    path("raw").mkdir(parents=True, exist_ok=True)
    path("cache").mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(path("manifest").parent / "split.csv")
    df = df[df.case_id.isin(a.cases)] if a.cases else df[df.cohort]
    df = df.sort_values("order")
    demo = set(df[df.split == "test"].case_id.head(a.keep_raw_test))
    fails = []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one, r.case_id, r.split, r.case_id in demo): r.case_id for r in df.itertuples()}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                case, status = f.result()
            except Exception as e:
                case, status = futs[f], f"FAILED {type(e).__name__}: {e}"
                fails.append(case)
            print(f"[{i}/{len(futs)}] {case} {status}", flush=True)
    print("done; failures:", fails)
