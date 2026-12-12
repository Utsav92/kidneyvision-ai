"""PyTorch MPS vs Core ML: numerical agreement, Dice between backends, latency, size, memory.
Each backend/compute-unit runs in its own process so load time and peak RSS are isolated.
  python -m coreml.benchmarks.bench unet2d
"""
import argparse, json, resource, subprocess, sys, time
from pathlib import Path

import numpy as np

from preprocessing.common import ROOT, path
from training.data import cached_cases, norm_stats


def worker(a):
    from models.zoo import EXPERIMENTS
    from preprocessing.ct import normalize
    from backend.inference import sliding_window
    cfg = EXPERIMENTS[a.name]
    t = time.perf_counter()
    if a.backend.startswith("torch"):
        import torch
        from evaluation.evaluate import load_model
        from training.train import torch_predictor
        dev = "mps" if a.backend == "torch_mps" else "cpu"
        model, _ = load_model(a.name, dev)
        predict = torch_predictor(model, dev)
    else:
        sys.modules["torch"] = None   # any torch use now raises: no hidden PyTorch fallback
        from coreml.inference.engine import CoreMLSegmenter
        pkg, units = a.backend.split(":")
        seg = CoreMLSegmenter(ROOT / "coreml/packages" / pkg, units)
        predict = seg.predict_patch
    load = time.perf_counter() - t
    rng = np.random.default_rng(0)
    stats = norm_stats()
    case = cached_cases("test")[0]
    vol = normalize(np.load(path("cache") / case / "image.npy"), stats)
    # one real patch from the middle of the first test volume
    z, y, x = (s // 2 for s in vol.shape)
    pz, py, px = cfg["patch"]
    padded = np.pad(vol, [(pz, pz), (py, py), (px, px)], constant_values=float(vol.min()))
    patch = padded[z + pz - pz // 2: z + pz - pz // 2 + pz, y + py // 2: y + py // 2 + py, x + px // 2: x + px // 2 + px]
    patch = patch[None] if cfg["dim"] == 2 else patch[None, None]
    patch = patch.astype(np.float32)
    t = time.perf_counter(); logits = predict(patch); first = time.perf_counter() - t
    lat = []
    for _ in range(a.repeats):
        t = time.perf_counter(); predict(patch); lat.append(time.perf_counter() - t)
    t = time.perf_counter()
    probs = sliding_window(vol, predict, cfg["patch"], cfg["dim"], overlap=0.5)
    full = time.perf_counter() - t
    np.savez(a.out, logits=logits, label=probs.argmax(0).astype(np.uint8))
    print(json.dumps(dict(load_s=load, first_patch_s=first, patch_median_ms=1000 * float(np.median(lat)),
                          patch_p95_ms=1000 * float(np.percentile(lat, 95)), full_volume_s=full,
                          volume_shape=list(vol.shape), case=case,
                          peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--backend"); ap.add_argument("--out"); ap.add_argument("--repeats", type=int, default=30)
    a = ap.parse_args()
    if a.backend:
        return worker(a)
    from coreml.conversion.export import PACKAGES
    base = PACKAGES[a.name]
    pkgs = [p.name for p in sorted((ROOT / "coreml/packages").glob("*.mlpackage"))
            if p.stem in (base, base + "_fp32")]
    if not pkgs:
        raise SystemExit("no Core ML package; run coreml.conversion.export first")
    backends = ["torch_mps"] + [f"{p}:{u}" for p in pkgs for u in ("CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE", "ALL")]
    tmp = path("outputs") / "bench"
    tmp.mkdir(parents=True, exist_ok=True)
    results, ref = {}, None
    for b in backends:
        out = tmp / f"{a.name}_{b.replace(':', '_').replace('.mlpackage', '')}.npz"
        p = subprocess.run([sys.executable, "-m", "coreml.benchmarks.bench", a.name, "--backend", b, "--out", str(out),
                            "--repeats", str(a.repeats)], capture_output=True, text=True, cwd=ROOT)
        if p.returncode:
            results[b] = dict(error=p.stderr.strip().splitlines()[-1])
            print(b, results[b], flush=True)
            continue
        r = json.loads(p.stdout.strip().splitlines()[-1])
        d = np.load(out)
        if b == "torch_mps":
            ref = (d["logits"], d["label"])
        elif ref is not None:
            r["logit_max_abs_diff"] = float(np.abs(d["logits"] - ref[0]).max())
            r["patch_voxel_agreement"] = float((d["logits"].argmax(1) == ref[0].argmax(1)).mean())
            r["volume_dice_vs_torch"] = {}
            for c, n in ((1, "kidney"), (2, "tumor"), (3, "cyst")):
                x, y = d["label"] == c, ref[1] == c
                r["volume_dice_vs_torch"][n] = float(2 * (x & y).sum() / (x.sum() + y.sum())) if x.sum() + y.sum() else None
        if ":" in b:
            f = ROOT / "coreml/packages" / b.split(":")[0]
            r["package_mb"] = sum(x.stat().st_size for x in f.rglob("*") if x.is_file()) / 1e6
        results[b] = r
        print(b, json.dumps(r), flush=True)
    (path("experiments") / a.name / "coreml_benchmark.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
