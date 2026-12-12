"""Cached-volume dataset with foreground-aware patch sampling."""
import json

import numpy as np
import pandas as pd

from preprocessing.common import CFG, path
from preprocessing.ct import normalize


def cached_cases(split, cohort_only=True):
    df = pd.read_csv(path("manifest").parent / "split.csv")
    df = df[(df.split == split) & (df.cohort if cohort_only else True)]
    return [c for c in df.case_id if (path("cache") / c / "meta.json").exists()]


def norm_stats():
    """Mean/std of clipped intensities inside labelled voxels of TRAINING patients only."""
    f = path("manifest").parent / "norm.json"
    if f.exists():
        return json.loads(f.read_text())
    lo, hi = CFG["hu_window"]
    vals, cases = [], cached_cases("train")
    for c in cases:
        img = np.load(path("cache") / c / "image.npy", mmap_mode="r")
        lab = np.load(path("cache") / c / "label.npy", mmap_mode="r")
        v = np.clip(img[lab > 0].astype(np.float32), lo, hi)
        vals.append(v[:: max(1, len(v) // 5000)])
    v = np.concatenate(vals)
    stats = dict(mean=float(v.mean()), std=float(v.std()), n_train_cases=len(cases))
    f.write_text(json.dumps(stats))
    return stats


def meta(case):
    return json.loads((path("cache") / case / "meta.json").read_text())


class PatchSampler:
    def __init__(self, cases, patch, dim, fg_prob=0.67, seed=0):
        self.patch, self.dim, self.fg_prob = patch, dim, fg_prob
        self.rng = np.random.default_rng(seed)
        self.stats = norm_stats()
        self.vols = []
        for c in cases:
            d = path("cache") / c
            fg = np.load(d / "fg.npz")
            self.vols.append((np.load(d / "image.npy", mmap_mode="r"), np.load(d / "label.npy", mmap_mode="r"),
                              {k: fg[k] for k in fg.files if len(fg[k])}))
        self.pad = (CFG["hu_window"][0] - self.stats["mean"]) / self.stats["std"]

    def sample(self):
        rng = self.rng
        img, lab, fg = self.vols[rng.integers(len(self.vols))]
        centre = None
        if rng.random() < self.fg_prob and fg:
            keys = list(fg)
            p = np.array([{"1": 0.3, "2": 0.5, "3": 0.2}[k] for k in keys])
            k = keys[rng.choice(len(keys), p=p / p.sum())]
            centre = fg[k][rng.integers(len(fg[k]))]
        pz, py, px = self.patch
        zsize = pz if self.dim == 3 else 1
        starts = []
        for ax, ps in enumerate((zsize, py, px)):
            size = img.shape[ax]
            if size <= ps:
                starts.append(-((ps - size) // 2))
            elif centre is None:
                starts.append(int(rng.integers(0, size - ps + 1)))
            else:
                jitter = int(rng.integers(-ps // 4, ps // 4 + 1)) if ps > 1 else 0
                starts.append(int(np.clip(centre[ax] - ps // 2 + jitter, 0, size - ps)))
        z0, y0, x0 = starts
        if self.dim == 3:
            zs = np.arange(z0, z0 + pz)
            valid = (zs >= 0) & (zs < img.shape[0])
        else:
            zs = np.clip(np.arange(z0 - pz // 2, z0 + pz // 2 + 1), 0, img.shape[0] - 1)
            valid = np.ones(pz, bool)
        x = np.full((pz, py, px), self.pad, np.float32)
        lz = pz if self.dim == 3 else 1
        y = np.zeros((lz, py, px), np.uint8)
        ys = slice(max(y0, 0), min(y0 + py, img.shape[1]))
        xs = slice(max(x0, 0), min(x0 + px, img.shape[2]))
        oy = slice(ys.start - y0, ys.stop - y0)
        ox = slice(xs.start - x0, xs.stop - x0)
        x[np.where(valid)[0][:, None, None], np.arange(oy.start, oy.stop)[None, :, None],
          np.arange(ox.start, ox.stop)[None, None, :]] = normalize(img[zs[valid]][:, ys, xs], self.stats)
        if self.dim == 3:
            y[np.where(valid)[0], oy, ox] = lab[zs[valid]][:, ys, xs]
        else:
            y[0, oy, ox] = lab[z0, ys, xs]
        return x, y

    def batch(self, n):
        xs, ys = zip(*[self.sample() for _ in range(n)])
        return np.stack(xs), np.stack(ys)
