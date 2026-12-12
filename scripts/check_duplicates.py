"""Duplicate / cross-dataset overlap check: exact file hashes plus near-duplicate search
on a coarse body-volume thumbnail (correlation)."""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocessing.common import ROOT, path
from preprocessing.ct import resize


def thumbs(folder):
    ids, vecs, hashes = [], [], []
    for d in sorted(folder.glob("*/meta.json")):
        img = np.load(d.parent / "image.npy", mmap_mode="r")
        t = resize(np.clip(np.asarray(img, np.float32), -200, 300), (24, 24, 24), order=1).ravel()
        t = (t - t.mean()) / (t.std() + 1e-6)
        ids.append(d.parent.name); vecs.append(t); hashes.append(json.loads(d.read_text()).get("sha256"))
    return ids, np.array(vecs), hashes


if __name__ == "__main__":
    ids, V, H = thumbs(path("cache"))
    ext_ids, E, _ = thumbs(ROOT / "datasets/external/rccaid_cache")
    S = V @ V.T / V.shape[1]
    np.fill_diagonal(S, -1)
    known = [h for h in H if h]
    out = dict(kits_cases=len(ids), exact_duplicate_files=len(known) - len(set(known)),
               kits_max_similarity=float(S.max()),
               kits_pairs_over_0_98=[[ids[i], ids[j], float(S[i, j])] for i, j in zip(*np.where(np.triu(S) > 0.98))])
    if len(ext_ids):
        C = E @ V.T / V.shape[1]
        out.update(external_cases=len(ext_ids), external_vs_kits_max_similarity=float(C.max()),
                   external_pairs_over_0_98=[[ext_ids[i], ids[j], float(C[i, j])] for i, j in zip(*np.where(C > 0.98))])
    (ROOT / "manifests/duplicates.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out)[:600])
