"""Benign vs malignant CNNs on tumor-centred crops (expert tumor mask locates the crop).
2.5D = three orthogonal planes through the tumor centroid; 3D = small volumetric CNN.
Trained on train patients, early-stopped/thresholded on val, tested once on test."""
import argparse, json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torchvision import models as tv

from evaluation.classification import binary_report, youden_threshold
from preprocessing.common import clinical, path
from preprocessing.ct import resize

SIZE = 64   # cubic crop, 1.5 mm isotropic


def crop(case):
    d = path("cache") / case
    lab = np.load(d / "label.npy", mmap_mode="r")
    idx = np.nonzero(lab == 2)
    if len(idx[0]) < 20:
        return None
    img = np.load(d / "image.npy", mmap_mode="r")
    lo, hi = [i.min() for i in idx], [i.max() + 1 for i in idx]
    ext_mm = max((hi[0] - lo[0]) * 3.0, (hi[1] - lo[1]) * 1.5, (hi[2] - lo[2]) * 1.5) * 1.25
    side = max(ext_mm, 48.0)
    sp = (3.0, 1.5, 1.5)
    shape = [int(round(side / s)) for s in sp]
    centre = [(a + b) // 2 for a, b in zip(lo, hi)]
    out = np.full(shape, -200, np.float32)
    src, dst = [], []
    for c, n, full in zip(centre, shape, img.shape):
        a = c - n // 2
        src.append(slice(max(a, 0), min(a + n, full)))
        dst.append(slice(src[-1].start - a, src[-1].stop - a))
    out[tuple(dst)] = img[tuple(src)]
    out = resize(out, (SIZE,) * 3, order=1)
    return (np.clip(out, -200, 400) + 200) / 600


class Small3D(nn.Module):
    def __init__(self):
        super().__init__()
        layers, c = [], 1
        for o in (16, 32, 64, 128):
            layers += [nn.Conv3d(c, o, 3, 2, 1, bias=False), nn.InstanceNorm3d(o, affine=True), nn.ReLU()]
            c = o
        self.f = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, x):
        return self.head(self.f(x).mean((2, 3, 4)))


class Planes(nn.Module):
    def __init__(self, arch, pretrained=True):
        super().__init__()
        w = "DEFAULT" if pretrained else None
        if arch == "resnet18":
            self.net = tv.resnet18(weights=w); self.net.fc = nn.Linear(512, 1)
        elif arch == "efficientnet_b0":
            self.net = tv.efficientnet_b0(weights=w); self.net.classifier[1] = nn.Linear(1280, 1)
        else:
            self.net = tv.vit_b_16(weights=w); self.net.heads.head = nn.Linear(768, 1)
            for p in self.net.parameters():   # linear probe: too few patients to fine-tune a ViT
                p.requires_grad = False
            for p in self.net.heads.parameters():
                p.requires_grad = True

    def forward(self, v):
        m = SIZE // 2
        x = torch.cat([v[:, :, m], v[:, :, :, m], v[:, :, :, :, m]], 1)
        x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
        mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        return self.net((x - mean) / 0.226)


def build(arch, pretrained=True):
    return Small3D() if arch == "cnn3d" else Planes(arch, pretrained)


def augment(v):
    b = v.shape[0]
    for ax in (2, 3, 4):
        flip = torch.rand(b, device=v.device) < 0.5
        v = torch.where(flip[:, None, None, None, None], v.flip(ax), v)
    v = v * (0.9 + 0.2 * torch.rand(b, 1, 1, 1, 1, device=v.device))
    return v + 0.02 * torch.randn_like(v)


@torch.no_grad()
def predict(model, X, device):
    model.eval()
    return np.concatenate([torch.sigmoid(model(X[i:i + 8].to(device))).cpu().numpy()[:, 0] for i in range(0, len(X), 8)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archs", nargs="+", default=["cnn3d", "resnet18", "efficientnet_b0", "vit_b_16"])
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    split = pd.read_csv(path("manifest").parent / "split.csv").set_index("case_id")
    info = clinical()
    data = {s: ([], [], []) for s in ("train", "val", "test")}
    for d in sorted(path("cache").glob("case_*")):
        c = d.name
        if not (d / "meta.json").exists() or info[c].get("malignant") is None:
            continue
        x = crop(c)
        if x is None:
            continue
        s = split.loc[c, "split"]
        data[s][0].append(x); data[s][1].append(int(info[c]["malignant"])); data[s][2].append(c)
    Xs = {s: torch.from_numpy(np.stack(v[0])).unsqueeze(1).float() for s, v in data.items()}
    ys = {s: np.array(v[1]) for s, v in data.items()}
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    out = dict(task="benign vs malignant (pathology-confirmed)", crop_source="expert tumor mask",
               n={s: [int(len(y)), int((y == 0).sum())] for s, y in ys.items()}, models={})
    print("patients [total, benign]:", out["n"], flush=True)
    for arch in a.archs:
        torch.manual_seed(0)
        model = build(arch).to(device)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=1e-3 if arch in ("cnn3d", "vit_b_16") else 1e-4, weight_decay=1e-2)
        y = ys["train"]
        weights = np.where(y == 0, 0.5 / (y == 0).sum(), 0.5 / (y == 1).sum())
        rng = np.random.default_rng(0)
        best, state, hist = -1, None, []
        for ep in range(a.epochs):
            model.train()
            order = rng.choice(len(y), len(y), p=weights / weights.sum())
            tot = 0
            for i in range(0, len(order), 8):
                j = order[i:i + 8]
                v = augment(Xs["train"][j].to(device))
                loss = F.binary_cross_entropy_with_logits(model(v)[:, 0], torch.tensor(y[j], device=device).float())
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item() * len(j)
            auc = roc_auc_score(ys["val"], predict(model, Xs["val"], device))
            hist.append(dict(epoch=ep, train_loss=tot / len(y), val_auroc=float(auc)))
            if auc > best:
                best, state = auc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(state)
        pv, pt = predict(model, Xs["val"], device), predict(model, Xs["test"], device)
        thr = youden_threshold(ys["val"], pv)
        out["models"][arch] = dict(val=binary_report(ys["val"], pv, thr), test=binary_report(ys["test"], pt, thr), history=hist)
        ck = path("checkpoints") / f"mass_{arch}"
        ck.mkdir(parents=True, exist_ok=True)
        if arch != "vit_b_16":
            torch.save(dict(model=state, arch=arch, threshold=thr), ck / "best.pt")
        print(f"{arch}: val AUROC {best:.3f} test AUROC {out['models'][arch]['test']['auroc']:.3f}", flush=True)
        d = path("experiments") / "mass_classification"
        d.mkdir(parents=True, exist_ok=True)
        (d / "cnn.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
