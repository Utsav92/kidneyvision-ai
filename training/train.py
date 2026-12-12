"""Train one registered experiment on MPS. Resumable: `--resume`.
  python -m training.train unet2d
"""
import argparse, json, math, queue, threading, time

import numpy as np
import torch
import torch.nn.functional as F

from backend.inference import sliding_window
from models.zoo import EXPERIMENTS, build
from preprocessing.common import CFG, path
from preprocessing.ct import normalize
from training.data import PatchSampler, cached_cases, norm_stats


def augment(x, y):
    """x (B, C, H, W) float, y (B, C', H, W). In-plane rotation/scale, intensity, noise.
    No left-right flips (mirrored anatomy)."""
    b = x.shape[0]
    dev = x.device
    ang = (torch.rand(b, device=dev) * 2 - 1) * math.radians(15)
    ang = torch.where(torch.rand(b, device=dev) < 0.5, ang, torch.zeros_like(ang))
    sc = 1 + (torch.rand(b, device=dev) * 2 - 1) * 0.15
    cos, sin, zero = torch.cos(ang) * sc, torch.sin(ang) * sc, torch.zeros_like(ang)
    theta = torch.stack([torch.stack([cos, -sin, zero], 1), torch.stack([sin, cos, zero], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    lo = x.amin()
    x = F.grid_sample(x - lo, grid, mode="bilinear", align_corners=False) + lo
    y = F.grid_sample(y.float(), grid, mode="nearest", align_corners=False)
    x = x * (1 + (torch.rand(b, 1, 1, 1, device=dev) - 0.5) * 0.2) + (torch.rand(b, 1, 1, 1, device=dev) - 0.5) * 0.2
    x = x + torch.randn_like(x) * 0.05 * (torch.rand(b, 1, 1, 1, device=dev) < 0.2)
    return x, y.long()


def loss_fn(logits, y, kind="dice_ce"):
    p = logits.softmax(1)
    oh = F.one_hot(y, 4).movedim(-1, 1).float()
    dims = [0] + list(range(2, p.ndim))
    inter = (p * oh).sum(dims)
    dice = (2 * inter + 1e-5) / (p.sum(dims) + oh.sum(dims) + 1e-5)
    loss = 1 - dice[1:].mean()
    if kind == "dice_ce":
        loss = loss + F.cross_entropy(logits, y)
    return loss


def hec_dice(pred, ref):
    """KiTS hierarchical classes plus raw tumor/cyst; None when the reference is empty."""
    out = {}
    for name, labs in (("kidney_and_masses", (1, 2, 3)), ("masses", (2, 3)), ("tumor", (2,)),
                       ("kidney", (1,)), ("cyst", (3,))):
        p, r = np.isin(pred, labs), np.isin(ref, labs)
        out[name] = None if not r.any() else float(2 * (p & r).sum() / (p.sum() + r.sum()))
    return out


def torch_predictor(model, device):
    def predict(inp):
        with torch.no_grad():
            return model(torch.from_numpy(inp).to(device)).float().cpu().numpy()
    return predict


def validate(model, cfg, device, cases, stats):
    model.eval()
    scores = []
    for c in cases:
        d = path("cache") / c
        vol = normalize(np.load(d / "image.npy"), stats)
        lab = np.load(d / "label.npy")
        probs = sliding_window(vol, torch_predictor(model, device), cfg["patch"], cfg["dim"],
                               overlap=0.25, batch=8 if cfg["dim"] == 2 else 2)
        scores.append(hec_dice(probs.argmax(0), lab))
    model.train()
    return {k: float(np.mean([s[k] for s in scores if s[k] is not None] or [0])) for k in scores[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=list(EXPERIMENTS))
    ap.add_argument("--steps", type=int)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--val-cases", type=int, default=24)
    ap.add_argument("--patience", type=int, default=5, help="validations without improvement")
    a = ap.parse_args()
    cfg = EXPERIMENTS[a.name]
    steps = a.steps or cfg["steps"]
    torch.manual_seed(CFG["seed"])
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    exp = path("experiments") / a.name
    ck = path("checkpoints") / a.name
    exp.mkdir(parents=True, exist_ok=True)
    ck.mkdir(parents=True, exist_ok=True)

    train_cases, val_cases = cached_cases("train"), cached_cases("val")[: a.val_cases]
    if not train_cases or not val_cases:
        raise SystemExit("no cached cases: run scripts/acquire.py first")
    stats = norm_stats()
    model = build(a.name, pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    warm = 200
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s / steps, 1))))
    step, best, bad, hist, elapsed = 0, -1.0, 0, [], 0.0
    if a.resume and (ck / "last.pt").exists():
        s = torch.load(ck / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        step, best, bad, hist, elapsed = s["step"], s["best"], s["bad"], s["hist"], s["elapsed"]

    sampler = PatchSampler(train_cases, cfg["patch"], cfg["dim"], cfg.get("fg_prob", 0.67), seed=CFG["seed"] + step)
    q = queue.Queue(maxsize=4)

    def produce():
        while True:
            q.put(sampler.batch(cfg["batch"]))
    threading.Thread(target=produce, daemon=True).start()

    nparams = sum(p.numel() for p in model.parameters())
    print(f"{a.name}: {nparams/1e6:.2f}M params, {len(train_cases)} train / {len(val_cases)} val patients, device={device}", flush=True)
    t0 = time.time()
    running, nrun, mem = 0.0, 0, 0
    model.train()
    while step < steps and bad < a.patience:
        x, y = q.get()
        x, y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
        if cfg["dim"] == 2:
            x, y = augment(x, y)
            y = y[:, 0]
        else:
            # treat depth as channels so the in-plane transform is identical across slices
            x, y = augment(x, y)
            x = x.unsqueeze(1)
        loss = loss_fn(model(x), y, cfg.get("loss", "dice_ce"))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
        opt.step(); sched.step()
        step += 1
        running += loss.item(); nrun += 1
        if step % 100 == 0:
            mem = max(mem, torch.mps.driver_allocated_memory() if device.type == "mps" else 0)
            print(f"step {step}/{steps} loss {running/nrun:.4f} {nrun/(time.time()-t0):.2f} it/s", flush=True)
        if step % a.val_every == 0 or step == steps:
            train_loss, train_time = running / max(nrun, 1), time.time() - t0
            elapsed += train_time
            v = validate(model, cfg, device, val_cases, stats)
            score = (v["kidney_and_masses"] + v["masses"] + v["tumor"]) / 3
            hist.append(dict(step=step, train_loss=train_loss, val=v, score=score, train_seconds=elapsed,
                             it_per_s=nrun / train_time, mps_driver_gb=mem / 1e9))
            print(f"VAL step {step} score {score:.4f} {json.dumps(v)}", flush=True)
            if score > best:
                best, bad = score, 0
                torch.save(dict(model=model.state_dict(), name=a.name, step=step, score=score), ck / "best.pt")
            else:
                bad += 1
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step,
                            best=best, bad=bad, hist=hist, elapsed=elapsed), ck / "last.pt")
            (exp / "history.json").write_text(json.dumps(dict(
                name=a.name, config={k: v for k, v in cfg.items()}, params=nparams, lr=a.lr,
                n_train=len(train_cases), n_val=len(val_cases), history=hist), indent=1))
            running, nrun, t0 = 0.0, 0, time.time()
    (exp / "done").write_text(f"{step} {best}\n")
    print("finished", step, best, flush=True)


if __name__ == "__main__":
    main()
